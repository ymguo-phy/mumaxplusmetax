// Included once from strayfieldfft.cu, after the runtime tensor kernels.
#include "ffttune.hpp"
#include "world.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>

namespace {
std::mutex tuneMutex;
std::vector<FFTTuningInfo> rankings;
using TuneClock = std::chrono::steady_clock;

bool smoothEven(int n) {
  if (n < 2 || n % 2)
    return false;
  for (int factor : {2, 3, 5, 7})
    while (n % factor == 0)
      n /= factor;
  return n == 1;
}

// Only ordinary 2-D open self convolutions with three batched components.
// The environment selects the policy at construction, as for fftGrid().
bool tuneEnabled(Grid src, Grid dst, int order, double eps, double radius) {
  const char* mode = std::getenv("MUMAXPLUS_FFT_TUNE");
  if (mode && std::strcmp(mode, "off") == 0)
    return false;
  if (mode && std::strcmp(mode, "auto") != 0)
    throw std::invalid_argument("MUMAXPLUS_FFT_TUNE must be auto or off");
  const int3 n = src.size();
  return !std::getenv("MUMAXPLUS_FFT_PADDING") &&
         !std::getenv("MUMAXPLUS_FFT_RANK") &&
         !std::getenv("MUMAXPLUS_FFT_TENSOR") &&
         order == 11 && eps == 5e-10 && radius == -1 && src == dst &&
         n.z == 1 && n.x >= 4 && n.y >= 4 &&
         src.ncells() >= 32768 && src.ncells() <= (1 << 20) &&
         !(smoothEven(2*n.x) && smoothEven(2*n.y));
}

std::vector<int> axisCandidates(int n, bool packed) {
  std::vector<int> lengths;
  const int limit = n + n / 8;
  auto add = [&](int length) {
    if (length <= limit && smoothEven(length) &&
        std::find(lengths.begin(), lengths.end(), length) == lengths.end())
      lengths.push_back(length);
  };
  const int first = smoothLength(n);
  add(first);
  if (packed)
    add(smoothLength(first + 2));
  for (int a = ((n + 63) / 64) * 64; a <= limit; a += 64) {
    if (smoothEven(a)) {
      add(a);
      break;
    }
  }
  return lengths;
}

void checkProbe(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("FFT trial failed: ") +
                             cudaGetErrorString(status));
}

// Planning failures may leave a thread-local last error behind. Synchronize
// first so asynchronous execution errors still propagate to the caller.
double skipRejectedPlan() {
  checkProbe(cudaStreamSynchronize(getCudaStream()));
#ifdef MUMAXPLUS_METAX
  mcGetLastError();
#else
  cudaGetLastError();
#endif
  return 0;
}

// Each batch has a different impulse. K=I/N lets successive forward and
// inverse transforms use each other's output without exponential growth.
__global__ void k_seed_trial(real* data, real* kernel, int n, int packed) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  for (int c = 0; c < 3; ++c) {
    data[c*n + i] = i == (c+1)*n/4 + c ? real(c+1) : real(0);
    if (i < packed)
      kernel[c*packed + i] = real(1)/real(n);
  }
  if (i < packed)
    kernel[3*packed + i] = real(0);
}

__global__ void k_check_trial(const real* data, int n, int* invalid) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const real tol = sizeof(real) == 4 ? real(1.e-4) : real(1.e-10);
  for (int c = 0; c < 3; ++c) {
    const real expected = i == (c+1)*n/4 + c ? real(c+1) : real(0);
    const real diff = data[c*n + i] - expected;
    if (!(diff >= -tol && diff <= tol))
      atomicExch(invalid, 1);
  }
}

// One live candidate. Do not retain trial shapes in the application pool.
struct FFTProbe {
  cufftHandle forward{}, backward{};
  bool hasForward = false, hasBackward = false;
  void* storage = nullptr;

  ~FFTProbe() {
    if (hasBackward) cufftDestroy(backward);
    if (hasForward) cufftDestroy(forward);
    if (storage) cudaFree(storage);
  }

  double measure(int x, int y) {
    int dims[] = {y, x}, packed[] = {y, x/2 + 1};
    const int n = x*y, m = packed[1]*y;
    const auto stream = getCudaStream();
    // Place the complex batch first for natural alignment.
    const size_t bytes = 3*m*sizeof(complex) + (3*n + 4*m)*sizeof(real) + sizeof(int);
    auto status = cudaMalloc(&storage, bytes);
    if (status != cudaSuccess) {
#ifdef MUMAXPLUS_METAX
      if (status == mcErrorMemoryAllocation) { mcGetLastError(); return 0; }
#else
      if (status == cudaErrorMemoryAllocation) { cudaGetLastError(); return 0; }
#endif
      checkProbe(status);
    }
    auto* spectrum = static_cast<complex*>(storage);
    auto* data = reinterpret_cast<real*>(spectrum + 3*m);
    auto* tensor = data + 3*n;
    auto* invalid = reinterpret_cast<int*>(tensor + 4*m);
    hasForward = cufftPlanMany(&forward, 2, dims, dims, 1, n, packed, 1, m,
                               FFT, 3) == CUFFT_SUCCESS;
    if (!hasForward) return skipRejectedPlan();
    hasBackward = cufftPlanMany(&backward, 2, dims, packed, 1, m, dims, 1, n,
                                IFFT, 3) == CUFFT_SUCCESS;
    if (!hasBackward) return skipRejectedPlan();
    checkCufftResult(cufftSetStream(forward, stream));
    checkCufftResult(cufftSetStream(backward, stream));
    int bad = 0;
    checkProbe(cudaMemcpyAsync(invalid, &bad, sizeof(int), cudaMemcpyHostToDevice, stream));
    const int blocks = (n + BLOCKDIM - 1) / BLOCKDIM;
    k_seed_trial<<<blocks, BLOCKDIM, 0, stream>>>(data, tensor, n, m);
    checkProbe(cudaPeekAtLastError());
    auto run = [&](int count) {
      for (int i = 0; i < count; ++i) {
        checkCufftResult(fftExec(forward, data, spectrum));
        k_apply_tensor<false><<<(m+BLOCKDIM-1)/BLOCKDIM, BLOCKDIM, 0, stream>>>(
            spectrum, tensor, m);
        checkProbe(cudaPeekAtLastError());
        checkCufftResult(ifftExec(backward, spectrum, data));
      }
      checkProbe(cudaStreamSynchronize(stream));
    };
    run(2);
    std::array<double, 5> samples{};
    for (auto& duration : samples) {
      const auto start = TuneClock::now();
      run(4);
      duration = std::chrono::duration<double, std::milli>(
          TuneClock::now() - start).count() / 4;
    }
    k_check_trial<<<blocks, BLOCKDIM, 0, stream>>>(data, n, invalid);
    checkProbe(cudaPeekAtLastError());
    checkProbe(cudaStreamSynchronize(stream));
    checkProbe(cudaMemcpy(&bad, invalid, sizeof(int), cudaMemcpyDeviceToHost));
    std::sort(samples.begin(), samples.end());
    return bad ? 0 : samples[2];
  }
};

Grid tunedGrid(Grid base, int3 shape) {
  const int nx = shape.x, ny = shape.y;
  const int3 size = base.size();
#ifdef MUMAXPLUS_METAX
  // Never probe an awkward compact plan on affected mcFFT versions.
  if (!smoothEven(size.x) || !smoothEven(size.y))
    return base;
#endif
  auto grid = [&](const FFTTuningInfo& row) {
    return Grid({row.x, row.y, 1}, {nx - row.x, ny - row.y, 0});
  };
  std::lock_guard<std::mutex> lock(tuneMutex);
  int device = -1;
#ifdef MUMAXPLUS_METAX
  checkProbe(mcGetDevice(&device));
#else
  checkProbe(cudaGetDevice(&device));
#endif
  for (auto& row : rankings)
    if (row.device == device && row.nx == nx && row.ny == ny) {
      ++row.hits;
      return grid(row);
    }

  const auto start = TuneClock::now();
  FFTTuningInfo row{nx, ny, device, size.x, size.y, 0, 0, {}};
  const auto xs = axisCandidates(2*nx, true);
  const auto ys = axisCandidates(2*ny, false);
  if (xs.empty() || ys.empty())
    return base;
  size_t available = 0, total = 0;
#ifdef MUMAXPLUS_METAX
  checkProbe(mcMemGetInfo(&available, &total));
#else
  checkProbe(cudaMemGetInfo(&available, &total));
#endif
  auto probe = [&](int x, int y) {
    if (size_t(x)*y*32*sizeof(real) > available)
      return;
    const double ms = FFTProbe{}.measure(x, y);
    if (ms > 0 && std::isfinite(ms))
      row.trials.push_back({x, y, ms});
  };
  probe(size.x, size.y);
  for (int x : xs)
    for (int y : ys)
      if ((x != size.x || y != size.y) && 5*x*y <= 6*xs.front()*ys.front())
        probe(x, y);

  if (row.trials.empty())
    return base;
  const auto& best = *std::min_element(
      row.trials.begin(), row.trials.end(),
      [](const FFTTrial& a, const FFTTrial& b) { return a.ms < b.ms; });
  const auto& first = row.trials.front();
  if (first.x != size.x || first.y != size.y || best.ms < 0.97*first.ms) {
    row.x = best.x;
    row.y = best.y;
  }
  row.elapsedMs = std::chrono::duration<double, std::milli>(
      TuneClock::now() - start).count();
  if (rankings.size() == 64)
    rankings.erase(rankings.begin());
  rankings.push_back(row);
  return grid(row);
}
}  // namespace

std::vector<FFTTuningInfo> fftTuningInfo() {
  std::lock_guard<std::mutex> lock(tuneMutex);
  return rankings;
}
