// Included once from strayfieldfft.cu, after the runtime tensor kernels.
#include "ffttune.hpp"
#ifdef MUMAXPLUS_V14
#include "fftcache.hpp"
#endif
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

// Only ordinary open self convolutions with three batched components.
// The environment selects the policy at construction, as for fftGrid().
bool tuneEnabled(Grid src, Grid dst, int order, double eps, double radius) {
  const char* mode = std::getenv("MUMAXPLUS_FFT_TUNE");
  if (mode && std::strcmp(mode, "off") == 0)
    return false;
#ifdef MUMAXPLUS_V14
  if (mode && std::strcmp(mode, "auto") && std::strcmp(mode, "full"))
    throw std::invalid_argument("MUMAXPLUS_FFT_TUNE must be auto, full or off");
#else
  if (mode && std::strcmp(mode, "auto") != 0)
    throw std::invalid_argument("MUMAXPLUS_FFT_TUNE must be auto or off");
#endif
  const int3 n = src.size();
#ifdef MUMAXPLUS_V16
  if (n.z > 1) {
    // 2^a 3^b 5^c grids already have a conventional radix decomposition.
    // In auto mode only trial volumes that contain some other factor.
    auto regular = [](int a) {
      for (int f : {2, 3, 5})
        while (a > 1 && a % f == 0) a /= f;
      return a == 1;
    };
    return !std::getenv("MUMAXPLUS_FFT_PADDING") &&
           !std::getenv("MUMAXPLUS_FFT_RANK") &&
           !std::getenv("MUMAXPLUS_FFT_TENSOR") &&
           !std::getenv("MUMAXPLUS_FFT_VOLUME") &&
           order == 11 && eps == 5e-10 && radius == -1 && src == dst &&
           n.x >= 4 && n.y >= 4 && n.z >= 4 &&
           src.ncells() >= 32768 && src.ncells() <= (1 << 20) &&
           ((mode && !std::strcmp(mode, "full")) ||
            !(regular(n.x) && regular(n.y) && regular(n.z)));
  }
#endif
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

#ifdef MUMAXPLUS_V16
// Trial the actual six-coefficient layout. An identity tensor preserves
// each of the three independent impulses after a complete round trip.
__global__ void k_seed_volume_tensor(VolumePair* tensor, int n, int m) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  const real scale = real(1)/real(n);
  tensor[i] = VolumePair{scale, scale};
  tensor[m+i] = VolumePair{0, 0};
  tensor[2*m+i] = VolumePair{scale, 0};
}
#endif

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

  double measure(int x, int y, bool fast = false, int depth = 1) {
    int dims[] = {y, x}, packed[] = {y, x/2 + 1};
    const int n = x*y*depth, m = packed[1]*y*depth;
    const int coeffs = depth > 1 ? 6 : 4;
    const auto stream = getCudaStream();
    // Place the complex batch first for natural alignment.
    const size_t bytes = 3*m*sizeof(complex) + (3*n + coeffs*m)*sizeof(real) + sizeof(int);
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
    auto* invalid = reinterpret_cast<int*>(tensor + coeffs*m);
#ifdef MUMAXPLUS_V16
    std::shared_ptr<fftplan16::Pair> pair;
    if (depth > 1) {
      int shape[] = {depth, y, x}, bins[] = {depth, y, x/2+1};
      pair = fftplan16::acquire(3, shape, bins, n, m, true);
      if (!pair) return skipRejectedPlan();
      forward = pair->forward;
      backward = pair->backward;
    } else
#endif
    {
      hasForward = cufftPlanMany(&forward, 2, dims, dims, 1, n, packed, 1, m,
                                 FFT, 3) == CUFFT_SUCCESS;
      if (!hasForward) return skipRejectedPlan();
      hasBackward = cufftPlanMany(&backward, 2, dims, packed, 1, m, dims, 1, n,
                                  IFFT, 3) == CUFFT_SUCCESS;
      if (!hasBackward) return skipRejectedPlan();
      checkCufftResult(cufftSetStream(forward, stream));
      checkCufftResult(cufftSetStream(backward, stream));
    }
    int bad = 0;
    checkProbe(cudaMemcpyAsync(invalid, &bad, sizeof(int), cudaMemcpyHostToDevice, stream));
    const int blocks = (n + BLOCKDIM - 1) / BLOCKDIM;
    k_seed_trial<<<blocks, BLOCKDIM, 0, stream>>>(data, tensor, n, m);
    checkProbe(cudaPeekAtLastError());
#ifdef MUMAXPLUS_V16
    if (depth > 1) {
      k_seed_volume_tensor<<<(m+BLOCKDIM-1)/BLOCKDIM, BLOCKDIM, 0, stream>>>(
          reinterpret_cast<VolumePair*>(tensor), n, m);
      checkProbe(cudaPeekAtLastError());
    }
#endif
    auto run = [&](int count) {
      for (int i = 0; i < count; ++i) {
        checkCufftResult(fftExec(forward, data, spectrum));
#ifdef MUMAXPLUS_V16
        if (depth > 1)
          k_apply_volume<<<(m+BLOCKDIM-1)/BLOCKDIM, BLOCKDIM, 0, stream>>>(
              spectrum, reinterpret_cast<const VolumePair*>(tensor), m);
        else
#endif
          k_apply_tensor<false><<<(m+BLOCKDIM-1)/BLOCKDIM, BLOCKDIM, 0, stream>>>(
              spectrum, tensor, m);
        checkProbe(cudaPeekAtLastError());
        checkCufftResult(ifftExec(backward, spectrum, data));
      }
      checkProbe(cudaStreamSynchronize(stream));
    };
    run(2);
    std::array<double, 5> samples{};
    const int groups = fast ? 3 : 5;
    const int repeats = fast ? 2 : 4;
    for (int i = 0; i < groups; ++i) {
      auto& duration = samples[i];
      const auto start = TuneClock::now();
      run(repeats);
      duration = std::chrono::duration<double, std::milli>(
          TuneClock::now() - start).count() / repeats;
    }
    k_check_trial<<<blocks, BLOCKDIM, 0, stream>>>(data, n, invalid);
    checkProbe(cudaPeekAtLastError());
    checkProbe(cudaStreamSynchronize(stream));
    checkProbe(cudaMemcpy(&bad, invalid, sizeof(int), cudaMemcpyDeviceToHost));
    std::sort(samples.begin(), samples.begin() + groups);
    // Separate a failed numerical check from a resource/planning rejection.
    return bad ? -1 : samples[groups / 2];
  }
};

#ifdef MUMAXPLUS_V14
// Query only on first use of an eligible geometry. Never initialize a device
// simply to import the module, inspect a kernel or construct an exchange case.
std::string fftIdentity(int device, int nx, int ny, bool full, std::string& policy) {
  int runtime = 0, driver = 0, fft = 0;
#if FP_PRECISION == SINGLE
  policy = full ? "full" : "fast";
#else
  policy = "full";
#endif
#ifdef MUMAXPLUS_METAX
  mcDeviceProp_t props{};
  checkProbe(mcGetDeviceProperties(&props, device));
#if FP_PRECISION == SINGLE
  // Only this FP32 geometry kept the same grid in all six C550 V13 runs.
  if (!full && nx == 513 && ny == 257 &&
      std::strcmp(props.name, "MetaX C550") == 0 &&
      props.multiProcessorCount == 104 && props.warpSize == 64) {
    policy = "c550-fp32";
    return {};
  }
#endif
  const std::string backend = std::string("metax|") + fftcache::sdkId();
  if (mcRuntimeGetVersion(&runtime) != mcSuccess ||
      mcDriverGetVersion(&driver) != mcSuccess ||
      mcfftGetVersion(&fft) != CUFFT_SUCCESS)
    return {};
#else
  cudaDeviceProp props{};
  checkProbe(cudaGetDeviceProperties(&props, device));
  const std::string backend = "cuda";
  if (cudaRuntimeGetVersion(&runtime) != cudaSuccess ||
      cudaDriverGetVersion(&driver) != cudaSuccess ||
      cufftGetVersion(&fft) != CUFFT_SUCCESS)
    return {};
#endif
  return "v14.1|r2-b3-real|" + backend + "|" + props.name + "|" +
         std::to_string(props.multiProcessorCount) + "|" + std::to_string(props.warpSize) +
         "|" + std::to_string(runtime) + "|" + std::to_string(driver) + "|" +
         std::to_string(fft) + "|fp" + std::to_string(8*sizeof(real)) + "|" +
         policy + "|" + std::to_string(nx) + "x" + std::to_string(ny);
}

#ifdef MUMAXPLUS_V16
#include "ffttunevolume.cuh"
#endif
Grid tunedGrid(Grid base, int3 shape, bool full, const std::string& scope) {
#ifdef MUMAXPLUS_V16
  if (shape.z > 1)
    return tunedVolumeGrid(base, shape, full, scope);
#endif
#else
Grid tunedGrid(Grid base, int3 shape) {
#endif
  const int nx = shape.x, ny = shape.y;
  const int3 size = base.size();
#ifdef MUMAXPLUS_METAX
  // Never probe an awkward compact plan on affected mcFFT versions.
  if (!smoothEven(size.x) || !smoothEven(size.y))
    return base;
#endif
  auto grid = [&](FFTTuningInfo& row) {
#ifdef MUMAXPLUS_V14
    // A cached choice can outlive the free-memory conditions of its probe.
    // If the larger plan no longer fits the probe budget, use this object's
    // original geometry without replacing the ranking for future objects.
    if (size_t(row.x)*row.y > size_t(size.x)*size.y) {
      size_t freeBytes = 0, totalBytes = 0;
#ifdef MUMAXPLUS_METAX
      checkProbe(mcMemGetInfo(&freeBytes, &totalBytes));
#else
      checkProbe(cudaMemGetInfo(&freeBytes, &totalBytes));
#endif
      if (size_t(row.x)*row.y*32*sizeof(real) > freeBytes) {
        ++row.memoryBypasses;
        return base;
      }
    }
#endif
    return Grid({row.x, row.y, 1}, {nx - row.x, ny - row.y, 0});
  };
  std::lock_guard<std::mutex> lock(tuneMutex);
  int device = -1;
#ifdef MUMAXPLUS_METAX
  checkProbe(mcGetDevice(&device));
#else
  checkProbe(cudaGetDevice(&device));
#endif
#ifdef MUMAXPLUS_V14
  std::string policy;
  const auto start = TuneClock::now();
  const auto identity = fftIdentity(device, nx, ny, full, policy);
#endif
  for (auto& row : rankings)
    if (row.device == device && row.nx == nx && row.ny == ny
#ifdef MUMAXPLUS_V16
        && row.nz == 1
#endif
#ifdef MUMAXPLUS_V14
        && row.policy == policy && row.cacheScope == scope
#endif
    ) {
      ++row.hits;
      return grid(row);
    }

#ifndef MUMAXPLUS_V14
  const auto start = TuneClock::now();
#endif
  FFTTuningInfo row{nx, ny, device, size.x, size.y, 0, 0, {}};
#ifdef MUMAXPLUS_V14
  row.policy = policy;
  row.cacheScope = scope;
  auto elapsed = [&]() {
    return std::chrono::duration<double, std::milli>(TuneClock::now()-start).count();
  };
  auto remember = [&]() {
    row.elapsedMs = elapsed();
    if (rankings.size() == 64)
      rankings.erase(rankings.begin());
    rankings.push_back(row);
    return grid(rankings.back());
  };
  if (policy == "c550-fp32") {
    row.source = "policy";
    row.cacheStatus = "skipped";
    return remember();
  }
#endif
  const auto xs = axisCandidates(2*nx, true);
  const auto ys = axisCandidates(2*ny, false);
  if (xs.empty() || ys.empty())
    return base;
#ifdef MUMAXPLUS_V14
  fftcache::Grids grids{{size.x, size.y}};
  for (int x : xs)
    for (int y : ys)
      if ((x != size.x || y != size.y) && 5*x*y <= 6*xs.front()*ys.front())
        grids.emplace_back(x, y);
  if (fftcache::load(row, identity, grids)) {
    row.source = "disk";
    row.cacheStatus = "hit";
    return remember();
  }
  const auto probeStart = TuneClock::now();
#endif
  size_t available = 0, total = 0;
#ifdef MUMAXPLUS_METAX
  checkProbe(mcMemGetInfo(&available, &total));
#else
  checkProbe(cudaMemGetInfo(&available, &total));
#endif
#ifdef MUMAXPLUS_V14
  for (auto g : grids) {
    const int x = g.first, y = g.second;
    if (size_t(x)*y*32*sizeof(real) > available)
      continue;
    const double ms = FFTProbe{}.measure(x, y, policy == "fast");
    if (ms > 0 && std::isfinite(ms))
      row.trials.push_back({x, y, ms});
  }
  if (row.trials.empty())
    return base;
  fftcache::select(row);
  row.probeMs = std::chrono::duration<double, std::milli>(
      TuneClock::now()-probeStart).count();
  if (scope.empty())
    row.cacheStatus = "off";
  else if (identity.empty())
    row.cacheStatus = "version-unavailable";
  else if (row.trials.size() < grids.size())
    row.cacheStatus = "partial";
  else
    row.cacheStatus = fftcache::save(row, identity) ? "saved" : "unavailable";
  return remember();
#else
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
#endif
}
}  // namespace

std::vector<FFTTuningInfo> fftTuningInfo() {
  std::lock_guard<std::mutex> lock(tuneMutex);
  return rankings;
}
