#pragma once

// Included once by strayfieldfft.cu. The final transform axis is z in a
// volume or y in a film. The native plans still construct the real tensor.
#include "fftfused17.cuh"
#ifdef MUMAXPLUS_V18
#include "fftfused18.cuh"
#ifdef MUMAXPLUS_V19
#include "ffteight19.cuh"
#include "fftroute19.cuh"
#ifdef MUMAXPLUS_V20
#include "fftbalance20.hpp"
#endif
#endif
#endif

namespace fftsplit17 {
namespace {
thread_local Info latest;
#ifdef MUMAXPLUS_V19
struct Decision {
  int device;
  std::string scope, policy;
  Info result;
};
thread_local std::vector<Decision> decisions;
#else
thread_local std::vector<std::pair<int, Info>> decisions;
#endif

#if FP_PRECISION == SINGLE
#ifdef MUMAXPLUS_METAX
constexpr auto type = MCFFT_C2C;
constexpr auto exec = mcfftExecC2C;
#else
constexpr auto type = CUFFT_C2C;
constexpr auto exec = cufftExecC2C;
#endif
#else
#ifdef MUMAXPLUS_METAX
constexpr auto type = MCFFT_Z2Z;
constexpr auto exec = mcfftExecZ2Z;
#else
constexpr auto type = CUFFT_Z2Z;
constexpr auto exec = cufftExecZ2Z;
#endif
#endif

// Padded shared pitch avoids aligned column strides. The forward permutation
// writes even the zero tail, the inverse never materializes its discarded half.
template<class T>
__global__ void k_transpose(T* __restrict__ dst, const T* __restrict__ src,
                            int width, int height, int rows, int columns) {
  __shared__ T tile[32][33];
  const int x = blockIdx.x * 32, y = blockIdx.y * 32;
  const int lane = threadIdx.x;
  src += size_t(blockIdx.z) * width * rows;
  dst += size_t(blockIdx.z) * height * columns;
#pragma unroll
  for (int j = threadIdx.y; j < 32; j += 8)
    tile[j][lane] = x + lane < width && y + j < rows
                      ? src[size_t(y+j)*width + x+lane] : T{0,0};
  __syncthreads();
#pragma unroll
  for (int j = threadIdx.y; j < 32; j += 8)
    if (y + lane < height && x + j < columns)
      dst[size_t(x+j)*height + y+lane] = tile[lane][j];
}

template<class T>
void transpose(T* dst, const T* src, int width, int height, int rows, int columns, int batches) {
  const dim3 grid((columns+31)/32, (height+31)/32, batches);
  k_transpose<T><<<grid, dim3(32,8), 0, getCudaStream()>>>(dst, src, width, height, rows, columns);
  checkProbe(cudaPeekAtLastError());
}

__global__ void k_clear_tail(complex* spectrum, int half) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < half) {
    spectrum[half+i] = {0,0};
    spectrum[3*half+i] = {0,0};
    spectrum[5*half+i] = {0,0};
  }
}

void multiply(bool volume, complex* data, const VolumePair* k, int n) {
  if (volume) cudaLaunch(n, k_apply_volume, data, k, n);
  else cudaLaunch(n, k_apply_sheet, data, k, n);
}

bool supportsFusion(int z) {
#ifdef MUMAXPLUS_V18
  return z == 8 || z == 12 || z == 16;
#else
  return z == 8;
#endif
}

struct Handle {
  cufftHandle value{};
  bool live = false;
  Handle() = default;
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  ~Handle() { if (live) cufftDestroy(value); }

#ifdef MUMAXPLUS_V18
  // The pair already checked the optional planner symbols. Its submit lock
  // and stream serialize the native, probe and split transforms.
  bool borrow(fftplan16::Pair& owner, int rank, int* d, int* in, int id,
              int* out, int od, cufftType kind, int batch, size_t& bytes) {
#ifdef MUMAXPLUS_METAX
    const auto create = mcfftCreate;
    const auto autoAllocate = mcfftSetAutoAllocation;
    const auto build = mcfftMakePlanMany;
    const auto setArea = mcfftSetWorkArea;
#else
    const auto create = cufftCreate;
    const auto autoAllocate = cufftSetAutoAllocation;
    const auto build = cufftMakePlanMany;
    const auto setArea = cufftSetWorkArea;
#endif
    live = create(&value) == CUFFT_SUCCESS;
    return live && autoAllocate(value, 0) == CUFFT_SUCCESS &&
           build(value, rank, d, in, 1, id, out, 1, od, kind, batch, &bytes) == CUFFT_SUCCESS &&
           bytes <= std::max(owner.forwardBytes, owner.backwardBytes) &&
           (!bytes || (owner.workspace && setArea(value, owner.workspace) == CUFFT_SUCCESS)) &&
           cufftSetStream(value, getCudaStream()) == CUFFT_SUCCESS;
  }
#endif

  bool make(int rank, int* d, int* in, int is, int id, int* out, int os, int od,
            cufftType kind, int batch) {
    live = cufftPlanMany(&value, rank, d, in, is, id, out, os, od, kind, batch) == CUFFT_SUCCESS;
    return live && cufftSetStream(value, getCudaStream()) == CUFFT_SUCCESS;
  }
};
}  // namespace

Info last() { return latest; }

struct Plan {
  struct Rejected {};
  Handle forward, backward, outer;
  const bool volume, tiled, fused;
  const int length, plane, bins, n, cells;
#ifdef MUMAXPLUS_V21
  const int chunks21;
#endif
  const int parts, innerBatch, outerBatch;

#ifdef MUMAXPLUS_V21
  Plan(const std::string& mode, int3 p, int chunks = 1)
#else
  Plan(const std::string& mode, int3 p)
#endif
      : volume(p.z > 1), tiled(mode == "tiled"), fused(mode == "fused"),
        length(volume ? p.z : p.y), plane(p.x * (volume ? p.y : 1)),
        bins((p.x/2 + 1) * (volume ? p.y : 1)),
#ifdef MUMAXPLUS_V21
        n(length*bins), cells(length*plane/2), chunks21(fused ? chunks : 1),
        parts(tiled || fused ? chunks21 : 3),
#else
        n(length*bins), cells(length*plane/2), parts(tiled || fused ? 1 : 3),
#endif
        innerBatch(3*length/2/parts), outerBatch(fused ? 0 : 3*bins/parts) {}

#ifdef MUMAXPLUS_V18
#ifdef MUMAXPLUS_V19
  bool legacy8 = false;
#endif
  bool sharedWorkspace = false;
  size_t innerBytes = 0;
#endif

  bool init(int3 p, fftplan16::Pair* owner = nullptr) {
    int dims[] = {p.y, p.x}, freq[] = {p.y, p.x/2+1};
    const int rank = volume ? 2 : 1;
    int* d = dims + 2 - rank;
    int* f = freq + 2 - rank;
#ifdef MUMAXPLUS_V18
    if (owner) {
      size_t a = 0, b = 0;
      if (!forward.borrow(*owner, rank, d, d, plane, f, bins, FFT, innerBatch, a) ||
          !backward.borrow(*owner, rank, d, f, bins, d, plane, IFFT, innerBatch, b))
        return false;
      innerBytes = std::max(a,b);
      sharedWorkspace = innerBytes > 0;
    } else
#endif
    if (!forward.make(rank, d, d, 1, plane, f, 1, bins, FFT, innerBatch) ||
        !backward.make(rank, d, f, 1, bins, d, 1, plane, IFFT, innerBatch))
      return false;
    int l = length;
    const int stride = tiled ? 1 : bins, dist = tiled ? length : 1;
    return fused || outer.make(1, &l, &l, stride, dist, &l, stride, dist, type, outerBatch);
  }

  size_t reals() const { return size_t(3) * (tiled ? 2*n : cells); }

  void run(real* data, complex* spectrum, const VolumePair* matrix,
#ifdef MUMAXPLUS_V21
           fftprofile::Call* profile = nullptr, int layout21 = -1) const {
    // The outer kernel sees one contiguous stack of 3*z occupied planes
    // even when several smaller forward/inverse calls fill that stack.
    // Strided plans keep their original padded component distance.
    const int realStep = fused ? innerBatch * plane : cells;
    const int freqStep = fused ? innerBatch * bins : n;
    const bool useLegacy = layout21 < 0 ? legacy8 : layout21 != 0;
#else
           fftprofile::Call* profile = nullptr) const {
#endif
    auto checked = [profile](cufftResult rc) {
      if (!profile && rc != CUFFT_SUCCESS) throw Rejected{};
      checkCufftResult(rc);
    };
#ifdef MUMAXPLUS_V21
    for (int c = 0; c < parts; ++c)
      checked(fftExec(forward.value, data + c*realStep, spectrum + c*freqStep));
#else
    // Strided plans keep each component in its native spectrum locations.
    // Tiled and fused paths concatenate all occupied planes into one batch.
    for (int c = 0; c < parts; ++c)
      checked(fftExec(forward.value, data + c*cells, spectrum + c*n));
#endif
    complex* work = spectrum;
    if (tiled) {
      work = reinterpret_cast<complex*>(data);  // real input no longer live
      transpose(work, spectrum, bins, length, length/2, bins, 3);
    } else if (!fused) {
      cudaLaunch(n/2, k_clear_tail, spectrum, n/2);
    }
    if (!fused)
      for (int c = 0; c < parts; ++c)
        checked(exec(outer.value, work+c*n, work+c*n, -1));
    if (profile) profile->mark();

    if (fused) {
#ifdef MUMAXPLUS_V18
      if (length == 24) fused24(work, matrix, bins);
      else if (length == 32) fused32(work, matrix, bins);
      else
#endif
#ifdef MUMAXPLUS_V21
      if (!useLegacy) fusedEight19(work, matrix, bins);
      else
#elif defined(MUMAXPLUS_V19)
      if (!legacy8) fusedEight19(work, matrix, bins);
      else
#endif
        fused16(work, matrix, bins);
    } else multiply(volume, work, matrix, n);
    if (profile) profile->mark();

    if (!fused)
      for (int c = 0; c < parts; ++c)
        checked(exec(outer.value, work+c*n, work+c*n, 1));
    if (tiled)
      transpose(spectrum, work, length, bins, bins, length/2, 3);
#ifdef MUMAXPLUS_V21
    for (int c = 0; c < parts; ++c)
      checked(ifftExec(backward.value, spectrum + c*freqStep, data + c*realStep));
#else
    for (int c = 0; c < parts; ++c)
      checked(ifftExec(backward.value, spectrum + c*n, data + c*cells));
#endif
  }
};

namespace {
// Compare the actual tensor, permutations and crop against the native plan.
// Distinct impulses in all three components exercise cross terms as well as
// the first and last occupied planes. Re-seed each timed convolution.
__global__ void k_seed_split(real* data, int count, int half) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= count) return;
  data[i] = i == 0 ? real(7e5) : real(0);
  data[count+i] = i == half/3 ? real(-5e5) : real(0);
  data[2*count+i] = i == half-1 ? real(9e5) : real(0);
}

__global__ void k_verify_split(const real* output, const real* ref, int half, int* bad) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= half) return;
  const real tol = sizeof(real) == 4 ? real(2e-5) : real(1e-11);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const real delta = output[c*half+i] - ref[2*c*half+i];
    if (!(delta >= -tol && delta <= tol)) atomicExch(bad, 1);
  }
}

bool regular(int size) {
  for (int f : {2,3,5})
    while (size > 1 && size%f == 0) size /= f;
  return size == 1;
}

std::shared_ptr<Plan> make(const std::string& mode, int3 p, fftplan16::Pair* pair) {
  auto plan = std::make_shared<Plan>(mode, p);
#ifdef MUMAXPLUS_V18
  // Reuse only the existing area. A larger requirement or an unsupported
  // planner drops both handles and retries with normal library allocation.
  if (pair && pair->manual) {
    if (plan->init(p, pair)) return plan;
    plan.reset();
    skipRejectedPlan();
    plan = std::make_shared<Plan>(mode, p);
  }
#endif
  if (plan->init(p)) return plan;
  plan.reset();
  skipRejectedPlan();
  return {};
}

#ifdef MUMAXPLUS_V21
// p is the padded FFT grid. Only the fused kernels support changing the
// batch size without changing the outer transform or tensor layout.
std::shared_ptr<Plan> makeChunk21(int3 p, fftplan16::Pair* pair, int chunks) {
  if ((chunks != 1 && chunks != 3 && chunks != 6) ||
      p.x < 8 || p.x > 4096 || p.y < 8 || p.y > 2048 || (p.x & 1) || (p.y & 1) ||
      (p.z != 16 && p.z != 24 && p.z != 32) || size_t(p.x)*p.y*p.z > 8u*262144)
    return {};
  if (chunks == 1) return make("fused", p, pair);

  // Retain the original plan until the candidate has passed validation.
  // Never replace another live model's handles in the shared plan pool.
  auto plan = std::make_shared<Plan>("fused", p, chunks);
  if (pair && pair->manual) {
    if (plan->init(p, pair)) return plan;
    plan.reset();
    skipRejectedPlan();
    plan = std::make_shared<Plan>("fused", p, chunks);
  }
  if (plan->init(p)) return plan;
  plan.reset();
  skipRejectedPlan();
  return {};
}
#endif

// Timing includes compact/full input writes. Scratch is released after this
// search; no candidate owns a second copy of the tensor during steady state.
struct Probe {
  real* scratch = nullptr;
  ~Probe() { if (scratch) cudaFree(scratch); }
  bool allocate(size_t bytes) {
    const auto rc = cudaMalloc(reinterpret_cast<void**>(&scratch), bytes);
#ifdef MUMAXPLUS_METAX
    if (rc == mcErrorMemoryAllocation) {
#else
    if (rc == cudaErrorMemoryAllocation) {
#endif
      skipRejectedPlan();
      return false;
    }
    checkProbe(rc);
    return true;
  }
};

template<class F>
double bench(F call) {
  call();
  const auto stream = getCudaStream();
  std::array<double, 5> samples{};
  checkProbe(cudaStreamSynchronize(stream));
  for (auto& us : samples) {
    const auto t = TuneClock::now();
    for (int i = 0; i < 3; ++i) call();
    checkProbe(cudaStreamSynchronize(stream));
    us = std::chrono::duration<double,std::micro>(TuneClock::now()-t).count()/3;
  }
  std::sort(samples.begin(), samples.end());
  return samples[2];
}

bool eligible(int3 s, int3 p, bool supported, const std::string& mode) {
  const bool automatic = mode == "auto", volume = s.z > 1;
  const auto count = size_t(s.x)*s.y*s.z;
  return !(mode == "native" || !supported || s.x < 4 || s.y < 4 ||
      (volume && (s.z < 4 || s.z > 32)) || s.x > 2048 || s.y > 1024 ||
      count > 262144 || (automatic && count < 32768) ||
      (mode == "fused" && !supportsFusion(s.z)) || p.x != 2*s.x || p.y != 2*s.y ||
      p.z != (volume ? 2*s.z : 1) || !regular(s.x) || !regular(s.y) || !regular(s.z));
}

size_t capacity(int3 s, int3 p, bool supported, int cells, int n) {
  const char* value = std::getenv("MUMAXPLUS_FFT_SPLIT");
  const std::string mode = value ? value : "auto";
  if ((mode == "auto" || mode == "tiled") && eligible(s,p,supported,mode))
    return size_t(6)*n;
  return size_t(3)*cells;
}

std::shared_ptr<Plan> select(int3 s, int3 p, bool supported, cufftHandle forward,
                             cufftHandle backward, complex* spectrum, real* tensor,
                             fftplan16::Pair* pair, size_t capacityReals) {
  Info info;
  info.xyz = {p.x,p.y,p.z};
  if (const char* value = std::getenv("MUMAXPLUS_FFT_SPLIT")) info.requested = value;
  const auto& mode = info.requested;
  const bool automatic = mode == "auto";
  if (!automatic && mode != "native" && mode != "fused" && mode != "tiled" && mode != "strided")
    throw std::invalid_argument("MUMAXPLUS_FFT_SPLIT must be auto, native, fused, tiled or strided");
  const bool volume = s.z > 1;
  if (!eligible(s, p, supported, mode)) {
    if (!automatic) info.source = mode == "native" ? "forced" : "fallback";
    latest = info;
    return {};
  }
  int device = -1;
  size_t available = 0, total = 0;
#ifdef MUMAXPLUS_METAX
  checkProbe(mcGetDevice(&device));
  checkProbe(mcMemGetInfo(&available, &total));
#else
  checkProbe(cudaGetDevice(&device));
  checkProbe(cudaMemGetInfo(&available, &total));
#endif
  const int cells = p.x*p.y*p.z, bins = (p.x/2 + 1)*(volume ? p.y : 1);
  const int length = volume ? p.z : p.y, n = length*bins;
  const int pairs = volume ? 3 : 2;
  auto* k = reinterpret_cast<VolumePair*>(tensor);
  const auto stream = getCudaStream();
#ifdef MUMAXPLUS_V19
  const char* override8 = std::getenv("MUMAXPLUS_FFT8");
  const std::string eight = override8 ? override8 : "auto";
  if (eight != "auto" && eight != "legacy")
    throw std::invalid_argument("MUMAXPLUS_FFT8 must be auto or legacy");
#ifdef MUMAXPLUS_V21
  int chunks = 1;
  if (const char* val = std::getenv("MUMAXPLUS_FFT_CHUNKS")) {
    const std::string request(val);
    if (request == "3" || request == "6") chunks = request[0]-'0';
    else if (request != "1") throw std::invalid_argument("MUMAXPLUS_FFT_CHUNKS must be 1, 3 or 6");
    if (mode != "fused" && chunks != 1)
      throw std::invalid_argument("MUMAXPLUS_FFT_CHUNKS requires MUMAXPLUS_FFT_SPLIT=fused");
  }
#endif
  auto slot = [&](const std::string& name) {
    std::string id = name == "fused" && s.z == 8 && info.fft8 == "legacy" ? "fused-old" : name;
#ifdef MUMAXPLUS_V21
    if (chunks != 1) id += "-" + std::to_string(chunks);
#endif
    return id;
  };
#else
  auto slot = [](const std::string& name) { return name; };
#endif
  auto acquire = [&](const std::string& name) -> std::shared_ptr<Plan> {
    if (name == "native") return {};
    if (pair) {
      if (auto cached = pair->splitPlans[slot(name)].lock()) {
        info.reused = true;
        return cached;
      }
    }
#ifdef MUMAXPLUS_V21
    auto plan = chunks == 1 ? make(name,p,pair) : makeChunk21(p,pair,chunks);
#else
    auto plan = make(name, p, pair);
#endif
#ifdef MUMAXPLUS_V19
    if (plan) plan->legacy8 = info.fft8 == "legacy";
#endif
    return plan;
  };
  auto activate = [&](std::shared_ptr<Plan> plan) {
    info.poolExtraBytes = (capacityReals - 3*cells)*sizeof(real);
#ifdef MUMAXPLUS_V18
    info.sharedWorkspace = plan && plan->sharedWorkspace;
    info.innerWorkspaceBytes = plan ? plan->innerBytes : 0;
#endif
#ifdef MUMAXPLUS_V19
    if (!plan || !plan->fused || s.z != 8) info.fft8 = "none";
#endif
    if (!plan) info.reused = false;
    if (!plan) {
      if (info.selected != "native") {
        info.selected = "native";
        info.source = "fallback";
        info.innerBatch = 3;
        info.outerBatch = 0;
        info.extraBytes = 0;
      }
    } else {
      if (plan->reals() > capacityReals)
        throw std::logic_error("Incompatible FFT temporary buffer capacity");
      if (pair) pair->splitPlans[slot(info.selected)] = plan;
      info.innerBatch = plan->innerBatch;
      info.outerBatch = plan->outerBatch;
      if (plan->tiled) {
        // The original spectrum is idle during setup. Reuse its storage for
        // the one-time permutation of the private tensor.
        auto* temp = reinterpret_cast<VolumePair*>(spectrum);
        transpose(temp, static_cast<const VolumePair*>(k), bins, length, length, bins, pairs);
        checkProbe(cudaMemcpyAsync(k, temp, size_t(pairs)*n*sizeof(VolumePair),
                                  cudaMemcpyDeviceToDevice, stream));
        info.extraBytes = (plan->reals()-3*cells)*sizeof(real);
      }
    }
    latest = info;
    return plan;
  };

#ifdef MUMAXPLUS_V19
#ifdef MUMAXPLUS_V20
  // Only the first eligible model per thread/scope consults disk. A forced
  // recheck remains an in-process hit for subsequent equivalent models.
  const char* refresh = std::getenv("MUMAXPLUS_FFT_RECHECK");
  const std::string recheck = refresh ? refresh : "auto";
  if (automatic && recheck != "auto" && recheck != "always" && recheck != "off")
    throw std::invalid_argument("MUMAXPLUS_FFT_RECHECK must be auto, always or off");
  auto challenge = [&](const std::string& reason) {
    Info old = std::move(info);
    info = Info{};
    info.xyz = old.xyz;
    info.previousSelected = std::move(old.selected);
    info.previousFft8 = std::move(old.fft8);
    info.recheck = reason;
  };
#endif
  const std::string scope = automatic ? fftroute19::directory() : "";
  const std::string policy = fftplan16::mode() + "/" + eight;
  auto remember = [&]() {
    if (decisions.size() == 64) decisions.erase(decisions.begin());
    decisions.push_back({device, scope, policy, info});
  };
  if (automatic) {
    for (const auto& entry : decisions) {
      if (entry.device == device && entry.result.xyz == info.xyz &&
          entry.scope == scope && entry.policy == policy) {
        info = entry.result;
        info.source = "memory";
        info.validationMs = 0;
#ifdef MUMAXPLUS_V20
        info.recheck = info.previousSelected = info.previousFft8 = "none";
        info.corrected = false;
#endif
        return activate(acquire(info.selected));
      }
    }
  }
  const auto lookup = TuneClock::now();
  const std::string key = scope.empty() ? "" : fftroute19::key(s,p);
  bool cached = automatic && fftroute19::read(scope, key, info);
#ifdef MUMAXPLUS_V20
  if (cached) {
    if (recheck == "always" || (recheck == "auto" && info.recheck == "expired")) {
      challenge(recheck == "always" ? "always" : "expired");
      cached = false;
    } else {
      info.recheck = "none";
    }
  }
#endif
  // A native decision has no alternative code or data layout to validate.
  if (cached && info.selected == "native") {
    info.source = "disk";
    info.validationMs = std::chrono::duration<double,std::milli>(TuneClock::now()-lookup).count();
    remember();
    return activate({});
  }
#else
  if (automatic) {
    for (const auto& entry : decisions)
      if (device == entry.first && info.xyz == entry.second.xyz) {
        info = entry.second;
        info.source = "memory";
        return activate(acquire(info.selected));
      }
  }

#endif
  const auto start = TuneClock::now();
#ifdef MUMAXPLUS_V19
  // planTensor just returned this size class to the same-stream pool.
  // Only the reference and (when needed) permuted coefficients are extra.
  GpuBuffer<real> pool(capacityReals);
  real* data = pool.get();
  const size_t words = size_t(3)*cells + size_t(2*pairs)*n;
#else
  const size_t words = size_t(3)*cells + size_t(6+2*pairs)*n;
#endif
  Probe scratch;
  if (available < size_t(32)*cells*sizeof(real) ||
      !scratch.allocate(words*sizeof(real)+sizeof(int))) {
    info.source = "fallback";
    return activate({});
  }
  real* ref = scratch.scratch;
#ifdef MUMAXPLUS_V19
  auto* transposed = reinterpret_cast<VolumePair*>(ref+3*cells);
#else
  real* data = ref + 3*cells;
  auto* transposed = reinterpret_cast<VolumePair*>(data+6*n);
#endif
  int* bad = reinterpret_cast<int*>(ref+words);
  auto native = [&]() {
    cudaLaunch(cells, k_seed_split, ref, cells, cells/2);
    checkCufftResult(fftExec(forward, ref, spectrum));
    multiply(volume, spectrum, k, n);
    checkCufftResult(ifftExec(backward, spectrum, ref));
  };

  auto split = [&](const std::shared_ptr<Plan>& candidate) {
    cudaLaunch(cells/2, k_seed_split, data, cells/2, cells/2);
    candidate->run(data, spectrum, candidate->tiled ? transposed : k);
  };
  // A replay must pass the same impulse test as a new candidate. Never
  // restore a handle, address, dimension or tensor from an external file.
  auto evaluate = [&](const std::shared_ptr<Plan>& candidate, double* us) {
    if (!candidate) return false;
    if (candidate->tiled)
      transpose(transposed, static_cast<const VolumePair*>(k), bins, length, length, bins, pairs);
    auto run = [&]() { split(candidate); };
    try {
      int fail = 0;
      checkProbe(cudaMemcpyAsync(bad, &fail, sizeof(int), cudaMemcpyHostToDevice, stream));
      run();
      cudaLaunch(cells/2, k_verify_split, static_cast<const real*>(data),
                 static_cast<const real*>(ref), cells/2, bad);
      checkProbe(cudaStreamSynchronize(stream));
      checkProbe(cudaMemcpy(&fail, bad, sizeof(int), cudaMemcpyDeviceToHost));
      if (fail) return false;
      if (us) *us = bench(run);
      return true;
    } catch (const Plan::Rejected&) {
      skipRejectedPlan();
      return false;
    }
  };

#ifdef MUMAXPLUS_V19
  if (cached) {
    auto candidate = acquire(info.selected);
    native();
    if (evaluate(candidate, nullptr)) {
      info.source = "disk";
      info.validationMs = std::chrono::duration<double,std::milli>(TuneClock::now()-lookup).count();
      remember();
      return activate(candidate);
    }
#ifdef MUMAXPLUS_V20
    challenge("validation");
#else
    info = Info{};
    info.xyz = {p.x,p.y,p.z};
#endif
  }
#endif
#ifdef MUMAXPLUS_V20
  // The first live split candidate is timed alongside the native reference.
  // Make a private probe plan so layout changes never affect a live model.
  native();
#else
  if (automatic) info.trials["native"] = bench(native);
  else native();
#endif

  for (const std::string name : {"fused", "tiled", "strided"}) {
    if ((!automatic && mode != name) || (name == "fused" && !supportsFusion(s.z))) continue;
#ifdef MUMAXPLUS_V20
    if (automatic && !info.trials.count("native")) {
      // Fused on supported volumes, tiled on films and other volumes.
      // Never hold multiple candidate plans or a second transpose scratch.
      auto candidate = make(name, p, pair);
      if (!candidate) continue;
      const bool eightLayer = name == "fused" && s.z == 8;
      candidate->legacy8 = eightLayer;
      const bool first = evaluate(candidate, nullptr);
      bool second = false;
      if (eightLayer && eight == "auto") {
        candidate->legacy8 = false;
        second = evaluate(candidate, nullptr);
      }
      if (!first && !second) continue;

      auto sample = [&](int slotIndex) {
        candidate->legacy8 = eightLayer && first && slotIndex == 1;
        const auto begin = TuneClock::now();
        for (int i = 0; i < 3; ++i) {
          if (!slotIndex) native();
          else split(candidate);
        }
        checkProbe(cudaStreamSynchronize(stream));
        return std::chrono::duration<double,std::micro>(TuneClock::now()-begin).count()/3;
      };
      try {
        const auto result = fftbalance20::measure(first && second, sample);
        info.trials["native"] = result.native;
        info.trials[name] = result.first;
        if (eightLayer) {
          info.fft8Rounds = result.layoutRounds;
          info.fft8 = first ? "legacy" : "auto";
          info.fft8Trials[info.fft8] = result.first;
          if (first && second) {
            info.fft8Trials["auto"] = result.second;
            if (result.second < layoutBound(result.first)) {
              info.fft8 = "auto";
              info.trials[name] = result.second;
            }
          }
        }
      } catch (const Plan::Rejected&) {
        skipRejectedPlan();
        // Restore the native output before checking another candidate.
        native();
      }
      continue;
    }
#endif
#ifdef MUMAXPLUS_V19
    if (name == "fused" && s.z == 8) {
      info.fft8 = eight;
      if (automatic) {
        // Each layout is checked independently before it can win.
        // Both use identical inner plans, so only the outer operator changes.
        auto candidate = make(name, p, pair);
        if (!candidate) continue;
        double best = 0;
        for (bool legacy : {true, false}) {
          if (!legacy && eight == "legacy") continue;
          candidate->legacy8 = legacy;
          double us = 0;
          if (evaluate(candidate, &us) && (!best || us < best)) {
            best = us;
            info.fft8 = legacy ? "legacy" : "auto";
          }
        }
        if (best) info.trials[name] = best;
        continue;
      }
    }
#endif
    auto candidate = automatic ? make(name, p, pair) : acquire(name);
    double us = 0;
    if (!evaluate(candidate, automatic ? &us : nullptr)) continue;
    if (!automatic) {
      info.source = "forced";
      info.selected = name;
      return activate(candidate);
    }
    info.trials[name] = us;
  }
  if (!automatic) {
    info.source = "fallback";
    return activate({});
  }
#ifdef MUMAXPLUS_V20
  if (!info.trials.count("native")) info.trials["native"] = bench(native);
#endif
  info.source = "probe";
  double cutoff = 0.95*info.trials.at("native");
  for (const auto& trial : info.trials)
    if (trial.second < cutoff) {
      info.selected = trial.first;
      cutoff = trial.second;
    }
  info.probeMs = std::chrono::duration<double,std::milli>(TuneClock::now()-start).count();
#ifdef MUMAXPLUS_V19
  if (info.selected != "fused") info.fft8 = "none";
#ifdef MUMAXPLUS_V20
  info.corrected = info.recheck != "none" &&
                   (info.previousSelected != info.selected || info.previousFft8 != info.fft8);
#endif
  fftroute19::write(scope, key, info);
  remember();
#else
  if (decisions.size() == 64) decisions.erase(decisions.begin());
  decisions.emplace_back(device, info);
#endif
  return activate(acquire(info.selected));
}
}  // namespace
}  // namespace fftsplit17
