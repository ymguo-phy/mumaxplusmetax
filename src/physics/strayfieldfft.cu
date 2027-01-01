#include "mumax_fft.hpp"

#include <array>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "constants.hpp"
#include "cudalaunch.hpp"
#include "field.hpp"
#include "fieldops.hpp"
#include "fullmag.hpp"
#include "gpubuffer.hpp"
#include "grid.hpp"
#include "magnet.hpp"
#include "parameter.hpp"
#include "quantityevaluator.hpp"
#include "strayfieldfft.hpp"
#include "strayfieldkernel.hpp"
#include "system.hpp"

#ifdef MUMAXPLUS_V13
#include "ferromagnet.hpp"
#include "spinops.hpp"
#endif

#ifdef MUMAXPLUS_V12
#include "strayfieldtensor.cuh"
#endif
#ifdef MUMAXPLUS_V14
#include "strayfieldvolume.cuh"
#endif
#ifdef MUMAXPLUS_V15
#include "mumaxworld.hpp"
#if defined(MUMAXPLUS_V21) || (defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE)
#include "butchertableau.hpp"
#include "rkfusion.hpp"

// The ordinary FFT path uses a null stage. State views are only used
// while the owning fields are alive in the synchronous submission loop.
struct FilmStage20 {
  CuField spin, initial, next;
  RKTerms prior;
  real weight;
  bool save;
};
#endif
#include "strayfieldfilm.cuh"
#include "volumeexchange.cuh"
#include "fftprofile.cuh"
#ifdef MUMAXPLUS_V20
namespace fftprofile {
static thread_local unsigned long long filmSteps = 0;
unsigned long long filmRKSteps20() { return filmSteps; }
}  // namespace fftprofile
#endif
#endif

#if FP_PRECISION == SINGLE
const cufftType FFT = CUFFT_R2C;
const cufftType IFFT = CUFFT_C2R;
const auto& fftExec = cufftExecR2C;
const auto& ifftExec = cufftExecC2R;
#elif FP_PRECISION == DOUBLE
const cufftType FFT = CUFFT_D2Z;
const cufftType IFFT = CUFFT_Z2D;
const auto& fftExec = cufftExecD2Z;
const auto& ifftExec = cufftExecZ2D;
#endif

#define __CUDAOP__ inline __device__ __host__

// No simpel operator overloading due to definition of real2.
__CUDAOP__ complex sum(complex a, complex b) {
#if FP_PRECISION == SINGLE
  return cuCaddf(a, b);
#elif FP_PRECISION == DOUBLE
  return cuCadd(a, b);
#endif
}

__CUDAOP__ complex prod(complex a, complex b) {
#if FP_PRECISION == SINGLE
  return cuCmulf(a, b);
#elif FP_PRECISION == DOUBLE
  return cuCmul(a, b);
#endif
}

#ifdef MUMAXPLUS_V11
// Thin films: only one quotient, no origin arithmetic or z division.
// Use the contiguous three-plane layout expected by the batched R2C plan.
__global__ void k_pad_film(real* dst, int width, int cells, CuField src,
                           CuParameter msat) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells)
    return;
  const int y = i / width, x = i - y * width;
  const int3 s = src.system.grid.size();
  real3 m{0, 0, 0};
  if (x < s.x && y < s.y) {
    const int j = y * s.x + x;
    if (src.cellInGeometry(j)) {
      const real ms = msat.valueAt(j);
      const real3 u = src.vectorAt(j);
      m = {ms * u.x, ms * u.y, ms * u.z};
    }
  }
  dst[i] = m.x;
  dst[size_t(cells) + i] = m.y;
  dst[size_t(2) * cells + i] = m.z;
}

// Real tensor spectra use the leading block, complex spectra the trailing one.
template <bool Head>
__device__ inline int cropIndex(int i, int3 s, int3 p) {
  const int row = i / s.x;
  const int z = s.z == 1 ? 0 : row / s.y;
  const int y = row - z * s.y;
  const int x = i - row * s.x;
  return Head ? x + p.x * (y + p.y * z)
              : (x + (p.x - s.x)) + p.x *
                    ((y + (p.y - s.y)) + p.y * (z + (p.z - s.z)));
}

#ifdef MUMAXPLUS_V14
template <bool Head>
__device__ inline int cropIndex(int i, int3, VolumeIndex p) {
  static_assert(Head, "The volume layout only supports leading-block crops");
  return i + p.rowGap * p.row(i) + p.planeGap * p.layer(i);
}
#endif

#ifdef MUMAXPLUS_V15
template <bool Head>
__device__ inline int cropIndex(int i, int3, FilmIndex p) {
  static_assert(Head, "The film layout only supports leading-block crops");
  return i + p.gap * p.row(i);
}
#endif

// Crop the destination block, optionally adding directly to Heff.
// For accumulation, never write outside the geometry (same as k_addFields).
template <bool Add, bool Head, typename Shape>
__global__ void k_crop_field(CuField out, const real* src, Shape p, int cells) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!out.cellInGrid(i))
    return;
  if (!out.cellInGeometry(i)) {
    if (!Add)
      out.setVectorInCell(i, real3{0, 0, 0});
    return;
  }
  const int j = cropIndex<Head>(i, out.system.grid.size(), p);
  for (int c = 0; c < 3; ++c) {
    const real v = src[size_t(c) * cells + j];
    out.setValueInCell(i, c, Add ? out.valueAt(i, c) + v : v);
  }
}
#ifdef MUMAXPLUS_V13
// Each thread consumes its own partial field before replacing it with torque.
// No full Heff store/reload or extra torque buffer is needed.
template <bool Head, typename Shape>
__global__ void k_crop_llg(CuField out, const real* src, Shape p, int cells,
                           CuField m, CuParameter alpha, CuParameter gamma,
                           CuParameter frozenSpins) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!out.cellInGrid(i))
    return;
  if (!out.cellInGeometry(i) || frozenSpins.valueAt(i) != 0) {
    out.setVectorInCell(i, real3{0, 0, 0});
    return;
  }
  const int j = cropIndex<Head>(i, out.system.grid.size(), p);
  real3 h = out.vectorAt(i);
  h.x += src[j];
  h.y += src[size_t(cells) + j];
  h.z += src[size_t(2) * cells + j];
  out.setVectorInCell(i, spinops::llgTorque(
      m.vectorAt(i), h, alpha.valueAt(i), gamma.valueAt(i)));
}
#endif
#endif

__global__ void k_pad(CuField out, CuField in, CuParameter msat) {
  int outIdx = blockIdx.x * blockDim.x + threadIdx.x;

  Grid outgrid = out.system.grid;
  Grid ingrid = in.system.grid;

  if (outIdx >= outgrid.ncells())
    return;

  int3 outCoo = outgrid.index2coord(outIdx);
#ifdef MUMAXPLUS_V07
  // Padding can extend beyond the representable coordinates of the input.
  // Check relative coordinates before constructing a linear index.
  const int3 rel = outCoo - outgrid.origin();
  const int3 size = ingrid.size();
  const bool inside = rel.x < size.x && rel.y < size.y && rel.z < size.z;
  const int inIdx = inside ? rel.x + size.x * (rel.y + size.y * rel.z) : 0;
  if (inside && in.cellInGeometry(inIdx)) {
#else
  int3 inCoo = outCoo - outgrid.origin() + ingrid.origin();
  int inIdx = ingrid.coord2index(inCoo);
  if (in.cellInGeometry(inCoo)) {
#endif
    real Ms = msat.valueAt(inIdx);
    for (int c = 0; c < out.ncomp; c++)
      out.setValueInCell(outIdx, c, Ms * in.valueAt(inIdx, c));
  } else {
    for (int c = 0; c < out.ncomp; c++)
      out.setValueInCell(outIdx, c, 0.0);
  }
}

__global__ void k_unpad(CuField out, CuField in) {
  int outIdx = blockIdx.x * blockDim.x + threadIdx.x;

  // When outside the geometry of destiny field, set to zero and return
  // early
  if (!out.cellInGeometry(outIdx)) {
    if (out.cellInGrid(outIdx))
      out.setVectorInCell(outIdx, real3{0, 0, 0});
    return;
  }

  Grid outgrid = out.system.grid;
  Grid ingrid = in.system.grid;

  // Output coordinate relative to the origin of the output grid
  int3 outRelCoo = outgrid.index2coord(outIdx) - outgrid.origin();

  // Input coordinate relative to the origin of the input grid
  int3 inRelCoo = ingrid.size() - outgrid.size() + outRelCoo;

  int inIdx = ingrid.coord2index(inRelCoo + ingrid.origin());

  for (int c = 0; c < out.ncomp; c++) {
    out.setValueInCell(outIdx, c, in.valueAt(inIdx, c));
  }
}

static void checkCufftResult(cufftResult result) {
  if (result != CUFFT_SUCCESS)
    throw std::runtime_error("GPU FFT error in demag convolution, status " +
                             std::to_string(static_cast<int>(result)));
}

__global__ void k_apply_kernel_3d(complex* hx,
                                  complex* hy,
                                  complex* hz,
                                  complex* mx,
                                  complex* my,
                                  complex* mz,
                                  complex* kxx,
                                  complex* kyy,
                                  complex* kzz,
                                  complex* kxy,
                                  complex* kxz,
                                  complex* kyz,
                                  complex preFactor,
                                  int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  // Read before writing: the output aliases the input in V04.
  const complex x = mx[i], y = my[i], z = mz[i];
  hx[i] =
      prod(preFactor,
           (sum(sum(prod(kxx[i], x), prod(kxy[i], y)), prod(kxz[i], z))));
  hy[i] =
      prod(preFactor,
           (sum(sum(prod(kxy[i], x), prod(kyy[i], y)), prod(kyz[i], z))));
  hz[i] =
      prod(preFactor,
           (sum(sum(prod(kxz[i], x), prod(kyz[i], y)), prod(kzz[i], z))));
}

__global__ void k_apply_kernel_2d(complex* hx,
                                  complex* hy,
                                  complex* hz,
                                  complex* mx,
                                  complex* my,
                                  complex* mz,
                                  complex* kxx,
                                  complex* kyy,
                                  complex* kzz,
                                  complex* kxy,
                                  complex preFactor,
                                  int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  // Read before writing: the output aliases the input in V04.
  const complex x = mx[i], y = my[i], z = mz[i];
  hx[i] = prod(preFactor, (sum(prod(kxx[i], x), prod(kxy[i], y))));
  hy[i] = prod(preFactor, (sum(prod(kxy[i], x), prod(kyy[i], y))));
  hz[i] = prod(preFactor, prod(kzz[i], z));
}

static bool coplanar(Grid grid) {
  return grid.size().z == 1 && grid.origin().z == 0;
}

#ifdef MUMAXPLUS_V07
// Enumerate smooth even lengths rather than scanning a potentially huge gap.
// At most 1/12 extra per axis (less than 18% extra area). Preserve tiny odd
// lengths and fall back to the compact extent when there is no candidate.
static int smoothLength(int n) {
  if (n <= 5)
    return n;
  const long long limit = static_cast<long long>(n) + n / 12;
  long long best = limit + 1;
  for (long long a = 2; a < best; a *= 2)
    for (long long b = a; b < best; b *= 3)
      for (long long c = b; c < best; c *= 5)
        for (long long d = c; d < best; d *= 7)
          if (d >= n)
            best = d;
  return best <= limit && best <= INT_MAX ? static_cast<int>(best) : n;
}

static Grid fftGrid(Grid dst, Grid src) {
  const Grid compact = StrayFieldKernel::kernelGrid(dst, src);
  const char* mode = std::getenv("MUMAXPLUS_FFT_PADDING");
#if defined(MUMAXPLUS_V11) && defined(MUMAXPLUS_METAX)
  // Avoid Bluestein plans on the affected mcFFT versions. Explicit compact
  // remains available for diagnostics, and CUDA keeps its original default.
  if (!mode)
    mode = "smooth";
#endif
  if (!mode || std::strcmp(mode, "compact") == 0)
    return compact;
  if (std::strcmp(mode, "smooth") != 0)
    throw std::invalid_argument("MUMAXPLUS_FFT_PADDING must be compact or smooth");
  const int3 size = compact.size();
  if (size.z != 1)
    return compact;
  const int x = smoothLength(size.x), y = smoothLength(size.y);
  const int3 origin = compact.origin();
  const int dx = x - size.x, dy = y - size.y;
  if (x > INT_MAX / y || origin.x < INT_MIN + dx || origin.y < INT_MIN + dy)
    return compact;
  // k_unpad reads the last dst.size() cells. Shift only the leading margin
  // to preserve all physical displacements, including for offset layers.
  return Grid({x, y, 1}, {origin.x - dx, origin.y - dy, origin.z});
}

static int fftRank(int3 size) {
  const char* mode = std::getenv("MUMAXPLUS_FFT_RANK");
  if (!mode || std::strcmp(mode, "auto") == 0) {
#ifdef MUMAXPLUS_V11
    // Drop leading singleton axes, preserving the packed x axis.
    if (size.z == 1 && size.y == 1)
      return 1;
#endif
    return size.z == 1 ? 2 : 3;
  }
  if (std::strcmp(mode, "3") == 0)
    return 3;
  throw std::invalid_argument("MUMAXPLUS_FFT_RANK must be auto or 3");
}
#endif

template <typename T = complex>
static T* allocateSpectrum(size_t count) {
  void* ptr = nullptr;
  auto status = cudaMalloc(&ptr, count * sizeof(T));
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("FFT allocation failed: ") +
                             cudaGetErrorString(status));
  return static_cast<T*>(ptr);
}

#ifdef MUMAXPLUS_V16
#include "fftplan16.cuh"
#endif

#ifdef MUMAXPLUS_V13
#include "ffttune.cuh"
#endif
#ifdef MUMAXPLUS_V17
#include "fftsplit17.cuh"
#ifdef MUMAXPLUS_V21
#include "fftstepscope21.hpp"
#include "fftstep21.cuh"
#endif
#endif

#ifdef MUMAXPLUS_V11
namespace {
// Freeze policy and validate geometry at construction. Allocation is deferred:
// an exchange-only magnet must never enter the vendor FFT planner. The kernel
// can also be inspected without constructing plans or allocating spectra.
class DeferredFFT final : public StrayFieldExecutor {
 public:
  DeferredFFT(const Magnet* source, std::shared_ptr<const System> dest,
              int order, double eps, double radius)
      : StrayFieldExecutor(source, dest),
        grid_(fftGrid(dest->grid(), source->grid())),
        rank_(fftRank(grid_.size())),
        order_(order), eps_(eps), radius_(radius) {
    if (order < 3 || order > 12)
      throw std::invalid_argument("The order should be between 3 and 12.");
#ifdef MUMAXPLUS_V13
    tune_ = tuneEnabled(source->grid(), dest->grid(), order, eps, radius);
#ifdef MUMAXPLUS_V14
    if (tune_) {
      const char* mode = std::getenv("MUMAXPLUS_FFT_TUNE");
      full_ = mode && std::strcmp(mode, "full") == 0;
      scope_ = fftcache::directory();
    }
#endif
#endif
  }

  Method method() const override { return METHOD_FFT; }
  int order() const override { return order_; }
  double eps() const override { return eps_; }
  double switchingradius() const override { return radius_; }
  const StrayFieldKernel& kernel() const override {
    if (!kernel_) {
      kernel_ = std::make_unique<StrayFieldKernel>(
          grid_, magnet_->world(), order_, eps_, radius_);
    } else if (!kernel_->matchesBoundary()) {
      // Stand-alone Python StrayField objects are not registered with the
      // world. Drop spectra before recomputing the real-space kernel.
      plans_.reset();
      kernel_->compute();
    }
    return *kernel_;
  }
  Field exec() const override { return planned().exec(); }
  void accumulate(Field& out) const override { planned().accumulate(out); }
#ifdef MUMAXPLUS_V13
  bool tryFinishLlg(Field& out, const Ferromagnet* magnet) const override {
    return planned().tryFinishLlg(out, magnet);
  }
#ifdef MUMAXPLUS_V15
#ifdef MUMAXPLUS_V21
  void prepareStep21(const Ferromagnet* m, const std::function<void()>& step) const override {
    planned().prepareStep21(m, step);
  }
#endif
  bool tryUniformExchangeLlg(Field& out, const Ferromagnet* magnet) const override {
    return planned().tryUniformExchangeLlg(out, magnet);
  }
#if defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE
  bool tryFilmStep(const Ferromagnet* m, const ButcherTableau& b, real dt) const override {
    return planned().tryFilmStep(m, b, dt);
  }
#endif
#endif
#endif

 private:
  const StrayFieldFFTExecutor& planned() const {
#ifdef MUMAXPLUS_V13
    // Inspecting .kernel before first use pins its geometry without planning.
    if (!kernel_ && tune_ && magnet_->world()->pbcRepetitions() == int3{0, 0, 0})
#ifdef MUMAXPLUS_V14
      grid_ = tunedGrid(grid_, magnet_->grid().size(), full_, scope_);
#else
      grid_ = tunedGrid(grid_, magnet_->grid().size());
#endif
#endif
    const auto& current = kernel();
    if (!plans_)
      plans_ = std::make_unique<StrayFieldFFTExecutor>(magnet_, system_,
                                                       current, rank_);
    return *plans_;
  }
#ifdef MUMAXPLUS_V13
#ifdef MUMAXPLUS_V14
  bool full_ = false;
  std::string scope_;
#endif
  bool tune_;
  mutable Grid grid_;
#else
  const Grid grid_;
#endif
  const int rank_, order_;
  const double eps_, radius_;
  mutable std::unique_ptr<StrayFieldKernel> kernel_;
  mutable std::unique_ptr<StrayFieldFFTExecutor> plans_;
};
}  // namespace

std::unique_ptr<StrayFieldExecutor> makeDeferredFFT(
    const Magnet* source, std::shared_ptr<const System> dest, int order,
    double eps, double radius) {
  return std::make_unique<DeferredFFT>(source, dest, order, eps, radius);
}

StrayFieldFFTExecutor::StrayFieldFFTExecutor(
    const Magnet* magnet, std::shared_ptr<const System> system,
    const StrayFieldKernel& kernel, int rank)
    : StrayFieldExecutor(magnet, system), kernel_(kernel),
#else
StrayFieldFFTExecutor::StrayFieldFFTExecutor(const Magnet* magnet,
                                             std::shared_ptr<const System> system,
                                             int order,
                                             double eps,
                                             double switchingradius)
    : StrayFieldExecutor(magnet, system),
#ifdef MUMAXPLUS_V07
      kernel_(fftGrid(system->grid(), magnet_->grid()),
#else
      kernel_(system->grid(),
              magnet_->grid(),
#endif
              magnet->world(),
              order,
              eps,
              switchingradius),
#endif
#ifdef MUMAXPLUS_V04
      kfft(coplanar(kernel_.grid()) ? 4 : 6) {
#else
      kfft(6),
      mfft(3),
      hfft(3) {
#endif
  int3 size = kernel_.grid().size();
  fftSize = {size.x / 2 + 1, size.y, size.z};
  int ncells = fftSize.x * fftSize.y * fftSize.z;
#ifdef MUMAXPLUS_V04
  // The optional singleton z dimension affects transform rank only.
  // Noncoplanar sheets still need the xz and yz tensor components.
#ifndef MUMAXPLUS_V11
#ifdef MUMAXPLUS_V07
  const int rank = fftRank(size);
#else
  const int rank = 3;
#endif
#endif
  int fullDims[] = {size.z, size.y, size.x};
  int fullPacked[] = {size.z, size.y, fftSize.x};
  int* dims = fullDims + (3 - rank);
  int* packed = fullPacked + (3 - rank);
  const int cells = kernel_.grid().ncells();
#endif

  try {
#ifdef MUMAXPLUS_V12
    if (useRealTensor(kernel_, magnet_->grid(), system_->grid())) {
#ifdef MUMAXPLUS_V14
      volume_ = size.z > 1 && useVolumePath();
#ifdef MUMAXPLUS_V15
      const int3 s = magnet_->grid().size();
      if (rank == 2 && kfft.size() == 4 && s.x > 1 && s.y > 1 && s.z == 1) {
        const FilmMode mode = filmMode();
        film_ = mode != FilmOff;
        fuseFilm_ = mode == FilmAuto;
      }
#endif
#endif
#ifdef MUMAXPLUS_V17
      const bool supported = magnet_->asFM() && ((volume_ && rank == 3) || film_);
      // Reuse the same size class for setup, probe winner and ordinary calls.
      storageReals_ = fftsplit17::capacity(s, size, supported, cells, ncells);
#endif
      planTensor(rank, dims, packed, cells, ncells);
#ifdef MUMAXPLUS_V17
      // Selection touches the pair's shared spectrum and uses its full
      // multidimensional plans as a numerical reference.
      std::unique_lock<std::mutex> guard;
      if (planPair_) guard = std::unique_lock<std::mutex>(planPair_->submit);
      split_ = fftsplit17::select(s, size, supported, forwardPlan, backwardPlan,
                                 spectrum_, tensor_, planPair_.get(), storageReals_);
#ifdef MUMAXPLUS_V21
      const auto& splitInfo = fftsplit17::latest;
      forced21_ = splitInfo.requested != "auto";
      if (!forced21_ && split_ && split_->fused) {
        // Snapshot the policy that built the field plans, even if the
        // process changes its environment between the field and first step.
        const char* layout = std::getenv("MUMAXPLUS_FFT8");
        fixedEight21_ = layout && std::string(layout) == "legacy";
        blocked21_ = s.z == 8 && !fixedEight21_ && splitInfo.fft8Trials.size() != 2;
        stepDirectory21_ = fftroute19::directory();
        if (!stepDirectory21_.empty()) stepKey21_ = fftroute19::key(s,size);
      }
      fftstep21::clear();
#endif
#endif
      return;
    }
#endif
    for (auto& p : kfft)
      p = allocateSpectrum(ncells);
#ifdef MUMAXPLUS_V04
    spectrum_ = allocateSpectrum(size_t(3) * ncells);
#else
    for (auto buffers : {&mfft, &hfft})
      for (auto& p : *buffers)
        p = allocateSpectrum(ncells);
#endif
    // The real-space tensor has independent planes, even in V04.
#ifdef MUMAXPLUS_V07
    if (rank < 3)
      checkCufftResult(cufftPlanMany(&forwardPlan, rank, dims, dims, 1, cells,
                                    packed, 1, ncells, FFT, 1));
    else
#endif
      checkCufftResult(cufftPlan3d(&forwardPlan, size.z, size.y, size.x, FFT));
    forwardReady = true;
    checkCufftResult(cufftSetStream(forwardPlan, getCudaStream()));
    for (size_t comp = 0; comp < kfft.size(); ++comp)
      checkCufftResult(
          fftExec(forwardPlan, kernel_.field().device_ptr(comp), kfft.at(comp)));
#ifdef MUMAXPLUS_V04
    // Retire the one-off plan before allocating the persistent batch plans.
    synchronizeGpu();
    const auto destroyStatus = cufftDestroy(forwardPlan);
    forwardReady = false;
    checkCufftResult(destroyStatus);
    checkCufftResult(cufftPlanMany(&forwardPlan, rank, dims, dims, 1, cells,
                                  packed, 1, ncells, FFT, 3));
    forwardReady = true;
    checkCufftResult(cufftSetStream(forwardPlan, getCudaStream()));
    checkCufftResult(cufftPlanMany(&backwardPlan, rank, dims, packed, 1, ncells,
                                  dims, 1, cells, IFFT, 3));
#else
    checkCufftResult(cufftPlan3d(&backwardPlan, size.z, size.y, size.x, IFFT));
#endif
    backwardReady = true;
    checkCufftResult(cufftSetStream(backwardPlan, getCudaStream()));
  } catch (...) {
    releaseResources();
    throw;
  }
}

#ifdef MUMAXPLUS_V12
void StrayFieldFFTExecutor::planTensor(int rank, int* dims, int* packed,
                                       int cells, int ncells) {
  tensor_ = allocateSpectrum<real>(kfft.size() * size_t(ncells));
#ifdef MUMAXPLUS_V16
  planPair_ = fftplan16::acquire(rank, dims, packed, cells, ncells);
  std::unique_lock<std::mutex> submit;
  if (planPair_) {
    // Keep the whole setup on this stream contiguous, including both
    // kernel batches. Tensor coefficients remain private to this executor.
    submit = std::unique_lock<std::mutex>(planPair_->submit);
    forwardPlan = planPair_->forward;
    backwardPlan = planPair_->backward;
    spectrum_ = planPair_->spectrum;
  } else
#endif
  {
    spectrum_ = allocateSpectrum(size_t(3) * ncells);
    checkCufftResult(cufftPlanMany(&forwardPlan, rank, dims, dims, 1, cells,
                                  packed, 1, ncells, FFT, 3));
    forwardReady = true;
    checkCufftResult(cufftSetStream(forwardPlan, getCudaStream()));
    checkCufftResult(cufftPlanMany(&backwardPlan, rank, dims, packed, 1, ncells,
                                  dims, 1, cells, IFFT, 3));
    backwardReady = true;
    checkCufftResult(cufftSetStream(backwardPlan, getCudaStream()));
  }

  // Reuse both the three-plane plan and the steady-state workspace. All
  // operations are ordered on the same stream, including subsequent reuse.
#ifdef MUMAXPLUS_V17
  GpuBuffer<real> storage(storageReals_);
#else
  GpuBuffer<real> storage(size_t(3) * cells);
#endif
  const int3 shape = magnet_->grid().size();
  const auto k = kernel_.field().cu();
  const real scale = -MU0 / cells;
  const complex* batch = spectrum_;
  cudaLaunch(cells, k_pack_lags<3>, storage.get(), k, shape, cells, 0);
  checkCufftResult(fftExec(forwardPlan, storage.get(), spectrum_));
#ifdef MUMAXPLUS_V14
  if (volume_) {
    auto* pairs = reinterpret_cast<VolumePair*>(tensor_);
    cudaLaunch(ncells, k_store_volume<false>, pairs, batch, ncells, scale);
    cudaLaunch(cells, k_pack_lags<3>, storage.get(), k, shape, cells, 3);
    checkCufftResult(fftExec(forwardPlan, storage.get(), spectrum_));
    cudaLaunch(ncells, k_store_volume<true>, pairs, batch, ncells, scale);
    return;
  }
#endif
#ifdef MUMAXPLUS_V15
  if (film_) {
    auto* pairs = reinterpret_cast<VolumePair*>(tensor_);
    cudaLaunch(ncells, k_store_sheet<false>, pairs, batch, ncells, scale);
    cudaLaunch(cells, k_pack_lags<1>, storage.get(), k, shape, cells, 3);
    checkCufftResult(fftExec(forwardPlan, storage.get(), spectrum_));
    cudaLaunch(ncells, k_store_sheet<true>, pairs, batch, ncells, scale);
    return;
  }
#endif
  cudaLaunch(ncells, k_store_tensor<3>, tensor_, batch, ncells, scale);
  real* offDiagonal = tensor_ + size_t(3) * ncells;
  if (kfft.size() == 4) {
    cudaLaunch(cells, k_pack_lags<1>, storage.get(), k, shape, cells, 3);
    checkCufftResult(fftExec(forwardPlan, storage.get(), spectrum_));
    cudaLaunch(ncells, k_store_tensor<1>, offDiagonal, batch, ncells, scale);
  } else {
    cudaLaunch(cells, k_pack_lags<3>, storage.get(), k, shape, cells, 3);
    checkCufftResult(fftExec(forwardPlan, storage.get(), spectrum_));
    cudaLaunch(ncells, k_store_tensor<3>, offDiagonal, batch, ncells, scale);
  }
}
#endif

StrayFieldFFTExecutor::~StrayFieldFFTExecutor() {
  releaseResources();
}

void StrayFieldFFTExecutor::releaseResources() noexcept {
#ifdef MUMAXPLUS_OPTIMIZED
  synchronizeGpu();
#endif
#ifdef MUMAXPLUS_V18
  // Inner plans may refer to the native pair's area.
#ifdef MUMAXPLUS_V21
  stepPlan21_.reset();
#endif
  split_.reset();
#endif
#ifdef MUMAXPLUS_V16
  if (planPair_) {
    // The pair owns both handles and the three-plane spectrum.
    spectrum_ = nullptr;
    planPair_.reset();
  }
#endif
  if (backwardReady)
    cufftDestroy(backwardPlan);
  if (forwardReady)
    cufftDestroy(forwardPlan);
#ifdef MUMAXPLUS_V12
  if (tensor_)
    cudaFree(tensor_);
#endif
  for (auto p : kfft)
    if (p)
      cudaFree(p);
#ifdef MUMAXPLUS_V04
  if (spectrum_)
    cudaFree(spectrum_);
#else
  for (auto buffers : {&mfft, &hfft})
    for (auto p : *buffers)
      if (p)
        cudaFree(p);
#endif
}

Field StrayFieldFFTExecutor::exec() const {
#ifdef MUMAXPLUS_V11
  Field out(system_, 3);
  transform(out, false);
  return out;
}

void StrayFieldFFTExecutor::accumulate(Field& out) const {
  transform(out, true);
}

#ifdef MUMAXPLUS_V13
bool StrayFieldFFTExecutor::tryFinishLlg(Field& out, const Ferromagnet* magnet) const {
  transform(out, true, magnet);
  return true;
}

#ifdef MUMAXPLUS_V15
// Merge the six-neighbor stencil, bias, demag crop and LLG into a
// single write, without constructing a temporary exchange field. The
// magnetization is immutable throughout the RHS evaluation.
static __global__ void k_volume_llg(CuField out, const real* __restrict__ src,
                                    VolumeIndex index, int cells, CuField m, int n,
                                    real3 w, real msat, real3 bias, real alpha, real gamma) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const int row = index.row(i), layer = index.layer(i);
  const int nx = index.width, xy = index.plane;
  const int j = i + index.rowGap * row + index.planeGap * layer;
  const real3 center = m.vectorAt(i);
  const real3 sum = volumeExchangeSum(m, center, i, i-row*nx, i-layer*xy, nx, xy, n, w);
  real3 h = sum / msat + bias;
  h.x += src[j];
  h.y += src[size_t(cells) + j];
  h.z += src[size_t(2) * cells + j];
  out.setVectorInCell(i, spinops::llgTorque(center, h, alpha, gamma));
}

#ifdef MUMAXPLUS_V21
static __global__ void k_volume_step21(CuField out, const real* __restrict__ src,
                                    VolumeIndex index, int cells, FilmStage20 stage, int n,
                                    real3 w, real msat, real3 bias, real alpha, real gamma) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const auto m = stage.spin;
  const int row = index.row(i), layer = index.layer(i);
  const int nx = index.width, xy = index.plane;
  const int j = i + index.rowGap * row + index.planeGap * layer;
  const real3 center = m.vectorAt(i);
  const real3 sum = volumeExchangeSum(m, center, i, i-row*nx, i-layer*xy, nx, xy, n, w);
  real3 h = sum / msat + bias;
  h.x += src[j];
  h.y += src[size_t(cells) + j];
  h.z += src[size_t(2) * cells + j];
  const real3 d = spinops::llgTorque(center, h, alpha, gamma);
  if (stage.save)
    out.setVectorInCell(i, d);
  real3 v = stage.prior.accumulate(i, stage.initial.vectorAt(i));
  v.x += RKTerms::product(stage.weight, d.x);
  v.y += RKTerms::product(stage.weight, d.y);
  v.z += RKTerms::product(stage.weight, d.z);
  real norm2 = 0;
  norm2 += v.x * v.x;
  norm2 += v.y * v.y;
  norm2 += v.z * v.z;
  stage.next.setVectorInCell(i, rsqrt(norm2) * v);
}

#endif

bool StrayFieldFFTExecutor::tryUniformExchangeLlg(Field& out, const Ferromagnet* magnet) const {
  if (!fuseFilm_ && !volume_)
    return false;
  transform(out, true, magnet, true);
  return true;
}

#if defined(MUMAXPLUS_V21) || (defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE)
#ifdef MUMAXPLUS_V21
#if FP_PRECISION == SINGLE
bool StrayFieldFFTExecutor::tryFilmStep(const Ferromagnet* magnet,
                                       const ButcherTableau& tableau, real dt) const {
  return fuseFilm_ && advanceStatic21(magnet,tableau,dt);
}
#endif
bool StrayFieldFFTExecutor::advanceStatic21(const Ferromagnet* magnet,
                                           const ButcherTableau& tableau, real dt) const {
#else
bool StrayFieldFFTExecutor::tryFilmStep(const Ferromagnet* magnet,
                                       const ButcherTableau& tableau, real dt) const {
  if (!fuseFilm_) return false;
#endif
  if (tableau.rkMatrix != ButcherTableau::DormandPrince.rkMatrix)
    return false;
  // Fixed Dormand-Prince: row 6 is the accepted solution, no k6 needed.
  // The original state remains immutable until the very last kernel.
  // Two alternating scratch states isolate all neighbour reads. Five
  // derivatives suffice because k5 is consumed directly at the endpoint.
  const Field& initial = magnet->magnetization()->field();
  Field a(system_, 3), b(system_, 3);
  std::array<Field, 5> k;
  for (auto& field : k)
    field = Field(system_, 3);
  for (int i = 0; i < 6; ++i) {
    const auto& row = tableau.rkMatrix[i+1];
    RKTerms prior{};
    for (int j = 0; j < i; ++j) {
      if (row[j] != 0)
        prior.terms[prior.count++] = {dt * row[j], k[j].device_ptr(0),
                                      k[j].device_ptr(1), k[j].device_ptr(2)};
    }
    const Field& spin = i == 0 ? initial : (i % 2 ? a : b);
    const Field& next = i == 5 ? initial : (i % 2 ? b : a);
    FilmStage20 stage{spin.cu(), initial.cu(), next.cu(), prior, dt * row[i], i < 5};
    // On the final stage no derivative is stored. k1 is omitted by row 6.
    transform(k[i < 5 ? i : 1], true, magnet, true, &stage);
  }
  if (fuseFilm_) ++fftprofile::filmSteps;
  return true;
}

void StrayFieldFFTExecutor::transform(Field& out, bool add, const Ferromagnet* llg,
                                      bool exchange, const FilmStage20* stage) const {
#else
void StrayFieldFFTExecutor::transform(Field& out, bool add,
                                      const Ferromagnet* llg, bool exchange) const {
#endif
#else
void StrayFieldFFTExecutor::transform(Field& out, bool add,
                                      const Ferromagnet* llg) const {
#endif
#else
void StrayFieldFFTExecutor::transform(Field& out, bool add) const {
#endif
#endif
  const int ncells = fftSize.x * fftSize.y * fftSize.z;
#ifdef MUMAXPLUS_V17
  // A split real batch contains only occupied outer planes. k_pad_* and
  // the leading crop kernels both take this compact component distance.
  const int cells = split_ ? split_->cells : kernel_.grid().ncells();
  GpuBuffer<real> storage(storageReals_ ? storageReals_ : size_t(3)*cells);
#else
  const int cells = kernel_.grid().ncells();
#ifdef MUMAXPLUS_V04
  // Borrow contiguous temporary storage from the same-stream memory pool.
  GpuBuffer<real> storage(size_t(3) * cells);
#endif
#endif
#ifdef MUMAXPLUS_V04
  CuField padded(kernel_.kernelSystem()->cu(), storage.get(), cells);
  const std::array<complex*, 3> mfft{
      spectrum_, spectrum_ + ncells, spectrum_ + size_t(2) * ncells};
  const auto& hfft = mfft;
#else
  auto kernelSystem = std::make_shared<System>(magnet_->world(), kernel_.grid());
  Field mpad(kernelSystem, 3);
  auto padded = mpad.cu();
#endif
#ifdef MUMAXPLUS_V15
  fftprofile::Call profile(kernel_, llg ? "llg" : add ? "add" : "field", exchange);
#endif
  if (const Ferromagnet* mag = magnet_->asFM()) {
#if defined(MUMAXPLUS_V21) || (defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE)
    auto m = stage ? stage->spin : mag->magnetization()->field().cu();
#else
    auto m = mag->magnetization()->field().cu();
#endif
    auto ms = mag->msat.cu();
#ifdef MUMAXPLUS_V15
    if (film_) {
      const int width = kernel_.grid().size().x;
      cudaLaunch(cells, k_pad_sheet, storage.get(), cells,
                 filmIndex(width, width - mag->grid().size().x), m, ms);
    } else
#endif
#ifdef MUMAXPLUS_V14
    if (volume_)
      cudaLaunch(cells, k_pad_volume, storage.get(), cells,
                 volumeIndex(mag->grid().size(), kernel_.grid().size(), true), m, ms);
    else
#endif
#ifdef MUMAXPLUS_V11
    if (fftSize.z == 1)
      cudaLaunch(cells, k_pad_film, storage.get(), kernel_.grid().size().x,
                 cells, m, ms);
    else
#endif
      cudaLaunch(cells, k_pad, padded, m, ms);
  } else {
    auto hostmag = evalHMFullMag(magnet_->asHost());
    auto ms = Parameter(magnet_->system(), 1.0);
    cudaLaunch(cells, k_pad, padded, hostmag.cu(), ms.cu());
  }

#ifdef MUMAXPLUS_V15
  profile.mark();
#endif
#ifdef MUMAXPLUS_V04
#ifdef MUMAXPLUS_V16
  // Serialize the submissions that use shared scratch. Padding and
  // cropping use private data and may run reentrant material callbacks.
  std::unique_lock<std::mutex> submit;
  if (planPair_)
    submit = std::unique_lock<std::mutex>(planPair_->submit);
#endif
#ifdef MUMAXPLUS_V17
  if (split_) {
#ifdef MUMAXPLUS_V21
    // Keep independently measured field plans intact, including during trials.
    const bool selected = exchange && llg && stepPlan21_ &&
                          fftstep21::Scope::active && fftstep21::Scope::active->owner == llg;
    const auto& plan = selected ? stepPlan21_ : split_;
    plan->run(storage.get(), spectrum_, reinterpret_cast<const VolumePair*>(tensor_),
              &profile, selected ? stepLayout21_ : -1);
#else
    split_->run(storage.get(), spectrum_, reinterpret_cast<const VolumePair*>(tensor_), &profile);
#endif
  } else {
#endif
  checkCufftResult(fftExec(forwardPlan, storage.get(), spectrum_));
#else
  for (int comp = 0; comp < 3; comp++)
    checkCufftResult(fftExec(forwardPlan, mpad.device_ptr(comp), mfft.at(comp)));
#endif
#ifdef MUMAXPLUS_V15
  profile.mark();
#endif
  complex preFactor{-MU0 / cells, 0};
#ifdef MUMAXPLUS_V12
  if (tensor_) {
    const real* matrix = tensor_;
#ifdef MUMAXPLUS_V15
    if (film_)
      cudaLaunch(ncells, k_apply_sheet, spectrum_,
                 reinterpret_cast<const VolumePair*>(matrix), ncells);
    else
#endif
#ifdef MUMAXPLUS_V14
    if (volume_)
      cudaLaunch(ncells, k_apply_volume, spectrum_,
                 reinterpret_cast<const VolumePair*>(matrix), ncells);
    else
#endif
    if (kfft.size() == 4)
      cudaLaunch(ncells, k_apply_tensor<false>, spectrum_, matrix, ncells);
    else
      cudaLaunch(ncells, k_apply_tensor<true>, spectrum_, matrix, ncells);
  } else
#endif
  if (coplanar(kernel_.grid())) {
    // if the h field and m field are two dimensional AND are in the same plane
    // (kernel grid origin at z=0) then the kernel matrix has only 4 relevant
    // components and a more efficient cuda kernel can be used:
    cudaLaunch(ncells, k_apply_kernel_2d, hfft.at(0), hfft.at(1), hfft.at(2),
               mfft.at(0), mfft.at(1), mfft.at(2), kfft.at(0), kfft.at(1), kfft.at(2),
               kfft.at(3), preFactor, ncells);
  } else {
    cudaLaunch(ncells, k_apply_kernel_3d, hfft.at(0), hfft.at(1), hfft.at(2),
               mfft.at(0), mfft.at(1), mfft.at(2), kfft.at(0), kfft.at(1), kfft.at(2),
               kfft.at(3), kfft.at(4), kfft.at(5), preFactor, ncells);
  }

#ifdef MUMAXPLUS_V15
  profile.mark();
#endif
#ifdef MUMAXPLUS_V04
  checkCufftResult(ifftExec(backwardPlan, spectrum_, storage.get()));
#ifdef MUMAXPLUS_V17
  }
#endif
#ifdef MUMAXPLUS_V16
  if (submit.owns_lock())
    submit.unlock();  // Same-stream ordering, no device synchronization.
#endif
#else
  for (int comp = 0; comp < 3; comp++)
    checkCufftResult(ifftExec(backwardPlan, hfft.at(comp), mpad.device_ptr(comp)));
#endif

#ifdef MUMAXPLUS_V15
  profile.mark();
#endif
#ifdef MUMAXPLUS_V11
  const int n = out.grid().ncells();
  const int3 shape = kernel_.grid().size();
  const real* result = storage.get();
#ifdef MUMAXPLUS_V13
  if (llg) {
    auto m = llg->magnetization()->field().cu();
#ifdef MUMAXPLUS_V15
    if (exchange) {
      const int nx = out.grid().size().x;
      const real3 c = llg->cellsize();
      const real twiceA = 2 * llg->aex.getUniformValue();
      const real wx = twiceA * (1 / (c.x * c.x));
      const real wy = twiceA * (1 / (c.y * c.y));
      if (volume_) {
        const real wz = twiceA * (1 / (c.z * c.z));
#ifdef MUMAXPLUS_V21
        if (stage) {
          cudaLaunch(n, k_volume_step21, out.cu(), result, volumeIndex(out.grid().size(), shape, false),
                     cells, *stage, n, real3{wx, wy, wz}, llg->msat.getUniformValue(),
                     llg->mumaxWorld()->biasMagneticField, llg->alpha.getUniformValue(),
                     llg->gamma.getUniformValue());
          return;
        }
#endif
        cudaLaunch(n, k_volume_llg, out.cu(), result, volumeIndex(out.grid().size(), shape, false),
                   cells, m, n, real3{wx, wy, wz}, llg->msat.getUniformValue(),
                   llg->mumaxWorld()->biasMagneticField, llg->alpha.getUniformValue(),
                   llg->gamma.getUniformValue());
        return;
      }
#if defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE
      if (stage) {
        cudaLaunch(n, k_filmStep20, out.cu(), result, filmIndex(nx, shape.x - nx),
                   cells, *stage, n, wx, wy, llg->msat.getUniformValue(),
                   llg->mumaxWorld()->biasMagneticField, llg->alpha.getUniformValue(),
                   llg->gamma.getUniformValue());
        return;
      }
#endif
      cudaLaunch(n, k_sheet_llg, out.cu(), result, filmIndex(nx, shape.x - nx),
                 cells, m, n, wx, wy, llg->msat.getUniformValue(),
                 llg->mumaxWorld()->biasMagneticField, llg->alpha.getUniformValue(),
                 llg->gamma.getUniformValue());
      return;
    }
#endif
    auto alpha = llg->alpha.cu();
    auto gamma = llg->gamma.cu();
    auto frozenSpins = llg->frozenSpins.cu();
#ifdef MUMAXPLUS_V15
    if (film_) {
      const int nx = out.grid().size().x;
      cudaLaunch(n, k_crop_llg<true, FilmIndex>, out.cu(), result,
                 filmIndex(nx, shape.x - nx), cells, m, alpha, gamma, frozenSpins);
    } else
#endif
#ifdef MUMAXPLUS_V14
    if (volume_)
      cudaLaunch(n, k_crop_llg<true, VolumeIndex>, out.cu(), result,
                 volumeIndex(out.grid().size(), shape, false), cells, m,
                 alpha, gamma, frozenSpins);
    else
#endif
    if (tensor_)
      cudaLaunch(n, k_crop_llg<true, int3>, out.cu(), result, shape, cells, m,
                 alpha, gamma, frozenSpins);
    else
      cudaLaunch(n, k_crop_llg<false, int3>, out.cu(), result, shape, cells, m,
                 alpha, gamma, frozenSpins);
    return;
  }
#endif
#ifdef MUMAXPLUS_V12
  if (tensor_) {
#ifdef MUMAXPLUS_V15
    if (film_) {
      const int nx = out.grid().size().x;
      const auto index = filmIndex(nx, shape.x - nx);
      if (add)
        cudaLaunch(n, k_crop_field<true, true, FilmIndex>, out.cu(), result, index, cells);
      else
        cudaLaunch(n, k_crop_field<false, true, FilmIndex>, out.cu(), result, index, cells);
      return;
    }
#endif
#ifdef MUMAXPLUS_V14
    if (volume_) {
      const auto index = volumeIndex(out.grid().size(), shape, false);
      if (add)
        cudaLaunch(n, k_crop_field<true, true, VolumeIndex>, out.cu(),
                   result, index, cells);
      else
        cudaLaunch(n, k_crop_field<false, true, VolumeIndex>, out.cu(),
                   result, index, cells);
      return;
    }
#endif
    if (add)
      cudaLaunch(n, k_crop_field<true, true, int3>, out.cu(), result, shape, cells);
    else
      cudaLaunch(n, k_crop_field<false, true, int3>, out.cu(), result, shape, cells);
    return;
  }
#endif
  if (add)
    cudaLaunch(n, k_crop_field<true, false, int3>, out.cu(), result, shape, cells);
  else
    cudaLaunch(n, k_crop_field<false, false, int3>, out.cu(), result, shape, cells);
#else
  Field h(system_, 3);
  cudaLaunch(h.grid().ncells(), k_unpad, h.cu(), padded);
  return h;
#endif
}
