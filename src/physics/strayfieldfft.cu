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

static int fftRank(int nz) {
  const char* mode = std::getenv("MUMAXPLUS_FFT_RANK");
  if (!mode || std::strcmp(mode, "auto") == 0)
    return nz == 1 ? 2 : 3;
  if (std::strcmp(mode, "3") == 0)
    return 3;
  throw std::invalid_argument("MUMAXPLUS_FFT_RANK must be auto or 3");
}
#endif

static complex* allocateSpectrum(size_t count) {
  void* ptr = nullptr;
  auto status = cudaMalloc(&ptr, count * sizeof(complex));
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("FFT allocation failed: ") +
                             cudaGetErrorString(status));
  return static_cast<complex*>(ptr);
}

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
#ifdef MUMAXPLUS_V07
  const int rank = fftRank(size.z);
#else
  const int rank = 3;
#endif
  int fullDims[] = {size.z, size.y, size.x};
  int fullPacked[] = {size.z, size.y, fftSize.x};
  int* dims = fullDims + (3 - rank);
  int* packed = fullPacked + (3 - rank);
  const int cells = kernel_.grid().ncells();
#endif

  try {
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
    if (rank == 2)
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

StrayFieldFFTExecutor::~StrayFieldFFTExecutor() {
  releaseResources();
}

void StrayFieldFFTExecutor::releaseResources() noexcept {
#ifdef MUMAXPLUS_OPTIMIZED
  synchronizeGpu();
#endif
  if (backwardReady)
    cufftDestroy(backwardPlan);
  if (forwardReady)
    cufftDestroy(forwardPlan);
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
  const int ncells = fftSize.x * fftSize.y * fftSize.z;
  const int cells = kernel_.grid().ncells();
#ifdef MUMAXPLUS_V04
  // Borrow contiguous temporary storage from the same-stream memory pool.
  GpuBuffer<real> storage(size_t(3) * cells);
  CuField padded(kernel_.kernelSystem()->cu(), storage.get(), cells);
  const std::array<complex*, 3> mfft{
      spectrum_, spectrum_ + ncells, spectrum_ + size_t(2) * ncells};
  const auto& hfft = mfft;
#else
  auto kernelSystem = std::make_shared<System>(magnet_->world(), kernel_.grid());
  Field mpad(kernelSystem, 3);
  auto padded = mpad.cu();
#endif
  if (const Ferromagnet* mag = magnet_->asFM()) {
    auto m = mag->magnetization()->field().cu();
    auto ms = mag->msat.cu();
    cudaLaunch(cells, k_pad, padded, m, ms);
  } else {
    auto hostmag = evalHMFullMag(magnet_->asHost());
    auto ms = Parameter(magnet_->system(), 1.0);
    cudaLaunch(cells, k_pad, padded, hostmag.cu(), ms.cu());
  }

#ifdef MUMAXPLUS_V04
  checkCufftResult(fftExec(forwardPlan, storage.get(), spectrum_));
#else
  for (int comp = 0; comp < 3; comp++)
    checkCufftResult(fftExec(forwardPlan, mpad.device_ptr(comp), mfft.at(comp)));
#endif
  complex preFactor{-MU0 / cells, 0};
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

#ifdef MUMAXPLUS_V04
  checkCufftResult(ifftExec(backwardPlan, spectrum_, storage.get()));
#else
  for (int comp = 0; comp < 3; comp++)
    checkCufftResult(ifftExec(backwardPlan, hfft.at(comp), mpad.device_ptr(comp)));
#endif

  // unpad
  Field h(system_, 3);
  cudaLaunch(h.grid().ncells(), k_unpad, h.cu(), padded);
  return h;
}
