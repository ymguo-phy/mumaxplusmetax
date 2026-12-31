#include <stdexcept>

#include "cudaerror.hpp"
#include "cudalaunch.hpp"
#include "cudastream.hpp"
#include "datatypes.hpp"
#include "field.hpp"
#include "gpubuffer.hpp"
#include "reduce.hpp"
#ifdef MUMAXPLUS_V05
#include "rkfusion.hpp"
#endif

namespace {

#ifdef MUMAXPLUS_OPTIMIZED
// Keep small grids on the original one-block path. Cap partials at one
// block so the second pass needs only one load per thread, even on huge grids.
constexpr int twoPassThreshold = 4096;
constexpr unsigned int cellsPerBlock = 4 * BLOCKDIM;

unsigned int partialCount(unsigned int n) {
  const unsigned int requested = (n + cellsPerBlock - 1) / cellsPerBlock;
  return requested < BLOCKDIM ? requested : BLOCKDIM;
}
#endif

enum class Reduction { MaxAbs, MaxNorm, Average, Dot };

#ifdef MUMAXPLUS_V09
// Native MACA shuffles take a 64-bit mask. CUDA provides a 32-lane reference.
#ifdef MUMAXPLUS_METAX
constexpr int waveWidth = 64;
constexpr unsigned long long waveMask = ~0ULL;
#else
constexpr int waveWidth = 32;
constexpr unsigned int waveMask = ~0U;
#endif
constexpr int maxScratchSize = BLOCKDIM / waveWidth;
static_assert(BLOCKDIM % waveWidth == 0 && maxScratchSize <= waveWidth,
              "Maximum reduction requires full waves and one final wave");

// Every lane executes each shuffle. Only lane zero consumes the final maximum.
// The input scan starts at zero and rejects NaNs with the same comparison.
template <int count>
__device__ inline real waveMaximum(real value) {
#pragma unroll
  for (int step = count / 2; step > 0; step >>= 1) {
    const real other = __shfl_down_sync(waveMask, value, step, waveWidth);
    if (other > value)
      value = other;
  }
  return value;
}
#else
constexpr int maxScratchSize = BLOCKDIM;
#endif

template <Reduction op>
constexpr int scratchSize = (op == Reduction::MaxAbs || op == Reduction::MaxNorm)
                                ? maxScratchSize
                                : BLOCKDIM;

template <Reduction op>
__device__ inline real reduceBlock(real value, real* shared) {
  const unsigned int tid = threadIdx.x;
#ifdef MUMAXPLUS_V09
  if (op == Reduction::MaxAbs || op == Reduction::MaxNorm) {
    value = waveMaximum<waveWidth>(value);
    if (tid % waveWidth == 0)
      shared[tid / waveWidth] = value;
    __syncthreads();
    if (tid < waveWidth) {
      const real partial = tid < maxScratchSize ? shared[tid] : real(0);
      return waveMaximum<maxScratchSize>(partial);
    }
    return real(0);
  }
#endif
  shared[tid] = value;
  __syncthreads();
  for (unsigned int step = BLOCKDIM / 2; step > 0; step >>= 1) {
    if (tid < step) {
      const real other = shared[tid + step];
      if (op == Reduction::MaxAbs || op == Reduction::MaxNorm) {
        if (other > shared[tid])
          shared[tid] = other;
      } else {
        shared[tid] += other;
      }
    }
    __syncthreads();
  }
  return shared[0];
}

#ifdef MUMAXPLUS_OPTIMIZED
template <Reduction op>
__global__ void k_fieldPartials(real* partials, CuField f, int comp, CuField g,
                                unsigned int blocksPerComponent) {
  __shared__ real scratch[scratchSize<op>];
  const unsigned int ncells = f.system.grid.ncells();
  unsigned int tile = blockIdx.x;
  if (op == Reduction::Average) {
    comp += tile / blocksPerComponent;
    tile %= blocksPerComponent;
  }
  const unsigned int stride = blockDim.x * blocksPerComponent;
  real value = 0;
  for (unsigned int i = tile * blockDim.x + threadIdx.x; i < ncells;
       i += stride) {
    if (!f.cellInGeometry(i))
      continue;
    if (op == Reduction::MaxNorm) {
      // norm(v) = sqrt(dot(v,v)). Take the root once, after the final max.
      const real3 v = f.vectorAt(i);
      const real squared = dot(v, v);
      if (squared > value)
        value = squared;
    } else if (op == Reduction::MaxAbs) {
      for (int c = 0; c < f.ncomp; ++c) {
        const real magnitude = abs(f.valueAt(i, c));
        if (magnitude > value)
          value = magnitude;
      }
    } else if (op == Reduction::Average) {
      value += f.valueAt(i, comp);
    } else {
      for (int c = 0; c < f.ncomp; ++c)
        value += f.valueAt(i, c) * g.valueAt(i, c);
    }
  }
  // Inactive lanes contribute zero and still participate in every barrier.
  const real partial = reduceBlock<op>(value, scratch);
  if (threadIdx.x == 0)
    partials[blockIdx.x] = partial;
}

template <Reduction op>
__global__ void k_finishReduction(const real* partials, unsigned int count,
                                  int cellsInGeo, real* output) {
  __shared__ real scratch[scratchSize<op>];
  const unsigned int index = blockIdx.x * count + threadIdx.x;
  const real value = threadIdx.x < count ? partials[index] : real(0);
  real result = reduceBlock<op>(value, scratch);
  if (threadIdx.x == 0) {
    if (op == Reduction::MaxNorm)
      result = sqrt(result);
    if (op == Reduction::Average)
      result /= cellsInGeo;
    // Only the single-block scalar case aliases the input after the barrier.
    output[blockIdx.x] = result;
  }
}

template <Reduction op>
real reduceLargeField(const Field& field, int comp = 0, const Field* other = nullptr) {
  const CuField f = field.cu();
  const unsigned int blocks = partialCount(f.system.grid.ncells());
  const int cellsInGeo = op == Reduction::Average ? field.system()->cellsInGeo() : 1;
  GpuBuffer<real> partials(blocks);
  cudaLaunchBlocks(blocks, k_fieldPartials<op>, partials.get(), f, comp,
                   other ? other->cu() : f, blocks);
  cudaLaunchReductionKernel(k_finishReduction<op>,
                            static_cast<const real*>(partials.get()), blocks,
                            cellsInGeo, partials.get());
  real result;
  checkCudaError(gpuCopy(&result, partials.get(), sizeof(real),
                                 cudaMemcpyDeviceToHost, getCudaStream()));
  return result;
}

#endif
}  // namespace

#ifdef MUMAXPLUS_V05
// Accumulate the embedded error directly in registers and reduce the norm.
// No zero fill, intermediate error field, or extra read of that field.
__global__ void k_rkErrorPartials(real* partials, CuSystem system, RKTerms terms,
                                  unsigned int blocks) {
  __shared__ real scratch[maxScratchSize];
  const unsigned int n = system.grid.ncells();
  real maximum = 0;
  for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += blockDim.x * blocks) {
    if (!system.inGeometry(i))
      continue;
    const real3 v = terms.accumulate(i, real3{0, 0, 0});
    const real value = blocks == 1 ? norm(v) : dot(v, v);
    if (value > maximum)
      maximum = value;
  }
  // Out-of-grid and masked lanes must participate in all barriers.
  const real partial = reduceBlock<Reduction::MaxNorm>(maximum, scratch);
  if (threadIdx.x == 0)
    partials[blockIdx.x] = partial;
}

real maxRKError(CuSystem system, const RKTerms& terms) {
  const int n = system.grid.ncells();
  const unsigned int blocks = n < twoPassThreshold ? 1 : partialCount(n);
  GpuBuffer<real> partials(blocks);
  cudaLaunchBlocks(blocks, k_rkErrorPartials, partials.get(), system, terms, blocks);
  if (blocks > 1)
    cudaLaunchReductionKernel(k_finishReduction<Reduction::MaxNorm>,
                              static_cast<const real*>(partials.get()), blocks,
                              1, partials.get());
  real result;
  checkCudaError(gpuCopy(&result, partials.get(), sizeof(real),
                         cudaMemcpyDeviceToHost, getCudaStream()));
  return result;
}
#endif

__global__ void k_maxAbsValue(real* result, CuField f) {
  // Reduce to a block
  __shared__ real sdata[maxScratchSize];
  int ncells = f.system.grid.ncells();
  int tid = threadIdx.x;
  real threadValue = 0.0;
  for (int i = tid; i < ncells; i += BLOCKDIM) {
    if (!f.cellInGeometry(i))
      continue;
    for (int c = 0; c < f.ncomp; c++) {
      real value = abs(f.valueAt(i, c));
      threadValue = value > threadValue ? value : threadValue;
    }
  }
  const real maximum = reduceBlock<Reduction::MaxAbs>(threadValue, sdata);
  if (tid == 0)
    *result = maximum;
}

real maxAbsValue(const Field& f) {
#ifdef MUMAXPLUS_OPTIMIZED
  if (f.grid().ncells() >= twoPassThreshold)
    return reduceLargeField<Reduction::MaxAbs>(f);
#endif
  GpuBuffer<real> d_result(1);
  cudaLaunchReductionKernel(k_maxAbsValue, d_result.get(), f.cu());

  // copy the result to the host and return
  real result;
  checkCudaError(gpuCopy(&result, d_result.get(), 1 * sizeof(real),
                                 cudaMemcpyDeviceToHost, getCudaStream()));
  return result;
}

__global__ void k_maxVecNorm(real* result, CuField f) {
  // Reduce to a block
  __shared__ real sdata[maxScratchSize];
  int ncells = f.system.grid.ncells();
  int tid = threadIdx.x;
  real threadValue = 0.0;
  for (int i = tid; i < ncells; i += BLOCKDIM) {
    if (!f.cellInGeometry(i))
      continue;

    real3 cellVec = f.vectorAt(i);
    real cellNorm = norm(cellVec);
    if (cellNorm > threadValue)
      threadValue = cellNorm;
  }
  const real maximum = reduceBlock<Reduction::MaxNorm>(threadValue, sdata);
  if (tid == 0)
    *result = maximum;
}

real maxVecNorm(const Field& f) {
  if (f.ncomp() != 3) {
    throw std::runtime_error("the input field of maxVecNorm should have 3 components");
  }

#ifdef MUMAXPLUS_OPTIMIZED
  if (f.grid().ncells() >= twoPassThreshold)
    return reduceLargeField<Reduction::MaxNorm>(f);
#endif
  GpuBuffer<real> d_result(1);
  cudaLaunchReductionKernel(k_maxVecNorm, d_result.get(), f.cu());

  // copy the result to the host and return
  real result;
  checkCudaError(gpuCopy(&result, d_result.get(), 1 * sizeof(real),
                                 cudaMemcpyDeviceToHost, getCudaStream()));
  return result;
}

__global__ void k_average(real* result, CuField f, int comp, int cellsingeo) {
#ifdef MUMAXPLUS_OPTIMIZED
  comp += blockIdx.x;
  result += blockIdx.x;
#endif
  __shared__ real sdata[BLOCKDIM];
  int tid = threadIdx.x;
  int ncells = f.system.grid.ncells();

  // Reduce to a block
  real threadValue = 0.0;
  for (int i = tid; i < ncells; i += BLOCKDIM) {
    if (!f.cellInGeometry(i))
      continue;
    threadValue += f.valueAt(i, comp);
  }
  sdata[tid] = threadValue;
  __syncthreads();

  // Reduce the block
  for (unsigned int s = BLOCKDIM / 2; s > 0; s >>= 1) {
    if (tid < s)
      sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  // TODO: check if loop unrolling makes sense here

  // Set the result
  if (tid == 0)
    *result = sdata[0] / cellsingeo;
}

real fieldComponentAverage(const Field& f, int comp) {
  if (comp >= f.ncomp()) {
    throw std::runtime_error("Can not take the average of component " +
                             std::to_string(comp) + " of a field which has only " +
                             std::to_string(f.ncomp()) + " components");
  }

#ifdef MUMAXPLUS_OPTIMIZED
  if (f.grid().ncells() >= twoPassThreshold)
    return reduceLargeField<Reduction::Average>(f, comp);
#endif
  real result;
  int cellsingeo = f.system()->cellsInGeo();
  GpuBuffer<real> d_result(1);
  cudaLaunchReductionKernel(k_average, d_result.get(), f.cu(), comp, cellsingeo);
  checkCudaError(gpuCopy(&result, d_result.get(), sizeof(real),
                                 cudaMemcpyDeviceToHost, getCudaStream()));
  return result;
}

std::vector<real> fieldAverage(const Field& f) {
#ifdef MUMAXPLUS_OPTIMIZED
  if (f.ncomp() > 1) {
    // A block group handles one component. Return all means in one host copy.
    const int active = f.system()->cellsInGeo();
    const unsigned int ncomp = f.ncomp();
    const unsigned int blocks = f.grid().ncells() < twoPassThreshold
                                    ? 1u : partialCount(f.grid().ncells());
    const unsigned int count = blocks * ncomp;
    GpuBuffer<real> storage(blocks == 1 ? ncomp : count + ncomp);
    real* means = storage.get();
    if (blocks == 1) {
      cudaLaunchBlocks(ncomp, k_average, means, f.cu(), 0, active);
    } else {
      means += count;  // Separate output so no block can overwrite another's input.
      const CuField view = f.cu();
      cudaLaunchBlocks(count, k_fieldPartials<Reduction::Average>,
                       storage.get(), view, 0, view, blocks);
      cudaLaunchBlocks(ncomp, k_finishReduction<Reduction::Average>,
                       static_cast<const real*>(storage.get()), blocks, active, means);
    }
    std::vector<real> values(ncomp);
    checkCudaError(gpuCopy(values.data(), means, ncomp * sizeof(real),
                           cudaMemcpyDeviceToHost, getCudaStream()));
    return values;
  }
#endif
  std::vector<real> result;
  for (int c = 0; c < f.ncomp(); c++)
    result.push_back(fieldComponentAverage(f, c));
  return result;
}

__global__ void k_dotSum(real* result, CuField f, CuField g) {
  __shared__ real sdata[BLOCKDIM];
  int ncells = f.system.grid.ncells();
  int tid = threadIdx.x;

  real threadValue = 0.0;
  for (int i = tid; i < ncells; i += BLOCKDIM) {
    if (!f.cellInGeometry(i))
      continue;
    for (int c = 0; c < f.ncomp; c++)
      threadValue += f.valueAt(i, c) * g.valueAt(i, c);
  }

  sdata[tid] = threadValue;
  __syncthreads();

  // Reduce the block
  for (unsigned int s = BLOCKDIM / 2; s > 0; s >>= 1) {
    if (tid < s)
      sdata[tid] += sdata[tid + s];
    __syncthreads();
  }

  // Set the result
  if (tid == 0)
    *result = sdata[0];
}

real dotSum(const Field& f, const Field& g) {
  if (f.system() != g.system())
    throw std::invalid_argument(
        "Can not take the dot sum of the two fields because they are not "
        "defined on the same system.");

#ifdef MUMAXPLUS_OPTIMIZED
  if (f.grid().ncells() >= twoPassThreshold)
    return reduceLargeField<Reduction::Dot>(f, 0, &g);
#endif
  GpuBuffer<real> d_result(1);
  cudaLaunchReductionKernel(k_dotSum, d_result.get(), f.cu(), g.cu());

  // copy the result to the host and return
  real result;
  checkCudaError(gpuCopy(&result, d_result.get(), sizeof(real),
                                 cudaMemcpyDeviceToHost, getCudaStream()));
  return result;
}

__global__ void k_idxInRegions(bool* result,
                               unsigned int* regions,
                               size_t size,
                               unsigned int ridx) {
  __shared__ bool sdata[BLOCKDIM];
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int thread_id = threadIdx.x;

  bool found = false;

  for (int i = tid; i < size; i += blockDim.x * gridDim.x) {
    if (regions[i] == ridx) {
      found = true;
      break;
    }
  }

  sdata[thread_id] = found;
  __syncthreads();

  // Reduce the block
  for (unsigned int s = BLOCKDIM / 2; s > 0; s >>= 1) {
    if (thread_id < s)
      sdata[thread_id] = sdata[thread_id] || sdata[thread_id + s];
    __syncthreads();
  }

  // Set the result
  if (thread_id == 0)
    *result = sdata[0];
}

bool idxInRegions(GpuBuffer<unsigned int> regions, unsigned int idx) {
  GpuBuffer<bool> d_result(1);
  cudaLaunchReductionKernel(k_idxInRegions, d_result.get(), regions.get(),
                            regions.size(), idx);

  // copy the result to the host and return
  bool result;
  checkCudaError(gpuCopy(&result, d_result.get(), sizeof(bool),
                                 cudaMemcpyDeviceToHost, getCudaStream()));
  return result;
}

__global__ void k_isUniformComponent(bool* isUniform, CuField f, int c) {
  __shared__ bool sdata[BLOCKDIM];
  int ncells = f.system.grid.ncells();
  int tid = threadIdx.x;

  bool result = true;

  real firstValue = 0.0;
  for (int i = 0; i < ncells; i++)
    if (f.cellInGeometry(i)) {
      firstValue = f.valueAt(i, c);
      break;
    }

  for (int i = tid; i < ncells; i += BLOCKDIM) {
    if (!f.cellInGeometry(i))
      continue;

    if (f.valueAt(i, c) != firstValue) {
      result = false;
      break;
    }
  }

  sdata[tid] = result;
  __syncthreads();

  for (unsigned int s = BLOCKDIM / 2; s > 0; s >>= 1) {
    if (tid < s)
      sdata[tid] = sdata[tid] && sdata[tid + s];
    __syncthreads();
  }

  if (tid == 0)
    *isUniform = sdata[0];
}

bool isUniformFieldComponent(const Field& f, int comp) {
  GpuBuffer<bool> d_isUniform(1);

  cudaLaunchReductionKernel(k_isUniformComponent, d_isUniform.get(), f.cu(), comp);

  bool isUniform;
  checkCudaError(gpuCopy(&isUniform, d_isUniform.get(), sizeof(bool),
                                 cudaMemcpyDeviceToHost, getCudaStream()));
  return isUniform;
}

bool isUniformField(const Field& f) {
  for (int c = 0; c < f.ncomp(); c++) {
    if (!isUniformFieldComponent(f, c))
      return false;
  }
  return true;
}

__global__ void k_geometriesOverlap(bool* result,
                                    Grid grid1,
                                    bool const* geometry1,
                                    Grid grid2,
                                    bool const* geometry2,
                                    Grid overlapGrid) {
  __shared__ bool sdata[BLOCKDIM];
  int tid = threadIdx.x;

  int ncells = overlapGrid.ncells();

  bool found = false;
  for (int i = tid; i < ncells; i += BLOCKDIM) {
    int3 coo = overlapGrid.index2coord(i);

    // Should always be true if there is no geometry
    bool in1 = geometry1 ? geometry1[grid1.coord2index(coo)] : true;
    bool in2 = geometry2 ? geometry2[grid2.coord2index(coo)] : true;

    if (in1 && in2) {
      found = true;
      break;  // Once one overlap is found we can stop
    }
  }

  sdata[tid] = found;
  __syncthreads();

  // Reduce the block
  for (unsigned int s = BLOCKDIM / 2; s > 0; s >>= 1) {
    if (tid < s)
      sdata[tid] = sdata[tid] || sdata[tid + s];
    __syncthreads();
  }

  if (tid == 0)
    *result = sdata[0];
}

bool geometriesOverlap(Grid grid1,
                       bool const* geometry1,
                       Grid grid2,
                       bool const* geometry2,
                       Grid overlapGrid) {
  GpuBuffer<bool> d_result(1);
  cudaLaunchReductionKernel(k_geometriesOverlap, d_result.get(), grid1, geometry1,
                            grid2, geometry2, overlapGrid);

  bool result;
  checkCudaError(gpuCopy(&result, d_result.get(), sizeof(bool),
                                 cudaMemcpyDeviceToHost, getCudaStream()));
  return result;
}
