#pragma once

#include "cudaerror.hpp"
#include "cudastream.hpp"

const int BLOCKDIM = 256;
// Every reduction halves the number of active lanes at each barrier.
static_assert(BLOCKDIM > 0 && (BLOCKDIM & (BLOCKDIM - 1)) == 0,
              "Reduction kernels require a power-of-two block size");

// Source: https://devblogs.nvidia.com/cplusplus-11-in-cuda-variadic-templates/
template <typename... Arguments>
void cudaLaunchBlocks(unsigned int blocks, void (*kernelfunction)(Arguments...),
                      Arguments... args) {
  dim3 blockDims(BLOCKDIM);
  dim3 gridDims(blocks);
  cudaStream_t s0 = getCudaStream();
  kernelfunction<<<gridDims, blockDims, 0, s0>>>(args...);
  checkCudaError(cudaPeekAtLastError());
#if !defined(MUMAXPLUS_OPTIMIZED) || defined(MUMAXPLUS_SYNC_LAUNCHES)
  checkCudaError(cudaDeviceSynchronize());
#endif
}

template <typename... Arguments>
void cudaLaunch(int N, void (*kernelfunction)(Arguments...), Arguments... args) {
  cudaLaunchBlocks((static_cast<unsigned int>(N) + BLOCKDIM - 1) / BLOCKDIM,
                   kernelfunction, args...);
}

template <typename... Arguments>
void cudaLaunchReductionKernel(void (*kernelfunction)(Arguments...),
                               Arguments... args) {
  cudaLaunchBlocks(1, kernelfunction, args...);
}
