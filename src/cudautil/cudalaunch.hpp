#pragma once

#include "cudaerror.hpp"
#include "cudastream.hpp"

const int BLOCKDIM = 256;
// Every reduction halves the number of active lanes at each barrier.
static_assert(BLOCKDIM > 0 && (BLOCKDIM & (BLOCKDIM - 1)) == 0,
              "Reduction kernels require a power-of-two block size");

// Source: https://devblogs.nvidia.com/cplusplus-11-in-cuda-variadic-templates/
template <typename... Arguments>
void cudaLaunch(int N, void (*kernelfunction)(Arguments...), Arguments... args) {
  dim3 blockDims(BLOCKDIM);
  dim3 gridDims((N + blockDims.x - 1) / blockDims.x);
  cudaStream_t s0 = getCudaStream();
  kernelfunction<<<gridDims, blockDims, 0, s0>>>(args...);
  checkCudaError(cudaPeekAtLastError());
  checkCudaError(cudaDeviceSynchronize());
}

template <typename... Arguments>
void cudaLaunchReductionKernel(void (*kernelfunction)(Arguments...),
                               Arguments... args) {
  dim3 blockDims(BLOCKDIM);
  dim3 gridDims(1);
  cudaStream_t s0 = getCudaStream();
  kernelfunction<<<gridDims, blockDims, 0, s0>>>(args...);
  checkCudaError(cudaPeekAtLastError());
  checkCudaError(cudaDeviceSynchronize());
}
