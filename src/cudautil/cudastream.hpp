#pragma once

#include "mumax_runtime.hpp"
#include <cstddef>

cudaStream_t getCudaStream();
void synchronizeGpu();

// Every device operation uses the same queue, including recycled allocations.
// Host callers may read or release their storage as soon as the call returns.
inline cudaError_t gpuCopy(void* dst, const void* src, std::size_t size,
                           decltype(cudaMemcpyDeviceToHost) kind, cudaStream_t stream) {
  auto status = cudaMemcpyAsync(dst, src, size, kind, stream);
#if defined(MUMAXPLUS_OPTIMIZED) && !defined(MUMAXPLUS_METAX)
  // The MACA wrapper already waits for host transfers.
  if (status == cudaSuccess && kind != cudaMemcpyDeviceToDevice)
    return cudaStreamSynchronize(stream);
#endif
  return status;
}

inline cudaError_t gpuCopy(void* dst, const void* src, std::size_t size,
                           decltype(cudaMemcpyDeviceToHost) kind) {
#ifdef MUMAXPLUS_OPTIMIZED
  return gpuCopy(dst, src, size, kind, getCudaStream());
#else
  return cudaMemcpy(dst, src, size, kind);
#endif
}
