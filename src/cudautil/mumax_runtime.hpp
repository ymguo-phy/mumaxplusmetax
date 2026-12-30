#pragma once

// Keep the existing CUDA-facing call sites in one source tree. No NVIDIA
// headers or runtime libraries should be needed by the native MACA build.
#ifndef MUMAXPLUS_METAX
#include <cuda_runtime_api.h>
#else
#include <mc_runtime.h>
#include <cstddef>

using cudaError_t = mcError_t;
using cudaStream_t = mcStream_t;
constexpr auto cudaSuccess = mcSuccess;
constexpr auto cudaErrorCudartUnloading = mcErrorDeinitialized;
constexpr auto cudaMemcpyDeviceToHost = mcMemcpyDeviceToHost;
constexpr auto cudaMemcpyHostToDevice = mcMemcpyHostToDevice;
constexpr auto cudaMemcpyDeviceToDevice = mcMemcpyDeviceToDevice;

#define cudaDeviceSynchronize mcDeviceSynchronize
#define cudaFree mcFree
#define cudaGetErrorString mcGetErrorString
#define cudaMalloc mcMalloc
#define cudaMemcpy mcMemcpy
#define cudaPeekAtLastError mcPeekAtLastError
#define cudaStreamCreate mcStreamCreate
#define cudaStreamSynchronize mcStreamSynchronize

// The original code reads stack buffers or releases host storage immediately
// on return. Wait for those copies, but keep device-only copies asynchronous.
inline mcError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t size,
                                 decltype(mcMemcpyDeviceToHost) kind,
                                 mcStream_t stream) {
  auto err = mcMemcpyAsync(dst, src, size, kind, stream);
  if (err != mcSuccess || kind == mcMemcpyDeviceToDevice)
    return err;
  return mcStreamSynchronize(stream);
}
#endif
