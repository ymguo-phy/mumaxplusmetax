#include "cudastream.hpp"
#include "cudaerror.hpp"

cudaStream_t stream0;

void synchronizeGpu() {
  if (stream0)
    checkCudaError(cudaStreamSynchronize(stream0));
}

cudaStream_t getCudaStream() {
  if (!stream0)
    checkCudaError(cudaStreamCreate(&stream0));
  return stream0;
}
