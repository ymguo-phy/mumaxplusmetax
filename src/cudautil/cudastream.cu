#include "cudastream.hpp"
#include "cudaerror.hpp"

cudaStream_t stream0;

cudaStream_t getCudaStream() {
  if (!stream0)
    checkCudaError(cudaStreamCreate(&stream0));
  return stream0;
}
