#pragma once

// Only included by strayfieldfft.cu. In an open self convolution K(-r)=K(r)
// for every tensor entry (including xy, xz and yz). Translate zero lag to
// the first slot and zero every unreachable lag before taking the DFT.
// The public real-space field and its trailing-block convention stay intact.
namespace {

__device__ inline int lagIndex(int q, int n, int length) {
  if (q < n)
    return (length - n) + q;  // lag 0 ... n-1
  return q > length - n ? q - n : -1;  // negative lags or unused padding
}

template <int Count>
__global__ void k_pack_lags(real* dst, CuField kernel, int3 shape,
                            int cells, int first) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells)
    return;
  const int3 p = kernel.system.grid.size();
  const int row = i / p.x;
  const int plane = p.z == 1 ? 0 : row / p.y;
  const int x = lagIndex(i - row * p.x, shape.x, p.x);
  const int y = lagIndex(row - plane * p.y, shape.y, p.y);
  const int z = lagIndex(plane, shape.z, p.z);
  const bool valid = x >= 0 && y >= 0 && z >= 0;
  const int j = valid ? x + p.x * (y + p.y * z) : 0;
  // The last batch in a film has only xy. Initialize the two unused planes
  // too, so even a destructive FFT always sees fully defined input.
#pragma unroll
  for (int c = 0; c < 3; ++c)
    dst[size_t(c) * cells + i] =
        c < Count && valid ? kernel.valueAt(j, first + c) : real(0);
}

template <int Count>
__global__ void k_store_tensor(real* __restrict__ dst,
                               const complex* __restrict__ src,
                               int n, real scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
#pragma unroll
  for (int c = 0; c < Count; ++c) {
    const size_t j = size_t(c) * n + i;
    dst[j] = scale * src[j].x;
  }
}

// The real symmetric matrix acts independently on Re(M) and Im(M).
// Keep the complete input in registers before overwriting the batch in place.
template <bool Volume>
__global__ void k_apply_tensor(complex* __restrict__ m,
                               const real* __restrict__ k, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const size_t s = n;
  const complex x = m[i], y = m[s+i], z = m[2*s+i];
  const real xx = k[i], yy = k[s+i], zz = k[2*s+i], xy = k[3*s+i];
  complex a{xx*x.x + xy*y.x, xx*x.y + xy*y.y};
  complex b{xy*x.x + yy*y.x, xy*x.y + yy*y.y};
  complex c{zz*z.x, zz*z.y};
  if (Volume) {
    const real xz = k[4*s+i], yz = k[5*s+i];
    a.x += xz*z.x;
    a.y += xz*z.y;
    b.x += yz*z.x;
    b.y += yz*z.y;
    c.x += xz*x.x + yz*y.x;
    c.y += xz*x.y + yz*y.y;
  }
  m[i] = a;
  m[s+i] = b;
  m[2*s+i] = c;
}

bool useRealTensor(const StrayFieldKernel& kernel, Grid src, Grid dst) {
  const char* policy = std::getenv("MUMAXPLUS_FFT_TENSOR");
  if (policy && std::strcmp(policy, "complex") == 0)
    return false;
  if (policy && std::strcmp(policy, "auto") != 0)
    throw std::invalid_argument("MUMAXPLUS_FFT_TENSOR must be auto or complex");
  // Offset targets need a complex phase. Keep the original summation for
  // periodic images and for nonstandard near/far-field switching choices.
  return src == dst && kernel.pbcRepetitions() == int3{0, 0, 0} &&
         kernel.order() == 11 && kernel.eps() == 5e-10 &&
         kernel.switchingradius() == -1;
}

}  // namespace
