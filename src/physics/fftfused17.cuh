#pragma once

// Included by strayfieldfft.cu for the open 8-layer volume path.
// Each block processes 32 adjacent XY bins. Four rows cooperate on a bin,
// keeping global accesses contiguous and both Z permutations on the chip.
namespace fftsplit17 {
namespace {

struct ZRoots {
  complex w1, w2, w3;
};

// exp(-2 pi i r q / 16) for q = 1, 2, 3. Rows are uniform within
// a 32-thread group. Constants avoid device sincos and runtime tables.
__device__ inline ZRoots zRoots(int r) {
  constexpr real c = real(0.92387953251128675613);
  constexpr real s = real(0.38268343236508977173);
  constexpr real h = real(0.70710678118654752440);
  switch (r) {
    case 0: return {{1, 0}, {1, 0}, {1, 0}};
    case 1: return {{c, -s}, {h, -h}, {s, -c}};
    case 2: return {{h, -h}, {0, -1}, {-h, -h}};
    default: return {{s, -c}, {-h, -h}, {-c, s}};
  }
}

__device__ inline complex zAdd(complex a, complex b) {
  return {a.x + b.x, a.y + b.y};
}

__device__ inline complex zSub(complex a, complex b) {
  return {a.x - b.x, a.y - b.y};
}

__device__ inline complex zMinusI(complex a) { return {a.y, -a.x}; }

template <bool Inverse>
__device__ inline complex zRotate(complex a, complex w) {
  const real b = Inverse ? -w.y : w.y;
  return {a.x * w.x - a.y * b, a.y * w.x + a.x * b};
}

// Unnormalized, matching the scale already in the real tensor.
template <bool Inverse>
__device__ inline void zFFT4(complex* a) {
  const complex e = zAdd(a[0], a[2]), o = zAdd(a[1], a[3]);
  const complex u = zSub(a[0], a[2]), v = zMinusI(zSub(a[1], a[3]));
  a[0] = zAdd(e, o);
  a[2] = zSub(e, o);
  a[1] = Inverse ? zSub(u, v) : zAdd(u, v);
  a[3] = Inverse ? zAdd(u, v) : zSub(u, v);
}

constexpr int zWidth = 32;

__global__ void k_fused16(complex* __restrict__ data,
                          const VolumePair* __restrict__ tensor, int nxy) {
  const int lane = threadIdx.x;
  const int row = threadIdx.y;
  const int i = blockIdx.x * zWidth + lane;
  const size_t n = nxy;
  const ZRoots w = zRoots(row);
  // [component][q][r][xy], 12 KiB for FP32 or 24 KiB for FP64.
  __shared__ complex tile[3][4][4][zWidth];

  // z = r + 4t, k = q + 4p. The first radix-4 transform over t has
  // inputs (a,b,0,0). Multiply by the inter-stage twiddles before exchange.
  if (i < nxy) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const size_t j = (8 * c + row) * n + i;
      const complex a = data[j], b = data[j + 4 * n];
      tile[c][0][row][lane] = zAdd(a, b);
      tile[c][1][row][lane] = zRotate<false>(zAdd(a, zMinusI(b)), w.w1);
      tile[c][2][row][lane] = zRotate<false>(zSub(a, b), w.w2);
      tile[c][3][row][lane] = zRotate<false>(zSub(a, zMinusI(b)), w.w3);
    }
  }
  __syncthreads();

  // This row now owns q and its four frequencies k. The center of the
  // convolution uses the original, untransposed volume tensor layout.
  complex a[3][4];
  if (i < nxy) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
#pragma unroll
      for (int r = 0; r < 4; ++r)
        a[c][r] = tile[c][row][r][lane];
      zFFT4<false>(a[c]);
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const size_t k = (row + 4 * p) * n + i;
      const VolumePair d = tensor[k], u = tensor[k + 16 * n], v = tensor[k + 32 * n];
      const complex x = a[0][p], y = a[1][p], z = a[2][p];
      a[0][p] = {d.x*x.x + u.x*y.x + u.y*z.x, d.x*x.y + u.x*y.y + u.y*z.y};
      a[1][p] = {u.x*x.x + d.y*y.x + v.y*z.x, u.x*x.y + d.y*y.y + v.y*z.y};
      a[2][p] = {v.x*z.x + (u.y*x.x + v.y*y.x), v.x*z.y + (u.y*x.y + v.y*y.y)};
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      zFFT4<true>(a[c]);
#pragma unroll
      for (int r = 0; r < 4; ++r)
        tile[c][row][r][lane] = a[c][r];
    }
  }
  // Each (q,xy) thread rewrites only the slots it just read. Only the
  // exchange back to (r,xy) needs another barrier, including tail lanes.
  __syncthreads();

  if (i < nxy) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const complex t0 = tile[c][0][row][lane];
      const complex t1 = zRotate<true>(tile[c][1][row][lane], w.w1);
      const complex t2 = zRotate<true>(tile[c][2][row][lane], w.w2);
      const complex t3 = zRotate<true>(tile[c][3][row][lane], w.w3);
      // Only t = 0,1 survive the leading crop to eight physical layers.
      const size_t j = (8 * c + row) * n + i;
      data[j] = zAdd(zAdd(t0, t2), zAdd(t1, t3));
      data[j + 4 * n] = zSub(zSub(t0, t2), zMinusI(zSub(t1, t3)));
    }
  }
}

}  // namespace

inline void fused16(complex* data, const VolumePair* tensor, int nxy) {
  const unsigned blocks = (unsigned(nxy) + zWidth - 1) / zWidth;
  k_fused16<<<blocks, dim3(zWidth, 4), 0, getCudaStream()>>>(data, tensor, nxy);
  checkCudaError(cudaPeekAtLastError());
#if !defined(MUMAXPLUS_OPTIMIZED) || defined(MUMAXPLUS_SYNC_LAUNCHES)
  checkCudaError(cudaDeviceSynchronize());
#endif
}

}  // namespace fftsplit17
