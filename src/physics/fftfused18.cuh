#pragma once

// Include after fftfused17.cuh. Split 4R points as z=r+4t, k=q+Rp.
// Four rows handle the occupied half of the time axis. All R rows handle
// the four frequencies for their q, without a global transpose.
namespace fftsplit17 {
namespace {

template<int R> struct ShortZ;

template<> struct ShortZ<6> {
  // exp(-2 pi i q r / 24) for r=1,2,3. All lanes of a row share q.
  __device__ static inline ZRoots roots(int q) {
    constexpr real c = real(0.96592582628906828675);
    constexpr real s = real(0.25881904510252076235);
    constexpr real u = real(0.86602540378443864676);
    constexpr real h = real(0.70710678118654752440);
    switch (q) {
      case 0: return {{1,0}, {1,0}, {1,0}};
      case 1: return {{c,-s}, {u,-0.5}, {h,-h}};
      case 2: return {{u,-0.5}, {0.5,-u}, {0,-1}};
      case 3: return {{h,-h}, {0,-1}, {-h,-h}};
      case 4: return {{0.5,-u}, {-0.5,-u}, {-1,0}};
      default: return {{s,-c}, {-u,-0.5}, {-h,h}};
    }
  }

  // Radix 2 x 3 on (a,b,c,0,0,0). Odd subtransform is constant b.
  __device__ static inline void forward(complex* v) {
    constexpr real u = real(0.86602540378443864676);
    const complex a = v[0], b = v[1], c = v[2];
    const complex e = zAdd(a,c);
    const complex mid{a.x - real(0.5)*c.x, a.y - real(0.5)*c.y};
    const complex rot{u*c.y, -u*c.x};
    const complex plus = zAdd(mid,rot), minus = zSub(mid,rot);
    const complex t = zRotate<false>(b,{0.5,-u});
    const complex w = zRotate<false>(b,{-0.5,-u});
    v[0] = zAdd(e,b);
    v[1] = zAdd(plus,t);
    v[2] = zAdd(minus,w);
    v[3] = zSub(e,b);
    v[4] = zSub(plus,t);
    v[5] = zSub(minus,w);
  }

  __device__ static inline void inverse(complex* v) {
    constexpr real u = real(0.86602540378443864676);
    const complex a = zAdd(v[0],v[3]), b = zAdd(v[1],v[4]), c = zAdd(v[2],v[5]);
    const complex sum = zAdd(b,c), diff = zSub(b,c);
    const complex odd = zAdd(zRotate<true>(zSub(v[1],v[4]),{0.5,-u}),
                             zRotate<true>(zSub(v[2],v[5]),{-0.5,-u}));
    v[1] = zAdd(zSub(v[0],v[3]),odd);
    v[0] = zAdd(a,sum);
    v[2] = {a.x - real(0.5)*sum.x - u*diff.y,
            a.y - real(0.5)*sum.y + u*diff.x};
  }
};

template<> struct ShortZ<8> {
  // Even rows reuse the roots of the 16-point transform.
  __device__ static inline ZRoots roots(int q) {
    constexpr real c = real(0.98078528040323044913);
    constexpr real s = real(0.19509032201612826785);
    constexpr real d = real(0.83146961230254523708);
    constexpr real t = real(0.55557023301960222474);
    constexpr real u = real(0.92387953251128675613);
    constexpr real v = real(0.38268343236508977173);
    switch (q) {
      case 1: return {{c,-s}, {u,-v}, {d,-t}};
      case 3: return {{d,-t}, {v,-u}, {-s,-c}};
      case 5: return {{t,-d}, {-v,-u}, {-c,-s}};
      case 7: return {{s,-c}, {-u,-v}, {-t,d}};
      default: return zRoots(q/2);
    }
  }

  // Radix 2 x 4 on (a,b,c,d,0,0,0,0).
  __device__ static inline void forward(complex* v) {
    constexpr real h = real(0.70710678118654752440);
    const complex a = v[0], b = v[1], c = v[2], d = v[3];
    const complex e0 = zAdd(a,c), e1 = zAdd(a,zMinusI(c));
    const complex e2 = zSub(a,c), e3 = zSub(a,zMinusI(c));
    const complex o0 = zAdd(b,d), o1 = zRotate<false>(zAdd(b,zMinusI(d)),{h,-h});
    const complex o2 = zMinusI(zSub(b,d)), o3 = zRotate<false>(zSub(b,zMinusI(d)),{-h,-h});
    v[0] = zAdd(e0,o0);
    v[1] = zAdd(e1,o1);
    v[2] = zAdd(e2,o2);
    v[3] = zAdd(e3,o3);
    v[4] = zSub(e0,o0);
    v[5] = zSub(e1,o1);
    v[6] = zSub(e2,o2);
    v[7] = zSub(e3,o3);
  }

  __device__ static inline void inverse(complex* v) {
    constexpr real h = real(0.70710678118654752440);
    const complex e0 = zAdd(v[0],v[4]), e1 = zAdd(v[1],v[5]);
    const complex e2 = zAdd(v[2],v[6]), e3 = zAdd(v[3],v[7]);
    const complex o0 = zSub(v[0],v[4]), o1 = zRotate<true>(zSub(v[1],v[5]),{h,-h});
    const complex o2 = zMinusI(zSub(v[6],v[2])), o3 = zRotate<true>(zSub(v[3],v[7]),{-h,-h});
    v[0] = zAdd(zAdd(e0,e2),zAdd(e1,e3));
    v[1] = zAdd(zAdd(o0,o2),zAdd(o1,o3));
    v[2] = zSub(zSub(e0,e2),zMinusI(zSub(e1,e3)));
    v[3] = zSub(zSub(o0,o2),zMinusI(zSub(o1,o3)));
  }
};

template<bool Inverse>
__device__ inline void rotateRow(complex* a, ZRoots w) {
  a[1] = zRotate<Inverse>(a[1],w.w1);
  a[2] = zRotate<Inverse>(a[2],w.w2);
  a[3] = zRotate<Inverse>(a[3],w.w3);
}

template<int R>
__global__ void k_fused_outer(complex* __restrict__ data,
                              const VolumePair* __restrict__ tensor, int nxy) {
  const int lane = threadIdx.x;
  const int row = threadIdx.y;
  const int i = blockIdx.x * zWidth + lane;
  const size_t n = nxy;
  // 24 and 32 points use 36 and 48 KiB respectively in double precision.
  __shared__ complex tile[3][R][4][zWidth];

  if (row < 4 && i < nxy) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const size_t j = (2*R*c + row)*n + i;
      complex v[R];
#pragma unroll
      for (int t = 0; t < R/2; ++t) v[t] = data[j + 4*t*n];
      ShortZ<R>::forward(v);
#pragma unroll
      for (int q = 0; q < R; ++q) tile[c][q][row][lane] = v[q];
    }
  }
  __syncthreads();

  // Each thread reads and overwrites its own [q][lane] slice. Forward and
  // inverse FFTs remain unnormalized to match the native scaled tensor.
  if (i < nxy) {
    const ZRoots w = ShortZ<R>::roots(row);
    complex a[3][4];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
#pragma unroll
      for (int r = 0; r < 4; ++r) a[c][r] = tile[c][row][r][lane];
      rotateRow<false>(a[c],w);
      zFFT4<false>(a[c]);
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const size_t k = (row + R*p)*n + i;
      const VolumePair d = tensor[k], u = tensor[k + 4*R*n], v = tensor[k + 8*R*n];
      const complex x = a[0][p], y = a[1][p], z = a[2][p];
      a[0][p] = {d.x*x.x + u.x*y.x + u.y*z.x, d.x*x.y + u.x*y.y + u.y*z.y};
      a[1][p] = {u.x*x.x + d.y*y.x + v.y*z.x, u.x*x.y + d.y*y.y + v.y*z.y};
      a[2][p] = {v.x*z.x + (u.y*x.x + v.y*y.x), v.x*z.y + (u.y*x.y + v.y*y.y)};
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      zFFT4<true>(a[c]);
      rotateRow<true>(a[c],w);
#pragma unroll
      for (int r = 0; r < 4; ++r) tile[c][row][r][lane] = a[c][r];
    }
  }
  __syncthreads();

  if (row < 4 && i < nxy) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const size_t j = (2*R*c + row)*n + i;
      complex v[R];
#pragma unroll
      for (int q = 0; q < R; ++q) v[q] = tile[c][q][row][lane];
      ShortZ<R>::inverse(v);
#pragma unroll
      for (int t = 0; t < R/2; ++t) data[j + 4*t*n] = v[t];
    }
  }
}

}  // namespace

template<int R>
inline void fusedOuter(complex* data, const VolumePair* tensor, int nxy) {
  const unsigned blocks = (unsigned(nxy) + zWidth - 1) / zWidth;
  k_fused_outer<R><<<blocks, dim3(zWidth, R), 0, getCudaStream()>>>(data, tensor, nxy);
  checkCudaError(cudaPeekAtLastError());
#if !defined(MUMAXPLUS_OPTIMIZED) || defined(MUMAXPLUS_SYNC_LAUNCHES)
  checkCudaError(cudaDeviceSynchronize());
#endif
}

inline void fused24(complex* data, const VolumePair* tensor, int nxy) {
  fusedOuter<6>(data, tensor, nxy);
}

inline void fused32(complex* data, const VolumePair* tensor, int nxy) {
  fusedOuter<8>(data, tensor, nxy);
}

}  // namespace fftsplit17
