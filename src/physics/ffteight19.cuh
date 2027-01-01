#pragma once

// Included after fftfused18.cuh. A 16 x 4 block fits in one C550 wave or
// two CUDA warps. Both barriers are unconditional, including the final tile.
namespace fftsplit17 {
namespace {

constexpr int eightWidth = 16;

template<bool Full>
__global__ void k_eight19(complex* __restrict__ data,
                          const VolumePair* __restrict__ tensor, int nxy) {
  const int lane = threadIdx.x, row = threadIdx.y;
  const int i = blockIdx.x * eightWidth + lane;
  const bool active = Full || i < nxy;
  // The split selector caps the physical grid at 2^18 cells. For nz=8,
  // nxy=(nx+1)*2*ny <= 81920, so even the final tensor index fits in int.
  const int j = row * nxy + i;
  __shared__ complex tile[3][4][4][eightWidth];  // 6 KiB FP32, 12 KiB FP64

  // A row owns z=r and z=r+4. The two zero layers of each radix-4
  // input are implicit. Store unrotated coefficients in [component][q][r].
  if (active) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int offset = j + 8*c*nxy;
      const complex a = data[offset], b = data[offset + 4*nxy];
      tile[c][0][row][lane] = zAdd(a, b);
      tile[c][1][row][lane] = zAdd(a, zMinusI(b));
      tile[c][2][row][lane] = zSub(a, b);
      tile[c][3][row][lane] = zSub(a, zMinusI(b));
    }
  }
  __syncthreads();

  if (active) {
    // Row now owns q. W16^(rq) is symmetric in r and q, so move both
    // rotations inside the two barriers to shorten twiddle live ranges.
    const ZRoots roots = zRoots(row);
    complex a[3][4];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
#pragma unroll
      for (int r = 0; r < 4; ++r)
        a[c][r] = tile[c][row][r][lane];
      rotateRow<false>(a[c], roots);
      zFFT4<false>(a[c]);
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int k = j + 4*p*nxy;
      const VolumePair d = tensor[k], u = tensor[k + 16*nxy], v = tensor[k + 32*nxy];
      const complex x = a[0][p], y = a[1][p], z = a[2][p];
      a[0][p] = {d.x*x.x + u.x*y.x + u.y*z.x, d.x*x.y + u.x*y.y + u.y*z.y};
      a[1][p] = {u.x*x.x + d.y*y.x + v.y*z.x, u.x*x.y + d.y*y.y + v.y*z.y};
      a[2][p] = {v.x*z.x + (u.y*x.x + v.y*y.x), v.x*z.y + (u.y*x.y + v.y*y.y)};
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      zFFT4<true>(a[c]);
      rotateRow<true>(a[c], roots);
#pragma unroll
      for (int r = 0; r < 4; ++r)
        tile[c][row][r][lane] = a[c][r];
    }
  }
  __syncthreads();

  if (active) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const complex t0 = tile[c][0][row][lane], t1 = tile[c][1][row][lane];
      const complex t2 = tile[c][2][row][lane], t3 = tile[c][3][row][lane];
      const int offset = j + 8*c*nxy;
      data[offset] = zAdd(zAdd(t0, t2), zAdd(t1, t3));
      data[offset + 4*nxy] = zSub(zSub(t0, t2), zMinusI(zSub(t1, t3)));
    }
  }
}

}  // namespace

inline void fusedEight19(complex* data, const VolumePair* tensor, int nxy) {
  const unsigned blocks = (unsigned(nxy) + eightWidth - 1) / eightWidth;
  const dim3 threads(eightWidth, 4);
  if (nxy % eightWidth == 0)
    k_eight19<true><<<blocks, threads, 0, getCudaStream()>>>(data, tensor, nxy);
  else
    k_eight19<false><<<blocks, threads, 0, getCudaStream()>>>(data, tensor, nxy);
  checkCudaError(cudaPeekAtLastError());
#if !defined(MUMAXPLUS_OPTIMIZED) || defined(MUMAXPLUS_SYNC_LAUNCHES)
  checkCudaError(cudaDeviceSynchronize());
#endif
}

}  // namespace fftsplit17
