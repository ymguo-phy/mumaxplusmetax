#pragma once

// Included only by strayfieldfft.cu. These layouts apply to open, collocated
// 3D convolutions. They never change the public kernel or the FFT dimensions.
namespace {

bool useVolumePath() {
  const char* policy = std::getenv("MUMAXPLUS_FFT_VOLUME");
  if (!policy || std::strcmp(policy, "auto") == 0)
    return true;
  if (std::strcmp(policy, "off") == 0)
    return false;
  throw std::invalid_argument("MUMAXPLUS_FFT_VOLUME must be auto or off");
}

// For 0 <= i < 2^31, floor(i * floor((2^32-1)/d) / 2^32) is exact or
// one too small, including d=1. One remainder comparison restores floor(i/d).
// Using width and plane independently avoids two dependent device divisions.
struct VolumeIndex {
  unsigned width, plane, invWidth, invPlane;
  int rowGap, planeGap;

  __device__ static inline int quotient(unsigned i, unsigned d, unsigned inv) {
    const unsigned q = (static_cast<unsigned long long>(i) * inv) >> 32;
    return q + (i - q * d >= d);
  }
  __device__ inline int row(int i) const { return quotient(i, width, invWidth); }
  __device__ inline int layer(int i) const { return quotient(i, plane, invPlane); }
};

// The linear position of (x,y,z) in the padded array differs from the
// physical position by rowGap*(y + s.y*z) + planeGap*z.
VolumeIndex volumeIndex(int3 s, int3 p, bool fromPadded) {
  const int3 from = fromPadded ? p : s;
  const unsigned width = from.x, plane = from.x * from.y;
  return {width, plane, UINT_MAX / width, UINT_MAX / plane,
          p.x - s.x, p.x * (p.y - s.y)};
}

__global__ void k_pad_volume(real* __restrict__ dst, int cells, VolumeIndex index,
                             CuField src, CuParameter msat) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells)
    return;
  const int3 s = src.system.grid.size();
  real3 m{0, 0, 0};
  // Whole zero layers skip both quotients. Empty rows skip the x calculation.
  if (unsigned(i) < s.z * index.plane) {
    const int z = index.layer(i);
    const unsigned local = i - z * index.plane;
    if (local < s.y * index.width) {
      const int y = index.row(local);
      const int x = local - y * index.width;
      if (x < s.x) {
        const int j = x + s.x * (y + s.y * z);
        if (src.cellInGeometry(j)) {
          const real ms = msat.valueAt(j);
          const real3 u = src.vectorAt(j);
          m = {ms * u.x, ms * u.y, ms * u.z};
        }
      }
    }
  }
  dst[i] = m.x;
  dst[size_t(cells) + i] = m.y;
  dst[size_t(2) * cells + i] = m.z;
}

// Each plane starts on a pair boundary even when n is odd. The third pair
// receives zz and yz from consecutive planning batches on the same stream.
#if FP_PRECISION == SINGLE
using VolumePair = float2;
#else
using VolumePair = double2;
#endif
static_assert(sizeof(VolumePair) == 2 * sizeof(real), "Unexpected vector padding");

template <bool OffDiagonal>
__global__ void k_store_volume(VolumePair* __restrict__ dst,
                               const complex* __restrict__ src,
                               int n, real scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const size_t s = n;
  dst[(OffDiagonal ? s : 0) + i] = VolumePair{scale * src[i].x, scale * src[s+i].x};
  if (OffDiagonal)
    dst[2*s+i].y = scale * src[2*s+i].x;
  else
    dst[2*s+i] = VolumePair{scale * src[2*s+i].x, 0};
}

// Three aligned pairs retain all six coefficients. Preserve V13's operation
// order, including the xz/yz sum before addition to the z component.
__global__ void k_apply_volume(complex* __restrict__ m,
                               const VolumePair* __restrict__ k, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const size_t s = n;
  const complex x = m[i], y = m[s+i], z = m[2*s+i];
  const VolumePair d = k[i], u = k[s+i], v = k[2*s+i];
  const real xx = d.x, yy = d.y, xy = u.x, xz = u.y, zz = v.x, yz = v.y;
  complex a{xx*x.x + xy*y.x, xx*x.y + xy*y.y};
  complex b{xy*x.x + yy*y.x, xy*x.y + yy*y.y};
  complex c{zz*z.x, zz*z.y};
  a.x += xz*z.x;
  a.y += xz*z.y;
  b.x += yz*z.x;
  b.y += yz*z.y;
  c.x += xz*x.x + yz*y.x;
  c.y += xz*x.y + yz*y.y;
  m[i] = a;
  m[s+i] = b;
  m[2*s+i] = c;
}

}  // namespace
