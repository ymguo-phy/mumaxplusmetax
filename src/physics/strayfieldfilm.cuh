#pragma once

// Included by strayfieldfft.cu for an open, coplanar real tensor. Only
// internal spectra are packed. The public kernel and FFT grid do not change.
namespace {

enum FilmMode { FilmOff, FilmPacked, FilmAuto };

FilmMode filmMode() {
  const char* mode = std::getenv("MUMAXPLUS_FFT_FILM");
  if (!mode || std::strcmp(mode, "auto") == 0)
    return FilmAuto;
  if (std::strcmp(mode, "packed") == 0)
    return FilmPacked;
  if (std::strcmp(mode, "off") == 0)
    return FilmOff;
  throw std::invalid_argument("MUMAXPLUS_FFT_FILM must be auto, packed or off");
}

struct FilmIndex {
  unsigned width, inv;
  int gap;
  __device__ inline int row(int i) const {
    return VolumeIndex::quotient(i, width, inv);
  }
};

inline FilmIndex filmIndex(int width, int gap) {
  return {unsigned(width), UINT_MAX / unsigned(width), gap};
}

// The lower padding rows contain no source values. Avoid index division
// there, and use an exact, corrected multiply-high for the remaining rows.
__global__ void k_pad_sheet(real* __restrict__ dst, int cells, FilmIndex idx,
                            CuField src, CuParameter msat) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells)
    return;
  const int3 s = src.system.grid.size();
  real3 v{0, 0, 0};
  if (unsigned(i) < idx.width * s.y) {
    const int y = idx.row(i);
    if (unsigned(i) - idx.width * y < unsigned(s.x)) {
      const int j = i - y * idx.gap;
      if (src.cellInGeometry(j))
        v = msat.valueAt(j) * src.vectorAt(j);
    }
  }
  dst[i] = v.x;
  dst[size_t(cells) + i] = v.y;
  dst[size_t(2) * cells + i] = v.z;
}

// Plan construction writes (xx,yy), then (zz,xy) across the two ordered
// batches. Both arrays start on pair boundaries even for an odd spectrum.
template <bool Last>
__global__ void k_store_sheet(VolumePair* __restrict__ dst,
                              const complex* __restrict__ src, int n, real scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const size_t s = n;
  if (Last) {
    dst[s+i].y = scale * src[i].x;
  } else {
    dst[i] = VolumePair{scale * src[i].x, scale * src[s+i].x};
    dst[s+i] = VolumePair{scale * src[2*s+i].x, 0};
  }
}

__global__ void k_apply_sheet(complex* __restrict__ m,
                              const VolumePair* __restrict__ k, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const size_t s = n;
  const complex x = m[i], y = m[s+i], z = m[2*s+i];
  const VolumePair d = k[i], t = k[s+i];
  m[i] = complex{d.x*x.x + t.y*y.x, d.x*x.y + t.y*y.y};
  m[s+i] = complex{t.y*x.x + d.y*y.x, t.y*x.y + d.y*y.y};
  m[2*s+i] = complex{t.x*z.x, t.x*z.y};
}

// No intermediate exchange field: load the centre spin once, apply the
// same ordered stencil and bias as k_uniformFilmExchange, then add demag.
// No writes alias the spin buffer. Eligibility is checked at each LLG call.
__device__ inline real3 sheetTorque(const real* src, FilmIndex index, int cells,
                                    CuField m, int n, real wx, real wy, real msat,
                                    real3 bias, real alpha, real gamma, int i) {
  const int nx = index.width;
  const int y = index.row(i), x = i - y * nx;
  const int j = i + y * index.gap;
  const real3 center = m.vectorAt(i);
  real3 sum{0, 0, 0};
  if (x > 0)
    sum += wx * (m.vectorAt(i - 1) - center);
  if (x + 1 < nx)
    sum += wx * (m.vectorAt(i + 1) - center);
  if (i >= nx)
    sum += wy * (m.vectorAt(i - nx) - center);
  if (i < n - nx)
    sum += wy * (m.vectorAt(i + nx) - center);
  real3 h = sum / msat + bias;
  h.x += src[j];
  h.y += src[size_t(cells) + j];
  h.z += src[size_t(2) * cells + j];
  return spinops::llgTorque(center, h, alpha, gamma);
}

__global__ void k_sheet_llg(CuField out, const real* __restrict__ src,
                            FilmIndex index, int cells, CuField m, int n,
                            real wx, real wy, real msat, real3 bias,
                            real alpha, real gamma) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  out.setVectorInCell(i, sheetTorque(src, index, cells, m, n, wx, wy, msat,
                                     bias, alpha, gamma, i));
}

#if defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE
// Crop and evaluate the pure film RHS once. The new derivative is the
// last nonzero term of every DP row. Keep the scalar product rounding
// and summation order used in the generic k_updateRKStage kernel.
__global__ void k_filmStep20(CuField derivative, const real* __restrict__ src,
                             FilmIndex index, int cells, FilmStage20 stage,
                             int n, real wx, real wy, real msat, real3 bias,
                             real alpha, real gamma) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const real3 d = sheetTorque(src, index, cells, stage.spin, n, wx, wy, msat,
                              bias, alpha, gamma, i);
  if (stage.save)
    derivative.setVectorInCell(i, d);
  real3 v = stage.prior.accumulate(i, stage.initial.vectorAt(i));
  v.x += RKTerms::product(stage.weight, d.x);
  v.y += RKTerms::product(stage.weight, d.y);
  v.z += RKTerms::product(stage.weight, d.z);
  real norm2 = 0;
  norm2 += v.x * v.x;
  norm2 += v.y * v.y;
  norm2 += v.z * v.z;
  stage.next.setVectorInCell(i, rsqrt(norm2) * v);
}
#endif
}  // namespace
