#pragma once

// The kernels supply real3, while standalone checks can supply a plain struct
// with x, y and z members. No runtime or device-specific vector header is needed.
#if defined(__CUDACC__) || defined(__CUDA__) || defined(__HIPCC__) || \
    defined(__MACACC__) || defined(__MACA__) || defined(MUMAXPLUS_SPINOPS_GPU)
#define MUMAXPLUS_SPINOPS_HD __host__ __device__
#else
#define MUMAXPLUS_SPINOPS_HD
#endif

namespace spinops {
namespace detail {

template <typename V>
MUMAXPLUS_SPINOPS_HD inline V cross(const V& a, const V& b) {
  return V{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

}  // namespace detail

template <typename V, typename T>
MUMAXPLUS_SPINOPS_HD inline V llgTorque(const V& m, const V& h, T alpha, T gamma) {
  const V mxh = detail::cross(m, h);
  const V mxmxh = detail::cross(m, mxh);
  const T scale = -gamma / (1 + alpha * alpha);
  return V{scale * (mxh.x + alpha * mxmxh.x), scale * (mxh.y + alpha * mxmxh.y),
           scale * (mxh.z + alpha * mxmxh.z)};
}

// Apply the global zero-saturation convention to nonmagnetic cells as well.
template <typename V, typename T>
MUMAXPLUS_SPINOPS_HD inline V neelVector(const V& m1, const V& m2, T ms1, T ms2) {
  if (ms1 == 0 && ms2 == 0)
    return V{0, 0, 0};
  const T total = ms1 + ms2;
  return V{(ms1 * m1.x - ms2 * m2.x) / total, (ms1 * m1.y - ms2 * m2.y) / total,
           (ms1 * m1.z - ms2 * m2.z) / total};
}

}  // namespace spinops

#undef MUMAXPLUS_SPINOPS_HD
