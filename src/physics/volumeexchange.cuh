#pragma once

// Both the field and the final torque kernel must visit the same six
// neighbors, in the same order. local is the linear index within a layer.
static __device__ inline real3 volumeExchangeSum(CuField m, real3 center,
                                                  int i, int x, int local, int nx,
                                                  int xy, int n, real3 w) {
  real3 sum{0, 0, 0};
  if (x > 0)
    sum += w.x * (m.vectorAt(i - 1) - center);
  if (x < nx - 1)
    sum += w.x * (m.vectorAt(i + 1) - center);
  if (local >= nx)
    sum += w.y * (m.vectorAt(i - nx) - center);
  if (local < xy - nx)
    sum += w.y * (m.vectorAt(i + nx) - center);
  if (i >= xy)
    sum += w.z * (m.vectorAt(i - xy) - center);
  if (i < n - xy)
    sum += w.z * (m.vectorAt(i + xy) - center);
  return sum;
}
