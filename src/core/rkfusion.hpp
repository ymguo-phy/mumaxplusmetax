#pragma once

#include "field.hpp"

// The largest built-in tableau (Dormand-Prince) has seven stages. Pass
// only the coefficient and the three component pointers of each active
// derivative by value. The fields themselves stay on the solver stream.
struct RKTerms {
  static constexpr int capacity = 7;
  struct Term {
    real weight;
    const real *x, *y, *z;
  };
  Term terms[capacity];
  int count;

  // Keep the rounding of the scaled derivative separate from the sum.
  // V04 computes term2 = a*k in k_addFields before adding the old state.
  __device__ static real product(real weight, real value) {
#if defined(__CUDACC__) || defined(MUMAXPLUS_SPINOPS_GPU)
#if FP_PRECISION == SINGLE
    return __fmul_rn(weight, value);
#else
    return __dmul_rn(weight, value);
#endif
#else
    return weight * value;
#endif
  }

  __device__ real3 accumulate(int idx, real3 v) const {
    // Keep the order of V04's successive addTo operations.
#pragma unroll
    for (int i = 0; i < capacity; ++i) {
      if (i < count) {
        const Term& t = terms[i];
        v.x += product(t.weight, t.x[idx]);
        v.y += product(t.weight, t.y[idx]);
        v.z += product(t.weight, t.z[idx]);
      }
    }
    return v;
  }
};

void updateRKStage(CuField dst, CuField initial, const RKTerms& terms, bool normalize);
real maxRKError(CuSystem system, const RKTerms& terms);
#ifdef MUMAXPLUS_V15
Field snapshotVolume(const Field& state);
#endif
