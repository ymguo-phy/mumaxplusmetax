#pragma once

#include <algorithm>
#include <array>
#include <utility>

namespace fftbalance20 {
// Slot 0 is native, 1 is the main split candidate (legacy on eight
// layers), and 2 is the compact eight-layer layout. All three use the
// same stream and independent impulse-checked inputs.
struct Result {
  double native = 0, first = 0, second = 0;
  int layoutRounds = 0;
};

inline double midpoint(std::array<double,10> values, int count) {
  std::sort(values.begin(), values.begin() + count);
  return 0.5 * (values[count / 2 - 1] + values[count / 2]);
}

template<class Sample>
Result measure(bool twoLayouts, Sample sample) {
  // All six permutations put each contender twice in each position.
  // Without a second layout, alternate the order of the two contenders.
  constexpr int order[6][3] = {{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
  std::array<double,10> times[3]{};
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < (twoLayouts ? 3 : 2); ++j) {
      const int k = twoLayouts ? order[i][j] : ((i + j) & 1);
      times[k][i] = sample(k);
    }
  }
  Result r;
  r.native = midpoint(times[0], 6);
  r.first = midpoint(times[1], 6);
  if (!twoLayouts) return r;
  r.layoutRounds = 6;
  r.second = midpoint(times[2], 6);
  if (std::min(r.first, r.second) >= 0.95 * std::max(r.first, r.second)) {
    // Only ambiguous layouts need two additional pairs in reverse order.
    for (int i = 6; i < 10; ++i) {
      const int k = 1 + (i & 1);
      times[k][i] = sample(k);
      times[3-k][i] = sample(3-k);
    }
    r.layoutRounds = 10;
    r.first = midpoint(times[1], 10);
    r.second = midpoint(times[2], 10);
  }
  return r;
}
}  // namespace fftbalance20
