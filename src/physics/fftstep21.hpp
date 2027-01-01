#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace fftstep21 {
struct Info {
  std::string source = "skip", selected = "none", baseline = "none", fft8 = "none";
  std::string cacheStatus = "off";
  int chunks = 0, innerBatch = 0, rounds = 0;
  bool stageFused = false;
  double tuneMs = 0, maxAbsM = 0;
  std::map<std::string, std::vector<double>> trials;
};

Info last();
void publish(const std::shared_ptr<Info>& info);
void clear();
bool read(const std::string&, const std::string&, Info&, bool);
void write(const std::string&, const std::string&, Info&);

inline double median(const std::vector<double>& values) {
  auto t = values;
  std::sort(t.begin(), t.end());
  return (t[2]+t[3])/2;
}

// Pair every candidate with the incumbent in each round. Require both a
// median margin and consistent wins. Map order supplies the exact tie break.
inline std::string choose(const Info& info) {
  const auto& base = info.trials.at(info.baseline);
  double bound = median(base)*0.98;
  std::string best = info.baseline;
  for (const auto& row : info.trials) {
    const auto& t = row.second;
    int wins = 0;
    for (int j = 0; j < 6; ++j) wins += t[j] < base[j];
    const double cost = median(t);
    if (wins >= 4 && cost < bound) {
      bound = cost;
      best = row.first;
    }
  }
  return best;
}
}  // namespace fftstep21
