#pragma once

#include "ffttune.hpp"

#include <string>
#include <utility>

namespace fftcache {
#ifdef MUMAXPLUS_V16
struct Extent {
  int first, second, depth;
  Extent(int x, int y, int z = 1) : first(x), second(y), depth(z) {}
};
using Grids = std::vector<Extent>;
#else
using Grids = std::vector<std::pair<int, int>>;
#endif

// The serialized file contains timing data only. Always reselect from the
// locally generated grid whitelist instead of using sizes supplied by a file.
std::string directory();
#ifdef MUMAXPLUS_METAX
const char* sdkId();
#endif
void select(FFTTuningInfo& entry);
bool load(FFTTuningInfo& entry, const std::string& identity, const Grids& grids);
bool save(const FFTTuningInfo& entry, const std::string& identity);
}  // namespace fftcache
