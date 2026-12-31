#pragma once

#include "ffttune.hpp"

#include <string>
#include <utility>

namespace fftcache {
using Grids = std::vector<std::pair<int, int>>;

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
