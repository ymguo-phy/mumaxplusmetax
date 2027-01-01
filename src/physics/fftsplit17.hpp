#pragma once

#ifdef MUMAXPLUS_V21
#include "datatypes.hpp"
#endif
#include <array>
#include <map>
#include <string>

namespace fftsplit17 {
struct Plan;
#ifdef MUMAXPLUS_V20
inline double layoutBound(double legacy) {
#if defined(MUMAXPLUS_V21) && FP_PRECISION == SINGLE
  return 0.98 * legacy;
#else
  return legacy;
#endif
}
#endif
struct Info {
  std::string requested = "auto", selected = "native", source = "skip";
  std::array<int,3> xyz{};
  int innerBatch = 3, outerBatch = 0;
  size_t extraBytes = 0, poolExtraBytes = 0;
  bool reused = false;
#ifdef MUMAXPLUS_V19
  std::string cacheStatus = "off", fft8 = "none";
  double validationMs = 0;
#ifdef MUMAXPLUS_V20
  std::string recheck = "none", previousSelected = "none", previousFft8 = "none";
  bool corrected = false;
  std::map<std::string,double> fft8Trials;
  int fft8Rounds = 0;
#endif
#endif
#ifdef MUMAXPLUS_V18
  bool sharedWorkspace = false;
  size_t innerWorkspaceBytes = 0;
#endif
  double probeMs = 0;
  std::map<std::string,double> trials;
};
Info last();
}  // namespace fftsplit17
