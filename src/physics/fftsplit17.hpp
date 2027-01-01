#pragma once

#include <array>
#include <map>
#include <string>

namespace fftsplit17 {
struct Plan;
struct Info {
  std::string requested = "auto", selected = "native", source = "skip";
  std::array<int,3> xyz{};
  int innerBatch = 3, outerBatch = 0;
  size_t extraBytes = 0, poolExtraBytes = 0;
  bool reused = false;
#ifdef MUMAXPLUS_V19
  std::string cacheStatus = "off", fft8 = "none";
  double validationMs = 0;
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
