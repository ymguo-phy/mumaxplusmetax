#pragma once

#include <string>
#include <vector>

// Per loaded backend/precision. No plan handles or user data in this cache.
struct FFTTrial {
  int x, y;
  double ms;
#ifdef MUMAXPLUS_V16
  int z = 1;
#endif
};

struct FFTTuningInfo {
  int nx, ny, device, x, y;
  unsigned long long hits;
  double elapsedMs;
  std::vector<FFTTrial> trials;
#ifdef MUMAXPLUS_V14
  std::string source = "probe", policy, cacheScope, cacheStatus;
  double probeMs = 0;
  unsigned long long memoryBypasses = 0;
#ifdef MUMAXPLUS_V16
  int nz = 1, z = 1;
  std::string planMode;
#endif
#endif
};

std::vector<FFTTuningInfo> fftTuningInfo();
