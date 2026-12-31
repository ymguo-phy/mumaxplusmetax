#pragma once

#include <vector>

// Per loaded backend/precision. No plan handles or user data in this cache.
struct FFTTrial {
  int x, y;
  double ms;
};

struct FFTTuningInfo {
  int nx, ny, device, x, y;
  unsigned long long hits;
  double elapsedMs;
  std::vector<FFTTrial> trials;
};

std::vector<FFTTuningInfo> fftTuningInfo();
