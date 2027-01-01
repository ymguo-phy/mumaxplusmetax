#pragma once

#include <array>
#include <vector>

namespace fftprofile {

struct Sample {
  std::array<int, 3> fftXYZ;
  const char* mode;
  bool fusedExchange;
  // Padding, forward FFT, tensor multiply, inverse FFT and final crop.
  std::array<double, 5> us;
};

#ifdef MUMAXPLUS_V20
// Counts submitted full-film steps for the calling thread, without a device sync.
unsigned long long filmRKSteps20();
#endif

void start(int maxCalls);
std::vector<Sample> stop();

}  // namespace fftprofile
