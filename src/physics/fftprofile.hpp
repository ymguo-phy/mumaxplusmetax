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

void start(int maxCalls);
std::vector<Sample> stop();

}  // namespace fftprofile
