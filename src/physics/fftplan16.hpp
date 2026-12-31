#pragma once

#include <map>
#include <string>

namespace fftplan16 {
struct Pair;
}

// Only active executors hold plans. Statistics exclude trial plans and
// opaque storage allocated internally by the vendor's FFT library.
std::map<std::string, unsigned long long> fftPlanInfo();
