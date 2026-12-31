#pragma once

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

// Read on the host at dispatch. This allows A/B tests in the same process.
inline bool volumeOption(const char* name) {
  const char* value = std::getenv(name);
  if (!value || std::strcmp(value, "1") == 0)
    return true;
  if (std::strcmp(value, "0") == 0)
    return false;
  throw std::invalid_argument(std::string(name) + " must be 0 or 1");
}
