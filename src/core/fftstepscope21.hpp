#pragma once
#include <functional>
#include "datatypes.hpp"

class ButcherTableau;

// Scope the optional convolution override to one qualified outer RK step.
// Recursive calibration steps inherit the owner. Other steps, standalone
// torque evaluations and independent field requests cannot see the override.
namespace fftstep21 {
void clear();
struct Scope {
  static thread_local Scope* active;
  const void* owner = nullptr;
  std::function<bool(const ButcherTableau&,real)> advance;
  Scope* previous;
  explicit Scope(bool probe) : previous(active) {
    if (!probe) {
      active = this;
      clear();
    }
  }
  ~Scope() { active = previous; }
};
}  // namespace fftstep21
