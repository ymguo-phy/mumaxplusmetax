#pragma once

// Scope the optional convolution override to one qualified outer RK step.
// Recursive calibration steps inherit the owner. Other steps, standalone
// torque evaluations and independent field requests cannot see the override.
namespace fftstep21 {
void clear();
struct Scope {
  static thread_local const void* owner;
  const void* previous;
  explicit Scope(bool probe) : previous(owner) {
    if (!probe) {
      owner = nullptr;
      clear();
    }
  }
  ~Scope() { owner = previous; }
};
}  // namespace fftstep21
