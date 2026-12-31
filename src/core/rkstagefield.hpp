#pragma once

#include <optional>

#include "field.hpp"

class TimeSolver;

// A single shared field is sufficient for adjacent equations with a common
// source. Its lifetime is the RHS loop, never an entire step or a timestamp.
class RKStageField {
 public:
  RKStageField(const TimeSolver* solver, const unsigned long long& evaluations,
               unsigned long long initial)
      : solver_(solver), evaluations_(evaluations), initial_(initial),
        previous_(current_) {
    // A nested solve can modify the outer state. Never resume a cache hit.
    if (previous_)
      previous_->solver_ = nullptr;
    current_ = this;
  }
  ~RKStageField() { current_ = previous_; }
  RKStageField(const RKStageField&) = delete;
  RKStageField& operator=(const RKStageField&) = delete;

  static RKStageField* forSolver(const TimeSolver& solver) {
    // DynamicParameter increments this counter before invoking a callback,
    // including when a time-dependent sublattice Ms is read by the source.
    if (current_ && current_->solver_ == &solver &&
        current_->evaluations_ == current_->initial_)
      return current_;
    return nullptr;
  }

  const Field& evaluate(const FieldQuantity& source) {
    if (source_ != &source) {
      source_ = nullptr;
      value_.reset();
      value_.emplace(source.eval());
      source_ = &source;
    }
    return *value_;
  }

 private:
  inline static thread_local RKStageField* current_ = nullptr;
  const TimeSolver* solver_;
  const unsigned long long& evaluations_;
  const unsigned long long initial_;
  RKStageField* const previous_;
  const FieldQuantity* source_ = nullptr;
  std::optional<Field> value_;
};
