#pragma once

#include <memory>
#ifdef MUMAXPLUS_V20
#include <functional>
#include "datatypes.hpp"
class ButcherTableau;
#endif

class Variable;
class FieldQuantity;
class Grid;
class System;

class DynamicEquation {
 public:
  DynamicEquation(const Variable* x,
                  std::shared_ptr<FieldQuantity> rhs,
                  std::shared_ptr<FieldQuantity> noiseTerm = nullptr);

  const Variable* x;
  std::shared_ptr<FieldQuantity> rhs;
  std::shared_ptr<FieldQuantity> noiseTerm;

#if defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE
  // Only supplied by the built-in ferromagnetic torque equation.
  // False leaves the state untouched and requests the ordinary RK loop.
  std::function<bool(const DynamicEquation&, const ButcherTableau&, real)> tryFilmStep;
#endif

#ifdef MUMAXPLUS_V21
  std::function<void(const DynamicEquation&, const std::function<void()>&)> prepareFFT;
#endif

  int ncomp() const;
  Grid grid() const;
  std::shared_ptr<const System> system() const;
};
