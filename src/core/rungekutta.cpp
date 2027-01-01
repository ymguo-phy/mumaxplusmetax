#include "rungekutta.hpp"

#ifdef MUMAXPLUS_V21
#include "fftstepscope21.hpp"
thread_local fftstep21::Scope* fftstep21::Scope::active = nullptr;
#endif

#include <cmath>
#include <vector>

#include "butchertableau.hpp"
#include "datatypes.hpp"
#include "dynamicequation.hpp"
#include "field.hpp"
#include "fieldops.hpp"
#include "fieldquantity.hpp"
#include "reduce.hpp"
#include "timesolver.hpp"
#include "variable.hpp"

#ifdef MUMAXPLUS_V08
#include "rkstagefield.hpp"
#endif

#ifdef MUMAXPLUS_V05
#include <stdexcept>
#include <typeinfo>

#include "rkfusion.hpp"
#ifdef MUMAXPLUS_V15
#include "volumeoptions.hpp"
#endif

namespace {

#ifdef MUMAXPLUS_V15
Field snapshotState(const Variable& x) {
  // Other variable types may have custom eval() semantics.
  if (typeid(x) == typeid(NormalizedVariable) && x.ncomp() == 3 &&
      !x.field().empty() && x.field().grid().size().z > 1 &&
      x.system()->geometry().size() == 0 && volumeOption("MUMAXPLUS_VOLUME_RK"))
    return snapshotVolume(x.field());
  return x.eval();
}
#endif

// Pack one tableau row in stage order. Coefficients are evaluated on the
// host with the same real precision and parenthesization as the scalar path.
RKTerms packTerms(const Field& initial, const std::vector<Field>& k, real dt,
                  const std::vector<real>& weights,
                  const std::vector<real>* embedded = nullptr) {
  RKTerms terms{};
  for (size_t i = 0; i < weights.size(); ++i) {
    const real coefficient = embedded ? weights[i] - (*embedded)[i] : weights[i];
    // The final derivative can be absent in fixed-step Dormand-Prince.
    if (coefficient == 0)
      continue;
    const Field& f = k[i];
    if (f.ncomp() != 3 || f.system() != initial.system())
      throw std::invalid_argument("Incompatible Runge-Kutta derivative field");
    terms.terms[terms.count++] = {dt * coefficient, f.device_ptr(0),
                                  f.device_ptr(1), f.device_ptr(2)};
  }
  return terms;
}

bool tryUpdateStage(const Variable& x, const Field& initial, const std::vector<Field>& k,
                    real dt, const std::vector<real>& weights) {
  // Custom variable classes may impose other constraints in their set()
  // method. Preserve virtual assignment for them and for non-vector states.
  const bool normalize = typeid(x) == typeid(NormalizedVariable);
  if ((!normalize && typeid(x) != typeid(Variable)) || initial.ncomp() != 3 ||
      initial.empty() || weights.size() > RKTerms::capacity)
    return false;

  const RKTerms terms = packTerms(initial, k, dt, weights);
  updateRKStage(x.field().cu(), initial.cu(), terms, normalize);
  return true;
}

}  // namespace
#endif

RungeKuttaStepper::RungeKuttaStepper(TimeSolver* solver, RKmethod method)
    : butcher_(ButcherTableau::get(method)) {
  setParentTimeSolver(solver);
}

int RungeKuttaStepper::nStages() const {
  return butcher_.nodes.size();
}

void RungeKuttaStepper::step() {
#ifdef MUMAXPLUS_V21
  fftstep21::Scope stepScope(probingFFT_);
#endif
  // If there are no equations to solve, advance time and return early
  if (solver_->equations().empty()) {
    solver_->setTime(solver_->time() + solver_->timestep());
    return;
  }
#ifdef MUMAXPLUS_V04
#if defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE
  // This specialization has no adaptive error estimate or intermediate
  // callbacks. Commit solver time only after the final row is submitted.
  if (nStages() == 7 && solver_->equations().size() == 1 &&
      !solver_->hasAdaptiveTimeStep() &&
      solver_->getRungeKuttaMethod() == RKmethod::DORMAND_PRINCE) {
    const auto& eq = solver_->equations().front();
    const real dt = solver_->timestep();
    if (eq.tryFilmStep && eq.tryFilmStep(eq, butcher_, dt)) {
      solver_->setTime(solver_->time() + dt);
      return;
    }
  }
#endif
#ifdef MUMAXPLUS_V21
  // The probe invokes this exact stepper, including all six field updates.
  // Only built-in static magnetic equations supply the preparation hook.
  if (!probingFFT_ && nStages() == 7 && !solver_->hasAdaptiveTimeStep() &&
      solver_->getRungeKuttaMethod() == RKmethod::DORMAND_PRINCE &&
      solver_->equations().size() == 1 && solver_->timestep() > 0 &&
      std::isfinite(solver_->timestep())) {
    const auto& eq = solver_->equations().front();
    if (eq.prepareFFT) {
      eq.prepareFFT(eq, [this]() {
        const auto time = solver_->time();
        probingFFT_ = true;
        try {
          step();
        } catch (...) {
          probingFFT_ = false;
          solver_->setTime(time);
          throw;
        }
        probingFFT_ = false;
        solver_->setTime(time);
      });
    }
  }
  // A static volume can consume the accepted row directly. Probes use
  // the same update, including all six convolutions and normalizations.
  const auto& advance = fftstep21::Scope::active->advance;
  if (advance && advance(butcher_,solver_->timestep())) {
    solver_->setTime(solver_->time()+solver_->timestep());
    return;
  }
#endif
  const auto initialEvaluations = solver_->parameterEvaluations_;
  const auto canReuseEndpoint = [&]() {
    return solver_->getRungeKuttaMethod() == RKmethod::DORMAND_PRINCE &&
           solver_->parameterEvaluations_ == initialEvaluations;
  };
#endif
  // construct a Runge Kutta stage executor for every equation
  std::vector<RungeKuttaStepper::RungeKuttaStageExecutor> equations;
  for (auto eq : solver_->equations())
    equations.emplace_back(eq, *this);

  real t0 = solver_->time();

  bool success = false;
  while (!success) {
    real dt = solver_->timestep();

    // apply the stages
    for (int stage = 0; stage < nStages(); stage++) {
      solver_->setTime(t0 + dt * butcher_.nodes[stage]);
      for (auto& eq : equations)
        eq.setStageX(stage);
#ifdef MUMAXPLUS_V04
      // Dormand-Prince's last row is the accepted fifth-order state. Its
      // derivative only enters the embedded error, never the fixed-step state.
      if (stage == nStages() - 1 && !solver_->hasAdaptiveTimeStep() &&
          canReuseEndpoint())
        break;
#endif
#ifdef MUMAXPLUS_V08
      // All variables have reached this stage. Invalidate before the next
      // stage (even at equal times) and before any rejected-step retry.
      RKStageField stageField(solver_, solver_->parameterEvaluations_, initialEvaluations);
#endif
      for (auto& eq : equations)
        eq.setStageK(stage);
    }

    // make the actual step
    solver_->setTime(t0 + dt);
#ifdef MUMAXPLUS_V04
    if (!canReuseEndpoint())
#endif
    {
      for (auto& eq : equations)
        eq.setFinalX();
    }

    // nothing more to do if time step is fixed
    if (!solver_->hasAdaptiveTimeStep())
      break;

    // loop over equations and get the largest error
    real error = 0.0;
    for (auto& eq : equations)
      if (real e = eq.getError(); e > error)
        error = e;

    success = error < solver_->maxError();

    // update the timestep
    real corrFactor;
    if (success) {
      corrFactor = std::pow(solver_->maxError() / error, 1. / (butcher_.order2 + 1));
    } else {
      corrFactor = std::pow(solver_->maxError() / error, 1. / (butcher_.order1 + 1));
    }
    solver_->adaptTimeStep(corrFactor);

    // undo step if not successful
    if (!success) {
      for (auto& eq : equations)
        eq.resetX();
      solver_->setTime(t0);
    }
  }
}

RungeKuttaStepper::RungeKuttaStageExecutor::RungeKuttaStageExecutor(
    DynamicEquation eq,
    const RungeKuttaStepper& stepper)
#ifdef MUMAXPLUS_V15
    : x0(snapshotState(*eq.x)),
#else
    : x0(eq.x->eval()),
#endif
      butcher(stepper.butcher_),
      stepper(stepper),
      x(*eq.x),
      k(stepper.nStages()),
      eq_(eq) {
  // Noise term evaluated only here, it remains constant throughout all stages
  if (eq_.noiseTerm && !eq_.noiseTerm->assuredZero())
    noise = eq_.noiseTerm->eval();
}

void RungeKuttaStepper::RungeKuttaStageExecutor::setStageK(int stage) {
  k[stage] = eq_.rhs->eval();

  auto dt = stepper.solver_->timestep();
  if (noise)
    addTo(k[stage], 1 / sqrt(dt), noise.value());
}

void RungeKuttaStepper::RungeKuttaStageExecutor::setStageX(int stage) {
  if (stage == 0)
    return;

  auto dt = stepper.solver_->timestep();
#ifdef MUMAXPLUS_V05
  if (tryUpdateStage(x, x0, k, dt, butcher.rkMatrix[stage]))
    return;
#endif
  Field xstage = x0;
  for (int i = 0; i < stage; i++) {
#ifdef MUMAXPLUS_V04
    if (butcher.rkMatrix[stage][i] == 0)
      continue;
#endif
    addTo(xstage, dt * butcher.rkMatrix[stage][i], k[i]);
  }

  // If x is a normalized variable, then xstage will be normalized during the
  // assignment. For this reason, we use a temporary xstage field instead of
  // working directly on x
  x = xstage;
}

void RungeKuttaStepper::RungeKuttaStageExecutor::setFinalX() {
  auto dt = stepper.solver_->timestep();
#ifdef MUMAXPLUS_V05
  if (tryUpdateStage(x, x0, k, dt, butcher.weights1))
    return;
#endif
  Field xstage = x0;

  for (int i = 0; i < stepper.nStages(); i++) {
#ifdef MUMAXPLUS_V04
    if (butcher.weights1[i] == 0)
      continue;
#endif
    addTo(xstage, dt * butcher.weights1[i], k[i]);
  }

  // If x is a normalized variable, then xstage will be normalized during the
  // assignment. For this reason, we use a temporary xstage field instead of
  // working directly on x
  x = xstage;
}

void RungeKuttaStepper::RungeKuttaStageExecutor::resetX() {
  x = x0;
}

real RungeKuttaStepper::RungeKuttaStageExecutor::getError() const {
  auto dt = stepper.solver_->timestep();
#ifdef MUMAXPLUS_V05
  if (x0.ncomp() == 3 && !x0.empty() && butcher.weights1.size() <= RKTerms::capacity) {
    const auto terms = packTerms(x0, k, dt, butcher.weights1, &butcher.weights2);
    return maxRKError(x0.system()->cu(), terms);
  }
#endif
  Field err(x.system(), x.ncomp());

  err.makeZero();

  for (int i = 0; i < stepper.nStages(); i++) {
#ifdef MUMAXPLUS_V04
    if (butcher.weights1[i] == butcher.weights2[i])
      continue;
#endif
    addTo(err, dt * (butcher.weights1[i] - butcher.weights2[i]), k[i]);
  }

  return maxVecNorm(err);
}
