#include "strayfield.hpp"

#include <memory>

#include "altermagnet.hpp"
#include "antiferromagnet.hpp"
#include "ferromagnet.hpp"
#include "magnet.hpp"
#include "ncafm.hpp"
#include "parameter.hpp"
#include "strayfieldbrute.hpp"
#include "strayfieldfft.hpp"
#include "system.hpp"
#include "world.hpp"

std::unique_ptr<StrayFieldExecutor> StrayFieldExecutor::create(
    const Magnet* magnet,
    std::shared_ptr<const System> system,
    Method method,
    int order,
    double eps,
    double switchingradius) {
  switch (method) {
    case StrayFieldExecutor::METHOD_AUTO:
    case StrayFieldExecutor::METHOD_FFT:
#ifdef MUMAXPLUS_V11
      return makeDeferredFFT(magnet, system, order, eps, switchingradius);
#else
      return std::make_unique<StrayFieldFFTExecutor>(magnet, system, order, eps,
                                                     switchingradius);
#endif
    case StrayFieldExecutor::METHOD_BRUTE:
      return std::make_unique<StrayFieldBruteExecutor>(magnet, system, order, eps,
                                                       switchingradius);
    default:  // TODO: should it throw an error or default to METHOD_AUTO?
      throw std::invalid_argument("Stray field executor method number '" +
                                  std::to_string(method) + "' does not exist");
  }
}

StrayFieldExecutor::StrayFieldExecutor(const Magnet* magnet,
                                       std::shared_ptr<const System> system)
    : magnet_(magnet), system_(system) {}

StrayField::StrayField(const Magnet* magnet,
                       std::shared_ptr<const System> system,
                       StrayFieldExecutor::Method method,
                       int order,
                       double eps,
                       double switchingradius)
    : magnet_(magnet), system_(system) {
  executor_ =
      StrayFieldExecutor::create(magnet_, system_, method, order, eps, switchingradius);
}

StrayField::StrayField(const Magnet* magnet,
                       Grid grid,
                       StrayFieldExecutor::Method method,
                       int order,
                       double eps,
                       double switchingradius)
    : magnet_(magnet), executor_(nullptr) {
  system_ = std::make_shared<System>(magnet->world(), grid);
  executor_ =
      StrayFieldExecutor::create(magnet_, system_, method, order, eps, switchingradius);
}

StrayField::~StrayField() {}

void StrayField::setMethod(StrayFieldExecutor::Method method) {
  if (executor_->method() != method) {
    executor_ =
        StrayFieldExecutor::create(magnet_, system_, method, executor_->order(),
                                   executor_->eps(), executor_->switchingradius());
  }
}

void StrayField::setOrder(int order) {
  if (executor_->order() != order) {
    executor_ =
        StrayFieldExecutor::create(magnet_, system_, executor_->method(), order,
                                   executor_->eps(), executor_->switchingradius());
  }
}

void StrayField::setEps(double eps) {
  if (executor_->eps() != eps) {
    executor_ = StrayFieldExecutor::create(magnet_, system_, executor_->method(),
                                           executor_->order(), eps,
                                           executor_->switchingradius());
  }
}

void StrayField::setSwitchingradius(double R) {
  if (executor_->switchingradius() != R) {
    executor_ = StrayFieldExecutor::create(magnet_, system_, executor_->method(),
                                           executor_->order(), executor_->eps(), R);
  }
}

void StrayField::recreateStrayFieldExecutor() {
  executor_ = StrayFieldExecutor::create(magnet_, system_, executor_->method(),
                                         executor_->order(), executor_->eps(),
                                         executor_->switchingradius());
}

const Magnet* StrayField::source() const {
  return magnet_;
}

int StrayField::ncomp() const {
  return 3;
}

std::shared_ptr<const System> StrayField::system() const {
  return system_;
}

#ifdef MUMAXPLUS_V11
void StrayFieldExecutor::accumulate(Field& out) const {
  out += exec();
}

void StrayField::accumulate(Field& out) const {
  if (out.system() != system_ || out.ncomp() != 3)
    throw std::invalid_argument("Incompatible destination for stray field");
  if (!assuredZero())
    executor_->accumulate(out);
}
#endif

#ifdef MUMAXPLUS_V13
bool StrayField::tryFinishLlg(Field& out, const Ferromagnet* magnet) const {
  // Matching grid dimensions alone do not imply a self interaction.
  return magnet_ == magnet && system_ == magnet->system() &&
         out.system() == system_ && out.ncomp() == 3 &&
         executor_->tryFinishLlg(out, magnet);
}
#endif

#ifdef MUMAXPLUS_V15
#ifdef MUMAXPLUS_V21
void StrayField::prepareStep21(const Ferromagnet* magnet, const std::function<void()>& step) const {
  if (magnet_ == magnet && system_ == magnet->system())
    executor_->prepareStep21(magnet, step);
}
#endif
bool StrayField::tryUniformExchangeLlg(Field& out, const Ferromagnet* magnet) const {
  return magnet_ == magnet && system_ == magnet->system() &&
         out.system() == system_ && out.ncomp() == 3 &&
         executor_->tryUniformExchangeLlg(out, magnet);
}
#endif

#if defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE
bool StrayField::tryFilmStep(const Ferromagnet* magnet, const ButcherTableau& tableau,
                             real dt) const {
  return magnet_ == magnet && system_ == magnet->system() &&
         executor_->tryFilmStep(magnet, tableau, dt);
}
#endif

Field StrayField::eval() const {
  if (assuredZero()) {
    return Field(system(), ncomp(), 0.0);
  }
  return executor_->exec();
}

std::string StrayField::unit() const {
  return "T";
}

bool StrayField::assuredZero() const {
  if (const Ferromagnet* mag = magnet_->asFM()) {
    return mag->msat.assuredZero();
  } else if (const HostMagnet* mag = magnet_->asHost()) {
    for (auto sub : mag->sublattices())
      if (!sub->msat.assuredZero()) {
        return false;
      }
    return true;
  } else {
    throw std::invalid_argument(
        "Cannot calculate strayfield since magnet is neither "
        "a Ferromagnet, a (non-collinear) "
        "Antiferromagnet/Ferrimagnet, nor an Altermagnet.");
  }
}
