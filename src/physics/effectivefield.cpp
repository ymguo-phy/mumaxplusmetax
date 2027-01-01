#include "effectivefield.hpp"

#include "afmexchange.hpp"
#include "anisotropy.hpp"
#include "antiferromagnet.hpp"
#include "atmexchange.hpp"
#include "demag.hpp"
#include "dmi.hpp"
#include "exchange.hpp"
#include "ferromagnet.hpp"
#include "field.hpp"
#include "fieldops.hpp"
#include "local_dmi.hpp"
#include "magnetoelasticfield.hpp"
#include "zeeman.hpp"
#if defined(MUMAXPLUS_V21) || (defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE)
#include "stt.hpp"
#include "thermalnoise.hpp"
#include "volumeoptions.hpp"
#endif
#ifdef MUMAXPLUS_V10
#include "mumaxworld.hpp"
#endif

#ifdef MUMAXPLUS_V13
#include <cstdlib>
#include <cstring>
#include <stdexcept>

static bool fuseLlgEnabled() {
  const char* value = std::getenv("MUMAXPLUS_FUSE_LLG");
  if (!value || std::strcmp(value, "1") == 0)
    return true;
  if (std::strcmp(value, "0") == 0)
    return false;
  throw std::invalid_argument("MUMAXPLUS_FUSE_LLG must be 0 or 1");
}

static Field evalEffectiveFieldImpl(const Ferromagnet* magnet, bool* fused) {
#else
Field evalEffectiveField(const Ferromagnet* magnet) {
#endif
#ifdef MUMAXPLUS_V10
  // Fuse only consecutive terms. Never include the world bias in exchange
  // observables or move it ahead of a nonzero anisotropy contribution.
  const bool fuseBias = !worldBiasFieldAssuredZero(magnet) &&
                        canUseUniformExchange(magnet) &&
                        anisotropyAssuredZero(magnet) &&
                        magnetBiasFieldAssuredZero(magnet) &&
                        strayFieldsAssuredZero(magnet);
  Field h = fuseBias
                ? evalUniformExchange(magnet, magnet->mumaxWorld()->biasMagneticField)
                : evalExchangeField(magnet);
#else
  Field h = evalExchangeField(magnet);
#endif
  if (!anisotropyAssuredZero(magnet)) {
    h += evalAnisotropyField(magnet);
  }
#ifdef MUMAXPLUS_V10
  if (!fuseBias)
    addExternalFieldTo(h, magnet);
#elif defined(MUMAXPLUS_V06)
  addExternalFieldTo(h, magnet);
#else
  if (!externalFieldAssuredZero(magnet)) {
    h += evalExternalField(magnet);
  }
#endif
  if (!inhomoDmiAssuredZero(magnet)) {
    h += evalDmiField(magnet);
  }
#ifdef MUMAXPLUS_V13
  // Test eligibility here, after any callbacks in the preceding terms.
  // Demag must be the last field contribution. Keep the ordered, separate
  // evaluations if a callback could change that or any of the LLG inputs.
  if (fused && !magnet->isSublattice() && !demagFieldAssuredZero(magnet) &&
      !magnet->msat.isDynamic() && !magnet->alpha.isDynamic() &&
      !magnet->gamma.isDynamic() && !magnet->frozenSpins.isDynamic() &&
      magnetoelasticAssuredZero(magnet) && homoAfmExchangeAssuredZero(magnet) &&
      homoDmiAssuredZero(magnet) && atmExchangeAssuredZero(magnet) &&
      magnet->getStrayField(magnet)->tryFinishLlg(h, magnet)) {
    *fused = true;
    return h;
  }
#endif
#ifdef MUMAXPLUS_V08
  addDemagField(h, magnet);
#else
  if (!demagFieldAssuredZero(magnet)) {
    h += evalDemagField(magnet);
  }
#endif
  if (!magnetoelasticAssuredZero(magnet)) {
    h += evalMagnetoelasticField(magnet);
  }
  if (magnet->isSublattice()) {
    // AFM exchange terms
    if (!inHomoAfmExchangeAssuredZero(magnet)) {
      h += evalInHomogeneousAfmExchangeField(magnet);
    }
  }
  if (!homoAfmExchangeAssuredZero(magnet)) {
    h += evalHomogeneousAfmExchangeField(magnet);
  }
  // Homogeneous (local) DMI term
  if (!homoDmiAssuredZero(magnet)) {
    h += evalHomoDmiField(magnet);
  }
  // ATM anisotropic exchange
  if (!atmExchangeAssuredZero(magnet)) {
    h += evalAtmExchangeField(magnet);
  }
  return h;
}

#ifdef MUMAXPLUS_V13
Field evalEffectiveField(const Ferromagnet* magnet) {
  return evalEffectiveFieldImpl(magnet, nullptr);
}

#ifdef MUMAXPLUS_V15
static bool canFuseUniformLlg(const Ferromagnet* magnet) {
  // This path consumes the magnetization directly. Never skip a callback or
  // another field contribution. A change in material or mask takes effect
  // even when the magnet already owns a planned FFT.
  const int3 s = magnet->grid().size();
  return (s.z > 1 || (s.z == 1 && s.x > 1 && s.y > 1)) &&
      !demagFieldAssuredZero(magnet) && canUseUniformExchange(magnet) &&
      !magnet->alpha.isDynamic() && magnet->alpha.isUniform() &&
      !magnet->gamma.isDynamic() && magnet->gamma.isUniform() &&
      magnet->frozenSpins.assuredZero() && anisotropyAssuredZero(magnet) &&
      magnetBiasFieldAssuredZero(magnet) && strayFieldsAssuredZero(magnet) &&
      inhomoDmiAssuredZero(magnet) && magnetoelasticAssuredZero(magnet) &&
      homoAfmExchangeAssuredZero(magnet) && homoDmiAssuredZero(magnet) &&
      atmExchangeAssuredZero(magnet);
}
#endif

#if defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE
bool tryFilmStep20(const Ferromagnet* magnet, const ButcherTableau& tableau, real dt) {
  // All terms must be independent of stage time. Recheck after every step:
  // a user can change a material, a field or the demag method in place.
  const auto size = magnet->grid().size();
  if (size.z != 1 || size.x < 2 || size.y < 2 ||
      !volumeOption("MUMAXPLUS_FILM_RK") || !fuseLlgEnabled() ||
      !thermalNoiseAssuredZero(magnet) || !spinTransferTorqueAssuredZero(magnet) ||
      !canFuseUniformLlg(magnet))
    return false;
  return magnet->getStrayField(magnet)->tryFilmStep(magnet, tableau, dt);
}
#endif

#ifdef MUMAXPLUS_V21
void prepareVolumeStep21(const Ferromagnet* magnet, const std::function<void()>& step) {
  if (fuseLlgEnabled() && thermalNoiseAssuredZero(magnet) &&
      spinTransferTorqueAssuredZero(magnet) && canFuseUniformLlg(magnet))
    magnet->getStrayField(magnet)->prepareStep21(magnet, step);
}
#endif

Field evalFieldForLlg(const Ferromagnet* magnet, bool& fused) {
  fused = false;
  const bool allow = fuseLlgEnabled();
#ifdef MUMAXPLUS_V15
  if (allow && canFuseUniformLlg(magnet)) {
    Field torque(magnet->system(), 3);
    if (magnet->getStrayField(magnet)->tryUniformExchangeLlg(torque, magnet)) {
      fused = true;
      return torque;
    }
  }
#endif
  return evalEffectiveFieldImpl(magnet, allow ? &fused : nullptr);
}
#endif

FM_FieldQuantity effectiveFieldQuantity(const Ferromagnet* magnet) {
  return FM_FieldQuantity(magnet, evalEffectiveField, 3, "effective_field", "T");
}
