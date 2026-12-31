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
#ifdef MUMAXPLUS_V10
#include "mumaxworld.hpp"
#endif

Field evalEffectiveField(const Ferromagnet* magnet) {
#ifdef MUMAXPLUS_V10
  // Fuse only consecutive terms. Never include the world bias in exchange
  // observables or move it ahead of a nonzero anisotropy contribution.
  const bool fuseBias = !worldBiasFieldAssuredZero(magnet) &&
                        canUseUniformFilmExchange(magnet) &&
                        anisotropyAssuredZero(magnet) &&
                        magnetBiasFieldAssuredZero(magnet) &&
                        strayFieldsAssuredZero(magnet);
  Field h = fuseBias
                ? evalUniformFilmExchange(magnet, magnet->mumaxWorld()->biasMagneticField)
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

FM_FieldQuantity effectiveFieldQuantity(const Ferromagnet* magnet) {
  return FM_FieldQuantity(magnet, evalEffectiveField, 3, "effective_field", "T");
}
