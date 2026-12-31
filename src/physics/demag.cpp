#include "demag.hpp"

#include "antiferromagnet.hpp"
#include "energy.hpp"
#include "ferromagnet.hpp"
#include "field.hpp"
#include "world.hpp"

#ifdef MUMAXPLUS_V08
#include "rkstagefield.hpp"
#endif

bool demagFieldAssuredZero(const Ferromagnet* magnet) {
  return !magnet->enableDemag || magnet->msat.assuredZero();
}

Field evalDemagField(const Ferromagnet* magnet) {
  if (demagFieldAssuredZero(magnet))
    return Field(magnet->system(), 3, 0.0);
  if (magnet->isSublattice())
    return magnet->hostMagnet()->getStrayField(magnet->hostMagnet())->eval();
  return magnet->getStrayField(magnet)->eval();
}

#ifdef MUMAXPLUS_V08
void addDemagField(Field& field, const Ferromagnet* magnet) {
  if (demagFieldAssuredZero(magnet))
    return;
  if (const auto* host = magnet->hostMagnet()) {
    if (auto* stage = RKStageField::forSolver(host->world()->timesolver())) {
      // The source is the total magnetization of this specific host. Only
      // add from a const reference; never give ownership to a sublattice.
      field += stage->evaluate(*host->getStrayField(host));
      return;
    }
  }
#ifdef MUMAXPLUS_V11
  if (!magnet->isSublattice()) {
    magnet->getStrayField(magnet)->accumulate(field);
    return;
  }
#endif
  field += evalDemagField(magnet);
}
#endif

Field evalDemagEnergyDensity(const Ferromagnet* magnet) {
  if (demagFieldAssuredZero(magnet))
    return Field(magnet->system(), 1, 0.0);
  return evalEnergyDensity(magnet, evalDemagField(magnet), 0.5);
}

real evalDemagEnergy(const Ferromagnet* magnet) {
  if (demagFieldAssuredZero(magnet))
    return 0.0;
  real edensAverage = demagEnergyDensityQuantity(magnet).average()[0];
  return energyFromEnergyDensity(magnet, edensAverage);
}

FM_FieldQuantity demagEnergyDensityQuantity(const Ferromagnet* magnet) {
  return FM_FieldQuantity(magnet, evalDemagEnergyDensity, 1, "demag_energy_density",
                          "J/m3");
}

FM_ScalarQuantity demagEnergyQuantity(const Ferromagnet* magnet) {
  return FM_ScalarQuantity(magnet, evalDemagEnergy, "demag_energy", "J");
}
