#include "antiferromagnet.hpp"
#include "cudalaunch.hpp"
#include "datatypes.hpp"
#include "energy.hpp"
#include "ferromagnet.hpp"
#include "field.hpp"
#include "fieldops.hpp"
#include "magnet.hpp"
#include "mumaxworld.hpp"
#include "quantityevaluator.hpp"
#include "zeeman.hpp"

bool strayFieldsAssuredZero(const Ferromagnet* ferromagnet) {
  const Magnet* magnet;
  if (ferromagnet->isSublattice()) {
    magnet = ferromagnet->hostMagnet();
  } else {
    magnet = ferromagnet;
  }

  if (!magnet->enableAsStrayFieldDestination)
    return true;

  auto strayFields = magnet->getStrayFields();
  for (auto strayField : strayFields) {
    // Avoid the demag field, we only want external fields
    if (strayField->source() == magnet)
      continue;

    if (strayField->source()->enableAsStrayFieldSource && !strayField->assuredZero()) {
      return false;
    }
  }
  return true;
}

bool worldBiasFieldAssuredZero(const Magnet* magnet) {
  real3 b_ext = magnet->mumaxWorld()->biasMagneticField;
  return b_ext == real3{0.0, 0.0, 0.0};
}

bool magnetBiasFieldAssuredZero(const Ferromagnet* magnet) {
  return magnet->biasMagneticField.assuredZero();
}

bool externalFieldAssuredZero(const Ferromagnet* magnet) {
  return (strayFieldsAssuredZero(magnet) && worldBiasFieldAssuredZero(magnet) &&
          magnetBiasFieldAssuredZero(magnet));
}

#ifdef MUMAXPLUS_V06
// Preserve the summation order in evalEffectiveField. No bias field buffer
// is needed when all cells see the same world field.
static __global__ void k_addWorldBias(CuField h, real3 bias) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (h.cellInGrid(i) && h.cellInGeometry(i))
    h.setVectorInCell(i, h.vectorAt(i) + bias);
}

void addExternalFieldTo(Field& h, const Ferromagnet* magnet) {
  if (magnetBiasFieldAssuredZero(magnet) && strayFieldsAssuredZero(magnet)) {
    const real3 bias = magnet->mumaxWorld()->biasMagneticField;
    if (!(bias == real3{0, 0, 0}))
      cudaLaunch(h.grid().ncells(), k_addWorldBias, h.cu(), bias);
    return;
  }
  h += evalExternalField(magnet);
}
#endif

Field evalExternalField(const Ferromagnet* magnet) {
  Field h(magnet->system(), 3);
  if (externalFieldAssuredZero(magnet)) {
    h.makeZero();
    return h;
  }

  real3 wB_bias = magnet->mumaxWorld()->biasMagneticField;  // bias field on world
  auto& mB_bias = magnet->biasMagneticField;  // bias field on individual magnet

#ifdef MUMAXPLUS_V06
  h.setUniformValue(wB_bias);
#else
  h.setUniformComponent(0, wB_bias.x);
  h.setUniformComponent(1, wB_bias.y);
  h.setUniformComponent(2, wB_bias.z);
#endif

  mB_bias.addToField(h);

  // stray fields
  const Magnet* dstMagnet;  // destination magnet of strayfields
  if (magnet->isSublattice()) {
    dstMagnet = magnet->hostMagnet();
  } else {
    dstMagnet = magnet;
  }
  if (dstMagnet->enableAsStrayFieldDestination) {  // only calculate if enabled
    std::vector<const StrayField*> strayFields = dstMagnet->getStrayFields();
    for (auto strayField : strayFields) {
      // Avoid the demag field, we only want external fields
      if (strayField->source() == dstMagnet)
        continue;
      // Avoid disabled stray fields
      if (!strayField->source()->enableAsStrayFieldSource)
        continue;
      strayField->addToField(h);
    }
  }

  return h;
}

Field evalZeemanEnergyDensity(const Ferromagnet* magnet) {
  if (externalFieldAssuredZero(magnet))
    return Field(magnet->system(), 1, 0.0);
  return evalEnergyDensity(magnet, evalExternalField(magnet), 1.0);
}

real zeemanEnergy(const Ferromagnet* magnet) {
  if (externalFieldAssuredZero(magnet))
    return 0.0;

  real edens = zeemanEnergyDensityQuantity(magnet).average()[0];
  return energyFromEnergyDensity(magnet, edens);
}

FM_FieldQuantity externalFieldQuantity(const Ferromagnet* magnet) {
  return FM_FieldQuantity(magnet, evalExternalField, 3, "external_field", "T");
}

FM_FieldQuantity zeemanEnergyDensityQuantity(const Ferromagnet* magnet) {
  return FM_FieldQuantity(magnet, evalZeemanEnergyDensity, 1, "zeeman_energy_density",
                          "J/m3");
}

FM_ScalarQuantity zeemanEnergyQuantity(const Ferromagnet* magnet) {
  return FM_ScalarQuantity(magnet, zeemanEnergy, "zeeman_energy", "J");
}
