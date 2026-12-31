#pragma once

#include "quantityevaluator.hpp"

class Ferromagnet;
class Field;

bool demagFieldAssuredZero(const Ferromagnet*);

Field evalDemagField(const Ferromagnet*);

#ifdef MUMAXPLUS_V08
void addDemagField(Field&, const Ferromagnet*);
#endif

Field evalDemagEnergyDensity(const Ferromagnet*);
real evalDemagEnergy(const Ferromagnet*);

FM_FieldQuantity demagEnergyDensityQuantity(const Ferromagnet*);
FM_ScalarQuantity demagEnergyQuantity(const Ferromagnet*);
