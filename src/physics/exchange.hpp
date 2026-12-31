#pragma once

#include "quantityevaluator.hpp"

class Ferromagnet;
class Field;

bool exchangeAssuredZero(const Ferromagnet*);
Field evalExchangeField(const Ferromagnet*);
#ifdef MUMAXPLUS_V10
// Only call evalUniformFilmExchange when the current magnet passes this guard.
bool canUseUniformFilmExchange(const Ferromagnet*);
Field evalUniformFilmExchange(const Ferromagnet*, real3 bias);
#endif
Field evalExchangeEnergyDensity(const Ferromagnet*);
real evalExchangeEnergy(const Ferromagnet*);

FM_FieldQuantity exchangeFieldQuantity(const Ferromagnet*);
FM_FieldQuantity exchangeEnergyDensityQuantity(const Ferromagnet*);
FM_ScalarQuantity exchangeEnergyQuantity(const Ferromagnet*);

// returns the maximal angle between exchange coupled cells
real evalMaxAngle(const Ferromagnet*);
FM_ScalarQuantity maxAngle(const Ferromagnet*);
