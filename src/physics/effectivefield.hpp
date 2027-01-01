#pragma once

#include "quantityevaluator.hpp"

class Ferromagnet;
class Field;
#ifdef MUMAXPLUS_V21
#include <functional>
void prepareVolumeStep21(const Ferromagnet*, const std::function<void()>&);
#endif

#if defined(MUMAXPLUS_V20) && FP_PRECISION == SINGLE
class ButcherTableau;
bool tryFilmStep20(const Ferromagnet*, const ButcherTableau&, real dt);
#endif
Field evalEffectiveField(const Ferromagnet*);
#ifdef MUMAXPLUS_V13
// Returns the LLG torque when fused, otherwise the full effective field.
Field evalFieldForLlg(const Ferromagnet*, bool& fused);
#endif
FM_FieldQuantity effectiveFieldQuantity(const Ferromagnet*);
