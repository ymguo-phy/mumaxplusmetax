#pragma once

#include "quantityevaluator.hpp"

class Ferromagnet;
class Field;

Field evalEffectiveField(const Ferromagnet*);
#ifdef MUMAXPLUS_V13
// Returns the LLG torque when fused, otherwise the full effective field.
Field evalFieldForLlg(const Ferromagnet*, bool& fused);
#endif
FM_FieldQuantity effectiveFieldQuantity(const Ferromagnet*);
