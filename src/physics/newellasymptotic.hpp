#pragma once

#include "datatypes.hpp"
#include "newell_qualifiers.hpp"
#include "gpubuffer.hpp"

/** Computes demagkernel component Nxx using asymptotic method.
 *  @param idx          distance (in cells) between the source and destiny cell
 *  @param cellsize     cellsize of the grid
 *  @param order the order of the approximation
 *  @see https://math.nist.gov/~MDonahue/talks/mmm2020-talk.pdf
 */
MUMAXPLUS_NEWELL_FN real calcAsymptoticNxx(int3 idx, real3 cellsize, int order);

/** Computes demagkernel component Nyy using asymptotic method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @param order the order of the approximation
 *  @see https://math.nist.gov/~MDonahue/talks/mmm2020-talk.pdf
 */
MUMAXPLUS_NEWELL_FN real calcAsymptoticNyy(int3 idx, real3 cellsize, int order);

/** Computes demagkernel component Nzz using asymptotic method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @param order the order of the approximation
 *  @see https://math.nist.gov/~MDonahue/talks/mmm2020-talk.pdf
 */
MUMAXPLUS_NEWELL_FN real calcAsymptoticNzz(int3 idx, real3 cellsize, int order);

/** Computes demagkernel component Nxy using asymptotic method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @param order the order of the approximation
 *  @see https://math.nist.gov/~MDonahue/talks/mmm2020-talk.pdf
 */
MUMAXPLUS_NEWELL_FN real calcAsymptoticNxy(int3 idx, real3 cellsize, int order);

/** Computes demagkernel component Nxz using asymptotic method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @param order the order of the approximation
 *  @see https://math.nist.gov/~MDonahue/talks/mmm2020-talk.pdf
 */
MUMAXPLUS_NEWELL_FN real calcAsymptoticNxz(int3 idx, real3 cellsize, int order);

/** Computes demagkernel component Nyx using asymptotic method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @param order the order of the approximation
 *  @see https://math.nist.gov/~MDonahue/talks/mmm2020-talk.pdf
 */
MUMAXPLUS_NEWELL_FN real calcAsymptoticNyx(int3 idx, real3 cellsize, int order);

/** Computes demagkernel component Nyz using asymptotic method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @param order the order of the approximation
 *  @see https://math.nist.gov/~MDonahue/talks/mmm2020-talk.pdf
 */
MUMAXPLUS_NEWELL_FN real calcAsymptoticNyz(int3 idx, real3 cellsize, int order);

/** Computes demagkernel component Nzx using asymptotic method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @param order the order of the approximation
 *  @see https://math.nist.gov/~MDonahue/talks/mmm2020-talk.pdf
 */
MUMAXPLUS_NEWELL_FN real calcAsymptoticNzx(int3 idx, real3 cellsize, int order);

/** Computes demagkernel component Nzy using asymptotic method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @param order the order of the approximation
 *  @see https://math.nist.gov/~MDonahue/talks/mmm2020-talk.pdf
 */
MUMAXPLUS_NEWELL_FN real calcAsymptoticNzy(int3 idx, real3 cellsize, int order);
