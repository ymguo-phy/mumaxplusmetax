#pragma once

#include "datatypes.hpp"
#include "newell_qualifiers.hpp"

/** Computes demagkernel component Nxx using Newell's method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @see https://doi.org/10.1029/93JB00694
 */
MUMAXPLUS_NEWELL_FN real calcNewellNxx(int3 idx, real3 cellsize);

/** Computes demagkernel component Nyy using Newell's method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @see https://doi.org/10.1029/93JB00694
 */
MUMAXPLUS_NEWELL_FN real calcNewellNyy(int3 idx, real3 cellsize);

/** Computes demagkernel component Nzz using Newell's method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @see https://doi.org/10.1029/93JB00694
 */
MUMAXPLUS_NEWELL_FN real calcNewellNzz(int3 idx, real3 cellsize);

/** Computes demagkernel component Nxy using Newell's method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @see https://doi.org/10.1029/93JB00694
 */
MUMAXPLUS_NEWELL_FN real calcNewellNxy(int3 idx, real3 cellsize);

/** Computes demagkernel component Nxz using Newell's method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @see https://doi.org/10.1029/93JB00694
 */
MUMAXPLUS_NEWELL_FN real calcNewellNxz(int3 idx, real3 cellsize);

/** Computes demagkernel component Nyx using Newell's method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @see https://doi.org/10.1029/93JB00694
 */
MUMAXPLUS_NEWELL_FN real calcNewellNyx(int3 idx, real3 cellsize);

/** Computes demagkernel component Nyz using Newell's method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @see https://doi.org/10.1029/93JB00694
 */
MUMAXPLUS_NEWELL_FN real calcNewellNyz(int3 idx, real3 cellsize);

/** Computes demagkernel component Nzx using Newell's method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @see https://doi.org/10.1029/93JB00694
 */
MUMAXPLUS_NEWELL_FN real calcNewellNzx(int3 idx, real3 cellsize);

/** Computes demagkernel component Nzy using Newell's method.
 *  @param idx       distance (in cells) between the source and destiny cell
 *  @param cellsize  cellsize of the grid
 *  @see https://doi.org/10.1029/93JB00694
 */
MUMAXPLUS_NEWELL_FN real calcNewellNzy(int3 idx, real3 cellsize);
