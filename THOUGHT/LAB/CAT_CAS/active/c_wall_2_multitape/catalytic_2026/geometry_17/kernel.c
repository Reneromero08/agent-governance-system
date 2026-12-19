/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, 17-bit fixed-width guest readouts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding finite B5 guest calibration on chained inputs

Freestanding single-variant entry point. Compile with -DPLAN=0,1,2
for the prior grouped loop, compact evaluator or direct evaluator.
*/
#include "original.inc"
#include "../geometry_sequence/sequence.h"
#include "optimized.h"

#if !defined(PLAN) || PLAN < 0 || PLAN > 2
#error choose PLAN 0, 1 or 2
#endif

static NOINLINE U step17(Cell *t,U x,U y) {
#if PLAN == 0
    return grouped_step(t,17,x,y);
#elif PLAN == 1
    return fast_step(t,x,y,9,6,1,0,0);
#else
    return fast_step(t,x,y,17,9,1,0,1);
#endif
}

/* t points at 17 live words. input is disjoint and contains n 17-bit
 * values. Leave grouped nonzero only if the caller already uses that layout.
 * The output's high bit feeds the next input and all other bits are preserved. */
U b5_chain(Cell *t, const U *input, U n, U y, int grouped) {
    if (!grouped) transpose(t,17);
    for (U i=0;i<n;++i) y=step17(t,input[i]^(y>>31),y);
    if (!grouped) transpose(t,17);
    return y;
}
