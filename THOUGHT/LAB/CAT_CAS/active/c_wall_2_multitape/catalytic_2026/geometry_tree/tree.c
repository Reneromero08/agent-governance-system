/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, recursive TreeEval with fixed-width B5 gates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recursive guest calibration under the original parent rule

Freestanding recursive entry point. MODE=2 builds the compact shared-slice
implementation. Its tape argument is exactly 17 live words. If grouped is
zero, convert on tree entry and restore the external layout on exit.
*/
#ifndef MODE
#define MODE 2
#endif
#ifndef ENTRY
#define ENTRY b5_tree
#endif
#if MODE == 1
#define PLAN 0
#else
#define PLAN 1
#endif
#include "step.inc"

#if MODE == 1 || MODE == 2
#define SHARED 1
#define BASE(h) 0U
#else
#define SHARED 0
#define BASE(h) (((h)*32U)%(TAPE_CELLS-32U))
#endif

#ifdef TRACE
extern void tree_check(U,U,U,U,U,U,U,U,U,Cell *);
#endif

static NOINLINE U gate(Cell *t,U x,U y) {
#if MODE == 0
    exec_b5_on_phase_tape(t,0,x,&y,0,0);
    return y;
#elif MODE == 1 || MODE == 2
    return step17(t,x,y);
#elif MODE == 3
    /* Original addresses and phase bit positions, compact readout only. */
    return fast_step(t,x,y,9,6,1,1,0);
#elif MODE == 4
    transpose(t,17);
    y=step17(t,x,y);
    transpose(t,17);
    return y;
#else
#error Invalid tree mode
#endif
}
#include "recursive.inc"

U ENTRY(Cell *t,U h,const U *leaves,U *calls,int grouped) {
    if (SHARED && h && !grouped) transpose(t,17);
    U root=visit(t,h,0,leaves,calls);
    if (SHARED && h && !grouped) transpose(t,17);
    return root;
}

#ifdef FLAT
/* Benchmark only. Replay the same gate inputs in postorder with the same
 * fresh output word at every parent and one layout conversion pair. */
U FLAT(Cell *t,U count,const U *inputs) {
    U acc=0;
    transpose(t,17);
    for (U i=0;i<count;++i) acc ^= gate(t,inputs[i],0x13572468U);
    transpose(t,17);
    return acc;
}
#endif
