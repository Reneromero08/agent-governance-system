/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, recursive TreeEval with fixed-width B5 gates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recursive guest calibration under the original parent rule

kernel-compact.o exports this default symbol. The caller supplies a slice
of 17 words, 2^height read-only 17-bit leaves, a disjoint readout counter
and sufficient normal stack. Verified heights 0 through 10. Set grouped
to zero for the usual top-bit-per-word layout or one for packed input.
*/
#ifndef CATALYTIC_TREE_H
#define CATALYTIC_TREE_H
unsigned b5_tree(volatile unsigned *slice, unsigned height, const unsigned *leaves,
                 unsigned *readouts, int grouped);
#endif
