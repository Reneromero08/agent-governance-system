/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, fixed-work B5 under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits

One fixed GF(2) inner product per slot. The two low words hold 32
coordinates each and the final word holds the remaining 5 + 14.
*/
#include "degree.inc"
INLINE U lookup(U j, U v, U kind) {
    (void)kind;
    U h=v>>9, l=v&511U;
    const U *a=from_high[j][h];
    const U *b=from_low[j][l];
    U dot=(shared_high[h]&b[0]) ^ (a[0]&shared_low[l]) ^ (a[1]&b[1]);
    return (U)__builtin_parity(dot);
}
