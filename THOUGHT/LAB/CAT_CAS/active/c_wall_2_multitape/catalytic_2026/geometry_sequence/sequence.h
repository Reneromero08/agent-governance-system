/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, chained fixed-width phase operations under QEMU
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding finite AND kernels and two reversible tape layouts

Include after original.inc. The caller supplies s live words, input words,
an output accumulator and a length. No tape, bit or table is allocated here.
*/
#ifndef COMPASS_SEQUENCE_H
#define COMPASS_SEQUENCE_H
typedef uint32_t U;
typedef volatile U Cell;
enum mode { CELLS, DUPLICATE, NATIVE, EACH, ONCE };
#define TOP 0x80000000U
#define NOINLINE __attribute__((noinline,noclone))

static inline U group_read_phase_reg(Cell *t, U base, U width) {
    return t[base] & ((1U << width) - 1U);
}
static inline void group_phase_xor_tape(Cell *t, U base, U width, U mask) {
    t[base] ^= mask & ((1U << width) - 1U);
}
#include "grouped.inc"

/* Disjoint transpositions. i=0 swaps two different bits of the same word.
 * Displaced payload stays on tape. Applying this twice recovers every bit. */
static NOINLINE void transpose(Cell *t, U s) {
    for (U i=0; i<s; ++i) {
        U diff = ((t[0] >> i) ^ (t[i] >> 31)) & 1U;
        t[0] ^= diff << i;
        t[i] ^= diff << 31;
    }
}

static NOINLINE U cells_step(Cell *t, U s, U x, U y) {
    if (s==17) exec_b5_on_phase_tape(t,0,x,&y,0,0);
    else if (s==11) y ^= exec_b4_p1_on_phase_tape(t,0,x) << 31;
    else y ^= exec_ten_p1_on_phase_tape(t,0,x) << 31;
    return y;
}

static NOINLINE U grouped_step(Cell *t, U s, U x, U y) {
    if (s==17) group_exec_b5_on_phase_tape(t,0,x,&y,0,0);
    else if (s==11) y ^= group_exec_b4_p1_on_phase_tape(t,0,x) << 31;
    else y ^= group_exec_ten_p1_on_phase_tape(t,0,x) << 31;
    return y;
}

/* The same operation body is used in timed and checked sequences.
 * The caller may define a per-step verification hook for the latter. */
#ifndef CHECK_STEP
#define CHECK_STEP(t,s,packed,i,y) ((void)0)
#endif
static inline U sequence(Cell *t, U s, const U *input, U n, U y, enum mode mode, int check) {
    if (mode==ONCE) transpose(t,s);
    for (U i=0; i<n; ++i) {
        U x = input[i] ^ (y >> 31);
        if (mode==EACH) transpose(t,s);
        y = mode<=DUPLICATE ? cells_step(t,s,x,y) : grouped_step(t,s,x,y);
        if (mode==EACH) transpose(t,s);
        if (check) CHECK_STEP(t,s,mode==ONCE || mode==NATIVE,i,y);
    }
    if (mode==ONCE) transpose(t,s);
    return y;
}
#endif
