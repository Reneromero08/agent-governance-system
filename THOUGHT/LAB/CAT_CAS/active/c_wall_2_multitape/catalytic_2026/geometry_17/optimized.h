/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, 17-bit fixed-width guest readouts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding finite B5 guest calibration on chained inputs

After geometry_sequence/sequence.h. Select one constant combination of
readout representation, matrix tables, shift table and storage layout.
*/
#ifndef B5_OPTIMIZED_H
#define B5_OPTIMIZED_H
#include "fixed.inc"
#define INLINE static inline __attribute__((always_inline))
#define LOW 131071U

INLINE U lookup(U j, U v, U kind) {
    if (kind==0) return group_eval_b5_poly(j,v);
    if (kind==17) return (bits[j][v>>3]>>(v&7)) & 1U;
    U high=v>>kind, sub=high, byte=(v&((1U<<kind)-1))>>3, acc=0;
    for (;;) {
        if (kind==7) acc ^= coef7[id7[j][sub]][byte];
        if (kind==8) acc ^= coef8[id8[j][sub]][byte];
        if (kind==9) acc ^= coef9[id9[j][sub]][byte];
        if (!sub) break;
        sub=(sub-1)&high;
    }
    return (acc>>(v&7))&1U;
}

INLINE U linear(U k, U v, U width) {
    if (width==6)
        return mix6[k][v&63] ^ mix6[k][64+((v>>6)&63)] ^ mix6[k][128+(v>>12)];
    return mix9[k][v&511] ^ mix9[k][512+(v>>9)];
}

INLINE U displacement(U j, U low) {
    U delta=0;
    for (U c=0;c<5;++c) if ((low>>c)&1U) delta ^= B5_A[j][c];
    return delta;
}

INLINE U get17(Cell *t, int cells) {
    return cells ? read_phase_reg(t,0,17) : group_read_phase_reg(t,0,17);
}
INLINE void xor17(Cell *t, U delta, int cells) {
    if (cells) phase_xor_tape(t,0,17,delta);
    else group_phase_xor_tape(t,0,17,delta);
}
INLINE void mix17(Cell *t, U k, U width, int cells) {
    if (width==0) {
        const U *mat = (k&1)?B5_GL_INV[k/2]:B5_GL_FWD[k/2];
        group_phase_apply_gl(t,0,17,mat);
    } else {
        U r=get17(t,cells);
        xor17(t,r ^ linear(k,r,width),cells);
    }
}

INLINE U fast_step(Cell *t,U x,U y,U kind,U width,int use_shifts,int cells,int unroll) {
    U low=x&31, active=(x>>5)==4095;
    U parity=lookup(0,get17(t,cells),kind);
    if (unroll) {
        /* Constant slot indices let the compiler resolve table bases. */
#define VISIT(j) do { \
        if (active) { \
            mix17(t,2*(j),width,cells); \
            mix17(t,2*(j)+1,width,cells); \
            xor17(t,shifts[j][low],cells); \
        } \
        parity ^= lookup((j)+1,get17(t,cells),kind); \
        if (active) xor17(t,shifts[j][low],cells); \
    } while (0)
        VISIT(0); VISIT(1); VISIT(2); VISIT(3); VISIT(4);
#undef VISIT
    } else {
        for (U j=0;j<5;++j) {
            U delta=0;
            if (active) {
                mix17(t,2*j,width,cells);
                mix17(t,2*j+1,width,cells);
                delta=use_shifts ? shifts[j][low] : displacement(j,low);
                xor17(t,delta,cells);
            }
            parity ^= lookup(j+1,get17(t,cells),kind);
            if (active) xor17(t,delta,cells);
        }
    }
    return y ^ (parity<<31);
}
#endif
