/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, faster fixed-work B5 under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits

The build specializes one slot or leaves all six factored. The XOR of
the six word contributions defers parity until the end of the step.
*/
#include "original.inc"
#include "../geometry_sequence/sequence.h"
#include "packed.inc"
#ifndef RANKED
#define RANKED 0
#define EXTRA -1
#endif
#define MASK17 131071U
#define INLINE static inline __attribute__((always_inline))

#ifdef OBSERVE
static void audit_before(Cell *,U);
static void audit_after(Cell *);
static void audit_begin(Cell *,U);
static void audit_read(U,U);
#endif

INLINE U contribution(U j,U v) {
#ifdef OBSERVE
    audit_read(j,v);
#endif
#if DIRECT < 6
    if (j==DIRECT) return (bits[v>>5]>>(v&31))&1U;
#endif
    U i=j-(j>DIRECT);
#if RANKED == 3
    if (j==3) {
        const U *c=hi3[v>>7], *d=lo3[v&127];
        return (c[0]&d[0]) ^ (c[1]&d[1]);
    }
    i-=j>3;
#endif
    U h=v>>9, l=v&511;
#if RANKED >= 2
    if (j==2) {h=v&255; l=v>>8;}
#endif
    const U *a=from_high[i][h], *b=from_low[i][l];
#if RANKED
    if (j>=1 && j<=RANKED) return (a[0]&b[0]) ^ (a[1]&b[1]);
#endif
    return (shared_high[h]&b[0]) ^ (a[0]&shared_low[l]) ^ (a[1]&b[1]);
}

INLINE U lookup(U j,U v,U kind) {
    (void)kind;
    return (U)__builtin_parity(contribution(j,v));
}

INLINE void update(Cell *t,U before,U after) {
#ifdef OBSERVE
    audit_before(t,before^after);
#else
    (void)before;
#endif
    t[0]=after;
#ifdef OBSERVE
    audit_after(t);
#endif
}

INLINE void apply(Cell *t,U k) {
    U word=t[0], v=word&MASK17, next;
    if (k<2) next=v;
    else if (k<4) next=(v&~1023U)|((v&31)<<5)|((v>>5)&31);
    else if (k<6) {
        U d=k==4?5:10;
        next=(v&~32767U)|((v&32767)>>d)|((v<<(15-d))&32767);
    }
#if EXTRA >= 0
    else if (k==6+EXTRA) next=wider[v&511]^wider[512+(v>>9)];
    else {
        const U *m=matrix[k-6-(k>6+EXTRA)];
#else
    else {
        const U *m=matrix[k-6];
#endif
#if WIDE
        next=m[v&511]^m[512+(v>>9)];
#else
        next=m[v&63]^m[64+((v>>6)&63)]^m[128+(v>>12)];
#endif
    }
    update(t,word,(word&~MASK17)|next);
}

INLINE void shift(Cell *t,U delta) {
    U word=t[0];
    update(t,word,word^delta);
}

INLINE U read_slot(Cell *t,U j) {
    return contribution(j,t[0]&MASK17);
}

#ifdef SIMPLE
INLINE U displacement(U j,U low) {
    if (j<3) return low<<(5*j);
    return shifts[j-3][low];
}
#else
#define displacement(j,low) shifts[j][low]
#endif

#define VISIT(j) do { \
    if (active) { \
        apply(t,2*(j)); \
        apply(t,2*(j)+1); \
        shift(t,displacement(j,low)); \
    } \
    dot^=read_slot(t,(j)+1); \
    if (active) shift(t,displacement(j,low)); \
} while (0)

static NOINLINE U step17(Cell *t,U x,U y) {
    U low=x&31,active=(x>>5)==4095;
    U dot=read_slot(t,0);
#if SPLIT
    if (!active) {
        dot^=read_slot(t,1);
        dot^=read_slot(t,2);
        dot^=read_slot(t,3);
        dot^=read_slot(t,4);
        dot^=read_slot(t,5);
        return y^((U)__builtin_parity(dot)<<31);
    }
#endif
    VISIT(0); VISIT(1); VISIT(2); VISIT(3); VISIT(4);
    return y^((U)__builtin_parity(dot)<<31);
}
#undef VISIT
