/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, causal B5 versus inline direct evaluation under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits

One recursive traversal for all arms. The direct arm is free to inline
the predicate and has no tape argument in the recursive call.
*/
#if DIRECT_ARM
#include "original.inc"
typedef uint32_t U;
typedef volatile U Cell;
#define NOINLINE __attribute__((noinline,noclone))
#define SLICE
#define FORWARD
#else
#include "step.inc"
#define SLICE Cell *t,
#define FORWARD t,
#endif

#define FULL 131071U
#if AUDIT
extern void failed(void);
U visits, signature, intervention;
#endif

static inline U rot(U x,U n) {
    return ((x<<n)|(x>>(17-n)))&FULL;
}

static NOINLINE U visit(SLICE const U *leaves,U h,U family) {
    if (!h) return *leaves;
    U a=visit(FORWARD leaves,h-1,family);
    U b=visit(FORWARD leaves+(1U<<(h-1)),h-1,family);
    U x;
    if (family) {
        U z=a^rot(b,11);
        x=z|rot(z,1)|rot(z,2)|rot(z,3);
    } else {
        x=a|b|rot(a,5)|rot(b,9);
    }
#if DIRECT_ARM
    U hit=(x==FULL);
#else
#if AUDIT
    U before=t[0];
#endif
    U hit=step17(t,x,0)>>31;
#if AUDIT
    if (hit!=(x==FULL) || t[0]!=before) failed();
#endif
#endif
#if AUDIT
    visits++;
    if (intervention==1) hit=0;
    else if ((intervention>>1)==h) hit=intervention&1;
#endif
    U y=rot(a^((a<<5)&FULL),3)^rot(b,7)^((0U-hit)&0x12d6bU);
#if AUDIT
    signature=((signature^x)*16777619U^y)*16777619U;
#endif
    return y;
}

U evaluate(Cell *t,const U *leaves,U h,U family) {
#if DIRECT_ARM
    (void)t;
    return visit(leaves,h,family);
#else
    transpose(t,17);
    U root=visit(t,leaves,h,family);
    transpose(t,17);
    return root;
#endif
}
