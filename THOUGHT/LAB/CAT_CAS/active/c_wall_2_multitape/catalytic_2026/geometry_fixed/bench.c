/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, fixed-work B5 under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits

The original and fixed kernels are linked into separate images. Each seed
produces the same trees, order and register words for both kernels.
*/
#include "original.inc"
#include "../geometry_tree/tree.h"
typedef uint32_t U;
#define TAPE ((volatile U *)TAPE_ADDR)
#define SLICE (TAPE+32)
#define FULL 131071U
static U leaves[2][1024];

static U draw(U *v) {
    U x=*v;
    x^=x<<13; x^=x>>17; x^=x<<5;
    return *v=x;
}
static void shuffle(U *a,U n,U *v) {
    while (n>1) {
        U k=draw(v)%n, tmp=a[k];
        a[k]=a[--n]; a[n]=tmp;
    }
}
static void number(U x) { serial_putc(' '); serial_put_u32(x); }
static void require(int test) {
    if (!test) { serial_putc('E'); outb(0xf4,1); for(;;) {} }
}
static inline uint64_t ticks(void) {
    U a,b;
    __asm__ volatile ("lfence; rdtsc; lfence" : "=a"(a),"=d"(b) :: "memory");
    return ((uint64_t)b<<32)|a;
}
static U advance(U x) { return x*1664525U+1013904223U; }
static U given(U v,U i,U r) {
    if (i>=32 && i<49) return (v&0x7fffffffU)|(((r>>(i-32))&1U)<<31);
    return v;
}
static void verify(U seed,U r) {
    U v=seed;
    for (U i=0;i<1024;++i) {
        v=advance(v);
        require(TAPE[i]==given(v,i,r));
    }
}
static U random_mask(U *v,U n,U ones) {
    U bits[9],mask=0;
    for (U i=0;i<n;++i) bits[i]=i;
    shuffle(bits,n,v);
    for (U i=0;i<ones;++i) mask|=1U<<bits[i];
    return mask;
}
void kmain(void) {
    serial_init();
    U v=0x754ca4b1U^(SEED*0x9e3779b9U);
    for (U i=0;i<1024;++i) {
        leaves[0][i]=draw(&v)&FULL;
        leaves[1][i]=i%8<2?FULL:131040U|(draw(&v)&31);
    }
    U cases[180],salt=draw(&v);
    for (U i=0;i<180;++i) cases[i]=i;
    serial_putc('B'); number(SEED); number(salt); serial_putc('\n');
    for (U pass=0;pass<4;++pass) {
        shuffle(cases,180,&v);
        for (U i=0;i<180;++i) {
            U id=cases[i], kind=id/90, hi=(id%90)/10,lo=id%10;
            U a=random_mask(&v,8,hi);
            U r=(a<<9)|random_mask(&v,9,lo);
            U z=salt;
            for (U j=0;j<1024;++j) {
                z=advance(z);
                TAPE[j]=given(z,j,r);
            }
            U calls=0;
            U check=b5_tree(SLICE,10,leaves[kind],&calls,0);
            require(calls==6138);
            verify(salt,r);
            calls=0;
            uint64_t t=ticks();
            U root=b5_tree(SLICE,10,leaves[kind],&calls,0);
            uint64_t dt=ticks()-t;
            require(dt>0 && dt<=0xffffffffULL && root==check && calls==6138);
            verify(salt,r);
            if (pass) {
                serial_putc('T'); number(pass); number(id); number(r);
                number(root); number((U)dt); serial_putc('\n');
            }
        }
    }
    serial_putc('P'); serial_putc('\n');
    outb(0xf4,0);
}
