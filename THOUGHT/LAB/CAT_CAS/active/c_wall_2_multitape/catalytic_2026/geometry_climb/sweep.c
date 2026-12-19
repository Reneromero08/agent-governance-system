/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, faster fixed-work B5 under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits

Link the unchanged timed object. Visit all starting registers on three
one-parent trees. Check the full 17-word slice after every return.
*/
#include "original.inc"
#include "../geometry_tree/tree.h"
typedef uint32_t U;
#define TAPE ((volatile U *)TAPE_ADDR)
#define FULL 131071U

static void insist(int ok) {
    if (!ok) { serial_puts("FAIL\n"); outb(0xf4,1); for (;;) {} }
}

static U payload(U i) {
    return 0xd5327b19U^((i+1)*0x9e3779b9U);
}

void kmain(void) {
    serial_init();
    for (U i=0;i<1024;i++) TAPE[i]=payload(i);
    volatile U *s=TAPE+32;
    U count=0;
    for (U r=0;r<=FULL;r++) {
        U v=(payload(32)&~FULL)|r;
        s[0]=v;
        for (U k=0;k<3;k++) {
            U left=k==0 ? (r&65535) : k==1 ? FULL : 131040U|(r%31);
            U leaves[2]={left,FULL}, calls=0;
            U root=b5_tree(s,1,leaves,&calls,1);
            U expect=((left^(FULL<<1))&131070U)|(left==FULL);
            insist(root==expect && calls==6 && s[0]==v);
            for (U i=1;i<17;i++) insist(s[i]==payload(32+i));
            count++;
        }
    }
    s[0]=payload(32);
    for (U i=0;i<1024;i++) insist(TAPE[i]==payload(i));
    serial_puts("PASS SWEEP "); serial_put_u32(count); serial_putc('\n');
    outb(0xf4,0);
}
