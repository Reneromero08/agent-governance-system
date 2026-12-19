/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, recursive TreeEval with fixed-width B5 gates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recursive guest calibration under the original parent rule

Matched process timing with exactly one tree implementation per guest.
*/
#include "original.inc"
#include "tree.h"
#if BOOT%3 == 0
#include "legacy.inc"
#endif
typedef uint32_t U;
static U leaves[1024];
static U draw(U *state) {
    U x=*state;
    x^=x<<13; x^=x>>17; x^=x<<5;
    return *state=x;
}

void kmain(void) {
    serial_init();
    serial_puts("BEGIN WALL "); serial_put_u32(BOOT%3); serial_putc('\n');
    volatile U *t=(volatile U *)TAPE_ADDR;
    U v=0x4c7eaa31U, calls=0, digest=2166136261U;
    uint8_t before[32],after[32];
    for (U k=0;k<64;++k) {
        for (U i=0;i<1024;++i) {
            t[i]=draw(&v);
            U x=draw(&v);
            leaves[i]=(k&1) ? ((i%8<2)?131071U:(131040U|(x&31))) : x&131071U;
        }
        sha256_bytes((const uint8_t *)TAPE_ADDR,TAPE_BYTES,before);
#if BOOT%3 == 0
        U root=tree_eval_b5_qemu(t,10,0,leaves,&calls);
#else
        U root=b5_tree(t+32,10,leaves,&calls,0);
#endif
        sha256_bytes((const uint8_t *)TAPE_ADDR,TAPE_BYTES,after);
        if (!sha_eq(before,after)) { outb(0xF4,1); return; }
        digest=(digest^root)*16777619U;
        serial_put_u32(root); serial_putc(' ');
    }
    serial_puts("\nPASS WALL "); serial_put_u32(calls); serial_putc(' ');
    serial_put_u32(digest); serial_putc(' '); serial_put_sha(after); serial_putc('\n');
    outb(0xF4,0);
}
