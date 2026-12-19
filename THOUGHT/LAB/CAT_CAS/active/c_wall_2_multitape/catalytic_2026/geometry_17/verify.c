/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, 17-bit fixed-width guest readouts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding finite B5 guest calibration on chained inputs

A separate control image owns the truth array. It is never linked into
either timing or standalone production-size images.
*/
#define kmain sequence_example
#include "../geometry_sequence/guest.c"
#undef kmain
#include "optimized.h"

static uint8_t reference[1U<<17];

void kmain(void) {
    serial_init();
    controls();
    serial_puts("BEGIN VERIFY\n");
    U bad_mask=0;
    for (U j=0;j<6;++j) {
        for (U v=0;v<=LOW;++v) reference[v]=0;
        for (U k=B5_F_OFF[j];k<B5_F_OFF[j+1];++k) reference[B5_F_MONS[k]] ^= 1;
        for (U b=1;b<=LOW;b*=2)
            for (U v=0;v<=LOW;++v) if (v&b) reference[v] ^= reference[v^b];
        for (U v=0;v<=LOW;++v) {
            U want=reference[v];
            REQUIRE(lookup(j,v,7)==want && lookup(j,v,8)==want);
            REQUIRE(lookup(j,v,9)==want && lookup(j,v,17)==want);
            bad_mask += lookup(j,v^1,17)!=want;
        }
    }
    REQUIRE(bad_mask>0);
    for (U j=0;j<5;++j) {
        for (U x=0;x<32;++x) REQUIRE(shifts[j][x]==displacement(j,x));
        for (U k=2*j;k<=2*j+1;++k) {
            const U *rows=k&1?B5_GL_INV[j]:B5_GL_FWD[j];
            for (U v=0;v<=LOW;++v) {
                U want=0;
                for (U i=0;i<17;++i) want |= (U)__builtin_parity(rows[i]&v)<<i;
                REQUIRE(linear(k,v,6)==want && linear(k,v,9)==want);
                REQUIRE(linear(k^1,want,6)==v && linear(k^1,want,9)==v);
            }
        }
    }
    guard();
    serial_puts("PASS VERIFY 786432 1310720 160"); number(bad_mask);
    serial_putc(' '); serial_put_sha(initial_sha); serial_putc('\n');
    outb(0xF4,0);
}
