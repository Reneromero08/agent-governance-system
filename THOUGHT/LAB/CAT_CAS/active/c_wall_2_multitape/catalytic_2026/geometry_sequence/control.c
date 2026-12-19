/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, chained fixed-width phase operations under QEMU
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding finite AND kernels and two reversible tape layouts

Separate calibration boot. Keep the timing binary unchanged.
*/
#define kmain benchmark_entry
#include "guest.c"
#undef kmain

void kmain(void) {
    serial_init();
    controls();
    U measurements[513];
    for (U i=0;i<513;++i) {
        uint64_t a=ticks(), delta=ticks()-a;
        REQUIRE(delta<=0xffffffffULL);
        measurements[i]=(U)delta;
    }
    /* Live chain. Set bit 2 of each input to zero, so either feedback
     * value gives AND4=0. Two wrong y flips cancel only at the end. */
    U seed=0xf00d03U, first=0x45320857U, y=first;
    transpose(TAPE,10);
    for (U i=0;i<N;++i) {
        U raw=randomize(&seed)&11U;
        y=grouped_step(TAPE,10,raw^(y>>31),y);
        if (i==0 || i==128) y ^= TOP;
        answer[i]=first;
        check_step(TAPE,10,1,i,y);
        REQUIRE(matches(TAPE,10,1));
    }
    REQUIRE(y==first && bad==128 && prefixes==N);
    transpose(TAPE,10);
    guard();
    sha256_bytes((const uint8_t *)TAPE,TAPE_BYTES,final_sha);
    REQUIRE(sha_eq(initial_sha,final_sha));
    serial_puts("TICKS");
    for (U i=0;i<513;++i) number(measurements[i]);
    serial_puts("\nCONTROL"); number(bad); number(prefixes);
    serial_putc(' '); serial_put_sha(final_sha); serial_putc('\n');
    outb(0xF4,0);
}
