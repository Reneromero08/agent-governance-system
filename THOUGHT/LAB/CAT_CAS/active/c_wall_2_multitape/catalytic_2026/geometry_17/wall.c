/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, 17-bit fixed-width guest readouts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding finite B5 guest calibration on chained inputs

Equal-work wall clock cross-check of the three standalone kernel objects.
No guest timestamps contribute to the host clock reading.
*/
#define kmain sequence_example
#include "../geometry_sequence/guest.c"
#undef kmain
extern U b5_chain(Cell *,const U *,U,U,int);

void kmain(void) {
    serial_init();
    controls();
    serial_puts("BEGIN WALL"); number(PLAN); serial_putc('\n');
    U v=0x97014b23U, digest=2166136261U;
    for (U j=0;j<256;++j) {
        U pos=randomize(&v)%(TAPE_CELLS-16);
        Cell *t=TAPE+pos;
        start=t[0];
        U first=make_inputs(2,randomize(&v));
        U y=b5_chain(t,input,N,first,0);
        REQUIRE(y==answer[N-1] && matches(t,17,0));
        digest=(digest^signature)*16777619U;
        digest=(digest^y)*16777619U;
    }
    guard();
    sha256_bytes((const uint8_t *)TAPE,TAPE_BYTES,final_sha);
    REQUIRE(sha_eq(initial_sha,final_sha));
    serial_puts("PASS WALL 65536"); number(digest); serial_putc(' ');
    serial_put_sha(final_sha); serial_putc('\n');
    outb(0xF4,0);
}
