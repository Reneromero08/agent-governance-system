/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, fixed-work B5 under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits

Each image links just one evaluator. The truth check streams bytes in
hexadecimal, avoiding a second evaluator or a mutable truth buffer.
*/
#define PLAN 1
#include "step.inc"
static void number(U v) {serial_putc(' '); serial_put_u32(v);}
void kmain(void) {
    serial_init();
    for (U slot=0;slot<6;slot++) {
        serial_putc('F'); number(slot); serial_putc(' ');
        for (U v=0;v<131072;v+=8) {
            U result=0;
            for (U i=0;i<8;i++) result|=lookup(slot,v+i,9)<<i;
            serial_put_hex8((uint8_t)result);
        }
        serial_putc('\n');
    }
    serial_putc('P');serial_putc('\n');
    outb(0xf4,0);
}
