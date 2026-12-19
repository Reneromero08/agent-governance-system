/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, 17-bit fixed-width guest readouts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding finite B5 guest calibration on chained inputs
*/
#define kmain sequence_example
#include "../geometry_sequence/guest.c"
#undef kmain
#include "optimized.h"
typedef U (*operation)(Cell *, U, U);
static NOINLINE U cells(Cell *t,U x,U y) { return cells_step(t,17,x,y); }
static NOINLINE U prior(Cell *t,U x,U y) { return grouped_step(t,17,x,y); }
#define VARIANT(name,r,g,sh,c,u) static NOINLINE U name(Cell *t,U x,U y) { \
    return fast_step(t,x,y,r,g,sh,c,u); \
}
#include "variants.inc"

static NOINLINE U chain(operation fn,Cell *t,U y,int codec,int packed,int check) {
    if (codec) transpose(t,17);
    for (U i=0;i<N;++i) {
        y=fn(t,input[i]^(y>>31),y);
        if (check) check_step(t,17,packed,i,y);
    }
    if (codec) transpose(t,17);
    return y;
}

static void paired(U scenario,U rep,U seed) {
    U pos=randomize(&seed)%(TAPE_CELLS-16);
    Cell *t=TAPE+pos;
    start=t[0];
    U first=make_inputs(scenario,seed);
    U order[COUNT],times[COUNT];
    for (U i=0;i<COUNT;++i) order[i]=i;
    shuffle(order,COUNT,&seed);
    for (U k=0;k<COUNT;++k) {
        U arm=order[k];
        int packed=layout[arm]!=0, native=layout[arm]==2;
        operation fn=functions[arm];
        if (native) transpose(t,17);
        REQUIRE(matches(t,17,native));
        U y=chain(fn,t,first,packed&&!native,packed,1);
        REQUIRE(y==answer[N-1] && !bad && matches(t,17,native));
        uint64_t begin=ticks();
        y=chain(fn,t,first,packed&&!native,packed,0);
        uint64_t elapsed=ticks()-begin;
        REQUIRE(elapsed && elapsed<=0xffffffffULL);
        times[k]=(U)elapsed;
        REQUIRE(y==answer[N-1] && matches(t,17,native));
        if (native) transpose(t,17);
        guard();
    }
    if (rep) {
        serial_puts("PAIR");
        number(scenario); number(rep); number(pos); number(first); number(answer[N-1]); number(signature);
        for (U k=0;k<COUNT;++k) { number(order[k]); number(times[k]); }
        serial_putc('\n');
    }
}

void kmain(void) {
    serial_init();
    controls();
    serial_puts("BEGIN"); number(BOOT); serial_putc(' '); serial_put_sha(initial_sha); serial_putc('\n');
    U v=0xd31f75b1U ^ (BOOT*0x9e3779b9U);
    U scenarios[]={2,3,4};
    U empty[129];
    for (U i=0;i<129;++i) {
        uint64_t a=ticks();
        empty[i]=(U)(ticks()-a);
    }
    for (U i=1;i<129;++i) {
        U x=empty[i],j=i;
        while (j && empty[j-1]>x) { empty[j]=empty[j-1]; --j; }
        empty[j]=x;
    }
    for (U rep=0;rep<=REPEATS;++rep) {
        shuffle(scenarios,3,&v);
        for (U i=0;i<3;++i) paired(scenarios[i],rep,randomize(&v));
    }
    guard();
    sha256_bytes((const uint8_t *)TAPE,TAPE_BYTES,final_sha);
    REQUIRE(sha_eq(initial_sha,final_sha) && !bad);
    serial_puts("PASS"); number(prefixes); number(empty[64]); serial_putc(' '); serial_put_sha(final_sha);
    serial_putc('\n');
    outb(0xF4,0);
}
