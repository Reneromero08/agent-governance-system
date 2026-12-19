/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, chained fixed-width phase operations under QEMU
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding finite AND kernels and two reversible tape layouts
*/
#include "original.inc"
static void check_step(volatile uint32_t *, uint32_t, int, uint32_t, uint32_t);
#define CHECK_STEP check_step
#include "sequence.h"

#define TAPE ((Cell *)TAPE_ADDR)
#define N 256U
static U input[N], answer[N], start, offset, bad, prefixes, signature;
static uint8_t initial_sha[32], final_sha[32];

static U advance(U v) { return v * 1664525U + 1013904223U; }
static U randomize(U *seed) {
    U v = *seed;
    v ^= v << 13;
    v ^= v >> 17;
    v ^= v << 5;
    return *seed = v;
}

static void number(U v) { serial_putc(' '); serial_put_u32(v); }
static void insist(int ok, U line) {
    if (!ok) {
        serial_puts("ERROR"); number(line); serial_putc('\n');
        outb(0xF4,1);
        for (;;) {}
    }
}
#define REQUIRE(x) insist((x),__LINE__)

/* Independently reconstruct expected values by index. No backup tape. */
static int matches(Cell *t, U s, int packed) {
    U v=start, bits=0;
    for (U i=0;i<s;++i) {
        if (packed) bits |= (v >> 31) << i;
        v=advance(v);
    }
    v=start;
    for (U i=0;i<s;++i) {
        U want=v;
        if (packed) {
            want = (v & ~TOP) | (((start >> i) & 1U) << 31);
            if (!i) want = (want & ~((1U<<s)-1)) | bits;
        }
        if (t[i]!=want) return 0;
        v=advance(v);
    }
    return 1;
}
static void check_step(Cell *t, U s, int packed, U i, U y) {
    if (answer[offset+i]!=y || !matches(t,s,packed)) ++bad;
    ++prefixes;
}

static void guard(void) {
    U v=0xc0ffee42;
    for (U i=0;i<TAPE_CELLS;++i) {
        v=advance(v);
        REQUIRE(TAPE[i]==v);
    }
}

static void controls(void) {
    /* Verify every basis bit of the storage permutation in each width. */
    for (U s=10;s<=17;s+=(s==10?1:6)) {
        for(U bit=0;bit<32*s;++bit) {
            for (U i=0;i<s;++i) TAPE[i]=0;
            TAPE[bit/32]=1U<<(bit%32);
            transpose(TAPE,s);
            U image = bit<s ? 32*bit+31 : (bit%32==31 ? bit/32 : bit);
            for (U i=0;i<s;++i)
                REQUIRE(TAPE[i]==(i==image/32 ? 1U<<(image%32) : 0U));
            transpose(TAPE,s);
            for (U i=0;i<s;++i)
                REQUIRE(TAPE[i]==(i==bit/32 ? 1U<<(bit%32) : 0U));
        }
    }
    U v=0xc0ffee42;
    for (U i=0;i<TAPE_CELLS;++i) TAPE[i]=v=advance(v);
    start=TAPE[0];
    sha256_bytes((const uint8_t *)TAPE,TAPE_BYTES,initial_sha);
    /* Existing guest negative control leaves its last active shift applied. */
    U y=0;
    exec_b5_on_phase_tape(TAPE,0,131071,&y,1,0);
    sha256_bytes((const uint8_t *)TAPE,TAPE_BYTES,final_sha);
    REQUIRE(!matches(TAPE,17,0) && !sha_eq(initial_sha,final_sha));
    U sh=0;
    for (U j=0;j<5;++j) sh ^= B5_A[4][j];
    phase_xor_tape(TAPE,0,17,sh);
    guard();
    /* Two cancelling errors at consecutive prefixes leave a correct final word. */
    offset=0;
    answer[0]=answer[1]=0;
    check_step(TAPE,10,0,0,TOP);
    check_step(TAPE,10,0,1,0);
    REQUIRE(bad==1);
    bad=prefixes=0;
}

/* 32-bit guest, little-endian x86 TSC exposed by this Lab QEMU profile.
 * Barriers keep C memory operations inside the measured interval. */
static inline uint64_t ticks(void) {
    U lo,hi;
    __asm__ volatile("lfence; rdtsc; lfence" : "=a"(lo),"=d"(hi) :: "memory");
    return ((uint64_t)hi<<32)|lo;
}

static void shuffle(U *a, U n, U *seed) {
    while (n>1) {
        U i=randomize(seed)%n, v=a[i];
        a[i]=a[n-1]; a[--n]=v;
    }
}

static U make_inputs(U scenario, U seed) {
    U y=randomize(&seed), first=y;
    signature=2166136261U;
    for (U i=0;i<N;++i) {
        U u=randomize(&seed);
        U raw = scenario<2 ? u&15 : (u&31) | 131040U;
        if (scenario==4 || (scenario==3 && (i&1))) raw=u%131040U;
        input[i]=raw;
        U x=raw^(y>>31);
        if (x==(scenario<2 ? 15U : 131071U)) y ^= TOP;
        answer[i]=y;
        signature=(signature^x)*16777619U;
        signature=(signature^y)*16777619U;
    }
    return first;
}

static void trial(U scenario, U rep, U len, U seed) {
    U s=scenario==0?10:(scenario==1?11:17);
    U pos=randomize(&seed)%(TAPE_CELLS-s+1);
    Cell *t=TAPE+pos;
    start=t[0];
    U first=make_inputs(scenario,seed);
    U order[]={CELLS,DUPLICATE,NATIVE,EACH,ONCE};
    U order_seed = seed ^ (len * 0x9e3779b9U);
    shuffle(order,5,&order_seed);
    U times[5];
    for (U k=0;k<5;++k) {
        enum mode mode=order[k];
        /* Native fixture starts grouped. Both interface arms start ungrouped. */
        if (mode==NATIVE) transpose(t,s);
        REQUIRE(matches(t,s,mode==NATIVE));
        U y=first;
        for (offset=0;offset<N;offset+=len) {
            y=sequence(t,s,input+offset,len,y,mode,1);
            REQUIRE(!bad && matches(t,s,mode==NATIVE));
        }
        REQUIRE(y==answer[N-1]);
        y=first;
        uint64_t begin=ticks();
        for (U j=0;j<N;j+=len) y=sequence(t,s,input+j,len,y,mode,0);
        uint64_t elapsed=ticks()-begin;
        REQUIRE(elapsed && elapsed<=0xffffffffULL);
        times[k]=(U)elapsed;
        REQUIRE(y==answer[N-1] && matches(t,s,mode==NATIVE));
        if (mode==NATIVE) transpose(t,s);
        guard();
    }
    if (rep) {
        serial_puts("PAIR");
        number(scenario); number(rep); number(len); number(pos); number(first); number(answer[N-1]); number(signature);
        for (U i=0;i<5;++i) { number(order[i]); number(times[i]); }
        serial_putc('\n');
    }
}

void kmain(void) {
    serial_init();
    controls();
    serial_puts("BEGIN"); number(BOOT); serial_putc(' '); serial_put_sha(initial_sha); serial_putc('\n');
    U seed=0xa115aa77U ^ BOOT;
    U scenarios[]={0,1,2,3,4};
    U lengths[]={1,8,64,256};
    for (U rep=0;rep<=REPEATS;++rep) {
        shuffle(scenarios,5,&seed);
        for (U i=0;i<5;++i) {
            shuffle(lengths,4,&seed);
            U inputs=randomize(&seed);
            for (U j=0;j<4;++j) trial(scenarios[i],rep,lengths[j],inputs);
        }
    }
    guard();
    sha256_bytes((const uint8_t *)TAPE,TAPE_BYTES,final_sha);
    REQUIRE(sha_eq(initial_sha,final_sha) && !bad);
    serial_puts("PASS"); number(prefixes); serial_putc(' '); serial_put_sha(final_sha); serial_putc('\n');
    outb(0xF4,0);
}
