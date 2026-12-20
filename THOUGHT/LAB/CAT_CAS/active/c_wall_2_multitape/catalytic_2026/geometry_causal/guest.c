/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, causal B5 versus inline direct evaluation under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits

The benchmark and intervention boots link separate recursive objects.
The timer surrounds the entire tree, including both tape conversions.
*/
#include "original.inc"
typedef uint32_t U;
#define TAPE ((volatile U *)TAPE_ADDR)
static U leaves[2048];
extern U evaluate(volatile U *,const U *,U,U);
#if AUDIT
extern U visits, signature, intervention;
#endif

void failed(void) {
    serial_putc('E'); outb(0xf4,1); for (;;) {}
}
static void number(U n) { serial_putc(' '); serial_put_u32(n); }
static U draw(U x) {
    x^=x<<13; x^=x>>17; x^=x<<5;
    return x;
}
static U payload(U i,U v,U r) {
    if (i<32 || i>=49) return v;
    return (v&0x7fffffffU)|(((r>>(i-32))&1)<<31);
}
static void tape(U seed,U r,U check) {
    U v=seed;
    for (U i=0;i<1024;i++) {
        v=draw(v);
        U word=payload(i,v,r);
        if (check) {
            if (TAPE[i]!=word) failed();
        } else TAPE[i]=word;
    }
}
static inline uint64_t ticks(void) {
    U a,b;
    __asm__ volatile ("lfence; rdtsc; lfence" : "=a"(a),"=d"(b) :: "memory");
    return ((uint64_t)b<<32)|a;
}
static void trial(U seed,U h,U family) {
    U v=(seed*0x9e3779b9U)^(h*0x85ebca6bU);
    for (U i=0;i<(1U<<h);i++) leaves[i]=(v=draw(v))&131071;
    U salt=draw(v);
#if AUDIT
    U reg=draw(salt)&131071;
    tape(salt,reg,0);
    serial_putc('A'); number(seed); number(h); number(family);
    for (U i=0;i<2*h+2;i++) {
        intervention=i; visits=0; signature=2166136261U;
        U root=evaluate(TAPE+32,leaves,h,family);
        if (visits!=(1U<<h)-1) failed();
        tape(salt,reg,1);
        number(root);
        if (!i) number(signature);
    }
    serial_putc('\n');
#else
    for (U k=0;k<3;k++) {
        U which=(seed+k)%3, reg=which==0?0:which==1?131071:draw(salt)&131071;
        tape(salt,reg,0);
        U warm=evaluate(TAPE+32,leaves,h,family);
        tape(salt,reg,1);
        for (U rep=0;rep<3;rep++) {
            U n=1U<<(11-h),sum=0;
            uint64_t t=ticks();
            for (U i=0;i<n;i++) sum+=evaluate(TAPE+32,leaves,h,family);
            uint64_t dt=ticks()-t;
            if (!dt || dt>0xffffffffULL || sum!=warm*n) failed();
            tape(salt,reg,1);
            serial_putc('T'); number(seed); number(h); number(family);
            number(which); number(reg); number(rep); number(warm); number((U)dt);
            serial_putc('\n');
        }
    }
#endif
}
void kmain(void) {
    serial_init();
    for (U seed=65+4*START;seed<65+4*(START+COUNT);seed++) {
        for (U j=0;j<6;j++) {
            U n=(j+seed)%6;
            trial(seed,n%3==0?6:n%3==1?9:11,n/3);
        }
    }
    serial_puts("PASS\n");
    outb(0xf4,0);
}
