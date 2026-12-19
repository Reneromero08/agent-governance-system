/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, recursive TreeEval with fixed-width B5 gates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recursive guest calibration under the original parent rule

A separate instrumented build follows every compact readout address
and every mix, inverse, shift and return write on the shared loan.
*/
#define MODE 2
#define ENTRY audited
#include "audit-tree.inc"
#define TAPE ((Cell *)TAPE_ADDR)
#define LOW17 131071U
static U nodes,reads,writes,logical,slot,inside,active,initial,xcur,word0;
static U leaves[1024];

static void insist(int ok) {
    if (!ok) { serial_puts("FAIL\n"); outb(0xf4,1); for (;;) {} }
}
static U advance(U v) { return v*1664525U+1013904223U; }
static U expected(U j) {
    U out=0;
    for (U bit=0;bit<5;bit++) if ((xcur>>bit)&1) out^=B5_A[j][bit];
    return out;
}

static void audit_after(Cell *t) {
    insist(t==TAPE+32 && t[0]==((word0&~LOW17)|logical));
    U v=word0;
    for (U i=1;i<17;++i) {
        v=advance(v);
        insist(t[i]==v);
    }
}

static void audit_begin(Cell *t,U x) {
    if (nodes) insist(slot==6 && !inside && logical==initial);
    xcur=x; slot=0;
    logical=initial=word0&LOW17;
    audit_after(t);
    nodes++;
    active+=(x>>5)==4095;
}

static void audit_read(U j,U v) {
    insist(j==slot && j<6 && v==logical);
    if (j && (xcur>>5)==4095) insist(inside==3 && v==(initial^expected(j-1)));
    else insist(!inside && v==initial);
    ++slot; ++reads;
}

static void audit_before(Cell *t,U delta) {
    audit_after(t);
    insist((xcur>>5)==4095 && delta<=LOW17 && slot>=1);
    U want=0;
    if (inside<=1) {
        insist(slot<=5);
        const U *rows=inside ? B5_GL_INV[slot-1] : B5_GL_FWD[slot-1];
        for (U b=0;b<17;++b) want|=(U)__builtin_parity(rows[b]&logical)<<b;
    } else if (inside==2) {
        insist(logical==initial && slot<=5);
        want=initial^expected(slot-1);
    } else want=initial;
    insist((logical^delta)==want);
    logical=want;
    inside=(inside+1)%4;
    ++writes;
}

static void number(U n) { serial_putc(' '); serial_put_u32(n); }
void kmain(void) {
    serial_init();
    serial_puts("BEGIN AUDIT\n");
    uint8_t before[32], after[32];
    U seed=0xc0ffee42U, calls=0;
    for (U i=0;i<TAPE_CELLS;++i) TAPE[i]=seed=advance(seed);
    word0=TAPE[32];
    sha256_bytes((const uint8_t *)TAPE,TAPE_BYTES,before);
    for (U i=0;i<1024;++i) leaves[i]=i%8<2?LOW17:131040U|(i&31);
    U root=audited(TAPE+32,10,leaves,&calls,1);
    insist(slot==6 && !inside && logical==initial && nodes==1023 && reads==calls);
    audit_after(TAPE+32);
    sha256_bytes((const uint8_t *)TAPE,TAPE_BYTES,after);
    insist(sha_eq(before,after) && writes==20*active);
    serial_puts("PASS AUDIT"); number(root); number(nodes); number(active);
    number(reads); number(writes); serial_putc(' '); serial_put_sha(after); serial_putc('\n');
    outb(0xf4,0);
}
