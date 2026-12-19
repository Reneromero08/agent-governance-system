/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, recursive TreeEval with fixed-width B5 gates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recursive guest calibration under the original parent rule
*/
#define kmain prior_sequence_example
#include "../geometry_sequence/guest.c"
#undef kmain
#include "leaves.inc"
#include "legacy.inc"
#include "tree.h"
#define FULL 131071U
#define LOAN (TAPE+32)
#define TREE(name) extern U name(Cell *,U,const U *,U *,int)
typedef U (*tree_fn)(Cell *,U,const U *,U *,int);
TREE(prior); TREE(compact); TREE(legacy_compact); TREE(node_compact);
TREE(trace_original); TREE(trace_prior); TREE(trace_compact);
TREE(trace_legacy_compact); TREE(trace_node_compact);
extern U flat_prior(Cell *,U,const U *);
extern U flat_compact(Cell *,U,const U *);
static tree_fn const trace_fn[]={trace_original,trace_prior,trace_compact,
    trace_legacy_compact,trace_node_compact};
static const U modes[]={0,1,2,3,4,1,2,2,2};
static const U heights[]={3,3,6,10,10}, copies[]={32,32,4,1,1};
#define COUNT 9
static U leaves[1024], heap[2048], post[1024], level_seed[11];
static U height,n,used,active,high_active,positives,flat_expected,observed,trace_hash;

static void fill(U v) {
    for (U i=0;i<TAPE_CELLS;++i) {
        TAPE[i]=v=advance(v);
        if (i<=320 && !(i&31)) level_seed[i>>5]=v;
    }
    sha256_bytes((const uint8_t *)TAPE,TAPE_BYTES,initial_sha);
}

static void verify_tape(U v) {
    for (U i=0;i<TAPE_CELLS;++i) {
        v=advance(v);
        REQUIRE(TAPE[i]==v);
    }
}

static void emit_inputs(U node) {
    if (node>=n) return;
    emit_inputs(node*2);
    emit_inputs(node*2+1);
    U x=heap[node*2]&heap[node*2+1];
    post[used++]=x;
    flat_expected ^= 0x13572468U ^ ((x==FULL)?TOP:0U);
    if ((x>>5)==4095) {
        ++active;
        high_active += node<n/2;
    }
    positives += x==FULL;
    trace_hash=(trace_hash^x)*16777619U;
    trace_hash=(trace_hash^heap[node])*16777619U;
}

/* Independent bottom-up heap, separate from the measured traversal. */
static void fixture(U which,U v) {
    height=heights[which]; n=1U<<height;
    for (U i=0;i<n;++i) {
        U a;
        if (which==0) a=leaves_all1[i];
        else if (which==1) a=leaves_mix[i];
        else if (which==2) a=(i==0 || i==n/2)?0x1ffe0U:0;
        else if (which==3) a=randomize(&v)&FULL;
        else a=(i%8<2)?FULL:0x1ffe0U|(randomize(&v)&31);
        heap[n+i]=leaves[i]=a;
    }
    for (U j=n-1;j>0;--j) {
        U l=heap[2*j],r=heap[2*j+1];
        heap[j]=((l/2 ^ (r&65535U))*2U) | (U)(l==FULL && r==FULL);
    }
    used=active=high_active=positives=flat_expected=0;
    trace_hash=2166136261U;
    emit_inputs(1);
    REQUIRE(used==n-1);
    if (which==2) REQUIRE(high_active==1 && post[n-2]==0x1ffe0U);
}

void tree_check(U mode,U h,U id,U l,U r,U x,U y,U parent,U base,Cell *t) {
    U index=(1U<<(height-h))+id;
    int shared=mode==1 || mode==2;
    U level=shared?1:h;
    REQUIRE(index<n && l==heap[2*index] && r==heap[2*index+1]);
    REQUIRE(observed<used && post[observed]==x && x==(l&r) && parent==heap[index]);
    REQUIRE(y==(0x13572468U ^ (x==FULL?TOP:0U)));
    REQUIRE(base==(shared?0U:32*h) && t==TAPE+32*level);
    start=level_seed[level];
    REQUIRE(matches(t,17,shared));
    ++observed;
    ++prefixes;
}

static NOINLINE U evaluate(U arm,U reps,U *calls) {
    U total=0;
    static const tree_fn functions[]={0,prior,compact,legacy_compact,node_compact,
                                     0,0,compact,compact};
    U shared=modes[arm]==1 || modes[arm]==2;
    for (U j=0;j<reps;++j) {
        U value;
        if (arm==0) value=tree_eval_b5_qemu(TAPE,height,0,leaves,calls);
        else if (arm==5) value=flat_prior(LOAN,used,post);
        else if (arm==6) value=flat_compact(LOAN,used,post);
        else value=functions[arm](shared?LOAN:TAPE,height,leaves,calls,arm==8);
        total += value;
    }
    return total;
}

static void tree_trial(U which,U pass,U seed,U salt) {
    fixture(which,seed);
    U order[COUNT],elapsed[COUNT];
    for (U i=0;i<COUNT;++i) order[i]=i;
    shuffle(order,COUNT,&seed);
    for (U k=0;k<COUNT;++k) {
        U arm=order[k], mode=modes[arm], shared=mode==1||mode==2;
        U calls=0,flat=arm==5 || arm==6, reps=copies[which];
        observed=0;
        if (arm==8) transpose(LOAN,17);
        if (!flat) {
            U root=trace_fn[mode](shared?LOAN:TAPE,height,leaves,&calls,arm==8);
            REQUIRE(root==heap[1] && calls==6*used && observed==used);
        }
        U expected=flat?flat_expected:heap[1];
        calls=0;
        REQUIRE(evaluate(arm,1,&calls)==expected);
        REQUIRE(calls==(flat?0U:6*used));
        start=level_seed[1];
        REQUIRE(matches(LOAN,17,arm==8));
        calls=0;
        uint64_t begin=ticks();
        U sum=evaluate(arm,reps,&calls);
        uint64_t dt=ticks()-begin;
        REQUIRE(dt>0 && dt<=0xffffffffULL);
        elapsed[k]=(U)dt;
        REQUIRE(sum==reps*expected && calls==(flat?0U:reps*6*used));
        if (arm==8) transpose(LOAN,17);
        verify_tape(salt);
    }
    if (pass) {
        serial_puts("TREE"); number(pass); number(which); number(heap[1]); number(active);
        number(high_active); number(positives); number(trace_hash);
        for (U k=0;k<COUNT;++k) { number(order[k]); number(elapsed[k]); }
        serial_putc('\n');
    }
}
void kmain(void) {
    serial_init();
    controls();
    U stream=0x98452731U ^ (BOOT*0x9e3779b9U);
    U cases[]={0,1,2,3,4};
    U count=0;
    REQUIRE(compact(LOAN,0,leaves_mix,&count,0)==leaves_mix[0] && count==0);
    guard();
    serial_puts("BEGIN"); number(BOOT); serial_putc('\n');
    for (U pass=0;pass<=REPEATS;++pass) {
        U salt=randomize(&stream);
        if (BOOT==1 && pass==1) salt=0xc0ffee42U;
        fill(salt);
        shuffle(cases,5,&stream);
        for (U j=0;j<5;++j) tree_trial(cases[j],pass,randomize(&stream),salt);
        sha256_bytes((const uint8_t *)TAPE,TAPE_BYTES,final_sha);
        REQUIRE(sha_eq(initial_sha,final_sha));
        serial_puts("SHA"); number(pass); number(salt);
        serial_putc(' '); serial_put_sha(final_sha); serial_putc('\n');
    }
    serial_puts("PASS"); number(prefixes); serial_putc('\n');
    outb(0xF4,0);
}
