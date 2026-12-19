/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, recursive TreeEval with fixed-width B5 gates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recursive guest calibration under the original parent rule

Within one boot keep the same random tree and vary only how many of the
top eight logical tape coordinates start at one. Check all four arms.
*/
#define kmain sequence_example
#include "../geometry_sequence/guest.c"
#undef kmain
extern U prior(Cell *,U,const U *,U *,int);
extern U compact(Cell *,U,const U *,U *,int);
extern U flat_prior(Cell *,U,const U *);
extern U flat_compact(Cell *,U,const U *);
static U tree[2048],post[1023],used,sum;

static void walk(U node) {
    if (node>=1024) return;
    walk(2*node);
    walk(2*node+1);
    U x=tree[2*node]&tree[2*node+1];
    post[used++]=x;
    sum^=0x13572468U ^ (x==131071U?TOP:0U);
}

static NOINLINE U run(U arm,U *calls) {
    Cell *t=TAPE+32;
    if (!arm) return prior(t,10,tree+1024,calls,0);
    if (arm==1) return compact(t,10,tree+1024,calls,0);
    if (arm==2) return flat_prior(t,1023,post);
    return flat_compact(t,1023,post);
}

void kmain(void) {
    serial_init();
    controls();
    U v=0xc0b55U^(BOOT*0x9e3779b9U);
    for (U i=1024;i<2048;++i) tree[i]=randomize(&v)&131071U;
    for (U i=1023;i;i--) {
        U l=tree[2*i],r=tree[2*i+1];
        tree[i]=((l/2^(r&65535U))*2U) | (U)(l==131071U && r==131071U);
    }
    walk(1);
    REQUIRE(used==1023);
    U weights[]={0,1,2,3,4,5,6,7,8}, order[]={0,1,2,3};
    serial_puts("BEGIN SWEEP"); number(BOOT); number(tree[1]); serial_putc('\n');
    for (U pass=0;pass<4;++pass) {
        shuffle(weights,9,&v);
        for (U i=0;i<9;++i) {
            U w=weights[i], dt[4];
            for (U b=0;b<8;++b)
                TAPE[41+b]=(TAPE[41+b]&~TOP) | (((b+BOOT)%8<w)?TOP:0U);
            sha256_bytes((const uint8_t *)TAPE,TAPE_BYTES,initial_sha);
            shuffle(order,4,&v);
            for (U j=0;j<4;++j) {
                U arm=order[j],calls=0;
                uint64_t a=ticks();
                U root=run(arm,&calls);
                uint64_t elapsed=ticks()-a;
                REQUIRE(elapsed && elapsed<=0xffffffffULL);
                REQUIRE(root==(arm<2?tree[1]:sum) && calls==(arm<2?6138U:0U));
                dt[j]=(U)elapsed;
                sha256_bytes((const uint8_t *)TAPE,TAPE_BYTES,final_sha);
                REQUIRE(sha_eq(initial_sha,final_sha));
            }
            if (pass) {
                serial_puts("WEIGHT"); number(pass); number(w);
                for (U j=0;j<4;++j) {number(order[j]);number(dt[j]);}
                serial_putc(' '); serial_put_sha(final_sha); serial_putc('\n');
            }
        }
    }
    serial_puts("PASS SWEEP\n");
    outb(0xF4,0);
}
