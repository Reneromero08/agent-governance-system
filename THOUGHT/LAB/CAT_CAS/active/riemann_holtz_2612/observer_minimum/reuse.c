/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B reuse.py --verify

Reuse the exact 017 kernels. Section GC drops the single-question guest.
*/
#define guest guest_017
#include "late.c"
#undef guest

enum {EXPANDED=NA, REBUILD, ARMS, LENGTH=64, CASES=112};

// Direct index. Store both residual costs in the same order as the
// eligibility mask and the cheapest signed slot in each column.
#define SCORES (kernel_stack+64+8)
#define TOP (SCORES+128)
static ROUTINE void expand(int n,int r,int a){
    (void)r;(void)a;
    byte offsets[8];
    for(int i=0;i<8;i++) offsets[i]=B.full.add[i];
    // Work backwards so a write never overwrites an unread column.
    for(int i=7;i>=0;i--){
        u32 row=B.full.col[i],best=~0u;
        for(int j=0;j<n/8;j++,row>>=4){
            unsigned v=row&15;
            unsigned lo=2*(offsets[i]+residual(v,0));
            unsigned hi=2*(offsets[i]+residual(v,1));
            SCORES[16*i+2*j]=lo;
            SCORES[16*i+2*j+1]=hi;
            best=min2(best,min2(16*lo+2*j,16*hi+2*j+1));
        }
        TOP[i]=best&15;
    }
}
static ROUTINE void read_expanded(int n,int r,int a){
    (void)n;(void)r;(void)a;
    if(!query.kind){
        unsigned t=query.id;
        answer=B.base+SCORES[16*(t/2%8)+2*(t/16)+(t&1)];
    }else if(query.kind==1){
        unsigned best=~0u;
        for(int i=0;i<8;i++){
            unsigned mask=query.mask[i],win=TOP[i];
            if(mask&(1u<<win)) mask=1u<<win;
            while(mask){
                unsigned slot=__builtin_ctz(mask);
                mask&=mask-1;
                best=min2(best,256*SCORES[i*16+slot]+16*(slot/2)+2*i+(slot&1));
            }
        }
        answer=(B.base<<8)+best;
    }else{
        unsigned add=0,num=0;
        for(int i=0;i<8;i++){
            unsigned mask=query.mask[i];
            while(mask){
                unsigned slot=__builtin_ctz(mask);
                mask&=mask-1;
                add+=SCORES[i*16+slot];num++;
            }
        }
        answer=B.base*num+add;
    }
}

static const Method obs[ARMS]={read_tiles,read_tiles,read_keys,read_flat,
                              read_field,read_expanded,read_field};
typedef struct {u64 delivery,run,output,scan;} Part;
typedef struct {u64 prep; Part p[LENGTH];} Timings;
static Timings costs[ARMS];
static u64 expected[LENGTH];
static u32 kinds[3];
static u32 signature;
static u64 inverse_time;
static ROUTINE u32 next_question(u32 s,int n){
    query.kind=draw(&s)%3;
    query.id=draw(&s)%(2*n);
    unsigned any=0;
    for(int i=0;i<8;i++){
        query.mask[i]=draw(&s)&(n==32?255u:65535u);
        any|=query.mask[i];
    }
    if(!any) query.mask[0]=1;
    return s;
}
static ROUTINE u32 check_expanded(int n){
    int faults=0;
    for(int i=0;i<8;i++){
        int best=0;
        const byte *p=SCORES+16*i;
        for(int j=0;j<n/4;j++){
            faults+=B.base+p[j]!=prior[16*(j/2)+2*i+(j%2)];
            if(p[j]<p[best]) best=j;
        }
        faults+=TOP[i]!=best;
    }
    return faults;
}
static ROUTINE u32 session(int n,int r,int job,int ctrl,int a,u32 stream,int record){
    u32 lo=src[0],hi=src[1],bad=0;
    Timings *ledger=&costs[a];
    int how=a==EXPANDED || a==REBUILD?FIELD:a;
    query=(Query){~0u,~0u,{0}};
    answer=~0ull;
    u64 t0=ticks();
    for(int j=64;j<288;j++) kernel_stack[j]=0;
    if(a!=WAIT) invoke(prepare,n,r,how);
    if(a==EXPANDED) invoke(expand,n,r,a);
    u64 t1=ticks();
    if(!ctrl) ledger->prep+=t1-t0;
    for(int i=0;i<LENGTH;i++){
        u64 start_time=ticks();
        stream=next_question(stream,n);
        u64 ready=ticks();
        if(a==WAIT && !i) invoke(prepare,n,r,TILES);
        if(a==REBUILD && i){
            for(int j=64;j<288;j++) kernel_stack[j]=0;
            invoke(prepare,n,r,FIELD);
        }
        invoke(obs[a],n,r,a);
        u64 done=ticks();
        if(record){
            expected[i]=oracle(0);
            kinds[query.kind]++;
            signature=fold(signature,query.kind|((u64)query.id<<32));
            for(int j=0;j<8;j+=4){
                u64 mask=0;
                for(int k=0;k<4;k++) mask|=(u64)query.mask[j+k]<<(k*16);
                signature=fold(signature,mask);
            }
            signature=fold(signature,expected[i]);
        }
        u64 t=ticks();
        bad+=answer!=expected[i];
        u64 u=ticks();
        bad+=check(expected[i],lo,hi,job,ctrl);
        u64 z=ticks();
        if(!ctrl){
            Part *v=&ledger->p[i];
            v->delivery+=ready-start_time;v->run+=done-ready;
            v->output+=u-t;v->scan+=z-u;
        }
    }
    bad+=a==EXPANDED?check_expanded(n):inspect(n,how);
    if(a==FIELD){
        int lg=n==32?5:6;
        u64 before=ticks();
        invoke(unpack,n,r,lg);invoke(undo,n,r,lg);
        u64 after=ticks();
        if(!ctrl) inverse_time+=after-before;
        bad+=A.base!=0 || A.p[0]!=lo || A.p[1]!=hi || A.m[0]!=~lo ||
             A.m[1]!=(n==64?~hi:0);
        bad+=check(expected[LENGTH-1],lo,hi,job,ctrl);
    }
    return bad;
}
void guest(void){
    out(0x3fb,3);put('O');put('K');put(10);
    for(int i=0;i<64;i++) kernel_stack[i]=kernel_stack[i+288]=(byte)(SEED+i);
    for(int n=32;n<=64;n*=2) for(int r=2;r<=8;r*=4) for(int f=0;f<2;f++){
        state=SEED+263*n+593*r+2273*f;
        u32 stream=0x7931ab59u^(SEED*13337u+n*3109u+r*2591u+f*5741u);
        u32 bad=0,noise=0;
        signature=2166136261u;
        for(int i=0;i<3;i++) kinds[i]=0;
        inverse_time=0;
        for(unsigned j=0;j<sizeof(costs);j++) ((byte*)costs)[j]=0;
        for(int job=0;job<CASES;job++){
            fixture(n,f);
            for(int t=0;t<r;t++) reference(n);
            u32 lo=src[0],hi=src[1];
            signature=fold(signature,lo|((u64)hi<<32));
            for(int ctrl=0;ctrl<=1;ctrl++){
                for(int j=0;j<1024;j++) tape[j]=guard(j)^job^(ctrl?~0u:0u);
                for(int k=0;k<ARMS;k++){
                    int a=(job+SEED+k*(SEED%2?1:ARMS-1)+ctrl)%ARMS;
                    u32 e=session(n,r,job,ctrl,a,stream,!ctrl && !k);
                    e+=src[0]!=lo || src[1]!=hi;
                    if(ctrl) noise+=e;else bad+=e;
                }
            }
            for(int j=0;j<LENGTH*10;j++) draw(&stream);
        }
        number(n);number(r);number(f);number(CASES);number(LENGTH);
        for(int k=0;k<3;k++) number(kinds[k]);
        number(signature);number(bad);number(noise);wide(inverse_time);put(10);
        if(bad || noise) out(0xf4,2);
        for(int a=0;a<ARMS;a++){
            number(a);wide(costs[a].prep);put(10);
            for(int i=0;i<LENGTH;i++){
                Part p=costs[a].p[i];
                wide(p.delivery);wide(p.run);wide(p.output);wide(p.scan);put(10);
            }
        }
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
