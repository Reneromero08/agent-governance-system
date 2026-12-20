/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B joint.py --verify
*/
#include "dual.c"
#include "locations.inc"
extern void move23(int n,int layer,int rotating);

static ROUTINE void convert23(int n,int r,int rotating){
    (void)n;(void)r;
    for(int i=0;i<64;i++){
        unsigned v=W[i];
        W[i]=v^((v&3)<2);
    }
    // Bit reversal of the three-bit lane number is its own inverse.
    if(rotating) for(int i=0;i<64;i++){
        int k=locations[0][2*i];
        if(i<k){word tmp=W[i];W[i]=W[k];W[k]=tmp;}
    }
}
static ROUTINE void start23(int a){
    // Bare guest only. Charge enabling SSE2 in every stream.
    __asm__ volatile("mov %%cr0,%%eax; and $-13,%%eax; or $2,%%eax; mov %%eax,%%cr0;"
                     "mov %%cr4,%%eax; or $1536,%%eax; mov %%eax,%%cr4":::"eax","memory");
    for(int i=64;i<288;i++) kernel_stack[i]=0;
    invoke(prepare,64,2,FIELD);
    invoke(rotated,64,0,0);
    invoke(convert23,64,0,a);
}
static ROUTINE void advance23(int a,int t){
    if(t) invoke(move23,64,(t-1)%6,a);
}
INLINE unsigned val23(unsigned w,unsigned sign){
    return (w>>2)+((w&3)==2-sign);
}
INLINE void answer23(const byte *pos){
    if(!query.kind){
        unsigned id=query.id,slot=16*((id/2)%8)+2*(id/16)+(id&1);
        answer=B.base+2*val23(W[pos?pos[slot]:slot/2],id&1);
        return;
    }
    if(query.kind==1){
        unsigned best=~0u;
        for(unsigned i=0;i<8;i++){
            unsigned mask=query.mask[i];
            while(mask){
                unsigned bit=__builtin_ctz(mask),slot=i*16+bit;
                mask&=mask-1;
                unsigned w=W[pos?pos[slot]:slot/2];
                unsigned tag=16*(bit/2)+2*i+(bit&1);
                best=min2(best,512*val23(w,bit&1)+tag);
            }
        }
        answer=(B.base<<8)+best;
    }else{
        unsigned sum=0,num=0;
        for(unsigned i=0;i<8;i++){
            unsigned mask=query.mask[i];
            while(mask){
                unsigned bit=__builtin_ctz(mask),slot=i*16+bit;
                mask&=mask-1;
                sum+=val23(W[pos?pos[slot]:slot/2],bit&1);
                num++;
            }
        }
        answer=B.base*num+2*sum;
    }
}
static ROUTINE void read23(int n,int t,int a){
    (void)n;
    if(a) answer23(locations[t%6]);
    else answer23((const byte *)0);
}
static ROUTINE void reply23(int a,int t){
    invoke(read23,64,t,a);
}
static ROUTINE void finish23(void){
    // The last layer leaves all 128 scores accessible in final order.
    __asm__ volatile("":::"memory");
}
static ROUTINE void undo23(int a){
    invoke(convert23,64,0,a);
    invoke(collapse,64,ROTATED,0);
    invoke(undo,64,9,6);
}

// Harness. No solver reads this data.
static ROUTINE unsigned inspect23(int t,int a){
    unsigned bad=0;
    for(int k=0;k<64;k++){
        int j=8*(k%8)+k/8;
        unsigned v=W[a?locations[t%6][2*j]:j];
        bad+=(v&3)==3;
        bad+=B.base+2*((v>>2)+((v&3)==2))!=history[t][2*k];
        bad+=B.base+2*((v>>2)+((v&3)==1))!=history[t][2*k+1];
    }
    return bad;
}
static ROUTINE unsigned cut23(int ctrl,int a){
    unsigned bad=0;
    for(int j=0;j<136;j++){
        byte v=kernel_stack[64+j];
        if(ctrl) bad+=prefix[a][j]!=v;
        else prefix[a][j]=v;
    }
    return bad;
}
static ROUTINE u32 run23(int n,int lg,int law,int job,int a,int ctrl,int record){
    u32 lo=src[0],hi=src[1],bad=0;
    u32 rng=0xc4b12a6du^(SEED*7291u+n*5101u+job*0x2571cu);
    u32 seed=0x72c9ad67u^(SEED*21179u+n*1087u+job*0xadd3bu);
    int cut=1+(int)((seed^rng)%(7*lg-1)),busy=0;
    Bill22 *log=&bill22[a];
    Limit22 *peak=log->maxima[ctrl];
    u64 want=~0ull,span=0;
    answer=~0ull;
    int seen=0;
    u64 before=ticks();
    start23(a);
    u64 after=ticks();
    if(!ctrl) log->setup+=after-before;
    for(int t=0;t<=7*lg;t++){
        query=(Query){~0u,~0u,{0}};
        meter=0;
        u64 b=ticks();
        advance23(a,t);
        u64 c=ticks();
        u32 work=meter;
        u64 u=ticks();
        int hit=deliver21(&rng,&busy,law,lg,t,ctrl && t>cut,seed+0x9e3779b9u*t,n,job);
        meter=0;
        u64 d=ticks();
        if(hit) reply23(a,t);
        u64 e=ticks();
        u32 reply=meter;
        if(!ctrl){
            log->clock+=c-b;
            log->delivery+=d-u;
            if(hit) log->service+=e-d;
            else log->clock+=e-d;
        }
        unsigned at=256*job+t;
        u64 advance=work?work:c-b;
        observe22(peak+STEP,advance,at);
        span+=advance;
        if(hit){
            seen++;
            bad+=(work==0)!=(reply==0);
            observe22(peak+REPLY,reply?reply:e-d,at);
            observe22(peak+SPAN,span,at);
            span=0;
            want=target(n,t);
            u64 start=ticks();
            bad+=answer!=want;
            u64 end=ticks();
            if(!ctrl) log->output+=end-start;
            if(record) record_request(n,t,ctrl,want);
        }
        bad+=inspect23(t,a);
        if(t==cut) bad+=cut23(ctrl,a);
    }
    if(!seen && record && !ctrl) empty++;
    meter=0;
    u64 p=ticks();
    finish23();
    u64 q=ticks();
    bad+=check(want,lo,hi,job,ctrl);
    u64 r=ticks();
    u64 tail=meter?meter:q-p;
    observe22(peak+STEP,tail,256*job+7*lg+1);
    observe22(peak+SPAN,span+tail,256*job+7*lg+1);
    bad+=inspect23(7*lg,a);
    u64 u=ticks();
    undo23(a);
    u64 v=ticks();
    if(!ctrl){log->finish+=q-p;log->scan+=r-q;log->inverse+=v-u;}
    bad+=A.base!=0 || A.p[0]!=lo || A.p[1]!=hi || A.m[0]!=~lo || A.m[1]!=(n==64?~hi:0);
    bad+=check(want,lo,hi,job,ctrl);
    return bad;
}
void joint_guest(void){
    out(0x3fb,3);put('O');put('K');put(10);
    for(int i=0;i<64;i++) kernel_stack[i]=kernel_stack[i+288]=(byte)(SEED+i);
    for(int law=0;law<5;law++){
        int n=64;
        int lg=n==32?5:6;
        state=SEED+907*n;
        signature[0]=signature[1]=2166136261u;
        hits[0]=hits[1]=stale20=eligible=empty=0;
        for(int j=0;j<3;j++) counts20[j]=0;
        for(unsigned j=0;j<sizeof(bill22);j++) ((byte*)bill22)[j]=0;
        u32 bad=0,noise=0;
        for(int job=0;job<CASES;job++){
            fixture(n,job&1);
            u32 lo=src[0],hi=src[1];
            truth_path(n,lg);
            for(int ctrl=0;ctrl<2;ctrl++){
                signature[ctrl]=fold(signature[ctrl],lo|((u64)hi<<32));
                for(int i=0;i<1024;i++) tape[i]=guard(i)^job^(ctrl?~0u:0u);
                for(int i=0;i<2;i++){
                    int mode=(job+SEED+(SEED%2?1:2-1)*i+ctrl)%2;
                    u32 faults=run23(n,lg,law,job,mode,ctrl,!i);
                    faults+=src[0]!=lo || src[1]!=hi;
                    if(ctrl) noise+=faults;else bad+=faults;
                }
            }
        }
        number(n);number(law);number(CASES);
        for(int j=0;j<3;j++) number(counts20[j]);
        for(int j=0;j<2;j++){number(hits[j]);number(signature[j]);}
        number(eligible);number(stale20);number(empty);number(bad);number(noise);put(10);
        if(bad || noise) out(0xf4,2);
        for(int i=0;i<2;i++){
            Bill22 *v=&bill22[i];
            number(i);wide(v->setup);wide(v->clock);wide(v->delivery);wide(v->service);
            wide(v->output);wide(v->finish);wide(v->scan);wide(v->inverse);
            for(int ctrl=0;ctrl<2;ctrl++){
                for(int axis=0;axis<AXES;axis++){
                    Limit22 *p=&v->maxima[ctrl][axis];
                    wide(p->peak);number(p->at);number(p->count);
                }
            }
            put(10);
        }
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
