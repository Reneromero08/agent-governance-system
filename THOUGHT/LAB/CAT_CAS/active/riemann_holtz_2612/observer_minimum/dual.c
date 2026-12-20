/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B dual.py --verify
*/
#include "deadline.c"

enum {FUSED=METHODS,ANCHOR,CHOICES};
#define FLOOR SIGNS[0]

// Encoded offsets are in multiples of four. Each pair consumes two
// copies of the offset. A final gate has at least one zero increment.
INLINE void layer22(int n,int d,unsigned shift,int capture){
    unsigned floor=65535;
    for(int i=0;i<n;i+=2*d) for(int k=i;k<i+d;k++){
        unsigned x=W[k],y=W[k+d],t=gate[4*(x&3)+(y&3)];
        unsigned z=(x&~3u)+(y&~3u)-shift;
        W[k]=z+(t&255);W[k+d]=z+(t>>8);
        if(capture) floor=min2(floor,z);
    }
    if(capture) FLOOR=floor;
}
static ROUTINE void update22(int n,int s,int a){
    int d=s<8?s*(n/8):s/8;
    unsigned bias=0;
    if(s==1){
        if(a==FUSED) bias=FLOOR;
        else{
            unsigned sample=W[0]&~3u;
            if(sample>2u*n) bias=sample-2u*n;
        }
    }
    B.base=2*B.base+bias;
    if(a==FUSED && 2*s==n) layer22(n,d,0,1);
    else layer22(n,d,2*bias,0);
}
static ROUTINE void advance22(int n,int lg,int a,int t){
    if(a<FUSED) advance21(n,lg,a,t);
    else if(t){
        invoke(update22,n,1<<((t-1)%lg),a);
        CUR=t;
    }
}

// Harness only. Check the two new layouts even during silence.
static byte prefix[CHOICES][153];
static ROUTINE unsigned inspect22(int n,int lg,int a,int t){
    u32 bad=CUR!=t;
    unsigned floor=65535;
    for(int k=0;k<n;k++){
        unsigned v=W[(k%8)*(n/8)+k/8];
        bad+=(v&3)==3;
        floor=min2(floor,v&~3u);
        for(int bit=0;bit<2;bit++)
            bad+=B.base+2*wc(v,bit)!=history[t][2*k+bit];
    }
    if(t%lg==0){
        if(a==FUSED && t) bad+=floor!=FLOOR;
        if(a==ANCHOR) bad+=(W[0]&~3u)>floor+2u*n;
    }
    return bad;
}
static ROUTINE unsigned cut22(int ctrl,int n,int a){
    unsigned bad=0;
    for(int i=0;i<153;i++){
        int used=a==BYTES || i==152 || (CUR==COMPACT?i<24:i<8+2*n || (a==LOCAL && i>=136)
                                       || (a==FUSED && i>=136 && i<140));
        byte v=used?kernel_stack[64+i]:0;
        if(ctrl) bad+=prefix[a][i]!=v;
        else prefix[a][i]=v;
    }
    return bad;
}
enum {STEP,SPAN,REPLY,AXES};
typedef struct {u64 peak;u32 at,count;} Limit22;
typedef struct {
    u64 setup,clock,delivery,service,output,finish,scan,inverse;
    Limit22 maxima[2][AXES];
} Bill22;
static Bill22 bill22[CHOICES];
static ROUTINE void observe22(Limit22 *p,u64 x,unsigned at){
    if(x>p->peak){p->peak=x;p->at=at;}
    p->count++;
}
static ROUTINE u32 run22(int n,int lg,int law,int job,int a,int ctrl,int record){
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
    start21(n,lg,a<FUSED?a:MASK);
    if(a==FUSED) FLOOR=0;
    u64 after=ticks();
    if(!ctrl) log->setup+=after-before;
    for(int t=0;t<=7*lg;t++){
        query=(Query){~0u,~0u,{0}};
        meter=0;
        u64 b=ticks();
        advance22(n,lg,a,t);
        u64 c=ticks();
        u32 work=meter;
        u64 u=ticks();
        int hit=deliver21(&rng,&busy,law,lg,t,ctrl && t>cut,seed+0x9e3779b9u*t,n,job);
        meter=0;
        u64 d=ticks();
        if(hit) reply21(n,lg,a,t);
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
        if(a>=FUSED) bad+=inspect22(n,lg,a,t);
        if(t==cut) bad+=cut22(ctrl,n,a);
    }
    if(!seen && record && !ctrl) empty++;
    meter=0;
    u64 p=ticks();
    finish(n,lg);
    u64 q=ticks();
    bad+=check(want,lo,hi,job,ctrl);
    u64 r=ticks();
    u64 tail=meter?meter:q-p;
    observe22(peak+STEP,tail,256*job+7*lg+1);
    observe22(peak+SPAN,span+tail,256*job+7*lg+1);
    bad+=final21(n,lg,a);
    u64 u=ticks();
    undo21(n,lg,a);
    u64 v=ticks();
    if(!ctrl){log->finish+=q-p;log->scan+=r-q;log->inverse+=v-u;}
    bad+=A.base!=0 || A.p[0]!=lo || A.p[1]!=hi || A.m[0]!=~lo || A.m[1]!=(n==64?~hi:0);
    bad+=check(want,lo,hi,job,ctrl);
    return bad;
}
void dual_guest(void){
    out(0x3fb,3);put('O');put('K');put(10);
    for(int i=0;i<64;i++) kernel_stack[i]=kernel_stack[i+288]=(byte)(SEED+i);
    for(int size=0;size<2;size++) for(int law=0;law<5;law++){
        int n=((SEED+size)&1)?32:64;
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
                for(int i=0;i<CHOICES;i++){
                    int mode=(job+SEED+(SEED%2?1:CHOICES-1)*i+ctrl)%CHOICES;
                    u32 faults=run22(n,lg,law,job,mode,ctrl,!i);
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
        for(int i=0;i<CHOICES;i++){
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
