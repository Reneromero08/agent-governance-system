/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B deadline.py --verify
*/
#include "surprise.c"
// Signed byte layout from 019. Keep the same origins and reader.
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
#define ORIGIN ((alias16 *)(SCORES+128))
// LIVE uses half-cost units for its two residuals and eight origins.
// The base remains in ordinary cost units. The top-slot bytes of the
// initial expansion can be reused once the first stage is prepared.
static ROUTINE void initialize(int n,int r,int a){
    (void)r;(void)a;
    for(int i=0;i<8;i++){
        for(int j=0;j<n/4;j++) SCORES[i*16+j]>>=1;
        ORIGIN[i]=0;
    }
}
// Before the third layer peel the two four-site floors of each octet.
static ROUTINE void origins(int n,int s,int unused){
    (void)unused;
    if(s==4){
        for(int j=0;j<n/8;j++){
            unsigned sum=0;
            for(int i=0;i<8;i+=4){
                byte *p=SCORES+16*i+2*j;
                unsigned floor=255;
                for(int k=0;k<4;k++) floor=min2(floor,min2(p[16*k],p[16*k+1]));
                for(int k=0;k<4;k++){p[16*k]-=floor;p[16*k+1]-=floor;}
                sum+=floor;
            }
            ORIGIN[j]=sum;
        }
    }else{
        int d=s/8;
        for(int j=0;j<n/8;j+=2*d) for(int k=j;k<j+d;k++){
            unsigned sum=ORIGIN[k]+ORIGIN[k+d];
            ORIGIN[k]=ORIGIN[k+d]=sum;
        }
    }
    if(2*s==n){
        // live_step doubles B.base on this layer.
        B.base+=ORIGIN[0];
        for(int j=0;j<n/8;j++) ORIGIN[j]=0;
    }
}
static ROUTINE void live_step(int n,int s,int unused){
    (void)unused;
    int d=s<8?s*8:s/8;
    B.base*=2;
    for(int i=0;i<64;i+=2*d) for(int k=i;k<i+d;k++){
        if(n==32 && (k&4)) continue;
        byte *p=SCORES+2*k,*q=p+2*d;
        unsigned a=p[0],b=p[1],c=q[0],e=q[1];
        p[0]=min2(a+c,b+e+1);
        p[1]=min2(b+e,a+c+1);
        q[0]=min2(a+e,b+c+1);
        q[1]=min2(b+c,a+e+1);
    }
}
static ROUTINE void read_live(int n,int r,int a){
    (void)n;(void)r;(void)a;
    if(!query.kind){
        unsigned t=query.id,j=t/16;
        answer=B.base+2*(ORIGIN[j]+SCORES[16*(t/2%8)+2*j+(t&1)]);
        return;
    }
    unsigned best=~0u,sum=0,num=0;
    for(int i=0;i<8;i++){
        unsigned mask=query.mask[i];
        while(mask){
            unsigned slot=__builtin_ctz(mask),j=slot/2;
            mask&=mask-1;
            unsigned v=ORIGIN[j]+SCORES[i*16+slot];
            if(query.kind==1) best=min2(best,512*v+16*j+2*i+(slot&1));
            else {sum+=v;num++;}
        }
    }
    answer=query.kind==1?(B.base<<8)+best:B.base*num+2*sum;
}

// Convert final signed differences and sum to the reversible phase state.
static ROUTINE void recover(int n,int r,int lg){
    (void)r;(void)lg;
    u64 pos=0,neg=0,base=B.base*n;
    for(int k=0;k<n;k++){
        const byte *p=SCORES+16*(k%8)+2*(k/8);
        base+=2*(ORIGIN[k/8]+min2(p[0],p[1]));
        pos|=(u64)(p[0]>p[1])<<k;
        neg|=(u64)(p[0]<p[1])<<k;
    }
    A.base=base;A.p[0]=pos;A.p[1]=pos>>32;A.m[0]=neg;A.m[1]=neg>>32;
}

enum { LAG=ARMS, BYTES, METHODS, LIMITS=15 };
static ROUTINE void start21(int n,int lg,int a){
    if(a!=BYTES){begin_stream(n,lg,a==LAG?LAZY:a);return;}
    for(int i=64;i<288;i++) kernel_stack[i]=0;
    invoke(prepare,n,2,FIELD);
    invoke(expand,n,0,0);
    invoke(initialize,n,0,0);
    CUR=0;
}
static ROUTINE void advance21(int n,int lg,int a,int t){
    if(a==LAG){
        if(t>CUR+2) catch_up(n,lg,t-2);
    }else if(a==BYTES){
        if(!t) return;
        int s=1<<((t-1)%lg);
        if(s>=4) invoke(origins,n,s,0);
        invoke(live_step,n,s,0);
        CUR=t;
    }else tick(n,lg,a,t);
}
static ROUTINE void reply21(int n,int lg,int a,int t){
    if(a==BYTES) invoke(read_live,n,t,0);
    else respond(n,lg,a==LAG?LAZY:a,t);
}
static ROUTINE void undo21(int n,int lg,int a){
    if(a!=BYTES){inverse(n,lg,a);return;}
    invoke(recover,n,0,0);
    invoke(undo,n,9,lg);
}
// All below is harness state. The ordinary binary leaves the meter at zero.
volatile u32 meter,spill;
static byte snap21[METHODS][153];
static ROUTINE unsigned compare21(int ctrl,int n,int a){
    unsigned bad=0;
    for(int i=0;i<153;i++){
        int used=a==BYTES || i==152 || (CUR==COMPACT?i<24:i<8+2*n || (a==LOCAL && i>=136));
        byte v=used?kernel_stack[64+i]:0;
        if(ctrl) bad+=snap21[a][i]!=v;
        else snap21[a][i]=v;
    }
    return bad;
}
static ROUTINE unsigned final21(int n,int lg,int a){
    if(a!=BYTES) return final_errors(n,lg,a);
    unsigned bad=CUR!=7*lg;
    for(int k=0;k<2*n;k++)
        bad+=B.base+2*(ORIGIN[k/16]+SCORES[16*(k/2%8)+2*(k/16)+(k&1)])!=history[7*lg][k];
    return bad;
}
typedef struct {
    u64 peak;
    u32 job,t,kind,hits,miss[LIMITS];
} Peak;
typedef struct {
    u64 setup,clock,delivery,service,output,finish,scan,inverse;
    Peak peak[2];
} Bill;
static Bill bills[METHODS];
static ROUTINE void observe(Peak *p,u64 v,int job,int t){
    p->hits++;
    if(v>p->peak){
        p->peak=v;p->job=job;p->t=t;p->kind=query.kind;
    }
    for(int i=0;i<LIMITS;i++) p->miss[i]+=v>(512u<<i);
}
static ROUTINE int deliver21(u32 *rng,int *busy,int law,int lg,int t,int alter,u32 key,int n,int job){
    if(law!=4) return reveal(rng,busy,law,t%lg==0,alter,key,n);
    if((t>=7*lg-1)==alter) return 0;
    if(alter) next_question(key^0x34dcba17u,n);
    else{
        query.kind=1+((t+job)&1);
        query.id=0;
        for(int i=0;i<8;i++) query.mask[i]=n==32?255:65535;
    }
    return 1;
}
static ROUTINE u32 run21(int n,int lg,int law,int job,int a,int ctrl,int record){
    u32 lo=src[0],hi=src[1],bad=0;
    u32 rng=0xc4b12a6du^(SEED*7291u+n*5101u+job*0x2571cu);
    u32 seed=0x72c9ad67u^(SEED*21179u+n*1087u+job*0xadd3bu);
    int cut=1+(int)((seed^rng)%(7*lg-1)),busy=0;
    Bill *log=&bills[a];
    u64 want=~0ull;
    answer=~0ull;
    int seen=0;
    u64 before=ticks();
    start21(n,lg,a);
    u64 after=ticks();
    if(!ctrl) log->setup+=after-before;
    for(int t=0;t<=7*lg;t++){
        query=(Query){~0u,~0u,{0}};
        u64 b=ticks();
        advance21(n,lg,a,t);
        meter=0;
        u64 c=ticks();
        int hit=deliver21(&rng,&busy,law,lg,t,ctrl && t>cut,seed+0x9e3779b9u*t,n,job);
        u64 d=ticks();
        if(hit) reply21(n,lg,a,t);
        u64 e=ticks();
        if(!ctrl){
            log->clock+=c-b;
            log->delivery+=d-c;
            if(hit) log->service+=e-d;
            else log->clock+=e-d;
        }
        if(hit){
            observe(&log->peak[ctrl],meter?meter:e-d,job,t);
            seen++;
            want=target(n,t);
            u64 start=ticks();
            bad+=answer!=want;
            u64 end=ticks();
            if(!ctrl) log->output+=end-start;
            if(record) record_request(n,t,ctrl,want);
        }
        if(t==cut) bad+=compare21(ctrl,n,a);
    }
    if(!seen && record && !ctrl) empty++;
    u64 p=ticks();
    finish(n,lg);
    u64 q=ticks();
    bad+=check(want,lo,hi,job,ctrl);
    u64 r=ticks();
    bad+=final21(n,lg,a);
    u64 u=ticks();
    undo21(n,lg,a);
    u64 v=ticks();
    if(!ctrl){log->finish+=q-p;log->scan+=r-q;log->inverse+=v-u;}
    bad+=A.base!=0 || A.p[0]!=lo || A.p[1]!=hi || A.m[0]!=~lo || A.m[1]!=(n==64?~hi:0);
    bad+=check(want,lo,hi,job,ctrl);
    return bad;
}
void deadline_guest(void){
    out(0x3fb,3);put('O');put('K');put(10);
    for(int i=0;i<64;i++) kernel_stack[i]=kernel_stack[i+288]=(byte)(SEED+i);
    for(int n=32;n<=64;n*=2) for(int law=0;law<5;law++){
        int lg=n==32?5:6;
        state=SEED+907*n;
        signature[0]=signature[1]=2166136261u;
        hits[0]=hits[1]=stale20=eligible=empty=0;
        for(int j=0;j<3;j++) counts20[j]=0;
        for(unsigned j=0;j<sizeof(bills);j++) ((byte*)bills)[j]=0;
        u32 bad=0,noise=0;
        for(int job=0;job<CASES;job++){
            fixture(n,job&1);
            u32 lo=src[0],hi=src[1];
            truth_path(n,lg);
            for(int ctrl=0;ctrl<2;ctrl++){
                signature[ctrl]=fold(signature[ctrl],lo|((u64)hi<<32));
                for(int i=0;i<1024;i++) tape[i]=guard(i)^job^(ctrl?~0u:0u);
                for(int i=0;i<METHODS;i++){
                    int mode=(job+SEED+(SEED%2?1:METHODS-1)*i+ctrl)%METHODS;
                    u32 faults=run21(n,lg,law,job,mode,ctrl,!i);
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
        for(int i=0;i<METHODS;i++){
            Bill *v=&bills[i];
            number(i);wide(v->setup);wide(v->clock);wide(v->delivery);wide(v->service);
            wide(v->output);wide(v->finish);wide(v->scan);wide(v->inverse);
            for(int ctrl=0;ctrl<2;ctrl++){
                Peak *p=&v->peak[ctrl];
                wide(p->peak);number(p->job);number(p->t);number(p->kind);number(p->hits);
                for(int j=0;j<LIMITS;j++) number(p->miss[j]);
            }
            put(10);
        }
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
