/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B wave.py --verify
*/
#include "serial.h"
typedef signed char amp;
#include "wave_data.inc"
enum {SCAN,ARITH,WALSH,TABLE,ORBIT,UNROLL,NA};
enum {JOBS=512};
#define INLINE static inline __attribute__((always_inline))
#define ROUTINE __attribute__((noinline,noclone))
static u32 src[2];
static byte answer;
byte kernel_stack[352] __attribute__((aligned(16)));
typedef void (*Method)(int,int,int);
extern void invoke(Method,int,int,int);

INLINE int count(u32 x,int arithmetic){
    if(!arithmetic)
        return ones[x&255]+ones[(x>>8)&255]+ones[(x>>16)&255]+ones[x>>24];
    x-=((x>>1)&0x55555555u);
    x=(x&0x33333333u)+((x>>2)&0x33333333u);
    x=(x+(x>>4))&0x0f0f0f0fu;
    return (x*0x01010101u)>>24;
}
INLINE void scan(int n,int arithmetic){
    int best=-1,idx=0;
    for(int k=0;k<n;k++){
        int dist=count(src[0]^masks[k][0],arithmetic);
        if(n==64) dist+=count(src[1]^masks[k][1],arithmetic);
        int v=n-2*dist;
        int score=__builtin_abs(v);
        if(score>best){best=score;idx=k+(v<0?n:0);}
    }
    answer=idx;
}
INLINE void load(amp *x,int n,int table){
    const byte *input=(const byte *)src;
    for(int i=0;i<n;i+=8){
        const amp *row=table?first[input[i/8]]:signs[input[i/8]];
        __builtin_memcpy(x+i,row,8);
    }
}
INLINE byte observe(const amp *x,int n,int oriented){
    int best=-1,idx=0;
    for(int k=0;k<n;k++){
        int v=__builtin_abs((int)x[k]);
        if(v>best){best=v;idx=k;}
    }
    int flip=oriented?(ones[idx]&1):0;
    return idx+n*((x[idx]<0)^flip);
}
INLINE void layer(amp *x,int n,int s){
    for(int i=0;i<n;i+=2*s){
        #pragma GCC unroll 8
        for(int j=0;j<s;j++){
            int a=x[i+j],b=x[i+j+s];
            x[i+j]=a+b;
            x[i+j+s]=a-b;
        }
    }
}
INLINE void transform(int n,int table){
    amp x[64];
    load(x,n,table);
    if(!table) for(int s=1;s<8;s*=2) layer(x,n,s);
    layer(x,n,8);
    layer(x,n,16);
    if(n==64) layer(x,64,32);
    answer=observe(x,n,0);
}

// The signed numerators are scaled by sqrt(2)^t. No feedback from
// the observer. The routing, horizon and coupling are input independent.
INLINE void tick(const amp *x,amp *y,int half,int mix,int wide){
    if(wide){
        #pragma GCC unroll 8
        for(int j=0;j<half;j++){
            int a=x[2*j],b=x[2*j+1];
            y[j]=a+b;
            y[j+half]=b-a;
        }
    }else{
        for(int j=0;j<half;j++){
            int a=x[2*j],b=x[2*j+1];
            y[j]=mix?a+b:a;
            y[j+half]=mix?b-a:b;
        }
    }
}
INLINE void evolve(int n,int wide){
    amp buffers[2][64];
    amp *x=buffers[0],*y=buffers[1];
    load(x,n,0);
    for(int t=1;t<n;t*=2){
        tick(x,y,n/2,1,wide);
        amp *tmp=x;x=y;y=tmp;
    }
    answer=observe(x,n,1);
}
#define METHOD(fn,expr) static ROUTINE void fn(int n,int a,int b){(void)a;(void)b;expr;}
METHOD(lookup,scan(n,0))
METHOD(arithmetic,scan(n,1))
METHOD(walsh,transform(n,0))
METHOD(table,transform(n,1))
METHOD(orbit,evolve(n,0))
METHOD(unrolled,evolve(n,1))
static const Method arms[NA]={lookup,arithmetic,walsh,table,orbit,unrolled};

static ROUTINE u64 execute(int arm,int n){
    u64 begin=ticks();
    for(int i=64;i<288;i++) kernel_stack[i]=0;
    invoke(arms[arm],n,0,0);
    return ticks()-begin;
}

// Harness-only instrumentation. Direct distances use individual bits.
static int truth[64];
static int parity(int a){
    int p=0;
    while(a){p^=a&1;a>>=1;}
    return p;
}
static ROUTINE int reference(int n,u32 *ties){
    int best=n+1,idx=0,multiple=0;
    for(int k=0;k<n;k++){
        int d=0;
        for(int j=0;j<n;j++) d+=((src[j/32]>>(j%32))&1)^parity(k&j);
        truth[k]=n-2*d;
        for(int b=0;b<2;b++){
            int r=b?n-d:d;
            if(r<best){best=r;idx=k+n*b;multiple=0;}
            else if(r==best) multiple=1;
        }
    }
    *ties+=multiple;
    return idx;
}
static ROUTINE int trace(int n,int mode,u32 *faults){
    amp buffers[2][64];
    amp *x=buffers[0],*y=buffers[1];
    load(x,n,0);
    for(int t=1;t<n;t*=2){
        tick(x,y,n/2,mode!=1,mode==3);
        int energy=0;
        for(int j=0;j<n;j++){
            energy+=y[j]*y[j];
            if(mode==2 && t*2<n) y[j]=y[j]<0?-1:1;
        }
        if(!mode || mode==3) *faults+=energy!=2*n*t;
        amp *tmp=x;x=y;y=tmp;
    }
    if(!mode || mode==3) for(int k=0;k<n;k++)
        *faults+=x[k]!=(parity(k)?-truth[k]:truth[k]);
    return observe(x,n,1);
}
static ROUTINE int fixture(int n,int family){
    if(!family){
        src[0]=random32();
        src[1]=n==64?random32():0;
        return -1;
    }
    int code=random32()%(2*n);
    u32 flipped[2]={0,0};
    src[0]=src[1]=0;
    for(int j=0;j<n;j++)
        src[j/32]|=(u32)(parity((code%n)&j)^(code>=n))<<(j%32);
    for(int i=0;i<(family==1?n/8:n/4);){
        int j=random32()%n;
        u32 mask=1u<<(j%32);
        if(!(flipped[j/32]&mask)){
            flipped[j/32]|=mask;
            src[j/32]^=mask;
            i++;
        }
    }
    return code;
}
static ROUTINE u32 check(int want,u32 lo,u32 hi,int job,int ctrl){
    u32 bad=answer!=want;
    bad+=src[0]!=lo || src[1]!=hi;
    for(int i=0;i<1024;i++) bad+=tape[i]!=(guard(i)^job^(ctrl?~0u:0u));
    for(int i=0;i<64;i++)
        bad+=kernel_stack[i]!=(byte)(SEED+i) || kernel_stack[i+288]!=(byte)(SEED+i);
    return bad;
}
static void wide(u64 x){number(x>>32);number(x);}
void guest(void){
    out(0x3fb,3);put('O');put('K');put(10);
    for(int i=0;i<64;i++) kernel_stack[i]=kernel_stack[i+288]=(byte)(SEED+i);
    for(int n=32;n<=64;n*=2) for(int f=0;f<3;f++){
        state=SEED+n*101+f*337;
        u64 elapsed[NA]={0},audit[NA]={0};
        u32 h=2166136261u,bad=0,noise=0,off=0,clipped=0,ties=0,restored=0;
        for(int job=0;job<JOBS;job++){
            int origin=fixture(n,f);
            int want=reference(n,&ties);
            restored+=origin==want;
            u32 lo=src[0],hi=src[1];
            h=(((h^lo)*16777619u^hi)*16777619u^want)*16777619u;
            int compact=trace(n,0,&bad);bad+=compact!=want;
            int expanded=trace(n,3,&bad);bad+=expanded!=want;
            off+=trace(n,1,&bad)!=want;
            clipped+=trace(n,2,&bad)!=want;
            for(int c=0;c<2;c++){
                int ctrl=c^((job+SEED)&1);
                u32 x=ctrl?~lo:lo,y=ctrl && n==64?~hi:hi;
                src[0]=x;src[1]=y;
                for(int i=0;i<1024;i++) tape[i]=guard(i)^job^(ctrl?~0u:0u);
                for(int k=0;k<NA;k++){
                    int a=(k*((SEED%2)?1:NA-1)+job+SEED+c)%NA;
                    answer=255;
                    u64 t=execute(a,n);
                    u64 begin=ticks();
                    u32 errors=check(ctrl?want^n:want,x,y,job,ctrl);
                    u64 duration=ticks()-begin;
                    if(ctrl) noise+=errors;
                    else {elapsed[a]+=t;audit[a]+=duration;bad+=errors;}
                }
            }
        }
        number(n);number(f);number(JOBS);
        for(int a=0;a<NA;a++){wide(elapsed[a]);wide(audit[a]);}
        number(h);number(bad);number(noise);number(off);number(clipped);number(ties);number(restored);put(10);
        if(bad || noise) out(0xf4,2);
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
