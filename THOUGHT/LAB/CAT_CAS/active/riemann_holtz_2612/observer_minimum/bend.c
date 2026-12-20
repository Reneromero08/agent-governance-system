/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bend.py --verify
*/
#include "serial.h"
typedef unsigned short word;
#include "bend_data.inc"
enum {NA=5,JOBS=512};
#define INLINE static inline __attribute__((always_inline))
#define ROUTINE __attribute__((noinline,noclone))
static u32 src[2];
static word answer;
byte kernel_stack[352] __attribute__((aligned(16)));
typedef void (*Method)(int,int,int);
extern void invoke(Method,int,int,int);
INLINE unsigned lesser(unsigned a,unsigned b){return a<b?a:b;}
INLINE word flip(word x){return (x>>8)|(x<<8);}
INLINE word bend(word x,int cap){
    unsigned a=x&255,b=x>>8;
    if(!cap) return x;
    return lesser(a,b+2)|(lesser(b,a+2)<<8);
}
// Each component is at most 64. No carry can cross the byte boundary.
INLINE void mix(word *x,int n,int stride,int cap){
    for(int base=0;base<n;base+=stride*2){
        for(int j=base;j<base+stride;j++){
            word u=x[j],v=x[j+stride];
            x[j]=bend(u+v,cap);
            x[j+stride]=bend(u+flip(v),cap);
        }
    }
}
INLINE void evolve(word *x,int n,int rotate,int cap){
    const byte *input=(const byte *)src;
    for(int i=0;i<n;i++) x[i]=(input[i/8]>>(i%8))&1?1:256;
    for(int s=1;s<n;s*=2){
        mix(x,n,rotate?1:s,cap);
        if(rotate){
            const byte *route=n==32?route32:route64;
            int len=n==32?sizeof(route32):sizeof(route64);
            for(int j=0;j<len;j+=2){
                int a=route[j],b=route[j+1];
                word tmp=x[a];x[a]=x[b];x[b]=tmp;
            }
        }
    }
}
INLINE word detect(const word *x,int n){
    unsigned best=65535;
    for(int k=0;k<n;k++){
        unsigned a=x[k]&255,b=x[k]>>8;
        unsigned candidate=(lesser(a,b)<<8)+2*k+(b<a);
        best=lesser(best,candidate);
    }
    return best;
}
static ROUTINE void cycling(int n,int unused,int spare){
    (void)unused;(void)spare;
    word x[64];evolve(x,n,1,1);answer=detect(x,n);
}
static ROUTINE void moving(int n,int unused,int spare){
    (void)unused;(void)spare;
    word x[64];evolve(x,n,0,1);answer=detect(x,n);
}
static ROUTINE void tiled(int n,int unused,int spare){
    (void)unused;(void)spare;
    const byte *input=(const byte *)src;
    word x[64];
    for(int i=0;i<n;i+=8) __builtin_memcpy(x+i,octets+8*input[i/8],16);
    for(int s=8;s<n;s*=2) mix(x,n,s,1);
    answer=detect(x,n);
}
INLINE word reduce_top(int blocks,int unroll){
    const byte *input=(const byte *)src;
    const word *upper=blocks==4?top4:top8;
    unsigned best=65535;
    for(int low=0;low<8;low++){
        unsigned base=0,key=0;
        if(unroll){
            #pragma GCC unroll 8
            for(int j=blocks-1;j>=0;j--){
                unsigned item=trits[8*input[j]+low];
                key=3*key+(item&3);
                base+=item>>2;
            }
        }else{
            for(int j=blocks-1;j>=0;j--){
                unsigned item=trits[8*input[j]+low];
                key=3*key+(item&3);
                base+=item>>2;
            }
        }
        best=lesser(best,256*base+upper[key]+2*low);
    }
    return best;
}
static ROUTINE void reduced(int n,int unused,int spare){
    (void)unused;(void)spare;answer=reduce_top(n/8,0);
}
static ROUTINE void fixed(int n,int unused,int spare){
    (void)unused;(void)spare;answer=n==32?reduce_top(4,1):reduce_top(8,1);
}
static const Method arms[NA]={tiled,reduced,fixed,cycling,moving};
static ROUTINE u64 execute(int arm,int n){
    u64 begin=ticks();
    for(int i=64;i<288;i++) kernel_stack[i]=0;
    invoke(arms[arm],n,0,0);
    return ticks()-begin;
}

// Independent verifier, evaluating each pattern separately in integers.
static int cost[128],plain[128];
static int parity(int x){
    int p=0;
    for(;x;x/=2) p^=x&1;
    return p;
}
static ROUTINE void reference(int n){
    int a[64],b[64];
    for(int k=0;k<n;k++){
        int h=0;
        for(int j=0;j<n;j++){
            a[j]=((src[j/32]>>(j%32))&1)^parity(j&k);
            h+=a[j];
            b[j]=1-a[j];
        }
        plain[2*k]=h;plain[2*k+1]=n-h;
        for(int s=n;s>1;s/=2){
            for(int j=0;j<s/2;j++){
                int u=a[2*j]+a[2*j+1],v=b[2*j]+b[2*j+1];
                if(u>v+2) u=v+2;
                if(v>u+2) v=u+2;
                a[j]=u;b[j]=v;
            }
        }
        cost[2*k]=a[0];cost[2*k+1]=b[0];
    }
}
static ROUTINE word select_best(const int *v,int n,int neg,int *tie){
    int best=0;
    *tie=0;
    for(int j=1;j<2*n;j++){
        if(v[j^neg]<v[best^neg]){best=j;*tie=0;}
        else if(v[j^neg]==v[best^neg]) *tie=1;
    }
    return best+256*v[best^neg];
}
static ROUTINE u32 trace(int n,int rotate,int cap){
    word x[64];
    evolve(x,n,rotate,cap);
    const int *want=cap?cost:plain;
    u32 errors=0;
    for(int i=0;i<n;i++){
        errors+=(x[i]&255)!=want[2*i];
        errors+=(x[i]>>8)!=want[2*i+1];
    }
    return errors;
}
static ROUTINE int fixture(int n,int family){
    if(!family){
        src[0]=random32();
        src[1]=n==64?random32():0;
        return -1;
    }
    int tag=random32()%(2*n);
    src[0]=src[1]=0;
    for(int j=0;j<n;j++)
        src[j/32]|=(u32)(parity((tag/2)&j)^(tag&1))<<(j%32);
    if(family==2){
        u32 used=0;
        for(int i=0;i<n/32;){
            unsigned b=random32()%(n/8);
            if(!(used&(1u<<b))){
                used|=1u<<b;
                src[b/4]^=255u<<((b%4)*8);i++;
            }
        }
    }
    u32 flipped[2]={0,0};
    for(int i=0;i<(family==1?n/8:n/16);){
        int j=random32()%n;
        u32 mask=1u<<(j%32);
        if(!(flipped[j/32]&mask)){
            flipped[j/32]|=mask;src[j/32]^=mask;i++;
        }
    }
    return tag;
}
static ROUTINE u32 check(word want,u32 lo,u32 hi,int job,int ctrl){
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
        state=SEED+n*109+f*877;
        u64 elapsed[NA]={0},audit[NA]={0};
        u32 h=2166136261u,bad=0,noise=0,different=0,strict=0,ties=0,plain_ties=0;
        u32 recovered=0,linear=0;
        for(int job=0;job<JOBS;job++){
            int tag=fixture(n,f);
            reference(n);
            int t;
            word want=select_best(cost,n,0,&t);ties+=t;
            word old=select_best(plain,n,0,&t);plain_ties+=t;
            word inv=select_best(cost,n,1,&t);
            u32 lo=src[0],hi=src[1];
            different+=(byte)want!=(byte)old;
            strict+=cost[(byte)old]>(want>>8);
            recovered+=tag==(byte)want;
            linear+=tag==(byte)old;
            h=((((h^lo)*16777619u^hi)*16777619u^want)*16777619u^old)*16777619u;
            bad+=trace(n,1,1);bad+=trace(n,0,1);bad+=trace(n,1,0);
            for(int c=0;c<2;c++){
                int ctrl=c^((job+SEED)&1);
                u32 x=ctrl?~lo:lo,y=ctrl && n==64?~hi:hi;
                src[0]=x;src[1]=y;
                for(int i=0;i<1024;i++) tape[i]=guard(i)^job^(ctrl?~0u:0u);
                for(int k=0;k<NA;k++){
                    int a=(k*((SEED%2)?1:NA-1)+job+SEED+c)%NA;
                    answer=65535;
                    u64 task=execute(a,n);
                    u64 begin=ticks();
                    u32 faults=check(ctrl?inv:want,x,y,job,ctrl);
                    u64 duration=ticks()-begin;
                    if(ctrl) noise+=faults;
                    else {elapsed[a]+=task;audit[a]+=duration;bad+=faults;}
                }
            }
        }
        number(n);number(f);number(JOBS);
        for(int a=0;a<NA;a++){wide(elapsed[a]);wide(audit[a]);}
        number(h);number(bad);number(noise);number(different);number(strict);
        number(ties);number(plain_ties);number(recovered);number(linear);put(10);
        if(bad || noise) out(0xf4,2);
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
