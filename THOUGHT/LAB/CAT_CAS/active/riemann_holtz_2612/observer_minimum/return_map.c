/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B return_map.py --verify
*/
#include "serial.h"
typedef unsigned short word;
#include "bend_data.inc"
#include "return_data.inc"
enum {NA=6,JOBS=512};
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
INLINE word detect(const word *x,int n){
    unsigned best=65535;
    for(int k=0;k<n;k++){
        unsigned a=x[k]&255,b=x[k]>>8;
        unsigned candidate=(lesser(a,b)<<8)+2*k+(b<a);
        best=lesser(best,candidate);
    }
    return best;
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
// The low 128 bytes of the existing stack allowance hold the entire
// reversible state. Report the maximum stack use above it at build time.
typedef signed char phase;
#define Q ((phase *)(kernel_stack+64))
#define C (kernel_stack+128)
#define CODE (kernel_stack+64)
INLINE int sign(int v){return (v>0)-(v<0);}
INLINE void layer(int n,int s,int undo){
    for(int i=0;i<s;i++){
        int l=0,r=0;
        for(int j=i;j<n;j+=2*s){
            int a=Q[j],b=Q[j+s];
            int u=sign(a+b),v=sign(a-b);
            int product=undo?u*v:a*b;
            l+=product<0;
            r+=product>0;
            Q[j]=u;Q[j+s]=v;
        }
        if(s>1){l*=2;r*=2;}
        if(undo){
            C[i]-=l;
            C[i+s]-=C[i]+r;
        }else{
            C[i+s]+=C[i]+r;
            C[i]+=l;
        }
    }
}
INLINE void propagate(int n){
    for(int s=1;s<n;s*=2) layer(n,s,0);
}
static ROUTINE void inverse_field(int n){
    for(int s=n/2;s;s/=2) layer(n,s,1);
}
INLINE void full(int n){
    const byte *input=(const byte *)src;
    for(int j=0;j<n;j++) Q[j]=2*((input[j/8]>>(j%8))&1)-1;
    // C is already zero from the timed common workspace clear.
    propagate(n);
    unsigned best=65535;
    for(int j=0;j<n;j++)
        best=lesser(best,256*C[j]+2*j+(Q[j]>0));
    answer=best;
}
static ROUTINE void forward(int n,int a,int b){
    (void)a;(void)b;full(n);
}
static ROUTINE void roundtrip(int n,int a,int b){
    (void)a;(void)b;full(n);
    inverse_field(n);
}

// Read the octet image using *only* its eight trits. The original
// source, the answer and the eight minima are not needed for inversion.
static ROUTINE void inverse_code(int n){
    for(int j=0;j<n;j+=8){
        int key=0;
        for(int i=7;i>=0;i--) key=3*key+(CODE[j+i]&3);
        CODE[j/8]=backward[key];
    }
    for(int j=n/8;j<n;j++) CODE[j]=0;
}
static ROUTINE void compiled(int n,int a,int b){
    (void)a;(void)b;
    const byte *input=(const byte *)src;
    for(int j=0;j<n;j+=8) __builtin_memcpy(CODE+j,trits+input[j/8]*8,8);
    const word *upper=n==32?top4:top8;
    unsigned best=65535;
    for(int i=0;i<8;i++){
        unsigned key=0,base=0;
        for(int j=n-8;j>=0;j-=8){
            byte x=CODE[j+i];
            key=3*key+(x&3);
            base+=x>>2;
        }
        best=lesser(best,256*base+upper[key]+2*i);
    }
    answer=best;
    inverse_code(n);
}
static const Method arms[NA]={tiled,reduced,fixed,forward,roundtrip,compiled};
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
// All source comparisons below are independent harness work after
// the methods return. Keep the base integrity timing identical per arm.
static ROUTINE u32 check(word want,u32 lo,u32 hi,int job,int ctrl){
    u32 bad=answer!=want;
    bad+=src[0]!=lo || src[1]!=hi;
    for(int i=0;i<1024;i++) bad+=tape[i]!=(guard(i)^job^(ctrl?~0u:0u));
    for(int i=0;i<64;i++)
        bad+=kernel_stack[i]!=(byte)(SEED+i) || kernel_stack[i+288]!=(byte)(SEED+i);
    return bad;
}
static ROUTINE u32 inspect(int arm,int n,int neg){
    const byte *input=(const byte *)src;
    u32 bad=0;
    if(arm==3){
        for(int i=0;i<n;i++){
            bad+=C[i]+2*(Q[i]>0)!=cost[2*i+neg];
            bad+=C[i]+2*(Q[i]<0)!=cost[2*i+1-neg];
        }
    }else if(arm==4){
        for(int i=0;i<n;i++){
            int bit=(input[i/8]>>(i%8))&1;
            bad+=Q[i]!=2*bit-1 || C[i]!=0;
        }
    }else if(arm==5){
        for(int i=0;i<n;i++) bad+=CODE[i]!=(i<n/8?input[i]:0);
    }
    return bad;
}
static ROUTINE void from_costs(int n,int change){
    // Recover solely from the original optimum cost differences.
    for(int i=0;i<n;i++){
        Q[i]=sign(cost[2*i]-cost[2*i+1]);
        C[i]=0;
    }
    if(change>=0) Q[change]=Q[change]==1?-1:Q[change]+1;
    inverse_field(n);
}
static ROUTINE u32 phase_errors(int n){
    u32 e=0;
    for(int j=0;j<n;j++){
        int bit=(src[j/32]>>(j%32))&1;
        e+=Q[j]!=2*bit-1;
    }
    return e;
}
static ROUTINE u32 arbitrary(int n,int job){
    for(int j=0;j<n;j++){
        Q[j]=(int)(random32()%3)-1;
        C[j]=(byte)(241+job+19*j);
    }
    byte old[128];
    for(int i=0;i<128;i++) old[i]=CODE[i];
    propagate(n);
    inverse_field(n);
    u32 e=0;
    for(int i=0;i<128;i++) e+=old[i]!=CODE[i];
    return e;
}
static void wide(u64 x){number(x>>32);number(x);}
void guest(void){
    out(0x3fb,3);put('O');put('K');put(10);
    for(int i=0;i<64;i++) kernel_stack[i]=kernel_stack[i+288]=(byte)(SEED+i);
    for(int n=32;n<=64;n*=2) for(int f=0;f<3;f++){
        state=SEED+n*109+f*877;
        u64 elapsed[NA]={0},audit[NA]={0},extra[NA]={0};
        u32 h=2166136261u,bad=0,noise=0,signal=0,phase_bad=0,arbitrary_bad=0;
        for(int job=0;job<JOBS;job++){
            fixture(n,f);
            reference(n);
            int t;
            word want=select_best(cost,n,0,&t);
            word inv=select_best(cost,n,1,&t);
            u32 lo=src[0],hi=src[1];
            h=(((h^lo)*16777619u^hi)*16777619u^want)*16777619u;
            from_costs(n,-1);
            phase_bad+=phase_errors(n);
            from_costs(n,job%n);
            signal+=phase_errors(n)>0;
            u32 save=state;
            state=SEED+job*5197u+f*9901u+n*37u;
            arbitrary_bad+=arbitrary(n,job);
            state=save;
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
                    u64 common=ticks();
                    u32 internal=inspect(a,n,ctrl);
                    u64 end=ticks();
                    if(ctrl) noise+=faults+internal;
                    else{
                        elapsed[a]+=task;audit[a]+=common-begin;
                        extra[a]+=end-common;bad+=faults+internal;
                    }
                }
            }
        }
        number(n);number(f);number(JOBS);
        for(int a=0;a<NA;a++){wide(elapsed[a]);wide(audit[a]);wide(extra[a]);}
        number(h);number(bad);number(noise);number(signal);
        number(phase_bad);number(arbitrary_bad);put(10);
        if(bad || noise || phase_bad || arbitrary_bad || signal!=JOBS) out(0xf4,2);
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
