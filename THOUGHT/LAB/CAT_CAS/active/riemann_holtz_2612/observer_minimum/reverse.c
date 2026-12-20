/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reverse.py --verify
*/
#include "serial.h"
typedef unsigned short word;
typedef u32 alias_word __attribute__((may_alias));
enum { SCALAR, EIGHT, PACK, FAST, CHECK, EACH, BLOCK, NA };
enum { MAXN=4096, JOBS=64 };
#define INLINE static inline __attribute__((always_inline))
#define ROUTINE __attribute__((noinline,noclone))
#define D (*(volatile byte *)0x200000)
static byte src[MAXN] __attribute__((aligned(4))), backup[MAXN], samples[MAXN];
static word dst[MAXN], truth[MAXN];
byte kernel_stack[352] __attribute__((aligned(16)));

INLINE byte endpoint(int n,int arm){
    u32 total=0;
    if(arm==SCALAR){
        for(int i=0;i<n;i++) total+=src[i];
    }else if(arm==EIGHT){
        for(int i=0;i<n;i+=8){
            #pragma GCC unroll 8
            for(int j=0;j<8;j++) total+=src[i+j];
        }
    }else{
        // 128 bytes per halfword lane per block, at most 32640.
        for(int i=0;i<n;i+=256){
            u32 sums=0;
            #pragma GCC unroll 4
            for(int j=0;j<256;j+=4){
                u32 w=*(const alias_word *)(src+i+j);
                sums+=(w&0xff00ffu)+((w>>8)&0xff00ffu);
            }
            total+=sums+(sums>>16);
        }
    }
    return total;
}
INLINE word output(byte x,unsigned *y){
    *y=(3*(*y)+x+2)>>2;
    return x|(*y<<8);
}
typedef void (*Method)(int,int,int);
extern void invoke(Method,int,int,int);

static ROUTINE void checkpoints(int n,int unused,int dummy){
    (void)unused;(void)dummy;
    byte start[64],block[64],x=0;
    for(int i=0;i<n;i+=64){
        start[i/64]=x;
        for(int j=0;j<64;j++) x+=src[i+j];
    }
    unsigned y=x;
    for(int i=n-64;i>=0;i-=64){
        x=start[i/64];
        for(int j=0;j<64;j++) block[j]=(x+=src[i+j]);
        for(int j=63;j>=0;j--) dst[n-1-i-j]=output(block[j],&y);
    }
}
INLINE void direct(int n,int arm){
    byte x=endpoint(n,arm);
    unsigned y=x;
    if(arm==SCALAR || arm==PACK){
        for(int i=n-1;i>0;i--){
            dst[n-1-i]=output(x,&y);
            x-=src[i];
        }
    }else{
        for(int i=n-1;i>=8;i-=8){
            #pragma GCC unroll 8
            for(int j=0;j<8;j++){
                dst[n-1-i+j]=output(x,&y);
                x-=src[i-j];
            }
        }
        #pragma GCC unroll 7
        for(int i=7;i>0;i--){
            dst[n-1-i]=output(x,&y);
            x-=src[i];
        }
    }
    dst[n-1]=output(x,&y);
}
// A negative skip selects the complete path. Only controls pass an index.
INLINE void restore(int n,int width,int skip){
    byte d=D;
    D=d+endpoint(n,PACK);
    unsigned y=(byte)(D-d);
    for(int i=n-1;i>=0;i-=width){
        byte z=D;
        #pragma GCC unroll 8
        for(int j=0;j<width;j++){
            dst[n-1-i+j]=output((byte)(z-d),&y);
            if(i-j!=skip) z-=src[i-j];
        }
        D=z;
    }
}
#define DIRECT(fn,mode) static ROUTINE void fn(int n,int a,int b){(void)a;(void)b;direct(n,mode);}
DIRECT(scalar,SCALAR)
DIRECT(eight,EIGHT)
DIRECT(packed,PACK)
DIRECT(fast,FAST)
static ROUTINE void each(int n,int a,int b){(void)a;(void)b;restore(n,1,-1);}
static ROUTINE void blocks(int n,int a,int b){(void)a;(void)b;restore(n,8,-1);}
static ROUTINE void omit(int n,int skip,int b){(void)b;restore(n,1,skip);}
static const Method arms[NA]={scalar,eight,packed,fast,checkpoints,each,blocks};

static ROUTINE u64 execute(int a,int n){
    u64 t=ticks();
    for(int i=64;i<288;i++) kernel_stack[i]=0;
    invoke(arms[a],n,0,0);
    return ticks()-t;
}
static ROUTINE u32 audit(int n,int job,int ctrl,byte initial){
    u32 errors=0;
    for(int i=0;i<n;i++){
        errors+=dst[i]!=truth[i];
        errors+=src[i]!=backup[i];
    }
    for(int i=0;i<1024;i++){
        u32 want=guard(i)^job^(ctrl?~0u:0u);
        if(!i) want=(want&~255u)|initial;
        errors+=tape[i]!=want;
    }
    for(int i=0;i<64;i++)
        errors+=kernel_stack[i]!=(byte)(SEED+i) || kernel_stack[i+288]!=(byte)(SEED+i);
    return errors;
}
static void wide(u64 x){number(x>>32);number(x);}
void guest(void){
    out(0x3fb,3);put('O');put('K');put(10);
    for(int j=0;j<64;j++) kernel_stack[j]=kernel_stack[j+288]=(byte)(SEED+j);
    for(int n=1024;n<=MAXN;n*=4) for(int local=0;local<2;local++){
        state=SEED+n*17+local*89;
        u64 costs[NA]={0},checks[NA]={0};
        u32 hash=2166136261u,errors=0,noise=0,signal=0,last=0,disturbed=0;
        for(int job=0;job<JOBS;job++){
            unsigned x=0;
            for(int i=0;i<n;i++){
                u32 r=random32();
                src[i]=backup[i]=local?(byte)(r%7-3):(byte)r;
                x=(x+src[i])%256;
                samples[i]=x;
            }
            unsigned y=x;
            for(int i=0;i<n;i++){
                unsigned v=samples[n-1-i];
                y=(y+y+y+v+2)/4;
                truth[i]=v+256*y;
                hash=(hash^truth[i])*16777619u;
            }
            byte start=random32();
            disturbed+=x!=0;
            for(int c=0;c<2;c++){
                int ctrl=c^((job+SEED)&1);
                byte initial=start^(ctrl?255:0);
                for(int i=0;i<1024;i++) tape[i]=guard(i)^job^(ctrl?~0u:0u);
                D=initial;
                for(int k=0;k<NA;k++){
                    int a=(k*(SEED%2?1:NA-1)+job+SEED+c)%NA;
                    for(int i=0;i<n;i++) dst[i]=~truth[i];
                    u64 elapsed=execute(a,n);
                    u64 begin=ticks();
                    u32 faults=audit(n,job,ctrl,initial);
                    u64 check=ticks()-begin;
                    if(ctrl) noise+=faults;
                    else {errors+=faults; costs[a]+=elapsed; checks[a]+=check;}
                }
            }
            int pos=n/2;
            while(pos<n && src[pos]==0) pos++;
            if(pos==n) out(0xf4,2);
            D=start;
            invoke(omit,n,pos,0);
            signal+=((byte)dst[n-pos]!=(byte)truth[n-pos] && D==(byte)(start+src[pos]) && D!=start);
            D=start;
            invoke(omit,n,0,0);
            for(int i=0;i<n;i++) noise+=dst[i]!=truth[i];
            errors+=D!=(byte)(start+src[0]);
            last+=D!=start;
            D=start;
        }
        number(n);number(local);number(JOBS);
        for(int i=0;i<NA;i++){wide(costs[i]);wide(checks[i]);}
        number(hash);number(errors);number(noise);number(signal);number(last);number(disturbed);put(10);
        if(errors || noise || signal!=JOBS) out(0xf4,3);
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
