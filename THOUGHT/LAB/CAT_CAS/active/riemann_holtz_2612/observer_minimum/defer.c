/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B defer.py --verify
*/
#include "serial.h"
typedef unsigned short word;
#include "defer_data.inc"
enum {EXPLICIT,FAST,FIXED,PEEK,FIELD,RETURN,NA,JOBS=128};
#define INLINE static inline __attribute__((always_inline))
#define ROUTINE __attribute__((noinline,noclone))
static u32 src[2];
static u64 answer;
byte kernel_stack[352] __attribute__((aligned(16)));
typedef struct __attribute__((may_alias)){u32 p[2],m[2];u64 base;} State;
#define A (*(State *)(kernel_stack+64))
typedef void (*Method)(int,int,int);
extern void invoke(Method,int,int,int);
INLINE unsigned min2(unsigned a,unsigned b){return a<b?a:b;}
INLINE u32 pop(u32 w){
    return counts[w&255]+counts[(w>>8)&255]+counts[(w>>16)&255]+counts[w>>24];
}
INLINE void load(int n){
    A.p[0]=src[0];A.m[0]=~src[0];
    A.p[1]=src[1];A.m[1]=n==64?~src[1]:0;A.base=0;
}
// Two masks for positive and negative trits. Neither mask means zero.
static const u32 stripes[5]={0x55555555u,0x33333333u,0x0f0f0f0fu,0x00ff00ffu,0xffffu};
INLINE void pair(u32 a,u32 b,u32 c,u32 d,u32 *u,u32 *v,u32 *w,u32 *z){
    *u=(a|c)&~(b|d); *v=(b|d)&~(a|c);
    *w=(a|d)&~(b|c); *z=(b|c)&~(a|d);
}
static ROUTINE void advance(int lg,int first,int undo){
    unsigned inc=0;
    int halves=lg-4;
    for(int r=0;r<lg;r++){
        int axis=undo?lg-1-r:r;
        int s=1<<axis;
        u32 both=0;
        if(axis==5){
            u32 a=A.p[0],b=A.m[0],c=A.p[1],d=A.m[1];
            u32 u,v,w,z;
            pair(a,b,c,d,&u,&v,&w,&z);
            both=undo?((u|v)&(w|z)):((a|b)&(c|d));
            A.p[0]=u;A.m[0]=v;A.p[1]=w;A.m[1]=z;
        }else{
            u32 mask=stripes[axis];
            for(int h=0;h<halves;h++){
                u32 a=A.p[h]&mask,b=A.m[h]&mask;
                u32 c=(A.p[h]>>s)&mask,d=(A.m[h]>>s)&mask;
                u32 u,v,w,z;
                pair(a,b,c,d,&u,&v,&w,&z);
                u32 joint=undo?((u|v)&(w|z)):((a|b)&(c|d));
                both|=h?(joint<<s):joint;
                A.p[h]=u|(w<<s);A.m[h]=v|(z<<s);
            }
        }
        inc+=pop(both)<<(lg-axis-(first && !axis));
    }
    A.base=undo?(A.base-inc)>>lg:(A.base<<lg)+inc;
}
static ROUTINE void restore(int lg,int rounds){
    for(int r=rounds-1;r>=0;r--) advance(lg,r==0,1);
}
INLINE void start(int n,int rounds,int lg){
    load(n);
    for(int r=0;r<rounds-1;r++) advance(lg,r==0,0);
}

// Evaluate the last pass in eight-site groups. A four-bit entry is
// 3*(minimum/2) + trit. In full mode retain every final trit and sum.
INLINE u64 end_pass(int n,int full,int fixed){
    u32 rows[8];
    const byte *p=(const byte *)A.p,*m=(const byte *)A.m;
    int groups=n/8;
    for(int j=0;j<groups;j++) rows[j]=all8[3280+weighted[p[j]]-weighted[m[j]]];
    unsigned best=65535,sum=0;
    u64 pos=0,neg=0;
    for(int low=0;low<8;low++){
        unsigned key=0,add=0;
        if(fixed){
            #pragma GCC unroll 8
            for(int j=groups-1;j>=0;j--){
                unsigned v=(rows[j]>>(4*low))&15;
                key=3*key+v%3;add+=v/3;
            }
        }else{
            for(int j=groups-1;j>=0;j--){
                unsigned v=(rows[j]>>(4*low))&15;
                key=3*key+v%3;add+=v/3;
            }
        }
        if(full){
            unsigned row=groups==4?all4[key]:all8[key];
            for(int j=0;j<groups;j++,row>>=4){
                unsigned v=row&15,t=v%3,k=8*j+low;
                unsigned cost=2*(add+v/3);
                sum+=cost;
                pos|=(u64)(t==2)<<k;neg|=(u64)(t==0)<<k;
                best=min2(best,256*cost+2*k+(t==2));
            }
        }else{
            unsigned win=groups==4?top4[key]:top8[key];
            best=min2(best,512*(add+(win>>4))+((win&14)<<3)+2*low+(win&1));
        }
    }
    u64 result=(A.base<<8)+best;
    if(full){
        A.p[0]=pos;A.p[1]=pos>>32;A.m[0]=neg;A.m[1]=neg>>32;
        A.base=(A.base<<(n==32?5:6))+sum;
    }
    return result;
}
static ROUTINE u64 project(int n){return end_pass(n,0,0);}
static ROUTINE u64 whole(int n){return end_pass(n,1,0);}
static ROUTINE u64 fixed_end(int n){return n==32?end_pass(32,0,1):end_pass(64,0,1);}
static ROUTINE void direct(int n,int rounds,int lg){
    start(n,rounds,lg);answer=project(n);
}
static ROUTINE void fixed_direct(int n,int rounds,int lg){
    start(n,rounds,lg);answer=fixed_end(n);
}
static ROUTINE void field(int n,int rounds,int lg){
    start(n,rounds,lg);answer=whole(n);
}
static ROUTINE void roundtrip(int n,int rounds,int lg){
    start(n,rounds,lg);
    u64 result=whole(n);
    restore(lg,rounds);
    answer=result;
}
// Passive control only. No projected value enters any phase update.
static ROUTINE u64 first_read(int n){
    const byte *x=(const byte *)A.p;
    unsigned best=65535;
    for(int i=0;i<8;i++){
        unsigned key=0,add=0;
        for(int j=n/8-1;j>=0;j--){
            byte v=initial[8*x[j]+i];
            key=3*key+(v&3);add+=v>>2;
        }
        byte u=n==32?top4[key]:top8[key];
        best=min2(best,256*(add+2*(u>>4))+((u&14)<<3)+2*i+(u&1));
    }
    return best;
}
static ROUTINE void passive(int n,int rounds,int lg){
    load(n);
    volatile u64 observed=0;
    for(int r=0;r<rounds-1;r++){
        observed=r?project(n):first_read(n);
        advance(lg,r==0,0);
    }
    (void)observed;
    answer=project(n);
}
// Explicit pair baseline. The input offset shared by all outcomes
// is held separately so the local costs fit in two bytes per site.
typedef word scratch_word __attribute__((may_alias));
#define X ((scratch_word *)(kernel_stack+64))
INLINE word cap(word x){
    unsigned a=x&255,b=x>>8;
    return min2(a,b+2)|(min2(b,a+2)<<8);
}
static ROUTINE void explicit_pairs(int n,int rounds,int lg){
    const byte *x=(const byte *)src;
    for(int i=0;i<n;i++) X[i]=((x[i/8]>>(i%8))&1)?1:256;
    u64 prior=0;
    for(int r=0;r<rounds;r++){
        for(int s=1;s<n;s*=2) for(int i=0;i<n;i+=2*s) for(int j=i;j<i+s;j++){
            word a=X[j],b=X[j+s],f=(b>>8)|(b<<8);
            X[j]=cap(a+b);X[j+s]=cap(a+f);
        }
        if(r+1<rounds){
            unsigned total=0;
            for(int i=0;i<n;i++){
                unsigned base=min2(X[i]&255,X[i]>>8);
                total+=base;X[i]-=257*base;
            }
            prior=(prior<<lg)+total;
        }
    }
    unsigned best=65535;
    for(int i=0;i<n;i++){
        unsigned a=X[i]&255,b=X[i]>>8;
        best=min2(best,256*min2(a,b)+2*i+(b<a));
    }
    answer=(prior<<8)+best;
}
static const Method arms[NA]={explicit_pairs,direct,fixed_direct,passive,field,roundtrip};
static ROUTINE u64 execute(int arm,int n,int rounds,int lg){
    u64 begin=ticks();
    for(int i=64;i<288;i++) kernel_stack[i]=0;
    invoke(arms[arm],n,rounds,lg);
    return ticks()-begin;
}

// Harness only. For each hypothesis evaluate an independent aligned
// binary tree on the uncompressed 64-bit costs of the preceding stage.
static u64 prior[128],nextcost[128],left[64],right[64];
static State truth;
static ROUTINE void reference(int n){
    truth=(State){{0,0},{0,0},0};
    for(int k=0;k<n;k++){
        for(int j=0;j<n;j++){
            int ix=2*j+__builtin_parity(k&j);
            left[j]=prior[ix];right[j]=prior[ix^1];
        }
        for(int len=n;len>1;len/=2) for(int i=0;i<len/2;i++){
            u64 a=left[2*i]+left[2*i+1],b=right[2*i]+right[2*i+1];
            left[i]=a>b+2?b+2:a;
            right[i]=b>a+2?a+2:b;
        }
        u64 a=left[0],b=right[0];
        nextcost[2*k]=a;nextcost[2*k+1]=b;
        truth.base+=a<b?a:b;
        if(a>b) truth.p[k/32]|=1u<<(k%32);
        if(a<b) truth.m[k/32]|=1u<<(k%32);
    }
    for(int j=0;j<2*n;j++) prior[j]=nextcost[j];
}
static u64 select_best(int n,int neg){
    u64 best=~0ull;
    for(int i=0;i<2*n;i++){
        u64 a=(prior[i^neg]<<8)|i;
        if(a<best) best=a;
    }
    return best;
}
static ROUTINE void fixture(int n,int f){
    src[0]=src[1]=0;
    if(!f){
        src[0]=random32();
        if(n==64) src[1]=random32();
    }else{
        int tag=random32()%(2*n);
        u32 flipped[2]={0,0};
        for(int j=0;j<n;j++)
            src[j/32]|=(u32)(__builtin_parity(j&(tag/2))^(tag&1))<<(j%32);
        for(int i=0;i<n/8;){
            int j=random32()%n;
            u32 mask=1u<<(j%32);
            if(flipped[j/32]&mask) continue;
            flipped[j/32]|=mask;
            src[j/32]^=mask;
            i++;
        }
    }
    for(int j=0;j<n;j++){
        int b=(src[j/32]>>(j%32))&1;
        prior[2*j]=b;prior[2*j+1]=1-b;
    }
}
static ROUTINE u32 check(u64 want,u32 lo,u32 hi,int job,int ctrl){
    u32 bad=answer!=want;
    bad+=src[0]!=lo || src[1]!=hi;
    for(int i=0;i<1024;i++) bad+=tape[i]!=(guard(i)^job^(ctrl?~0u:0u));
    for(int i=0;i<64;i++)
        bad+=kernel_stack[i]!=(byte)(SEED+i) || kernel_stack[i+288]!=(byte)(SEED+i);
    return bad;
}
static ROUTINE u32 inspect(int arm,int n,int neg){
    if(arm==FIELD){
        u32 bad=A.base!=truth.base;
        for(int j=0;j<2;j++){
            bad+=A.p[j]!=(neg?truth.m[j]:truth.p[j]);
            bad+=A.m[j]!=(neg?truth.p[j]:truth.m[j]);
        }
        return bad;
    }
    if(arm==RETURN) return A.base || A.p[0]!=src[0] || A.p[1]!=src[1] ||
        A.m[0]!=~src[0] || A.m[1]!=(n==64?~src[1]:0);
    return 0;
}
static void wide(u64 v){number(v>>32);number(v);}
static u32 fold(u32 h,u64 x){return (((h^(u32)x)*16777619u)^(u32)(x>>32))*16777619u;}
void guest(void){
    out(0x3fb,3);put('O');put('K');put(10);
    for(int i=0;i<64;i++) kernel_stack[i]=kernel_stack[i+288]=(byte)(SEED+i);
    for(int n=32;n<=64;n*=2) for(int rounds=2;rounds<=8;rounds*=4) for(int f=0;f<2;f++){
        int lg=n==32?5:6;
        state=SEED+109*n+877*f+3911*rounds;
        u64 elapsed[NA]={0},audit[NA]={0},extra[NA]={0};
        u32 h=2166136261u,bad=0,noise=0,changed=0,msgchanged=0;
        for(int job=0;job<JOBS;job++){
            fixture(n,f);
            u32 lo=src[0],hi=src[1];
            State cut;
            u64 want=0;
            load(n);
            for(int r=0;r<rounds;r++){
                reference(n);
                want=select_best(n,0);
                bad+=(r?project(n):first_read(n))!=want;
                advance(lg,r==0,0);
                bad+=inspect(FIELD,n,0);
                if(!r){
                    cut=A;
                    int k=(byte)want/2;
                    for(int j=0;j<2;j++){
                        u32 mask=j==k/32?1u<<(k%32):0;
                        cut.p[j]&=mask;cut.m[j]&=mask;
                    }
                }
            }
            u64 inv=select_best(n,1);
            A=cut;
            for(int r=1;r<rounds-1;r++) advance(lg,0,0);
            u64 erased=project(n);
            changed+=erased!=want;msgchanged+=(byte)erased!=(byte)want;
            h=fold(fold(fold(h,lo|((u64)hi<<32)),want),erased);
            for(int c=0;c<2;c++){
                int ctrl=c^((job+SEED)&1);
                u32 x=ctrl?~lo:lo,y=ctrl && n==64?~hi:hi;
                src[0]=x;src[1]=y;
                for(int i=0;i<1024;i++) tape[i]=guard(i)^job^(ctrl?~0u:0u);
                for(int k=0;k<NA;k++){
                    int a=(k*((SEED%2)?1:NA-1)+job+SEED+c)%NA;
                    answer=~0ull;
                    u64 task=execute(a,n,rounds,lg);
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
        number(n);number(rounds);number(f);number(JOBS);
        for(int a=0;a<NA;a++){wide(elapsed[a]);wide(audit[a]);wide(extra[a]);}
        number(h);number(bad);number(noise);number(changed);number(msgchanged);put(10);
        if(bad || noise) out(0xf4,2);
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
