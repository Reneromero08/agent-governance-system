/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B readonly.py --verify
*/
#include "serial.h"
typedef unsigned short bin;
typedef signed char step;
enum { MAXM=512, T=8192, ARMS=7, PANELS=12 };
static bin hands[4*MAXM], hist[2*MAXM], original[4*MAXM], original_h[2*MAXM];
static step moves[T], backup[T];
static bin table[2*MAXM], result[T+1], truth[T+1];
static short delta[MAXM];
#define INLINE static inline __attribute__((always_inline))
#define ARGS const bin *restrict src, const step *restrict move, bin *restrict dst, int m, int t
#define WRAP(name, expr) static __attribute__((noinline,noclone)) int name(ARGS){return expr;}
#define PASS src,move,dst,m,t

INLINE int count_at(const bin *src,int p,int m,int list){
    int s=0,mask=2*m-1;
    if(list){
        for(int i=0;i<4*m;i++) s+=((src[i]-p)&mask)<m;
    }else{
        for(int i=0;i<m;i++) s+=src[(p+i)&mask];
    }
    return s;
}
INLINE int scan(ARGS,int list){
    int p=0;
    dst[0]=count_at(src,0,m,list);
    for(int j=0;j<t;j++){
        p=(p+move[j])&(2*m-1);
        dst[j+1]=count_at(src,p,m,list);
    }
    return 0;
}
INLINE int indexed(ARGS,int list,int prepare){
    const bin *h=src;
    int s=0,p=0;
    if(list){
        for(int i=0;i<2*m;i++) table[i]=0;
        for(int i=0;i<4*m;i++){
            int x=src[i];
            table[x]++;
            s+=x<m;
        }
        h=table;
    }else s=count_at(src,0,m,0);
    dst[0]=s;
    if(prepare){
        for(int i=0;i<m;i++){
            int next=i+1<m ? s+h[i+m]-h[i] : 0;
            table[i]=s;
            table[i+m]=4*m-s;
            s=next;
        }
    }
    for(int j=0;j<t;j++){
        int d=move[j],e=(p-(d<0))&(2*m-1);
        p=(p+d)&(2*m-1);
        if(prepare) s=table[p];
        else s+=d*(h[e^m]-h[e]);
        dst[j+1]=s;
    }
    return 0;
}
INLINE int difference(ARGS,int list,int prepare){
    int p=0,s=0;
    if(list){
        for(int i=0;i<m;i++) delta[i]=0;
        for(int i=0;i<4*m;i++){
            int x=src[i],first=x<m;
            delta[x&(m-1)]+=1-2*first;
            s+=first;
        }
    }else s=count_at(src,0,m,0);
    dst[0]=s;
    if(prepare){
        for(int i=0;i<m;i++){
            int next=i+1<m ? s+(list ? delta[i] : src[i+m]-src[i]) : 0;
            delta[i]=s;
            s=next;
        }
    }
    for(int j=0;j<t;j++){
        int d=move[j],e=(p-(d<0))&(2*m-1);
        p=(p+d)&(2*m-1);
        if(prepare){
            int v=delta[p&(m-1)];
            s=p<m?v:4*m-v;
        }else s+=d*(1-2*(e>=m))*delta[e&(m-1)];
        dst[j+1]=s;
    }
    return 0;
}
static __attribute__((noinline,noclone)) int last_edge(ARGS){
    int p=0,s=count_at(src,0,m,0),last=-1,change=0,miss=0;
    dst[0]=s;
    for(int j=0;j<t;j++){
        int d=move[j],e=(p-(d<0))&(2*m-1);
        if(e!=last){
            change=src[e^m]-src[e];
            last=e;
            miss++;
        }
        s+=d*change;
        p=(p+d)&(2*m-1);
        dst[j+1]=s;
    }
    return miss;
}
INLINE int interval(ARGS,int list,int k){
    int p=0,lo=0,hi=0,miss=0;
    int s=count_at(src,0,m,list);
    dst[0]=table[0]=s;
    for(int j=0;j<t;j++){
        int d=move[j],next=p+d,slot=next&(k-1);
        if(next>=lo && next<=hi) s=table[slot];
        else{
            if(next<lo){
                lo=next;
                if(hi-lo>=k) hi--;
            }else{
                hi=next;
                if(hi-lo>=k) lo++;
            }
            if(list) s=count_at(src,next,m,1);
            else{
                int e=(p-(d<0))&(2*m-1);
                s+=d*(src[e^m]-src[e]);
            }
            table[slot]=s;
            miss++;
        }
        p=next;
        dst[j+1]=s;
    }
    return miss;
}
WRAP(hscan,scan(PASS,0))
WRAP(lscan,scan(PASS,1))
WRAP(hroll,indexed(PASS,0,0))
WRAP(lroll,indexed(PASS,1,0))
WRAP(hfull,indexed(PASS,0,1))
WRAP(lfull,indexed(PASS,1,1))
WRAP(hhalf,difference(PASS,0,1))
WRAP(lhalf,difference(PASS,1,1))
WRAP(ldiff,difference(PASS,1,0))
WRAP(h8,interval(PASS,0,8))
WRAP(l8,interval(PASS,1,8))
WRAP(hwide,interval(PASS,0,m/2))
WRAP(lwide,interval(PASS,1,m/2))
static int (*const run[2][ARMS])(ARGS)={
    {hscan,hroll,hfull,hhalf,last_edge,h8,hwide},
    {lscan,lroll,lfull,lhalf,ldiff,l8,lwide}
};

static void fixture(int m,int t,int sweep,int b){
    for(int i=0;i<4*m;i++) hands[i]=random32()&(2*m-1);
    if(b&1) for(int i=0;i<m;i++) hands[i+m]=hands[i]^m;
    for(int i=0;i<2*m;i++) hist[i]=0;
    for(int i=0;i<4*m;i++){
        original[i]=hands[i];
        hist[hands[i]]++;
    }
    for(int i=0;i<2*m;i++) original_h[i]=hist[i];
    for(int j=0;j<t;j++)
        backup[j]=moves[j]=sweep ? ((b&1)?-1:1) : ((random32()&1)?1:-1);
    // Independent prefix oracle, never passed to an arm.
    static int prefix[3*MAXM+1];
    for(int i=0;i<3*m;i++) prefix[i+1]=prefix[i]+hist[i%(2*m)];
    int p=0;
    for(int i=0;i<=t;i++){
        truth[i]=prefix[p+m]-prefix[p];
        if(i<t) p=(p+moves[i]+2*m)%(2*m);
    }
}
static int audit(int m,int t,int b,int complement){
    int bad=0;
    for(int i=0;i<4*m;i++) bad+=original[i]!=hands[i];
    for(int i=0;i<2*m;i++) bad+=original_h[i]!=hist[i];
    for(int i=0;i<t;i++) bad+=backup[i]!=moves[i];
    for(int i=0;i<1024;i++) bad+=tape[i]!=(guard(i)^b^(complement?~0u:0u));
    return bad;
}
void guest(void){
    out(0x3fb,3);
    for(int m=32;m<=MAXM;m*=16) for(int t=m/2;t<=16*m;t*=32)
    for(int sweep=0;sweep<=1;sweep++){
        u64 totals[2][ARMS]={{0}};
        u32 misses[2][ARMS]={{0}};
        u32 bad=0,altered=0,signal=0,noise=0,hash=2166136261u;
        for(int b=0;b<PANELS;b++){
            fixture(m,t,sweep,b);
            for(int i=0;i<=t;i++){
                signal+=truth[i]!=truth[0];
                hash=(hash^truth[i])*16777619u;
            }
            for(int control=0;control<2;control++){
                for(int i=0;i<1024;i++) tape[i]=guard(i)^b^(control?~0u:0u);
                for(int z=0;z<2;z++){
                    int list=z^((b+SEED)&1);
                    const bin *src=list?hands:hist;
                    for(int k=0;k<ARMS;k++){
                        int arm=(b+SEED+((SEED&1)?k:ARMS-1-k))%ARMS;
                        for(int i=0;i<=t;i++) result[i]=65535;
                        u64 start=ticks();
                        int faults=run[list][arm](src,moves,result,m,t);
                        u64 elapsed=ticks()-start;
                        if(!control){
                            totals[list][arm]+=elapsed;
                            misses[list][arm]+=faults;
                        }
                        for(int i=0;i<=t;i++){
                            if(control) noise+=result[i]!=truth[i];
                            else bad+=result[i]!=truth[i];
                        }
                        altered+=audit(m,t,b,control);
                    }
                }
            }
        }
        for(int list=0;list<2;list++){
            number(m);number(t);number(sweep);number(list);
            for(int k=0;k<ARMS;k++){
                number(totals[list][k]>>32);number(totals[list][k]);number(misses[list][k]);
            }
            number(hash);number(signal);number(noise);number(bad);number(altered);put(10);
        }
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
