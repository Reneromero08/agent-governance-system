/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B run.py --verify
*/
#include "serial.h"
typedef unsigned short count;
static count hands[2048], hist[1024], result[4][8193];
static short diff[512];
static signed char steps[8192];
#define ROUTINE __attribute__((noinline,noclone))
static ROUTINE void scan(int m,int t,count *out){
    int p=0, mask=2*m-1;
    for(int j=0;j<=t;j++){
        if(j) p=(p+steps[j-1])&mask;
        int s=0;
        for(int i=0;i<4*m;i++) s+=((hands[i]-p)&mask)<m;
        out[j]=s;
    }
}
static ROUTINE void folded(int m,int t,count *out){
    int p=0, s=0;
    for(int i=0;i<m;i++) diff[i]=0;
    for(int i=0;i<4*m;i++){
        int x=hands[i], first=x<m;
        diff[x&(m-1)]+=2*first-1;
        s+=first;
    }
    out[0]=s;
    for(int j=0;j<t;j++){
        int dir=steps[j], edge=(p-(dir<0))&(2*m-1);
        s-=dir*(1-2*(edge>=m))*diff[edge&(m-1)];
        p=(p+dir)&(2*m-1);
        out[j+1]=s;
    }
}
static inline int build(int m){
    int s=0;
    for(int i=0;i<2*m;i++) hist[i]=0;
    for(int i=0;i<4*m;i++){
        int x=hands[i];
        hist[x]++;
        s+=x<m;
    }
    return s;
}
static ROUTINE void rolling(int m,int t,count *out){
    int p=0,s=build(m);
    out[0]=s;
    for(int j=0;j<t;j++){
        int dir=steps[j], edge=(p-(dir<0))&(2*m-1);
        s+=dir*(hist[edge^m]-hist[edge]);
        p=(p+dir)&(2*m-1);
        out[j+1]=s;
    }
}
static ROUTINE void prepared(int m,int t,count *out){
    int p=0,s=build(m);
    for(int i=0;i<m;i++){
        int next=s+hist[i+m]-hist[i];
        hist[i]=s;
        hist[i+m]=4*m-s;
        s=next;
    }
    out[0]=hist[0];
    for(int j=0;j<t;j++){
        p=(p+steps[j])&(2*m-1);
        out[j+1]=hist[p];
    }
}
static void (*const run[])(int,int,count*)={scan,rolling,prepared,folded};
void guest(void){
    out(0x3fb,3);
    for(int m=32;m<=512;m*=16) for(int t=m/2;t<=16*m;t*=32){
        u64 total[4]={0};
        u32 bad=0,signal=0,noise=0,changed=0;
        for(int b=0;b<48;b++){
            for(int i=0;i<4*m;i++) hands[i]=random32()&(2*m-1);
            if(b&1) for(int i=0;i<m;i++) hands[m+i]=hands[i]^m;
            for(int j=0;j<t;j++) steps[j]=2*(int)(random32()&1)-1;
            for(int i=0;i<1024;i++) tape[i]=guard(i)^b;
            for(int k=0;k<4;k++){
                int arm=((b/2)+((SEED&1)?k:3-k))&3;
                u64 start=ticks();
                run[arm](m,t,result[arm]);
                total[arm]+=ticks()-start;
                for(int i=0;i<1024;i++) changed+=tape[i]!=(guard(i)^b);
            }
            for(int j=0;j<=t;j++){
                for(int a=1;a<4;a++) bad+=result[a][j]!=result[0][j];
                signal+=result[0][0]!=result[0][j];
            }
            for(int i=0;i<2*m;i++){
                count x=hands[i]; hands[i]=hands[4*m-1-i]; hands[4*m-1-i]=x;
            }
            for(int i=0;i<1024;i++) tape[i]=~(guard(i)^b);
            folded(m,t,result[3]);
            for(int j=0;j<=t;j++) noise+=result[3][j]!=result[0][j];
            for(int i=0;i<1024;i++) changed+=tape[i]!=~(guard(i)^b);
        }
        number(m); number(t);
        for(int a=0;a<4;a++){number(total[a]>>32);number(total[a]);}
        number(bad);number(signal);number(noise);number(changed);put(10);
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
