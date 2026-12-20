/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bandwidth.py --verify
*/
#include "serial.h"
typedef unsigned short bin;
typedef signed char step;
enum {M=512, T=16*M, PANELS=8, NR=4};
// Method indices are zero based.
enum {DIRECT=0, PREPARED, STREAM, CENTRAL, DEMAND, INTERVAL, NA};
static bin source[2*M], original[2*M], table[2*M], first[M], dst[T+1],truth[T+1];
static step moves[T],backup[T];
static const u32 rates[NR]={0,256,1024,4096};
typedef struct {u64 last,wait; u32 period,reads,grants; int line,recent,tag[2]; bin data[2][16];} Port;
typedef struct {u64 elapsed,wait; u32 reads,grants;} Record;
#define ROUTINE __attribute__((noinline,noclone))
#define INLINE static inline __attribute__((always_inline))
static ROUTINE void renew(Port *q){
    u64 goal=q->last+q->period;
    u64 begin=ticks(),now=begin;
    if(begin<goal){
        do {now=ticks();} while(now<goal);
        q->wait+=now-begin;
    }
    q->last=now;
}
static ROUTINE int get(Port *q,int i){
    const volatile bin *input=source;
    int count=q->reads++;
    if(!q->line){
        if((count&15)==0){
            if(q->period) renew(q);
            q->grants++;
        }
        return input[i];
    }
    int base=i&~15,slot=q->recent;
    if(q->tag[slot]!=base){
        slot^=1;
        if(q->tag[slot]!=base){
            if(q->period) renew(q);
            q->grants++;
            for(int j=0;j<16;j++) q->data[slot][j]=input[base+j];
            q->tag[slot]=base;
        }
        q->recent=slot;
    }
    return q->data[slot][i&15];
}
INLINE int initial(Port *q,int m){
    int s=0;
    for(int i=0;i<m;i++) s+=get(q,i);
    return s;
}
INLINE int change(Port *q,int m,int p,int d){
    int e=(p-(d<0))&(2*m-1);
    int out=get(q,e);
    int in=get(q,e^m);
    return d*(in-out);
}
static ROUTINE void rolling(Port *q,int m){
    int p=0,s=initial(q,m);
    dst[0]=s;
    for(int j=0;j<16*m;j++){
        int d=moves[j];
        s+=change(q,m,p,d);
        p=(p+d)&(2*m-1);
        dst[j+1]=s;
    }
}
INLINE void full(Port *q,int m,int bulk){
    int p=0,s=0;
    for(int i=0;i<m;i++){
        int v=get(q,i);
        if(bulk) table[i]=v;
        s+=v;
    }
    dst[0]=s;
    for(int i=0;i<m;i++){
        int next=0;
        if(i+1<m){
            int v=bulk?table[i]:get(q,i);
            next=s+get(q,i+m)-v;
        }
        table[i]=s;
        table[i+m]=4*m-s;
        s=next;
    }
    for(int j=0;j<16*m;j++){
        p=(p+moves[j])&(2*m-1);
        dst[j+1]=table[p];
    }
}
static ROUTINE void prepared(Port *q,int m){full(q,m,0);}
static ROUTINE void stream(Port *q,int m){full(q,m,1);}
static ROUTINE void central(Port *q,int m){
    int k=m/2,r=k/2,p=0,s=0;
    for(int i=0;i<m;i++){
        int v=get(q,i);
        if(i<r-1) table[i+1]=v;
        if(i>=m-r) table[i-m+k]=v;
        s+=v;
    }
    dst[0]=table[0]=s;
    for(int i=1;i<r;i++) table[i]=table[i-1]+get(q,m+i-1)-table[i];
    int back=s;
    for(int i=1;i<=r;i++){
        back+=get(q,2*m-i)-table[k-i];
        table[k-i]=back;
    }
    for(int j=0;j<16*m;j++){
        int d=moves[j],n=(p+d)&(2*m-1);
        if(((n+r)&(2*m-1))<k) s=table[n&(k-1)];
        else s+=change(q,m,p,d);
        p=n;
        dst[j+1]=s;
    }
}
static ROUTINE void lazy(Port *q,int m){
    int p=0,s=0;
    for(int i=0;i<m;i++){
        first[i]=get(q,i);
        s+=first[i];
        table[i]=table[i+m]=65535;
    }
    dst[0]=table[0]=s;
    table[m]=4*m-s;
    for(int j=0;j<16*m;j++){
        int d=moves[j],n=(p+d)&(2*m-1);
        if(table[n]==65535){
            int e=(p-(d<0))&(2*m-1),i=e&(m-1);
            s+=d*(e<m?1:-1)*(get(q,m+i)-first[i]);
            table[n]=s;
            table[n^m]=4*m-s;
        }else s=table[n];
        p=n;
        dst[j+1]=s;
    }
}
static ROUTINE void interval(Port *q,int m){
    int k=m/2,p=0,lo=0,hi=0,s=initial(q,m);
    dst[0]=table[0]=s;
    for(int j=0;j<16*m;j++){
        int d=moves[j],next=p+d,slot=next&(k-1);
        if(next>=lo && next<=hi) s=table[slot];
        else{
            if(next<lo){
                lo=next;
                if(hi-lo>=k) hi--;
            }else{
                hi=next;
                if(hi-lo>=k) lo++;
            }
            s+=change(q,m,p,d);
            table[slot]=s;
        }
        p=next;
        dst[j+1]=s;
    }
}
static void (*const run[NA])(Port*,int)={rolling,prepared,stream,central,lazy,interval};
static void setup(int m,int sweep,int b){
    for(int i=0;i<2*m;i++) original[i]=0;
    for(int i=0;i<4*m;i++){
        int x=random32()%(2*m);
        if((b&1) && i<m){original[x]++;original[x^m]++;}
        else if(!(b&1) || i>=2*m) original[x]++;
    }
    for(int j=0;j<16*m;j++)
        backup[j]=moves[j]=sweep?(((b/2)&1)?-1:1):((random32()&1)?1:-1);
    static int sums[3*M+1];
    for(int i=0;i<3*m;i++) sums[i+1]=sums[i]+original[i%(2*m)];
    int p=0;
    for(int j=0;j<=16*m;j++){
        truth[j]=sums[p+m]-sums[p];
        if(j<16*m) p=(p+2*m+moves[j])%(2*m);
    }
}
static void wide(u64 v){number(v>>32);number(v);}
static int preflight(void){
    int errors=0;
    for(int m=16;m<=32;m*=2) for(int x=0;x<2*m;x++)
    for(int sign=-1;sign<=1;sign+=2) for(int line=0;line<2;line++){
        for(int i=0;i<2*m;i++) source[i]=i==x?4*m:0;
        for(int j=0;j<16*m;j++) moves[j]=j<7*m?sign:-sign;
        for(int a=0;a<NA;a++){
            Port q={.line=line,.tag={-1,-1}};
            run[a](&q,m);
            int p=0;
            for(int j=0;j<=16*m;j++){
                errors+=dst[j]!=(4*m*(((x-p)&(2*m-1))<m));
                if(j<16*m) p+=moves[j];
            }
        }
    }
    return errors;
}
void guest(void){
    out(0x3fb,3);
    int failures=preflight();
    if(failures){number(failures);put(10);out(0xf4,1);}
    put('O');put('K');put(10);
    for(int m=128;m<=M;m*=4) for(int sweep=0;sweep<2;sweep++){
        Record rec[2][NR][NA]={0};
        u32 errors=0,noise=0,altered=0,violations=0,hash=2166136261u;
        for(int b=0;b<PANELS;b++){
            setup(m,sweep,b);
            for(int i=0;i<=16*m;i++) hash=(hash^truth[i])*16777619u;
            for(int l=0;l<2;l++) for(int z=0;z<=NR;z++){
                int line=l^((SEED+b)&1);
                int ctrl=z==NR,ri=ctrl?0:(z+b+SEED)%NR;
                int flip=ctrl?m:0;
                for(int i=0;i<2*m;i++) source[i]=original[i^flip];
                for(int i=0;i<1024;i++) tape[i]=guard(i)^b^(ctrl?~0u:0u);
                for(int k=0;k<NA;k++){
                    int a=(k*(SEED%2?1:NA-1)+b+z+SEED)%NA;
                    for(int j=0;j<=16*m;j++) dst[j]=65535;
                    u64 start=ticks();
                    Port q={.last=start,.period=16*rates[ri],.line=line,.tag={-1,-1}};
                    run[a](&q,m);
                    u64 elapsed=ticks()-start;
                    u32 grants=q.grants;
                    violations+=elapsed<(u64)q.period*grants || q.wait>elapsed;
                    if(!ctrl){
                        Record *r=&rec[line][ri][a];
                        r->elapsed+=elapsed;
                        r->wait+=q.wait;
                        r->reads+=q.reads;
                        r->grants+=grants;
                    }
                    for(int i=0;i<=16*m;i++){
                        if(ctrl) noise+=dst[i]!=4*m-truth[i];
                        else errors+=dst[i]!=truth[i];
                    }
                    for(int i=0;i<2*m;i++) altered+=source[i]!=original[i^flip];
                    for(int i=0;i<16*m;i++) altered+=moves[i]!=backup[i];
                    for(int i=0;i<1024;i++) altered+=tape[i]!=(guard(i)^b^(ctrl?~0u:0u));
                }
            }
        }
        for(int line=0;line<2;line++) for(int ri=0;ri<NR;ri++){
            number(m);number(sweep);number(line);number(rates[ri]);
            for(int a=0;a<NA;a++){
                Record *r=&rec[line][ri][a];
                wide(r->elapsed);wide(r->wait);number(r->reads);number(r->grants);
            }
            number(hash);number(errors);number(noise);number(altered);number(violations);put(10);
        }
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
