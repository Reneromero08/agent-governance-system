/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B equal.py --verify
*/
#include "serial.h"
typedef unsigned short bin;
typedef signed char step;
enum {M=512, T=16*M, PANELS=8, NR=2};
// Method indices are zero based.
enum {DIRECT=0, CENTRAL, TAGGED, PACKED, RELATIVE, INTERVAL, NA};
static bin source[2*M], original[2*M], dst[T+1],truth[T+1];
static step moves[T],backup[T];
static const u32 rates[NR]={0,4096};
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
typedef void (*Method)(Port*,int,int);
extern void invoke(Method,Port*,int,int);
_Static_assert(sizeof(Port)<=112,"port budget");
byte kernel_stack[64+224+64] __attribute__((aligned(16)));
static struct {byte low[32]; union {bin words[M/2];byte raw[M];} a; byte high[32];} mem;
static struct {byte low[32];union {Port q;byte raw[112];} a;byte high[32];} link;
#define table mem.a.words
#define buf mem.a.raw
static ROUTINE void rolling(Port *q,int m,int bytes){
    (void)bytes;
    int p=0,s=initial(q,m);
    dst[0]=s;
    for(int j=0;j<16*m;j++){
        int d=moves[j];
        s+=change(q,m,p,d);
        p=(p+d)&(2*m-1);
        dst[j+1]=s;
    }
}
static ROUTINE void central(Port *q,int m,int bytes){
    int k=bytes/2,r=k/2,p=0,s=0;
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
// First-half values are overwritten by exact signed changes on first use.
static ROUTINE void tagged(Port *q,int m,int bytes){
    int k=bytes/2,r=k/2,p=0,s=0;
    for(int i=0;i<m;i++){
        int v=get(q,i);
        if(((i+r)&(m-1))<k) table[i&(k-1)]=v;
        s+=v;
    }
    dst[0]=s;
    for(int j=0;j<16*m;j++){
        int d=moves[j],e=(p-(d<0))&(2*m-1),i=e&(m-1);
        if(((i+r)&(m-1))<k){
            int slot=i&(k-1),v=table[slot];
            if(v<4096){
                v=8192+get(q,m+i)-v;
                table[slot]=v;
            }
            s+=d*(e<m?1:-1)*(v-8192);
        }else s+=change(q,m,p,d);
        p=(p+d)&(2*m-1);
        dst[j+1]=s;
    }
}
INLINE void putfield(int i,int small,int value){
    if(!small) buf[i]=value;
    else{
        int shift=(i&1)*4;
        buf[i/2]=(buf[i/2]&~(15<<shift))|(value<<shift);
    }
}
static ROUTINE void packed(Port *q,int m,int bytes){
    int small=bytes<m,empty=small?15:255,bias=empty/2;
    int lo=0,hi=0,p=0,s=0;
    for(int i=0;i<m;i++){
        int v=get(q,i);
        putfield(i,small,v<empty?v:empty);
        s+=v;
    }
    dst[0]=s;
    for(int j=0;j<16*m;j++){
        int d=moves[j],next=p+d,e=(p-(d<0))&(2*m-1),i=e&(m-1);
        int v=small?(buf[i/2]>>((i&1)*4))&15:buf[i];
        // Until all m residues have been crossed, the seen edges are [lo,hi).
        int fresh=hi-lo<m && (next<lo || next>hi);
        int diff;
        if(fresh){
            if(next<lo) lo=next; else hi=next;
            int left=v==empty?get(q,i):v;
            diff=get(q,m+i)-left;
            putfield(i,small,(unsigned)(diff+bias)<(unsigned)empty?diff+bias:empty);
        }else if(v==empty){
            int left=get(q,i);
            diff=get(q,m+i)-left;
        }else diff=v-bias;
        s+=d*(e<m?1:-1)*diff;
        p=next;
        dst[j+1]=s;
    }
}
INLINE void moving(Port *q,int m,int bytes,int relative){
    int k=relative?bytes:bytes/2,p=0,lo=0,hi=0,s=initial(q,m),base=s;
    dst[0]=s;
    if(relative) buf[0]=127; else table[0]=s;
    for(int j=0;j<16*m;j++){
        int d=moves[j],next=p+d,slot=next&(k-1);
        if(next>=lo && next<=hi && (!relative || buf[slot]!=255))
            s=relative?base+buf[slot]-127:table[slot];
        else{
            if(next<lo){
                lo=next;
                if(hi-lo>=k) hi--;
            }else if(next>hi){
                hi=next;
                if(hi-lo>=k) lo++;
            }
            s+=change(q,m,p,d);
            if(relative) buf[slot]=(unsigned)(s-base+127)<255u?s-base+127:255;
            else table[slot]=s;
        }
        p=next;
        dst[j+1]=s;
    }
}
static ROUTINE void relative(Port *q,int m,int b){moving(q,m,b,1);}
static ROUTINE void interval(Port *q,int m,int b){moving(q,m,b,0);}
static const Method run[NA]={rolling,central,tagged,packed,relative,interval};
static int guards(int b,int init){
    int bad=0;
    for(int i=0;i<32;i++){
        byte v=(byte)(SEED+i);
        if(init) mem.low[i]=mem.high[i]=link.low[i]=link.high[i]=v;
        bad+=mem.low[i]!=v || mem.high[i]!=v || link.low[i]!=v || link.high[i]!=v;
    }
    for(int i=0;i<64;i++){
        byte v=(byte)(SEED-i);
        if(init) kernel_stack[i]=kernel_stack[288+i]=v;
        bad+=kernel_stack[i]!=v || kernel_stack[288+i]!=v;
    }
    for(int i=b;i<M;i++){
        byte v=(byte)(SEED+i*3);
        if(init) buf[i]=v;
        bad+=buf[i]!=v;
    }
    return bad;
}
static ROUTINE u64 execute(int a,int m,int bytes,int line,int rate){
    u64 start=ticks();
    for(int i=0;i<bytes;i++) buf[i]=0;
    for(int i=64;i<288;i++) kernel_stack[i]=0;
    for(int i=0;i<112;i++) link.a.raw[i]=0;
    Port *q=&link.a.q;
    q->line=line;
    q->period=16*rate;
    q->tag[0]=q->tag[1]=-1;
    q->last=start;
    invoke(run[a],q,m,bytes);
    return ticks()-start;
}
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
    for(int m=16;m<=64;m*=2) for(int x=0;x<2*m;x++)
    for(int bytes=m/2;bytes<=m;bytes*=2) for(int sign=-1;sign<=1;sign+=2) for(int line=0;line<2;line++){
        for(int i=0;i<2*m;i++) source[i]=i==x?4*m:0;
        for(int j=0;j<16*m;j++) moves[j]=j<7*m?sign:-sign;
        for(int a=0;a<NA;a++){
            guards(bytes,1);
            execute(a,m,bytes,line,0);
            errors+=guards(bytes,0);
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
    for(int m=128;m<=M;m*=4) for(int bytes=m/2;bytes<=m;bytes*=2) for(int sweep=0;sweep<2;sweep++){
        Record rec[2][NR][NA]={0};
        u32 errors=0,noise=0,altered=0,violations=0,hash=2166136261u;
        state=SEED+17*m+31*sweep;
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
                    guards(bytes,1);
                    u64 elapsed=execute(a,m,bytes,line,rates[ri]);
                    altered+=guards(bytes,0);
                    Port q=link.a.q;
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
            number(m);number(bytes);number(sweep);number(line);number(rates[ri]);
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
