/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B rank_guest.py --verify
*/
#include "serial.h"
typedef unsigned short bin;
typedef signed char step;
enum {M=512, H=220,K=440,T=16*H,PANELS=2, NR=2};
// Method indices are zero based.
enum {PACKED=0,MIXED,STREAM,WIDE_PACKED,FULL,RANK, NA};
static bin source[2*M], original[2*M], dst[T+16],truth[T+16];
static step moves[T],backup[T];
static const u32 rates[NR]={0,4096};
typedef struct {u64 last,wait; u32 period,reads,grants; int line,recent,tag[2]; bin data[2][16];u32 setup;} Port;
typedef struct {u64 elapsed,wait; u32 reads,grants;u64 setup;} Record;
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
    if(q->line<0) out(0xf4,2);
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
typedef void (*Method)(Port*,int,int);
extern void invoke(Method,Port*,int,int);
_Static_assert(sizeof(Port)<=112,"port budget");
byte kernel_stack[640] __attribute__((aligned(16)));
typedef struct {u32 w[65];} Big;
typedef union {
    struct {short d[K]; bin ids[K]; Big a,b,c,t,u;} x;
    bin direct[M];
    byte raw[3328];
} Scratch;
_Static_assert(sizeof(Scratch)==3328,"temporary workspace");
static struct {byte low[32];union {byte raw[256];u32 word[64];} a;byte high[32];} mem;
static struct {byte low[32];Scratch a;byte high[32];} tmp;
static struct {byte low[32];union {Port q;byte raw[112];} a;byte high[32];} link;
#define buf mem.a.raw
#define wk tmp.a.x
static void wipe(void){
    volatile byte *p=tmp.a.raw;
    for(int j=0;j<3328;j++) p[j]=0;
}
INLINE void mark(Port *p,int seal){
    p->setup=(u32)ticks()-p->setup;
    if(seal) p->line=-1;
}
INLINE int edge(int j){return j&1?M-1-j/2:j/2;}
INLINE int pos(int i){return i<M/2?2*i:2*(M-1-i)+1;}
// The central 72 edges can use one byte each. Remaining 368 use nibbles.
INLINE int slot(int i,int mode){return mode==MIXED?pos(i):i;}
INLINE int shift(int j,int mode){return mode==MIXED && j<72?0:4*(j&1);}
INLINE int top(int j,int mode){return mode==MIXED && j<72?255:15;}
INLINE int address(int j,int mode){return mode!=MIXED?j/2:(j<72?j:36+j/2);}
INLINE void save(int j,int mode,int v){
    if(mode==FULL) tmp.a.direct[j]=v;
    else{
        int a=address(j,mode),s=shift(j,mode);
        buf[a]=(buf[a]&~(top(j,mode)<<s))|(v<<s);
    }
}
INLINE int load(int j,int mode){
    if(mode==FULL) return tmp.a.direct[j];
    return (buf[address(j,mode)]>>shift(j,mode))&top(j,mode);
}
static ROUTINE void direct(Port *q,int count,int mode){
    int a=0,lo=0,hi=0;
    for(int i=0;i<M;i++){
        int x=get(q,i),j=slot(i,mode);
        a+=x;
        if(mode==MIXED && j>=K) continue;
        save(j,mode,mode!=FULL && x>=top(j,mode)?top(j,mode):x);
    }
    mark(q,0);
    for(int r=0;r<count;r++){
        int p=0,s=a;
        dst[r*(H+1)]=s;
        for(int t=0;t<H;t++){
            int d=moves[r*H+t],n=p+d,i=(p-(d<0))&(M-1),j=slot(i,mode);
            int stop=mode==FULL?65535:top(j,mode),v=load(j,mode),diff;
            if(n<lo || n>hi){
                if(n<lo) lo=n; else hi=n;
                int left=v==stop?get(q,i):v;
                diff=get(q,M+i)-left;
                int code=diff+stop/2;
                save(j,mode,(unsigned)code<(unsigned)stop?code:stop);
            }else if(v==stop){
                int left=get(q,i);
                diff=get(q,M+i)-left;
            }else diff=v-stop/2;
            s+=d*(p-(d<0)<0?-diff:diff);
            p=n;
            dst[r*(H+1)+t+1]=s;
        }
    }
}
INLINE u32 divide(u64 n,u32 d,u32 *rem){
    u32 hi=n>>32,lo=n;
    __asm__("divl %4":"=a"(lo),"=d"(hi):"0"(lo),"1"(hi),"rm"(d):"cc");
    *rem=hi;
    return lo;
}
#include "rank_stream.h"
#include "rank_exact.h"
static const Method arms[NA]={direct,direct,stream,direct,direct,rank_exact};
static int guards(int wide,int init){
    int bad=0;
    for(int i=0;i<32;i++){
        byte v=(byte)(SEED+i);
        if(init) mem.low[i]=mem.high[i]=link.low[i]=link.high[i]=tmp.low[i]=tmp.high[i]=v;
        bad+=mem.low[i]!=v || mem.high[i]!=v || link.low[i]!=v || link.high[i]!=v ||
             tmp.low[i]!=v || tmp.high[i]!=v;
    }
    for(int i=0;i<640;i++) if(i<(wide?64:352)||i>=576){
        byte v=(byte)(SEED-i);
        if(init) kernel_stack[i]=v;
        bad+=kernel_stack[i]!=v;
    }
    if(!wide) for(int i=0;i<3328;i++){
        byte v=(byte)(SEED+3*i);
        if(init) tmp.a.raw[i]=v;
        bad+=tmp.a.raw[i]!=v;
    }
    return bad;
}
static ROUTINE u64 execute(int arm,int count,int line,int rate){
    u64 start=ticks();
    for(int i=0;i<256;i++) buf[i]=0;
    if(arm>=WIDE_PACKED) wipe();
    for(int i=arm>=WIDE_PACKED?64:352;i<576;i++) kernel_stack[i]=0;
    for(int i=0;i<112;i++) link.a.raw[i]=0;
    Port *q=&link.a.q;
    q->line=line;q->period=16*rate;q->tag[0]=q->tag[1]=-1;
    q->last=start;q->setup=(u32)start;
    invoke(arms[arm],q,count,arm);
    return ticks()-start;
}
static void setup(int kind,int b,int count){
    for(int i=0;i<2*M;i++) original[i]=0;
    for(int i=0;i<4*M;i++){
        int x=random32()%(2*M);
        if(kind==3 && i<1024){
            int j=i%16;
            original[edge(j)+M*((j+b)&1)]++;
        }else if(kind!=3 && b && i<M){original[x]++;original[x^M]++;}
        else if(kind==3 || !b || i>=2*M) original[x]++;
    }
    for(int i=0;i<H*count;i++){
        int d=kind==1?(b?-1:1):((random32()&1)?1:-1);
        int p=i%H;
        if(kind==3 && (p%16==0)) d=(i/H+b)%2?1:-1;
        backup[i]=moves[i]=d;
    }
    static int sums[3*M+1];
    for(int i=0;i<3*M;i++) sums[i+1]=sums[i]+original[i%(2*M)];
    for(int r=0;r<count;r++){
        int p=0;
        for(int t=0;t<=H;t++){
            truth[r*(H+1)+t]=sums[p+M]-sums[p];
            if(t<H) p=(p+moves[r*H+t])&(2*M-1);
        }
    }
}
static void wide(u64 v){number(v>>32);number(v);}
static u32 codehash(void){
    u32 h=2166136261u;
    for(int i=0;i<256;i++) h=(h^buf[i])*16777619u;
    return h;
}
static void preflight(void){
    for(int c=0;c<6;c++){
        for(int i=0;i<1024;i++) source[i]=0;
        if(c<4) source[(int[]){0,1023,219,804}[c]]=2048;
        else{
            int a=c==4?1026:1500,neg=c==4?197:440;
            for(int j=0;j<K;j++){
                int v=j<neg?(c==4?5:3):4;
                source[edge(j)+(j<neg?0:M)]=v;
            }
            source[250]=a-neg*(c==4?5:3);
            source[250+M]=2048-a-(K-neg)*4;
        }
        for(int t=0;t<H;t++){moves[t]=1;moves[t+H]=-1;}
        for(int arm=0;arm<NA;arm++){
            guards(arm>=WIDE_PACKED,1);
            execute(arm,2,c%2,0);
            if(guards(arm>=WIDE_PACKED,0)) out(0xf4,8);
            for(int i=0;i<2*(H+1);i++){
                int x=i>H?H+1-i:i,sum=0;
                for(int j=0;j<M;j++) sum+=source[(x+j)&1023];
                if(dst[i]!=sum) out(0xf4,9);
            }
        }
    }
}
void guest(void){
    out(0x3fb,3);
    preflight();
    put('O');put('K');put(10);
    for(int kind=0;kind<4;kind++){
        int count=kind<2?1:16;
        Record rec[2][NR][NA]={0};
        u32 errors=0,noise=0,altered=0,violations=0,hash=2166136261u;
        state=SEED+31*kind;
        for(int b=0;b<PANELS;b++){
            setup(kind,b,count);
            for(int i=0;i<(H+1)*count;i++) hash=(hash^truth[i])*16777619u;
            for(int l=0;l<2;l++) for(int z=0;z<=NR;z++){
                int line=l^((SEED+b)&1),ctrl=z==NR,ri=ctrl?0:(z+b+SEED)%NR;
                int flip=ctrl?M:0;
                for(int i=0;i<2*M;i++) source[i]=original[i^flip];
                for(int i=0;i<1024;i++) tape[i]=guard(i)^b^(ctrl?~0u:0u);
                for(int k=0;k<NA;k++){
                    int a=(k*(SEED%2?1:NA-1)+b+z+SEED)%NA;
                    for(int j=0;j<(H+1)*count;j++) dst[j]=65535;
                    guards(a>=WIDE_PACKED,1);
                    u64 elapsed=execute(a,count,line,rates[ri]);
                    altered+=guards(a>=WIDE_PACKED,0);
                    Port q=link.a.q;
                    violations+=elapsed<(u64)q.period*q.grants || q.wait>elapsed ||
                                q.setup>elapsed || elapsed>0xffffffffu || (q.wait && !rates[ri]);
                    if(a==RANK || a==STREAM){
                        violations+=q.line!=-1 || q.reads!=(a==RANK?952u:1832u);
                        number(99);number(kind);number(b);number(line);number(z);
                        number(a);number(codehash());put(10);
                    }
                    if(!ctrl){
                        Record *r=&rec[line][ri][a];
                        r->elapsed+=elapsed;r->wait+=q.wait;r->setup+=q.setup;
                        r->reads+=q.reads;r->grants+=q.grants;
                    }
                    for(int i=0;i<(H+1)*count;i++){
                        if(ctrl) noise+=dst[i]!=4*M-truth[i];
                        else errors+=dst[i]!=truth[i];
                    }
                    for(int i=0;i<2*M;i++) altered+=source[i]!=original[i^flip];
                    for(int i=0;i<H*count;i++) altered+=moves[i]!=backup[i];
                    for(int i=0;i<1024;i++) altered+=tape[i]!=(guard(i)^b^(ctrl?~0u:0u));
                }
            }
        }
        for(int line=0;line<2;line++) for(int ri=0;ri<NR;ri++){
            number(kind);number(line);number(rates[ri]);
            for(int a=0;a<NA;a++){
                Record *r=&rec[line][ri][a];
                wide(r->elapsed);wide(r->wait);wide(r->setup);number(r->reads);number(r->grants);
            }
            number(hash);number(errors);number(noise);number(altered);number(violations);put(10);
        }
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
