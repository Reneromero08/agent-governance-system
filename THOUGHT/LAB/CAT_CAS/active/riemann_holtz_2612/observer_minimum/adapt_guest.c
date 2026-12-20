/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B adapt_guest.py --verify
*/
#include "serial.h"
typedef unsigned short bin;
typedef signed char step;
enum {M=512, H=220,K=440,T=H,PANELS=10, NR=2};
// Method indices are zero based.
enum {LAST=0,MIXED,SLIDE,RECLAIM,STACKS,ADAPT,NA};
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
    if(q->line==2){
        slot=(i>>8)&1;
        if(q->tag[slot]!=base){
            if(q->period) renew(q);
            q->grants++;
            for(int j=0;j<16;j++) q->data[slot][j]=input[base+j];
            q->tag[slot]=base;
        }
    }else if(q->tag[slot]!=base){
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
typedef void (*Method)(Port*,int,int);
extern void invoke(Method,Port*,int,int);
_Static_assert(sizeof(Port)<=112,"port");
byte kernel_stack[352] __attribute__((aligned(16)));
static struct {byte low[32];byte data[256];byte high[32];} mem;
static struct {byte low[32];union {Port q;byte raw[112];} a;byte high[32];} link;
#define buf mem.data
INLINE void mark(Port *q){q->setup=(u32)ticks()-q->setup;}
INLINE int pos(int i){return i<M/2?2*i:2*(M-1-i)+1;}
INLINE int address(int j,int mode){return mode!=MIXED?j/2:(j<72?j:36+j/2);}
INLINE int shift(int j,int mode){return mode==MIXED && j<72?0:4*(j&1);}
INLINE int limit(int j,int mode){return mode==MIXED && j<72?255:15;}
INLINE void save(int j,int mode,int v){
    int a=address(j,mode),s=shift(j,mode);
    buf[a]=(buf[a]&~(limit(j,mode)<<s))|(v<<s);
}
INLINE int load(int j,int mode){
    return (buf[address(j,mode)]>>shift(j,mode))&limit(j,mode);
}
INLINE void direct(Port *q,int mode){
    int sum=0,p=0,lo=0,hi=0,last=-1,cache=0;
    for(int i=0;i<M;i++){
        int x=get(q,i),j=mode>=MIXED?pos(i):i;
        sum+=x;
        if(mode>=MIXED && j>=K) continue;
        int cap=limit(j,mode);
        save(j,mode,x>=cap?cap:x);
    }
    mark(q);
    dst[0]=sum;
    for(int t=0;t<H;t++){
        int d=moves[t],next=p+d,e=p-(d<0),i=e&(M-1);
        int j=mode>=MIXED?pos(i):i,change;
        if(last==i) change=cache;
        else{
            int cap=limit(j,mode),v=load(j,mode);
            if(next<lo || next>hi){
                if(next<lo) lo=next; else hi=next;
                int x=v==cap?get(q,i):v;
                change=get(q,M+i)-x;
                int code=change+cap/2;
                if((unsigned)code>=(unsigned)cap){
                    code=cap;
                }
                save(j,mode,code);
            }else if(v!=cap) change=v-cap/2;
            else{
                int x=get(q,i);
                change=get(q,M+i)-x;
            }
            last=i;cache=change;
        }
        sum+=d*(e<0?-change:change);
        p=next;dst[t+1]=sum;
    }
}
#define DIRECT(name,mode) static ROUTINE void name(Port *q,int u,int v){(void)u;(void)v;direct(q,mode);}
DIRECT(last,LAST)
DIRECT(mixed,MIXED)


// Low fields follow spatial order e+220. The last 36 bytes hold high
// fields for a sliding interval. Code 15 means load from the source.
INLINE int nib(int j){return (buf[j/2]>>(4*(j&1)))&15;}
INLINE void putn(int j,int v){
    int s=4*(j&1);
    buf[j/2]=(buf[j/2]&~(15<<s))|((v&15)<<s);
}
INLINE int ext(int j){return K+j%72;}
INLINE int inside(int base,int j){return (unsigned)(j-base)<72;}
static ROUTINE int relocate(int base,int j){
    int next=base<0 || j<base?j:j-71;
    if(next>K-72) next=K-72;
    if(base>=0){
        int low=next<base?next+72:base,high=next<base?base+72:next;
        if(low<base) low=base;
        if(high>base+72) high=base+72;
        for(int k=low;k<high;k++) if(nib(ext(k))){
            putn(k,15);
            putn(ext(k),0);
        }
    }
    return next;
}
INLINE int store_field(int base,int j,int code){
    if(code>=255) code=15;
    else if(code>=15){
        if(!inside(base,j)) base=relocate(base,j);
        code++;
    }
    putn(j,code);
    if(inside(base,j)) putn(ext(j),code>>4);
    return base;
}
INLINE int field(int base,int j){
    int v=nib(j);
    if(inside(base,j)) v+=16*nib(ext(j));
    return v>15?v-1:v==15?4096:v;
}
INLINE int zig(int d){return d>=0?2*d:-2*d-1;}
INLINE int unzig(int x){return x&1?-(x+1)/2:x/2;}
INLINE void moving_fields(Port *q,int recycle){
    int sum=0,base=-72,lo=0,hi=0,p=0,prev=512,cache=0;
    for(int i=0;i<M;i++){
        int v=get(q,i),j=i<H?i+H:i-(M-H);
        sum+=v;
        if(i<H || i>=M-H) base=store_field(base,j,v);
    }
    mark(q);dst[0]=sum;
    for(int t=0;t<H;t++){
        int d=moves[t],e=p-(d<0),j=e+H,i=e&(M-1),delta;
        // Upon first crossing e, two far-end nibbles are unreachable.
        int slot=e>=0?e:H+e;
        if(prev==e) delta=cache;
        else{
            if(e<lo || e>=hi){
                int v=field(base,j);
                if(v==4096) v=get(q,i);
                delta=get(q,i+M)-v;
                if(e<lo) lo=e; else hi=e+1;
                if(recycle){
                    int z=zig(delta);
                    if(z>=4095) z=4095;
                    putn(j,z);
                    buf[slot]=z>>4;
                }else base=store_field(base,j,zig(delta));
            }else{
                int z=recycle?nib(j)+16*buf[slot]:field(base,j);
                if(z>=4095){
                    int x=get(q,i);delta=get(q,i+M)-x;
                    if(!recycle) base=store_field(base,j,zig(delta));
                }else delta=unzig(z);
            }
            prev=e;cache=delta;
        }
        sum+=d*(e<0?-delta:delta);
        p+=d;dst[t+1]=sum;
    }
}
static ROUTINE void slide(Port *q,int u,int v){(void)u;(void)v;moving_fields(q,0);}
static ROUTINE void reclaim(Port *q,int u,int v){(void)u;(void)v;moving_fields(q,1);}
// Both variable-length stacks grow into a common gap. The physical
// bit order and sign ring agree with cursor_cost.py. Clear only new bits.
enum {BITS=1832,SIGN=229};
INLINE int bit(int i){return (buf[i>>3]>>(i&7))&1;}
INLINE void setbit(int i,int b){
    int mask=1<<(i&7);
    buf[i>>3]=(buf[i>>3]&~mask)|(b?mask:0);
}
INLINE int push(int left,int right,int side,int x){
    int q=x>>2,n=q+3;
    if(left+right+n>BITS) out(0xf4,3);
    int start=side==1?left:BITS-right-n;
    if(n<=24){
        // Up to 31 bits including misalignment. Preserve adjacent fields.
        u32 word,shift=start&7,mask=((1u<<n)-1)<<shift;
        u32 v=side==1?1u|((u32)(((x&1)<<1)|((x>>1)&1))<<(n-2)):
                          (1u<<(n-1))|(x&3);
        __builtin_memcpy(&word,buf+(start>>3),4);
        word=(word&~mask)|(v<<shift);
        __builtin_memcpy(buf+(start>>3),&word,4);
    }else{
        int i=side==1?left:BITS-1-right;
        setbit(i,1);
        for(int j=1;j<=q;j++) setbit(i+j*side,0);
        setbit(i+(q+1)*side,(x>>1)&1);
        setbit(i+(q+2)*side,x&1);
    }
    return n;
}
INLINE int pop(int size,int side){
    int i=side==1?size-1:BITS-size;
    int x=bit(i)+2*bit(i-side);
    for(int j=2;;j++){
        if(j>=size) out(0xf4,4);
        if(bit(i-side*j)) return x;
        x+=4;
    }
}
static ROUTINE void stacks(Port *q,int u,int v){
    (void)u;(void)v;
    int left=0,right=0,lo=0,hi=0,p=0,sum=0;
    for(int i=223;i>=0;i--){
        int x=get(q,i);sum+=x;
        if(i<H) right+=push(left,right,-1,x);
    }
    for(int i=224;i<M;i++){
        int x=get(q,i);sum+=x;
        if(i>=M-H) left+=push(left,right,1,x);
    }
    mark(q);
    dst[0]=sum;
    for(int t=0;t<H;t++){
        int d=moves[t],e=p-(d<0),i=e&(M-1);
        int x=pop(d>0?right:left,-d),n=3+(x>>2);
        if(d>0) right-=n; else left-=n;
        int sign=8*SIGN+(e&127),delta;
        if(e<lo || e>=hi){
            delta=get(q,M+i)-x;
            setbit(sign,delta<0);
            if(e<lo) lo=e; else hi=e+1;
        }else delta=bit(sign)?-x:x;
        n=push(left,right,d,delta<0?-delta:delta);
        if(d>0) left+=n; else right+=n;
        sum+=d*(e<0?-delta:delta);
        p+=d;dst[t+1]=sum;
    }
}
// [a,b) sits between the two stacks. Its edges are addressed by residue.
INLINE void remember(int e,int delta){
    int i=245+2*((e+H)%5),x=delta+2048;
    buf[i]=x;buf[i+1]=x>>8;
}
INLINE int recall(int e){
    int i=245+2*((e+H)%5);
    return buf[i]+256*buf[i+1]-2048;
}
static ROUTINE void adapt(Port *q,int u,int v){
    (void)u;(void)v;
    int left=0,right=0,lo=0,hi=0,p=0,sum=0,a=0,b=0;
    for(int i=223;i>=0;i--){
        int x=get(q,i);sum+=x;
        if(i<H) right+=push(left,right,-1,x);
    }
    for(int i=224;i<M;i++){
        int x=get(q,i);sum+=x;
        if(i>=M-H) left+=push(left,right,1,x);
    }
    mark(q);dst[0]=sum;
    for(int t=0;t<H;t++){
        int d=moves[t],e=p-(d<0),i=e&(M-1),delta;
        if(a<=e && e<b) delta=recall(e);
        else{
            int x=pop(d>0?right:left,-d),n=3+(x>>2);
            if(d>0) right-=n; else left-=n;
            int sign=8*SIGN+(e&127);
            if(e<lo || e>=hi){
                delta=get(q,M+i)-x;
                setbit(sign,delta<0);
                if(e<lo) lo=e; else hi=e+1;
            }else delta=bit(sign)?-x:x;
            int displaced=delta,store=1;
            if(a==b && (unsigned)(delta+7)<15) a=b=p+d;
            else{
                store=b-a==5;
                if(store) displaced=recall(d>0?a++:--b);
                remember(e,delta);
                if(d>0) b++; else a--;
            }
            if(store){
                n=push(left,right,d,displaced<0?-displaced:displaced);
                if(d>0) left+=n; else right+=n;
            }
        }
        sum+=d*(e<0?-delta:delta);
        p+=d;dst[t+1]=sum;
    }
}
static const Method arms[NA]={last,mixed,slide,reclaim,stacks,adapt};
static int guards(int init){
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
    return bad;
}
static ROUTINE u64 execute(int arm,int line,int rate){
    u64 start=ticks();
    for(int i=0;i<256;i++) buf[i]=0;
    for(int i=64;i<288;i++) kernel_stack[i]=0;
    for(int i=0;i<112;i++) link.a.raw[i]=0;
    Port *q=&link.a.q;
    q->line=line;q->period=16*rate;q->tag[0]=q->tag[1]=-1;
    q->last=start;q->setup=(u32)start;
    invoke(arms[arm],q,0,0);
    return ticks()-start;
}
static void setup(int kind,int b){
    int dir=(b&1)?-1:1,offset=40+random32()%32;
    for(int i=0;i<2*M;i++) original[i]=0;
    for(int i=0;i<4*M;i++){
        int x=random32()%(2*M);
        if(kind<2){
            if((b&2) && i<M){original[x]++;original[x^M]++;}
            else if(!(b&2) || i>=2*M) original[x]++;
        }else if(kind==2 && i<1920) original[(dir>0?0:511)+M*((b>>1)&1)]++;
        else if(kind==3 && i<1024){
            int j=i%16;
            original[(j&1?511-j/2:j/2)+M*((j+b)&1)]++;
        }else if(kind==4 && i<1536){
            int j=offset+i%48;
            original[(dir>0?j:511-j)+M*((j+(b>>1))&1)]++;
        }else if(kind==5 && i<1536){
            int j=(i%32<16?0:72)+i%32;
            original[(dir>0?j:511-j)+M*((j+(b>>1))&1)]++;
        }else if(kind==6 && i<1920){
            int j=offset+i%4;
            original[(dir>0?j:511-j)+M*((j+(b>>1))&1)]++;
        }else original[x]++;
    }
    for(int t=0;t<H;t++){
        int d=(random32()&1)?1:-1;
        if(kind==1) d=dir;
        if(kind==2) d=t&1?-dir:dir;
        if(kind==4) d=t<offset || ((t-offset)/48)%2==0?dir:-dir;
        if(kind==5) d=(t<64?(t/16)%2==0:t<152 || ((t-152)/16)%2==0)?dir:-dir;
        if(kind==6) d=t<offset || ((t-offset)/4)%2==0?dir:-dir;
        backup[t]=moves[t]=d;
    }
    static int sums[3*M+1];
    for(int i=0;i<3*M;i++) sums[i+1]=sums[i]+original[i%(2*M)];
    int p=0;
    for(int t=0;t<=H;t++){
        truth[t]=sums[p+M]-sums[p];
        if(t<H) p=(p+moves[t])&(2*M-1);
    }
}
static void wide(u64 v){number(v>>32);number(v);}
static void preflight(void){
    for(int c=0;c<8;c++) for(int dir=-1;dir<=1;dir+=2){
        for(int i=0;i<1024;i++) source[i]=0;
        if(c<6) source[(int[]){0,511,512,1023,219,292}[c]]=2048;
        else if(c==6){source[0]=source[621]=256;source[256]=1536;}
        else for(int i=0;i<512;i++) source[i]=4;
        for(int t=0;t<H;t++) moves[t]=c==6 && t>=110?-dir:dir;
        for(int arm=0;arm<NA;arm++){
            guards(1);
            execute(arm,c%3,0);
            if(guards(0)) out(0xf4,8);
            int p=0;
            for(int i=0;i<=H;i++){
                int sum=0;
                for(int j=0;j<M;j++) sum+=source[(p+j)&1023];
                if(dst[i]!=sum) out(0xf4,9);
                if(i<H) p+=moves[i];
            }
        }
    }
}
void guest(void){
    out(0x3fb,3);
    preflight();
    put('O');put('K');put(10);
    for(int kind=0;kind<7;kind++){
        Record rec[3][NR][NA]={0};
        u32 errors=0,noise=0,altered=0,violations=0,hash=2166136261u,stackhash=2166136261u,hot=2166136261u;
        state=SEED+31*kind;
        for(int b=0;b<PANELS;b++){
            setup(kind,b);
            for(int i=0;i<=H;i++) hash=(hash^truth[i])*16777619u;
            int p=0,lo=0,hi=0;
            for(int i=0;i<H;i++){
                p+=moves[i];
                if(p<lo) lo=p;
                if(p>hi) hi=p;
            }
            for(int l=0;l<3;l++) for(int z=0;z<=NR;z++){
                int line=(l+SEED+b)%3,ctrl=z==NR,ri=ctrl?0:(z+b+SEED)%NR;
                int flip=ctrl?M:0;
                for(int i=0;i<2*M;i++) source[i]=original[i^flip];
                for(int i=0;i<1024;i++) tape[i]=guard(i)^b^(ctrl?~0u:0u);
                for(int k=0;k<NA;k++){
                    int a=(k*(SEED%2?1:NA-1)+b+z+SEED+l)%NA;
                    for(int j=0;j<=H;j++) dst[j]=65535;
                    guards(1);
                    u64 elapsed=execute(a,line,rates[ri]);
                    altered+=guards(0);
                    Port q=link.a.q;
                    violations+=elapsed<(u64)q.period*q.grants || q.wait>elapsed ||
                                q.setup>elapsed || elapsed>0xffffffffu || (q.wait && !rates[ri]);
                    if(a>=STACKS){
                        unsigned words=M+hi-lo;
                        violations+=q.reads!=words || (!line && q.grants!=(words+15)/16) ||
                            (line==2 && q.grants!=(unsigned)(32+(hi+15)/16+(15-lo)/16));
                        for(int j=a==STACKS?245:255;j<256;j++) altered+=buf[j]!=0;
                        if(l==0 && z!=1){
                            if(a==STACKS) for(int j=0;j<245;j++) stackhash=(stackhash^buf[j])*16777619u;
                            else for(int j=0;j<255;j++) hot=(hot^buf[j])*16777619u;
                        }
                    }
                    if(!ctrl){
                        Record *r=&rec[line][ri][a];
                        r->elapsed+=elapsed;r->wait+=q.wait;r->setup+=q.setup;
                        r->reads+=q.reads;r->grants+=q.grants;
                    }
                    for(int i=0;i<=H;i++){
                        if(ctrl) noise+=dst[i]!=4*M-truth[i];
                        else errors+=dst[i]!=truth[i];
                    }
                    for(int i=0;i<2*M;i++) altered+=source[i]!=original[i^flip];
                    for(int i=0;i<H;i++) altered+=moves[i]!=backup[i];
                    for(int i=0;i<1024;i++) altered+=tape[i]!=(guard(i)^b^(ctrl?~0u:0u));
                }
            }
        }
        for(int line=0;line<3;line++) for(int ri=0;ri<NR;ri++){
            number(kind);number(line);number(rates[ri]);
            for(int a=0;a<NA;a++){
                Record *r=&rec[line][ri][a];
                wide(r->elapsed);wide(r->wait);wide(r->setup);number(r->reads);number(r->grants);
            }
            number(hash);number(stackhash);number(hot);number(errors);number(noise);number(altered);number(violations);put(10);
        }
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
