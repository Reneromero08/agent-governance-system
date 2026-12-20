/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B late.py --verify
*/
#include "serial.h"
typedef unsigned short word;
#include "defer_data.inc"
enum {WAIT,TILES,KEYS,FLAT,FIELD,NA,JOBS=384};
#define INLINE static inline __attribute__((always_inline))
#define ROUTINE __attribute__((noinline,noclone))
u32 src[2];
u64 answer;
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

// Same transform, phase encoding and endpoint tables as trial 016.
// A preparation is complete before the harness creates a question.
typedef struct {u32 kind,id; word mask[8];} Query;
Query query;
typedef struct __attribute__((may_alias)){
    u64 base;
    union {
        u32 tile[8];
        struct {word key[8];byte add[8];} addr;
        struct {u32 col[8];byte add[8];} full;
        byte flat[64];
    };
} Cache;
#define B (*(Cache *)(kernel_stack+64))
static const int bytes[NA]={0,40,32,72,48};

INLINE unsigned address(const u32 *rows,int groups,int i,unsigned *add){
    unsigned key=0;
    *add=0;
    for(int j=groups-1;j>=0;j--){
        unsigned v=(rows[j]>>(4*i))&15;
        key=3*key+v%3;*add+=v/3;
    }
    return key;
}
INLINE unsigned lookup(int n,unsigned key){return n==32?all4[key]:all8[key];}
INLINE void pack(int n,int how){
    u32 rows[8]={0};
    const byte *p=(const byte *)A.p,*m=(const byte *)A.m;
    for(int j=0;j<n/8;j++) rows[j]=all8[3280+weighted[p[j]]-weighted[m[j]]];
    u64 base=A.base;
    B.base=base;
    for(int i=0;i<8;i++){
        if(how==TILES){B.tile[i]=rows[i];continue;}
        unsigned add,key=address(rows,n/8,i,&add);
        if(how==KEYS){
            B.addr.key[i]=key;B.addr.add[i]=add;
        }else{
            u32 col=lookup(n,key);
            if(how==FIELD){
                B.full.col[i]=col;B.full.add[i]=add;
            }else{
                // One byte per frequency. Add is in units of two.
                for(int j=0;j<n/8;j++,col>>=4) B.flat[8*j+i]=3*add+(col&15);
            }
        }
    }
}
static ROUTINE void make_tiles(int n){pack(n,TILES);}
static ROUTINE void make_keys(int n){pack(n,KEYS);}
static ROUTINE void make_flat(int n){pack(n,FLAT);}
static ROUTINE void make_field(int n){pack(n,FIELD);}
static ROUTINE void prepare(int n,int r,int how){
    start(n,r,n==32?5:6);
    if(how==TILES) make_tiles(n);
    else if(how==KEYS) make_keys(n);
    else if(how==FLAT) make_flat(n);
    else make_field(n);
}
INLINE unsigned residual(unsigned v,int sign){
    return v/3+(v%3==(sign?0u:2u));
}
INLINE unsigned get(int n,int i,int how,unsigned *add,unsigned *key){
    if(how==FIELD){
        *add=B.full.add[i];return B.full.col[i];
    }
    if(how==TILES) *key=address(B.tile,n/8,i,add);
    else {*key=B.addr.key[i];*add=B.addr.add[i];}
    return lookup(n,*key);
}
INLINE void readout(int n,int how){
    if(!query.kind){
        unsigned id=query.id,k=id/2,add=0,key=0,v;
        if(how==FLAT) v=B.flat[k];
        else{
            u32 col=get(n,k%8,how,&add,&key);
            v=(col>>(4*(k/8)))&15;
        }
        answer=B.base+2*(add+residual(v,id&1));
        return;
    }
    unsigned sum=0,num=0,best=~0u;
    for(int i=0;i<8;i++){
        u32 mask=query.mask[i];
        if(!mask) continue;
        unsigned add=0,col=0,key=0;
        if(how!=FLAT) col=get(n,i,how,&add,&key);
        if(query.kind==1 && (how==KEYS || how==TILES)){
            unsigned w=n==32?top4[key]:top8[key];
            if(mask&(1u<<(w&15))){
                best=min2(best,512*(add+(w>>4))+((w&14)<<3)+2*i+(w&1));
                continue;
            }
        }
        while(mask){
            unsigned slot=__builtin_ctz(mask),j=slot/2,b=slot&1;
            mask&=mask-1;
            unsigned v=how==FLAT?B.flat[8*j+i]:(col>>(4*j))&15;
            unsigned cost=add+residual(v,b);
            if(query.kind==1) best=min2(best,512*cost+16*j+2*i+b);
            else {sum+=cost;num++;}
        }
    }
    answer=query.kind==1?(B.base<<8)+best:B.base*num+2*sum;
}
#define READER(name,mode) static ROUTINE void name(int n,int r,int h){(void)r;(void)h;readout(n,mode);}
READER(read_tiles,TILES)
READER(read_keys,KEYS)
READER(read_flat,FLAT)
READER(read_field,FIELD)
static const Method readers[NA]={read_tiles,read_tiles,read_keys,read_flat,read_field};

// Optional return, using only the stored terminal columns.
static ROUTINE void unpack(int n,int r,int lg){
    (void)r;
    u64 pos=0,neg=0;
    unsigned sum=0;
    for(int i=0;i<8;i++){
        unsigned row=B.full.col[i];
        for(int j=0;j<n/8;j++,row>>=4){
            unsigned v=row&15,k=8*j+i;
            sum+=2*(B.full.add[i]+v/3);
            pos|=(u64)(v%3==2)<<k;neg|=(u64)(v%3==0)<<k;
        }
    }
    u64 base=B.base;
    A.base=(base<<lg)+sum;
    A.p[0]=pos;A.p[1]=pos>>32;A.m[0]=neg;A.m[1]=neg>>32;
}
static ROUTINE void undo(int n,int r,int lg){(void)n;restore(lg,r);}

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
static void wide(u64 v){number(v>>32);number(v);}
static u32 fold(u32 h,u64 x){return (((h^(u32)x)*16777619u)^(u32)(x>>32))*16777619u;}

// Harness question stream is separate from the input generator.
static u32 draw(u32 *s){
    u32 v=*s;
    v^=v<<13;v^=v>>17;v^=v<<5;
    return *s=v;
}
static ROUTINE void deliver(u32 seed,int n,u32 redraw){
    query.kind=draw(&seed)%3;
    if(redraw) seed=redraw;
    query.id=draw(&seed)%(2*n);
    u32 nonempty=0;
    for(int i=0;i<8;i++){
        query.mask[i]=draw(&seed)&(n==32?255u:65535u);
        nonempty|=query.mask[i];
    }
    if(!nonempty) query.mask[0]=1;
}
static ROUTINE u64 oracle(int constant){
    u64 low=prior[0],v=0,winner=~0ull;
    if(constant) for(int i=1;i<128;i++){
        // The caller fills out-of-domain entries with a sentinel.
        if(prior[i]<low) low=prior[i];
    }
    if(!query.kind) return constant?low:prior[query.id];
    for(int tag=0;tag<128;tag++){
        if(!(query.mask[(tag/2)%8]&(1u<<(2*(tag/16)+(tag&1))))) continue;
        u64 c=constant?low:prior[tag];
        v+=c;
        if(((c<<8)|tag)<winner) winner=(c<<8)|tag;
    }
    return query.kind==1?winner:v;
}
static ROUTINE u32 inspect(int n,int a){
    u32 errors=0;
    if(a==WAIT) a=TILES;
    for(int k=0;k<n;k++){
        unsigned v,add=0,key=0;
        if(a==FLAT) v=B.flat[k];
        else v=(get(n,k%8,a,&add,&key)>>(4*(k/8)))&15;
        for(int b=0;b<2;b++) errors+=B.base+2*(add+residual(v,b))!=prior[2*k+b];
    }
    return errors;
}
static byte snap[NA][72];
typedef struct {u64 prep,delivery,late,check;} Timing;
void guest(void){
    out(0x3fb,3);put('O');put('K');put(10);
    for(int i=0;i<64;i++) kernel_stack[i]=kernel_stack[i+288]=(byte)(SEED+i);
    for(int n=32;n<=64;n*=2) for(int r=2;r<=8;r*=4) for(int f=0;f<2;f++){
        int lg=n==32?5:6;
        state=SEED+n*149+r*467+f*1049;
        u32 qstream=0xb394a863u^(SEED*719u+n*901u+r*2503u+f*3719u);
        u32 altstream=0x762d181bu+SEED*937u+n*7079u+r*739u+f*1223u;
        Timing times[3][NA]={0};
        u32 h=2166136261u,bad=0,noise=0;
        u32 count[3]={0},changed[3]={0},wrong[3]={0};
        u64 recovery[3]={0};
        for(int job=0;job<JOBS;job++){
            fixture(n,f);
            for(int t=0;t<r;t++) reference(n);
            for(int i=2*n;i<128;i++) prior[i]=~0ull;
            u32 lo=src[0],hi=src[1];
            u64 first=0;
            h=fold(h,lo|((u64)hi<<32));
            u32 seed=0,redraw=0;
            for(int ctrl=0;ctrl<=1;ctrl++){
                for(int i=0;i<1024;i++) tape[i]=guard(i)^job^(ctrl?~0u:0u);
                u64 want=0;
                for(int k=0;k<NA;k++){
                    int a=(job+SEED+(SEED%2?1:NA-1)*k+ctrl)%NA;
                    query=(Query){~0u,~0u,{0}};
                    answer=~0ull;
                    u64 t0=ticks();
                    for(int i=64;i<288;i++) kernel_stack[i]=0;
                    if(a!=WAIT) invoke(prepare,n,r,a);
                    u64 t1=ticks();
                    if(!ctrl && !k) seed=draw(&qstream);
                    if(ctrl && !k) redraw=draw(&altstream);
                    deliver(seed,n,redraw);
                    u64 t2=ticks();
                    if(a==WAIT) invoke(prepare,n,r,TILES);
                    invoke(readers[a],n,r,a);
                    u64 t3=ticks();
                    int type=query.kind;
                    if(!k){
                        want=oracle(0);
                        if(!ctrl){
                            first=want;count[type]++;
                            wrong[type]+=want!=oracle(1);
                        }else changed[type]+=want!=first;
                        h=fold(h,query.kind|((u64)query.id<<32));
                        for(int i=0;i<8;i+=4){
                            u64 w=0;
                            for(int j=0;j<4;j++) w|=(u64)query.mask[i+j]<<(16*j);
                            h=fold(h,w);
                        }
                        h=fold(h,want);
                    }
                    u64 begin=ticks();
                    u32 e=check(want,lo,hi,job,ctrl);
                    u64 end=ticks();
                    if(!ctrl){
                        Timing *v=&times[type][a];
                        v->prep+=t1-t0;v->delivery+=t2-t1;v->late+=t3-t2;v->check+=end-begin;
                    }
                    e+=inspect(n,a);
                    for(int i=0;i<bytes[a];i++){
                        if(ctrl) e+=snap[a][i]!=kernel_stack[64+i];
                        else snap[a][i]=kernel_stack[64+i];
                    }
                    if(a==FIELD){
                        u64 q=ticks();
                        invoke(unpack,n,r,lg);
                        invoke(undo,n,r,lg);
                        u64 z=ticks();
                        if(!ctrl) recovery[type]+=z-q;
                        e+=A.base!=0 || A.p[0]!=lo || A.p[1]!=hi || A.m[0]!=~lo ||
                            A.m[1]!=(n==64?~hi:0);
                        e+=check(want,lo,hi,job,ctrl);
                    }
                    if(ctrl) noise+=e;else bad+=e;
                }
            }
        }
        for(int type=0;type<3;type++){
            number(n);number(r);number(f);number(type);number(count[type]);
            for(int a=0;a<NA;a++){
                Timing v=times[type][a];
                wide(v.prep);wide(v.delivery);wide(v.late);wide(v.check);
            }
            wide(recovery[type]);number(h);number(bad);number(noise);
            number(changed[type]);number(wrong[type]);put(10);
        }
        if(bad || noise) out(0xf4,2);
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
