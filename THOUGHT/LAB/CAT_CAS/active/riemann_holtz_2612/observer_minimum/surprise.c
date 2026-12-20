/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B surprise.py --verify
Same word, phase, question and reference routines as 019.
*/
#define guest guest_017
#include "late.c"
#undef guest
#define W ((alias16 *)(kernel_stack+72))
#define MAXOBS 43
typedef word alias16 __attribute__((may_alias));
static ROUTINE u32 next_question(u32 s,int n){
    query.kind=draw(&s)%3;
    query.id=draw(&s)%(2*n);
    unsigned any=0;
    for(int i=0;i<8;i++){
        query.mask[i]=draw(&s)&(n==32?255u:65535u);
        any|=query.mask[i];
    }
    if(!any) query.mask[0]=1;
    return s;
}
enum {NATURAL=1,ROTATED=2};
#define SAVE (*(State *)(kernel_stack+64+40))

// Direct word encoding: 4 times the smaller half-cost and one of
// three digits. Digit 2 means polarity 1 wins, digit 1 is a tie.
// Two packed addends per gate encode the local increments and signs.
#define G(a,b) ((a)|((b)<<8))
static const word gate[16]={
    G(0,5),G(0,0),G(5,0),0,
    G(0,2),G(1,1),G(2,0),0,
    G(5,2),G(2,2),G(2,5),0,0,0,0,0
};
static ROUTINE void natural(int n,int r,int mode){
    (void)r;(void)mode;
    // Start with the lower tile array and produce words directly.
    u32 rows[8];
    for(int j=0;j<8;j++) rows[j]=B.tile[j];
    for(int i=0;i<8;i++){
        unsigned add,key=address(rows,n/8,i,&add);
        unsigned u=lookup(n,key);
        for(int j=0;j<n/8;j++,u>>=4){
            unsigned v=u&15;
            W[8*j+i]=4*(add+v/3)+v%3;
        }
    }
}
static ROUTINE void rotated(int n,int r,int mode){
    (void)r;(void)mode;
    byte off[8];
    for(int j=0;j<8;j++) off[j]=B.full.add[j];
    for(int i=7;i>=0;i--){
        unsigned v=B.full.col[i];
        for(int j=0;j<n/8;j++,v>>=4){
            unsigned t=v&15;
            W[i*(n/8)+j]=4*(off[i]+t/3)+t%3;
        }
    }
}
static ROUTINE void word_step(int n,int s,int mode){
    int d=mode==NATURAL?s:(s<8?s*(n/8):s/8);
    B.base*=2;
    for(int i=0;i<n;i+=2*d) for(int k=i;k<i+d;k++){
        unsigned x=W[k],y=W[k+d],t=gate[4*(x&3)+(y&3)];
        unsigned z=(x&~3u)+(y&~3u);
        W[k]=z+(t&255);W[k+d]=z+(t>>8);
    }
    if(2*s==n){
        unsigned m=65535;
        for(int i=0;i<n;i++) m=min2(m,W[i]);
        m&=~3u;
        B.base+=m/2;
        for(int i=0;i<n;i++) W[i]-=m;
    }
}
INLINE unsigned wc(unsigned v,unsigned b){return (v>>2)+((v&3)==(b?0u:2u));}
INLINE void words_result(int n,int rotated){
    if(!query.kind){
        unsigned k=query.id/2;
        unsigned v=W[rotated?(k%8)*(n/8)+k/8:k];
        answer=B.base+2*wc(v,query.id&1);
        return;
    }
    unsigned best=~0u,sum=0,num=0;
    for(int i=0;i<8;i++){
        unsigned mask=query.mask[i];
        while(mask){
            unsigned slot=__builtin_ctz(mask),j=slot/2;
            mask&=mask-1;
            unsigned v=wc(W[rotated?i*(n/8)+j:8*j+i],slot&1);
            if(query.kind==1) best=min2(best,512*v+16*j+2*i+(slot&1));
            else {sum+=v;num++;}
        }
    }
    answer=query.kind==1?(B.base<<8)+best:B.base*num+2*sum;
}
static ROUTINE void read_words(int n,int r,int mode){
    (void)r;
    if(mode==NATURAL) words_result(n,0);else words_result(n,1);
}
// Harness only. Keep every wide reference vector to check each observation.
static u64 history[MAXOBS][128];
static void truth_path(int n,int lg){
    reference(n);reference(n);
    for(int i=0;i<2*n;i++) history[0][i]=prior[i];
    for(int t=1;t<=7*lg;t++){
        int s=1<<((t-1)%lg);
        for(int k=0;k<n;k++){
            int l=k&~s,h=l+s,flip=(k&s)!=0;
            u64 a=prior[2*l]+prior[2*h+flip],b=prior[2*l+1]+prior[2*h+1-flip];
            history[t][2*k]=a>b+2?b+2:a;
            history[t][2*k+1]=b>a+2?a+2:b;
        }
        if(t%lg==0){
            // Also score each parity hypothesis independently at whole stages.
            for(int i=0;i<2*n;i++) prior[i]=history[t-lg][i];
            reference(n);
            for(int i=0;i<2*n;i++) if(prior[i]!=history[t][i]) out(0xf4,2);
        }
        for(int i=0;i<2*n;i++) prior[i]=history[t][i];
    }
}
static ROUTINE u64 target(int n,int t){
    u64 *row=history[t],best=~0ull,total=0;
    if(!query.kind) return row[query.id];
    for(int k=0;k<2*n;k++){
        if((query.mask[(k/2)%8]>>(2*(k/16)+(k%2)))&1){
            u64 a=(row[k]<<8)+k;
            if(a<best) best=a;
            total+=row[k];
        }
    }
    return query.kind==1?best:total;
}

// CUR is the last materialized tick, or COMPACT when A holds the
// preceding complete stage. The current tick comes from the clock.
// Only local and checkpoint need to save the signs across expansion.
enum {EAGER,MASK,LAZY,CHECKPOINT,STICKY,LOCAL,GAP,ARMS,CASES=112,COMPACT=255};
#define CUR kernel_stack[64+152]
typedef u32 alias32 __attribute__((may_alias));
#define SIGNS ((alias32 *)(kernel_stack+64+136))
static ROUTINE void init_phase(int n,int lg,int unused){
    (void)unused;
    load(n);
    advance(lg,1,0);
}
static ROUTINE void roll(int n,int lg,int unused){
    (void)n;(void)unused;
    advance(lg,0,0);
}
static ROUTINE void save_pack(int n,int r,int unused){
    (void)r;(void)unused;
    u32 a=A.p[0],b=A.p[1],c=A.m[0],d=A.m[1];
    make_field(n);
    SIGNS[0]=a;SIGNS[1]=b;SIGNS[2]=c;SIGNS[3]=d;
}
static ROUTINE void rewind_pack(int n,int count,int unused){
    (void)n;(void)unused;
    u64 base=B.base>>count;
    A.p[0]=SIGNS[0];A.p[1]=SIGNS[1];A.m[0]=SIGNS[2];A.m[1]=SIGNS[3];
    A.base=base;
}
static ROUTINE void boundary(int n,int r,int unused){
    (void)unused;
    SAVE=A;
    make_tiles(n);
    read_tiles(n,r,TILES);
    A=SAVE;
}
static ROUTINE void finish_tiles(int n,int r,int unused){
    (void)r;(void)unused;
    SAVE=A;
    make_tiles(n);
}
static ROUTINE void recover_tiles(int n,int r,int unused){
    (void)n;(void)r;(void)unused;
    A=SAVE;
}
static ROUTINE void collapse(int n,int layout,int unused){
    (void)unused;
    u64 base=B.base*n,pos=0,neg=0;
    unsigned add=0;
    for(int k=0;k<n;k++){
        unsigned v=W[layout==NATURAL?k:(k%8)*(n/8)+k/8];
        add+=v>>2;
        pos|=(u64)((v&3)==2)<<k;
        neg|=(u64)((v&3)==0)<<k;
    }
    A.base=base+2*add;
    A.p[0]=pos;A.p[1]=pos>>32;A.m[0]=neg;A.m[1]=neg>>32;
}

// Dispatchers retain no private data between calls. All persistent
// solver state including the cursor resides inside kernel_stack.
static ROUTINE void begin_stream(int n,int lg,int a){
    for(int i=64;i<288;i++) kernel_stack[i]=0;
    if(a<=LAZY){
        invoke(prepare,n,2,a==EAGER?TILES:FIELD);
        invoke(a==EAGER?natural:rotated,n,0,0);
        CUR=0;
    }else{
        invoke(init_phase,n,lg,0);
        CUR=COMPACT;
    }
}
static ROUTINE void catch_up(int n,int lg,int t){
    for(int i=CUR;i<t;i++) invoke(word_step,n,1<<(i%lg),ROTATED);
    CUR=t;
}
static ROUTINE void tick(int n,int lg,int a,int t){
    if(!t) return;
    if(a<=MASK){
        invoke(word_step,n,1<<((t-1)%lg),a==EAGER?NATURAL:ROTATED);
        CUR=t;
        return;
    }
    if(a==LAZY || t%lg) return;
    if(CUR==COMPACT || a==LOCAL){
        if(CUR!=COMPACT) invoke(rewind_pack,n,CUR%lg,0);
        invoke(roll,n,lg,0);
        CUR=COMPACT;
    }else if(a==GAP && CUR<=t-lg){
        // No interior request since the preceding boundary. The
        // completed previous stage suffices as the new checkpoint.
        catch_up(n,lg,t-lg);
        invoke(collapse,n,ROTATED,0);
        CUR=COMPACT;
    }
}
static ROUTINE void respond(int n,int lg,int a,int t){
    int pos=t%lg;
    if(CUR==COMPACT){
        if(!pos){
            invoke(boundary,n,t,0);
            CUR=COMPACT;
            return;
        }
        invoke(save_pack,n,0,0);
        invoke(rotated,n,0,0);
        CUR=t-pos;
    }
    if(CUR!=t) catch_up(n,lg,t);
    invoke(read_words,n,0,a==EAGER?NATURAL:ROTATED);
    if(a==CHECKPOINT){
        invoke(rewind_pack,n,pos,0);
        CUR=COMPACT;
    }
}
static ROUTINE void finish(int n,int lg){
    if(CUR==COMPACT){
        invoke(finish_tiles,n,0,0);
        CUR=COMPACT;
    }else if(CUR!=7*lg) catch_up(n,lg,7*lg);
}
static ROUTINE void inverse(int n,int lg,int mode){
    int tiles=CUR==COMPACT;
    if(tiles) invoke(recover_tiles,n,0,0);
    else invoke(collapse,n,mode==EAGER?NATURAL:ROTATED,0);
    invoke(undo,n,tiles?8:9,lg);
}

// Harness only. A changed suffix never enters the solver interface
// until its tick. Judge the common prefix by the live representation.
typedef struct {
    u64 setup,clock,delivery,service,output,finish,scan,inverse;
    u32 opens,closes,quiet,late,bins[257];
} Log;
static Log stats[ARMS];
static byte snapshot[ARMS][153];
static u32 signature[2],hits[2],counts20[3],stale20,eligible,empty;
static ROUTINE int reveal(u32 *rng,int *busy,int law,int boundary_tick,int alter,u32 key,int n){
    unsigned transition=draw(rng),x=draw(rng);
    *busy^=(transition&7)==0;
    int hit;
    if(law==0) hit=(x&15)==0;
    else if(law==1) hit=(x&3)!=0;
    else if(law==2) hit=*busy?(x&7)!=0:(x&31)==0;
    else hit=boundary_tick?(x&3)!=0:(x&63)==0;
    hit^=alter;
    if(hit) next_question(key^(alter?0x34dcba17u:0u),n);
    return hit;
}
static ROUTINE unsigned at_cut(int ctrl,int n,int a){
    unsigned bad=0;
    for(int i=0;i<=152;i++){
        int used=i==152 || (CUR==COMPACT?i<24:i<8+2*n || (a==LOCAL && i>=136));
        byte v=used?kernel_stack[64+i]:0;
        if(ctrl) bad+=snapshot[a][i]!=v;
        else snapshot[a][i]=v;
    }
    return bad;
}
static ROUTINE u32 final_errors(int n,int lg,int a){
    if(CUR==COMPACT){
        for(int k=0;k<2*n;k++) prior[k]=history[7*lg][k];
        return inspect(n,TILES);
    }
    u32 e=CUR!=7*lg;
    for(int k=0;k<n;k++){
        unsigned v=W[a==EAGER?k:(k%8)*(n/8)+k/8];
        for(int b=0;b<2;b++) e+=B.base+2*wc(v,b)!=history[7*lg][2*k+b];
    }
    return e;
}
static ROUTINE void record_request(int n,int t,int ctrl,u64 want){
    u32 h=signature[ctrl];
    h=fold(h,t|((u64)query.kind<<32));
    h=fold(h,query.id);
    for(int i=0;i<8;i+=4){
        u64 v=0;
        for(int j=0;j<4;j++) v|=(u64)query.mask[i+j]<<(16*j);
        h=fold(h,v);
    }
    signature[ctrl]=fold(h,want);
    hits[ctrl]++;
    if(!ctrl){
        counts20[query.kind]++;
        if(t){
            eligible++;
            stale20+=target(n,t-1)!=want;
        }
    }
}
static ROUTINE u32 run20(int n,int lg,int law,int job,int a,int ctrl,int record){
    u32 lo=src[0],hi=src[1],bad=0;
    u32 rng=0xc4b12a6du^(SEED*7291u+n*5101u+job*0x2571cu);
    u32 seed=0x72c9ad67u^(SEED*21179u+n*1087u+job*0xadd3bu);
    int cut=1+(int)((seed^rng)%(7*lg-1)),busy=0;
    Log *log=&stats[a];
    u64 want=~0ull;
    answer=~0ull;
    int seen=0;
    u64 before=ticks();
    begin_stream(n,lg,a);
    u64 after=ticks();
    if(!ctrl) log->setup+=after-before;
    for(int t=0;t<=7*lg;t++){
        query=(Query){~0u,~0u,{0}};
        int old=CUR;
        u64 b=ticks();
        tick(n,lg,a,t);
        u64 c=ticks();
        int state_now=CUR;
        int hit=reveal(&rng,&busy,law,t%lg==0,ctrl && t>cut,seed+0x9e3779b9u*t,n);
        u64 d=ticks();
        if(hit) respond(n,lg,a,t);
        u64 e=ticks();
        if(!ctrl){
            log->clock+=c-b;
            log->delivery+=d-c;
            if(state_now==COMPACT && old!=COMPACT) log->closes++;
            if(hit){
                log->service+=e-d;
                unsigned bin=(e-d)>>8;
                log->bins[bin>256?256:bin]++;
                if(state_now==COMPACT && t%lg){
                    log->opens++;
                    if(a==CHECKPOINT) log->closes++;
                }
                log->late+=(state_now==COMPACT && t%lg) || (state_now!=COMPACT && state_now<t);
            }else{
                log->quiet++;
                log->clock+=e-d;
            }
        }
        if(hit){
            seen++;
            want=target(n,t);
            u64 start=ticks();
            bad+=answer!=want;
            u64 end=ticks();
            if(!ctrl) log->output+=end-start;
            if(record) record_request(n,t,ctrl,want);
        }
        if(t==cut) bad+=at_cut(ctrl,n,a);
    }
    if(!seen && record && !ctrl) empty++;
    u64 p=ticks();
    finish(n,lg);
    u64 q=ticks();
    bad+=check(want,lo,hi,job,ctrl);
    u64 r=ticks();
    bad+=final_errors(n,lg,a);
    u64 u=ticks();
    inverse(n,lg,a);
    u64 v=ticks();
    if(!ctrl){log->finish+=q-p;log->scan+=r-q;log->inverse+=v-u;}
    bad+=A.base!=0 || A.p[0]!=lo || A.p[1]!=hi || A.m[0]!=~lo || A.m[1]!=(n==64?~hi:0);
    bad+=check(want,lo,hi,job,ctrl);
    return bad;
}
void guest(void){
    out(0x3fb,3);put('O');put('K');put(10);
    for(int i=0;i<64;i++) kernel_stack[i]=kernel_stack[i+288]=(byte)(SEED+i);
    for(int n=32;n<=64;n*=2) for(int law=0;law<4;law++){
        int lg=n==32?5:6;
        state=SEED+907*n;
        signature[0]=signature[1]=2166136261u;
        hits[0]=hits[1]=stale20=eligible=empty=0;
        for(int j=0;j<3;j++) counts20[j]=0;
        for(unsigned j=0;j<sizeof(stats);j++) ((byte*)stats)[j]=0;
        u32 bad=0,noise=0;
        for(int job=0;job<CASES;job++){
            fixture(n,job&1);
            u32 lo=src[0],hi=src[1];
            truth_path(n,lg);
            for(int ctrl=0;ctrl<2;ctrl++){
                signature[ctrl]=fold(signature[ctrl],lo|((u64)hi<<32));
                for(int i=0;i<1024;i++) tape[i]=guard(i)^job^(ctrl?~0u:0u);
                for(int i=0;i<ARMS;i++){
                    int mode=(job+SEED+(SEED%2?1:ARMS-1)*i+ctrl)%ARMS;
                    u32 faults=run20(n,lg,law,job,mode,ctrl,!i);
                    faults+=src[0]!=lo || src[1]!=hi;
                    if(ctrl) noise+=faults;else bad+=faults;
                }
            }
        }
        number(n);number(law);number(CASES);
        for(int j=0;j<3;j++) number(counts20[j]);
        for(int j=0;j<2;j++){number(hits[j]);number(signature[j]);}
        number(eligible);number(stale20);number(empty);number(bad);number(noise);put(10);
        if(bad || noise) out(0xf4,2);
        for(int i=0;i<ARMS;i++){
            Log *v=&stats[i];
            number(i);wide(v->setup);wide(v->clock);wide(v->delivery);wide(v->service);
            wide(v->output);wide(v->finish);wide(v->scan);wide(v->inverse);
            number(v->opens);number(v->closes);number(v->quiet);number(v->late);
            for(int k=0;k<=256;k++) number(v->bins[k]);
            put(10);
        }
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
