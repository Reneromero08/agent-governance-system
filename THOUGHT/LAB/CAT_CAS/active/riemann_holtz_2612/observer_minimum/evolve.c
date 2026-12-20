/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B evolve.py --verify
Use the unchanged trial 017 implementation and exact 018 expanded
reader, initialization, inspection and question routines.
*/
#define guest guest_017
#include "late.c"
#undef guest

// Direct index. Store both residual costs in the same order as the
// eligibility mask and the cheapest signed slot in each column.
#define SCORES (kernel_stack+64+8)
#define TOP (SCORES+128)
static ROUTINE void expand(int n,int r,int a){
    (void)r;(void)a;
    byte offsets[8];
    for(int i=0;i<8;i++) offsets[i]=B.full.add[i];
    // Work backwards so a write never overwrites an unread column.
    for(int i=7;i>=0;i--){
        u32 row=B.full.col[i],best=~0u;
        for(int j=0;j<n/8;j++,row>>=4){
            unsigned v=row&15;
            unsigned lo=2*(offsets[i]+residual(v,0));
            unsigned hi=2*(offsets[i]+residual(v,1));
            SCORES[16*i+2*j]=lo;
            SCORES[16*i+2*j+1]=hi;
            best=min2(best,min2(16*lo+2*j,16*hi+2*j+1));
        }
        TOP[i]=best&15;
    }
}
static ROUTINE void read_expanded(int n,int r,int a){
    (void)n;(void)r;(void)a;
    if(!query.kind){
        unsigned t=query.id;
        answer=B.base+SCORES[16*(t/2%8)+2*(t/16)+(t&1)];
    }else if(query.kind==1){
        unsigned best=~0u;
        for(int i=0;i<8;i++){
            unsigned mask=query.mask[i],win=TOP[i];
            if(mask&(1u<<win)) mask=1u<<win;
            while(mask){
                unsigned slot=__builtin_ctz(mask);
                mask&=mask-1;
                best=min2(best,256*SCORES[i*16+slot]+16*(slot/2)+2*i+(slot&1));
            }
        }
        answer=(B.base<<8)+best;
    }else{
        unsigned add=0,num=0;
        for(int i=0;i<8;i++){
            unsigned mask=query.mask[i];
            while(mask){
                unsigned slot=__builtin_ctz(mask);
                mask&=mask-1;
                add+=SCORES[i*16+slot];num++;
            }
        }
        answer=B.base*num+add;
    }
}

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
static ROUTINE u32 check_expanded(int n){
    int faults=0;
    for(int i=0;i<8;i++){
        int best=0;
        const byte *p=SCORES+16*i;
        for(int j=0;j<n/4;j++){
            faults+=B.base+p[j]!=prior[16*(j/2)+2*i+(j%2)];
            if(p[j]<p[best]) best=j;
        }
        faults+=TOP[i]!=best;
    }
    return faults;
}

enum {LIVE,NATURAL,ROTATED,REPLAY,FROM_TILE,PHASE,MODES,MAXOBS=43,JOBS19=120};
typedef word alias16 __attribute__((may_alias));
#define ORIGIN ((alias16 *)(SCORES+128))
#define W ((alias16 *)SCORES)
#define SAVE (*(State *)(kernel_stack+64+40))

// LIVE uses half-cost units for its two residuals and eight origins.
// The base remains in ordinary cost units. The top-slot bytes of the
// initial expansion can be reused once the first stage is prepared.
static ROUTINE void initialize(int n,int r,int a){
    (void)r;(void)a;
    for(int i=0;i<8;i++){
        for(int j=0;j<n/4;j++) SCORES[i*16+j]>>=1;
        ORIGIN[i]=0;
    }
}
// Before the third layer peel the two four-site floors of each octet.
static ROUTINE void origins(int n,int s,int unused){
    (void)unused;
    if(s==4){
        for(int j=0;j<n/8;j++){
            unsigned sum=0;
            for(int i=0;i<8;i+=4){
                byte *p=SCORES+16*i+2*j;
                unsigned floor=255;
                for(int k=0;k<4;k++) floor=min2(floor,min2(p[16*k],p[16*k+1]));
                for(int k=0;k<4;k++){p[16*k]-=floor;p[16*k+1]-=floor;}
                sum+=floor;
            }
            ORIGIN[j]=sum;
        }
    }else{
        int d=s/8;
        for(int j=0;j<n/8;j+=2*d) for(int k=j;k<j+d;k++){
            unsigned sum=ORIGIN[k]+ORIGIN[k+d];
            ORIGIN[k]=ORIGIN[k+d]=sum;
        }
    }
    if(2*s==n){
        // live_step doubles B.base on this layer.
        B.base+=ORIGIN[0];
        for(int j=0;j<n/8;j++) ORIGIN[j]=0;
    }
}
static ROUTINE void live_step(int n,int s,int unused){
    (void)unused;
    int d=s<8?s*8:s/8;
    B.base*=2;
    for(int i=0;i<64;i+=2*d) for(int k=i;k<i+d;k++){
        if(n==32 && (k&4)) continue;
        byte *p=SCORES+2*k,*q=p+2*d;
        unsigned a=p[0],b=p[1],c=q[0],e=q[1];
        p[0]=min2(a+c,b+e+1);
        p[1]=min2(b+e,a+c+1);
        q[0]=min2(a+e,b+c+1);
        q[1]=min2(b+c,a+e+1);
    }
}
static ROUTINE void read_live(int n,int r,int a){
    (void)n;(void)r;(void)a;
    if(!query.kind){
        unsigned t=query.id,j=t/16;
        answer=B.base+2*(ORIGIN[j]+SCORES[16*(t/2%8)+2*j+(t&1)]);
        return;
    }
    unsigned best=~0u,sum=0,num=0;
    for(int i=0;i<8;i++){
        unsigned mask=query.mask[i];
        while(mask){
            unsigned slot=__builtin_ctz(mask),j=slot/2;
            mask&=mask-1;
            unsigned v=ORIGIN[j]+SCORES[i*16+slot];
            if(query.kind==1) best=min2(best,512*v+16*j+2*i+(slot&1));
            else {sum+=v;num++;}
        }
    }
    answer=query.kind==1?(B.base<<8)+best:B.base*num+2*sum;
}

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
static ROUTINE void phase_tiles(int n,int first,int lg){
    if(first) load(n);
    else A=SAVE;
    advance(lg,first,0);
    SAVE=A;
    make_tiles(n);
}
// Convert final signed differences and sum to the reversible phase state.
static ROUTINE void recover(int n,int r,int lg){
    (void)r;(void)lg;
    u64 pos=0,neg=0,base=B.base*n;
    for(int k=0;k<n;k++){
        const byte *p=SCORES+16*(k%8)+2*(k/8);
        base+=2*(ORIGIN[k/8]+min2(p[0],p[1]));
        pos|=(u64)(p[0]>p[1])<<k;
        neg|=(u64)(p[0]<p[1])<<k;
    }
    A.base=base;A.p[0]=pos;A.p[1]=pos>>32;A.m[0]=neg;A.m[1]=neg>>32;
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
static ROUTINE u32 inspect_state(int n,int mode,int t){
    unsigned e=0;
    for(int i=0;i<2*n;i++) prior[i]=history[t][i];
    if(mode==FROM_TILE || mode==PHASE) return inspect(n,TILES);
    if(mode==REPLAY) return check_expanded(n);
    for(int k=0;k<n;k++) for(int b=0;b<2;b++){
        unsigned v;
        if(mode==LIVE) v=ORIGIN[k/8]+SCORES[16*(k%8)+2*(k/8)+b];
        else v=wc(W[mode==ROTATED?(k%8)*(n/8)+k/8:k],b);
        e+=B.base+2*v!=prior[2*k+b];
    }
    return e;
}
static ROUTINE void push_layer(int n,int s,int mode){
    if(mode==LIVE){
        if(s>=4) invoke(origins,n,s,0);
        invoke(live_step,n,s,0);
    }else invoke(word_step,n,s,mode);
}
static ROUTINE void setup_scores(int n,int stage,int raw){
    invoke(prepare,n,stage,FIELD);
    invoke(expand,n,stage,0);
    if(!raw) invoke(initialize,n,0,0);
}
static ROUTINE int move_field(int n,int t,int mode,int lg,int step){
    if(!t || mode==REPLAY || mode==FROM_TILE){
        for(int i=64;i<288;i++) kernel_stack[i]=0;
    }
    if(mode==FROM_TILE){
        invoke(prepare,n,2+t/lg,TILES);
        return FROM_TILE;
    }
    if(mode==PHASE){
        invoke(phase_tiles,n,t==0,lg);
        return PHASE;
    }
    if(mode==REPLAY){
        int rem=t%lg;
        setup_scores(n,2+t/lg,!rem);
        for(int j=0;j<rem;j++) push_layer(n,1<<j,LIVE);
        return rem?LIVE:REPLAY;
    }
    if(!t){
        if(mode==LIVE) setup_scores(n,2,0);
        else{
            invoke(prepare,n,2,mode==NATURAL?TILES:FIELD);
            invoke(mode==NATURAL?natural:rotated,n,0,mode);
        }
    }else{
        int s=step==1?1<<((t-1)%lg):1;
        for(int j=0;j<step;j++,s*=2) push_layer(n,s,mode);
    }
    return mode;
}
static const Method readers19[MODES]={read_live,read_words,read_words,read_expanded,read_tiles,read_tiles};
typedef struct {u64 setup,moves,delivery,run,output,scan,all_scans;} Timing19;
static Timing19 ledger[MODES];
static u64 inverse_ticks;
static unsigned digest,changed,masked,other,amount[3];
static ROUTINE u32 run_case(int n,int lg,int step,int job,int ctrl,int mode,u32 seed,int record){
    u32 lo=src[0],hi=src[1],e=0;
    Timing19 *m=&ledger[mode];
    for(int t=0;t<=7*lg;t+=step){
        query=(Query){~0u,~0u,{0}};
        answer=~0ull;
        u64 a=ticks();
        int how=move_field(n,t,mode,lg,step);
        u64 b=ticks();
        next_question(seed+0x9e3779b9u*t,n);
        u64 c=ticks();
        invoke(readers19[how],n,t,how);
        u64 d=ticks();
        u64 want=target(n,t);
        u64 g=ticks();
        e+=answer!=want;
        u64 h=ticks();
        e+=check(want,lo,hi,job,ctrl);
        u64 z=ticks();
        if(!ctrl){
            if(!t) m->setup+=b-a;else m->moves+=b-a;
            m->delivery+=c-b;m->run+=d-c;m->output+=h-g;m->all_scans+=z-h;
            if(t==7*lg) m->scan+=z-h;
        }
        if(record){
            amount[query.kind]++;
            digest=fold(digest,query.kind|((u64)query.id<<32));
            for(int i=0;i<8;i+=4){
                u64 v=0;
                for(int j=0;j<4;j++) v|=(u64)query.mask[i+j]<<(16*j);
                digest=fold(digest,v);
            }
            digest=fold(digest,want);
            if(t){
                u64 stale=target(n,t-step);
                changed+=stale!=want;
                if(query.kind==1){masked++;other+=(byte)stale!=(byte)want;}
            }
        }
        e+=inspect_state(n,how,t);
    }
    if(mode==LIVE){
        u64 begin=ticks();
        invoke(recover,n,9,lg);invoke(undo,n,9,lg);
        u64 end=ticks();
        if(!ctrl) inverse_ticks+=end-begin;
        e+=A.base!=0 || A.p[0]!=lo || A.p[1]!=hi || A.m[0]!=~lo ||
           A.m[1]!=(n==64?~hi:0);
        e+=check(answer,lo,hi,job,ctrl);
    }
    return e;
}
void guest(void){
    out(0x3fb,3);put('O');put('K');put(10);
    for(int i=0;i<64;i++) kernel_stack[i]=kernel_stack[i+288]=(byte)(SEED+i);
    for(int n=32;n<=64;n*=2) for(int coarse=0;coarse<2;coarse++) for(int f=0;f<2;f++){
        int lg=n==32?5:6,step=coarse?lg:1,arms=coarse?MODES:4;
        state=SEED+401*n+2851*f;
        digest=2166136261u;changed=masked=other=0;
        for(int j=0;j<3;j++) amount[j]=0;
        for(unsigned j=0;j<sizeof(ledger);j++) ((byte*)ledger)[j]=0;
        inverse_ticks=0;
        u32 bad=0,noise=0;
        for(int job=0;job<JOBS19;job++){
            fixture(n,f);
            u32 lo=src[0],hi=src[1];
            digest=fold(digest,lo|((u64)hi<<32));
            truth_path(n,lg);
            u32 seed=0x31872babu^(SEED*9239u+n*463u+f*2579u+job*0x78fba1u);
            for(int ctrl=0;ctrl<2;ctrl++){
                for(int i=0;i<1024;i++) tape[i]=guard(i)^job^(ctrl?~0u:0u);
                for(int i=0;i<arms;i++){
                    int mode=(job+SEED+(SEED%2?1:arms-1)*i+ctrl)%arms;
                    u32 e=run_case(n,lg,step,job,ctrl,mode,seed,!ctrl && !i);
                    e+=src[0]!=lo || src[1]!=hi;
                    if(ctrl) noise+=e;else bad+=e;
                }
            }
        }
        number(n);number(step);number(f);number(JOBS19);number(arms);
        for(int i=0;i<3;i++) number(amount[i]);
        number(digest);number(changed);number(masked);number(other);
        number(bad);number(noise);wide(inverse_ticks);put(10);
        if(bad || noise) out(0xf4,2);
        for(int i=0;i<arms;i++){
            Timing19 v=ledger[i];
            number(i);wide(v.setup);wide(v.moves);wide(v.delivery);wide(v.run);
            wide(v.output);wide(v.scan);wide(v.all_scans);put(10);
        }
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
