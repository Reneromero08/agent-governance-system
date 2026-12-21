/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B future.py --verify
Instrument and stronger-access indexed control. Only the instrument
may interpret a physical state as an address in the hidden graph.
*/
#include "serial.h"
typedef struct {byte next[21][4],bit[21]; u32 p,q,expected;} Device;
#include "devices.inc"
extern u32 solve(u32,u32,u32);
static const Device *world;
static volatile u32 reference;

static u32 reads,actions,lamps,comparisons,trace;
#if TRACK
#define COUNT(k) (++(k))
#define RECORD(kind,w,v) do{reads++;trace=((trace^((kind)*268435456u+(w)))*16777619u^(v))*16777619u;}while(0)
#else
#define COUNT(k) ((void)0)
#define RECORD(kind,w,v) ((void)0)
#endif
static inline __attribute__((always_inline)) u32 step(u32 s,u32 a){
    COUNT(actions);
    return world->next[s][a];
}
static inline __attribute__((always_inline)) u32 lamp(u32 s){
    COUNT(lamps);
    return world->bit[s];
}
static inline __attribute__((always_inline)) u32 replay(u32 w){
    u32 s=0;
    while(w>1){s=step(s,w&3);w>>=2;}
    return s;
}
u32 terminal(u32 w){
    u32 b=lamp(replay(w));
    RECORD(0,w,b);
    return b;
}
u32 hold(u32 w){
    u32 s=replay(w);
    reference=s;
    u32 b=lamp(s);
    RECORD(3,w,b);
    return b;
}
u32 same(u32 w){
    u32 s=replay(w),r=reference;
    COUNT(comparisons);
    u32 b=s==r;
    RECORD(4,w,b);
    return b;
}
void release_ref(void){reference=~0u;}

// Stronger port. State IDs are visible, never replayed for comparison.
static byte links[21],xs[20],ys[20];
static __attribute__((noinline,noclone)) u32 indexed(u32 p,u32 q){
    u32 x=replay(p);
    RECORD(7,p,x);
    u32 y=replay(q);
    RECORD(7,q,y);
    u32 tail=0,ok=1;
    for(u32 i=0;i<21;i++) links[i]=i;
    for(u32 h=0;h<=tail;h++){
        for(u32 a=0;a<(h?4u:1u);a++){
            if(h){
                x=step(xs[h-1],a);
                RECORD(6,4*xs[h-1]+a,x);
                y=step(ys[h-1],a);
                RECORD(6,4*ys[h-1]+a,y);
            }
            u32 u=links[x],v=links[y];
            COUNT(comparisons);
            if(u==v) continue;
            u32 b=lamp(x);
            RECORD(5,x,b);
            u32 c=lamp(y);
            RECORD(5,y,c);
            if(b!=c){ok=0;goto finish;}
            for(u32 j=0;j<21;j++) if(links[j]==v) links[j]=u;
            xs[tail]=x;
            ys[tail++]=y;
        }
    }
finish:
    for(u32 j=0;j<21;j++) ((volatile byte*)links)[j]=0;
    for(u32 j=0;j<tail;j++){
        ((volatile byte*)xs)[j]=0;
        ((volatile byte*)ys)[j]=0;
    }
    return ok;
}
static volatile u32 answer;
static void episode(u32 d,u32 order,u32 m){
    world=&devices[d][order==2];

    for(unsigned i=0;i<1024;i++) tape[i]=guard(i)^(order==2?~0u:0);
    reads=actions=lamps=comparisons=0;
    trace=2166136261u;
    u64 t=ticks();
    reference=~0u;
    answer=m==8?indexed(world->p,world->q):solve(m,world->p,world->q);
    release_ref();
    u32 expected=(world->expected>>m)&1;
    u32 bad=(answer!=expected)|(reference!=~0u);
    u64 elapsed=ticks()-t;
    if(bad) out(0xf4,2);
    for(unsigned i=0;i<1024;i++) if(tape[i]!=(guard(i)^(order==2?~0u:0))) out(0xf4,2);
    number(d);number(order);number(m);number(answer);number(elapsed>>32);number(elapsed);
    number(reads);number(actions);number(lamps);number(comparisons);number(trace);put(10);
}
void future_guest(void){
    put('O');put('K');put(10);
    for(u32 d=0;d<61;d++){
        u32 offset=random32()%9;
        for(u32 order=0;order<3;order++)
            for(u32 i=0;i<9;i++)
                episode(d,order,(offset+(order==1?8-i:i))%9);
    }
    put('P');put('A');put('S');put('S');put(10);
    out(0xf4,0);
    for(;;){}
}
