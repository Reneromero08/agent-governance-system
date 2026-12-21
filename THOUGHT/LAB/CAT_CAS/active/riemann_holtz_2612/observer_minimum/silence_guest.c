/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B silence.py --verify
Instrument and stronger-access indexed control. Only the instrument
may interpret a physical state as an address in the hidden graph.
*/
#include "serial.h"
typedef struct {byte next[20][4],bit[20];} Device;
#include "devices.inc"
extern u32 solve(u32);
static const Device *world;
static volatile u32 reference;
static u32 sham;
static u32 reads,actions,lamps,comparisons,trace;
#if TRACK
#define COUNT(k) (++(k))
#define RECORD(kind,w,v) do{reads++;trace=((trace^((kind)*65536u+(w)))*16777619u^(v))*16777619u;}while(0)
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
u32 latched(u32 w){
    u32 s=0,b=lamp(0);
    #pragma GCC unroll 6
    for(unsigned i=0;i<6;i++){s=step(s,(w>>(2*i))&3);b|=lamp(s);}
    RECORD(1,w,b);
    return b;
}
u32 early(u32 w){
    u32 s=0,b=lamp(0);
    for(unsigned i=0;i<6 && !b;i++){s=step(s,(w>>(2*i))&3);b=lamp(s);}
    RECORD(2,w,b);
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
    u32 b=sham?lamp(s)==lamp(r):s==r;
    RECORD(4,w,b);
    return b;
}
void release_ref(void){reference=~0u;}

// Stronger access. Ordinary explicit reachability with raw state IDs.
// No arbitrary state can serve as a reset for the other solvers.
static __attribute__((noinline,noclone)) u32 indexed(void){
    u32 seen=1,pending=1;
    while(pending){
        u32 s=__builtin_ctz(pending);
        pending&=pending-1;
        u32 b=lamp(s);
        RECORD(5,s,b);
        if(b) return 1;
        for(u32 a=0;a<4;a++){
            u32 v=step(s,a);
            RECORD(6,4*s+a,v);
            u32 mask=1u<<v;
            pending|=mask&~seen;
            seen|=mask;
        }
    }
    return 0;
}
static volatile u32 answer;
static void episode(u32 d,u32 order,u32 m){
    world=&devices[d][order==2];
    sham=m==8;
    for(unsigned i=0;i<1024;i++) tape[i]=guard(i)^(order==2?~0u:0);
    reads=actions=lamps=comparisons=0;
    trace=2166136261u;
    // Only the grader knows the class. An eighth position violates
    // the promise. The indexed control can still reach it.
    u32 expected=d>=36 && !sham && (d!=48 || m==7);
    u64 t=ticks();
    reference=~0u;
    answer=m==7?indexed():solve(sham?4:m);
    u32 bad=(answer!=expected)|(reference!=~0u);
    u64 elapsed=ticks()-t;
    if(bad) out(0xf4,2);
    for(unsigned i=0;i<1024;i++) if(tape[i]!=(guard(i)^(order==2?~0u:0))) out(0xf4,2);
    number(d);number(order);number(m);number(answer);number(elapsed>>32);number(elapsed);
    number(reads);number(actions);number(lamps);number(comparisons);number(trace);put(10);
}
void silence_guest(void){
    put('O');put('K');put(10);
    for(u32 d=0;d<49;d++){
        u32 offset=random32()%9;
        for(u32 order=0;order<3;order++)
            for(u32 i=0;i<9;i++)
                episode(d,order,(offset+(order==1?8-i:i))%9);
    }
    put('P');put('A');put('S');put('S');put(10);
    out(0xf4,0);
    for(;;){}
}
