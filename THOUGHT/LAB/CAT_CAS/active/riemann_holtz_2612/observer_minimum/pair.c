/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B pair.py --verify
*/
#include "serial.h"
typedef struct {u32 v[65];} Label;
_Static_assert(sizeof(Label)==260,"label layout");
typedef void (*Method)(void);
extern void dispatch_pair(Method);
extern void demand(void),ends(void),probe(void),selective(void),cache(void),member(void),flip(void);
enum {NA=6,JOBS=1024};
static const Method arms[NA]={demand,ends,probe,selective,cache,member};
Label early[2],late[4];
static Label saved[4];
byte answer,arena[352] __attribute__((aligned(16)));
u32 link_sp;
#define D (*(volatile byte *)0x200000)
#define ROUTINE __attribute__((noinline,noclone))

static void wide(u64 x){number(x>>32);number(x);}
static void select_side(int side){
    early[0]=late[2*side];
    early[1]=late[2*side+1];
}
static ROUTINE void small(void){
    u32 count=0;
    // Four labels use both values of word 63 and both extra bits.
    for(int a=0;a<4;a++) for(int b=0;b<4;b++) if(a!=b)
    for(int c=0;c<4;c++) if(c!=a && c!=b){
        int order[4]={a,b,c,6-a-b-c};
        for(int j=0;j<4;j++){
            late[j].v[63]=order[j]/2;
            late[j].v[64]=order[j]%2;
        }
        for(int s=0;s<2;s++){
            select_side(s);
            for(int d=0;d<256;d++){
                D=d;answer=2;
                dispatch_pair(member);
                if(D!=d || answer!=s) out(0xf4,2);
                count++;
            }
            for(int j=0;j<5;j++){
                answer=2;
                dispatch_pair(arms[j]);
                if(answer!=s || D!=255) out(0xf4,3);
            }
        }
    }
    number(count);put(10);
}
static ROUTINE u32 fixture(int family,u32 h){
    for(int j=0;j<4;j++){
        for(int k=0;k<64;k++) late[j].v[k]=random32();
        late[j].v[64]=random32()&1;
    }
    if(family==1){
        for(int j=1;j<4;j++)
            for(int k=0;k<63;k++) late[j].v[k]=late[0].v[k];
    }
    if(family==2){
        for(int j=0;j<2;j++){
            late[j+2]=late[j];
            late[j+2].v[64]^=1;
        }
    }
    for(int j=0;j<4;j++){
        saved[j]=late[j];
        for(int k=0;k<65;k++) h=(h^late[j].v[k])*16777619u;
        for(int i=0;i<j;i++){
            int same=1;
            for(int k=0;k<65;k++) if(late[j].v[k]!=late[i].v[k]) same=0;
            if(same) out(0xf4,4);
        }
    }
    return h;
}
static ROUTINE u32 check(int s,int job,int ctrl,byte d){
    u32 bad=answer!=s;
    for(int j=0;j<4;j++) for(int k=0;k<65;k++) bad+=late[j].v[k]!=saved[j].v[k];
    for(int j=0;j<2;j++) for(int k=0;k<65;k++) bad+=early[j].v[k]!=saved[2*s+j].v[k];
    for(int i=0;i<1024;i++){
        u32 want=guard(i)^job^(ctrl?~0u:0u);
        if(!i) want=(want&~255u)|d;
        bad+=tape[i]!=want;
    }
    for(int i=0;i<64;i++)
        bad+=arena[i]!=(byte)(SEED+i) || arena[i+288]!=(byte)(SEED+i);
    return bad;
}
void guest(void){
    out(0x3fb,3);put('O');put('K');put(10);
    for(int i=0;i<64;i++) arena[i]=arena[i+288]=(byte)(SEED+i);
    small();
    for(int f=0;f<3;f++){
        state=SEED+797*f;
        u32 h=2166136261u,errors=0,noise=0,changed=0,signal=0;
        u64 elapsed[NA]={0},audit[NA]={0};
        for(int job=0;job<JOBS;job++){
            h=fixture(f,h);
            int s=random32()&1;
            byte start=random32();
            select_side(s);
            h=(h^(s*256+start))*16777619u;
            changed+=(start&1)!=early[start&1].v[64];
            for(int c=0;c<2;c++){
                int ctrl=c^((job+SEED)&1);
                byte d=start^(ctrl?255:0);
                for(int i=0;i<1024;i++) tape[i]=guard(i)^job^(ctrl?~0u:0u);
                D=d;
                for(int k=0;k<NA;k++){
                    int a=(k*((SEED%2)?1:NA-1)+job+SEED+c)%NA;
                    answer=2;
                    u64 before=ticks();
                    dispatch_pair(arms[a]);
                    u64 after=ticks();
                    u32 faults=check(s,job,ctrl,d);
                    u64 done=ticks();
                    if(ctrl) noise+=faults;
                    else {errors+=faults;elapsed[a]+=after-before;audit[a]+=done-after;}
                }
            }
            if(f==2){
                D=start&254;answer=2;
                dispatch_pair(flip);
                signal+=answer==(1-s) && D==(start&254);
                D=start;
            }
        }
        number(f);number(JOBS);
        for(int a=0;a<NA;a++){wide(elapsed[a]);wide(audit[a]);}
        number(h);number(errors);number(noise);number(changed);number(signal);put(10);
        if(errors || noise || signal!=(f==2?JOBS:0)) out(0xf4,5);
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
