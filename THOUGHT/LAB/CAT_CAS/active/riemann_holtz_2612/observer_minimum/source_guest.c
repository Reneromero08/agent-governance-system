/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B source.py --verify
*/
#include "serial.h"
typedef struct { byte next[8][4],bit[8]; } Device;
#include "devices.inc"
extern byte edge[28],branch[7];
extern u32 question[7],access_word[7];
extern u32 train(u32);
extern void predict(void);
static const Device *device;
static u32 online,reads,actions,history,errors,outputs,stages[7][4];
static byte streams[17][64],answers[17*65];
u32 sense(u32 p,u32 q){
    if(!online){errors++;return 0;}
    u32 s=0;
    history=((history^p)*16777619u^q)*16777619u;
    while(p>1){s=device->next[s][p&3];actions++;p>>=2;}
    while(q>1){s=device->next[s][q&3];actions++;q>>=2;}
    u32 b=device->bit[s];
    history=(history^b)*16777619u;
    reads++;
    return b;
}
void log_stage(u32 n,u32 word,u32 code){
    u32 *p=stages[n-1];
    p[0]=word;p[1]=code;p[2]=reads;p[3]=actions;
}
u32 command_at(u32 j,u32 t){return streams[j][t];}
void publish(u32 bit){errors+=answers[outputs++]!=bit;}
static void wide(u64 v){number(v>>32);number(v);}
static void episode(unsigned d,unsigned order,unsigned mode){
    for(unsigned i=0;i<1024;i++) tape[i]=guard(i)^(order==2?~0u:0);
    outputs=reads=actions=errors=0;history=2166136261u;online=1;
    u64 a=ticks();
    u32 n=train(mode);
    u64 b=ticks();
    online=0;
    if(!n || n>7) out(0xf4,2);
    predict();
    u64 e=ticks();
    if(outputs!=1105 || (d==27)!=(errors!=0)) out(0xf4,2);
    for(unsigned i=0;i<7;i++) if(question[i]||access_word[i]) out(0xf4,2);
    for(unsigned i=0;i<1024;i++) if(tape[i]!=(guard(i)^(order==2?~0u:0))) out(0xf4,2);
    number(d);number(order);number(mode);number(n);number(reads);number(actions);
    number(history);number(outputs);number(errors);wide(b-a);wide(e-b);
    for(unsigned i=0;i<7;i++){
        u32 x=branch[i];
        for(unsigned j=0;j<4;j++) x=x*8+edge[4*i+j];
        number(x);
    }
    for(unsigned i=0;i<n;i++)
        for(unsigned j=0;j<4;j++) number(stages[i][j]);
    put(10);
}
void source_guest(void){
    put('O');put('K');put(10);
    for(unsigned d=0;d<28;d++){
        device=&devices[d];
        for(unsigned order=0;order<3;order++){
            if(order!=1) for(unsigned j=0;j<17;j++){
                unsigned s=0;
                answers[j*65]=device->bit[0];
                for(unsigned t=0;t<64;t++){
                    unsigned a=random32()&3;
                    streams[j][t]=a;
                    s=device->next[s][a];
                    answers[j*65+1+t]=device->bit[s];
                }
            }
            for(unsigned i=0;i<4;i++) episode(d,order,(SEED+d+(order==1?3-i:i))&3);
        }
    }
    put('P');put('A');put('S');put('S');put(10);
    out(0xf4,0);
    for(;;){}
}
