/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B discover.py --verify
*/
#include "serial.h"
typedef struct {
    byte step[17][4],bit[17],reset[17][17]; // length followed by letters
} Device;
#include "devices.inc"
extern byte label[85],parent[17],test[17];
extern unsigned learn(unsigned);
extern void compile_model(void),predict(void);
static const Device *world;
static unsigned reversed,online,reads,letters,history,outputs,errors;
static byte streams[17][64],answers[17*65];
static unsigned handle(unsigned h){return reversed?16-h:h;}
static unsigned start(unsigned h){
    const byte *r=world->reset[handle(h)];
    unsigned s=0;
    for(unsigned i=1;i<=r[0];i++) s=world->step[s][r[i]];
    return s;
}
unsigned probe(unsigned slot,unsigned q){
    if(!online){errors++;return 0;}
    unsigned h=slot/5,j=slot%5,s=start(h);
    unsigned cost=world->reset[handle(h)][0];
    if(j){s=world->step[s][j-1];cost++;}
    history=(history^(slot*256+q))*16777619u;
    while(q){
        s=world->step[s][q&3];cost++;
        q=test[q>>2];
    }
    unsigned result=world->bit[s];
    history=(history^result)*16777619u;
    reads++;letters+=cost;
    return result;
}
unsigned command_at(unsigned h,unsigned t){return streams[handle(h)][t];}
void publish(unsigned bit){
    errors+=bit!=answers[outputs++];
}
static void wide(u64 v){number(v>>32);number(v);}
static void row(const byte *v,unsigned n){
    for(unsigned i=0;i<n;i+=4){
        u32 b=0;
        for(unsigned j=0;j<4 && i+j<n;j++) b|=(u32)v[i+j]<<(8*j);
        number(b);
    }
}
static void episode(unsigned d,unsigned order,unsigned local){
    world=&devices[d];
    reversed=order==2;
    for(unsigned i=0;i<1024;i++) tape[i]=guard(i)^(reversed?~0u:0);
    for(unsigned h=0;h<17;h++){
        unsigned s=start(h);
        answers[h*65]=world->bit[s];
        for(unsigned t=0;t<64;t++){
            s=world->step[s][streams[handle(h)][t]];
            answers[h*65+1+t]=world->bit[s];
        }
    }
    outputs=reads=letters=errors=0;history=2166136261u;
    online=1;
    u64 a=ticks();
    unsigned n=learn(local);
    u64 b=ticks();
    online=0;
    if(!n) out(0xf4,2);
    compile_model();
    u64 c=ticks();
    predict();
    u64 e=ticks();
    if(outputs!=17*65 || !n) out(0xf4,2);
    for(unsigned i=0;i<1024;i++)
        if(tape[i]!=(guard(i)^(reversed?~0u:0))) out(0xf4,2);
    if((d==25)!=(errors!=0)) out(0xf4,2);
    number(d);number(order);number(local);number(n);number(reads);number(letters);
    number(history);number(outputs);number(errors);
    wide(b-a);wide(c-b);wide(e-c);
    row(label,85);row(parent,17);row(test,17);put(10);
}
void discover_guest(void){
    put('O');put('K');put(10);
    for(unsigned d=0;d<26;d++){
        for(unsigned h=0;h<17;h++)
            for(unsigned t=0;t<64;t++) streams[h][t]=random32()&3;
        for(unsigned order=0;order<3;order++)
            for(unsigned i=0;i<2;i++) episode(d,order,(SEED+d+order+i)&1);
    }
    put('P');put('A');put('S');put('S');put(10);
    out(0xf4,0);
    for(;;){}
}
