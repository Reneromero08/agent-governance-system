/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B edit.py --verify
*/
#include "serial.h"
#include "edit.h"
typedef struct {Input data; B expected;} Pair;
#include "lines.inc"
U costs[7];
static volatile U answer;
void edit_guest(void){
    __asm__ volatile("mov %%cr0,%%eax; and $-13,%%eax; or $2,%%eax; mov %%eax,%%cr0;"
                     "mov %%cr4,%%eax; or $1536,%%eax; mov %%eax,%%cr4":::"eax","memory");
    put('O');put('K');put(10);
    for(U d=0;d<90;d++){
        U offset=random32()%8;
        for(U order=0;order<3;order++){
            const Pair *item=&inputs[d][order==2];
            for(U i=0;i<8;i++){
                U mode=(offset+(order==1?7-i:i))%8;
                for(U j=0;j<1024;j++) tape[j]=guard(j)^(order==2?~0u:0);
                for(U j=0;j<7;j++) costs[j]=0;
                u64 t=ticks();
                answer=solve(mode,&item->data);
                U bad=(answer!=item->expected)&(mode!=7);
                u64 elapsed=ticks()-t;
                if(bad) out(0xf4,2);
                for(U j=0;j<1024;j++) if(tape[j]!=(guard(j)^(order==2?~0u:0))) out(0xf4,2);
                number(d);number(order);number(mode);number(answer);
                number(elapsed>>32);number(elapsed);
                for(U j=0;j<7;j++) number(costs[j]);
                put(10);
            }
        }
    }
    put('P');put('A');put('S');put('S');put(10);
    out(0xf4,0);
    for(;;){}
}
