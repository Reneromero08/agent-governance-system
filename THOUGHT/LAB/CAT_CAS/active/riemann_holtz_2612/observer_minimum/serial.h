/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B run.py --verify
*/
typedef unsigned char byte;
typedef unsigned int u32;
typedef unsigned long long u64;
static volatile u32 *const tape=(volatile u32*)0x200000;
static u32 state=SEED;
static u32 random32(void){
    state ^= state<<13; state ^= state>>17; state ^= state<<5;
    return state;
}
static inline void out(int p,byte b){__asm__ volatile("outb %0,%w1"::"a"(b),"d"(p));}
static void put(byte b){
    byte ready;
    do{__asm__ volatile("inb %w1,%0":"=a"(ready):"d"(0x3fd));}while(!(ready&32));
    out(0x3f8,b);
}
static void number(u32 x){
    byte buf[10]; int n=0;
    do{buf[n++]='0'+x%10; x/=10;}while(x);
    while(n) put(buf[--n]);
    put(' ');
}
static inline u64 ticks(void){
    u32 a,b;
    __asm__ volatile("lfence; rdtsc; lfence":"=a"(a),"=d"(b)::"memory");
    return ((u64)b<<32)|a;
}
static u32 guard(int i){return (0x9e3779b9u*(i+SEED))^(SEED<<10);}
