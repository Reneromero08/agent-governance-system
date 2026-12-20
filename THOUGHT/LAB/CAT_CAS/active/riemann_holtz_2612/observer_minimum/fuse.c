/*
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fuse.py --verify
*/
#include "serial.h"
typedef unsigned short word;
enum {ARITH,LOOKUP,UNROLLED,INDEPENDENT,SPLIT,FULL_XOR,TABLE_XOR,FULL_ADD,TABLE_ADD,NA};
enum {MAXN=4096};
#define INLINE static inline __attribute__((always_inline))
#define ROUTINE __attribute__((noinline,noclone))
#define D (*(volatile byte *)0x200000)
static word src[MAXN],backup[MAXN],dst[MAXN],truth[MAXN];
static const word table[256]={
#include "fuse_table.inc"
};
byte kernel_stack[352] __attribute__((aligned(16)));

// The second XOR both restores the byte and supplies the second masked input.
// Only the masked disturbed intermediate survives across the second toggle.
INLINE byte masked(byte a,byte b,int omit){
    byte y,v;
    __asm__ volatile("xorb %1,%0":"+m"(D):"q"(a):"cc");
    y=D;
    __asm__ volatile("andb %1,%0":"+q"(y):"q"(b):"cc");
    if(!omit) __asm__ volatile("xorb %1,%0":"+m"(D):"q"(a):"cc");
    v=D & b;
    return y^v;
}
// d is a charged clean snapshot. z is written and reloaded from the tape.
// AT&T XADD source z receives old d; destination d receives their sum.
INLINE byte exchange(byte a,byte b,int split){
    byte d=D,z=a,correction=a & ~b;
    __asm__ volatile("subb %1,%0; subb %2,%0":"+&q"(z):"q"(d),"q"(correction):"cc");
    D=z;
    z=D;
    if(split){
        byte saved=d;
        __asm__ volatile("addb %1,%0":"+q"(d):"q"(z):"cc");
        D=saved;
    }else{
        __asm__ volatile("xaddb %1,%0":"+&q"(d),"+&q"(z)::"cc");
        D=z;
    }
    return d;
}
INLINE byte gate(byte a,byte b,int arm){
    if(arm==FULL_XOR || arm==TABLE_XOR) return masked(a,b,0);
    if(arm==FULL_ADD || arm==TABLE_ADD || arm==SPLIT) return exchange(a,b,arm==SPLIT);
    if(arm==INDEPENDENT){
        __asm__ volatile("xorb %1,%0":"+m"(D):"q"(a):"cc");
        __asm__ volatile("xorb %1,%0":"+m"(D):"q"(a):"cc");
    }
    return a&b;
}
INLINE word tree(word input,int arm){
    byte x=gate(input,input>>8,arm);
    if(arm==LOOKUP || arm==UNROLLED || arm==TABLE_XOR || arm==TABLE_ADD) return table[x];
    byte y=gate(x,x>>1,arm)&0x55;
    byte z=gate(y,y>>2,arm)&0x11;
    byte root=gate(z,z>>4,arm)&1;
    return x|((word)(y|(z<<1)|(root<<3))<<8);
}
typedef void (*Method)(int,int,int);
extern void invoke(Method,int,int,int);
INLINE void kernel(int n,int chain,int arm){
    word previous=0;
    if(chain){
        for(int i=0;i<n;i++){
            previous=tree(src[i]^previous,arm);
            dst[i]=previous;
        }
    }else if(arm==UNROLLED){
        for(int i=0;i<n;i+=8){
            #pragma GCC unroll 8
            for(int j=0;j<8;j++) dst[i+j]=tree(src[i+j],arm);
        }
    }else for(int i=0;i<n;i++) dst[i]=tree(src[i],arm);
}
#define METHOD(name,mode) static ROUTINE void name(int n,int chain,int unused){(void)unused;kernel(n,chain,mode);}
METHOD(arithmetic,ARITH)
METHOD(lookup,LOOKUP)
METHOD(unrolled,UNROLLED)
METHOD(independent,INDEPENDENT)
METHOD(split,SPLIT)
METHOD(full_xor,FULL_XOR)
METHOD(table_xor,TABLE_XOR)
METHOD(full_add,FULL_ADD)
METHOD(table_add,TABLE_ADD)
static const Method arms[NA]={arithmetic,lookup,unrolled,independent,split,full_xor,table_xor,full_add,table_add};

static ROUTINE u64 execute(int arm,int n,int chain){
    u64 start=ticks();
    for(int i=64;i<288;i++) kernel_stack[i]=0;
    invoke(arms[arm],n,chain,0);
    return ticks()-start;
}
// Direct leaf predicates, independent of the measured reduction order.
static word reference(word in){
    word result=0;
    for(int width=1;width<=8;width*=2)
        for(int j=0;j<8;j+=width){
            int ones=1;
            for(int k=j;k<j+width;k++){
                if(!(in&(1u<<k)) || !(in&(256u<<k))) ones=0;
            }
            int place=width==1?j:8+j+width/2-1;
            result|=ones<<place;
        }
    return result;
}
static void wide(u64 x){number(x>>32);number(x);}
static ROUTINE void exhaustive(void){
    u32 cases=0,lost=0,dirty=0,changed=0,wrong=0;
    for(int a=0;a<256;a++) for(int b=0;b<256;b++){
        byte expected=a&b;
        for(int start=0;start<256;start++){
            D=start;
            byte x=masked(a,b,0);
            wrong+=(x!=expected || D!=start);
            D=start;
            byte y=exchange(a,b,0);
            wrong+=(y!=expected || D!=start);
            D=start;
            byte z=exchange(a,b,1);
            wrong+=(z!=expected || D!=start);
            D=start;
            byte miss=masked(a,b,1);
            wrong+=(miss!=0 || D!=(start^a));
            lost+=miss!=expected;
            dirty+=D!=start;
            changed+=((byte)(a-start-(a&~b)))!=start;
            cases++;
        }
    }
    number(cases);number(lost);number(dirty);number(changed);number(wrong);put(10);
    if(wrong) out(0xf4,2);
}
static ROUTINE void validate_tree(void){
    // Every pair of leaf bytes, with tape values varied across inputs.
    for(int k=0;k<65536;k++){
        word expected=reference(k);
        for(int a=0;a<NA;a++){
            byte initial=(byte)(k+(k>>8)+SEED);
            D=initial;
            word result=tree(k,a);
            if(D!=initial || result!=expected) out(0xf4,3);
        }
    }
}
void guest(void){
    out(0x3fb,3);
    put('O');put('K');put(10);
    exhaustive();
    validate_tree();
    for(int j=0;j<64;j++) kernel_stack[j]=kernel_stack[j+288]=(byte)(SEED+j);
    for(int n=64;n<=MAXN;n*=64) for(int chain=0;chain<2;chain++) for(int dense=0;dense<2;dense++){
        int jobs=n==64?128:16;
        state=SEED+n*17+chain*89+dense*127;
        u64 elapsed[NA]={0};
        u32 hash=2166136261u,errors=0,noise=0,altered=0;
        for(int job=0;job<jobs;job++){
            word last=0;
            for(int i=0;i<n;i++){
                word input=random32();
                if(dense){input|=random32();input|=random32();}
                src[i]=backup[i]=input;
                last=reference(chain?input^last:input);
                truth[i]=last;
                hash=(hash^last)*16777619u;
            }
            byte start=random32();
            for(int c=0;c<2;c++){
                int ctrl=c^((job+SEED)&1);
                byte initial=start^(ctrl?255:0);
                for(int i=0;i<1024;i++) tape[i]=guard(i)^job^(ctrl?~0u:0u);
                D=initial;
                for(int k=0;k<NA;k++){
                    int a=(k*(SEED%2?1:NA-1)+job+SEED+c)%NA;
                    for(int i=0;i<n;i++) dst[i]=65535;
                    u64 ticks_used=execute(a,n,chain);
                    if(!ctrl) elapsed[a]+=ticks_used;
                    for(int i=0;i<n;i++){
                        if(ctrl) noise+=dst[i]!=truth[i];
                        else errors+=dst[i]!=truth[i];
                        altered+=src[i]!=backup[i];
                    }
                    for(int i=0;i<1024;i++){
                        u32 want=guard(i)^job^(ctrl?~0u:0u);
                        if(!i) want=(want&~255u)|initial;
                        altered+=tape[i]!=want;
                    }
                    for(int i=0;i<64;i++)
                        altered+=kernel_stack[i]!=(byte)(SEED+i) || kernel_stack[i+288]!=(byte)(SEED+i);
                }
            }
        }
        number(n);number(chain);number(dense);number(jobs);
        for(int a=0;a<NA;a++) wide(elapsed[a]);
        number(hash);number(errors);number(noise);number(altered);put(10);
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
