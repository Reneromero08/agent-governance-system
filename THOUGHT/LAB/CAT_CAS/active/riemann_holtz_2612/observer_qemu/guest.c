/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B run.py --verify
*/
typedef unsigned char byte;
typedef unsigned int u32;
typedef unsigned long long u64;
enum { Q=786432, E=Q/4, N=2304 };
static volatile u32 *const tape=(volatile u32*)0x200000;
static volatile byte input[N], output[N];
static volatile int errors[N], pilot_errors[N], drift[N];
static u32 state=SEED;
static u32 random32(void){
    state ^= state<<13; state ^= state>>17; state ^= state<<5;
    return state;
}
static void setup(void){
    for(int base=0;base<N;base+=256){
        int kind=(base/256)%3;
        u32 k=random32()|1, b=random32();
        for(int i=0;i<256;i++){
            int j=base+i;
            input[j]=k*i+b;
            drift[j]=base/768-1;
            errors[j]=kind==2 ? (int)(random32()%(2*E+1))-E : (2*kind-1)*E;
            pilot_errors[j]=kind==2 ? (int)(random32()%(2*E+1))-E : (2*kind-1)*E;
        }
    }
}
static inline int g(int t){
    return t<=32 ? 262144-384*t*t+6*t*t*t : 2*(64-t)*(64-t)*(64-t);
}
static inline int bit(int x,int i){return (x>>i)&1;}
static inline int pilot(int last,int delta,int noise){
    int v=3*last*g(21+delta)+noise;
    return (2*v<3*last*(g(21)+g(22))) - (2*v>3*last*(g(20)+g(21)));
}
static inline int centers(int x,int s,int delta,int noise,int uniform){
    int y=0, step=delta<0 ? -1 : 1;
    int main=g(delta*step), side=2*delta*step;
    // A center displaced by one grid unit sees a small adjacent tail.
    int neighbor=step<0 ? (x<<1) : (x>>1);
    for(int i=0;i<8;i++){
        int l=s+i;
        int v=(2+bit(x,i))*l*main+noise;
        if((unsigned)(i+step)<8) v+=(2+bit(neighbor,i))*(l+step)*side;
        int decision=uniform ? (v-2*l*g(0)+Q)/(4*Q) : v>=5*l*g(0)/2;
        y|=decision<<i;
    }
    return y;
}
static inline int pairs(int x,int s,int t,int noise,int uniform){
    int y=0, left=g(t), right=g(64-t);
    for(int i=0;i<8;i+=2){
        int l=s+i, a=l*g(28), b=(l+1)*g(36), ref=2*(a+b);
        int v=(2+bit(x,i))*l*left+(2+bit(x,i+1))*(l+1)*right+noise;
        int hi,lo;
        if(uniform){
            int bin=s==10 ? Q/16 : Q/8;
            int code=(v-ref+Q)/bin;
            hi=code>(b+Q+E)/bin;
            lo=code>((hi?a:0)+Q+E)/bin;
        }else{
            hi=v>=ref+(a+b)/2;
            lo=v>=ref+b/2+hi*a;
        }
        y|=(hi+2*lo)<<i;
    }
    return y;
}
enum { DIRECT, PAIR, ADC_DIRECT, ADC_PAIR, COPY, UNCORRECTED };
#define ROUTINE __attribute__((noinline,noclone))
static inline __attribute__((always_inline)) void sweep(int arm,int s,int period){
    for(int j=0;j<N;j+=period){
        int delta=drift[j];
        int estimate=(arm==PAIR||arm==ADC_PAIR) ? pilot(s+7,delta,pilot_errors[j]) : 0;
        for(int i=j;i<j+period;i++){
            int x=input[i];
            if(arm==COPY) output[i]=x;
            else if(arm==DIRECT||arm==ADC_DIRECT)
                output[i]=centers(x,s,delta,errors[i],arm==ADC_DIRECT);
            else output[i]=pairs(x,s,28+delta-estimate,errors[i],arm==ADC_PAIR);
        }
    }
}
#define MAKE(name,id) static ROUTINE void name(int s,int p){sweep(id,s,p);}
MAKE(direct,DIRECT)
MAKE(pair,PAIR)
MAKE(adirect,ADC_DIRECT)
MAKE(apair,ADC_PAIR)
static ROUTINE void copy(int s,int p){
    (void)s; (void)p;
    for(int i=0;i<N;i++) output[i]=input[i];
}
MAKE(uncorrected,UNCORRECTED)
static void (*const run[])(int,int)={direct,pair,adirect,apair,copy,uncorrected};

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
void guest(void){
    out(0x3fb,3); setup();
    for(int s=10;s<=11;s++) for(int p=1;p<=64;p*=64){
        for(int k=0;k<6;k++){
            int arm=SEED%2 ? k : 5-k;
            u64 sum=0;
            int bad=0, altered=0;
            for(int i=0;i<1024;i++) tape[i]=guard(i);
            for(int r=0;r<32;r++){
                u64 start=ticks();
                run[arm](s,p);
                sum+=ticks()-start;
                for(int i=0;i<N;i++) bad+=input[i]!=output[i];
            }
            for(int i=0;i<1024;i++){
                altered+=tape[i]!=guard(i);
                tape[i]=~guard(i);
            }
            run[arm](s,p);
            int control=0;
            for(int i=0;i<N;i++) control+=input[i]!=output[i];
            for(int i=0;i<1024;i++) altered+=tape[i]!=~guard(i);
            number(s); number(p); number(arm); number(sum>>32); number(sum);
            number(bad); number(control); number(altered); put(10);
        }
    }
    put('P');put('A');put('S');put('S');put(10);out(0xf4,0);
    for(;;)__asm__ volatile("hlt");
}
