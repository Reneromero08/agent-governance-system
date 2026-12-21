/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B silence.py --verify
The only solver ports return a lamp bit, a latched bit or an equality bit.
*/
typedef unsigned U;
typedef unsigned char B;
extern U terminal(U),latched(U),early(U),hold(U),same(U);
extern void release_ref(void);
static U paths[16] __attribute__((aligned(4)));
static B order[16] __attribute__((aligned(1)));

static __attribute__((noinline,noclone)) U sweep(U method){
    // First action in the low two bits, marker above the last action.
    if(method<2){
        for(U i=0;i<=6;i++){
            U base=1u<<(2*(method?6-i:i));
            for(U w=base;w<2*base;w++) if(terminal(w)) return 1;
        }
    }else if(method==2){
        for(U w=4096;w<8192;w++) if(latched(w)) return 1;
    }else{
        for(U w=4096;w<8192;w++) if(early(w)) return 1;
    }
    return 0;
}

U solve(U method){
    if(method<4) return sweep(method);
    U result=0,n=1;
    paths[0]=1;order[0]=0;
    if(terminal(1)){result=1;goto done;}
    for(U i=0;i<n;i++){
        U p=paths[i];
        if(p>=4096) break; // breadth first, all remaining depths >= 6
        U marker=1u<<(31-__builtin_clz(p));
        for(U a=0;a<4;a++){
            U w=(p-marker)+marker*(4+a);
            if(hold(w)){result=1;goto done;}
            if(w>=4096) continue;
            U j=0;
            for(;j<n;j++){
                U ix=method==4?j:method==5?n-1-j:order[j];
                if(same(paths[ix])){
                    if(method==6){
                        for(U k=j;k;k--) order[k]=order[k-1];
                        order[0]=ix;
                    }
                    break;
                }
            }
            if(j<n) continue;
            if(n==16){result=sweep(3);goto done;}
            paths[n]=w;
            order[n]=n;
            n++;
        }
    }
done:
    release_ref();
    for(U i=0;i<n;i++){paths[i]=0;order[i]=0;}
    return result;
}
