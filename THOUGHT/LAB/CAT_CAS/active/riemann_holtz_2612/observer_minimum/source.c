/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B source.py --verify
All observations use the same source. No positional reset interface.
*/
typedef unsigned int U;
typedef unsigned char B;
extern U sense(U prefix,U suffix);
extern void log_stage(U size,U word,U detail);
extern U command_at(U stream,U step);
extern void publish(U bit);
#define FN __attribute__((noinline,noclone))
#define INLINE static inline __attribute__((always_inline))
#define MAX 7
// Low two bits first. A high marker 1 terminates each word.
U access_word[MAX] __attribute__((aligned(4)));
U question[MAX] __attribute__((aligned(4)));
B branch[MAX] __attribute__((aligned(1)));
B edge[4*MAX] __attribute__((aligned(1)));
INLINE U join(U p,U q){
    U shift=31-__builtin_clz(p);
    return (p^(1u<<shift))|(q<<shift);
}
// The class at each split is kept on one answer and a new leaf
// installed on the other. Later tests need only visit that leaf.
INLINE U classify(U p,U n){
    U k=0;
    for(U j=1;j<n;j++)
        if((branch[j]&7)==k && sense(p,question[j])==(U)(branch[j]>>3)) k=j;
    return k;
}
INLINE U separator(U x,U y){
    for(;;){
        if(x<y){U t=x;x=y;y=t;}
        if((branch[x]&7)==y) return x;
        x=branch[x]&7;
    }
}
// mode 0 ascending, 1 descending, 2 constant words first,
// 3 newest representative first and favor the revealing action.
static FN U ordered(U idx,U top,U policy){
    U mode=policy&3,preference=policy>>2;
    if(mode==1) return 2*top-1-idx;
    U stride=(top-1)/3;
    if(mode==2 && top>4){
        if(idx<4) return top+idx*stride;
        U z=idx-4;
        return top+1+z+z/(stride-1);
    }
    return top+(idx^(preference*stride));
}
static FN U first(U mode){
    U bit=sense(1,1);
    branch[0]=bit;
    for(U top=4;top<=4096;top*=4)
        for(U idx=0;idx<top;idx++){
            U w=ordered(idx,top,mode);
            if(sense(w,1)!=bit) return w;
        }
    return 0;
}
// A depth-d discrepancy proves the first edge is wrong when
// followed by the remaining d-1 actions and the separating test.
static FN U challenge(U n,U mode,U preference){
    for(U top=16;top<=(1u<<(2*(8-n)));top*=4)
        for(U row=0;row<n;row++){
            U i=mode?n-1-row:row;
            for(U idx=0;idx<top;idx++){
                U w=ordered(idx,top,mode|(preference<<2));
                U e=4*i+(w&3),k=edge[e];
                if(access_word[k]==join(access_word[i],4+(w&3))) continue;
                for(U t=w>>2;t>1;t>>=2) k=edge[k*4+(t&3)];
                U actual=classify(join(access_word[i],w),n);
                if(actual!=k){
                    U s=separator(actual,k);
                    return (w<<8)|(s<<5)|e;
                }
            }
        }
    return 0;
}
static FN void update(U n){
    U last=n-1;
    if(n>2){
        for(U i=0;i<last*4;i++)
            if(edge[i]==(branch[last]&7) &&
               sense(join(access_word[i/4],4+i%4),question[last])==(U)(branch[last]>>3))
                edge[i]=last;
    }
    for(U i=n==2?0:last*4;i<4*n;i++)
        edge[i]=classify(join(access_word[i/4],4+i%4),n);
}
U train(U mode){
    for(U i=0;i<MAX;i++) access_word[i]=question[i]=branch[i]=0;
    for(U i=0;i<4*MAX;i++) edge[i]=0;
    access_word[0]=1;
    U p=first(mode),n=1,preference=0;
    log_stage(n,p,0);
    if(p){
        access_word[1]=p;
        question[1]=1;
        branch[1]=(1-branch[0])<<3;
        n=2;
        if(mode==3) preference=p&3;
        for(;;){
            update(n);
            U result=challenge(n,mode,preference);
            U e=result&31,w=result>>8;
            log_stage(n,w,result&255);
            if(!result) break;
            U s=(result>>5)&7;
            if(n>=MAX) return 0;
            U q=join(w>>2,question[s]);
            U a=join(access_word[e/4],4+e%4);
            access_word[n]=a;
            question[n]=q;
            branch[n]=edge[e]|(sense(a,q)<<3);
            if(mode==3) preference=e%4;
            n++;
        }
    }
    // Reuse branch for the final output map and retire the tests.
    for(U i=MAX;i-->0;){
        U k=i;
        while(k>1) k=branch[k]&7;
        branch[i]=i<n?(branch[0]^k):0;
        access_word[i]=question[i]=0;
    }
    return n;
}
void predict(void){
    for(U j=0;j<17;j++){
        U k=0;
        publish(branch[k]);
        for(U t=0;t<64;t++){
            k=edge[k*4+command_at(j,t)];
            publish(branch[k]);
        }
    }
}
