/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B discover.py --verify
The complete learner. No handles expose destination identities.
*/
typedef unsigned char byte;
extern unsigned probe(unsigned slot,unsigned test);
extern unsigned command_at(unsigned handle,unsigned time);
extern void publish(unsigned bit);
enum { N=17, SLOTS=5*N };
byte label[SLOTS] __attribute__((aligned(1)));
byte parent[N] __attribute__((aligned(1)));
byte test[N] __attribute__((aligned(1)));

// Tests are linked words. Entry 1 is the empty word.
// A new class keeps the index of the class it split from.
// Undo splits in reverse until finding the last common leaf.
static inline unsigned separator(unsigned x,unsigned y){
    for(;;){
        if(x<y){unsigned v=x;x=y;y=v;}
        if(parent[x]==y) return x;
        x=parent[x];
    }
}

// Find equal labels whose successors disagree. The new question
// prepends this action to the older question that proved disagreement.
static __attribute__((noinline,noclone)) unsigned collision(void){
    for(unsigned i=0;i<SLOTS;i+=5)
        for(unsigned j=0;j<i;j+=5) if(label[i]==label[j])
            for(unsigned a=0;a<4;a++){
                unsigned x=label[i+1+a],y=label[j+1+a];
                if(x!=y) return (label[i]<<8)|(separator(x,y)<<2)|a;
            }
    return 0;
}

unsigned learn(unsigned local){
    for(unsigned k=0;k<N;k++) parent[k]=test[k]=0;
    for(unsigned i=0;i<SLOTS;i++) label[i]=probe(i,0);
    unsigned n=2;
    for(;;){
        unsigned c=collision();
        if(!c) return n;
        unsigned old=n,pos=0,neg=0;
        for(unsigned i=0;i<SLOTS;i++){
            unsigned k=label[i];
            if(local && k!=(c>>8)) continue;
            if(probe(i,c&255)){
                label[i]|=32;
                pos|=1u<<k;
            }else neg|=1u<<k;
        }
        // Only handles with both outcomes split. Under complete
        // coverage every successor also occurs as a reset state.
        for(unsigned k=0;k<old;k++) if((pos&neg)>>k&1){
            if(n==N) return 0;
            parent[n]=k;
            test[n]=c&255;
            for(unsigned i=0;i<SLOTS;i++) if(label[i]==k+32) label[i]=n;
            n++;
        }
        for(unsigned i=0;i<SLOTS;i++) label[i]&=31;
        if(n==old) return 0;
    }
}

// Overwrite all separators and ancestry. Their storage now holds
// just the output and a representative row per predictive class.
void compile_model(void){
    for(unsigned k=N;k-->0;){
        unsigned p=k;
        while(p>1) p=parent[p];
        test[k]=p;
        parent[k]=0;
    }
    for(unsigned i=0;i<SLOTS;i+=5) parent[label[i]]=i;
    for(unsigned i=0;i<SLOTS;i+=5) if(parent[label[i]]!=i)
        for(unsigned a=1;a<=4;a++) label[i+a]=0;
}

void predict(void){
    for(unsigned h=0;h<N;h++){
        unsigned k=label[5*h];
        publish(test[k]);
        for(unsigned t=0;t<64;t++){
            unsigned a=command_at(h,t);
            k=label[parent[k]+1+a];
            publish(test[k]);
        }
    }
}
