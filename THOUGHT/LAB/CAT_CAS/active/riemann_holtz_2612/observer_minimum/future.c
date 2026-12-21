/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B future.py --verify
Paths use a leading one and pairs of action bits, earliest at low end.
*/
typedef unsigned U;
typedef unsigned char B;
extern U terminal(U),hold(U),same(U);
extern void release_ref(void);
#define FN static __attribute__((noinline,noclone)) U
#define INLINE static inline __attribute__((always_inline)) U
static union {
    struct {unsigned short id[16],queue[15]; B group[16];} links;
    U bits[3];
} work;
#define L work.links
INLINE shift(U w){return 31-__builtin_clz(w);}
INLINE join(U p,U w){return p+((w-1)<<shift(p));}
INLINE match(U p,U q,U w){
    U a=terminal(join(p,w));
    return a==terminal(join(q,w));
}
FN sweep(U p,U q,U reverse){
    for(U i=0;i<=5;i++){
        U base=1u<<(2*(reverse?5-i:i));
        for(U w=base;w<2*base;w++) if(!match(p,q,w)) return 0;
    }
    return 1;
}
FN dfs(U p,U q){
    U w=1,base=1;
    for(;;){
        if(base==1024){
            if(!match(p,q,w)) return 0;
        }else{
            U b=hold(join(p,w));
            if(!same(join(q,w))){
                if(b!=terminal(join(q,w))) return 0;
                w+=3*base;
                base*=4;
                continue;
            }
        }
        while(base>1 && w>=base+3*(base/4)){
            base/=4;
            w=base+(w&(base-1));
        }
        if(base==1) return 1;
        w+=base/4;
    }
}
// Queue only the edges joining previously disconnected components.
// Access paths are stored as a side bit and a synchronized suffix.
FN closure(U p,U q){
    U n=0,tail=0;
    for(U h=0;h<=tail;h++){
        U parent=h?L.queue[h-1]:1;
        for(U a=0;a<(h?4u:1u);a++){
            U w=h?join(parent,4+a):1;
            if(w>=1024){
                if(!match(p,q,w)) return 0;
                continue;
            }
            U b=hold(join(p,w));
            if(same(join(q,w))) continue;
            U left=0;
            for(U side=0;side<2;side++){
                if(side && b!=hold(join(q,w))) return 0;
                U j=0;
                for(;j<n;j++){
                    U id=L.id[j];
                    if(same(join((id&1)?q:p,id>>1))) break;
                }
                if(j==n){
                    if(n==16) return 2;
                    L.id[n]=(w<<1)|side;
                    L.group[n]=n;
                    n++;
                }
                U v=L.group[j];
                if(!side) left=v;
                else if(left!=v){
                    for(U i=0;i<n;i++) if(L.group[i]==v) L.group[i]=left;
                    L.queue[tail++]=w;
                }
            }
        }
    }
    return 1;
}
FN diverse(U p,U q){
    U first=terminal(p),mask=0;
    if(first!=terminal(q)) return 0;
    work.bits[0]=first;
    work.bits[1]=work.bits[2]=0;
    for(U d=1,base=1;d<=4;d++,base*=4){
        for(U j=0;j<base;j++){
            U i=(base-1)/3+j;
            U profile=(work.bits[i/32]>>(i%32))&1;
            for(U a=0;a<4;a++){
                U w=base*(4+a)+j;
                U b=terminal(join(p,w));
                if(b!=terminal(join(q,w))) return 0;
                profile|=b<<(a+1);
                if(d<4){
                    U k=i+base*(1+a);
                    work.bits[k/32]|=b<<(k%32);
                }
            }
            mask|=1u<<profile;
        }
        U r=0;
        for(U m=mask;m;m&=m-1) r++;
        if(r>=8-d) return 1;
    }
    for(U w=1024;w<2048;w++) if(!match(p,q,w)) return 0;
    return 1;
}
U solve(U m,U p,U q){
    if(m==1) return match(p,q,1);
    if(m==2 || m==3) return sweep(p,q,m==3);
    if(m==5) return dfs(p,q);
    if(m==0 || m==4){
        hold(p);
        U equal=same(q);
        if(m==0 || equal) return equal;
        return sweep(p,q,0);
    }
    U result=m==6?closure(p,q):diverse(p,q);
    if(result==2) result=sweep(p,q,0);
    for(U i=0;i<(m==6?sizeof(work):sizeof(work.bits));i++)
        ((volatile B*)&work)[i]=0;
    return result;
}
