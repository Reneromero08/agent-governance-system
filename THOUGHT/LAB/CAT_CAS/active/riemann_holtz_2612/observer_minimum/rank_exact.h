// Exact colex ordinal, identical to boundary_minimum.py for the same order.
// 64 limbs for the code and one temporary carry limb for small products.
static void small(Big *a,u32 v){
    for(int i=0;i<65;i++) a->w[i]=i?0:v;
}
static ROUTINE int cmp(const Big *a,const Big *b){
    for(int i=64;i>=0;i--) if(a->w[i]!=b->w[i]) return a->w[i]>b->w[i]?1:-1;
    return 0;
}
static ROUTINE void add(Big *a,const Big *b){
    u64 v=0;
    for(int i=0;i<65;i++){
        v+=(u64)a->w[i]+b->w[i];a->w[i]=v;v>>=32;
    }
}
static ROUTINE void sub(Big *a,const Big *b){
    u32 borrow=0;
    for(int i=0;i<65;i++){
        u64 v=(u64)a->w[i]-b->w[i]-borrow;
        a->w[i]=v;borrow=v>>63;
    }
}
static ROUTINE void scale(Big *a,u32 x,u32 y){
    u64 v=0;int end=64;
    while(end && !a->w[end]) end--;
    for(int i=0;i<=end;i++){
        v+=(u64)a->w[i]*x;a->w[i]=v;v>>=32;
    }
    if(v){
        if(end==64) out(0xf4,4);
        a->w[++end]=v;
    }
    u32 r=0;
    for(int i=end;i>=0;i--) a->w[i]=divide(((u64)r<<32)|a->w[i],y,&r);
    if(r) out(0xf4,5);
}
static ROUTINE void times_choose(Big *v,int n,int k){
    if(n<k){small(v,0);return;}
    if(n-k<k) k=n-k;
    for(int i=1;i<=k;i++) scale(v,n-k+i,i);
}
static void choose(Big *v,int n,int k){small(v,1);times_choose(v,n,k);}
static ROUTINE void split(Big *r,const Big *base,Big *quot){
    Big *rem=&wk.u;
    small(quot,0);small(rem,0);
    for(int bit=2047;bit>=0;bit--){
        u32 v=(r->w[bit/32]>>(bit%32))&1;
        for(int i=0;i<65;i++){
            u32 t=rem->w[i];
            rem->w[i]=t*2+v;v=t>>31;
        }
        if(cmp(rem,base)>=0){
            sub(rem,base);
            quot->w[bit/32]|=1u<<(bit%32);
        }
    }
    *r=*rem;
}
static ROUTINE int offset(Big *r,int a,int wanted){
    int b=2048-a;
    Big *v=&wk.t;
    choose(v,b+K,K);
    for(int i=0;i<=K;i++){
        if(wanted<0){
            if(cmp(r,v)<0) return i;
            sub(r,v);
        }else{
            if(i==wanted) return i;
            add(r,v);
        }
        scale(v,(K-i)*(K-i)*(a-i),(i+1)*(i+1)*(b+K-i));
    }
    out(0xf4,6);return 0;
}
static ROUTINE void build(int a){
    Big *r=&wk.a,*loss=&wk.b,*gain=&wk.c,*v=&wk.t;
    int q=0,x=0,y=0;
    for(int j=0;j<K;j++){
        int d=wk.d[j];
        if(d<0){
            q++;x-=d;
            choose(v,j,q);add(r,v);
            choose(v,x-1,q);add(loss,v);
        }else{
            y+=d;
            choose(v,y+j-q,j-q+1);add(gain,v);
        }
    }
    times_choose(r,a,q);add(r,loss);
    times_choose(r,2048-a+K-q,K-q);add(r,gain);
    offset(r,a,q);
    if(r->w[64]) out(0xf4,7);
    for(int i=0;i<64;i++) mem.a.word[i]=r->w[i];
}
static ROUTINE void subset(Big *r,int n,int k){
    if(!k) return;
    Big *v=&wk.t;
    n--;
    choose(v,n,k);
    while(k){
        if(cmp(r,v)>=0){
            sub(r,v);wk.ids[k-1]=n;
            if(n>=k) scale(v,k,n);
            k--;
        }else scale(v,n-k,n);
        n--;
    }
}
static ROUTINE void unpack(int a){
    Big *g=&wk.a,*l=&wk.b,*z=&wk.c,*v=&wk.t;
    for(int i=0;i<64;i++) g->w[i]=mem.a.word[i];
    int q=offset(g,a,-1);
    choose(v,2048-a+K-q,K-q);split(g,v,l);
    choose(v,a,q);split(l,v,z);
    subset(z,K,q);
    for(int i=0;i<q;i++) wk.d[wk.ids[i]]=-1;
    subset(l,a,q);
    int u=0,prev=-1;
    for(int i=0;i<K;i++) if(wk.d[i]<0){
        int x=wk.ids[u++];wk.d[i]=prev-x;prev=x;
    }
    subset(g,2048-a+K-q,K-q);
    u=0;prev=-1;
    for(int i=0;i<K;i++) if(!wk.d[i]){
        int x=wk.ids[u++];wk.d[i]=x-prev-1;prev=x;
    }
}
static ROUTINE void rank_exact(Port *p,int count,int mode){
    (void)mode;
    int a=0;
    for(int i=0;i<M;i++){
        int x=get(p,i),j=pos(i);
        a+=x;
        if(j<K) wk.d[j]=get(p,M+i)-x;
    }
    build(a);
    wipe();
    mark(p,1);
    unpack(a);
    for(int r=0;r<count;r++){
        int x=0,y=a;
        dst[r*(H+1)]=a;
        for(int t=0;t<H;t++){
            int d=moves[r*H+t],e=x-(d<0);
            int diff=wk.d[pos(e&(M-1))];
            y+=d*(e<0?-diff:diff);
            x+=d;
            dst[r*(H+1)+t+1]=y;
        }
    }
}
