// Exact subset decisions in distance order. Code bits follow the 9-bit q.
enum {HALF=1u<<30,QUARTER=1u<<29};
typedef struct {u32 low,high,v;int bit,neg,loss,gain,j;} Model;
INLINE void emit(Model *s,int b){
    if(s->bit>=2048) out(0xf4,3);
    buf[s->bit>>3]|=b<<(s->bit&7);
    s->bit++;
}
INLINE int take(Model *s){
    int i=s->bit++;
    return i<2048?(buf[i>>3]>>(i&7))&1:0;
}
INLINE void flushbit(Model *s,int b){
    emit(s,b);
    while(s->v){emit(s,1-b);s->v--;}
}
INLINE int decision(Model *s,int hits,int n,int bit,int writing){
    if(!hits || hits==n) return hits!=0;
    u32 rem,split=s->low+divide((u64)(s->high-s->low+1)*hits,n,&rem);
    if(!writing) bit=s->v<split;
    if(bit) s->high=split-1; else s->low=split;
    for(;;){
        u32 base;
        if(s->high<HALF) base=0;
        else if(s->low>=HALF) base=HALF;
        else if(s->low>=QUARTER && s->high<3*QUARTER) base=QUARTER;
        else break;
        if(writing){
            if(base==QUARTER) s->v++;
            else flushbit(s,base==HALF);
        }else s->v=((s->v-base)<<1)|take(s);
        s->low=(s->low-base)<<1;
        s->high=((s->high-base)<<1)|1;
    }
    return bit;
}
INLINE void start_model(Model *s,int a,int q,int writing){
    *s=(Model){0,2u*HALF-1,0,9,q,a,2048-a+K-q,0};
    if(!writing) for(int i=0;i<31;i++) s->v=(s->v<<1)|take(s);
}
INLINE int symbol(Model *s,int v,int writing){
    int left=K-s->j++;
    int neg=decision(s,s->neg,left,v<0,writing);
    int *space=neg?&s->loss:&s->gain;
    int need=neg?s->neg:left-s->neg;
    int gap=0;
    while(!decision(s,need,(*space)--,gap==(neg?-v-1:v),writing)) gap++;
    s->neg-=neg;
    return neg?-gap-1:gap;
}
static ROUTINE void write_symbol(Model *s,int v){symbol(s,v,1);}
static ROUTINE int read_symbol(Model *s){return symbol(s,0,0);}
static ROUTINE void stream(Port *p,int count,int mode){
    (void)mode;
    int a=0,q=0;
    for(int i=0;i<M;i++){
        int x=get(p,i);
        a+=x;
        if(pos(i)<K) q+=get(p,i+M)<x;
    }
    buf[0]=q;buf[1]=q>>8;
    Model s;
    start_model(&s,a,q,1);
    for(int j=0;j<K;j++){
        int i=edge(j),x=get(p,i);
        write_symbol(&s,get(p,M+i)-x);
    }
    flushbit(&s,1);
    mark(p,1);
    int cached=-1,diff=0;
    s.j=K;
    for(int r=0;r<count;r++){
        int x=0,y=a;
        dst[r*(H+1)]=a;
        for(int t=0;t<H;t++){
            int d=moves[r*H+t],e=x-(d<0),j=pos(e&(M-1));
            if(j!=cached){
                if(s.j>j) start_model(&s,a,buf[0]+((buf[1]&1)<<8),0);
                while(s.j<=j) diff=read_symbol(&s);
                cached=j;
            }
            y+=d*(e<0?-diff:diff);
            x+=d;
            dst[r*(H+1)+t+1]=y;
        }
    }
}
