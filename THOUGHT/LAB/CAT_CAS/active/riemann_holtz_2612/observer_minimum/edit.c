/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B edit.py --verify
*/
#include "edit.h"
#if TRACK
#define ADD(i,n) (costs[i]+=(n))
#else
#define ADD(i,n) ((void)0)
#endif
#define INLINE static inline __attribute__((always_inline))
#define FN static __attribute__((noinline,noclone))
// The translation unit uses GPRs only except the two explicit SIMD registers.
INLINE U matches(const B *a,U c){
    U lo,hi;
    __asm__ volatile(
        "movd %2,%%xmm0; pshufd $0,%%xmm0,%%xmm0;"
        "movdqu (%3),%%xmm1; pcmpeqb %%xmm0,%%xmm1; pmovmskb %%xmm1,%0;"
        "movdqu 16(%3),%%xmm1; pcmpeqb %%xmm0,%%xmm1; pmovmskb %%xmm1,%1"
        :"=&r"(lo),"=r"(hi):"r"(c*0x01010101u),"r"(a):"memory");
    return lo|(hi<<16);
}
INLINE U ones(U x){
    x-=(x>>1)&0x55555555u;
    x=(x&0x33333333u)+((x>>2)&0x33333333u);
    return (((x+(x>>4))&0x0f0f0f0fu)*0x01010101u)>>24;
}
#define ADVANCE(s,h,k) do { \
    if((k)==0) (s)=((s)+((s)&(h)))|((s)&~(h)); \
    else if((k)==2) { __typeof__(s) x=(s)|(h); (s)=x&~(x-(((s)<<1)|1)); } \
    else if((k)==3) { __typeof__(s) x=(s)|(h); (s)=x&((s)+(s)-x); } \
    else (s)&=~(h); \
} while(0)
INLINE U packed(const B *a,U n,const B *b,U m,U k){
    if(!m || !n) return m+n;
    // Orient by total number of 32-lane comparisons. All loads fit
    // inside the slots even after trimming. Slack only affects higher bits.
    if(n*(1+(m>32))<m*(1+(n>32))){
        const B *tmp=a;a=b;b=tmp;
        U z=n;n=m;m=z;
    }
    ADD(0,m);
    ADD(1,m*(n>32?64:32));
    U score;
    if(n<=32){
        U s=(k==0 || k==7)?~0u:0;
        for(U j=0;j<m;j++){
            U h=matches(a,b[j]);
            ADVANCE(s,h,k);
        }
        if(k==0 || k==7) s=~s;
        score=ones(s&(~0u>>(32-n)));
    }else{
        D s=(k==0 || k==7)?~0ull:0;
        for(U j=0;j<m;j++){
            U lo=matches(a,b[j]);
            D h=lo|((D)matches(a+32,b[j])<<32);
            ADVANCE(s,h,k);
        }
        if(k==0 || k==7) s=~s;
        score=ones((U)s)+ones((s>>32)&(~0u>>(64-n)));
    }
    return n+m-2*score;
}
FN U row(const Input *p){
    B r[65];
    U n=p->n,m=p->m;
    for(U i=0;i<=n;i++) r[i]=0;
    for(U j=0;j<m;j++){
        U prev=0;
        for(U i=1;i<=n;i++){
            U t=r[i];
            r[i]=p->a[i-1]==p->b[j]?prev+1:t>r[i-1]?t:r[i-1];
            prev=t;
            ADD(2,1);
        }
    }
    U d=m+n-2*r[n];
    for(U i=0;i<=n;i++) ((volatile B*)r)[i]=0;
    return d;
}
// Eight edit layers. After that, do a full packed comparison on the core.
FN U path(const B *a,const B *b,U lens){
    int n=lens>>8,m=lens&255;
    if(n-m>8 || m-n>8) return 129;
    B f[19];
    f[10]=0;
    U out=129;
    for(int d=0;d<=8;d++){
        for(int k=-d;k<=d;k+=2){
            ADD(4,1);
            int i=k+9;
            int x=(k==-d || (k!=d && f[i-1]<f[i+1]))?f[i+1]:f[i-1]+1;
            int y=x-k;
            while(x<n && y<m){
                ADD(5,1);
                if(a[x]!=b[y]) break;
                x++;y++;
            }
            f[i]=x;
            if(x==n && y==m){out=d;goto done;}
        }
    }
done:
    for(U i=0;i<19;i++) ((volatile B*)f)[i]=0;
    return out;
}
U solve(U mode,const Input *p){
    if(mode==1) return row(p);
    const B *a=p->a,*b=p->b;
    U n=p->n,m=p->m;
    if(mode>=4 && mode<=6){
        while(n && m){
            ADD(3,1);
            if(*a!=*b) break;
            a++;b++;n--;m--;
        }
        while(n && m){
            ADD(3,1);
            if(a[n-1]!=b[m-1]) break;
            n--;m--;
        }
        if(!m || !n) return m+n;
        if(mode==6){
            U d=path(a,b,(n<<8)|m);
            if(d!=129) return d;
            ADD(6,1);
        }
        mode=mode==4?0:3;
    }
    if(mode==0) return packed(a,n,b,m,0);
    if(mode==2) return packed(a,n,b,m,2);
    if(mode==3) return packed(a,n,b,m,3);
    return packed(a,n,b,m,7);
}
