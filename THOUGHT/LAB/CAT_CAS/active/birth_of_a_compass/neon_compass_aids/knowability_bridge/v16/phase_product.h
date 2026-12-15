/* Symmetric, zero-diagonal pair products. All callers supply distinct
 * input and output storage. Signed right shifts follow the x86 build.
 * Make the low word explicit for accumulations which can exceed INT_MAX. */
#ifndef V16_PHASE_PRODUCT_H
#define V16_PHASE_PRODUCT_H
#if V16_OFFSETS
static uint32_t v16_offset[K2_MAX_N];
#endif

static inline void v16_begin(unsigned n,int32_t *y) {
#if V16_OFFSETS
    for (unsigned i=0;i<n;++i)
        v16_offset[i]=(i*(2U*n-i-1U))/2U;
#endif
    for (unsigned i=0;i<(n*(n-1U))/2U;++i) y[i]=0;
}

static inline unsigned v16_pair(unsigned n,unsigned a,unsigned b) {
    unsigned i=a<b ? a:b, j=a<b ? b:a;
#if V16_OFFSETS
    (void)n;
    unsigned start=v16_offset[i];
#else
    unsigned start=i*(2U*n-i-1U)/2U;
#endif
    return start+(j-i-1U);
}

/* No address is formed for diagonal entries. Conditional stores
 * discard contributions to the unused diagonal of the output. */
static inline void v16_inc(int32_t *y,unsigned pos,int32_t value) {
    y[pos]=(int32_t)((uint32_t)y[pos]+(uint32_t)value);
}

#if !V16_KEEP_PLAIN
static inline int32_t v16_shift5(int32_t w,int32_t v) {
    return (int32_t)((uint32_t)w*(uint32_t)v)>>5;
}
static inline void v16_both(unsigned n,const int32_t *x,int32_t *y,int32_t w,
                            unsigned a,unsigned b,unsigned c,unsigned d) {
    if (a==b || c==d) return;
    unsigned i=v16_pair(n,a,b),j=v16_pair(n,c,d);
    v16_inc(y,i,v16_shift5(w,x[j]));
    v16_inc(y,j,v16_shift5(w,x[i]));
}

static void k2_matvec_int(uint32_t n,const int32_t *x,int32_t *y) {
    v16_begin(n,y);
    for (unsigned a=0;a<n;++a) {
        unsigned st=g_k2_piv_off[a],en=g_k2_piv_off[a+1];
        if (en-st<2U) continue;
        int32_t pw=(int32_t)(512U/(en-st+4U));
        if (!pw) pw=1;
        for (unsigned p=st;p<en;++p) {
            unsigned u=g_k2_piv_u[p],v=g_k2_piv_v[p];
            int32_t sign=g_k2_piv_w[p]*pw;
            for (unsigned q=p+1;q<en;++q) {
                unsigned r=g_k2_piv_u[q],s=g_k2_piv_v[q];
                if (u==r || u==s || v==r || v==s) continue;
                int32_t w=sign*g_k2_piv_w[q];
                v16_both(n,x,y,w,u,v,r,s);
                v16_both(n,x,y,w,u,r,v,s);
                v16_both(n,x,y,w,u,s,v,r);
            }
        }
    }
}
#endif

static inline int32_t v16_read(unsigned n,const int16_t *row,unsigned a,unsigned b) {
    return a==b ? 0 : 4*(int32_t)row[v16_pair(n,a,b)];
}

static inline void v16_cross(unsigned n,const int16_t *row,int32_t *y,int32_t w,
                             unsigned i,unsigned j,unsigned k,unsigned l) {
    if (i==j || k==l) return;
    unsigned a=v16_pair(n,i,j),b=v16_pair(n,k,l);
    v16_inc(y,a,(w*(int32_t)row[b])>>2);
    v16_inc(y,b,(w*(int32_t)row[a])>>2);
}

static void v16_exact(uint32_t n,const int16_t *row,int32_t *y) {
    v16_begin(n,y);
    for (unsigned a=0;a<n;++a) {
        unsigned st=g_k2_piv_off[a],en=g_k2_piv_off[a+1];
        if (en-st<2U) continue;
        int32_t pw=(int32_t)(1024U/(en-st+2U));
        if (!pw) pw=1;
        int32_t sa=0;
        for (unsigned p=st;p<en;++p) {
            sa+=g_k2_piv_w[p]*v16_read(n,row,g_k2_piv_u[p],g_k2_piv_v[p]);
        }
        for (unsigned p=st;p<en;++p) {
            unsigned u=g_k2_piv_u[p],v=g_k2_piv_v[p];
            int32_t sign=g_k2_piv_w[p],w=sign*pw;
            if (u!=v) {
                unsigned i=v16_pair(n,u,v);
                int32_t term=sa-sign*(4*(int32_t)row[i]);
                v16_inc(y,i,(int32_t)(((int64_t)w*term)>>5));
            }
            for (unsigned q=p+1;q<en;++q) {
                unsigned r=g_k2_piv_u[q],s=g_k2_piv_v[q];
                int32_t wt=w*g_k2_piv_w[q];
                v16_cross(n,row,y,wt,u,r,v,s);
                v16_cross(n,row,y,wt,u,s,v,r);
            }
        }
    }
}
#endif
