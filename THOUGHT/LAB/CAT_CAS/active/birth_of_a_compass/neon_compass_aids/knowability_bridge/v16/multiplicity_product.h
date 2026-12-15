/* Precompute unordered endpoint counts once per solver call. The pivot
 * arrays already hold D records. A singleton costs one record. A group
 * of two or more uses one header and one pair of nonnegative counts.
 * g_k2_Y and g_k2_y are dead from pivot construction to initialization.
 * Reset only dictionary entries which this pivot will actually read. */
#ifndef V16_MULTIPLICITY_H
#define V16_MULTIPLICITY_H
#define MULT_FLAG 0x80000000U
_Static_assert(3U*K2_MAX_M<=32767U && K2_MAX_N<=1024U &&
               9U*K2_MAX_M<=K2_MAX_NP,"Pivot capacity");

static inline int32_t *mp_slot(unsigned u,unsigned v) {
    return u<v?&g_k2_Y[u][v]:&g_k2_Y[v][u];
}

static void mp_prepare(unsigned n) {
    for (unsigned a=0;a<n;++a) {
        unsigned st=g_k2_piv_off[a],en=g_k2_piv_off[a+1],d=en-st;
        g_k2_cur_p[a]=en;
        if (d<MP_MIN) continue;
        for (unsigned p=st;p<en;++p)
            *mp_slot(g_k2_piv_u[p],g_k2_piv_v[p])=-1;
        unsigned count=0;
        for (unsigned p=st;p<en;++p) {
            unsigned u=g_k2_piv_u[p],v=g_k2_piv_v[p];
            int32_t *pos=mp_slot(u,v);
            if (*pos<0) {
                *pos=(int32_t)(3U*count++);
                g_k2_y[*pos]=(int32_t)((u<<10)|v);
                g_k2_y[*pos+1]=g_k2_y[*pos+2]=0;
            }
            ++g_k2_y[*pos+(g_k2_piv_w[p]>0?1:2)];
        }
        if (count*MP_DEN>d*MP_NUM) continue;
        unsigned end=st;
        for (unsigned i=0;i<count;++i) {
            unsigned k=(unsigned)g_k2_y[3U*i];
            unsigned plus=g_k2_y[3U*i+1],minus=g_k2_y[3U*i+2];
            g_k2_piv_u[end]=(int16_t)(k>>10);
            g_k2_piv_v[end]=(int16_t)(k&1023U);
            if (plus+minus==1) g_k2_piv_w[end++]=plus?1:-1;
            else {
                g_k2_piv_w[end++]=0;
                g_k2_piv_u[end]=(int16_t)plus;
                g_k2_piv_v[end]=(int16_t)minus;
                g_k2_piv_w[end++]=0;
            }
        }
        g_k2_cur_p[a]=end|MULT_FLAG;
    }
}

typedef struct { unsigned u,v,plus,minus; } MPGroup;
static inline MPGroup mp_get(unsigned *next) {
    unsigned k=(*next)++;
    int s=g_k2_piv_w[k];
    MPGroup r={(unsigned)g_k2_piv_u[k],(unsigned)g_k2_piv_v[k],s>0,s<0};
    if (!s) {
        k=(*next)++;
        r.plus=g_k2_piv_u[k];
        r.minus=g_k2_piv_v[k];
    }
    return r;
}
static inline uint32_t mp_scale(unsigned same,unsigned diff,int32_t value,int32_t pw,unsigned bit) {
    /* Round once for EACH sign before multiplying by its multiplicity.
     * At a half step, two opposite terms can add to minus one. */
    uint32_t word=(uint32_t)value*(uint32_t)pw;
    return same*(uint32_t)((int32_t)word>>bit)+diff*(uint32_t)((int32_t)(0U-word)>>bit);
}

static inline void mp_update(unsigned n,const int32_t *v,const int16_t *q,int32_t *out,
                             unsigned same,unsigned diff,int32_t pw,
                             unsigned a,unsigned b,unsigned c,unsigned d) {
    if (a==b || c==d) return;
    unsigned i=v16_pair(n,a,b),j=v16_pair(n,c,d);
    unsigned shift=q?2:5;
    v16_inc(out,i,(int32_t)mp_scale(same,diff,q?q[j]:v[j],pw,shift));
    v16_inc(out,j,(int32_t)mp_scale(same,diff,q?q[i]:v[i],pw,shift));
}

static inline unsigned mp_choose2(unsigned k) { return k*(k-1U)/2U; }

static inline void mp_apply(unsigned n,const int32_t *v,const int16_t *q,int32_t *out,
                            unsigned st,unsigned end,int32_t pw) {
    int32_t total=0;
    if (q) {
        for (unsigned p=st;p<end;) {
            MPGroup a=mp_get(&p);
            if (a.u!=a.v)
                total+=((int32_t)a.plus-(int32_t)a.minus)*(4*(int32_t)q[v16_pair(n,a.u,a.v)]);
        }
    }
    for (unsigned p=st;p<end;) {
        MPGroup a=mp_get(&p);
        if (q && a.u!=a.v) {
            unsigned i=v16_pair(n,a.u,a.v);
            int32_t x=4*(int32_t)q[i];
            int64_t w=pw;
            uint32_t direct=a.plus*(uint32_t)((w*(total-x))>>5)+a.minus*(uint32_t)((-w*(total+x))>>5);
            v16_inc(out,i,(int32_t)direct);
            /* Among occurrences of the same unordered pair, one cross
             * vanishes. The other contributes twice to the same cell. */
            unsigned same=mp_choose2(a.plus)+mp_choose2(a.minus);
            unsigned diff=a.plus*a.minus;
            v16_inc(out,i,(int32_t)(2U*mp_scale(same,diff,q[i],pw,2)));
        }
        for (unsigned t=p;t<end;) {
            MPGroup b=mp_get(&t);
            if (!q && (a.u==b.u || a.u==b.v || a.v==b.u || a.v==b.v)) continue;
            unsigned same=a.plus*b.plus+a.minus*b.minus;
            unsigned diff=a.plus*b.minus+a.minus*b.plus;
            if (!q) mp_update(n,v,q,out,same,diff,pw,a.u,a.v,b.u,b.v);
            mp_update(n,v,q,out,same,diff,pw,a.u,b.u,a.v,b.v);
            mp_update(n,v,q,out,same,diff,pw,a.u,b.v,a.v,b.u);
        }
    }
}
#endif
