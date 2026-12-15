/* W561 hybrid search with at most twelve free variables.
 * One signed Walsh coefficient per character. The graph storage has
 * finished serving the pure arm by the time this union is reused. */
#define W56_SIGN 4096U
#define W56_LOW 4095U
typedef struct {
    int16_t cost[4096];
    uint16_t form[256];
    uint32_t change[12][8];
#if W56_PACKED
    uint32_t planes[13][F56_BLOCKS][3];
#endif
} W56Table;
_Static_assert(sizeof(W56Table)<=sizeof(F56Index),"Expanded workspace");
static union { F56Index sparse; W56Table table; } w56_store;
#define f56 (w56_store.sparse)
#define w56 (w56_store.table)

static inline void w56_add(unsigned a) {
    w56.cost[a&W56_LOW]+=(a&W56_SIGN) ? -1 : 1;
}

/* Each literal equality is (1+character)/2. The product gives
 * eight terms for the falsifying assignment, even with aliases. */
static int w56_build(unsigned k,const uint8_t *freev,unsigned rank,const uint8_t *piv,unsigned m) {
    unsigned size=1U<<k;
    for (unsigned a=0;a<size;++a) w56.cost[a]=0;
    for (unsigned i=0;i<k;++i) {
        w56.form[freev[i]]=(uint16_t)(1U<<i);
        for (unsigned j=0;j<8;++j) w56.change[i][j]=0;
        p56_set_bit(w56.change[i],freev[i],1);
    }
    for (unsigned r=0;r<rank;++r) {
        unsigned a=g_p56_rhs[r]*W56_SIGN;
        for (unsigned i=0;i<k;++i) {
            unsigned b=p56_get_bit(g_p56_mat[r],freev[i]);
            a|=b<<i;
            w56.change[i][piv[r]>>5]|=b<<(piv[r]&31U);
        }
        w56.form[piv[r]]=(uint16_t)a;
    }
#if W56_PACKED
    for (unsigned i=0;i<k;++i)
        for (unsigned j=0;j<(m+31U)/32U;++j)
            for (unsigned t=0;t<3;++t) w56.planes[i][j][t]=0;
#endif
    for (unsigned c=0;c<m;++c) {
        P56Clause cl=g_p56_res_cl[c];
        unsigned f=cl.fmask;
        unsigned x=w56.form[cl.v[0]]^((f&1U)*W56_SIGN);
        unsigned y=w56.form[cl.v[1]]^(((f>>1)&1U)*W56_SIGN);
        unsigned z=w56.form[cl.v[2]]^(((f>>2)&1U)*W56_SIGN);
        w56_add(0); w56_add(x); w56_add(y); w56_add(z);
        w56_add(x^y); w56_add(y^z); w56_add(x^z); w56_add(x^y^z);
#if W56_PACKED
        for (unsigned t=0;t<3;++t) {
            unsigned u=w56.form[cl.v[t]]&W56_LOW;
            while (u) {
                unsigned b=(unsigned)__builtin_ctz(u);
                w56.planes[b][c>>5][t]|=1U<<(c&31U);
                u&=u-1U;
            }
        }
#endif
    }
    /* At every partial transform an entry sums distinct signed
     * contributions, so its magnitude is at most 8*m <= 12288. */
    for (unsigned d=1;d<size;d*=2) {
        for (unsigned lo=0;lo<size;lo+=d*2) {
            for (unsigned i=lo;i<lo+d;++i) {
                int a=w56.cost[i],b=w56.cost[i+d];
                w56.cost[i]=(int16_t)(a+b);
                w56.cost[i+d]=(int16_t)(a-b);
            }
        }
    }
    for (unsigned i=0;i<size;++i) {
        unsigned y=(unsigned)w56.cost[i];
        if ((y&7U) || y>8U*m) return 0;
        w56.cost[i]=(int16_t)(y/8U);
    }
    return 1;
}

static unsigned w56_sync(unsigned k,const uint8_t *freev,const uint32_t *x,unsigned m) {
    unsigned state=0;
    for (unsigned i=0;i<k;++i) state|=p56_get_bit(x,freev[i])<<i;
#if W56_PACKED
    for (unsigned i=0;i<(m+31U)/32U;++i) {
        for (unsigned t=0;t<3;++t) w56.planes[12][i][t]=0;
        unsigned end=32U*(i+1U);
        for (unsigned c=32U*i;c<end && c<m;++c) {
            const P56Clause *p=g_p56_res_cl+c;
            for (unsigned t=0;t<3;++t) {
                unsigned sat=p56_get_bit(x,p->v[t])^((p->fmask>>t)&1U);
                w56.planes[12][i][t]|=sat<<(c&31U);
            }
        }
        /* Padding is satisfied, including after every later toggle. */
        if (end>m) w56.planes[12][i][0]|=~0U<<(m&31U);
    }
#else
    (void)m;
#endif
    return state;
}

static void w56_toggle(uint32_t *x,unsigned bit,unsigned m) {
    unsigned i=(unsigned)__builtin_ctz(bit);
    for (unsigned j=0;j<8;++j) x[j]^=w56.change[i][j];
#if W56_PACKED
    for (unsigned j=0;j<(m+31U)/32U;++j)
        for (unsigned t=0;t<3;++t) w56.planes[12][j][t]^=w56.planes[i][j][t];
#else
    (void)m;
#endif
}

static unsigned w56_pick(unsigned r,unsigned m,const uint32_t *x) {
#if W56_PACKED
    (void)x;
    for (unsigned j=0;j<(m+31U)/32U;++j) {
        const uint32_t *z=w56.planes[12][j];
        uint32_t bad=~(z[0]|z[1]|z[2]);
        unsigned n=p56_popcnt32(bad);
        if (r<n) {
            while (r) { bad&=bad-1U; --r; }
            return j*32U+(unsigned)__builtin_ctz(bad);
        }
        r-=n;
    }
#else
    for (unsigned j=0;j<m;++j) {
        const P56Clause *p=g_p56_res_cl+j;
        unsigned value=p56_get_bit(x,p->v[0])|(p56_get_bit(x,p->v[1])<<1)|(p56_get_bit(x,p->v[2])<<2);
        if (value==p->fmask) {
            if (!r) return j;
            --r;
        }
    }
#endif
    return m;
}
