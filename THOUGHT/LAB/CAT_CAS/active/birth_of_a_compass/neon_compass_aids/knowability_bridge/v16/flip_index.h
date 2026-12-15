/* W561 acceleration. The row order here is the order in the existing
 * search, including the original Shell sort for the residual arm.
 * One edge toggles all affected positions of one clause at once. */
#ifndef V16_FLIP_INDEX_H
#define V16_FLIP_INDEX_H

#define F56_BLOCKS (P56_MAX_CL/32U)
_Static_assert(P56_MAX_CL==1536U && P56_MAX_N==256U,"Recheck edge layout");
_Static_assert(F56_EDGES>=3U*P56_MAX_CL && F56_EDGES<=65535U,"Edge budget");

typedef struct {
    uint16_t start[257], edge[F56_EDGES];
    uint8_t truth[P56_MAX_CL];
    uint32_t bad[F56_BLOCKS];
    uint16_t count[F56_BLOCKS+1U];
} F56Index;
static F56Index f56;

static inline uint32_t f56_truth(const P56Clause *cl,const uint32_t *x) {
    return cl->fmask ^ (p56_get_bit(x,cl->v[0]) | (p56_get_bit(x,cl->v[1])<<1)
                    | (p56_get_bit(x,cl->v[2])<<2));
}

/* Either compute the incidence counts, or fill adjacent slices.
 * A pivot toggles iff its reduced row has a 1 in the free column.
 * The coalesced three-bit mask handles repeated variables and opposite
 * signs without counting a clause twice. */
static inline void f56_record(uint16_t *at,uint32_t v,uint32_t c,uint32_t bits,int fill) {
    if (fill) f56.edge[at[v]++]=(uint16_t)((c<<3)|bits);
    else ++at[v];
}

static void f56_collect(const P56Clause *cl,uint32_t n,const uint8_t *rows,uint16_t *at,int fill) {
    for (uint32_t c=0;c<n;++c) {
        const uint8_t *v=cl[c].v;
        if (!rows || (rows[v[0]]==255 && rows[v[1]]==255 && rows[v[2]]==255)) {
            for (uint32_t j=0;j<3U;) {
                uint32_t a=v[j],t=0;
                do { t|=1U<<j; ++j; } while (j<3U && v[j]==a);
                f56_record(at,a,c,t,fill);
            }
        } else {
            for (uint32_t w=0;w<8U;++w) {
                uint32_t z[3];
                for (unsigned j=0;j<3U;++j) {
                    uint32_t b=(v[j]>>5)==w ? 1U<<(v[j]&31U) : 0;
                    uint32_t r=rows[v[j]];
                    z[j]=r==255U ? b : g_p56_mat[r][w]&~b;
                }
                uint32_t u=z[0]|z[1]|z[2];
                while (u) {
                    uint32_t bit=(uint32_t)__builtin_ctz(u);
                    uint32_t t=((z[0]>>bit)&1U)|(((z[1]>>bit)&1U)<<1)|(((z[2]>>bit)&1U)<<2);
                    f56_record(at,32*w+bit,c,t,fill);
                    u&=u-1U;
                }
            }
        }
    }
}

static int f56_graph(const P56Clause *cl,uint32_t n,const uint8_t *rows) {
    uint16_t at[256];
    for (unsigned v=0;v<256U;++v) at[v]=0;
    f56_collect(cl,n,rows,at,0);
    uint32_t used=0;
    for (unsigned v=0;v<256U;++v) {
        uint32_t d=at[v];
        if (d>F56_EDGES-used) return 0;
        at[v]=f56.start[v]=(uint16_t)used;
        used+=d;
    }
    f56.start[256]=(uint16_t)used;
    f56_collect(cl,n,rows,at,1);
    return 1;
}

static inline void f56_update(uint32_t c,int change) {
    unsigned w=c>>5;
    f56.bad[w]^=1U<<(c&31U);
#if F56_TREE
    for (unsigned i=w+1U;i<=F56_BLOCKS;i+=i&-i)
        f56.count[i]=(uint16_t)(f56.count[i]+change);
#else
    f56.count[w]=(uint16_t)(f56.count[w]+change);
#endif
}

static void f56_reset(const P56Clause *cl,uint32_t n,const uint32_t *x) {
    for (unsigned i=0;i<F56_BLOCKS;++i) f56.bad[i]=f56.count[i]=0;
    f56.count[F56_BLOCKS]=0;
    for (unsigned c=0;c<n;++c) {
        uint32_t b=f56_truth(cl+c,x);
        f56.truth[c]=(uint8_t)b;
        if (!b) f56_update(c,1);
    }
}

/* Return the k-th unsatisfied row in ascending original order. */
static uint32_t f56_pick(uint32_t k) {
    unsigned w=0;
#if F56_TREE
    for (unsigned d=32U;d;d>>=1) {
        unsigned i=w+d;
        if (i<=F56_BLOCKS && k>=f56.count[i]) {
            k-=f56.count[i];
            w=i;
        }
    }
#else
    while (w<F56_BLOCKS && k>=f56.count[w]) { k-=f56.count[w]; ++w; }
#endif
    if (w==F56_BLOCKS) return P56_MAX_CL;
    uint32_t t=f56.bad[w];
    while (k && t) { t&=t-1U; --k; }
    return t ? w*32U+(uint32_t)__builtin_ctz(t) : P56_MAX_CL;
}

static inline uint32_t f56_move(uint32_t v,uint32_t unsat,int commit) {
    int delta=0;
    for (uint32_t i=f56.start[v];i<f56.start[v+1U];++i) {
        uint32_t item=f56.edge[i],c=item>>3;
        uint32_t was=f56.truth[c],now=was^(item&7U);
        int step=(now==0)-(was==0);
        delta+=step;
        if (commit) {
            f56.truth[c]=(uint8_t)now;
            if (step) f56_update(c,step);
        }
    }
    return (uint32_t)((int)unsat+delta);
}

static void f56_pivot_flip(uint32_t *x,uint32_t v,const uint8_t *piv,uint32_t rank) {
    p56_set_bit(x,v,p56_get_bit(x,v)^1U);
    for (uint32_t r=0;r<rank;++r) {
        unsigned u=piv[r];
        x[u>>5]^=p56_get_bit(g_p56_mat[r],v)<<(u&31U);
    }
}

/* Each constraint word is borrowed, read back, inverted and compared
 * immediately. Recovery stores the one saved preimage on any discrepancy. */
static int f56_borrow(volatile uint32_t *p,uint32_t input,uint32_t *out) {
    const uint32_t before=*p;
    *p^=input;
    uint32_t result=*p^before;
    *p^=input;
    if (*p!=before || result!=input) {
        *p=before;
        return 0;
    }
    *out=result;
    return 1;
}
#endif
