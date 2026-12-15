/* Last use of incidence offsets. Huber weights use the lower endpoint
 * first. The now dead table is pruned in order without an extra copy. */
static int w_weights(unsigned n,unsigned count,uint32_t expected) {
    for (unsigned i=0;i<n;++i) {
        unsigned deg=WP.head[i+1U]-WP.head[i];
        if (deg>W_DEG) return 0;
        WP.head[i]=262144U/k2_isqrt32((deg+4U)*4096U);
    }
    unsigned p=0,q=0;
    uint32_t stamp=W_TAG;
    for (unsigned i=0;i<n;++i) {
        if (WI.row[i]!=p || WI.row[i+1U]>count) return 0;
        WI.row[i]=q;
        unsigned last=i;
        for (;p<WI.row[i+1U];++p) {
            unsigned j=w_col(p);
            int32_t x=w_get(p);
            if (j<=last || j>=n || x< -131072 || x>131072) return 0;
            last=j;
            stamp=(stamp^WI.key[p])*W_MUL;
            int32_t v=x>240?240:(x< -240?-240:x);
            int32_t w=(int32_t)((((int64_t)v*WP.head[i])>>12)*WP.head[j]>>12);
            if (w) WI.key[q++]=j|((uint32_t)w<<19);
        }
    }
    WI.row[n]=q;
    return p==count && WP.spills<=W_OVER && w_spill_tag(stamp)==expected;
}

/* The sparse matrix still occupies the low bank at orientation time.
 * Score straight from the signed wire triples before expanding them. */
static unsigned w_orient(unsigned n,unsigned m,const WLit *lit,int32_t *u) {
    int64_t e3=0;
    for (unsigned i=0;i<3U*m;i+=3U) {
        int sign=1;
        for (unsigned k=0;k<3U;++k) {
            int32_t z=lit[i+k];
            sign*=((z>0)==(u[W_ABS(z)]>=0))?1:-1;
        }
        e3+=sign;
    }
    if (e3<0) for (unsigned i=0;i<n;++i) u[i]=-u[i];
    unsigned bad=0;
    for (unsigned i=0;i<3U*m;i+=3U) {
        unsigned hit=0;
        for (unsigned k=0;k<3U;++k) {
            int32_t z=lit[i+k];
            hit|=(z>0)==(u[W_ABS(z)]>=0);
        }
        bad+=!hit;
    }
    return bad;
}
