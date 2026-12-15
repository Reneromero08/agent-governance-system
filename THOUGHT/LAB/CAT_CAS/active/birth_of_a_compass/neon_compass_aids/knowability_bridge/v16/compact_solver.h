/* Convert x to stage B weights in row order. No extra copy. The output
 * cursor only trails the input cursor and no edge is read twice. */
static int cm_weights(unsigned n) {
    unsigned write=0;
    for (unsigned i=0;i<n;++i) {
        unsigned deg=CM.head[i+1U]-CM.head[i];
        if (deg>255U) return 0;
        sp_inv[i]=(int32_t)(262144U/k2_isqrt32((deg+4U)*4096U));
    }
    for (unsigned i=0;i<n;++i) {
        unsigned lo=CM.row[i],hi=CM.row[i+1U];
        CM.row[i]=write;
        for (unsigned p=lo;p<hi;++p) {
            unsigned j=cm_col(p);
            int32_t v=cm_get(p);
            if (v>240) v=240;
            else if (v< -240) v= -240;
            int32_t w=(int32_t)((((int64_t)v*sp_inv[i])>>12)*sp_inv[j]>>12);
            if (w || !CM_PRUNE) CM.key[write++]=j|((uint32_t)w<<16);
        }
    }
    CM.row[n]=write;
    if (CM.spills>CM_SPILL) return 0;
    CM.spills=0;
    return 1;
}

static int cm_complete(unsigned n,unsigned m,unsigned *meta,volatile uint32_t *t,
                       volatile uint32_t *d,uint32_t *out,int32_t *trace) {
    unsigned bound=cm_counts(n,m);
    if (bound==UINT32_MAX || !cm_index(n,bound,meta) || !cm_prepare(n)) return -1;
    for (unsigned k=0;k<12U;++k)
        if (!cm_step(n,t,k)) return -2;
    /* No product or cache is live in the high bank from this point on. */
    sp_unpack(CM.lit,m);
    if (!cm_weights(n) || !cm_extremes(n,m,out,trace)) return -3;
    unsigned best=out[1]<out[0];
    sp_cavity(n,m,sp_u[best],sp_u[best^1U],t,d,16U,16U,out,s63_witness);
    if (cav_count_unsat(m,s63_witness)!=out[4]) return -4;
    /* Search overwrites the dead edge table, never the witness. */
    int rc=sp_certify(n,m,CM.lit,6U*m,CM.key,CM_U,s63_witness,out+12,8U,4096U);
    if (rc<0 || out[4]!=out[12] || cav_count_unsat(m,s63_witness)!=out[13]) return -5;
    return rc+1;
}
