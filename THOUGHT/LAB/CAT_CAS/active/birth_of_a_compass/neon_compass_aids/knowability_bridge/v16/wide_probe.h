/* Test-only entry points. Capture the actual compiled state through each
 * destructive overlay. All arrays here are supplied by the verifier. */
static uint32_t probe_meta[3],probe_stamp;
int wide_plan(const WLit *lit,unsigned n,unsigned m,unsigned *shape,uint64_t *ids,int32_t *x,unsigned cap) {
    if (!w_index(lit,n,m,probe_meta,&probe_stamp) || probe_meta[1]!=cap) return 0;
    for (unsigned k=0;k<3;++k) shape[k]=probe_meta[k];
    for (unsigned i=0;i<n;++i)
        for (unsigned p=WI.row[i];p<WI.row[i+1U];++p) {
            ids[p]=w_id(n,i,w_col(p));
            x[p]=w_get(p);
        }
    return 1;
}
int wide_tick(const WLit *lit,unsigned n,volatile uint32_t *t,unsigned k,int32_t *x,int32_t *raw) {
    probe_y=raw;
    int ok=w_step(lit,n,probe_meta,k,t,&probe_stamp);
    probe_y=0;
    if (!ok) return 0;
    for (unsigned i=0;i<probe_meta[1];++i) x[i]=w_get(i);
    return 1;
}
int wide_vectors(const WLit *lit,unsigned n,unsigned m,uint64_t *ids,int32_t *weights,
                 int32_t *trace,unsigned *out) {
    if (!w_weights(n,probe_meta[1],probe_stamp)) return -1;
    for (unsigned i=0;i<n;++i)
        for (unsigned p=WI.row[i];p<WI.row[i+1U];++p) {
            ids[p]=w_id(n,i,w_col(p));
            weights[p]=(int32_t)WI.key[p]>>19;
        }
    if (!w_extremes(n,m,lit,out,trace)) return -2;
    return (int)WI.row[n];
}
int wide_finish(const WLit *lit,unsigned n,unsigned m,unsigned *out,volatile uint32_t *t,
                volatile uint32_t *d,unsigned seed,int8_t *witness,uint32_t *effect) {
    primary=t; diagnostic=d;
    if (!s63_state(t,d,n,seed,0)) return 0;
    sp_unpack(lit,m);
    unsigned best=out[1]<out[0];
    sp_cavity(n,m,sp_u[best],sp_u[best^1U],t,d,16U,16U,out,witness);
    for (unsigned i=0;i<n;++i) {
        effect[i]=S63_AT(d,i);
        witness[n+i]=witness[i];
    }
    int rc=sp_certify(n,m,lit,12U*m,WL.tmp.repair,W_WORK,witness+n,out+12,8U,4096U);
    if (rc<0 || !s63_state(t,d,n,seed,1) || !s63_state(t,d,n,seed,2) ||
        !s63_state(t,d,n,seed,4)) return 0;
    return rc+1;
}
