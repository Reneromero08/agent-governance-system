/* Test translation unit only. Capture all stages before each overlay. */
int probe_plan(const uint8_t *p,unsigned size,unsigned *meta) {
    if (!s63_admit(p,size)) return 0;
    unsigned n=s63_word(p+4),m=s63_word(p+8);
    unsigned bound=cm_counts(n,m);
    if (bound==UINT32_MAX || !cm_index(n,bound,meta)) return 0;
    meta[3]=0;
    for (unsigned i=0;i<n;++i) {
        unsigned width=CM.row[i+1]-CM.row[i];
        if (width>meta[3]) meta[3]=width;
    }
    return cm_prepare(n);
}
int probe_dump(unsigned n,unsigned count,int32_t *rows,unsigned initial) {
    if (count!=CM.occupied || CM.row[n]!=count) return -1;
    for (unsigned i=0;i<n;++i) {
        for (unsigned k=CM.row[i];k<CM.row[i+1U];++k) {
            rows[3U*k]=(int32_t)pp_id(n,i,cm_col(k));
            rows[3U*k+1U]=cm_get(k);
            rows[3U*k+2U]=initial?0:(int32_t)CM.high.y[k];
        }
    }
    return (int)CM.spills;
}
int probe_step(unsigned n,volatile uint32_t *t,unsigned k) { return cm_step(n,t,k); }
int probe_extreme(unsigned n,unsigned m,int32_t *mat,int32_t *trace,uint32_t *out) {
    sp_unpack(CM.lit,m);
    if (!cm_weights(n) || !cm_extremes(n,m,out,trace)) return -1;
    for (unsigned i=0;i<n;++i) {
        for (unsigned k=CM.row[i];k<CM.row[i+1U];++k) {
            unsigned j=cm_col(k);
            mat[3U*k]=(int32_t)pp_id(n,i,j);
            mat[3U*k+1U]=(int32_t)CM.key[k]>>16;
            mat[3U*k+2U]=(int32_t)((i<<16)|j);
        }
    }
    return (int)CM.row[n];
}
int probe_fail(unsigned attack) {
    if (CM.occupied<2 || !CM.cached[0]) return 0;
    switch (attack) {
    case 0: CM.key[CM.occupied]|=CM_SRC; break;
    case 1: CM.key[CM.occupied]|=0x40000000U; break;
    case 2: CM.key[0]=cm_col(0)|CM_ESC; break;
    case 3: CM.key[CM.occupied]^=1U<<21; break;
    default: return 0;
    }
    return 1;
}
int probe_spills(void) {
    CM.spills=0;
    for (unsigned i=0;i<CM_SPILL;++i) {
        CM.key[i]=i;
        int32_t x=i==0?-32768:(i==1?32768:((i&1U)?131072:-131072));
        if (!cm_put(i,x) || cm_get(i)!=x || cm_col(i)!=i) return 0;
    }
    CM.key[CM_SPILL]=0;
    if (cm_put(CM_SPILL,32768)) return 0;
    CM.spills=0;
    return !cm_put(0,131073) && !cm_put(0,-131073);
}
