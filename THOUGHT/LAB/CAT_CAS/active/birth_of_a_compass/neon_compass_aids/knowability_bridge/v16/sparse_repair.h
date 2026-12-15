/* Optional certification after the original witness, using the now dead
 * pivot workspace. 1 = SAT, 2 = explicit eight-clause contradiction,
 * 0 = unknown. A search cutoff is never an unsatisfiability proof. */
#ifndef V16_SPARSE_REPAIR_H
#define V16_SPARSE_REPAIR_H
typedef struct {
    const int16_t *lit;
    int8_t *spin;
    uint32_t *head,*lock,*occ,*sat;
    unsigned m,bad,nodes,limit;
} SpSearch;

static unsigned sp_var(int16_t z) { return pp_abs(z)-1U; }

static unsigned sp_cube(const int16_t *lit,unsigned m,unsigned base,uint32_t *ids) {
    const int16_t *a=lit+3U*base;
    unsigned seen=0;
    for (unsigned i=0;i<m;++i) {
        unsigned mask=0,k=0;
        for (;k<3;++k) {
            int16_t b=lit[3U*i+k];
            unsigned j=0;
            while (j<3 && sp_var(b)!=sp_var(a[j])) ++j;
            if (j==3) break;
            if (b>0) mask|=1U<<j;
        }
        if (k==3) {
            ids[mask]=i;
            seen|=1U<<mask;
            if (seen==255U) return 1;
        }
    }
    return 0;
}

static int sp_true(const SpSearch *s,unsigned pos) {
    int16_t z=s->lit[pos];
    return (z>0)==(s->spin[sp_var(z)]>0);
}

static void sp_flip(SpSearch *s,unsigned v) {
    for (unsigned k=s->head[v];k<s->head[v+1];++k) {
        unsigned p=s->occ[k],i=p/3;
        if (sp_true(s,p)) {
            if (--s->sat[i]==0) ++s->bad;
        } else {
            if (s->sat[i]++==0) --s->bad;
        }
    }
    s->spin[v]=(int8_t)-s->spin[v];
}

static int sp_gain(SpSearch *s,unsigned v) {
    int gain=0;
    for (unsigned k=s->head[v];k<s->head[v+1];++k) {
        unsigned p=s->occ[k],i=p/3;
        gain+=(s->sat[i]==0);
        gain-=(s->sat[i]==1 && sp_true(s,p));
    }
    return gain;
}

static int sp_dfs(SpSearch *s,unsigned depth) {
    if (!s->bad) return 1;
    if (!depth || s->nodes>=s->limit) return 0;
    ++s->nodes;
    unsigned i=0;
    while (i<s->m && s->sat[i]) ++i;
    if (i==s->m) return 0;
    unsigned order[3],count=0;
    int scores[3];
    for (unsigned k=0;k<3;++k) {
        unsigned v=sp_var(s->lit[3*i+k]);
        if (s->lock[v]) continue;
        int gain=sp_gain(s,v);
        unsigned j=count++;
        while (j && scores[j-1]<gain) {
            order[j]=order[j-1]; scores[j]=scores[j-1]; --j;
        }
        order[j]=v; scores[j]=gain;
    }
    for (unsigned j=0;j<count && s->nodes<s->limit;++j) {
        unsigned v=order[j];
        s->lock[v]=1;
        sp_flip(s,v);
        if (sp_dfs(s,depth-1U)) return 1;
        sp_flip(s,v);
        s->lock[v]=0;
    }
    return 0;
}

int sp_certify(unsigned n,unsigned m,const int16_t *lit,unsigned bytes,uint32_t *work,unsigned words,
               int8_t *w,uint32_t *out,unsigned depth,unsigned nodes) {
    if (depth>16 || nodes>16384 || n>32767 || m>65536 ||
        words<2U*n+1U+4U*m || pp_size(n,m,lit,bytes,work,words)<0) return -1;
    for (unsigned i=0;i<12;++i) out[i]=0;
    SpSearch s;
    s.lit=lit; s.spin=w; s.head=work; s.lock=work+n+1; s.occ=s.lock+n; s.sat=s.occ+3*m;
    s.m=m; s.bad=s.nodes=0; s.limit=nodes;
    for (unsigned i=0;i<n;++i) {
        if (w[i]!=1 && w[i]!=-1) return -2;
        s.lock[i]=s.head[i];
    }
    for (unsigned i=0;i<m;++i) {
        unsigned hits=0;
        for (unsigned j=0;j<3;++j) {
            unsigned k=3*i+j;
            s.occ[s.lock[sp_var(lit[k])]++]=k;
            hits+=sp_true(&s,k);
        }
        s.sat[i]=hits;
        if (!hits) ++s.bad;
    }
    for (unsigned i=0;i<n;++i) s.lock[i]=0;
    out[0]=out[1]=s.bad;
    if (!s.bad) return 1;
    unsigned tested=0;
    for (unsigned i=0;i<m && tested<16;++i) {
        if (!s.sat[i]) {
            ++tested;
            if (sp_cube(lit,m,i,out+4)) return 2;
        }
    }
    for (unsigned i=4;i<12;++i) out[i]=0;
    if (s.bad>16) return 0;
    int solved=sp_dfs(&s,depth);
    out[1]=s.bad;
    out[2]=s.nodes;
    for (unsigned i=0;i<n;++i) out[3]+=s.lock[i];
    return solved;
}
#endif
