/* Keep a compact row index for every active coordinate. Cache entire
 * source rows of the update program only in unused array suffixes.
 * All remaining rows stream from the signed incidence lists. */
#ifndef V16_COMPACT_POWER_H
#define V16_COMPACT_POWER_H
#define CM_STOP 0x80000000U
#define CM_SRC 0x001fffffU
#define CM_ESC 0x80000000U
#define CM_AT(v) (pp_abs(v)-1U)

static inline unsigned cm_col(unsigned p) { return CM.key[p]&65535U; }
static inline int32_t cm_get(unsigned p) {
    int32_t x=(int32_t)CM.key[p]>>16;
    if (x!= -32768) return x;
    for (unsigned k=0;k<CM.spills && k<CM_SPILL;++k)
        if (CM.spill_id[k]==p) return CM.spill_value[k];
    CM.spills=CM_SPILL+1;
    return 0;
}
static inline int cm_put(unsigned p,int32_t x) {
    uint32_t bits=(uint32_t)x<<16;
    if (x< -32767 || x>32767) {
        if (CM.spills>=CM_SPILL || x< -131072 || x>131072) return 0;
        CM.spill_id[CM.spills]=p;
        CM.spill_value[CM.spills++]=x;
        bits=CM_ESC;
    }
    CM.key[p]=cm_col(p)|bits;
    return 1;
}
static inline unsigned cm_find(unsigned i,unsigned j) {
    unsigned lo=CM.row[i],hi=CM.row[i+1];
    if (CM_HINT==2U) {
        unsigned len=hi-lo;
        while (len>1U) {
            unsigned half=len/2U;
            lo+=cm_col(lo+half-1U)<j?half:0U;
            len-=half;
        }
        if (lo>=hi || cm_col(lo)!=j) return CM_U;
        return lo;
    }
    while (hi-lo>CM_LINEAR) {
        unsigned m=lo+(hi-lo)/2U;
        if (cm_col(m)<j) lo=m+1U;
        else hi=m;
    }
    while (lo<hi && cm_col(lo)<j) ++lo;
    if (lo>=CM.row[i+1U] || cm_col(lo)!=j) return CM_U;
    return lo;
}
static inline unsigned cm_source(unsigned a,unsigned b) {
    return a<b?cm_find(a,b):cm_find(b,a);
}

typedef struct { uint32_t leaf[1024],mid[32],top; } CmMarks;
static inline void cm_mark(CmMarks *m,unsigned j) {
    unsigned b=j>>5,g=b>>5;
    m->leaf[b]|=1U<<(j&31U);
    m->mid[g]|=1U<<(b&31U);
    m->top|=1U<<g;
}

static inline int cm_unroll(unsigned n,unsigned i,CmMarks *m,unsigned *pos) {
    for (uint32_t a=m->top;a;a&=a-1U) {
        unsigned g=__builtin_ctz(a);
        for (uint32_t b=m->mid[g];b;b&=b-1U) {
            unsigned w=g*32U+__builtin_ctz(b);
            for (uint32_t z=m->leaf[w];z;z&=z-1U) {
                unsigned j=w*32U+__builtin_ctz(z);
                if (j<=i || j>=n || *pos>=CM_U) return 0;
                unsigned p=(*pos)++;
                CM.key[p]=j|((uint32_t)pp_initial(pp_id(n,i,j))<<16);
                CM.high.y[p]=0;
            }
            m->leaf[w]=0;
        }
        m->mid[g]=0;
    }
    m->top=0;
    return 1;
}

static inline int cm_face(unsigned ci,unsigned i,unsigned *u,unsigned *v) {
    const int16_t *z=CM.lit+3U*ci;
    unsigned a=CM_AT(z[0]),b=CM_AT(z[1]),c=CM_AT(z[2]);
    *u=a==i?b:a;
    *v=c==i?b:c;
    return ((z[0]<0)^(z[1]<0)^(z[2]<0))?-1:1;
}

enum { CM_MARK,CM_COUNT,CM_LINK,CM_FORWARD,CM_INVERSE };
typedef struct {
    CmMarks *marks;
    uint32_t *cache;
    unsigned lo,hi,recorded;
    volatile uint32_t *tape;
} CmVisit;

/* For one fixed lower endpoint i, the occurrence (a,i,b) pairs with
 * (a,r,s). The three possible partners of i are b, r and s. Exactly the
 * lower endpoint owns each directed addition, even for duplicate clauses. */
static inline int cm_emit(CmVisit *v,unsigned mode,unsigned i,unsigned j,
                          unsigned u,unsigned w,int32_t weight) {
    if (i>=j) return 0;
    if (mode==CM_MARK) { cm_mark(v->marks,j); return 1; }
    unsigned target=CM_HINT?CM.hint[j&1023U]:CM_U;
    if (target>=CM_U || target<CM.row[i] || target>=CM.row[i+1U] || cm_col(target)!=j)
        target=cm_find(i,j);
    if (target==CM_U) return -1;
    if (mode==CM_COUNT) { ++CM.high.y[target]; return 1; }
    if (mode>=CM_FORWARD && (target<v->lo || target>=v->hi)) return 0;
    unsigned src=cm_source(u,w);
    if (src==CM_U) return -1;
    if (mode==CM_LINK) {
        uint32_t k=--CM.high.y[target];
        if (k>=v->hi) return -1;
        v->cache[k]=src|((uint32_t)(uint8_t)weight<<21);
    } else {
        uint32_t term=(uint32_t)((weight*cm_get(src))>>5);
        unsigned slot=target-v->lo;
        if (mode==CM_FORWARD) {
            if (CM_REPLAY && v->recorded<2048U) {
                CM.reverse[v->recorded][0]=slot;
                CM.reverse[v->recorded++][1]=src|((uint32_t)(uint8_t)weight<<21);
            }
            v->tape[slot]+=term;
        }
        else v->tape[slot]-=term;
    }
    return 1;
}

static inline int cm_scan(unsigned i,CmVisit *v,unsigned mode) {
    int count=0;
    if (CM_HINT && (mode==CM_COUNT || mode==CM_FORWARD))
        for (unsigned p=CM.row[i];p<CM.row[i+1U];++p) CM.hint[cm_col(p)&1023U]=p;
    for (unsigned l=CM.head[i];l<CM.head[i+1U];++l) {
        unsigned u,w;
        int32_t sign=cm_face(CM.occ[l],i,&u,&w);
        for (unsigned which=0;which<2;++which) {
            unsigned a=which?u:w,b=which?w:u;
            unsigned begin=CM.head[a],end=CM.head[a+1U];
            int32_t factor=sign*(int32_t)(512U/(end-begin+4U));
            for (unsigned q=begin;q<end;++q) {
                unsigned r,s;
                int32_t coeff=cm_face(CM.occ[q],a,&r,&s)*factor;
                if (i==r || i==s || b==r || b==s) continue;
                int x=cm_emit(v,mode,i,b,r,s,coeff);
                int y=cm_emit(v,mode,i,r,b,s,coeff);
                int z=cm_emit(v,mode,i,s,b,r,coeff);
                if (x<0 || y<0 || z<0) return -1;
                count+=x+y+z;
            }
        }
    }
    return count;
}

static unsigned cm_counts(unsigned n,unsigned m) {
    int bound=pp_size(n,m,CM.lit,6U*m,CM.head,CM_N+1U);
    if (bound<0 || (unsigned)bound>CM_D) return UINT32_MAX;
    for (unsigned i=0;i<n;++i) CM.row[i]=CM.head[i];
    for (unsigned k=0;k<3U*m;++k)
        CM.occ[CM.row[CM_AT(CM.lit[k])]++]=(uint16_t)(k/3U);
    return (unsigned)bound;
}

static int cm_index(unsigned n,unsigned bound,unsigned *meta) {
    CmMarks marks;
    marks.top=0;
    for (unsigned j=0;j<32;++j) marks.mid[j]=0;
    for (unsigned j=0;j<1024;++j) marks.leaf[j]=0;
    unsigned count=0,entries=0;
    CmVisit visit={0};
    visit.marks=&marks;
    for (unsigned i=0;i<n;++i) {
        CM.row[i]=count;
        int seen=cm_scan(i,&visit,CM_MARK);
        if (seen<0 || (unsigned)seen>bound-entries) return 0;
        entries+=(unsigned)seen;
        if (!cm_unroll(n,i,&marks,&count)) return 0;
    }
    CM.row[n]=count;
    CM.occupied=count;
    CM.spills=0;
    meta[0]=entries; meta[1]=count; meta[2]=bound;
    return count<=entries && entries%6U==0U;
}

/* CM.high.y holds per-target counts, then one-past-end offsets, and
 * finally start offsets. Its first U entries are dead before the first
 * product. The high bit marks each cached target's last contribution. */
static int cm_prepare(unsigned n) {
    unsigned i=0;
    for (unsigned bank=0;bank<2;++bank) {
        unsigned room=CM_U-CM.occupied,used=0;
        CmVisit visit={0};
        visit.cache=(bank?CM.high.y:CM.key)+CM.occupied;
        if (bank+1U<=CM_BANKS) {
            while (i<n) {
                unsigned lo=CM.row[i],hi=CM.row[i+1U];
                int length=cm_scan(i,&visit,CM_COUNT);
                if (length<0) return 0;
                if ((unsigned)length>room-used) {
                    for (unsigned p=lo;p<hi;++p) CM.high.y[p]=0;
                    break;
                }
                unsigned next=used+(unsigned)length;
                for (unsigned p=lo;p<hi;++p) {
                    unsigned size=CM.high.y[p];
                    if (!size || size>next-used) return 0;
                    used+=size;
                    CM.high.y[p]=used;
                }
                visit.hi=next;
                if (used!=next || cm_scan(i,&visit,CM_LINK)!=length) return 0;
                for (unsigned p=lo;p<hi;++p) {
                    unsigned stop=p+1U==hi?used:CM.high.y[p+1U];
                    if (stop<=CM.high.y[p] || stop>next) return 0;
                    visit.cache[stop-1U]|=CM_STOP;
                }
                ++i;
            }
        }
        CM.cut[bank]=i;
        CM.cached[bank]=used;
    }
    return 1;
}

static inline int32_t cm_term(uint32_t command) {
    if ((command&CM_SRC)>=CM.occupied || (command&0x60000000U)) {
        CM.spills=CM_SPILL+1U;
        return 0;
    }
    int32_t weight=(int8_t)(command>>21);
    return (weight*cm_get(command&CM_SRC))>>5;
}
static int cm_run_bank(unsigned bank,volatile uint32_t *t,unsigned iter) {
    unsigned lo=bank?CM.row[CM.cut[0]]:0,hi=CM.row[CM.cut[bank]];
    const uint32_t *cmd=(bank?CM.high.y:CM.key)+CM.occupied;
    unsigned pc=0,limit=CM.cached[bank];
    for (unsigned p=lo;p<hi;++p) {
        unsigned start=pc;
        volatile uint32_t *slot=t+((p+377U*iter)%4000U);
        uint32_t before=*slot;
        while (pc<limit) {
            uint32_t op=cmd[pc++];
            *slot+=(uint32_t)cm_term(op);
            if (op&CM_STOP) break;
        }
        uint32_t delta=*slot-before;
        for (unsigned k=pc;k>start;--k) *slot-=(uint32_t)cm_term(cmd[k-1U]);
        if (*slot!=before || start==pc || !(cmd[pc-1U]&CM_STOP)) {
            *slot=before;
            return 0;
        }
        CM.high.y[p]=delta;
    }
    return pc==limit;
}

/* Every fallback contribution also goes through physical work words.
 * A row wider than the available tape is processed in successive windows.
 * The as-yet unwritten result holds the preimage during each window. */
static int cm_stream(unsigned n,volatile uint32_t *t) {
    uint32_t delta[4000];
    CmVisit v={0};
    v.tape=t;
    for (unsigned i=CM.cut[1];i<n;++i) {
        for (unsigned lo=CM.row[i];lo<CM.row[i+1U];lo+=4000U) {
            unsigned hi=CM.row[i+1U];
            if (hi>lo+4000U) hi=lo+4000U;
            v.lo=lo; v.hi=hi; v.recorded=0;
            for (unsigned p=lo;p<hi;++p) CM.high.y[p]=t[p-lo];
            int terms=cm_scan(i,&v,CM_FORWARD);
            for (unsigned p=lo;p<hi;++p) delta[p-lo]=t[p-lo]-CM.high.y[p];
            /* These additions commute modulo 2^32. Inputs are immutable
             * through both passes, including between row windows. */
            int ok=terms>0;
            if (CM_REPLAY && ok && (unsigned)terms==v.recorded) {
                for (unsigned k=v.recorded;k>0U;--k)
                    t[CM.reverse[k-1U][0]]-=(uint32_t)cm_term(CM.reverse[k-1U][1]);
            } else ok=ok && cm_scan(i,&v,CM_INVERSE)==terms;
            for (unsigned p=lo;p<hi;++p) {
                if (t[p-lo]!=CM.high.y[p]) {
                    t[p-lo]=CM.high.y[p];
                    ok=0;
                }
                CM.high.y[p]=delta[p-lo];
            }
            if (!ok) return 0;
        }
    }
    return 1;
}

static int cm_step(unsigned n,volatile uint32_t *t,unsigned iter) {
    if (!cm_run_bank(0,t,iter) || !cm_run_bank(1,t,iter) || !cm_stream(n,t) ||
        CM.spills>CM_SPILL) return 0;
    uint64_t total=0;
    for (unsigned p=0;p<CM.occupied;++p) {
        int64_t v=(int32_t)CM.high.y[p];
        uint64_t square=(uint64_t)(v*v);
        if (UINT64_MAX-total<square) return 0;
        total+=square;
    }
    unsigned norm=k2_isqrt64(total),sh=0;
    if (!norm) norm=1;
    while ((norm>>sh)>65535U) ++sh;
    unsigned inv=(65536U*1024U)/(norm>>sh);
    CM.spills=0;
    for (unsigned p=0;p<CM.occupied;++p) {
        int64_t x=((int64_t)((int32_t)CM.high.y[p]>>sh)*inv)>>10;
        if (x< -131072 || x>131072 || !cm_put(p,(int32_t)x)) return 0;
    }
    return 1;
}
#endif
