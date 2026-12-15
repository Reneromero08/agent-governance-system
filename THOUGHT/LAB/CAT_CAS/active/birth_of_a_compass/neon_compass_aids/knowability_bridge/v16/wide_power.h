/* Ordered sparse OP11 stage A. No materialized square or compiled edge
 * list. The row program lasts only until its own inverse has run. */
#define WI (WM.low.index)
#define WP (WM.high.plan)
#define WL (WM.high.late)
#define WR (WM.low.solve)
#define W_ABS(z) (pp_abs(z)-1U)
#define W_ID_MASK 0x7ffffU
#define W_SRC_MASK 0x7fffffU
#define W_BIAS 2559U
#define W_FIRST (2U*W_BIAS+1U)
#define W_MUL 16777619U
#define W_TAG 0x634d3109U
_Static_assert(W_FIRST+W_OVER<=8192U,"Key code");
#ifndef W_CAPTURE
#define W_CAPTURE(k,p,x) ((void)0)
#endif
#ifndef W_RECORD
#define W_RECORD(k,a,b,c) ((void)0)
#endif
#ifndef W_CACHE
#define W_CACHE 1
#endif
static inline uint64_t w_id(unsigned n,unsigned i,unsigned j) {
    return ((uint64_t)i*(2U*n-i-1U)>>1)+j-i-1U;
}
static void w_jump_table(void) {
    uint32_t a=1664525U,b=1013904223U;
    for (unsigned part=0;part<4U;++part) {
        unsigned slots=part==3U?128U:1024U;
        uint32_t m=1U,c=0;
        for (unsigned k=0;k<slots;++k) {
            uint32_t *row=WP.jump[part*1024U+k];
            row[0]=m;
            row[1]=part?c:c+m*PP_SEED;
            c=c*a+b; m=m*a;
        }
        a=m; b=c;
    }
}
static inline int32_t w_initial(uint64_t rank) {
    uint64_t j=rank+1U;
    uint32_t v=WP.jump[j&1023U][1];
    for (unsigned i=1;i<4;++i) {
        j>>=10;
        const uint32_t *row=WP.jump[i*1024U+(j&1023U)];
        v=v*row[0]+row[1];
    }
    return (int32_t)((v>>20)&2047U)-1024;
}
static inline unsigned w_col(unsigned p) { return WI.key[p]&W_ID_MASK; }
static inline int32_t w_get(unsigned p) {
    unsigned id=WI.key[p]>>19;
    if (id<W_FIRST) return (int32_t)id-(int32_t)W_BIAS;
    id-=W_FIRST;
    if (id>=WP.spills || id>=W_OVER || WP.at[id]!=p) return INT32_MIN;
    return WP.spill[id];
}
static inline int w_put(unsigned p,int32_t x) {
    if (x< -131072 || x>131072) return 0;
    unsigned id=(uint32_t)x+W_BIAS;
    if (id>=W_FIRST) {
        if (WP.spills>=W_OVER) return 0;
        id=W_FIRST+WP.spills;
        WP.at[WP.spills]=p;
        WP.spill[WP.spills++]=x;
    }
    WI.key[p]=w_col(p)|(id<<19);
    return 1;
}
static inline unsigned w_find(unsigned i,unsigned j) {
    unsigned lo=WI.row[i],hi=WI.row[i+1U];
    if (lo>=hi || hi>W_U) return W_U;
    unsigned len=hi-lo;
    while (len>1U) {
        unsigned half=len/2U;
        lo+=w_col(lo+half-1U)<j?half:0U;
        len-=half;
    }
    return lo<hi && w_col(lo)==j?lo:W_U;
}
static inline int32_t w_face(const WLit *lit,unsigned row,unsigned pivot,unsigned *u,unsigned *v) {
    const WLit *z=lit+3U*row;
    unsigned a=W_ABS(z[0]),b=W_ABS(z[1]),c=W_ABS(z[2]);
    *u=a==pivot?b:a;
    *v=c==pivot?b:c;
    return ((z[0]<0)^(z[1]<0)^(z[2]<0))?-1:1;
}
typedef struct {
    uint32_t cmd[W_ROW],before[W_ROW],check[W_ROW];
    uint16_t dst[W_ROW];
    unsigned count,lo,width;
} WRow;
static inline int w_add(WRow *v,int build,unsigned i,unsigned j,unsigned u,unsigned w,int32_t weight) {
    if (i>=j) return 1;
    if (v->count>=W_ROW) return 0;
    unsigned k=v->count++;
    if (build) {
        unsigned pos=v->lo+v->width;
        while (pos>v->lo && w_col(pos-1U)>j) --pos;
        if (pos>v->lo && w_col(pos-1U)==j) return 1;
        if (v->lo+v->width>=W_U) return 0;
        for (unsigned end=v->lo+v->width;end>pos;--end) WI.key[end]=WI.key[end-1U];
        WI.key[pos]=j;
        ++v->width;
        return 1;
    }
    unsigned target=W_CACHE>=2?WP.hint[j&1023U]:W_U;
    if (target>=W_U || target-v->lo>=v->width || w_col(target)!=j) target=w_find(i,j);
    unsigned src=u<w?w_find(u,w):w_find(w,u);
    if (target-v->lo>=v->width || src>=W_U || src==target) return 0;
    v->cmd[k]=src|((uint32_t)(uint8_t)weight<<23);
    v->dst[k]=(uint16_t)(target-v->lo);
    return 1;
}
static inline int w_row(const WLit *lit,unsigned i,WRow *v,int build) {
    v->count=0;
    if (!build && W_CACHE>=2)
        for (unsigned a=v->lo;a<v->lo+v->width;++a) WP.hint[w_col(a)&1023U]=a;
    for (unsigned l=WP.head[i];l<WP.head[i+1U];++l) {
        unsigned u,w;
        int32_t sign=w_face(lit,WP.occ[l],i,&u,&w);
        for (unsigned t=0;t<2;++t) {
            unsigned a=t?u:w,b=t?w:u;
            unsigned begin=WP.head[a],end=WP.head[a+1U];
            int32_t factor=sign*(int32_t)(512U/(end-begin+4U));
            for (unsigned q=begin;q<end;++q) {
                unsigned r,s;
                int32_t coeff=w_face(lit,WP.occ[q],a,&r,&s)*factor;
                if (i==r || i==s || b==r || b==s) continue;
                if (!w_add(v,build,i,b,r,s,coeff) || !w_add(v,build,i,r,b,s,coeff) ||
                    !w_add(v,build,i,s,b,r,coeff)) return 0;
            }
        }
    }
    return 1;
}
static uint32_t w_jump_tag(void) {
    uint32_t tag=W_TAG;
    for (unsigned i=0;i<3200U;++i)
        for (unsigned j=0;j<2;++j) tag=(tag^WP.jump[i][j])*W_MUL;
    return tag;
}
static uint32_t w_spill_tag(uint32_t stamp) {
    if (WP.spills>W_OVER) return ~stamp;
    for (unsigned i=0;i<WP.spills;++i) {
        stamp=(stamp^WP.at[i])*W_MUL;
        stamp=(stamp^(uint32_t)WP.spill[i])*W_MUL;
    }
    return stamp;
}
static int w_index(const WLit *lit,unsigned n,unsigned m,unsigned *meta,uint32_t *state) {
    int needed=pp_size(n,m,lit,12U*m,WP.head,W_N+1U);
    if (needed<0) return 0;
    for (unsigned i=0;i<n;++i) WI.row[i]=WP.head[i];
    for (unsigned i=0;i<3U*m;++i) WP.occ[WI.row[W_ABS(lit[i])]++]=i/3U;
    unsigned count=0,terms=0;
    WP.spills=0;
    w_jump_table();
    uint32_t seed_tag=w_jump_tag(),stamp=W_TAG;
    for (unsigned i=0;i<1024U;++i) WP.hint[i]=W_U;
    WRow visit;
    for (unsigned i=0;i<n;++i) {
        visit.lo=WI.row[i]=count;
        visit.width=0;
        if (!w_row(lit,i,&visit,1) || visit.count>(unsigned)needed-terms) return 0;
        terms+=visit.count;
        count+=visit.width;
        for (unsigned p=visit.lo;p<count;++p) {
            unsigned j=w_col(p);
            if (j<=i || j>=n || (p>visit.lo && j<=w_col(p-1U))) return 0;
            int32_t x=w_initial(w_id(n,i,j));
            if (!w_put(p,x)) return 0;
            W_CAPTURE(0U,p,x);
            stamp=(stamp^WI.key[p])*W_MUL;
        }
    }
    WI.row[n]=count;
    *state=w_spill_tag(stamp);
    meta[0]=terms; meta[1]=count; meta[2]=(unsigned)needed;
    return count<=terms && !(terms%6U) && seed_tag==w_jump_tag();
}

/* Prefix codes. Missing raw capacity triggers a second reversible pass.
 * The normalized vector always fits the stream under the norm bound. */
static inline int w_pack(unsigned *offset,int32_t x) {
    unsigned p=*offset;
    if (p>=W_STREAM) return 0;
    if ((uint32_t)x+120U<240U) WP.bytes[p++]=(uint8_t)(x+120);
    else if ((uint32_t)x+1920U<3840U) {
        if (p>W_STREAM-2U) return 0;
        unsigned y=(uint32_t)x+1920U;
        WP.bytes[p++]=(uint8_t)(240U+(y>>8));
        WP.bytes[p++]=(uint8_t)y;
    } else {
        if (p>W_STREAM-5U) return 0;
        WP.bytes[p++]=255U;
        for (unsigned t=0;t<4;++t) WP.bytes[p++]=(uint8_t)((uint32_t)x>>(8U*t));
    }
    *offset=p;
    return 1;
}
static inline int w_unpack(unsigned *offset,unsigned end,int32_t *out) {
    unsigned p=*offset;
    if (p>=end || end>W_STREAM) return 0;
    unsigned first=WP.bytes[p++];
    if (first<240U) *out=(int32_t)first-120;
    else if (first<255U) {
        if (p>=end) return 0;
        *out=(int32_t)((first-240U)*256U+WP.bytes[p++])-1920;
        if ((uint32_t)*out+120U<240U) return 0;
    } else {
        if (end-p<4U) return 0;
        unsigned v=0;
        for (unsigned t=0;t<4;++t) v|=(uint32_t)WP.bytes[p++]<<(8U*t);
        *out=(int32_t)v;
        if ((uint32_t)*out+1920U<3840U) return 0;
    }
    *offset=p;
    return 1;
}
typedef struct {
    uint64_t norm2;
    uint32_t shift,inv,tag,stream,roles,used,fit;
} WPass;
static inline int32_t w_scale(const WPass *scale,int32_t raw) {
    return (int32_t)(((int64_t)(raw>>scale->shift)*scale->inv)>>10);
}
static inline int32_t w_term(uint32_t op,unsigned count) {
    unsigned q=op&W_SRC_MASK;
    int32_t w=(int8_t)(op>>23);
    if (q>=count || !w || w< -85 || w>85) return INT32_MIN;
    int32_t x=w_get(q);
    if (x< -131072 || x>131072) return INT32_MIN;
    return (w*x)>>5;
}
static int w_pass(const WLit *lit,unsigned n,const unsigned *meta,unsigned turn,volatile uint32_t *t,
                  const WPass *scale,WPass *a) {
    unsigned terms=0,count=meta[1];
    WRow v;
    a->used=0; a->fit=(W_CACHE || scale); a->norm2=0;
    a->tag=a->stream=a->roles=W_TAG;
    for (unsigned i=0;i<n;++i) {
        unsigned lo=WI.row[i],hi=WI.row[i+1U];
        if (hi>count || hi-lo>W_ROW) return 0;
        v.lo=lo; v.width=hi-lo;
        if (!w_row(lit,i,&v,0) || v.count>meta[0]-terms) return 0;
        terms+=v.count;
        if (!v.count && !v.width) continue;
        volatile uint32_t *slots=t+((i+377U*turn)%(4001U-W_ROW));
        for (unsigned j=0;j<v.width;++j) { v.before[j]=slots[j]; v.check[j]=0U; }
        for (unsigned k=0;k<v.count;++k) {
            int32_t x=w_term(v.cmd[k],count);
            if (x==INT32_MIN) return 0;
            slots[v.dst[k]]+=(uint32_t)x;
        }
        uint32_t delta[W_ROW];
        for (unsigned j=0;j<v.width;++j) delta[j]=slots[j]-v.before[j];
        for (unsigned k=v.count;k>0U;--k) {
            int32_t x=w_term(v.cmd[k-1U],count);
            if (x==INT32_MIN) return 0;
            slots[v.dst[k-1U]]-=(uint32_t)x;
            v.check[v.dst[k-1U]]+=(uint32_t)x;
        }
        for (unsigned j=0;j<v.width;++j) {
            if (slots[j]!=v.before[j] || v.check[j]!=delta[j]) return 0;
            int32_t y=(int32_t)delta[j];
            uint64_t sq=(uint64_t)((int64_t)y*y);
            if (UINT64_MAX-a->norm2<sq) return 0;
            a->norm2+=sq;
            a->tag=(a->tag^delta[j])*W_MUL;
            a->roles=(a->roles^WI.key[lo+j])*W_MUL;
            if (!scale) W_CAPTURE(2U*turn+1U,lo+j,y);
            if (a->fit) {
                int32_t value=scale?w_scale(scale,y):y;
                a->stream=(a->stream^(uint32_t)value)*W_MUL;
                if (!w_pack(&a->used,value)) a->fit=0;
            }
        }
    }
    a->roles=w_spill_tag(a->roles);
    return WP.spills<=W_OVER && terms==meta[0];
}
static int w_step(const WLit *lit,unsigned n,const unsigned *meta,unsigned turn,volatile uint32_t *t,
                  uint32_t *state) {
    WPass a,b;
    if (!w_pass(lit,n,meta,turn,t,0,&a) || a.roles!=*state) return 0;
    uint32_t norm=k2_isqrt64(a.norm2);
    if (!norm) norm=1;
    a.shift=0;
    while ((norm>>a.shift)>65535U) ++a.shift;
    a.inv=(65536U*1024U)/(norm>>a.shift);
    WPass *saved=&a;
    if (!a.fit) {
        if (!w_pass(lit,n,meta,turn,t,&a,&b) || !b.fit || a.tag!=b.tag || a.roles!=b.roles ||
            a.norm2!=b.norm2) return 0;
        saved=&b;
    }
    uint32_t tag=W_TAG,stamp=W_TAG;
    unsigned offset=0;
    WP.spills=0;
    for (unsigned p=0;p<meta[1];++p) {
        int32_t raw=0;
        if (!w_unpack(&offset,saved->used,&raw)) return 0;
        tag=(tag^(uint32_t)raw)*W_MUL;
        int32_t x=a.fit?w_scale(&a,raw):raw;
        if (!w_put(p,x)) return 0;
        W_CAPTURE(2U*turn+2U,p,x);
        stamp=(stamp^WI.key[p])*W_MUL;
    }
    *state=w_spill_tag(stamp);
    W_RECORD(turn,a.fit,saved->used,WP.spills);
    return offset==saved->used && tag==saved->stream;
}
