/* OP11 stage A, restricted to distinct variables in each signed triple.
 * Caller supplies separate arrays, work[2*n+1+9*m], term[capacity],
 * cell[capacity] and meta[3]. Use the same validated plan across rounds.
 * The wrapper supplies the original k2_isqrt64. No host services here. */
#ifndef V16_POWER_PAIRS_H
#define V16_POWER_PAIRS_H
#ifndef POWER_TEST
#define POWER_TEST 0
#endif
#define PP_LIMIT 2400000U
#define PP_SEED 0x13579bdfU
typedef struct { uint32_t dst,src; int32_t weight; } PowerTerm;
typedef struct { uint32_t key; int32_t x,y; } PowerCell;
_Static_assert(sizeof(PowerTerm)==12 && sizeof(PowerCell)==12,"Array accounting");

static unsigned pp_id(unsigned n,unsigned a,unsigned b) {
    unsigned i=a<b?a:b, j=a<b?b:a;
    return i*(2U*n-i-1U)/2U+j-i-1U;
}
static int32_t pp_initial(unsigned key) {
    uint32_t s=PP_SEED,a=1664525U,b=1013904223U;
    for (unsigned t=key+1U;t;t>>=1) {
        if (t&1U) s=s*a+b;
        b=b*(a+1U);
        a=a*a;
    }
    return (int32_t)((s>>20)&2047U)-1024;
}
static void pp_sift(PowerTerm *t,unsigned p,unsigned end) {
    PowerTerm root=t[p];
    while (2U*p+1U<end) {
        unsigned child=2U*p+1U;
        if (child+1U<end && t[child+1U].dst>t[child].dst) ++child;
        if (t[child].dst<=root.dst) break;
        t[p]=t[child];
        p=child;
    }
    t[p]=root;
}
static void pp_sort(PowerTerm *t,unsigned size) {
    for (unsigned k=size/2;k>0;--k) pp_sift(t,k-1U,size);
    for (unsigned k=size;k>1;--k) {
        PowerTerm tmp=t[0];
        t[0]=t[k-1U];
        t[k-1U]=tmp;
        pp_sift(t,0,k-1U);
    }
}
static unsigned pp_find(const PowerCell *c,unsigned count,unsigned key) {
    unsigned l=0,r=count;
    while (l<r) {
        unsigned mid=l+(r-l)/2U;
        if (c[mid].key<key) l=mid+1U;
        else r=mid;
    }
    return l;
}
static unsigned pp_abs(int32_t v) { return (uint32_t)(v<0?-v:v); }

/* Dry admission needs only n+1 counters. Return the directed term upper
 * bound before disjointness filtering. Reject high fanout before sorting. */
int pp_size(unsigned n,unsigned m,const int16_t *lit,unsigned bytes,uint32_t *head,unsigned words) {
    if (n<3U || n>32767U || m>65536U || bytes!=6U*m || words<n+1U) return -1;
    for (unsigned i=0;i<=n;++i) head[i]=0;
    for (unsigned i=0;i<3U*m;i+=3) {
        unsigned a=pp_abs(lit[i]),b=pp_abs(lit[i+1]),c=pp_abs(lit[i+2]);
        if (!a || a>n || !b || b>n || !c || c>n || a==b || a==c || b==c) return -2;
        ++head[a]; ++head[b]; ++head[c];
    }
    unsigned limit=0;
    for (unsigned i=1;i<=n;++i) {
        unsigned d=head[i];
        if (d>255U) return -3;
        if (d>1) limit+=3U*d*(d-1U);
        if (limit>PP_LIMIT) return -4;
        head[i]+=head[i-1U];
    }
    return (int)limit;
}
static void pp_edge(PowerTerm *e,unsigned a,unsigned b,int32_t w) {
    e[0]=(PowerTerm){a,b,w};
    e[1]=(PowerTerm){b,a,w};
}
int pp_plan(unsigned n,unsigned m,const int16_t *lit,unsigned bytes,uint32_t *work,unsigned words,
            PowerTerm *t,PowerCell *c,unsigned capacity,uint32_t *meta) {
    meta[0]=meta[1]=meta[2]=0;
    int est=pp_size(n,m,lit,bytes,work,words);
    if (est<0) return est;
    if (words<2U*n+1U+9U*m || capacity<(unsigned)est || capacity>PP_LIMIT) return -5;
    uint32_t *cur=work+n+1U,*piv=cur+n;
    for (unsigned i=0;i<n;++i) cur[i]=work[i];
    for (unsigned j=0;j<m;++j) {
        const int16_t *v=lit+3U*j;
        unsigned s=(v[0]<0)^(v[1]<0)^(v[2]<0);
        for (unsigned z=0;z<3;++z) {
            unsigned p=cur[pp_abs(v[z])-1U]++;
            piv[3U*p]=pp_abs(v[(z+1U)%3U])-1U;
            piv[3U*p+1U]=pp_abs(v[(z+2U)%3U])-1U;
            piv[3U*p+2U]=s;
        }
    }
    unsigned used=0;
    for (unsigned i=0;i<n;++i) {
        unsigned st=work[i],end=work[i+1];
        int32_t factor=(int32_t)(512U/(end-st+4U));
        for (unsigned j=st;j<end;++j) {
            unsigned a=piv[3U*j],b=piv[3U*j+1];
            for (unsigned k=j+1;k<end;++k) {
                unsigned r=piv[3U*k],s=piv[3U*k+1];
                if (a==r || a==s || b==r || b==s) continue;
                int32_t w=piv[3U*j+2U]==piv[3U*k+2U]?factor:-factor;
                if (capacity-used<6U) return -6;
                pp_edge(t+used,pp_id(n,a,b),pp_id(n,r,s),w);
                pp_edge(t+used+2,pp_id(n,a,r),pp_id(n,b,s),w);
                pp_edge(t+used+4,pp_id(n,a,s),pp_id(n,b,r),w);
                used+=6U;
            }
        }
    }
    pp_sort(t,used);
    unsigned count=0,sum=0;
    for (unsigned p=0;p<used;++p) {
        if (p==0 || t[p].dst!=c[count-1U].key) {
            c[count++]=(PowerCell){t[p].dst,pp_initial(t[p].dst),0};
            sum=0;
        }
        sum+=pp_abs(t[p].weight);
        if (sum>524287U) return -7;
        t[p].dst=count-1U;
    }
    for (unsigned p=0;p<used;++p) {
        unsigned src=pp_find(c,count,t[p].src);
        if (src==count || c[src].key!=t[p].src) return -8;
        t[p].src=src;
    }
    meta[0]=used;
    meta[1]=count;
    meta[2]=(unsigned)est;
    return 1;
}

static inline int32_t pp_term(PowerTerm e,const PowerCell *c) {
    return (e.weight*c[e.src].x)>>5;
}

/* Only plans built by pp_plan may enter. Source x stays live through
 * inverse replay. Retain one original word for extraction and recovery.
 * Test builds inject omission on one or both paths, never in release. */
int pp_step(const PowerTerm *t,PowerCell *c,const uint32_t *meta,volatile uint32_t *tape,
            unsigned iter,uint32_t *stats) {
    const unsigned used=meta[0],count=meta[1];
    uint64_t total=0;
    unsigned start=0,changed=0;
#if POWER_TEST
    unsigned skip=used;
#endif
    for (unsigned i=0;i<count;++i) {
        unsigned end=start;
        while (end<used && t[end].dst==i) ++end;
        if (start==end) return -9;
        volatile uint32_t *slot=tape+((i+377U*iter)%4000U);
        uint32_t initial=*slot;
        for (unsigned p=start;p<end;++p) {
            int32_t v=pp_term(t[p],c);
#if POWER_TEST
            if (skip==used && v) {
                skip=p;
                if (POWER_TEST!=3) continue;
            }
#endif
            *slot+=(uint32_t)v;
        }
        int32_t value=(int32_t)(*slot-initial);
        changed+=value!=0;
        for (unsigned p=end;p>start;--p) {
#if POWER_TEST==2 || POWER_TEST==3
            if (p-1U==skip) continue;
#endif
            *slot-=(uint32_t)pp_term(t[p-1U],c);
        }
        if (*slot!=initial) {
#if POWER_TEST!=4
            *slot=initial;
#endif
            return *slot==initial?-10:-11;
        }
        uint64_t sq=(uint64_t)((int64_t)value*value);
        if (sq>UINT64_MAX-total) return -12;
        total+=sq;
        c[i].y=value;
        start=end;
    }
    if (start!=used) return -9;
    uint32_t norm=k2_isqrt64(total),shift=0;
    if (!norm) norm=1;
    while ((norm>>shift)>65535U) ++shift;
    uint32_t inv=(65536U*1024U)/(norm>>shift);
    for (unsigned i=0;i<count;++i) {
        int64_t v=((int64_t)(c[i].y>>shift)*inv)>>10;
        if (v< -131072 || v>131072) return -13;
        c[i].x=(int32_t)v;
    }
    stats[0]=(uint32_t)total;
    stats[1]=(uint32_t)(total>>32);
    stats[2]=changed;
    return 1;
}
#endif
