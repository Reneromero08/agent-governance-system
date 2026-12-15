/* The input is immutable and bound afresh at all seven call sites.
 * Never read a decoded clause cache outside the cavity phase. */
typedef struct { int16_t v[3]; int8_t s[3],bc; } TRClause;
typedef struct {
#if TR_PACK
    /* Three 14-bit codes per clause, 21 bytes for every four clauses. */
    uint32_t xy[CAV_MAX_CLAUSES];
    uint8_t z8[CAV_MAX_CLAUSES],z2[CAV_MAX_CLAUSES/4U];
#else
    int16_t u[3*CAV_MAX_CLAUSES];
#endif
    uint32_t field[CAV_MAX_VARS];
    int32_t sum[CAV_MAX_VARS];
    int16_t prior[CAV_MAX_VARS],reinf[CAV_MAX_VARS];
    int8_t hard[CAV_MAX_VARS],best[CAV_MAX_VARS];
#if TR_CACHE==1
    uint16_t bits[CAV_MAX_CLAUSES][3];
#elif TR_CACHE==2
    TRClause row[CAV_MAX_CLAUSES];
#endif
} CVWork;
_Static_assert(sizeof(TRClause)==10 && sizeof(CVWork)==TR_BYTES,"Transfer layout");
static const uint8_t *tr_body;
static inline CVWork *cv_work(void);
#define g_cav_best (cv_work()->best)
static uint32_t g_cav_ntemps=4U;
static unsigned cv_error;

#ifndef TR_SNAPSHOT
#define TR_SNAPSHOT(w,n,m,tape) ((void)0)
#endif
#ifndef TR_EVENT
#define TR_EVENT(v,d) ((void)0)
#endif

static inline TRClause tr_input(uint32_t j) {
    const uint8_t *p=tr_body+6U*j;
    TRClause r;
    for (unsigned a=0;a<3U;++a,p+=2) {
        int32_t l=(int16_t)((uint32_t)p[0]|((uint32_t)p[1]<<8));
        r.v[a]=(int16_t)((l>0?l:-l)-1);
        r.s[a]=l>0?1:-1;
    }
    r.bc=(int8_t)(r.s[0]*r.s[1]*r.s[2]);
    return r;
}

static inline void tr_prepare(CVWork *w,uint32_t m) {
#if TR_CACHE
    for (uint32_t j=0;j<m;++j) {
        TRClause r=tr_input(j);
#if TR_CACHE==1
        for (unsigned a=0;a<3U;++a)
            w->bits[j][a]=(uint16_t)(r.v[a]|(r.s[a]<0?0x8000U:0U));
#else
        w->row[j]=r;
#endif
    }
#else
    (void)w; (void)m;
#endif
}

static inline TRClause tr_read(const CVWork *w,uint32_t j) {
#if TR_CACHE==1
    TRClause r;
    for (unsigned a=0;a<3U;++a) {
        uint16_t x=w->bits[j][a];
        r.v[a]=(int16_t)(x&0x7fffU);
        r.s[a]=(int8_t)(1-2*(x>>15));
    }
    r.bc=(int8_t)(r.s[0]*r.s[1]*r.s[2]);
    return r;
#elif TR_CACHE==2
    return w->row[j];
#else
    (void)w;
    return tr_input(j);
#endif
}

static inline uint32_t tr_unsat(uint32_t m,const int8_t *x,const CVWork *w) {
    uint32_t count=0;
    for (uint32_t j=0;j<m;++j) {
        TRClause r=w?tr_read(w,j):tr_input(j);
        count+=(uint32_t)((r.s[0]^x[r.v[0]])&(r.s[1]^x[r.v[1]])&(r.s[2]^x[r.v[2]]))>>31;
    }
    return count;
}
/* K2 orientation runs while the matrix is live and cannot use the bank. */
static inline uint32_t cav_count_unsat(uint32_t m,const int8_t *x) {
    return tr_unsat(m,x,0);
}

typedef struct { int32_t a,b,c; } TRMsg;
static inline void tr_clear(CVWork *w,uint32_t m) {
#if TR_PACK
    for (uint32_t j=0;j<m;++j) { w->xy[j]=0; w->z8[j]=0; }
    for (uint32_t j=0;j<(m+3U)/4U;++j) w->z2[j]=0;
#else
    for (uint32_t j=0;j<3U*m;++j) w->u[j]=0;
#endif
}
#if TR_PACK
static inline int32_t tr_value(uint32_t code,int bp,int32_t s) {
    return bp?(int32_t)code*s:(int32_t)(code^8192U)-8192;
}
#endif
static inline TRMsg tr_get(const CVWork *w,uint32_t j,int bp,const int8_t *s) {
#if TR_PACK
    uint32_t word=w->xy[j];
    uint32_t z=(word>>28)|((uint32_t)w->z8[j]<<4)|
               ((uint32_t)((w->z2[j>>2]>>((j&3U)*2U))&3U)<<12);
    return (TRMsg){tr_value(word&16383U,bp,s[0]),
                   tr_value((word>>14)&16383U,bp,s[1]),tr_value(z,bp,s[2])};
#else
    (void)bp; (void)s;
    return (TRMsg){w->u[3U*j],w->u[3U*j+1U],w->u[3U*j+2U]};
#endif
}
static inline void tr_put(CVWork *w,uint32_t j,int bp,const int8_t *s,
                          int32_t p,int32_t q,int32_t r) {
#if TR_PACK
    uint32_t x=(uint32_t)(bp?p*s[0]:p)&16383U;
    uint32_t y=(uint32_t)(bp?q*s[1]:q)&16383U;
    uint32_t z=(uint32_t)(bp?r*s[2]:r)&16383U;
    uint32_t sh=(j&3U)*2U;
    w->xy[j]=x|(y<<14)|(z<<28);
    w->z8[j]=(uint8_t)(z>>4);
    w->z2[j>>2]=(uint8_t)((w->z2[j>>2]&~(3U<<sh))|((z>>12)<<sh));
#else
    (void)bp; (void)s;
    w->u[3U*j]=(int16_t)p;
    w->u[3U*j+1U]=(int16_t)q;
    w->u[3U*j+2U]=(int16_t)r;
#endif
}

/* One scalar sample lives across a single incidence operation. All
 * clean persistent fields evolve from differences. A dirty word is never
 * stored as a variable-indexed offset. Modular wraparound is intentional. */
static inline uint32_t tr_change(volatile uint32_t *tape,unsigned v,uint32_t d) {
    uint32_t before=tape[v];
    tape[v]=before+d;
    uint32_t measured=tape[v]-before;
    TR_EVENT(v,measured);
    return measured;
}
static inline uint32_t tr_take(volatile uint32_t *tape,unsigned v,int32_t old) {
    uint32_t d=0U-(uint32_t)old;
#if TR_SPLIT
    uint32_t measured=tr_change(tape,v,d);
    cv_error|=measured^d;
    return measured;
#else
    (void)tape; (void)v;
    return d;
#endif
}
static inline void tr_send(volatile uint32_t *tape,CVWork *w,unsigned v,
                           int32_t next,uint32_t removed) {
    uint32_t d=(uint32_t)next+(TR_SPLIT?0U:removed);
    uint32_t measured=tr_change(tape,v,d);
    cv_error|=measured^d;
    w->field[v]+=measured+(TR_SPLIT?removed:0U);
}
