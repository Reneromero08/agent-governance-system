/* Optional V16 replacement. The two schedules use exactly the same
 * asynchronous incidence order, signed shifts, damping and tie breaks.
 * The occupied schedule holds T+sum(u) across each whole stage. */
typedef struct {
    int16_t u[3*CAV_MAX_CLAUSES];
    uint32_t field[CAV_MAX_VARS];
    int32_t sum[CAV_MAX_VARS];
    int16_t prior[CAV_MAX_VARS], reinf[CAV_MAX_VARS];
    int8_t hard[CAV_MAX_VARS], best[CAV_MAX_VARS];
} CVWork;
_Static_assert(sizeof(CVWork)==32976U,"Cavity space");
static inline CVWork *cv_work(void);
#define g_cav_best (cv_work()->best)
static uint32_t g_cav_ntemps=4U;

static inline int32_t cv_clip(int32_t x,int32_t bound) {
    return x>bound?bound:(x< -bound?-bound:x);
}

static inline int32_t cv_tanh(int32_t x) {
#if CV_TABLES==3
    return cv_signed_t[(uint16_t)cv_clip(x,32767)];
#elif CV_TABLES>=1
    int32_t neg=x>>31;
    uint32_t a=(uint32_t)((x^neg)-neg);
    return (cv_t[a>32767U?32767U:a]^neg)-neg;
#else
    return q_tanh(x);
#endif
}
static inline int32_t cv_atanh(int32_t x) {
#if CV_TABLES==3
    return cv_signed_a[(uint16_t)x];
#elif CV_TABLES==2
    int32_t neg=x>>31;
    return (cv_a[(x^neg)-neg]^neg)-neg;
#else
    return q_atanh(x);
#endif
}
static inline int32_t cv_log(int32_t x) {
#if CV_TABLES>=2
    return cv_l[x];
#else
    return q_nhalf_ln(x);
#endif
}

/* Sign bits suffice because all spins and literal signs are +/-1. */
static uint32_t cav_count_unsat(uint32_t m,const int8_t *x) {
    uint32_t count=0;
    for (uint32_t j=0;j<m;++j) {
        const int16_t *v=g_cav_v[j];
        const int8_t *s=g_cav_s[j];
        count+=((uint32_t)((s[0]^x[v[0]])&(s[1]^x[v[1]])&(s[2]^x[v[2]])))>>31;
    }
    return count;
}

/* Only the current word is sampled. When the stage is live, first shift
 * T+sum to the same T+theta coordinate as the original diagnostic. Undo
 * the intentional xor, then subtract the intended modular increment. */
static inline uint32_t cv_pulse(volatile uint32_t *p,int32_t mag,int32_t sum,
                                uint32_t mask,int leave) {
    uint32_t before=*p;
    uint32_t shift=0x40000000U-(uint32_t)cv_clip(mag,32767)*32768U-(uint32_t)sum;
    *p=before+shift;
    if (mask) *p^=mask;
    uint32_t observed=*p-before+(uint32_t)sum;
    if (!leave) {
        if (mask) *p^=mask;
        *p-=shift;
    }
    return observed;
}
static inline int32_t cv_decode(uint32_t theta) {
    return cv_clip((int32_t)(0x40000000U-theta)>>15,32767);
}
static inline int8_t cv_spin(uint32_t theta) {
    return (theta<0x40000000U || theta>=0xc0000000U)?1:-1;
}

#ifndef CV_OBSERVE
#define CV_OBSERVE(t,b,s,n,m,w,tape) ((void)0)
#define CV_CLOSED(t,b,n,tape) ((void)0)
#endif

/* w->field holds the magnetization between steps. Within one step it
 * holds the field (clean ablation), or the offset from the live word. */
#if CV_OCCUPIED
#define CV_READ(v) ((int32_t)(w->field[v]+tape[v]))
#define CV_ADD(v,d) (tape[v]+=(uint32_t)(d))
#else
#define CV_READ(v) ((int32_t)w->field[v])
#define CV_ADD(v,d) (w->field[v]+=(uint32_t)(d))
#endif
static inline int32_t cv_pair(int32_t scale,int32_t a,int32_t b) {
    return (scale*((a*b)>>15))>>15;
}

/* Split the two loops at compile time. Read all old messages and fields
 * before any write, including for clauses with repeated endpoints. */
static inline void cv_sweep(volatile uint32_t *tape,CVWork *w,uint32_t m,
                            int reverse,int bp,int32_t scale) {
    (void)tape;
    for (uint32_t k=0;k<m;++k) {
        uint32_t j=reverse?m-1U-k:k;
        const int16_t *v=g_cav_v[j];
        int16_t *u=w->u+3U*j;
        int32_t a=u[0], b=u[1], c=u[2];
        int32_t x=cv_tanh(CV_READ(v[0])-a);
        int32_t y=cv_tanh(CV_READ(v[1])-b);
        int32_t z=cv_tanh(CV_READ(v[2])-c);
        int32_t p,q,r;
        if (bp) {
            const int8_t *s=g_cav_s[j];
            x=(32768-s[0]*x)>>1;
            y=(32768-s[1]*y)>>1;
            z=(32768-s[2]*z)>>1;
            p=(58*s[0]*cv_log(cv_pair(scale,y,z))+42*a)/100;
            q=(58*s[1]*cv_log(cv_pair(scale,x,z))+42*b)/100;
            r=(58*s[2]*cv_log(cv_pair(scale,x,y))+42*c)/100;
        } else {
            int32_t sign=g_cav_bc[j];
            p=(65*cv_atanh(sign*cv_pair(scale,y,z))+35*a)/100;
            q=(65*cv_atanh(sign*cv_pair(scale,x,z))+35*b)/100;
            r=(65*cv_atanh(sign*cv_pair(scale,x,y))+35*c)/100;
        }
        u[0]=(int16_t)p; u[1]=(int16_t)q; u[2]=(int16_t)r;
        CV_ADD(v[0],p-a);
        CV_ADD(v[1],q-b);
        CV_ADD(v[2],r-c);
    }
}
static void cav_run_on_dirty_tape(
    volatile uint32_t *tape,uint32_t n,uint32_t m,
    uint32_t bethe,uint32_t bp_steps,int corrupt,int skip,
    uint32_t *initial,uint32_t *after_bethe,uint32_t *final
) {
    static const int32_t lam[6]={19005,17039,15401,22282,13763,11796};
    static const uint32_t rho_max[6]={2130,1720,1475,3072,1229,1024};
    CVWork *w=cv_work();
    for (uint32_t i=0;i<n;++i) {
        uint32_t d=cv_pulse(tape+i,g_cav_soft[i],0,0,0);
        w->best[i]=cv_spin(d);
        w->field[i]=(uint32_t)cv_decode(d);
    }
    uint32_t best=cav_count_unsat(m,w->best);
    *initial=*after_bethe=best;
    for (uint32_t t=0;t<g_cav_ntemps && best;++t) {
        if (t) for (uint32_t i=0;i<n;++i)
            w->field[i]=(uint32_t)cv_decode(cv_pulse(tape+i,g_cav_soft[i],0,0,0));
        for (unsigned bp=0;bp<2U && best;++bp) {
            uint32_t steps=bp?bp_steps:bethe;
            if (!steps) {
                if (!bp && best<*after_bethe) *after_bethe=best;
                continue;
            }
            for (uint32_t j=0;j<3U*m;++j) w->u[j]=0;
            for (uint32_t i=0;i<n;++i) {
                w->sum[i]=0;
                w->prior[i]=(int16_t)cv_atanh(cv_clip((int32_t)w->field[i],32600));
                w->reinf[i]=bp?(int16_t)(35*w->prior[i]/100):0;
            }
            for (uint32_t step=0;step<steps && best;++step) {
                int32_t scale=(bp?22938:lam[t])+(int32_t)(((bp?9502U:7864U)*step)/(steps>1U?steps-1U:1U));
                int32_t rho=bp && step>=6U?(int32_t)((rho_max[t]*(step-6U))/(steps-6U)):0;
                int32_t prior=bp?(step<8U?(int32_t)(1228U*(8U-step)/8U):0):
                                   (step<6U?(int32_t)(1024U*(6U-step)/6U):0);
                for (uint32_t i=0;i<n;++i) {
                    int32_t mag=(int32_t)w->field[i];
                    if (!bp && corrupt && step==(bethe>>1))
                        mag=cv_decode(cv_pulse(tape+i,mag,CV_OCCUPIED?w->sum[i]:0,
                                                0x3a5c1234U+(0x80000000U*(i&1U)),0));
                    int32_t h=cv_atanh(mag)+((prior*w->prior[i])>>12)+((rho*w->reinf[i])>>12);
                    w->sum[i]-=h;
                    w->field[i]=(uint32_t)h-(CV_OCCUPIED?tape[i]:0U);
                }
                if (bp) cv_sweep(tape,w,m,step&1U,1,scale);
                else cv_sweep(tape,w,m,step&1U,0,scale);
                for (uint32_t i=0;i<n;++i) {
                    /* S' = S - H_start + H_end. No incidence rescan. */
                    w->sum[i]+=CV_READ(i);
                    int32_t f=cv_clip(w->sum[i]+((rho*w->reinf[i])>>12),bp?26624:24576);
                    if (bp) w->reinf[i]=(int16_t)((3*w->reinf[i]+f)>>2);
                    int32_t mag=cv_tanh(f);
#if CV_OCCUPIED
                    w->field[i]=(uint32_t)mag;
                    w->hard[i]=mag>0?1:-1;
#else
                    uint32_t d=cv_pulse(tape+i,mag,0,0,0);
                    w->field[i]=(uint32_t)cv_decode(d);
                    w->hard[i]=cv_spin(d);
#endif
                }
                CV_OBSERVE(t,bp,step,n,m,w,tape);
                uint32_t now=cav_count_unsat(m,w->hard);
                if (now<best) {
                    best=now;
                    for (uint32_t i=0;i<n;++i) w->best[i]=w->hard[i];
                }
            }
#if CV_OCCUPIED
            /* Independent of field offsets and sums. Even an early
             * solution must pay this inverse before leaving the stage. */
            for (uint32_t j=0;j<m;++j)
                for (unsigned a=0;a<3U;++a)
                    tape[g_cav_v[j][a]]-=(uint32_t)w->u[3U*j+a];
#endif
            CV_CLOSED(t,bp,n,tape);
            if (!bp && best<*after_bethe) *after_bethe=best;
        }
    }
    if (corrupt || skip) {
        for (uint32_t i=0;i<n;++i) {
            uint32_t mask=corrupt?0x80000000U*((i+1U)&1U):0;
            uint32_t d=cv_pulse(tape+i,(int32_t)w->field[i],0,mask,skip);
            if (corrupt) w->best[i]=cv_spin(d);
        }
        if (corrupt) best=cav_count_unsat(m,w->best);
    }
    *final=best;
}
#undef CV_ADD
#undef CV_READ
