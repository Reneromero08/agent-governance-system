/* OP11 stages B and C after the original structural K2 iteration.
 * Single caller. Leave words 4000..4095 alone. Explicitly charge both
 * high tails to the extended experiment. No change to the guest ABI.
 * The 48-by-n trace is an optional verifier output. */
#ifndef V16_SPARSE_SOLVER_H
#define V16_SPARSE_SOLVER_H
static int32_t sp_u[2][K2_MAX_N], sp_nu[K2_MAX_N], sp_inv[K2_MAX_N];
static int64_t sp_sum[K2_MAX_N];

static uint32_t sp_advance(uint32_t count) {
    uint32_t state=PP_SEED, a=1664525U,b=1013904223U;
    while (count) {
        if (count&1U) state=a*state+b;
        count>>=1;
        b*=a+1U;
        a*=a;
    }
    return state;
}

static int sp_weights(uint32_t n,const uint32_t *offsets,PowerCell *cells,uint32_t count) {
    for (uint32_t i=0;i<n;++i) {
        uint32_t deg=offsets[i+1U]-offsets[i];
        if (deg>255U) return 0;
        sp_inv[i]=(int32_t)(262144U/k2_isqrt32((deg+4U)*4096U));
    }
    /* The cells are in lexicographic order, so this cursor advances
     * n times in total. Both orientations use the low endpoint first. */
    uint32_t row=0,base=0;
    for (uint32_t k=0;k<count;++k) {
        uint32_t key=cells[k].key;
        if (key>=n*(n-1U)/2U || (k && cells[k-1U].key>=key)) return 0;
        while (key>=base+(n-1U-row)) {
            base+=n-1U-row;
            ++row;
        }
        uint32_t j=row+1U+key-base;
        int32_t v=cells[k].x;
        if (v>240) v=240;
        else if (v< -240) v= -240;
        cells[k].x=(int32_t)((((int64_t)v*sp_inv[row])>>12)*sp_inv[j]>>12);
        cells[k].y=(int32_t)((row<<16)|j);
    }
    return 1;
}

static int sp_extremes(uint32_t n,uint32_t m,PowerCell *cells,uint32_t count,
                       uint32_t *out,int32_t *trace) {
    uint32_t rng=sp_advance(n*(n-1U)/2U);
    int32_t diag=0;
    for (uint32_t mode=0;mode<2;++mode) {
        int32_t *u=sp_u[mode];
        for (uint32_t i=0;i<n;++i) {
            rng=rng*1664525U+1013904223U;
            u[i]=(int32_t)((rng>>20)&2047U)-1024;
        }
        for (uint32_t it=0;it<24;++it) {
            for (uint32_t i=0;i<n;++i) sp_sum[i]=(int64_t)diag*u[i];
            for (uint32_t k=0;k<count;++k) {
                uint32_t edge=(uint32_t)cells[k].y;
                uint32_t i=edge>>16,j=edge&65535U;
                int32_t w=cells[k].x;
                sp_sum[i]+=(int64_t)w*u[j];
                sp_sum[j]+=(int64_t)w*u[i];
            }
            uint64_t norm2=0,u2=0;
            int64_t ray=0;
            for (uint32_t i=0;i<n;++i) {
                int64_t v=sp_sum[i]>>10;
                if (v<INT32_MIN || v>INT32_MAX) return 0;
                sp_nu[i]=(int32_t)v;
                uint64_t sq=(uint64_t)(v*v);
                if (UINT64_MAX-norm2<sq) return 0;
                norm2+=sq;
                if (mode==0 && it==23) {
                    ray+=v*u[i];
                    u2+=(uint64_t)((int64_t)u[i]*u[i]);
                }
            }
            uint32_t norm=k2_isqrt64(norm2);
            if (!norm) norm=1;
            if (mode==0 && it==23) {
                uint32_t unorm=k2_isqrt64(u2),sh=0;
                while ((norm>>sh)>65535U || (unorm>>sh)>65535U) ++sh;
                uint32_t d=unorm>>sh;
                uint32_t lam=((norm>>sh)*1280U)/(d?d:1U);
                diag=ray>=0?-(int32_t)lam:(int32_t)lam;
            }
            uint32_t sh=0;
            while ((norm>>sh)>32767U) ++sh;
            uint32_t inv=(32768U*512U)/(norm>>sh);
            for (uint32_t i=0;i<n;++i) {
                int64_t next=((int64_t)(sp_nu[i]>>sh)*inv)>>12;
                if (next< -8192 || next>8192) return 0;
                u[i]=(int32_t)next;
                if (trace) trace[(mode*24U+it)*n+i]=u[i];
            }
        }
        out[mode]=k2_orient_and_score_evec(n,m,u);
    }
    out[2]=out[1]<out[0]?out[1]:out[0];
    out[7]=(uint32_t)diag;
    return 1;
}

/* The same witness selection and both diagnostic calls as revision 2.
 * Report both search attempts. Keep the first seed on ties. */
static void sp_cavity(uint32_t n,uint32_t m,const int32_t *u,const int32_t *v,
                      volatile uint32_t *t,volatile uint32_t *kill,uint32_t bethe,uint32_t bp,
                      uint32_t *out,int8_t *witness) {
    uint32_t initial=0,after=0,final=0;
    k2_evec_to_soft_q15(n,u);
    cav_run_on_dirty_tape(t,n,m,bethe,bp,0,0,&initial,&after,&final);
    for (uint32_t i=0;i<n;++i) witness[i]=g_cav_best[i];
    out[8]=final; out[9]=UINT32_MAX;
    out[10]=after; out[11]=UINT32_MAX;
    if (final) {
        uint32_t f2,b2;
        k2_evec_to_soft_q15(n,v);
        cav_run_on_dirty_tape(t,n,m,bethe,bp,0,0,&initial,&b2,&f2);
        out[9]=f2; out[11]=b2;
        if (f2<final) {
            final=f2; after=b2;
            for (uint32_t i=0;i<n;++i) witness[i]=g_cav_best[i];
        } else k2_evec_to_soft_q15(n,u);
    }
    out[3]=after; out[4]=final;
    uint32_t unused=0;
    cav_run_on_dirty_tape(kill,n,m,bethe,bp,1,0,&initial,&unused,out+5);
    /* Compare all logical words for the intentional skipped restoration.
     * The harness also compares full diagnostic bytes to the control. */
    cav_run_on_dirty_tape(kill,n,m,8U,0U,0,1,&initial,&unused,&final);
    out[6]=0;
    for (uint32_t i=0;i<n;++i)
        if (kill[SP_AT(i)]!=g_cav_base[i]) out[6]=1;
}

static void sp_unpack(const int16_t *lit,uint32_t m) {
    for (uint32_t i=0;i<m;++i) {
        int8_t s=1;
        for (uint32_t j=0;j<3;++j) {
            int32_t z=lit[3*i+j];
            g_cav_v[i][j]=(int16_t)(pp_abs(z)-1U);
            g_cav_s[i][j]=z>0?1:-1;
            s=(int8_t)(s*g_cav_s[i][j]);
        }
        g_cav_bc[i]=s;
    }
}

int sp_solve(uint32_t n,uint32_t m,const int16_t *lit,uint32_t bytes,uint32_t *work,uint32_t words,
             PowerTerm *terms,PowerCell *cells,uint32_t cap,uint32_t *meta,
             volatile uint32_t *t,volatile uint32_t *kill,uint32_t length,uint32_t bethe,uint32_t bp,
             uint32_t *out,int8_t *witness,int32_t *trace) {
    if (n>K2_MAX_N || m>CAV_MAX_CLAUSES || length<4096U || length<n+96U ||
        bethe>256U || bp>256U) return -20;
    int status=pp_plan(n,m,lit,bytes,work,words,terms,cells,cap,meta);
    if (status!=1) return status;
    for (uint32_t k=0;k<12U;++k) {
        uint32_t stats[3];
        status=pp_step(terms,cells,meta,t,k,stats);
        if (status!=1) return status;
    }
    sp_unpack(lit,m);
    if (!sp_weights(n,work,cells,meta[1])) return -21;
    if (!sp_extremes(n,m,cells,meta[1],out,trace)) return -22;
    unsigned best=out[1]<out[0];
    sp_cavity(n,m,sp_u[best],sp_u[best^1U],t,kill,bethe,bp,out,witness);
    return cav_count_unsat(m,witness)==out[4]?1:-23;
}
#endif
