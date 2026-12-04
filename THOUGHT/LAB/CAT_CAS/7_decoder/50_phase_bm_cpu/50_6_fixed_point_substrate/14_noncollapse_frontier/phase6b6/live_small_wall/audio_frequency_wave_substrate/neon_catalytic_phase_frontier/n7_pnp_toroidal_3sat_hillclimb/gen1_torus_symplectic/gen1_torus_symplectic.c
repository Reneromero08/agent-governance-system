/*
 * gen1_torus_symplectic.c
 *
 * Gen-1 Track 1 Continuous-Phase Toroidal 3-SAT Solvers (8-Lane AVX2 Engine):
 *   1. GEN1A_LOG_RENORM_S1      : First-order renormalized S^1 phase flow on
 *                                 T^n = (S^1)^n with linear-drift + excess
 *                                 mean-normalized & peak-renormalized clause
 *                                 weighting, active signed geodesic phase torque
 *                                 (zero pole stall), softmin/exact-product hybrid
 *                                 clause potential, elastic break-aware rigidity,
 *                                 Floquet rigidity breathing, defect-localized
 *                                 perturbation/population annealing, and Cayley
 *                                 SO(2) integration with O(deg) UNSAT tracking.
 *   2. GEN1B_SYMPLECTIC_ROTOR_S1: Second-order inertial symplectic rotor dynamics
 *                                 on T^n = (S^1)^n via BAOAB velocity-Verlet /
 *                                 Leapfrog with Strang-split self-localizing
 *                                 Berendsen-quenched & Floquet-modulated viscous
 *                                 damping, winding-aligned pole-escape torque,
 *                                 dual clause memory, and 8-replica AVX2 ladder.
 *
 * ZERO-CHEAT GUARANTEE:
 *   Single-threaded pure C + AVX2. Solvers receive ONLY (const CNF *cnf, ...).
 *   Every returned witness is verified via cnf_count_unsat == 0.
 */

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../bench_harness.h"
#pragma GCC diagnostic pop

#include <immintrin.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define NLANES 8

static __m256 *alloc_m256(size_t count) {
    size_t n = count > 0 ? count : 1;
    void *ptr = aligned_alloc(32, n * sizeof(__m256));
    if (!ptr) { fprintf(stderr, "aligned_alloc failed\n"); exit(1); }
    return (__m256*)ptr;
}

static float env_f(const char *name, float defv) {
    const char *v = getenv(name);
    return (v && *v) ? (float)atof(v) : defv;
}

/* Fast 23-bit reciprocal via _mm256_rcp_ps + 1 Newton-Raphson step */
static inline __m256 fast_rcp_nr(__m256 x) {
    __m256 r = _mm256_rcp_ps(x);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, _mm256_set1_ps(2.0f)));
}

/* ============================================================================
 * Shared Compact Clauses & 8-Lane Incremental O(deg) Exact UNSAT Tracker
 * ============================================================================ */

typedef struct {
    int v0, v1, v2;
    float hq0, hq1, hq2; /* 0.5f * sign_j */
} Clause3;

typedef struct {
    int v0, v1;
    float hq0, hq1;
    int len;
} ClauseSmall;

typedef struct {
    int n, m;
    int m3, m_small;
    Clause3 *cl3;
    ClauseSmall *cl_small;
    uint8_t *sign_mask;            /* bit L = 1 iff lane L has sign -1 (c < 0) */
    int16_t *unsat_deg_t;          /* transposed [v * 8 + L], 32-byte aligned */
    uint8_t *sat_cnt[NLANES];
    int *unsat_list[NLANES];
    int *unsat_pos[NLANES];
    int n_unsat[NLANES];
} PhaseTracker8;

static void tracker8_init(PhaseTracker8 *tr, const CNF *cnf) {
    tr->n = cnf->n;
    tr->m = cnf->m;
    int m3 = 0, ms = 0;
    for (int c = 0; c < cnf->m; ++c) {
        if (cnf->cl[c].len == 3) m3++;
        else ms++;
    }
    tr->m3 = m3;
    tr->m_small = ms;
    tr->cl3 = (Clause3*)malloc((size_t)(m3 > 0 ? m3 : 1) * sizeof(Clause3));
    tr->cl_small = (ClauseSmall*)malloc((size_t)(ms > 0 ? ms : 1) * sizeof(ClauseSmall));
    tr->sign_mask = (uint8_t*)calloc((size_t)cnf->n, sizeof(uint8_t));

    size_t udeg_bytes = ((size_t)cnf->n * NLANES * sizeof(int16_t) + 31u) & ~31u;
    tr->unsat_deg_t = (int16_t*)aligned_alloc(32, udeg_bytes > 0 ? udeg_bytes : 32);
    memset(tr->unsat_deg_t, 0, udeg_bytes);

    for (int L = 0; L < NLANES; ++L) {
        tr->sat_cnt[L]    = (uint8_t*)malloc((size_t)cnf->m * sizeof(uint8_t));
        tr->unsat_list[L] = (int*)malloc((size_t)(cnf->m + 1) * sizeof(int));
        tr->unsat_pos[L]  = (int*)malloc((size_t)cnf->m * sizeof(int));
        tr->n_unsat[L]    = 0;
    }

    int i3 = 0, is = 0;
    for (int c = 0; c < cnf->m; ++c) {
        const Clause *cl = &cnf->cl[c];
        if (cl->len == 3) {
            tr->cl3[i3].v0  = cl->var[0];
            tr->cl3[i3].v1  = cl->var[1];
            tr->cl3[i3].v2  = cl->var[2];
            tr->cl3[i3].hq0 = 0.5f * (float)cl->sign[0];
            tr->cl3[i3].hq1 = 0.5f * (float)cl->sign[1];
            tr->cl3[i3].hq2 = 0.5f * (float)cl->sign[2];
            i3++;
        } else {
            tr->cl_small[is].v0  = cl->len > 0 ? cl->var[0] : 0;
            tr->cl_small[is].v1  = cl->len > 1 ? cl->var[1] : 0;
            tr->cl_small[is].hq0 = cl->len > 0 ? 0.5f * (float)cl->sign[0] : 0.0f;
            tr->cl_small[is].hq1 = cl->len > 1 ? 0.5f * (float)cl->sign[1] : 0.0f;
            tr->cl_small[is].len = cl->len;
            is++;
        }
    }
}

static void tracker8_free(PhaseTracker8 *tr) {
    free(tr->cl3);
    free(tr->cl_small);
    free(tr->sign_mask);
    free(tr->unsat_deg_t);
    for (int L = 0; L < NLANES; ++L) {
        free(tr->sat_cnt[L]);
        free(tr->unsat_list[L]);
        free(tr->unsat_pos[L]);
    }
}

static void tracker8_sync_lane(PhaseTracker8 *tr, const CNF *cnf, const __m256 *c_val, int L) {
    const int n = tr->n, m = tr->m;
    const uint8_t bit = (uint8_t)(1u << L);
    int16_t *udeg_t = tr->unsat_deg_t;
    uint8_t *scnt = tr->sat_cnt[L];
    int *ulist = tr->unsat_list[L];
    int *upos = tr->unsat_pos[L];

    for (int i = 0; i < n; ++i) {
        uint8_t sm = (uint8_t)_mm256_movemask_ps(c_val[i]);
        if (sm & bit) tr->sign_mask[i] |= bit;
        else          tr->sign_mask[i] &= (uint8_t)(~bit);
        udeg_t[i * NLANES + L] = 0;
    }

    int nu = 0;
    for (int c = 0; c < m; ++c) {
        const Clause *cl = &cnf->cl[c];
        int sc = 0;
        for (int j = 0; j < cl->len; ++j) {
            int8_t sv = (tr->sign_mask[cl->var[j]] & bit) ? -1 : 1;
            if (sv == cl->sign[j]) sc++;
        }
        scnt[c] = (uint8_t)sc;
        if (sc == 0) {
            upos[c] = nu;
            ulist[nu++] = c;
            for (int j = 0; j < cl->len; ++j) udeg_t[cl->var[j] * NLANES + L]++;
        } else {
            upos[c] = -1;
        }
    }
    tr->n_unsat[L] = nu;
}

static inline void tracker8_flip_var_lane(PhaseTracker8 *tr, const CNF *cnf,
                                          int v, int L, int8_t new_sign) {
    const int start = cnf->occ_off[v];
    const int end = cnf->occ_off[v + 1];
    const int *occ_cl = cnf->occ_cl;
    const int *occ_sign = cnf->occ_sign;
    uint8_t *scnt = tr->sat_cnt[L];
    int *ulist = tr->unsat_list[L];
    int *upos = tr->unsat_pos[L];
    int16_t *udeg_t = tr->unsat_deg_t;
    int nu = tr->n_unsat[L];

    for (int idx = start; idx < end; ++idx) {
        int c = occ_cl[idx];
        int sc = scnt[c];
        if (new_sign == occ_sign[idx]) {
            if (sc == 0) {
                int pos = upos[c];
                int last_c = ulist[--nu];
                ulist[pos] = last_c;
                upos[last_c] = pos;
                upos[c] = -1;
                const Clause *cl = &cnf->cl[c];
                for (int j = 0; j < cl->len; ++j) udeg_t[cl->var[j] * NLANES + L]--;
            }
            scnt[c] = (uint8_t)(sc + 1);
        } else {
            scnt[c] = (uint8_t)(sc - 1);
            if (sc == 1) {
                upos[c] = nu;
                ulist[nu++] = c;
                const Clause *cl = &cnf->cl[c];
                for (int j = 0; j < cl->len; ++j) udeg_t[cl->var[j] * NLANES + L]++;
            }
        }
    }
    tr->n_unsat[L] = nu;
}

static void tracker8_extract_assign(const PhaseTracker8 *tr, int L, int8_t *out_assign) {
    const uint8_t bit = (uint8_t)(1u << L);
    for (int i = 0; i < tr->n; ++i) {
        out_assign[i] = (tr->sign_mask[i] & bit) ? -1 : 1;
    }
}

/* Exact rational Cayley SO(2) rotation for all 8 lanes in parallel */
static inline void cayley_rotate_avx2(__m256 *c_ptr, __m256 *s_ptr, __m256 dth) {
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one  = _mm256_set1_ps(1.0f);
    const __m256 one5 = _mm256_set1_ps(1.5f);

    __m256 t   = _mm256_mul_ps(half, dth);
    __m256 t2  = _mm256_mul_ps(t, t);
    __m256 inv = fast_rcp_nr(_mm256_add_ps(one, t2));
    __m256 cd  = _mm256_mul_ps(_mm256_sub_ps(one, t2), inv);
    __m256 sd  = _mm256_mul_ps(_mm256_add_ps(t, t), inv);

    __m256 c   = *c_ptr;
    __m256 s   = *s_ptr;
    __m256 nc  = _mm256_fmsub_ps(c, cd, _mm256_mul_ps(s, sd));
    __m256 ns  = _mm256_fmadd_ps(s, cd, _mm256_mul_ps(c, sd));

    __m256 r2  = _mm256_fmadd_ps(nc, nc, _mm256_mul_ps(ns, ns));
    __m256 fix = _mm256_fnmadd_ps(half, r2, one5);
    *c_ptr = _mm256_mul_ps(nc, fix);
    *s_ptr = _mm256_mul_ps(ns, fix);
}

static inline void scalar_cayley_lane(__m256 *c_arr, __m256 *s_arr, int v, int L, float dth) {
    float ca[8] __attribute__((aligned(32)));
    float sa[8] __attribute__((aligned(32)));
    _mm256_store_ps(ca, c_arr[v]);
    _mm256_store_ps(sa, s_arr[v]);
    float t = 0.5f * dth, t2 = t * t, inv = 1.0f / (1.0f + t2);
    float cd = (1.0f - t2) * inv, sd = (2.0f * t) * inv;
    float nc = ca[L] * cd - sa[L] * sd;
    float ns = sa[L] * cd + ca[L] * sd;
    float fix = 1.5f - 0.5f * (nc * nc + ns * ns);
    ca[L] = nc * fix;
    sa[L] = ns * fix;
    c_arr[v] = _mm256_load_ps(ca);
    s_arr[v] = _mm256_load_ps(sa);
}

/* ============================================================================
 * 100% Branchless 8-Lane AVX2 Fused Clause Potential + Dual Memory Kernel
 * ============================================================================ */

static void eval_clauses_avx2(const PhaseTracker8 *tr,
                              const __m256 * restrict c_val,
                              __m256 * restrict F,
                              __m256 * restrict xs,
                              __m256 * restrict xl,
                              __m256 v_dt_mem,
                              __m256 v_inv_ex_scale,
                              __m256 v_alpha, __m256 v_beta,
                              __m256 v_gamma_th, __m256 v_delta_th,
                              __m256 v_eps_xs, __m256 v_zeta,
                              __m256 v_lam_p, __m256 v_lam_g,
                              __m256 v_rig_min2, __m256 v_xl_dec,
                              __m256 v_wbin, __m256 v_wunit,
                              __m256 *out_max_xl, __m256 *out_sum_ex) {
    const int m3 = tr->m3;
    const int ms = tr->m_small;
    const Clause3 * restrict cl3 = tr->cl3;
    const ClauseSmall * restrict cls = tr->cl_small;
    const int do_pf = (tr->n > 512);

    const __m256 zero = _mm256_setzero_ps();
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one  = _mm256_set1_ps(1.0f);
    const __m256 two  = _mm256_set1_ps(2.0f);
    const __m256 all_ones = _mm256_castsi256_ps(_mm256_set1_epi32(-1));

    const __m256 v_one_m_lamp = _mm256_sub_ps(one, v_lam_p);
    const __m256 v_one_m_lamg = _mm256_sub_ps(one, v_lam_g);
    const __m256 v_one_m_rig  = _mm256_sub_ps(one, v_rig_min2);
    const __m256 v_dt_beta    = _mm256_mul_ps(v_dt_mem, v_beta);
    const __m256 v_dt_alpha   = _mm256_mul_ps(v_dt_mem, v_alpha);
    const __m256 v_keep_xl    = _mm256_fnmadd_ps(v_dt_mem, v_xl_dec, one);

    __m256 v_max_xl = one;
    __m256 v_sum_ex = zero;

    for (int i = 0; i < m3; ++i) {
        if (do_pf && i + 4 < m3) {
            _mm_prefetch((const char*)&c_val[cl3[i + 4].v0], _MM_HINT_T0);
            _mm_prefetch((const char*)&c_val[cl3[i + 4].v1], _MM_HINT_T0);
            _mm_prefetch((const char*)&c_val[cl3[i + 4].v2], _MM_HINT_T0);
            _mm_prefetch((const char*)&F[cl3[i + 4].v0], _MM_HINT_T0);
            _mm_prefetch((const char*)&F[cl3[i + 4].v1], _MM_HINT_T0);
            _mm_prefetch((const char*)&F[cl3[i + 4].v2], _MM_HINT_T0);
        }

        const int v0 = cl3[i].v0;
        const int v1 = cl3[i].v1;
        const int v2 = cl3[i].v2;
        const __m256 hq0 = _mm256_set1_ps(cl3[i].hq0);
        const __m256 hq1 = _mm256_set1_ps(cl3[i].hq1);
        const __m256 hq2 = _mm256_set1_ps(cl3[i].hq2);

        const __m256 u0 = _mm256_fnmadd_ps(hq0, c_val[v0], half);
        const __m256 u1 = _mm256_fnmadd_ps(hq1, c_val[v1], half);
        const __m256 u2 = _mm256_fnmadd_ps(hq2, c_val[v2], half);

        const __m256 a    = _mm256_min_ps(u0, u1);
        const __m256 b    = _mm256_max_ps(u0, u1);
        const __m256 min1 = _mm256_min_ps(a, u2);
        const __m256 tmp  = _mm256_max_ps(a, u2);
        const __m256 min2 = _mm256_min_ps(b, tmp);

        const __m256 m0 = _mm256_cmp_ps(u0, min1, _CMP_EQ_OQ);
        const __m256 m1 = _mm256_andnot_ps(m0, _mm256_cmp_ps(u1, min1, _CMP_EQ_OQ));
        const __m256 m2 = _mm256_andnot_ps(_mm256_or_ps(m0, m1), all_ones);

        const __m256 xsm = xs[i];
        const __m256 xlm = xl[i];
        const __m256 exm = _mm256_sub_ps(xlm, one);
        const __m256 w_eff = _mm256_fmadd_ps(exm, v_inv_ex_scale, one);
        const __m256 wG = _mm256_mul_ps(w_eff, xsm);

        const __m256 m2c = _mm256_min_ps(_mm256_add_ps(min2, min2), one);
        const __m256 elast = _mm256_fmadd_ps(v_rig_min2, m2c, v_one_m_rig);
        const __m256 wRe2 = _mm256_mul_ps(
            _mm256_add_ps(min1, min1),
            _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(one, xsm), elast),
                          _mm256_fmadd_ps(v_zeta, w_eff, one)));

        const __m256 om0 = _mm256_blendv_ps(min1, min2, m0);
        const __m256 om1 = _mm256_blendv_ps(min1, min2, m1);
        const __m256 om2 = _mm256_blendv_ps(min1, min2, m2);

        const __m256 g0 = _mm256_fmadd_ps(v_lam_g, _mm256_mul_ps(u1, u2), _mm256_mul_ps(v_one_m_lamg, om0));
        const __m256 g1 = _mm256_fmadd_ps(v_lam_g, _mm256_mul_ps(u0, u2), _mm256_mul_ps(v_one_m_lamg, om1));
        const __m256 g2 = _mm256_fmadd_ps(v_lam_g, _mm256_mul_ps(u0, u1), _mm256_mul_ps(v_one_m_lamg, om2));

        const __m256 f0 = _mm256_fmadd_ps(wG, g0, _mm256_and_ps(m0, wRe2));
        const __m256 f1 = _mm256_fmadd_ps(wG, g1, _mm256_and_ps(m1, wRe2));
        const __m256 f2 = _mm256_fmadd_ps(wG, g2, _mm256_and_ps(m2, wRe2));

        F[v0] = _mm256_fmadd_ps(hq0, f0, F[v0]);
        F[v1] = _mm256_fmadd_ps(hq1, f1, F[v1]);
        F[v2] = _mm256_fmadd_ps(hq2, f2, F[v2]);

        const __m256 prod_u = _mm256_mul_ps(_mm256_mul_ps(u0, u1), u2);
        const __m256 Cm = _mm256_fmadd_ps(v_lam_p, prod_u, _mm256_mul_ps(v_one_m_lamp, min1));

        __m256 nxs = _mm256_fmadd_ps(v_dt_beta,
                                     _mm256_mul_ps(_mm256_add_ps(xsm, v_eps_xs),
                                                   _mm256_sub_ps(Cm, v_gamma_th)),
                                     xsm);
        xs[i] = _mm256_min_ps(one, _mm256_max_ps(zero, nxs));

        __m256 nl = _mm256_fmadd_ps(v_dt_alpha, _mm256_sub_ps(Cm, v_delta_th),
                                    _mm256_fmadd_ps(exm, v_keep_xl, one));
        nl = _mm256_max_ps(one, nl);
        xl[i] = nl;
        v_max_xl = _mm256_max_ps(v_max_xl, nl);
        v_sum_ex = _mm256_add_ps(v_sum_ex, _mm256_sub_ps(nl, one));
    }

    for (int j = 0; j < ms; ++j) {
        const int idx = m3 + j;
        const __m256 xsm = xs[idx];
        const __m256 xlm = xl[idx];
        const __m256 exm = _mm256_sub_ps(xlm, one);
        const __m256 w_eff = _mm256_fmadd_ps(exm, v_inv_ex_scale, one);
        __m256 Cm;

        if (cls[j].len == 2) {
            const int v0 = cls[j].v0, v1 = cls[j].v1;
            const __m256 hq0 = _mm256_set1_ps(cls[j].hq0);
            const __m256 hq1 = _mm256_set1_ps(cls[j].hq1);
            const __m256 u0 = _mm256_fnmadd_ps(hq0, c_val[v0], half);
            const __m256 u1 = _mm256_fnmadd_ps(hq1, c_val[v1], half);
            const __m256 m0 = _mm256_cmp_ps(u0, u1, _CMP_LE_OQ);
            const __m256 min1 = _mm256_min_ps(u0, u1);
            const __m256 min2 = _mm256_max_ps(u0, u1);
            Cm = _mm256_fmadd_ps(v_lam_p, _mm256_mul_ps(u0, u1), _mm256_mul_ps(v_one_m_lamp, min1));
            const __m256 wG = _mm256_mul_ps(v_wbin, _mm256_mul_ps(w_eff, xsm));
            const __m256 m2c = _mm256_min_ps(_mm256_add_ps(min2, min2), one);
            const __m256 elast = _mm256_fmadd_ps(v_rig_min2, m2c, v_one_m_rig);
            const __m256 wRe2 = _mm256_mul_ps(
                _mm256_mul_ps(two, v_wbin),
                _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(one, xsm), elast),
                              _mm256_mul_ps(_mm256_fmadd_ps(v_zeta, w_eff, one), min1)));
            const __m256 f0 = _mm256_fmadd_ps(wG, u1, _mm256_and_ps(m0, wRe2));
            const __m256 f1 = _mm256_fmadd_ps(wG, u0, _mm256_andnot_ps(m0, wRe2));
            F[v0] = _mm256_fmadd_ps(hq0, f0, F[v0]);
            F[v1] = _mm256_fmadd_ps(hq1, f1, F[v1]);
        } else {
            const int v0 = cls[j].v0;
            const __m256 hq0 = _mm256_set1_ps(cls[j].hq0);
            const __m256 u0 = _mm256_fnmadd_ps(hq0, c_val[v0], half);
            Cm = u0;
            const __m256 wG = _mm256_mul_ps(v_wunit, _mm256_mul_ps(w_eff, xsm));
            const __m256 f0 = _mm256_fmadd_ps(
                _mm256_mul_ps(two, v_wunit),
                _mm256_mul_ps(_mm256_sub_ps(one, xsm),
                              _mm256_mul_ps(_mm256_fmadd_ps(v_zeta, w_eff, one), u0)),
                wG);
            F[v0] = _mm256_fmadd_ps(hq0, f0, F[v0]);
        }

        __m256 nxs = _mm256_fmadd_ps(v_dt_beta,
                                     _mm256_mul_ps(_mm256_add_ps(xsm, v_eps_xs),
                                                   _mm256_sub_ps(Cm, v_gamma_th)),
                                     xsm);
        xs[idx] = _mm256_min_ps(one, _mm256_max_ps(zero, nxs));

        __m256 nl = _mm256_fmadd_ps(v_dt_alpha, _mm256_sub_ps(Cm, v_delta_th),
                                    _mm256_fmadd_ps(exm, v_keep_xl, one));
        nl = _mm256_max_ps(one, nl);
        xl[idx] = nl;
        v_max_xl = _mm256_max_ps(v_max_xl, nl);
        v_sum_ex = _mm256_add_ps(v_sum_ex, _mm256_sub_ps(nl, one));
    }

    *out_max_xl = v_max_xl;
    *out_sum_ex = v_sum_ex;
}

/* Defect-localized population-annealing clone: perturbs ONLY the frustrated cluster + 1-hop neighbors */
static void clone_and_perturb_lane(PhaseTracker8 *tr, const CNF *cnf,
                                   __m256 *c_val, __m256 *s_val, __m256 *omega,
                                   __m256 *xs, __m256 *xl,
                                   int srcL, int dstL, uint64_t *rng) {
    const int n = tr->n, m = tr->m;
    float ca[8] __attribute__((aligned(32)));
    float sa[8] __attribute__((aligned(32)));
    float wa[8] __attribute__((aligned(32)));

    for (int i = 0; i < n; ++i) {
        _mm256_store_ps(ca, c_val[i]);
        _mm256_store_ps(sa, s_val[i]);
        ca[dstL] = ca[srcL];
        sa[dstL] = sa[srcL];
        c_val[i] = _mm256_load_ps(ca);
        s_val[i] = _mm256_load_ps(sa);
        if (omega) {
            _mm256_store_ps(wa, omega[i]);
            wa[dstL] = 0.5f * wa[srcL];
            omega[i] = _mm256_load_ps(wa);
        }
    }
    for (int c = 0; c < m; ++c) {
        _mm256_store_ps(ca, xs[c]);
        _mm256_store_ps(sa, xl[c]);
        ca[dstL] = ca[srcL];
        sa[dstL] = 1.0f + 0.55f * (sa[srcL] - 1.0f);
        xs[c] = _mm256_load_ps(ca);
        xl[c] = _mm256_load_ps(sa);
    }

    int nu = tr->n_unsat[srcL];
    int n_pick = nu < 20 ? nu : 20;
    for (int k = 0; k < n_pick; ++k) {
        int c = tr->unsat_list[srcL][sat_rng_next(rng) % (uint64_t)nu];
        const Clause *cl = &cnf->cl[c];
        for (int j = 0; j < cl->len; ++j) {
            int v = cl->var[j];
            scalar_cayley_lane(c_val, s_val, v, dstL, (float)(3.14159 * (sat_rng_u01(rng) - 0.5)));
            int deg = cnf->occ_off[v + 1] - cnf->occ_off[v];
            if (deg > 0) {
                int c2 = cnf->occ_cl[cnf->occ_off[v] + (int)(sat_rng_next(rng) % (uint64_t)deg)];
                const Clause *cl2 = &cnf->cl[c2];
                int v2 = cl2->var[sat_rng_next(rng) % (uint64_t)cl2->len];
                scalar_cayley_lane(c_val, s_val, v2, dstL, (float)(2.2 * (sat_rng_u01(rng) - 0.5)));
            }
        }
    }
    tracker8_sync_lane(tr, cnf, c_val, dstL);
}

static void reset_random_lane(PhaseTracker8 *tr, const CNF *cnf,
                              __m256 *c_val, __m256 *s_val, __m256 *omega,
                              __m256 *xs, __m256 *xl, int L, uint64_t *rng) {
    const int n = tr->n, m = tr->m;
    float ca[8] __attribute__((aligned(32)));
    float sa[8] __attribute__((aligned(32)));
    float wa[8] __attribute__((aligned(32)));
    for (int i = 0; i < n; ++i) {
        double th = 2.0 * M_PI * sat_rng_u01(rng);
        _mm256_store_ps(ca, c_val[i]);
        _mm256_store_ps(sa, s_val[i]);
        ca[L] = (float)cos(th);
        sa[L] = (float)sin(th);
        c_val[i] = _mm256_load_ps(ca);
        s_val[i] = _mm256_load_ps(sa);
        if (omega) {
            _mm256_store_ps(wa, omega[i]);
            wa[L] = (float)(0.4 * (sat_rng_u01(rng) - 0.5));
            omega[i] = _mm256_load_ps(wa);
        }
    }
    for (int c = 0; c < m; ++c) {
        _mm256_store_ps(ca, xs[c]);
        _mm256_store_ps(sa, xl[c]);
        ca[L] = 0.5f;
        sa[L] = 1.0f;
        xs[c] = _mm256_load_ps(ca);
        xl[c] = _mm256_load_ps(sa);
    }
    tracker8_sync_lane(tr, cnf, c_val, L);
}

/* ============================================================================
 * SOLVER 1: GEN1A_LOG_RENORM_S1
 * ============================================================================ */

static SolveResult solve_gen1a_log_renorm_s1(const CNF *cnf, int8_t *out_assign,
                                             double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec();
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    const int n = cnf->n, m = cnf->m;
    uint64_t rng = seed ? seed : 0x6E1A5101ULL;

    const float pop_prob  = env_f("G1A_POP", 0.60f);
    const float max_dth_s = env_f("G1A_MAXDTH", 0.52f);
    const float kappa_s   = env_f("G1A_KAPPA", 1.0f);
    const float floq_per  = env_f("G1A_FPER", 1200.0f);

    /* Balanced 8-lane heterogeneous continuous-phase spectrum:
     * Lanes 0-3: Deep uninterrupted instanton lanes (crisp linear backbone memory)
     * Lanes 4-7: Mean-normalized fast-funnel + mild homeostatic decay + defect-local PA */
    const float alpha_arr[8]  __attribute__((aligned(32))) = { 5.0f,  5.0f,  6.0f,  5.0f,  6.0f,  8.0f,  5.5f,  7.0f };
    const float beta_arr[8]   __attribute__((aligned(32))) = {20.0f, 20.0f, 22.0f, 18.0f, 22.0f, 25.0f, 20.0f, 24.0f };
    const float gamma_arr[8]  __attribute__((aligned(32))) = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
    const float delta_arr[8]  __attribute__((aligned(32))) = { 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.07f, 0.05f, 0.06f };
    const float zeta_arr[8]   __attribute__((aligned(32))) = { 0.10f, 0.10f, 0.08f, 0.11f, 0.08f, 0.06f, 0.09f, 0.07f };
    const float lamp_arr[8]   __attribute__((aligned(32))) = { 0.15f, 0.10f, 0.15f, 0.15f, 0.15f, 0.20f, 0.10f, 0.15f };
    const float lamg_arr[8]   __attribute__((aligned(32))) = { 0.25f, 0.20f, 0.30f, 0.25f, 0.30f, 0.40f, 0.25f, 0.35f };
    const float rig_arr[8]    __attribute__((aligned(32))) = { 1.00f, 0.85f, 1.00f, 0.70f, 1.00f, 1.00f, 1.00f, 0.90f };
    const float xldec_arr[8]  __attribute__((aligned(32))) = { 0.00f, 0.00f, 0.00f, 0.00f, 0.004f,0.015f,0.002f,0.010f};
    const float xlcap_arr[8]  __attribute__((aligned(32))) = {400.0f,300.0f,220.0f,350.0f, 85.0f, 50.0f,140.0f, 65.0f };
    const float mnorm_arr[8]  __attribute__((aligned(32))) = { 0.0f,  0.0f,  8.0f,  0.0f,  3.5f,  2.5f,  5.0f,  3.0f };
    const float inv_fcap_a[8] __attribute__((aligned(32))) = { 0.0f,  1.0f/80.0f, 1.0f/45.0f, 0.0f, 1.0f/25.0f, 1.0f/20.0f, 1.0f/35.0f, 1.0f/22.0f };
    const float wbin_arr[8]   __attribute__((aligned(32))) = { 1.4f,  1.8f,  1.5f,  2.0f,  1.4f,  1.6f,  1.5f,  1.8f };
    const float wunit_arr[8]  __attribute__((aligned(32))) = { 4.0f, 10.0f,  6.0f, 12.0f,  4.0f,  8.0f,  5.0f, 10.0f };
    const float floq_amp_a[8] = { 0.00f, 0.00f, 0.30f, 0.25f, 0.35f, 0.45f, 0.35f, 0.45f };

    const int kick_arr[8] = { 0,     0,     0, 22000,  3200,  2200,  4200,  2800 };
    const int rst_arr[8]  = { 0,     0,     0, 65000, 10000,  7500, 13000,  9000 };

    const __m256 v_alpha      = _mm256_load_ps(alpha_arr);
    const __m256 v_beta       = _mm256_load_ps(beta_arr);
    const __m256 v_gamma_th   = _mm256_load_ps(gamma_arr);
    const __m256 v_delta_th   = _mm256_load_ps(delta_arr);
    const __m256 v_eps_xs     = _mm256_set1_ps(1e-3f);
    const __m256 v_lam_p      = _mm256_load_ps(lamp_arr);
    const __m256 v_lam_g      = _mm256_load_ps(lamg_arr);
    const __m256 v_rig_min2   = _mm256_load_ps(rig_arr);
    const __m256 v_xl_dec     = _mm256_load_ps(xldec_arr);
    const __m256 v_inv_fcap   = _mm256_load_ps(inv_fcap_a);
    const __m256 v_wbin       = _mm256_load_ps(wbin_arr);
    const __m256 v_wunit      = _mm256_load_ps(wunit_arr);
    const __m256 v_kappa      = _mm256_set1_ps(kappa_s);
    const __m256 v_one_m_kap  = _mm256_set1_ps(1.0f - kappa_s);

    const __m256 zero     = _mm256_setzero_ps();
    const __m256 one      = _mm256_set1_ps(1.0f);
    const __m256 neg_one  = _mm256_set1_ps(-1.0f);
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);

    PhaseTracker8 tr;
    tracker8_init(&tr, cnf);

    __m256 *c_val = alloc_m256((size_t)n);
    __m256 *s_val = alloc_m256((size_t)n);
    __m256 *F     = alloc_m256((size_t)n);
    __m256 *xs    = alloc_m256((size_t)m);
    __m256 *xl    = alloc_m256((size_t)m);

    float ca[8] __attribute__((aligned(32)));
    float sa[8] __attribute__((aligned(32)));
    for (int i = 0; i < n; ++i) {
        for (int L = 0; L < NLANES; ++L) {
            double th = 2.0 * M_PI * sat_rng_u01(&rng);
            ca[L] = (float)cos(th);
            sa[L] = (float)sin(th);
        }
        c_val[i] = _mm256_load_ps(ca);
        s_val[i] = _mm256_load_ps(sa);
    }
    for (int c = 0; c < m; ++c) {
        xs[c] = _mm256_set1_ps(0.5f);
        xl[c] = one;
    }

    int run_best_u[NLANES];
    int stag_kick[NLANES] = {0};
    int stag_rst[NLANES]  = {0};
    float dt_arr[8]       __attribute__((aligned(32)));
    float prev_dt_arr[8]  __attribute__((aligned(32)));
    float inv_ex_arr[8]   __attribute__((aligned(32)));
    float zeta_cur[8]     __attribute__((aligned(32)));

    for (int L = 0; L < NLANES; ++L) {
        tracker8_sync_lane(&tr, cnf, c_val, L);
        run_best_u[L] = tr.n_unsat[L];
        if (tr.n_unsat[L] < res.best_unsat) res.best_unsat = tr.n_unsat[L];
        dt_arr[L] = 0.08f;
        prev_dt_arr[L] = 0.08f;
        inv_ex_arr[L] = 1.0f;
        zeta_cur[L] = zeta_arr[L];
    }

    uint64_t steps = 0;
    for (int L = 0; L < NLANES; ++L) {
        if (tr.n_unsat[L] == 0) {
            tracker8_extract_assign(&tr, L, out_assign);
            res.verified_unsat = cnf_count_unsat(cnf, out_assign);
            if (res.verified_unsat == 0) { res.solved = 1; goto done; }
        }
    }

    const float inv_m = 1.0f / (float)m;
    const float floq_w = (floq_per > 1.0f) ? (6.2831853f / floq_per) : 0.0f;

    while (1) {
        if ((steps & 127ULL) == 0 && sat_now_sec() - t0 >= timeout_sec) break;

        if ((steps & 31ULL) == 0) {
            float ph_base = (float)steps * floq_w;
            for (int L = 0; L < NLANES; ++L) {
                zeta_cur[L] = zeta_arr[L] * (1.0f + floq_amp_a[L] * sinf(ph_base + 0.785398f * (float)L));
            }
        }

        for (int i = 0; i < n; ++i) F[i] = zero;

        __m256 v_max_xl, v_sum_ex;
        eval_clauses_avx2(&tr, c_val, F, xs, xl,
                          _mm256_load_ps(prev_dt_arr),
                          _mm256_load_ps(inv_ex_arr),
                          v_alpha, v_beta, v_gamma_th, v_delta_th,
                          v_eps_xs, _mm256_load_ps(zeta_cur), v_lam_p, v_lam_g,
                          v_rig_min2, v_xl_dec,
                          v_wbin, v_wunit,
                          &v_max_xl, &v_sum_ex);

        float max_xl_a[8] __attribute__((aligned(32)));
        float sum_ex_a[8] __attribute__((aligned(32)));
        _mm256_store_ps(max_xl_a, v_max_xl);
        _mm256_store_ps(sum_ex_a, v_sum_ex);

        int need_renorm = 0;
        float renorm_sc[8] __attribute__((aligned(32)));
        for (int L = 0; L < NLANES; ++L) {
            if (mnorm_arr[L] > 0.0f) {
                float mean_ex = sum_ex_a[L] * inv_m;
                inv_ex_arr[L] = 1.0f / (1.0f + mean_ex / mnorm_arr[L]);
            } else {
                inv_ex_arr[L] = 1.0f;
            }
            if (max_xl_a[L] > xlcap_arr[L]) {
                renorm_sc[L] = (0.5f * (xlcap_arr[L] - 1.0f)) / (max_xl_a[L] - 1.0f);
                need_renorm = 1;
            } else {
                renorm_sc[L] = 1.0f;
            }
        }
        if (__builtin_expect(need_renorm, 0)) {
            __m256 v_sc = _mm256_load_ps(renorm_sc);
            for (int c = 0; c < m; ++c) {
                xl[c] = _mm256_fmadd_ps(_mm256_sub_ps(xl[c], one), v_sc, one);
            }
        }

        __m256 v_max_rate = _mm256_set1_ps(1e-6f);
        for (int i = 0; i < n; ++i) {
            __m256 fi = F[i];
            __m256 afi = _mm256_andnot_ps(sign_bit, fi);
            fi = _mm256_mul_ps(fi, fast_rcp_nr(_mm256_fmadd_ps(afi, v_inv_fcap, one)));

            __m256 ci = c_val[i];
            __m256 si = s_val[i];
            __m256 agree = _mm256_cmp_ps(_mm256_mul_ps(fi, ci), zero, _CMP_GE_OQ);

            __m256 dth_a = _mm256_xor_ps(_mm256_mul_ps(si, fi), sign_bit);
            __m256 s_ge0 = _mm256_cmp_ps(si, zero, _CMP_GE_OQ);
            __m256 dir   = _mm256_blendv_ps(one, neg_one, s_ge0);
            __m256 abs_s = _mm256_andnot_ps(sign_bit, si);
            __m256 lever = _mm256_fmadd_ps(abs_s, v_one_m_kap, v_kappa);
            __m256 dth_o = _mm256_mul_ps(_mm256_mul_ps(dir, lever), fi);

            __m256 dth = _mm256_blendv_ps(dth_o, dth_a, agree);
            F[i] = dth;
            v_max_rate = _mm256_max_ps(v_max_rate, _mm256_andnot_ps(sign_bit, dth));
        }

        float mr[8] __attribute__((aligned(32)));
        _mm256_store_ps(mr, v_max_rate);
        for (int L = 0; L < NLANES; ++L) {
            float eff = dt_arr[L];
            if (mr[L] * eff > max_dth_s) eff = max_dth_s / mr[L];
            if (eff < 1e-5f) eff = 1e-5f;
            prev_dt_arr[L] = eff;
            float target = (0.65f * max_dth_s) / mr[L];
            if (target > 0.35f) target = 0.35f;
            if (target < 1e-4f) target = 1e-4f;
            dt_arr[L] = 0.85f * dt_arr[L] + 0.15f * target;
        }
        __m256 v_eff_dt = _mm256_load_ps(prev_dt_arr);

        uint8_t * restrict smask = tr.sign_mask;
        for (int i = 0; i < n; ++i) {
            cayley_rotate_avx2(&c_val[i], &s_val[i], _mm256_mul_ps(v_eff_dt, F[i]));
            uint8_t nm = (uint8_t)_mm256_movemask_ps(c_val[i]);
            uint8_t diff = nm ^ smask[i];
            if (__builtin_expect(diff != 0, 0)) {
                smask[i] = nm;
                while (diff) {
                    int L = __builtin_ctz(diff);
                    diff &= (uint8_t)(diff - 1);
                    int8_t ns = (nm & (1u << L)) ? -1 : 1;
                    tracker8_flip_var_lane(&tr, cnf, i, L, ns);
                }
            }
        }

        steps++;

        int best_lane = 0;
        int best_cur_u = tr.n_unsat[0];
        for (int L = 0; L < NLANES; ++L) {
            int u = tr.n_unsat[L];
            if (u < best_cur_u) { best_cur_u = u; best_lane = L; }
            if (u < res.best_unsat) res.best_unsat = u;
            if (u < run_best_u[L]) {
                run_best_u[L] = u;
                stag_kick[L] = 0;
                stag_rst[L] = 0;
            } else {
                stag_kick[L]++;
                stag_rst[L]++;
            }
            if (__builtin_expect(u == 0, 0)) {
                tracker8_extract_assign(&tr, L, out_assign);
                int ver = cnf_count_unsat(cnf, out_assign);
                if (ver == 0) {
                    res.solved = 1;
                    res.verified_unsat = 0;
                    goto done;
                } else {
                    tracker8_sync_lane(&tr, cnf, c_val, L);
                }
            }
        }

        for (int L = 0; L < NLANES; ++L) {
            if (rst_arr[L] > 0 && stag_rst[L] >= rst_arr[L]) {
                if (L != best_lane && best_cur_u < tr.n_unsat[L] && sat_rng_u01(&rng) < (double)pop_prob) {
                    clone_and_perturb_lane(&tr, cnf, c_val, s_val, NULL, xs, xl, best_lane, L, &rng);
                } else {
                    reset_random_lane(&tr, cnf, c_val, s_val, NULL, xs, xl, L, &rng);
                }
                run_best_u[L] = tr.n_unsat[L];
                if (tr.n_unsat[L] < res.best_unsat) res.best_unsat = tr.n_unsat[L];
                stag_kick[L] = 0;
                stag_rst[L] = 0;
                dt_arr[L] = 0.08f;
                prev_dt_arr[L] = 0.08f;
            } else if (kick_arr[L] > 0 && stag_kick[L] >= kick_arr[L]) {
                /* Strictly defect-localized phase kick (UNSAT clauses + 1-hop neighbors only!) */
                int nu = tr.n_unsat[L];
                int n_pick = nu < 16 ? nu : 16;
                for (int k = 0; k < n_pick; ++k) {
                    int c = tr.unsat_list[L][sat_rng_next(&rng) % (uint64_t)nu];
                    const Clause *cl = &cnf->cl[c];
                    for (int j = 0; j < cl->len; ++j) {
                        int v = cl->var[j];
                        scalar_cayley_lane(c_val, s_val, v, L, (float)(2.6 * (sat_rng_u01(&rng) - 0.5)));
                        int deg = cnf->occ_off[v + 1] - cnf->occ_off[v];
                        if (deg > 0) {
                            int c2 = cnf->occ_cl[cnf->occ_off[v] + (int)(sat_rng_next(&rng) % (uint64_t)deg)];
                            const Clause *cl2 = &cnf->cl[c2];
                            int v2 = cl2->var[sat_rng_next(&rng) % (uint64_t)cl2->len];
                            scalar_cayley_lane(c_val, s_val, v2, L, (float)(1.6 * (sat_rng_u01(&rng) - 0.5)));
                        }
                    }
                }
                tracker8_sync_lane(&tr, cnf, c_val, L);
                float xa[8] __attribute__((aligned(32)));
                for (int c = 0; c < m; ++c) {
                    _mm256_store_ps(xa, xl[c]);
                    xa[L] = 1.0f + 0.72f * (xa[L] - 1.0f);
                    xl[c] = _mm256_load_ps(xa);
                }
                stag_kick[L] = 0;
            }
        }
    }

done:
    res.steps = steps * NLANES;
    res.elapsed_sec = sat_now_sec() - t0;
    tracker8_free(&tr);
    free(c_val); free(s_val); free(F); free(xs); free(xl);
    return res;
}

/* ============================================================================
 * SOLVER 2: GEN1B_SYMPLECTIC_ROTOR_S1
 * ============================================================================ */

static void compute_winding_torque_avx2(int n,
                                        const __m256 * restrict F,
                                        const __m256 * restrict c_val,
                                        const __m256 * restrict s_val,
                                        const __m256 * restrict omega,
                                        __m256 * restrict tau,
                                        __m256 v_kappa, __m256 v_inv_fcap) {
    const __m256 zero     = _mm256_setzero_ps();
    const __m256 one      = _mm256_set1_ps(1.0f);
    const __m256 neg_one  = _mm256_set1_ps(-1.0f);
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 s_thr    = _mm256_set1_ps(0.25f);
    const __m256 w_thr    = _mm256_set1_ps(0.05f);

    for (int i = 0; i < n; ++i) {
        __m256 fi = F[i];
        __m256 afi = _mm256_andnot_ps(sign_bit, fi);
        fi = _mm256_mul_ps(fi, fast_rcp_nr(_mm256_fmadd_ps(afi, v_inv_fcap, one)));
        afi = _mm256_andnot_ps(sign_bit, fi);

        const __m256 ci = c_val[i];
        const __m256 si = s_val[i];
        const __m256 wi = omega[i];

        __m256 ti = _mm256_xor_ps(_mm256_mul_ps(si, fi), sign_bit);
        const __m256 opp = _mm256_cmp_ps(_mm256_mul_ps(fi, ci), zero, _CMP_LT_OQ);

        const __m256 abs_s = _mm256_andnot_ps(sign_bit, si);
        const __m256 abs_w = _mm256_andnot_ps(sign_bit, wi);
        const __m256 abs_c = _mm256_andnot_ps(sign_bit, ci);

        const __m256 sgn_t = _mm256_blendv_ps(neg_one, one, _mm256_cmp_ps(ti, zero, _CMP_GE_OQ));
        const __m256 sgn_w = _mm256_blendv_ps(neg_one, one, _mm256_cmp_ps(wi, zero, _CMP_GE_OQ));
        const __m256 sgn_sf = _mm256_mul_ps(
            _mm256_blendv_ps(one, neg_one, _mm256_cmp_ps(si, zero, _CMP_GE_OQ)),
            _mm256_blendv_ps(neg_one, one, _mm256_cmp_ps(fi, zero, _CMP_GE_OQ)));

        __m256 sgn_esc = _mm256_blendv_ps(sgn_sf, sgn_w, _mm256_cmp_ps(abs_w, w_thr, _CMP_GT_OQ));
        sgn_esc = _mm256_blendv_ps(sgn_esc, sgn_t, _mm256_cmp_ps(abs_s, s_thr, _CMP_GT_OQ));

        __m256 pump = _mm256_mul_ps(_mm256_mul_ps(v_kappa, abs_c), _mm256_mul_ps(afi, sgn_esc));
        tau[i] = _mm256_add_ps(ti, _mm256_and_ps(opp, pump));
    }
}

static SolveResult solve_gen1b_symplectic_rotor_s1(const CNF *cnf, int8_t *out_assign,
                                                   double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec();
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    const int n = cnf->n, m = cnf->m;
    uint64_t rng = seed ? seed : 0x6E1B5902ULL;

    const float pop_prob  = env_f("G1B_POP", 0.60f);
    const float max_dth_s = env_f("G1B_MAXDTH", 0.48f);
    const float kappa_s   = env_f("G1B_KAPPA", 1.0f);
    const float floq_per  = env_f("G1B_FPER", 1100.0f);

    const float alpha_arr[8]  __attribute__((aligned(32))) = { 5.0f,  5.0f,  5.5f,  5.0f,  6.0f,  7.5f,  6.0f,  7.0f };
    const float beta_arr[8]   __attribute__((aligned(32))) = {20.0f, 20.0f, 22.0f, 20.0f, 22.0f, 25.0f, 22.0f, 24.0f };
    const float gamma_arr[8]  __attribute__((aligned(32))) = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
    const float delta_arr[8]  __attribute__((aligned(32))) = { 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.07f, 0.05f, 0.06f };
    const float zeta_arr[8]   __attribute__((aligned(32))) = { 0.10f, 0.10f, 0.09f, 0.10f, 0.08f, 0.06f, 0.08f, 0.07f };
    const float lamp_arr[8]   __attribute__((aligned(32))) = { 0.15f, 0.10f, 0.15f, 0.10f, 0.15f, 0.20f, 0.15f, 0.10f };
    const float lamg_arr[8]   __attribute__((aligned(32))) = { 0.25f, 0.20f, 0.30f, 0.25f, 0.30f, 0.40f, 0.30f, 0.25f };
    const float rig_arr[8]    __attribute__((aligned(32))) = { 1.00f, 0.85f, 1.00f, 0.75f, 1.00f, 1.00f, 1.00f, 0.90f };
    const float xldec_arr[8]  __attribute__((aligned(32))) = { 0.00f, 0.00f, 0.00f, 0.00f, 0.005f,0.015f,0.003f,0.010f};
    const float xlcap_arr[8]  __attribute__((aligned(32))) = {400.0f,300.0f,250.0f,300.0f, 85.0f, 55.0f,140.0f, 70.0f };
    const float mnorm_arr[8]  __attribute__((aligned(32))) = { 0.0f,  0.0f,  8.0f,  0.0f,  3.5f,  2.5f,  5.0f,  3.0f };
    const float inv_fcap_a[8] __attribute__((aligned(32))) = { 0.0f,  1.0f/80.0f, 1.0f/50.0f, 1.0f/60.0f, 1.0f/25.0f, 1.0f/20.0f, 1.0f/35.0f, 1.0f/25.0f };
    const float wbin_arr[8]   __attribute__((aligned(32))) = { 1.4f,  1.8f,  1.5f,  2.0f,  1.4f,  1.6f,  1.5f,  1.8f };
    const float wunit_arr[8]  __attribute__((aligned(32))) = { 4.0f, 10.0f,  6.0f, 12.0f,  4.0f,  8.0f,  6.0f, 10.0f };

    const float dcold_arr[8]  __attribute__((aligned(32))) = { 7.5f,  6.5f,  6.0f,  5.5f,  6.5f,  7.0f,  5.5f,  6.0f };
    const float dhot_arr[8]   __attribute__((aligned(32))) = { 4.0f,  3.2f,  2.6f,  2.2f,  3.0f,  3.5f,  2.4f,  2.8f };
    const float quench_arr[8] __attribute__((aligned(32))) = {10.0f, 10.0f,  8.0f, 10.0f, 12.0f, 14.0f, 10.0f, 12.0f };
    const float dquad_arr[8]  __attribute__((aligned(32))) = { 0.15f, 0.15f, 0.15f, 0.15f, 0.18f, 0.20f, 0.16f, 0.18f };
    const float tgain_arr[8]  __attribute__((aligned(32))) = { 5.0f,  5.0f,  5.5f,  6.0f,  5.5f,  5.0f,  6.0f,  5.5f };
    const float wcap_arr[8]   __attribute__((aligned(32))) = { 9.0f,  9.5f,  9.5f, 10.0f,  9.0f,  8.5f,  9.5f,  9.0f };
    const float dtbase_arr[8] __attribute__((aligned(32))) = { 0.08f, 0.08f, 0.08f, 0.075f,0.08f, 0.08f, 0.075f,0.08f };
    const float floq_amp_a[8] = { 0.00f, 0.00f, 0.35f, 0.35f, 0.40f, 0.55f, 0.45f, 0.55f };

    const int kick_arr[8] = { 0,     0,     0, 22000,  3200,  2200,  4200,  2800 };
    const int rst_arr[8]  = { 0,     0,     0, 65000, 10000,  7500, 13000,  9000 };

    const __m256 v_alpha      = _mm256_load_ps(alpha_arr);
    const __m256 v_beta       = _mm256_load_ps(beta_arr);
    const __m256 v_gamma_th   = _mm256_load_ps(gamma_arr);
    const __m256 v_delta_th   = _mm256_load_ps(delta_arr);
    const __m256 v_eps_xs     = _mm256_set1_ps(1e-3f);
    const __m256 v_zeta       = _mm256_load_ps(zeta_arr);
    const __m256 v_lam_p      = _mm256_load_ps(lamp_arr);
    const __m256 v_lam_g      = _mm256_load_ps(lamg_arr);
    const __m256 v_rig_min2   = _mm256_load_ps(rig_arr);
    const __m256 v_xl_dec     = _mm256_load_ps(xldec_arr);
    const __m256 v_inv_fcap   = _mm256_load_ps(inv_fcap_a);
    const __m256 v_wbin       = _mm256_load_ps(wbin_arr);
    const __m256 v_wunit      = _mm256_load_ps(wunit_arr);
    const __m256 v_kappa      = _mm256_set1_ps(kappa_s);
    const __m256 v_dquad      = _mm256_load_ps(dquad_arr);
    const __m256 v_wcap       = _mm256_load_ps(wcap_arr);
    const __m256 v_neg_wcap   = _mm256_sub_ps(_mm256_setzero_ps(), v_wcap);

    const __m256 zero     = _mm256_setzero_ps();
    const __m256 one      = _mm256_set1_ps(1.0f);
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);

    PhaseTracker8 tr;
    tracker8_init(&tr, cnf);

    __m256 *c_val = alloc_m256((size_t)n);
    __m256 *s_val = alloc_m256((size_t)n);
    __m256 *omega = alloc_m256((size_t)n);
    __m256 *tau   = alloc_m256((size_t)n);
    __m256 *F     = alloc_m256((size_t)n);
    __m256 *xs    = alloc_m256((size_t)m);
    __m256 *xl    = alloc_m256((size_t)m);

    float ca[8] __attribute__((aligned(32)));
    float sa[8] __attribute__((aligned(32)));
    float wa[8] __attribute__((aligned(32)));
    for (int i = 0; i < n; ++i) {
        for (int L = 0; L < NLANES; ++L) {
            double th = 2.0 * M_PI * sat_rng_u01(&rng);
            ca[L] = (float)cos(th);
            sa[L] = (float)sin(th);
            wa[L] = (float)(0.4 * (sat_rng_u01(&rng) - 0.5));
        }
        c_val[i] = _mm256_load_ps(ca);
        s_val[i] = _mm256_load_ps(sa);
        omega[i] = _mm256_load_ps(wa);
    }
    for (int c = 0; c < m; ++c) {
        xs[c] = _mm256_set1_ps(0.5f);
        xl[c] = one;
    }

    int run_best_u[NLANES];
    int stag_kick[NLANES] = {0};
    int stag_rst[NLANES]  = {0};
    float inv_ex_arr[8]   __attribute__((aligned(32)));
    float floq_mult[8]    __attribute__((aligned(32)));

    for (int L = 0; L < NLANES; ++L) {
        tracker8_sync_lane(&tr, cnf, c_val, L);
        run_best_u[L] = tr.n_unsat[L];
        if (tr.n_unsat[L] < res.best_unsat) res.best_unsat = tr.n_unsat[L];
        inv_ex_arr[L] = 1.0f;
        floq_mult[L]  = 1.0f;
    }

    uint64_t steps = 0;
    for (int L = 0; L < NLANES; ++L) {
        if (tr.n_unsat[L] == 0) {
            tracker8_extract_assign(&tr, L, out_assign);
            res.verified_unsat = cnf_count_unsat(cnf, out_assign);
            if (res.verified_unsat == 0) { res.solved = 1; goto done; }
        }
    }

    for (int i = 0; i < n; ++i) F[i] = zero;
    __m256 v_max_xl, v_sum_ex;
    eval_clauses_avx2(&tr, c_val, F, xs, xl, zero, one,
                      v_alpha, v_beta, v_gamma_th, v_delta_th,
                      v_eps_xs, v_zeta, v_lam_p, v_lam_g,
                      v_rig_min2, v_xl_dec,
                      v_wbin, v_wunit,
                      &v_max_xl, &v_sum_ex);
    compute_winding_torque_avx2(n, F, c_val, s_val, omega, tau, v_kappa, v_inv_fcap);

    const float inv_n = 1.0f / (float)n;
    const float inv_m = 1.0f / (float)m;
    const float floq_w = (floq_per > 1.0f) ? (6.2831853f / floq_per) : 0.0f;

    while (1) {
        if ((steps & 127ULL) == 0 && sat_now_sec() - t0 >= timeout_sec) break;

        if ((steps & 31ULL) == 0) {
            float ph_base = (float)steps * floq_w;
            for (int L = 0; L < NLANES; ++L) {
                floq_mult[L] = 1.0f + floq_amp_a[L] * sinf(ph_base + 0.785398f * (float)L);
            }
        }

        __m256 v_max_w = _mm256_set1_ps(1e-4f);
        for (int i = 0; i < n; ++i) {
            v_max_w = _mm256_max_ps(v_max_w, _mm256_andnot_ps(sign_bit, omega[i]));
        }
        float mw[8] __attribute__((aligned(32)));
        float dt_a[8] __attribute__((aligned(32)));
        float hdtg_a[8] __attribute__((aligned(32)));
        float edhot_a[8] __attribute__((aligned(32)));
        float edcold_a[8] __attribute__((aligned(32)));
        _mm256_store_ps(mw, v_max_w);

        for (int L = 0; L < NLANES; ++L) {
            float dt = dtbase_arr[L];
            if (mw[L] * dt > max_dth_s) dt = max_dth_s / mw[L];
            if (dt < 1e-4f) dt = 1e-4f;
            dt_a[L] = dt;
            hdtg_a[L] = 0.5f * dt * tgain_arr[L];
            float uf = (float)tr.n_unsat[L] * inv_n;
            float q_add = quench_arr[L] * uf;
            edhot_a[L]  = dhot_arr[L] * floq_mult[L] + q_add;
            edcold_a[L] = dcold_arr[L] + q_add;
        }
        const __m256 v_dt     = _mm256_load_ps(dt_a);
        const __m256 v_hdtg   = _mm256_load_ps(hdtg_a);
        const __m256 v_edhot  = _mm256_load_ps(edhot_a);
        const __m256 v_edcold = _mm256_load_ps(edcold_a);
        const __m256i izero   = _mm256_setzero_si256();

        uint8_t * restrict smask = tr.sign_mask;
        const int16_t * restrict udeg_t = tr.unsat_deg_t;
        for (int i = 0; i < n; ++i) {
            __m128i d16 = _mm_load_si128((const __m128i*)&udeg_t[i * NLANES]);
            __m256i d32 = _mm256_cvtepi16_epi32(d16);
            __m256 is_hot = _mm256_castsi256_ps(_mm256_cmpgt_epi32(d32, izero));
            __m256 gi = _mm256_blendv_ps(v_edcold, v_edhot, is_hot);

            __m256 w = _mm256_fmadd_ps(v_hdtg, tau[i], omega[i]);
            __m256 aw = _mm256_andnot_ps(sign_bit, w);
            __m256 damp_den = _mm256_fmadd_ps(v_dt, _mm256_fmadd_ps(v_dquad, aw, gi), one);
            w = _mm256_mul_ps(w, fast_rcp_nr(damp_den));
            w = _mm256_min_ps(v_wcap, _mm256_max_ps(v_neg_wcap, w));
            omega[i] = w;

            cayley_rotate_avx2(&c_val[i], &s_val[i], _mm256_mul_ps(v_dt, w));
            uint8_t nm = (uint8_t)_mm256_movemask_ps(c_val[i]);
            uint8_t diff = nm ^ smask[i];
            if (__builtin_expect(diff != 0, 0)) {
                smask[i] = nm;
                while (diff) {
                    int L = __builtin_ctz(diff);
                    diff &= (uint8_t)(diff - 1);
                    int8_t ns = (nm & (1u << L)) ? -1 : 1;
                    tracker8_flip_var_lane(&tr, cnf, i, L, ns);
                }
            }
        }

        steps++;

        int best_lane = 0;
        int best_cur_u = tr.n_unsat[0];
        for (int L = 0; L < NLANES; ++L) {
            int u = tr.n_unsat[L];
            if (u < best_cur_u) { best_cur_u = u; best_lane = L; }
            if (u < res.best_unsat) res.best_unsat = u;
            if (u < run_best_u[L]) {
                run_best_u[L] = u;
                stag_kick[L] = 0;
                stag_rst[L] = 0;
            } else {
                stag_kick[L]++;
                stag_rst[L]++;
            }
            if (__builtin_expect(u == 0, 0)) {
                tracker8_extract_assign(&tr, L, out_assign);
                int ver = cnf_count_unsat(cnf, out_assign);
                if (ver == 0) {
                    res.solved = 1;
                    res.verified_unsat = 0;
                    goto done;
                } else {
                    tracker8_sync_lane(&tr, cnf, c_val, L);
                }
            }
        }

        for (int i = 0; i < n; ++i) F[i] = zero;
        eval_clauses_avx2(&tr, c_val, F, xs, xl, v_dt, _mm256_load_ps(inv_ex_arr),
                          v_alpha, v_beta, v_gamma_th, v_delta_th,
                          v_eps_xs, v_zeta, v_lam_p, v_lam_g,
                          v_rig_min2, v_xl_dec,
                          v_wbin, v_wunit,
                          &v_max_xl, &v_sum_ex);

        float max_xl_a[8] __attribute__((aligned(32)));
        float sum_ex_a[8] __attribute__((aligned(32)));
        _mm256_store_ps(max_xl_a, v_max_xl);
        _mm256_store_ps(sum_ex_a, v_sum_ex);

        int need_renorm = 0;
        float renorm_sc[8] __attribute__((aligned(32)));
        for (int L = 0; L < NLANES; ++L) {
            if (mnorm_arr[L] > 0.0f) {
                float mean_ex = sum_ex_a[L] * inv_m;
                inv_ex_arr[L] = 1.0f / (1.0f + mean_ex / mnorm_arr[L]);
            } else {
                inv_ex_arr[L] = 1.0f;
            }
            if (max_xl_a[L] > xlcap_arr[L]) {
                renorm_sc[L] = (0.5f * (xlcap_arr[L] - 1.0f)) / (max_xl_a[L] - 1.0f);
                need_renorm = 1;
            } else {
                renorm_sc[L] = 1.0f;
            }
        }
        if (__builtin_expect(need_renorm, 0)) {
            __m256 v_sc = _mm256_load_ps(renorm_sc);
            for (int c = 0; c < m; ++c) {
                xl[c] = _mm256_fmadd_ps(_mm256_sub_ps(xl[c], one), v_sc, one);
            }
        }

        compute_winding_torque_avx2(n, F, c_val, s_val, omega, tau, v_kappa, v_inv_fcap);

        for (int i = 0; i < n; ++i) {
            __m256 w = _mm256_fmadd_ps(v_hdtg, tau[i], omega[i]);
            omega[i] = _mm256_min_ps(v_wcap, _mm256_max_ps(v_neg_wcap, w));
        }

        int any_reset = 0;
        for (int L = 0; L < NLANES; ++L) {
            if (rst_arr[L] > 0 && stag_rst[L] >= rst_arr[L]) {
                if (L != best_lane && best_cur_u < tr.n_unsat[L] && sat_rng_u01(&rng) < (double)pop_prob) {
                    clone_and_perturb_lane(&tr, cnf, c_val, s_val, omega, xs, xl, best_lane, L, &rng);
                } else {
                    reset_random_lane(&tr, cnf, c_val, s_val, omega, xs, xl, L, &rng);
                }
                run_best_u[L] = tr.n_unsat[L];
                if (tr.n_unsat[L] < res.best_unsat) res.best_unsat = tr.n_unsat[L];
                stag_kick[L] = 0;
                stag_rst[L] = 0;
                any_reset = 1;
            } else if (kick_arr[L] > 0 && stag_kick[L] >= kick_arr[L]) {
                /* Defect-localized angular momentum burst */
                int nu = tr.n_unsat[L];
                int n_pick = nu < 16 ? nu : 16;
                float wb[8] __attribute__((aligned(32)));
                for (int k = 0; k < n_pick; ++k) {
                    int c = tr.unsat_list[L][sat_rng_next(&rng) % (uint64_t)nu];
                    const Clause *cl = &cnf->cl[c];
                    for (int j = 0; j < cl->len; ++j) {
                        int v = cl->var[j];
                        _mm256_store_ps(wb, omega[v]);
                        wb[L] += (float)(7.5 * (sat_rng_u01(&rng) - 0.5));
                        omega[v] = _mm256_load_ps(wb);
                        int deg = cnf->occ_off[v + 1] - cnf->occ_off[v];
                        if (deg > 0) {
                            int c2 = cnf->occ_cl[cnf->occ_off[v] + (int)(sat_rng_next(&rng) % (uint64_t)deg)];
                            const Clause *cl2 = &cnf->cl[c2];
                            int v2 = cl2->var[sat_rng_next(&rng) % (uint64_t)cl2->len];
                            _mm256_store_ps(wb, omega[v2]);
                            wb[L] += (float)(4.5 * (sat_rng_u01(&rng) - 0.5));
                            omega[v2] = _mm256_load_ps(wb);
                        }
                    }
                }
                float xa[8] __attribute__((aligned(32)));
                for (int c = 0; c < m; ++c) {
                    _mm256_store_ps(xa, xl[c]);
                    xa[L] = 1.0f + 0.72f * (xa[L] - 1.0f);
                    xl[c] = _mm256_load_ps(xa);
                }
                stag_kick[L] = 0;
            }
        }
        if (__builtin_expect(any_reset, 0)) {
            for (int i = 0; i < n; ++i) F[i] = zero;
            eval_clauses_avx2(&tr, c_val, F, xs, xl, zero, _mm256_load_ps(inv_ex_arr),
                              v_alpha, v_beta, v_gamma_th, v_delta_th,
                              v_eps_xs, v_zeta, v_lam_p, v_lam_g,
                              v_rig_min2, v_xl_dec,
                              v_wbin, v_wunit,
                              &v_max_xl, &v_sum_ex);
            compute_winding_torque_avx2(n, F, c_val, s_val, omega, tau, v_kappa, v_inv_fcap);
        }
    }

done:
    res.steps = steps * NLANES;
    res.elapsed_sec = sat_now_sec() - t0;
    tracker8_free(&tr);
    free(c_val); free(s_val); free(omega); free(tau); free(F); free(xs); free(xl);
    return res;
}

int main(int argc, char **argv) {
    const char *corpus_dir = "../corpus";
    const char *out_json = "../logs/gen1_torus_symplectic.json";
    const char *witness_jsonl = "../logs/gen1_torus_symplectic_witnesses.jsonl";
    const char *only_solver = NULL;
    const char *only_family = NULL;
    double timeout_sec = 0.5;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--witnesses") == 0 && i + 1 < argc) witness_jsonl = argv[++i];
        else if (strcmp(argv[i], "--solver") == 0 && i + 1 < argc) only_solver = argv[++i];
        else if (strcmp(argv[i], "--family") == 0 && i + 1 < argc) only_family = argv[++i];
        else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) timeout_sec = atof(argv[++i]);
    }

    HarnessSolver solvers[] = {
        {"GEN1A_LOG_RENORM_S1", solve_gen1a_log_renorm_s1},
        {"GEN1B_SYMPLECTIC_ROTOR_S1", solve_gen1b_symplectic_rotor_s1}
    };

    return harness_run_suite(corpus_dir, out_json, witness_jsonl, timeout_sec,
                             solvers, 2, only_solver, only_family);
}
