/*
 * dmm_avx2_control.c
 *
 * Stage N8-A Apples-to-Apples SIMD Control:
 *   DMM_BEARDEN_8LANE — Exact Bearden, Pei & Di Ventra (Sci. Rep. 2020)
 *   Digital Memcomputing Machine ODE equations running 8 independent
 *   trajectories in lockstep AVX2 float32 SIMD, with exact O(deg) incremental
 *   UNSAT tracking matching GEN1A_LOG_RENORM_S1 / GEN1B_SYMPLECTIC_ROTOR_S1.
 *
 * Equations (exact match to baselines_sota.h::solve_dmm_bearden):
 *   alpha = 5.0, beta = 20.0, gamma = 0.25, delta = 0.05, eps = 1e-3, zeta = 0.1
 *   xl_max = 1e4 * m
 *   d_j = 0.5 * (1 - q_j * v_{i_j}), C_m = min_j d_j
 *   wG = x_l * x_s,  wR = (1 + zeta * x_l) * (1 - x_s)
 *   G_j = 0.5 * q_j * min_{r != j} d_r
 *   R_j = 0.5 * (q_j - v_{i_j}) if j == argmin d else 0
 *       = 0.5 * q_j * (2 * min1)  if j == argmin d else 0
 *   dv_{i_j} += wG * G_j + wR * R_j
 *   dx_s = beta * (x_s + eps) * (C_m - gamma)
 *   dx_l = alpha * (C_m - delta)
 *   Per-lane Bearden adaptive step size:
 *     eff_dt = min(dt, 0.25 / max_i |dv_i|), clamped >= 1e-6
 *     dt <- 0.8 * dt + 0.2 * clamp(0.15 / max_i |dv_i|, 1e-5, 0.5)
 *
 * ZERO algorithmic additions (no elastic rigidity, no Floquet breathing, no
 * excess mean-normalization, no restarts, no population annealing): pure SIMD
 * parallelization of Bearden (2020) to strictly isolate math vs. AVX2 speedup!
 *
 * Build:
 *   gcc -O3 -march=native -Wall -Wextra -Werror dmm_avx2_control.c -lm -o dmm_avx2_control
 */

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../n7_pnp_toroidal_3sat_hillclimb/bench_harness.h"
#pragma GCC diagnostic pop

#include <immintrin.h>

#define NLANES 8

static __m256 *dmm_alloc_m256(size_t count) {
    size_t n = count > 0 ? count : 1;
    void *ptr = aligned_alloc(32, n * sizeof(__m256));
    if (!ptr) { fprintf(stderr, "aligned_alloc failed\n"); exit(1); }
    return (__m256*)ptr;
}

typedef struct {
    int v0, v1, v2;
    float hq0, hq1, hq2; /* 0.5f * sign_j */
} DmmClause3;

typedef struct {
    int v0, v1;
    float hq0, hq1;
    int len;
} DmmClauseSmall;

typedef struct {
    int n, m, m3, m_small;
    DmmClause3 *cl3;
    DmmClauseSmall *cl_small;
    uint8_t *sign_mask;          /* bit L = 1 iff v[i][L] < 0 */
    uint8_t *sat_cnt[NLANES];
    int n_unsat[NLANES];
} DmmTracker8;

static void dmm_tracker_init(DmmTracker8 *tr, const CNF *cnf) {
    tr->n = cnf->n;
    tr->m = cnf->m;
    int m3 = 0, ms = 0;
    for (int c = 0; c < cnf->m; ++c) {
        if (cnf->cl[c].len == 3) m3++;
        else ms++;
    }
    tr->m3 = m3;
    tr->m_small = ms;
    tr->cl3 = (DmmClause3*)malloc((size_t)(m3 > 0 ? m3 : 1) * sizeof(DmmClause3));
    tr->cl_small = (DmmClauseSmall*)malloc((size_t)(ms > 0 ? ms : 1) * sizeof(DmmClauseSmall));
    tr->sign_mask = (uint8_t*)calloc((size_t)cnf->n, sizeof(uint8_t));
    for (int L = 0; L < NLANES; ++L) {
        tr->sat_cnt[L] = (uint8_t*)malloc((size_t)(cnf->m > 0 ? cnf->m : 1) * sizeof(uint8_t));
        tr->n_unsat[L] = 0;
    }

    int i3 = 0, is = 0;
    for (int c = 0; c < cnf->m; ++c) {
        const Clause *cl = &cnf->cl[c];
        if (cl->len == 3) {
            tr->cl3[i3].v0 = cl->var[0];
            tr->cl3[i3].v1 = cl->var[1];
            tr->cl3[i3].v2 = cl->var[2];
            tr->cl3[i3].hq0 = 0.5f * (float)cl->sign[0];
            tr->cl3[i3].hq1 = 0.5f * (float)cl->sign[1];
            tr->cl3[i3].hq2 = 0.5f * (float)cl->sign[2];
            i3++;
        } else {
            tr->cl_small[is].v0 = cl->len > 0 ? cl->var[0] : 0;
            tr->cl_small[is].v1 = cl->len > 1 ? cl->var[1] : 0;
            tr->cl_small[is].hq0 = cl->len > 0 ? 0.5f * (float)cl->sign[0] : 0.0f;
            tr->cl_small[is].hq1 = cl->len > 1 ? 0.5f * (float)cl->sign[1] : 0.0f;
            tr->cl_small[is].len = cl->len;
            is++;
        }
    }
}

static void dmm_tracker_free(DmmTracker8 *tr) {
    free(tr->cl3);
    free(tr->cl_small);
    free(tr->sign_mask);
    for (int L = 0; L < NLANES; ++L) free(tr->sat_cnt[L]);
}

static void dmm_tracker_sync_all(DmmTracker8 *tr, const CNF *cnf, const __m256 *v_arr) {
    for (int i = 0; i < tr->n; ++i) {
        tr->sign_mask[i] = (uint8_t)_mm256_movemask_ps(v_arr[i]);
    }
    for (int L = 0; L < NLANES; ++L) {
        const uint8_t bit = (uint8_t)(1u << L);
        uint8_t *scnt = tr->sat_cnt[L];
        int nu = 0;
        for (int c = 0; c < tr->m; ++c) {
            const Clause *cl = &cnf->cl[c];
            int sc = 0;
            for (int j = 0; j < cl->len; ++j) {
                int8_t sv = (tr->sign_mask[cl->var[j]] & bit) ? -1 : 1;
                if (sv == cl->sign[j]) sc++;
            }
            scnt[c] = (uint8_t)sc;
            if (sc == 0) nu++;
        }
        tr->n_unsat[L] = nu;
    }
}

static inline void dmm_flip_var_lane(DmmTracker8 *tr, const CNF *cnf,
                                     int v, int L, int8_t new_sign) {
    const int start = cnf->occ_off[v];
    const int end   = cnf->occ_off[v + 1];
    const int *occ_cl   = cnf->occ_cl;
    const int *occ_sign = cnf->occ_sign;
    uint8_t *scnt = tr->sat_cnt[L];
    int nu = tr->n_unsat[L];

    for (int idx = start; idx < end; ++idx) {
        int c = occ_cl[idx];
        int sc = scnt[c];
        if (new_sign == occ_sign[idx]) {
            if (sc == 0) nu--;
            scnt[c] = (uint8_t)(sc + 1);
        } else {
            scnt[c] = (uint8_t)(sc - 1);
            if (sc == 1) nu++;
        }
    }
    tr->n_unsat[L] = nu;
}

static SolveResult solve_dmm_bearden_8lane(const CNF *cnf, int8_t *out_assign,
                                           double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec();
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    const int n = cnf->n, m = cnf->m;
    if (m == 0) {
        for (int i = 0; i < n; ++i) out_assign[i] = 1;
        res.solved = 1; res.verified_unsat = 0; res.best_unsat = 0;
        res.elapsed_sec = sat_now_sec() - t0;
        return res;
    }

    uint64_t rng = seed ? seed : 0xD33B2020ULL;

    const __m256 zero     = _mm256_setzero_ps();
    const __m256 half     = _mm256_set1_ps(0.5f);
    const __m256 one      = _mm256_set1_ps(1.0f);
    const __m256 neg_one  = _mm256_set1_ps(-1.0f);
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 all_ones = _mm256_castsi256_ps(_mm256_set1_epi32(-1));

    const __m256 v_alpha  = _mm256_set1_ps(5.0f);
    const __m256 v_beta   = _mm256_set1_ps(20.0f);
    const __m256 v_gamma  = _mm256_set1_ps(0.25f);
    const __m256 v_delta  = _mm256_set1_ps(0.05f);
    const __m256 v_eps    = _mm256_set1_ps(1e-3f);
    const __m256 v_zeta   = _mm256_set1_ps(0.1f);
    const __m256 v_xl_max = _mm256_set1_ps(1e4f * (float)m);

    DmmTracker8 tr;
    dmm_tracker_init(&tr, cnf);

    __m256 *v   = dmm_alloc_m256((size_t)n);
    __m256 *dv  = dmm_alloc_m256((size_t)n);
    __m256 *xs  = dmm_alloc_m256((size_t)m);
    __m256 *xl  = dmm_alloc_m256((size_t)m);
    __m256 *dxs = dmm_alloc_m256((size_t)m);
    __m256 *dxl = dmm_alloc_m256((size_t)m);

    float va[8] __attribute__((aligned(32)));
    for (int i = 0; i < n; ++i) {
        for (int L = 0; L < NLANES; ++L) {
            va[L] = (float)(2.0 * sat_rng_u01(&rng) - 1.0);
        }
        v[i] = _mm256_load_ps(va);
    }
    for (int c = 0; c < m; ++c) {
        xs[c] = half;
        xl[c] = one;
    }

    uint64_t steps = 0;
    dmm_tracker_sync_all(&tr, cnf, v);
    for (int L = 0; L < NLANES; ++L) {
        if (tr.n_unsat[L] < res.best_unsat) res.best_unsat = tr.n_unsat[L];
        if (tr.n_unsat[L] == 0) {
            uint8_t bit = (uint8_t)(1u << L);
            for (int i = 0; i < n; ++i) out_assign[i] = (tr.sign_mask[i] & bit) ? -1 : 1;
            res.verified_unsat = cnf_count_unsat(cnf, out_assign);
            if (res.verified_unsat == 0) { res.solved = 1; goto done; }
        }
    }

    float dt[8]     __attribute__((aligned(32)));
    float eff_dt[8] __attribute__((aligned(32)));
    float max_dv[8] __attribute__((aligned(32)));
    for (int L = 0; L < NLANES; ++L) dt[L] = 0.05f;

    const int m3 = tr.m3, ms = tr.m_small;
    const DmmClause3 * restrict cl3 = tr.cl3;
    const DmmClauseSmall * restrict cls = tr.cl_small;
    const int do_pf = (n > 512);

    while (1) {
        if ((steps & 63ULL) == 0 && sat_now_sec() - t0 >= timeout_sec) break;

        for (int i = 0; i < n; ++i) dv[i] = zero;

        /* Branchless 8-lane AVX2 exact Bearden clause evaluation */
        for (int i = 0; i < m3; ++i) {
            if (do_pf && i + 4 < m3) {
                _mm_prefetch((const char*)&v[cl3[i + 4].v0], _MM_HINT_T0);
                _mm_prefetch((const char*)&v[cl3[i + 4].v1], _MM_HINT_T0);
                _mm_prefetch((const char*)&v[cl3[i + 4].v2], _MM_HINT_T0);
                _mm_prefetch((const char*)&dv[cl3[i + 4].v0], _MM_HINT_T0);
                _mm_prefetch((const char*)&dv[cl3[i + 4].v1], _MM_HINT_T0);
                _mm_prefetch((const char*)&dv[cl3[i + 4].v2], _MM_HINT_T0);
            }
            const int v0 = cl3[i].v0, v1 = cl3[i].v1, v2 = cl3[i].v2;
            const __m256 hq0 = _mm256_set1_ps(cl3[i].hq0);
            const __m256 hq1 = _mm256_set1_ps(cl3[i].hq1);
            const __m256 hq2 = _mm256_set1_ps(cl3[i].hq2);

            const __m256 d0 = _mm256_fnmadd_ps(hq0, v[v0], half);
            const __m256 d1 = _mm256_fnmadd_ps(hq1, v[v1], half);
            const __m256 d2 = _mm256_fnmadd_ps(hq2, v[v2], half);

            const __m256 a    = _mm256_min_ps(d0, d1);
            const __m256 b    = _mm256_max_ps(d0, d1);
            const __m256 min1 = _mm256_min_ps(a, d2);
            const __m256 tmp  = _mm256_max_ps(a, d2);
            const __m256 min2 = _mm256_min_ps(b, tmp);

            /* Tie-breaking matches scalar (best_j = first index achieving min1) */
            const __m256 m0 = _mm256_cmp_ps(d0, min1, _CMP_EQ_OQ);
            const __m256 m1 = _mm256_andnot_ps(m0, _mm256_cmp_ps(d1, min1, _CMP_EQ_OQ));
            const __m256 m2 = _mm256_andnot_ps(_mm256_or_ps(m0, m1), all_ones);

            const __m256 xsm = xs[i];
            const __m256 xlm = xl[i];
            const __m256 wG  = _mm256_mul_ps(xlm, xsm);
            /* wR * R_j = wR * 0.5*(q_j - v_j) = wR * q_j * d_j = (2*hq_j) * wR * min1 */
            const __m256 wR2 = _mm256_mul_ps(
                _mm256_add_ps(min1, min1),
                _mm256_mul_ps(_mm256_fmadd_ps(v_zeta, xlm, one),
                              _mm256_sub_ps(one, xsm)));

            const __m256 om0 = _mm256_blendv_ps(min1, min2, m0);
            const __m256 om1 = _mm256_blendv_ps(min1, min2, m1);
            const __m256 om2 = _mm256_blendv_ps(min1, min2, m2);

            const __m256 f0 = _mm256_fmadd_ps(wG, om0, _mm256_and_ps(m0, wR2));
            const __m256 f1 = _mm256_fmadd_ps(wG, om1, _mm256_and_ps(m1, wR2));
            const __m256 f2 = _mm256_fmadd_ps(wG, om2, _mm256_and_ps(m2, wR2));

            dv[v0] = _mm256_fmadd_ps(hq0, f0, dv[v0]);
            dv[v1] = _mm256_fmadd_ps(hq1, f1, dv[v1]);
            dv[v2] = _mm256_fmadd_ps(hq2, f2, dv[v2]);

            dxs[i] = _mm256_mul_ps(v_beta, _mm256_mul_ps(_mm256_add_ps(xsm, v_eps),
                                                         _mm256_sub_ps(min1, v_gamma)));
            dxl[i] = _mm256_mul_ps(v_alpha, _mm256_sub_ps(min1, v_delta));
        }

        for (int j = 0; j < ms; ++j) {
            const int idx = m3 + j;
            const __m256 xsm = xs[idx];
            const __m256 xlm = xl[idx];
            const __m256 wG  = _mm256_mul_ps(xlm, xsm);
            __m256 Cm;

            if (cls[j].len == 2) {
                const int v0 = cls[j].v0, v1 = cls[j].v1;
                const __m256 hq0 = _mm256_set1_ps(cls[j].hq0);
                const __m256 hq1 = _mm256_set1_ps(cls[j].hq1);
                const __m256 d0 = _mm256_fnmadd_ps(hq0, v[v0], half);
                const __m256 d1 = _mm256_fnmadd_ps(hq1, v[v1], half);
                const __m256 m0 = _mm256_cmp_ps(d0, d1, _CMP_LE_OQ);
                const __m256 min1 = _mm256_min_ps(d0, d1);
                const __m256 min2 = _mm256_max_ps(d0, d1);
                Cm = min1;
                const __m256 wR2 = _mm256_mul_ps(
                    _mm256_add_ps(min1, min1),
                    _mm256_mul_ps(_mm256_fmadd_ps(v_zeta, xlm, one),
                                  _mm256_sub_ps(one, xsm)));
                const __m256 f0 = _mm256_fmadd_ps(wG, _mm256_blendv_ps(min1, min2, m0),
                                                  _mm256_and_ps(m0, wR2));
                const __m256 f1 = _mm256_fmadd_ps(wG, _mm256_blendv_ps(min2, min1, m0),
                                                  _mm256_andnot_ps(m0, wR2));
                dv[v0] = _mm256_fmadd_ps(hq0, f0, dv[v0]);
                dv[v1] = _mm256_fmadd_ps(hq1, f1, dv[v1]);
            } else {
                const int v0 = cls[j].v0;
                const __m256 hq0 = _mm256_set1_ps(cls[j].hq0);
                const __m256 d0 = _mm256_fnmadd_ps(hq0, v[v0], half);
                Cm = d0;
                /* For k==1: min2=1.0 -> G = hq0 * 1.0, R = hq0 * (2*d0) */
                const __m256 wR2 = _mm256_mul_ps(
                    _mm256_add_ps(d0, d0),
                    _mm256_mul_ps(_mm256_fmadd_ps(v_zeta, xlm, one),
                                  _mm256_sub_ps(one, xsm)));
                dv[v0] = _mm256_fmadd_ps(hq0, _mm256_add_ps(wG, wR2), dv[v0]);
            }

            dxs[idx] = _mm256_mul_ps(v_beta, _mm256_mul_ps(_mm256_add_ps(xsm, v_eps),
                                                           _mm256_sub_ps(Cm, v_gamma)));
            dxl[idx] = _mm256_mul_ps(v_alpha, _mm256_sub_ps(Cm, v_delta));
        }

        __m256 v_max_dv = zero;
        for (int i = 0; i < n; ++i) {
            v_max_dv = _mm256_max_ps(v_max_dv, _mm256_andnot_ps(sign_bit, dv[i]));
        }
        _mm256_store_ps(max_dv, v_max_dv);

        for (int L = 0; L < NLANES; ++L) {
            float edt = dt[L];
            if (max_dv[L] * edt > 0.25f) edt = 0.25f / max_dv[L];
            if (edt < 1e-6f) edt = 1e-6f;
            eff_dt[L] = edt;
            if (max_dv[L] > 1e-9f) {
                float target = 0.15f / max_dv[L];
                if (target > 0.5f) target = 0.5f;
                if (target < 1e-5f) target = 1e-5f;
                dt[L] = 0.8f * dt[L] + 0.2f * target;
            }
        }
        const __m256 v_edt = _mm256_load_ps(eff_dt);

        uint8_t * restrict smask = tr.sign_mask;
        for (int i = 0; i < n; ++i) {
            __m256 nv = _mm256_fmadd_ps(v_edt, dv[i], v[i]);
            nv = _mm256_min_ps(one, _mm256_max_ps(neg_one, nv));
            v[i] = nv;
            uint8_t nm = (uint8_t)_mm256_movemask_ps(nv);
            uint8_t diff = nm ^ smask[i];
            if (__builtin_expect(diff != 0, 0)) {
                smask[i] = nm;
                while (diff) {
                    int L = __builtin_ctz(diff);
                    diff &= (uint8_t)(diff - 1);
                    int8_t ns = (nm & (1u << L)) ? -1 : 1;
                    dmm_flip_var_lane(&tr, cnf, i, L, ns);
                }
            }
        }

        for (int c = 0; c < m; ++c) {
            __m256 nxs = _mm256_fmadd_ps(v_edt, dxs[c], xs[c]);
            xs[c] = _mm256_min_ps(one, _mm256_max_ps(zero, nxs));
            __m256 nxl = _mm256_fmadd_ps(v_edt, dxl[c], xl[c]);
            xl[c] = _mm256_min_ps(v_xl_max, _mm256_max_ps(one, nxl));
        }

        steps++;

        for (int L = 0; L < NLANES; ++L) {
            int u = tr.n_unsat[L];
            if (u < res.best_unsat) res.best_unsat = u;
            if (__builtin_expect(u == 0, 0)) {
                uint8_t bit = (uint8_t)(1u << L);
                for (int i = 0; i < n; ++i) out_assign[i] = (tr.sign_mask[i] & bit) ? -1 : 1;
                int ver = cnf_count_unsat(cnf, out_assign);
                if (ver == 0) {
                    res.solved = 1;
                    res.verified_unsat = 0;
                    goto done;
                } else {
                    dmm_tracker_sync_all(&tr, cnf, v);
                }
            }
        }
    }

done:
    res.steps = steps;
    res.elapsed_sec = sat_now_sec() - t0;
    dmm_tracker_free(&tr);
    free(v); free(dv); free(xs); free(xl); free(dxs); free(dxl);
    return res;
}

int main(int argc, char **argv) {
    const char *corpus_dir = "../n7_pnp_toroidal_3sat_hillclimb/corpus";
    const char *out_json = "logs/dmm_8lane_std.json";
    const char *wit_jsonl = "logs/dmm_8lane_std_witnesses.jsonl";
    const char *only_solver = NULL;
    const char *only_family = NULL;
    double timeout_sec = 0.5;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--witnesses") == 0 && i + 1 < argc) wit_jsonl = argv[++i];
        else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) timeout_sec = atof(argv[++i]);
        else if (strcmp(argv[i], "--solver") == 0 && i + 1 < argc) only_solver = argv[++i];
        else if (strcmp(argv[i], "--family") == 0 && i + 1 < argc) only_family = argv[++i];
    }

    HarnessSolver solvers[] = {
        {"DMM_BEARDEN_8LANE", solve_dmm_bearden_8lane}
    };
    return harness_run_suite(corpus_dir, out_json, wit_jsonl, timeout_sec,
                             solvers, 1, only_solver, only_family);
}
