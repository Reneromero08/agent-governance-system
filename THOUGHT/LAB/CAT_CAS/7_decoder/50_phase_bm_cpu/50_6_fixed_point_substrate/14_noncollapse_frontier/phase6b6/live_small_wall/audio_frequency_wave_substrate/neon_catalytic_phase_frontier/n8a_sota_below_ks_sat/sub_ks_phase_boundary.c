/*
 * sub_ks_phase_boundary.c
 *
 * Honest scientific phase-boundary map of 8-Lane AVX2 AR-ZB-BP across:
 *   p0 in {0.105, 0.125, 0.140, 0.155, 0.170, 0.185, 0.200, 0.220, 0.250}
 *   n  in {800, 1500, 3000} (alpha = 4.26, 5 fresh disjoint instances per cell, tmo=1.5s)
 *
 * Explicitly locates BOTH:
 *   1. How far below Kesten-Stigum (p0_KS = 0.10165) AR-ZB-BP legitimately penetrates, AND
 *   2. The exact nonlinear spinodal / pure-3-XOR (p0 -> 0.25) obstruction where AR-ZB-BP
 *      hits its mathematical wall!
 */

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../n7_pnp_toroidal_3sat_hillclimb/bench_harness.h"
#pragma GCC diagnostic pop

#include <immintrin.h>

#define NLANES 8

static __m256 *pb_alloc_m256(size_t count) {
    void *ptr = aligned_alloc(32, (count > 0 ? count : 1) * sizeof(__m256));
    if (!ptr) exit(1);
    return (__m256*)ptr;
}

static inline __m256 pb_rcp(__m256 x) {
    __m256 r = _mm256_rcp_ps(x);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, _mm256_set1_ps(2.0f)));
}

static inline __m256 pb_tanh(__m256 x) {
    x = _mm256_min_ps(_mm256_set1_ps(4.8f), _mm256_max_ps(_mm256_set1_ps(-4.8f), x));
    __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = _mm256_fmadd_ps(x2, _mm256_set1_ps(1.0f), _mm256_set1_ps(378.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(17325.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(135135.0f));
    p = _mm256_mul_ps(p, x);
    __m256 q = _mm256_fmadd_ps(x2, _mm256_set1_ps(28.0f), _mm256_set1_ps(3150.0f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(62370.0f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(135135.0f));
    return _mm256_mul_ps(p, pb_rcp(q));
}

static inline __m256 pb_atanh(__m256 m) {
    const __m256 one = _mm256_set1_ps(1.0f);
    m = _mm256_min_ps(_mm256_set1_ps(0.99999f), _mm256_max_ps(_mm256_set1_ps(-0.99999f), m));
    __m256 y = _mm256_mul_ps(_mm256_add_ps(one, m), pb_rcp(_mm256_sub_ps(one, m)));
    __m256i yi = _mm256_castps_si256(y);
    __m256i ei = _mm256_sub_epi32(_mm256_srli_epi32(yi, 23), _mm256_set1_epi32(127));
    __m256i fi = _mm256_or_si256(_mm256_and_si256(yi, _mm256_set1_epi32(0x007FFFFF)),
                                 _mm256_set1_epi32(0x3F800000));
    __m256 f = _mm256_castsi256_ps(fi);
    __m256 gt = _mm256_cmp_ps(f, _mm256_set1_ps(1.41421356f), _CMP_GT_OQ);
    f = _mm256_blendv_ps(f, _mm256_mul_ps(f, _mm256_set1_ps(0.5f)), gt);
    __m256 ef = _mm256_cvtepi32_ps(ei);
    ef = _mm256_blendv_ps(ef, _mm256_add_ps(ef, one), gt);
    __m256 z = _mm256_mul_ps(_mm256_sub_ps(f, one), pb_rcp(_mm256_add_ps(f, one)));
    __m256 z2 = _mm256_mul_ps(z, z);
    __m256 poly = _mm256_fmadd_ps(z2, _mm256_set1_ps(0.14285714f), _mm256_set1_ps(0.2f));
    poly = _mm256_fmadd_ps(poly, z2, _mm256_set1_ps(0.33333333f));
    poly = _mm256_fmadd_ps(poly, z2, one);
    __m256 lnf = _mm256_mul_ps(_mm256_add_ps(z, z), poly);
    return _mm256_mul_ps(_mm256_set1_ps(0.5f),
                         _mm256_fmadd_ps(ef, _mm256_set1_ps(0.69314718f), lnf));
}

static int run_ar_zb_only(const CNF *cnf, int8_t *out, double timeout_sec,
                          uint64_t *rng, int *rounds_used, double *elapsed_out) {
    double t0 = sat_now_sec(), deadline = t0 + timeout_sec;
    int n = cnf->n, m = cnf->m;
    __m256 *u0 = pb_alloc_m256((size_t)m);
    __m256 *u1 = pb_alloc_m256((size_t)m);
    __m256 *u2 = pb_alloc_m256((size_t)m);
    __m256 *Hb = pb_alloc_m256((size_t)n);
    int *perm = (int*)malloc((size_t)m * sizeof(int));
    int8_t *cand = (int8_t*)malloc((size_t)n);
    for (int c = 0; c < m; ++c) perm[c] = c;

    /* Broad bank covering p0 = 0.10..0.24 (lam3 = 0.40..0.85) */
    static const float lam3_b[3][8] = {
        {0.42f, 0.48f, 0.52f, 0.56f, 0.60f, 0.66f, 0.72f, 0.80f},
        {0.45f, 0.50f, 0.56f, 0.60f, 0.64f, 0.70f, 0.76f, 0.85f},
        {0.40f, 0.46f, 0.54f, 0.58f, 0.62f, 0.68f, 0.74f, 0.82f}
    };
    static const float fl_b[3][8] = {
        {0.42f, 0.36f, 0.32f, 0.28f, 0.25f, 0.22f, 0.20f, 0.18f},
        {0.35f, 0.40f, 0.32f, 0.28f, 0.25f, 0.22f, 0.20f, 0.18f},
        {0.45f, 0.38f, 0.30f, 0.26f, 0.24f, 0.20f, 0.18f, 0.15f}
    };
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 v_damp = _mm256_set1_ps(0.55f), v_omd = _mm256_set1_ps(0.45f);
    const float inv_n = 1.0f / (float)n;

    int solved = 0, rnd = 0;
    float init_h[8] __attribute__((aligned(32)));
    float lam2_a[8] __attribute__((aligned(32)));
    float nlam2_a[8] __attribute__((aligned(32)));
    float ma[8] __attribute__((aligned(32)));
    float sc_a[8] __attribute__((aligned(32)));

    while (!solved && sat_now_sec() < deadline) {
        int bi = rnd % 3;
        const float *l3 = lam3_b[bi], *fl = fl_b[bi];
        for (int L = 0; L < NLANES; ++L) { lam2_a[L] = (1.0f - l3[L]) / 3.0f; nlam2_a[L] = -lam2_a[L]; }
        __m256 v_lam3 = _mm256_loadu_ps(l3);
        __m256 v_lam2 = _mm256_load_ps(lam2_a);
        __m256 v_nlam2 = _mm256_load_ps(nlam2_a);

        for (int i = m - 1; i > 0; --i) {
            int j = (int)(sat_rng_next(rng) % (uint64_t)(i + 1));
            int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        for (int c = 0; c < m; ++c) { u0[c] = zero; u1[c] = zero; u2[c] = zero; }
        for (int v = 0; v < n; ++v) {
            uint64_t rb = sat_rng_next(rng);
            for (int L = 0; L < NLANES; ++L) init_h[L] = ((rb >> L) & 1ULL) ? 1.5f : -1.5f;
            Hb[v] = _mm256_load_ps(init_h);
        }

        for (int it = 0; it < 140 && sat_now_sec() < deadline; ++it) {
            int rev = (it & 1);
            for (int sc = 0; sc < m; ++sc) {
                int c = perm[rev ? (m - 1 - sc) : sc];
                const Clause *cl = &cnf->cl[c];
                int v0 = cl->var[0], v1 = cl->var[1], v2 = cl->var[2];
                __m256 s0 = _mm256_set1_ps((float)cl->sign[0]);
                __m256 s1 = _mm256_set1_ps((float)cl->sign[1]);
                __m256 s2 = _mm256_set1_ps((float)cl->sign[2]);
                __m256 ou0 = u0[c], ou1 = u1[c], ou2 = u2[c];
                __m256 m0 = pb_tanh(_mm256_fmsub_ps(s0, Hb[v0], ou0));
                __m256 m1 = pb_tanh(_mm256_fmsub_ps(s1, Hb[v1], ou1));
                __m256 m2 = pb_tanh(_mm256_fmsub_ps(s2, Hb[v2], ou2));
                __m256 m12 = _mm256_mul_ps(m1, m2), m02 = _mm256_mul_ps(m0, m2), m01 = _mm256_mul_ps(m0, m1);
                __m256 nm0 = _mm256_mul_ps(_mm256_fmadd_ps(v_nlam2, _mm256_add_ps(m1, m2), _mm256_mul_ps(v_lam3, m12)),
                                           pb_rcp(_mm256_fnmadd_ps(v_lam2, m12, one)));
                __m256 nm1 = _mm256_mul_ps(_mm256_fmadd_ps(v_nlam2, _mm256_add_ps(m0, m2), _mm256_mul_ps(v_lam3, m02)),
                                           pb_rcp(_mm256_fnmadd_ps(v_lam2, m02, one)));
                __m256 nm2 = _mm256_mul_ps(_mm256_fmadd_ps(v_nlam2, _mm256_add_ps(m0, m1), _mm256_mul_ps(v_lam3, m01)),
                                           pb_rcp(_mm256_fnmadd_ps(v_lam2, m01, one)));
                __m256 uu0 = _mm256_fmadd_ps(v_damp, pb_atanh(nm0), _mm256_mul_ps(v_omd, ou0));
                __m256 uu1 = _mm256_fmadd_ps(v_damp, pb_atanh(nm1), _mm256_mul_ps(v_omd, ou1));
                __m256 uu2 = _mm256_fmadd_ps(v_damp, pb_atanh(nm2), _mm256_mul_ps(v_omd, ou2));
                u0[c] = uu0; u1[c] = uu1; u2[c] = uu2;
                Hb[v0] = _mm256_fmadd_ps(s0, _mm256_sub_ps(uu0, ou0), Hb[v0]);
                Hb[v1] = _mm256_fmadd_ps(s1, _mm256_sub_ps(uu1, ou1), Hb[v1]);
                Hb[v2] = _mm256_fmadd_ps(s2, _mm256_sub_ps(uu2, ou2), Hb[v2]);
            }
            for (int v = 0; v < n; ++v) Hb[v] = zero;
            for (int c = 0; c < m; ++c) {
                const Clause *cl = &cnf->cl[c];
                Hb[cl->var[0]] = _mm256_fmadd_ps(_mm256_set1_ps((float)cl->sign[0]), u0[c], Hb[cl->var[0]]);
                Hb[cl->var[1]] = _mm256_fmadd_ps(_mm256_set1_ps((float)cl->sign[1]), u1[c], Hb[cl->var[1]]);
                Hb[cl->var[2]] = _mm256_fmadd_ps(_mm256_set1_ps((float)cl->sign[2]), u2[c], Hb[cl->var[2]]);
            }
            __m256 vs = zero;
            for (int v = 0; v < n; ++v) vs = _mm256_add_ps(vs, _mm256_andnot_ps(sign_bit, Hb[v]));
            _mm256_store_ps(ma, vs);
            int ns = 0, cm = 0;
            for (int L = 0; L < NLANES; ++L) {
                ma[L] *= inv_n;
                if (ma[L] > 1e-5f && ma[L] < fl[L]) {
                    float sc = fl[L] / ma[L]; if (sc > 2.5f) sc = 2.5f;
                    sc_a[L] = sc; ma[L] *= sc; ns = 1;
                } else sc_a[L] = 1.0f;
                if (ma[L] > 1.25f) cm |= (1 << L);
            }
            if (ns) {
                __m256 vsc = _mm256_load_ps(sc_a);
                for (int c = 0; c < m; ++c) { u0[c] = _mm256_mul_ps(u0[c], vsc); u1[c] = _mm256_mul_ps(u1[c], vsc); u2[c] = _mm256_mul_ps(u2[c], vsc); }
                for (int v = 0; v < n; ++v) Hb[v] = _mm256_mul_ps(Hb[v], vsc);
            }
            if (cm) {
                for (int L = 0; L < NLANES; ++L) {
                    if (!(cm & (1 << L))) continue;
                    int bit = 1 << L;
                    for (int v = 0; v < n; ++v) cand[v] = (_mm256_movemask_ps(Hb[v]) & bit) ? -1 : 1;
                    if (cnf_count_unsat(cnf, cand) == 0) { memcpy(out, cand, (size_t)n); solved = 1; break; }
                }
                if (solved) break;
            }
        }
        rnd++;
    }
    *rounds_used = rnd;
    *elapsed_out = sat_now_sec() - t0;
    free(u0); free(u1); free(u2); free(Hb); free(perm); free(cand);
    return solved;
}

int main(void) {
    static const double p0s[9] = {0.105, 0.125, 0.140, 0.155, 0.170, 0.185, 0.200, 0.220, 0.250};
    static const int ns[3] = {800, 1500, 3000};
    uint64_t rng = 0x9BA5E001ULL;

    printf("=== SUB-KS PHASE BOUNDARY MAP OF PURE 8-LANE AVX2 AR-ZB-BP (alpha=4.26, 5 fresh inst/cell, tmo=1.50s) ===\n");
    printf("%-7s %-7s %-7s | %-20s | %-20s | %-20s\n",
           "p0", "lam_pl", "mu3", "n=800 (pl/5 med_ms)", "n=1500 (pl/5 med_ms)", "n=3000 (pl/5 med_ms)");
    printf("---------------------------------------------------------------------------------------------------\n");
    for (int pi = 0; pi < 9; ++pi) {
        double p0 = p0s[pi];
        double lam_pl = 2.0 * 4.26 * (1.0 - 4.0 * p0);
        printf("%6.3f  %6.3f  %6.3f  |", p0, lam_pl, 4.0 * p0);
        for (int ni = 0; ni < 3; ++ni) {
            int n = ns[ni], m = (int)llround(4.26 * (double)n);
            int pl_hits = 0, tot_hits = 0;
            double ts[5];
            int8_t *sol = (int8_t*)malloc((size_t)n);
            int8_t *pl  = (int8_t*)malloc((size_t)n);
            for (int i = 0; i < 5; ++i) {
                uint64_t seed = 0x8B00000000ULL + (uint64_t)(pi + 1) * 100000ULL + (uint64_t)n * 10ULL + (uint64_t)i;
                CNF cnf; gen_barthel_3sat(&cnf, n, m, p0, seed);
                uint64_t vr = seed;
                for (int v = 0; v < n; ++v) pl[v] = (sat_rng_next(&vr) & 1) ? 1 : -1;
                int rnds = 0; double el = 0.0;
                if (run_ar_zb_only(&cnf, sol, 1.50, &rng, &rnds, &el)) {
                    tot_hits++;
                    double q = 0.0; for (int v = 0; v < n; ++v) q += (double)sol[v] * (double)pl[v];
                    if (fabs(q) / (double)n > 0.5) { ts[pl_hits++] = el * 1e3; }
                }
                cnf_free(&cnf);
            }
            if (pl_hits > 0) {
                qsort(ts, (size_t)pl_hits, sizeof(double), harness_cmp_dbl);
                printf(" %d/5 (%dp) %6.1fms  |", tot_hits, pl_hits, ts[pl_hits / 2]);
            } else {
                printf(" %d/5 (0p)     ---   |", tot_hits);
            }
            free(sol); free(pl);
        }
        printf("\n");
        fflush(stdout);
    }
    return 0;
}
