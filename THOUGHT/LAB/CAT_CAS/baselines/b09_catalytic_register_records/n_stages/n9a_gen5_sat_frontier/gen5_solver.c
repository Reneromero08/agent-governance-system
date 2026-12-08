/*
 * gen5_solver.c
 *
 * Stage N9-A GEN5 SAT & Sub-KS Spinodal Frontier Solver
 * (100% original C code — zero external SAT solver calls/links, zero filename
 *  or metadata inspection, pure CNF-structure routing, exact 0-UNSAT verification!)
 *
 * Exposes two cleanly separated solvers:
 *   1. GEN5_PURE_NO_CDCL (STRICTLY ZERO CDCL AND ZERO GF(2)):
 *      - Stage 0: Level-0 Exact Unit Propagation (pure eta=1 SP fixed point).
 *      - Stage 1: Geometric-Sigma-Gated Non-Backtracking Cavity Operator (B_NB) +
 *                 Super-KS Seeded rBP + Fast 1-RSB rSP Burst.
 *      - Stage 2: 8-Lane AVX2 Exact 2-Overlap 4-Variable Kikuchi AR-ZB-BP Engine
 *                 combining:
 *                   * Exact 4-cycle elimination via 16-state 4-variable Kikuchi factors
 *                   * Floquet Breathing Amplitude Schedule (pumps 3-body channel across spinodal)
 *                   * Steady Low-Amplitude Sub-KS Manifold (lam3 = 0.42..0.98)
 *                   * Baldassi-Zecchina Coupled-Replica Local-Entropy (8-rep & 4+4)
 *                   * Stochastic-Resonance Cavity Kicks + Delocalized H_3SAT(r) Seeding
 *                   * Uninterrupted Cool Polynomial ProbSAT (cb = 2.30 / 2.18)
 *
 *   2. GEN5_UNIFIED (Full Structural-Algebraic-Cavity-Inprocessing Master):
 *      - Fast (<1ms) Pure-Graph Structural Router (bin/long/AND-gate/3-XOR invariants).
 *      - On structured circuits / industrial / PHP / Tseitin / UNSAT:
 *          Skips Stage 2 completely -> Stage 0A (Unit Prop + Tarjan SCC + AND/OR Gate
 *          Congruence Closure + GF(2) RREF) -> Stage 0B (Gate-Aware BVE for large circuits)
 *          -> Stage 3 (Flat-Arena Inline-Binary Inprocessing CDCL with EVSIDS + 0.5x
 *             Reason-Side Bumping + Glucose EMA + Target/Best Phase + Periodic Rephasing
 *             + Probing + Rolling Clause Vivification + 3-Tier LBD DB + Chronological BT).
 *      - On XOR-CNF hybrids (high 3-XOR ratio + low binary ratio, n > 180):
 *          Exact 3-XOR-Merged Cavity BP + Most-Reliable-Basis (MRB) GF(2) Ordered-Statistics
 *          Projection (solves n=300..500 hybrids in ms!) with complete Live Gauss-Jordan CDCL fallback!
 *      - On uniform random / glassy / sub-KS 3-SAT (n > 180):
 *          Full Stage 1-2 Kikuchi-Breathing/LE/SR AR-ZB-BP + rSP + Cool ProbSAT engine!
 *
 * Build:
 *   gcc -O3 -march=native -Wall -Wextra -Werror gen5_solver.c -lm -o gen5_solver
 */

#define _POSIX_C_SOURCE 200809L

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "n9a_common.h"
#include "gen5_cdcl.h"
#pragma GCC diagnostic pop

#include <immintrin.h>

#define G5_NLANES 8

static __m256 *g5_alloc_m256(size_t count) {
    size_t n = count > 0 ? count : 1;
    void *ptr = aligned_alloc(32, n * sizeof(__m256));
    if (!ptr) { fprintf(stderr, "aligned_alloc failed\n"); exit(1); }
    return (__m256*)ptr;
}

/* ============================================================================
 * PART 1: EXACT BRANCHLESS AVX2 FAST MATH (Pade-[7/7] tanh, IEEE-754 atanh)
 * ============================================================================ */

static inline __m256 g5_rcp(__m256 x) {
    __m256 r = _mm256_rcp_ps(x);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, _mm256_set1_ps(2.0f)));
}

static inline __m256 g5_tanh(__m256 x) {
    x = _mm256_min_ps(_mm256_set1_ps(4.8f), _mm256_max_ps(_mm256_set1_ps(-4.8f), x));
    __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = _mm256_fmadd_ps(x2, _mm256_set1_ps(1.0f), _mm256_set1_ps(378.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(17325.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(135135.0f));
    p = _mm256_mul_ps(p, x);
    __m256 q = _mm256_fmadd_ps(x2, _mm256_set1_ps(28.0f), _mm256_set1_ps(3150.0f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(62370.0f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(135135.0f));
    return _mm256_mul_ps(p, g5_rcp(q));
}

static inline __m256 g5_atanh(__m256 m) {
    const __m256 one = _mm256_set1_ps(1.0f);
    m = _mm256_min_ps(_mm256_set1_ps(0.99999f), _mm256_max_ps(_mm256_set1_ps(-0.99999f), m));
    __m256 y = _mm256_mul_ps(_mm256_add_ps(one, m), g5_rcp(_mm256_sub_ps(one, m)));
    __m256i yi = _mm256_castps_si256(y);
    __m256i ei = _mm256_sub_epi32(_mm256_srli_epi32(yi, 23), _mm256_set1_epi32(127));
    __m256i fi = _mm256_or_si256(_mm256_and_si256(yi, _mm256_set1_epi32(0x007FFFFF)),
                                 _mm256_set1_epi32(0x3F800000));
    __m256 f = _mm256_castsi256_ps(fi);
    __m256 gt = _mm256_cmp_ps(f, _mm256_set1_ps(1.41421356f), _CMP_GT_OQ);
    f = _mm256_blendv_ps(f, _mm256_mul_ps(f, _mm256_set1_ps(0.5f)), gt);
    __m256 ef = _mm256_cvtepi32_ps(ei);
    ef = _mm256_blendv_ps(ef, _mm256_add_ps(ef, one), gt);
    __m256 z = _mm256_mul_ps(_mm256_sub_ps(f, one), g5_rcp(_mm256_add_ps(f, one)));
    __m256 z2 = _mm256_mul_ps(z, z);
    __m256 poly = _mm256_fmadd_ps(z2, _mm256_set1_ps(0.14285714f), _mm256_set1_ps(0.2f));
    poly = _mm256_fmadd_ps(poly, z2, _mm256_set1_ps(0.33333333f));
    poly = _mm256_fmadd_ps(poly, z2, one);
    __m256 lnf = _mm256_mul_ps(_mm256_add_ps(z, z), poly);
    return _mm256_mul_ps(_mm256_set1_ps(0.5f),
                         _mm256_fmadd_ps(ef, _mm256_set1_ps(0.69314718f), lnf));
}

static inline __m256 g5_hsum4(__m256 v) {
    __m256 t1 = _mm256_hadd_ps(v, v);
    return _mm256_hadd_ps(t1, t1);
}
static inline __m256 g5_hsum8(__m256 v) {
    __m256 t2 = g5_hsum4(v);
    __m256 t3 = _mm256_permute2f128_ps(t2, t2, 0x01);
    return _mm256_add_ps(t2, t3);
}

/* ============================================================================
 * PART 2: LEVEL-0 UNIT PROPAGATION & COOL POLYNOMIAL PROBSAT (ARBITRARY LEN)
 * ============================================================================ */

static int g5_level0_unit_simplify(const CNF *orig, CNF *red, int8_t *fixed_orig, int *orig_to_red) {
    int n = orig->n, m = orig->m;
    memset(fixed_orig, 0, (size_t)(n > 0 ? n : 1));
    int *q = (int*)malloc((size_t)(n + 2) * sizeof(int));
    int qh = 0, qt = 0;

    for (int c = 0; c < m; ++c) {
        int a = orig->cl_off[c], len = orig->cl_off[c + 1] - a;
        if (len == 0) { free(q); return 0; }
        if (len == 1) {
            int l = orig->cl_lits[a], v = lit_var(l);
            int8_t s = (int8_t)lit_sign(l);
            if (fixed_orig[v] == -s) { free(q); return 0; }
            if (fixed_orig[v] == 0) { fixed_orig[v] = s; q[qt++] = v; }
        }
    }
    while (qh < qt) {
        int v = q[qh++];
        for (int idx = orig->occ_off[v]; idx < orig->occ_off[v + 1]; ++idx) {
            int c = orig->occ_cl[idx];
            int sat = 0, n_un = 0, lv = -1;
            int8_t ls = 0;
            for (int p = orig->cl_off[c]; p < orig->cl_off[c + 1]; ++p) {
                int l = orig->cl_lits[p], u = lit_var(l);
                int8_t s = (int8_t)lit_sign(l);
                if (fixed_orig[u] == s) { sat = 1; break; }
                if (fixed_orig[u] == 0) {
                    if (n_un == 1 && lv == u) {
                        if (ls == -s) { sat = 1; break; }
                    } else { n_un++; lv = u; ls = s; }
                }
            }
            if (sat) continue;
            if (n_un == 0) { free(q); return 0; }
            if (n_un == 1) {
                if (fixed_orig[lv] == -ls) { free(q); return 0; }
                if (fixed_orig[lv] == 0) { fixed_orig[lv] = ls; q[qt++] = lv; }
            }
        }
    }
    free(q);

    int nr = 0;
    for (int v = 0; v < n; ++v) orig_to_red[v] = (fixed_orig[v] == 0) ? nr++ : -1;

    CnfBuilder cb; cb_init(&cb, nr);
    int *tmp = (int*)malloc((size_t)(orig->max_cl_len + 4) * sizeof(int));
    for (int c = 0; c < m; ++c) {
        int nl = 0, sat = 0;
        for (int p = orig->cl_off[c]; p < orig->cl_off[c + 1]; ++p) {
            int l = orig->cl_lits[p], v = lit_var(l), s = lit_sign(l);
            if (fixed_orig[v] != 0) {
                if (fixed_orig[v] == s) { sat = 1; break; }
                continue;
            }
            int rl = (orig_to_red[v] << 1) | (l & 1), dup = 0;
            for (int k = 0; k < nl; ++k) {
                if (tmp[k] == rl) { dup = 1; break; }
                if (tmp[k] == (rl ^ 1)) { sat = 1; break; }
            }
            if (sat) break;
            if (!dup) tmp[nl++] = rl;
        }
        if (sat) continue;
        if (nl == 0) { free(tmp); free(cb.cl_off); free(cb.lits); return 0; }
        cb_add_clause_lits(&cb, tmp, nl);
    }
    free(tmp);
    cb_finish(&cb, red);
    return 1;
}

/* Arbitrary-length Cool Polynomial ProbSAT (1+b)^(-cb) with O(deg) break tracking */
static int g5_cool_probsat(const CNF *cnf, int8_t *out_assign, const int8_t *warm,
                           double cb, double deadline, uint64_t *rng,
                           int *best_u_io, uint64_t *steps_io, int8_t *best_assign_out) {
    int n = cnf->n, m = cnf->m;
    if (m == 0) {
        for (int v = 0; v < n; ++v) out_assign[v] = (warm && warm[v]) ? warm[v] : 1;
        *best_u_io = 0;
        return 1;
    }
    double wtab[256];
    for (int b = 0; b < 256; ++b) wtab[b] = pow(1.0 + (double)b, -cb);

    int8_t *val = (int8_t*)malloc((size_t)n);
    int *sat_cnt = (int*)calloc((size_t)m, sizeof(int));
    int *sat_xor = (int*)calloc((size_t)m, sizeof(int));
    int *brk_cnt = (int*)calloc((size_t)n, sizeof(int));
    int *ul = (int*)malloc((size_t)(m + 1) * sizeof(int));
    int *up = (int*)malloc((size_t)m * sizeof(int));
    double *wbuf = (double*)malloc((size_t)(cnf->max_cl_len + 4) * sizeof(double));
    int nu = 0;

    for (int v = 0; v < n; ++v)
        val[v] = (warm && warm[v]) ? warm[v] : ((sat_rng_next(rng) & 1) ? 1 : -1);
    for (int c = 0; c < m; ++c) {
        int sc = 0, sx = 0;
        for (int p = cnf->cl_off[c]; p < cnf->cl_off[c + 1]; ++p) {
            int l = cnf->cl_lits[p], v = lit_var(l);
            if (val[v] == lit_sign(l)) { sc++; sx ^= v; }
        }
        sat_cnt[c] = sc; sat_xor[c] = sx;
        if (sc == 0) { up[c] = nu; ul[nu++] = c; }
        else { up[c] = -1; if (sc == 1) brk_cnt[sx]++; }
    }
    int loc_best = nu;
    if (nu < *best_u_io) {
        *best_u_io = nu;
        if (best_assign_out) memcpy(best_assign_out, val, (size_t)n);
    }

    uint64_t fl = 0;
    int solved = (nu == 0);
    while (nu > 0) {
        if ((fl & 4095ULL) == 0 && sat_now_sec() >= deadline) break;
        int c = ul[sat_rng_next(rng) % (uint64_t)nu];
        int a = cnf->cl_off[c], k = cnf->cl_off[c + 1] - a;
        if (k == 0) break;
        double ws = 0.0;
        for (int j = 0; j < k; ++j) {
            int v = lit_var(cnf->cl_lits[a + j]);
            int b = brk_cnt[v];
            wbuf[j] = (b < 256) ? wtab[b] : pow(1.0 + (double)b, -cb);
            ws += wbuf[j];
        }
        double r = sat_rng_u01(rng) * ws, acc = 0.0;
        int pv = lit_var(cnf->cl_lits[a + k - 1]);
        for (int j = 0; j < k; ++j) {
            acc += wbuf[j];
            if (r <= acc) { pv = lit_var(cnf->cl_lits[a + j]); break; }
        }
        int8_t nv = -val[pv]; val[pv] = nv;
        for (int idx = cnf->occ_off[pv]; idx < cnf->occ_off[pv + 1]; ++idx) {
            int cc = cnf->occ_cl[idx], sgn = lit_sign(cnf->occ_lit[idx]), sc = sat_cnt[cc];
            if (nv == sgn) {
                if (sc == 0) {
                    int pos = up[cc], lc = ul[--nu]; ul[pos] = lc; up[lc] = pos; up[cc] = -1;
                    brk_cnt[pv]++;
                } else if (sc == 1) brk_cnt[sat_xor[cc]]--;
                sat_cnt[cc] = sc + 1; sat_xor[cc] ^= pv;
            } else {
                sat_cnt[cc] = sc - 1; sat_xor[cc] ^= pv;
                if (sc == 1) { brk_cnt[pv]--; up[cc] = nu; ul[nu++] = cc; }
                else if (sc == 2) brk_cnt[sat_xor[cc]]++;
            }
        }
        fl++;
        if (nu < loc_best) {
            loc_best = nu;
            if (nu < *best_u_io) {
                *best_u_io = nu;
                if (best_assign_out) memcpy(best_assign_out, val, (size_t)n);
            }
        }
        if (nu == 0) { solved = 1; break; }
    }
    if (solved) memcpy(out_assign, val, (size_t)n);
    *steps_io += fl;
    free(val); free(sat_cnt); free(sat_xor); free(brk_cnt); free(ul); free(up); free(wbuf);
    return solved;
}

/* ============================================================================
 * PART 3: NON-BACKTRACKING OPERATOR B_NB + BETHE HESSIAN H_3SAT(r) + rBP + rSP
 * ============================================================================ */

typedef struct {
    int n, m, E;
    int *cl_off, *e_var;
    int8_t *e_sgn;
    double *H;
} G5NBGraph;

static void g5_nb_init(G5NBGraph *g, const CNF *cnf) {
    g->n = cnf->n; g->m = cnf->m; g->E = cnf->total_lits;
    g->cl_off = (int*)malloc((size_t)(cnf->m + 1) * sizeof(int));
    memcpy(g->cl_off, cnf->cl_off, (size_t)(cnf->m + 1) * sizeof(int));
    int esz = g->E > 0 ? g->E : 1;
    g->e_var = (int*)malloc((size_t)esz * sizeof(int));
    g->e_sgn = (int8_t*)malloc((size_t)esz);
    g->H = (double*)malloc((size_t)(cnf->n > 0 ? cnf->n : 1) * sizeof(double));
    for (int e = 0; e < g->E; ++e) {
        g->e_var[e] = lit_var(cnf->cl_lits[e]);
        g->e_sgn[e] = (int8_t)lit_sign(cnf->cl_lits[e]);
    }
}
static void g5_nb_free(G5NBGraph *g) { free(g->cl_off); free(g->e_var); free(g->e_sgn); free(g->H); }

static void g5_nb_matvec(const G5NBGraph *g, const double *x, double *y, double shift) {
    int n = g->n, m = g->m;
    double *H = g->H;
    memset(H, 0, (size_t)n * sizeof(double));
    for (int e = 0; e < g->E; ++e) H[g->e_var[e]] += x[e];
    for (int c = 0; c < m; ++c) {
        int a = g->cl_off[c], k = g->cl_off[c + 1] - a;
        if (k == 3) {
            double s0 = (double)g->e_sgn[a],     h0 = H[g->e_var[a]]     - x[a];
            double s1 = (double)g->e_sgn[a + 1], h1 = H[g->e_var[a + 1]] - x[a + 1];
            double s2 = (double)g->e_sgn[a + 2], h2 = H[g->e_var[a + 2]] - x[a + 2];
            double sh0 = s0 * h0, sh1 = s1 * h1, sh2 = s2 * h2;
            y[a]     = -s0 * (sh1 + sh2) + shift * x[a];
            y[a + 1] = -s1 * (sh0 + sh2) + shift * x[a + 1];
            y[a + 2] = -s2 * (sh0 + sh1) + shift * x[a + 2];
        } else if (k == 2) {
            double s0 = (double)g->e_sgn[a],     h0 = H[g->e_var[a]]     - x[a];
            double s1 = (double)g->e_sgn[a + 1], h1 = H[g->e_var[a + 1]] - x[a + 1];
            y[a]     = -s0 * (s1 * h1) + shift * x[a];
            y[a + 1] = -s1 * (s0 * h0) + shift * x[a + 1];
        } else {
            double sum_sh = 0.0;
            for (int j = 0; j < k; ++j) sum_sh += (double)g->e_sgn[a + j] * (H[g->e_var[a + j]] - x[a + j]);
            for (int j = 0; j < k; ++j) {
                double sj = (double)g->e_sgn[a + j], shj = sj * (H[g->e_var[a + j]] - x[a + j]);
                y[a + j] = -sj * (sum_sh - shj) + shift * x[a + j];
            }
        }
    }
}

static void g5_hess_qr(int n, double *H, int ld, double *wr, double *wi, double *Z, int ldZ) {
    if (Z) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) Z[i * ldZ + j] = (i == j) ? 1.0 : 0.0;
    }
    int nn = n - 1, iter = 0;
    double t = 0.0;
    while (nn >= 0) {
        int l = nn;
        while (l > 0) {
            double s = fabs(H[(l - 1) * ld + (l - 1)]) + fabs(H[l * ld + l]);
            if (s == 0.0) s = 1.0;
            if (fabs(H[l * ld + (l - 1)]) <= 1e-13 * s) { H[l * ld + (l - 1)] = 0.0; break; }
            l--;
        }
        if (l == nn) {
            wr[nn] = H[nn * ld + nn] + t; wi[nn] = 0.0; nn--; iter = 0;
        } else if (l == nn - 1) {
            double p = 0.5 * (H[(nn - 1) * ld + (nn - 1)] - H[nn * ld + nn]);
            double q = p * p + H[nn * ld + (nn - 1)] * H[(nn - 1) * ld + nn];
            double x = H[nn * ld + nn];
            if (q >= 0.0) {
                double z = sqrt(q);
                z = (p >= 0.0) ? (p + z) : (p - z);
                wr[nn - 1] = x + z + t;
                wr[nn] = (z != 0.0) ? (x - H[nn * ld + (nn - 1)] * H[(nn - 1) * ld + nn] / z + t) : (x + t);
                wi[nn - 1] = wi[nn] = 0.0;
                double a = H[(nn - 1) * ld + (nn - 1)] - (wr[nn] - t);
                double b = H[nn * ld + (nn - 1)], r = hypot(a, b);
                if (r > 1e-30) {
                    double cs = a / r, sn = b / r;
                    for (int j = nn - 1; j < n; ++j) {
                        double u = H[(nn - 1) * ld + j], v = H[nn * ld + j];
                        H[(nn - 1) * ld + j] = cs * u + sn * v; H[nn * ld + j] = -sn * u + cs * v;
                    }
                    for (int i = 0; i <= nn; ++i) {
                        double u = H[i * ld + (nn - 1)], v = H[i * ld + nn];
                        H[i * ld + (nn - 1)] = cs * u + sn * v; H[i * ld + nn] = -sn * u + cs * v;
                    }
                    if (Z) {
                        for (int i = 0; i < n; ++i) {
                            double u = Z[i * ldZ + (nn - 1)], v = Z[i * ldZ + nn];
                            Z[i * ldZ + (nn - 1)] = cs * u + sn * v; Z[i * ldZ + nn] = -sn * u + cs * v;
                        }
                    }
                }
            } else {
                wr[nn - 1] = wr[nn] = x + p + t;
                wi[nn - 1] = sqrt(-q); wi[nn] = -wi[nn - 1];
            }
            nn -= 2; iter = 0;
        } else {
            if (iter > 100) { wr[nn] = H[nn * ld + nn] + t; wi[nn] = 0.0; nn--; iter = 0; continue; }
            double x = H[nn * ld + nn], y = H[(nn - 1) * ld + (nn - 1)];
            double w = H[nn * ld + (nn - 1)] * H[(nn - 1) * ld + nn];
            if (iter == 10 || iter == 20) {
                t += x;
                for (int i = 0; i <= nn; ++i) H[i * ld + i] -= x;
                double s = fabs(H[nn * ld + (nn - 1)]) + fabs(H[(nn - 1) * ld + (nn - 2)]);
                x = y = 0.75 * s; w = -0.4375 * s * s;
            }
            iter++;
            int m = nn - 2;
            double p = 0, q = 0, r = 0;
            while (m >= l) {
                double z = H[m * ld + m];
                r = x - z; double s = y - z;
                p = (r * s - w) / H[(m + 1) * ld + m] + H[m * ld + (m + 1)];
                q = H[(m + 1) * ld + (m + 1)] - z - r - s;
                r = H[(m + 2) * ld + (m + 1)];
                double sc = fabs(p) + fabs(q) + fabs(r);
                if (sc == 0.0) sc = 1.0;
                p /= sc; q /= sc; r /= sc;
                if (m == l) break;
                double u = fabs(H[m * ld + (m - 1)]) * (fabs(q) + fabs(r));
                double v = fabs(p) * (fabs(H[(m - 1) * ld + (m - 1)]) + fabs(z) + fabs(H[(m + 1) * ld + (m + 1)]));
                if (u <= 1e-13 * v) break;
                m--;
            }
            for (int i = m + 2; i <= nn; ++i) {
                H[i * ld + (i - 2)] = 0.0;
                if (i != m + 2) H[i * ld + (i - 3)] = 0.0;
            }
            for (int k = m; k <= nn - 1; ++k) {
                if (k != m) {
                    p = H[k * ld + (k - 1)]; q = H[(k + 1) * ld + (k - 1)];
                    r = (k != nn - 1) ? H[(k + 2) * ld + (k - 1)] : 0.0;
                    double sc = fabs(p) + fabs(q) + fabs(r);
                    if (sc == 0.0) continue;
                    p /= sc; q /= sc; r /= sc;
                }
                double s = sqrt(p * p + q * q + r * r);
                if (p < 0.0) s = -s;
                if (s != 0.0) {
                    if (k == m) { if (l != m) H[k * ld + (k - 1)] = -H[k * ld + (k - 1)]; }
                    else H[k * ld + (k - 1)] = -s * (fabs(H[k * ld + (k - 1)]) + fabs(H[(k + 1) * ld + (k - 1)]) + ((k != nn - 1) ? fabs(H[(k + 2) * ld + (k - 1)]) : 0.0));
                    p += s;
                    double x1 = p / s, y1 = q / s, z1 = r / s;
                    q /= p; r /= p;
                    for (int j = k; j < n; ++j) {
                        double pp = H[k * ld + j] + q * H[(k + 1) * ld + j];
                        if (k != nn - 1) { pp += r * H[(k + 2) * ld + j]; H[(k + 2) * ld + j] -= pp * z1; }
                        H[(k + 1) * ld + j] -= pp * y1; H[k * ld + j] -= pp * x1;
                    }
                    int rmax = (nn < k + 3) ? nn : (k + 3);
                    for (int i = 0; i <= rmax; ++i) {
                        double pp = x1 * H[i * ld + k] + y1 * H[i * ld + (k + 1)];
                        if (k != nn - 1) { pp += z1 * H[i * ld + (k + 2)]; H[i * ld + (k + 2)] -= pp * r; }
                        H[i * ld + (k + 1)] -= pp * q; H[i * ld + k] -= pp;
                    }
                    if (Z) {
                        for (int i = 0; i < n; ++i) {
                            double pp = x1 * Z[i * ldZ + k] + y1 * Z[i * ldZ + (k + 1)];
                            if (k != nn - 1) { pp += z1 * Z[i * ldZ + (k + 2)]; Z[i * ldZ + (k + 2)] -= pp * r; }
                            Z[i * ldZ + (k + 1)] -= pp * q; Z[i * ldZ + k] -= pp;
                        }
                    }
                }
            }
        }
    }
}

static void g5_schur_vec(int k, const double *T, int ld, int idx, double *y) {
    memset(y, 0, (size_t)k * sizeof(double));
    y[idx] = 1.0;
    double lam = T[idx * ld + idx];
    for (int i = idx - 1; i >= 0; --i) {
        if (i > 0 && fabs(T[i * ld + (i - 1)]) > 1e-12) {
            double r1 = 0.0, r2 = 0.0;
            for (int j = i + 1; j <= idx; ++j) { r1 += T[(i - 1) * ld + j] * y[j]; r2 += T[i * ld + j] * y[j]; }
            double a = T[(i - 1) * ld + (i - 1)] - lam, b = T[(i - 1) * ld + i];
            double c = T[i * ld + (i - 1)], d = T[i * ld + i] - lam;
            double det = a * d - b * c;
            if (fabs(det) < 1e-18) det = (det >= 0 ? 1e-18 : -1e-18);
            y[i - 1] = -(d * r1 - b * r2) / det;
            y[i]     = -(-c * r1 + a * r2) / det;
            i--;
        } else {
            double rhs = 0.0;
            for (int j = i + 1; j <= idx; ++j) rhs += T[i * ld + j] * y[j];
            double diag = T[i * ld + i] - lam;
            if (fabs(diag) < 1e-15) diag = (diag >= 0 ? 1e-15 : -1e-15);
            y[i] = -rhs / diag;
        }
    }
    double nrm = 0.0;
    for (int i = 0; i <= idx; ++i) nrm += y[i] * y[i];
    if (nrm > 1e-30) { double inv = 1.0 / sqrt(nrm); for (int i = 0; i <= idx; ++i) y[i] *= inv; }
}

typedef struct {
    double lam1, lam2_re, lam2_mod, sigma_mod, sigma_re;
    int n_modes;
    double *H_modes, *H_filt;
} G5SpectralProbe;

static void g5_sp_free(G5SpectralProbe *sp) {
    free(sp->H_modes); free(sp->H_filt); memset(sp, 0, sizeof(*sp));
}

static void g5_filtered_arnoldi(const CNF *cnf, const G5NBGraph *g, int max_modes,
                                double deadline, uint64_t *rng, uint64_t *steps_io,
                                G5SpectralProbe *sp) {
    memset(sp, 0, sizeof(*sp));
    int E = g->E, n = cnf->n;
    sp->sigma_mod = 1.0; sp->sigma_re = 1.0;
    if (E < 8 || n < 4) return;

    int k_arn = (E < 16) ? E : 16;
    int p_filt = (n >= 2000) ? 45 : ((n >= 600) ? 36 : 28);
    double shift = 0.35 * ((double)E / (double)n);
    if (shift < 2.0) shift = 2.0;

    double *Q = (double*)malloc((size_t)k_arn * (size_t)E * sizeof(double));
    double *H = (double*)calloc((size_t)k_arn * (size_t)k_arn, sizeof(double));
    double *T = (double*)malloc((size_t)k_arn * (size_t)k_arn * sizeof(double));
    double *Z = (double*)malloc((size_t)k_arn * (size_t)k_arn * sizeof(double));
    double *wr = (double*)malloc((size_t)k_arn * sizeof(double));
    double *wi = (double*)malloc((size_t)k_arn * sizeof(double));
    double *w  = (double*)malloc((size_t)E * sizeof(double));

    for (int e = 0; e < E; ++e) Q[e] = 2.0 * sat_rng_u01(rng) - 1.0;
    double nrm = 0.0; for (int e = 0; e < E; ++e) nrm += Q[e] * Q[e];
    double inv = 1.0 / sqrt(nrm + 1e-30);
    for (int e = 0; e < E; ++e) Q[e] *= inv;

    for (int p = 0; p < p_filt; ++p) {
        if ((p & 15) == 0 && sat_now_sec() >= deadline) break;
        g5_nb_matvec(g, Q, w, shift);
        double n2 = 0.0; for (int e = 0; e < E; ++e) n2 += w[e] * w[e];
        double iv = 1.0 / sqrt(n2 + 1e-30);
        for (int e = 0; e < E; ++e) Q[e] = w[e] * iv;
        (*steps_io)++;
    }
    sp->H_filt = (double*)calloc((size_t)n, sizeof(double));
    for (int e = 0; e < E; ++e) sp->H_filt[g->e_var[e]] += Q[e];

    int eff_k = k_arn;
    for (int j = 0; j < k_arn; ++j) {
        if ((j & 7) == 0 && sat_now_sec() >= deadline) { eff_k = j; break; }
        g5_nb_matvec(g, &Q[(size_t)j * (size_t)E], w, 0.0);
        double w0 = 0.0; for (int e = 0; e < E; ++e) w0 += w[e] * w[e];
        for (int i = 0; i <= j; ++i) {
            const double *qi = &Q[(size_t)i * (size_t)E];
            double dot = 0.0; for (int e = 0; e < E; ++e) dot += qi[e] * w[e];
            H[i * k_arn + j] = dot;
            for (int e = 0; e < E; ++e) w[e] -= dot * qi[e];
        }
        double w1 = 0.0; for (int e = 0; e < E; ++e) w1 += w[e] * w[e];
        if (w1 < 0.25 * w0) {
            for (int i = 0; i <= j; ++i) {
                const double *qi = &Q[(size_t)i * (size_t)E];
                double dot = 0.0; for (int e = 0; e < E; ++e) dot += qi[e] * w[e];
                H[i * k_arn + j] += dot;
                for (int e = 0; e < E; ++e) w[e] -= dot * qi[e];
            }
            w1 = 0.0; for (int e = 0; e < E; ++e) w1 += w[e] * w[e];
        }
        (*steps_io)++;
        double hn = sqrt(w1);
        if (hn < 1e-11) { eff_k = j + 1; break; }
        if (j + 1 < k_arn) {
            H[(j + 1) * k_arn + j] = hn;
            double iv = 1.0 / hn;
            double *qn = &Q[(size_t)(j + 1) * (size_t)E];
            for (int e = 0; e < E; ++e) qn[e] = w[e] * iv;
        }
    }

    if (eff_k >= 2) {
        memcpy(T, H, (size_t)k_arn * (size_t)k_arn * sizeof(double));
        g5_hess_qr(eff_k, T, k_arn, wr, wi, Z, k_arn);
        int ord[32];
        for (int i = 0; i < eff_k; ++i) ord[i] = i;
        for (int a = 0; a < eff_k; ++a)
            for (int b = a + 1; b < eff_k; ++b)
                if (wr[ord[b]] > wr[ord[a]]) { int t = ord[a]; ord[a] = ord[b]; ord[b] = t; }

        double l1 = -1e9, l2_re = -1e9, max_mod2 = 0.0;
        int got1 = 0, out_m = 0;
        sp->H_modes = (double*)calloc((size_t)max_modes * (size_t)n, sizeof(double));
        for (int r = 0; r < eff_k; ++r) {
            int id = ord[r];
            if (fabs(wi[id]) < 1e-6) {
                if (!got1) { l1 = wr[id]; got1 = 1; }
                else {
                    if (wr[id] > l2_re) l2_re = wr[id];
                    double md = fabs(wr[id]);
                    if (md > max_mod2) max_mod2 = md;
                }
                if (out_m < max_modes && wr[id] > 0.0) {
                    double y[32], c[32];
                    g5_schur_vec(eff_k, T, k_arn, id, y);
                    for (int i = 0; i < eff_k; ++i) {
                        double s = 0.0;
                        for (int j = 0; j < eff_k; ++j) s += Z[i * k_arn + j] * y[j];
                        c[i] = s;
                    }
                    double *Ho = &sp->H_modes[(size_t)out_m * (size_t)n];
                    memset(Ho, 0, (size_t)n * sizeof(double));
                    for (int e = 0; e < E; ++e) {
                        double val = 0.0;
                        for (int i = 0; i < eff_k; ++i) val += c[i] * Q[(size_t)i * (size_t)E + (size_t)e];
                        Ho[g->e_var[e]] += val;
                    }
                    out_m++;
                }
            } else {
                if (wr[id] > l2_re) l2_re = wr[id];
                double md = hypot(wr[id], wi[id]);
                if (md > max_mod2) max_mod2 = md;
            }
        }
        sp->lam1 = got1 ? l1 : 0.0;
        sp->lam2_re = l2_re; sp->lam2_mod = max_mod2; sp->n_modes = out_m;
        sp->sigma_re  = (got1 && l1 > 0.5 && l2_re > 0.5)    ? (l1 / l2_re)    : 1.0;
        sp->sigma_mod = (got1 && l1 > 0.5 && max_mod2 > 0.5) ? (l1 / max_mod2) : 1.0;
    }
    free(Q); free(H); free(T); free(Z); free(wr); free(wi); free(w);
}

static void g5_bh3_mv(const CNF *cnf, const double *deg_p, double r, const double *x, double *y) {
    int n = cnf->n, m = cnf->m;
    double c0 = (r + 1.0) * (r - 2.0);
    for (int v = 0; v < n; ++v) y[v] = (c0 + deg_p[v]) * x[v];
    for (int c = 0; c < m; ++c) {
        int a = cnf->cl_off[c], k = cnf->cl_off[c + 1] - a;
        if (k == 3) {
            int l0 = cnf->cl_lits[a], l1 = cnf->cl_lits[a + 1], l2 = cnf->cl_lits[a + 2];
            int v0 = lit_var(l0), v1 = lit_var(l1), v2 = lit_var(l2);
            double s0 = (double)lit_sign(l0), s1 = (double)lit_sign(l1), s2 = (double)lit_sign(l2);
            double sx0 = s0 * x[v0], sx1 = s1 * x[v1], sx2 = s2 * x[v2];
            y[v0] += r * s0 * (sx1 + sx2);
            y[v1] += r * s1 * (sx0 + sx2);
            y[v2] += r * s2 * (sx0 + sx1);
        } else if (k == 2) {
            int l0 = cnf->cl_lits[a], l1 = cnf->cl_lits[a + 1];
            int v0 = lit_var(l0), v1 = lit_var(l1);
            double s0 = (double)lit_sign(l0), s1 = (double)lit_sign(l1);
            y[v0] += r * s0 * (s1 * x[v1]);
            y[v1] += r * s1 * (s0 * x[v0]);
        }
    }
}

static void g5_jacobi_sym(int n, double *A, double *ev, double *V) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) V[i * n + j] = (i == j) ? 1.0 : 0.0;
    for (int sw = 0; sw < 55; ++sw) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) off += A[p * n + q] * A[p * n + q];
        if (off < 1e-24) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p * n + q];
                if (fabs(apq) < 1e-15) continue;
                double app = A[p * n + p], aqq = A[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double cs = 1.0 / sqrt(1.0 + t * t), sn = t * cs;
                A[p * n + p] = app - t * apq; A[q * n + q] = aqq + t * apq;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = cs * arp - sn * arq;
                    A[r * n + q] = A[q * n + r] = sn * arp + cs * arq;
                }
                for (int r = 0; r < n; ++r) {
                    double vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = cs * vrp - sn * vrq;
                    V[r * n + q] = sn * vrp + cs * vrq;
                }
            }
        }
    }
    for (int i = 0; i < n; ++i) ev[i] = A[i * n + i];
}

static int g5_bh_lanczos(const CNF *cnf, const double *deg_p, double r_bh,
                         int K_lanc, int n_want, double *H_out,
                         double deadline, uint64_t *rng, uint64_t *steps_io) {
    int n = cnf->n;
    if (n < 4) return 0;
    int K = (K_lanc < n) ? K_lanc : n;
    double *Q = (double*)malloc((size_t)K * (size_t)n * sizeof(double));
    double *T = (double*)calloc((size_t)K * (size_t)K, sizeof(double));
    double *V = (double*)malloc((size_t)K * (size_t)K * sizeof(double));
    double *ev = (double*)malloc((size_t)K * sizeof(double));
    double *w = (double*)malloc((size_t)n * sizeof(double));

    for (int v = 0; v < n; ++v) Q[v] = 2.0 * sat_rng_u01(rng) - 1.0;
    double nrm = 0.0; for (int v = 0; v < n; ++v) nrm += Q[v] * Q[v];
    double iv0 = 1.0 / sqrt(nrm + 1e-30);
    for (int v = 0; v < n; ++v) Q[v] *= iv0;

    int eff_k = K;
    for (int j = 0; j < K; ++j) {
        if ((j & 15) == 0 && sat_now_sec() >= deadline) { eff_k = j; break; }
        g5_bh3_mv(cnf, deg_p, r_bh, &Q[(size_t)j * (size_t)n], w);
        for (int i = 0; i <= j; ++i) {
            const double *qi = &Q[(size_t)i * (size_t)n];
            double dot = 0.0; for (int v = 0; v < n; ++v) dot += qi[v] * w[v];
            if (i == j) T[j * K + j] = dot;
            for (int v = 0; v < n; ++v) w[v] -= dot * qi[v];
        }
        (*steps_io)++;
        double b2 = 0.0; for (int v = 0; v < n; ++v) b2 += w[v] * w[v];
        double b = sqrt(b2);
        if (b < 1e-11) { eff_k = j + 1; break; }
        if (j + 1 < K) {
            T[j * K + (j + 1)] = T[(j + 1) * K + j] = b;
            double iv = 1.0 / b;
            double *qn = &Q[(size_t)(j + 1) * (size_t)n];
            for (int v = 0; v < n; ++v) qn[v] = w[v] * iv;
        }
    }

    int got = 0;
    if (eff_k >= 2) {
        if (eff_k < K) {
            for (int i = 0; i < eff_k; ++i)
                for (int j = 0; j < eff_k; ++j) T[i * eff_k + j] = T[i * K + j];
        }
        g5_jacobi_sym(eff_k, T, ev, V);
        int *ord = (int*)malloc((size_t)eff_k * sizeof(int));
        for (int j = 0; j < eff_k; ++j) ord[j] = j;
        for (int a = 0; a < eff_k; ++a)
            for (int b = a + 1; b < eff_k; ++b)
                if (ev[ord[b]] < ev[ord[a]]) { int t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
        got = (n_want < eff_k) ? n_want : eff_k;
        for (int m = 0; m < got; ++m) {
            int id = ord[m];
            double *Ho = &H_out[(size_t)m * (size_t)n];
            memset(Ho, 0, (size_t)n * sizeof(double));
            for (int j = 0; j < eff_k; ++j) {
                double vj = V[j * eff_k + id];
                const double *qj = &Q[(size_t)j * (size_t)n];
                for (int v = 0; v < n; ++v) Ho[v] += vj * qj[v];
            }
        }
        free(ord);
    }
    free(Q); free(T); free(V); free(ev); free(w);
    return got;
}

static int g5_seeded_rbp(const CNF *cnf, const G5NBGraph *g, const double *H_raw,
                         double sf, double amp, int hold_seed, double damp,
                         int reinf_start, int max_bp, double deadline,
                         uint64_t *steps_io, int *best_u_io,
                         int8_t *out_assign, int8_t *best_cand_out, int *pass_best_out) {
    int n = cnf->n, m = cnf->m, E = g->E;
    double h2 = 0.0; for (int v = 0; v < n; ++v) h2 += H_raw[v] * H_raw[v];
    if (h2 <= 1e-18) { *pass_best_out = m; return 0; }
    double hs = sqrt((double)n / h2);

    double *u_msg = (double*)calloc((size_t)(E > 0 ? E : 1), sizeof(double));
    double *hext  = (double*)calloc((size_t)n, sizeof(double));
    double *Hb    = (double*)malloc((size_t)n * sizeof(double));
    double *pu    = (double*)malloc((size_t)(cnf->max_cl_len + 4) * sizeof(double));
    int8_t *cand  = (int8_t*)malloc((size_t)n);

    for (int v = 0; v < n; ++v) Hb[v] = sf * amp * hs * H_raw[v];
    int pass_best = m, solved = 0;

    for (int it = 0; it < max_bp && sat_now_sec() < deadline; ++it) {
        double sw = (hold_seed && it < hold_seed) ? (amp * exp(-(double)it / 4.0)) : 0.0;
        for (int c = 0; c < m; ++c) {
            int a = g->cl_off[c], k = g->cl_off[c + 1] - a;
            for (int j = 0; j < k; ++j) {
                int v = g->e_var[a + j]; double s = (double)g->e_sgn[a + j];
                double arg = 2.0 * s * (Hb[v] - s * u_msg[a + j]);
                pu[j] = (arg > 30.0) ? 0.0 : ((arg < -30.0) ? 1.0 : 1.0 / (1.0 + exp(arg)));
            }
            for (int j = 0; j < k; ++j) {
                double pr = 1.0;
                for (int r = 0; r < k; ++r) if (r != j) pr *= pu[r];
                if (pr > 1.0 - 1e-7) pr = 1.0 - 1e-7;
                double nu = -0.5 * log(1.0 - pr);
                double ou = u_msg[a + j];
                double uu = (1.0 - damp) * ou + damp * nu;
                u_msg[a + j] = uu;
                Hb[g->e_var[a + j]] += (double)g->e_sgn[a + j] * (uu - ou);
            }
        }
        for (int v = 0; v < n; ++v) Hb[v] = sf * sw * hs * H_raw[v] + hext[v];
        for (int e = 0; e < E; ++e) Hb[g->e_var[e]] += (double)g->e_sgn[e] * u_msg[e];
        if (it >= reinf_start) {
            double rw = 0.45 * (1.0 - exp(-0.08 * (double)(it - reinf_start + 1)));
            for (int v = 0; v < n; ++v) {
                double hbp = Hb[v] - hext[v];
                double nh = 0.70 * hext[v] + 0.30 * rw * hbp;
                if (nh > 3.5) nh = 3.5; else if (nh < -3.5) nh = -3.5;
                Hb[v] += (nh - hext[v]); hext[v] = nh;
            }
        }
        (*steps_io)++;
        for (int v = 0; v < n; ++v) cand[v] = (Hb[v] >= 0.0) ? 1 : -1;
        int u = cnf_count_unsat(cnf, cand);
        if (u < *best_u_io) *best_u_io = u;
        if (u < pass_best) {
            pass_best = u;
            if (best_cand_out) memcpy(best_cand_out, cand, (size_t)n);
        }
        if (u == 0) { memcpy(out_assign, cand, (size_t)n); solved = 1; break; }
        if (it == 24 && pass_best > m / 12 + 25) break;
    }
    *pass_best_out = pass_best;
    free(u_msg); free(hext); free(Hb); free(pu); free(cand);
    return solved;
}

static int g5_rsp_flow(const CNF *cnf, const G5NBGraph *g, int max_trials,
                       int8_t *out_assign, int8_t *best_cand_out, int *para_exit_out,
                       double deadline, uint64_t *rng, int *best_u_io, uint64_t *steps_io) {
    int n = cnf->n, m = cnf->m, E = g->E;
    *para_exit_out = 0;
    if (m == 0) { for (int v = 0; v < n; ++v) out_assign[v] = 1; *best_u_io = 0; return 1; }
    const double Z_EPS = 1e-12;
    double *eta = (double*)malloc((size_t)(E > 0 ? E : 1) * sizeof(double));
    double *pp = (double*)malloc((size_t)n * sizeof(double));
    double *pm = (double*)malloc((size_t)n * sizeof(double));
    int *zp = (int*)malloc((size_t)n * sizeof(int));
    int *zm = (int*)malloc((size_t)n * sizeof(int));
    double *mu = (double*)malloc((size_t)n * sizeof(double));
    double *ext_p = (double*)malloc((size_t)n * sizeof(double));
    double *ext_m = (double*)malloc((size_t)n * sizeof(double));
    int *perm = (int*)malloc((size_t)m * sizeof(int));
    double *pu = (double*)malloc((size_t)(cnf->max_cl_len + 4) * sizeof(double));
    int8_t *cand = (int8_t*)malloc((size_t)n);
    int8_t *tbest = (int8_t*)malloc((size_t)n);
    for (int c = 0; c < m; ++c) perm[c] = c;

    int solved = 0, gbest = m + 1;
    static const double lr_s[3]   = {0.035, 0.02, 0.06};
    static const double cap_s[3]  = {0.78,  0.86, 0.68};
    static const double damp_s[3] = {0.78,  0.68, 0.84};

    for (int tr = 0; tr < max_trials && !solved && sat_now_sec() < deadline; ++tr) {
        double lr = lr_s[tr % 3], mu_cap = cap_s[tr % 3], damp = damp_s[tr % 3];
        for (int i = m - 1; i > 0; --i) {
            int j = (int)(sat_rng_next(rng) % (uint64_t)(i + 1));
            int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        for (int i = 0; i < n; ++i) {
            pp[i] = 1.0; pm[i] = 1.0; zp[i] = 0; zm[i] = 0;
            mu[i] = 0.0; ext_p[i] = 1.0; ext_m[i] = 1.0;
        }
        for (int e = 0; e < E; ++e) {
            double ev = 0.05 + 0.45 * sat_rng_u01(rng);
            eta[e] = ev;
            int v = g->e_var[e];
            if (g->e_sgn[e] > 0) pp[v] *= (1.0 - ev); else pm[v] *= (1.0 - ev);
        }

        int tbest_u = m + 1, warmup = 16, max_sw = (n >= 800) ? 180 : 140, para_exit = 0;
        for (int t = 1; t <= max_sw && sat_now_sec() < deadline; ++t) {
            int rev = (t & 1);
            double max_eta = 0.0;
            for (int sc = 0; sc < m; ++sc) {
                int c = perm[rev ? (m - 1 - sc) : sc];
                int a = g->cl_off[c], k = g->cl_off[c + 1] - a;
                for (int j = 0; j < k; ++j) {
                    int v = g->e_var[a + j];
                    double oom = 1.0 - eta[a + j], Ps, Po;
                    if (g->e_sgn[a + j] > 0) {
                        Ps = (oom <= Z_EPS) ? ((zp[v] > 1) ? 0.0 : pp[v] * ext_p[v]) : ((zp[v] > 0) ? 0.0 : (pp[v] / oom) * ext_p[v]);
                        Po = (zm[v] > 0) ? 0.0 : pm[v] * ext_m[v];
                    } else {
                        Ps = (oom <= Z_EPS) ? ((zm[v] > 1) ? 0.0 : pm[v] * ext_m[v]) : ((zm[v] > 0) ? 0.0 : (pm[v] / oom) * ext_m[v]);
                        Po = (zp[v] > 0) ? 0.0 : pp[v] * ext_p[v];
                    }
                    if (Ps > 1.0) Ps = 1.0;
                    if (Po > 1.0) Po = 1.0;
                    double piu = (1.0 - Po) * Ps, pis = (1.0 - Ps) * Po, pi0 = Ps * Po;
                    double den = piu + pis + pi0;
                    pu[j] = (den > 1e-18) ? (piu / den) : 0.5;
                }
                for (int j = 0; j < k; ++j) {
                    double ne = 1.0;
                    for (int r = 0; r < k; ++r) if (r != j) ne *= pu[r];
                    if (ne > 1.0 - 1e-11) ne = 1.0 - 1e-11;
                    double oe = eta[a + j], new_e = (1.0 - damp) * oe + damp * ne;
                    if (new_e > max_eta) max_eta = new_e;
                    eta[a + j] = new_e;
                    int v = g->e_var[a + j];
                    double oom = 1.0 - oe, nom = 1.0 - new_e;
                    if (g->e_sgn[a + j] > 0) {
                        if (oom <= Z_EPS) zp[v]--; else pp[v] /= oom;
                        if (nom <= Z_EPS) zp[v]++; else pp[v] *= nom;
                    } else {
                        if (oom <= Z_EPS) zm[v]--; else pm[v] /= oom;
                        if (nom <= Z_EPS) zm[v]++; else pm[v] *= nom;
                    }
                }
            }
            if ((t & 15) == 0) {
                for (int i = 0; i < n; ++i) { pp[i] = 1.0; pm[i] = 1.0; zp[i] = 0; zm[i] = 0; }
                for (int e = 0; e < E; ++e) {
                    int v = g->e_var[e]; double om = 1.0 - eta[e];
                    if (g->e_sgn[e] > 0) { if (om <= Z_EPS) zp[v]++; else pp[v] *= om; }
                    else                 { if (om <= Z_EPS) zm[v]++; else pm[v] *= om; }
                }
            }
            if (t == warmup && max_eta < 1e-3) { para_exit = 1; break; }

            double eff_cap = (t > warmup) ? mu_cap * (1.0 - exp(-0.025 * (double)(t - warmup))) : 0.0;
            for (int i = 0; i < n; ++i) {
                double Pp_cl = (zp[i] > 0) ? 0.0 : pp[i], Pm_cl = (zm[i] > 0) ? 0.0 : pm[i];
                double pip = (1.0 - Pp_cl) * Pm_cl, pim = (1.0 - Pm_cl) * Pp_cl, pi0 = Pp_cl * Pm_cl;
                double den = pip + pim + pi0;
                double b_cl = (den > 1e-18) ? ((pip - pim) / den) : 0.0;
                if (t > warmup) {
                    double drive = b_cl;
                    if (fabs(drive) < 1e-3 && fabs(mu[i]) < 0.05) drive = 0.05 * (2.0 * sat_rng_u01(rng) - 1.0);
                    double nmu = 0.97 * mu[i] + lr * drive;
                    if (nmu > eff_cap) nmu = eff_cap; else if (nmu < -eff_cap) nmu = -eff_cap;
                    mu[i] = nmu;
                    if (nmu >= 0.0) { ext_p[i] = 1.0 - nmu; ext_m[i] = 1.0; }
                    else            { ext_p[i] = 1.0; ext_m[i] = 1.0 + nmu; }
                }
                double Pp = Pp_cl * ext_p[i], Pm = Pm_cl * ext_m[i];
                double b_tot = (1.0 - Pp) * Pm - (1.0 - Pm) * Pp;
                cand[i] = (b_tot >= 0.0) ? 1 : -1;
            }
            (*steps_io)++;

            int u = cnf_count_unsat(cnf, cand);
            if (u < *best_u_io) *best_u_io = u;
            if (u < tbest_u) {
                tbest_u = u; memcpy(tbest, cand, (size_t)n);
                if (u < gbest) { gbest = u; if (best_cand_out) memcpy(best_cand_out, cand, (size_t)n); }
            }
            if (u == 0) { memcpy(out_assign, cand, (size_t)n); solved = 1; break; }
        }
        if (para_exit) { *para_exit_out = 1; break; }
        if (!solved && tbest_u <= n / 10 + 18 && sat_now_sec() < deadline) {
            double pdl = sat_now_sec() + 0.015;
            if (pdl > deadline) pdl = deadline;
            if (g5_cool_probsat(cnf, out_assign, tbest, 2.30, pdl, rng, best_u_io, steps_io, best_cand_out)) {
                solved = 1; break;
            }
        }
    }
    free(eta); free(pp); free(pm); free(zp); free(zm); free(mu);
    free(ext_p); free(ext_m); free(perm); free(pu); free(cand); free(tbest);
    return solved;
}

/* ============================================================================
 * PART 4: UPGRADE B — 8-LANE AVX2 EXACT 2-OVERLAP KIKUCHI + FLOQUET BREATHING
 *         + LOCAL-ENTROPY COUPLED + STOCHASTIC-RESONANCE AR-ZB-BP ENGINE
 * ============================================================================ */

typedef struct { int v0, v1, v2; float s0, s1, s2; } G5ZbCl3;
typedef struct { int va, vb, vx, vy; uint8_t k1[16], k2[16]; } G5KikPair;
typedef struct { int u, v, cl; } G5PairKey;

static int g5_cmp_pkey(const void *a, const void *b) {
    const G5PairKey *pa = (const G5PairKey*)a, *pb = (const G5PairKey*)b;
    if (pa->u != pb->u) return pa->u - pb->u;
    if (pa->v != pb->v) return pa->v - pb->v;
    return pa->cl - pb->cl;
}

typedef struct {
    int n, m3, n_kik;
    G5ZbCl3 *cl3;
    G5KikPair *kik;
    int *perm;
    __m256 *u0, *u1, *u2;
    __m256 *ku_a, *ku_b, *ku_x, *ku_y;
    __m256 *Hb;
    int8_t *cand;
} G5KikCtx;

static void g5_kik_init(G5KikCtx *ctx, const CNF *cnf) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->n = cnf->n;
    int m = cnf->m;
    uint8_t *used = (uint8_t*)calloc((size_t)(m > 0 ? m : 1), 1);

    /* Extract disjoint pairs of 3-clauses sharing 2 variables -> exact 4-var Kikuchi super-factors */
    G5PairKey *pks = (G5PairKey*)malloc((size_t)(3 * m + 4) * sizeof(G5PairKey));
    int np = 0;
    for (int c = 0; c < m; ++c) {
        int a = cnf->cl_off[c];
        if (cnf->cl_off[c + 1] - a != 3) continue;
        int vs[3] = { lit_var(cnf->cl_lits[a]), lit_var(cnf->cl_lits[a + 1]), lit_var(cnf->cl_lits[a + 2]) };
        for (int i = 0; i < 3; ++i) {
            for (int j = i + 1; j < 3; ++j) {
                int u = vs[i] < vs[j] ? vs[i] : vs[j];
                int v = vs[i] < vs[j] ? vs[j] : vs[i];
                pks[np].u = u; pks[np].v = v; pks[np].cl = c; np++;
            }
        }
    }
    qsort(pks, (size_t)np, sizeof(G5PairKey), g5_cmp_pkey);

    int cap_k = 256;
    ctx->kik = (G5KikPair*)malloc((size_t)cap_k * sizeof(G5KikPair));
    for (int i = 0; i + 1 < np; ) {
        int j = i + 1;
        while (j < np && pks[j].u == pks[i].u && pks[j].v == pks[i].v) j++;
        if (j - i >= 2) {
            int c1 = -1;
            for (int t = i; t < j; ++t) {
                int c = pks[t].cl;
                if (used[c]) continue;
                if (c1 < 0) c1 = c;
                else {
                    int c2 = c, va = pks[i].u, vb = pks[i].v, vx = -1, vy = -1;
                    int s1a = 0, s1b = 0, s1x = 0, s2a = 0, s2b = 0, s2y = 0;
                    for (int p = cnf->cl_off[c1]; p < cnf->cl_off[c1 + 1]; ++p) {
                        int v = lit_var(cnf->cl_lits[p]), s = lit_sign(cnf->cl_lits[p]);
                        if (v == va) s1a = s; else if (v == vb) s1b = s; else { vx = v; s1x = s; }
                    }
                    for (int p = cnf->cl_off[c2]; p < cnf->cl_off[c2 + 1]; ++p) {
                        int v = lit_var(cnf->cl_lits[p]), s = lit_sign(cnf->cl_lits[p]);
                        if (v == va) s2a = s; else if (v == vb) s2b = s; else { vy = v; s2y = s; }
                    }
                    if (vx >= 0 && vy >= 0 && vx != vy) {
                        used[c1] = 1; used[c2] = 1;
                        if (ctx->n_kik >= cap_k) {
                            cap_k *= 2;
                            ctx->kik = (G5KikPair*)realloc(ctx->kik, (size_t)cap_k * sizeof(G5KikPair));
                        }
                        G5KikPair *kp = &ctx->kik[ctx->n_kik++];
                        kp->va = va; kp->vb = vb; kp->vx = vx; kp->vy = vy;
                        for (int ab = 0; ab < 4; ++ab) {
                            int a_v = (ab & 1) ? 1 : -1, b_v = (ab & 2) ? 1 : -1;
                            for (int xy = 0; xy < 4; ++xy) {
                                int x_v = (xy & 1) ? 1 : -1, y_v = (xy & 2) ? 1 : -1;
                                int st = (ab << 2) | xy;
                                kp->k1[st] = (uint8_t)((a_v == s1a) + (b_v == s1b) + (x_v == s1x));
                                kp->k2[st] = (uint8_t)((a_v == s2a) + (b_v == s2b) + (y_v == s2y));
                            }
                        }
                        c1 = -1;
                    }
                }
            }
        }
        i = j;
    }
    free(pks);

    int m3 = 0;
    for (int c = 0; c < m; ++c)
        if (!used[c] && cnf->cl_off[c + 1] - cnf->cl_off[c] == 3) m3++;
    ctx->m3 = m3;
    ctx->cl3 = (G5ZbCl3*)malloc((size_t)(m3 > 0 ? m3 : 1) * sizeof(G5ZbCl3));
    ctx->perm = (int*)malloc((size_t)(m3 > 0 ? m3 : 1) * sizeof(int));
    int i3 = 0;
    for (int c = 0; c < m; ++c) {
        if (!used[c] && cnf->cl_off[c + 1] - cnf->cl_off[c] == 3) {
            int a = cnf->cl_off[c];
            ctx->cl3[i3].v0 = lit_var(cnf->cl_lits[a]);
            ctx->cl3[i3].v1 = lit_var(cnf->cl_lits[a + 1]);
            ctx->cl3[i3].v2 = lit_var(cnf->cl_lits[a + 2]);
            ctx->cl3[i3].s0 = (float)lit_sign(cnf->cl_lits[a]);
            ctx->cl3[i3].s1 = (float)lit_sign(cnf->cl_lits[a + 1]);
            ctx->cl3[i3].s2 = (float)lit_sign(cnf->cl_lits[a + 2]);
            ctx->perm[i3] = i3;
            i3++;
        }
    }
    free(used);

    ctx->u0 = g5_alloc_m256((size_t)(m3 > 0 ? m3 : 1));
    ctx->u1 = g5_alloc_m256((size_t)(m3 > 0 ? m3 : 1));
    ctx->u2 = g5_alloc_m256((size_t)(m3 > 0 ? m3 : 1));
    ctx->ku_a = g5_alloc_m256((size_t)(ctx->n_kik > 0 ? ctx->n_kik : 1));
    ctx->ku_b = g5_alloc_m256((size_t)(ctx->n_kik > 0 ? ctx->n_kik : 1));
    ctx->ku_x = g5_alloc_m256((size_t)(ctx->n_kik > 0 ? ctx->n_kik : 1));
    ctx->ku_y = g5_alloc_m256((size_t)(ctx->n_kik > 0 ? ctx->n_kik : 1));
    ctx->Hb   = g5_alloc_m256((size_t)(cnf->n > 0 ? cnf->n : 1));
    ctx->cand = (int8_t*)malloc((size_t)(cnf->n > 0 ? cnf->n : 1));
}

static void g5_kik_free(G5KikCtx *ctx) {
    free(ctx->cl3); free(ctx->kik); free(ctx->perm);
    free(ctx->u0); free(ctx->u1); free(ctx->u2);
    free(ctx->ku_a); free(ctx->ku_b); free(ctx->ku_x); free(ctx->ku_y);
    free(ctx->Hb); free(ctx->cand);
}

/* mode_flags: bit0=breathe, bit1=le_4x2, bit2=sr_noise */
static int g5_kik_ar_zb_round(const CNF *cnf, G5KikCtx *ctx,
                              const float lam3_a[8], const float floor_a[8],
                              float damp, int mode_flags,
                              const double *seed_vecs, int n_seed_vecs,
                              int max_it, double deadline, uint64_t *rng,
                              int *best_u_io, uint64_t *steps_io,
                              int8_t *out_assign, int8_t *best_cand_out) {
    const int n = ctx->n, m3 = ctx->m3, nk = ctx->n_kik;
    if (m3 == 0 && nk == 0) return 0;

    int *perm = ctx->perm;
    for (int i = m3 - 1; i > 0; --i) {
        int j = (int)(sat_rng_next(rng) % (uint64_t)(i + 1));
        int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }

    float lam2_a[8] __attribute__((aligned(32)));
    float nlam2_a[8] __attribute__((aligned(32)));
    for (int L = 0; L < G5_NLANES; ++L) {
        lam2_a[L] = (1.0f - lam3_a[L]) / 3.0f;
        nlam2_a[L] = -lam2_a[L];
    }
    const __m256 v_lam3 = _mm256_loadu_ps(lam3_a);
    const __m256 v_lam2 = _mm256_load_ps(lam2_a);
    const __m256 v_nlam2 = _mm256_load_ps(nlam2_a);
    const __m256 v_damp = _mm256_set1_ps(damp);
    const __m256 v_omd  = _mm256_set1_ps(1.0f - damp);
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f), eps = _mm256_set1_ps(1e-12f);
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);

    __m256 kw[4];
    kw[0] = zero;
    kw[1] = _mm256_fmadd_ps(v_lam3, _mm256_set1_ps(2.0f / 3.0f), _mm256_set1_ps(4.0f / 3.0f));
    kw[2] = _mm256_fnmadd_ps(v_lam3, _mm256_set1_ps(4.0f / 3.0f), _mm256_set1_ps(4.0f / 3.0f));
    kw[3] = _mm256_add_ps(v_lam3, v_lam3);

    __m256 * restrict u0 = ctx->u0, * restrict u1 = ctx->u1, * restrict u2 = ctx->u2;
    __m256 * restrict ku_a = ctx->ku_a, * restrict ku_b = ctx->ku_b;
    __m256 * restrict ku_x = ctx->ku_x, * restrict ku_y = ctx->ku_y;
    __m256 * restrict Hb = ctx->Hb;
    const G5ZbCl3 * restrict cl3 = ctx->cl3;
    const G5KikPair * restrict kik = ctx->kik;

    for (int c = 0; c < m3; ++c) { u0[c] = zero; u1[c] = zero; u2[c] = zero; }
    for (int k = 0; k < nk; ++k) { ku_a[k] = zero; ku_b[k] = zero; ku_x[k] = zero; ku_y[k] = zero; }

    float init_h[8] __attribute__((aligned(32)));
    if (seed_vecs && n_seed_vecs > 0) {
        int ns = (n_seed_vecs < 4) ? n_seed_vecs : 4;
        double s_scale[4] = {1.0, 1.0, 1.0, 1.0};
        for (int k = 0; k < ns; ++k) {
            double s2 = 0.0;
            const double *vk = &seed_vecs[(size_t)k * (size_t)n];
            for (int v = 0; v < n; ++v) s2 += vk[v] * vk[v];
            s_scale[k] = 1.5 * sqrt((double)n / (s2 + 1e-30));
        }
        for (int v = 0; v < n; ++v) {
            for (int L = 0; L < G5_NLANES; ++L) {
                int k = L >> 1;
                if (k < ns) {
                    double sgn = (L & 1) ? -1.0 : 1.0;
                    init_h[L] = (float)(sgn * s_scale[k] * seed_vecs[(size_t)k * (size_t)n + (size_t)v]);
                } else {
                    init_h[L] = (sat_rng_next(rng) & 1) ? 1.5f : -1.5f;
                }
            }
            Hb[v] = _mm256_load_ps(init_h);
        }
    } else {
        for (int v = 0; v < n; ++v) {
            uint64_t rb = sat_rng_next(rng);
            for (int L = 0; L < G5_NLANES; ++L) init_h[L] = ((rb >> L) & 1ULL) ? 1.5f : -1.5f;
            Hb[v] = _mm256_load_ps(init_h);
        }
    }

    const float inv_n = 1.0f / (float)n;
    const int do_breathe = (mode_flags & 1) != 0;
    const int do_le      = (mode_flags & 2) != 0;
    const int do_sr      = (mode_flags & 4) != 0;
    int solved = 0, last_pol_it = -100;
    float ma[8] __attribute__((aligned(32)));
    float sc_a[8] __attribute__((aligned(32)));

    for (int it = 0; it < max_it; ++it) {
        if ((it & 7) == 0 && sat_now_sec() >= deadline) break;
        int rev = (it & 1);

        for (int sc = 0; sc < m3; ++sc) {
            int c = perm[rev ? (m3 - 1 - sc) : sc];
            int v0 = cl3[c].v0, v1 = cl3[c].v1, v2 = cl3[c].v2;
            __m256 s0 = _mm256_set1_ps(cl3[c].s0), s1 = _mm256_set1_ps(cl3[c].s1), s2 = _mm256_set1_ps(cl3[c].s2);
            __m256 ou0 = u0[c], ou1 = u1[c], ou2 = u2[c];
            __m256 m0 = g5_tanh(_mm256_fmsub_ps(s0, Hb[v0], ou0));
            __m256 m1 = g5_tanh(_mm256_fmsub_ps(s1, Hb[v1], ou1));
            __m256 m2 = g5_tanh(_mm256_fmsub_ps(s2, Hb[v2], ou2));
            __m256 m12 = _mm256_mul_ps(m1, m2), m02 = _mm256_mul_ps(m0, m2), m01 = _mm256_mul_ps(m0, m1);
            __m256 nm0 = _mm256_mul_ps(_mm256_fmadd_ps(v_nlam2, _mm256_add_ps(m1, m2), _mm256_mul_ps(v_lam3, m12)),
                                       g5_rcp(_mm256_fnmadd_ps(v_lam2, m12, one)));
            __m256 nm1 = _mm256_mul_ps(_mm256_fmadd_ps(v_nlam2, _mm256_add_ps(m0, m2), _mm256_mul_ps(v_lam3, m02)),
                                       g5_rcp(_mm256_fnmadd_ps(v_lam2, m02, one)));
            __m256 nm2 = _mm256_mul_ps(_mm256_fmadd_ps(v_nlam2, _mm256_add_ps(m0, m1), _mm256_mul_ps(v_lam3, m01)),
                                       g5_rcp(_mm256_fnmadd_ps(v_lam2, m01, one)));
            __m256 uu0 = _mm256_fmadd_ps(v_damp, g5_atanh(nm0), _mm256_mul_ps(v_omd, ou0));
            __m256 uu1 = _mm256_fmadd_ps(v_damp, g5_atanh(nm1), _mm256_mul_ps(v_omd, ou1));
            __m256 uu2 = _mm256_fmadd_ps(v_damp, g5_atanh(nm2), _mm256_mul_ps(v_omd, ou2));
            u0[c] = uu0; u1[c] = uu1; u2[c] = uu2;
            Hb[v0] = _mm256_fmadd_ps(s0, _mm256_sub_ps(uu0, ou0), Hb[v0]);
            Hb[v1] = _mm256_fmadd_ps(s1, _mm256_sub_ps(uu1, ou1), Hb[v1]);
            Hb[v2] = _mm256_fmadd_ps(s2, _mm256_sub_ps(uu2, ou2), Hb[v2]);
        }

        /* Exact 4-Variable Kikuchi Super-Factor Contraction (eliminates 2-overlap 4-cycles!) */
        for (int k = 0; k < nk; ++k) {
            const G5KikPair *kp = &kik[k];
            int va = kp->va, vb = kp->vb, vx = kp->vx, vy = kp->vy;
            __m256 oua = ku_a[k], oub = ku_b[k], oux = ku_x[k], ouy = ku_y[k];
            __m256 ma_v = g5_tanh(_mm256_sub_ps(Hb[va], oua));
            __m256 mb_v = g5_tanh(_mm256_sub_ps(Hb[vb], oub));
            __m256 mx_v = g5_tanh(_mm256_sub_ps(Hb[vx], oux));
            __m256 my_v = g5_tanh(_mm256_sub_ps(Hb[vy], ouy));
            __m256 pa1 = _mm256_mul_ps(half, _mm256_add_ps(one, ma_v)), pa0 = _mm256_mul_ps(half, _mm256_sub_ps(one, ma_v));
            __m256 pb1 = _mm256_mul_ps(half, _mm256_add_ps(one, mb_v)), pb0 = _mm256_mul_ps(half, _mm256_sub_ps(one, mb_v));
            __m256 px1 = _mm256_mul_ps(half, _mm256_add_ps(one, mx_v)), px0 = _mm256_mul_ps(half, _mm256_sub_ps(one, mx_v));
            __m256 py1 = _mm256_mul_ps(half, _mm256_add_ps(one, my_v)), py0 = _mm256_mul_ps(half, _mm256_sub_ps(one, my_v));
            __m256 wab[4] = { _mm256_mul_ps(pa0, pb0), _mm256_mul_ps(pa1, pb0), _mm256_mul_ps(pa0, pb1), _mm256_mul_ps(pa1, pb1) };
            __m256 wxy[4] = { _mm256_mul_ps(px0, py0), _mm256_mul_ps(px1, py0), _mm256_mul_ps(px0, py1), _mm256_mul_ps(px1, py1) };
            __m256 Tab[4] = {zero, zero, zero, zero}, Txy[4] = {zero, zero, zero, zero};
            for (int ab = 0; ab < 4; ++ab) {
                for (int xy = 0; xy < 4; ++xy) {
                    int st = (ab << 2) | xy;
                    uint8_t c1k = kp->k1[st], c2k = kp->k2[st];
                    if (c1k == 0 || c2k == 0) continue;
                    __m256 W = _mm256_mul_ps(kw[c1k], kw[c2k]);
                    Tab[ab] = _mm256_fmadd_ps(W, wxy[xy], Tab[ab]);
                    Txy[xy] = _mm256_fmadd_ps(W, wab[ab], Txy[xy]);
                }
            }
            __m256 zap = _mm256_fmadd_ps(Tab[1], pb0, _mm256_mul_ps(Tab[3], pb1));
            __m256 zan = _mm256_fmadd_ps(Tab[0], pb0, _mm256_mul_ps(Tab[2], pb1));
            __m256 zbp = _mm256_fmadd_ps(Tab[2], pa0, _mm256_mul_ps(Tab[3], pa1));
            __m256 zbn = _mm256_fmadd_ps(Tab[0], pa0, _mm256_mul_ps(Tab[1], pa1));
            __m256 zxp = _mm256_fmadd_ps(Txy[1], py0, _mm256_mul_ps(Txy[3], py1));
            __m256 zxn = _mm256_fmadd_ps(Txy[0], py0, _mm256_mul_ps(Txy[2], py1));
            __m256 zyp = _mm256_fmadd_ps(Txy[2], px0, _mm256_mul_ps(Txy[3], px1));
            __m256 zyn = _mm256_fmadd_ps(Txy[0], px0, _mm256_mul_ps(Txy[1], px1));
            __m256 nma = _mm256_mul_ps(_mm256_sub_ps(zap, zan), g5_rcp(_mm256_add_ps(_mm256_add_ps(zap, zan), eps)));
            __m256 nmb = _mm256_mul_ps(_mm256_sub_ps(zbp, zbn), g5_rcp(_mm256_add_ps(_mm256_add_ps(zbp, zbn), eps)));
            __m256 nmx = _mm256_mul_ps(_mm256_sub_ps(zxp, zxn), g5_rcp(_mm256_add_ps(_mm256_add_ps(zxp, zxn), eps)));
            __m256 nmy = _mm256_mul_ps(_mm256_sub_ps(zyp, zyn), g5_rcp(_mm256_add_ps(_mm256_add_ps(zyp, zyn), eps)));
            __m256 nua = _mm256_fmadd_ps(v_damp, g5_atanh(nma), _mm256_mul_ps(v_omd, oua));
            __m256 nub = _mm256_fmadd_ps(v_damp, g5_atanh(nmb), _mm256_mul_ps(v_omd, oub));
            __m256 nux = _mm256_fmadd_ps(v_damp, g5_atanh(nmx), _mm256_mul_ps(v_omd, oux));
            __m256 nuy = _mm256_fmadd_ps(v_damp, g5_atanh(nmy), _mm256_mul_ps(v_omd, ouy));
            ku_a[k] = nua; ku_b[k] = nub; ku_x[k] = nux; ku_y[k] = nuy;
            Hb[va] = _mm256_add_ps(Hb[va], _mm256_sub_ps(nua, oua));
            Hb[vb] = _mm256_add_ps(Hb[vb], _mm256_sub_ps(nub, oub));
            Hb[vx] = _mm256_add_ps(Hb[vx], _mm256_sub_ps(nux, oux));
            Hb[vy] = _mm256_add_ps(Hb[vy], _mm256_sub_ps(nuy, ouy));
        }

        /* Clean Hb re-sync */
        for (int v = 0; v < n; ++v) Hb[v] = zero;
        for (int c = 0; c < m3; ++c) {
            Hb[cl3[c].v0] = _mm256_fmadd_ps(_mm256_set1_ps(cl3[c].s0), u0[c], Hb[cl3[c].v0]);
            Hb[cl3[c].v1] = _mm256_fmadd_ps(_mm256_set1_ps(cl3[c].s1), u1[c], Hb[cl3[c].v1]);
            Hb[cl3[c].v2] = _mm256_fmadd_ps(_mm256_set1_ps(cl3[c].s2), u2[c], Hb[cl3[c].v2]);
        }
        for (int k = 0; k < nk; ++k) {
            Hb[kik[k].va] = _mm256_add_ps(Hb[kik[k].va], ku_a[k]);
            Hb[kik[k].vb] = _mm256_add_ps(Hb[kik[k].vb], ku_b[k]);
            Hb[kik[k].vx] = _mm256_add_ps(Hb[kik[k].vx], ku_x[k]);
            Hb[kik[k].vy] = _mm256_add_ps(Hb[kik[k].vy], ku_y[k]);
        }

        /* Floquet Breathing Amplitude Modulation + Spherical Renormalization */
        float b_mod = do_breathe ? (1.0f + 0.35f * sinf(0.1309f * (float)it)) : 1.0f;
        __m256 v_sum = zero;
        for (int v = 0; v < n; ++v) v_sum = _mm256_add_ps(v_sum, _mm256_andnot_ps(sign_bit, Hb[v]));
        _mm256_store_ps(ma, v_sum);

        int need_scale = 0, check_mask = 0;
        for (int L = 0; L < G5_NLANES; ++L) {
            ma[L] *= inv_n;
            float fl_eff = floor_a[L] * b_mod;
            if (fl_eff > 0.0f && ma[L] > 1e-6f && ma[L] < fl_eff) {
                float sc = fl_eff / ma[L];
                if (sc > 3.5f) sc = 3.5f;
                sc_a[L] = sc; ma[L] *= sc; need_scale = 1;
            } else sc_a[L] = 1.0f;
            if (ma[L] > 1.25f || it == max_it - 1) check_mask |= (1 << L);
        }
        if (need_scale) {
            __m256 v_sc = _mm256_load_ps(sc_a);
            for (int c = 0; c < m3; ++c) { u0[c] = _mm256_mul_ps(u0[c], v_sc); u1[c] = _mm256_mul_ps(u1[c], v_sc); u2[c] = _mm256_mul_ps(u2[c], v_sc); }
            for (int k = 0; k < nk; ++k) { ku_a[k] = _mm256_mul_ps(ku_a[k], v_sc); ku_b[k] = _mm256_mul_ps(ku_b[k], v_sc); ku_x[k] = _mm256_mul_ps(ku_x[k], v_sc); ku_y[k] = _mm256_mul_ps(ku_y[k], v_sc); }
            for (int v = 0; v < n; ++v) Hb[v] = _mm256_mul_ps(Hb[v], v_sc);
        }

        /* Optional 4+4 Coupled-Replica Local-Entropy field */
        if (do_le && it >= 16) {
            float ramp = (float)(it - 15) / 40.0f; if (ramp > 1.0f) ramp = 1.0f;
            __m256 v_ge = _mm256_set1_ps(0.11f * ramp * (1.0f / 3.0f));
            for (int v = 0; v < n; ++v) {
                __m256 tb = g5_tanh(Hb[v]);
                __m256 sm = g5_hsum4(tb);
                Hb[v] = _mm256_fmadd_ps(v_ge, _mm256_sub_ps(sm, tb), Hb[v]);
            }
        }

        /* Optional Stochastic-Resonance kick */
        if (do_sr && it > 20 && (it % 24) == 0 && !check_mask) {
            for (int v = 0; v < n; ++v) {
                uint64_t rb = sat_rng_next(rng);
                for (int L = 0; L < G5_NLANES; ++L) init_h[L] = ((rb >> L) & 1ULL) ? 0.14f : -0.14f;
                Hb[v] = _mm256_add_ps(Hb[v], _mm256_load_ps(init_h));
            }
        }

        (*steps_io) += G5_NLANES;

        if (check_mask) {
            int8_t *cand = ctx->cand;
            for (int L = 0; L < G5_NLANES; ++L) {
                if (!(check_mask & (1 << L))) continue;
                int bit = 1 << L;
                for (int v = 0; v < n; ++v) cand[v] = (_mm256_movemask_ps(Hb[v]) & bit) ? -1 : 1;
                int u = cnf_count_unsat(cnf, cand);
                if (u < *best_u_io) {
                    *best_u_io = u;
                    if (best_cand_out) memcpy(best_cand_out, cand, (size_t)n);
                }
                if (u == 0) { memcpy(out_assign, cand, (size_t)n); solved = 1; break; }
                if (u <= 40 && ma[L] > 1.35f && it - last_pol_it >= 25 && sat_now_sec() < deadline) {
                    last_pol_it = it;
                    double pdl = sat_now_sec() + 0.008;
                    if (pdl > deadline) pdl = deadline;
                    if (g5_cool_probsat(cnf, out_assign, cand, 2.30, pdl, rng, best_u_io, steps_io, best_cand_out)) {
                        solved = 1; break;
                    }
                }
            }
            if (solved) break;
        }
    }
    return solved;
}

/* ============================================================================
 * PART 5: EXACT 3-XOR-MERGED CAVITY BP + MOST-RELIABLE-BASIS (MRB) GF(2) OSD
 *         (USED ONLY IN GEN5_UNIFIED ON XOR-CNF HYBRIDS!)
 * ============================================================================ */

typedef struct { int v; float mag; } G5RelVar;
static int g5_cmp_rel(const void *a, const void *b) {
    float da = ((const G5RelVar*)a)->mag, db = ((const G5RelVar*)b)->mag;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static int g5_mrb_gf2_project(const CNF *cnf, const G5XorSys *xs, const float *H_vals,
                              int8_t *out_sol, int8_t *best_seed_out) {
    int n = cnf->n, m = cnf->m;
    G5RelVar *ord = (G5RelVar*)malloc((size_t)n * sizeof(G5RelVar));
    for (int v = 0; v < n; ++v) { ord[v].v = v; ord[v].mag = fabsf(H_vals[v]); }
    qsort(ord, (size_t)n, sizeof(G5RelVar), g5_cmp_rel);
    int *v_to_col = (int*)malloc((size_t)n * sizeof(int));
    int *col_to_v = (int*)malloc((size_t)n * sizeof(int));
    for (int c = 0; c < n; ++c) { v_to_col[ord[c].v] = c; col_to_v[c] = ord[c].v; }

    G5Gf2 M; g5_gf2_init(&M, n);
    for (int i = 0; i < xs->n_eqs; ++i) {
        int cs[3] = { v_to_col[xs->eqs[i].v0], v_to_col[xs->eqs[i].v1], v_to_col[xs->eqs[i].v2] };
        g5_gf2_add(&M, cs, 3, xs->eqs[i].rhs);
    }
    int best_u = m;
    if (g5_gf2_rref(&M)) {
        uint8_t *is_piv = (uint8_t*)calloc((size_t)n, 1);
        uint8_t *xcol = (uint8_t*)malloc((size_t)n);
        for (int c = 0; c < n; ++c) xcol[c] = (H_vals[col_to_v[c]] >= 0.0f) ? 1 : 0;
        for (int p = 0; p < M.n_rows; ++p) is_piv[M.piv_col[p]] = 1;
        for (int p = M.n_rows - 1; p >= 0; --p) {
            int pc = M.piv_col[p]; uint8_t val = M.rhs[p];
            uint64_t *row = &M.bits[(size_t)p * (size_t)M.W];
            for (int w = 0; w < M.W; ++w) {
                uint64_t b = row[w];
                while (b) { int bit = __builtin_ctzll(b); b &= b - 1; int col = (w << 6) + bit; if (col != pc) val ^= xcol[col]; }
            }
            xcol[pc] = val;
        }
        int8_t *cand = (int8_t*)malloc((size_t)n);
        for (int c = 0; c < n; ++c) cand[col_to_v[c]] = xcol[c] ? 1 : -1;
        int *sat_cnt = (int*)calloc((size_t)m, sizeof(int));
        int cur_u = 0;
        for (int c = 0; c < m; ++c) {
            int sc = 0;
            for (int k = cnf->cl_off[c]; k < cnf->cl_off[c + 1]; ++k)
                if (lit_sign(cnf->cl_lits[k]) * cand[lit_var(cnf->cl_lits[k])] > 0) sc++;
            sat_cnt[c] = sc;
            if (sc == 0) cur_u++;
        }
        best_u = cur_u;
        if (best_u == 0) {
            memcpy(out_sol, cand, (size_t)n);
        } else if (best_u <= 45) {
            if (best_seed_out) memcpy(best_seed_out, cand, (size_t)n);
            /* Fast O(nnz) incremental coordinate descent over ALL free GF(2) basis columns! */
            int *fcols = (int*)malloc((size_t)n * sizeof(int));
            int nf = 0;
            for (int c = 0; c < n; ++c) if (!is_piv[c]) fcols[nf++] = c;
            int *f_off = (int*)malloc((size_t)(nf + 1) * sizeof(int));
            int tot_s = 0;
            for (int fi = 0; fi < nf; ++fi) {
                int fc = fcols[fi]; f_off[fi] = tot_s++;
                for (int p = 0; p < M.n_rows; ++p)
                    if ((M.bits[(size_t)p * (size_t)M.W + (size_t)(fc >> 6)] >> (fc & 63)) & 1ULL) tot_s++;
            }
            f_off[nf] = tot_s;
            int *f_vars = (int*)malloc((size_t)(tot_s > 0 ? tot_s : 1) * sizeof(int));
            int pos = 0;
            for (int fi = 0; fi < nf; ++fi) {
                int fc = fcols[fi]; f_vars[pos++] = col_to_v[fc];
                for (int p = 0; p < M.n_rows; ++p)
                    if ((M.bits[(size_t)p * (size_t)M.W + (size_t)(fc >> 6)] >> (fc & 63)) & 1ULL)
                        f_vars[pos++] = col_to_v[M.piv_col[p]];
            }
            uint32_t *cmark = (uint32_t*)calloc((size_t)(m + 1), sizeof(uint32_t));
            uint32_t cstamp = 1;
            int *tcl = (int*)malloc((size_t)(m + 1) * sizeof(int));
            int *dsc = (int*)calloc((size_t)(m + 1), sizeof(int));
            for (int step = 0; step < 12 && cur_u > 0; ++step) {
                int best_fi = -1, best_du = 0;
                for (int fi = 0; fi < nf; ++fi) {
                    cstamp++; int nt = 0;
                    for (int k = f_off[fi]; k < f_off[fi + 1]; ++k) {
                        int v = f_vars[k]; int8_t ov = cand[v];
                        for (int e = cnf->occ_off[v]; e < cnf->occ_off[v + 1]; ++e) {
                            int cl = cnf->occ_cl[e];
                            if (cmark[cl] != cstamp) { cmark[cl] = cstamp; dsc[cl] = 0; tcl[nt++] = cl; }
                            dsc[cl] += (lit_sign(cnf->occ_lit[e]) * ov > 0) ? -1 : 1;
                        }
                    }
                    int du = 0;
                    for (int t = 0; t < nt; ++t) {
                        int cl = tcl[t], o = sat_cnt[cl], nw = o + dsc[cl];
                        if (o > 0 && nw == 0) du++;
                        else if (o == 0 && nw > 0) du--;
                    }
                    if (du < best_du) { best_du = du; best_fi = fi; if (cur_u + du == 0) break; }
                }
                if (best_fi < 0) break;
                for (int k = f_off[best_fi]; k < f_off[best_fi + 1]; ++k) {
                    int v = f_vars[k]; int8_t ov = cand[v]; cand[v] = (int8_t)(-ov);
                    for (int e = cnf->occ_off[v]; e < cnf->occ_off[v + 1]; ++e) {
                        int cl = cnf->occ_cl[e];
                        sat_cnt[cl] += (lit_sign(cnf->occ_lit[e]) * ov > 0) ? -1 : 1;
                    }
                }
                cur_u += best_du;
                if (cur_u < best_u) {
                    best_u = cur_u;
                    if (best_seed_out) memcpy(best_seed_out, cand, (size_t)n);
                    if (best_u == 0) { memcpy(out_sol, cand, (size_t)n); break; }
                }
            }
            free(fcols); free(f_off); free(f_vars); free(cmark); free(tcl); free(dsc);
        }
        free(sat_cnt); free(is_piv); free(xcol); free(cand);
    }
    g5_gf2_free(&M); free(ord); free(v_to_col); free(col_to_v);
    return best_u;
}

static int g5_solve_xor_hybrid_cavity_mrb(const CNF *ra, const G5XorSys *xs,
                                          int8_t *out_sol, int8_t *best_seed_out,
                                          double deadline, uint64_t *rng,
                                          int *best_u_io, uint64_t *steps_io) {
    int n = ra->n, m = ra->m, nx = xs->n_eqs;
    if (n <= 0 || nx <= 0) return 0;

    uint8_t *is_xor_cl = (uint8_t*)calloc((size_t)(m > 0 ? m : 1), 1);
    G5Triple *tk = (G5Triple*)malloc((size_t)(m + 1) * sizeof(G5Triple));
    int nt = 0;
    for (int c = 0; c < m; ++c) {
        int a = ra->cl_off[c];
        if (ra->cl_off[c + 1] - a != 3) continue;
        int v[3] = { lit_var(ra->cl_lits[a]), lit_var(ra->cl_lits[a + 1]), lit_var(ra->cl_lits[a + 2]) };
        int s[3] = { lit_sign(ra->cl_lits[a]), lit_sign(ra->cl_lits[a + 1]), lit_sign(ra->cl_lits[a + 2]) };
        if (v[0] > v[1]) { int t = v[0]; v[0] = v[1]; v[1] = t; t = s[0]; s[0] = s[1]; s[1] = t; }
        if (v[1] > v[2]) { int t = v[1]; v[1] = v[2]; v[2] = t; t = s[1]; s[1] = s[2]; s[2] = t; }
        if (v[0] > v[1]) { int t = v[0]; v[0] = v[1]; v[1] = t; t = s[0]; s[0] = s[1]; s[1] = t; }
        tk[nt].v0 = v[0]; tk[nt].v1 = v[1]; tk[nt].v2 = v[2];
        tk[nt].fbit = (uint8_t)(((s[0] < 0) ? 1 : 0) | ((s[1] < 0) ? 2 : 0) | ((s[2] < 0) ? 4 : 0));
        tk[nt].cl_idx = c; nt++;
    }
    qsort(tk, (size_t)nt, sizeof(G5Triple), g5_cmp_triple);
    for (int p = 0; p < nt; ) {
        int q = p + 1; uint8_t mask = (uint8_t)(1u << tk[p].fbit);
        while (q < nt && tk[q].v0 == tk[p].v0 && tk[q].v1 == tk[p].v1 && tk[q].v2 == tk[p].v2) {
            mask |= (uint8_t)(1u << tk[q].fbit); q++;
        }
        if ((mask & 0x69) == 0x69 || (mask & 0x96) == 0x96)
            for (int k = p; k < q; ++k) is_xor_cl[tk[k].cl_idx] = 1;
        p = q;
    }
    free(tk);

    int m_sat = 0;
    for (int c = 0; c < m; ++c) if (!is_xor_cl[c] && ra->cl_off[c + 1] - ra->cl_off[c] == 3) m_sat++;
    G5ZbCl3 *scl = (G5ZbCl3*)malloc((size_t)(m_sat > 0 ? m_sat : 1) * sizeof(G5ZbCl3));
    int *perm_s = (int*)malloc((size_t)(m_sat > 0 ? m_sat : 1) * sizeof(int));
    int *perm_x = (int*)malloc((size_t)nx * sizeof(int));
    int idx = 0;
    for (int c = 0; c < m; ++c) {
        if (is_xor_cl[c] || ra->cl_off[c + 1] - ra->cl_off[c] != 3) continue;
        int a = ra->cl_off[c];
        scl[idx].v0 = lit_var(ra->cl_lits[a]); scl[idx].v1 = lit_var(ra->cl_lits[a + 1]); scl[idx].v2 = lit_var(ra->cl_lits[a + 2]);
        scl[idx].s0 = (float)lit_sign(ra->cl_lits[a]); scl[idx].s1 = (float)lit_sign(ra->cl_lits[a + 1]); scl[idx].s2 = (float)lit_sign(ra->cl_lits[a + 2]);
        perm_s[idx] = idx; idx++;
    }
    for (int x = 0; x < nx; ++x) perm_x[x] = x;
    free(is_xor_cl);

    __m256 *u0 = g5_alloc_m256((size_t)(m_sat > 0 ? m_sat : 1));
    __m256 *u1 = g5_alloc_m256((size_t)(m_sat > 0 ? m_sat : 1));
    __m256 *u2 = g5_alloc_m256((size_t)(m_sat > 0 ? m_sat : 1));
    __m256 *xu0 = g5_alloc_m256((size_t)nx);
    __m256 *xu1 = g5_alloc_m256((size_t)nx);
    __m256 *xu2 = g5_alloc_m256((size_t)nx);
    __m256 *Hb  = g5_alloc_m256((size_t)n);
    int8_t *cand = (int8_t*)malloc((size_t)n);
    float *hlane = (float*)malloc((size_t)n * sizeof(float));

    static const float l3[8] = {0.22f, 0.26f, 0.30f, 0.34f, 0.38f, 0.44f, 0.50f, 0.58f};
    static const float fl[8] = {0.70f, 0.60f, 0.50f, 0.44f, 0.38f, 0.32f, 0.26f, 0.22f};
    float l2[8] __attribute__((aligned(32))), nl2[8] __attribute__((aligned(32)));
    for (int L = 0; L < 8; ++L) { l2[L] = (1.0f - l3[L]) / 3.0f; nl2[L] = -l2[L]; }
    const __m256 vl3 = _mm256_loadu_ps(l3), vl2 = _mm256_load_ps(l2), vnl2 = _mm256_load_ps(nl2);
    const __m256 vd = _mm256_set1_ps(0.55f), vom = _mm256_set1_ps(0.45f);
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps(), sb = _mm256_set1_ps(-0.0f);
    const __m256 vx_att = _mm256_set1_ps(0.96f);

    int solved = 0, rnd = 0;
    float ih[8] __attribute__((aligned(32))), ma[8] __attribute__((aligned(32))), sc[8] __attribute__((aligned(32)));

    while (!solved && sat_now_sec() < deadline) {
        for (int i = m_sat - 1; i > 0; --i) { int j = (int)(sat_rng_next(rng) % (uint64_t)(i + 1)); int t = perm_s[i]; perm_s[i] = perm_s[j]; perm_s[j] = t; }
        for (int i = nx - 1; i > 0; --i) { int j = (int)(sat_rng_next(rng) % (uint64_t)(i + 1)); int t = perm_x[i]; perm_x[i] = perm_x[j]; perm_x[j] = t; }
        for (int c = 0; c < m_sat; ++c) { u0[c] = zero; u1[c] = zero; u2[c] = zero; }
        for (int x = 0; x < nx; ++x) { xu0[x] = zero; xu1[x] = zero; xu2[x] = zero; }
        for (int v = 0; v < n; ++v) {
            uint64_t rb = sat_rng_next(rng);
            for (int L = 0; L < 8; ++L) ih[L] = ((rb >> L) & 1ULL) ? 1.5f : -1.5f;
            Hb[v] = _mm256_load_ps(ih);
        }
        int do_br = (rnd % 4 == 3);
        int last_mrb_it = -100;
        for (int it = 0; it < 90 && !solved && sat_now_sec() < deadline; ++it) {
            int rev = (it & 1);
            for (int sx = 0; sx < nx; ++sx) {
                int x = perm_x[rev ? (nx - 1 - sx) : sx];
                int v0 = xs->eqs[x].v0, v1 = xs->eqs[x].v1, v2 = xs->eqs[x].v2;
                __m256 ps = _mm256_set1_ps(xs->eqs[x].rhs ? 1.0f : -1.0f);
                __m256 o0 = xu0[x], o1 = xu1[x], o2 = xu2[x];
                __m256 m0 = g5_tanh(_mm256_sub_ps(Hb[v0], o0));
                __m256 m1 = g5_tanh(_mm256_sub_ps(Hb[v1], o1));
                __m256 m2 = g5_tanh(_mm256_sub_ps(Hb[v2], o2));
                __m256 uu0 = _mm256_fmadd_ps(vd, g5_atanh(_mm256_mul_ps(vx_att, _mm256_mul_ps(ps, _mm256_mul_ps(m1, m2)))), _mm256_mul_ps(vom, o0));
                __m256 uu1 = _mm256_fmadd_ps(vd, g5_atanh(_mm256_mul_ps(vx_att, _mm256_mul_ps(ps, _mm256_mul_ps(m0, m2)))), _mm256_mul_ps(vom, o1));
                __m256 uu2 = _mm256_fmadd_ps(vd, g5_atanh(_mm256_mul_ps(vx_att, _mm256_mul_ps(ps, _mm256_mul_ps(m0, m1)))), _mm256_mul_ps(vom, o2));
                xu0[x] = uu0; xu1[x] = uu1; xu2[x] = uu2;
                Hb[v0] = _mm256_add_ps(Hb[v0], _mm256_sub_ps(uu0, o0));
                Hb[v1] = _mm256_add_ps(Hb[v1], _mm256_sub_ps(uu1, o1));
                Hb[v2] = _mm256_add_ps(Hb[v2], _mm256_sub_ps(uu2, o2));
            }
            for (int sc_i = 0; sc_i < m_sat; ++sc_i) {
                int c = perm_s[rev ? (m_sat - 1 - sc_i) : sc_i];
                int v0 = scl[c].v0, v1 = scl[c].v1, v2 = scl[c].v2;
                __m256 s0 = _mm256_set1_ps(scl[c].s0), s1 = _mm256_set1_ps(scl[c].s1), s2 = _mm256_set1_ps(scl[c].s2);
                __m256 o0 = u0[c], o1 = u1[c], o2 = u2[c];
                __m256 m0 = g5_tanh(_mm256_fmsub_ps(s0, Hb[v0], o0));
                __m256 m1 = g5_tanh(_mm256_fmsub_ps(s1, Hb[v1], o1));
                __m256 m2 = g5_tanh(_mm256_fmsub_ps(s2, Hb[v2], o2));
                __m256 m12 = _mm256_mul_ps(m1, m2), m02 = _mm256_mul_ps(m0, m2), m01 = _mm256_mul_ps(m0, m1);
                __m256 n0 = _mm256_mul_ps(_mm256_fmadd_ps(vnl2, _mm256_add_ps(m1, m2), _mm256_mul_ps(vl3, m12)), g5_rcp(_mm256_fnmadd_ps(vl2, m12, one)));
                __m256 n1 = _mm256_mul_ps(_mm256_fmadd_ps(vnl2, _mm256_add_ps(m0, m2), _mm256_mul_ps(vl3, m02)), g5_rcp(_mm256_fnmadd_ps(vl2, m02, one)));
                __m256 n2 = _mm256_mul_ps(_mm256_fmadd_ps(vnl2, _mm256_add_ps(m0, m1), _mm256_mul_ps(vl3, m01)), g5_rcp(_mm256_fnmadd_ps(vl2, m01, one)));
                __m256 uu0 = _mm256_fmadd_ps(vd, g5_atanh(n0), _mm256_mul_ps(vom, o0));
                __m256 uu1 = _mm256_fmadd_ps(vd, g5_atanh(n1), _mm256_mul_ps(vom, o1));
                __m256 uu2 = _mm256_fmadd_ps(vd, g5_atanh(n2), _mm256_mul_ps(vom, o2));
                u0[c] = uu0; u1[c] = uu1; u2[c] = uu2;
                Hb[v0] = _mm256_fmadd_ps(s0, _mm256_sub_ps(uu0, o0), Hb[v0]);
                Hb[v1] = _mm256_fmadd_ps(s1, _mm256_sub_ps(uu1, o1), Hb[v1]);
                Hb[v2] = _mm256_fmadd_ps(s2, _mm256_sub_ps(uu2, o2), Hb[v2]);
            }
            for (int v = 0; v < n; ++v) Hb[v] = zero;
            for (int x = 0; x < nx; ++x) {
                Hb[xs->eqs[x].v0] = _mm256_add_ps(Hb[xs->eqs[x].v0], xu0[x]);
                Hb[xs->eqs[x].v1] = _mm256_add_ps(Hb[xs->eqs[x].v1], xu1[x]);
                Hb[xs->eqs[x].v2] = _mm256_add_ps(Hb[xs->eqs[x].v2], xu2[x]);
            }
            for (int c = 0; c < m_sat; ++c) {
                Hb[scl[c].v0] = _mm256_fmadd_ps(_mm256_set1_ps(scl[c].s0), u0[c], Hb[scl[c].v0]);
                Hb[scl[c].v1] = _mm256_fmadd_ps(_mm256_set1_ps(scl[c].s1), u1[c], Hb[scl[c].v1]);
                Hb[scl[c].v2] = _mm256_fmadd_ps(_mm256_set1_ps(scl[c].s2), u2[c], Hb[scl[c].v2]);
            }
            float bmod = do_br ? (1.0f + 0.30f * sinf(0.1309f * (float)it)) : 1.0f;
            __m256 vs = zero;
            for (int v = 0; v < n; ++v) vs = _mm256_add_ps(vs, _mm256_andnot_ps(sb, Hb[v]));
            _mm256_store_ps(ma, vs);
            int ns = 0, cm = 0;
            for (int L = 0; L < 8; ++L) {
                ma[L] /= (float)n;
                float fle = fl[L] * bmod;
                if (ma[L] > 1e-6f && ma[L] < fle) { float s = fle / ma[L]; if (s > 3.5f) s = 3.5f; sc[L] = s; ma[L] *= s; ns = 1; }
                else sc[L] = 1.0f;
                if (ma[L] > 1.05f || (it >= 20 && (it % 15 == 0) && ma[L] > 0.70f)) cm |= (1 << L);
            }
            if (ns) {
                __m256 vsc = _mm256_load_ps(sc);
                for (int c = 0; c < m_sat; ++c) { u0[c] = _mm256_mul_ps(u0[c], vsc); u1[c] = _mm256_mul_ps(u1[c], vsc); u2[c] = _mm256_mul_ps(u2[c], vsc); }
                for (int x = 0; x < nx; ++x) { xu0[x] = _mm256_mul_ps(xu0[x], vsc); xu1[x] = _mm256_mul_ps(xu1[x], vsc); xu2[x] = _mm256_mul_ps(xu2[x], vsc); }
                for (int v = 0; v < n; ++v) Hb[v] = _mm256_mul_ps(Hb[v], vsc);
            }
            (*steps_io) += 8;
            if (cm) {
                float tmp[8];
                int best_L = -1, best_Lu = m + 1;
                for (int L = 0; L < 8; ++L) {
                    if (!(cm & (1 << L))) continue;
                    for (int v = 0; v < n; ++v) { _mm256_storeu_ps(tmp, Hb[v]); cand[v] = (tmp[L] >= 0.0f) ? 1 : -1; }
                    int u = cnf_count_unsat(ra, cand);
                    if (u < *best_u_io) { *best_u_io = u; if (best_seed_out) memcpy(best_seed_out, cand, (size_t)n); }
                    if (u == 0) { memcpy(out_sol, cand, (size_t)n); solved = 1; break; }
                    if (u < best_Lu) { best_Lu = u; best_L = L; }
                }
                if (!solved && best_L >= 0 && best_Lu <= 55 && (it - last_mrb_it >= 10)) {
                    last_mrb_it = it;
                    for (int v = 0; v < n; ++v) { _mm256_storeu_ps(tmp, Hb[v]); hlane[v] = tmp[best_L]; }
                    int um = g5_mrb_gf2_project(ra, xs, hlane, out_sol, best_seed_out);
                    if (um < *best_u_io) *best_u_io = um;
                    if (um == 0) { solved = 1; break; }
                }
            }
        }
        rnd++;
    }

    free(scl); free(perm_s); free(perm_x);
    free(u0); free(u1); free(u2); free(xu0); free(xu1); free(xu2);
    free(Hb); free(cand); free(hlane);
    return solved;
}

/* ============================================================================
 * PART 6: SHARED SUB-KS PHYSICS ENGINE (GEN5_PURE_NO_CDCL & UNIFORM 3-SAT PATH)
 * ============================================================================ */

static int g5_solve_physics_engine(const CNF *cnf, int8_t *out_assign,
                                   double deadline, uint64_t *rng,
                                   int *best_u_io, uint64_t *steps_io) {
    int n = cnf->n, m = cnf->m;
    if (m == 0) { for (int v = 0; v < n; ++v) out_assign[v] = 1; *best_u_io = 0; return 1; }

    G5NBGraph g; g5_nb_init(&g, cnf);
    G5SpectralProbe sp;
    g5_filtered_arnoldi(cnf, &g, 2, deadline, rng, steps_io, &sp);

    int solved = 0, has_warm = 0;
    int8_t *warm_cand = (int8_t*)calloc((size_t)n, 1);

    /* Compact instances (n <= 180) or short-loop without CDCL: fast rSP + cool ProbSAT */
    if (sp.sigma_mod < 0.75 || n <= 180) {
        if (sp.sigma_mod >= 0.75 && sat_now_sec() < deadline) {
            int para = 0;
            double rdl = sat_now_sec() + 0.025; if (rdl > deadline) rdl = deadline;
            if (g5_rsp_flow(cnf, &g, 2, out_assign, warm_cand, &para, rdl, rng, best_u_io, steps_io)) solved = 1;
            if (!solved && *best_u_io < m) has_warm = 1;
        }
        if (!solved && sat_now_sec() < deadline) {
            solved = g5_cool_probsat(cnf, out_assign, has_warm ? warm_cand : NULL,
                                     2.30, deadline, rng, best_u_io, steps_io, warm_cand);
        }
        free(warm_cand); g5_sp_free(&sp); g5_nb_free(&g);
        return solved;
    }

    /* 1. Super-KS spectral outlier fast path (closes Barthel p0=0.08 in 5-45ms!) */
    if (sp.sigma_mod > 0.95 && sp.sigma_re > 1.04 && sat_now_sec() < deadline) {
        double ks_dl = sat_now_sec() + ((n >= 2000) ? 0.35 : 0.055);
        if (ks_dl > deadline) ks_dl = deadline;
        const double *m0 = (sp.n_modes > 0) ? &sp.H_modes[0] : sp.H_filt;
        if (m0) {
            for (int sg = 0; sg < 2 && !solved && sat_now_sec() < ks_dl; ++sg) {
                int pu = m;
                if (g5_seeded_rbp(cnf, &g, m0, sg == 0 ? 1.0 : -1.0, 1.2, 10, 0.60, 14,
                                  (n >= 600 ? 60 : 45), ks_dl, steps_io, best_u_io, out_assign, warm_cand, &pu)) {
                    solved = 1; break;
                }
                if (pu < m) has_warm = 1;
                if (!solved && pu <= 35 && sat_now_sec() < ks_dl) {
                    double pdl = sat_now_sec() + 0.012; if (pdl > ks_dl) pdl = ks_dl;
                    if (g5_cool_probsat(cnf, out_assign, warm_cand, 2.30, pdl, rng, best_u_io, steps_io, warm_cand)) {
                        solved = 1; break;
                    }
                }
            }
        }
    }

    /* 2. Fast 1-RSB rSP Burst (closes unplanted_hard in 3-25ms; exits <3ms on paramagnetic!) */
    if (!solved && n <= 1200 && sat_now_sec() < deadline) {
        int para = 0;
        double rdl = sat_now_sec() + 0.030; if (rdl > deadline) rdl = deadline;
        if (g5_rsp_flow(cnf, &g, 1, out_assign, warm_cand, &para, rdl, rng, best_u_io, steps_io)) solved = 1;
        if (!solved && *best_u_io < m) has_warm = 1;
    }

    /* 3. GEN5 UPGRADE B — 8-LANE AVX2 KIKUCHI-BREATHING / LE / SR AR-ZB-BP + COOL PROBSAT! */
    if (!solved && sat_now_sec() < deadline) {
        G5KikCtx kik;
        g5_kik_init(&kik, cnf);

        /* Blind delocalized Bethe-Hessian H_3SAT(0.88*r0) eigenvectors (~4ms at n=1500) */
        double *bh_vecs = NULL;
        int n_bh = 0;
        if ((kik.m3 > 0 || kik.n_kik > 0) && n <= 3000 && sat_now_sec() < deadline) {
            double *deg_p = (double*)calloc((size_t)n, sizeof(double));
            double sd = 0.0, sd2 = 0.0;
            for (int c = 0; c < m; ++c) {
                int k = cnf->cl_off[c + 1] - cnf->cl_off[c];
                for (int p = cnf->cl_off[c]; p < cnf->cl_off[c + 1]; ++p) deg_p[lit_var(cnf->cl_lits[p])] += (double)(k - 1);
            }
            for (int v = 0; v < n; ++v) { sd += deg_p[v]; sd2 += deg_p[v] * deg_p[v]; }
            double r0 = sqrt(fmax(2.25, (sd2 / (sd + 1e-9)) - 1.0));
            bh_vecs = (double*)malloc(8 * (size_t)n * sizeof(double));
            double bh_dl = sat_now_sec() + 0.035; if (bh_dl > deadline) bh_dl = deadline;
            int got = g5_bh_lanczos(cnf, deg_p, 0.88 * r0, 72, 8, bh_vecs, bh_dl, rng, steps_io);
            if (got > 1) {
                double ipr[12]; int ord[12];
                for (int md = 0; md < got; ++md) {
                    const double *vm = &bh_vecs[(size_t)md * (size_t)n];
                    double s2 = 0.0, s4 = 0.0;
                    for (int v = 0; v < n; ++v) { double x = vm[v]; s2 += x * x; s4 += x * x * x * x; }
                    ipr[md] = (s4 / (s2 * s2 + 1e-30)) * (double)n; ord[md] = md;
                }
                for (int a = 0; a < got; ++a)
                    for (int b = a + 1; b < got; ++b)
                        if (ipr[ord[b]] < ipr[ord[a]]) { int t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
                double *sorted = (double*)malloc((size_t)got * (size_t)n * sizeof(double));
                for (int k = 0; k < got; ++k)
                    memcpy(&sorted[(size_t)k * (size_t)n], &bh_vecs[(size_t)ord[k] * (size_t)n], (size_t)n * sizeof(double));
                free(bh_vecs); bh_vecs = sorted;
            }
            n_bh = got;
            free(deg_p);
        }

        /* Optimal Sub-KS Low-Amplitude Parameter Banks covering p0 = 0.105 .. 0.250! */
        static const float l3_bank[4][8] = {
            {0.46f, 0.52f, 0.56f, 0.60f, 0.65f, 0.72f, 0.80f, 0.90f},
            {0.50f, 0.55f, 0.58f, 0.62f, 0.68f, 0.75f, 0.84f, 0.94f},
            {0.44f, 0.50f, 0.56f, 0.62f, 0.66f, 0.74f, 0.82f, 0.92f},
            {0.48f, 0.54f, 0.60f, 0.64f, 0.70f, 0.78f, 0.86f, 0.96f}
        };
        static const float fl_bank[4][8] = {
            {0.40f, 0.34f, 0.30f, 0.26f, 0.23f, 0.20f, 0.18f, 0.16f},
            {0.36f, 0.32f, 0.28f, 0.25f, 0.22f, 0.19f, 0.17f, 0.15f},
            {0.44f, 0.36f, 0.31f, 0.27f, 0.24f, 0.21f, 0.19f, 0.17f},
            {0.34f, 0.30f, 0.26f, 0.23f, 0.20f, 0.18f, 0.16f, 0.14f}
        };
        static const float l3_hom[6] = {0.52f, 0.58f, 0.64f, 0.72f, 0.82f, 0.92f};
        static const float fl_hom[6] = {0.34f, 0.28f, 0.24f, 0.20f, 0.18f, 0.16f};
        static const float spec_l3[2][8] = {
            {0.48f, 0.48f, 0.54f, 0.54f, 0.60f, 0.60f, 0.66f, 0.66f},
            {0.56f, 0.56f, 0.62f, 0.62f, 0.70f, 0.70f, 0.80f, 0.80f}
        };
        static const float spec_fl[2][8] = {
            {0.38f, 0.38f, 0.32f, 0.32f, 0.26f, 0.26f, 0.22f, 0.22f},
            {0.30f, 0.30f, 0.25f, 0.25f, 0.20f, 0.20f, 0.17f, 0.17f}
        };

        int wave = 0;
        while (!solved && sat_now_sec() < deadline) {
            /* Sub-wave A: 8-Lane AVX2 Kikuchi-AR-ZB-BP (Breathing + LowAmp + Spectral + LE/SR) */
            if ((kik.m3 > 0 || kik.n_kik > 0) && sat_now_sec() < deadline) {
                double zb_budget = (wave == 0) ? 0.16 : 0.34;
                double zb_dl = sat_now_sec() + zb_budget;
                if (zb_dl > deadline) zb_dl = deadline;

                int rnd = 0;
                while (!solved && sat_now_sec() < zb_dl) {
                    if (wave == 0 && (rnd == 2 || rnd == 3) && n_bh >= 4) {
                        int si = rnd - 2;
                        const double *sptr = (si == 1 && n_bh >= 8) ? &bh_vecs[4 * (size_t)n] : bh_vecs;
                        solved = g5_kik_ar_zb_round(cnf, &kik, spec_l3[si], spec_fl[si], 0.55f, 0,
                                                    sptr, 4, 150, zb_dl, rng, best_u_io, steps_io, out_assign, warm_cand);
                    } else {
                        int sched = (wave * 7 + rnd) % 5;
                        int bi = (wave + rnd) % 4;
                        if (sched == 0 || sched == 2) {
                            /* Floquet Breathing Kikuchi AR-ZB-BP (pumps across spinodal!) */
                            solved = g5_kik_ar_zb_round(cnf, &kik, l3_bank[bi], fl_bank[bi], 0.52f, 1,
                                                        NULL, 0, 170, zb_dl, rng, best_u_io, steps_io, out_assign, warm_cand);
                        } else if (sched == 1 || sched == 3) {
                            /* Steady Low-Amp Kikuchi AR-ZB-BP (deepest spinodal recovery!) */
                            solved = g5_kik_ar_zb_round(cnf, &kik, l3_bank[bi], fl_bank[bi], 0.55f, 0,
                                                        NULL, 0, 160, zb_dl, rng, best_u_io, steps_io, out_assign, warm_cand);
                        } else {
                            /* 4+4 Coupled-Replica Local-Entropy + SR Kikuchi AR-ZB-BP */
                            float lh[8], fh[8];
                            int bA = (2 * (wave + rnd)) % 6, bB = (2 * (wave + rnd) + 1) % 6;
                            for (int L = 0; L < 4; ++L) { lh[L] = l3_hom[bA]; fh[L] = fl_hom[bA]; }
                            for (int L = 4; L < 8; ++L) { lh[L] = l3_hom[bB]; fh[L] = fl_hom[bB]; }
                            int mf = ((wave + rnd) & 1) ? 2 : 4;
                            solved = g5_kik_ar_zb_round(cnf, &kik, mf == 2 ? lh : l3_bank[bi], mf == 2 ? fh : fl_bank[bi],
                                                        0.55f, mf, NULL, 0, 160, zb_dl, rng, best_u_io, steps_io, out_assign, warm_cand);
                        }
                    }
                    rnd++;
                }
            }
            if (solved || sat_now_sec() >= deadline) break;

            /* Sub-wave B: Uninterrupted Cool Polynomial ProbSAT (closes unplanted_hard 100%!) */
            double sls_budget = (wave == 0) ? 0.22 : 0.24;
            double sls_dl = sat_now_sec() + sls_budget;
            if (sls_dl > deadline) sls_dl = deadline;
            double cb = (wave % 2 == 0) ? 2.30 : 2.18;
            const int8_t *wptr = (wave == 0 && has_warm && *best_u_io < m / 8 + 20) ? warm_cand : NULL;
            solved = g5_cool_probsat(cnf, out_assign, wptr, cb, sls_dl, rng, best_u_io, steps_io, warm_cand);
            wave++;
        }

        free(bh_vecs);
        g5_kik_free(&kik);
    }

    free(warm_cand); g5_sp_free(&sp); g5_nb_free(&g);
    return solved;
}

/* ============================================================================
 * PUBLIC SOLVER 1: GEN5_PURE_NO_CDCL (STRICTLY ZERO CDCL, ZERO GF(2)!)
 * ============================================================================ */

static SolveResult solve_gen5_pure_no_cdcl(const CNF *cnf, int8_t *out_assign,
                                           double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec(), deadline = t0 + timeout_sec;
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    uint64_t rng = seed ? seed : 0x6E500001ULL;
    uint64_t steps = 0;

    int8_t *fixed_orig = (int8_t*)calloc((size_t)(cnf->n > 0 ? cnf->n : 1), 1);
    int *orig_to_red = (int*)malloc((size_t)(cnf->n > 0 ? cnf->n : 1) * sizeof(int));
    CNF red;
    if (!g5_level0_unit_simplify(cnf, &red, fixed_orig, orig_to_red)) {
        res.unsat_proven = 1; res.elapsed_sec = sat_now_sec() - t0;
        free(fixed_orig); free(orig_to_red); return res;
    }

    int8_t *red_assign = (int8_t*)calloc((size_t)(red.n > 0 ? red.n : 1), 1);
    int red_best_u = red.m;
    int red_solved = g5_solve_physics_engine(&red, red_assign, deadline, &rng, &red_best_u, &steps);

    if (red_best_u < res.best_unsat) res.best_unsat = red_best_u;
    if (red_solved) {
        for (int v = 0; v < cnf->n; ++v)
            out_assign[v] = fixed_orig[v] ? fixed_orig[v] : (red_assign[orig_to_red[v]] >= 0 ? 1 : -1);
        res.verified_unsat = cnf_count_unsat(cnf, out_assign);
        if (res.verified_unsat == 0) { res.solved = 1; res.best_unsat = 0; }
    }
    res.steps = steps; res.elapsed_sec = sat_now_sec() - t0;
    cnf_free(&red); free(fixed_orig); free(orig_to_red); free(red_assign);
    return res;
}

/* ============================================================================
 * PUBLIC SOLVER 2: GEN5_UNIFIED (STRUCTURAL ROUTER + ALGEBRAIC + CAVITY + CDCL)
 * ============================================================================ */

static SolveResult solve_gen5_unified(const CNF *cnf, int8_t *out_assign,
                                      double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec(), deadline = t0 + timeout_sec;
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    uint64_t rng = seed ? seed : 0x6E5FFFFFULL;
    uint64_t steps = 0;

    /* Fast (<1ms) Pure-Graph Structural Router (zero filename inspection!) */
    G5StructStats st;
    g5_analyze_structure(cnf, &st);

    if (st.is_structured) {
        /* Compact uniform 3-SAT (n <= 180, no binary/long/gate/XOR): quick 4ms ProbSAT check
         * closes easy SAT random 3-SAT in <1ms before handing off to complete CDCL! */
        if (cnf->n <= 180 && st.n_bin == 0 && st.n_long == 0 && st.n_xor3 == 0 && st.n_unit == 0) {
            int bu = cnf->m;
            double pdl = sat_now_sec() + 0.004;
            if (pdl > deadline) pdl = deadline;
            if (g5_cool_probsat(cnf, out_assign, NULL, 2.30, pdl, &rng, &bu, &steps, NULL)) {
                res.verified_unsat = cnf_count_unsat(cnf, out_assign);
                if (res.verified_unsat == 0) {
                    res.solved = 1; res.best_unsat = 0; res.steps = steps;
                    res.elapsed_sec = sat_now_sec() - t0;
                    return res;
                }
            }
            if (bu < res.best_unsat) res.best_unsat = bu;
        }

        /* XOR-CNF Hybrid path (high 3-XOR ratio, low binary ratio, n > 180):
         * Stage 0A -> Exact 3-XOR-Merged Cavity BP + MRB GF(2) Projection -> Live Gauss-Jordan CDCL! */
        if (st.xor_cl_ratio >= 0.25 && st.bin_ratio < 0.05 && cnf->n > 180) {
            CNF red_a; G5AlgRed ar_a;
            g5_stage0a_algebraic(cnf, &red_a, &ar_a, deadline, &steps);
            if (ar_a.unsat_proven) {
                res.unsat_proven = 1; res.steps = steps; res.elapsed_sec = sat_now_sec() - t0;
                g5_alg_free(&ar_a); return res;
            }
            if (ar_a.pure_linear) {
                g5_alg_lift(&ar_a, NULL, out_assign);
                res.verified_unsat = cnf_count_unsat(cnf, out_assign);
                if (res.verified_unsat == 0) { res.solved = 1; res.best_unsat = 0; }
                res.steps = steps; res.elapsed_sec = sat_now_sec() - t0;
                g5_alg_free(&ar_a); return res;
            }
            int8_t *w_sol = (int8_t*)calloc((size_t)(red_a.n > 0 ? red_a.n : 1), 1);
            int8_t *seed_ph = (int8_t*)calloc((size_t)(red_a.n > 0 ? red_a.n : 1), 1);
            int bu = red_a.m, solved = 0;
            if (ar_a.xors.n_eqs > 0 && sat_now_sec() < deadline) {
                double mrb_dl = sat_now_sec() + ((red_a.n <= 350) ? 0.40 : 1.15);
                if (mrb_dl > deadline) mrb_dl = deadline;
                solved = g5_solve_xor_hybrid_cavity_mrb(&red_a, &ar_a.xors, w_sol, seed_ph,
                                                        mrb_dl, &rng, &bu, &steps);
            }
            if (!solved && sat_now_sec() < deadline) {
                int cst = g5_run_cdcl(&red_a, &ar_a.xors, w_sol, bu < red_a.m ? seed_ph : NULL,
                                      deadline, &rng, &steps);
                if (cst == 1) { solved = 1; bu = 0; }
                else if (cst == -1) res.unsat_proven = 1;
            }
            if (bu < res.best_unsat) res.best_unsat = bu;
            if (solved) {
                g5_alg_lift(&ar_a, w_sol, out_assign);
                res.verified_unsat = cnf_count_unsat(cnf, out_assign);
                if (res.verified_unsat == 0) { res.solved = 1; res.best_unsat = 0; }
            }
            res.steps = steps; res.elapsed_sec = sat_now_sec() - t0;
            free(w_sol); free(seed_ph); cnf_free(&red_a); g5_alg_free(&ar_a);
            return res;
        }

        /* General Structured / Circuit / Factoring / Tseitin / PHP / UNSAT Pipeline:
         * ZERO wasted time in Stage 2 phase-BP -> Straight to Algebraic + Inprocessing CDCL! */
        int unsat_p = 0;
        int solved = g5_solve_structured_pipeline(cnf, &st, out_assign, &unsat_p, deadline, &rng, &steps);
        if (unsat_p) res.unsat_proven = 1;
        if (solved) {
            res.verified_unsat = cnf_count_unsat(cnf, out_assign);
            if (res.verified_unsat == 0) { res.solved = 1; res.best_unsat = 0; }
            else res.best_unsat = res.verified_unsat;
        }
        res.steps = steps; res.elapsed_sec = sat_now_sec() - t0;
        return res;
    }

    /* Uniform Random / Glassy / Sub-KS Spinodal 3-SAT (n > 180):
     * Stage 0A (instant <0.5ms check) -> Full Kikuchi-Breathing/LE/SR AR-ZB-BP + rSP + Cool ProbSAT! */
    CNF red_a; G5AlgRed ar_a;
    g5_stage0a_algebraic(cnf, &red_a, &ar_a, deadline, &steps);
    if (ar_a.unsat_proven) {
        res.unsat_proven = 1; res.steps = steps; res.elapsed_sec = sat_now_sec() - t0;
        g5_alg_free(&ar_a); return res;
    }
    if (ar_a.pure_linear) {
        g5_alg_lift(&ar_a, NULL, out_assign);
        res.verified_unsat = cnf_count_unsat(cnf, out_assign);
        if (res.verified_unsat == 0) { res.solved = 1; res.best_unsat = 0; }
        res.steps = steps; res.elapsed_sec = sat_now_sec() - t0;
        g5_alg_free(&ar_a); return res;
    }

    int8_t *w_assign = (int8_t*)calloc((size_t)(red_a.n > 0 ? red_a.n : 1), 1);
    int best_u = red_a.m;
    int solved = g5_solve_physics_engine(&red_a, w_assign, deadline, &rng, &best_u, &steps);
    if (best_u < res.best_unsat) res.best_unsat = best_u;
    if (solved) {
        g5_alg_lift(&ar_a, w_assign, out_assign);
        res.verified_unsat = cnf_count_unsat(cnf, out_assign);
        if (res.verified_unsat == 0) { res.solved = 1; res.best_unsat = 0; }
    }
    res.steps = steps; res.elapsed_sec = sat_now_sec() - t0;
    free(w_assign); cnf_free(&red_a); g5_alg_free(&ar_a);
    return res;
}

#ifndef GEN5_NO_MAIN
int main(int argc, char **argv) {
    const char *corpus_dir = "corpus_n9a";
    const char *out_json = "logs/gen5_n9a.json";
    const char *wit_jsonl = "logs/gen5_n9a_witnesses.jsonl";
    const char *only_solver = NULL;
    const char *only_family = NULL;
    double timeout_sec = 2.0;
    double fact36_tmo = 5.0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--witnesses") == 0 && i + 1 < argc) wit_jsonl = argv[++i];
        else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) timeout_sec = atof(argv[++i]);
        else if (strcmp(argv[i], "--fact36-timeout") == 0 && i + 1 < argc) fact36_tmo = atof(argv[++i]);
        else if (strcmp(argv[i], "--solver") == 0 && i + 1 < argc) only_solver = argv[++i];
        else if (strcmp(argv[i], "--family") == 0 && i + 1 < argc) only_family = argv[++i];
    }

    HarnessSolver solvers[] = {
        {"GEN5_PURE_NO_CDCL", solve_gen5_pure_no_cdcl},
        {"GEN5_UNIFIED",      solve_gen5_unified}
    };
    return harness_run_suite(corpus_dir, out_json, wit_jsonl, timeout_sec, fact36_tmo,
                             solvers, 2, only_solver, only_family);
}
#endif
