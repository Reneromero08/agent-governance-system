/*
 * MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
 * CORE_TARGET: C-Wall 3 (F2 Determinant-Sum TreeEval / Adaptive Catalysis)
 * BRANCH_STATUS: OPEN
 *
 * Pillar 2 -- 5th-Moment Farkas Lift (Q5(a)) & 4-/5-Tuple Determinant Correlation Audit:
 *   2A. Exact 4x4 asymptotic (all 65,536 Y in M_4(F_2)) evaluation of (q2, q3, q4, q5)
 *       across structured rank-1 (aff_dim=3,4), diagonal, Jordan, companion/F_16,
 *       and random 5-tuples, plus exact evaluation of Q5_std(3,5,7,9,11) and
 *       shifted-root Q5_shift(3,5,7,13,15) at t = 16, 18, 20, 22.
 *   2B. Fast bit-sliced F_2 solver for finite-m (m = 5, 6, 7, 8) 4-tuple and 5-tuple
 *       determinant correlations P_0000 and P_00000 across structured & random families.
 *   2C. Extended-precision Phase-1 Simplex 5th-Moment Farkas LP over the full convex
 *       hull of all measured + asymptotic 5-tuple correlation points for t = 16, 18, 20, 22, 24.
 *
 * Date: 2026-12-17
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXM 8
#define MAXPTS 128
#define MAXLP_ROWS 16
#define MAXLP_COLS 200

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static long double c_inf_ld(void) {
    long double p = 1.0L;
    for (int j = 1; j <= 64; j++) p *= (1.0L - ldexpl(1.0L, -j));
    return p;
}

static long double rho_ld(int r) {
    long double p = 1.0L;
    for (int j = 1; j <= r; j++) p *= (1.0L - ldexpl(1.0L, -j));
    return p;
}

static inline int det_rows_m(const uint16_t *rows_in, int m) {
    uint16_t r[MAXM];
    for (int i = 0; i < m; i++) r[i] = rows_in[i];
    for (int c = 0; c < m; c++) {
        int piv = -1;
        for (int i = c; i < m; i++) {
            if ((r[i] >> c) & 1u) { piv = i; break; }
        }
        if (piv < 0) return 0;
        if (piv != c) { uint16_t t = r[c]; r[c] = r[piv]; r[piv] = t; }
        uint16_t rc = r[c];
        for (int i = c + 1; i < m; i++) {
            if ((r[i] >> c) & 1u) r[i] ^= rc;
        }
    }
    return 1;
}

static uint16_t mul4(uint16_t A, uint16_t B) {
    uint16_t C = 0;
    for (int i = 0; i < 4; i++) {
        uint8_t ar = (uint8_t)((A >> (4 * i)) & 15u);
        uint8_t cr = 0;
        for (int k = 0; k < 4; k++) {
            if ((ar >> k) & 1u) cr ^= (uint8_t)((B >> (4 * k)) & 15u);
        }
        C |= (uint16_t)((uint16_t)cr << (4 * i));
    }
    return C;
}

/* Evaluate falling-factorial polynomial ff[0..5] on (1, c, q2*c, q3*c, q4*c, q5*c) */
static long double eval_poly_q(const long double ff[6], int t,
                               long double q2, long double q3, long double q4, long double q5,
                               long double c) {
    long double qs[6] = {1.0L, c, q2 * c, q3 * c, q4 * c, q5 * c};
    long double tot = 0.0L;
    long double tf = 1.0L;
    for (int k = 0; k <= 5; k++) {
        if (k > 0) tf *= (long double)(t - k + 1);
        tot += ff[k] * tf * qs[k];
    }
    return tot;
}

/* Falling-factorial coefficients for Q5_std = (a-3)(a-5)(a-7)(a-9)(a-11):
 *   [-10395, 6555, -1830, 285, -25, 1]
 * Falling-factorial coefficients for Q5_shift = (a-3)(a-5)(a-7)(a-13)(a-15):
 *   (a-3)(a-5)(a-7) = a^3 - 15a^2 + 71a - 105
 *   (a-13)(a-15)    = a^2 - 28a + 195
 *   product = a^5 - 43a^4 + 686a^3 - 5018a^2 + 16785a - 20475
 *   in falling factorials (using Stirling 2nd kind):
 *     k=0: -20475
 *     k=1: 16785 - 5018 + 686 - 43 + 1 = 12411
 *     k=2: -5018 + 3*686 - 7*43 + 15 = -5018 + 2058 - 301 + 15 = -3246
 *     k=3: 686 - 6*43 + 25 = 686 - 258 + 25 = 453
 *     k=4: -43 + 10 = -33
 *     k=5: 1
 */
static const long double FF_Q5_STD[6]   = {-10395.0L, 6555.0L, -1830.0L, 285.0L, -25.0L, 1.0L};
static const long double FF_Q5_SHIFT[6] = {-20475.0L, 12411.0L, -3246.0L, 453.0L, -33.0L, 1.0L};

typedef struct {
    char name[48];
    long double q2, q3, q4, q5;
} CorrPt;

static CorrPt hull_pts[MAXPTS];
static int n_hull_pts = 0;

static void add_hull_pt(const char *name, long double q2, long double q3, long double q4, long double q5) {
    if (n_hull_pts >= MAXPTS) return;
    snprintf(hull_pts[n_hull_pts].name, sizeof(hull_pts[n_hull_pts].name), "%s", name);
    hull_pts[n_hull_pts].q2 = q2;
    hull_pts[n_hull_pts].q3 = q3;
    hull_pts[n_hull_pts].q4 = q4;
    hull_pts[n_hull_pts].q5 = q5;
    n_hull_pts++;
}

/* Exact asymptotic 4x4 evaluation of a 5-tuple A[0..4] (with A[0]=0).
 * Averages over all C(5,k) subsets of size k=2,3,4,5 by shifting each subset by its first element. */
static void eval_4x4_inf_tuple(const uint16_t A[5], const uint8_t *det4,
                               const char *name, long double c_inf) {
    const uint16_t I4 = 0x8421u;
    /* Precompute for each base i in 0..4 and each j != i: ok[i][j][y] = det(I + y*(A[j]^A[i])) */
    long double sum_q[6] = {0};
    int cnt_q[6] = {0};

    /* For each base i, evaluate subsets whose minimum index is i */
    for (int i = 0; i < 4; i++) {
        uint16_t D[5];
        for (int j = i + 1; j < 5; j++) D[j] = A[j] ^ A[i];
        int rem = 5 - (i + 1);
        int idx[4];
        for (int k = 0; k < rem; k++) idx[k] = i + 1 + k;

        /* Accumulate bitmask counts for all non-empty subsets of idx[0..rem-1] */
        uint32_t sub_cnt[16];
        memset(sub_cnt, 0, sizeof(sub_cnt));
        for (uint32_t y = 0; y < 65536; y++) {
            uint8_t msk = 0;
            for (int k = 0; k < rem; k++) {
                if (det4[I4 ^ mul4((uint16_t)y, D[idx[k]])]) msk |= (uint8_t)(1u << k);
            }
            sub_cnt[msk]++;
        }
        /* Mobius transform (superset sum) over 4 bits */
        for (int b = 0; b < rem; b++) {
            for (int msk = 0; msk < (1 << rem); msk++) {
                if (!(msk & (1 << b))) sub_cnt[msk] += sub_cnt[msk | (1 << b)];
            }
        }
        for (int msk = 1; msk < (1 << rem); msk++) {
            int sz = __builtin_popcount((unsigned)msk) + 1;
            sum_q[sz] += (long double)sub_cnt[msk] / 65536.0L;
            cnt_q[sz]++;
        }
    }
    long double q2 = sum_q[2] / (long double)cnt_q[2];
    long double q3 = sum_q[3] / (long double)cnt_q[3];
    long double q4 = sum_q[4] / (long double)cnt_q[4];
    long double q5 = sum_q[5] / (long double)cnt_q[5];
    add_hull_pt(name, q2, q3, q4, q5);

    long double std16 = eval_poly_q(FF_Q5_STD, 16, q2, q3, q4, q5, c_inf);
    long double std18 = eval_poly_q(FF_Q5_STD, 18, q2, q3, q4, q5, c_inf);
    long double sh16  = eval_poly_q(FF_Q5_SHIFT, 16, q2, q3, q4, q5, c_inf);
    long double sh18  = eval_poly_q(FF_Q5_SHIFT, 18, q2, q3, q4, q5, c_inf);
    long double sh20  = eval_poly_q(FF_Q5_SHIFT, 20, q2, q3, q4, q5, c_inf);
    printf("ASYMP_4X4 name=%s q2=%.6Lf q3=%.6Lf q4=%.6Lf q5=%.6Lf std16=%+.2Lf std18=%+.2Lf sh16=%+.2Lf sh18=%+.2Lf sh20=%+.2Lf\n",
           name, q2, q3, q4, q5, std16, std18, sh16, sh18, sh20);
}

static void run_asymptotic_4x4_audit(long double c_inf) {
    uint8_t *det4 = (uint8_t *)malloc(65536);
    if (!det4) { fprintf(stderr, "OOM\n"); exit(1); }
    for (uint32_t x = 0; x < 65536; x++) {
        uint16_t rows[4] = {
            (uint16_t)(x & 15u), (uint16_t)((x >> 4) & 15u),
            (uint16_t)((x >> 8) & 15u), (uint16_t)((x >> 12) & 15u)
        };
        det4[x] = (uint8_t)det_rows_m(rows, 4);
    }

    /* Add exact independent high-rank limit point */
    add_hull_pt("indep_high_rank", c_inf, c_inf * c_inf, c_inf * c_inf * c_inf,
                c_inf * c_inf * c_inf * c_inf);

    /* 1. Rank-1 common-u, aff_dim=4: row 0 = 0, 1, 2, 4, 8 */
    uint16_t t_r1_d4[5] = {0, 0x0001u, 0x0002u, 0x0004u, 0x0008u};
    eval_4x4_inf_tuple(t_r1_d4, det4, "r1_commonU_aff4", c_inf);

    /* 2. Rank-1 common-u, aff_dim=3 (2-plane + 1): row 0 = 0, 1, 2, 3, 4 */
    uint16_t t_r1_d3[5] = {0, 0x0001u, 0x0002u, 0x0003u, 0x0004u};
    eval_4x4_inf_tuple(t_r1_d3, det4, "r1_commonU_aff3_2plane", c_inf);

    /* 3. Rank-1 common-u, aff_dim=3 (simplex+sum): row 0 = 0, 1, 2, 4, 7 */
    uint16_t t_r1_d3s[5] = {0, 0x0001u, 0x0002u, 0x0004u, 0x0007u};
    eval_4x4_inf_tuple(t_r1_d3s, det4, "r1_commonU_aff3_simplex", c_inf);

    /* 4. Disjoint rank-1 diagonal: 0, E11, E22, E33, E44 */
    uint16_t t_diag[5] = {0, 0x0001u, 0x0020u, 0x0400u, 0x8000u};
    eval_4x4_inf_tuple(t_diag, det4, "diag_E11_E22_E33_E44", c_inf);

    /* 5. Diagonal 2-plane + 1: 0, E11, E22, E11+E22, E33 */
    uint16_t t_diag2p[5] = {0, 0x0001u, 0x0020u, 0x0021u, 0x0400u};
    eval_4x4_inf_tuple(t_diag2p, det4, "diag_2plane_plus1", c_inf);

    /* 6. Commuting nilpotent Jordan chain: N = superdiag, 0, N, N^2, N^3, I+N */
    uint16_t N1 = (2u << 0) | (4u << 4) | (8u << 8);
    uint16_t N2 = mul4(N1, N1);
    uint16_t N3 = mul4(N2, N1);
    uint16_t t_jord[5] = {0, N1, N2, N3, (uint16_t)(0x8421u ^ N1)};
    eval_4x4_inf_tuple(t_jord, det4, "jordan_nilp_chain", c_inf);

    /* 7. Companion F_16 field 5-tuple: C(x^4+x+1), 0, I, C, C^2, C^3 */
    uint16_t C1 = (2u << 0) | (4u << 4) | (8u << 8) | (3u << 12);
    uint16_t C2 = mul4(C1, C1);
    uint16_t C3 = mul4(C2, C1);
    uint16_t t_f16[5] = {0, 0x8421u, C1, C2, C3};
    eval_4x4_inf_tuple(t_f16, det4, "companion_F16", c_inf);

    /* 8. Mixed rank-1 (2x2 block + rank-2): 0, E11, E12, E21, E22 */
    uint16_t t_m22[5] = {0, 0x0001u, 0x0002u, 0x0010u, 0x0020u};
    eval_4x4_inf_tuple(t_m22, det4, "rank1_2x2_basis", c_inf);

    /* 9. 12 random full-rank / general 4x4 5-tuples */
    uint64_t rng = 0x202612172222ULL;
    for (int r = 0; r < 12; r++) {
        uint16_t A[5] = {0};
        for (int i = 1; i < 5; i++) {
            uint16_t v = (uint16_t)(xorshift64(&rng) & 0xFFFFu);
            int dup = (v == 0);
            for (int j = 1; j < i; j++) if (A[j] == v) dup = 1;
            if (dup) { i--; continue; }
            A[i] = v;
        }
        char nm[48];
        snprintf(nm, sizeof(nm), "rand4x4_%02d", r);
        eval_4x4_inf_tuple(A, det4, nm, c_inf);
    }
    free(det4);
}

/* ---------------- Part 2B: Finite-m (m = 5, 6, 7, 8) 4-/5-Tuple MC Audit ---------------- */

static void eval_finite_m_5tuple_mc(int m, const uint16_t A[5][MAXM],
                                    const char *name, int trials, uint64_t *rng) {
    uint16_t mask = (uint16_t)((1u << m) - 1u);
    uint64_t cnt_sz[6] = {0};
    for (int t = 0; t < trials; t++) {
        uint16_t X[MAXM], tmp[MAXM];
        for (int i = 0; i < m; i++) X[i] = (uint16_t)(xorshift64(rng) & mask);
        int a = 0;
        for (int k = 0; k < 5; k++) {
            for (int i = 0; i < m; i++) tmp[i] = X[i] ^ A[k][i];
            a += det_rows_m(tmp, m);
        }
        /* Number of subsets of size s where all s matrices are invertible = C(a, s) */
        if (a >= 1) cnt_sz[1] += (uint64_t)a;
        if (a >= 2) cnt_sz[2] += (uint64_t)(a * (a - 1) / 2);
        if (a >= 3) cnt_sz[3] += (uint64_t)(a * (a - 1) * (a - 2) / 6);
        if (a >= 4) cnt_sz[4] += (uint64_t)(a * (a - 1) * (a - 2) * (a - 3) / 24);
        if (a == 5) cnt_sz[5] += 1;
    }
    long double cm = rho_ld(m);
    long double p2 = (long double)cnt_sz[2] / (10.0L * (long double)trials);
    long double p3 = (long double)cnt_sz[3] / (10.0L * (long double)trials);
    long double p4 = (long double)cnt_sz[4] / (5.0L * (long double)trials);
    long double p5 = (long double)cnt_sz[5] / (long double)trials;
    long double q2 = p2 / cm, q3 = p3 / cm, q4 = p4 / cm, q5 = p5 / cm;

    long double std16 = eval_poly_q(FF_Q5_STD, 16, q2, q3, q4, q5, cm);
    long double sh18  = eval_poly_q(FF_Q5_SHIFT, 18, q2, q3, q4, q5, cm);
    printf("FINITE_M_5TUPLE m=%d name=%s P0000=%.6Lf P00000=%.6Lf q2=%.5Lf q3=%.5Lf q4=%.5Lf q5=%.5Lf std16=%+.2Lf sh18=%+.2Lf\n",
           m, name, p4, p5, q2, q3, q4, q5, std16, sh18);
}

static void mul_m(const uint16_t *A, const uint16_t *B, uint16_t *C, int m) {
    for (int i = 0; i < m; i++) {
        uint16_t out = 0;
        for (int k = 0; k < m; k++) {
            if ((A[i] >> k) & 1u) out ^= B[k];
        }
        C[i] = out;
    }
}

static void run_finite_m_5tuple_audit(void) {
    uint64_t rng = 0x202612175555ULL;
    const int TRIALS = 250000;
    static const uint16_t prim_poly[9] = {0, 0, 0, 0xB, 0x13, 0x25, 0x43, 0x83, 0x11D};
    for (int m = 5; m <= 8; m++) {
        uint16_t A[5][MAXM];
        uint16_t mask = (uint16_t)((1u << m) - 1u);

        /* 1. Rank-1 common-u aff_dim=3 (2-plane + 1) */
        memset(A, 0, sizeof(A));
        A[1][0] = 1u; A[2][0] = 2u; A[3][0] = 3u; A[4][0] = 4u;
        eval_finite_m_5tuple_mc(m, A, "r1_aff3_2plane", TRIALS, &rng);

        /* 2. Disjoint rank-1 diagonal */
        memset(A, 0, sizeof(A));
        for (int k = 1; k <= 4; k++) A[k][k - 1] = (uint16_t)(1u << (k - 1));
        eval_finite_m_5tuple_mc(m, A, "diag_E11_to_E44", TRIALS, &rng);

        /* 3. Commuting nilpotent Jordan chain */
        memset(A, 0, sizeof(A));
        for (int r = 0; r < m - 1; r++) A[1][r] = (uint16_t)(1u << (r + 1));
        mul_m(A[1], A[1], A[2], m);
        mul_m(A[2], A[1], A[3], m);
        for (int r = 0; r < m; r++) A[4][r] = (uint16_t)((1u << r) ^ A[1][r]);
        eval_finite_m_5tuple_mc(m, A, "jordan_chain", TRIALS, &rng);

        /* 4. Companion algebra 0, I, C, C^2, C^3 */
        memset(A, 0, sizeof(A));
        for (int r = 0; r < m; r++) A[1][r] = (uint16_t)(1u << r);
        for (int r = 0; r < m - 1; r++) A[2][r] = (uint16_t)(1u << (r + 1));
        A[2][m - 1] = (uint16_t)(prim_poly[m] & mask);
        mul_m(A[2], A[2], A[3], m);
        mul_m(A[3], A[2], A[4], m);
        eval_finite_m_5tuple_mc(m, A, "companion_alg", TRIALS, &rng);

        /* 5. Random high-rank 5-tuple */
        memset(A, 0, sizeof(A));
        for (int k = 1; k < 5; k++) {
            for (int r = 0; r < m; r++) A[k][r] = (uint16_t)(xorshift64(&rng) & mask);
        }
        eval_finite_m_5tuple_mc(m, A, "random_high_rank", TRIALS, &rng);
    }
}

/* ---------------- Part 2C: Extended-Precision 5th-Moment Farkas LP ---------------- */

static int lp_is_feasible_ld(int nrows, int ncols,
                             const long double A_in[MAXLP_ROWS][MAXLP_COLS],
                             const long double b_in[MAXLP_ROWS],
                             long double *min_art_out,
                             long double *dual_out) {
    int total_cols = ncols + nrows;
    static long double tab[MAXLP_ROWS + 1][MAXLP_COLS + MAXLP_ROWS + 1];
    int basis[MAXLP_ROWS];
    memset(tab, 0, sizeof(tab));
    for (int i = 0; i < nrows; i++) {
        long double sgn = (b_in[i] < 0.0L) ? -1.0L : 1.0L;
        for (int j = 0; j < ncols; j++) tab[i][j] = sgn * A_in[i][j];
        tab[i][ncols + i] = 1.0L;
        tab[i][total_cols] = sgn * b_in[i];
        basis[i] = ncols + i;
    }
    for (int j = 0; j < ncols; j++) {
        long double s = 0.0L;
        for (int i = 0; i < nrows; i++) s -= tab[i][j];
        tab[nrows][j] = s;
    }
    long double obj = 0.0L;
    for (int i = 0; i < nrows; i++) obj -= tab[i][total_cols];
    tab[nrows][total_cols] = obj;

    const long double EPS = 1e-13L;
    for (int iter = 0; iter < 50000; iter++) {
        int enter = -1;
        long double best_rc = -EPS;
        for (int j = 0; j < total_cols; j++) {
            if (tab[nrows][j] < best_rc) {
                best_rc = tab[nrows][j];
                enter = j;
            }
        }
        if (enter < 0) break;
        int leave = -1;
        long double min_ratio = 1e300L;
        for (int i = 0; i < nrows; i++) {
            if (tab[i][enter] > EPS) {
                long double ratio = tab[i][total_cols] / tab[i][enter];
                if (leave < 0 || ratio < min_ratio - 1e-16L ||
                    (fabsl(ratio - min_ratio) <= 1e-16L && basis[i] < basis[leave])) {
                    min_ratio = ratio;
                    leave = i;
                }
            }
        }
        if (leave < 0) return 0;
        long double piv = tab[leave][enter];
        for (int j = 0; j <= total_cols; j++) tab[leave][j] /= piv;
        for (int i = 0; i <= nrows; i++) {
            if (i == leave) continue;
            long double fac = tab[i][enter];
            if (fabsl(fac) < 1e-18L) continue;
            for (int j = 0; j <= total_cols; j++) tab[i][j] -= fac * tab[leave][j];
        }
        basis[leave] = enter;
    }
    long double min_art = -tab[nrows][total_cols];
    if (min_art_out) *min_art_out = min_art;
    if (dual_out && min_art > 1e-10L) {
        for (int i = 0; i < nrows; i++) {
            long double sgn = (b_in[i] < 0.0L) ? -1.0L : 1.0L;
            dual_out[i] = (tab[nrows][ncols + i] - 1.0L) * sgn;
        }
    }
    return (min_art <= 1e-10L) ? 1 : 0;
}

/* Test whether there exists a distribution p_a on odd a in [min_a, t-1] whose
 * falling-factorial moments E[(a)_k] (k=2..5) lie in the convex hull of hull_pts[0..n_hull_pts-1]. */
static void run_5th_moment_hull_lp(long double c_inf) {
    int ts[5] = {16, 18, 20, 22, 24};
    for (int ti = 0; ti < 5; ti++) {
        int t = ts[ti];
        int states[32], ns = 0;
        for (int a = 3; a < t; a += 2) states[ns++] = a;

        static long double A[MAXLP_ROWS][MAXLP_COLS];
        static long double b[MAXLP_ROWS];
        memset(A, 0, sizeof(A));
        memset(b, 0, sizeof(b));

        /* Scale each moment row k by 1 / ((t)_k * c_inf^k) for numerical conditioning */
        long double scale[6];
        scale[0] = 1.0L;
        for (int k = 1; k <= 5; k++) scale[k] = scale[k - 1] * (long double)(t - k + 1) * c_inf;

        /* Variables: p_0..p_{ns-1} (sum=1), w_0..w_{n_hull_pts-1} (sum=1) */
        int ncols = ns + n_hull_pts;
        /* Row 0: sum p_i = 1
         * Row 1: sum p_i * (a_i / (t*c_inf)) = 1
         * Row 2..5: sum p_i * ((a_i)_k / scale[k]) - sum w_j * ((t)_k * q_k^{(j)} * c_inf / scale[k]) = 0
         * Row 6: sum w_j = 1 */
        b[0] = 1.0L;
        b[1] = 1.0L;
        b[6] = 1.0L;
        for (int i = 0; i < ns; i++) {
            A[0][i] = 1.0L;
            long double ff = 1.0L;
            for (int k = 1; k <= 5; k++) {
                ff *= (long double)(states[i] - k + 1);
                A[k][i] = ff / scale[k];
            }
        }
        for (int j = 0; j < n_hull_pts; j++) {
            long double qs[6] = {1.0L, 1.0L, hull_pts[j].q2, hull_pts[j].q3, hull_pts[j].q4, hull_pts[j].q5};
            for (int k = 2; k <= 5; k++) {
                long double tf = 1.0L;
                for (int r = 0; r < k; r++) tf *= (long double)(t - r);
                A[k][ns + j] = -(tf * qs[k] * c_inf) / scale[k];
            }
            A[6][ns + j] = 1.0L;
        }
        long double min_art = 0.0L;
        long double dual[MAXLP_ROWS];
        memset(dual, 0, sizeof(dual));
        int feas = lp_is_feasible_ld(7, ncols, A, b, &min_art, dual);

        /* Also test indep-only LP (just hull_pts[0]) */
        int feas_indep = lp_is_feasible_ld(7, ns + 1, A, b, NULL, NULL);
        printf("HULL_5TH_LP t=%d n_pts=%d indep_feas=%d hull_feas=%d min_art=%.6Le\n",
               t, n_hull_pts, feas_indep, feas, min_art);
    }
}

int main(void) {
    long double c_inf = c_inf_ld();
    printf("C_INF=%.15Lf\n", c_inf);
    run_asymptotic_4x4_audit(c_inf);
    run_finite_m_5tuple_audit();
    run_5th_moment_hull_lp(c_inf);
    return 0;
}
