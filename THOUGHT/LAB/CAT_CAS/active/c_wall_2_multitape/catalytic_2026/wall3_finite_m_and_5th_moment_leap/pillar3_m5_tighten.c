/*
 * MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
 * CORE_TARGET: C-Wall 3 (F2 Determinant-Sum TreeEval / Adaptive Catalysis)
 * BRANCH_STATUS: OPEN
 *
 * Pillar 3 -- Exact t*(5; F_2) in [8, 14] Finite-Field Moment-Polytope &
 * Structured-Obstruction Tightening:
 *   3A. Finite-m=5 2nd-, 3rd-, and 5th-moment Farkas LP audit (pure a >= 1 and
 *       joint (a,b) with a=1 => b>=5) at t = 8, 10, 12, 14, plus m=5 5-tuple
 *       correlation audit against Q5^(1)(a) = (a-1)(a-3)(a-5)(a-7)(a-9).
 *   3B. High-speed C99 bit-sliced 252-bit minor-space & witness search at m=5
 *       for t = 10 and t = 12 across:
 *         (i)   Cyclic/companion algebras F_2[C] (all 6 irreducible + 4 reducible deg-5),
 *         (ii)  Affine shift-orbits (order-2, order-3, order-5 conjugacy/shift orbits),
 *         (iii) Rank <= 2 difference-graph subfamilies,
 *         (iv)  SA-guided minor-annihilator search (252-bit syndrome minimization).
 *
 * Date: 2026-12-17
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXLP_ROWS 24
#define MAXLP_COLS 256

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static long double rho_ld(int r) {
    long double p = 1.0L;
    for (int j = 1; j <= r; j++) p *= (1.0L - ldexpl(1.0L, -j));
    return p;
}

static inline int rank5(const uint8_t rows_in[5]) {
    uint8_t r[5] = {rows_in[0], rows_in[1], rows_in[2], rows_in[3], rows_in[4]};
    int rk = 0;
    for (int c = 0; c < 5 && rk < 5; c++) {
        int piv = -1;
        for (int i = rk; i < 5; i++) if ((r[i] >> c) & 1u) { piv = i; break; }
        if (piv < 0) continue;
        uint8_t t = r[rk]; r[rk] = r[piv]; r[piv] = t;
        for (int i = rk + 1; i < 5; i++) if ((r[i] >> c) & 1u) r[i] ^= r[rk];
        rk++;
    }
    return rk;
}

static inline int det5(const uint8_t rows_in[5]) {
    return rank5(rows_in) == 5;
}

static void mul5(const uint8_t A[5], const uint8_t B[5], uint8_t C[5]) {
    for (int i = 0; i < 5; i++) {
        uint8_t out = 0;
        for (int k = 0; k < 5; k++) if ((A[i] >> k) & 1u) out ^= B[k];
        C[i] = out;
    }
}

/* ---------------- Part 3A: Finite m=5 Moment LP & Q5^(1) 5-Tuple Audit ---------------- */

static int lp_is_feasible_ld(int nrows, int ncols,
                             const long double A_in[MAXLP_ROWS][MAXLP_COLS],
                             const long double b_in[MAXLP_ROWS],
                             long double *min_art_out) {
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
            if (tab[nrows][j] < best_rc) { best_rc = tab[nrows][j]; enter = j; }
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
    return (min_art <= 1e-10L) ? 1 : 0;
}

/* Evaluate Q5^(1)(a) = (a-1)(a-3)(a-5)(a-7)(a-9) = (a)_5 - 15(a)_4 + 105(a)_3 - 420(a)_2 + 945(a)_1 - 945 */
static const long double FF_Q5_A1[6] = {-945.0L, 945.0L, -420.0L, 105.0L, -15.0L, 1.0L};
/* Shifted a>=1 degree-5: (a-1)(a-3)(a-5)(a-9)(a-11)
 * (a-1)(a-3)(a-5) = a^3 - 9a^2 + 23a - 15
 * (a-9)(a-11)     = a^2 - 20a + 99
 * product = a^5 - 29a^4 + 302a^3 - 1366a^2 + 2577a - 1485
 * falling factorials:
 *   k=0: -1485
 *   k=1: 2577 - 1366 + 302 - 29 + 1 = 1485
 *   k=2: -1366 + 3*302 - 7*29 + 15 = -1366 + 906 - 203 + 15 = -648
 *   k=3: 302 - 6*29 + 25 = 302 - 174 + 25 = 153
 *   k=4: -29 + 10 = -19
 *   k=5: 1 */
static const long double FF_Q5_A1_SH[6] = {-1485.0L, 1485.0L, -648.0L, 153.0L, -19.0L, 1.0L};

static long double eval_poly_p(const long double ff[6], int t, const long double ps[6]) {
    long double tot = 0.0L, tf = 1.0L;
    for (int k = 0; k <= 5; k++) {
        if (k > 0) tf *= (long double)(t - k + 1);
        tot += ff[k] * tf * ps[k];
    }
    return tot;
}

typedef struct {
    char name[40];
    long double ps[6]; /* ps[k] = avg P_{0^k}^(5) */
} M5Pt;

static M5Pt m5_pts[48];
static int n_m5_pts = 0;

static void sample_m5_5tuple(const uint8_t A[5][5], const char *name, int trials, uint64_t *rng) {
    uint64_t cnt[6] = {0};
    for (int t = 0; t < trials; t++) {
        uint8_t X[5], tmp[5];
        uint64_t rv = xorshift64(rng);
        for (int i = 0; i < 5; i++) X[i] = (uint8_t)((rv >> (5 * i)) & 31u);
        int a = 0;
        for (int k = 0; k < 5; k++) {
            for (int i = 0; i < 5; i++) tmp[i] = X[i] ^ A[k][i];
            a += det5(tmp);
        }
        if (a >= 1) cnt[1] += (uint64_t)a;
        if (a >= 2) cnt[2] += (uint64_t)(a * (a - 1) / 2);
        if (a >= 3) cnt[3] += (uint64_t)(a * (a - 1) * (a - 2) / 6);
        if (a >= 4) cnt[4] += (uint64_t)(a * (a - 1) * (a - 2) * (a - 3) / 24);
        if (a == 5) cnt[5] += 1;
    }
    long double c5 = rho_ld(5);
    M5Pt *pt = &m5_pts[n_m5_pts++];
    snprintf(pt->name, sizeof(pt->name), "%s", name);
    pt->ps[0] = 1.0L;
    pt->ps[1] = c5;
    pt->ps[2] = (long double)cnt[2] / (10.0L * (long double)trials);
    pt->ps[3] = (long double)cnt[3] / (10.0L * (long double)trials);
    pt->ps[4] = (long double)cnt[4] / (5.0L * (long double)trials);
    pt->ps[5] = (long double)cnt[5] / (long double)trials;
}

static void run_m5_moment_audit(void) {
    long double c5 = rho_ld(5);
    /* Exact indep c5 point */
    n_m5_pts = 0;
    M5Pt *p0 = &m5_pts[n_m5_pts++];
    snprintf(p0->name, sizeof(p0->name), "indep_c5");
    p0->ps[0] = 1.0L;
    for (int k = 1; k <= 5; k++) p0->ps[k] = p0->ps[k - 1] * c5;

    uint64_t rng = 0x202612173333ULL;
    const int TRIALS = 200000;
    uint8_t A[5][5];

    /* 1. r1 common-u aff3 (2-plane + 1) */
    memset(A, 0, sizeof(A));
    A[1][0] = 1; A[2][0] = 2; A[3][0] = 3; A[4][0] = 4;
    sample_m5_5tuple(A, "r1_aff3_2plane", TRIALS, &rng);

    /* 2. r1 common-u aff4 */
    memset(A, 0, sizeof(A));
    A[1][0] = 1; A[2][0] = 2; A[3][0] = 4; A[4][0] = 8;
    sample_m5_5tuple(A, "r1_aff4", TRIALS, &rng);

    /* 3. diag E11..E44 */
    memset(A, 0, sizeof(A));
    for (int k = 1; k <= 4; k++) A[k][k - 1] = (uint8_t)(1u << (k - 1));
    sample_m5_5tuple(A, "diag_E11_E44", TRIALS, &rng);

    /* 4. diag 2-plane + 1 */
    memset(A, 0, sizeof(A));
    A[1][0] = 1; A[2][1] = 2; A[3][0] = 1; A[3][1] = 2; A[4][2] = 4;
    sample_m5_5tuple(A, "diag_2plane", TRIALS, &rng);

    /* 5. Jordan nilpotent chain */
    memset(A, 0, sizeof(A));
    for (int r = 0; r < 4; r++) A[1][r] = (uint8_t)(1u << (r + 1));
    mul5(A[1], A[1], A[2]);
    mul5(A[2], A[1], A[3]);
    for (int r = 0; r < 5; r++) A[4][r] = (uint8_t)((1u << r) ^ A[1][r]);
    sample_m5_5tuple(A, "jordan_chain", TRIALS, &rng);

    /* 6. Companion F_32 field 5-tuple */
    memset(A, 0, sizeof(A));
    for (int r = 0; r < 5; r++) A[1][r] = (uint8_t)(1u << r);
    for (int r = 0; r < 4; r++) A[2][r] = (uint8_t)(1u << (r + 1));
    A[2][4] = 0x05u; /* x^5 + x^2 + 1 */
    mul5(A[2], A[2], A[3]);
    mul5(A[3], A[2], A[4]);
    sample_m5_5tuple(A, "companion_F32", TRIALS, &rng);

    /* 7. Rank-2 difference family */
    memset(A, 0, sizeof(A));
    A[1][0] = 1; A[1][1] = 2;
    A[2][1] = 2; A[2][2] = 4;
    A[3][2] = 4; A[3][3] = 8;
    A[4][3] = 8; A[4][4] = 16;
    sample_m5_5tuple(A, "rank2_chain", TRIALS, &rng);

    /* 8. 16 random 5x5 5-tuples */
    for (int r = 0; r < 16; r++) {
        memset(A, 0, sizeof(A));
        for (int k = 1; k < 5; k++) {
            uint64_t rv = xorshift64(&rng);
            for (int i = 0; i < 5; i++) A[k][i] = (uint8_t)((rv >> (5 * i)) & 31u);
        }
        char nm[40];
        snprintf(nm, sizeof(nm), "rand5x5_%02d", r);
        sample_m5_5tuple(A, nm, TRIALS, &rng);
    }

    int viol_t10_q5 = 0, viol_t12_q5 = 0, viol_t12_sh = 0;
    long double worst_t10 = -1e9L, worst_t12_sh = -1e9L;
    int worst_t10_idx = 0, worst_t12_sh_idx = 0;
    for (int i = 0; i < n_m5_pts; i++) {
        long double v10 = eval_poly_p(FF_Q5_A1, 10, m5_pts[i].ps);
        long double v12 = eval_poly_p(FF_Q5_A1, 12, m5_pts[i].ps);
        long double v12s = eval_poly_p(FF_Q5_A1_SH, 12, m5_pts[i].ps);
        if (v10 >= 0.0L) viol_t10_q5++;
        if (v12 >= 0.0L) viol_t12_q5++;
        if (v12s >= 0.0L) viol_t12_sh++;
        if (v10 > worst_t10) { worst_t10 = v10; worst_t10_idx = i; }
        if (v12s > worst_t12_sh) { worst_t12_sh = v12s; worst_t12_sh_idx = i; }
    }
    printf("M5_Q5_AUDIT n_pts=%d viol_t10_q5=%d worst_t10=%+.4Lf(%s) viol_t12_q5=%d viol_t12_sh=%d worst_t12_sh=%+.4Lf(%s)\n",
           n_m5_pts, viol_t10_q5, worst_t10, m5_pts[worst_t10_idx].name,
           viol_t12_q5, viol_t12_sh, worst_t12_sh, m5_pts[worst_t12_sh_idx].name);

    /* Exact m=5 Farkas LP for k = 2, 3, 5 on a in {1, 3, ..., t-1} at t = 8, 10, 12, 14 */
    int ks[3] = {2, 3, 5};
    int ts[4] = {8, 10, 12, 14};
    for (int ki = 0; ki < 3; ki++) {
        int kmax = ks[ki];
        for (int ti = 0; ti < 4; ti++) {
            int t = ts[ti];
            int states[16], ns = 0;
            for (int a = 1; a < t; a += 2) states[ns++] = a;
            static long double LA[MAXLP_ROWS][MAXLP_COLS];
            static long double Lb[MAXLP_ROWS];
            memset(LA, 0, sizeof(LA));
            memset(Lb, 0, sizeof(Lb));
            long double scale[6];
            scale[0] = 1.0L;
            for (int k = 1; k <= kmax; k++) scale[k] = scale[k - 1] * (long double)(t - k + 1) * c5;

            int ncols = ns + n_m5_pts;
            int nrows = kmax + 2;
            Lb[0] = 1.0L;
            Lb[1] = 1.0L;
            Lb[kmax + 1] = 1.0L;
            for (int i = 0; i < ns; i++) {
                LA[0][i] = 1.0L;
                long double ff = 1.0L;
                for (int k = 1; k <= kmax; k++) {
                    ff *= (long double)(states[i] - k + 1);
                    LA[k][i] = ff / scale[k];
                }
            }
            for (int j = 0; j < n_m5_pts; j++) {
                for (int k = 2; k <= kmax; k++) {
                    long double tf = 1.0L;
                    for (int r = 0; r < k; r++) tf *= (long double)(t - r);
                    LA[k][ns + j] = -(tf * m5_pts[j].ps[k]) / scale[k];
                }
                LA[kmax + 1][ns + j] = 1.0L;
            }
            long double ma_ind = 0.0L, ma_hull = 0.0L;
            int f_ind = lp_is_feasible_ld(nrows, ns + 1, LA, Lb, &ma_ind);
            int f_hull = lp_is_feasible_ld(nrows, ncols, LA, Lb, &ma_hull);
            printf("M5_MOMENT_LP k=%d t=%d indep_feas=%d hull_feas=%d min_art_hull=%.6Le\n",
                   kmax, t, f_ind, f_hull, ma_hull);
        }
    }
}

/* ---------------- Part 3B: Bit-Sliced 252-Bit Minor Vector Engine for m = 5 ---------------- */

typedef struct {
    uint64_t w[4]; /* 252 bits used (bits 0..251) */
} Vec252;

static uint8_t sub_masks[6][10];
static int sub_cnt[6] = {1, 5, 10, 10, 5, 1};

static void init_sub_masks(void) {
    int idx[6] = {0};
    for (int m = 0; m < 32; m++) {
        int pc = __builtin_popcount((unsigned)m);
        sub_masks[pc][idx[pc]++] = (uint8_t)m;
    }
}

static inline int det_submatrix(const uint8_t A[5], uint8_t rmask, uint8_t cmask, int k) {
    if (k == 0) return 1;
    uint8_t rows[5];
    int nr = 0;
    for (int r = 0; r < 5; r++) {
        if ((rmask >> r) & 1u) {
            /* Compress columns selected by cmask */
            uint8_t v = 0;
            int bc = 0;
            for (int c = 0; c < 5; c++) {
                if ((cmask >> c) & 1u) {
                    if ((A[r] >> c) & 1u) v |= (uint8_t)(1u << bc);
                    bc++;
                }
            }
            rows[nr++] = v;
        }
    }
    for (int c = 0; c < k; c++) {
        int piv = -1;
        for (int i = c; i < k; i++) if ((rows[i] >> c) & 1u) { piv = i; break; }
        if (piv < 0) return 0;
        if (piv != c) { uint8_t t = rows[c]; rows[c] = rows[piv]; rows[piv] = t; }
        for (int i = c + 1; i < k; i++) if ((rows[i] >> c) & 1u) rows[i] ^= rows[c];
    }
    return 1;
}

/* Minor vector of A in M_5(F_2): bit 0 = det(A) (k=5 submatrix, coeff of 1),
 * followed by all k=4 (25), k=3 (100), k=2 (100), k=1 (25), k=0 (1) minors.
 * Total = 252 bits. Witness sum_{i=1}^t v(A_i) == e_0 (only bit 0 set). */
static Vec252 minor_vec5(const uint8_t A[5]) {
    Vec252 v;
    v.w[0] = v.w[1] = v.w[2] = v.w[3] = 0;
    int bit = 0;
    for (int k = 5; k >= 0; k--) {
        int nc = sub_cnt[k];
        for (int ri = 0; ri < nc; ri++) {
            for (int ci = 0; ci < nc; ci++) {
                if (det_submatrix(A, sub_masks[k][ri], sub_masks[k][ci], k)) {
                    v.w[bit >> 6] |= (1ULL << (bit & 63));
                }
                bit++;
            }
        }
    }
    return v;
}

static inline void xor252(Vec252 *dst, const Vec252 *src) {
    dst->w[0] ^= src->w[0];
    dst->w[1] ^= src->w[1];
    dst->w[2] ^= src->w[2];
    dst->w[3] ^= src->w[3];
}

static inline int pop252(const Vec252 *v) {
    return __builtin_popcountll(v->w[0]) + __builtin_popcountll(v->w[1]) +
           __builtin_popcountll(v->w[2]) + __builtin_popcountll(v->w[3]);
}

/* Compute F_2 rank of a list of Vec252 vectors and whether e_0 (bit 0) is in their span. */
static void span_rank_and_e0(const Vec252 *vecs, int n, int *rk_out, int *e0_out) {
    Vec252 basis[252];
    int piv_bit[252];
    int rk = 0;
    for (int i = 0; i < n; i++) {
        Vec252 v = vecs[i];
        for (int b = 0; b < rk; b++) {
            int pb = piv_bit[b];
            if ((v.w[pb >> 6] >> (pb & 63)) & 1ULL) xor252(&v, &basis[b]);
        }
        int pb = -1;
        for (int w = 0; w < 4; w++) {
            if (v.w[w]) { pb = (w << 6) + __builtin_ctzll(v.w[w]); break; }
        }
        if (pb >= 0) {
            basis[rk] = v;
            piv_bit[rk] = pb;
            rk++;
        }
    }
    /* Check if e_0 (bit 0) reduces to 0 */
    Vec252 e0 = {{1ULL, 0, 0, 0}};
    for (int b = 0; b < rk; b++) {
        int pb = piv_bit[b];
        if ((e0.w[pb >> 6] >> (pb & 63)) & 1ULL) xor252(&e0, &basis[b]);
    }
    *rk_out = rk;
    *e0_out = (e0.w[0] == 0 && e0.w[1] == 0 && e0.w[2] == 0 && e0.w[3] == 0) ? 1 : 0;
}

static void verify_minor_identity(void) {
    uint64_t rng = 0xCAFEBABE1234ULL;
    for (int t = 0; t < 50; t++) {
        uint8_t X[5], A[5], XA[5];
        uint64_t r1 = xorshift64(&rng), r2 = xorshift64(&rng);
        for (int i = 0; i < 5; i++) {
            X[i] = (uint8_t)((r1 >> (5 * i)) & 31u);
            A[i] = (uint8_t)((r2 >> (5 * i)) & 31u);
            XA[i] = X[i] ^ A[i];
        }
        int lhs = det5(XA);
        /* Expand det(X + A) via complementary minors */
        int rhs = 0;
        for (int k = 0; k <= 5; k++) {
            int nc = sub_cnt[k];
            for (int ri = 0; ri < nc; ri++) {
                uint8_t rm = sub_masks[k][ri];
                uint8_t crm = (uint8_t)(31u ^ rm);
                for (int ci = 0; ci < nc; ci++) {
                    uint8_t cm = sub_masks[k][ci];
                    uint8_t ccm = (uint8_t)(31u ^ cm);
                    rhs ^= (det_submatrix(X, rm, cm, k) & det_submatrix(A, crm, ccm, 5 - k));
                }
            }
        }
        if (lhs != rhs) { fprintf(stderr, "MINOR IDENTITY FAILED!\n"); exit(1); }
    }
}

/* Subfamily 1: Cyclic/Companion algebras F_2[C] (all 6 irreducible + 4 reducible deg-5) */
static void audit_companion_algebras(void) {
    static const uint8_t polys[10] = {
        0x05, 0x09, 0x0F, 0x17, 0x1B, 0x1D, /* all 6 irreducible deg-5 over F_2 */
        0x01, 0x03, 0x07, 0x1F              /* 4 reducible deg-5 companions */
    };
    int e0_hits = 0, max_rk = 0, min_wt = 999;
    for (int pi = 0; pi < 10; pi++) {
        uint8_t C[5] = {2, 4, 8, 16, polys[pi]};
        uint8_t powC[5][5];
        memset(powC, 0, sizeof(powC));
        for (int i = 0; i < 5; i++) powC[0][i] = (uint8_t)(1u << i);
        for (int p = 1; p < 5; p++) mul5(powC[p - 1], C, powC[p]);

        Vec252 vecs[32];
        for (int mask = 0; mask < 32; mask++) {
            uint8_t M[5] = {0, 0, 0, 0, 0};
            for (int p = 0; p < 5; p++) {
                if ((mask >> p) & 1) {
                    for (int i = 0; i < 5; i++) M[i] ^= powC[p][i];
                }
            }
            vecs[mask] = minor_vec5(M);
        }
        int rk = 0, e0 = 0;
        span_rank_and_e0(vecs, 32, &rk, &e0);
        if (rk > max_rk) max_rk = rk;
        if (e0) {
            e0_hits++;
            /* Solve exact combination via augmented Gaussian elimination over 32 vectors */
            Vec252 basis[32];
            uint32_t comb[32];
            int piv_bit[32], brk = 0;
            for (int i = 0; i < 32; i++) {
                Vec252 v = vecs[i];
                uint32_t cb = (1u << i);
                for (int b = 0; b < brk; b++) {
                    int pb = piv_bit[b];
                    if ((v.w[pb >> 6] >> (pb & 63)) & 1ULL) { xor252(&v, &basis[b]); cb ^= comb[b]; }
                }
                int pb = -1;
                for (int w = 0; w < 4; w++) {
                    if (v.w[w]) { pb = (w << 6) + __builtin_ctzll(v.w[w]); break; }
                }
                if (pb >= 0) { basis[brk] = v; comb[brk] = cb; piv_bit[brk] = pb; brk++; }
            }
            Vec252 e0v = {{1ULL, 0, 0, 0}};
            uint32_t sol = 0;
            for (int b = 0; b < brk; b++) {
                int pb = piv_bit[b];
                if ((e0v.w[pb >> 6] >> (pb & 63)) & 1ULL) { xor252(&e0v, &basis[b]); sol ^= comb[b]; }
            }
            int wt = __builtin_popcount(sol);
            if (wt < min_wt) min_wt = wt;
        }
    }
    printf("M5_SUBFAMILY_COMPANION n_algebras=10 max_rank=%d e0_in_span_hits=%d min_exact_wt=%d\n",
           max_rk, e0_hits, min_wt);
}

/* Subfamily 2: Rank <= 2 difference-graph matrices (all matrices of rank <= 2 in M_5(F_2)) */
static void audit_rank_le2_subfamily(void) {
    /* Sample 600 random rank <= 2 matrices (including rank 0, 1, 2) and check minor-space span */
    uint64_t rng = 0x202612176666ULL;
    Vec252 *vecs = (Vec252 *)malloc(600 * sizeof(Vec252));
    if (!vecs) { fprintf(stderr, "OOM\n"); exit(1); }
    for (int i = 0; i < 600; i++) {
        uint8_t M[5] = {0, 0, 0, 0, 0};
        if (i > 0) {
            uint64_t rv = xorshift64(&rng);
            uint8_t u1 = (uint8_t)((rv >> 0) & 31u), v1 = (uint8_t)((rv >> 5) & 31u);
            uint8_t u2 = (uint8_t)((rv >> 10) & 31u), v2 = (uint8_t)((rv >> 15) & 31u);
            for (int r = 0; r < 5; r++) {
                if ((u1 >> r) & 1u) M[r] ^= v1;
                if (i >= 100 && ((u2 >> r) & 1u)) M[r] ^= v2;
            }
        }
        vecs[i] = minor_vec5(M);
    }
    int rk = 0, e0 = 0;
    span_rank_and_e0(vecs, 600, &rk, &e0);
    free(vecs);
    printf("M5_SUBFAMILY_RANK_LE2 samples=600 rank=%d e0_in_span=%d\n", rk, e0);
}

/* Subfamily 3: Affine shift-orbits under order-5, order-3, order-2 conjugacy actions */
static void audit_shift_orbits(void) {
    /* Order-5 cyclic permutation P5 (shifts rows/cols mod 5) */
    uint8_t P5[5] = {2, 4, 8, 16, 1};
    uint8_t P5inv[5] = {16, 1, 2, 4, 8};
    uint64_t rng = 0x202612177777ULL;
    const int NORB = 400;
    Vec252 *orb5 = (Vec252 *)malloc((size_t)NORB * sizeof(Vec252));
    if (!orb5) { fprintf(stderr, "OOM\n"); exit(1); }
    int t10_hits = 0;
    for (int o = 0; o < NORB; o++) {
        uint8_t M[5];
        uint64_t rv = xorshift64(&rng);
        for (int i = 0; i < 5; i++) M[i] = (uint8_t)((rv >> (5 * i)) & 31u);
        Vec252 sum = {{0, 0, 0, 0}};
        for (int k = 0; k < 5; k++) {
            Vec252 mv = minor_vec5(M);
            xor252(&sum, &mv);
            uint8_t tmp[5], nxt[5];
            mul5(P5, M, tmp);
            mul5(tmp, P5inv, nxt);
            memcpy(M, nxt, 5);
        }
        orb5[o] = sum;
    }
    /* Check all pairs of order-5 orbits (t = 10) */
    for (int i = 0; i < NORB; i++) {
        for (int j = i + 1; j < NORB; j++) {
            Vec252 s = orb5[i];
            xor252(&s, &orb5[j]);
            if (s.w[0] == 1ULL && s.w[1] == 0 && s.w[2] == 0 && s.w[3] == 0) t10_hits++;
        }
    }
    int rk5 = 0, e0_5 = 0;
    span_rank_and_e0(orb5, NORB, &rk5, &e0_5);
    free(orb5);

    /* Order-3 conjugacy orbit (on 2x2 block + 3x3 block with order-3 C(x^2+x+1)) */
    uint8_t P3[5] = {2, 3, 8, 12, 16}; /* 2x2 ord-3 (+) 2x2 ord-3 (+) I_1 */
    uint8_t P3inv[5];
    mul5(P3, P3, P3inv);
    Vec252 *orb3 = (Vec252 *)malloc((size_t)NORB * sizeof(Vec252));
    if (!orb3) { fprintf(stderr, "OOM\n"); exit(1); }
    for (int o = 0; o < NORB; o++) {
        uint8_t M[5];
        uint64_t rv = xorshift64(&rng);
        for (int i = 0; i < 5; i++) M[i] = (uint8_t)((rv >> (5 * i)) & 31u);
        Vec252 sum = {{0, 0, 0, 0}};
        for (int k = 0; k < 3; k++) {
            Vec252 mv = minor_vec5(M);
            xor252(&sum, &mv);
            uint8_t tmp[5], nxt[5];
            mul5(P3, M, tmp);
            mul5(tmp, P3inv, nxt);
            memcpy(M, nxt, 5);
        }
        orb3[o] = sum;
    }
    int rk3 = 0, e0_3 = 0;
    span_rank_and_e0(orb3, NORB, &rk3, &e0_3);
    free(orb3);

    printf("M5_SUBFAMILY_ORBITS ord5_rank=%d ord5_e0=%d ord5_t10_hits=%d ord3_rank=%d ord3_e0=%d\n",
           rk5, e0_5, t10_hits, rk3, e0_3);
}

/* Subfamily 4: SA-guided 252-bit minor-annihilator search at t = 10 and t = 12 */
static void run_sa_minor_search(int t_size, int restarts, int steps_per_restart, uint64_t *rng) {
    int best_ham = 999;
    int witnesses_found = 0;
    uint64_t total_evals = 0;

    for (int rs = 0; rs < restarts; rs++) {
        uint8_t A[14][5];
        Vec252 V[14];
        Vec252 syn = {{1ULL, 0, 0, 0}}; /* target e_0 */
        for (int i = 0; i < t_size; i++) {
            uint64_t rv = xorshift64(rng);
            for (int r = 0; r < 5; r++) A[i][r] = (uint8_t)((rv >> (5 * r)) & 31u);
            V[i] = minor_vec5(A[i]);
            xor252(&syn, &V[i]);
        }
        int cur_ham = pop252(&syn);
        if (cur_ham < best_ham) best_ham = cur_ham;

        double temp = 4.0;
        for (int st = 0; st < steps_per_restart; st++) {
            int idx = (int)(xorshift64(rng) % (uint64_t)t_size);
            int row = (int)(xorshift64(rng) % 5u);
            int col = (int)(xorshift64(rng) % 5u);
            uint8_t cand[5];
            memcpy(cand, A[idx], 5);
            cand[row] ^= (uint8_t)(1u << col);
            /* Occasionally flip a second bit */
            if ((xorshift64(rng) & 3u) == 0) {
                int r2 = (int)(xorshift64(rng) % 5u);
                int c2 = (int)(xorshift64(rng) % 5u);
                cand[r2] ^= (uint8_t)(1u << c2);
            }
            Vec252 nv = minor_vec5(cand);
            Vec252 nsyn = syn;
            xor252(&nsyn, &V[idx]);
            xor252(&nsyn, &nv);
            int nham = pop252(&nsyn);
            total_evals++;

            int diff = nham - cur_ham;
            int accept = 0;
            if (diff <= 0) accept = 1;
            else {
                double u = (double)(xorshift64(rng) & 0xFFFFFFu) / (double)0x1000000u;
                if (u < exp(-(double)diff / temp)) accept = 1;
            }
            if (accept) {
                memcpy(A[idx], cand, 5);
                V[idx] = nv;
                syn = nsyn;
                cur_ham = nham;
                if (cur_ham < best_ham) best_ham = cur_ham;
                if (cur_ham == 0) {
                    /* Check distinctness */
                    int distinct = 1;
                    for (int a = 0; a < t_size; a++) {
                        for (int b = a + 1; b < t_size; b++) {
                            if (memcmp(A[a], A[b], 5) == 0) distinct = 0;
                        }
                    }
                    if (distinct) witnesses_found++;
                }
            }
            if ((st & 1023) == 1023) temp *= 0.96;
            if (temp < 0.15) temp = 0.15;
        }
    }
    printf("M5_SA_SEARCH t=%d restarts=%d evals=%llu min_syndrome_hamming=%d distinct_witnesses=%d\n",
           t_size, restarts, (unsigned long long)total_evals, best_ham, witnesses_found);
}

int main(void) {
    init_sub_masks();
    verify_minor_identity();
    run_m5_moment_audit();
    audit_companion_algebras();
    audit_rank_le2_subfamily();
    audit_shift_orbits();
    uint64_t rng = 0x202612178888ULL;
    run_sa_minor_search(10, 12, 15000, &rng);
    run_sa_minor_search(12, 12, 15000, &rng);
    return 0;
}
