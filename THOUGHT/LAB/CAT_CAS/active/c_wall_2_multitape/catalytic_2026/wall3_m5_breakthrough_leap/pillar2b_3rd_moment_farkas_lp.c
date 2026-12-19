/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (M5 Breakthrough Leap)
 * CORE_TARGET: Pillar 2B -- Exact Triple-Difference-Rank P_{0,0,0}(m; D1, D2) Audit (m=3 & m->inf 3x3/4x4 Blocks), 3rd-Moment / Triple-Difference-Rank Farkas LP Breaking the t=12 Asymptotic Saturation Ceiling (Lifting Ceiling 12 -> 16 via Explicit Cubic Certificate (a-3)(a-5)(a-7) >= 0), Finite-m Audit (m=4..14), and Exact Signed Dual-Code Krawtchouk Spectrum (m=1..3)
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXM 16
#define MAXLP_ROWS 32
#define MAXLP_COLS 256

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static long double qbinom(int n, int k) {
    if (k < 0 || k > n) return 0.0L;
    if (k == 0 || k == n) return 1.0L;
    if (k > n - k) k = n - k;
    long double res = 1.0L;
    for (int i = 0; i < k; i++) {
        res *= (ldexpl(1.0L, n - i) - 1.0L) / (ldexpl(1.0L, i + 1) - 1.0L);
    }
    return res;
}

static long double exact_rank_prob(int m, int j) {
    if (j < 0 || j > m) return 0.0L;
    int r = m - j;
    long double prod = 1.0L;
    for (int i = 0; i < r; i++) prod *= (1.0L - ldexpl(1.0L, i - m));
    return qbinom(m, r) * prod * ldexpl(1.0L, -j * m);
}

static void compute_exact_P_matrix(int m, int r, long double P[MAXM + 1][MAXM + 1]) {
    long double f[MAXM + 1][MAXM + 1];
    memset(f, 0, sizeof(f));
    memset(P, 0, sizeof(long double) * (MAXM + 1) * (MAXM + 1));
    for (int a0 = 0; a0 <= m; a0++) {
        for (int a1 = 0; a1 <= m; a1++) {
            long double sum = 0.0L;
            int cmax = a0 < a1 ? a0 : a1;
            if (m - r < cmax) cmax = m - r;
            for (int c = 0; c <= cmax; c++) {
                if (a0 + a1 - c > m) continue;
                long double ways = qbinom(m - r, c) * qbinom(m - c, a0 - c) * qbinom(m - a0, a1 - c);
                int exp2 = (a0 - c) * (a1 - c) - m * (a0 + a1 - c);
                sum += ways * ldexpl(1.0L, exp2);
            }
            f[a0][a1] = sum;
        }
    }
    for (int d0 = m; d0 >= 0; d0--) {
        for (int d1 = m; d1 >= 0; d1--) {
            long double val = f[d0][d1];
            for (int e0 = d0; e0 <= m; e0++) {
                long double q0 = qbinom(e0, d0);
                for (int e1 = d1; e1 <= m; e1++) {
                    if (e0 == d0 && e1 == d1) continue;
                    val -= P[e0][e1] * q0 * qbinom(e1, d1);
                }
            }
            P[d0][d1] = val;
        }
    }
}

/* Phase-1 Simplex for A*x = b, x >= 0. Returns 1 if feasible, 0 if infeasible (with Farkas dual y). */
static int lp_is_feasible(int nrows, int ncols,
                          const double A_in[MAXLP_ROWS][MAXLP_COLS],
                          const double b_in[MAXLP_ROWS],
                          double *min_art_out, double *dual_out) {
    int total_cols = ncols + nrows;
    static double tab[MAXLP_ROWS + 1][MAXLP_COLS + MAXLP_ROWS + 1];
    int basis[MAXLP_ROWS];
    memset(tab, 0, sizeof(tab));
    for (int i = 0; i < nrows; i++) {
        double sgn = (b_in[i] < 0.0) ? -1.0 : 1.0;
        for (int j = 0; j < ncols; j++) tab[i][j] = sgn * A_in[i][j];
        tab[i][ncols + i] = 1.0;
        tab[i][total_cols] = sgn * b_in[i];
        basis[i] = ncols + i;
    }
    for (int j = 0; j < ncols; j++) {
        double s = 0.0;
        for (int i = 0; i < nrows; i++) s -= tab[i][j];
        tab[nrows][j] = s;
    }
    double obj = 0.0;
    for (int i = 0; i < nrows; i++) obj -= tab[i][total_cols];
    tab[nrows][total_cols] = obj;

    const double EPS = 1e-10;
    for (int iter = 0; iter < 50000; iter++) {
        int enter = -1;
        for (int j = 0; j < total_cols; j++) {
            if (tab[nrows][j] < -EPS) { enter = j; break; }
        }
        if (enter < 0) break;
        int leave = -1;
        double min_ratio = 1e300;
        for (int i = 0; i < nrows; i++) {
            if (tab[i][enter] > EPS) {
                double ratio = tab[i][total_cols] / tab[i][enter];
                if (leave < 0 || ratio < min_ratio - 1e-13 ||
                    (fabs(ratio - min_ratio) <= 1e-13 && basis[i] < basis[leave])) {
                    min_ratio = ratio;
                    leave = i;
                }
            }
        }
        if (leave < 0) return 0;
        double piv = tab[leave][enter];
        for (int j = 0; j <= total_cols; j++) tab[leave][j] /= piv;
        for (int i = 0; i <= nrows; i++) {
            if (i == leave) continue;
            double fac = tab[i][enter];
            if (fabs(fac) < 1e-15) continue;
            for (int j = 0; j <= total_cols; j++) tab[i][j] -= fac * tab[leave][j];
        }
        basis[leave] = enter;
    }
    double min_art = -tab[nrows][total_cols];
    if (min_art_out) *min_art_out = min_art;
    if (dual_out && min_art > 1e-7) {
        for (int i = 0; i < nrows; i++) {
            double sgn = (b_in[i] < 0.0) ? -1.0 : 1.0;
            dual_out[i] = (tab[nrows][ncols + i] - 1.0) * sgn;
        }
    }
    return (min_art <= 1e-7) ? 1 : 0;
}

/* ---------------- Part A: Exact Triple-Difference-Rank P_{0,0,0} Audit ---------------- */

static int rank_k(uint32_t a, int k) {
    uint8_t rows[4];
    uint8_t mask = (uint8_t)((1u << k) - 1u);
    for (int r = 0; r < k; r++) rows[r] = (uint8_t)((a >> (k * r)) & mask);
    int rk = 0;
    for (int c = 0; c < k; c++) {
        int piv = -1;
        for (int r = rk; r < k; r++) if ((rows[r] >> c) & 1u) { piv = r; break; }
        if (piv < 0) continue;
        uint8_t t = rows[rk]; rows[rk] = rows[piv]; rows[piv] = t;
        for (int r = rk + 1; r < k; r++) if ((rows[r] >> c) & 1u) rows[r] ^= rows[rk];
        rk++;
    }
    return rk;
}

static uint32_t mul_k(uint32_t a, uint32_t b, int k) {
    uint8_t mask = (uint8_t)((1u << k) - 1u);
    uint8_t br[4];
    for (int r = 0; r < k; r++) br[r] = (uint8_t)((b >> (k * r)) & mask);
    uint32_t res = 0;
    for (int r = 0; r < k; r++) {
        uint8_t ar = (uint8_t)((a >> (k * r)) & mask);
        uint8_t out = 0;
        for (int j = 0; j < k; j++) if ((ar >> j) & 1u) out ^= br[j];
        res |= ((uint32_t)out << (k * r));
    }
    return res;
}

static double rho_r(int r) {
    double p = 1.0;
    for (int i = 1; i <= r; i++) p *= (1.0 - ldexp(1.0, -i));
    return p;
}

static double c_inf_val(void) {
    double p = 1.0;
    for (int i = 1; i <= 60; i++) p *= (1.0 - ldexp(1.0, -i));
    return p;
}

typedef struct {
    double p2;
    double p3;
} PairP23;

static PairP23 inf_pts[128];
static int n_inf_pts = 0;

static void add_inf_pt(double p2, double p3) {
    for (int i = 0; i < n_inf_pts; i++) {
        if (fabs(inf_pts[i].p2 - p2) < 1e-11 && fabs(inf_pts[i].p3 - p3) < 1e-11) return;
    }
    if (n_inf_pts < 128) {
        inf_pts[n_inf_pts].p2 = p2;
        inf_pts[n_inf_pts].p3 = p3;
        n_inf_pts++;
    }
}

static void audit_triple_p000(void) {
    double c_inf = c_inf_val();
    uint8_t rk3[512], det3[512];
    for (uint32_t a = 0; a < 512; a++) {
        rk3[a] = (uint8_t)rank_k(a, 3);
        det3[a] = (rk3[a] == 3) ? 1 : 0;
    }

    /* 1. Exhaustive m=3 and m->inf 3x3-block audit across all 9 sorted rank triples */
    int min_m3[4][4][4], max_m3[4][4][4];
    int min_inf3[4][4][4], max_inf3[4][4][4];
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++)
            for (int c = 0; c < 4; c++) {
                min_m3[a][b][c] = 9999; max_m3[a][b][c] = -1;
                min_inf3[a][b][c] = 9999; max_inf3[a][b][c] = -1;
            }

    const uint32_t I3 = 0x111u;
    for (int r1 = 1; r1 <= 3; r1++) {
        uint32_t D1 = 0;
        for (int i = 0; i < r1; i++) D1 |= (1u << (3 * i + i));
        uint8_t ok1_inf[512];
        for (uint32_t y = 0; y < 512; y++) ok1_inf[y] = det3[I3 ^ mul_k(y, D1, 3)];

        for (uint32_t D2 = 1; D2 < 512; D2++) {
            if (D2 == D1) continue;
            int r2 = rk3[D2];
            int r3 = rk3[D1 ^ D2];
            int a = r1, b = r2, c = r3;
            if (a > b) { int t = a; a = b; b = t; }
            if (b > c) { int t = b; b = c; c = t; }
            if (a > b) { int t = a; a = b; b = t; }

            int cnt_m3 = 0, cnt_inf = 0;
            for (uint32_t x = 0; x < 512; x++) {
                if (det3[x] && det3[x ^ D1] && det3[x ^ D2]) cnt_m3++;
                if (ok1_inf[x] && det3[I3 ^ mul_k(x, D2, 3)]) cnt_inf++;
            }
            if (cnt_m3 < min_m3[a][b][c]) min_m3[a][b][c] = cnt_m3;
            if (cnt_m3 > max_m3[a][b][c]) max_m3[a][b][c] = cnt_m3;
            if (cnt_inf < min_inf3[a][b][c]) min_inf3[a][b][c] = cnt_inf;
            if (cnt_inf > max_inf3[a][b][c]) max_inf3[a][b][c] = cnt_inf;

            double avg_p00 = (rho_r(a) + rho_r(b) + rho_r(c)) / 3.0 * c_inf;
            add_inf_pt(avg_p00, ((double)cnt_inf / 512.0) * c_inf);
        }
    }

    for (int a = 1; a <= 3; a++) {
        for (int b = a; b <= 3; b++) {
            for (int c = b; c <= 3; c++) {
                if (max_inf3[a][b][c] < 0) continue;
                double avg_p00 = (rho_r(a) + rho_r(b) + rho_r(c)) / 3.0 * c_inf;
                double p000_max = ((double)max_inf3[a][b][c] / 512.0) * c_inf;
                printf("TRIPLE_3X3 ranks=(%d,%d,%d) m3_cnt=[%d,%d]/512 inf_cnt=[%d,%d]/512 min_diff=%.6f\n",
                       a, b, c, min_m3[a][b][c], max_m3[a][b][c],
                       min_inf3[a][b][c], max_inf3[a][b][c], avg_p00 - p000_max);
            }
        }
    }

    /* Add infinite-rank / mixed infinite-rank limit points */
    add_inf_pt(c_inf * c_inf, c_inf * c_inf * c_inf);
    add_inf_pt((0.5 + 2.0 * c_inf) / 3.0 * c_inf, 0.5 * c_inf * c_inf);
    add_inf_pt((0.375 + 2.0 * c_inf) / 3.0 * c_inf, 0.375 * c_inf * c_inf);
    add_inf_pt((rho_r(3) + 2.0 * c_inf) / 3.0 * c_inf, rho_r(3) * c_inf * c_inf);

    /* 2. Structured + sampled 4x4-block m->inf audit (65,536 matrices) */
    uint8_t *rk4 = (uint8_t *)malloc(65536);
    uint8_t *det4 = (uint8_t *)malloc(65536);
    uint32_t *ok1_list = (uint32_t *)malloc(65536 * sizeof(uint32_t));
    if (!rk4 || !det4 || !ok1_list) { fprintf(stderr, "OOM\n"); exit(1); }
    for (uint32_t a = 0; a < 65536; a++) {
        rk4[a] = (uint8_t)rank_k(a, 4);
        det4[a] = (rk4[a] == 4) ? 1 : 0;
    }
    const uint32_t I4 = 0x8421u;
    uint64_t rng = 0x202612174444ULL;
    double min_diff14 = 1e9, min_diff12 = 1e9;
    int min_r14[3] = {0, 0, 0}, min_r12[3] = {0, 0, 0};

    for (int r1 = 1; r1 <= 4; r1++) {
        uint32_t D1 = 0;
        for (int i = 0; i < r1; i++) D1 |= (1u << (4 * i + i));
        int n_ok1 = 0;
        for (uint32_t y = 0; y < 65536; y++) {
            if (det4[I4 ^ mul_k(y, D1, 4)]) ok1_list[n_ok1++] = y;
        }
        uint32_t cands[48];
        int nc = 0;
        cands[nc++] = 1u;
        cands[nc++] = (1u << 5);
        cands[nc++] = (1u << 1);
        cands[nc++] = 1u | (1u << 5);
        cands[nc++] = (1u << 5) | (1u << 10);
        cands[nc++] = 1u | (1u << 5) | (1u << 10);
        cands[nc++] = I4;
        cands[nc++] = (1u << 1) | (1u << 6) | (1u << 11);
        while (nc < 48) cands[nc++] = (uint32_t)(xorshift64(&rng) & 0xFFFFu);

        for (int ci = 0; ci < nc; ci++) {
            uint32_t D2 = cands[ci];
            if (D2 == 0 || D2 == D1) continue;
            int r2 = rk4[D2], r3 = rk4[D1 ^ D2];
            int cnt = 0;
            for (int k = 0; k < n_ok1; k++) {
                if (det4[I4 ^ mul_k(ok1_list[k], D2, 4)]) cnt++;
            }
            double p000 = ((double)cnt / 65536.0) * c_inf;
            double avg_p00 = (rho_r(r1) + rho_r(r2) + rho_r(r3)) / 3.0 * c_inf;
            double d14 = avg_p00 - p000;
            double d12 = 12.0 * avg_p00 - 10.0 * p000;
            if (d14 < min_diff14) { min_diff14 = d14; min_r14[0] = r1; min_r14[1] = r2; min_r14[2] = r3; }
            if (d12 < min_diff12) { min_diff12 = d12; min_r12[0] = r1; min_r12[1] = r2; min_r12[2] = r3; }
            add_inf_pt(avg_p00, p000);
        }
    }
    free(rk4); free(det4); free(ok1_list);
    printf("TRIPLE_4X4_INF min_diff14=%.6f ranks=(%d,%d,%d) thresh14=%.6f min_diff12=%.6f ranks=(%d,%d,%d) thresh12=%.6f ind_diff14=%.6f\n",
           min_diff14, min_r14[0], min_r14[1], min_r14[2], (57.0 * 14.0 * c_inf - 105.0) / 2184.0,
           min_diff12, min_r12[0], min_r12[1], min_r12[2], (57.0 * 12.0 * c_inf - 105.0) / 132.0,
           c_inf * c_inf - c_inf * c_inf * c_inf);
}

/* ---------------- Part B: 3rd-Moment Farkas LP (m -> inf & Finite m=4..14) ---------------- */

static void run_3rd_moment_farkas_lp(void) {
    double c_inf = c_inf_val();
    int t_inf[4] = {10, 12, 14, 16};
    for (int ti = 0; ti < 4; ti++) {
        int t = t_inf[ti];
        int states[16], ns = 0;
        for (int a = 3; a < t; a += 2) states[ns++] = a;

        static double A[MAXLP_ROWS][MAXLP_COLS];
        static double b[MAXLP_ROWS];
        memset(A, 0, sizeof(A));
        memset(b, 0, sizeof(b));
        int ncols = ns + n_inf_pts;
        b[0] = 1.0;
        b[1] = (double)t * c_inf;
        b[2] = 0.0;
        b[3] = 0.0;
        b[4] = 1.0;
        for (int i = 0; i < ns; i++) {
            double a = (double)states[i];
            A[0][i] = 1.0;
            A[1][i] = a;
            A[2][i] = a * (a - 1.0);
            A[3][i] = a * (a - 1.0) * (a - 2.0);
        }
        for (int j = 0; j < n_inf_pts; j++) {
            A[2][ns + j] = -(double)(t * (t - 1)) * inf_pts[j].p2;
            A[3][ns + j] = -(double)(t * (t - 1) * (t - 2)) * inf_pts[j].p3;
            A[4][ns + j] = 1.0;
        }
        double min_art = 0.0, y[MAXLP_ROWS];
        memset(y, 0, sizeof(y));
        int feas = lp_is_feasible(5, ncols, A, b, &min_art, y);
        printf("INF_3RD_MOMENT_LP t=%d feas=%d min_art=%.6f", t, feas, min_art);
        if (!feas) {
            printf(" dual=(%.6f,%.6f,%.6f,%.6f,%.6f)", y[0], y[1], y[2], y[3], y[4]);
        }
        printf("\n");
    }

    /* Finite-m audit comparing 2nd-moment LP vs 3rd-moment (diff_lb) LP */
    int cases[8][2] = {{4, 6}, {5, 8}, {6, 10}, {9, 12}, {12, 12}, {14, 12}, {14, 14}, {14, 16}};
    for (int ci = 0; ci < 8; ci++) {
        int m = cases[ci][0], t = cases[ci][1];
        double pm = (double)exact_rank_prob(m, 0);
        double pm1 = (double)exact_rank_prob(m, 1);
        long double P_all[MAXM + 1][MAXM + 1][MAXM + 1];
        for (int r = 1; r <= m; r++) compute_exact_P_matrix(m, r, P_all[r]);

        int sa[256], sb[256], ns = 0;
        for (int a = 1; a <= t; a += 2) {
            int bmin = (a == 1) ? m : 0;
            for (int b = bmin; b <= t - a; b++) {
                if (ns < 220) { sa[ns] = a; sb[ns] = b; ns++; }
            }
        }
        static double A[MAXLP_ROWS][MAXLP_COLS];
        static double rhs[MAXLP_ROWS];
        memset(A, 0, sizeof(A));
        memset(rhs, 0, sizeof(rhs));
        rhs[0] = 1.0; rhs[1] = t * pm; rhs[2] = t * pm1;
        rhs[6] = (double)(t * (t - 1)) / 2.0;
        for (int i = 0; i < ns; i++) {
            double a = (double)sa[i], b = (double)sb[i];
            A[0][i] = 1.0; A[1][i] = a; A[2][i] = b;
            A[3][i] = a * (a - 1.0); A[4][i] = a * b; A[5][i] = b * (b - 1.0);
        }
        for (int r = 1; r <= m; r++) {
            A[3][ns + r - 1] = -2.0 * (double)P_all[r][0][0];
            A[4][ns + r - 1] = -2.0 * (double)P_all[r][0][1];
            A[5][ns + r - 1] = -2.0 * (double)P_all[r][1][1];
            A[6][ns + r - 1] = 1.0;
        }
        double art2 = 0.0;
        int feas2 = lp_is_feasible(7, ns + m, A, rhs, &art2, NULL);

        /* Add 3rd-moment diff constraint: E[a(a-1)(a-2)] - (t-2)*E[a(a-1)] + slack = -t(t-1)(t-2)*diff_lb */
        double diff_lb = (double)P_all[m][0][0] - pm * pm * pm;
        for (int i = 0; i < ns; i++) {
            double a = (double)sa[i];
            A[7][i] = a * (a - 1.0) * (a - 2.0) - (double)(t - 2) * a * (a - 1.0);
        }
        A[7][ns + m] = 1.0;
        rhs[7] = -(double)(t * (t - 1) * (t - 2)) * diff_lb;
        double art3 = 0.0;
        int feas3 = lp_is_feasible(8, ns + m + 1, A, rhs, &art3, NULL);
        printf("FINITE_M_LP m=%d t=%d feas2=%d feas3=%d art3=%.6f\n", m, t, feas2, feas3, art3);
    }
}

/* ---------------- Part C: Exact Signed Dual-Code Krawtchouk Audit (m=1,2,3) ---------------- */

static uint8_t minor_det_small(int m, uint32_t a, int k, const int *rows, const int *cols) {
    if (k == 0) return 1;
    uint32_t sub = 0;
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++)
            if ((a >> (m * rows[i] + cols[j])) & 1u) sub |= (1u << (k * i + j));
    return (rank_k(sub, k) == k) ? 1 : 0;
}

static void gen_combos(int m, int k, int start, int depth, int *cur, int out[][6], int *cnt) {
    if (depth == k) {
        for (int i = 0; i < k; i++) out[*cnt][i] = cur[i];
        (*cnt)++;
        return;
    }
    for (int i = start; i <= m - (k - depth); i++) {
        cur[depth] = i;
        gen_combos(m, k, i + 1, depth + 1, cur, out, cnt);
    }
}

static void audit_signed_dual_krawtchouk(int m) {
    int N = 1 << (m * m);
    int nw = (N + 63) / 64;
    int K = (m == 1) ? 2 : ((m == 2) ? 6 : 20);
    uint64_t basis[20][8];
    memset(basis, 0, sizeof(basis));
    int bi = 0;
    for (int k = 0; k <= m; k++) {
        int rc[20][6], cc[20][6], cur[6], nr = 0, nc = 0;
        gen_combos(m, k, 0, 0, cur, rc, &nr);
        gen_combos(m, k, 0, 0, cur, cc, &nc);
        for (int ri = 0; ri < nr; ri++) {
            for (int ci = 0; ci < nc; ci++) {
                for (int a = 0; a < N; a++) {
                    if (minor_det_small(m, (uint32_t)a, k, rc[ri], cc[ci]))
                        basis[bi][a >> 6] |= (1ULL << (a & 63));
                }
                bi++;
            }
        }
    }
    uint32_t *A0 = (uint32_t *)calloc((size_t)(N + 1), sizeof(uint32_t));
    uint32_t *A1 = (uint32_t *)calloc((size_t)(N + 1), sizeof(uint32_t));
    uint64_t cur_v[8];
    memset(cur_v, 0, sizeof(cur_v));
    uint32_t half = 1u << (K - 1);
    for (uint32_t step = 0; step < half; step++) {
        if (step > 0) {
            int bit = __builtin_ctz(step);
            for (int w = 0; w < nw; w++) cur_v[w] ^= basis[bit][w];
        }
        int w0 = 0, w1 = 0;
        for (int w = 0; w < nw; w++) {
            w0 += __builtin_popcountll(cur_v[w]);
            w1 += __builtin_popcountll(cur_v[w] ^ basis[K - 1][w]);
        }
        A0[w0]++;
        A1[w1]++;
    }
    printf("SIGNED_DUAL_SPECTRUM m=%d N=%d K=%d:", m, N, K);
    for (int j = 0; j <= N; j++) {
        long long d = (long long)A0[j] - (long long)A1[j];
        if (d != 0) printf(" %d:%lld", j, d);
    }
    printf("\n");
    free(A0); free(A1);
}

int main(void) {
    clock_t t0 = clock();
    audit_triple_p000();
    run_3rd_moment_farkas_lp();
    audit_signed_dual_krawtchouk(1);
    audit_signed_dual_krawtchouk(2);
    audit_signed_dual_krawtchouk(3);
    printf("PILLAR2B_DONE elapsed=%.2fs\n", (double)(clock() - t0) / (double)CLOCKS_PER_SEC);
    return 0;
}
