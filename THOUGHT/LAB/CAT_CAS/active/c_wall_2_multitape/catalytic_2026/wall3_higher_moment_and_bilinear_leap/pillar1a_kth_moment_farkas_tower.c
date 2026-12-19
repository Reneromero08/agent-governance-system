/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Higher-Moment Farkas Tower & Non-Associative/Bilinear Leap)
 * CORE_TARGET: Pillar 1A -- Exact k-th Moment Farkas LP Tower (k = 2..10) under Independent Binomial(t, c_inf) Moments and Bounded k-Tuple Correlation Margins, Explicit Odd-Root Product Certificate Q_k(a) = prod_{j=1}^k (a - (2j+1)), and Closed-Form Saddle-Point Asymptotic Growth Law t_min(k) = Theta(k)
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_K 16
#define MAX_T 120
#define MAX_ROWS 48
#define MAX_COLS 160

static long double c_inf_ld(void) {
    long double p = 1.0L;
    for (int j = 1; j <= 80; j++) {
        p *= (1.0L - ldexpl(1.0L, -j));
    }
    return p;
}

/* Compute Binomial(t, p) probabilities w[0..t] and orthonormal Krawtchouk basis P[0..k][0..t]. */
static void build_krawtchouk(int t, int k, long double p,
                             long double w[MAX_T + 1],
                             long double P[MAX_K + 1][MAX_T + 1]) {
    long double om = 1.0L - p;
    w[0] = powl(om, (long double)t);
    long double ratio = p / om;
    for (int y = 0; y < t; y++) {
        w[y + 1] = w[y] * (long double)(t - y) / (long double)(y + 1) * ratio;
    }
    for (int y = 0; y <= t; y++) {
        P[0][y] = 1.0L;
    }
    long double mu = (long double)t * p;
    for (int r = 1; r <= k; r++) {
        long double v[MAX_T + 1];
        for (int y = 0; y <= t; y++) {
            v[y] = ((long double)y - mu) * P[r - 1][y];
        }
        /* Two passes of Modified Gram-Schmidt for full long-double orthogonality */
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j < r; j++) {
                long double dot = 0.0L;
                for (int y = 0; y <= t; y++) dot += w[y] * v[y] * P[j][y];
                for (int y = 0; y <= t; y++) v[y] -= dot * P[j][y];
            }
        }
        long double nrm2 = 0.0L;
        for (int y = 0; y <= t; y++) nrm2 += w[y] * v[y] * v[y];
        long double nrm = sqrtl(nrm2);
        for (int y = 0; y <= t; y++) P[r][y] = v[y] / nrm;
    }
}

/* Extended-precision Phase-1 Simplex for A*x = b, x >= 0.
 * Returns 1 if feasible, 0 if infeasible (populates min_art and Farkas dual y). */
static int lp_is_feasible_ld(int nrows, int ncols,
                             const long double A_in[MAX_ROWS][MAX_COLS],
                             const long double b_in[MAX_ROWS],
                             long double *min_art_out,
                             long double *dual_out) {
    int total_cols = ncols + nrows;
    static long double tab[MAX_ROWS + 1][MAX_COLS + MAX_ROWS + 1];
    int basis[MAX_ROWS];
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
    for (int iter = 0; iter < 80000; iter++) {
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

/* Exact independent Binomial(t, c_inf) k-th moment LP in Krawtchouk basis. */
static int test_indep_kth_lp(int t, int k, long double c_inf,
                             long double *min_art_out,
                             long double dual_kraw[MAX_K + 1]) {
    int states[MAX_T], ns = 0;
    for (int a = 3; a < t; a += 2) states[ns++] = a;
    if (ns == 0) {
        if (min_art_out) *min_art_out = 1.0L;
        return 0;
    }
    static long double w[MAX_T + 1];
    static long double P[MAX_K + 1][MAX_T + 1];
    build_krawtchouk(t, k, c_inf, w, P);

    static long double A[MAX_ROWS][MAX_COLS];
    static long double b[MAX_ROWS];
    memset(A, 0, sizeof(A));
    memset(b, 0, sizeof(b));
    for (int r = 0; r <= k; r++) {
        for (int i = 0; i < ns; i++) {
            A[r][i] = P[r][states[i]];
        }
        b[r] = (r == 0) ? 1.0L : 0.0L;
    }
    long double y[MAX_ROWS];
    memset(y, 0, sizeof(y));
    int feas = lp_is_feasible_ld(k + 1, ns, A, b, min_art_out, y);
    if (!feas && dual_kraw) {
        for (int r = 0; r <= k; r++) dual_kraw[r] = y[r];
    }
    return feas;
}

/* Bounded k-tuple correlation margin LP:
 * Exact r=0 (sum p_a = 1) and r=1 (E[a] = t*c_inf).
 * For r = 2..k: (1 - eps_r) * (t)_r * c_inf^r <= E[(a)_r] <= (1 + eps_r) * (t)_r * c_inf^r,
 * where eps_r = delta * (r - 1) (or flat relative band delta per moment).
 * Implemented in normalized falling-factorial ratio coordinates: E[(a)_r]/((t)_r c_inf^r) in [1-band, 1+band]. */
static int test_bounded_margin_lp(int t, int k, long double c_inf, long double delta) {
    int states[MAX_T], ns = 0;
    for (int a = 3; a < t; a += 2) states[ns++] = a;
    if (ns == 0) return 0;

    static long double A[MAX_ROWS][MAX_COLS];
    static long double b[MAX_ROWS];
    memset(A, 0, sizeof(A));
    memset(b, 0, sizeof(b));

    /* Row 0: sum p_a = 1 */
    /* Row 1: sum p_a * (a / (t*c_inf)) = 1 */
    for (int i = 0; i < ns; i++) {
        A[0][i] = 1.0L;
        A[1][i] = (long double)states[i] / ((long double)t * c_inf);
    }
    b[0] = 1.0L;
    b[1] = 1.0L;

    /* For r = 2..k: two inequality rows with slack variables:
     *   E[(a)_r]/mu_r + s_hi = 1 + band_r
     *   E[(a)_r]/mu_r - s_lo = 1 - band_r */
    int nrows = 2 + 2 * (k - 1);
    int ncols = ns + 2 * (k - 1);
    if (nrows > MAX_ROWS || ncols > MAX_COLS) return -1;

    for (int r = 2; r <= k; r++) {
        long double mu_r = 1.0L;
        for (int j = 0; j < r; j++) mu_r *= (long double)(t - j) * c_inf;
        /* Multiplicative correlation band: P_{0^r} in [(1-delta)^r, (1+delta)^r] * c_inf^r */
        long double lo_fac = powl(1.0L - delta, (long double)r);
        long double hi_fac = powl(1.0L + delta, (long double)r);
        int row_hi = 2 + 2 * (r - 2);
        int row_lo = row_hi + 1;
        int col_hi = ns + 2 * (r - 2);
        int col_lo = col_hi + 1;
        for (int i = 0; i < ns; i++) {
            long double ff = 1.0L;
            for (int j = 0; j < r; j++) ff *= (long double)(states[i] - j);
            long double val = ff / mu_r;
            A[row_hi][i] = val;
            A[row_lo][i] = val;
        }
        A[row_hi][col_hi] = 1.0L;
        b[row_hi] = hi_fac;
        A[row_lo][col_lo] = -1.0L;
        b[row_lo] = lo_fac;
    }
    return lp_is_feasible_ld(nrows, ncols, A, b, NULL, NULL);
}

/* Exact expectation of Q_k(Y) = prod_{j=1}^k (Y - (2j+1)) for Y ~ Bin(t, c_inf) in long double. */
static long double eval_Qk_binomial(int k, int t, long double c_inf) {
    long double om = 1.0L - c_inf;
    long double prob = powl(om, (long double)t);
    long double ratio = c_inf / om;
    long double total = 0.0L;
    for (int y = 0; y <= t; y++) {
        long double prod = 1.0L;
        for (int j = 1; j <= k; j++) prod *= (long double)(y - (2 * j + 1));
        total += prob * prod;
        if (y < t) prob *= (long double)(t - y) / (long double)(y + 1) * ratio;
    }
    return total;
}

/* Closed-form saddle-point asymptotic slope alpha_Q for Q_k(a) = prod_{j=1}^k (a - (2j+1)). */
static long double solve_saddle_alpha_Q(long double c) {
    long double r = c / (1.0L - c);
    long double lo = 2.01L, hi = 10.0L;
    for (int it = 0; it < 120; it++) {
        long double alpha = 0.5L * (lo + hi);
        long double F_neg = alpha * logl(1.0L - c) + logl(2.0L) - 1.0L;
        long double A = 1.0L - r * r;
        long double B = 2.0L * alpha * r * r - 2.0L;
        long double C = -alpha * alpha * r * r;
        long double u = (-B + sqrtl(B * B - 4.0L * A * C)) / (2.0L * A);
        long double F_pos = alpha * logl(alpha) - u * logl(u) - (alpha - u) * logl(alpha - u)
                          + u * logl(c) + (alpha - u) * logl(1.0L - c)
                          + 0.5L * (u * logl(u) - (u - 2.0L) * logl(u - 2.0L) - 2.0L);
        if (F_pos - F_neg < 0.0L) lo = alpha;
        else hi = alpha;
    }
    return 0.5L * (lo + hi);
}

int main(void) {
    long double c_inf = c_inf_ld();
    printf("C_INF=%.15Lf\n", c_inf);

    /* 1. Exact k-th Moment Farkas LP Tower (k = 2..10), independent Binomial(t, c_inf) moments */
    for (int k = 2; k <= 10; k++) {
        int t_min = -1;
        long double last_art = 0.0L;
        long double dual_kraw[MAX_K + 1];
        memset(dual_kraw, 0, sizeof(dual_kraw));
        for (int t = 6; t <= 60; t += 2) {
            long double art = 0.0L;
            long double dtmp[MAX_K + 1];
            int feas = test_indep_kth_lp(t, k, c_inf, &art, dtmp);
            if (feas) {
                t_min = t;
                break;
            }
            last_art = art;
            memcpy(dual_kraw, dtmp, sizeof(dtmp));
        }
        int t_infeas = t_min - 2;
        int k_odd = (k % 2 == 1) ? k : (k - 1);
        long double eq_infeas = eval_Qk_binomial(k_odd, t_infeas, c_inf);
        long double eq_feas = eval_Qk_binomial(k_odd, t_min, c_inf);
        printf("INDEP_TOWER k=%d t_infeas=%d t_min=%d min_art=%.6Le Qk_odd=%d E_Qk_infeas=%.6Le E_Qk_feas=%.6Le ratio=%.6Lf\n",
               k, t_infeas, t_min, last_art, k_odd, eq_infeas, eq_feas,
               (long double)t_min / (long double)k);
    }

    /* 2. Bounded k-tuple correlation margin tower: P_{0^r} in [(1-delta)^r, (1+delta)^r] * c_inf^r */
    long double deltas[4] = {0.001L, 0.005L, 0.01L, 0.02L};
    for (int di = 0; di < 4; di++) {
        long double delta = deltas[di];
        printf("BOUNDED_TOWER delta=%.4Lf", delta);
        for (int k = 2; k <= 10; k++) {
            int t_min = -1;
            for (int t = 6; t <= 60; t += 2) {
                int feas = test_bounded_margin_lp(t, k, c_inf, delta);
                if (feas == 1) {
                    t_min = t;
                    break;
                }
            }
            printf(" k%d=%d", k, t_min);
        }
        printf("\n");
    }

    /* 3. Asymptotic growth law audit for odd k = 1..31 */
    long double alpha_Q = solve_saddle_alpha_Q(c_inf);
    long double alpha_cont = 1.0L / (2.0L * c_inf);
    printf("ASYMPTOTIC_SLOPES alpha_Q=%.10Lf alpha_cont=%.10Lf inv_c_inf=%.10Lf alpha_Q_times_c=%.10Lf\n",
           alpha_Q, alpha_cont, 1.0L / c_inf, alpha_Q * c_inf);

    for (int k = 1; k <= 31; k += 2) {
        int t_q = -1;
        for (int t = 2 * k + 2; t <= 120; t += 2) {
            if (eval_Qk_binomial(k, t, c_inf) >= 0.0L) {
                t_q = t;
                break;
            }
        }
        printf("ODD_QK_GROWTH k=%d t_Q=%d t_Q_over_k=%.6Lf\n",
               k, t_q, (long double)t_q / (long double)k);
    }
    return 0;
}
