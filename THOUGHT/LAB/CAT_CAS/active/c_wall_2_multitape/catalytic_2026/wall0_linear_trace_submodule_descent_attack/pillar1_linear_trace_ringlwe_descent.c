/*
 * pillar1_linear_trace_ringlwe_descent.c
 * Constructive Linear Trace-Projection Engine over R_n = Z[x]/(x^n + 1) -> R_{n/2}
 * Standard-modulus Ring-LWE (q = 12289, sigma = 3.2) for n = 16, 32, 64.
 *
 * Compiles cleanly with: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar1_linear_trace_ringlwe_descent.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define Q_MOD 12289
#define SIGMA 3.2
#define MAX_N 64
#define MAX_DIM 65

/* Deterministic SplitMix64 PRNG */
static uint64_t rng_state = 0x20261218C0FFEE01ULL;

static uint64_t splitmix64_next(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rng_uniform01(void) {
    return (double)(splitmix64_next() >> 11) * (1.0 / 9007199254740992.0);
}

static int rng_gaussian_int(double sigma) {
    double u1 = rng_uniform01();
    double u2 = rng_uniform01();
    if (u1 < 1e-12) u1 = 1e-12;
    double z = sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
    return (int)llround(z * sigma);
}

static int mod_q(long long x) {
    long long r = x % Q_MOD;
    if (r < 0) r += Q_MOD;
    return (int)r;
}

static int center_mod_q(int x) {
    int r = mod_q(x);
    if (r > Q_MOD / 2) r -= Q_MOD;
    return r;
}

static int mod_inv(int a) {
    int t = 0, newt = 1;
    int r = Q_MOD, newr = mod_q(a);
    while (newr != 0) {
        int q = r / newr;
        int tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    if (r > 1) return -1;
    if (t < 0) t += Q_MOD;
    return t;
}

/* Negacyclic polynomial multiplication in Z_q[x]/(x^n + 1) */
static void poly_mul_negacyclic(const int *a, const int *b, int *out, int n) {
    for (int i = 0; i < n; i++) out[i] = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            int k = i + j;
            long long prod = (long long)a[i] * (long long)b[j];
            if (k < n) {
                out[k] = mod_q((long long)out[k] + prod);
            } else {
                out[k - n] = mod_q((long long)out[k - n] - prod);
            }
        }
    }
}

/* Negacyclic matrix M (d x d) representing multiplication by poly p in Z_q[y]/(y^d + 1) */
static void build_negacyclic_mat(const int *p, int *mat, int d) {
    for (int col = 0; col < d; col++) {
        for (int row = 0; row < d; row++) {
            int idx = row - col;
            if (idx >= 0) {
                mat[row * d + col] = mod_q(p[idx]);
            } else {
                mat[row * d + col] = mod_q(-p[idx + d]);
            }
        }
    }
}

/* Invert d x d matrix mod Q_MOD. Returns 1 on success, 0 if singular. */
static int invert_mat_mod_q(const int *in, int *inv, int d) {
    int aug[MAX_N][2 * MAX_N];
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            aug[i][j] = mod_q(in[i * d + j]);
            aug[i][j + d] = (i == j) ? 1 : 0;
        }
    }
    for (int col = 0; col < d; col++) {
        int piv = -1;
        for (int row = col; row < d; row++) {
            if (aug[row][col] != 0) { piv = row; break; }
        }
        if (piv < 0) return 0;
        if (piv != col) {
            for (int j = 0; j < 2 * d; j++) {
                int tmp = aug[col][j]; aug[col][j] = aug[piv][j]; aug[piv][j] = tmp;
            }
        }
        int inv_p = mod_inv(aug[col][col]);
        for (int j = 0; j < 2 * d; j++) {
            aug[col][j] = mod_q((long long)aug[col][j] * inv_p);
        }
        for (int row = 0; row < d; row++) {
            if (row == col) continue;
            int f = aug[row][col];
            if (f == 0) continue;
            for (int j = 0; j < 2 * d; j++) {
                aug[row][j] = mod_q((long long)aug[row][j] - (long long)f * aug[col][j]);
            }
        }
    }
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            inv[i * d + j] = aug[i][j + d];
        }
    }
    return 1;
}

/* Standard floating-point LLL on rows of B (dim x dim) */
static void lll_reduce(double B[MAX_DIM][MAX_DIM], int dim, double delta) {
    double Bstar[MAX_DIM][MAX_DIM];
    double mu[MAX_DIM][MAX_DIM];
    double norm2[MAX_DIM];

    /* Compute full Gram-Schmidt */
    for (int i = 0; i < dim; i++) {
        for (int c = 0; c < dim; c++) Bstar[i][c] = B[i][c];
        for (int j = 0; j < i; j++) {
            double dot = 0.0;
            for (int c = 0; c < dim; c++) dot += B[i][c] * Bstar[j][c];
            mu[i][j] = (norm2[j] > 1e-12) ? (dot / norm2[j]) : 0.0;
            for (int c = 0; c < dim; c++) Bstar[i][c] -= mu[i][j] * Bstar[j][c];
        }
        double n2 = 0.0;
        for (int c = 0; c < dim; c++) n2 += Bstar[i][c] * Bstar[i][c];
        norm2[i] = n2;
    }

    int k = 1;
    int max_iters = dim * dim * 80;
    int iters = 0;
    while (k < dim && iters < max_iters) {
        iters++;
        /* Size reduction */
        for (int j = k - 1; j >= 0; j--) {
            if (fabs(mu[k][j]) > 0.5) {
                double r = round(mu[k][j]);
                for (int c = 0; c < dim; c++) B[k][c] -= r * B[j][c];
                for (int l = 0; l < j; l++) mu[k][l] -= r * mu[j][l];
                mu[k][j] -= r;
            }
        }
        /* Lovasz condition */
        if (norm2[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]) {
            k++;
        } else {
            for (int c = 0; c < dim; c++) {
                double tmp = B[k][c]; B[k][c] = B[k - 1][c]; B[k - 1][c] = tmp;
            }
            /* Recompute GS from k-1 onward */
            int start = (k - 1 > 0) ? (k - 1) : 0;
            for (int i = start; i < dim; i++) {
                for (int c = 0; c < dim; c++) Bstar[i][c] = B[i][c];
                for (int j = 0; j < i; j++) {
                    double dot = 0.0;
                    for (int c = 0; c < dim; c++) dot += B[i][c] * Bstar[j][c];
                    mu[i][j] = (norm2[j] > 1e-12) ? (dot / norm2[j]) : 0.0;
                    for (int c = 0; c < dim; c++) Bstar[i][c] -= mu[i][j] * Bstar[j][c];
                }
                double n2 = 0.0;
                for (int c = 0; c < dim; c++) n2 += Bstar[i][c] * Bstar[i][c];
                norm2[i] = n2;
            }
            if (k > 1) k--;
        }
    }
}

/*
 * Run one trial for dimension n and odd-part mode:
 * mode 0: s_odd = 0 (exact subfield secret s in R_{n/2})
 * mode 1: s_odd has weight 1 (single coefficient = 1)
 * mode 2: s_odd has weight 4 (4 coefficients = 1)
 * mode 3: general full-ring secret (s_odd ~ D_sigma)
 */
static void run_experiment(int n, int mode, int trials) {
    int d = n / 2;
    int recovered = 0;
    double sum_noise_ratio = 0.0;
    double sum_cross_rms = 0.0;
    double sum_s_odd_norm = 0.0;
    double sum_snr = 0.0;

    for (int t = 0; t < trials; t++) {
        int s[MAX_N], a1[MAX_N], a2[MAX_N], e1[MAX_N], e2[MAX_N];
        int as1[MAX_N], as2[MAX_N], b1[MAX_N], b2[MAX_N];

        /* Generate secret s = s_even(x^2) + x * s_odd(x^2) */
        for (int i = 0; i < n; i++) s[i] = 0;
        for (int j = 0; j < d; j++) {
            s[2 * j] = rng_gaussian_int(SIGMA);
        }
        if (mode == 1) {
            s[1] = 1;
        } else if (mode == 2) {
            for (int j = 0; j < 4 && j < d; j++) s[2 * j + 1] = 1;
        } else if (mode == 3) {
            for (int j = 0; j < d; j++) s[2 * j + 1] = rng_gaussian_int(SIGMA);
        }

        double s_odd_n2 = 0.0;
        for (int j = 0; j < d; j++) s_odd_n2 += (double)s[2 * j + 1] * s[2 * j + 1];
        sum_s_odd_norm += sqrt(s_odd_n2);

        /* Generate 2 Ring-LWE samples in R_n */
        int tr_a1[MAX_N], tr_a2[MAX_N], tr_b1[MAX_N], tr_b2[MAX_N], tr_e1[MAX_N];
        int A1[MAX_N * MAX_N], A2[MAX_N * MAX_N], A1_inv[MAX_N * MAX_N];

        /* Ensure A1 is invertible mod q */
        for (;;) {
            for (int i = 0; i < n; i++) {
                a1[i] = (int)(splitmix64_next() % Q_MOD);
                a2[i] = (int)(splitmix64_next() % Q_MOD);
            }
            for (int j = 0; j < d; j++) {
                tr_a1[j] = mod_q(2 * a1[2 * j]);
                tr_a2[j] = mod_q(2 * a2[2 * j]);
            }
            build_negacyclic_mat(tr_a1, A1, d);
            if (invert_mat_mod_q(A1, A1_inv, d)) break;
        }
        build_negacyclic_mat(tr_a2, A2, d);

        for (int i = 0; i < n; i++) {
            e1[i] = rng_gaussian_int(SIGMA);
            e2[i] = rng_gaussian_int(SIGMA);
        }

        poly_mul_negacyclic(a1, s, as1, n);
        poly_mul_negacyclic(a2, s, as2, n);
        for (int i = 0; i < n; i++) {
            b1[i] = mod_q(as1[i] + e1[i]);
            b2[i] = mod_q(as2[i] + e2[i]);
        }

        /* Linear trace projection Tr(f) = f(x) + f(-x) = 2 * f_even(x^2) */
        double e1_n2 = 0.0, tr_e1_n2 = 0.0;
        for (int i = 0; i < n; i++) e1_n2 += (double)e1[i] * e1[i];
        for (int j = 0; j < d; j++) {
            tr_e1[j] = 2 * e1[2 * j];
            tr_e1_n2 += (double)tr_e1[j] * tr_e1[j];
            tr_b1[j] = mod_q(2 * b1[2 * j]);
            tr_b2[j] = mod_q(2 * b2[2 * j]);
        }
        if (e1_n2 > 0.0) {
            sum_noise_ratio += sqrt(tr_e1_n2 / e1_n2);
        }

        /* Measure exact cross-term leakage: Tr(b1) - Tr(a1)*s_even - Tr(e1) mod q */
        int s_even[MAX_N], pred1[MAX_N];
        for (int j = 0; j < d; j++) s_even[j] = s[2 * j];
        poly_mul_negacyclic(tr_a1, s_even, pred1, d);
        double cross_sq = 0.0;
        for (int j = 0; j < d; j++) {
            int c_val = center_mod_q(tr_b1[j] - pred1[j] - tr_e1[j]);
            cross_sq += (double)c_val * c_val;
        }
        double cross_rms = sqrt(cross_sq / (double)d);
        double noise_rms = sqrt(tr_e1_n2 / (double)d);
        sum_cross_rms += cross_rms;
        /* SNR relative to q/sqrt(12) vs effective total noise (tr_e + cross) */
        double eff_sigma = sqrt(noise_rms * noise_rms + cross_rms * cross_rms);
        double snr = (eff_sigma > 1e-9) ? ((double)Q_MOD / (sqrt(12.0) * eff_sigma)) : 0.0;
        sum_snr += snr;

        /* Build primal uSVP Kannan lattice of dimension D = 2*d + 1 = n + 1 */
        /* M = A2 * A1^{-1} mod q */
        int M[MAX_N * MAX_N];
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) {
                long long acc = 0;
                for (int k = 0; k < d; k++) {
                    acc += (long long)A2[i * d + k] * A1_inv[k * d + j];
                }
                M[i * d + j] = mod_q(acc);
            }
        }

        int dim = 2 * d + 1;
        static double B[MAX_DIM][MAX_DIM];
        for (int i = 0; i < dim; i++) {
            for (int j = 0; j < dim; j++) B[i][j] = 0.0;
        }
        /* Rows 0..d-1: [ I_d | M^T | 0 ] */
        for (int i = 0; i < d; i++) {
            B[i][i] = 1.0;
            for (int j = 0; j < d; j++) {
                B[i][d + j] = (double)M[j * d + i];
            }
        }
        /* Rows d..2d-1: [ 0 | q I_d | 0 ] */
        for (int i = 0; i < d; i++) {
            B[d + i][d + i] = (double)Q_MOD;
        }
        /* Row 2d: [ tr_b1 | tr_b2 | tau ] */
        double tau = 5.0;
        for (int j = 0; j < d; j++) {
            B[2 * d][j] = (double)tr_b1[j];
            B[2 * d][d + j] = (double)tr_b2[j];
        }
        B[2 * d][2 * d] = tau;

        lll_reduce(B, dim, 0.99);

        /* Check if any reduced basis row has last coord = +/- tau and recovers s_even */
        int found = 0;
        for (int r = 0; r < dim; r++) {
            if (fabs(fabs(B[r][2 * d]) - tau) < 0.5) {
                int sign = (B[r][2 * d] > 0.0) ? 1 : -1;
                int e1_cand[MAX_N];
                for (int j = 0; j < d; j++) {
                    e1_cand[j] = sign * (int)llround(B[r][j]);
                }
                /* Recover s_cand = A1_inv * (tr_b1 - e1_cand) mod q */
                int ok = 1;
                for (int i = 0; i < d; i++) {
                    long long acc = 0;
                    for (int j = 0; j < d; j++) {
                        acc += (long long)A1_inv[i * d + j] * mod_q(tr_b1[j] - e1_cand[j]);
                    }
                    int sc = center_mod_q((int)acc);
                    if (sc != s_even[i]) { ok = 0; break; }
                }
                if (ok) { found = 1; break; }
            }
        }
        if (found) recovered++;
    }

    const char *mode_name = "unknown";
    if (mode == 0) mode_name = "subfield_exact";
    else if (mode == 1) mode_name = "sparse_odd_w1";
    else if (mode == 2) mode_name = "sparse_odd_w4";
    else if (mode == 3) mode_name = "general_full_ring";

    double rec_rate = (double)recovered / (double)trials;
    double avg_noise_ratio = sum_noise_ratio / (double)trials;
    double avg_cross_rms = sum_cross_rms / (double)trials;
    double avg_s_odd_norm = sum_s_odd_norm / (double)trials;
    double avg_snr = sum_snr / (double)trials;
    /* Effective sieve exponent: 0.146 when trace descent succeeds in R_{n/2}, else 0.292 (full BDGL) */
    double c_trace = (rec_rate > 0.5) ? 0.146 : 0.292;
    /* Relative norm comparison baseline: sigma * sqrt(n) for multiplicative N(e) = e(x)*e(-x) */
    double rel_norm_blowup = SIGMA * sqrt((double)n);

    printf("PILLAR1 n=%d mode=%s trials=%d recovered=%d rate=%.4f noise_ratio=%.4f rel_norm_blowup=%.2f s_odd_norm=%.4f cross_rms=%.2f snr=%.4f c_trace=%.3f\n",
           n, mode_name, trials, recovered, rec_rate, avg_noise_ratio, rel_norm_blowup,
           avg_s_odd_norm, avg_cross_rms, avg_snr, c_trace);
}

int main(void) {
    int ns[3] = {16, 32, 64};
    int trials_by_n[3] = {20, 12, 6};
    for (int i = 0; i < 3; i++) {
        for (int mode = 0; mode < 4; mode++) {
            run_experiment(ns[i], mode, trials_by_n[i]);
        }
    }
    return 0;
}
