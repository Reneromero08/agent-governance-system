/*
 * pillar2_dual_submodule_projection.c
 * Constructive Dual-Submodule / Even-Odd Decoupled Lattice Projection Engine
 * Annihilates a_odd * s_odd via short dual vectors c in Lambda_q^perp(A_odd)
 * over R_n = Z[x]/(x^n + 1) (n = 16, 32, 64, q = 12289, sigma = 3.2).
 *
 * Compiles cleanly with: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar2_dual_submodule_projection.c -lm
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

static uint64_t rng_state = 0x20261218D0A10002ULL;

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

static void lll_reduce(double B[MAX_DIM][MAX_DIM], int dim, double delta) {
    double Bstar[MAX_DIM][MAX_DIM];
    double mu[MAX_DIM][MAX_DIM];
    double norm2[MAX_DIM];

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
        for (int j = k - 1; j >= 0; j--) {
            if (fabs(mu[k][j]) > 0.5) {
                double r = round(mu[k][j]);
                for (int c = 0; c < dim; c++) B[k][c] -= r * B[j][c];
                for (int l = 0; l < j; l++) mu[k][l] -= r * mu[j][l];
                mu[k][j] -= r;
            }
        }
        if (norm2[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]) {
            k++;
        } else {
            for (int c = 0; c < dim; c++) {
                double tmp = B[k][c]; B[k][c] = B[k - 1][c]; B[k - 1][c] = tmp;
            }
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

static void run_dual_experiment(int n, int trials) {
    int d = n / 2;
    int m = n; /* m = 2*d samples -> dual annihilator lattice dim = m, det = q^d */
    int exact_annihilations = 0;
    int recovered = 0;
    double sum_c_norm = 0.0;
    double sum_rho_gh = 0.0;
    double sum_noise_blowup = 0.0;
    double sum_sigma_ann = 0.0;

    double gh = sqrt((double)m / (2.0 * 3.14159265358979323846 * 2.71828182845904523536)) * pow((double)Q_MOD, (double)d / (double)m);

    for (int t = 0; t < trials; t++) {
        int s[MAX_N], s_even[MAX_N];
        for (int i = 0; i < n; i++) s[i] = rng_gaussian_int(SIGMA);
        for (int j = 0; j < d; j++) s_even[j] = s[2 * j];

        static int a_samp[MAX_N][MAX_N];
        static int b_samp[MAX_N][MAX_N];
        static int e_samp[MAX_N][MAX_N];
        int AL[MAX_N * MAX_N], AR[MAX_N * MAX_N], AL_inv[MAX_N * MAX_N];

        /* Generate m Ring-LWE samples with invertible AL (first d columns of A_odd) */
        for (;;) {
            for (int i = 0; i < m; i++) {
                for (int k = 0; k < n; k++) {
                    a_samp[i][k] = (int)(splitmix64_next() % Q_MOD);
                }
            }
            for (int row = 0; row < d; row++) {
                for (int col = 0; col < d; col++) {
                    AL[row * d + col] = a_samp[col][2 * row + 1];
                    AR[row * d + col] = a_samp[d + col][2 * row + 1];
                }
            }
            if (invert_mat_mod_q(AL, AL_inv, d)) break;
        }

        for (int i = 0; i < m; i++) {
            int as_i[MAX_N];
            poly_mul_negacyclic(a_samp[i], s, as_i, n);
            for (int k = 0; k < n; k++) {
                e_samp[i][k] = rng_gaussian_int(SIGMA);
                b_samp[i][k] = mod_q(as_i[k] + e_samp[i][k]);
            }
        }

        /* T = -AL_inv * AR mod q */
        int T[MAX_N * MAX_N];
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) {
                long long acc = 0;
                for (int k = 0; k < d; k++) {
                    acc += (long long)AL_inv[i * d + k] * AR[k * d + j];
                }
                T[i * d + j] = mod_q(-acc);
            }
        }

        /* Dual annihilator lattice Lambda_q^perp(A_odd) of dim m = 2*d */
        static double B[MAX_DIM][MAX_DIM];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) B[i][j] = 0.0;
        }
        /* Rows 0..d-1: [ q I_d | 0 ] */
        for (int i = 0; i < d; i++) B[i][i] = (double)Q_MOD;
        /* Rows d..2d-1: [ T^T | I_d ] */
        for (int j = 0; j < d; j++) {
            for (int i = 0; i < d; i++) B[d + j][i] = (double)T[i * d + j];
            B[d + j][d + j] = 1.0;
        }

        lll_reduce(B, m, 0.99);

        /* Find shortest nonzero annihilator c1 and second shortest c2 */
        int best1 = 0, best2 = 1;
        double norm1 = 1e30, norm2 = 1e30;
        for (int r = 0; r < m; r++) {
            double n2 = 0.0;
            for (int col = 0; col < m; col++) n2 += B[r][col] * B[r][col];
            double nr = sqrt(n2);
            if (nr > 0.5) {
                if (nr < norm1) {
                    norm2 = norm1; best2 = best1;
                    norm1 = nr; best1 = r;
                } else if (nr < norm2) {
                    norm2 = nr; best2 = r;
                }
            }
        }

        int c1[MAX_N], c2[MAX_N];
        for (int i = 0; i < m; i++) {
            c1[i] = (int)llround(B[best1][i]);
            c2[i] = (int)llround(B[best2][i]);
        }

        /* Verify exact annihilation: sum_i c1[i] * a_samp[i][2*j + 1] == 0 mod q */
        int ann_ok = 1;
        for (int j = 0; j < d; j++) {
            long long acc = 0;
            for (int i = 0; i < m; i++) {
                acc += (long long)c1[i] * a_samp[i][2 * j + 1];
            }
            if (mod_q(acc) != 0) { ann_ok = 0; break; }
        }
        if (ann_ok) exact_annihilations++;

        sum_c_norm += norm1;
        sum_rho_gh += norm1 / gh;

        /* Measure resulting noise blowup ||sum c1[i] Tr(e_i)|| / ||e_0|| */
        double e0_n2 = 0.0;
        for (int k = 0; k < n; k++) e0_n2 += (double)e_samp[0][k] * e_samp[0][k];
        double e_ann_n2 = 0.0;
        for (int j = 0; j < d; j++) {
            long long acc = 0;
            for (int i = 0; i < m; i++) {
                acc += (long long)c1[i] * (2 * e_samp[i][2 * j]);
            }
            e_ann_n2 += (double)acc * (double)acc;
        }
        if (e0_n2 > 0.0) {
            sum_noise_blowup += sqrt(e_ann_n2 / e0_n2);
        }
        sum_sigma_ann += norm1 * sqrt(2.0) * SIGMA;

        /* Attempt R_{n/2} recovery using annihilated samples (c1, c2) */
        int tr_a1[MAX_N], tr_a2[MAX_N], tr_b1[MAX_N], tr_b2[MAX_N];
        for (int j = 0; j < d; j++) {
            long long aa1 = 0, aa2 = 0, bb1 = 0, bb2 = 0;
            for (int i = 0; i < m; i++) {
                aa1 += (long long)c1[i] * (2 * a_samp[i][2 * j]);
                aa2 += (long long)c2[i] * (2 * a_samp[i][2 * j]);
                bb1 += (long long)c1[i] * (2 * b_samp[i][2 * j]);
                bb2 += (long long)c2[i] * (2 * b_samp[i][2 * j]);
            }
            tr_a1[j] = mod_q(aa1);
            tr_a2[j] = mod_q(aa2);
            tr_b1[j] = mod_q(bb1);
            tr_b2[j] = mod_q(bb2);
        }

        int A1[MAX_N * MAX_N], A2[MAX_N * MAX_N], A1_inv[MAX_N * MAX_N];
        build_negacyclic_mat(tr_a1, A1, d);
        build_negacyclic_mat(tr_a2, A2, d);
        if (invert_mat_mod_q(A1, A1_inv, d)) {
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
            static double K[MAX_DIM][MAX_DIM];
            for (int i = 0; i < dim; i++) {
                for (int j = 0; j < dim; j++) K[i][j] = 0.0;
            }
            for (int i = 0; i < d; i++) {
                K[i][i] = 1.0;
                for (int j = 0; j < d; j++) K[i][d + j] = (double)M[j * d + i];
            }
            for (int i = 0; i < d; i++) K[d + i][d + i] = (double)Q_MOD;
            double tau = norm1 * sqrt(2.0) * SIGMA;
            if (tau > (double)Q_MOD / 4.0) tau = (double)Q_MOD / 4.0;
            for (int j = 0; j < d; j++) {
                K[2 * d][j] = (double)tr_b1[j];
                K[2 * d][d + j] = (double)tr_b2[j];
            }
            K[2 * d][2 * d] = tau;

            lll_reduce(K, dim, 0.99);

            int found = 0;
            for (int r = 0; r < dim; r++) {
                if (fabs(fabs(K[r][2 * d]) - tau) < 0.5) {
                    int sign = (K[r][2 * d] > 0.0) ? 1 : -1;
                    int e1_cand[MAX_N];
                    for (int j = 0; j < d; j++) e1_cand[j] = sign * (int)llround(K[r][j]);
                    int ok = 1;
                    for (int i = 0; i < d; i++) {
                        long long acc = 0;
                        for (int j = 0; j < d; j++) {
                            acc += (long long)A1_inv[i * d + j] * mod_q(tr_b1[j] - e1_cand[j]);
                        }
                        if (center_mod_q((int)acc) != s_even[i]) { ok = 0; break; }
                    }
                    if (ok) { found = 1; break; }
                }
            }
            if (found) recovered++;
        }
    }

    printf("PILLAR2 n=%d m=%d trials=%d exact_ann=%d c_norm=%.2f gh=%.2f rho_gh=%.4f noise_blowup=%.2f sigma_ann=%.2f rec_rate=%.4f\n",
           n, m, trials, exact_annihilations,
           sum_c_norm / (double)trials, gh, sum_rho_gh / (double)trials,
           sum_noise_blowup / (double)trials, sum_sigma_ann / (double)trials,
           (double)recovered / (double)trials);
}

int main(void) {
    int ns[3] = {16, 32, 64};
    int trials_by_n[3] = {15, 10, 4};
    for (int i = 0; i < 3; i++) {
        run_dual_experiment(ns[i], trials_by_n[i]);
    }
    return 0;
}
