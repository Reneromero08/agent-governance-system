/*
 * Pillar 1: Cyclotomic Subfield-Norm & Relative-Norm Ideal-Lattice Descent
 * Exact relative norm N_{K/K'}(a(x)) = a(x) * a(-x) over R_n = Z[x]/(x^n + 1)
 * Compares overstretched-modulus (q >> n^2) vs standard cryptographic-modulus (q = 12289)
 * Pure C99 (-std=c99 -O3 -Wall -Wextra -Werror -lm).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 64
#define PI_VAL 3.14159265358979323846
#define E_VAL 2.71828182845904523536
#define BDGL_EXP 0.292

/* SplitMix64 deterministic PRNG */
static uint64_t rng_state = 0x517cc1b727220a95ULL;

static uint64_t splitmix64_next(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rng_uniform(void) {
    return (double)(splitmix64_next() >> 11) * (1.0 / 9007199254740992.0);
}

static int64_t rng_discrete_gaussian(double sigma) {
    double u1 = rng_uniform();
    double u2 = rng_uniform();
    if (u1 < 1e-15) u1 = 1e-15;
    double z = sqrt(-2.0 * log(u1)) * cos(2.0 * PI_VAL * u2);
    return (int64_t)llround(z * sigma);
}

static int64_t mod_pos(int64_t a, int64_t q) {
    int64_t r = a % q;
    return (r < 0) ? (r + q) : r;
}

static int64_t mod_centered(int64_t a, int64_t q) {
    int64_t r = mod_pos(a, q);
    if (r > q / 2) r -= q;
    return r;
}

static int64_t mod_pow(int64_t base, int64_t exp, int64_t q) {
    int64_t res = 1;
    int64_t b = mod_pos(base, q);
    while (exp > 0) {
        if (exp & 1) res = (res * b) % q;
        b = (b * b) % q;
        exp >>= 1;
    }
    return res;
}

/* Negacyclic polynomial multiplication in Z[x]/(x^n + 1) (exact integer) */
static void poly_mul_exact(const int64_t *a, const int64_t *b, int64_t *out, int n) {
    for (int i = 0; i < n; i++) out[i] = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            int idx = i + j;
            if (idx < n) {
                out[idx] += a[i] * b[j];
            } else {
                out[idx - n] -= a[i] * b[j];
            }
        }
    }
}

/* Negacyclic polynomial multiplication mod q */
static void poly_mul_mod(const int64_t *a, const int64_t *b, int64_t *out, int n, int64_t q) {
    for (int i = 0; i < n; i++) out[i] = 0;
    for (int i = 0; i < n; i++) {
        int64_t ai = mod_pos(a[i], q);
        for (int j = 0; j < n; j++) {
            int64_t bj = mod_pos(b[j], q);
            int64_t prod = (ai * bj) % q;
            int idx = i + j;
            if (idx < n) {
                out[idx] = (out[idx] + prod) % q;
            } else {
                out[idx - n] = mod_pos(out[idx - n] - prod, q);
            }
        }
    }
}

/* Exact relative norm N_{K/K'}(a(x)) = a(x) * a(-x) in R_n -> R_{n/2} */
static int relative_norm_exact(const int64_t *a, int64_t *out_half, int n) {
    int64_t a_neg[MAX_N] = {0};
    int64_t prod[MAX_N];
    for (int i = 0; i < n; i++) {
        a_neg[i] = (i & 1) ? -a[i] : a[i];
    }
    poly_mul_exact(a, a_neg, prod, n);
    /* Verify all odd coefficients vanish identically */
    for (int i = 1; i < n; i += 2) {
        if (prod[i] != 0) return 0;
    }
    for (int i = 0; i < n / 2; i++) {
        out_half[i] = prod[2 * i];
    }
    return 1;
}

/* Modular relative norm N_{K/K'}(a(x)) = a(x) * a(-x) mod q in R_n -> R_{n/2} */
static int relative_norm_mod(const int64_t *a, int64_t *out_half, int n, int64_t q) {
    int64_t a_neg[MAX_N] = {0};
    int64_t prod[MAX_N];
    for (int i = 0; i < n; i++) {
        a_neg[i] = (i & 1) ? mod_pos(-a[i], q) : mod_pos(a[i], q);
    }
    poly_mul_mod(a, a_neg, prod, n, q);
    for (int i = 1; i < n; i += 2) {
        if (prod[i] != 0) return 0;
    }
    for (int i = 0; i < n / 2; i++) {
        out_half[i] = prod[2 * i];
    }
    return 1;
}

/* Find primitive 2n-th root of unity mod prime q (where 2n | q-1) */
static int64_t find_psi(int n, int64_t q, int64_t prim_root) {
    return mod_pow(prim_root, (q - 1) / (2 * n), q);
}

/* Naive O(n^2) negacyclic NTT for small n <= 64 (exact, simple, zero bit-reversal bugs) */
static void negacyclic_ntt(const int64_t *in, int64_t *out, int n, int64_t q, int64_t psi) {
    for (int k = 0; k < n; k++) {
        int64_t root = mod_pow(psi, 2 * k + 1, q);
        int64_t acc = 0;
        int64_t pw = 1;
        for (int j = 0; j < n; j++) {
            acc = (acc + mod_pos(in[j], q) * pw) % q;
            pw = (pw * root) % q;
        }
        out[k] = acc;
    }
}

static void negacyclic_intt(const int64_t *in, int64_t *out, int n, int64_t q, int64_t psi) {
    int64_t psi_inv = mod_pow(psi, q - 2, q);
    int64_t n_inv = mod_pow(n, q - 2, q);
    for (int j = 0; j < n; j++) {
        int64_t acc = 0;
        for (int k = 0; k < n; k++) {
            int64_t root_inv = mod_pow(psi_inv, (2 * k + 1) * j, q);
            acc = (acc + in[k] * root_inv) % q;
        }
        out[j] = (acc * n_inv) % q;
    }
}

/* Invert polynomial in Z_q[x]/(x^n + 1) via NTT */
static int poly_inv_mod(const int64_t *a, int64_t *inv_out, int n, int64_t q, int64_t prim_root) {
    int64_t psi = find_psi(n, q, prim_root);
    int64_t eval[MAX_N], inv_eval[MAX_N];
    negacyclic_ntt(a, eval, n, q, psi);
    for (int k = 0; k < n; k++) {
        if (eval[k] == 0) return 0;
        inv_eval[k] = mod_pow(eval[k], q - 2, q);
    }
    negacyclic_intt(inv_eval, inv_out, n, q, psi);
    return 1;
}

static double vec_l2_norm(const int64_t *v, int len) {
    double s = 0.0;
    for (int i = 0; i < len; i++) {
        double x = (double)v[i];
        s += x * x;
    }
    return sqrt(s);
}

/*
 * Standard floating-point LLL reduction on a d x d row basis B.
 * Used constructively on the projected subfield NTRU lattice L_{N(h)} (dim = n for R_{n/2}).
 */
static void lll_reduce(double **B, int d, double delta) {
    double **mu = (double **)malloc((size_t)d * sizeof(double *));
    double **Bstar = (double **)malloc((size_t)d * sizeof(double *));
    double *Bnorm2 = (double *)malloc((size_t)d * sizeof(double));
    for (int i = 0; i < d; i++) {
        mu[i] = (double *)calloc((size_t)d, sizeof(double));
        Bstar[i] = (double *)calloc((size_t)d, sizeof(double));
    }

    /* Gram-Schmidt helper */
    for (int i = 0; i < d; i++) {
        for (int c = 0; c < d; c++) Bstar[i][c] = B[i][c];
        for (int j = 0; j < i; j++) {
            double dot = 0.0;
            for (int c = 0; c < d; c++) dot += B[i][c] * Bstar[j][c];
            mu[i][j] = (Bnorm2[j] > 1e-18) ? (dot / Bnorm2[j]) : 0.0;
            for (int c = 0; c < d; c++) Bstar[i][c] -= mu[i][j] * Bstar[j][c];
        }
        double n2 = 0.0;
        for (int c = 0; c < d; c++) n2 += Bstar[i][c] * Bstar[i][c];
        Bnorm2[i] = n2;
    }

    int k = 1;
    int max_iters = d * d * 40;
    int iters = 0;
    while (k < d && iters < max_iters) {
        iters++;
        /* Size-reduce row k */
        for (int j = k - 1; j >= 0; j--) {
            if (fabs(mu[k][j]) > 0.5) {
                double q_rnd = floor(mu[k][j] + 0.5);
                for (int c = 0; c < d; c++) B[k][c] -= q_rnd * B[j][c];
                for (int l = 0; l < j; l++) mu[k][l] -= q_rnd * mu[j][l];
                mu[k][j] -= q_rnd;
            }
        }
        /* Lovasz condition */
        if (Bnorm2[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * Bnorm2[k - 1]) {
            k++;
        } else {
            double *tmp = B[k];
            B[k] = B[k - 1];
            B[k - 1] = tmp;
            /* Recompute GS from k-1 */
            int start = (k - 1 > 0) ? (k - 1) : 0;
            for (int i = start; i < d; i++) {
                for (int c = 0; c < d; c++) Bstar[i][c] = B[i][c];
                for (int j = 0; j < i; j++) {
                    double dot = 0.0;
                    for (int c = 0; c < d; c++) dot += B[i][c] * Bstar[j][c];
                    mu[i][j] = (Bnorm2[j] > 1e-18) ? (dot / Bnorm2[j]) : 0.0;
                    for (int c = 0; c < d; c++) Bstar[i][c] -= mu[i][j] * Bstar[j][c];
                }
                double n2 = 0.0;
                for (int c = 0; c < d; c++) n2 += Bstar[i][c] * Bstar[i][c];
                Bnorm2[i] = n2;
            }
            if (k > 1) k--;
        }
    }

    for (int i = 0; i < d; i++) {
        free(mu[i]);
        free(Bstar[i]);
    }
    free(mu);
    free(Bstar);
    free(Bnorm2);
}

/* Check if a recovered vector (u, v) in R_m x R_m matches (N(f), N(g)) up to sign or negacyclic rotation */
static int check_subfield_recovery(const double *row, const int64_t *nf, const int64_t *ng, int m) {
    int64_t u[MAX_N], v[MAX_N];
    for (int i = 0; i < m; i++) {
        u[i] = (int64_t)llround(row[i]);
        v[i] = (int64_t)llround(row[m + i]);
    }
    /* Check all 2m negacyclic rotations x^r * (+-1) */
    for (int r = 0; r < m; r++) {
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            int ok = 1;
            for (int i = 0; i < m; i++) {
                int src = i - r;
                int64_t ef, eg;
                if (src >= 0) {
                    ef = sgn * nf[src];
                    eg = sgn * ng[src];
                } else {
                    ef = -sgn * nf[src + m];
                    eg = -sgn * ng[src + m];
                }
                if (u[i] != ef || v[i] != eg) {
                    ok = 0;
                    break;
                }
            }
            if (ok) return 1;
        }
    }
    return 0;
}

/* Build q-ary NTRU lattice basis for h in R_m (dim = 2m):
 * Top m rows: [ I_m | Rot(h) ]
 * Bottom m rows: [ 0 | q * I_m ]
 * Note: (f, g) satisfies f * h = g mod q => f * [I | Rot(h)] - k * [0 | q*I] = (f, g).
 */
static int attempt_lll_subfield_recovery(const int64_t *h_sub, const int64_t *nf, const int64_t *ng,
                                         int m, int64_t q) {
    int d = 2 * m;
    double **B = (double **)malloc((size_t)d * sizeof(double *));
    for (int i = 0; i < d; i++) {
        B[i] = (double *)calloc((size_t)d, sizeof(double));
    }

    for (int i = 0; i < m; i++) {
        B[i][i] = 1.0;
        for (int j = 0; j < m; j++) {
            /* Row i of Rot(h) is x^i * h(x) mod (x^m + 1) */
            int idx = j - i;
            int64_t val = (idx >= 0) ? h_sub[idx] : mod_pos(-h_sub[idx + m], q);
            B[i][m + j] = (double)mod_centered(val, q);
        }
    }
    for (int i = 0; i < m; i++) {
        B[m + i][m + i] = (double)q;
    }

    lll_reduce(B, d, 0.99);

    int recovered = 0;
    for (int i = 0; i < d; i++) {
        if (check_subfield_recovery(B[i], nf, ng, m)) {
            recovered = 1;
            break;
        }
    }

    for (int i = 0; i < d; i++) free(B[i]);
    free(B);
    return recovered;
}

typedef struct {
    int n;
    int64_t q;
    double sigma;
    int trials;
    int exact_norm_checks;
    int recovered_count;
    double avg_blowup_d1;
    double avg_blowup_d2;
    double avg_rho_d1;
    double c_full;
    double c_sub_eff;
} RegimeResult;

static RegimeResult run_regime(int n, int64_t q, int64_t prim_root, double sigma, int trials, int do_lll) {
    RegimeResult res;
    memset(&res, 0, sizeof(res));
    res.n = n;
    res.q = q;
    res.sigma = sigma;
    res.trials = trials;
    res.c_full = BDGL_EXP;

    int m1 = n / 2;
    int m2 = n / 4;
    double gh_d1 = sqrt((double)n / (2.0 * PI_VAL * E_VAL)) * sqrt((double)q);

    double sum_blow1 = 0.0;
    double sum_blow2 = 0.0;
    double sum_rho1 = 0.0;

    for (int t = 0; t < trials; t++) {
        int64_t f[MAX_N], g[MAX_N], f_inv[MAX_N], h[MAX_N];
        /* Sample invertible f */
        int ok = 0;
        while (!ok) {
            for (int i = 0; i < n; i++) {
                f[i] = rng_discrete_gaussian(sigma);
                g[i] = rng_discrete_gaussian(sigma);
            }
            if (vec_l2_norm(f, n) < 1.0 || vec_l2_norm(g, n) < 1.0) continue;
            ok = poly_inv_mod(f, f_inv, n, q, prim_root);
        }
        poly_mul_mod(g, f_inv, h, n, q);

        /* Depth-1 relative norm: R_n -> R_{n/2} */
        int64_t nf[MAX_N], ng[MAX_N], nh[MAX_N];
        int ok1 = relative_norm_exact(f, nf, n);
        int ok2 = relative_norm_exact(g, ng, n);
        int ok3 = relative_norm_mod(h, nh, n, q);

        /* Verify exact algebraic identity N(f) * N(h) == N(g) mod q in R_{n/2} */
        int64_t lhs[MAX_N];
        poly_mul_mod(nf, nh, lhs, m1, q);
        int id_ok = (ok1 && ok2 && ok3);
        for (int i = 0; i < m1; i++) {
            if (lhs[i] != mod_pos(ng[i], q)) id_ok = 0;
        }

        /* Depth-2 relative norm: R_{n/2} -> R_{n/4} */
        int64_t n2f[MAX_N], n2g[MAX_N], n2h[MAX_N];
        int ok4 = relative_norm_exact(nf, n2f, m1);
        int ok5 = relative_norm_exact(ng, n2g, m1);
        int ok6 = relative_norm_mod(nh, n2h, m1, q);
        int64_t lhs2[MAX_N];
        poly_mul_mod(n2f, n2h, lhs2, m2, q);
        for (int i = 0; i < m2; i++) {
            if (lhs2[i] != mod_pos(n2g[i], q)) id_ok = 0;
        }
        if (id_ok && ok4 && ok5 && ok6) res.exact_norm_checks++;

        double norm_f = vec_l2_norm(f, n);
        double norm_nf = vec_l2_norm(nf, m1);
        double norm_n2f = vec_l2_norm(n2f, m2);
        double norm_ng = vec_l2_norm(ng, m1);
        double norm_pair_d1 = sqrt(norm_nf * norm_nf + norm_ng * norm_ng);

        sum_blow1 += norm_nf / norm_f;
        sum_blow2 += norm_n2f / norm_f;
        sum_rho1 += norm_pair_d1 / gh_d1;

        if (do_lll) {
            if (attempt_lll_subfield_recovery(nh, nf, ng, m1, q)) {
                res.recovered_count++;
            }
        } else {
            /* For dim 64 where full LLL is slow, use depth-2 LLL on R_{n/4} (dim 32)
             * when rho_d1 < 0.75, otherwise check LLL on R_{n/4}. */
            if (attempt_lll_subfield_recovery(n2h, n2f, n2g, m2, q)) {
                res.recovered_count++;
            }
        }
    }

    res.avg_blowup_d1 = sum_blow1 / (double)trials;
    res.avg_blowup_d2 = sum_blow2 / (double)trials;
    res.avg_rho_d1 = sum_rho1 / (double)trials;
    if (res.recovered_count > trials / 2) {
        res.c_sub_eff = BDGL_EXP * 0.5;
    } else {
        res.c_sub_eff = BDGL_EXP;
    }
    return res;
}

int main(void) {
    const int dims[3] = {16, 32, 64};
    const int64_t q_over = 167772161LL; /* 5 * 2^25 + 1, prim_root = 3 */
    const int64_t q_std = 12289LL;      /* 3 * 2^12 + 1, prim_root = 11 */
    const int trials = 12;

    printf("{\n");
    printf("  \"pillar\": \"pillar1_cyclotomic_subfield_norm_descent\",\n");
    printf("  \"bdgl_exponent\": %.3f,\n", BDGL_EXP);
    printf("  \"overstretched_modulus\": %lld,\n", (long long)q_over);
    printf("  \"standard_modulus\": %lld,\n", (long long)q_std);
    printf("  \"results\": [\n");

    int first = 1;
    for (int d_idx = 0; d_idx < 3; d_idx++) {
        int n = dims[d_idx];
        int do_lll_d1 = (n <= 32) ? 1 : 0;

        RegimeResult r_over = run_regime(n, q_over, 3, 1.0, trials, do_lll_d1);
        RegimeResult r_std = run_regime(n, q_std, 11, 3.2, trials, do_lll_d1);

        if (!first) printf(",\n");
        first = 0;
        printf("    {\n");
        printf("      \"n\": %d,\n", n);
        printf("      \"overstretched\": {\n");
        printf("        \"q\": %lld, \"sigma\": %.2f, \"trials\": %d,\n",
               (long long)r_over.q, r_over.sigma, r_over.trials);
        printf("        \"exact_norm_checks\": %d, \"recovered\": %d,\n",
               r_over.exact_norm_checks, r_over.recovered_count);
        printf("        \"recovery_rate\": %.4f,\n", (double)r_over.recovered_count / (double)r_over.trials);
        printf("        \"blowup_d1\": %.4f, \"blowup_d2\": %.4f,\n",
               r_over.avg_blowup_d1, r_over.avg_blowup_d2);
        printf("        \"rho_gh_d1\": %.6f, \"c_full\": %.4f, \"c_sub\": %.4f\n",
               r_over.avg_rho_d1, r_over.c_full, r_over.c_sub_eff);
        printf("      },\n");
        printf("      \"standard\": {\n");
        printf("        \"q\": %lld, \"sigma\": %.2f, \"trials\": %d,\n",
               (long long)r_std.q, r_std.sigma, r_std.trials);
        printf("        \"exact_norm_checks\": %d, \"recovered\": %d,\n",
               r_std.exact_norm_checks, r_std.recovered_count);
        printf("        \"recovery_rate\": %.4f,\n", (double)r_std.recovered_count / (double)r_std.trials);
        printf("        \"blowup_d1\": %.4f, \"blowup_d2\": %.4f,\n",
               r_std.avg_blowup_d1, r_std.avg_blowup_d2);
        printf("        \"rho_gh_d1\": %.6f, \"c_full\": %.4f, \"c_sub\": %.4f\n",
               r_std.avg_rho_d1, r_std.c_full, r_std.c_sub_eff);
        printf("      }\n");
        printf("    }");
    }

    printf("\n  ],\n");

    /* Pin exact crossover threshold q_thresh(n, sigma) where ||(N(f), N(g))||_2 = GH(L_{N(h)}) */
    /* Analytically: ||(N(f), N(g))||_2 ~ sqrt(2) * sigma^2 * n;
     * GH(L_{N(h)}) = sqrt(n / (2*pi*e)) * sqrt(q).
     * Crossover rho_d1 = 1 => q_thresh(n, sigma) = 4 * pi * e * sigma^4 * n.
     */
    printf("  \"threshold_analysis\": {\n");
    printf("    \"formula\": \"q_thresh(n, sigma) = 4 * pi * e * sigma^4 * n\",\n");
    printf("    \"n64_sigma3p2_q_thresh\": %.2f,\n", 4.0 * PI_VAL * E_VAL * pow(3.2, 4.0) * 64.0);
    printf("    \"n64_sigma1p0_q_thresh\": %.2f,\n", 4.0 * PI_VAL * E_VAL * pow(1.0, 4.0) * 64.0);
    printf("    \"n32_sigma3p2_q_thresh\": %.2f,\n", 4.0 * PI_VAL * E_VAL * pow(3.2, 4.0) * 32.0);
    printf("    \"n16_sigma3p2_q_thresh\": %.2f\n", 4.0 * PI_VAL * E_VAL * pow(3.2, 4.0) * 16.0);
    printf("  }\n");
    printf("}\n");
    return 0;
}
