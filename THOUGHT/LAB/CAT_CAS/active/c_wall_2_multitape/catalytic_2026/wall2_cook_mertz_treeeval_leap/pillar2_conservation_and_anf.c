/*
 * pillar2_conservation_and_anf.c
 * Multi-Level Recursive Williams-Cook-Mertz Saddle-Point Conservation Audit
 * and Exact Algebraic Normal Form (ANF) Degree Barrier over GF(2) and GF(2^8).
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar2_conservation_and_anf.c -o pillar2 -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * GF(2^8) Arithmetic for Exact Univariate Polynomial Degree
 * ========================================================================= */

static uint8_t gf8_exp[512];
static uint8_t gf8_log[256];

static uint8_t gf8_mul_raw(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (int i = 0; i < 8; ++i) {
        if (b & 1u) r ^= a;
        uint8_t hi = a & 0x80u;
        a <<= 1;
        if (hi) a ^= 0x1bu;
        b >>= 1;
    }
    return r;
}

static void init_gf8(void) {
    uint8_t x = 1;
    for (int i = 0; i < 255; ++i) {
        gf8_exp[i] = x;
        gf8_exp[i + 255] = x;
        gf8_log[x] = (uint8_t)i;
        x = gf8_mul_raw(x, 0x03u);
    }
    gf8_log[0] = 0;
}

static inline uint8_t gf8_mul(uint8_t a, uint8_t b) {
    if (a == 0 || b == 0) return 0;
    return gf8_exp[(int)gf8_log[a] + (int)gf8_log[b]];
}

static inline uint8_t gf8_inv(uint8_t a) {
    if (a == 0) return 0;
    return gf8_exp[255 - (int)gf8_log[a]];
}

/* Compute exact univariate polynomial degree over GF(2^8) of f: GF(2^8) -> GF(2^8)
 * using exact Newton divided differences over all 256 field elements. */
static int gf8_univariate_degree(const uint8_t f[256]) {
    uint8_t dd[256];
    memcpy(dd, f, 256);
    int max_deg = 0;
    for (int k = 1; k < 256; ++k) {
        for (int i = 255; i >= k; --i) {
            uint8_t num = (uint8_t)(dd[i] ^ dd[i - 1]);
            uint8_t den = (uint8_t)((uint8_t)i ^ (uint8_t)(i - k));
            dd[i] = gf8_mul(num, gf8_inv(den));
        }
        if (dd[k] != 0) max_deg = k;
    }
    /* Re-verify exact degree by checking highest nonzero Newton coefficient dd[k] */
    max_deg = 0;
    for (int k = 0; k < 256; ++k) {
        if (dd[k] != 0) max_deg = k;
    }
    return max_deg;
}

/* =========================================================================
 * Fast Mobius (Zhegalkin) Transform over GF(2)^n for Exact ANF Degree
 * ========================================================================= */

static int popcount_u32(uint32_t x) {
    int c = 0;
    while (x) {
        x &= (x - 1u);
        c++;
    }
    return c;
}

static void fast_mobius_f2(uint8_t *tt, int n) {
    uint32_t N = 1u << n;
    for (int bit = 0; bit < n; ++bit) {
        uint32_t step = 1u << bit;
        for (uint32_t mask = 0; mask < N; ++mask) {
            if (mask & step) {
                tt[mask] ^= tt[mask ^ step];
            }
        }
    }
}

/* Structured Linear-Shift TM over GF(2)^n: affine LFSR + cyclic shift */
static uint32_t step_linear_tm_f2(uint32_t state, int n, int step_idx) {
    uint32_t mask = (1u << n) - 1u;
    uint32_t rot = ((state << 1) | (state >> (n - 1))) & mask;
    uint32_t fb = ((state >> 0) ^ (state >> 2) ^ (state >> 3)) & 1u;
    uint32_t c = (uint32_t)((step_idx & 1) ? 0x5555u : 0xaaaau) & mask;
    return (rot ^ (fb << (n - 1)) ^ c) & mask;
}

/* Nonlinear Universal/Feistel-like TM over GF(2)^n:
 * Data-dependent head shift + nonlinear AND-XOR Feistel mixing. */
static uint32_t step_feistel_tm_f2(uint32_t state, int n, int step_idx) {
    int half = n / 2;
    uint32_t hmask = (1u << half) - 1u;
    uint32_t L = (state >> half) & hmask;
    uint32_t R = state & hmask;

    /* Nonlinear Feistel round function F(R, step_idx) with AND gates + data-dependent shift */
    uint32_t r1 = ((R << 1) | (R >> (half - 1))) & hmask;
    uint32_t r2 = ((R << 2) | (R >> (half - 2))) & hmask;
    uint32_t k = (uint32_t)(0x2bu + 7u * (uint32_t)step_idx) & hmask;
    uint32_t F = (r1 & r2) ^ ((R ^ k) & ((r1 >> 1) | (r2 << (half - 1)))) ^ r1 ^ k;

    uint32_t newL = R;
    uint32_t newR = (L ^ F) & hmask;
    uint32_t combined = (newL << half) | newR;

    /* Data-dependent head movement (conditional cyclic shift by 1 if LSB is 1) */
    uint32_t mask = (1u << n) - 1u;
    if (combined & 1u) {
        combined = ((combined << 1) | (combined >> (n - 1))) & mask;
    }
    return combined;
}

static void audit_anf_f2(int n, int B, int is_feistel, int *out_max_deg, double *out_avg_deg, int *out_monomials) {
    uint32_t N = 1u << n;
    uint32_t *outputs = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint8_t *tt = (uint8_t *)malloc((size_t)N);
    if (!outputs || !tt) {
        fprintf(stderr, "OOM in audit_anf_f2\n");
        exit(1);
    }

    for (uint32_t x = 0; x < N; ++x) {
        uint32_t st = x;
        for (int s = 0; s < B; ++s) {
            st = is_feistel ? step_feistel_tm_f2(st, n, s)
                            : step_linear_tm_f2(st, n, s);
        }
        outputs[x] = st;
    }

    int max_deg = 0;
    int sum_deg = 0;
    int total_monomials = 0;

    for (int bit = 0; bit < n; ++bit) {
        for (uint32_t x = 0; x < N; ++x) {
            tt[x] = (uint8_t)((outputs[x] >> bit) & 1u);
        }
        fast_mobius_f2(tt, n);
        int bit_deg = 0;
        for (uint32_t mask = 0; mask < N; ++mask) {
            if (tt[mask]) {
                total_monomials++;
                int w = popcount_u32(mask);
                if (w > bit_deg) bit_deg = w;
            }
        }
        if (bit_deg > max_deg) max_deg = bit_deg;
        sum_deg += bit_deg;
    }

    *out_max_deg = max_deg;
    *out_avg_deg = (double)sum_deg / (double)n;
    *out_monomials = total_monomials;

    free(outputs);
    free(tt);
}

/* =========================================================================
 * Multi-Level Williams-Cook-Mertz Saddle-Point Optimization
 * ========================================================================= */

/* Single-level space cost:
 * S_1(t, B, d, r, alpha, deg_mode) =
 *   c1 * (r * d) * B^alpha + c2 * (t / (r * B)) * log2(r * d * (D_alg(B) + 1))
 * deg_mode = 0: D_alg(B) = B (universal nonlinear TM)
 * deg_mode = 1: D_alg(B) = 2 (constant-degree affine/quadratic TM)
 */
static double space_single_level(double t, double B, double d, double r,
                                 double alpha, int deg_mode) {
    const double c1 = 2.0;
    const double c2 = 2.0;
    double D_alg = (deg_mode == 0) ? B : 2.0;
    double reg_term = c1 * r * d * pow(B, alpha);
    double h_term = c2 * (t / (r * B)) * log2(r * d * (D_alg + 1.0));
    return reg_term + h_term;
}

static void optimize_single_level(double t, double d, double r, double alpha,
                                  int deg_mode, double *best_S, double *best_B) {
    double log2_t = log2(t);
    double best_s = 1e300;
    double best_b = 1.0;
    /* Dense logarithmic grid search over B in [1, t/r] */
    double max_logB = log2(t / r);
    if (max_logB < 0.0) max_logB = 0.0;
    int steps = 4000;
    for (int i = 0; i <= steps; ++i) {
        double logB = (max_logB * (double)i) / (double)steps;
        double B = pow(2.0, logB);
        double s = space_single_level(t, B, d, r, alpha, deg_mode);
        if (s < best_s) {
            best_s = s;
            best_b = B;
        }
    }
    /* Local golden-section refinement around best_b */
    double lo = log2(best_b) - 0.1;
    double hi = log2(best_b) + 0.1;
    if (lo < 0.0) lo = 0.0;
    if (hi > log2_t) hi = log2_t;
    for (int it = 0; it < 60; ++it) {
        double m1 = lo + (hi - lo) / 3.0;
        double m2 = hi - (hi - lo) / 3.0;
        double s1 = space_single_level(t, pow(2.0, m1), d, r, alpha, deg_mode);
        double s2 = space_single_level(t, pow(2.0, m2), d, r, alpha, deg_mode);
        if (s1 < s2) hi = m2; else lo = m1;
    }
    double b_opt = pow(2.0, 0.5 * (lo + hi));
    double s_opt = space_single_level(t, b_opt, d, r, alpha, deg_mode);
    if (s_opt < best_s) {
        best_s = s_opt;
        best_b = b_opt;
    }
    *best_S = best_s;
    *best_B = best_b;
}

/* Explicit L-level recursive Cook-Mertz DP:
 * Minimize sum_{l=1..L} [ c1*d*B_l + c2*(B_{l-1}/B_l)*log2(d*(B_l+1)) ]
 * over t = B_0 > B_1 > ... > B_L >= 1 on logarithmic grid.
 */
static double optimize_multilevel_explicit(double t, int L, double d) {
    const double c1 = 2.0;
    const double c2 = 2.0;
    int G = 240;
    double log_t = log2(t);
    double dp_prev[241];
    double dp_curr[241];

    /* Level 1: B_0 = t -> B_1 */
    for (int i = 0; i <= G; ++i) {
        double B1 = pow(2.0, (log_t * (double)i) / (double)G);
        dp_prev[i] = c1 * d * B1 + c2 * (t / B1) * log2(d * (B1 + 1.0));
    }

    for (int lev = 2; lev <= L; ++lev) {
        for (int j = 0; j <= G; ++j) {
            double Bj = pow(2.0, (log_t * (double)j) / (double)G);
            double best = 1e300;
            for (int i = j + 1; i <= G; ++i) {
                double Bi = pow(2.0, (log_t * (double)i) / (double)G);
                double cost = dp_prev[i] + c1 * d * Bj + c2 * (Bi / Bj) * log2(d * (Bj + 1.0));
                if (cost < best) best = cost;
            }
            dp_curr[j] = best;
        }
        memcpy(dp_prev, dp_curr, sizeof(dp_prev));
    }

    double ans = 1e300;
    for (int i = 0; i <= G; ++i) {
        if (dp_prev[i] < ans) ans = dp_prev[i];
    }
    return ans;
}

int main(void) {
    init_gf8();

    printf("{\n");

    /* 1. Multi-level and Single-level Saddle-Point Conservation across t = 2^16..2^64 */
    const int log_ts[] = {16, 24, 32, 40, 48, 56, 64};
    int n_ts = (int)(sizeof(log_ts) / sizeof(log_ts[0]));

    printf("  \"saddle_point_scaling\": [\n");
    for (int ti = 0; ti < n_ts; ++ti) {
        int lt = log_ts[ti];
        double t = pow(2.0, (double)lt);
        double S1_univ, B1_univ, S1_const, B1_const;
        optimize_single_level(t, 2.0, 1.0, 1.0, 0, &S1_univ, &B1_univ);
        optimize_single_level(t, 2.0, 1.0, 1.0, 1, &S1_const, &B1_const);

        double S_L2 = optimize_multilevel_explicit(t, 2, 2.0);
        double S_L3 = optimize_multilevel_explicit(t, 3, 2.0);
        double S_L4 = optimize_multilevel_explicit(t, 4, 2.0);

        /* Variable fan-in r = 1, 4, 16, 64 */
        double Sr4, Br4, Sr16, Br16, Sr64, Br64;
        optimize_single_level(t, 2.0, 4.0, 1.0, 0, &Sr4, &Br4);
        optimize_single_level(t, 2.0, 16.0, 1.0, 0, &Sr16, &Br16);
        optimize_single_level(t, 2.0, 64.0, 1.0, 0, &Sr64, &Br64);

        /* Sublinear compression alpha = 2/3 (theoretical exponent 0.40) and alpha = 0.5 (exponent 1/3) */
        double S_a067, B_a067, S_a050, B_a050;
        optimize_single_level(t, 2.0, 1.0, 2.0 / 3.0, 0, &S_a067, &B_a067);
        optimize_single_level(t, 2.0, 1.0, 0.5, 0, &S_a050, &B_a050);

        double sqrt_t_logt = sqrt(t * (double)lt);
        printf("    {\n");
        printf("      \"log2_t\": %d,\n", lt);
        printf("      \"sqrt_t_log2_t\": %.6e,\n", sqrt_t_logt);
        printf("      \"L1_universal_S\": %.6e, \"L1_universal_B\": %.6e, \"L1_ratio_to_sqrt_t_logt\": %.6f,\n",
               S1_univ, B1_univ, S1_univ / sqrt_t_logt);
        printf("      \"L1_const_deg_S\": %.6e, \"L1_const_deg_ratio_to_sqrt_t\": %.6f,\n",
               S1_const, S1_const / sqrt(t));
        printf("      \"L2_explicit_S\": %.6e, \"L2_over_L1\": %.6f,\n", S_L2, S_L2 / S1_univ);
        printf("      \"L3_explicit_S\": %.6e, \"L3_over_L1\": %.6f,\n", S_L3, S_L3 / S1_univ);
        printf("      \"L4_explicit_S\": %.6e, \"L4_over_L1\": %.6f,\n", S_L4, S_L4 / S1_univ);
        printf("      \"fanin_r4_S\": %.6e, \"fanin_r4_over_r1\": %.6f,\n", Sr4, Sr4 / S1_univ);
        printf("      \"fanin_r16_S\": %.6e, \"fanin_r16_over_r1\": %.6f,\n", Sr16, Sr16 / S1_univ);
        printf("      \"fanin_r64_S\": %.6e, \"fanin_r64_over_r1\": %.6f,\n", Sr64, Sr64 / S1_univ);
        printf("      \"alpha_2_3_S\": %.6e, \"alpha_2_3_eff_exp\": %.6f,\n",
               S_a067, log2(S_a067) / (double)lt);
        printf("      \"alpha_1_2_S\": %.6e, \"alpha_1_2_eff_exp\": %.6f\n",
               S_a050, log2(S_a050) / (double)lt);
        printf("    }%s\n", (ti + 1 < n_ts) ? "," : "");
    }
    printf("  ],\n");

    /* 2. Exact ANF Degree Audit over GF(2)^n (n = 12 and n = 16) */
    const int Bs[] = {1, 2, 3, 4, 6, 8, 12, 16};
    int n_Bs = (int)(sizeof(Bs) / sizeof(Bs[0]));
    printf("  \"anf_f2_audit\": [\n");
    int first_anf = 1;
    const int ns[] = {12, 16};
    for (int ni = 0; ni < 2; ++ni) {
        int n = ns[ni];
        for (int bi = 0; bi < n_Bs; ++bi) {
            int B = Bs[bi];
            int lin_max = 0, lin_mon = 0, fei_max = 0, fei_mon = 0;
            double lin_avg = 0.0, fei_avg = 0.0;
            audit_anf_f2(n, B, 0, &lin_max, &lin_avg, &lin_mon);
            audit_anf_f2(n, B, 1, &fei_max, &fei_avg, &fei_mon);
            if (!first_anf) printf(",\n");
            first_anf = 0;
            printf("    {\"n_bits\": %d, \"B_steps\": %d, "
                   "\"linear_max_deg\": %d, \"linear_avg_deg\": %.4f, \"linear_monomials\": %d, "
                   "\"feistel_max_deg\": %d, \"feistel_avg_deg\": %.4f, \"feistel_monomials\": %d}",
                   n, B, lin_max, lin_avg, lin_mon, fei_max, fei_avg, fei_mon);
        }
    }
    printf("\n  ],\n");

    /* 3. Exact Univariate Polynomial Degree over GF(2^8) */
    printf("  \"anf_gf256_audit\": [\n");
    const int gf_Bs[] = {1, 2, 4, 8, 16};
    int n_gf_Bs = (int)(sizeof(gf_Bs) / sizeof(gf_Bs[0]));
    for (int bi = 0; bi < n_gf_Bs; ++bi) {
        int B = gf_Bs[bi];
        uint8_t f_lin[256], f_nonlin[256];
        for (int x = 0; x < 256; ++x) {
            uint8_t sl = (uint8_t)x;
            uint8_t sn = (uint8_t)x;
            for (int s = 0; s < B; ++s) {
                /* Linear over GF(2^8): x -> 0x57 * x ^ (0x13 + s) */
                sl = (uint8_t)(gf8_mul(sl, 0x57u) ^ (uint8_t)(0x13u + (uint8_t)s));
                /* Nonlinear AES-like S-box over GF(2^8): x -> inv(x ^ (0x29 + s)) ^ 0x63 */
                uint8_t z = (uint8_t)(sn ^ (uint8_t)(0x29u + (uint8_t)s));
                sn = (uint8_t)(gf8_inv(z) ^ 0x63u);
            }
            f_lin[x] = sl;
            f_nonlin[x] = sn;
        }
        int deg_lin = gf8_univariate_degree(f_lin);
        int deg_nonlin = gf8_univariate_degree(f_nonlin);
        printf("    {\"B_steps\": %d, \"linear_gf256_deg\": %d, \"nonlinear_gf256_deg\": %d}%s\n",
               B, deg_lin, deg_nonlin, (bi + 1 < n_gf_Bs) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");

    return 0;
}
