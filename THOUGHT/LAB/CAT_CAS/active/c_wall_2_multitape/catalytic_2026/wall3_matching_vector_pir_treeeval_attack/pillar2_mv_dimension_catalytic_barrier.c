/*
 * pillar2_mv_dimension_catalytic_barrier.c
 *
 * Direct scaling analysis of composite-modulus Z_6 matching-vector dimension
 * m_mv(N) for truth-table size N = 2^(2b) (b = 4, 6, 8, 10, 12, 16), plus
 * empirical PIR soundness collapse under dimension truncation on random-oracle
 * gate tables.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static double log_ncr(int n, int r) {
    if (r < 0 || r > n) return -1e300;
    return lgamma((double)n + 1.0) - lgamma((double)r + 1.0) - lgamma((double)(n - r) + 1.0);
}

static double log_sum_ncr(int n, int max_r) {
    if (max_r >= n) return (double)n * log(2.0);
    double max_l = -1e300;
    for (int r = 0; r <= max_r; r++) {
        double l = log_ncr(n, r);
        if (l > max_l) max_l = l;
    }
    double s = 0.0;
    for (int r = 0; r <= max_r; r++) {
        s += exp(log_ncr(n, r) - max_l);
    }
    return max_l + log(s);
}

static double log_add_exp(double a, double b) {
    if (a < b) { double t = a; a = b; b = t; }
    return a + log1p(exp(b - a));
}

static int ncr_mod_p(int n, int r, int p) {
    if (r < 0) return 0;
    int res = 1;
    while (n > 0 || r > 0) {
        int ni = n % p;
        int ri = r % p;
        if (ri > ni) return 0;
        int num = 1, den = 1;
        for (int i = 1; i <= ri; i++) {
            num = (num * (ni - ri + i)) % p;
            den = (den * i) % p;
        }
        int inv = 1;
        for (int i = 0; i < p - 2; i++) inv = (inv * den) % p;
        res = (res * num * inv) % p;
        n /= p;
        r /= p;
    }
    return res;
}

static void gen_cw_code(uint32_t *code, int N, int n, int w) {
    uint32_t mask = (w == 0) ? 0U : ((1U << w) - 1U);
    uint32_t limit = 1U << n;
    int count = 0;
    while (count < N && mask < limit) {
        code[count++] = mask;
        if (mask == 0U) break;
        uint32_t c = mask & (~mask + 1U);
        uint32_t r = mask + c;
        mask = (((r ^ mask) >> 2) / c) | r;
    }
}

static int enumerate_subsets(int n, int max_sz, uint32_t *out) {
    int cnt = 0;
    uint32_t limit = 1U << n;
    for (uint32_t m = 0; m < limit; m++) {
        if (__builtin_popcount(m) <= max_sz) out[cnt++] = m;
    }
    return cnt;
}

static const uint8_t W_POW[4][6] = {
    {1, 1, 1, 1, 1, 1},
    {1, 3, 2, 6, 4, 5},
    {1, 2, 4, 1, 2, 4},
    {1, 6, 1, 6, 1, 6}
};
static const uint8_t DEC_C[4] = {1, 1, 3, 3};

int main(void) {
    const int bs[6] = {4, 6, 8, 10, 12, 16};
    const int q1_vals[6] = {2, 4, 8, 16, 32, 64};
    const int q2_vals[5] = {3, 9, 27, 81, 243};

    printf("{\n");
    printf("  \"pillar\": \"pillar2_mv_dimension_catalytic_barrier\",\n");
    printf("  \"scaling\": [\n");

    for (int bi = 0; bi < 6; bi++) {
        int b = bs[bi];
        double log2_N = 2.0 * (double)b;
        double ln_N = log2_N * log(2.0);
        double best_log_m = 1e300;
        int best_n = 0, best_w = 0, best_q1 = 0, best_q2 = 0;
        double best_log_m2 = 0.0, best_log_m3 = 0.0;

        int max_n = (int)(log2_N * 2.5) + 12;
        for (int n = (int)log2_N; n <= max_n; n++) {
            int w = n / 2;
            if (log_ncr(n, w) < ln_N) continue;
            for (int i1 = 0; i1 < 6; i1++) {
                int q1 = q1_vals[i1];
                for (int i2 = 0; i2 < 5; i2++) {
                    int q2 = q2_vals[i2];
                    if (q1 * q2 <= w) continue;
                    double lm2 = log_sum_ncr(n, q1 - 1);
                    double lm3 = log_sum_ncr(n, q2 - 1);
                    double lm = log_add_exp(lm2, lm3);
                    if (lm < best_log_m) {
                        best_log_m = lm;
                        best_log_m2 = lm2;
                        best_log_m3 = lm3;
                        best_n = n;
                        best_w = w;
                        best_q1 = q1;
                        best_q2 = q2;
                    }
                }
            }
        }

        double m_mv = exp(best_log_m);
        double m2 = exp(best_log_m2);
        double m3 = exp(best_log_m3);
        double s_cat_bits = 3.0 * m_mv;
        double onehot_log2 = log2_N;
        double s_cat_log2 = log2(s_cat_bits);
        double grolmusz_exp_log2 = sqrt(log2_N * log2(log2_N));
        double poly_b2 = (double)(b * b);
        double ratio_vs_b2 = s_cat_bits / poly_b2;

        printf("    {\"b\": %d, \"log2_N\": %.1f, \"n\": %d, \"w\": %d, "
               "\"q1\": %d, \"q2\": %d, \"m2\": %.1f, \"m3\": %.1f, "
               "\"m_mv\": %.1f, \"s_cat_bits\": %.1f, \"log2_s_cat\": %.4f, "
               "\"log2_onehot\": %.1f, \"sqrt_logN_loglogN\": %.4f, "
               "\"poly_b2\": %.1f, \"ratio_s_cat_vs_b2\": %.4f}%s\n",
               b, log2_N, best_n, best_w, best_q1, best_q2, m2, m3, m_mv,
               s_cat_bits, s_cat_log2, onehot_log2, grolmusz_exp_log2,
               poly_b2, ratio_vs_b2, (bi < 5) ? "," : "");
    }
    printf("  ],\n");

    /*
     * Soundness-collapse experiment on b = 4 (N = 256, n = 11, w = 5, q1 = 2, q2 = 3, m_mv = 79).
     * Truncate the Z_6 MV vectors to the first k coordinates and measure MV validity
     * and exact random-oracle gate PIR recovery rate.
     */
    const int N = 256, n = 11, w = 5, q1 = 2, q2 = 3;
    const int m2 = 12, m3 = 67, m_mv = 79;
    uint32_t code[N];
    gen_cw_code(code, N, n, w);

    uint32_t subs2[12], subs3[67];
    enumerate_subsets(n, q1 - 1, subs2);
    enumerate_subsets(n, q2 - 1, subs3);

    int alpha2[2], alpha3[3];
    for (int r = 0; r < q1; r++) {
        int bc = ncr_mod_p(w + q1 - 1 - r, q1 - 1 - r, 2);
        alpha2[r] = (r == 0) ? ((1 - bc + 2) % 2) : ((2 - bc) % 2);
    }
    for (int r = 0; r < q2; r++) {
        int k = q2 - 1;
        int bc = ncr_mod_p(w + k - r, k - r, 3);
        if (((k - r) & 1) != 0) bc = (3 - bc) % 3;
        alpha3[r] = (r == 0) ? ((1 - bc + 3) % 3) : ((3 - bc) % 3);
    }

    uint8_t *U = (uint8_t *)malloc((size_t)N * (size_t)m_mv);
    uint8_t *V = (uint8_t *)malloc((size_t)N * (size_t)m_mv);
    for (int i = 0; i < N; i++) {
        uint32_t xi = code[i];
        uint8_t *ui = U + i * m_mv;
        uint8_t *vi = V + i * m_mv;
        for (int c = 0; c < m2; c++) {
            int sub = __builtin_popcount(subs2[c]);
            uint8_t bit = ((xi & subs2[c]) == subs2[c]) ? 1U : 0U;
            ui[c] = (uint8_t)((3 * alpha2[sub] * bit) % 6);
            vi[c] = bit;
        }
        for (int c = 0; c < m3; c++) {
            int sub = __builtin_popcount(subs3[c]);
            uint8_t bit = ((xi & subs3[c]) == subs3[c]) ? 1U : 0U;
            ui[m2 + c] = (uint8_t)((4 * alpha3[sub] * bit) % 6);
            vi[m2 + c] = bit;
        }
    }

    /* Random-oracle 1-bit gate table over N = 256 entries. */
    uint8_t ro_bit[N];
    uint64_t rng = UINT64_C(0xDEADBEEF12345678);
    for (int i = 0; i < N; i++) ro_bit[i] = (uint8_t)(splitmix64_next(&rng) & 1U);

    const int trunc_ks[7] = {4, 8, 16, 32, 48, 64, 79};
    printf("  \"soundness_truncation_b4\": [\n");
    for (int ki = 0; ki < 7; ki++) {
        int kdim = trunc_ks[ki];
        int diag_zero = 0;
        int off_in_s = 0;
        int off_zero_coll = 0;
        int off_total = 0;
        int exact_pir = 0;

        for (int i = 0; i < N; i++) {
            const uint8_t *ui = U + i * m_mv;
            uint32_t acc[4] = {0, 0, 0, 0};
            for (int j = 0; j < N; j++) {
                const uint8_t *vj = V + j * m_mv;
                int dot = 0;
                for (int c = 0; c < kdim; c++) dot += (int)ui[c] * (int)vj[c];
                dot %= 6;
                if (i == j) {
                    if (dot == 0) diag_zero++;
                } else {
                    off_total++;
                    if (dot == 1 || dot == 3 || dot == 4) off_in_s++;
                    if (dot == 0) off_zero_coll++;
                }
                if (ro_bit[j]) {
                    acc[0] += 1;
                    acc[1] += W_POW[1][dot];
                    acc[2] += W_POW[2][dot];
                    acc[3] += W_POW[3][dot];
                }
            }
            uint32_t res = 0;
            for (int t = 0; t < 4; t++) res += (uint32_t)DEC_C[t] * (acc[t] % 7U);
            uint8_t pred = (uint8_t)(res % 7U);
            if (pred == ro_bit[i]) exact_pir++;
        }

        double diag_rate = (double)diag_zero / (double)N;
        double off_s_rate = (double)off_in_s / (double)off_total;
        double off_zero_rate = (double)off_zero_coll / (double)off_total;
        double pir_acc = (double)exact_pir / (double)N;

        printf("    {\"k_dim\": %d, \"full_m_mv\": %d, \"diag_zero_rate\": %.6f, "
               "\"off_in_S_rate\": %.6f, \"off_zero_collision_rate\": %.6f, "
               "\"pir_exact_accuracy\": %.6f}%s\n",
               kdim, m_mv, diag_rate, off_s_rate, off_zero_rate, pir_acc,
               (ki < 6) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");

    free(U);
    free(V);
    return 0;
}
