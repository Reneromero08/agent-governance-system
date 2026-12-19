#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PRIME_257 257u

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint32_t mod_add(uint32_t a, uint32_t b, uint32_t p) {
    uint32_t s = a + b;
    return (s >= p) ? (s - p) : s;
}

static uint32_t mod_sub(uint32_t a, uint32_t b, uint32_t p) {
    return (a >= b) ? (a - b) : (a + p - b);
}

static uint32_t mod_mul(uint32_t a, uint32_t b, uint32_t p) {
    return (uint32_t)(((uint64_t)a * (uint64_t)b) % p);
}

static uint32_t mod_pow(uint32_t base, uint32_t exp, uint32_t p) {
    uint32_t res = 1u;
    uint32_t b = base % p;
    while (exp > 0u) {
        if (exp & 1u) res = mod_mul(res, b, p);
        b = mod_mul(b, b, p);
        exp >>= 1;
    }
    return res;
}

static uint32_t mod_inv(uint32_t a, uint32_t p) {
    return mod_pow(a, p - 2u, p);
}

static int popcount_u32(uint32_t x) {
    int c = 0;
    while (x != 0u) {
        c += (int)(x & 1u);
        x >>= 1;
    }
    return c;
}

static int parity_u32(uint32_t x) {
    return popcount_u32(x) & 1;
}

static uint32_t ro_gate_257(uint64_t seed, uint32_t x, uint32_t y) {
    uint64_t st = seed
        ^ ((uint64_t)x * 0x9E3779B97F4A7C15ULL)
        ^ ((uint64_t)y * 0xBF58476D1CE4E5B9ULL);
    return (uint32_t)(splitmix64_next(&st) % PRIME_257);
}

static uint32_t affine_gate_257(uint32_t x, uint32_t y) {
    return mod_add(mod_mul(17u, x, PRIME_257), mod_mul(31u, y, PRIME_257), PRIME_257);
}

static uint32_t quad_gate_257(uint32_t x, uint32_t y) {
    return mod_add(mod_mul(x, y, PRIME_257), mod_add(mod_mul(5u, x, PRIME_257), 7u, PRIME_257), PRIME_257);
}

/*
 * Fast Mobius Transform over F_2 to compute exact Algebraic Normal Form (ANF)
 * degree of a Boolean gate g: {0,1}^n -> {0,1} (with n = d * b).
 */
static int compute_anf_degree(uint8_t *anf, int n_bits) {
    int size = 1 << n_bits;
    for (int i = 0; i < n_bits; i++) {
        int step = 1 << i;
        for (int mask = 0; mask < size; mask++) {
            if (mask & step) {
                anf[mask] ^= anf[mask ^ step];
            }
        }
    }
    int max_deg = -1;
    for (int mask = 0; mask < size; mask++) {
        if (anf[mask]) {
            int deg = popcount_u32((uint32_t)mask);
            if (deg > max_deg) max_deg = deg;
        }
    }
    return max_deg;
}

/*
 * Exact univariate polynomial degree over F_257 using primitive 256-th root g=3.
 * Computes Lagrange coefficients of f(t) = g(x0 + t*ax, y0 + t*ay) on F_257^*
 * via DFT over the multiplicative group F_257^* of order 256.
 */
static int exact_slice_degree_f257(const uint32_t *vals_nonzero, int *nonzero_coeffs_out) {
    const int n = 256;
    uint32_t coeffs[256];
    uint32_t inv_n = mod_inv((uint32_t)n, PRIME_257);
    uint32_t g_inv = mod_inv(3u, PRIME_257);

    /* f(g^k) = sum_{j=0}^{255} c_j * (g^k)^j  =>  c_j = (1/256) * sum_k f(g^k) * g^{-jk} */
    int max_deg = 0;
    int nz = 0;
    for (int j = 0; j < n; j++) {
        uint32_t sum = 0u;
        uint32_t r = mod_pow(g_inv, (uint32_t)j, PRIME_257);
        uint32_t w = 1u;
        for (int k = 0; k < n; k++) {
            sum = mod_add(sum, mod_mul(vals_nonzero[k], w, PRIME_257), PRIME_257);
            w = mod_mul(w, r, PRIME_257);
        }
        coeffs[j] = mod_mul(sum, inv_n, PRIME_257);
        if (coeffs[j] != 0u) {
            max_deg = j;
            nz++;
        }
    }
    *nonzero_coeffs_out = nz;
    return max_deg;
}

/*
 * Lagrange interpolation at t=0 using the first M points from {1..M} in F_257.
 * Tests exact recovery and parity accuracy when M < deg(f) + 1.
 */
static uint32_t lagrange_at_zero_m(const uint32_t *xs, const uint32_t *ys, int m, uint32_t p) {
    uint32_t acc = 0u;
    for (int i = 0; i < m; i++) {
        uint32_t num = 1u;
        uint32_t den = 1u;
        for (int j = 0; j < m; j++) {
            if (i == j) continue;
            num = mod_mul(num, mod_sub(0u, xs[j], p), p);
            den = mod_mul(den, mod_sub(xs[i], xs[j], p), p);
        }
        uint32_t li = mod_mul(num, mod_inv(den, p), p);
        acc = mod_add(acc, mod_mul(ys[i], li, p), p);
    }
    return acc;
}

int main(void) {
    const uint64_t seed = 0x4445475245454241ULL;
    const int d = 2;

    /* 1. ANF degree measurement over F_2 for b = 4, 6, 8 (input dims 8, 12, 16) */
    const int bs[] = {4, 6, 8};
    int anf_deg_ro[3];
    int anf_deg_lin[3];
    int anf_deg_quad[3];

    for (int bi = 0; bi < 3; bi++) {
        int b = bs[bi];
        int n_bits = d * b;
        int size = 1 << n_bits;
        uint8_t *buf_ro = (uint8_t *)malloc((size_t)size);
        uint8_t *buf_lin = (uint8_t *)malloc((size_t)size);
        uint8_t *buf_quad = (uint8_t *)malloc((size_t)size);
        if (!buf_ro || !buf_lin || !buf_quad) {
            free(buf_ro);
            free(buf_lin);
            free(buf_quad);
            return 1;
        }
        uint32_t xmask = (1u << b) - 1u;
        for (int m = 0; m < size; m++) {
            uint32_t x = (uint32_t)m & xmask;
            uint32_t y = ((uint32_t)m >> b) & xmask;
            uint64_t st = seed ^ ((uint64_t)m * 0x9E3779B97F4A7C15ULL);
            buf_ro[m] = (uint8_t)(splitmix64_next(&st) & 1u);
            buf_lin[m] = (uint8_t)(parity_u32(x ^ y));
            buf_quad[m] = (uint8_t)(parity_u32(x & y));
        }
        anf_deg_ro[bi] = compute_anf_degree(buf_ro, n_bits);
        anf_deg_lin[bi] = compute_anf_degree(buf_lin, n_bits);
        anf_deg_quad[bi] = compute_anf_degree(buf_quad, n_bits);
        free(buf_ro);
        free(buf_lin);
        free(buf_quad);
    }

    /* 2. Exact univariate curve degree over F_257 */
    uint32_t x0 = 19u, y0 = 73u, ax = 101u, ay = 149u;
    uint32_t vals_ro[256], vals_aff[256], vals_quad[256];
    uint32_t w = 1u;
    for (int k = 0; k < 256; k++) {
        uint32_t xt = mod_add(x0, mod_mul(w, ax, PRIME_257), PRIME_257);
        uint32_t yt = mod_add(y0, mod_mul(w, ay, PRIME_257), PRIME_257);
        vals_ro[k] = ro_gate_257(seed, xt, yt);
        vals_aff[k] = affine_gate_257(xt, yt);
        vals_quad[k] = quad_gate_257(xt, yt);
        w = mod_mul(w, 3u, PRIME_257);
    }
    int nz_ro = 0, nz_aff = 0, nz_quad = 0;
    int deg_ro = exact_slice_degree_f257(vals_ro, &nz_ro);
    int deg_aff = exact_slice_degree_f257(vals_aff, &nz_aff);
    int deg_quad = exact_slice_degree_f257(vals_quad, &nz_quad);

    /* 3. Truncation cliff: try interpolating random-oracle slice with M < deg_ro + 1 */
    const int ms[] = {2, 4, 8, 16, 32, 64, 128, 256};
    const int n_ms = 8;
    const int trials = 256;
    uint32_t xs[256], ys[256];

    printf("{\n");
    printf("  \"pillar\": \"pillar2_random_oracle_degree_barrier\",\n");
    printf("  \"d\": %d,\n", d);
    printf("  \"anf_degree_sweep\": [\n");
    for (int bi = 0; bi < 3; bi++) {
        int b = bs[bi];
        printf("    {\n");
        printf("      \"b\": %d,\n", b);
        printf("      \"input_bits_db\": %d,\n", d * b);
        printf("      \"deg_anf_random_oracle\": %d,\n", anf_deg_ro[bi]);
        printf("      \"deg_anf_affine\": %d,\n", anf_deg_lin[bi]);
        printf("      \"deg_anf_quadratic\": %d\n", anf_deg_quad[bi]);
        printf("    }%s\n", (bi < 2) ? "," : "");
    }
    printf("  ],\n");

    printf("  \"f257_slice_degrees\": {\n");
    printf("    \"random_oracle\": {\"degree\": %d, \"nonzero_coeffs\": %d, \"m_min\": %d, \"c_branch\": %d},\n",
           deg_ro, nz_ro, deg_ro + 1, d * (deg_ro + 1));
    printf("    \"affine\": {\"degree\": %d, \"nonzero_coeffs\": %d, \"m_min\": %d, \"c_branch\": %d},\n",
           deg_aff, nz_aff, deg_aff + 1, d * (deg_aff + 1));
    printf("    \"quadratic\": {\"degree\": %d, \"nonzero_coeffs\": %d, \"m_min\": %d, \"c_branch\": %d}\n",
           deg_quad, nz_quad, deg_quad + 1, d * (deg_quad + 1));
    printf("  },\n");

    printf("  \"truncation_cliff_f257\": [\n");
    for (int mi = 0; mi < n_ms; mi++) {
        int m = ms[mi];
        int exact_hits = 0;
        int parity_hits = 0;
        for (int tr = 0; tr < trials; tr++) {
            uint64_t ts = seed ^ ((uint64_t)(tr + 1) * 0x94D049BB133111EBULL);
            uint32_t tx0 = (uint32_t)(splitmix64_next(&ts) % PRIME_257);
            uint32_t ty0 = (uint32_t)(splitmix64_next(&ts) % PRIME_257);
            uint32_t tax = (uint32_t)(1u + (splitmix64_next(&ts) % (PRIME_257 - 1u)));
            uint32_t tay = (uint32_t)(1u + (splitmix64_next(&ts) % (PRIME_257 - 1u)));
            uint32_t target = ro_gate_257(seed, tx0, ty0);

            for (int j = 0; j < m; j++) {
                uint32_t t = (uint32_t)(j + 1);
                xs[j] = t;
                uint32_t xt = mod_add(tx0, mod_mul(t, tax, PRIME_257), PRIME_257);
                uint32_t yt = mod_add(ty0, mod_mul(t, tay, PRIME_257), PRIME_257);
                ys[j] = ro_gate_257(seed, xt, yt);
            }
            uint32_t pred = lagrange_at_zero_m(xs, ys, m, PRIME_257);
            if (pred == target) exact_hits++;
            if (parity_u32(pred) == parity_u32(target)) parity_hits++;
        }

        /* Clean register bits required for h=6 tree at this M */
        int h_ref = 6;
        int b_ref = 8;
        int m_bits = (int)ceil(log2((double)m));
        int s_clean_est = b_ref + h_ref * m_bits;
        double t_eval_proj = pow((double)m, (double)h_ref);

        printf("    {\n");
        printf("      \"m_points\": %d,\n", m);
        printf("      \"trials\": %d,\n", trials);
        printf("      \"exact_hits\": %d,\n", exact_hits);
        printf("      \"exact_accuracy\": %.4f,\n", (double)exact_hits / (double)trials);
        printf("      \"parity_accuracy\": %.4f,\n", (double)parity_hits / (double)trials);
        printf("      \"s_clean_est_h6_b8_bits\": %d,\n", s_clean_est);
        printf("      \"projected_calls_m_pow_h6\": %.2f,\n", t_eval_proj);
        printf("      \"exceeds_d_pow_h6\": %s\n", (t_eval_proj > 64.0) ? "true" : "false");
        printf("    }%s\n", (mi < n_ms - 1) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");
    return 0;
}
