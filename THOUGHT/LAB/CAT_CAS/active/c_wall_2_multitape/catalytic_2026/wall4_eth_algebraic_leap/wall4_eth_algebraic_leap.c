/*
 * wall4_eth_algebraic_leap.c - High-Leap C-Wall 4 Strike
 * (Weak ETH: 2^{O(n^{1-eps})} 3-SAT via Composite-Modulus Probabilistic
 * Polynomials, Fast Walsh-Hadamard / Mobius Evaluation, PPSZ D-Bounded
 * Resolution + F_2-Linear Preprocessing, and Catalytic SHA-256 Audit)
 *
 * MOONSHOT_BRANCH: c_wall_4_eth_algebraic_leap
 * CORE_TARGET: weak_eth_3sat_algebraic_ppsz_barrier
 * BRANCH_STATUS: OPEN
 *
 * Pure C99 + libm (-std=c99 -O3 -Wall -Wextra -Werror -lm), 7-bit ASCII.
 * Date: 2026-12-17
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* =========================================================================
 * 1. Deterministic PRNG (splitmix64)
 * ========================================================================= */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint32_t rng_range(uint64_t *state, uint32_t bound) {
    return (uint32_t)(splitmix64_next(state) % (uint64_t)bound);
}

/* =========================================================================
 * 2. FIPS 180-4 SHA-256 (Exact Self-Contained C99 Implementation)
 * ========================================================================= */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} sha256_ctx_t;

static const uint32_t SHA256_K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; i++) {
        m[i] = ((uint32_t)data[i * 4] << 24) |
               ((uint32_t)data[i * 4 + 1] << 16) |
               ((uint32_t)data[i * 4 + 2] << 8) |
               ((uint32_t)data[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }

    uint32_t a = ctx->state[0];
    uint32_t b = ctx->state[1];
    uint32_t c = ctx->state[2];
    uint32_t d = ctx->state[3];
    uint32_t e = ctx->state[4];
    uint32_t f = ctx->state[5];
    uint32_t g = ctx->state[6];
    uint32_t h = ctx->state[7];

    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void sha256_init(sha256_ctx_t *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667U;
    ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U;
    ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU;
    ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU;
    ctx->state[7] = 0x5be0cd19U;
}

static void sha256_update(sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(sha256_ctx_t *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;

    ctx->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00;

    for (int j = 0; j < 8; j++) {
        ctx->data[63 - j] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xffU);
    }
    sha256_transform(ctx, ctx->data);

    for (int j = 0; j < 8; j++) {
        hash[j * 4 + 0] = (uint8_t)((ctx->state[j] >> 24) & 0xffU);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xffU);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xffU);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xffU);
    }
}

static void sha256_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    sha256_ctx_t ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex[i * 2] = hex[(digest[i] >> 4) & 0xf];
        out_hex[i * 2 + 1] = hex[digest[i] & 0xf];
    }
    out_hex[64] = '\0';
}

/* =========================================================================
 * 3. 3-CNF Formula Representation & Generators
 * ========================================================================= */
#define MAX_VARS 64
#define MAX_CLAUSES 512

typedef struct {
    int var[3];   /* 0..n-1 */
    int sign[3];  /* 0 = positive literal x_v, 1 = negated literal !x_v */
} clause3_t;

typedef struct {
    int n;
    int m;
    clause3_t cl[MAX_CLAUSES];
} cnf3_t;

static inline int clause3_violated(const clause3_t *c, uint64_t x) {
    int f0 = (((x >> c->var[0]) & 1ULL) == (uint64_t)c->sign[0]);
    int f1 = (((x >> c->var[1]) & 1ULL) == (uint64_t)c->sign[1]);
    int f2 = (((x >> c->var[2]) & 1ULL) == (uint64_t)c->sign[2]);
    return f0 & f1 & f2;
}

static inline int clause3_num_true(const clause3_t *c, uint64_t x) {
    int t0 = (((x >> c->var[0]) & 1ULL) != (uint64_t)c->sign[0]);
    int t1 = (((x >> c->var[1]) & 1ULL) != (uint64_t)c->sign[1]);
    int t2 = (((x >> c->var[2]) & 1ULL) != (uint64_t)c->sign[2]);
    return t0 + t1 + t2;
}

static int cnf3_count_violated(const cnf3_t *f, uint64_t x) {
    int v = 0;
    for (int j = 0; j < f->m; j++) {
        v += clause3_violated(&f->cl[j], x);
    }
    return v;
}

static void sample_3_distinct(uint64_t *rng, int n, int out[3]) {
    out[0] = (int)rng_range(rng, (uint32_t)n);
    do { out[1] = (int)rng_range(rng, (uint32_t)n); } while (out[1] == out[0]);
    do { out[2] = (int)rng_range(rng, (uint32_t)n); } while (out[2] == out[0] || out[2] == out[1]);
}

/* Planted Critical 3-SAT: plants x_star, guarantees >= 1 critical clause per
 * variable, then fills remaining clauses with random 3-clauses satisfied by
 * x_star up to m = round(4.26 * n). */
static void gen_planted_critical_3sat(int n, int m, uint64_t seed, cnf3_t *f, uint64_t *x_star_out) {
    uint64_t rng = seed;
    uint64_t x_star = splitmix64_next(&rng) & ((n == 64) ? ~0ULL : ((1ULL << n) - 1ULL));
    *x_star_out = x_star;
    f->n = n;
    f->m = m;

    int j = 0;
    for (int i = 0; i < n && j < m; i++, j++) {
        int v1, v2;
        do { v1 = (int)rng_range(&rng, (uint32_t)n); } while (v1 == i);
        do { v2 = (int)rng_range(&rng, (uint32_t)n); } while (v2 == i || v2 == v1);
        f->cl[j].var[0] = i;
        f->cl[j].var[1] = v1;
        f->cl[j].var[2] = v2;
        f->cl[j].sign[0] = 1 - (int)((x_star >> i) & 1ULL);
        f->cl[j].sign[1] = (int)((x_star >> v1) & 1ULL);
        f->cl[j].sign[2] = (int)((x_star >> v2) & 1ULL);
    }
    for (; j < m; j++) {
        int vars[3];
        sample_3_distinct(&rng, n, vars);
        clause3_t c;
        c.var[0] = vars[0]; c.var[1] = vars[1]; c.var[2] = vars[2];
        do {
            uint32_t s = (uint32_t)(splitmix64_next(&rng) & 7ULL);
            c.sign[0] = (int)(s & 1U);
            c.sign[1] = (int)((s >> 1) & 1U);
            c.sign[2] = (int)((s >> 2) & 1U);
        } while (clause3_violated(&c, x_star));
        f->cl[j] = c;
    }
}

/* Minimal-Critical Planted 3-SAT (exact PPSZ critical-clause-tree regime):
 * Every variable has EXACTLY 1 critical clause (1 true literal under x_star),
 * and the remaining m - n clauses have >= 2 true literals under x_star (so
 * they constrain distant assignments without adding extra critical clauses). */
static void gen_minimal_critical_3sat(int n, int m, uint64_t seed, cnf3_t *f, uint64_t *x_star_out) {
    uint64_t rng = seed;
    uint64_t x_star = splitmix64_next(&rng) & ((n == 64) ? ~0ULL : ((1ULL << n) - 1ULL));
    *x_star_out = x_star;
    f->n = n;
    f->m = m;

    int j = 0;
    for (int i = 0; i < n && j < m; i++, j++) {
        int v1, v2;
        do { v1 = (int)rng_range(&rng, (uint32_t)n); } while (v1 == i);
        do { v2 = (int)rng_range(&rng, (uint32_t)n); } while (v2 == i || v2 == v1);
        f->cl[j].var[0] = i;
        f->cl[j].var[1] = v1;
        f->cl[j].var[2] = v2;
        f->cl[j].sign[0] = 1 - (int)((x_star >> i) & 1ULL);
        f->cl[j].sign[1] = (int)((x_star >> v1) & 1ULL);
        f->cl[j].sign[2] = (int)((x_star >> v2) & 1ULL);
    }
    for (; j < m; j++) {
        int vars[3];
        sample_3_distinct(&rng, n, vars);
        clause3_t c;
        c.var[0] = vars[0]; c.var[1] = vars[1]; c.var[2] = vars[2];
        do {
            uint32_t s = (uint32_t)(splitmix64_next(&rng) & 7ULL);
            c.sign[0] = (int)(s & 1U);
            c.sign[1] = (int)((s >> 1) & 1U);
            c.sign[2] = (int)((s >> 2) & 1U);
        } while (clause3_num_true(&c, x_star) < 2);
        f->cl[j] = c;
    }
}

static void gen_random_critical_3sat(int n, int m, uint64_t seed, cnf3_t *f) {
    uint64_t rng = seed;
    f->n = n;
    f->m = m;
    for (int j = 0; j < m; j++) {
        int vars[3];
        sample_3_distinct(&rng, n, vars);
        uint32_t s = (uint32_t)(splitmix64_next(&rng) & 7ULL);
        f->cl[j].var[0] = vars[0];
        f->cl[j].var[1] = vars[1];
        f->cl[j].var[2] = vars[2];
        f->cl[j].sign[0] = (int)(s & 1U);
        f->cl[j].sign[1] = (int)((s >> 1) & 1U);
        f->cl[j].sign[2] = (int)((s >> 2) & 1U);
    }
}

/* Full-rank Pure 3-XOR-SAT positive control encoded as 3-CNF (4 clauses per 3-XOR). */
static void gen_pure_3xor_3cnf(int n, uint64_t seed, cnf3_t *f, uint64_t *x_star_out) {
    uint64_t rng = seed;
    uint64_t x_star = splitmix64_next(&rng) & ((1ULL << n) - 1ULL);
    *x_star_out = x_star;
    f->n = n;
    f->m = 0;

    uint64_t basis[64];
    int piv[64];
    int rank = 0;
    while (rank < n && f->m + 4 <= MAX_CLAUSES) {
        int v[3];
        sample_3_distinct(&rng, n, v);
        uint64_t row = (1ULL << v[0]) | (1ULL << v[1]) | (1ULL << v[2]);
        uint64_t tmp = row;
        for (int i = 0; i < rank; i++) {
            if ((tmp >> piv[i]) & 1ULL) tmp ^= basis[i];
        }
        if (tmp == 0ULL) continue; /* linearly dependent, resample */
        int p = 0;
        while (((tmp >> p) & 1ULL) == 0ULL) p++;
        basis[rank] = tmp;
        piv[rank] = p;
        rank++;

        int rhs = (int)(((x_star >> v[0]) ^ (x_star >> v[1]) ^ (x_star >> v[2])) & 1ULL);
        for (int mask = 0; mask < 8; mask++) {
            int par = ((mask & 1) ^ ((mask >> 1) & 1) ^ ((mask >> 2) & 1));
            if (par != rhs) {
                clause3_t c;
                c.var[0] = v[0]; c.var[1] = v[1]; c.var[2] = v[2];
                c.sign[0] = (mask & 1);
                c.sign[1] = ((mask >> 1) & 1);
                c.sign[2] = ((mask >> 2) & 1);
                f->cl[f->m++] = c;
            }
        }
    }
}

/* =========================================================================
 * 4. Pillar 1: Fast Mobius Transform, Walsh-Hadamard Transform,
 *    Razborov-Smolensky (F_2, F_3), and BBR Composite-Modulus (Z/6Z)
 * ========================================================================= */

static int popcount32(uint32_t x) {
    int c = 0;
    while (x) { x &= (x - 1U); c++; }
    return c;
}

static void fmt_forward_mod(uint8_t *a, int n, int mod) {
    size_t N = (size_t)1 << n;
    for (int bit = 0; bit < n; bit++) {
        size_t step = (size_t)1 << bit;
        for (size_t i = 0; i < N; i += (step << 1)) {
            for (size_t j = 0; j < step; j++) {
                int v = (int)a[i + j + step] - (int)a[i + j];
                if (v < 0) v += mod;
                a[i + j + step] = (uint8_t)v;
            }
        }
    }
}

static void fmt_inverse_mod(uint8_t *a, int n, int mod) {
    size_t N = (size_t)1 << n;
    for (int bit = 0; bit < n; bit++) {
        size_t step = (size_t)1 << bit;
        for (size_t i = 0; i < N; i += (step << 1)) {
            for (size_t j = 0; j < step; j++) {
                int v = (int)a[i + j + step] + (int)a[i + j];
                if (v >= mod) v -= mod;
                a[i + j + step] = (uint8_t)v;
            }
        }
    }
}

static void fwht_int64(int64_t *a, int n) {
    size_t N = (size_t)1 << n;
    for (int bit = 0; bit < n; bit++) {
        size_t step = (size_t)1 << bit;
        for (size_t i = 0; i < N; i += (step << 1)) {
            for (size_t j = 0; j < step; j++) {
                int64_t u = a[i + j];
                int64_t v = a[i + j + step];
                a[i + j] = u + v;
                a[i + j + step] = u - v;
            }
        }
    }
}

static void measure_anf_mod(const uint8_t *tt, int n, int mod, int *deg_out, size_t *supp_out) {
    size_t N = (size_t)1 << n;
    uint8_t *buf = (uint8_t *)malloc(N);
    if (!buf) { fprintf(stderr, "OOM\n"); exit(1); }
    memcpy(buf, tt, N);
    fmt_forward_mod(buf, n, mod);
    int max_d = -1;
    size_t supp = 0;
    for (size_t mask = 0; mask < N; mask++) {
        if (buf[mask] != 0) {
            supp++;
            int d = popcount32((uint32_t)mask);
            if (d > max_d) max_d = d;
        }
    }
    free(buf);
    *deg_out = max_d;
    *supp_out = supp;
}

static void choose_bbr_params(int m, int *t2_out, int *t3_out, int *dy_out) {
    int best_dy = 1000000000;
    int best_t2 = 1, best_t3 = 1;
    for (int t2 = 1; t2 <= 24; t2++) {
        int64_t p2 = 1LL << t2;
        int64_t p3 = 1;
        for (int t3 = 1; t3 <= 16; t3++) {
            p3 *= 3;
            if (p2 * p3 > (int64_t)m) {
                int dy = (int)((p2 - 1 > p3 - 1) ? (p2 - 1) : (p3 - 1));
                if (dy < best_dy) {
                    best_dy = dy;
                    best_t2 = t2;
                    best_t3 = t3;
                }
                break;
            }
        }
    }
    *t2_out = best_t2;
    *t3_out = best_t3;
    *dy_out = best_dy;
}

static inline uint8_t eval_bbr_mod6(int S, int p2, int p3) {
    int q2 = (S % p2 == 0) ? 0 : 1;
    int q3 = (S % p3 == 0) ? 0 : 1;
    return (uint8_t)((3 * q2 + 4 * q3) % 6);
}

static double log2_comb_le(int n, int d) {
    if (d >= n) return (double)n;
    if (d <= 0) return 0.0;
    double max_log = 0.0;
    double *terms = (double *)malloc((size_t)(d + 1) * sizeof(double));
    if (!terms) { fprintf(stderr, "OOM\n"); exit(1); }
    for (int k = 0; k <= d; k++) {
        double lg = lgamma((double)(n + 1)) - lgamma((double)(k + 1)) - lgamma((double)(n - k + 1));
        terms[k] = lg / log(2.0);
        if (terms[k] > max_log) max_log = terms[k];
    }
    double sum = 0.0;
    for (int k = 0; k <= d; k++) {
        sum += pow(2.0, terms[k] - max_log);
    }
    free(terms);
    return max_log + log2(sum);
}

static void run_pillar1(FILE *out) {
    fprintf(out, "  \"pillar1_polynomial_method\": {\n");

    const int ns[] = {12, 14, 16, 18, 20, 22};
    const int num_ns = (int)(sizeof(ns) / sizeof(ns[0]));

    fprintf(out, "    \"empirical_sweep\": [\n");
    for (int idx = 0; idx < num_ns; idx++) {
        int n = ns[idx];
        int m = (int)llround(4.26 * (double)n);
        size_t N = (size_t)1 << n;

        /* Find a planted critical 3-SAT instance with UNIQUE solution (sat == 1)
         * so the CRT Strong-Representation Degree == n theorem is tested cleanly. */
        cnf3_t f_planted, f_rand;
        uint64_t x_star = 0;
        size_t sat_planted = 0;
        for (uint64_t attempt = 0; attempt < 32; attempt++) {
            gen_planted_critical_3sat(n, m, 0x1000ULL + (uint64_t)n * 31ULL + attempt * 997ULL, &f_planted, &x_star);
            sat_planted = 0;
            for (size_t x = 0; x < N; x++) {
                if (cnf3_count_violated(&f_planted, (uint64_t)x) == 0) {
                    sat_planted++;
                    if (sat_planted > 1) break;
                }
            }
            if (sat_planted == 1) break;
        }
        gen_random_critical_3sat(n, m, 0x2000ULL + (uint64_t)n * 37ULL, &f_rand);

        uint8_t *tt_f2_r2 = (uint8_t *)malloc(N);
        uint8_t *tt_f2_r4 = (uint8_t *)malloc(N);
        uint8_t *tt_f3_r2 = (uint8_t *)malloc(N);
        uint8_t *tt_bbr = (uint8_t *)malloc(N);
        uint8_t *tt_strong = (uint8_t *)malloc(N);
        if (!tt_f2_r2 || !tt_f2_r4 || !tt_f3_r2 || !tt_bbr || !tt_strong) {
            fprintf(stderr, "OOM\n"); exit(1);
        }

        uint64_t rs_rng = 0x5555ULL + (uint64_t)n * 17ULL;
        uint8_t a_f2[4][MAX_CLAUSES];
        uint8_t a_f3[2][MAX_CLAUSES];
        for (int t = 0; t < 4; t++) {
            for (int j = 0; j < m; j++) {
                a_f2[t][j] = (uint8_t)(splitmix64_next(&rs_rng) & 1ULL);
            }
        }
        for (int t = 0; t < 2; t++) {
            for (int j = 0; j < m; j++) {
                a_f3[t][j] = (uint8_t)(splitmix64_next(&rs_rng) % 3ULL);
            }
        }

        int t2 = 0, t3 = 0, dy = 0;
        choose_bbr_params(m, &t2, &t3, &dy);
        int p2 = 1 << t2;
        int p3 = 1;
        for (int k = 0; k < t3; k++) p3 *= 3;

        sat_planted = 0;
        size_t sat_rand = 0;
        size_t tp_f2_r2 = 0, fp_f2_r2 = 0;
        size_t tp_f2_r4 = 0, fp_f2_r4 = 0;
        size_t tp_f3_r2 = 0, fp_f3_r2 = 0;
        size_t tp_bbr = 0, fp_bbr = 0, fn_bbr = 0;

        for (size_t x = 0; x < N; x++) {
            int S = 0;
            int l_f2[4] = {0, 0, 0, 0};
            int l_f3[2] = {0, 0};
            for (int j = 0; j < m; j++) {
                int u = clause3_violated(&f_planted.cl[j], (uint64_t)x);
                if (u) {
                    S++;
                    l_f2[0] ^= a_f2[0][j];
                    l_f2[1] ^= a_f2[1][j];
                    l_f2[2] ^= a_f2[2][j];
                    l_f2[3] ^= a_f2[3][j];
                    l_f3[0] += a_f3[0][j];
                    l_f3[1] += a_f3[1][j];
                }
            }
            int is_sat = (S == 0);
            if (is_sat) sat_planted++;
            tt_strong[x] = (uint8_t)is_sat;

            uint8_t v_f2_r2 = (uint8_t)((1 - l_f2[0]) & (1 - l_f2[1]));
            uint8_t v_f2_r4 = (uint8_t)(v_f2_r2 & (1 - l_f2[2]) & (1 - l_f2[3]));
            tt_f2_r2[x] = v_f2_r2;
            tt_f2_r4[x] = v_f2_r4;
            if (is_sat) { tp_f2_r2 += v_f2_r2; tp_f2_r4 += v_f2_r4; }
            else { fp_f2_r2 += v_f2_r2; fp_f2_r4 += v_f2_r4; }

            int r0 = l_f3[0] % 3;
            int r1 = l_f3[1] % 3;
            uint8_t v_f3_r2 = (uint8_t)((r0 == 0 && r1 == 0) ? 1 : 0);
            tt_f3_r2[x] = v_f3_r2;
            if (is_sat) tp_f3_r2 += v_f3_r2;
            else fp_f3_r2 += v_f3_r2;

            uint8_t v_bbr = eval_bbr_mod6(S, p2, p3);
            tt_bbr[x] = v_bbr;
            if (is_sat) {
                if (v_bbr == 0) tp_bbr++;
                else fn_bbr++;
            } else {
                if (v_bbr == 0) fp_bbr++;
            }

            if (cnf3_count_violated(&f_rand, (uint64_t)x) == 0) {
                sat_rand++;
            }
        }

        int deg_f2_r2 = 0, deg_f2_r4 = 0, deg_f3_r2 = 0, deg_bbr = 0;
        size_t supp_f2_r2 = 0, supp_f2_r4 = 0, supp_f3_r2 = 0, supp_bbr = 0;
        measure_anf_mod(tt_f2_r2, n, 2, &deg_f2_r2, &supp_f2_r2);
        measure_anf_mod(tt_f2_r4, n, 2, &deg_f2_r4, &supp_f2_r4);
        measure_anf_mod(tt_f3_r2, n, 3, &deg_f3_r2, &supp_f3_r2);
        measure_anf_mod(tt_bbr, n, 6, &deg_bbr, &supp_bbr);

        int deg_strong_f2 = 0, deg_strong_f3 = 0, deg_strong_z6 = 0;
        size_t supp_strong_f2 = 0, supp_strong_f3 = 0, supp_strong_z6 = 0;
        measure_anf_mod(tt_strong, n, 2, &deg_strong_f2, &supp_strong_f2);
        measure_anf_mod(tt_strong, n, 3, &deg_strong_f3, &supp_strong_f3);
        measure_anf_mod(tt_strong, n, 6, &deg_strong_z6, &supp_strong_z6);

        double parseval_err = -1.0;
        double low_deg_wht_frac = -1.0;
        if (n <= 18) {
            int64_t *wht = (int64_t *)malloc(N * sizeof(int64_t));
            if (!wht) { fprintf(stderr, "OOM\n"); exit(1); }
            for (size_t x = 0; x < N; x++) wht[x] = (int64_t)tt_strong[x];
            fwht_int64(wht, n);
            double total_e = 0.0, low_e = 0.0;
            int low_d = (int)floor(sqrt((double)n));
            double invN = 1.0 / (double)N;
            for (size_t mask = 0; mask < N; mask++) {
                double fhat = (double)wht[mask] * invN;
                double sq = fhat * fhat;
                total_e += sq;
                if (popcount32((uint32_t)mask) <= low_d) low_e += sq;
            }
            double expected_e = (double)sat_planted * invN;
            parseval_err = fabs(total_e - expected_e);
            low_deg_wht_frac = (total_e > 0.0) ? (low_e / total_e) : 0.0;
            free(wht);
        }

        fprintf(out, "      {\n");
        fprintf(out, "        \"n\": %d, \"m\": %d, \"N_domain\": %zu,\n", n, m, N);
        fprintf(out, "        \"planted_sat_count\": %zu, \"random_sat_count\": %zu,\n", sat_planted, sat_rand);
        fprintf(out, "        \"f2_rs_r2\": {\"theory_deg_cap\": %d, \"exact_deg\": %d, \"monomials\": %zu, \"tp\": %zu, \"fp\": %zu, \"expected_fp\": %.2f},\n",
                (6 < n ? 6 : n), deg_f2_r2, supp_f2_r2, tp_f2_r2, fp_f2_r2, (double)(N - sat_planted) / 4.0);
        fprintf(out, "        \"f2_rs_r4\": {\"theory_deg_cap\": %d, \"exact_deg\": %d, \"monomials\": %zu, \"tp\": %zu, \"fp\": %zu, \"expected_fp\": %.2f},\n",
                (12 < n ? 12 : n), deg_f2_r4, supp_f2_r4, tp_f2_r4, fp_f2_r4, (double)(N - sat_planted) / 16.0);
        fprintf(out, "        \"f3_rs_r2\": {\"theory_deg_cap\": %d, \"exact_deg\": %d, \"monomials\": %zu, \"tp\": %zu, \"fp\": %zu, \"expected_fp\": %.2f},\n",
                (12 < n ? 12 : n), deg_f3_r2, supp_f3_r2, tp_f3_r2, fp_f3_r2, (double)(N - sat_planted) / 9.0);
        fprintf(out, "        \"z6_bbr_weak\": {\"t2\": %d, \"t3\": %d, \"modulus_period\": %d, \"clause_deg_Dy\": %d, \"var_deg_bound\": %d, \"exact_deg\": %d, \"monomials\": %zu, \"tp\": %zu, \"fp\": %zu, \"fn\": %zu},\n",
                t2, t3, p2 * p3, dy, (3 * dy < n ? 3 * dy : n), deg_bbr, supp_bbr, tp_bbr, fp_bbr, fn_bbr);
        fprintf(out, "        \"strong_indicator_conservation\": {\"deg_f2\": %d, \"deg_f3\": %d, \"deg_z6\": %d, \"supp_f2\": %zu, \"supp_z6\": %zu},\n",
                deg_strong_f2, deg_strong_f3, deg_strong_z6, supp_strong_f2, supp_strong_z6);
        fprintf(out, "        \"wht_parseval_err\": %.12e, \"wht_low_deg_energy_frac\": %.12f\n",
                parseval_err, low_deg_wht_frac);
        fprintf(out, "      }%s\n", (idx + 1 < num_ns) ? "," : "");

        free(tt_f2_r2);
        free(tt_f2_r4);
        free(tt_f3_r2);
        free(tt_bbr);
        free(tt_strong);
    }
    fprintf(out, "    ],\n");

    const int asym_ns[] = {12, 16, 22, 64, 128, 256, 512, 1024, 2048, 4096, 16384, 65536};
    const int num_asym = (int)(sizeof(asym_ns) / sizeof(asym_ns[0]));
    fprintf(out, "    \"asymptotic_bbr_conservation\": [\n");
    for (int i = 0; i < num_asym; i++) {
        int n = asym_ns[i];
        int m = (int)llround(4.26 * (double)n);
        int t2 = 0, t3 = 0, dy = 0;
        choose_bbr_params(m, &t2, &t3, &dy);
        int d_bbr = (3 * dy < n) ? (3 * dy) : n;
        double log2_monom = log2_comb_le(n, d_bbr);
        double log2_fmt_ops = (double)n + log2((double)n);
        fprintf(out, "      {\"n\": %d, \"m\": %d, \"t2\": %d, \"t3\": %d, \"Dy\": %d, \"d_bbr_var\": %d, \"sublinear_deg\": %s, \"log2_monomials\": %.4f, \"monom_exponent_ratio\": %.6f, \"strong_indicator_deg\": %d, \"log2_fmt_eval_ops\": %.4f}%s\n",
                n, m, t2, t3, dy, d_bbr, (d_bbr < n ? "true" : "false"),
                log2_monom, log2_monom / (double)n, n, log2_fmt_ops,
                (i + 1 < num_asym) ? "," : "");
    }
    fprintf(out, "    ]\n");
    fprintf(out, "  },\n");
}

/* =========================================================================
 * 5. Pillar 2: Exact PPSZ (D = 1, 2, 3 Bounded Resolution) +
 *    F_2-Linear / XOR-Clause Algebraic Preprocessing
 * ========================================================================= */

#define MAX_RES_CLAUSES 4096

typedef struct {
    uint64_t pos;
    uint64_t neg;
    int width;
} bclause_t;

typedef struct {
    int n;
    int count;
    bclause_t cl[MAX_RES_CLAUSES];
} bcnf_t;

static int popcount64(uint64_t x) {
    int c = 0;
    while (x) { x &= (x - 1ULL); c++; }
    return c;
}

static int ctz64(uint64_t x) {
    int c = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; c++; }
    return c;
}

static int bcnf_contains(const bcnf_t *bc, uint64_t pos, uint64_t neg) {
    for (int i = 0; i < bc->count; i++) {
        if (bc->cl[i].pos == pos && bc->cl[i].neg == neg) return 1;
    }
    return 0;
}

static void bcnf_from_cnf3(const cnf3_t *f, bcnf_t *bc) {
    bc->n = f->n;
    bc->count = 0;
    for (int j = 0; j < f->m; j++) {
        uint64_t pos = 0, neg = 0;
        for (int k = 0; k < 3; k++) {
            uint64_t bit = 1ULL << f->cl[j].var[k];
            if (f->cl[j].sign[k] == 0) pos |= bit;
            else neg |= bit;
        }
        if ((pos & neg) != 0ULL) continue;
        if (!bcnf_contains(bc, pos, neg) && bc->count < MAX_RES_CLAUSES) {
            bc->cl[bc->count].pos = pos;
            bc->cl[bc->count].neg = neg;
            bc->cl[bc->count].width = popcount64(pos | neg);
            bc->count++;
        }
    }
}

static int bcnf_bounded_resolution(bcnf_t *bc, int D, int max_new) {
    if (D <= 1) return 0;
    int added = 0;
    int start = 0;
    for (int round = 0; round < 3; round++) {
        int cur_count = bc->count;
        int added_this_round = 0;
        for (int i = start; i < cur_count && added < max_new && bc->count < MAX_RES_CLAUSES; i++) {
            for (int j = 0; j < i && added < max_new && bc->count < MAX_RES_CLAUSES; j++) {
                uint64_t comp = (bc->cl[i].pos & bc->cl[j].neg) | (bc->cl[i].neg & bc->cl[j].pos);
                if (comp == 0ULL || (comp & (comp - 1ULL)) != 0ULL) continue;
                uint64_t rpos = (bc->cl[i].pos | bc->cl[j].pos) & ~comp;
                uint64_t rneg = (bc->cl[i].neg | bc->cl[j].neg) & ~comp;
                if ((rpos & rneg) != 0ULL) continue;
                int w = popcount64(rpos | rneg);
                if (w > 0 && w <= D) {
                    if (!bcnf_contains(bc, rpos, rneg)) {
                        bc->cl[bc->count].pos = rpos;
                        bc->cl[bc->count].neg = rneg;
                        bc->cl[bc->count].width = w;
                        bc->count++;
                        added++;
                        added_this_round++;
                    }
                }
            }
        }
        if (added_this_round == 0) break;
        start = cur_count;
    }
    return added;
}

typedef struct {
    int xor2_found;
    int xor3_found;
    int f2_rank;
    int forced_vars;
    uint64_t forced_mask;
    uint64_t forced_val;
    int pivot_count;
    uint64_t basis_lhs[64];
    int basis_rhs[64];
    int basis_piv[64];
} xor_preproc_t;

static void f2_insert_row(xor_preproc_t *xp, uint64_t lhs, int rhs) {
    for (int i = 0; i < xp->pivot_count; i++) {
        if ((lhs >> xp->basis_piv[i]) & 1ULL) {
            lhs ^= xp->basis_lhs[i];
            rhs ^= xp->basis_rhs[i];
        }
    }
    if (lhs != 0ULL) {
        int piv = ctz64(lhs);
        for (int i = 0; i < xp->pivot_count; i++) {
            if ((xp->basis_lhs[i] >> piv) & 1ULL) {
                xp->basis_lhs[i] ^= lhs;
                xp->basis_rhs[i] ^= rhs;
            }
        }
        xp->basis_lhs[xp->pivot_count] = lhs;
        xp->basis_rhs[xp->pivot_count] = rhs;
        xp->basis_piv[xp->pivot_count] = piv;
        xp->pivot_count++;
    }
}

static void extract_f2_xor_system(const bcnf_t *bc, xor_preproc_t *xp) {
    memset(xp, 0, sizeof(*xp));
    for (int i = 0; i < bc->count; i++) {
        if (bc->cl[i].width != 2) continue;
        uint64_t vars = bc->cl[i].pos | bc->cl[i].neg;
        for (int j = i + 1; j < bc->count; j++) {
            if (bc->cl[j].width != 2) continue;
            if (bc->cl[j].pos == bc->cl[i].neg && bc->cl[j].neg == bc->cl[i].pos) {
                int parity_forbidden = popcount64(bc->cl[i].neg) & 1;
                int rhs = 1 ^ parity_forbidden;
                xp->xor2_found++;
                f2_insert_row(xp, vars, rhs);
            }
        }
    }
    for (int i = 0; i < bc->count; i++) {
        if (bc->cl[i].width != 3) continue;
        uint64_t vars = bc->cl[i].pos | bc->cl[i].neg;
        int seen_before = 0;
        for (int k = 0; k < i; k++) {
            if (bc->cl[k].width == 3 && (bc->cl[k].pos | bc->cl[k].neg) == vars) {
                seen_before = 1;
                break;
            }
        }
        if (seen_before) continue;
        int even_forbid = 0, odd_forbid = 0;
        for (int j = i; j < bc->count; j++) {
            if (bc->cl[j].width == 3 && (bc->cl[j].pos | bc->cl[j].neg) == vars) {
                int par = popcount64(bc->cl[j].neg) & 1;
                if (par == 0) even_forbid++;
                else odd_forbid++;
            }
        }
        if (even_forbid == 4) {
            xp->xor3_found++;
            f2_insert_row(xp, vars, 1);
        }
        if (odd_forbid == 4) {
            xp->xor3_found++;
            f2_insert_row(xp, vars, 0);
        }
    }
    xp->f2_rank = xp->pivot_count;
    for (int i = 0; i < xp->pivot_count; i++) {
        if (popcount64(xp->basis_lhs[i]) == 1) {
            int v = xp->basis_piv[i];
            xp->forced_mask |= (1ULL << v);
            if (xp->basis_rhs[i]) xp->forced_val |= (1ULL << v);
            xp->forced_vars++;
        }
    }
}

static int propagate_up_and_xor(const bcnf_t *bc, const xor_preproc_t *xp,
                                uint64_t *assigned, uint64_t *val) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i < bc->count; i++) {
            uint64_t pos = bc->cl[i].pos;
            uint64_t neg = bc->cl[i].neg;
            if (((pos & (*assigned) & (*val)) != 0ULL) ||
                ((neg & (*assigned) & (~(*val))) != 0ULL)) {
                continue;
            }
            uint64_t unass = (pos | neg) & (~(*assigned));
            if (unass == 0ULL) return 0;
            if ((unass & (unass - 1ULL)) == 0ULL) {
                *assigned |= unass;
                if (pos & unass) *val |= unass;
                else *val &= ~unass;
                changed = 1;
            }
        }
        if (xp && xp->pivot_count > 0) {
            for (int i = 0; i < xp->pivot_count; i++) {
                uint64_t lhs = xp->basis_lhs[i];
                uint64_t unass = lhs & (~(*assigned));
                if (unass == 0ULL) {
                    int par = popcount64(lhs & (*val)) & 1;
                    if (par != xp->basis_rhs[i]) return 0;
                } else if ((unass & (unass - 1ULL)) == 0ULL) {
                    int par = popcount64(lhs & (*assigned) & (*val)) & 1;
                    int need = xp->basis_rhs[i] ^ par;
                    *assigned |= unass;
                    if (need) *val |= unass;
                    else *val &= ~unass;
                    changed = 1;
                }
            }
        }
    }
    return 1;
}

static int ppsz_guided_guesses(const bcnf_t *bc, const xor_preproc_t *xp,
                               uint64_t x_star, uint64_t *rng) {
    int n = bc->n;
    int perm[64];
    for (int i = 0; i < n; i++) perm[i] = i;
    for (int i = n - 1; i > 0; i--) {
        int j = (int)rng_range(rng, (uint32_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    uint64_t assigned = 0ULL;
    uint64_t val = 0ULL;
    if (!propagate_up_and_xor(bc, xp, &assigned, &val)) return n;

    int guesses = 0;
    for (int idx = 0; idx < n; idx++) {
        int v = perm[idx];
        uint64_t bit = 1ULL << v;
        if (assigned & bit) continue;
        guesses++;
        assigned |= bit;
        if ((x_star >> v) & 1ULL) val |= bit;
        else val &= ~bit;
        if (!propagate_up_and_xor(bc, xp, &assigned, &val)) return n;
    }
    return guesses;
}

static int ppsz_unguided_trial(const bcnf_t *bc, const xor_preproc_t *xp,
                               uint64_t *rng, uint64_t *sol_out) {
    int n = bc->n;
    int perm[64];
    for (int i = 0; i < n; i++) perm[i] = i;
    for (int i = n - 1; i > 0; i--) {
        int j = (int)rng_range(rng, (uint32_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    uint64_t assigned = 0ULL;
    uint64_t val = 0ULL;
    if (!propagate_up_and_xor(bc, xp, &assigned, &val)) return 0;

    for (int idx = 0; idx < n; idx++) {
        int v = perm[idx];
        uint64_t bit = 1ULL << v;
        if (assigned & bit) continue;
        assigned |= bit;
        if (splitmix64_next(rng) & 1ULL) val |= bit;
        else val &= ~bit;
        if (!propagate_up_and_xor(bc, xp, &assigned, &val)) return 0;
    }
    *sol_out = val;
    return 1;
}

typedef struct {
    double mean_guess_frac;
    double exact_p_est;
    double c_eff;
    double unguided_p;
    int unguided_hits;
    int unguided_trials;
    int resolved_clauses;
    int xor_rank;
} ppsz_stats_t;

static void eval_ppsz_mode(const cnf3_t *f, uint64_t x_star, int D, int use_xor,
                           int guided_trials, int unguided_trials, uint64_t seed,
                           ppsz_stats_t *st) {
    bcnf_t bc;
    bcnf_from_cnf3(f, &bc);
    int added = bcnf_bounded_resolution(&bc, D, (D == 2) ? 1024 : 2048);
    xor_preproc_t xp;
    memset(&xp, 0, sizeof(xp));
    if (use_xor) {
        extract_f2_xor_system(&bc, &xp);
    }

    uint64_t rng = seed;
    double sum_g = 0.0;
    double sum_p = 0.0;
    for (int t = 0; t < guided_trials; t++) {
        int g = ppsz_guided_guesses(&bc, use_xor ? &xp : NULL, x_star, &rng);
        sum_g += (double)g;
        sum_p += ldexp(1.0, -g);
    }
    st->mean_guess_frac = (sum_g / (double)guided_trials) / (double)f->n;
    st->exact_p_est = sum_p / (double)guided_trials;
    st->c_eff = (st->exact_p_est > 0.0) ? (-log2(st->exact_p_est) / (double)f->n) : 1.0;
    st->resolved_clauses = added;
    st->xor_rank = xp.f2_rank;

    int hits = 0;
    for (int t = 0; t < unguided_trials; t++) {
        uint64_t sol = 0;
        if (ppsz_unguided_trial(&bc, use_xor ? &xp : NULL, &rng, &sol)) {
            if (cnf3_count_violated(f, sol) == 0) hits++;
        }
    }
    st->unguided_hits = hits;
    st->unguided_trials = unguided_trials;
    st->unguided_p = (unguided_trials > 0) ? ((double)hits / (double)unguided_trials) : -1.0;
}

static void run_pillar2(FILE *out) {
    fprintf(out, "  \"pillar2_ppsz_algebraic\": {\n");
    double c_inf_theory = 2.0 * log(2.0) - 1.0;
    fprintf(out, "    \"theoretical_ppsz_c_inf\": %.10f,\n", c_inf_theory);
    fprintf(out, "    \"theoretical_ppsz_base\": %.10f,\n", pow(2.0, c_inf_theory));

    const int ns[] = {16, 20, 24, 28, 32, 36, 40};
    const int num_ns = (int)(sizeof(ns) / sizeof(ns[0]));

    /* 2A. Planted Critical 3-SAT (m = 4.26n) */
    fprintf(out, "    \"planted_critical_scaling\": [\n");
    for (int idx = 0; idx < num_ns; idx++) {
        int n = ns[idx];
        int m = (int)llround(4.26 * (double)n);
        int instances = 4;
        int guided_per_inst = 1200;
        int unguided_per_inst = (n <= 24) ? 2000 : ((n <= 28) ? 3000 : 0);

        double g_d1 = 0, c_d1 = 0, up_d1 = 0;
        double g_d2 = 0, c_d2 = 0, up_d2 = 0;
        double g_d3 = 0, c_d3 = 0, up_d3 = 0;
        double g_d3x = 0, c_d3x = 0, up_d3x = 0;
        int res_d2 = 0, res_d3 = 0, xor_rank_sum = 0;

        for (int inst = 0; inst < instances; inst++) {
            cnf3_t f;
            uint64_t x_star = 0;
            gen_planted_critical_3sat(n, m, 0x7000ULL + (uint64_t)n * 101ULL + (uint64_t)inst * 13ULL, &f, &x_star);

            ppsz_stats_t s1, s2, s3, s3x;
            eval_ppsz_mode(&f, x_star, 1, 0, guided_per_inst, unguided_per_inst, 0xA100ULL + (uint64_t)(n * 17 + inst), &s1);
            eval_ppsz_mode(&f, x_star, 2, 0, guided_per_inst, unguided_per_inst, 0xA200ULL + (uint64_t)(n * 17 + inst), &s2);
            eval_ppsz_mode(&f, x_star, 3, 0, guided_per_inst, unguided_per_inst, 0xA300ULL + (uint64_t)(n * 17 + inst), &s3);
            eval_ppsz_mode(&f, x_star, 3, 1, guided_per_inst, unguided_per_inst, 0xA400ULL + (uint64_t)(n * 17 + inst), &s3x);

            g_d1 += s1.mean_guess_frac; c_d1 += s1.c_eff; up_d1 += s1.unguided_p;
            g_d2 += s2.mean_guess_frac; c_d2 += s2.c_eff; up_d2 += s2.unguided_p; res_d2 += s2.resolved_clauses;
            g_d3 += s3.mean_guess_frac; c_d3 += s3.c_eff; up_d3 += s3.unguided_p; res_d3 += s3.resolved_clauses;
            g_d3x += s3x.mean_guess_frac; c_d3x += s3x.c_eff; up_d3x += s3x.unguided_p; xor_rank_sum += s3x.xor_rank;
        }

        double inv_i = 1.0 / (double)instances;
        fprintf(out, "      {\n");
        fprintf(out, "        \"n\": %d, \"m\": %d, \"instances\": %d,\n", n, m, instances);
        fprintf(out, "        \"D1\": {\"guess_frac\": %.6f, \"c_eff\": %.6f, \"unguided_p\": %.6f},\n",
                g_d1 * inv_i, c_d1 * inv_i, up_d1 * inv_i);
        fprintf(out, "        \"D2\": {\"guess_frac\": %.6f, \"c_eff\": %.6f, \"unguided_p\": %.6f, \"avg_resolvents\": %.1f},\n",
                g_d2 * inv_i, c_d2 * inv_i, up_d2 * inv_i, (double)res_d2 * inv_i);
        fprintf(out, "        \"D3\": {\"guess_frac\": %.6f, \"c_eff\": %.6f, \"unguided_p\": %.6f, \"avg_resolvents\": %.1f},\n",
                g_d3 * inv_i, c_d3 * inv_i, up_d3 * inv_i, (double)res_d3 * inv_i);
        fprintf(out, "        \"D3_plus_F2_XOR\": {\"guess_frac\": %.6f, \"c_eff\": %.6f, \"unguided_p\": %.6f, \"avg_xor_rank\": %.2f}\n",
                g_d3x * inv_i, c_d3x * inv_i, up_d3x * inv_i, (double)xor_rank_sum * inv_i);
        fprintf(out, "      }%s\n", (idx + 1 < num_ns) ? "," : "");
    }
    fprintf(out, "    ],\n");

    /* 2B. Minimal-Critical Unique-3-SAT (exact PPSZ Critical-Clause-Tree regime:
     * 1 critical clause per variable, m = 4.26n total clauses) */
    fprintf(out, "    \"minimal_critical_tree_scaling\": [\n");
    for (int idx = 0; idx < num_ns; idx++) {
        int n = ns[idx];
        int m = (int)llround(4.26 * (double)n);
        int instances = 4;
        int guided_per_inst = 1200;

        double g_d1 = 0, c_d1 = 0;
        double g_d2 = 0, c_d2 = 0;
        double g_d3 = 0, c_d3 = 0;
        double g_d3x = 0, c_d3x = 0;
        int xor_rank_sum = 0;

        for (int inst = 0; inst < instances; inst++) {
            cnf3_t f;
            uint64_t x_star = 0;
            gen_minimal_critical_3sat(n, m, 0x8000ULL + (uint64_t)n * 107ULL + (uint64_t)inst * 19ULL, &f, &x_star);

            ppsz_stats_t s1, s2, s3, s3x;
            eval_ppsz_mode(&f, x_star, 1, 0, guided_per_inst, 0, 0xC100ULL + (uint64_t)(n * 17 + inst), &s1);
            eval_ppsz_mode(&f, x_star, 2, 0, guided_per_inst, 0, 0xC200ULL + (uint64_t)(n * 17 + inst), &s2);
            eval_ppsz_mode(&f, x_star, 3, 0, guided_per_inst, 0, 0xC300ULL + (uint64_t)(n * 17 + inst), &s3);
            eval_ppsz_mode(&f, x_star, 3, 1, guided_per_inst, 0, 0xC400ULL + (uint64_t)(n * 17 + inst), &s3x);

            g_d1 += s1.mean_guess_frac; c_d1 += s1.c_eff;
            g_d2 += s2.mean_guess_frac; c_d2 += s2.c_eff;
            g_d3 += s3.mean_guess_frac; c_d3 += s3.c_eff;
            g_d3x += s3x.mean_guess_frac; c_d3x += s3x.c_eff; xor_rank_sum += s3x.xor_rank;
        }
        double inv_i = 1.0 / (double)instances;
        fprintf(out, "      {\"n\": %d, \"m\": %d, \"D1_guess_frac\": %.6f, \"D1_c_eff\": %.6f, \"D2_c_eff\": %.6f, \"D3_guess_frac\": %.6f, \"D3_c_eff\": %.6f, \"D3_XOR_c_eff\": %.6f, \"avg_xor_rank\": %.2f}%s\n",
                n, m, g_d1 * inv_i, c_d1 * inv_i, c_d2 * inv_i, g_d3 * inv_i, c_d3 * inv_i, c_d3x * inv_i, (double)xor_rank_sum * inv_i,
                (idx + 1 < num_ns) ? "," : "");
    }
    fprintf(out, "    ],\n");

    /* 2C. Positive Control: Full-Rank Pure 3-XOR-SAT encoded as 3-CNF */
    cnf3_t f_xor;
    uint64_t x_xor = 0;
    gen_pure_3xor_3cnf(24, 0x9999ULL, &f_xor, &x_xor);
    ppsz_stats_t sx_no_xor, sx_with_xor;
    eval_ppsz_mode(&f_xor, x_xor, 3, 0, 1000, 1000, 0xB100ULL, &sx_no_xor);
    eval_ppsz_mode(&f_xor, x_xor, 3, 1, 1000, 1000, 0xB200ULL, &sx_with_xor);

    fprintf(out, "    \"positive_control_pure_3xor\": {\n");
    fprintf(out, "      \"n\": %d, \"m_clauses\": %d,\n", f_xor.n, f_xor.m);
    fprintf(out, "      \"D3_without_XOR\": {\"guess_frac\": %.6f, \"c_eff\": %.6f, \"unguided_p\": %.6f},\n",
            sx_no_xor.mean_guess_frac, sx_no_xor.c_eff, sx_no_xor.unguided_p);
    fprintf(out, "      \"D3_with_F2_XOR\": {\"guess_frac\": %.6f, \"c_eff\": %.6f, \"unguided_p\": %.6f, \"xor_rank\": %d}\n",
            sx_with_xor.mean_guess_frac, sx_with_xor.c_eff, sx_with_xor.unguided_p, sx_with_xor.xor_rank);
    fprintf(out, "    }\n");
    fprintf(out, "  },\n");
}

/* =========================================================================
 * 6. Pillar 3: Catalytic-Space Mobius / Polynomial Evaluator (FIPS 180-4 SHA-256)
 * ========================================================================= */

static void add_sparse_3sat_coeffs_mod6(uint8_t *tape, const cnf3_t *f,
                                        int n1, uint64_t x_L, int sign) {
    int n2 = f->n - n1;
    for (int j = 0; j < f->m; j++) {
        int r_vars[3];
        int r_neg[3];
        int r_cnt = 0;
        int vanished = 0;

        for (int k = 0; k < 3; k++) {
            int v = f->cl[j].var[k];
            int s = f->cl[j].sign[k];
            if (v >= n2) {
                int lv = (int)((x_L >> (v - n2)) & 1ULL);
                int factor = (s == 1) ? lv : (1 - lv);
                if (factor == 0) {
                    vanished = 1;
                    break;
                }
            } else {
                r_vars[r_cnt] = v;
                r_neg[r_cnt] = (s == 0) ? 1 : 0;
                r_cnt++;
            }
        }
        if (vanished) continue;

        int num_terms = 1 << r_cnt;
        for (int mask = 0; mask < num_terms; mask++) {
            size_t monom = 0;
            int coeff = sign;
            int valid = 1;
            for (int k = 0; k < r_cnt; k++) {
                int pick_x = (mask >> k) & 1;
                if (r_neg[k]) {
                    if (pick_x) {
                        monom |= ((size_t)1 << r_vars[k]);
                        coeff = -coeff;
                    }
                } else {
                    if (!pick_x) { valid = 0; break; }
                    monom |= ((size_t)1 << r_vars[k]);
                }
            }
            if (!valid) continue;
            int cur = (int)tape[monom] + coeff;
            cur %= 6;
            if (cur < 0) cur += 6;
            tape[monom] = (uint8_t)cur;
        }
    }
}

static uint64_t sum_tape_mod6(const uint8_t *tape, size_t len) {
    uint64_t s = 0;
    for (size_t i = 0; i < len; i++) s += tape[i];
    return s % 6ULL;
}

typedef struct {
    int n;
    int n1;
    int n2;
    size_t tape_bytes;
    size_t clean_space_bytes;
    uint64_t tape_seed;
    char sha_before[65];
    char sha_after[65];
    int restored;
    int exact_match;
    uint64_t cat_total_sum_mod6;
    uint64_t direct_total_sum_mod6;
    uint64_t total_ops;
} cat_audit_t;

static void run_catalytic_case(int n, int n1, uint64_t tape_seed,
                               int kill_corrupt, int kill_skip_uncompute,
                               cat_audit_t *res) {
    int n2 = n - n1;
    int m = (int)llround(4.26 * (double)n);
    size_t N2 = (size_t)1 << n2;
    size_t N1 = (size_t)1 << n1;

    cnf3_t f;
    uint64_t x_star = 0;
    gen_planted_critical_3sat(n, m, 0xC000ULL + (uint64_t)n * 29ULL, &f, &x_star);

    uint8_t *tape = (uint8_t *)malloc(N2);
    if (!tape) { fprintf(stderr, "OOM\n"); exit(1); }
    uint64_t rng = tape_seed;
    for (size_t i = 0; i < N2; i++) {
        tape[i] = (uint8_t)(splitmix64_next(&rng) % 6ULL);
    }

    res->n = n;
    res->n1 = n1;
    res->n2 = n2;
    res->tape_bytes = N2;
    /* Exact O(n + m) clean space: m clauses + O(1) registers/accumulators */
    res->clean_space_bytes = (size_t)m * sizeof(clause3_t) + 128;
    res->tape_seed = tape_seed;
    sha256_hex(tape, N2, res->sha_before);

    uint64_t B0 = sum_tape_mod6(tape, N2);
    uint64_t cat_acc = 0;
    uint64_t ops = 0;

    for (size_t xL = 0; xL < N1; xL++) {
        fmt_forward_mod(tape, n2, 6);
        add_sparse_3sat_coeffs_mod6(tape, &f, n1, (uint64_t)xL, +1);
        fmt_inverse_mod(tape, n2, 6);
        ops += 2ULL * (uint64_t)n2 * (uint64_t)N2 + (uint64_t)(8 * m);

        uint64_t B1 = sum_tape_mod6(tape, N2);
        uint64_t delta = (B1 + 6ULL - B0) % 6ULL;
        cat_acc = (cat_acc + delta) % 6ULL;

        if (kill_corrupt && xL == 0) {
            tape[N2 / 2] = (uint8_t)((tape[N2 / 2] + 1U) % 6U);
        }

        if (!kill_skip_uncompute) {
            fmt_forward_mod(tape, n2, 6);
            add_sparse_3sat_coeffs_mod6(tape, &f, n1, (uint64_t)xL, -1);
            fmt_inverse_mod(tape, n2, 6);
            ops += 2ULL * (uint64_t)n2 * (uint64_t)N2 + (uint64_t)(8 * m);
        }
    }

    sha256_hex(tape, N2, res->sha_after);
    res->restored = (strcmp(res->sha_before, res->sha_after) == 0) ? 1 : 0;

    uint64_t direct_sum = ((uint64_t)m * (1ULL << (n - 3))) % 6ULL;
    res->cat_total_sum_mod6 = cat_acc;
    res->direct_total_sum_mod6 = direct_sum;
    res->exact_match = (cat_acc == direct_sum) ? 1 : 0;
    res->total_ops = ops;

    free(tape);
}

static void run_pillar3(FILE *out) {
    char sha_abc[65], sha_empty[65];
    sha256_hex((const uint8_t *)"abc", 3, sha_abc);
    sha256_hex((const uint8_t *)"", 0, sha_empty);

    fprintf(out, "  \"pillar3_catalytic_sha256_audit\": {\n");
    fprintf(out, "    \"nist_vectors\": {\"empty\": \"%s\", \"abc\": \"%s\"},\n", sha_empty, sha_abc);

    const int cases[3][2] = {{16, 4}, {18, 4}, {20, 4}};
    fprintf(out, "    \"catalytic_runs\": [\n");
    for (int i = 0; i < 3; i++) {
        cat_audit_t r;
        run_catalytic_case(cases[i][0], cases[i][1], 0xDEAD0000ULL + (uint64_t)i, 0, 0, &r);
        double ratio = (double)r.tape_bytes / (double)r.clean_space_bytes;
        fprintf(out, "      {\"n\": %d, \"n1\": %d, \"n2\": %d, \"tape_bytes\": %zu, \"clean_space_bytes\": %zu, \"clean_compression_ratio\": %.2f, \"tape_seed\": %llu, \"sha256_before\": \"%s\", \"sha256_after\": \"%s\", \"restored\": %s, \"exact_match\": %s, \"cat_sum_mod6\": %llu, \"direct_sum_mod6\": %llu, \"total_ops\": %llu, \"log2_ops_over_n\": %.6f}%s\n",
                r.n, r.n1, r.n2, r.tape_bytes, r.clean_space_bytes, ratio,
                (unsigned long long)r.tape_seed, r.sha_before, r.sha_after,
                r.restored ? "true" : "false", r.exact_match ? "true" : "false",
                (unsigned long long)r.cat_total_sum_mod6, (unsigned long long)r.direct_total_sum_mod6,
                (unsigned long long)r.total_ops, log2((double)r.total_ops) / (double)r.n,
                (i < 2) ? "," : "");
    }
    fprintf(out, "    ],\n");

    cat_audit_t kc_corrupt, kc_skip;
    run_catalytic_case(16, 4, 0xDEAD0000ULL, 1, 0, &kc_corrupt);
    run_catalytic_case(16, 4, 0xDEAD0000ULL, 0, 1, &kc_skip);
    fprintf(out, "    \"kill_controls\": {\n");
    fprintf(out, "      \"corrupt_tape\": {\"sha256_before\": \"%s\", \"sha256_after\": \"%s\", \"restored\": %s, \"detected\": %s},\n",
            kc_corrupt.sha_before, kc_corrupt.sha_after,
            kc_corrupt.restored ? "true" : "false", (!kc_corrupt.restored) ? "true" : "false");
    fprintf(out, "      \"skip_uncompute\": {\"sha256_before\": \"%s\", \"sha256_after\": \"%s\", \"restored\": %s, \"detected\": %s}\n",
            kc_skip.sha_before, kc_skip.sha_after,
            kc_skip.restored ? "true" : "false", (!kc_skip.restored) ? "true" : "false");
    fprintf(out, "    }\n");
    fprintf(out, "  }\n");
}

int main(void) {
    printf("{\n");
    printf("  \"meta\": {\n");
    printf("    \"moonshot_branch\": \"c_wall_4_eth_algebraic_leap\",\n");
    printf("    \"core_target\": \"weak_eth_3sat_algebraic_ppsz_barrier\",\n");
    printf("    \"branch_status\": \"OPEN\",\n");
    printf("    \"date\": \"2026-12-17\",\n");
    printf("    \"c_standard\": \"C99\"\n");
    printf("  },\n");

    run_pillar1(stdout);
    run_pillar2(stdout);
    run_pillar3(stdout);

    printf("}\n");
    return 0;
}
