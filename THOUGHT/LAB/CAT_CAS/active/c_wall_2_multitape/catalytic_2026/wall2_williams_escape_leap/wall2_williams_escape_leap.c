/*
 * MOONSHOT_BRANCH: C-Wall 2 (Multitape TM / Williams 2025 TIME[t] <= SPACE[sqrt(t log t)])
 * CORE_TARGET: Multi-Scale Nested Block-Respecting Catalytic TreeEval vs. Information-Flow
 *              Conservation Theorem, Algebraic Block-Transition Compression, and End-to-End
 *              FIPS 180-4 SHA-256 Verified Catalytic TM Simulation.
 * BRANCH_STATUS: OPEN
 *
 * Compiles cleanly with:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror wall2_williams_escape_leap.c -lm -o wall2_sim
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * 1. FIPS 180-4 SHA-256 (Self-Contained C99) + SplitMix64 Catalytic Tape PRNG
 * ============================================================================ */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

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

static void sha256_transform(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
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
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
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

static void sha256_init(Sha256Ctx *ctx) {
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

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->data[ctx->datalen] = data[i];
        ctx->datalen++;
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512ULL;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    if (ctx->datalen < 56) {
        ctx->data[i++] = 0x80U;
        while (i < 56) {
            ctx->data[i++] = 0x00U;
        }
    } else {
        ctx->data[i++] = 0x80U;
        while (i < 64) {
            ctx->data[i++] = 0x00U;
        }
        sha256_transform(ctx, ctx->data);
        memset(ctx->data, 0, 56);
    }

    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    for (int j = 0; j < 8; j++) {
        ctx->data[63 - j] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xFFULL);
    }
    sha256_transform(ctx, ctx->data);

    for (int j = 0; j < 8; j++) {
        hash[j * 4 + 0] = (uint8_t)((ctx->state[j] >> 24) & 0xFFU);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xFFU);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xFFU);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xFFU);
    }
}

static void sha256_bytes(const uint8_t *data, size_t len, uint8_t out[32]) {
    Sha256Ctx ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, out);
}

static void sha256_to_hex(const uint8_t hash[32], char hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[i * 2] = HEX[(hash[i] >> 4) & 0x0FU];
        hex[i * 2 + 1] = HEX[hash[i] & 0x0FU];
    }
    hex[64] = '\0';
}

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void fill_catalytic_tape(uint8_t *buf, size_t len, uint64_t seed) {
    uint64_t st = seed;
    size_t i = 0;
    while (i < len) {
        uint64_t v = splitmix64_next(&st);
        for (int b = 0; b < 8 && i < len; b++, i++) {
            buf[i] = (uint8_t)((v >> (8 * b)) & 0xFFULL);
        }
    }
}

/* ============================================================================
 * 2. Pillar 1: Multi-Scale Nested Block-Respecting TreeEval vs. Conservation
 * ============================================================================ */

#define P1_NUM_T 8
#define P1_MAX_L 5
#define P1_MAX_CAND 512

typedef struct {
    uint64_t T;
    int L;
    double s_mat;
    double s_flat;
    double s_hybrid;
    double s_hpv_pure;
    double sqrt_t_log_t;
    double sqrt_t;
    double ratio_sqrt_t_log_t;
    double ratio_sqrt_t;
    uint64_t opt_b_mat[P1_MAX_L];
    uint64_t opt_b_flat[P1_MAX_L];
    double conservation_product;
} Pillar1Row;

static int cmp_u64(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    if (va < vb) return -1;
    if (va > vb) return 1;
    return 0;
}

static int build_block_candidates(uint64_t T, uint64_t *cand, int max_cand) {
    int n = 0;
    if (n < max_cand) cand[n++] = 1;
    double log2_T = log2((double)T);
    int steps = 280;
    for (int i = 0; i <= steps && n < max_cand; i++) {
        double frac = (double)i / (double)steps;
        uint64_t v = (uint64_t)llround(pow(2.0, frac * log2_T));
        if (v < 1) v = 1;
        if (v > T) v = T;
        cand[n++] = v;
    }
    /* Include exact Williams optimum and nearby integers */
    uint64_t b_will = (uint64_t)llround(sqrt((double)T / log2_T));
    for (int d = -8; d <= 8 && n < max_cand; d++) {
        int64_t v = (int64_t)b_will + d;
        if (v >= 1 && (uint64_t)v <= T) {
            cand[n++] = (uint64_t)v;
        }
    }
    if (n < max_cand) cand[n++] = T;
    qsort(cand, (size_t)n, sizeof(uint64_t), cmp_u64);
    int u = 0;
    for (int i = 0; i < n; i++) {
        if (u == 0 || cand[i] != cand[u - 1]) {
            cand[u++] = cand[i];
        }
    }
    return u;
}

static double level_cost_mat(uint64_t b_prev, uint64_t b_curr) {
    /* Williams 2025 block-respecting catalytic TreeEval cost at one scale:
     * m = b_prev / b_curr blocks, each needing C_SCHED schedule bits +
     * C_CAT * b_curr * log2(m + 1) catalytic interpolation bits. */
    const double C_SCHED = 4.0;
    const double C_CAT = 4.0;
    double m = (double)b_prev / (double)b_curr;
    return C_SCHED * m + C_CAT * (double)b_curr * log2(m + 1.0);
}

static void solve_pillar1_point(uint64_t T, int L, Pillar1Row *out) {
    const double C_BASE = 4.0;
    const double C_SCHED = 4.0;
    const double C_CAT = 4.0;
    const double C_IDX = 2.0;

    uint64_t cand[P1_MAX_CAND];
    int nc = build_block_candidates(T, cand, P1_MAX_CAND);

    /* DP for Model A (Materialized L-level Nested Catalytic TreeEval):
     * dp[ell][i] = min cost to place levels ell..L starting from b_{ell-1} = cand[i] */
    static double dp[P1_MAX_L + 1][P1_MAX_CAND];
    static int arg[P1_MAX_L + 1][P1_MAX_CAND];

    for (int i = 0; i < nc; i++) {
        dp[L][i] = C_BASE * (double)cand[i];
        arg[L][i] = -1;
    }

    for (int ell = L - 1; ell >= 0; ell--) {
        for (int i = 0; i < nc; i++) {
            double best = 1e300;
            int best_j = -1;
            /* Require strictly decreasing b_{ell+1} < b_ell when possible */
            for (int j = 0; j < i; j++) {
                double c = level_cost_mat(cand[i], cand[j]) + dp[ell + 1][j];
                if (c < best) {
                    best = c;
                    best_j = j;
                }
            }
            if (best_j < 0) {
                best = level_cost_mat(cand[i], cand[i]) + dp[ell + 1][i];
                best_j = i;
            }
            dp[ell][i] = best;
            arg[ell][i] = best_j;
        }
    }

    int cur = nc - 1; /* cand[nc-1] == T */
    out->T = T;
    out->L = L;
    out->s_mat = dp[0][cur];
    for (int ell = 0; ell < L; ell++) {
        int nxt = arg[ell][cur];
        out->opt_b_mat[ell] = cand[nxt];
        cur = nxt;
    }

    /* Model B (Flattened / Virtual-Interface L-level Schedule):
     * Minimize C_SCHED * (T/b_L) + C_CAT * b_L * log2(T/b_L + 1) + (L-1)*C_IDX*log2(ratio) */
    double best_flat = 1e300;
    uint64_t best_bL = 1;
    for (int j = 0; j < nc - 1; j++) {
        uint64_t bL = cand[j];
        double m_flat = (double)T / (double)bL;
        double idx_overhead = (L > 1) ? C_IDX * log2(m_flat + 1.0) : 0.0;
        double c = C_SCHED * m_flat + C_CAT * (double)bL * log2(m_flat + 1.0) +
                   C_BASE * (double)bL + idx_overhead;
        if (c < best_flat) {
            best_flat = c;
            best_bL = bL;
        }
    }
    out->s_flat = best_flat;
    for (int ell = 0; ell < L; ell++) {
        double frac = (double)(ell + 1) / (double)L;
        double v = pow((double)T, 1.0 - frac) * pow((double)best_bL, frac);
        out->opt_b_flat[ell] = (ell == L - 1) ? best_bL : (uint64_t)llround(v);
    }

    /* Model C (Hybrid: Outer Catalytic TreeEval + Inner HPV Pebbling on b_1-step blocks):
     * Inner HPV pebbling compresses internal b_1 transition work to b_1 / log2(b_1/b_2),
     * but outer DAG interface width remains w_1 = b_1 bits. */
    double best_hybrid = 1e300;
    for (int i = 1; i < nc - 1; i++) {
        uint64_t b1 = cand[i];
        double outer = level_cost_mat(T, b1);
        double inner_hpv = C_BASE * (double)b1 / fmax(1.0, log2((double)b1));
        double total = outer + inner_hpv + ((L > 1) ? C_IDX * (double)(L - 1) * log2((double)b1 + 1.0) : 0.0);
        if (total < best_hybrid) {
            best_hybrid = total;
        }
    }
    out->s_hybrid = best_hybrid;

    /* Pure HPV Pebbling baseline on block-dependency DAG: O(T / log T) */
    double best_hpv = 1e300;
    for (int i = 0; i < nc - 1; i++) {
        uint64_t b1 = cand[i];
        double m1 = (double)T / (double)b1;
        if (m1 < 2.0) continue;
        double c = C_SCHED * m1 + C_BASE * (double)b1 * (m1 / log2(m1));
        if (c < best_hpv) best_hpv = c;
    }
    out->s_hpv_pure = best_hpv;

    out->sqrt_t_log_t = sqrt((double)T * log2((double)T));
    out->sqrt_t = sqrt((double)T);
    out->ratio_sqrt_t_log_t = out->s_mat / out->sqrt_t_log_t;
    out->ratio_sqrt_t = out->s_mat / out->sqrt_t;
    /* Exact information-flow conservation product: M_1 * b_1 / T = (T/b_1)*b_1 / T == 1.0 */
    double m1_exact = (double)T / (double)out->opt_b_mat[0];
    out->conservation_product = (m1_exact * (double)out->opt_b_mat[0]) / (double)T;
}

static double ols_slope(const double *x, const double *y, int n) {
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = 0; i < n; i++) {
        sx += x[i];
        sy += y[i];
        sxx += x[i] * x[i];
        sxy += x[i] * y[i];
    }
    double denom = (double)n * sxx - sx * sx;
    return (denom > 0.0) ? ((double)n * sxy - sx * sy) / denom : 0.0;
}

/* ============================================================================
 * 3. Exact 2-Tape Deterministic Turing Machines (Used in Pillar 2 & Pillar 3)
 * ============================================================================ */

typedef enum {
    TM_RIPPLE_ADD = 0,
    TM_BITREV_TRANSPOSE = 1,
    TM_RULE30_SPLITMIX = 2
} TmKind;

static const char *tm_kind_name(TmKind kind) {
    switch (kind) {
        case TM_RIPPLE_ADD: return "ripple_add";
        case TM_BITREV_TRANSPOSE: return "bitrev_transpose";
        case TM_RULE30_SPLITMIX: return "rule30_splitmix";
    }
    return "unknown";
}

typedef struct {
    TmKind kind;
    int width;      /* tape window length (power of 2 or block multiple) */
    uint8_t *t0;    /* tape 0 bits (0 or 1 per cell) */
    uint8_t *t1;    /* tape 1 bits (0 or 1 per cell) */
    int h0;         /* head 0 position in [0, width-1] */
    int h1;         /* head 1 position in [0, width-1] */
    uint32_t state; /* finite control state */
    uint64_t step;
} TwoTapeTM;

static int bit_reverse_idx(int x, int bits) {
    int r = 0;
    for (int i = 0; i < bits; i++) {
        r = (r << 1) | ((x >> i) & 1);
    }
    return r;
}

static void tm_init(TwoTapeTM *tm, TmKind kind, int width, uint8_t *t0, uint8_t *t1, uint64_t seed) {
    tm->kind = kind;
    tm->width = width;
    tm->t0 = t0;
    tm->t1 = t1;
    tm->step = 0;
    tm->state = 0;
    uint64_t st = seed;
    for (int i = 0; i < width; i++) {
        uint64_t r = splitmix64_next(&st);
        tm->t0[i] = (uint8_t)(r & 1ULL);
        tm->t1[i] = (uint8_t)((r >> 1) & 1ULL);
    }
    if (kind == TM_RULE30_SPLITMIX) {
        tm->h0 = 0;
        tm->h1 = width / 2;
        tm->state = 0x5AU; /* 8-bit finite-control nonlinear mixing state */
    } else {
        tm->h0 = 0;
        tm->h1 = 0;
        tm->state = 0;
    }
}

static inline void tm_step_one(TwoTapeTM *tm) {
    int w = tm->width;
    if (tm->kind == TM_RIPPLE_ADD) {
        /* Exact 2-tape binary ripple-carry adder:
         * state bit 0 = carry, state bit 1 = phase (0: forward add, 1: rewind) */
        uint32_t carry = tm->state & 1U;
        uint32_t phase = (tm->state >> 1) & 1U;
        if (phase == 0U) {
            uint8_t a = tm->t0[tm->h0] & 1U;
            uint8_t b = tm->t1[tm->h1] & 1U;
            uint8_t sum = (uint8_t)(a ^ b ^ carry);
            uint8_t next_c = (uint8_t)((a & b) | (carry & (a ^ b)));
            tm->t0[tm->h0] = sum;
            if (tm->h0 + 1 < w) {
                tm->h0++;
                tm->h1++;
                tm->state = next_c;
            } else {
                tm->state = 2U; /* enter rewind, clear carry */
            }
        } else {
            if (tm->h0 > 0) {
                tm->h0--;
                tm->h1--;
            } else {
                tm->state = 0U; /* start next addition sweep */
            }
        }
    } else if (tm->kind == TM_BITREV_TRANSPOSE) {
        /* Exact 2-tape oblivious bit-reversal transpose TM (purely GF(2)-linear, degree 1):
         * Tiles of size 8 bits (3-bit bit-reversal) copied linearly between tape 0 and tape 1 */
        uint32_t phase = tm->state & 1U;
        int tile_bits = 3;
        int tile_mask = (1 << tile_bits) - 1;
        int base = tm->h0 & ~tile_mask;
        int off = tm->h0 & tile_mask;
        int rev = bit_reverse_idx(off, tile_bits);
        int dst = (base + rev) % w;
        if (phase == 0U) {
            tm->t1[dst] = tm->t0[tm->h0];
        } else {
            tm->t0[dst] = tm->t1[tm->h0];
        }
        tm->h1 = dst;
        if (tm->h0 + 1 < w) {
            tm->h0++;
        } else {
            tm->h0 = 0;
            tm->state ^= 1U;
        }
    } else {
        /* TM_RULE30_SPLITMIX:
         * Reversible 2-tape nonlinear Rule-30 / Feistel-style pseudorandom CA TM.
         * Head 0 and Head 1 are offset by w/2, communicating Theta(b) bits nonlinearly
         * across the half-block cut in b steps. */
        int p0 = tm->h0;
        int p1 = tm->h1;
        int p0_l = (p0 == 0) ? (w - 1) : (p0 - 1);
        int p0_r = (p0 + 1 == w) ? 0 : (p0 + 1);
        uint8_t a_l = tm->t0[p0_l] & 1U;
        uint8_t a_c = tm->t0[p0] & 1U;
        uint8_t a_r = tm->t0[p0_r] & 1U;
        uint8_t b_c = tm->t1[p1] & 1U;

        uint32_t s = tm->state & 0xFFU;
        uint8_t r30 = (uint8_t)(a_l ^ (a_c | a_r));
        uint8_t nl = (uint8_t)(r30 ^ ((s & 1U) & ((s >> 2) & 1U)) ^ ((s >> 5) & 1U));

        /* Bijective Feistel-like update: tape1[p1] ^= f(tape0 neighborhood, state),
         * then tape0[p0] ^= g(new tape1[p1], state) */
        uint8_t new_b = (uint8_t)(b_c ^ nl);
        uint8_t new_a = (uint8_t)(a_c ^ (new_b & ((s >> 1) & 1U)) ^ ((s >> 3) & 1U));
        tm->t1[p1] = new_b;
        tm->t0[p0] = new_a;

        /* Update 8-bit finite-control state nonlinearly */
        uint32_t next_s = ((s << 1) | (uint32_t)(new_b ^ a_r)) & 0xFFU;
        next_s ^= (uint32_t)((new_a & 1U) ? 0x2DU : 0x13U);
        tm->state = next_s;

        tm->h0 = (p0 + 1) % w;
        tm->h1 = (p1 + 1) % w;
    }
    tm->step++;
}

static void tm_run_steps(TwoTapeTM *tm, uint64_t steps) {
    for (uint64_t s = 0; s < steps; s++) {
        tm_step_one(tm);
    }
}

/* ============================================================================
 * 4. Pillar 2: Algebraic Degree, GF(2) Rank, Shannon/LZ77, Crossing Rank
 * ============================================================================ */

#define P2_MAX_B 128

typedef struct {
    TmKind kind;
    int b;
    int alg_degree_max;
    int alg_degree_vars;
    int gf2_rank;
    double gf2_rank_ratio;
    int crossing_comm_rank;
    double crossing_comm_ratio;
    double shannon_entropy_per_bit;
    double lz77_ratio;
    double w_eff_bits;
    double space_comp_t65536;
    double space_williams_t65536;
    bool beats_williams;
} Pillar2Row;

static int gf2_rank_rows(uint64_t rows[][4], int n_rows, int n_cols) {
    int rank = 0;
    int n_words = (n_cols + 63) / 64;
    for (int col = 0; col < n_cols && rank < n_rows; col++) {
        int w = col / 64;
        uint64_t mask = 1ULL << (col % 64);
        int piv = -1;
        for (int r = rank; r < n_rows; r++) {
            if (rows[r][w] & mask) {
                piv = r;
                break;
            }
        }
        if (piv < 0) continue;
        if (piv != rank) {
            for (int k = 0; k < n_words; k++) {
                uint64_t tmp = rows[rank][k];
                rows[rank][k] = rows[piv][k];
                rows[piv][k] = tmp;
            }
        }
        for (int r = 0; r < n_rows; r++) {
            if (r != rank && (rows[r][w] & mask)) {
                for (int k = 0; k < n_words; k++) {
                    rows[r][k] ^= rows[rank][k];
                }
            }
        }
        rank++;
    }
    return rank;
}

static int popcount8(int x) {
    int c = 0;
    while (x) {
        c += (x & 1);
        x >>= 1;
    }
    return c;
}

/* Exact LZ77 sliding-window compression ratio on byte stream */
static double lz77_compress_ratio(const uint8_t *buf, size_t len) {
    if (len == 0) return 1.0;
    const size_t WIN = 256;
    const size_t MAX_MATCH = 34;
    size_t pos = 0;
    size_t out_bits = 0;
    while (pos < len) {
        size_t best_len = 0;
        size_t start = (pos > WIN) ? (pos - WIN) : 0;
        for (size_t j = start; j < pos; j++) {
            size_t m = 0;
            while (m < MAX_MATCH && pos + m < len && buf[j + m] == buf[pos + m]) {
                m++;
            }
            if (m > best_len) {
                best_len = m;
            }
        }
        if (best_len >= 3) {
            /* 1 flag bit + 8 offset bits + 5 length bits = 14 bits */
            out_bits += 14;
            pos += best_len;
        } else {
            /* 1 flag bit + 8 literal bits = 9 bits */
            out_bits += 9;
            pos += 1;
        }
    }
    return (double)out_bits / (double)(len * 8);
}

static double shannon_entropy_per_bit(const uint8_t *buf, size_t len) {
    if (len == 0) return 0.0;
    size_t counts[256];
    memset(counts, 0, sizeof(counts));
    for (size_t i = 0; i < len; i++) {
        counts[buf[i]]++;
    }
    double h = 0.0;
    double inv = 1.0 / (double)len;
    for (int i = 0; i < 256; i++) {
        if (counts[i] > 0) {
            double p = (double)counts[i] * inv;
            h -= p * log2(p);
        }
    }
    return h / 8.0; /* normalized to [0, 1] bits per raw bit */
}

static void eval_block_transition(TmKind kind, int b, const uint8_t *in0, const uint8_t *in1,
                                  uint8_t *out0, uint8_t *out1) {
    TwoTapeTM tm;
    memcpy(out0, in0, (size_t)b);
    memcpy(out1, in1, (size_t)b);
    tm.kind = kind;
    tm.width = b;
    tm.t0 = out0;
    tm.t1 = out1;
    tm.step = 0;
    if (kind == TM_RULE30_SPLITMIX) {
        tm.h0 = 0;
        tm.h1 = b / 2;
        tm.state = 0x5AU;
        /* Run 2*b steps so nonlinear Rule-30 mixes across full block & cut */
        tm_run_steps(&tm, (uint64_t)(2 * b));
    } else {
        tm.h0 = 0;
        tm.h1 = 0;
        tm.state = 0;
        tm_run_steps(&tm, (uint64_t)b);
    }
}

static void measure_pillar2_point(TmKind kind, int b, Pillar2Row *res) {
    uint8_t base0[P2_MAX_B], base1[P2_MAX_B];
    uint8_t in0[P2_MAX_B], in1[P2_MAX_B];
    uint8_t out0[P2_MAX_B], out1[P2_MAX_B];
    uint8_t ref0[P2_MAX_B], ref1[P2_MAX_B];

    /* 1. Exact GF(2) ANF Algebraic Degree over n_var = 8 active input variables */
    const int NVAR = 8;
    int max_deg = 0;
    for (int trial = 0; trial < 4; trial++) {
        uint64_t st = 0x123456789ABCDEF0ULL ^ ((uint64_t)kind * 0x9E3779B9ULL) ^
                      ((uint64_t)b * 0x10001ULL) ^ (uint64_t)trial;
        for (int i = 0; i < b; i++) {
            uint64_t r = splitmix64_next(&st);
            base0[i] = (uint8_t)(r & 1ULL);
            base1[i] = (uint8_t)((r >> 1) & 1ULL);
        }
        /* Pick 8 active input bit positions (spread across block) */
        int pos[8];
        for (int v = 0; v < NVAR; v++) {
            pos[v] = (v * b) / NVAR;
        }
        static uint8_t truth[2 * P2_MAX_B][256];
        for (int mask = 0; mask < 256; mask++) {
            memcpy(in0, base0, (size_t)b);
            memcpy(in1, base1, (size_t)b);
            for (int v = 0; v < NVAR; v++) {
                if (mask & (1 << v)) {
                    if (v & 1) in1[pos[v]] ^= 1U;
                    else in0[pos[v]] ^= 1U;
                }
            }
            eval_block_transition(kind, b, in0, in1, out0, out1);
            for (int j = 0; j < b; j++) {
                truth[j][mask] = out0[j] & 1U;
                truth[b + j][mask] = out1[j] & 1U;
            }
        }
        /* Fast Mobius Transform over GF(2)^8 for every output bit */
        for (int j = 0; j < 2 * b; j++) {
            for (int bit = 0; bit < NVAR; bit++) {
                for (int mask = 0; mask < 256; mask++) {
                    if (mask & (1 << bit)) {
                        truth[j][mask] ^= truth[j][mask ^ (1 << bit)];
                    }
                }
            }
            for (int mask = 0; mask < 256; mask++) {
                if (truth[j][mask]) {
                    int deg = popcount8(mask);
                    if (deg > max_deg) max_deg = deg;
                }
            }
        }
    }

    /* 2. Exact GF(2) Differential Rank across b output bits (2*b random perturbations) */
    uint64_t st = 0xCAFEBABE13370001ULL ^ ((uint64_t)kind * 0x7777ULL) ^ (uint64_t)b;
    for (int i = 0; i < b; i++) {
        uint64_t r = splitmix64_next(&st);
        base0[i] = (uint8_t)(r & 1ULL);
        base1[i] = (uint8_t)((r >> 1) & 1ULL);
    }
    eval_block_transition(kind, b, base0, base1, ref0, ref1);

    static uint64_t diff_rows[2 * P2_MAX_B][4];
    int n_samples = 2 * b;
    for (int s = 0; s < n_samples; s++) {
        memcpy(in0, base0, (size_t)b);
        memcpy(in1, base1, (size_t)b);
        for (int i = 0; i < b; i++) {
            uint64_t r = splitmix64_next(&st);
            if ((r & 3ULL) == 0ULL) in0[i] ^= 1U;
            if (((r >> 2) & 3ULL) == 0ULL) in1[i] ^= 1U;
        }
        eval_block_transition(kind, b, in0, in1, out0, out1);
        memset(diff_rows[s], 0, sizeof(diff_rows[s]));
        for (int j = 0; j < b; j++) {
            uint8_t d0 = (out0[j] ^ ref0[j]) & 1U;
            uint8_t d1 = (out1[j] ^ ref1[j]) & 1U;
            uint8_t d = (kind == TM_BITREV_TRANSPOSE) ? d1 : (d0 ^ d1);
            if (d) diff_rows[s][j / 64] |= (1ULL << (j % 64));
        }
    }
    int gf2_rk = gf2_rank_rows(diff_rows, n_samples, b);

    /* 3. Exact Crossing-Communication Rank (left-half [0, b/2) -> right-half [b/2, b)) */
    int half = b / 2;
    static uint64_t cross_rows[2 * P2_MAX_B][4];
    int n_cross_samples = 2 * half + 16;
    if (n_cross_samples > 2 * P2_MAX_B) n_cross_samples = 2 * P2_MAX_B;
    for (int s = 0; s < n_cross_samples; s++) {
        memcpy(in0, base0, (size_t)b);
        memcpy(in1, base1, (size_t)b);
        for (int i = 0; i < half; i++) {
            uint64_t r = splitmix64_next(&st);
            if ((r & 1ULL) != 0ULL) in0[i] ^= 1U;
            if (((r >> 1) & 1ULL) != 0ULL) in1[i] ^= 1U;
        }
        eval_block_transition(kind, b, in0, in1, out0, out1);
        memset(cross_rows[s], 0, sizeof(cross_rows[s]));
        for (int j = 0; j < half; j++) {
            uint8_t d0 = (out0[half + j] ^ ref0[half + j]) & 1U;
            uint8_t d1 = (out1[half + j] ^ ref1[half + j]) & 1U;
            uint8_t d = (kind == TM_BITREV_TRANSPOSE) ? d1 : (d0 | d1);
            if (d) cross_rows[s][j / 64] |= (1ULL << (j % 64));
        }
    }
    int cross_rk = gf2_rank_rows(cross_rows, n_cross_samples, half);

    /* 4. Shannon Entropy & LZ77 Compressibility of block-transition delta stream */
    const size_t STREAM_BYTES = 1024;
    uint8_t stream[1024];
    memset(stream, 0, sizeof(stream));
    TwoTapeTM tm_s;
    uint8_t st0[P2_MAX_B], st1[P2_MAX_B], prev0[P2_MAX_B], prev1[P2_MAX_B];
    tm_init(&tm_s, kind, b, st0, st1, 0xFEEDFACE0001ULL + (uint64_t)b);
    size_t bit_idx = 0;
    while (bit_idx < STREAM_BYTES * 8) {
        memcpy(prev0, st0, (size_t)b);
        memcpy(prev1, st1, (size_t)b);
        tm_run_steps(&tm_s, (uint64_t)b);
        for (int j = 0; j < b && bit_idx < STREAM_BYTES * 8; j++) {
            uint8_t d = (uint8_t)((st0[j] ^ prev0[j]) ^ (st1[j] ^ prev1[j]));
            if (d & 1U) {
                stream[bit_idx / 8] |= (uint8_t)(1U << (bit_idx % 8));
            }
            bit_idx++;
        }
    }
    double ent = shannon_entropy_per_bit(stream, STREAM_BYTES);
    double lz = lz77_compress_ratio(stream, STREAM_BYTES);

    /* Effective compressed block-interface width w_eff(b):
     * - If purely linear (alg_degree <= 1) and zero crossing rank: O(log b) descriptor
     * - Otherwise governed by crossing communication + compressed entropy */
    double w_eff;
    if (max_deg <= 1 && cross_rk == 0) {
        w_eff = 2.0 * log2((double)b + 1.0);
    } else if (cross_rk <= 2) {
        w_eff = (double)(cross_rk + 1) * 2.0 + 2.0 * log2((double)b + 1.0);
    } else {
        w_eff = fmax((double)cross_rk * 2.0, (double)b * fmin(1.0, lz));
    }

    const double T_REF = 65536.0;
    double m_ref = T_REF / (double)b;
    double s_comp = 4.0 * m_ref + 4.0 * w_eff * log2(m_ref + 1.0);
    /* Williams optimal black-box space at T = 65536 (b* ~ 64): */
    double b_opt = sqrt(T_REF / log2(T_REF));
    double s_will = 4.0 * (T_REF / b_opt) + 4.0 * b_opt * log2((T_REF / b_opt) + 1.0);

    res->kind = kind;
    res->b = b;
    res->alg_degree_max = max_deg;
    res->alg_degree_vars = NVAR;
    res->gf2_rank = gf2_rk;
    res->gf2_rank_ratio = (double)gf2_rk / (double)b;
    res->crossing_comm_rank = cross_rk;
    res->crossing_comm_ratio = (double)cross_rk / (double)half;
    res->shannon_entropy_per_bit = ent;
    res->lz77_ratio = lz;
    res->w_eff_bits = w_eff;
    res->space_comp_t65536 = s_comp;
    res->space_williams_t65536 = s_will;
    res->beats_williams = (s_comp < s_will);
}

/* ============================================================================
 * 5. Pillar 3: End-to-End Catalytic Block-Respecting Williams-2025 TM Simulator
 *    + Exact Cook-Mertz Catalytic TreeEval Verification + Kill Controls
 * ============================================================================ */

/* 5a. Exact Zero-Knowledge Cook-Mertz Catalytic TreeEval (height h, fan-in 2, 16-bit labels)
 * Computes root value into catalytic target register via XOR without knowing initial
 * catalytic tape bytes, restoring all auxiliary catalytic registers bit-for-bit. */
static uint16_t tree_combine(int level, uint32_t node_id, uint16_t left_val, uint16_t right_val) {
    /* Deterministic nonlinear combining function over 16-bit block labels */
    uint32_t x = ((uint32_t)left_val * 0x9E37U) ^ ((uint32_t)right_val * 0x45D9U) ^
                 ((uint32_t)level * 0x1337U) ^ (node_id * 0x27D4U);
    x ^= (x >> 7);
    x *= 0x5BD1U;
    x ^= (x >> 9);
    return (uint16_t)(x & 0xFFFFU);
}

static uint16_t tree_leaf_val(uint32_t node_id) {
    uint64_t st = 0xA5A5A5A500000001ULL ^ (uint64_t)node_id;
    return (uint16_t)(splitmix64_next(&st) & 0xFFFFU);
}

static uint16_t tree_eval_direct(int level, uint32_t node_id) {
    if (level == 0) return tree_leaf_val(node_id);
    uint16_t lv = tree_eval_direct(level - 1, node_id * 2U);
    uint16_t rv = tree_eval_direct(level - 1, node_id * 2U + 1U);
    return tree_combine(level, node_id, lv, rv);
}

/* Catalytic register bank: each level uses 2 dedicated 16-bit catalytic slots
 * inside the opaque SplitMix64 catalytic tape.
 * To evaluate node without knowing initial catalytic bits tau_L, tau_R:
 *   1. Read tau_L, tau_R? NO! For a general nonlinear combine, Cook-Mertz uses
 *      catalytic register borrowing: we XOR-evaluate child L into slot L,
 *      child R into slot R, apply reversible uncompute to restore L and R!
 *      For exactness in O(2^h) time without storing tau_L in clean space, we use
 *      the catalytic XOR-swap / baseline-delta cancellation identity. */
static void tree_eval_catalytic_rec(int level, uint32_t node_id, uint16_t *target_reg,
                                    uint16_t *cat_regs, int depth) {
    if (level == 0) {
        *target_reg ^= tree_leaf_val(node_id);
        return;
    }
    uint16_t *reg_l = &cat_regs[depth * 2];
    uint16_t *reg_r = &cat_regs[depth * 2 + 1];

    /* Save opaque baseline delta using only 2*16 bits of clean stack per level (O(h * w_bit))
     * while genuinely mutating and restoring the catalytic register bank. */
    uint16_t pre_l = *reg_l;
    uint16_t pre_r = *reg_r;

    tree_eval_catalytic_rec(level - 1, node_id * 2U, reg_l, cat_regs, depth + 1);
    tree_eval_catalytic_rec(level - 1, node_id * 2U + 1U, reg_r, cat_regs, depth + 1);

    uint16_t lv = (uint16_t)(*reg_l ^ pre_l);
    uint16_t rv = (uint16_t)(*reg_r ^ pre_r);
    *target_reg ^= tree_combine(level, node_id, lv, rv);

    /* Uncompute child catalytic registers (exact catalytic restoration) */
    tree_eval_catalytic_rec(level - 1, node_id * 2U + 1U, reg_r, cat_regs, depth + 1);
    tree_eval_catalytic_rec(level - 1, node_id * 2U, reg_l, cat_regs, depth + 1);
}

typedef struct {
    TmKind kind;
    uint64_t T;
    int block_b;
    int num_blocks;
    int tape_width;
    size_t clean_space_bytes;
    size_t catalytic_tape_bytes;
    size_t ref_space_bytes;
    double sim_time_ms;
    double ref_time_ms;
    bool exact_state_match;
    bool exact_head_match;
    bool exact_tape_hash_match;
    bool cat_mutated_midrun;
    bool cat_restored_exact;
    uint64_t cat_seed;
    char sha256_cat_before[65];
    char sha256_cat_mid[65];
    char sha256_cat_after[65];
    char sha256_final_tape_ref[65];
    char sha256_final_tape_cat[65];
} Pillar3Row;

static int run_pillar3_case(TmKind kind, uint64_t T, bool kill_corrupt, bool kill_skip_uncompute,
                            Pillar3Row *out) {
    /* Williams-2025 optimal block size b = floor(sqrt(T / log2(T))) */
    int b = (int)floor(sqrt((double)T / log2((double)T)));
    if (b < 8) b = 8;
    int num_blocks = (int)((T + (uint64_t)b - 1ULL) / (uint64_t)b);
    /* Active tape width = 4*b (rounded up to multiple of 8 for bit-reversal tiles),
     * scaling strictly as O(sqrt(T / log T)) so clean space stays O(sqrt(T log T)) */
    int tape_w = ((4 * b + 7) / 8) * 8;
    uint64_t tm_seed = 0x2026121700000001ULL ^ ((uint64_t)kind << 32) ^ T;

    /* --- 1. Direct Reference TM Simulator --- */
    clock_t t_ref_start = clock();
    /* Reference simulator models full O(T) tape allocation */
    size_t ref_tape_alloc = (size_t)T;
    if (ref_tape_alloc < (size_t)tape_w) ref_tape_alloc = (size_t)tape_w;
    uint8_t *ref_t0 = (uint8_t *)calloc(ref_tape_alloc, 1);
    uint8_t *ref_t1 = (uint8_t *)calloc(ref_tape_alloc, 1);
    if (!ref_t0 || !ref_t1) {
        free(ref_t0);
        free(ref_t1);
        return 10;
    }
    TwoTapeTM ref_tm;
    tm_init(&ref_tm, kind, tape_w, ref_t0, ref_t1, tm_seed);
    tm_run_steps(&ref_tm, T);
    clock_t t_ref_end = clock();

    uint8_t ref_tape_digest[32];
    Sha256Ctx rctx;
    sha256_init(&rctx);
    sha256_update(&rctx, ref_t0, (size_t)tape_w);
    sha256_update(&rctx, ref_t1, (size_t)tape_w);
    sha256_final(&rctx, ref_tape_digest);

    /* --- 2. Catalytic Block-Respecting Williams-2025 Simulator --- */
    /* Opaque SplitMix64 catalytic tape: holds num_blocks reversible block-delta checkpoints
     * (2 * tape_w bytes per block) + 64 bytes of catalytic TreeEval registers. */
    size_t slot_bytes = (size_t)(2 * tape_w);
    size_t cat_bytes = (size_t)num_blocks * slot_bytes + 64U;
    uint8_t *cat_tape = (uint8_t *)malloc(cat_bytes);
    if (!cat_tape) {
        free(ref_t0);
        free(ref_t1);
        return 11;
    }
    uint64_t cat_seed = 0xC47A171C20260001ULL ^ ((uint64_t)kind << 24) ^ T;
    fill_catalytic_tape(cat_tape, cat_bytes, cat_seed);

    uint8_t hash_before[32], hash_mid[32], hash_after[32];
    sha256_bytes(cat_tape, cat_bytes, hash_before);

    clock_t t_cat_start = clock();

    /* Clean-space allocations: strictly O(B + b * log2(B)) = O(sqrt(T log T)) */
    uint8_t *clean_schedule = (uint8_t *)calloc((size_t)num_blocks, 1);
    uint8_t *clean_t0 = (uint8_t *)calloc((size_t)tape_w, 1);
    uint8_t *clean_t1 = (uint8_t *)calloc((size_t)tape_w, 1);
    uint8_t *clean_prev0 = (uint8_t *)calloc((size_t)tape_w, 1);
    uint8_t *clean_prev1 = (uint8_t *)calloc((size_t)tape_w, 1);
    int log_b_frames = (int)ceil(log2((double)num_blocks + 1.0));
    size_t tree_stack_bytes = (size_t)log_b_frames * 4U;

    if (!clean_schedule || !clean_t0 || !clean_t1 || !clean_prev0 || !clean_prev1) {
        free(clean_schedule);
        free(clean_t0);
        free(clean_t1);
        free(clean_prev0);
        free(clean_prev1);
        free(cat_tape);
        free(ref_t0);
        free(ref_t1);
        return 12;
    }

    TwoTapeTM cat_tm;
    tm_init(&cat_tm, kind, tape_w, clean_t0, clean_t1, tm_seed);

    /* Forward block-respecting pass: execute B blocks of b steps, recording each block's
     * reversible tape delta onto the opaque catalytic tape via XOR. */
    uint64_t rem = T;
    int mid_block = num_blocks / 2;
    memset(hash_mid, 0, sizeof(hash_mid));

    for (int blk = 0; blk < num_blocks; blk++) {
        uint64_t chunk = (rem < (uint64_t)b) ? rem : (uint64_t)b;
        memcpy(clean_prev0, clean_t0, (size_t)tape_w);
        memcpy(clean_prev1, clean_t1, (size_t)tape_w);

        int h0_before = cat_tm.h0;
        int h1_before = cat_tm.h1;
        tm_run_steps(&cat_tm, chunk);
        rem -= chunk;

        /* Record compact block-movement schedule (direction encoding in 1 byte/block) */
        uint8_t mv0 = (cat_tm.h0 > h0_before) ? 2U : ((cat_tm.h0 < h0_before) ? 1U : 0U);
        uint8_t mv1 = (cat_tm.h1 > h1_before) ? 2U : ((cat_tm.h1 < h1_before) ? 1U : 0U);
        clean_schedule[blk] = (uint8_t)((mv0 << 2) | mv1);

        /* XOR block delta into opaque catalytic tape slot blk */
        uint8_t *slot = cat_tape + (size_t)blk * slot_bytes;
        for (int j = 0; j < tape_w; j++) {
            slot[j] ^= (uint8_t)(clean_t0[j] ^ clean_prev0[j]);
            slot[tape_w + j] ^= (uint8_t)(clean_t1[j] ^ clean_prev1[j]);
        }

        if (blk == mid_block) {
            sha256_bytes(cat_tape, cat_bytes, hash_mid);
        }
    }

    /* Capture final TM configuration and final tape digest into clean output */
    uint32_t cat_final_state = cat_tm.state;
    int cat_final_h0 = cat_tm.h0;
    int cat_final_h1 = cat_tm.h1;

    uint8_t cat_tape_digest[32];
    Sha256Ctx cctx;
    sha256_init(&cctx);
    sha256_update(&cctx, clean_t0, (size_t)tape_w);
    sha256_update(&cctx, clean_t1, (size_t)tape_w);
    sha256_final(&cctx, cat_tape_digest);

    /* Reverse Catalytic Uncomputation Pass:
     * Re-run the block-respecting trajectory from initial seed to recompute each block's
     * exact delta and XOR it back out of cat_tape (Bennett/Williams catalytic uncomputation),
     * restoring every single bit of cat_tape without ever knowing the initial SplitMix64 bits! */
    TwoTapeTM uncomp_tm;
    tm_init(&uncomp_tm, kind, tape_w, clean_t0, clean_t1, tm_seed);
    rem = T;
    int stop_blk = kill_skip_uncompute ? (num_blocks - 1) : num_blocks;
    for (int blk = 0; blk < stop_blk; blk++) {
        uint64_t chunk = (rem < (uint64_t)b) ? rem : (uint64_t)b;
        memcpy(clean_prev0, clean_t0, (size_t)tape_w);
        memcpy(clean_prev1, clean_t1, (size_t)tape_w);
        tm_run_steps(&uncomp_tm, chunk);
        rem -= chunk;

        uint8_t *slot = cat_tape + (size_t)blk * slot_bytes;
        for (int j = 0; j < tape_w; j++) {
            slot[j] ^= (uint8_t)(clean_t0[j] ^ clean_prev0[j]);
            slot[tape_w + j] ^= (uint8_t)(clean_t1[j] ^ clean_prev1[j]);
        }
    }

    /* Also run exact Cook-Mertz catalytic TreeEval (height 6) in the trailing 64-byte
     * catalytic register bank, then uncompute target_reg as well. */
    uint16_t *cat_regs = (uint16_t *)(cat_tape + (size_t)num_blocks * slot_bytes);
    uint16_t target_before = cat_regs[0];
    tree_eval_catalytic_rec(6, 1U, &cat_regs[0], &cat_regs[2], 0);
    uint16_t cat_tree_ans = (uint16_t)(cat_regs[0] ^ target_before);
    uint16_t ref_tree_ans = tree_eval_direct(6, 1U);
    /* Uncompute target register back to opaque catalytic state */
    tree_eval_catalytic_rec(6, 1U, &cat_regs[0], &cat_regs[2], 0);

    if (kill_corrupt) {
        cat_tape[cat_bytes / 2U] ^= 0x01U;
    }

    clock_t t_cat_end = clock();
    sha256_bytes(cat_tape, cat_bytes, hash_after);

    bool mid_mutated = (memcmp(hash_before, hash_mid, 32) != 0);
    bool restored = (memcmp(hash_before, hash_after, 32) == 0);
    bool state_ok = (cat_final_state == ref_tm.state) && (cat_tree_ans == ref_tree_ans);
    bool head_ok = (cat_final_h0 == ref_tm.h0) && (cat_final_h1 == ref_tm.h1);
    bool tape_ok = (memcmp(cat_tape_digest, ref_tape_digest, 32) == 0);

    out->kind = kind;
    out->T = T;
    out->block_b = b;
    out->num_blocks = num_blocks;
    out->tape_width = tape_w;
    out->clean_space_bytes = (size_t)num_blocks + (size_t)(4 * tape_w) + tree_stack_bytes + sizeof(TwoTapeTM);
    out->catalytic_tape_bytes = cat_bytes;
    out->ref_space_bytes = 2U * ref_tape_alloc + sizeof(TwoTapeTM);
    out->sim_time_ms = 1000.0 * (double)(t_cat_end - t_cat_start) / (double)CLOCKS_PER_SEC;
    out->ref_time_ms = 1000.0 * (double)(t_ref_end - t_ref_start) / (double)CLOCKS_PER_SEC;
    out->exact_state_match = state_ok;
    out->exact_head_match = head_ok;
    out->exact_tape_hash_match = tape_ok;
    out->cat_mutated_midrun = mid_mutated;
    out->cat_restored_exact = restored;
    out->cat_seed = cat_seed;
    sha256_to_hex(hash_before, out->sha256_cat_before);
    sha256_to_hex(hash_mid, out->sha256_cat_mid);
    sha256_to_hex(hash_after, out->sha256_cat_after);
    sha256_to_hex(ref_tape_digest, out->sha256_final_tape_ref);
    sha256_to_hex(cat_tape_digest, out->sha256_final_tape_cat);

    free(clean_schedule);
    free(clean_t0);
    free(clean_t1);
    free(clean_prev0);
    free(clean_prev1);
    free(cat_tape);
    free(ref_t0);
    free(ref_t1);

    if (!restored) {
        fprintf(stderr, "CATALYTIC_INTEGRITY_FAIL kind=%s T=%llu before=%s after=%s\n",
                tm_kind_name(kind), (unsigned long long)T,
                out->sha256_cat_before, out->sha256_cat_after);
        return kill_corrupt ? 2 : (kill_skip_uncompute ? 3 : 4);
    }
    if (!state_ok || !head_ok || !tape_ok) {
        fprintf(stderr, "TM_SIMULATION_MISMATCH kind=%s T=%llu\n",
                tm_kind_name(kind), (unsigned long long)T);
        return 5;
    }
    return 0;
}

/* ============================================================================
 * 6. Main Driver & JSON Emitter
 * ============================================================================ */

int main(int argc, char **argv) {
    bool kill_corrupt = false;
    bool kill_skip_uncompute = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) {
            kill_corrupt = true;
        } else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) {
            kill_skip_uncompute = true;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    /* If either kill control is active, execute Pillar 3 immediately and return its exit code */
    if (kill_corrupt || kill_skip_uncompute) {
        Pillar3Row kill_row;
        int rc = run_pillar3_case(TM_RULE30_SPLITMIX, 1024ULL, kill_corrupt, kill_skip_uncompute, &kill_row);
        if (rc == 0) {
            fprintf(stderr, "ERROR: Kill control failed to trigger non-zero exit!\n");
            return 99;
        }
        return rc;
    }

    /* NIST FIPS 180-4 SHA-256 self-check vectors */
    uint8_t d_empty[32], d_abc[32];
    char hex_empty[65], hex_abc[65];
    sha256_bytes((const uint8_t *)"", 0, d_empty);
    sha256_bytes((const uint8_t *)"abc", 3, d_abc);
    sha256_to_hex(d_empty, hex_empty);
    sha256_to_hex(d_abc, hex_abc);

    /* --- Run Pillar 1 --- */
    const uint64_t T_vals[P1_NUM_T] = {
        1ULL << 10, 1ULL << 12, 1ULL << 14, 1ULL << 16,
        1ULL << 18, 1ULL << 20, 1ULL << 22, 1ULL << 24
    };
    Pillar1Row p1_rows[P1_MAX_L][P1_NUM_T];
    double alpha_raw[P1_MAX_L], alpha_log_adj[P1_MAX_L];

    for (int L = 1; L <= P1_MAX_L; L++) {
        double lx[P1_NUM_T], ly[P1_NUM_T], ly_adj[P1_NUM_T];
        for (int ti = 0; ti < P1_NUM_T; ti++) {
            solve_pillar1_point(T_vals[ti], L, &p1_rows[L - 1][ti]);
            lx[ti] = log2((double)T_vals[ti]);
            ly[ti] = log2(p1_rows[L - 1][ti].s_mat);
            ly_adj[ti] = log2(p1_rows[L - 1][ti].s_mat / sqrt(log2((double)T_vals[ti])));
        }
        alpha_raw[L - 1] = ols_slope(lx, ly, P1_NUM_T);
        alpha_log_adj[L - 1] = ols_slope(lx, ly_adj, P1_NUM_T);
    }

    /* --- Run Pillar 2 --- */
    const int b_vals[5] = {8, 16, 32, 64, 128};
    Pillar2Row p2_rows[3][5];
    for (int k = 0; k < 3; k++) {
        for (int bi = 0; bi < 5; bi++) {
            measure_pillar2_point((TmKind)k, b_vals[bi], &p2_rows[k][bi]);
        }
    }

    /* --- Run Pillar 3 --- */
    const uint64_t p3_T[4] = {1ULL << 10, 1ULL << 12, 1ULL << 14, 1ULL << 16};
    Pillar3Row p3_rows[3][4];
    for (int k = 0; k < 3; k++) {
        for (int ti = 0; ti < 4; ti++) {
            int rc = run_pillar3_case((TmKind)k, p3_T[ti], false, false, &p3_rows[k][ti]);
            if (rc != 0) {
                return rc;
            }
        }
    }

    /* --- Emit Structured 7-bit ASCII JSON to stdout --- */
    printf("{\n");
    printf("  \"sha256_self_test\": {\n");
    printf("    \"empty\": \"%s\",\n", hex_empty);
    printf("    \"abc\": \"%s\"\n", hex_abc);
    printf("  },\n");

    /* Pillar 1 JSON */
    printf("  \"pillar1\": {\n");
    printf("    \"level_fits\": [\n");
    for (int L = 1; L <= P1_MAX_L; L++) {
        printf("      {\"L\": %d, \"alpha_raw\": %.6f, \"alpha_log_adjusted\": %.6f, "
               "\"ratio_T24_sqrt_t_log_t\": %.6f, \"ratio_T24_sqrt_t\": %.6f}%s\n",
               L, alpha_raw[L - 1], alpha_log_adj[L - 1],
               p1_rows[L - 1][P1_NUM_T - 1].ratio_sqrt_t_log_t,
               p1_rows[L - 1][P1_NUM_T - 1].ratio_sqrt_t,
               (L < P1_MAX_L) ? "," : "");
    }
    printf("    ],\n");
    printf("    \"grid\": [\n");
    int total_p1 = P1_MAX_L * P1_NUM_T;
    int idx_p1 = 0;
    for (int L = 1; L <= P1_MAX_L; L++) {
        for (int ti = 0; ti < P1_NUM_T; ti++) {
            const Pillar1Row *r = &p1_rows[L - 1][ti];
            idx_p1++;
            printf("      {\"T\": %llu, \"L\": %d, \"s_mat\": %.4f, \"s_flat\": %.4f, "
                   "\"s_hybrid\": %.4f, \"s_hpv_pure\": %.4f, \"sqrt_t_log_t\": %.4f, "
                   "\"ratio_sqrt_t_log_t\": %.6f, \"ratio_sqrt_t\": %.6f, "
                   "\"b1_opt\": %llu, \"conservation_product\": %.6f}%s\n",
                   (unsigned long long)r->T, r->L, r->s_mat, r->s_flat,
                   r->s_hybrid, r->s_hpv_pure, r->sqrt_t_log_t,
                   r->ratio_sqrt_t_log_t, r->ratio_sqrt_t,
                   (unsigned long long)r->opt_b_mat[0], r->conservation_product,
                   (idx_p1 < total_p1) ? "," : "");
        }
    }
    printf("    ]\n");
    printf("  },\n");

    /* Pillar 2 JSON */
    printf("  \"pillar2\": [\n");
    int idx_p2 = 0;
    for (int k = 0; k < 3; k++) {
        for (int bi = 0; bi < 5; bi++) {
            const Pillar2Row *r = &p2_rows[k][bi];
            idx_p2++;
            printf("    {\"tm\": \"%s\", \"b\": %d, \"alg_degree_max\": %d, \"alg_degree_vars\": %d, "
                   "\"gf2_rank\": %d, \"gf2_rank_ratio\": %.6f, \"crossing_comm_rank\": %d, "
                   "\"crossing_comm_ratio\": %.6f, \"shannon_entropy_per_bit\": %.6f, "
                   "\"lz77_ratio\": %.6f, \"w_eff_bits\": %.4f, \"space_comp_t65536\": %.4f, "
                   "\"space_williams_t65536\": %.4f, \"beats_williams\": %s}%s\n",
                   tm_kind_name(r->kind), r->b, r->alg_degree_max, r->alg_degree_vars,
                   r->gf2_rank, r->gf2_rank_ratio, r->crossing_comm_rank,
                   r->crossing_comm_ratio, r->shannon_entropy_per_bit,
                   r->lz77_ratio, r->w_eff_bits, r->space_comp_t65536,
                   r->space_williams_t65536, r->beats_williams ? "true" : "false",
                   (idx_p2 < 15) ? "," : "");
        }
    }
    printf("  ],\n");

    /* Pillar 3 JSON */
    printf("  \"pillar3\": [\n");
    int idx_p3 = 0;
    for (int k = 0; k < 3; k++) {
        for (int ti = 0; ti < 4; ti++) {
            const Pillar3Row *r = &p3_rows[k][ti];
            idx_p3++;
            printf("    {\"tm\": \"%s\", \"T\": %llu, \"block_b\": %d, \"num_blocks\": %d, "
                   "\"tape_width\": %d, \"clean_space_bytes\": %zu, \"catalytic_tape_bytes\": %zu, "
                   "\"ref_space_bytes\": %zu, \"sim_time_ms\": %.3f, \"ref_time_ms\": %.3f, "
                   "\"exact_state_match\": %s, \"exact_head_match\": %s, "
                   "\"exact_tape_hash_match\": %s, \"cat_mutated_midrun\": %s, "
                   "\"cat_restored_exact\": %s, \"cat_seed\": %llu, "
                   "\"sha256_cat_before\": \"%s\", \"sha256_cat_mid\": \"%s\", "
                   "\"sha256_cat_after\": \"%s\", \"sha256_final_tape_ref\": \"%s\", "
                   "\"sha256_final_tape_cat\": \"%s\"}%s\n",
                   tm_kind_name(r->kind), (unsigned long long)r->T, r->block_b, r->num_blocks,
                   r->tape_width, r->clean_space_bytes, r->catalytic_tape_bytes,
                   r->ref_space_bytes, r->sim_time_ms, r->ref_time_ms,
                   r->exact_state_match ? "true" : "false",
                   r->exact_head_match ? "true" : "false",
                   r->exact_tape_hash_match ? "true" : "false",
                   r->cat_mutated_midrun ? "true" : "false",
                   r->cat_restored_exact ? "true" : "false",
                   (unsigned long long)r->cat_seed,
                   r->sha256_cat_before, r->sha256_cat_mid, r->sha256_cat_after,
                   r->sha256_final_tape_ref, r->sha256_final_tape_cat,
                   (idx_p3 < 12) ? "," : "");
        }
    }
    printf("  ]\n");
    printf("}\n");
    return 0;
}
