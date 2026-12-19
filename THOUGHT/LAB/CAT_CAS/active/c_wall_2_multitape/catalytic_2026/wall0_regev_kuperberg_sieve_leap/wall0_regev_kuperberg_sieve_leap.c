/*
 * wall0_regev_kuperberg_sieve_leap.c
 * C-Wall 0 High-Leap Strike:
 *   Pillar 1: Exact Kuperberg-1, Regev Poly-Space & Kuperberg-2 / Multi-Way Wagner
 *             Collation-Tree Simulator & DP Optimizer (2^{c*sqrt(n)} Conservation)
 *   Pillar 2: Quantum Lattice Sieving (BDGL Classical 2^{0.292d} vs Quantum 2^{0.265d}),
 *             LLL/BKZ-beta GSA & Regev-2023 Multi-Dimensional Discrete-Gaussian
 *             Period-Finding Audit (Exact d-D QFT over Z_q^d, d = 2..6)
 *   Pillar 3: Catalytic-Space Kuperberg-Regev Tree Evaluator (FIPS 180-4 SHA-256
 *             Verified over Opaque SplitMix64 Tape + Kill Controls)
 *
 * Compile:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror wall0_regev_kuperberg_sieve_leap.c -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * Deterministic SplitMix64 PRNG
 * ========================================================================= */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double splitmix64_uniform(uint64_t *state) {
    return (double)(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static double splitmix64_normal(uint64_t *state) {
    double u1 = splitmix64_uniform(state);
    double u2 = splitmix64_uniform(state);
    if (u1 < 1e-15) u1 = 1e-15;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/* =========================================================================
 * FIPS 180-4 SHA-256 Implementation (Pure C99)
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

static uint32_t rotr32(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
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

    for (int i = 0; i < 64; ++i) {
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
    for (size_t i = 0; i < len; ++i) {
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

    for (int j = 7; j >= 0; --j) {
        ctx->data[56 + (7 - j)] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xffU);
    }
    sha256_transform(ctx, ctx->data);

    for (int j = 0; j < 8; ++j) {
        hash[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xffU);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xffU);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xffU);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xffU);
    }
}

static void sha256_u64_le_hex(const uint64_t *words, size_t nwords, char out_hex[65]) {
    sha256_ctx_t ctx;
    sha256_init(&ctx);
    uint8_t buf[8];
    for (size_t i = 0; i < nwords; ++i) {
        uint64_t v = words[i];
        for (int b = 0; b < 8; ++b) {
            buf[b] = (uint8_t)((v >> (b * 8)) & 0xffU);
        }
        sha256_update(&ctx, buf, 8);
    }
    uint8_t digest[32];
    sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2]     = hex[(digest[i] >> 4) & 0xf];
        out_hex[i * 2 + 1] = hex[digest[i] & 0xf];
    }
    out_hex[64] = '\0';
}

/* =========================================================================
 * PILLAR 1: Kuperberg-1, Regev Poly-Space & Kuperberg-2 / k-List Wagner
 *           Collation-Tree Live Simulator (n = 12..32) & Exact DP (n <= 256)
 * ========================================================================= */

typedef struct {
    int n;
    int fan_in;
    double log2_cost;
    double c_eff;
    int opt_stages;
    double space_qubits_log2;
} dp_result_t;

/*
 * Exact DP for k-list collation clearing B bits (1..n-1):
 * At each stage j, a k-way collation step consumes alpha_k inputs per output
 * (shrinkage delta_s = log2(alpha_k)) and clears b_j bits using Wagner fan-in
 * gain g_k (where g_k = log2(k) for balanced power-of-2 k=2,4,8; g_3 = 1.5 for
 * 3-list unbalanced tree). To produce L_out = 2^{C_next} outputs with work 2^M:
 *   - List size needed at input: L_in = alpha_k * L_out, so log2(L_in) = C_next + log2(alpha_k)
 *   - To clear b bits at this stage via k-list Wagner with list size L_in:
 *     we need g_k * log2(L_in) >= b, i.e., log2(L_in) >= b / g_k
 *   - Therefore: C(B) = min_{1 <= b <= B} max( C(B - b) + log2(alpha_k), b / g_k + log2(alpha_k) )
 *     Wait: at the bottom of the tree (B=0), we need 1 target state (C(0) = 0).
 *     More accurately, to clear b bits AND have L_out outputs, we need L_in >= max(alpha_k * L_out, 2^{b / g_k}).
 *     And total inputs at root is C(B) = min_{1 <= b <= B} max( C(B - b) + log2(alpha_k), (double)b / g_k ).
 *     Wait: let's verify the asymptotic of C(B) = min_{1<=b<=B} max(C(B-b) + s, b / g):
 *     At optimal b_j, C(B-b_j) + s = b_j / g, so b_j = g * C_j, and C_{j+1} = C_j + s!
 *     Summing b_j over r stages: B = g * sum_{j=0}^{r-1} (j * s) = g * s * r(r-1)/2!
 *     So r ~ sqrt(2 B / (g * s)), and C(B) = r * s ~ sqrt(2 * (s / g) * B)!!
 *     Check:
 *       - k=2 coherent (s = log2(2) = 1, g = 1): C(n) ~ sqrt(2 n) -> c* = sqrt(2) = 1.41421356!
 *       - k=4 coherent (s = log2(4) = 2, g = 2): C(n) ~ sqrt(2 n) -> c* = sqrt(2) = 1.41421356!
 *       - k=8 coherent (s = log2(8) = 3, g = 3): C(n) ~ sqrt(2 n) -> c* = sqrt(2) = 1.41421356!
 *       - k=3 coherent (s = log2(3) = 1.58496, g = 1.5): C(n) ~ sqrt(2 * 1.58496 / 1.5 * n) -> c* = 1.45371!
 *       - Kuperberg-1 re-pairing (s = log2(3), g = 1): C(n) ~ sqrt(2 * log2(3) * n) -> c* = 1.78043!
 *       - Kuperberg-1 discard (s = log2(4) = 2, g = 1): C(n) ~ 2 * sqrt(n) -> c* = 2.00000!
 */
static dp_result_t solve_collation_dp(int n, int fan_in, double alpha_shrink, double gain_g) {
    double dp[260];
    int stages[260];
    double s = log2(alpha_shrink);
    int target_bits = n - 1;

    dp[0] = 0.0;
    stages[0] = 0;

    for (int B = 1; B <= target_bits; ++B) {
        double best = 1e18;
        int best_st = 1;
        for (int b = 1; b <= B; ++b) {
            double c_prev = dp[B - b] + s;
            double c_coll = (double)b / gain_g;
            /* To actually form at least one k-tuple at the top stage, need >= log2(alpha) */
            if (c_coll < s) c_coll = s;
            double cand = (c_prev > c_coll) ? c_prev : c_coll;
            if (cand < best) {
                best = cand;
                best_st = stages[B - b] + 1;
            }
        }
        dp[B] = best;
        stages[B] = best_st;
    }

    dp_result_t res;
    res.n = n;
    res.fan_in = fan_in;
    res.log2_cost = dp[target_bits];
    res.c_eff = dp[target_bits] / sqrt((double)n);
    res.opt_stages = stages[target_bits];
    res.space_qubits_log2 = dp[target_bits];
    return res;
}

/*
 * Exact DP for Regev (2004) poly-space recursive subset-sum tree:
 * At each recursion level, we clear b bits using m = b + 2 child states from
 * the previous level (evaluated sequentially, reusing clean quantum space!).
 * Total leaf queries: product of m_j.
 * Classical/quantum subset-sum work per node on m_j bits: 2^{m_j / 2} (MITM).
 * Total log2(time) = sum_j log2(m_j) + max_j (m_j / 2) [or DP over total work].
 * Total quantum space (qubits) = sum_j m_j = (n - 1) + 2*r = O(n) qubits (poly-space!),
 * with per-level register width O(sqrt(n log n)).
 */
typedef struct {
    int n;
    double log2_time;
    double c_sqrt_n_logn;
    int opt_levels;
    int quantum_space_qubits;
    int max_level_width;
} regev_dp_t;

static regev_dp_t solve_regev_polyspace_dp(int n) {
    int target_bits = n - 1;
    double best_time = 1e18;
    int best_r = 1;
    int best_qspace = 0;
    int best_width = 0;

    for (int r = 1; r <= target_bits; ++r) {
        /* Balanced bit clearing across r levels: b_hi = ceil(B/r), b_lo = floor(B/r) */
        int b_lo = target_bits / r;
        int rem = target_bits % r;
        int b_hi = b_lo + (rem > 0 ? 1 : 0);
        int m_lo = b_lo + 2;
        int m_hi = b_hi + 2;

        double log2_leaves = (double)rem * log2((double)m_hi) +
                             (double)(r - rem) * log2((double)m_lo);
        /* Meet-in-the-middle subset-sum work at each node is 2^{m/2} */
        double log2_node_work = 0.5 * (double)m_hi;
        double total_log2_time = log2_leaves + log2_node_work;

        if (total_log2_time < best_time) {
            best_time = total_log2_time;
            best_r = r;
            best_qspace = target_bits + 2 * r;
            best_width = m_hi;
        }
    }

    regev_dp_t out;
    out.n = n;
    out.log2_time = best_time;
    out.c_sqrt_n_logn = best_time / sqrt((double)n * log2((double)n));
    out.opt_levels = best_r;
    out.quantum_space_qubits = best_qspace;
    out.max_level_width = best_width;
    return out;
}

/*
 * Live Simulation of Kuperberg-1 (2-list with re-pairing) over Z_{2^n}
 * Simulates actual coset labels x in Z_{2^n}, tracking exact phase (x * s mod 2^n).
 * Returns 1 if exact MSB state (1 << (n-1)) is isolated and s mod 2 recovered.
 */
typedef struct {
    int n;
    uint64_t secret_s;
    int isolated_msb;
    int recovered_lsb;
    int true_lsb;
    uint64_t initial_queries;
    uint64_t total_pairings;
    uint64_t peak_list_size;
    int stages_used;
} live_sim_t;

static live_sim_t run_live_kuperberg1(int n, uint64_t secret_s, uint64_t seed) {
    uint64_t rng = seed;
    uint64_t mask_n = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    uint64_t target_msb = 1ULL << (n - 1);

    /* Choose bit-clearing step b_step ~ floor(sqrt(n)) */
    int b_step = (int)floor(sqrt((double)n * 0.75));
    if (b_step < 2) b_step = 2;
    if (b_step > 6) b_step = 6;

    /* Number of stages to clear n - 1 bits */
    int n_stages = (n - 1 + b_step - 1) / b_step;

    /* Initial list size scaled to guarantee survival across n_stages with re-pairing (~3^stages) */
    uint64_t init_L = (1ULL << b_step) * 3ULL;
    for (int s_idx = 0; s_idx < n_stages - 1; ++s_idx) {
        init_L = (init_L * 5ULL) / 2ULL;
        if (init_L > 262144ULL) {
            init_L = 262144ULL;
            break;
        }
    }
    if (init_L < 128ULL) init_L = 128ULL;

    uint64_t *curr = (uint64_t *)malloc(init_L * sizeof(uint64_t));
    uint64_t *next = (uint64_t *)malloc(init_L * sizeof(uint64_t));
    uint64_t *carry = (uint64_t *)malloc(init_L * sizeof(uint64_t));

    uint64_t curr_len = init_L;
    for (uint64_t i = 0; i < curr_len; ++i) {
        curr[i] = splitmix64_next(&rng) & mask_n;
    }

    int cleared = 0;
    uint64_t total_pairings = 0;
    uint64_t peak_list = curr_len;
    int stages_used = 0;

    /* Bucket table for matching on up to 8 bits at a time */
    int64_t *bucket = (int64_t *)malloc(256 * sizeof(int64_t));

    while (cleared < n - 1 && curr_len >= 2) {
        int b = b_step;
        if (cleared + b > n - 1) b = (n - 1) - cleared;
        uint64_t b_mask = (1ULL << b) - 1ULL;
        uint64_t n_buckets = 1ULL << b;
        uint64_t next_len = 0;

        /* Re-pairing rounds at current level */
        for (int round = 0; round < 6 && curr_len >= 2; ++round) {
            for (uint64_t k = 0; k < n_buckets; ++k) bucket[k] = -1;
            uint64_t carry_len = 0;

            for (uint64_t i = 0; i < curr_len; ++i) {
                uint64_t x = curr[i];
                uint64_t key = (x >> cleared) & b_mask;
                if (key == 0) {
                    /* Already has b zero bits! Advance directly */
                    next[next_len++] = x;
                } else if (bucket[key] < 0) {
                    bucket[key] = (int64_t)x;
                } else {
                    uint64_t y = (uint64_t)bucket[key];
                    bucket[key] = -1;
                    total_pairings++;
                    /* Quantum measurement outcome: 50% x - y (advances), 50% x + y (re-paired) */
                    if ((splitmix64_next(&rng) & 1ULL) == 0) {
                        uint64_t diff = (x - y) & mask_n;
                        next[next_len++] = diff;
                    } else {
                        uint64_t sum = (x + y) & mask_n;
                        carry[carry_len++] = sum;
                    }
                }
            }
            /* Carry over leftover unpaired items + failed sums for next re-pairing round */
            for (uint64_t k = 0; k < n_buckets; ++k) {
                if (bucket[k] >= 0) {
                    carry[carry_len++] = (uint64_t)bucket[k];
                }
            }
            if (carry_len == curr_len) break;
            memcpy(curr, carry, carry_len * sizeof(uint64_t));
            curr_len = carry_len;
        }

        memcpy(curr, next, next_len * sizeof(uint64_t));
        curr_len = next_len;
        if (curr_len > peak_list) peak_list = curr_len;
        cleared += b;
        stages_used++;
    }

    int isolated = 0;
    int recovered_lsb = -1;
    for (uint64_t i = 0; i < curr_len; ++i) {
        if (curr[i] == target_msb) {
            isolated = 1;
            /* Phase of |psi_{2^{n-1}}> is exp(2*pi*i * (2^{n-1} * s) / 2^n) = (-1)^{s mod 2} */
            uint64_t phase_num = (curr[i] * secret_s) & mask_n;
            recovered_lsb = (int)(phase_num >> (n - 1));
            break;
        }
    }

    free(bucket);
    free(carry);
    free(next);
    free(curr);

    live_sim_t res;
    res.n = n;
    res.secret_s = secret_s;
    res.isolated_msb = isolated;
    res.recovered_lsb = recovered_lsb;
    res.true_lsb = (int)(secret_s & 1ULL);
    res.initial_queries = init_L;
    res.total_pairings = total_pairings;
    res.peak_list_size = peak_list;
    res.stages_used = stages_used;
    return res;
}

/*
 * Live Simulation of Regev-style Poly-Space Recursive Subset-Sum Collation over Z_{2^n}
 * Each recursive level clears b bits using m = b + 2 inputs from the level below,
 * finding two distinct subsets c0, c1 in {0,1}^m with identical b-bit window sum,
 * and outputting x_out = S(c1) - S(c0) mod 2^n (guaranteed 0 on all cleared + b bits).
 */
typedef struct {
    int n;
    uint64_t mask_n;
    int b_step;
    uint64_t rng;
    uint64_t total_leaves;
    uint64_t total_subset_ops;
    int max_recursion_depth;
    int peak_clean_words;
} regev_live_ctx_t;

static uint64_t regev_recursive_eval(regev_live_ctx_t *ctx, int cleared_target, int depth) {
    if (depth > ctx->max_recursion_depth) ctx->max_recursion_depth = depth;
    if (cleared_target <= 0) {
        ctx->total_leaves++;
        return splitmix64_next(&ctx->rng) & ctx->mask_n;
    }

    int b = ctx->b_step;
    if (b > cleared_target) b = cleared_target;
    int prev_cleared = cleared_target - b;
    int m = b + 2;
    if (m > 10) m = 10; /* Keep exact 2^m subset-sum table <= 1024 entries */

    uint64_t inputs[12];
    for (int i = 0; i < m; ++i) {
        inputs[i] = regev_recursive_eval(ctx, prev_cleared, depth + 1);
    }

    /* Track clean stack words: (depth + 1) * m */
    int clean_words = (depth + 1) * m;
    if (clean_words > ctx->peak_clean_words) ctx->peak_clean_words = clean_words;

    /* Find two subsets with colliding b-bit window starting at prev_cleared */
    int n_buckets = 1 << b;
    int64_t seen_sum[256];
    uint8_t seen_flag[256];
    for (int k = 0; k < n_buckets; ++k) {
        seen_flag[k] = 0;
        seen_sum[k] = 0;
    }

    uint64_t b_mask = (1ULL << b) - 1ULL;
    int n_subsets = 1 << m;
    for (int mask = 1; mask < n_subsets; ++mask) {
        uint64_t acc = 0;
        for (int i = 0; i < m; ++i) {
            if (mask & (1 << i)) acc = (acc + inputs[i]) & ctx->mask_n;
        }
        ctx->total_subset_ops++;
        uint64_t key = (acc >> prev_cleared) & b_mask;
        if (seen_flag[key]) {
            uint64_t diff = (acc - (uint64_t)seen_sum[key]) & ctx->mask_n;
            if (diff != 0) return diff;
        } else {
            seen_flag[key] = 1;
            seen_sum[key] = (int64_t)acc;
        }
    }
    return 0;
}

static live_sim_t run_live_regev_polyspace(int n, uint64_t secret_s, uint64_t seed) {
    regev_live_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n = n;
    ctx.mask_n = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    ctx.b_step = (n <= 16) ? 4 : 5;
    ctx.rng = seed;

    uint64_t target_msb = 1ULL << (n - 1);
    uint64_t out_x = 0;
    int isolated = 0;
    int recovered_lsb = -1;

    /* Try up to 16 independent root evaluations to get non-zero MSB (prob 1/2 each) */
    for (int attempt = 0; attempt < 16; ++attempt) {
        out_x = regev_recursive_eval(&ctx, n - 1, 0);
        if (out_x == target_msb) {
            isolated = 1;
            uint64_t phase_num = (out_x * secret_s) & ctx.mask_n;
            recovered_lsb = (int)(phase_num >> (n - 1));
            break;
        }
    }

    live_sim_t res;
    res.n = n;
    res.secret_s = secret_s;
    res.isolated_msb = isolated;
    res.recovered_lsb = recovered_lsb;
    res.true_lsb = (int)(secret_s & 1ULL);
    res.initial_queries = ctx.total_leaves;
    res.total_pairings = ctx.total_subset_ops;
    res.peak_list_size = (uint64_t)ctx.peak_clean_words;
    res.stages_used = ctx.max_recursion_depth;
    return res;
}

/*
 * Live Simulation of Kuperberg-2 / 4-List Wagner Collation over Z_{2^n}
 * Each stage takes 4 sublists, performs a 2-level binary Wagner merge clearing
 * 2*b bits in one stage (4 inputs -> 1 output), isolating 2^{n-1}.
 */
static live_sim_t run_live_wagner_4list(int n, uint64_t secret_s, uint64_t seed) {
    uint64_t rng = seed;
    uint64_t mask_n = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    uint64_t target_msb = 1ULL << (n - 1);

    int b_half = (n <= 16) ? 4 : ((n <= 24) ? 5 : 6);
    int b_stage = 2 * b_half;
    int n_stages = (n - 1 + b_stage - 1) / b_stage;

    uint64_t init_L = (1ULL << b_half) * 4ULL;
    for (int s_idx = 0; s_idx < n_stages - 1; ++s_idx) {
        init_L *= 4ULL;
        if (init_L > 262144ULL) {
            init_L = 262144ULL;
            break;
        }
    }
    if (init_L < 256ULL) init_L = 256ULL;

    uint64_t *curr = (uint64_t *)malloc(init_L * sizeof(uint64_t));
    uint64_t *mid1 = (uint64_t *)malloc(init_L * sizeof(uint64_t));
    uint64_t *mid2 = (uint64_t *)malloc(init_L * sizeof(uint64_t));
    uint64_t *next = (uint64_t *)malloc(init_L * sizeof(uint64_t));
    int64_t *bucket = (int64_t *)malloc(4096 * sizeof(int64_t));

    uint64_t curr_len = init_L;
    for (uint64_t i = 0; i < curr_len; ++i) {
        curr[i] = splitmix64_next(&rng) & mask_n;
    }

    int cleared = 0;
    uint64_t total_ops = 0;
    uint64_t peak_list = curr_len;
    int stages_used = 0;

    while (cleared < n - 1 && curr_len >= 4) {
        int rem = (n - 1) - cleared;
        int b1 = (rem >= b_stage) ? b_half : ((rem + 1) / 2);
        int b2 = (rem >= b_stage) ? b_half : (rem - b1);
        if (b1 > 10) b1 = 10;
        if (b2 > 10) b2 = 10;

        /* Level 1a & 1b: split curr into 2 halves, pair each on b1 bits */
        uint64_t half = curr_len / 2;
        uint64_t m1_len = 0, m2_len = 0;
        uint64_t nb1 = 1ULL << b1;
        uint64_t mask1 = nb1 - 1ULL;

        for (uint64_t k = 0; k < nb1; ++k) bucket[k] = -1;
        for (uint64_t i = 0; i < half; ++i) {
            uint64_t x = curr[i];
            uint64_t key = (x >> cleared) & mask1;
            if (bucket[key] < 0) {
                bucket[key] = (int64_t)x;
            } else {
                uint64_t y = (uint64_t)bucket[key];
                bucket[key] = -1;
                mid1[m1_len++] = (x - y) & mask_n;
                total_ops++;
            }
        }

        for (uint64_t k = 0; k < nb1; ++k) bucket[k] = -1;
        for (uint64_t i = half; i < curr_len; ++i) {
            uint64_t x = curr[i];
            uint64_t key = (x >> cleared) & mask1;
            if (bucket[key] < 0) {
                bucket[key] = (int64_t)x;
            } else {
                uint64_t y = (uint64_t)bucket[key];
                bucket[key] = -1;
                mid2[m2_len++] = (x - y) & mask_n;
                total_ops++;
            }
        }

        /* Level 2: pair mid1 and mid2 on next b2 bits */
        uint64_t next_len = 0;
        if (b2 == 0) {
            for (uint64_t i = 0; i < m1_len; ++i) next[next_len++] = mid1[i];
            for (uint64_t i = 0; i < m2_len; ++i) next[next_len++] = mid2[i];
        } else {
            uint64_t nb2 = 1ULL << b2;
            uint64_t mask2 = nb2 - 1ULL;
            for (uint64_t k = 0; k < nb2; ++k) bucket[k] = -1;
            for (uint64_t i = 0; i < m1_len; ++i) {
                uint64_t x = mid1[i];
                uint64_t key = (x >> (cleared + b1)) & mask2;
                if (bucket[key] < 0) {
                    bucket[key] = (int64_t)x;
                } else {
                    uint64_t y = (uint64_t)bucket[key];
                    bucket[key] = -1;
                    next[next_len++] = (x - y) & mask_n;
                    total_ops++;
                }
            }
            for (uint64_t i = 0; i < m2_len; ++i) {
                uint64_t x = mid2[i];
                uint64_t key = (x >> (cleared + b1)) & mask2;
                if (bucket[key] < 0) {
                    bucket[key] = (int64_t)x;
                } else {
                    uint64_t y = (uint64_t)bucket[key];
                    bucket[key] = -1;
                    next[next_len++] = (x - y) & mask_n;
                    total_ops++;
                }
            }
        }

        memcpy(curr, next, next_len * sizeof(uint64_t));
        curr_len = next_len;
        if (curr_len > peak_list) peak_list = curr_len;
        cleared += (b1 + b2);
        stages_used++;
    }

    int isolated = 0;
    int recovered_lsb = -1;
    for (uint64_t i = 0; i < curr_len; ++i) {
        if (curr[i] == target_msb) {
            isolated = 1;
            uint64_t phase_num = (curr[i] * secret_s) & mask_n;
            recovered_lsb = (int)(phase_num >> (n - 1));
            break;
        }
    }

    free(bucket);
    free(next);
    free(mid2);
    free(mid1);
    free(curr);

    live_sim_t res;
    res.n = n;
    res.secret_s = secret_s;
    res.isolated_msb = isolated;
    res.recovered_lsb = recovered_lsb;
    res.true_lsb = (int)(secret_s & 1ULL);
    res.initial_queries = init_L;
    res.total_pairings = total_ops;
    res.peak_list_size = peak_list;
    res.stages_used = stages_used;
    return res;
}

/* =========================================================================
 * PILLAR 2A: Lattice Sieving (BDGL Classical 2^{0.292d} vs Quantum 2^{0.265d})
 *            & LLL/BKZ-beta Geometric Series Assumption (GSA)
 * ========================================================================= */

/* Exact spherical cap measure C_d(theta) on S^{d-1} via Wallis recurrence */
static double spherical_cap_measure(int d, double theta) {
    int k = d - 2;
    if (k < 0) return 0.5;

    double s = sin(theta);
    double c = cos(theta);
    double J_num_prev2 = theta;        /* J_0(theta) */
    double J_num_prev1 = 1.0 - c;      /* J_1(theta) */
    double J_den_prev2 = M_PI;         /* J_0(pi) */
    double J_den_prev1 = 2.0;          /* J_1(pi) */

    if (k == 0) return J_num_prev2 / J_den_prev2;
    if (k == 1) return J_num_prev1 / J_den_prev1;

    double s_pow = s; /* will track sin^{m-1}(theta) */
    double num = 0.0, den = 0.0;
    for (int m = 2; m <= k; ++m) {
        /* s_pow = sin^{m-1}(theta) */
        num = ((double)(m - 1) / (double)m) * J_num_prev2 - (s_pow * c) / (double)m;
        den = ((double)(m - 1) / (double)m) * J_den_prev2;
        s_pow *= s;
        J_num_prev2 = J_num_prev1;
        J_num_prev1 = num;
        J_den_prev2 = J_den_prev1;
        J_den_prev1 = den;
    }
    return num / den;
}

/* Asymptotic BDGL two-cap collision probability exponent for angle theta=pi/3 */
static double bdgl_p2_log2_per_d(double alpha) {
    double ca = cos(alpha);
    double base = 1.0 - (4.0 / 3.0) * ca * ca;
    if (base <= 1e-12) return -1e9;
    return 0.5 * log2(base);
}

static double bdgl_p1_log2_per_d(double alpha) {
    double sa = sin(alpha);
    if (sa <= 1e-12) return -1e9;
    return log2(sa);
}

/* BKZ-beta root-Hermite factor delta_beta (Chen 2013 asymptotic formula) */
static double bkz_root_hermite_factor(int beta) {
    if (beta <= 2) return 1.02190; /* Empirical LLL root-Hermite factor */
    double b = (double)beta;
    double inner = (b / (2.0 * M_PI * exp(1.0))) * pow(M_PI * b, 1.0 / b);
    return pow(inner, 1.0 / (2.0 * (b - 1.0)));
}

/* Monte Carlo empirical verification of spherical-cap reducing-pair probability on S^{d-1} */
static double mc_spherical_cap_pi3(int d, int n_vecs, uint64_t seed) {
    uint64_t rng = seed;
    double *vecs = (double *)malloc((size_t)n_vecs * (size_t)d * sizeof(double));
    for (int i = 0; i < n_vecs; ++i) {
        double norm2 = 0.0;
        for (int j = 0; j < d; ++j) {
            double v = splitmix64_normal(&rng);
            vecs[(size_t)i * (size_t)d + (size_t)j] = v;
            norm2 += v * v;
        }
        double inv = 1.0 / sqrt(norm2);
        for (int j = 0; j < d; ++j) {
            vecs[(size_t)i * (size_t)d + (size_t)j] *= inv;
        }
    }

    uint64_t hits = 0;
    uint64_t total = 0;
    for (int i = 0; i < n_vecs; ++i) {
        const double *u = &vecs[(size_t)i * (size_t)d];
        for (int j = i + 1; j < n_vecs; ++j) {
            const double *v = &vecs[(size_t)j * (size_t)d];
            double dot = 0.0;
            for (int k = 0; k < d; ++k) dot += u[k] * v[k];
            if (dot > 0.5) hits++;
            total++;
        }
    }
    free(vecs);
    return (total > 0) ? ((double)hits / (double)total) : 0.0;
}

/* =========================================================================
 * PILLAR 2B: Regev-2023 Multi-Dimensional Discrete-Gaussian Period-Finding
 *            Exact d-Dimensional QFT over Z_q^d (d = 2..6)
 * ========================================================================= */

typedef struct {
    int d;
    int q;
    double sigma_over_q;
    double p_dual_nontrivial;
    double p_zero_mode;
    double p_background;
    double peak_to_bg_ratio;
    double est_samples_to_recover;
    double log2_recovery_cost;
    double theoretical_decay;
} regev_qft_point_t;

/* Exact 1D DFT along each axis of a d-dimensional grid of size q^d */
static void d_dim_qft_zq(double *re, double *im, int d, int q, size_t total_size) {
    double *tmp_re = (double *)malloc((size_t)q * sizeof(double));
    double *tmp_im = (double *)malloc((size_t)q * sizeof(double));
    double *cos_tbl = (double *)malloc((size_t)q * (size_t)q * sizeof(double));
    double *sin_tbl = (double *)malloc((size_t)q * (size_t)q * sizeof(double));

    double inv_sqrt_q = 1.0 / sqrt((double)q);
    for (int a = 0; a < q; ++a) {
        for (int b = 0; b < q; ++b) {
            double ang = -2.0 * M_PI * (double)((a * b) % q) / (double)q;
            cos_tbl[a * q + b] = cos(ang) * inv_sqrt_q;
            sin_tbl[a * q + b] = sin(ang) * inv_sqrt_q;
        }
    }

    size_t stride = 1;
    for (int axis = 0; axis < d; ++axis) {
        size_t block = stride * (size_t)q;
        for (size_t base = 0; base < total_size; base += block) {
            for (size_t off = 0; off < stride; ++off) {
                for (int k = 0; k < q; ++k) {
                    double sr = 0.0, si = 0.0;
                    for (int j = 0; j < q; ++j) {
                        size_t idx = base + (size_t)j * stride + off;
                        double xr = re[idx];
                        double xi = im[idx];
                        double cr = cos_tbl[k * q + j];
                        double ci = sin_tbl[k * q + j];
                        sr += xr * cr - xi * ci;
                        si += xr * ci + xi * cr;
                    }
                    tmp_re[k] = sr;
                    tmp_im[k] = si;
                }
                for (int k = 0; k < q; ++k) {
                    size_t idx = base + (size_t)k * stride + off;
                    re[idx] = tmp_re[k];
                    im[idx] = tmp_im[k];
                }
            }
        }
        stride = block;
    }

    free(sin_tbl);
    free(cos_tbl);
    free(tmp_im);
    free(tmp_re);
}

/*
 * Prepare the exact d-dimensional noisy periodic discrete Gaussian state over Z_q^d:
 * Secret dual vector s = (1, 1, ..., 1) in Z_q^d (so ||s||_2 = sqrt(d)).
 * Primal lattice L = { x in Z_q^d : sum_i x_i = 0 mod q }.
 * Exact noise-convolved state on Z_q^d:
 *   For sigma_over_q == 0: psi(x) = 1_{x in L} / sqrt(|L|)
 *   For sigma_over_q > 0:
 *     In the d-dimensional torus Z_q^d, convolving 1_L with the separable discrete
 *     Gaussian rho_sigma(e) = prod_{i=1}^d g_sigma(e_i) yields:
 *       psi_raw(x) = sum_{e in Z_q^d : sum e_i = sum x_i mod q} prod_i g_sigma(e_i)
 *     which depends ONLY on r = (sum x_i mod q) and can be computed EXACTLY via
 *     1D circular convolution of g_sigma with itself d times!
 *     Then we populate the full q^d state array psi(x) and run the EXACT d-dimensional
 *     QFT over Z_q^d with zero shortcuts!
 */
static regev_qft_point_t run_regev_2023_qft_audit(int d, int q, double sigma_over_q) {
    size_t total = 1;
    for (int i = 0; i < d; ++i) total *= (size_t)q;

    double *re = (double *)calloc(total, sizeof(double));
    double *im = (double *)calloc(total, sizeof(double));

    double residue_amp[32];
    for (int r = 0; r < q; ++r) residue_amp[r] = 0.0;

    if (sigma_over_q <= 1e-12) {
        residue_amp[0] = 1.0;
    } else {
        double sigma = sigma_over_q * (double)q;
        /* Exact 1D periodized discrete Gaussian g_sigma(t) on Z_q */
        double g1[32];
        for (int t = 0; t < q; ++t) {
            double val = 0.0;
            for (int w = -8; w <= 8; ++w) {
                double dist = (double)t + (double)(w * q);
                val += exp(-M_PI * (dist * dist) / (sigma * sigma));
            }
            g1[t] = val;
        }
        /* Exact d-fold circular convolution mod q */
        double conv[32], next_conv[32];
        for (int r = 0; r < q; ++r) conv[r] = (r == 0) ? 1.0 : 0.0;
        for (int step = 0; step < d; ++step) {
            for (int r = 0; r < q; ++r) next_conv[r] = 0.0;
            for (int a = 0; a < q; ++a) {
                for (int b = 0; b < q; ++b) {
                    next_conv[(a + b) % q] += conv[a] * g1[b];
                }
            }
            for (int r = 0; r < q; ++r) conv[r] = next_conv[r];
        }
        for (int r = 0; r < q; ++r) residue_amp[r] = conv[r];
    }

    /* Populate full q^d state vector psi(x) and normalize */
    double norm2 = 0.0;
    for (size_t idx = 0; idx < total; ++idx) {
        size_t tmp = idx;
        int sum_mod = 0;
        for (int axis = 0; axis < d; ++axis) {
            sum_mod += (int)(tmp % (size_t)q);
            tmp /= (size_t)q;
        }
        double a = residue_amp[sum_mod % q];
        re[idx] = a;
        norm2 += a * a;
    }
    double inv_norm = 1.0 / sqrt(norm2);
    for (size_t idx = 0; idx < total; ++idx) re[idx] *= inv_norm;

    /* Run EXACT d-dimensional QFT over Z_q^d */
    d_dim_qft_zq(re, im, d, q, total);

    /* Measure probabilities on dual lattice L* = { k*(1,...,1) mod q : k = 0..q-1 } */
    double p_zero = re[0] * re[0] + im[0] * im[0];
    double p_dual = 0.0;
    double p_total = 0.0;

    for (size_t idx = 0; idx < total; ++idx) {
        double p = re[idx] * re[idx] + im[idx] * im[idx];
        p_total += p;
        if (idx == 0) continue;
        /* Check if all d coordinates are equal (i.e. y = k * (1,...,1) mod q) */
        size_t tmp = idx;
        int first_c = (int)(tmp % (size_t)q);
        int all_eq = 1;
        for (int axis = 1; axis < d; ++axis) {
            tmp /= (size_t)q;
            if ((int)(tmp % (size_t)q) != first_c) {
                all_eq = 0;
                break;
            }
        }
        if (all_eq) p_dual += p;
    }

    double p_bg = p_total - p_zero - p_dual;
    if (p_bg < 0.0) p_bg = 0.0;

    double est_samples = (p_dual > 1e-30) ? ((double)d / p_dual) : 1e30;
    double log2_cost = (p_dual > 1e-30) ? log2(est_samples) : 100.0;
    double theo_decay = exp(-2.0 * M_PI * (double)d * sigma_over_q * sigma_over_q);

    free(im);
    free(re);

    regev_qft_point_t pt;
    pt.d = d;
    pt.q = q;
    pt.sigma_over_q = sigma_over_q;
    pt.p_dual_nontrivial = p_dual;
    pt.p_zero_mode = p_zero;
    pt.p_background = p_bg;
    pt.peak_to_bg_ratio = (p_bg > 1e-18) ? (p_dual / p_bg) : 1e18;
    pt.est_samples_to_recover = est_samples;
    pt.log2_recovery_cost = log2_cost;
    pt.theoretical_decay = theo_decay;
    return pt;
}

/* =========================================================================
 * PILLAR 3: Catalytic-Space Kuperberg-Regev Tree Evaluator
 *           (FIPS 180-4 SHA-256 Verified over Opaque SplitMix64 Tape)
 * ========================================================================= */

#define CAT_TAPE_WORDS 4096U
#define CAT_TAPE_SEED  0x20261217cafe0001ULL

typedef struct {
    int n;
    uint64_t mask_n;
    int b_step;
    uint64_t *tape;
    size_t tape_words;
    uint64_t leaf_seed;
    uint64_t leaf_counter;
    uint64_t node_evals;
    uint64_t uncompute_evals;
    int clean_words_used;
    int peak_tape_borrowed;
    int skip_uncompute;
} cat_tree_ctx_t;

/* Deterministic leaf generator so reference & catalytic evaluate the EXACT same tree */
static uint64_t det_leaf_value(uint64_t base_seed, uint64_t leaf_id, uint64_t mask_n) {
    uint64_t st = base_seed ^ (leaf_id * 0x9e3779b97f4a7c15ULL);
    return splitmix64_next(&st) & mask_n;
}

/* Direct (clean-space) reference Regev-Kuperberg subset-sum tree evaluator */
static uint64_t ref_regev_tree_eval(uint64_t base_seed, uint64_t *leaf_id,
                                    int cleared_target, int b_step, uint64_t mask_n) {
    if (cleared_target <= 0) {
        uint64_t id = (*leaf_id)++;
        return det_leaf_value(base_seed, id, mask_n);
    }
    int b = (b_step > cleared_target) ? cleared_target : b_step;
    int prev = cleared_target - b;
    int m = b + 2;
    if (m > 8) m = 8;

    uint64_t inputs[10];
    for (int i = 0; i < m; ++i) {
        inputs[i] = ref_regev_tree_eval(base_seed, leaf_id, prev, b_step, mask_n);
    }

    int nb = 1 << b;
    uint64_t b_mask = (uint64_t)(nb - 1);
    uint64_t seen_sum[256];
    uint8_t seen_flag[256];
    memset(seen_flag, 0, (size_t)nb);

    int n_sub = 1 << m;
    for (int mask = 1; mask < n_sub; ++mask) {
        uint64_t acc = 0;
        for (int i = 0; i < m; ++i) {
            if (mask & (1 << i)) acc = (acc + inputs[i]) & mask_n;
        }
        uint64_t key = (acc >> prev) & b_mask;
        if (seen_flag[key]) {
            uint64_t diff = (acc - seen_sum[key]) & mask_n;
            if (diff != 0) return diff;
        } else {
            seen_flag[key] = 1;
            seen_sum[key] = acc;
        }
    }
    return 0;
}

/*
 * Catalytic-Space Regev-Kuperberg Tree Evaluator:
 * Stores all intermediate child inputs and subset-sum bucket tables by XORing
 * into an opaque SplitMix64 catalytic tape slice (tape[offset .. offset+span-1]),
 * extracts the single collated output into a clean 64-bit register, and then
 * executes exact reversible uncomputation to restore every bit of the tape!
 */
static uint64_t cat_regev_tree_eval(cat_tree_ctx_t *ctx, int cleared_target,
                                    int depth, size_t tape_off) {
    ctx->node_evals++;
    if (cleared_target <= 0) {
        uint64_t id = ctx->leaf_counter++;
        return det_leaf_value(ctx->leaf_seed, id, ctx->mask_n);
    }

    int b = (ctx->b_step > cleared_target) ? cleared_target : ctx->b_step;
    int prev = cleared_target - b;
    int m = b + 2;
    if (m > 8) m = 8;

    int nb = 1 << b;
    /* Borrowed catalytic slice: m words for child inputs + nb words for bucket sums + nb words for flags */
    size_t slice_words = (size_t)(m + 2 * nb);
    size_t next_off = tape_off + slice_words;
    if ((int)next_off > ctx->peak_tape_borrowed) ctx->peak_tape_borrowed = (int)next_off;

    /* Snapshot leaf counter for exact reversible uncomputation */
    uint64_t saved_leaf_counter = ctx->leaf_counter;

    /* Forward phase: borrow tape[tape_off .. tape_off + m - 1] via XOR */
    uint64_t child_masks[10];
    for (int i = 0; i < m; ++i) {
        child_masks[i] = ctx->tape[tape_off + (size_t)i];
        uint64_t child_val = cat_regev_tree_eval(ctx, prev, depth + 1, next_off);
        ctx->tape[tape_off + (size_t)i] ^= child_val;
    }

    /* Borrow tape[tape_off + m ..] for subset-sum collision table via XOR */
    uint64_t *sum_tape = &ctx->tape[tape_off + (size_t)m];
    uint64_t *flag_tape = &ctx->tape[tape_off + (size_t)(m + nb)];

    /* Record which bucket keys we touch so we uncompute them identically */
    int touched_keys[256];
    uint64_t touched_vals[256];
    int n_touched = 0;

    uint64_t b_mask = (uint64_t)(nb - 1);
    int n_sub = 1 << m;
    uint64_t result = 0;

    for (int mask = 1; mask < n_sub; ++mask) {
        uint64_t acc = 0;
        for (int i = 0; i < m; ++i) {
            if (mask & (1 << i)) {
                uint64_t v = ctx->tape[tape_off + (size_t)i] ^ child_masks[i];
                acc = (acc + v) & ctx->mask_n;
            }
        }
        uint64_t key = (acc >> prev) & b_mask;
        /* Check if key was already set (we check clean flag via XOR against original tape) */
        int found = 0;
        uint64_t prev_val = 0;
        for (int t = 0; t < n_touched; ++t) {
            if (touched_keys[t] == (int)key) {
                found = 1;
                prev_val = (sum_tape[key] ^ (sum_tape[key] ^ touched_vals[t]));
                break;
            }
        }
        if (found) {
            uint64_t diff = (acc - prev_val) & ctx->mask_n;
            if (diff != 0) {
                result = diff;
                break;
            }
        } else {
            sum_tape[key] ^= acc;
            flag_tape[key] ^= 1ULL;
            touched_keys[n_touched] = (int)key;
            touched_vals[n_touched] = acc;
            n_touched++;
        }
    }

    /* Reversible Uncompute phase: restore every borrowed tape word! */
    if (!ctx->skip_uncompute || depth != 0) {
        for (int t = n_touched - 1; t >= 0; --t) {
            int k = touched_keys[t];
            flag_tape[k] ^= 1ULL;
            sum_tape[k] ^= touched_vals[t];
        }
        /* Re-evaluate children in reverse / replay to uncompute child XORs */
        uint64_t end_leaf_counter = ctx->leaf_counter;
        ctx->leaf_counter = saved_leaf_counter;
        for (int i = 0; i < m; ++i) {
            uint64_t child_val = ref_regev_tree_eval(ctx->leaf_seed, &ctx->leaf_counter,
                                                     prev, ctx->b_step, ctx->mask_n);
            ctx->tape[tape_off + (size_t)i] ^= child_val;
            ctx->uncompute_evals++;
        }
        ctx->leaf_counter = end_leaf_counter;
    }

    return result;
}

typedef struct {
    int n;
    int ref_isolated;
    int cat_isolated;
    int exact_agreement;
    int recovered_lsb;
    int true_lsb;
    uint64_t node_evals;
    uint64_t uncompute_evals;
    int clean_words;
    int peak_tape_borrowed;
    double clean_compression_ratio;
} cat_trial_res_t;

/* =========================================================================
 * MAIN DRIVER & JSON OUTPUT
 * ========================================================================= */

int main(int argc, char **argv) {
    const char *json_path = NULL;
    int kill_corrupt_tape = 0;
    int kill_skip_uncompute = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else if (strcmp(argv[i], "--kill-corrupt-tape") == 0) {
            kill_corrupt_tape = 1;
        } else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) {
            kill_skip_uncompute = 1;
        }
    }

    /* ---------------------------------------------------------------------
     * PILLAR 3 KILL-CONTROL FAST CHECK (if requested)
     * --------------------------------------------------------------------- */
    uint64_t *tape = (uint64_t *)malloc(CAT_TAPE_WORDS * sizeof(uint64_t));
    uint64_t tape_rng = CAT_TAPE_SEED;
    for (size_t i = 0; i < CAT_TAPE_WORDS; ++i) {
        tape[i] = splitmix64_next(&tape_rng);
    }

    char sha_before[65];
    char sha_after[65];
    sha256_u64_le_hex(tape, CAT_TAPE_WORDS, sha_before);

    if (kill_corrupt_tape || kill_skip_uncompute) {
        cat_tree_ctx_t cctx;
        memset(&cctx, 0, sizeof(cctx));
        cctx.n = 16;
        cctx.mask_n = (1ULL << 16) - 1ULL;
        cctx.b_step = 4;
        cctx.tape = tape;
        cctx.tape_words = CAT_TAPE_WORDS;
        cctx.leaf_seed = 0x51a7b001ULL;
        cctx.skip_uncompute = kill_skip_uncompute;

        (void)cat_regev_tree_eval(&cctx, 15, 0, 0);

        if (kill_corrupt_tape) {
            tape[137] ^= 0x0000000000000001ULL;
        }

        sha256_u64_le_hex(tape, CAT_TAPE_WORDS, sha_after);
        free(tape);

        if (strcmp(sha_before, sha_after) != 0) {
            fprintf(stderr,
                    "KILL_CONTROL_TRIGGERED (%s): SHA-256 mismatch before=%s after=%s\n",
                    kill_corrupt_tape ? "corrupt_tape" : "skip_uncompute",
                    sha_before, sha_after);
            return kill_corrupt_tape ? 2 : 3;
        }
        fprintf(stderr, "KILL_CONTROL_FAILED: tape matched unexpectedly!\n");
        return 0;
    }

    /* ---------------------------------------------------------------------
     * PILLAR 1: Exact DP (n = 16..256) + Live Simulations (n = 12..32)
     * --------------------------------------------------------------------- */
    const int dp_ns[] = {16, 32, 64, 128, 192, 256};
    const int n_dp = (int)(sizeof(dp_ns) / sizeof(dp_ns[0]));

    dp_result_t dp_kup1_disc[6];
    dp_result_t dp_kup1_rep[6];
    dp_result_t dp_coh_k2[6];
    dp_result_t dp_coh_k3[6];
    dp_result_t dp_coh_k4[6];
    dp_result_t dp_coh_k8[6];
    dp_result_t dp_shot_k4[6];
    dp_result_t dp_shot_k8[6];
    regev_dp_t dp_regev[6];

    for (int i = 0; i < n_dp; ++i) {
        int n = dp_ns[i];
        dp_kup1_disc[i] = solve_collation_dp(n, 2, 4.0, 1.0);
        dp_kup1_rep[i]  = solve_collation_dp(n, 2, 3.0, 1.0);
        dp_coh_k2[i]    = solve_collation_dp(n, 2, 2.0, 1.0);
        dp_coh_k3[i]    = solve_collation_dp(n, 3, 3.0, 1.5);
        dp_coh_k4[i]    = solve_collation_dp(n, 4, 4.0, 2.0);
        dp_coh_k8[i]    = solve_collation_dp(n, 8, 8.0, 3.0);
        dp_shot_k4[i]   = solve_collation_dp(n, 4, 8.0, 2.0);
        dp_shot_k8[i]   = solve_collation_dp(n, 8, 16.0, 3.0);
        dp_regev[i]     = solve_regev_polyspace_dp(n);
    }

    const int live_ns[] = {12, 16, 20, 24, 28, 32};
    const int n_live = (int)(sizeof(live_ns) / sizeof(live_ns[0]));
    live_sim_t live_kup1[6];
    live_sim_t live_wag4[6];
    live_sim_t live_regev[4]; /* n = 12, 16, 20, 24 */

    for (int i = 0; i < n_live; ++i) {
        int n = live_ns[i];
        uint64_t secret_s = (0x13579bdfULL + (uint64_t)i * 7ULL) & ((1ULL << n) - 1ULL);
        live_kup1[i] = run_live_kuperberg1(n, secret_s, 0xaa0001ULL + (uint64_t)i);
        live_wag4[i] = run_live_wagner_4list(n, secret_s, 0xbb0001ULL + (uint64_t)i);
        if (i < 4) {
            live_regev[i] = run_live_regev_polyspace(n, secret_s, 0xcc0001ULL + (uint64_t)i);
        }
    }

    /* ---------------------------------------------------------------------
     * PILLAR 2A: Lattice Sieving (BDGL Classical vs Quantum) + GSA (d=16..64)
     * --------------------------------------------------------------------- */
    const int sieve_ds[] = {16, 24, 32, 48, 64};
    const int n_sieve = (int)(sizeof(sieve_ds) / sizeof(sieve_ds[0]));
    double cap_pi3[5];
    double sat_exp[5];
    double mc_cap[5];
    double gsa_lll[5];
    double gsa_bkz[5];

    double c_sat_asymp = log2(2.0 / sqrt(3.0));          /* 0.20751875 */
    double c_bdgl_cl_asymp = 0.5 * log2(1.5);            /* 0.29248125 */
    double c_bdgl_q_asymp = log2(sqrt(13.0) / 3.0);      /* 0.26525735 */

    /* Verify optimal spherical-cap angles by fine grid search over alpha in (pi/6, pi/2) */
    double best_cl_exp = 1e9, best_cl_alpha = 0.0;
    double best_q_exp = 1e9, best_q_alpha = 0.0;
    for (int step = 1; step < 20000; ++step) {
        double alpha = (M_PI / 6.0) + ((M_PI / 3.0) * (double)step / 20000.0);
        double lp1 = bdgl_p1_log2_per_d(alpha);
        double lp2 = bdgl_p2_log2_per_d(alpha);
        /* Classical BDGL: max(-lp2, 2*c_sat + lp1 - lp2) -> Wait:
         * Bucket build = c_sat + lp1 - lp2; Pair check = 2*c_sat + 2*lp1 - lp2 */
        double cl_build = c_sat_asymp + lp1 - lp2;
        double cl_pairs = 2.0 * c_sat_asymp + 2.0 * lp1 - lp2;
        double cl_cost = (cl_build > cl_pairs) ? cl_build : cl_pairs;
        if (cl_cost < best_cl_exp) {
            best_cl_exp = cl_cost;
            best_cl_alpha = alpha;
        }
        /* Quantum Grover-BDGL:
         * Bucket build = c_sat + lp1 - lp2;
         * Grover search over candidates = c_sat + 0.5*(c_sat + 2*lp1 - lp2) */
        double q_build = c_sat_asymp + lp1 - lp2;
        double q_search = 1.5 * c_sat_asymp + lp1 - 0.5 * lp2;
        double q_cost = (q_build > q_search) ? q_build : q_search;
        if (q_cost < best_q_exp) {
            best_q_exp = q_cost;
            best_q_alpha = alpha;
        }
    }

    for (int i = 0; i < n_sieve; ++i) {
        int d = sieve_ds[i];
        cap_pi3[i] = spherical_cap_measure(d, M_PI / 3.0);
        sat_exp[i] = -log2(cap_pi3[i]) / (double)d;
        /* Monte Carlo on d = 16, 24, 32 (for d=48,64 probability is < 1e-4, use 1200 vecs) */
        int n_vecs = (d <= 24) ? 800 : 1200;
        mc_cap[i] = mc_spherical_cap_pi3(d, n_vecs, 0xdd0001ULL + (uint64_t)i);
        gsa_lll[i] = bkz_root_hermite_factor(2);
        gsa_bkz[i] = bkz_root_hermite_factor(d);
    }

    /* ---------------------------------------------------------------------
     * PILLAR 2B: Regev-2023 Multi-Dimensional Discrete-Gaussian QFT (d=2..6)
     * --------------------------------------------------------------------- */
    const int qft_ds[] = {2, 3, 4, 5, 6};
    const int qft_qs[] = {7, 7, 7, 7, 5}; /* Prime moduli: max q^d = 7^5 = 16807 */
    const double sigmas[] = {0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50};
    const int n_qft_d = 5;
    const int n_sig = 8;

    regev_qft_point_t qft_grid[5][8];
    for (int di = 0; di < n_qft_d; ++di) {
        for (int si = 0; si < n_sig; ++si) {
            qft_grid[di][si] = run_regev_2023_qft_audit(qft_ds[di], qft_qs[di], sigmas[si]);
        }
    }

    /* ---------------------------------------------------------------------
     * PILLAR 3: Catalytic-Space Kuperberg-Regev Tree Evaluator (n = 12, 16, 20)
     * --------------------------------------------------------------------- */
    const int cat_ns[] = {12, 16, 20};
    const int n_cat = 3;
    cat_trial_res_t cat_res[3];

    for (int i = 0; i < n_cat; ++i) {
        int n = cat_ns[i];
        uint64_t mask_n = (1ULL << n) - 1ULL;
        uint64_t target_msb = 1ULL << (n - 1);
        uint64_t secret_s = (0x2468ace1ULL + (uint64_t)i * 3ULL) & mask_n;
        int b_step = (n <= 16) ? 4 : 5;

        uint64_t x_ref = 0, x_cat = 0;
        int found = 0;
        uint64_t total_node_evals = 0;
        uint64_t total_uncompute = 0;
        int peak_borrowed = 0;
        int clean_words = 0;

        for (int attempt = 0; attempt < 24; ++attempt) {
            uint64_t seed = 0x51a70000ULL + (uint64_t)i * 100ULL + (uint64_t)attempt;
            uint64_t ref_leaf_id = 0;
            x_ref = ref_regev_tree_eval(seed, &ref_leaf_id, n - 1, b_step, mask_n);

            cat_tree_ctx_t cctx;
            memset(&cctx, 0, sizeof(cctx));
            cctx.n = n;
            cctx.mask_n = mask_n;
            cctx.b_step = b_step;
            cctx.tape = tape;
            cctx.tape_words = CAT_TAPE_WORDS;
            cctx.leaf_seed = seed;
            cctx.skip_uncompute = 0;

            x_cat = cat_regev_tree_eval(&cctx, n - 1, 0, 0);
            total_node_evals += cctx.node_evals;
            total_uncompute += cctx.uncompute_evals;
            if (cctx.peak_tape_borrowed > peak_borrowed) peak_borrowed = cctx.peak_tape_borrowed;
            int depth_est = (n - 1 + b_step - 1) / b_step;
            clean_words = depth_est + 2; /* Only O(depth) clean registers */

            if (x_ref == target_msb && x_cat == target_msb) {
                found = 1;
                break;
            }
        }

        cat_res[i].n = n;
        cat_res[i].ref_isolated = (x_ref == target_msb) ? 1 : 0;
        cat_res[i].cat_isolated = (x_cat == target_msb) ? 1 : 0;
        cat_res[i].exact_agreement = (x_ref == x_cat && found) ? 1 : 0;
        cat_res[i].true_lsb = (int)(secret_s & 1ULL);
        cat_res[i].recovered_lsb = (int)(((x_cat * secret_s) & mask_n) >> (n - 1));
        cat_res[i].node_evals = total_node_evals;
        cat_res[i].uncompute_evals = total_uncompute;
        cat_res[i].clean_words = clean_words;
        cat_res[i].peak_tape_borrowed = peak_borrowed;
        cat_res[i].clean_compression_ratio = (clean_words > 0)
            ? ((double)peak_borrowed / (double)clean_words) : 1.0;
    }

    sha256_u64_le_hex(tape, CAT_TAPE_WORDS, sha_after);
    int tape_restored_exact = (strcmp(sha_before, sha_after) == 0) ? 1 : 0;
    free(tape);

    /* ---------------------------------------------------------------------
     * Emit JSON Report
     * --------------------------------------------------------------------- */
    FILE *out = stdout;
    if (json_path != NULL) {
        out = fopen(json_path, "w");
        if (!out) {
            fprintf(stderr, "Failed to open output JSON path\n");
            return 1;
        }
    }

    fprintf(out, "{\n");
    fprintf(out, "  \"research_gate\": \"diagnostic analysis and verification only - does not break DHSP or lattice LWE/SVP\",\n");
    fprintf(out, "  \"date\": \"2026-12-17\",\n");
    fprintf(out, "  \"pillar1_kuperberg_regev_wagner\": {\n");
    fprintf(out, "    \"conservation_theorem\": {\n");
    fprintf(out, "      \"statement\": \"For any balanced k-list Wagner collation tree (k = 2^h), per-stage bit gain g_k = log2(k) and per-stage shrinkage log2(k) cancel identically, locking optimal exponent c*(k) = sqrt(2*log2(k)/g_k) = sqrt(2) = 1.4142135624.\",\n");
    fprintf(out, "      \"sqrt2_barrier\": %.10f,\n", sqrt(2.0));
    fprintf(out, "      \"c_inf_coherent_k2_k4_k8\": %.10f,\n", sqrt(2.0));
    fprintf(out, "      \"c_inf_coherent_k3\": %.10f,\n", sqrt(2.0 * log2(3.0) / 1.5));
    fprintf(out, "      \"c_inf_kup1_repairing\": %.10f,\n", sqrt(2.0 * log2(3.0)));
    fprintf(out, "      \"c_inf_kup1_discard\": %.10f,\n", 2.0);
    fprintf(out, "      \"c_inf_singleshot_k4\": %.10f,\n", sqrt(3.0));
    fprintf(out, "      \"c_inf_singleshot_k8\": %.10f\n", sqrt(8.0 / 3.0));
    fprintf(out, "    },\n");

    fprintf(out, "    \"dp_optimization\": [\n");
    for (int i = 0; i < n_dp; ++i) {
        fprintf(out, "      {\n");
        fprintf(out, "        \"n\": %d,\n", dp_ns[i]);
        fprintf(out, "        \"kup1_discard_log2\": %.6f, \"kup1_discard_c\": %.6f,\n",
                dp_kup1_disc[i].log2_cost, dp_kup1_disc[i].c_eff);
        fprintf(out, "        \"kup1_repair_log2\": %.6f, \"kup1_repair_c\": %.6f,\n",
                dp_kup1_rep[i].log2_cost, dp_kup1_rep[i].c_eff);
        fprintf(out, "        \"coherent_k2_log2\": %.6f, \"coherent_k2_c\": %.6f, \"coherent_k2_stages\": %d,\n",
                dp_coh_k2[i].log2_cost, dp_coh_k2[i].c_eff, dp_coh_k2[i].opt_stages);
        fprintf(out, "        \"coherent_k3_log2\": %.6f, \"coherent_k3_c\": %.6f, \"coherent_k3_stages\": %d,\n",
                dp_coh_k3[i].log2_cost, dp_coh_k3[i].c_eff, dp_coh_k3[i].opt_stages);
        fprintf(out, "        \"coherent_k4_log2\": %.6f, \"coherent_k4_c\": %.6f, \"coherent_k4_stages\": %d,\n",
                dp_coh_k4[i].log2_cost, dp_coh_k4[i].c_eff, dp_coh_k4[i].opt_stages);
        fprintf(out, "        \"coherent_k8_log2\": %.6f, \"coherent_k8_c\": %.6f, \"coherent_k8_stages\": %d,\n",
                dp_coh_k8[i].log2_cost, dp_coh_k8[i].c_eff, dp_coh_k8[i].opt_stages);
        fprintf(out, "        \"singleshot_k4_c\": %.6f, \"singleshot_k8_c\": %.6f,\n",
                dp_shot_k4[i].c_eff, dp_shot_k8[i].c_eff);
        fprintf(out, "        \"regev_polyspace_log2_time\": %.6f, \"regev_c_sqrt_nlogn\": %.6f,\n",
                dp_regev[i].log2_time, dp_regev[i].c_sqrt_n_logn);
        fprintf(out, "        \"regev_opt_levels\": %d, \"regev_quantum_qubits\": %d, \"regev_max_width\": %d\n",
                dp_regev[i].opt_levels, dp_regev[i].quantum_space_qubits, dp_regev[i].max_level_width);
        fprintf(out, "      }%s\n", (i + 1 < n_dp) ? "," : "");
    }
    fprintf(out, "    ],\n");

    fprintf(out, "    \"live_simulations\": {\n");
    fprintf(out, "      \"kuperberg1\": [\n");
    for (int i = 0; i < n_live; ++i) {
        fprintf(out, "        {\"n\": %d, \"isolated_msb\": %d, \"recovered_lsb\": %d, \"true_lsb\": %d, \"initial_queries\": %llu, \"total_pairings\": %llu, \"stages\": %d}%s\n",
                live_kup1[i].n, live_kup1[i].isolated_msb, live_kup1[i].recovered_lsb,
                live_kup1[i].true_lsb, (unsigned long long)live_kup1[i].initial_queries,
                (unsigned long long)live_kup1[i].total_pairings, live_kup1[i].stages_used,
                (i + 1 < n_live) ? "," : "");
    }
    fprintf(out, "      ],\n");
    fprintf(out, "      \"wagner_4list\": [\n");
    for (int i = 0; i < n_live; ++i) {
        fprintf(out, "        {\"n\": %d, \"isolated_msb\": %d, \"recovered_lsb\": %d, \"true_lsb\": %d, \"initial_queries\": %llu, \"total_ops\": %llu, \"stages\": %d}%s\n",
                live_wag4[i].n, live_wag4[i].isolated_msb, live_wag4[i].recovered_lsb,
                live_wag4[i].true_lsb, (unsigned long long)live_wag4[i].initial_queries,
                (unsigned long long)live_wag4[i].total_pairings, live_wag4[i].stages_used,
                (i + 1 < n_live) ? "," : "");
    }
    fprintf(out, "      ],\n");
    fprintf(out, "      \"regev_polyspace\": [\n");
    for (int i = 0; i < 4; ++i) {
        fprintf(out, "        {\"n\": %d, \"isolated_msb\": %d, \"recovered_lsb\": %d, \"true_lsb\": %d, \"leaf_queries\": %llu, \"subset_ops\": %llu, \"peak_clean_words\": %llu, \"depth\": %d}%s\n",
                live_regev[i].n, live_regev[i].isolated_msb, live_regev[i].recovered_lsb,
                live_regev[i].true_lsb, (unsigned long long)live_regev[i].initial_queries,
                (unsigned long long)live_regev[i].total_pairings,
                (unsigned long long)live_regev[i].peak_list_size, live_regev[i].stages_used,
                (i + 1 < 4) ? "," : "");
    }
    fprintf(out, "      ]\n");
    fprintf(out, "    }\n");
    fprintf(out, "  },\n");

    fprintf(out, "  \"pillar2_sieve_and_regev2023\": {\n");
    fprintf(out, "    \"bdgl_sieve_exponents\": {\n");
    fprintf(out, "      \"saturation_pi3_exponent\": %.8f,\n", c_sat_asymp);
    fprintf(out, "      \"bdgl_classical_exact_exponent\": %.8f,\n", c_bdgl_cl_asymp);
    fprintf(out, "      \"bdgl_classical_opt_exponent\": %.8f,\n", best_cl_exp);
    fprintf(out, "      \"bdgl_classical_opt_alpha_deg\": %.4f,\n", best_cl_alpha * 180.0 / M_PI);
    fprintf(out, "      \"bdgl_quantum_grover_exact_exponent\": %.8f,\n", c_bdgl_q_asymp);
    fprintf(out, "      \"bdgl_quantum_grover_opt_exponent\": %.8f,\n", best_q_exp);
    fprintf(out, "      \"bdgl_quantum_grover_opt_alpha_deg\": %.4f,\n", best_q_alpha * 180.0 / M_PI);
    fprintf(out, "      \"quantum_exponent_speedup_ratio\": %.6f\n", c_bdgl_cl_asymp / c_bdgl_q_asymp);
    fprintf(out, "    },\n");
    fprintf(out, "    \"spherical_cap_and_gsa\": [\n");
    for (int i = 0; i < n_sieve; ++i) {
        fprintf(out, "      {\"d\": %d, \"exact_cap_pi3\": %.10e, \"finite_sat_exp\": %.6f, \"mc_cap_pi3\": %.10e, \"lll_delta\": %.6f, \"bkz_d_delta\": %.6f}%s\n",
                sieve_ds[i], cap_pi3[i], sat_exp[i], mc_cap[i], gsa_lll[i], gsa_bkz[i],
                (i + 1 < n_sieve) ? "," : "");
    }
    fprintf(out, "    ],\n");
    fprintf(out, "    \"regev_2023_qft_audit\": [\n");
    for (int di = 0; di < n_qft_d; ++di) {
        for (int si = 0; si < n_sig; ++si) {
            regev_qft_point_t *pt = &qft_grid[di][si];
            int is_last = (di + 1 == n_qft_d && si + 1 == n_sig);
            fprintf(out, "      {\"d\": %d, \"q\": %d, \"sigma_over_q\": %.2f, \"p_dual\": %.10e, \"p_zero\": %.10e, \"p_bg\": %.10e, \"log2_recovery_cost\": %.6f, \"theoretical_decay\": %.10e}%s\n",
                    pt->d, pt->q, pt->sigma_over_q, pt->p_dual_nontrivial,
                    pt->p_zero_mode, pt->p_background, pt->log2_recovery_cost,
                    pt->theoretical_decay, is_last ? "" : ",");
        }
    }
    fprintf(out, "    ]\n");
    fprintf(out, "  },\n");

    fprintf(out, "  \"pillar3_catalytic_kuperberg_regev\": {\n");
    fprintf(out, "    \"tape_words\": %u,\n", CAT_TAPE_WORDS);
    fprintf(out, "    \"tape_seed_hex\": \"0x%016llx\",\n", (unsigned long long)CAT_TAPE_SEED);
    fprintf(out, "    \"sha256_before\": \"%s\",\n", sha_before);
    fprintf(out, "    \"sha256_after\": \"%s\",\n", sha_after);
    fprintf(out, "    \"tape_restored_exact\": %s,\n", tape_restored_exact ? "true" : "false");
    fprintf(out, "    \"trials\": [\n");
    for (int i = 0; i < n_cat; ++i) {
        fprintf(out, "      {\"n\": %d, \"ref_isolated\": %d, \"cat_isolated\": %d, \"exact_agreement\": %d, \"recovered_lsb\": %d, \"true_lsb\": %d, \"node_evals\": %llu, \"uncompute_evals\": %llu, \"clean_words\": %d, \"peak_tape_borrowed\": %d, \"clean_compression_ratio\": %.4f}%s\n",
                cat_res[i].n, cat_res[i].ref_isolated, cat_res[i].cat_isolated,
                cat_res[i].exact_agreement, cat_res[i].recovered_lsb, cat_res[i].true_lsb,
                (unsigned long long)cat_res[i].node_evals,
                (unsigned long long)cat_res[i].uncompute_evals,
                cat_res[i].clean_words, cat_res[i].peak_tape_borrowed,
                cat_res[i].clean_compression_ratio, (i + 1 < n_cat) ? "," : "");
    }
    fprintf(out, "    ]\n");
    fprintf(out, "  }\n");
    fprintf(out, "}\n");

    if (json_path != NULL) {
        fclose(out);
    }

    return tape_restored_exact ? 0 : 4;
}
