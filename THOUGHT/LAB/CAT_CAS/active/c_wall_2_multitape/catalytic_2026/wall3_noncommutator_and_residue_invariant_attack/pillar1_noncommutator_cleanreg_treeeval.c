/*
 * pillar1_noncommutator_cleanreg_treeeval.c
 *
 * Mechanism 1: Non-Commutator Catalytic Multiplication via Width-O(log b)
 * Clean-Register & Reversible Branching-Program Compression.
 *
 * Evaluates a binary TreeEval instance of height h over GF(2^b) with
 * degree-d Frobenius-linearized bilinear node functions:
 *   f_v^(d)(L, R) = XOR_{m=0}^{d-1} c_{v,m} * L^(2^m) * R
 * using an alternating-polarity w-bit clean chunk register (2 recursive
 * child passes per chunk instead of 4-branching commutators) atop an
 * opaque 4096-byte SplitMix64 catalytic tape.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar1_noncommutator_cleanreg_treeeval.c -o p1 -lm
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* -------------------------------------------------------------------------
 * Minimal FIPS 180-4 SHA-256 (self-contained C99)
 * ------------------------------------------------------------------------- */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)data[i * 4] << 24) |
               ((uint32_t)data[i * 4 + 1] << 16) |
               ((uint32_t)data[i * 4 + 2] << 8) |
               ((uint32_t)data[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00;
    ctx->bitlen += (uint64_t)ctx->datalen * 8u;
    for (int j = 7; j >= 0; --j) {
        ctx->data[56 + (7 - j)] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xFFu);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; ++j) {
        hash[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xFFu);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xFFu);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8)  & 0xFFu);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xFFu);
    }
}

static void sha256_hex(const uint8_t *buf, size_t len, char out[65]) {
    Sha256Ctx ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, buf, len);
    sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out[i * 2]     = hex[(digest[i] >> 4) & 0xF];
        out[i * 2 + 1] = hex[digest[i] & 0xF];
    }
    out[64] = '\0';
}

/* -------------------------------------------------------------------------
 * SplitMix64 opaque tape generator
 * ------------------------------------------------------------------------- */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#define TAPE_BYTES 4096
#define TAPE_WORDS (TAPE_BYTES / 8)

static void init_opaque_tape(uint8_t tape[TAPE_BYTES], uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < TAPE_WORDS; ++i) {
        uint64_t v = splitmix64_next(&st);
        for (int k = 0; k < 8; ++k) {
            tape[i * 8 + k] = (uint8_t)((v >> (8 * k)) & 0xFFu);
        }
    }
}

static uint32_t tape_read_u32(const uint8_t tape[TAPE_BYTES], int slot, uint32_t mask) {
    int off = (slot * 4) % TAPE_BYTES;
    uint32_t v = ((uint32_t)tape[off]) |
                 ((uint32_t)tape[off + 1] << 8) |
                 ((uint32_t)tape[off + 2] << 16) |
                 ((uint32_t)tape[off + 3] << 24);
    return v & mask;
}

static void tape_xor_u32(uint8_t tape[TAPE_BYTES], int slot, uint32_t delta, uint32_t mask) {
    int off = (slot * 4) % TAPE_BYTES;
    uint32_t v = tape_read_u32(tape, slot, 0xFFFFFFFFu);
    v ^= (delta & mask);
    tape[off]     = (uint8_t)(v & 0xFFu);
    tape[off + 1] = (uint8_t)((v >> 8) & 0xFFu);
    tape[off + 2] = (uint8_t)((v >> 16) & 0xFFu);
    tape[off + 3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* -------------------------------------------------------------------------
 * GF(2^b) arithmetic for b in {8, 16, 24, 32}
 * ------------------------------------------------------------------------- */
static uint64_t gf_irred_poly(int b) {
    switch (b) {
        case 8:  return 0x11BULL;         /* x^8 + x^4 + x^3 + x + 1 */
        case 16: return 0x1002DULL;       /* x^16 + x^5 + x^3 + x^2 + 1 */
        case 24: return 0x100001BULL;     /* x^24 + x^4 + x^3 + x + 1 */
        case 32: return 0x1000000AFULL;   /* x^32 + x^7 + x^5 + x^3 + x^2 + x + 1 */
        default: return 0x11BULL;
    }
}

static uint32_t gf_mask(int b) {
    if (b >= 32) return 0xFFFFFFFFu;
    return (1u << b) - 1u;
}

static uint32_t gf_mul(uint32_t a, uint32_t b_val, int b, uint64_t poly) {
    uint64_t res = 0;
    uint64_t aa = a;
    uint64_t bb = b_val;
    uint64_t top = 1ULL << b;
    for (int i = 0; i < b; ++i) {
        if (bb & 1ULL) res ^= aa;
        bb >>= 1;
        aa <<= 1;
        if (aa & top) aa ^= poly;
    }
    return (uint32_t)(res & gf_mask(b));
}

static uint32_t gf_sq(uint32_t a, int b, uint64_t poly) {
    return gf_mul(a, a, b, poly);
}

/* -------------------------------------------------------------------------
 * TreeEval instance: complete binary tree of height h (nodes 1..(2^(h+1)-1))
 * Leaves are at depth h (indices 2^h .. 2^(h+1)-1).
 * Internal node v has degree-d Frobenius-linearized bilinear gate:
 *   f_v^(d)(L, R) = XOR_{m=0}^{d-1} c_{v,m} * L^(2^m) * R
 * ------------------------------------------------------------------------- */
typedef struct {
    int h;
    int b;
    int d;
    int w;
    uint32_t mask;
    uint64_t poly;
    uint32_t *leaf_val;   /* size 1 << (h+1) */
    uint32_t *coeff;      /* size (1 << h) * d */
    uint64_t call_count;
} TreeInstance;

static void init_tree_instance(TreeInstance *ti, int h, int b, int d, int w, uint64_t seed) {
    ti->h = h;
    ti->b = b;
    ti->d = d;
    ti->w = w;
    ti->mask = gf_mask(b);
    ti->poly = gf_irred_poly(b);
    ti->call_count = 0;
    int total_nodes = 1 << (h + 1);
    int internal_nodes = 1 << h;
    ti->leaf_val = (uint32_t *)calloc((size_t)total_nodes, sizeof(uint32_t));
    ti->coeff = (uint32_t *)calloc((size_t)(internal_nodes * d), sizeof(uint32_t));
    uint64_t st = seed;
    for (int v = (1 << h); v < total_nodes; ++v) {
        ti->leaf_val[v] = (uint32_t)(splitmix64_next(&st) & ti->mask);
    }
    for (int v = 1; v < internal_nodes; ++v) {
        for (int m = 0; m < d; ++m) {
            uint32_t c = (uint32_t)(splitmix64_next(&st) & ti->mask);
            if (c == 0) c = 1u;
            ti->coeff[v * d + m] = c;
        }
    }
}

static void free_tree_instance(TreeInstance *ti) {
    free(ti->leaf_val);
    free(ti->coeff);
}

/* Linear operator Phi_v(u) = XOR_{m=0}^{d-1} c_{v,m} * u^(2^m) in GF(2^b).
 * Because char(GF(2^b)) = 2, Phi_v(u1 ^ u2) = Phi_v(u1) ^ Phi_v(u2)! */
static uint32_t apply_phi(const TreeInstance *ti, int v, uint32_t u) {
    uint32_t acc = 0;
    uint32_t p = u;
    const uint32_t *cv = &ti->coeff[v * ti->d];
    for (int m = 0; m < ti->d; ++m) {
        acc ^= gf_mul(cv[m], p, ti->b, ti->poly);
        if (m + 1 < ti->d) {
            p = gf_sq(p, ti->b, ti->poly);
        }
    }
    return acc & ti->mask;
}

/* Clean reference evaluator (ground truth) */
static uint32_t ref_eval(const TreeInstance *ti, int v, int depth) {
    if (depth == ti->h) {
        return ti->leaf_val[v];
    }
    uint32_t L = ref_eval(ti, 2 * v, depth + 1);
    uint32_t R = ref_eval(ti, 2 * v + 1, depth + 1);
    return gf_mul(apply_phi(ti, v, L), R, ti->b, ti->poly);
}

/*
 * Mechanism 1: Alternating-Polarity w-Bit Clean-Chunk Catalytic Evaluator.
 * Adds val(v) into tape[target_slot] while restoring ALL other tape slots.
 *
 * Clean state at each recursion level:
 *   - C: w-bit clean chunk register
 *   - j: ceil(log2(k)) bits chunk index
 *   - parity: 1 bit (implicit in j & 1)
 * Uses 2 recursive child calls per chunk (1 Left toggle + 1 Right toggle).
 */
static void cat_eval_noncommutator(TreeInstance *ti, uint8_t tape[TAPE_BYTES],
                                   int v, int depth, int target_slot) {
    ti->call_count++;
    if (depth == ti->h) {
        tape_xor_u32(tape, target_slot, ti->leaf_val[v], ti->mask);
        return;
    }

    /* Two catalytic child slots at this level (disjoint from target_slot) */
    int slot_L = 3 * depth + 1;
    int slot_R = 3 * depth + 2;
    if (slot_L == target_slot) slot_L = 3 * depth + 3;
    if (slot_R == target_slot || slot_R == slot_L) slot_R = 3 * depth + 4;

    int w = ti->w;
    int b = ti->b;
    int k = (b + w - 1) / w;
    uint32_t cmask = (w >= 32) ? 0xFFFFFFFFu : ((1u << w) - 1u);

    if (k == 1) {
        /* Full clean register (w == b): 2 Left + 2 Right = 4 calls */
        uint32_t C = tape_read_u32(tape, slot_L, ti->mask);
        cat_eval_noncommutator(ti, tape, 2 * v, depth + 1, slot_L);
        C ^= tape_read_u32(tape, slot_L, ti->mask);
        cat_eval_noncommutator(ti, tape, 2 * v, depth + 1, slot_L);

        uint32_t phi_c = apply_phi(ti, v, C);
        uint32_t y0 = tape_read_u32(tape, slot_R, ti->mask);
        tape_xor_u32(tape, target_slot, gf_mul(phi_c, y0, b, ti->poly), ti->mask);
        cat_eval_noncommutator(ti, tape, 2 * v + 1, depth + 1, slot_R);
        uint32_t y1 = tape_read_u32(tape, slot_R, ti->mask);
        tape_xor_u32(tape, target_slot, gf_mul(phi_c, y1, b, ti->poly), ti->mask);
        cat_eval_noncommutator(ti, tape, 2 * v + 1, depth + 1, slot_R);
        return;
    }

    /* Alternating-polarity chunk passes: EXACTLY 2 child calls per chunk */
    for (int j = 0; j < k; ++j) {
        int shift = j * w;
        /* Extract clean w-bit chunk L_j using a single Left toggle */
        uint32_t C = (tape_read_u32(tape, slot_L, ti->mask) >> shift) & cmask;
        cat_eval_noncommutator(ti, tape, 2 * v, depth + 1, slot_L);
        C ^= (tape_read_u32(tape, slot_L, ti->mask) >> shift) & cmask;

        uint32_t lifted = (C << shift) & ti->mask;
        uint32_t phi_c = apply_phi(ti, v, lifted);

        /* Multiply by R using a single Right toggle */
        uint32_t y_before = tape_read_u32(tape, slot_R, ti->mask);
        tape_xor_u32(tape, target_slot, gf_mul(phi_c, y_before, b, ti->poly), ti->mask);
        cat_eval_noncommutator(ti, tape, 2 * v + 1, depth + 1, slot_R);
        uint32_t y_after = tape_read_u32(tape, slot_R, ti->mask);
        tape_xor_u32(tape, target_slot, gf_mul(phi_c, y_after, b, ti->poly), ti->mask);
    }

    /* If k is odd, one final toggle restores slot_L and slot_R */
    if (k & 1) {
        cat_eval_noncommutator(ti, tape, 2 * v, depth + 1, slot_L);
        cat_eval_noncommutator(ti, tape, 2 * v + 1, depth + 1, slot_R);
    }
}

static int ceil_log2_int(int n) {
    if (n <= 1) return 1;
    int r = 0;
    int v = n - 1;
    while (v > 0) { r++; v >>= 1; }
    return r;
}

static int next_prime_int(int n) {
    int cand = (n < 2) ? 2 : n;
    for (;;) {
        int ok = 1;
        for (int d = 2; d * d <= cand; ++d) {
            if (cand % d == 0) { ok = 0; break; }
        }
        if (ok) return cand;
        cand++;
    }
}

/* Analytical call count for a tree of height h with branching factor B per node */
static double tree_calls_analytic(int B, int h) {
    /* N(0) = 1, N(h) = 1 + B * N(h-1) = (B^(h+1) - 1) / (B - 1) */
    if (B <= 1) return (double)(h + 1);
    return (pow((double)B, (double)(h + 1)) - 1.0) / (double)(B - 1);
}

int main(void) {
    uint8_t tape[TAPE_BYTES];
    const uint64_t TAPE_SEED = 0x57414C4C335031ULL;
    init_opaque_tape(tape, TAPE_SEED);
    char sha_init[65];
    sha256_hex(tape, TAPE_BYTES, sha_init);

    const int hs[] = {2, 3, 4, 5, 6};
    const int bs[] = {8, 16, 24, 32};
    const int ds[] = {1, 2, 3, 4, 5};
    const int ws[] = {1, 2, 4, 8};

    const uint64_t LIVE_CALL_BUDGET = 12000000ULL;

    int total_configs = 0;
    int live_executed = 0;
    int live_exact_root = 0;
    int live_exact_sha = 0;

    printf("{\n");
    printf("  \"pillar\": \"pillar1_noncommutator_cleanreg_treeeval\",\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"tape_seed\": \"0x%016llx\",\n", (unsigned long long)TAPE_SEED);
    printf("  \"initial_tape_sha256\": \"%s\",\n", sha_init);
    printf("  \"records\": [\n");

    int first = 1;
    for (int bi = 0; bi < 4; ++bi) {
        int b = bs[bi];
        int p = next_prime_int(b);
        int log_p = ceil_log2_int(p);
        for (int wi = 0; wi < 4; ++wi) {
            int w = ws[wi];
            int k = (b + w - 1) / w;
            int node_branch = (k == 1) ? 4 : ((k & 1) ? (2 * k + 2) : (2 * k));
            int d_star = 1 + ceil_log2_int(node_branch / 2);
            /* Exact d* where beta_eff = node_branch^(1/d) <= 2.0:
             * 2^d >= node_branch <=> d >= ceil(log2(node_branch)) */
            d_star = ceil_log2_int(node_branch);

            for (int hi = 0; hi < 5; ++hi) {
                int h = hs[hi];
                double pred_calls = tree_calls_analytic(node_branch, h);
                int s_clean = h * (w + ceil_log2_int(k) + 1);
                int s_cm_strict = b + h * log_p;
                int s_cm_full = 2 * b + h * (log_p + 2);

                for (int di = 0; di < 5; ++di) {
                    int d = ds[di];
                    total_configs++;

                    double comm_calls = tree_calls_analytic(1 << (2 * d), h);
                    double beta_eff = pow((double)node_branch, 1.0 / (double)d);
                    double call_reduction = comm_calls / pred_calls;

                    int do_live = (pred_calls <= (double)LIVE_CALL_BUDGET) ? 1 : 0;
                    int root_ok = 0;
                    int sha_ok = 0;
                    uint64_t meas_calls = 0;

                    if (do_live) {
                        live_executed++;
                        TreeInstance ti;
                        uint64_t inst_seed = 0x100000ULL + (uint64_t)b * 1000ULL +
                                             (uint64_t)h * 100ULL + (uint64_t)d * 10ULL + (uint64_t)w;
                        init_tree_instance(&ti, h, b, d, w, inst_seed);

                        uint32_t expected = ref_eval(&ti, 1, 0);
                        uint32_t t0 = tape_read_u32(tape, 0, ti.mask);
                        cat_eval_noncommutator(&ti, tape, 1, 0, 0);
                        uint32_t t1 = tape_read_u32(tape, 0, ti.mask);
                        uint32_t got = (t1 ^ t0) & ti.mask;
                        /* Restore root target slot to verify 100% full-tape SHA-256 */
                        tape_xor_u32(tape, 0, got, ti.mask);

                        char sha_after[65];
                        sha256_hex(tape, TAPE_BYTES, sha_after);

                        root_ok = (got == expected) ? 1 : 0;
                        sha_ok = (strcmp(sha_init, sha_after) == 0) ? 1 : 0;
                        meas_calls = ti.call_count;

                        if (root_ok) live_exact_root++;
                        if (sha_ok) live_exact_sha++;
                        free_tree_instance(&ti);
                    }

                    /* Emit compact Pareto records for d in {1, 3, 5} or all d for h=4 */
                    if (d == 1 || d == 3 || d == 5 || h == 4) {
                        if (!first) printf(",\n");
                        first = 0;
                        printf("    {\"h\": %d, \"b\": %d, \"d\": %d, \"w\": %d, "
                               "\"chunks\": %d, \"node_branch\": %d, "
                               "\"beta_eff\": %.4f, \"d_star_beta_le_2\": %d, "
                               "\"s_clean_bits\": %d, \"s_cm_strict_bits\": %d, \"s_cm_full_bits\": %d, "
                               "\"clean_ratio_vs_cm_strict\": %.4f, "
                               "\"pred_calls\": %.0f, \"commutator_4dh_calls\": %.3e, "
                               "\"call_reduction_vs_4dh\": %.3e, "
                               "\"executed_live\": %s, \"meas_calls\": %llu, "
                               "\"root_exact\": %s, \"sha256_restored\": %s}",
                               h, b, d, w, k, node_branch,
                               beta_eff, d_star,
                               s_clean, s_cm_strict, s_cm_full,
                               (double)s_cm_strict / (double)s_clean,
                               pred_calls, comm_calls, call_reduction,
                               do_live ? "true" : "false",
                               (unsigned long long)meas_calls,
                               root_ok ? "true" : "false",
                               sha_ok ? "true" : "false");
                    }
                }
            }
        }
    }

    printf("\n  ],\n");
    printf("  \"summary\": {\n");
    printf("    \"total_grid_configs\": %d,\n", total_configs);
    printf("    \"live_executed_configs\": %d,\n", live_executed);
    printf("    \"live_root_exact_count\": %d,\n", live_exact_root);
    printf("    \"live_sha256_restored_count\": %d,\n", live_exact_sha);
    printf("    \"all_live_passed\": %s\n",
           (live_executed > 0 && live_exact_root == live_executed && live_exact_sha == live_executed)
               ? "true" : "false");
    printf("  }\n");
    printf("}\n");

    return (live_exact_root == live_executed && live_exact_sha == live_executed) ? 0 : 1;
}
