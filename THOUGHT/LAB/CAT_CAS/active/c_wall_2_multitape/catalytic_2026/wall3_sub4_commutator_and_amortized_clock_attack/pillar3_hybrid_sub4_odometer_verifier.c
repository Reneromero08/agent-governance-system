/*
 * pillar3_hybrid_sub4_odometer_verifier.c
 *
 * Mechanism 3:
 *   Hybrid Sub-4 Shared-Operand UT_3(GF(2^8)) Commutator (top h_1 levels)
 *   + Amortized GF(4) Fermat Block-Odometer (bottom h_2 levels)
 *   atop an opaque 4,096-byte SplitMix64 tape.
 *
 *   - Verifies 100% bit-exact root vs naive TreeEval across h = 4..8,
 *     b = 8, 16, 32, 64.
 *   - Verifies 100% bit-exact FIPS 180-4 SHA-256 tape restoration.
 *   - Measures exact clean-space reduction vs Cook-Mertz and exact call
 *     reduction vs pure unshared 4^(d*h).
 *   - Supports mandatory kill controls:
 *       --kill-corrupt-tape    (exits rc=2 on detected SHA-256 mismatch)
 *       --kill-skip-uncompute  (exits rc=3 on detected uncompute failure)
 *
 * Build: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar3_hybrid_sub4_odometer_verifier.c -o pillar3 -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. SplitMix64 PRNG and FIPS 180-4 SHA-256 (Bit-Exact)
 * ========================================================================= */

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static void fill_opaque_tape(uint8_t *tape, size_t len, uint64_t seed) {
    uint64_t st = seed;
    size_t i = 0;
    while (i < len) {
        uint64_t v = splitmix64_next(&st);
        for (int k = 0; k < 8 && i < len; ++k, ++i) {
            tape[i] = (uint8_t)((v >> (8 * k)) & 0xFFu);
        }
    }
}

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} sha256_ctx;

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

static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(sha256_ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[4 * i] << 24) |
               ((uint32_t)block[4 * i + 1] << 16) |
               ((uint32_t)block[4 * i + 2] << 8) |
               ((uint32_t)block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(sha256_ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(sha256_ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(sha256_ctx *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->bitlen += (uint64_t)ctx->datalen * 8u;
    ctx->data[i++] = 0x80u;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00u;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00u;
    for (int k = 7; k >= 0; --k) {
        ctx->data[56 + (7 - k)] = (uint8_t)((ctx->bitlen >> (8 * k)) & 0xFFu);
    }
    sha256_transform(ctx, ctx->data);
    for (int k = 0; k < 8; ++k) {
        hash[4 * k + 0] = (uint8_t)((ctx->state[k] >> 24) & 0xFFu);
        hash[4 * k + 1] = (uint8_t)((ctx->state[k] >> 16) & 0xFFu);
        hash[4 * k + 2] = (uint8_t)((ctx->state[k] >> 8) & 0xFFu);
        hash[4 * k + 3] = (uint8_t)(ctx->state[k] & 0xFFu);
    }
}

static void sha256_hex(const uint8_t *buf, size_t len, char out[65]) {
    static const char HEX[] = "0123456789abcdef";
    sha256_ctx ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, buf, len);
    sha256_final(&ctx, digest);
    for (int i = 0; i < 32; ++i) {
        out[2 * i] = HEX[(digest[i] >> 4) & 0xFu];
        out[2 * i + 1] = HEX[digest[i] & 0xFu];
    }
    out[64] = '\0';
}

/* =========================================================================
 * 2. GF(2^8) and GF(4) Tables
 * ========================================================================= */

static uint8_t GF256_MUL[256][256];
static const uint8_t GF4_MUL[4][4] = {
    {0, 0, 0, 0},
    {0, 1, 2, 3},
    {0, 2, 3, 1},
    {0, 3, 1, 2}
};
static const uint8_t GRAY4_VAL[4] = {0, 1, 3, 2};
static const uint8_t GRAY4_DELTA[4] = {1, 2, 1, 2};
static uint8_t GF4_BYTE_SCALE[4][256];
static uint8_t GF4_BYTE_MUL[256][256];

static void init_tables(void) {
    for (int a = 0; a < 256; ++a) {
        for (int b = 0; b < 256; ++b) {
            uint8_t x = (uint8_t)a, y = (uint8_t)b, p = 0;
            for (int bit = 0; bit < 8; ++bit) {
                if (y & 1u) p ^= x;
                uint8_t hi = (uint8_t)(x & 0x80u);
                x <<= 1;
                if (hi) x ^= 0x1bu;
                y >>= 1;
            }
            GF256_MUL[a][b] = p;
        }
    }
    for (int s = 0; s < 4; ++s) {
        for (int x = 0; x < 256; ++x) {
            uint8_t out = 0;
            for (int c = 0; c < 4; ++c) {
                uint8_t cr = (uint8_t)((x >> (2 * c)) & 3u);
                out |= (uint8_t)(GF4_MUL[s][cr] << (2 * c));
            }
            GF4_BYTE_SCALE[s][x] = out;
        }
    }
    for (int x = 0; x < 256; ++x) {
        for (int y = 0; y < 256; ++y) {
            uint8_t out = 0;
            for (int c = 0; c < 4; ++c) {
                uint8_t cx = (uint8_t)((x >> (2 * c)) & 3u);
                uint8_t cy = (uint8_t)((y >> (2 * c)) & 3u);
                out |= (uint8_t)(GF4_MUL[cx][cy] << (2 * c));
            }
            GF4_BYTE_MUL[x][y] = out;
        }
    }
}

/* =========================================================================
 * 3. Hybrid Tree Instance & Block-Odometer
 * ========================================================================= */

#define TAPE_BYTES 4096
#define MAX_WORD_BYTES 8

typedef struct {
    int h;
    int h1; /* top levels: Shared-Operand UT_3(GF(2^8)) */
    int h2; /* bottom levels: Amortized GF(4) Block-Odometer */
    int b;
    int W;  /* word_bytes = b / 8 */
    uint8_t *leaf_vals;
    uint8_t *node_c;
    uint8_t *node_a;
    uint8_t *node_d;
} HybridTree;

typedef struct {
    int h2;
    int b;
    int k_per_frame;
    int num_frames;
    uint64_t frames[4];
    uint64_t branch_bits;
} BlockOdometer;

static uint8_t top_coeff(int node, int lane) {
    uint64_t z = (uint64_t)(node + 3) * UINT64_C(0x9e3779b97f4a7c15) ^
                 (uint64_t)(lane + 17) * UINT64_C(0xbf58476d1ce4e5b9);
    z ^= (z >> 30);
    uint8_t c = (uint8_t)(z & 0xFFu);
    return (c == 0) ? 1u : c;
}

static void hybrid_tree_init(HybridTree *T, int h, int h1, int b, uint64_t seed) {
    T->h = h;
    T->h1 = h1;
    T->h2 = h - h1;
    T->b = b;
    T->W = b / 8;
    int n_leaves = 1 << h;
    int n_nodes = (1 << (h + 1)) - 1;
    T->leaf_vals = (uint8_t *)malloc((size_t)n_leaves * (size_t)T->W);
    T->node_c = (uint8_t *)malloc((size_t)n_nodes * (size_t)T->W);
    T->node_a = (uint8_t *)malloc((size_t)n_nodes * (size_t)T->W);
    T->node_d = (uint8_t *)malloc((size_t)n_nodes * (size_t)T->W);
    uint64_t st = seed;
    for (int i = 0; i < n_leaves * T->W; ++i)
        T->leaf_vals[i] = (uint8_t)(splitmix64_next(&st) & 0xFFu);
    for (int i = 0; i < n_nodes * T->W; ++i) {
        T->node_c[i] = (uint8_t)(splitmix64_next(&st) & 0xFFu);
        T->node_a[i] = (uint8_t)(splitmix64_next(&st) & 0xFFu);
        T->node_d[i] = (uint8_t)(splitmix64_next(&st) & 0xFFu);
    }
}

static void hybrid_tree_free(HybridTree *T) {
    free(T->leaf_vals);
    free(T->node_c);
    free(T->node_a);
    free(T->node_d);
}

static void odom_init(BlockOdometer *O, int h2, int b) {
    memset(O, 0, sizeof(*O));
    O->h2 = h2;
    O->b = b;
    O->k_per_frame = b / 2; /* 2 bits per GF(4) level */
    if (O->k_per_frame < 1) O->k_per_frame = 1;
    O->num_frames = (h2 + O->k_per_frame - 1) / O->k_per_frame;
}

static inline uint8_t odom_get(const BlockOdometer *O, int bot_lvl) {
    int f = bot_lvl / O->k_per_frame;
    int shift = (bot_lvl % O->k_per_frame) * 2;
    return (uint8_t)((O->frames[f] >> shift) & 3u);
}

static inline int odom_step(BlockOdometer *O, int bot_lvl) {
    int f = bot_lvl / O->k_per_frame;
    int shift = (bot_lvl % O->k_per_frame) * 2;
    uint64_t cur = (O->frames[f] >> shift) & 3u;
    uint64_t nxt = (cur + 1u) & 3u;
    O->frames[f] = (O->frames[f] & ~(UINT64_C(3) << shift)) | (nxt << shift);
    return (nxt == 0);
}

/* =========================================================================
 * 4. Naive Reference Evaluator (Top: UT_3 bilinear, Bottom: GF(4) deg-2)
 * ========================================================================= */

static inline uint8_t eval_homog_gf4_byte(
    const HybridTree *T, int node, const uint8_t *X, const uint8_t *Y, uint8_t t, int i
) {
    int W = T->W;
    int off = node * W;
    uint8_t t2 = GF4_MUL[t][t];
    uint8_t y_next = Y[(i + 1 < W) ? (i + 1) : 0];
    uint8_t y_rot = (uint8_t)((y_next >> 2) | (y_next << 6));
    uint8_t quad = (uint8_t)(GF4_BYTE_MUL[X[i]][Y[i]] ^ GF4_BYTE_MUL[X[i]][y_rot]);
    uint8_t lin = (uint8_t)(GF4_BYTE_MUL[T->node_a[off + i]][X[i]] ^
                            GF4_BYTE_MUL[T->node_d[off + i]][Y[i]]);
    return (uint8_t)(GF4_BYTE_SCALE[t2][T->node_c[off + i]] ^ GF4_BYTE_SCALE[t][lin] ^ quad);
}

static void naive_eval(const HybridTree *T, int node, int lvl, uint8_t *out) {
    int W = T->W;
    if (lvl == T->h) {
        int leaf_idx = node - ((1 << T->h) - 1);
        memcpy(out, T->leaf_vals + leaf_idx * W, (size_t)W);
        return;
    }
    uint8_t vL[MAX_WORD_BYTES], vR[MAX_WORD_BYTES];
    naive_eval(T, (node << 1) + 1, lvl + 1, vL);
    naive_eval(T, (node << 1) + 2, lvl + 1, vR);
    if (lvl < T->h1) {
        /* Top h_1 levels: shared-operand bilinear GF(2^8) product */
        uint8_t a = vL[0];
        for (int j = 0; j < W; ++j) {
            out[j] = GF256_MUL[top_coeff(node, j)][GF256_MUL[a][vR[j]]];
        }
    } else {
        /* Bottom h_2 levels: degree-2 GF(4) node function */
        for (int i = 0; i < W; ++i) {
            out[i] = eval_homog_gf4_byte(T, node, vL, vR, 1u, i);
        }
    }
}

/* =========================================================================
 * 5. Hybrid Catalytic Engine (Mechanism 1 Top + Mechanism 2 Bottom)
 * ========================================================================= */

/* Pure GF(4) bottom-subtree catalytic evaluator for bot_lvl >= 1 */
static void bot_gf4_inner(
    const HybridTree *T,
    BlockOdometer *O,
    uint8_t *tape,
    int bot_scratch_base,
    int node,
    int lvl,
    uint8_t gf4_scale,
    int target_off,
    uint64_t *leaf_calls
) {
    int W = T->W;
    if (lvl == T->h) {
        (*leaf_calls)++;
        int leaf_idx = node - ((1 << T->h) - 1);
        const uint8_t *lv = T->leaf_vals + leaf_idx * W;
        uint8_t *dst = tape + target_off;
        for (int i = 0; i < W; ++i) {
            dst[i] ^= GF4_BYTE_SCALE[gf4_scale][lv[i]];
        }
        return;
    }
    int bot_lvl = lvl - T->h1;
    int left_node = (node << 1) + 1;
    int right_node = (node << 1) + 2;
    int rL_off = bot_scratch_base + (2 * bot_lvl) * W;
    int rR_off = bot_scratch_base + (2 * bot_lvl + 1) * W;

    for (;;) {
        uint8_t idx = odom_get(O, bot_lvl);
        uint8_t t = GRAY4_VAL[idx];
        uint8_t delta = GRAY4_DELTA[idx];
        uint8_t wt = GF4_MUL[gf4_scale][t];

        if (wt != 0) {
            uint8_t *dst = tape + target_off;
            for (int i = 0; i < W; ++i) {
                uint8_t hv = eval_homog_gf4_byte(T, node, tape + rL_off, tape + rR_off, t, i);
                dst[i] ^= GF4_BYTE_SCALE[wt][hv];
            }
        }
        O->branch_bits &= ~(UINT64_C(1) << bot_lvl);
        bot_gf4_inner(T, O, tape, bot_scratch_base, left_node, lvl + 1, delta, rL_off, leaf_calls);
        O->branch_bits |= (UINT64_C(1) << bot_lvl);
        bot_gf4_inner(T, O, tape, bot_scratch_base, right_node, lvl + 1, delta, rR_off, leaf_calls);
        O->branch_bits &= ~(UINT64_C(1) << bot_lvl);

        if (odom_step(O, bot_lvl)) break;
    }
}

/*
 * Interface at lvl == h1:
 * Evaluates bottom GF(4) subtree via Block-Odometer and XORs
 * GF256_MUL[gf256_scales[j]][v[j]] into tape[targets[j]] for j = 0..m-1.
 * Linearity of GF256_MUL over XOR makes this 100% bit-exact with zero clean scratch!
 */
static void bot_gf4_interface(
    const HybridTree *T,
    BlockOdometer *O,
    uint8_t *tape,
    int bot_scratch_base,
    int node,
    int m,
    const uint8_t *gf256_scales,
    const int *targets,
    uint64_t *leaf_calls
) {
    int W = T->W;
    if (T->h2 == 0) {
        (*leaf_calls)++;
        int leaf_idx = node - ((1 << T->h) - 1);
        const uint8_t *lv = T->leaf_vals + leaf_idx * W;
        for (int j = 0; j < m; ++j) {
            tape[targets[j]] ^= GF256_MUL[gf256_scales[j]][lv[j]];
        }
        return;
    }
    int left_node = (node << 1) + 1;
    int right_node = (node << 1) + 2;
    int rL_off = bot_scratch_base;
    int rR_off = bot_scratch_base + W;

    for (;;) {
        uint8_t idx = odom_get(O, 0);
        uint8_t t = GRAY4_VAL[idx];
        uint8_t delta = GRAY4_DELTA[idx];

        if (t != 0) {
            for (int j = 0; j < m; ++j) {
                uint8_t hv = eval_homog_gf4_byte(T, node, tape + rL_off, tape + rR_off, t, j);
                uint8_t contrib = GF4_BYTE_SCALE[t][hv];
                tape[targets[j]] ^= GF256_MUL[gf256_scales[j]][contrib];
            }
        }
        O->branch_bits &= ~UINT64_C(1);
        bot_gf4_inner(T, O, tape, bot_scratch_base, left_node, T->h1 + 1, delta, rL_off, leaf_calls);
        O->branch_bits |= UINT64_C(1);
        bot_gf4_inner(T, O, tape, bot_scratch_base, right_node, T->h1 + 1, delta, rR_off, leaf_calls);
        O->branch_bits &= ~UINT64_C(1);

        if (odom_step(O, 0)) break;
    }
}

/*
 * Top h_1 levels: Shared-Operand Sub-4 UT_3(GF(2^8)) Batch Evaluator
 */
static void top_ut3_eval(
    const HybridTree *T,
    BlockOdometer *O,
    uint8_t *tape,
    int top_scratch_base,
    int bot_scratch_base,
    int node,
    int lvl,
    int m,
    const uint8_t *scales,
    const int *targets,
    uint64_t *leaf_calls,
    int skip_uncompute
) {
    if (lvl == T->h1) {
        bot_gf4_interface(T, O, tape, bot_scratch_base, node, m, scales, targets, leaf_calls);
        return;
    }
    int left_node = (node << 1) + 1;
    int right_node = (node << 1) + 2;
    int s_idx = top_scratch_base + lvl;
    uint8_t s_one = 1u;

    /* 1) Evaluate shared operand A = vL[0] ONCE into catalytic scratch S */
    top_ut3_eval(T, O, tape, top_scratch_base, bot_scratch_base,
                 left_node, lvl + 1, 1, &s_one, &s_idx, leaf_calls, 0);

    /* 2) Reuse S across all m output lanes B_0..B_{m-1} */
    uint8_t next_scales[MAX_WORD_BYTES] = {0};
    for (int j = 0; j < m; ++j) {
        uint8_t c = top_coeff(node, j);
        next_scales[j] = GF256_MUL[GF256_MUL[scales[j]][c]][tape[s_idx]];
    }
    top_ut3_eval(T, O, tape, top_scratch_base, bot_scratch_base,
                 right_node, lvl + 1, m, next_scales, targets, leaf_calls, 0);

    if (skip_uncompute && lvl == 0) {
        /* Kill control: intentionally omit uncompute steps 3 & 4 */
        return;
    }

    /* 3) Uncompute shared operand A ONCE from S */
    top_ut3_eval(T, O, tape, top_scratch_base, bot_scratch_base,
                 left_node, lvl + 1, 1, &s_one, &s_idx, leaf_calls, 0);

    /* 4) Cancel tau_S * B_j across all m output lanes */
    for (int j = 0; j < m; ++j) {
        uint8_t c = top_coeff(node, j);
        next_scales[j] = GF256_MUL[GF256_MUL[scales[j]][c]][tape[s_idx]];
    }
    top_ut3_eval(T, O, tape, top_scratch_base, bot_scratch_base,
                 right_node, lvl + 1, m, next_scales, targets, leaf_calls, 0);
}

/* =========================================================================
 * 6. Helpers for Cook-Mertz Clean-Space Comparison
 * ========================================================================= */

static int is_prime(int n) {
    if (n < 2) return 0;
    for (int d = 2; d * d <= n; ++d) {
        if (n % d == 0) return 0;
    }
    return 1;
}

static int next_prime(int n) {
    int p = (n < 5) ? 5 : n;
    while (!is_prime(p)) p++;
    return p;
}

static int ceil_log2_int(int n) {
    int bits = 0, v = 1;
    while (v < n) { v <<= 1; bits++; }
    return bits;
}

/* =========================================================================
 * 7. Main Driver with Kill Controls
 * ========================================================================= */

int main(int argc, char **argv) {
    int kill_corrupt_tape = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) {
            kill_corrupt_tape = 1;
        } else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) {
            kill_skip_uncompute = 1;
        }
    }

    init_tables();

    uint8_t tape_orig[TAPE_BYTES];
    uint8_t tape_work[TAPE_BYTES];
    fill_opaque_tape(tape_orig, TAPE_BYTES, UINT64_C(0x20261218CAFEBABE));

    char sha_orig[65];
    sha256_hex(tape_orig, TAPE_BYTES, sha_orig);

    /* Kill control execution path (single representative config h=4, b=32) */
    if (kill_corrupt_tape || kill_skip_uncompute) {
        HybridTree T;
        hybrid_tree_init(&T, 4, 2, 32, UINT64_C(0x123456789ABCDEF0));
        uint8_t expected[MAX_WORD_BYTES];
        naive_eval(&T, 0, 0, expected);

        memcpy(tape_work, tape_orig, TAPE_BYTES);
        int targets[MAX_WORD_BYTES];
        uint8_t pre_target[MAX_WORD_BYTES], scales[MAX_WORD_BYTES];
        for (int j = 0; j < T.W; ++j) {
            targets[j] = 16 + j;
            pre_target[j] = tape_work[targets[j]];
            scales[j] = 1u;
        }
        BlockOdometer O;
        odom_init(&O, T.h2, T.b);
        uint64_t leaf_calls = 0;
        top_ut3_eval(&T, &O, tape_work, 64, 128, 0, 0, T.W, scales, targets, &leaf_calls, kill_skip_uncompute);

        uint8_t got[MAX_WORD_BYTES];
        for (int j = 0; j < T.W; ++j) {
            got[j] = (uint8_t)(tape_work[targets[j]] ^ pre_target[j]);
            tape_work[targets[j]] ^= got[j];
        }
        if (kill_corrupt_tape) {
            /* Flip 1 bit in opaque tape to verify SHA-256 tamper detection */
            tape_work[2048] ^= 0x01u;
        }
        int exact_ok = 1; for (int j = 0; j < T.W; ++j) { if (got[j] != expected[j]) exact_ok = 0; }
        char sha_after[65];
        sha256_hex(tape_work, TAPE_BYTES, sha_after);
        int sha_ok = (strcmp(sha_after, sha_orig) == 0);

        printf("{\n");
        printf("  \"pillar\": \"pillar3_hybrid_sub4_odometer_verifier\",\n");
        printf("  \"kill_control\": \"%s\",\n", kill_corrupt_tape ? "corrupt_tape" : "skip_uncompute");
        printf("  \"tape_sha256_init\": \"%s\",\n", sha_orig);
        printf("  \"tape_sha256_after\": \"%s\",\n", sha_after);
        printf("  \"exact_root_match\": %s,\n", exact_ok ? "true" : "false");
        printf("  \"sha256_restored\": %s,\n", sha_ok ? "true" : "false");
        printf("  \"detected\": %s\n", (!sha_ok) ? "true" : "false");
        printf("}\n");

        hybrid_tree_free(&T);
        if (kill_corrupt_tape) return (!sha_ok) ? 2 : 1;
        return (!sha_ok) ? 3 : 1;
    }

    /* Normal full sweep: h = 4..8, b = 8, 16, 32, 64 */
    const int bs[4] = {8, 16, 32, 64};
    int all_exact = 1;
    int all_sha_ok = 1;

    printf("{\n");
    printf("  \"pillar\": \"pillar3_hybrid_sub4_odometer_verifier\",\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"tape_sha256_init\": \"%s\",\n", sha_orig);
    printf("  \"hybrid_runs\": [\n");

    int total_runs = 5 * 4;
    int run_idx = 0;
    for (int h = 4; h <= 8; ++h) {
        int h1 = 2; /* top 2 levels: Shared-Operand UT_3(GF(2^8)) */
        for (int bi = 0; bi < 4; ++bi) {
            int b = bs[bi];
            HybridTree T;
            hybrid_tree_init(&T, h, h1, b, UINT64_C(0x9999888877776666) + (uint64_t)(h * 41 + b));

            uint8_t expected[MAX_WORD_BYTES];
            naive_eval(&T, 0, 0, expected);

            memcpy(tape_work, tape_orig, TAPE_BYTES);
            int targets[MAX_WORD_BYTES];
            uint8_t pre_target[MAX_WORD_BYTES], scales[MAX_WORD_BYTES];
            for (int j = 0; j < T.W; ++j) {
                targets[j] = 16 + j;
                pre_target[j] = tape_work[targets[j]];
                scales[j] = 1u;
            }

            BlockOdometer O;
            odom_init(&O, T.h2, T.b);
            uint64_t leaf_calls = 0;
            top_ut3_eval(&T, &O, tape_work, 64, 128, 0, 0, T.W, scales, targets, &leaf_calls, 0);

            uint8_t got[MAX_WORD_BYTES];
            for (int j = 0; j < T.W; ++j) {
                got[j] = (uint8_t)(tape_work[targets[j]] ^ pre_target[j]);
                tape_work[targets[j]] ^= got[j];
            }
            int exact_ok = 1; for (int j = 0; j < T.W; ++j) { if (got[j] != expected[j]) exact_ok = 0; }
            char sha_after[65];
            sha256_hex(tape_work, TAPE_BYTES, sha_after);
            int sha_ok = (strcmp(sha_after, sha_orig) == 0);
            int odom_zero = (O.branch_bits == 0);
            for (int f = 0; f < O.num_frames; ++f) {
                if (O.frames[f] != 0) odom_zero = 0;
            }

            if (!exact_ok) all_exact = 0;
            if (!sha_ok || !odom_zero) all_sha_ok = 0;

            /* Clean-space comparison against Cook-Mertz p = next_prime(b) */
            int p_cm = next_prime(b);
            int ceil_log2_p = ceil_log2_int(p_cm);
            int s_cm_prime = b + h * (1 + ceil_log2_p);
            int s_hybrid_gf4 = b + 2 * h1 + T.h2 * (1 + 2);
            int s_hybrid_prime_bot = b + 2 * h1 + T.h2 + (int)ceil((double)T.h2 * log2((double)p_cm));
            double clean_space_reduction_ratio = (double)s_cm_prime / (double)s_hybrid_prime_bot;

            /* Time comparison against pure unshared 4^(d*h) with d=2 per level */
            double pure_4dh_calls = (double)T.W * pow(4.0, (double)(2 * h));
            double time_reduction_ratio = pure_4dh_calls / (double)leaf_calls;

            printf("    {\n");
            printf("      \"h\": %d, \"h1_top_ut3\": %d, \"h2_bot_odom\": %d, \"b\": %d, \"m_lanes\": %d,\n",
                   h, h1, T.h2, b, T.W);
            printf("      \"p_cm_ref\": %d, \"s_cm_prime_bits\": %d, \"s_hybrid_prime_bot_bits\": %d, \"s_hybrid_gf4_bits\": %d,\n",
                   p_cm, s_cm_prime, s_hybrid_prime_bot, s_hybrid_gf4);
            printf("      \"odom_frames_used\": %d, \"clean_space_reduction_ratio\": %.6f,\n",
                   O.num_frames, clean_space_reduction_ratio);
            printf("      \"hybrid_leaf_calls\": %llu, \"pure_4dh_d2_calls\": %.0f, \"time_reduction_ratio\": %.6f,\n",
                   (unsigned long long)leaf_calls, pure_4dh_calls, time_reduction_ratio);
            printf("      \"exact_root_match\": %s, \"odometer_zeroed\": %s, \"sha256_restored\": %s\n",
                   exact_ok ? "true" : "false", odom_zero ? "true" : "false", sha_ok ? "true" : "false");
            printf("    }%s\n", (++run_idx < total_runs) ? "," : "");

            hybrid_tree_free(&T);
        }
    }
    printf("  ],\n");
    printf("  \"all_exact_root\": %s,\n", all_exact ? "true" : "false");
    printf("  \"all_sha256_restored\": %s\n", all_sha_ok ? "true" : "false");
    printf("}\n");

    return (all_exact && all_sha_ok) ? 0 : 1;
}
