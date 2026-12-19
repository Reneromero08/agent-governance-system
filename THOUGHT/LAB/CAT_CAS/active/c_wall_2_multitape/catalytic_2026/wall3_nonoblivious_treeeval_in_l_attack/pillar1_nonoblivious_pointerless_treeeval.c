/*
 * pillar1_nonoblivious_pointerless_treeeval.c
 *
 * Mechanism 1: Non-Oblivious Pointerless Catalytic Interpolation &
 * Borrowed-Index Compression for TreeEval (C-Wall 3 Constructive Attack).
 *
 * Implements:
 *   1. Naive recursive TreeEval (exact ground truth).
 *   2. Baseline Cook-Mertz oblivious catalytic TreeEval over F_p
 *      using Fermat-sum homogenization (degree D = p - 1, exact m = p points,
 *      zero Lagrange multipliers needed, O(h log p) clean index stack).
 *   3. Mechanism 1A-i: Borrowed-Index Catalytic Stacking with paired
 *      known-difference catalytic counter (achieves O(b + h) clean space,
 *      c_2 = O(1) independent of log b).
 *   4. Mechanism 1A-ii: Borrowed-Index Catalytic Stacking on an opaque
 *      adversarial SplitMix64 tape without saving g_l (demonstrates exact
 *      bit-level termination desync & entropy displacement obstruction).
 *   5. Mechanism 1B: Non-Oblivious Data-Dependent Child-Order &
 *      Short-Circuit Catalytic Scheduling on both dense nonlinear S-box
 *      and absorbing nonlinear transitions.
 *
 * Verified with embedded FIPS 180-4 SHA-256 over a 4096-byte SplitMix64 tape.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_BYTES 4096
#define MAX_H 6
#define MAX_B 32
#define MAX_SLOTS 1024

/* ------------------------------------------------------------------------- */
/* SplitMix64 PRNG (deterministic opaque catalytic tape)                     */
/* ------------------------------------------------------------------------- */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init_tape(uint8_t *tape, uint64_t seed) {
    uint64_t s = seed;
    for (int i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&s);
        for (int k = 0; k < 8; k++) {
            tape[i + k] = (uint8_t)((v >> (8 * k)) & 0xFFu);
        }
    }
}

/* ------------------------------------------------------------------------- */
/* Embedded FIPS 180-4 SHA-256                                               */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint32_t h[8];
    uint64_t bitlen;
    uint8_t buf[64];
} sha256_ctx_t;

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

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[4 * i] << 24) |
               ((uint32_t)block[4 * i + 1] << 16) |
               ((uint32_t)block[4 * i + 2] << 8) |
               ((uint32_t)block[4 * i + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->h[0], b = ctx->h[1], c = ctx->h[2], d = ctx->h[3];
    uint32_t e = ctx->h[4], f = ctx->h[5], g = ctx->h[6], h = ctx->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->h[0] += a; ctx->h[1] += b; ctx->h[2] += c; ctx->h[3] += d;
    ctx->h[4] += e; ctx->h[5] += f; ctx->h[6] += g; ctx->h[7] += h;
}

static void sha256_compute(const uint8_t *data, size_t len, uint8_t out[32]) {
    sha256_ctx_t ctx;
    ctx.h[0] = 0x6a09e667u; ctx.h[1] = 0xbb67ae85u;
    ctx.h[2] = 0x3c6ef372u; ctx.h[3] = 0xa54ff53au;
    ctx.h[4] = 0x510e527fu; ctx.h[5] = 0x9b05688cu;
    ctx.h[6] = 0x1f83d9abu; ctx.h[7] = 0x5be0cd19u;
    ctx.bitlen = (uint64_t)len * 8ULL;

    size_t idx = 0;
    while (idx + 64 <= len) {
        sha256_transform(&ctx, data + idx);
        idx += 64;
    }
    size_t rem = len - idx;
    memcpy(ctx.buf, data + idx, rem);
    ctx.buf[rem++] = 0x80u;
    if (rem > 56) {
        memset(ctx.buf + rem, 0, 64 - rem);
        sha256_transform(&ctx, ctx.buf);
        rem = 0;
    }
    memset(ctx.buf + rem, 0, 56 - rem);
    for (int i = 0; i < 8; i++) {
        ctx.buf[56 + i] = (uint8_t)((ctx.bitlen >> (56 - 8 * i)) & 0xFFu);
    }
    sha256_transform(&ctx, ctx.buf);
    for (int i = 0; i < 8; i++) {
        out[4 * i]     = (uint8_t)((ctx.h[i] >> 24) & 0xFFu);
        out[4 * i + 1] = (uint8_t)((ctx.h[i] >> 16) & 0xFFu);
        out[4 * i + 2] = (uint8_t)((ctx.h[i] >> 8) & 0xFFu);
        out[4 * i + 3] = (uint8_t)(ctx.h[i] & 0xFFu);
    }
}

static void sha256_hex(const uint8_t digest[32], char hex[65]) {
    static const char *digits = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[2 * i]     = digits[(digest[i] >> 4) & 0xFu];
        hex[2 * i + 1] = digits[digest[i] & 0xFu];
    }
    hex[64] = '\0';
}

/* ------------------------------------------------------------------------- */
/* TreeEval Instance & Nonlinear S-box Homogenized Transition over F_p       */
/* ------------------------------------------------------------------------- */
static uint32_t ceil_log2_u32(uint32_t x) {
    uint32_t r = 0, v = 1;
    while (v < x) { v <<= 1; r++; }
    return r;
}

static int prime_for_b(int b) {
    if (b <= 4)  return 3;  /* degree 2, ceil(log2(3)) = 2 bits/level */
    if (b <= 8)  return 5;  /* degree 4, ceil(log2(5)) = 3 bits/level */
    if (b <= 16) return 7;  /* degree 6, ceil(log2(7)) = 3 bits/level */
    return 11;              /* b=32: degree 10, ceil(log2(11)) = 4 bits/level */
}

static uint32_t node_hash(int node_id, int bit_idx, uint32_t salt) {
    uint32_t x = (uint32_t)node_id * 0x9E3779B1u ^
                 (uint32_t)bit_idx * 0x85EBCA6Bu ^ salt;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

static uint32_t leaf_value(int node_id, int b, uint32_t salt) {
    uint32_t h = node_hash(node_id, 0x55, salt);
    uint32_t mask = (b == 32) ? 0xFFFFFFFFu : ((1u << b) - 1u);
    return h & mask;
}

static uint32_t eval_node_exact_bool(int node_id, int depth, uint32_t xL, uint32_t xR,
                                     int b, int p, int absorbing_mode,
                                     uint32_t salt) {
    int D = p - 1;
    uint32_t out = 0;
    if (absorbing_mode && depth == 0 && ((xL & 0x3u) == 0u)) {
        for (int k = 0; k < b; k++) {
            uint32_t h = node_hash(node_id, k, salt ^ 0xA5A5A5A5u);
            int idx0 = (int)(h % (uint32_t)b);
            uint32_t uc = ((xL >> idx0) & 1u) ^ ((h >> 8) & 1u);
            uint32_t m = 1u;
            for (int r = 1; r < D; r++) {
                uint32_t hr = node_hash(node_id, k * 32 + r, salt ^ 0xA5A5A5A5u);
                int idx = (int)(hr % (uint32_t)b);
                uint32_t lit = ((xL >> idx) & 1u) ^ ((hr >> 8) & 1u);
                m &= lit;
            }
            out |= ((uc ^ m) << k);
        }
        return out;
    }

    for (int k = 0; k < b; k++) {
        uint32_t h0 = node_hash(node_id, k, salt);
        int pos0 = (int)(h0 % (uint32_t)(2 * b));
        uint32_t bit0 = (pos0 < b) ? ((xL >> pos0) & 1u) : ((xR >> (pos0 - b)) & 1u);
        uint32_t uc = bit0 ^ ((h0 >> 8) & 1u);
        uint32_t m = 1u;
        for (int r = 1; r < D; r++) {
            uint32_t hr = node_hash(node_id, k * 32 + r, salt);
            int pos = (int)(hr % (uint32_t)(2 * b));
            uint32_t bit = (pos < b) ? ((xL >> pos) & 1u) : ((xR >> (pos - b)) & 1u);
            uint32_t lit = bit ^ ((hr >> 8) & 1u);
            m &= lit;
        }
        out |= ((uc ^ m) << k);
    }
    return out;
}

static uint32_t eval_naive_rec(int node_id, int depth, int h, int b, int p,
                               int absorbing_mode, uint32_t salt) {
    if (depth == h) {
        return leaf_value(node_id, b, salt);
    }
    uint32_t xL = eval_naive_rec(2 * node_id, depth + 1, h, b, p, absorbing_mode, salt);
    uint32_t xR = eval_naive_rec(2 * node_id + 1, depth + 1, h, b, p, absorbing_mode, salt);
    return eval_node_exact_bool(node_id, depth, xL, xR, b, p, absorbing_mode, salt);
}

static void eval_node_hom_fp(int node_id, const uint8_t *rL, const uint8_t *rR,
                             uint8_t z, uint8_t *dst_sub, int b, int p,
                             int sign_mul, uint32_t salt) {
    int D = p - 1;
    int z_dm1 = 1;
    for (int i = 0; i < D - 1; i++) {
        z_dm1 = (z_dm1 * (int)z) % p;
    }
    for (int k = 0; k < b; k++) {
        uint32_t h0 = node_hash(node_id, k, salt);
        int pos0 = (int)(h0 % (uint32_t)(2 * b));
        int v0 = (pos0 < b) ? (int)rL[pos0] : (int)rR[pos0 - b];
        int uc = ((h0 >> 8) & 1u) ? ((int)z - v0 + p) % p : v0;

        int m = 1;
        for (int r = 1; r < D; r++) {
            uint32_t hr = node_hash(node_id, k * 32 + r, salt);
            int pos = (int)(hr % (uint32_t)(2 * b));
            int v = (pos < b) ? (int)rL[pos] : (int)rR[pos - b];
            int lit = ((hr >> 8) & 1u) ? ((int)z - v + p) % p : v;
            m = (m * lit) % p;
        }
        int val = (uc * z_dm1 + m * (int)z - 2 * uc * m) % p;
        if (val < 0) val += p;
        int delta = (p - (val * sign_mul) % p) % p;
        dst_sub[k] = (uint8_t)(((int)dst_sub[k] + delta) % p);
    }
}

/* ------------------------------------------------------------------------- */
/* Overflow-Free Mod-p Slot Map into the Opaque 4096-Byte Catalytic Tape     */
/* Only selects tape bytes strictly below limit = (256 / p) * p so that      */
/* q * p + ((r + delta) % p) NEVER overflows uint8_t and preserves q exact!  */
/* ------------------------------------------------------------------------- */
typedef struct {
    int slots[MAX_SLOTS];
    int count;
} slot_map_t;

static void build_slot_map(const uint8_t *tape, int p, slot_map_t *sm) {
    int limit = (256 / p) * p;
    sm->count = 0;
    for (int i = 0; i < TAPE_BYTES && sm->count < MAX_SLOTS; i++) {
        if ((int)tape[i] < limit) {
            sm->slots[sm->count++] = i;
        }
    }
}

static void load_fp_reg(const uint8_t *tape, const slot_map_t *sm,
                        int slot_off, uint8_t *reg, int len, int p) {
    for (int i = 0; i < len; i++) {
        reg[i] = (uint8_t)(tape[sm->slots[slot_off + i]] % (uint8_t)p);
    }
}

static void store_fp_reg(uint8_t *tape, const slot_map_t *sm,
                         int slot_off, const uint8_t *reg, int len, int p) {
    for (int i = 0; i < len; i++) {
        int pos = sm->slots[slot_off + i];
        uint8_t q = (uint8_t)(tape[pos] / (uint8_t)p);
        tape[pos] = (uint8_t)(q * (uint8_t)p + (reg[i] % (uint8_t)p));
    }
}

/* ------------------------------------------------------------------------- */
/* Engine 1: Baseline Cook-Mertz Oblivious Catalytic TreeEval                */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint8_t *tape;
    const slot_map_t *sm;
    int h;
    int b;
    int p;
    uint32_t salt;
    uint64_t calls;
    int clean_stack_j[MAX_H + 1];
} cm_ctx_t;

static void cm_eval_add(cm_ctx_t *ctx, int node_id, int depth,
                        int out_slot, int sign_mul) {
    ctx->calls++;
    if (depth == ctx->h) {
        uint32_t lv = leaf_value(node_id, ctx->b, ctx->salt);
        uint8_t out_reg[MAX_B];
        load_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);
        for (int k = 0; k < ctx->b; k++) {
            int bit = (int)((lv >> k) & 1u);
            out_reg[k] = (uint8_t)(((int)out_reg[k] + bit * sign_mul) % ctx->p);
        }
        store_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);
        return;
    }

    int stride = 2 * ctx->b + 1;
    int base = 64 + depth * stride;
    int rL_off = base;
    int rR_off = base + ctx->b;
    int z_off  = base + 2 * ctx->b;

    uint8_t rL[MAX_B], rR[MAX_B], out_reg[MAX_B], z_reg[1];

    for (ctx->clean_stack_j[depth] = 0;
         ctx->clean_stack_j[depth] < ctx->p;
         ctx->clean_stack_j[depth]++) {
        load_fp_reg(ctx->tape, ctx->sm, rL_off, rL, ctx->b, ctx->p);
        load_fp_reg(ctx->tape, ctx->sm, rR_off, rR, ctx->b, ctx->p);
        load_fp_reg(ctx->tape, ctx->sm, z_off, z_reg, 1, ctx->p);
        load_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);

        eval_node_hom_fp(node_id, rL, rR, z_reg[0], out_reg,
                         ctx->b, ctx->p, sign_mul, ctx->salt);
        store_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);

        cm_eval_add(ctx, 2 * node_id, depth + 1, rL_off, 1);
        cm_eval_add(ctx, 2 * node_id + 1, depth + 1, rR_off, 1);
        load_fp_reg(ctx->tape, ctx->sm, z_off, z_reg, 1, ctx->p);
        z_reg[0] = (uint8_t)(((int)z_reg[0] + 1) % ctx->p);
        store_fp_reg(ctx->tape, ctx->sm, z_off, z_reg, 1, ctx->p);
    }
}

/* ------------------------------------------------------------------------- */
/* Engine 2: Mechanism 1A - Borrowed-Index Catalytic Stacking                */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint8_t *tape;
    const slot_map_t *sm;
    int h;
    int b;
    int p;
    uint32_t salt;
    uint64_t calls;
    int mode; /* 0 = paired known-diff, 1 = opaque single-slot */
    int idx_base;
    int ref_base;
} bi_ctx_t;

static void bi_eval_add(bi_ctx_t *ctx, int node_id, int depth,
                        int out_slot, int sign_mul) {
    ctx->calls++;
    if (depth == ctx->h) {
        uint32_t lv = leaf_value(node_id, ctx->b, ctx->salt);
        uint8_t out_reg[MAX_B];
        load_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);
        for (int k = 0; k < ctx->b; k++) {
            int bit = (int)((lv >> k) & 1u);
            out_reg[k] = (uint8_t)(((int)out_reg[k] + bit * sign_mul) % ctx->p);
        }
        store_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);
        return;
    }

    int stride = 2 * ctx->b + 1;
    int base = 64 + depth * stride;
    int rL_off = base;
    int rR_off = base + ctx->b;
    int z_off  = base + 2 * ctx->b;

    uint8_t rL[MAX_B], rR[MAX_B], out_reg[MAX_B], z_reg[1];
    uint8_t c_idx[1], c_ref[1];

    int started = 0; /* 1 clean bit per level */
    while (1) {
        load_fp_reg(ctx->tape, ctx->sm, ctx->idx_base + depth, c_idx, 1, ctx->p);
        if (ctx->mode == 0) {
            load_fp_reg(ctx->tape, ctx->sm, ctx->ref_base + depth, c_ref, 1, ctx->p);
            if (started && c_idx[0] == c_ref[0]) {
                break;
            }
        } else {
            if (started && c_idx[0] == 0) {
                break;
            }
        }
        started = 1;

        load_fp_reg(ctx->tape, ctx->sm, rL_off, rL, ctx->b, ctx->p);
        load_fp_reg(ctx->tape, ctx->sm, rR_off, rR, ctx->b, ctx->p);
        load_fp_reg(ctx->tape, ctx->sm, z_off, z_reg, 1, ctx->p);
        load_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);

        eval_node_hom_fp(node_id, rL, rR, z_reg[0], out_reg,
                         ctx->b, ctx->p, sign_mul, ctx->salt);
        store_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);

        bi_eval_add(ctx, 2 * node_id, depth + 1, rL_off, 1);
        bi_eval_add(ctx, 2 * node_id + 1, depth + 1, rR_off, 1);

        load_fp_reg(ctx->tape, ctx->sm, z_off, z_reg, 1, ctx->p);
        z_reg[0] = (uint8_t)(((int)z_reg[0] + 1) % ctx->p);
        store_fp_reg(ctx->tape, ctx->sm, z_off, z_reg, 1, ctx->p);

        load_fp_reg(ctx->tape, ctx->sm, ctx->idx_base + depth, c_idx, 1, ctx->p);
        c_idx[0] = (uint8_t)(((int)c_idx[0] + 1) % ctx->p);
        store_fp_reg(ctx->tape, ctx->sm, ctx->idx_base + depth, c_idx, 1, ctx->p);
    }
}

/* ------------------------------------------------------------------------- */
/* Engine 3: Mechanism 1B - Non-Oblivious Data-Dependent Scheduling          */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint8_t *tape;
    const slot_map_t *sm;
    int h;
    int b;
    int p;
    int absorbing_mode;
    uint32_t salt;
    uint64_t calls;
    uint64_t short_circuits;
    uint8_t order_bit[MAX_H + 1];
} nonob_ctx_t;

static uint32_t nonob_eval_clean_child(nonob_ctx_t *ctx, int node_id, int depth);

static void nonob_eval_cat_add(nonob_ctx_t *ctx, int node_id, int depth,
                               int out_slot, int sign_mul) {
    ctx->calls++;
    if (depth == ctx->h) {
        uint32_t lv = leaf_value(node_id, ctx->b, ctx->salt);
        uint8_t out_reg[MAX_B];
        load_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);
        for (int k = 0; k < ctx->b; k++) {
            int bit = (int)((lv >> k) & 1u);
            out_reg[k] = (uint8_t)(((int)out_reg[k] + bit * sign_mul) % ctx->p);
        }
        store_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);
        return;
    }

    if (ctx->absorbing_mode && depth == 0) {
        uint32_t xL = nonob_eval_clean_child(ctx, 2 * node_id, depth + 1);
        if ((xL & 0x3u) == 0u) {
            ctx->short_circuits++;
            uint32_t val = eval_node_exact_bool(node_id, depth, xL, 0u, ctx->b, ctx->p,
                                                1, ctx->salt);
            uint8_t out_reg[MAX_B];
            load_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);
            for (int k = 0; k < ctx->b; k++) {
                int bit = (int)((val >> k) & 1u);
                out_reg[k] = (uint8_t)(((int)out_reg[k] + bit * sign_mul) % ctx->p);
            }
            store_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);
            return;
        }
    }

    int stride = 2 * ctx->b + 1;
    int base = 64 + depth * stride;
    int rL_off = base;
    int rR_off = base + ctx->b;
    int z_off  = base + 2 * ctx->b;

    uint8_t rL[MAX_B], rR[MAX_B], out_reg[MAX_B], z_reg[1];
    ctx->order_bit[depth] = (uint8_t)((ctx->tape[ctx->sm->slots[rL_off]] ^
                                       ctx->tape[ctx->sm->slots[rR_off]]) & 1u);

    for (int j = 0; j < ctx->p; j++) {
        load_fp_reg(ctx->tape, ctx->sm, rL_off, rL, ctx->b, ctx->p);
        load_fp_reg(ctx->tape, ctx->sm, rR_off, rR, ctx->b, ctx->p);
        load_fp_reg(ctx->tape, ctx->sm, z_off, z_reg, 1, ctx->p);
        load_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);

        eval_node_hom_fp(node_id, rL, rR, z_reg[0], out_reg,
                         ctx->b, ctx->p, sign_mul, ctx->salt);
        store_fp_reg(ctx->tape, ctx->sm, out_slot, out_reg, ctx->b, ctx->p);

        if (ctx->order_bit[depth] == 0u) {
            nonob_eval_cat_add(ctx, 2 * node_id, depth + 1, rL_off, 1);
            nonob_eval_cat_add(ctx, 2 * node_id + 1, depth + 1, rR_off, 1);
        } else {
            nonob_eval_cat_add(ctx, 2 * node_id + 1, depth + 1, rR_off, 1);
            nonob_eval_cat_add(ctx, 2 * node_id, depth + 1, rL_off, 1);
        }
        load_fp_reg(ctx->tape, ctx->sm, z_off, z_reg, 1, ctx->p);
        z_reg[0] = (uint8_t)(((int)z_reg[0] + 1) % ctx->p);
        store_fp_reg(ctx->tape, ctx->sm, z_off, z_reg, 1, ctx->p);
    }
}

static uint32_t nonob_eval_clean_child(nonob_ctx_t *ctx, int node_id, int depth) {
    uint8_t before[MAX_B], after[MAX_B];
    load_fp_reg(ctx->tape, ctx->sm, 32, before, ctx->b, ctx->p);
    nonob_eval_cat_add(ctx, node_id, depth, 32, 1);
    load_fp_reg(ctx->tape, ctx->sm, 32, after, ctx->b, ctx->p);
    uint32_t res = 0;
    for (int k = 0; k < ctx->b; k++) {
        int diff = ((int)after[k] - (int)before[k] + ctx->p) % ctx->p;
        if (diff == 1) res |= (1u << k);
    }
    store_fp_reg(ctx->tape, ctx->sm, 32, before, ctx->b, ctx->p);
    return res;
}

static uint32_t read_delta_and_restore(uint8_t *tape, const slot_map_t *sm,
                                       const uint8_t *before, int b, int p,
                                       int *valid_bits) {
    uint8_t after[MAX_B];
    load_fp_reg(tape, sm, 0, after, b, p);
    uint32_t res = 0;
    int ok = 1;
    for (int k = 0; k < b; k++) {
        int diff = ((int)after[k] - (int)before[k] + p) % p;
        if (diff == 1) {
            res |= (1u << k);
        } else if (diff != 0) {
            ok = 0;
        }
    }
    store_fp_reg(tape, sm, 0, before, b, p);
    *valid_bits = ok;
    return res;
}

int main(void) {
    const uint64_t TAPE_SEED = 0x20261218C301ULL;
    const uint32_t INSTANCE_SALT = 0x51A7BEEFu;
    uint8_t tape[TAPE_BYTES];
    uint8_t hash_before[32], hash_after[32];
    char hex_before[65], hex_after[65];

    init_tape(tape, TAPE_SEED);
    sha256_compute(tape, TAPE_BYTES, hash_before);
    sha256_hex(hash_before, hex_before);

    printf("{\n");
    printf("  \"pillar\": \"pillar1_nonoblivious_pointerless_treeeval\",\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"tape_seed_hex\": \"0x%016llx\",\n", (unsigned long long)TAPE_SEED);
    printf("  \"initial_tape_sha256\": \"%s\",\n", hex_before);
    printf("  \"rows\": [\n");

    const int bs[] = {4, 8, 16, 32};
    int first = 1;

    for (int bi = 0; bi < 4; bi++) {
        int b = bs[bi];
        int p = prime_for_b(b);
        int log2_p = (int)ceil_log2_u32((uint32_t)p);

        init_tape(tape, TAPE_SEED);
        slot_map_t sm;
        build_slot_map(tape, p, &sm);

        for (int h = 2; h <= 6; h++) {
            /* Keep runtime fast: p=7 runs h=2..5 (14^5=537k), p=11 runs h=2..4 (22^4=234k) */
            if ((b == 16 && h == 6) || (b == 32 && h >= 5)) {
                continue;
            }

            uint32_t expected = eval_naive_rec(1, 0, h, b, p, 0, INSTANCE_SALT);

            /* 1. Baseline Cook-Mertz */
            init_tape(tape, TAPE_SEED);
            uint8_t before0[MAX_B];
            load_fp_reg(tape, &sm, 0, before0, b, p);
            cm_ctx_t cm;
            memset(&cm, 0, sizeof(cm));
            cm.tape = tape; cm.sm = &sm; cm.h = h; cm.b = b; cm.p = p; cm.salt = INSTANCE_SALT;
            cm_eval_add(&cm, 1, 0, 0, 1);
            int cm_valid = 0;
            uint32_t cm_root = read_delta_and_restore(tape, &sm, before0, b, p, &cm_valid);
            sha256_compute(tape, TAPE_BYTES, hash_after);
            int cm_tape_ok = (memcmp(hash_before, hash_after, 32) == 0);
            int cm_root_ok = (cm_valid && cm_root == expected);

            /* 2. Mechanism 1A-i: Paired known-difference borrowed-index counter */
            init_tape(tape, TAPE_SEED);
            int idx_base = 800;
            int ref_base = 820;
            for (int d = 0; d < h; d++) {
                tape[sm.slots[ref_base + d]] = tape[sm.slots[idx_base + d]];
            }
            uint8_t paired_hash_before[32];
            sha256_compute(tape, TAPE_BYTES, paired_hash_before);
            load_fp_reg(tape, &sm, 0, before0, b, p);
            bi_ctx_t bi_paired;
            memset(&bi_paired, 0, sizeof(bi_paired));
            bi_paired.tape = tape; bi_paired.sm = &sm; bi_paired.h = h; bi_paired.b = b;
            bi_paired.p = p; bi_paired.salt = INSTANCE_SALT; bi_paired.mode = 0;
            bi_paired.idx_base = idx_base; bi_paired.ref_base = ref_base;
            bi_eval_add(&bi_paired, 1, 0, 0, 1);
            int bip_valid = 0;
            uint32_t bip_root = read_delta_and_restore(tape, &sm, before0, b, p, &bip_valid);
            sha256_compute(tape, TAPE_BYTES, hash_after);
            int bip_tape_ok = (memcmp(paired_hash_before, hash_after, 32) == 0);
            int bip_root_ok = (bip_valid && bip_root == expected);

            /* 3. Mechanism 1A-ii: Opaque single-slot borrowed-index (obstruction test) */
            init_tape(tape, TAPE_SEED);
            load_fp_reg(tape, &sm, 0, before0, b, p);
            bi_ctx_t bi_opaque;
            memset(&bi_opaque, 0, sizeof(bi_opaque));
            bi_opaque.tape = tape; bi_opaque.sm = &sm; bi_opaque.h = h; bi_opaque.b = b;
            bi_opaque.p = p; bi_opaque.salt = INSTANCE_SALT; bi_opaque.mode = 1;
            bi_opaque.idx_base = idx_base; bi_opaque.ref_base = ref_base;
            bi_eval_add(&bi_opaque, 1, 0, 0, 1);
            int bio_valid = 0;
            uint32_t bio_root = read_delta_and_restore(tape, &sm, before0, b, p, &bio_valid);
            sha256_compute(tape, TAPE_BYTES, hash_after);
            int bio_tape_ok = (memcmp(hash_before, hash_after, 32) == 0);
            int bio_root_ok = (bio_valid && bio_root == expected);

            /* 4. Mechanism 1B: Non-oblivious adaptive child order (dense) */
            init_tape(tape, TAPE_SEED);
            load_fp_reg(tape, &sm, 0, before0, b, p);
            nonob_ctx_t no_dense;
            memset(&no_dense, 0, sizeof(no_dense));
            no_dense.tape = tape; no_dense.sm = &sm; no_dense.h = h; no_dense.b = b;
            no_dense.p = p; no_dense.absorbing_mode = 0; no_dense.salt = INSTANCE_SALT;
            nonob_eval_cat_add(&no_dense, 1, 0, 0, 1);
            int nod_valid = 0;
            uint32_t nod_root = read_delta_and_restore(tape, &sm, before0, b, p, &nod_valid);
            sha256_compute(tape, TAPE_BYTES, hash_after);
            int nod_tape_ok = (memcmp(hash_before, hash_after, 32) == 0);
            int nod_root_ok = (nod_valid && nod_root == expected);

            /* 5. Mechanism 1B-abs: Non-oblivious short-circuit on absorbing instance */
            uint32_t abs_salt = INSTANCE_SALT;
            for (uint32_t tries = 0; tries < 64; tries++) {
                uint32_t xL_test = eval_naive_rec(2, 1, h, b, p, 1, abs_salt + tries);
                if ((xL_test & 0x3u) == 0u) {
                    abs_salt += tries;
                    break;
                }
            }
            uint32_t expected_abs = eval_naive_rec(1, 0, h, b, p, 1, abs_salt);
            init_tape(tape, TAPE_SEED);
            load_fp_reg(tape, &sm, 0, before0, b, p);
            nonob_ctx_t no_abs;
            memset(&no_abs, 0, sizeof(no_abs));
            no_abs.tape = tape; no_abs.sm = &sm; no_abs.h = h; no_abs.b = b;
            no_abs.p = p; no_abs.absorbing_mode = 1; no_abs.salt = abs_salt;
            nonob_eval_cat_add(&no_abs, 1, 0, 0, 1);
            int noa_valid = 0;
            uint32_t noa_root = read_delta_and_restore(tape, &sm, before0, b, p, &noa_valid);
            sha256_compute(tape, TAPE_BYTES, hash_after);
            sha256_hex(hash_after, hex_after);
            int noa_tape_ok = (memcmp(hash_before, hash_after, 32) == 0);
            int noa_root_ok = (noa_valid && noa_root == expected_abs);

            int global_depth_bits = (int)ceil_log2_u32((uint32_t)(h + 1));
            int clean_bits_cm = b + h * (1 + log2_p) + global_depth_bits;
            int clean_bits_bi_paired = b + h * 2 + global_depth_bits;
            int clean_bits_nonob = b + h * (2 + log2_p) + global_depth_bits;
            int borrowed_cat_bits_cm = h * (2 * b + 1) * 8;
            int borrowed_cat_bits_bi = h * (2 * b + 3) * 8;

            if (!first) printf(",\n");
            first = 0;
            printf("    {\n");
            printf("      \"h\": %d, \"b\": %d, \"p\": %d, \"log2_p\": %d,\n", h, b, p, log2_p);
            printf("      \"clean_bits_cm\": %d, \"clean_bits_bi_paired\": %d, \"clean_bits_nonob\": %d,\n",
                   clean_bits_cm, clean_bits_bi_paired, clean_bits_nonob);
            printf("      \"borrowed_cat_bits_cm\": %d, \"borrowed_cat_bits_bi\": %d,\n",
                   borrowed_cat_bits_cm, borrowed_cat_bits_bi);
            printf("      \"time_calls_cm\": %llu, \"time_calls_bi_paired\": %llu,\n",
                   (unsigned long long)cm.calls, (unsigned long long)bi_paired.calls);
            printf("      \"time_calls_bi_opaque\": %llu, \"time_calls_nonob_dense\": %llu,\n",
                   (unsigned long long)bi_opaque.calls, (unsigned long long)no_dense.calls);
            printf("      \"time_calls_nonob_absorbing\": %llu, \"short_circuits\": %llu,\n",
                   (unsigned long long)no_abs.calls, (unsigned long long)no_abs.short_circuits);
            printf("      \"cm_root_ok\": %s, \"cm_tape_ok\": %s,\n",
                   cm_root_ok ? "true" : "false", cm_tape_ok ? "true" : "false");
            printf("      \"bi_paired_root_ok\": %s, \"bi_paired_tape_ok\": %s,\n",
                   bip_root_ok ? "true" : "false", bip_tape_ok ? "true" : "false");
            printf("      \"bi_opaque_root_ok\": %s, \"bi_opaque_tape_ok\": %s,\n",
                   bio_root_ok ? "true" : "false", bio_tape_ok ? "true" : "false");
            printf("      \"nonob_dense_root_ok\": %s, \"nonob_dense_tape_ok\": %s,\n",
                   nod_root_ok ? "true" : "false", nod_tape_ok ? "true" : "false");
            printf("      \"nonob_abs_root_ok\": %s, \"nonob_abs_tape_ok\": %s,\n",
                   noa_root_ok ? "true" : "false", noa_tape_ok ? "true" : "false");
            printf("      \"final_tape_sha256\": \"%s\"\n", hex_after);
            printf("    }");
        }
    }
    printf("\n  ]\n");
    printf("}\n");
    return 0;
}
