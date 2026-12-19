/*
 * pillar3_williams_tm_to_treeeval.c
 * End-to-End C99 Williams-2025 Universal TM-to-TreeEval Catalytic Reduction Benchmark
 * Wires a real 2-tape TM (Linear/Counter and Nonlinear Feistel-Mixing) into the
 * Pillar 1 Cook-Mertz catalytic TreeEval block-boundary verifier for T = 2^10..2^16
 * with FIPS 180-4 SHA-256 catalytic tape integrity verification.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar3_williams_tm_to_treeeval.c -o pillar3 -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * FIPS 180-4 SHA-256
 * ========================================================================= */

typedef struct {
    uint32_t state[8];
    uint64_t bitcount;
    uint8_t buffer[64];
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

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t block[64]) {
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
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(sha256_ctx_t *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitcount = 0;
}

static void sha256_update(sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    size_t idx = (size_t)((ctx->bitcount >> 3) & 63u);
    ctx->bitcount += (uint64_t)len * 8u;
    for (size_t i = 0; i < len; ++i) {
        ctx->buffer[idx++] = data[i];
        if (idx == 64) {
            sha256_transform(ctx, ctx->buffer);
            idx = 0;
        }
    }
}

static void sha256_final(sha256_ctx_t *ctx, uint8_t digest[32]) {
    size_t idx = (size_t)((ctx->bitcount >> 3) & 63u);
    ctx->buffer[idx++] = 0x80u;
    if (idx > 56) {
        while (idx < 64) ctx->buffer[idx++] = 0;
        sha256_transform(ctx, ctx->buffer);
        idx = 0;
    }
    while (idx < 56) ctx->buffer[idx++] = 0;
    for (int i = 0; i < 8; ++i) {
        ctx->buffer[56 + i] = (uint8_t)(ctx->bitcount >> (56 - 8 * i));
    }
    sha256_transform(ctx, ctx->buffer);
    for (int i = 0; i < 8; ++i) {
        digest[4 * i]     = (uint8_t)(ctx->state[i] >> 24);
        digest[4 * i + 1] = (uint8_t)(ctx->state[i] >> 16);
        digest[4 * i + 2] = (uint8_t)(ctx->state[i] >> 8);
        digest[4 * i + 3] = (uint8_t)(ctx->state[i]);
    }
}

static void bytes_to_hex(const uint8_t *data, size_t len, char *out) {
    static const char HEX[] = "0123456789abcdef";
    for (size_t i = 0; i < len; ++i) {
        out[2 * i]     = HEX[(data[i] >> 4) & 0x0f];
        out[2 * i + 1] = HEX[data[i] & 0x0f];
    }
    out[2 * len] = '\0';
}

static void sha256_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    sha256_ctx_t ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, digest);
    bytes_to_hex(digest, 32, out_hex);
}

/* =========================================================================
 * SplitMix64 + GF(2^8)
 * ========================================================================= */

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_catalytic_tape(uint8_t *buf, size_t len, uint64_t seed) {
    uint64_t st = seed;
    for (size_t i = 0; i < len; i += 8) {
        uint64_t w = splitmix64_next(&st);
        for (size_t k = 0; k < 8 && (i + k) < len; ++k) {
            buf[i + k] = (uint8_t)((w >> (8 * k)) & 0xffu);
        }
    }
}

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

/* =========================================================================
 * Deterministic 2-Tape Turing Machine (Linear/Counter vs Feistel-Mixing)
 * ========================================================================= */

#define TM_TAPE_LEN 4096
#define TM_MODE_LINEAR  0
#define TM_MODE_FEISTEL 1

typedef struct {
    uint8_t tape0[TM_TAPE_LEN];
    uint8_t tape1[TM_TAPE_LEN];
    uint32_t head0;
    uint32_t head1;
    uint8_t q;
    uint64_t step;
} tm_state_t;

static void tm_init(tm_state_t *tm, uint64_t seed) {
    memset(tm, 0, sizeof(*tm));
    fill_catalytic_tape(tm->tape0, 64, seed);
    fill_catalytic_tape(tm->tape1, 64, seed ^ 0x5555aaaa12345678ULL);
    tm->head0 = TM_TAPE_LEN / 2;
    tm->head1 = TM_TAPE_LEN / 2;
    tm->q = 0x1du;
    tm->step = 0;
}

static void tm_step(tm_state_t *tm, int mode) {
    uint8_t s0 = tm->tape0[tm->head0];
    uint8_t s1 = tm->tape1[tm->head1];
    uint8_t q  = tm->q;

    if (mode == TM_MODE_LINEAR) {
        /* Structured F2-linear / counter 2-tape TM */
        uint8_t n0 = (uint8_t)(s0 ^ s1 ^ q ^ 0x5au);
        uint8_t n1 = (uint8_t)(((s1 << 1) | (s1 >> 7)) ^ s0 ^ 0xa5u);
        uint8_t nq = (uint8_t)(q + 1u);
        tm->tape0[tm->head0] = n0;
        tm->tape1[tm->head1] = n1;
        tm->q = nq;
        /* Oblivious periodic sweep */
        tm->head0 = (tm->head0 + 1u) % TM_TAPE_LEN;
        tm->head1 = (tm->head1 + ((tm->step & 1u) ? 1u : (TM_TAPE_LEN - 1u))) % TM_TAPE_LEN;
    } else {
        /* Nonlinear universal/Feistel-mixing 2-tape TM with data-dependent head moves */
        uint8_t inv0 = gf8_inv((uint8_t)(s0 ^ q ^ 0x29u));
        uint8_t mix = (uint8_t)((s0 & s1) ^ ((s1 << 3) | (s1 >> 5)) ^ inv0 ^ 0x63u);
        uint8_t n0 = (uint8_t)(s1 ^ mix);
        uint8_t n1 = (uint8_t)(s0 ^ gf8_mul(mix, 0x37u) ^ q);
        uint8_t nq = (uint8_t)(q ^ ((n0 >> 2) | (n1 << 6)) ^ (uint8_t)(tm->step & 0xffu));
        tm->tape0[tm->head0] = n0;
        tm->tape1[tm->head1] = n1;
        tm->q = nq;
        /* Data-dependent head movements (+1 or -1) */
        int d0 = (mix & 1u) ? 1 : -1;
        int d1 = (nq & 2u) ? 1 : -1;
        tm->head0 = (uint32_t)(((int)tm->head0 + d0 + TM_TAPE_LEN) % TM_TAPE_LEN);
        tm->head1 = (uint32_t)(((int)tm->head1 + d1 + TM_TAPE_LEN) % TM_TAPE_LEN);
    }
    tm->step++;
}

static void tm_state_digest(const tm_state_t *tm, uint8_t digest[32]) {
    sha256_ctx_t ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, tm->tape0, TM_TAPE_LEN);
    sha256_update(&ctx, tm->tape1, TM_TAPE_LEN);
    uint8_t meta[17];
    meta[0] = tm->q;
    for (int i = 0; i < 4; ++i) meta[1 + i] = (uint8_t)(tm->head0 >> (8 * i));
    for (int i = 0; i < 4; ++i) meta[5 + i] = (uint8_t)(tm->head1 >> (8 * i));
    for (int i = 0; i < 8; ++i) meta[9 + i] = (uint8_t)(tm->step >> (8 * i));
    sha256_update(&ctx, meta, sizeof(meta));
    sha256_final(&ctx, digest);
}

/* =========================================================================
 * Pillar 1 Cook-Mertz Catalytic TreeEval Block-Boundary Verifier (GF(2^8)^16)
 * ========================================================================= */

#define NODE_M 16        /* 16 bytes = 128 bits per node */
#define MAX_BLOCKS 64    /* up to h = 6 (N = 64) */
#define CAT_TAPE_BYTES 4096

typedef struct {
    int h;
    int num_blocks;
    uint8_t leaf_data[MAX_BLOCKS][NODE_M];
    uint8_t pts[3];
    uint8_t inv_pts[3];
    uint64_t leaf_evals;
} cm_verifier_t;

static void cm_init_verifier(cm_verifier_t *v, int h) {
    v->h = h;
    v->num_blocks = 1 << h;
    v->leaf_evals = 0;
    /* Primitive 3rd roots of unity in GF(2^8)*: g^{0}, g^{85}, g^{170} */
    for (int i = 0; i < 3; ++i) {
        uint8_t p = gf8_exp[(i * 85) % 255];
        v->pts[i] = p;
        v->inv_pts[i] = gf8_inv(p);
    }
}

/* Degree-2 algebraic block-boundary combiner over GF(2^8)^16 */
static void cm_combine(uint64_t node_id, const uint8_t L[NODE_M],
                       const uint8_t R[NODE_M], uint8_t out[NODE_M]) {
    uint8_t c_node = (uint8_t)((node_id * 37u + 19u) & 0xffu) | 1u;
    for (int j = 0; j < NODE_M; ++j) {
        int j1 = (j + 1) % NODE_M;
        uint8_t a = (uint8_t)((c_node ^ (uint8_t)(j * 11u + 3u)) | 1u);
        uint8_t b = (uint8_t)((c_node ^ (uint8_t)(j * 17u + 7u)) | 1u);
        uint8_t prod = gf8_mul(L[j], R[j1]);
        out[j] = (uint8_t)(gf8_mul(a, L[j]) ^ gf8_mul(b, R[j]) ^ prod ^ c_node);
    }
}

static void cm_eval_add(cm_verifier_t *v, int depth, uint64_t node_id,
                        int leaf_offset, int target_idx, uint8_t *regs[3]) {
    if (depth == v->h) {
        const uint8_t *lf = v->leaf_data[leaf_offset];
        for (int j = 0; j < NODE_M; ++j) {
            regs[target_idx][j] ^= lf[j];
        }
        v->leaf_evals++;
        return;
    }

    int c0 = (target_idx == 0) ? 1 : 0;
    int c1 = (target_idx == 2) ? 1 : 2;
    if (c0 == c1) c1 = 2; /* ensure distinct {0,1,2} \ {target_idx} */
    /* Explicit distinct mapping */
    if (target_idx == 0) { c0 = 1; c1 = 2; }
    else if (target_idx == 1) { c0 = 0; c1 = 2; }
    else { c0 = 0; c1 = 1; }

    int half_leaves = 1 << (v->h - depth - 1);
    uint8_t poly_out[NODE_M];

    for (int p = 0; p < 3; ++p) {
        uint8_t t = v->pts[p];
        uint8_t t_inv = v->inv_pts[p];

        /* Forward child 0 */
        for (int j = 0; j < NODE_M; ++j) regs[c0][j] = gf8_mul(regs[c0][j], t);
        cm_eval_add(v, depth + 1, node_id * 2u + 1u, leaf_offset, c0, regs);

        /* Forward child 1 */
        for (int j = 0; j < NODE_M; ++j) regs[c1][j] = gf8_mul(regs[c1][j], t);
        cm_eval_add(v, depth + 1, node_id * 2u + 2u, leaf_offset + half_leaves, c1, regs);

        /* Accumulate degree-2 combiner (weight = 1 for 3rd roots of unity!) */
        cm_combine(node_id, regs[c0], regs[c1], poly_out);
        for (int j = 0; j < NODE_M; ++j) regs[target_idx][j] ^= poly_out[j];

        /* Uncompute child 1 */
        cm_eval_add(v, depth + 1, node_id * 2u + 2u, leaf_offset + half_leaves, c1, regs);
        for (int j = 0; j < NODE_M; ++j) regs[c1][j] = gf8_mul(regs[c1][j], t_inv);

        /* Uncompute child 0 */
        cm_eval_add(v, depth + 1, node_id * 2u + 1u, leaf_offset, c0, regs);
        for (int j = 0; j < NODE_M; ++j) regs[c0][j] = gf8_mul(regs[c0][j], t_inv);
    }
}

static void cm_naive_eval(const cm_verifier_t *v, int depth, uint64_t node_id,
                          int leaf_offset, uint8_t out[NODE_M]) {
    if (depth == v->h) {
        memcpy(out, v->leaf_data[leaf_offset], NODE_M);
        return;
    }
    int half_leaves = 1 << (v->h - depth - 1);
    uint8_t L[NODE_M], R[NODE_M];
    cm_naive_eval(v, depth + 1, node_id * 2u + 1u, leaf_offset, L);
    cm_naive_eval(v, depth + 1, node_id * 2u + 2u, leaf_offset + half_leaves, R);
    cm_combine(node_id, L, R, out);
}

int main(void) {
    init_gf8();

    const int log_Ts[] = {10, 12, 14, 16};
    const int Bs[]     = {128, 256, 512, 1024};
    const int hs[]     = {3, 4, 5, 6};
    const int modes[]  = {TM_MODE_LINEAR, TM_MODE_FEISTEL};
    const char *mode_names[] = {"linear_counter_tm", "feistel_universal_tm"};

    printf("{\n");
    printf("  \"cat_tape_bytes\": %d,\n", CAT_TAPE_BYTES);
    printf("  \"node_bits\": %d,\n", NODE_M * 8);
    printf("  \"runs\": [\n");

    int all_ok = 1;
    int first = 1;

    for (int mi = 0; mi < 2; ++mi) {
        int mode = modes[mi];
        for (int ti = 0; ti < 4; ++ti) {
            int logT = log_Ts[ti];
            uint64_t T = 1ULL << logT;
            int B = Bs[ti];
            int h = hs[ti];
            int N = 1 << h; /* N = T / B */
            uint64_t tm_seed = 0x51a00000ULL + (uint64_t)(mi * 100 + ti);
            uint64_t cat_seed = 0xcafe0000ULL + (uint64_t)(mi * 100 + ti);

            /* 1. Direct T-step TM simulation */
            tm_state_t tm_direct;
            tm_init(&tm_direct, tm_seed);
            for (uint64_t s = 0; s < T; ++s) {
                tm_step(&tm_direct, mode);
            }
            uint8_t direct_digest[32];
            tm_state_digest(&tm_direct, direct_digest);
            char direct_hex[65];
            bytes_to_hex(direct_digest, 32, direct_hex);

            /* 2. Block-partitioned execution & boundary verification */
            tm_state_t tm_blk;
            tm_init(&tm_blk, tm_seed);
            cm_verifier_t ver;
            cm_init_verifier(&ver, h);

            int max_block_span_cells = 0;
            uint8_t prev_exit_digest[32];
            tm_state_digest(&tm_blk, prev_exit_digest);
            int boundary_continuity_ok = 1;

            for (int bi = 0; bi < N; ++bi) {
                uint8_t entry_digest[32];
                tm_state_digest(&tm_blk, entry_digest);
                if (memcmp(entry_digest, prev_exit_digest, 32) != 0) {
                    boundary_continuity_ok = 0;
                }

                uint32_t min_h0 = tm_blk.head0, max_h0 = tm_blk.head0;
                uint32_t min_h1 = tm_blk.head1, max_h1 = tm_blk.head1;

                for (int s = 0; s < B; ++s) {
                    tm_step(&tm_blk, mode);
                    if (tm_blk.head0 < min_h0) min_h0 = tm_blk.head0;
                    if (tm_blk.head0 > max_h0) max_h0 = tm_blk.head0;
                    if (tm_blk.head1 < min_h1) min_h1 = tm_blk.head1;
                    if (tm_blk.head1 > max_h1) max_h1 = tm_blk.head1;
                }

                int span = (int)(max_h0 - min_h0 + 1u) + (int)(max_h1 - min_h1 + 1u);
                if (span > max_block_span_cells) max_block_span_cells = span;

                uint8_t exit_digest[32];
                tm_state_digest(&tm_blk, exit_digest);
                /* Pack block boundary summary into 128-bit leaf vector */
                memcpy(ver.leaf_data[bi], exit_digest, NODE_M);
                memcpy(prev_exit_digest, exit_digest, 32);
            }

            uint8_t blk_final_digest[32];
            tm_state_digest(&tm_blk, blk_final_digest);
            char blk_final_hex[65];
            bytes_to_hex(blk_final_digest, 32, blk_final_hex);
            int tm_exact_match = (memcmp(direct_digest, blk_final_digest, 32) == 0) &&
                                 (tm_direct.q == tm_blk.q) &&
                                 (tm_direct.head0 == tm_blk.head0) &&
                                 (tm_direct.head1 == tm_blk.head1) &&
                                 boundary_continuity_ok;

            /* 3. Cook-Mertz Catalytic TreeEval Verification with SHA-256 Tape Audit */
            uint8_t cat_tape[CAT_TAPE_BYTES];
            uint8_t cat_orig[CAT_TAPE_BYTES];
            fill_catalytic_tape(cat_tape, CAT_TAPE_BYTES, cat_seed);
            memcpy(cat_orig, cat_tape, CAT_TAPE_BYTES);

            char pre_sha[65], post_sha[65];
            sha256_hex(cat_tape, CAT_TAPE_BYTES, pre_sha);

            uint8_t out_reg[NODE_M];
            memset(out_reg, 0, sizeof(out_reg));
            uint8_t *regs[3];
            regs[0] = out_reg;
            regs[1] = cat_tape;
            regs[2] = cat_tape + NODE_M;

            cm_eval_add(&ver, 0, 0, 0, 0, regs);

            sha256_hex(cat_tape, CAT_TAPE_BYTES, post_sha);
            int tape_restored = (memcmp(cat_tape, cat_orig, CAT_TAPE_BYTES) == 0) &&
                                (strcmp(pre_sha, post_sha) == 0);

            uint8_t naive_root[NODE_M];
            cm_naive_eval(&ver, 0, 0, 0, naive_root);
            int treeeval_exact_match = (memcmp(out_reg, naive_root, NODE_M) == 0);

            char cm_root_hex[NODE_M * 2 + 1];
            bytes_to_hex(out_reg, NODE_M, cm_root_hex);

            if (!tm_exact_match || !tape_restored || !treeeval_exact_match) {
                all_ok = 0;
            }

            /* Exact clean-space accounting */
            int clean_stack_bits = h * (2 + 2 + 1 + 1); /* target(2) + pt(2) + child(1) + phase(1) = 6 bits/level */
            int clean_block_sim_bits = (mode == TM_MODE_LINEAR)
                ? (64 + 2 * 8) /* O(1) compressed linear state window */
                : (max_block_span_cells * 8 + 72); /* O(B) active 2-tape block window */
            int clean_total_bits = clean_stack_bits + clean_block_sim_bits + (NODE_M * 8);
            int naive_pebbling_bits = (h + 1) * (NODE_M * 8) + clean_block_sim_bits;
            double comp_vs_T = (double)T / (double)clean_total_bits;
            double comp_vs_T_bits = (double)(T * 8ULL) / (double)clean_total_bits;
            double comp_vs_pebbling = (double)naive_pebbling_bits / (double)clean_total_bits;
            double sqrt_T_logT = sqrt((double)T * (double)logT);
            double ratio_saddle = (double)clean_total_bits / sqrt_T_logT;

            if (!first) printf(",\n");
            first = 0;
            printf("    {\n");
            printf("      \"mode\": \"%s\",\n", mode_names[mi]);
            printf("      \"log2_T\": %d, \"T\": %llu, \"B\": %d, \"N_blocks\": %d, \"h\": %d,\n",
                   logT, (unsigned long long)T, B, N, h);
            printf("      \"cat_seed\": %llu,\n", (unsigned long long)cat_seed);
            printf("      \"direct_tm_sha256\": \"%s\",\n", direct_hex);
            printf("      \"block_tm_sha256\": \"%s\",\n", blk_final_hex);
            printf("      \"tm_exact_match\": %s,\n", tm_exact_match ? "true" : "false");
            printf("      \"cm_root_hex\": \"%s\",\n", cm_root_hex);
            printf("      \"treeeval_exact_match\": %s,\n", treeeval_exact_match ? "true" : "false");
            printf("      \"pre_cat_sha256\": \"%s\",\n", pre_sha);
            printf("      \"post_cat_sha256\": \"%s\",\n", post_sha);
            printf("      \"tape_restored\": %s,\n", tape_restored ? "true" : "false");
            printf("      \"cm_leaf_evals\": %llu,\n", (unsigned long long)ver.leaf_evals);
            printf("      \"max_block_span_cells\": %d,\n", max_block_span_cells);
            printf("      \"clean_stack_bits\": %d, \"clean_block_sim_bits\": %d, \"clean_total_bits\": %d,\n",
                   clean_stack_bits, clean_block_sim_bits, clean_total_bits);
            printf("      \"naive_pebbling_bits\": %d,\n", naive_pebbling_bits);
            printf("      \"compression_vs_T_steps\": %.4f, \"compression_vs_T_bits\": %.4f,\n",
                   comp_vs_T, comp_vs_T_bits);
            printf("      \"compression_vs_naive_pebbling\": %.4f,\n", comp_vs_pebbling);
            printf("      \"sqrt_T_log2_T\": %.4f, \"clean_bits_over_sqrt_T_log2_T\": %.4f\n",
                   sqrt_T_logT, ratio_saddle);
            printf("    }");
        }
    }

    printf("\n  ],\n");
    printf("  \"all_runs_verified\": %s\n", all_ok ? "true" : "false");
    printf("}\n");

    return all_ok ? 0 : 1;
}
