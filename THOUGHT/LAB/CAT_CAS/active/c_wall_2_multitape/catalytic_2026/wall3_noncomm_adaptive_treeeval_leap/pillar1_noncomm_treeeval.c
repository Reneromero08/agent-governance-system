/*
 * pillar1_noncomm_treeeval.c
 * C-Wall 3 Moonshot Leap - Pillar 1:
 * Non-Commutative Catalytic TreeEval Engine:
 *   (a) Ben-Or-Cleve (1992) 3x3 unit-upper-triangular UT_3(GF(2^8)^W)
 *       elementary-matrix commutator catalytic TreeEval (b = 8..128, h = 2..6)
 *   (b) Barrington A_5 and SL_2(GF(2^8)) non-commutative commutator catalytic
 *       TreeEval (b = 8..128, h = 2..6)
 *
 * Includes FIPS 180-4 SHA-256 catalytic tape verification and mandatory
 * kill controls (--kill-corrupt-tape => rc=2, --kill-skip-uncompute => rc=3).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* FIPS 180-4 SHA-256                                                        */
/* ========================================================================= */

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
    uint32_t a, b, c, d, e, f, g, h;
    int i;
    for (i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = ctx->state[0]; b = ctx->state[1]; c = ctx->state[2]; d = ctx->state[3];
    e = ctx->state[4]; f = ctx->state[5]; g = ctx->state[6]; h = ctx->state[7];
    for (i = 0; i < 64; ++i) {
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
    ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
    ctx->bitlen = 0;
    ctx->datalen = 0;
}

static void sha256_update(sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    size_t i;
    for (i = 0; i < len; ++i) {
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
        while (i < 64) ctx->data[i++] = 0;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0;
    for (i = 0; i < 8; ++i) {
        ctx->data[63 - i] = (uint8_t)((ctx->bitlen >> (i * 8)) & 0xFFU);
    }
    sha256_transform(ctx, ctx->data);
    for (i = 0; i < 8; ++i) {
        hash[i * 4]     = (uint8_t)((ctx->state[i] >> 24) & 0xFFU);
        hash[i * 4 + 1] = (uint8_t)((ctx->state[i] >> 16) & 0xFFU);
        hash[i * 4 + 2] = (uint8_t)((ctx->state[i] >> 8) & 0xFFU);
        hash[i * 4 + 3] = (uint8_t)(ctx->state[i] & 0xFFU);
    }
}

static void sha256_bytes_hex(const uint8_t *buf, size_t len, char out_hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    sha256_ctx_t ctx;
    uint8_t digest[32];
    int i;
    sha256_init(&ctx);
    sha256_update(&ctx, buf, len);
    sha256_final(&ctx, digest);
    for (i = 0; i < 32; ++i) {
        out_hex[i * 2]     = HEX[(digest[i] >> 4) & 0xFU];
        out_hex[i * 2 + 1] = HEX[digest[i] & 0xFU];
    }
    out_hex[64] = '\0';
}

/* ========================================================================= */
/* SplitMix64 PRNG                                                           */
/* ========================================================================= */

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_opaque_tape(uint8_t *tape, size_t len, uint64_t seed) {
    uint64_t st = seed;
    size_t i = 0;
    while (i < len) {
        uint64_t v = splitmix64_next(&st);
        int j;
        for (j = 0; j < 8 && i < len; ++j, ++i) {
            tape[i] = (uint8_t)((v >> (j * 8)) & 0xFFU);
        }
    }
}

/* ========================================================================= */
/* GF(2^8) Arithmetic (AES polynomial x^8 + x^4 + x^3 + x + 1, 0x11b)        */
/* ========================================================================= */

static uint8_t GF_MUL_TBL[256][256];
static uint8_t GF_INV_TBL[256];

static uint8_t gf256_mul_slow(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    int i;
    for (i = 0; i < 8; ++i) {
        if (b & 1U) r ^= a;
        uint8_t hi = (uint8_t)(a & 0x80U);
        a = (uint8_t)(a << 1);
        if (hi) a ^= 0x1bU;
        b >>= 1;
    }
    return r;
}

static void gf256_init(void) {
    int a, b;
    for (a = 0; a < 256; ++a) {
        for (b = 0; b < 256; ++b) {
            GF_MUL_TBL[a][b] = gf256_mul_slow((uint8_t)a, (uint8_t)b);
        }
    }
    GF_INV_TBL[0] = 0;
    for (a = 1; a < 256; ++a) {
        uint8_t r = 1, base = (uint8_t)a;
        int e = 254;
        while (e > 0) {
            if (e & 1) r = GF_MUL_TBL[r][base];
            base = GF_MUL_TBL[base][base];
            e >>= 1;
        }
        GF_INV_TBL[a] = r;
    }
}

/* ========================================================================= */
/* Mechanism 1A: Ben-Or-Cleve UT_3(GF(2^8)^W) Catalytic TreeEval             */
/* ========================================================================= */

#define MAX_LANES 16   /* up to b = 128 bits (16 x 8-bit GF(2^8) lanes) */
#define MAX_NODES 128  /* full binary tree up to h = 6 has 2^7 - 1 = 127 nodes */

typedef struct {
    int height;
    int lanes; /* W = b / 8 */
    int num_nodes;
    /* Leaf values: leaf[node][lane] */
    uint8_t leaf[MAX_NODES][MAX_LANES];
    /* Internal bilinear/quadratic map: f_v(xL, xR) = alpha*xL*xR ^ beta*xL ^ gamma*xR ^ delta */
    uint8_t alpha[MAX_NODES][MAX_LANES]; /* nonzero in GF(2^8) for full bilinear */
    uint8_t beta[MAX_NODES][MAX_LANES];
    uint8_t gamma[MAX_NODES][MAX_LANES];
    uint8_t delta[MAX_NODES][MAX_LANES];
    int pure_bilinear; /* if 1, beta=gamma=0 so exact 4^h commutators */
} boc_tree_t;

static void boc_tree_init(boc_tree_t *t, int height, int b_bits, int pure_bilinear, uint64_t seed) {
    uint64_t st = seed;
    int n, w;
    t->height = height;
    t->lanes = b_bits / 8;
    t->num_nodes = (1 << (height + 1)) - 1;
    t->pure_bilinear = pure_bilinear;
    for (n = 0; n < t->num_nodes; ++n) {
        for (w = 0; w < t->lanes; ++w) {
            uint64_t r = splitmix64_next(&st);
            t->leaf[n][w]  = (uint8_t)(r & 0xFFU);
            /* Ensure invertible alpha, beta, gamma in GF(2^8)^* when active */
            uint8_t a = (uint8_t)((r >> 8) & 0xFFU);
            t->alpha[n][w] = (a == 0) ? 1U : a;
            if (pure_bilinear) {
                t->beta[n][w]  = 0;
                t->gamma[n][w] = 0;
            } else {
                uint8_t bt = (uint8_t)((r >> 16) & 0xFFU);
                uint8_t gm = (uint8_t)((r >> 24) & 0xFFU);
                t->beta[n][w]  = (bt == 0) ? 1U : bt;
                t->gamma[n][w] = (gm == 0) ? 1U : gm;
            }
            t->delta[n][w] = (uint8_t)((r >> 32) & 0xFFU);
        }
    }
}

static void boc_eval_naive(const boc_tree_t *t, int node, int depth, uint8_t out[MAX_LANES]) {
    int w;
    if (depth == t->height) {
        for (w = 0; w < t->lanes; ++w) out[w] = t->leaf[node][w];
        return;
    }
    uint8_t xl[MAX_LANES], xr[MAX_LANES];
    boc_eval_naive(t, 2 * node + 1, depth + 1, xl);
    boc_eval_naive(t, 2 * node + 2, depth + 1, xr);
    for (w = 0; w < t->lanes; ++w) {
        uint8_t prod = GF_MUL_TBL[xl[w]][xr[w]];
        uint8_t v = GF_MUL_TBL[t->alpha[node][w]][prod];
        if (!t->pure_bilinear) {
            v ^= GF_MUL_TBL[t->beta[node][w]][xl[w]];
            v ^= GF_MUL_TBL[t->gamma[node][w]][xr[w]];
        }
        v ^= t->delta[node][w];
        out[w] = v;
    }
}

typedef struct {
    uint64_t leaf_evals;
    uint64_t commutator_ops;
    int max_depth;
} boc_stats_t;

/*
 * Catalytic register file: reg[0..2][0..lanes-1] lives directly inside opaque tape.
 * Invariant: boc_eval_add(node, depth, dst, src) adds val(node) * reg[src] into reg[dst]
 * lane-wise in GF(2^8), restoring reg[tmp] and reg[src] to their exact pre-call values.
 * Clean stack state per level: (phase: 3 bits, reg_perm: 3 bits) = 6 bits/level (O(1), independent of b!).
 */
static void boc_eval_add(const boc_tree_t *t, int node, int depth,
                         int dst, int src, uint8_t *reg[3], boc_stats_t *st) {
    int w;
    if (depth > st->max_depth) st->max_depth = depth;
    if (depth == t->height) {
        st->leaf_evals++;
        for (w = 0; w < t->lanes; ++w) {
            reg[dst][w] ^= GF_MUL_TBL[t->leaf[node][w]][reg[src][w]];
        }
        return;
    }
    int tmp = 3 - dst - src;
    int left = 2 * node + 1;
    int right = 2 * node + 2;

    /* 1. Constant term: reg[dst] ^= delta * reg[src] */
    for (w = 0; w < t->lanes; ++w) {
        reg[dst][w] ^= GF_MUL_TBL[t->delta[node][w]][reg[src][w]];
    }

    /* 2. Optional linear terms (in-place invertible scaling of reg[src], zero stack coeff!) */
    if (!t->pure_bilinear) {
        for (w = 0; w < t->lanes; ++w) reg[src][w] = GF_MUL_TBL[reg[src][w]][t->beta[node][w]];
        boc_eval_add(t, left, depth + 1, dst, src, reg, st);
        for (w = 0; w < t->lanes; ++w) reg[src][w] = GF_MUL_TBL[reg[src][w]][GF_INV_TBL[t->beta[node][w]]];

        for (w = 0; w < t->lanes; ++w) reg[src][w] = GF_MUL_TBL[reg[src][w]][t->gamma[node][w]];
        boc_eval_add(t, right, depth + 1, dst, src, reg, st);
        for (w = 0; w < t->lanes; ++w) reg[src][w] = GF_MUL_TBL[reg[src][w]][GF_INV_TBL[t->gamma[node][w]]];
    }

    /* 3. Bilinear commutator term: [E_{dst,tmp}(x_L), E_{tmp,src}(x_R)] on alpha * reg[src] */
    st->commutator_ops++;
    for (w = 0; w < t->lanes; ++w) reg[src][w] = GF_MUL_TBL[reg[src][w]][t->alpha[node][w]];

    boc_eval_add(t, right, depth + 1, tmp, src, reg, st);
    boc_eval_add(t, left,  depth + 1, dst, tmp, reg, st);
    boc_eval_add(t, right, depth + 1, tmp, src, reg, st);
    boc_eval_add(t, left,  depth + 1, dst, tmp, reg, st);

    for (w = 0; w < t->lanes; ++w) reg[src][w] = GF_MUL_TBL[reg[src][w]][GF_INV_TBL[t->alpha[node][w]]];
}

static int run_boc_case(int height, int b_bits, int pure_bilinear, uint64_t seed,
                        int kill_corrupt_tape, int kill_skip_uncompute,
                        int *exact_match, int *sha_match,
                        uint64_t *leaf_evals, uint64_t *comm_ops,
                        char sha_before[65], char sha_after[65]) {
    boc_tree_t tree;
    boc_tree_init(&tree, height, b_bits, pure_bilinear, seed);

    uint8_t naive_out[MAX_LANES];
    boc_eval_naive(&tree, 0, 0, naive_out);

    /* Opaque catalytic tape: 3 registers of b/8 bytes + 64 bytes opaque guard padding */
    int lanes = b_bits / 8;
    size_t tape_len = (size_t)(3 * lanes + 64);
    uint8_t tape[3 * MAX_LANES + 64];
    fill_opaque_tape(tape, tape_len, seed ^ 0xCAFEBABE12345678ULL);

    sha256_bytes_hex(tape, tape_len, sha_before);

    uint8_t *reg[3];
    reg[0] = tape;
    reg[1] = tape + lanes;
    reg[2] = tape + 2 * lanes;

    /* Cleanly ensure reg[1] lanes are nonzero via reversible 1-bit mask (restored after!) */
    uint8_t zero_mask[MAX_LANES];
    uint8_t saved_r0[MAX_LANES];
    int w;
    for (w = 0; w < lanes; ++w) {
        zero_mask[w] = (reg[1][w] == 0) ? 1U : 0U;
        reg[1][w] ^= zero_mask[w];
        saved_r0[w] = reg[0][w];
    }

    boc_stats_t st;
    memset(&st, 0, sizeof(st));

    /* Forward catalytic pass: reg[0] ^= val(root) * reg[1] */
    boc_eval_add(&tree, 0, 0, 0, 1, reg, &st);

    /* Extract clean output */
    uint8_t cat_out[MAX_LANES];
    for (w = 0; w < lanes; ++w) {
        uint8_t diff = (uint8_t)(reg[0][w] ^ saved_r0[w]);
        cat_out[w] = GF_MUL_TBL[diff][GF_INV_TBL[reg[1][w]]];
    }

    /* Inverse uncompute pass (self-inverse in char 2) to restore reg[0] */
    if (!kill_skip_uncompute) {
        boc_eval_add(&tree, 0, 0, 0, 1, reg, &st);
    }

    /* Restore zero_mask on reg[1] */
    for (w = 0; w < lanes; ++w) {
        reg[1][w] ^= zero_mask[w];
    }

    if (kill_corrupt_tape) {
        tape[tape_len - 1] ^= 0x01U;
    }

    sha256_bytes_hex(tape, tape_len, sha_after);

    *exact_match = (memcmp(naive_out, cat_out, (size_t)lanes) == 0) ? 1 : 0;
    *sha_match = (strcmp(sha_before, sha_after) == 0) ? 1 : 0;
    *leaf_evals = st.leaf_evals;
    *comm_ops = st.commutator_ops;

    if (kill_corrupt_tape && !(*sha_match)) return 2;
    if (kill_skip_uncompute && !(*sha_match)) return 3;
    return (*exact_match && *sha_match) ? 0 : 1;
}

/* ========================================================================= */
/* Mechanism 1B: Barrington A_5 & SL_2(GF(2^8)) Catalytic TreeEval           */
/* ========================================================================= */

/* Verified A_5 5-cycle commutator: [G1 C G1^-1, G2 C G2^-1] = C */
typedef struct { uint8_t p[5]; } a5_t;

static const a5_t A5_C     = {{1, 2, 3, 4, 0}};
static const a5_t A5_C_INV = {{4, 0, 1, 2, 3}};
static const a5_t A5_G1    = {{0, 2, 1, 4, 3}};
static const a5_t A5_G1_INV= {{0, 2, 1, 4, 3}};
static const a5_t A5_G2    = {{0, 1, 4, 2, 3}};
static const a5_t A5_G2_INV= {{0, 1, 3, 4, 2}};

static a5_t a5_mul(a5_t x, a5_t y) {
    a5_t r;
    int i;
    for (i = 0; i < 5; ++i) r.p[i] = x.p[y.p[i]];
    return r;
}

static int a5_eq(a5_t x, a5_t y) {
    return memcmp(x.p, y.p, 5) == 0;
}

/* Verified SL_2(GF(2^8)) commutator: [G1 C G1^-1, G2 C G2^-1] = C */
typedef struct { uint8_t m[4]; } sl2_t; /* {a, b, c, d} with ad ^ bc = 1 */

static const sl2_t SL2_C     = {{0, 1, 1, 188}};
static const sl2_t SL2_C_INV = {{188, 1, 1, 0}};
static const sl2_t SL2_G1    = {{0, 1, 1, 1}};
static const sl2_t SL2_G1_INV= {{1, 1, 1, 0}};
static const sl2_t SL2_G2    = {{0, 188, 189, 1}};
static const sl2_t SL2_G2_INV= {{1, 188, 189, 0}};

static sl2_t sl2_mul(sl2_t x, sl2_t y) {
    sl2_t r;
    r.m[0] = (uint8_t)(GF_MUL_TBL[x.m[0]][y.m[0]] ^ GF_MUL_TBL[x.m[1]][y.m[2]]);
    r.m[1] = (uint8_t)(GF_MUL_TBL[x.m[0]][y.m[1]] ^ GF_MUL_TBL[x.m[1]][y.m[3]]);
    r.m[2] = (uint8_t)(GF_MUL_TBL[x.m[2]][y.m[0]] ^ GF_MUL_TBL[x.m[3]][y.m[2]]);
    r.m[3] = (uint8_t)(GF_MUL_TBL[x.m[2]][y.m[1]] ^ GF_MUL_TBL[x.m[3]][y.m[3]]);
    return r;
}

static int sl2_eq(sl2_t x, sl2_t y) {
    return memcmp(x.m, y.m, 4) == 0;
}

/* Bit-sliced b-bit Boolean TreeEval (gates: 0=AND, 1=NAND) */
typedef struct {
    int height;
    int b_bits;
    int num_nodes;
    uint8_t leaf_bits[MAX_NODES][16]; /* packed bytes */
    uint8_t gate_is_nand[MAX_NODES][16]; /* 1 = NAND, 0 = AND per bit */
} bool_tree_t;

static void bool_tree_init(bool_tree_t *t, int height, int b_bits, uint64_t seed) {
    uint64_t st = seed;
    int n, byte_idx;
    int nbytes = b_bits / 8;
    t->height = height;
    t->b_bits = b_bits;
    t->num_nodes = (1 << (height + 1)) - 1;
    for (n = 0; n < t->num_nodes; ++n) {
        for (byte_idx = 0; byte_idx < nbytes; ++byte_idx) {
            uint64_t r = splitmix64_next(&st);
            t->leaf_bits[n][byte_idx] = (uint8_t)(r & 0xFFU);
            /* Mix NAND and AND so root bits are non-degenerate */
            t->gate_is_nand[n][byte_idx] = (uint8_t)((r >> 8) & 0xFFU);
        }
    }
}

static int get_bit(const uint8_t bytes[16], int bit_idx) {
    return (bytes[bit_idx >> 3] >> (bit_idx & 7)) & 1;
}

static int bool_eval_naive_bit(const bool_tree_t *t, int node, int depth, int bit_idx) {
    if (depth == t->height) {
        return get_bit(t->leaf_bits[node], bit_idx);
    }
    int xl = bool_eval_naive_bit(t, 2 * node + 1, depth + 1, bit_idx);
    int xr = bool_eval_naive_bit(t, 2 * node + 2, depth + 1, bit_idx);
    int is_nand = get_bit(t->gate_is_nand[node], bit_idx);
    int v = xl & xr;
    return is_nand ? (1 - v) : v;
}

/* A_5 Barrington evaluator: P <- P * C^(dir * val(node)) */
static void a5_eval_bit(const bool_tree_t *t, int node, int depth, int bit_idx,
                        int dir, a5_t *P, uint64_t *leaf_evals) {
    if (depth == t->height) {
        (*leaf_evals)++;
        if (get_bit(t->leaf_bits[node], bit_idx)) {
            *P = a5_mul(*P, (dir > 0) ? A5_C : A5_C_INV);
        }
        return;
    }
    int is_nand = get_bit(t->gate_is_nand[node], bit_idx);
    int eff_dir = dir;
    if (is_nand) {
        *P = a5_mul(*P, (dir > 0) ? A5_C : A5_C_INV);
        eff_dir = -dir;
    }
    int left = 2 * node + 1;
    int right = 2 * node + 2;
    if (eff_dir > 0) {
        /* [A, B] = A B A^-1 B^-1 */
        *P = a5_mul(*P, A5_G1); a5_eval_bit(t, left,  depth + 1, bit_idx, +1, P, leaf_evals); *P = a5_mul(*P, A5_G1_INV);
        *P = a5_mul(*P, A5_G2); a5_eval_bit(t, right, depth + 1, bit_idx, +1, P, leaf_evals); *P = a5_mul(*P, A5_G2_INV);
        *P = a5_mul(*P, A5_G1); a5_eval_bit(t, left,  depth + 1, bit_idx, -1, P, leaf_evals); *P = a5_mul(*P, A5_G1_INV);
        *P = a5_mul(*P, A5_G2); a5_eval_bit(t, right, depth + 1, bit_idx, -1, P, leaf_evals); *P = a5_mul(*P, A5_G2_INV);
    } else {
        /* [B, A] = B A B^-1 A^-1 */
        *P = a5_mul(*P, A5_G2); a5_eval_bit(t, right, depth + 1, bit_idx, +1, P, leaf_evals); *P = a5_mul(*P, A5_G2_INV);
        *P = a5_mul(*P, A5_G1); a5_eval_bit(t, left,  depth + 1, bit_idx, +1, P, leaf_evals); *P = a5_mul(*P, A5_G1_INV);
        *P = a5_mul(*P, A5_G2); a5_eval_bit(t, right, depth + 1, bit_idx, -1, P, leaf_evals); *P = a5_mul(*P, A5_G2_INV);
        *P = a5_mul(*P, A5_G1); a5_eval_bit(t, left,  depth + 1, bit_idx, -1, P, leaf_evals); *P = a5_mul(*P, A5_G1_INV);
    }
}

/* SL_2(GF(2^8)) Barrington evaluator: P <- P * C^(dir * val(node)) */
static void sl2_eval_bit(const bool_tree_t *t, int node, int depth, int bit_idx,
                         int dir, sl2_t *P, uint64_t *leaf_evals) {
    if (depth == t->height) {
        (*leaf_evals)++;
        if (get_bit(t->leaf_bits[node], bit_idx)) {
            *P = sl2_mul(*P, (dir > 0) ? SL2_C : SL2_C_INV);
        }
        return;
    }
    int is_nand = get_bit(t->gate_is_nand[node], bit_idx);
    int eff_dir = dir;
    if (is_nand) {
        *P = sl2_mul(*P, (dir > 0) ? SL2_C : SL2_C_INV);
        eff_dir = -dir;
    }
    int left = 2 * node + 1;
    int right = 2 * node + 2;
    if (eff_dir > 0) {
        *P = sl2_mul(*P, SL2_G1); sl2_eval_bit(t, left,  depth + 1, bit_idx, +1, P, leaf_evals); *P = sl2_mul(*P, SL2_G1_INV);
        *P = sl2_mul(*P, SL2_G2); sl2_eval_bit(t, right, depth + 1, bit_idx, +1, P, leaf_evals); *P = sl2_mul(*P, SL2_G2_INV);
        *P = sl2_mul(*P, SL2_G1); sl2_eval_bit(t, left,  depth + 1, bit_idx, -1, P, leaf_evals); *P = sl2_mul(*P, SL2_G1_INV);
        *P = sl2_mul(*P, SL2_G2); sl2_eval_bit(t, right, depth + 1, bit_idx, -1, P, leaf_evals); *P = sl2_mul(*P, SL2_G2_INV);
    } else {
        *P = sl2_mul(*P, SL2_G2); sl2_eval_bit(t, right, depth + 1, bit_idx, +1, P, leaf_evals); *P = sl2_mul(*P, SL2_G2_INV);
        *P = sl2_mul(*P, SL2_G1); sl2_eval_bit(t, left,  depth + 1, bit_idx, +1, P, leaf_evals); *P = sl2_mul(*P, SL2_G1_INV);
        *P = sl2_mul(*P, SL2_G2); sl2_eval_bit(t, right, depth + 1, bit_idx, -1, P, leaf_evals); *P = sl2_mul(*P, SL2_G2_INV);
        *P = sl2_mul(*P, SL2_G1); sl2_eval_bit(t, left,  depth + 1, bit_idx, -1, P, leaf_evals); *P = sl2_mul(*P, SL2_G1_INV);
    }
}

/* Generate an opaque A_5 element from a SplitMix64 seed */
static a5_t opaque_a5_from_seed(uint64_t *st) {
    a5_t p = {{0, 1, 2, 3, 4}};
    /* Apply random even swaps (3-cycles) */
    int k;
    for (k = 0; k < 12; ++k) {
        uint64_t r = splitmix64_next(st);
        int i = (int)(r % 5U);
        int j = (int)((r / 5U) % 4U);
        if (j >= i) j++;
        int m = (int)((r / 20U) % 3U);
        int idx[3] = {i, j, 0};
        int c, cnt = 0;
        for (c = 0; c < 5; ++c) {
            if (c != i && c != j) {
                if (cnt == m) { idx[2] = c; break; }
                cnt++;
            }
        }
        uint8_t tmp = p.p[idx[0]];
        p.p[idx[0]] = p.p[idx[1]];
        p.p[idx[1]] = p.p[idx[2]];
        p.p[idx[2]] = tmp;
    }
    return p;
}

/* Generate an opaque SL_2(GF(2^8)) element from a SplitMix64 seed */
static sl2_t opaque_sl2_from_seed(uint64_t *st) {
    sl2_t M;
    for (;;) {
        uint64_t r = splitmix64_next(st);
        uint8_t a = (uint8_t)(r & 0xFFU);
        uint8_t b = (uint8_t)((r >> 8) & 0xFFU);
        uint8_t c = (uint8_t)((r >> 16) & 0xFFU);
        if (a != 0) {
            uint8_t d = GF_MUL_TBL[(uint8_t)(1U ^ GF_MUL_TBL[b][c])][GF_INV_TBL[a]];
            M.m[0] = a; M.m[1] = b; M.m[2] = c; M.m[3] = d;
            return M;
        }
    }
}

static int run_barrington_case(int height, int b_bits, int use_sl2, uint64_t seed,
                               int kill_corrupt_tape, int kill_skip_uncompute,
                               int *exact_match, int *sha_match,
                               uint64_t *total_leaf_evals,
                               char sha_before[65], char sha_after[65]) {
    bool_tree_t tree;
    bool_tree_init(&tree, height, b_bits, seed);

    uint64_t st = seed ^ 0x13579BDF2468ACE0ULL;
    /* Opaque catalytic tape: b_bits registers (5 bytes each for A5, 4 bytes each for SL2) + 64B guard */
    size_t elem_sz = use_sl2 ? 4U : 5U;
    size_t tape_len = (size_t)b_bits * elem_sz + 64U;
    uint8_t tape[128 * 5 + 64];
    int bit_idx;

    for (bit_idx = 0; bit_idx < b_bits; ++bit_idx) {
        if (use_sl2) {
            sl2_t M = opaque_sl2_from_seed(&st);
            memcpy(tape + (size_t)bit_idx * 4U, M.m, 4U);
        } else {
            a5_t P = opaque_a5_from_seed(&st);
            memcpy(tape + (size_t)bit_idx * 5U, P.p, 5U);
        }
    }
    fill_opaque_tape(tape + (size_t)b_bits * elem_sz, 64U, st);

    sha256_bytes_hex(tape, tape_len, sha_before);

    int all_bits_match = 1;
    uint64_t leaf_evals = 0;

    for (bit_idx = 0; bit_idx < b_bits; ++bit_idx) {
        int naive_b = bool_eval_naive_bit(&tree, 0, 0, bit_idx);
        int cat_b = 0;
        if (use_sl2) {
            sl2_t P0, P;
            memcpy(P0.m, tape + (size_t)bit_idx * 4U, 4U);
            P = P0;
            sl2_eval_bit(&tree, 0, 0, bit_idx, +1, &P, &leaf_evals);
            cat_b = sl2_eq(P, P0) ? 0 : 1;
            if (!kill_skip_uncompute) {
                sl2_eval_bit(&tree, 0, 0, bit_idx, -1, &P, &leaf_evals);
            }
            memcpy(tape + (size_t)bit_idx * 4U, P.m, 4U);
        } else {
            a5_t P0, P;
            memcpy(P0.p, tape + (size_t)bit_idx * 5U, 5U);
            P = P0;
            a5_eval_bit(&tree, 0, 0, bit_idx, +1, &P, &leaf_evals);
            cat_b = a5_eq(P, P0) ? 0 : 1;
            if (!kill_skip_uncompute) {
                a5_eval_bit(&tree, 0, 0, bit_idx, -1, &P, &leaf_evals);
            }
            memcpy(tape + (size_t)bit_idx * 5U, P.p, 5U);
        }
        if (cat_b != naive_b) all_bits_match = 0;
    }

    if (kill_corrupt_tape) {
        tape[tape_len - 1] ^= 0x01U;
    }

    sha256_bytes_hex(tape, tape_len, sha_after);
    *exact_match = all_bits_match;
    *sha_match = (strcmp(sha_before, sha_after) == 0) ? 1 : 0;
    *total_leaf_evals = leaf_evals;

    if (kill_corrupt_tape && !(*sha_match)) return 2;
    if (kill_skip_uncompute && !(*sha_match)) return 3;
    return (*exact_match && *sha_match) ? 0 : 1;
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip = 0;
    int i;
    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt = 1;
        else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip = 1;
    }

    gf256_init();

    if (kill_corrupt || kill_skip) {
        int exact_m = 0, sha_m = 0;
        uint64_t le = 0, co = 0;
        char sb[65], sa[65];
        int rc = run_boc_case(4, 32, 1, 0x202612170001ULL, kill_corrupt, kill_skip,
                              &exact_m, &sha_m, &le, &co, sb, sa);
        printf("{\"kill_mode\":\"%s\",\"sha_before\":\"%s\",\"sha_after\":\"%s\",\"sha_match\":%d,\"rc\":%d}\n",
               kill_corrupt ? "kill-corrupt-tape" : "kill-skip-uncompute",
               sb, sa, sha_m, rc);
        return rc;
    }

    int heights[] = {2, 3, 4, 5, 6};
    int b_vals[]  = {8, 16, 32, 64, 128};
    int nh = 5, nb = 5;
    int hi, bi;

    printf("{\n");
    printf("  \"engine\": \"pillar1_noncomm_treeeval\",\n");

    /* 1A: Ben-Or-Cleve UT_3(GF(2^8)^W) pure bilinear (4^h) & full quadratic (6^h) */
    printf("  \"ben_or_cleve_ut3\": [\n");
    int first = 1;
    for (hi = 0; hi < nh; ++hi) {
        int h = heights[hi];
        for (bi = 0; bi < nb; ++bi) {
            int b = b_vals[bi];
            int exact_m = 0, sha_m = 0;
            uint64_t le = 0, co = 0;
            char sb[65], sa[65];
            uint64_t seed = 0x100000ULL + (uint64_t)h * 1000ULL + (uint64_t)b;
            int rc = run_boc_case(h, b, 1, seed, 0, 0, &exact_m, &sha_m, &le, &co, sb, sa);
            if (rc != 0) return rc;
            /* Clean stack bits = 6*h (3 bits phase + 3 bits reg_perm, ZERO h*log(b)) + b output + b/8 zero_mask */
            int clean_stack_bits = 6 * h;
            int cat_reg_bits = 3 * b;
            if (!first) printf(",\n");
            first = 0;
            printf("    {\"mode\":\"pure_bilinear\",\"h\":%d,\"b\":%d,\"exact_match\":%d,\"sha_match\":%d,"
                   "\"leaf_evals_2pass\":%llu,\"leaf_evals_1pass\":%llu,\"commutator_ops_1pass\":%llu,"
                   "\"clean_stack_bits\":%d,\"catalytic_reg_bits\":%d,\"sha_before\":\"%s\",\"sha_after\":\"%s\"}",
                   h, b, exact_m, sha_m,
                   (unsigned long long)le, (unsigned long long)(le / 2ULL),
                   (unsigned long long)(co / 2ULL),
                   clean_stack_bits, cat_reg_bits, sb, sa);
        }
    }
    /* Also verify full quadratic (beta, gamma != 0 => 6^h) for h = 2..5, b = 8..128 */
    for (hi = 0; hi < 4; ++hi) {
        int h = heights[hi];
        for (bi = 0; bi < nb; ++bi) {
            int b = b_vals[bi];
            int exact_m = 0, sha_m = 0;
            uint64_t le = 0, co = 0;
            char sb[65], sa[65];
            uint64_t seed = 0x200000ULL + (uint64_t)h * 1000ULL + (uint64_t)b;
            int rc = run_boc_case(h, b, 0, seed, 0, 0, &exact_m, &sha_m, &le, &co, sb, sa);
            if (rc != 0) return rc;
            int clean_stack_bits = 6 * h;
            int cat_reg_bits = 3 * b;
            printf(",\n    {\"mode\":\"full_quadratic\",\"h\":%d,\"b\":%d,\"exact_match\":%d,\"sha_match\":%d,"
                   "\"leaf_evals_2pass\":%llu,\"leaf_evals_1pass\":%llu,\"commutator_ops_1pass\":%llu,"
                   "\"clean_stack_bits\":%d,\"catalytic_reg_bits\":%d,\"sha_before\":\"%s\",\"sha_after\":\"%s\"}",
                   h, b, exact_m, sha_m,
                   (unsigned long long)le, (unsigned long long)(le / 2ULL),
                   (unsigned long long)(co / 2ULL),
                   clean_stack_bits, cat_reg_bits, sb, sa);
        }
    }
    printf("\n  ],\n");

    /* 1B: Barrington A_5 and SL_2(GF(2^8)) across h = 2..6, b = 8..128 */
    printf("  \"barrington_noncomm\": [\n");
    first = 1;
    int use_sl2;
    for (use_sl2 = 0; use_sl2 <= 1; ++use_sl2) {
        for (hi = 0; hi < nh; ++hi) {
            int h = heights[hi];
            for (bi = 0; bi < nb; ++bi) {
                int b = b_vals[bi];
                int exact_m = 0, sha_m = 0;
                uint64_t le = 0;
                char sb[65], sa[65];
                uint64_t seed = (use_sl2 ? 0x400000ULL : 0x300000ULL) + (uint64_t)h * 1000ULL + (uint64_t)b;
                int rc = run_barrington_case(h, b, use_sl2, seed, 0, 0, &exact_m, &sha_m, &le, sb, sa);
                if (rc != 0) return rc;
                /* Clean stack bits = 3*h (1 bit dir + 2 bits commutator phase, ZERO h*log(b)) */
                int clean_stack_bits = 3 * h;
                int cat_reg_bits_per_bit = use_sl2 ? 24 : 6; /* log2(|SL2(GF(2^8))|) ~ 24, log2(60) = 6 */
                if (!first) printf(",\n");
                first = 0;
                printf("    {\"group\":\"%s\",\"h\":%d,\"b\":%d,\"exact_match\":%d,\"sha_match\":%d,"
                       "\"leaf_evals_2pass\":%llu,\"leaf_evals_per_bit_1pass\":%llu,"
                       "\"clean_stack_bits\":%d,\"catalytic_bits_per_lane\":%d,\"sha_before\":\"%s\",\"sha_after\":\"%s\"}",
                       use_sl2 ? "SL2_GF256" : "A5",
                       h, b, exact_m, sha_m,
                       (unsigned long long)le,
                       (unsigned long long)(le / (2ULL * (uint64_t)b)),
                       clean_stack_bits, cat_reg_bits_per_bit, sb, sa);
            }
        }
    }
    printf("\n  ],\n");

    /* Export one reference tape hex vector for independent Python hashlib.sha256 cross-check */
    {
        uint8_t ref_tape[3 * 8 + 64];
        char ref_sha[65];
        fill_opaque_tape(ref_tape, sizeof(ref_tape), (0x100000ULL + 4064ULL) ^ 0xCAFEBABE12345678ULL);
        sha256_bytes_hex(ref_tape, sizeof(ref_tape), ref_sha);
        printf("  \"sha256_crosscheck_ref\": {\"seed_u64\":%llu,\"len\":%zu,\"sha256\":\"%s\"}\n",
               (unsigned long long)((0x100000ULL + 4064ULL) ^ 0xCAFEBABE12345678ULL),
               sizeof(ref_tape), ref_sha);
    }

    printf("}\n");
    return 0;
}
