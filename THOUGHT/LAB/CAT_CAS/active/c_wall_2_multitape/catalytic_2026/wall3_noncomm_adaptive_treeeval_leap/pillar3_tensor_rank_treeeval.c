/*
 * pillar3_tensor_rank_treeeval.c
 * C-Wall 3 Moonshot Leap - Pillar 3:
 * Bilinear / Tensor-Rank (Strassen-Style) Sub-Multiplicative TreeEval Composition.
 *
 * Implements bit-exact 2x2 matrix TreeEval over GF(2^8) (b = 32 bits/node):
 *   1. Scalar-register UT_3(GF(2^8)) catalytic TreeEval (3 catalytic bytes = 24 bits)
 *      comparing Strassen rank R=7 vs Naive rank R=8 (h = 2..4, both untwisted & twisted).
 *   2. Block-register Strassen-catalytic (7 GF(2^8) muls/node) vs Naive (8 muls/node)
 *      across h = 2..8 over opaque SplitMix64 catalytic tape.
 *   3. Matrix-Ring UT_3(M_2(GF(2^8))) non-commutative catalytic TreeEval (4^h calls,
 *      12 catalytic bytes) across h = 2..8.
 *
 * Includes FIPS 180-4 SHA-256 catalytic tape restoration verification and mandatory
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
/* SplitMix64 & GF(2^8)                                                      */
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

static uint8_t GF_MUL[256][256];
static uint8_t GF_INV[256];

static uint8_t gf_mul_slow(uint8_t a, uint8_t b) {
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

static void gf_init(void) {
    int a, b;
    for (a = 0; a < 256; ++a) {
        for (b = 0; b < 256; ++b) {
            GF_MUL[a][b] = gf_mul_slow((uint8_t)a, (uint8_t)b);
        }
    }
    GF_INV[0] = 0;
    for (a = 1; a < 256; ++a) {
        uint8_t r = 1, base = (uint8_t)a;
        int e = 254;
        while (e > 0) {
            if (e & 1) r = GF_MUL[r][base];
            base = GF_MUL[base][base];
            e >>= 1;
        }
        GF_INV[a] = r;
    }
}

/* ========================================================================= */
/* 2x2 Matrix over GF(2^8)                                                   */
/* ========================================================================= */

typedef struct { uint8_t m[4]; } mat2_t; /* {m00, m01, m10, m11} */

static mat2_t mat2_add(mat2_t a, mat2_t b) {
    mat2_t r;
    r.m[0] = (uint8_t)(a.m[0] ^ b.m[0]);
    r.m[1] = (uint8_t)(a.m[1] ^ b.m[1]);
    r.m[2] = (uint8_t)(a.m[2] ^ b.m[2]);
    r.m[3] = (uint8_t)(a.m[3] ^ b.m[3]);
    return r;
}

static mat2_t mat2_mul_naive8(mat2_t x, mat2_t y, uint64_t *gf_muls) {
    mat2_t r;
    r.m[0] = (uint8_t)(GF_MUL[x.m[0]][y.m[0]] ^ GF_MUL[x.m[1]][y.m[2]]);
    r.m[1] = (uint8_t)(GF_MUL[x.m[0]][y.m[1]] ^ GF_MUL[x.m[1]][y.m[3]]);
    r.m[2] = (uint8_t)(GF_MUL[x.m[2]][y.m[0]] ^ GF_MUL[x.m[3]][y.m[2]]);
    r.m[3] = (uint8_t)(GF_MUL[x.m[2]][y.m[1]] ^ GF_MUL[x.m[3]][y.m[3]]);
    if (gf_muls) *gf_muls += 8ULL;
    return r;
}

static mat2_t mat2_mul_strassen7(mat2_t x, mat2_t y, uint64_t *gf_muls) {
    uint8_t m0 = GF_MUL[(uint8_t)(x.m[0] ^ x.m[3])][(uint8_t)(y.m[0] ^ y.m[3])];
    uint8_t m1 = GF_MUL[(uint8_t)(x.m[2] ^ x.m[3])][y.m[0]];
    uint8_t m2 = GF_MUL[x.m[0]][(uint8_t)(y.m[1] ^ y.m[3])];
    uint8_t m3 = GF_MUL[x.m[3]][(uint8_t)(y.m[2] ^ y.m[0])];
    uint8_t m4 = GF_MUL[(uint8_t)(x.m[0] ^ x.m[1])][y.m[3]];
    uint8_t m5 = GF_MUL[(uint8_t)(x.m[2] ^ x.m[0])][(uint8_t)(y.m[0] ^ y.m[1])];
    uint8_t m6 = GF_MUL[(uint8_t)(x.m[1] ^ x.m[3])][(uint8_t)(y.m[2] ^ y.m[3])];
    mat2_t r;
    r.m[0] = (uint8_t)(m0 ^ m3 ^ m4 ^ m6);
    r.m[1] = (uint8_t)(m2 ^ m4);
    r.m[2] = (uint8_t)(m1 ^ m3);
    r.m[3] = (uint8_t)(m0 ^ m1 ^ m2 ^ m5);
    if (gf_muls) *gf_muls += 7ULL;
    return r;
}

static int mat2_eq(mat2_t a, mat2_t b) {
    return memcmp(a.m, b.m, 4) == 0;
}

static uint8_t mat2_det(mat2_t a) {
    return (uint8_t)(GF_MUL[a.m[0]][a.m[3]] ^ GF_MUL[a.m[1]][a.m[2]]);
}

static mat2_t mat2_inv(mat2_t a) {
    uint8_t det = mat2_det(a);
    uint8_t idet = GF_INV[det];
    mat2_t r;
    r.m[0] = GF_MUL[a.m[3]][idet];
    r.m[1] = GF_MUL[a.m[1]][idet];
    r.m[2] = GF_MUL[a.m[2]][idet];
    r.m[3] = GF_MUL[a.m[0]][idet];
    return r;
}

static uint8_t mat2_dot(const uint8_t u[4], mat2_t x) {
    return (uint8_t)(GF_MUL[u[0]][x.m[0]] ^ GF_MUL[u[1]][x.m[1]] ^
                     GF_MUL[u[2]][x.m[2]] ^ GF_MUL[u[3]][x.m[3]]);
}

/* ========================================================================= */
/* 2x2 Matrix TreeEval Instance (h = 2..8, up to 511 nodes)                  */
/* ========================================================================= */

#define MAX_NODES 512

typedef struct {
    int height;
    int num_nodes;
    mat2_t leaf[MAX_NODES];
    mat2_t c_add[MAX_NODES]; /* constant matrix offset C_v */
} mat_tree_t;

static void mat_tree_init(mat_tree_t *t, int height, uint64_t seed) {
    uint64_t st = seed;
    int n, j;
    t->height = height;
    t->num_nodes = (1 << (height + 1)) - 1;
    for (n = 0; n < t->num_nodes; ++n) {
        uint64_t r = splitmix64_next(&st);
        for (j = 0; j < 4; ++j) {
            t->leaf[n].m[j] = (uint8_t)((r >> (j * 8)) & 0xFFU);
            t->c_add[n].m[j] = (uint8_t)((r >> (32 + j * 8)) & 0xFFU);
        }
    }
}

static mat2_t mat_eval_naive(const mat_tree_t *t, int node, int depth) {
    if (depth == t->height) return t->leaf[node];
    mat2_t xl = mat_eval_naive(t, 2 * node + 1, depth + 1);
    mat2_t xr = mat_eval_naive(t, 2 * node + 2, depth + 1);
    return mat2_add(mat2_mul_naive8(xl, xr, NULL), t->c_add[node]);
}

/* ========================================================================= */
/* 1. Scalar-Register UT_3(GF(2^8)) Strassen (R=7) vs Naive (R=8)            */
/*    Uses ONLY 3 scalar catalytic bytes (24 bits) for a 32-bit matrix tree! */
/* ========================================================================= */

/* Strassen 7 rank-1 left/right factor vectors over GF(2) subset GF(2^8) */
static const uint8_t STRASSEN_L[7][4] = {
    {1, 0, 0, 1}, /* x0 + x3 */
    {0, 0, 1, 1}, /* x2 + x3 */
    {1, 0, 0, 0}, /* x0 */
    {0, 0, 0, 1}, /* x3 */
    {1, 1, 0, 0}, /* x0 + x1 */
    {1, 0, 1, 0}, /* x2 + x0 */
    {0, 1, 0, 1}  /* x1 + x3 */
};

static const uint8_t STRASSEN_R[7][4] = {
    {1, 0, 0, 1}, /* y0 + y3 */
    {1, 0, 0, 0}, /* y0 */
    {0, 1, 0, 1}, /* y1 + y3 */
    {1, 0, 1, 0}, /* y2 + y0 */
    {0, 0, 0, 1}, /* y3 */
    {1, 1, 0, 0}, /* y0 + y1 */
    {0, 0, 1, 1}  /* y2 + y3 */
};

/* Naive 8 rank-1 left/right factor vectors */
static const uint8_t NAIVE8_L[8][4] = {
    {1, 0, 0, 0}, {0, 1, 0, 0},
    {1, 0, 0, 0}, {0, 1, 0, 0},
    {0, 0, 1, 0}, {0, 0, 0, 1},
    {0, 0, 1, 0}, {0, 0, 0, 1}
};

static const uint8_t NAIVE8_R[8][4] = {
    {1, 0, 0, 0}, {0, 0, 1, 0},
    {0, 1, 0, 0}, {0, 0, 0, 1},
    {1, 0, 0, 0}, {0, 0, 1, 0},
    {0, 1, 0, 0}, {0, 0, 0, 1}
};

static const int NAIVE8_OUT_IDX[8] = {0, 0, 1, 1, 2, 2, 3, 3};

typedef struct {
    uint64_t leaf_evals;
    uint64_t commutators;
} scalar_stats_t;

/*
 * Scalar-register UT_3(GF(2^8)) evaluator:
 * Adds <U, val(node)> * reg[src] into reg[dst] using ONLY 3 scalar bytes reg[0..2].
 * If force_all_rank == 1, executes all R terms (models dense twisted node functionals);
 * otherwise skips zero lambda_r(U) terms (exact sparse functional count).
 */
static void eval_scalar_rank(const mat_tree_t *t, int node, int depth,
                             const uint8_t U[4], int dst, int src,
                             uint8_t reg[3], int use_strassen, int force_all_rank,
                             scalar_stats_t *st) {
    if (depth == t->height) {
        st->leaf_evals++;
        uint8_t val = mat2_dot(U, t->leaf[node]);
        reg[dst] ^= GF_MUL[val][reg[src]];
        return;
    }

    /* Constant offset term: <U, C_v> * reg[src] */
    uint8_t cval = mat2_dot(U, t->c_add[node]);
    reg[dst] ^= GF_MUL[cval][reg[src]];

    int tmp = 3 - dst - src;
    int left = 2 * node + 1;
    int right = 2 * node + 2;

    if (use_strassen) {
        uint8_t lam[7];
        lam[0] = (uint8_t)(U[0] ^ U[3]);
        lam[1] = (uint8_t)(U[2] ^ U[3]);
        lam[2] = (uint8_t)(U[1] ^ U[3]);
        lam[3] = (uint8_t)(U[0] ^ U[2]);
        lam[4] = (uint8_t)(U[0] ^ U[1]);
        lam[5] = U[3];
        lam[6] = U[0];
        int r;
        for (r = 0; r < 7; ++r) {
            if (lam[r] == 0 && !force_all_rank) continue;
            uint8_t scale = (lam[r] == 0) ? 1U : lam[r];
            int dummy_zero = (lam[r] == 0);
            st->commutators++;
            reg[src] = GF_MUL[reg[src]][scale];
            if (!dummy_zero) {
                eval_scalar_rank(t, right, depth + 1, STRASSEN_R[r], tmp, src, reg, 1, force_all_rank, st);
                eval_scalar_rank(t, left,  depth + 1, STRASSEN_L[r], dst, tmp, reg, 1, force_all_rank, st);
                eval_scalar_rank(t, right, depth + 1, STRASSEN_R[r], tmp, src, reg, 1, force_all_rank, st);
                eval_scalar_rank(t, left,  depth + 1, STRASSEN_L[r], dst, tmp, reg, 1, force_all_rank, st);
            } else {
                /* Execute balanced pair with zero net effect to measure full dense R=7 cost */
                uint8_t save_dst = reg[dst];
                eval_scalar_rank(t, right, depth + 1, STRASSEN_R[r], tmp, src, reg, 1, force_all_rank, st);
                eval_scalar_rank(t, left,  depth + 1, STRASSEN_L[r], dst, tmp, reg, 1, force_all_rank, st);
                eval_scalar_rank(t, right, depth + 1, STRASSEN_R[r], tmp, src, reg, 1, force_all_rank, st);
                eval_scalar_rank(t, left,  depth + 1, STRASSEN_L[r], dst, tmp, reg, 1, force_all_rank, st);
                reg[dst] = save_dst;
            }
            reg[src] = GF_MUL[reg[src]][GF_INV[scale]];
        }
    } else {
        int r;
        for (r = 0; r < 8; ++r) {
            uint8_t lam = U[NAIVE8_OUT_IDX[r]];
            if (lam == 0 && !force_all_rank) continue;
            uint8_t scale = (lam == 0) ? 1U : lam;
            int dummy_zero = (lam == 0);
            st->commutators++;
            reg[src] = GF_MUL[reg[src]][scale];
            if (!dummy_zero) {
                eval_scalar_rank(t, right, depth + 1, NAIVE8_R[r], tmp, src, reg, 0, force_all_rank, st);
                eval_scalar_rank(t, left,  depth + 1, NAIVE8_L[r], dst, tmp, reg, 0, force_all_rank, st);
                eval_scalar_rank(t, right, depth + 1, NAIVE8_R[r], tmp, src, reg, 0, force_all_rank, st);
                eval_scalar_rank(t, left,  depth + 1, NAIVE8_L[r], dst, tmp, reg, 0, force_all_rank, st);
            } else {
                uint8_t save_dst = reg[dst];
                eval_scalar_rank(t, right, depth + 1, NAIVE8_R[r], tmp, src, reg, 0, force_all_rank, st);
                eval_scalar_rank(t, left,  depth + 1, NAIVE8_L[r], dst, tmp, reg, 0, force_all_rank, st);
                eval_scalar_rank(t, right, depth + 1, NAIVE8_R[r], tmp, src, reg, 0, force_all_rank, st);
                eval_scalar_rank(t, left,  depth + 1, NAIVE8_L[r], dst, tmp, reg, 0, force_all_rank, st);
                reg[dst] = save_dst;
            }
            reg[src] = GF_MUL[reg[src]][GF_INV[scale]];
        }
    }
}

static int run_scalar_strassen_case(int height, int use_strassen, int force_all_rank, uint64_t seed,
                                    int kill_corrupt, int kill_skip,
                                    int *exact_match, int *sha_match,
                                    uint64_t *leaf_evals, uint64_t *commutators,
                                    char sha_before[65], char sha_after[65]) {
    mat_tree_t tree;
    mat_tree_init(&tree, height, seed);
    mat2_t naive_m = mat_eval_naive(&tree, 0, 0);

    /* Dense functional U = (1, 2, 4, 8) so all 7 Strassen lambdas & all 8 Naive terms are nonzero */
    const uint8_t U[4] = {1, 2, 4, 8};
    uint8_t expected = mat2_dot(U, naive_m);

    /* Opaque catalytic tape: 3 scalar bytes + 64B guard */
    uint8_t tape[3 + 64];
    fill_opaque_tape(tape, sizeof(tape), seed ^ 0xABCDEF0123456789ULL);
    sha256_bytes_hex(tape, sizeof(tape), sha_before);

    uint8_t zmask = (tape[1] == 0) ? 1U : 0U;
    tape[1] ^= zmask;
    uint8_t saved_r0 = tape[0];

    scalar_stats_t st;
    memset(&st, 0, sizeof(st));
    eval_scalar_rank(&tree, 0, 0, U, 0, 1, tape, use_strassen, force_all_rank, &st);
    uint8_t diff = (uint8_t)(tape[0] ^ saved_r0);
    uint8_t got = GF_MUL[diff][GF_INV[tape[1]]];

    if (!kill_skip) {
        eval_scalar_rank(&tree, 0, 0, U, 0, 1, tape, use_strassen, force_all_rank, &st);
    }
    tape[1] ^= zmask;

    if (kill_corrupt) {
        tape[sizeof(tape) - 1] ^= 0x01U;
    }

    sha256_bytes_hex(tape, sizeof(tape), sha_after);
    *exact_match = (got == expected) ? 1 : 0;
    *sha_match = (strcmp(sha_before, sha_after) == 0) ? 1 : 0;
    *leaf_evals = st.leaf_evals;
    *commutators = st.commutators;

    if (kill_corrupt && !(*sha_match)) return 2;
    if (kill_skip && !(*sha_match)) return 3;
    return (*exact_match && *sha_match) ? 0 : 1;
}

/* ========================================================================= */
/* 2. Block-Register Strassen (R=7) vs Naive (R=8) Catalytic (h = 2..8)      */
/* ========================================================================= */

static void eval_block_cat(const mat_tree_t *t, int node, int depth,
                           mat2_t *slots, int dst_slot, int use_strassen,
                           uint64_t *gf_muls, uint64_t *node_calls) {
    (*node_calls)++;
    if (depth == t->height) {
        slots[dst_slot] = mat2_add(slots[dst_slot], t->leaf[node]);
        return;
    }
    int slot_l = 2 * depth + 2;
    int slot_r = 2 * depth + 3;
    mat2_t orig_l = slots[slot_l];
    mat2_t orig_r = slots[slot_r];

    eval_block_cat(t, 2 * node + 1, depth + 1, slots, slot_l, use_strassen, gf_muls, node_calls);
    eval_block_cat(t, 2 * node + 2, depth + 1, slots, slot_r, use_strassen, gf_muls, node_calls);

    mat2_t xl = mat2_add(slots[slot_l], orig_l);
    mat2_t xr = mat2_add(slots[slot_r], orig_r);
    mat2_t prod = use_strassen ? mat2_mul_strassen7(xl, xr, gf_muls)
                               : mat2_mul_naive8(xl, xr, gf_muls);
    slots[dst_slot] = mat2_add(slots[dst_slot], mat2_add(prod, t->c_add[node]));

    /* Bennett reversible uncompute of child catalytic slots */
    eval_block_cat(t, 2 * node + 2, depth + 1, slots, slot_r, use_strassen, gf_muls, node_calls);
    eval_block_cat(t, 2 * node + 1, depth + 1, slots, slot_l, use_strassen, gf_muls, node_calls);
}

/* ========================================================================= */
/* 3. Matrix-Ring UT_3(M_2(GF(2^8))) Non-Commutative Catalytic (h = 2..8)    */
/*    Computes R_dst ^= val(node) * R_src in 4^h calls using 3 matrix regs   */
/* ========================================================================= */

static void eval_matring_ut3(const mat_tree_t *t, int node, int depth,
                             int dst, int src, mat2_t reg[3],
                             int use_strassen, uint64_t *gf_muls, uint64_t *leaf_evals) {
    if (depth == t->height) {
        (*leaf_evals)++;
        mat2_t p = use_strassen ? mat2_mul_strassen7(t->leaf[node], reg[src], gf_muls)
                                : mat2_mul_naive8(t->leaf[node], reg[src], gf_muls);
        reg[dst] = mat2_add(reg[dst], p);
        return;
    }
    /* Constant term: C_v * reg[src] */
    mat2_t cp = use_strassen ? mat2_mul_strassen7(t->c_add[node], reg[src], gf_muls)
                             : mat2_mul_naive8(t->c_add[node], reg[src], gf_muls);
    reg[dst] = mat2_add(reg[dst], cp);

    int tmp = 3 - dst - src;
    int left = 2 * node + 1;
    int right = 2 * node + 2;

    /* Non-commutative matrix-ring commutator: [E_{dst,tmp}(X), E_{tmp,src}(Y)] = E_{dst,src}(X*Y) */
    eval_matring_ut3(t, right, depth + 1, tmp, src, reg, use_strassen, gf_muls, leaf_evals);
    eval_matring_ut3(t, left,  depth + 1, dst, tmp, reg, use_strassen, gf_muls, leaf_evals);
    eval_matring_ut3(t, right, depth + 1, tmp, src, reg, use_strassen, gf_muls, leaf_evals);
    eval_matring_ut3(t, left,  depth + 1, dst, tmp, reg, use_strassen, gf_muls, leaf_evals);
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip = 0;
    int i;
    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt = 1;
        else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip = 1;
    }

    gf_init();

    if (kill_corrupt || kill_skip) {
        int em = 0, sm = 0;
        uint64_t le = 0, co = 0;
        char sb[65], sa[65];
        int rc = run_scalar_strassen_case(3, 1, 0, 0x202612170003ULL, kill_corrupt, kill_skip,
                                          &em, &sm, &le, &co, sb, sa);
        printf("{\"kill_mode\":\"%s\",\"sha_before\":\"%s\",\"sha_after\":\"%s\",\"sha_match\":%d,\"rc\":%d}\n",
               kill_corrupt ? "kill-corrupt-tape" : "kill-skip-uncompute",
               sb, sa, sm, rc);
        return rc;
    }

    printf("{\n");
    printf("  \"engine\": \"pillar3_tensor_rank_treeeval\",\n");

    /* 1. Scalar-register UT_3(GF(2^8)) Strassen (R=7) vs Naive (R=8) for h = 2..4 */
    printf("  \"scalar_ut3_strassen_vs_naive\": [\n");
    int first = 1;
    int h;
    for (h = 2; h <= 4; ++h) {
        int mode; /* 0 = untwisted sparse-functional, 1 = dense twisted (exact R^h) */
        for (mode = 0; mode <= 1; ++mode) {
            int em_s = 0, sm_s = 0, em_n = 0, sm_n = 0;
            uint64_t le_s = 0, co_s = 0, le_n = 0, co_n = 0;
            char sb_s[65], sa_s[65], sb_n[65], sa_n[65];
            uint64_t seed = 0x700000ULL + (uint64_t)h * 100ULL + (uint64_t)mode;
            int rc1 = run_scalar_strassen_case(h, 1, mode, seed, 0, 0, &em_s, &sm_s, &le_s, &co_s, sb_s, sa_s);
            int rc2 = run_scalar_strassen_case(h, 0, mode, seed, 0, 0, &em_n, &sm_n, &le_n, &co_n, sb_n, sa_n);
            if (rc1 != 0 || rc2 != 0) return 1;
            double speedup = (le_s > 0) ? ((double)le_n / (double)le_s) : 1.0;
            if (!first) printf(",\n");
            first = 0;
            printf("    {\"h\":%d,\"regime\":\"%s\",\"catalytic_reg_bits\":24,\"node_bits\":32,"
                   "\"strassen_exact\":%d,\"naive_exact\":%d,\"strassen_sha_match\":%d,\"naive_sha_match\":%d,"
                   "\"strassen_leaf_evals_1pass\":%llu,\"naive_leaf_evals_1pass\":%llu,"
                   "\"strassen_commutators_1pass\":%llu,\"naive_commutators_1pass\":%llu,"
                   "\"naive_over_strassen_ratio\":%.6f,\"sha_before\":\"%s\",\"sha_after\":\"%s\"}",
                   h, mode ? "dense_twisted_R7_vs_R8" : "untwisted_sparse_func",
                   em_s, em_n, sm_s, sm_n,
                   (unsigned long long)(le_s / 2ULL), (unsigned long long)(le_n / 2ULL),
                   (unsigned long long)(co_s / 2ULL), (unsigned long long)(co_n / 2ULL),
                   speedup, sb_s, sa_s);
        }
    }
    printf("\n  ],\n");

    /* 2. Block-register Strassen (R=7) vs Naive (R=8) + Matrix-Ring UT_3 across h = 2..8 */
    printf("  \"block_and_matring_h2_to_h8\": [\n");
    first = 1;
    for (h = 2; h <= 8; ++h) {
        mat_tree_t tree;
        uint64_t seed = 0x800000ULL + (uint64_t)h * 100ULL;
        mat_tree_init(&tree, h, seed);
        mat2_t naive_m = mat_eval_naive(&tree, 0, 0);

        /* Block-register catalytic tape */
        size_t n_slots = (size_t)(2 * (h + 1) + 4);
        size_t tape_len = n_slots * sizeof(mat2_t) + 64U;
        uint8_t tape[256];
        fill_opaque_tape(tape, tape_len, seed ^ 0x1122334455667788ULL);
        char sb_blk[65], sa_blk[65];
        sha256_bytes_hex(tape, tape_len, sb_blk);

        mat2_t *slots = (mat2_t *)tape;
        mat2_t orig0 = slots[0];
        uint64_t muls_s = 0, calls_s = 0;
        eval_block_cat(&tree, 0, 0, slots, 0, 1, &muls_s, &calls_s);
        mat2_t out_s = mat2_add(slots[0], orig0);
        eval_block_cat(&tree, 0, 0, slots, 0, 1, &muls_s, &calls_s);
        sha256_bytes_hex(tape, tape_len, sa_blk);
        int blk_exact = mat2_eq(out_s, naive_m);
        int blk_sha = (strcmp(sb_blk, sa_blk) == 0);

        /* Count Naive block GF muls on same tree */
        uint64_t muls_n = 0, calls_n = 0;
        eval_block_cat(&tree, 0, 0, slots, 0, 0, &muls_n, &calls_n);
        eval_block_cat(&tree, 0, 0, slots, 0, 0, &muls_n, &calls_n);

        /* Matrix-Ring UT_3(M_2(GF(2^8))) with 3 matrix catalytic registers (96 bits = 12 bytes) */
        uint8_t mtape[12 + 64];
        fill_opaque_tape(mtape, sizeof(mtape), seed ^ 0x8877665544332211ULL);
        char sb_mr[65], sa_mr[65];
        sha256_bytes_hex(mtape, sizeof(mtape), sb_mr);

        mat2_t mreg[3];
        memcpy(mreg, mtape, 12);
        /* Reversible invertible mask on mreg[1] if det == 0 */
        mat2_t mask_m1 = {{0, 0, 0, 0}};
        while (mat2_det(mat2_add(mreg[1], mask_m1)) == 0) {
            mask_m1.m[0] ^= 1U;
            if (mat2_det(mat2_add(mreg[1], mask_m1)) != 0) break;
            mask_m1.m[3] ^= 1U;
            if (mat2_det(mat2_add(mreg[1], mask_m1)) != 0) break;
            mask_m1.m[1] ^= 1U;
        }
        mreg[1] = mat2_add(mreg[1], mask_m1);
        mat2_t saved_mr0 = mreg[0];

        uint64_t mr_muls_s = 0, mr_leaves_s = 0;
        eval_matring_ut3(&tree, 0, 0, 0, 1, mreg, 1, &mr_muls_s, &mr_leaves_s);
        mat2_t diff_mr = mat2_add(mreg[0], saved_mr0);
        mat2_t out_mr = mat2_mul_strassen7(diff_mr, mat2_inv(mreg[1]), NULL);
        eval_matring_ut3(&tree, 0, 0, 0, 1, mreg, 1, &mr_muls_s, &mr_leaves_s);
        mreg[1] = mat2_add(mreg[1], mask_m1);
        memcpy(mtape, mreg, 12);
        sha256_bytes_hex(mtape, sizeof(mtape), sa_mr);

        int mr_exact = mat2_eq(out_mr, naive_m);
        int mr_sha = (strcmp(sb_mr, sa_mr) == 0);
        if (!blk_exact || !blk_sha || !mr_exact || !mr_sha) return 1;

        if (!first) printf(",\n");
        first = 0;
        printf("    {\"h\":%d,\"block_strassen_exact\":%d,\"block_sha_match\":%d,"
               "\"block_strassen_gf_muls_1pass\":%llu,\"block_naive_gf_muls_1pass\":%llu,"
               "\"matring_ut3_exact\":%d,\"matring_ut3_sha_match\":%d,"
               "\"matring_ut3_leaf_evals_1pass\":%llu,\"matring_ut3_strassen_gf_muls_1pass\":%llu,"
               "\"matring_ut3_cat_reg_bits\":96,\"matring_ut3_clean_stack_bits\":%d,"
               "\"sha_before_mr\":\"%s\",\"sha_after_mr\":\"%s\"}",
               h, blk_exact, blk_sha,
               (unsigned long long)(muls_s / 2ULL), (unsigned long long)(muls_n / 2ULL),
               mr_exact, mr_sha,
               (unsigned long long)(mr_leaves_s / 2ULL), (unsigned long long)(mr_muls_s / 2ULL),
               6 * h, sb_mr, sa_mr);
    }
    printf("\n  ],\n");

    /* Reference SHA-256 vector for Python hashlib.sha256 cross-check */
    {
        uint8_t ref_tape[3 + 64];
        char ref_sha[65];
        uint64_t rseed = (0x700000ULL + 300ULL) ^ 0xABCDEF0123456789ULL;
        fill_opaque_tape(ref_tape, sizeof(ref_tape), rseed);
        sha256_bytes_hex(ref_tape, sizeof(ref_tape), ref_sha);
        printf("  \"sha256_crosscheck_ref\": {\"seed_u64\":%llu,\"len\":%zu,\"sha256\":\"%s\"}\n",
               (unsigned long long)rseed, sizeof(ref_tape), ref_sha);
    }

    printf("}\n");
    return 0;
}
