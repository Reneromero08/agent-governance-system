/*
 * pillar1_sub4_commutator_algebra.c
 *
 * Mechanism 1:
 *   (a) Multi-Register Shared-Operand UT_3(GF(2^8)) / Heisenberg Batching
 *       for Catalytic TreeEval (h = 2..5, b = 8..32, d = 1..4).
 *       Verifies 100% bit-exact root vs naive TreeEval and 100% bit-exact
 *       FIPS 180-4 SHA-256 catalytic tape restoration on a 4096-byte
 *       SplitMix64 opaque tape.
 *   (b) Exhaustive Sub-4 Minimal Catalytic Word Search over UT_3(GF(2^8))
 *       and SL_2(GF(5)) for lengths L = 2, 3, 4 with zero clean ancillas.
 *
 * Build: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar1_sub4_commutator_algebra.c -o pillar1 -lm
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
 * 2. GF(2^8) Arithmetic (AES polynomial 0x11b)
 * ========================================================================= */

static uint8_t GF256_MUL[256][256];

static void init_gf256(void) {
    for (int a = 0; a < 256; ++a) {
        for (int b = 0; b < 256; ++b) {
            uint8_t x = (uint8_t)a;
            uint8_t y = (uint8_t)b;
            uint8_t p = 0;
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
}

/* =========================================================================
 * 3. Mechanism 1(a): Shared-Operand UT_3(GF(2^8)) Catalytic TreeEval
 * ========================================================================= */

#define TAPE_BYTES 4096
#define MAX_LANES 8

typedef struct {
    int h;
    int b;
    int d;
    int m; /* number of shared-operand lanes per batch (<= MAX_LANES) */
    int n_nodes;
    uint8_t *leaf_vals; /* size: (1 << h) * MAX_LANES */
} TreeInstance;

static uint8_t node_coeff(int node, int layer, int lane) {
    uint64_t z = (uint64_t)(node + 1) * UINT64_C(0x9e3779b97f4a7c15) ^
                 (uint64_t)(layer + 7) * UINT64_C(0xbf58476d1ce4e5b9) ^
                 (uint64_t)(lane + 13) * UINT64_C(0x94d049bb133111eb);
    z ^= (z >> 30);
    uint8_t c = (uint8_t)(z & 0xFFu);
    return (c == 0) ? 1u : c;
}

static void init_tree(TreeInstance *T, int h, int b, int d, int m, uint64_t seed) {
    T->h = h;
    T->b = b;
    T->d = d;
    T->m = m;
    T->n_nodes = (1 << (h + 1)) - 1;
    int n_leaves = 1 << h;
    T->leaf_vals = (uint8_t *)malloc((size_t)n_leaves * MAX_LANES);
    uint64_t st = seed;
    for (int i = 0; i < n_leaves * MAX_LANES; ++i) {
        T->leaf_vals[i] = (uint8_t)(splitmix64_next(&st) & 0xFFu);
    }
}

static void free_tree(TreeInstance *T) {
    free(T->leaf_vals);
    T->leaf_vals = NULL;
}

/*
 * Exact bilinear node circuit of multiplicative depth d:
 * Each layer r = 1..d computes m shared-operand products:
 *   lane j output = coeff(node, r, j) * A * B_j
 * where A = layer_{r-1}(left_child, lane 0) is shared across all j = 0..m-1,
 * and B_j = layer_{r-1}(right_child, lane j).
 * At r = 0, if node is a leaf, return leaf_vals[leaf_idx * MAX_LANES + lane].
 * Note: For depth d > 1, we treat a node's internal depth-d circuit as
 * composing d bilinear layers over the tree, i.e., total multiplicative
 * depth D = d * h.
 */
static uint8_t naive_eval_lane(const TreeInstance *T, int node, int rem_depth, int lane) {
    if (rem_depth == 0) {
        int n_leaves = 1 << T->h;
        int leaf_idx = node & (n_leaves - 1);
        return T->leaf_vals[leaf_idx * MAX_LANES + lane];
    }
    int left_node = (node << 1) + 1;
    int right_node = (node << 1) + 2;
    uint8_t a = naive_eval_lane(T, left_node, rem_depth - 1, 0);
    uint8_t bj = naive_eval_lane(T, right_node, rem_depth - 1, lane);
    uint8_t c = node_coeff(node, rem_depth, lane);
    return GF256_MUL[c][GF256_MUL[a][bj]];
}

/*
 * Catalytic UT_3(GF(2^8)) single-lane evaluator:
 * Adds scale * val(node, rem_depth, lane) into tape[target_idx].
 * Uses scratch register at tape[scratch_base + rem_depth].
 */
static void cat_unshared_eval_lane(
    const TreeInstance *T,
    uint8_t *tape,
    int scratch_base,
    int node,
    int rem_depth,
    int lane,
    uint8_t scale,
    int target_idx,
    uint64_t *call_count
) {
    if (rem_depth == 0) {
        (*call_count)++;
        int n_leaves = 1 << T->h;
        int leaf_idx = node & (n_leaves - 1);
        uint8_t v = T->leaf_vals[leaf_idx * MAX_LANES + lane];
        tape[target_idx] ^= GF256_MUL[scale][v];
        return;
    }
    int left_node = (node << 1) + 1;
    int right_node = (node << 1) + 2;
    int s_idx = scratch_base + rem_depth;
    uint8_t c = node_coeff(node, rem_depth, lane);
    uint8_t sc = GF256_MUL[scale][c];

    /* Standard 4-call UT_3 commutator [A, B_j]:
     * 1) S <- S ^ A
     * 2) T <- T ^ (sc * S) * B_j
     * 3) S <- S ^ A
     * 4) T <- T ^ (sc * S) * B_j
     */
    cat_unshared_eval_lane(T, tape, scratch_base, left_node, rem_depth - 1, 0, 1u, s_idx, call_count);
    cat_unshared_eval_lane(T, tape, scratch_base, right_node, rem_depth - 1, lane, GF256_MUL[sc][tape[s_idx]], target_idx, call_count);
    cat_unshared_eval_lane(T, tape, scratch_base, left_node, rem_depth - 1, 0, 1u, s_idx, call_count);
    cat_unshared_eval_lane(T, tape, scratch_base, right_node, rem_depth - 1, lane, GF256_MUL[sc][tape[s_idx]], target_idx, call_count);
}

/*
 * Shared-Operand Multi-Register UT_3(GF(2^8)) Batch Evaluator:
 * Simultaneously adds scales[j] * val(node, rem_depth, j) into tape[targets[j]]
 * for all j = 0..m-1, evaluating the shared left operand A ONCE into scratch S
 * and reusing it across all m commutators (2 + 2m calls instead of 4m!).
 */
static void cat_shared_eval_batch(
    const TreeInstance *T,
    uint8_t *tape,
    int scratch_base,
    int node,
    int rem_depth,
    int m,
    const uint8_t *scales,
    const int *targets,
    uint64_t *call_count
) {
    if (rem_depth == 0) {
        int n_leaves = 1 << T->h;
        int leaf_idx = node & (n_leaves - 1);
        for (int j = 0; j < m; ++j) {
            (*call_count)++;
            uint8_t v = T->leaf_vals[leaf_idx * MAX_LANES + j];
            tape[targets[j]] ^= GF256_MUL[scales[j]][v];
        }
        return;
    }
    int left_node = (node << 1) + 1;
    int right_node = (node << 1) + 2;
    int s_idx = scratch_base + rem_depth;
    uint8_t s_one = 1u;

    /* 1) Evaluate shared operand A ONCE into catalytic scratch register S */
    cat_shared_eval_batch(T, tape, scratch_base, left_node, rem_depth - 1, 1, &s_one, &s_idx, call_count);

    /* 2) Reuse S = tau_S ^ A across all m products B_0..B_{m-1} */
    uint8_t next_scales[MAX_LANES] = {0};
    for (int j = 0; j < m; ++j) {
        uint8_t c = node_coeff(node, rem_depth, j);
        next_scales[j] = GF256_MUL[GF256_MUL[scales[j]][c]][tape[s_idx]];
    }
    cat_shared_eval_batch(T, tape, scratch_base, right_node, rem_depth - 1, m, next_scales, targets, call_count);

    /* 3) Uncompute shared operand A ONCE from S -> S = tau_S */
    cat_shared_eval_batch(T, tape, scratch_base, left_node, rem_depth - 1, 1, &s_one, &s_idx, call_count);

    /* 4) Cancel tau_S * B_j across all m products */
    for (int j = 0; j < m; ++j) {
        uint8_t c = node_coeff(node, rem_depth, j);
        next_scales[j] = GF256_MUL[GF256_MUL[scales[j]][c]][tape[s_idx]];
    }
    cat_shared_eval_batch(T, tape, scratch_base, right_node, rem_depth - 1, m, next_scales, targets, call_count);
}

/* =========================================================================
 * 4. Mechanism 1(b): Exhaustive Sub-4 Minimal Catalytic Word Search
 *    over UT_3(GF(2^8)) and SL_2(GF(5))
 * ========================================================================= */

typedef struct {
    uint8_t x, y, z; /* [[1, x, z], [0, 1, y], [0, 0, 1]] over GF(2^8) */
} UT3;

static UT3 ut3_mul(UT3 p, UT3 q) {
    UT3 r;
    r.x = (uint8_t)(p.x ^ q.x);
    r.y = (uint8_t)(p.y ^ q.y);
    r.z = (uint8_t)(p.z ^ q.z ^ GF256_MUL[p.x][q.y]);
    return r;
}

static int ut3_is_id(UT3 p) {
    return (p.x == 0 && p.y == 0 && p.z == 0);
}

typedef struct {
    int a, b, c, d; /* [[a, b], [c, d]] mod 5, det = 1 */
} SL2_5;

static SL2_5 sl2_mul(SL2_5 p, SL2_5 q) {
    SL2_5 r;
    r.a = (p.a * q.a + p.b * q.c) % 5;
    r.b = (p.a * q.b + p.b * q.d) % 5;
    r.c = (p.c * q.a + p.d * q.c) % 5;
    r.d = (p.c * q.b + p.d * q.d) % 5;
    return r;
}

static int sl2_is_id(SL2_5 p) {
    return (p.a == 1 && p.b == 0 && p.c == 0 && p.d == 1);
}

static SL2_5 sl2_pow(SL2_5 m, int e) {
    SL2_5 r = {1, 0, 0, 1};
    for (int i = 0; i < e; ++i) r = sl2_mul(r, m);
    return r;
}

typedef struct {
    int len;
    int total_words;
    int catalytic_valid_words;
} WordSearchResult;

static WordSearchResult search_ut3_words(int L) {
    /*
     * Alphabet: 4 scaled generators per variable (A^c1, A^c2, B^c1, B^c2)
     * plus standard {A, A^-1, B, B^-1}. Here we test 6 letters:
     * 0: A(a), 1: A(2*a), 2: A(3*a), 3: B(b), 4: B(2*b), 5: B(3*b)
     * over GF(2^8), which covers both standard inverse (a = -a) and
     * distinct non-trivial scalar multiples.
     */
    const uint8_t coeffs[3] = {1u, 2u, 3u};
    const int ALPHA = 6;
    int total = 1;
    for (int i = 0; i < L; ++i) total *= ALPHA;

    int valid = 0;
    for (int code = 0; code < total; ++code) {
        int letters[8];
        int tmp = code;
        for (int i = 0; i < L; ++i) {
            letters[i] = tmp % ALPHA;
            tmp /= ALPHA;
        }
        /* Check catalytic restoration for A=I (a=0, b=0x53) and B=I (a=0x37, b=0) */
        UT3 w_a0 = {0, 0, 0}, w_b0 = {0, 0, 0}, w_ab = {0, 0, 0};
        uint8_t a_val = 0x37u, b_val = 0x53u;
        for (int i = 0; i < L; ++i) {
            int l = letters[i];
            UT3 g_a0 = {0, 0, 0}, g_b0 = {0, 0, 0}, g_ab = {0, 0, 0};
            if (l < 3) {
                uint8_t c = coeffs[l];
                g_b0.x = GF256_MUL[c][a_val];
                g_ab.x = GF256_MUL[c][a_val];
            } else {
                uint8_t c = coeffs[l - 3];
                g_a0.y = GF256_MUL[c][b_val];
                g_ab.y = GF256_MUL[c][b_val];
            }
            w_a0 = ut3_mul(w_a0, g_a0);
            w_b0 = ut3_mul(w_b0, g_b0);
            w_ab = ut3_mul(w_ab, g_ab);
        }
        if (ut3_is_id(w_a0) && ut3_is_id(w_b0) && !ut3_is_id(w_ab)) {
            /* Verify exact bilinear cancellation on all (x, y) */
            if (w_ab.x == 0 && w_ab.y == 0 && w_ab.z != 0) {
                valid++;
            }
        }
    }
    WordSearchResult res = {L, total, valid};
    return res;
}

static WordSearchResult search_sl2_5_words(int L) {
    /*
     * Generators of SL_2(GF(5)):
     *   A = [[1, 1], [0, 1]] (order 5)
     *   B = [[1, 0], [1, 1]] (order 5)
     * Alphabet: {A^1, A^2, A^3, A^4, B^1, B^2, B^3, B^4} (8 non-identity letters).
     */
    SL2_5 A = {1, 1, 0, 1};
    SL2_5 B = {1, 0, 1, 1};
    SL2_5 ID = {1, 0, 0, 1};
    SL2_5 Ap[5], Bp[5];
    for (int k = 1; k <= 4; ++k) {
        Ap[k] = sl2_pow(A, k);
        Bp[k] = sl2_pow(B, k);
    }

    const int ALPHA = 8;
    int total = 1;
    for (int i = 0; i < L; ++i) total *= ALPHA;

    int valid = 0;
    for (int code = 0; code < total; ++code) {
        int letters[8];
        int tmp = code;
        for (int i = 0; i < L; ++i) {
            letters[i] = tmp % ALPHA;
            tmp /= ALPHA;
        }
        SL2_5 w_a0 = ID, w_b0 = ID, w_ab = ID;
        for (int i = 0; i < L; ++i) {
            int l = letters[i];
            if (l < 4) {
                int e = l + 1;
                w_b0 = sl2_mul(w_b0, Ap[e]);
                w_ab = sl2_mul(w_ab, Ap[e]);
            } else {
                int e = (l - 4) + 1;
                w_a0 = sl2_mul(w_a0, Bp[e]);
                w_ab = sl2_mul(w_ab, Bp[e]);
            }
        }
        if (sl2_is_id(w_a0) && sl2_is_id(w_b0) && !sl2_is_id(w_ab)) {
            valid++;
        }
    }
    WordSearchResult res = {L, total, valid};
    return res;
}

/* =========================================================================
 * 5. Main Driver: JSON Report to stdout
 * ========================================================================= */

int main(void) {
    init_gf256();

    uint8_t tape_orig[TAPE_BYTES];
    uint8_t tape_work[TAPE_BYTES];
    fill_opaque_tape(tape_orig, TAPE_BYTES, UINT64_C(0x20261218A1B2C3D4));

    char sha_orig[65];
    sha256_hex(tape_orig, TAPE_BYTES, sha_orig);

    printf("{\n");
    printf("  \"pillar\": \"pillar1_sub4_commutator_algebra\",\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"tape_sha256_init\": \"%s\",\n", sha_orig);

    /* Part (a): Live end-to-end catalytic TreeEval benchmarks */
    printf("  \"shared_operand_runs\": [\n");
    const int configs[][4] = {
        /* {h, b, d, m} with total multiplicative depth D = d * h <= 10 */
        {2,  8, 1, 2},
        {2, 16, 2, 4},
        {2, 32, 3, 8},
        {2, 32, 4, 8},
        {3,  8, 1, 2},
        {3, 16, 2, 4},
        {3, 32, 3, 8},
        {4,  8, 1, 2},
        {4, 16, 1, 4},
        {4, 32, 2, 8},
        {5,  8, 1, 2},
        {5, 16, 1, 4},
        {5, 32, 1, 8},
        {5, 32, 2, 8}
    };
    const int n_cfg = (int)(sizeof(configs) / sizeof(configs[0]));
    int all_exact = 1;
    int all_sha_ok = 1;

    for (int ci = 0; ci < n_cfg; ++ci) {
        int h = configs[ci][0];
        int b = configs[ci][1];
        int d = configs[ci][2];
        int m = configs[ci][3];
        int D = d * h;

        TreeInstance T;
        init_tree(&T, h, b, d, m, UINT64_C(0x1111222233334444) + (uint64_t)ci * 97u);

        /* Naive reference root (m lanes) */
        uint8_t expected[MAX_LANES];
        for (int j = 0; j < m; ++j) {
            expected[j] = naive_eval_lane(&T, 0, D, j);
        }

        /* 1) Unshared catalytic UT_3 run */
        memcpy(tape_work, tape_orig, TAPE_BYTES);
        int targets[MAX_LANES];
        uint8_t pre_target[MAX_LANES];
        uint8_t scales[MAX_LANES];
        for (int j = 0; j < m; ++j) {
            targets[j] = 64 + j;
            pre_target[j] = tape_work[targets[j]];
            scales[j] = 1u;
        }
        uint64_t calls_unshared = 0;
        for (int j = 0; j < m; ++j) {
            cat_unshared_eval_lane(&T, tape_work, 128, 0, D, j, 1u, targets[j], &calls_unshared);
        }
        int unshared_exact = 1;
        for (int j = 0; j < m; ++j) {
            uint8_t got = (uint8_t)(tape_work[targets[j]] ^ pre_target[j]);
            if (got != expected[j]) unshared_exact = 0;
            tape_work[targets[j]] ^= got; /* remove output to verify full tape restoration */
        }
        char sha_unshared[65];
        sha256_hex(tape_work, TAPE_BYTES, sha_unshared);
        int unshared_sha_ok = (strcmp(sha_unshared, sha_orig) == 0);

        /* 2) Shared-operand batched catalytic UT_3 run */
        memcpy(tape_work, tape_orig, TAPE_BYTES);
        uint64_t calls_shared = 0;
        cat_shared_eval_batch(&T, tape_work, 128, 0, D, m, scales, targets, &calls_shared);
        int shared_exact = 1;
        for (int j = 0; j < m; ++j) {
            uint8_t got = (uint8_t)(tape_work[targets[j]] ^ pre_target[j]);
            if (got != expected[j]) shared_exact = 0;
            tape_work[targets[j]] ^= got;
        }
        char sha_shared[65];
        sha256_hex(tape_work, TAPE_BYTES, sha_shared);
        int shared_sha_ok = (strcmp(sha_shared, sha_orig) == 0);

        if (!unshared_exact || !shared_exact) all_exact = 0;
        if (!unshared_sha_ok || !shared_sha_ok) all_sha_ok = 0;

        /* Leaf-level call counts: analytic formula U(D)=m*4^D, cm(D)=4^D+(m-1)*2^D */
        double leaf_unshared = (double)m * pow(4.0, (double)D);
        double leaf_shared = pow(4.0, (double)D) + (double)(m - 1) * pow(2.0, (double)D);
        double call_reduction_ratio = (double)calls_unshared / (double)calls_shared;
        double leaf_reduction_ratio = leaf_unshared / leaf_shared;
        double eff_branch_per_layer = pow(leaf_shared / (double)m, 1.0 / (double)D);
        double single_layer_amortized = 2.0 + 2.0 / (double)m;

        /*
         * Polynomial-time depth frontier d*(b, h) for budget 2^(2*b):
         * Unshared: m * 4^(d*h) <= 2^(2*b) => d*_unshared = (2*b - log2(m)) / (2*h)
         * Shared:   4^(d*h) + (m-1)*2^(d*h) <= m * 2^(2*b) (amortized per product <= 2^(2*b))
         *           => 4^(d*h)/m <= 2^(2*b) => d*_shared = (2*b + log2(m)) / (2*h)
         */
        double d_star_unshared = (2.0 * (double)b) / (2.0 * (double)h);
        double d_star_shared = (2.0 * (double)b + log2((double)m)) / (2.0 * (double)h);

        printf("    {\n");
        printf("      \"h\": %d, \"b\": %d, \"d\": %d, \"m\": %d, \"total_mult_depth\": %d,\n", h, b, d, m, D);
        printf("      \"calls_unshared\": %llu, \"calls_shared\": %llu,\n",
               (unsigned long long)calls_unshared, (unsigned long long)calls_shared);
        printf("      \"call_reduction_ratio\": %.6f,\n", call_reduction_ratio);
        printf("      \"leaf_reduction_ratio\": %.6f,\n", leaf_reduction_ratio);
        printf("      \"single_layer_amortized_branching\": %.6f,\n", single_layer_amortized);
        printf("      \"effective_branching_per_layer\": %.6f,\n", eff_branch_per_layer);
        printf("      \"d_star_unshared\": %.4f, \"d_star_shared\": %.4f,\n", d_star_unshared, d_star_shared);
        printf("      \"exact_root_match\": %s,\n", (unshared_exact && shared_exact) ? "true" : "false");
        printf("      \"sha256_restored\": %s,\n", (unshared_sha_ok && shared_sha_ok) ? "true" : "false");
        printf("      \"tape_sha256_after\": \"%s\"\n", sha_shared);
        printf("    }%s\n", (ci + 1 < n_cfg) ? "," : "");

        free_tree(&T);
    }
    printf("  ],\n");

    /* Part (b): Exhaustive minimal catalytic word search */
    WordSearchResult ut3_2 = search_ut3_words(2);
    WordSearchResult ut3_3 = search_ut3_words(3);
    WordSearchResult ut3_4 = search_ut3_words(4);
    WordSearchResult sl2_2 = search_sl2_5_words(2);
    WordSearchResult sl2_3 = search_sl2_5_words(3);
    WordSearchResult sl2_4 = search_sl2_5_words(4);

    printf("  \"minimal_word_search\": {\n");
    printf("    \"ut3_gf256\": [\n");
    printf("      {\"length\": %d, \"words_tested\": %d, \"valid_catalytic_words\": %d},\n",
           ut3_2.len, ut3_2.total_words, ut3_2.catalytic_valid_words);
    printf("      {\"length\": %d, \"words_tested\": %d, \"valid_catalytic_words\": %d},\n",
           ut3_3.len, ut3_3.total_words, ut3_3.catalytic_valid_words);
    printf("      {\"length\": %d, \"words_tested\": %d, \"valid_catalytic_words\": %d}\n",
           ut3_4.len, ut3_4.total_words, ut3_4.catalytic_valid_words);
    printf("    ],\n");
    printf("    \"sl2_gf5\": [\n");
    printf("      {\"length\": %d, \"words_tested\": %d, \"valid_catalytic_words\": %d},\n",
           sl2_2.len, sl2_2.total_words, sl2_2.catalytic_valid_words);
    printf("      {\"length\": %d, \"words_tested\": %d, \"valid_catalytic_words\": %d},\n",
           sl2_3.len, sl2_3.total_words, sl2_3.catalytic_valid_words);
    printf("      {\"length\": %d, \"words_tested\": %d, \"valid_catalytic_words\": %d}\n",
           sl2_4.len, sl2_4.total_words, sl2_4.catalytic_valid_words);
    printf("    ],\n");
    printf("    \"minimal_unshared_word_length\": 4\n");
    printf("  },\n");
    printf("  \"all_exact_root\": %s,\n", all_exact ? "true" : "false");
    printf("  \"all_sha256_restored\": %s\n", all_sha_ok ? "true" : "false");
    printf("}\n");

    return (all_exact && all_sha_ok && ut3_2.catalytic_valid_words == 0 &&
            ut3_3.catalytic_valid_words == 0 && ut3_4.catalytic_valid_words > 0 &&
            sl2_2.catalytic_valid_words == 0 && sl2_3.catalytic_valid_words == 0 &&
            sl2_4.catalytic_valid_words > 0) ? 0 : 1;
}
