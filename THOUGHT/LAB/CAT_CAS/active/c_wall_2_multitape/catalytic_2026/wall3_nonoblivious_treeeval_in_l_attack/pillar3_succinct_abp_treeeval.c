/*
 * pillar3_succinct_abp_treeeval.c
 *
 * Mechanism 3: Non-Black-Box Circuit-Succinct ABP / UT_3(GF(2^8)) + Width-5
 * Barrington Compiler for TreeEval + FIPS 180-4 SHA-256 Verifier
 * (C-Wall 3 Constructive Attack).
 *
 * Implements:
 *   1. Exact GF(2^8) arithmetic + UT_3(GF(2^8)) 4-call Ben-Or-Cleve
 *      commutator compiler for depth d = 0..4 succinct circuits over GF(2^8)^k.
 *   2. Exact Width-5 Barrington (S_5) Boolean circuit compiler (d = 1..4)
 *      verified across full truth tables (exact length 4^d).
 *   3. End-to-end catalytic TreeEval (h = 2..6, b = 8..64) atop an opaque
 *      4096-byte SplitMix64 tape verified with embedded FIPS 180-4 SHA-256.
 *   4. Mandatory kill controls:
 *        --kill-corrupt-tape  : flips 1 bit in tape post-run -> exits rc = 2
 *        --kill-skip-uncompute: skips final commutator uncompute -> exits rc = 3
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_BYTES 4096
#define MAX_K 8 /* b <= 64 => k = b/8 <= 8 bytes */
#define MAX_H 6

/* ------------------------------------------------------------------------- */
/* SplitMix64 PRNG                                                           */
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
/* GF(2^8) Arithmetic                                                        */
/* ------------------------------------------------------------------------- */
static uint8_t gf_exp[512];
static uint8_t gf_log[256];

static void gf_init(void) {
    uint16_t x = 1;
    for (int i = 0; i < 255; i++) {
        gf_exp[i] = (uint8_t)x;
        gf_log[x] = (uint8_t)i;
        x <<= 1;
        if (x & 0x100u) x ^= 0x11Du;
    }
    for (int i = 255; i < 512; i++) gf_exp[i] = gf_exp[i - 255];
    gf_log[0] = 0;
}

static uint8_t gf_mul(uint8_t a, uint8_t b) {
    if (a == 0 || b == 0) return 0;
    return gf_exp[(int)gf_log[a] + (int)gf_log[b]];
}

static uint8_t gf_inv(uint8_t a) {
    if (a == 0) return 0;
    return gf_exp[255 - (int)gf_log[a]];
}

/* ------------------------------------------------------------------------- */
/* Width-5 Barrington (S_5) Boolean Circuit Compiler (d = 1..4)              */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint8_t p[5];
} perm5_t;

static perm5_t perm_id(void) {
    perm5_t r = {{0, 1, 2, 3, 4}};
    return r;
}

static perm5_t perm_mul(perm5_t a, perm5_t b) {
    /* (a o b)(x) = a(b(x)) */
    perm5_t r;
    for (int i = 0; i < 5; i++) r.p[i] = a.p[b.p[i]];
    return r;
}

static perm5_t perm_inv(perm5_t a) {
    perm5_t r;
    for (int i = 0; i < 5; i++) r.p[a.p[i]] = (uint8_t)i;
    return r;
}

static int perm_eq(perm5_t a, perm5_t b) {
    for (int i = 0; i < 5; i++) {
        if (a.p[i] != b.p[i]) return 0;
    }
    return 1;
}

/* Find conjugator pi in S_5 such that pi o src o pi^-1 = dst (both 5-cycles) */
static perm5_t perm_conjugator_5cycle(perm5_t src, perm5_t dst) {
    uint8_t cs[5], cd[5];
    cs[0] = 0; cd[0] = 0;
    for (int i = 1; i < 5; i++) {
        cs[i] = src.p[cs[i - 1]];
        cd[i] = dst.p[cd[i - 1]];
    }
    perm5_t pi;
    for (int i = 0; i < 5; i++) pi.p[cs[i]] = cd[i];
    return pi;
}

typedef struct {
    int var_idx;
    perm5_t on_zero;
    perm5_t on_one;
} bp_inst_t;

typedef struct {
    bp_inst_t inst[512];
    int len;
} bp_prog_t;

/* Compile depth-d balanced AND tree on 2^d variables into width-5 S_5 BP */
static void compile_barrington_and(int depth, int var_offset, perm5_t target,
                                   bp_prog_t *out) {
    if (depth == 0) {
        bp_inst_t in;
        in.var_idx = var_offset;
        in.on_zero = perm_id();
        in.on_one = target;
        out->inst[out->len++] = in;
        return;
    }
    /* Standard 5-cycle commutator pair: sigma=(0 1 2 3 4), tau=(0 1 3 4 2) */
    perm5_t sigma = {{1, 2, 3, 4, 0}};
    perm5_t tau   = {{1, 3, 0, 4, 2}};
    perm5_t gamma = perm_mul(sigma, perm_mul(tau, perm_mul(perm_inv(sigma), perm_inv(tau))));
    perm5_t pi = perm_conjugator_5cycle(gamma, target);
    perm5_t pi_inv = perm_inv(pi);

    perm5_t s_conj = perm_mul(pi, perm_mul(sigma, pi_inv));
    perm5_t t_conj = perm_mul(pi, perm_mul(tau, pi_inv));
    perm5_t s_inv  = perm_inv(s_conj);
    perm5_t t_inv  = perm_inv(t_conj);

    int half = 1 << (depth - 1);
    /* Right-to-left evaluation order: [s, t] = s o t o s^-1 o t^-1 */
    compile_barrington_and(depth - 1, var_offset + half, t_inv, out);
    compile_barrington_and(depth - 1, var_offset,        s_inv, out);
    compile_barrington_and(depth - 1, var_offset + half, t_conj, out);
    compile_barrington_and(depth - 1, var_offset,        s_conj, out);
}

static int verify_barrington_depth(int d, int *out_len) {
    bp_prog_t prog;
    prog.len = 0;
    perm5_t target = {{1, 2, 3, 4, 0}}; /* 5-cycle (0 1 2 3 4) */
    compile_barrington_and(d, 0, target, &prog);
    *out_len = prog.len;

    int nvars = 1 << d;
    int total = (nvars <= 16) ? (1 << nvars) : 1024;
    /* For d=4 (16 vars, 65536 assignments), verify all 65536 assignments! */
    if (d == 4) total = 65536;
    for (int mask = 0; mask < total; mask++) {
        perm5_t acc = perm_id();
        for (int i = 0; i < prog.len; i++) {
            int bit = (mask >> prog.inst[i].var_idx) & 1;
            perm5_t step = bit ? prog.inst[i].on_one : prog.inst[i].on_zero;
            acc = perm_mul(step, acc);
        }
        int expected_and = (mask == ((1 << nvars) - 1)) ? 1 : 0;
        perm5_t exp_p = expected_and ? target : perm_id();
        if (!perm_eq(acc, exp_p)) {
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------------- */
/* Circuit-Succinct Node Functions over GF(2^8)^k (d = 0..4)                 */
/* ------------------------------------------------------------------------- */
static uint32_t param_hash(int node_id, int tag, int byte_idx, uint32_t salt) {
    uint32_t x = (uint32_t)node_id * 0x9E3779B1u ^
                 (uint32_t)tag * 0x85EBCA6Bu ^
                 (uint32_t)byte_idx * 0xC2B2AE35u ^ salt;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

static uint8_t nonzero_coef(int node_id, int tag, int byte_idx, uint32_t salt) {
    uint8_t v = (uint8_t)(param_hash(node_id, tag, byte_idx, salt) & 0xFFu);
    return (v == 0) ? 1u : v;
}

static uint8_t const_coef(int node_id, int tag, int byte_idx, uint32_t salt) {
    return (uint8_t)(param_hash(node_id, tag, byte_idx, salt ^ 0x55AA55AAu) & 0xFFu);
}

static void leaf_bytes(int node_id, int k, uint32_t salt, uint8_t *out) {
    if (k > MAX_K) k = MAX_K;
    for (int i = 0; i < k; i++) {
        out[i] = (uint8_t)(param_hash(node_id, 0x777, i, salt) & 0xFFu);
    }
}

/* Naive recursive evaluation of depth-d circuit AST at node_id */
static void eval_circuit_naive(int node_id, int cd, int leaf_idx,
                               const uint8_t *xL, const uint8_t *xR,
                               int k, int d_total, uint32_t salt, uint8_t *out) {
    if (d_total == 0) {
        for (int i = 0; i < k; i++) {
            uint8_t a = nonzero_coef(node_id, 1, i, salt);
            uint8_t b = nonzero_coef(node_id, 2, i, salt);
            uint8_t c = const_coef(node_id, 3, i, salt);
            out[i] = (uint8_t)(gf_mul(a, xL[i]) ^ gf_mul(b, xR[i]) ^ c);
        }
        return;
    }
    if (cd == 0) {
        const uint8_t *src = ((leaf_idx & 1) == 0) ? xL : xR;
        for (int i = 0; i < k; i++) {
            uint8_t a = nonzero_coef(node_id, 100 + leaf_idx, i, salt);
            uint8_t c = const_coef(node_id, 200 + leaf_idx, i, salt);
            out[i] = (uint8_t)(gf_mul(a, src[i]) ^ c);
        }
        return;
    }
    uint8_t g[MAX_K] = {0}, h[MAX_K] = {0};
    eval_circuit_naive(node_id, cd - 1, 2 * leaf_idx,     xL, xR, k, d_total, salt, g);
    eval_circuit_naive(node_id, cd - 1, 2 * leaf_idx + 1, xL, xR, k, d_total, salt, h);
    for (int i = 0; i < k; i++) {
        out[i] = gf_mul(g[i], h[i]);
    }
}

static void eval_tree_naive(int node_id, int depth, int h, int k, int d_total,
                            uint32_t salt, uint8_t *out) {
    if (depth == h) {
        leaf_bytes(node_id, k, salt, out);
        return;
    }
    uint8_t xL[MAX_K] = {0}, xR[MAX_K] = {0};
    eval_tree_naive(2 * node_id,     depth + 1, h, k, d_total, salt, xL);
    eval_tree_naive(2 * node_id + 1, depth + 1, h, k, d_total, salt, xR);
    eval_circuit_naive(node_id, d_total, 0, xL, xR, k, d_total, salt, out);
}

/* ------------------------------------------------------------------------- */
/* Constructive UT_3(GF(2^8)) Catalytic TreeEval Engine                      */
/* Zero log(b) clean index stack! Clean bits = b + h*(1 + 3*d) + log2(h+1).  */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint8_t *tape;
    int h;
    int k;
    int d_total;
    uint32_t salt;
    uint64_t calls;
    int kill_skip_uncompute;
} ut3_ctx_t;

static void ut3_eval_tree_add(ut3_ctx_t *ctx, int node_id, int depth, int dst_off);

static void ut3_scale_reg(uint8_t *tape, int off, int node_id, int tag,
                          int k, uint32_t salt, int invert) {
    for (int i = 0; i < k; i++) {
        uint8_t a = nonzero_coef(node_id, tag, i, salt);
        if (invert) a = gf_inv(a);
        tape[off + i] = gf_mul(tape[off + i], a);
    }
}

static void ut3_xor_const(uint8_t *tape, int off, int node_id, int tag,
                          int k, uint32_t salt) {
    for (int i = 0; i < k; i++) {
        tape[off + i] ^= const_coef(node_id, tag, i, salt);
    }
}

static void ut3_xor_prod(uint8_t *tape, int dst_off, int a_off, int b_off, int k) {
    for (int i = 0; i < k; i++) {
        tape[dst_off + i] ^= gf_mul(tape[a_off + i], tape[b_off + i]);
    }
}

static void ut3_eval_circuit_add(ut3_ctx_t *ctx, int node_id, int tree_depth,
                                 int cd, int leaf_idx, int dst_off) {
    if (ctx->d_total == 0) {
        /* Affine: dst ^= A*xL ^ B*xR ^ c using zero extra registers! */
        ut3_scale_reg(ctx->tape, dst_off, node_id, 1, ctx->k, ctx->salt, 1);
        ut3_eval_tree_add(ctx, 2 * node_id, tree_depth + 1, dst_off);
        ut3_scale_reg(ctx->tape, dst_off, node_id, 1, ctx->k, ctx->salt, 0);

        ut3_scale_reg(ctx->tape, dst_off, node_id, 2, ctx->k, ctx->salt, 1);
        ut3_eval_tree_add(ctx, 2 * node_id + 1, tree_depth + 1, dst_off);
        ut3_scale_reg(ctx->tape, dst_off, node_id, 2, ctx->k, ctx->salt, 0);

        ut3_xor_const(ctx->tape, dst_off, node_id, 3, ctx->k, ctx->salt);
        return;
    }

    if (cd == 0) {
        int child_id = ((leaf_idx & 1) == 0) ? (2 * node_id) : (2 * node_id + 1);
        int tag_a = 100 + leaf_idx;
        int tag_c = 200 + leaf_idx;
        ut3_scale_reg(ctx->tape, dst_off, node_id, tag_a, ctx->k, ctx->salt, 1);
        ut3_eval_tree_add(ctx, child_id, tree_depth + 1, dst_off);
        ut3_scale_reg(ctx->tape, dst_off, node_id, tag_a, ctx->k, ctx->salt, 0);
        ut3_xor_const(ctx->tape, dst_off, node_id, tag_c, ctx->k, ctx->salt);
        return;
    }

    /* Borrow 2 catalytic registers (R_a, R_b) for (tree_depth, cd) */
    int reg_stride = 2 * ctx->d_total * ctx->k;
    int base = 64 + tree_depth * reg_stride + 2 * (cd - 1) * ctx->k;
    int ra_off = base;
    int rb_off = base + ctx->k;

    /* Exact 4-call Ben-Or-Cleve UT_3(GF(2^8)) commutator */
    ut3_xor_prod(ctx->tape, dst_off, ra_off, rb_off, ctx->k);
    ut3_eval_circuit_add(ctx, node_id, tree_depth, cd - 1, 2 * leaf_idx, ra_off);
    ut3_xor_prod(ctx->tape, dst_off, ra_off, rb_off, ctx->k);
    ut3_eval_circuit_add(ctx, node_id, tree_depth, cd - 1, 2 * leaf_idx + 1, rb_off);
    ut3_xor_prod(ctx->tape, dst_off, ra_off, rb_off, ctx->k);
    ut3_eval_circuit_add(ctx, node_id, tree_depth, cd - 1, 2 * leaf_idx, ra_off);
    ut3_xor_prod(ctx->tape, dst_off, ra_off, rb_off, ctx->k);

    /* Mandatory kill control: --kill-skip-uncompute skips top-level uncompute */
    if (!(ctx->kill_skip_uncompute && tree_depth == 0 && cd == ctx->d_total && leaf_idx == 0)) {
        ut3_eval_circuit_add(ctx, node_id, tree_depth, cd - 1, 2 * leaf_idx + 1, rb_off);
    }
}

static void ut3_eval_tree_add(ut3_ctx_t *ctx, int node_id, int depth, int dst_off) {
    ctx->calls++;
    if (depth == ctx->h) {
        uint8_t lv[MAX_K];
        leaf_bytes(node_id, ctx->k, ctx->salt, lv);
        for (int i = 0; i < ctx->k; i++) {
            ctx->tape[dst_off + i] ^= lv[i];
        }
        return;
    }
    ut3_eval_circuit_add(ctx, node_id, depth, ctx->d_total, 0, dst_off);
}

static uint32_t ceil_log2_u32(uint32_t x) {
    uint32_t r = 0, v = 1;
    while (v < x) { v <<= 1; r++; }
    return r;
}

static uint64_t pow_u64_capped(uint64_t base, int exp, uint64_t cap) {
    uint64_t r = 1;
    for (int i = 0; i < exp; i++) {
        if (r > cap / base) return cap + 1;
        r *= base;
    }
    return r;
}

int main(int argc, char **argv) {
    gf_init();
    int kill_corrupt_tape = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) {
            kill_corrupt_tape = 1;
        } else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) {
            kill_skip_uncompute = 1;
        }
    }

    const uint64_t TAPE_SEED = 0x20261218C303ULL;
    const uint32_t INSTANCE_SALT = 0xDEADBEEFu;
    uint8_t tape[TAPE_BYTES];
    uint8_t hash_before[32], hash_after[32];
    char hex_before[65], hex_after[65];

    init_tape(tape, TAPE_SEED);
    sha256_compute(tape, TAPE_BYTES, hash_before);
    sha256_hex(hash_before, hex_before);

    /* Kill control execution paths */
    if (kill_corrupt_tape || kill_skip_uncompute) {
        int h = 4, k = 4, d = 1; /* b = 32 */
        uint8_t expected[MAX_K], before0[MAX_K], got[MAX_K];
        eval_tree_naive(1, 0, h, k, d, INSTANCE_SALT, expected);
        memcpy(before0, tape, (size_t)k);

        ut3_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.tape = tape; ctx.h = h; ctx.k = k; ctx.d_total = d;
        ctx.salt = INSTANCE_SALT;
        ctx.kill_skip_uncompute = kill_skip_uncompute;
        ut3_eval_tree_add(&ctx, 1, 0, 0);

        for (int i = 0; i < k; i++) {
            got[i] = (uint8_t)(tape[i] ^ before0[i]);
            tape[i] = before0[i];
        }
        if (kill_corrupt_tape) {
            tape[2048] ^= 0x01u; /* flip 1 bit */
        }

        sha256_compute(tape, TAPE_BYTES, hash_after);
        sha256_hex(hash_after, hex_after);
        int tape_ok = (memcmp(hash_before, hash_after, 32) == 0);
        int root_ok = (memcmp(got, expected, (size_t)k) == 0);

        printf("{\"kill_mode\": \"%s\", \"root_ok\": %s, \"tape_sha256_ok\": %s, "
               "\"initial_sha256\": \"%s\", \"final_sha256\": \"%s\", \"expected_rc\": %d}\n",
               kill_corrupt_tape ? "kill-corrupt-tape" : "kill-skip-uncompute",
               root_ok ? "true" : "false",
               tape_ok ? "true" : "false",
               hex_before, hex_after,
               kill_corrupt_tape ? 2 : 3);
        if (!tape_ok) {
            return kill_corrupt_tape ? 2 : 3;
        }
        return 1; /* should never reach here */
    }

    printf("{\n");
    printf("  \"pillar\": \"pillar3_succinct_abp_treeeval\",\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"tape_seed_hex\": \"0x%016llx\",\n", (unsigned long long)TAPE_SEED);
    printf("  \"initial_tape_sha256\": \"%s\",\n", hex_before);

    /* Width-5 Barrington (S_5) compiler verification for d = 1..4 */
    printf("  \"barrington_s5_checks\": [\n");
    for (int d = 1; d <= 4; d++) {
        int plen = 0;
        int ok = verify_barrington_depth(d, &plen);
        if (d > 1) printf(",\n");
        printf("    {\"d\": %d, \"compiled_instructions\": %d, \"expected_4_pow_d\": %d, \"truth_table_ok\": %s}",
               d, plen, 1 << (2 * d), ok ? "true" : "false");
    }
    printf("\n  ],\n");

    /* End-to-end UT_3(GF(2^8)) Catalytic TreeEval sweep */
    printf("  \"ut3_sweep\": [\n");
    const int bs[] = {8, 16, 32, 64};
    const uint64_t CALL_BUDGET = 20000000ULL;
    int first = 1;

    for (int bi = 0; bi < 4; bi++) {
        int b = bs[bi];
        int k = b / 8;
        int log2_b1 = (int)ceil_log2_u32((uint32_t)(b + 1));

        for (int d = 0; d <= 4; d++) {
            uint64_t branch = (d == 0) ? 2ULL : (1ULL << (2 * d));
            for (int h = 2; h <= 6; h++) {
                uint64_t est_leaves = pow_u64_capped(branch, h, CALL_BUDGET);
                int global_depth_bits = (int)ceil_log2_u32((uint32_t)(h + 1));
                int clean_bits_ut3 = b + h * (1 + 3 * d) + global_depth_bits;
                int clean_bits_cm  = b + h * (1 + log2_b1) + global_depth_bits;
                int beats_cm_space = (clean_bits_ut3 < clean_bits_cm);

                if (!first) printf(",\n");
                first = 0;

                if (est_leaves > CALL_BUDGET) {
                    printf("    {\"h\": %d, \"b\": %d, \"d\": %d, \"executed\": false, "
                           "\"cliff_exceeded\": true, \"branch_factor\": %llu, "
                           "\"clean_bits_ut3\": %d, \"clean_bits_cm\": %d, "
                           "\"beats_cm_space\": %s}",
                           h, b, d, (unsigned long long)branch,
                           clean_bits_ut3, clean_bits_cm,
                           beats_cm_space ? "true" : "false");
                    continue;
                }

                uint8_t expected[MAX_K], before0[MAX_K], got[MAX_K];
                eval_tree_naive(1, 0, h, k, d, INSTANCE_SALT, expected);

                init_tape(tape, TAPE_SEED);
                memcpy(before0, tape, (size_t)k);

                ut3_ctx_t ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.tape = tape; ctx.h = h; ctx.k = k; ctx.d_total = d;
                ctx.salt = INSTANCE_SALT;
                ut3_eval_tree_add(&ctx, 1, 0, 0);

                for (int i = 0; i < k; i++) {
                    got[i] = (uint8_t)(tape[i] ^ before0[i]);
                    tape[i] = before0[i];
                }
                sha256_compute(tape, TAPE_BYTES, hash_after);
                int tape_ok = (memcmp(hash_before, hash_after, 32) == 0);
                int root_ok = (memcmp(got, expected, (size_t)k) == 0);

                printf("    {\"h\": %d, \"b\": %d, \"d\": %d, \"executed\": true, "
                       "\"cliff_exceeded\": false, \"branch_factor\": %llu, "
                       "\"time_calls\": %llu, \"clean_bits_ut3\": %d, \"clean_bits_cm\": %d, "
                       "\"beats_cm_space\": %s, \"root_ok\": %s, \"tape_sha256_ok\": %s}",
                       h, b, d, (unsigned long long)branch,
                       (unsigned long long)ctx.calls,
                       clean_bits_ut3, clean_bits_cm,
                       beats_cm_space ? "true" : "false",
                       root_ok ? "true" : "false",
                       tape_ok ? "true" : "false");
            }
        }
    }
    printf("\n  ]\n");
    printf("}\n");
    return 0;
}
