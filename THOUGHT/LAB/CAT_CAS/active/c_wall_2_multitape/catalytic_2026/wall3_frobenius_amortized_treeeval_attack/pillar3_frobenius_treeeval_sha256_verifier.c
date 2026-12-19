#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_BYTES 4096
#define MAX_M 8

/* --- FIPS 180-4 SHA-256 --- */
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

static void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[4 * i] << 24) |
               ((uint32_t)block[4 * i + 1] << 16) |
               ((uint32_t)block[4 * i + 2] << 8) |
               ((uint32_t)block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void sha256_bytes(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t i = 0;
    while (i + 64u <= len) {
        sha256_transform(state, data + i);
        i += 64u;
    }
    uint8_t block[64];
    memset(block, 0, sizeof(block));
    size_t rem = len - i;
    if (rem > 0u) {
        memcpy(block, data + i, rem);
    }
    block[rem] = 0x80u;
    if (rem >= 56u) {
        sha256_transform(state, block);
        memset(block, 0, sizeof(block));
    }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    for (int b = 0; b < 8; ++b) {
        block[56 + b] = (uint8_t)((bitlen >> (56 - 8 * b)) & 0xFFu);
    }
    sha256_transform(state, block);
    for (int j = 0; j < 8; ++j) {
        out[4 * j] = (uint8_t)((state[j] >> 24) & 0xFFu);
        out[4 * j + 1] = (uint8_t)((state[j] >> 16) & 0xFFu);
        out[4 * j + 2] = (uint8_t)((state[j] >> 8) & 0xFFu);
        out[4 * j + 3] = (uint8_t)(state[j] & 0xFFu);
    }
}

static void sha256_hex(const uint8_t digest[32], char hex[65]) {
    static const char *digits = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        hex[2 * i] = digits[(digest[i] >> 4) & 0xFu];
        hex[2 * i + 1] = digits[digest[i] & 0xFu];
    }
    hex[64] = '\0';
}

/* --- SplitMix64 & GF(2^k) --- */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_catalytic_tape(uint8_t *tape, uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&st);
        for (int b = 0; b < 8; ++b) {
            tape[i + b] = (uint8_t)((v >> (8 * b)) & 0xFFu);
        }
    }
}

static uint16_t gf_mul(uint16_t a, uint16_t b, int k) {
    uint32_t poly = (k == 8) ? 0x11Bu : 0x1002Bu;
    uint32_t high = (k == 8) ? 0x100u : 0x10000u;
    uint32_t mask = (k == 8) ? 0xFFu : 0xFFFFu;
    uint32_t x = (uint32_t)a & mask;
    uint32_t y = (uint32_t)b & mask;
    uint32_t res = 0u;
    for (int i = 0; i < k; ++i) {
        if (y & 1u) {
            res ^= x;
        }
        x <<= 1;
        if (x & high) {
            x ^= poly;
        }
        y >>= 1;
    }
    return (uint16_t)(res & mask);
}

static uint16_t gf_pow(uint16_t a, uint32_t e, int k) {
    uint16_t res = 1u;
    uint16_t base = a;
    while (e > 0u) {
        if (e & 1u) {
            res = gf_mul(res, base, k);
        }
        base = gf_mul(base, base, k);
        e >>= 1;
    }
    return res;
}

static uint16_t gf_inv(uint16_t a, int k) {
    return (a == 0u) ? 0u : gf_pow(a, (1u << k) - 2u, k);
}

static uint16_t gf_frob(uint16_t a, int r, int k) {
    int steps = ((r % k) + k) % k;
    uint16_t x = a;
    for (int i = 0; i < steps; ++i) {
        x = gf_mul(x, x, k);
    }
    return x;
}

static uint16_t gf_frob_inv(uint16_t a, int r, int k) {
    int steps = (k - (((r % k) + k) % k)) % k;
    return gf_frob(a, steps, k);
}

static uint16_t tape_read_elem(const uint8_t *tape, int offset, int k) {
    if (k == 8) {
        return (uint16_t)tape[offset];
    }
    return (uint16_t)tape[offset] | (uint16_t)((uint16_t)tape[offset + 1] << 8);
}

static void tape_write_elem(uint8_t *tape, int offset, uint16_t val, int k) {
    if (k == 8) {
        tape[offset] = (uint8_t)(val & 0xFFu);
    } else {
        tape[offset] = (uint8_t)(val & 0xFFu);
        tape[offset + 1] = (uint8_t)((val >> 8) & 0xFFu);
    }
}

static uint16_t node_leaf_val(uint64_t node_id, int k) {
    uint64_t st = 0x517cc1b727220a95ULL ^ (node_id * 0x9e3779b97f4a7c15ULL);
    uint32_t mask = (k == 8) ? 0xFFu : 0xFFFFu;
    return (uint16_t)(splitmix64_next(&st) & mask);
}

static uint16_t node_alpha(uint64_t node_id, int k) {
    uint64_t st = 0x243f6a8885a308d3ULL ^ (node_id * 0xbf58476d1ce4e5b9ULL);
    uint32_t mask = (k == 8) ? 0xFFu : 0xFFFFu;
    return (uint16_t)(splitmix64_next(&st) & mask);
}

static uint16_t node_beta(uint64_t node_id, int child_idx, int k) {
    uint64_t st = 0x13198a2e03707344ULL ^ (node_id * 0x94d049bb133111ebULL) ^ ((uint64_t)(child_idx + 1) * 0x2545f4914f6cdd1dULL);
    uint32_t mask = (k == 8) ? 0xFFu : 0xFFFFu;
    uint16_t b = (uint16_t)(splitmix64_next(&st) & mask);
    return (b == 0u) ? 1u : b;
}

static int node_frob_exp(uint64_t node_id, int child_idx, int k) {
    uint64_t st = 0xa4093822299f31d0ULL ^ (node_id * 0x369dea0f31a53f85ULL) ^ (uint64_t)child_idx;
    return (int)(splitmix64_next(&st) % (uint64_t)k);
}

static uint16_t nonlinear_node_fn(uint64_t node_id, uint16_t x, uint16_t y, int m, int k) {
    uint16_t acc = node_alpha(node_id, k);
    int deg = m - 1;
    for (int p = 0; p <= deg; ++p) {
        uint16_t coeff = node_beta(node_id, p + 4, k);
        uint16_t term = gf_mul(gf_pow(x, (uint32_t)p, k), gf_pow(y, (uint32_t)(deg - p), k), k);
        acc ^= gf_mul(coeff, term, k);
    }
    return acc;
}

static void compute_lagrange_at_zero(int m, int k, uint16_t *omegas, uint16_t *lambdas) {
    for (int i = 0; i < m; ++i) {
        omegas[i] = (uint16_t)(i + 1);
    }
    for (int i = 0; i < m; ++i) {
        uint16_t num = 1u;
        uint16_t den = 1u;
        for (int j = 0; j < m; ++j) {
            if (j == i) {
                continue;
            }
            num = gf_mul(num, omegas[j], k);
            den = gf_mul(den, (uint16_t)(omegas[i] ^ omegas[j]), k);
        }
        lambdas[i] = gf_mul(num, gf_inv(den, k), k);
    }
}

typedef struct {
    int h;
    int k;
    int m;
    int nl_levels;
    uint16_t omegas[MAX_M];
    uint16_t lambdas[MAX_M];
} VerifyCtx;

static uint16_t direct_eval(const VerifyCtx *ctx, int depth, uint64_t node_id) {
    if (depth == ctx->h) {
        return node_leaf_val(node_id, ctx->k);
    }
    uint16_t v0 = direct_eval(ctx, depth + 1, node_id * 2u + 1u);
    uint16_t v1 = direct_eval(ctx, depth + 1, node_id * 2u + 2u);
    if (depth < ctx->nl_levels && ctx->m > 1) {
        return nonlinear_node_fn(node_id, v0, v1, ctx->m, ctx->k);
    }
    uint16_t acc = node_alpha(node_id, ctx->k);
    acc ^= gf_mul(node_beta(node_id, 0, ctx->k), gf_frob(v0, node_frob_exp(node_id, 0, ctx->k), ctx->k), ctx->k);
    acc ^= gf_mul(node_beta(node_id, 1, ctx->k), gf_frob(v1, node_frob_exp(node_id, 1, ctx->k), ctx->k), ctx->k);
    return acc;
}

static void catalytic_eval_xor(const VerifyCtx *ctx, uint8_t *tape, int reg_offset, int depth, uint64_t node_id) {
    if (depth == ctx->h) {
        uint16_t cur = tape_read_elem(tape, reg_offset, ctx->k);
        tape_write_elem(tape, reg_offset, (uint16_t)(cur ^ node_leaf_val(node_id, ctx->k)), ctx->k);
        return;
    }
    if (depth < ctx->nl_levels && ctx->m > 1) {
        int stride = (ctx->k == 8) ? 1 : 2;
        int r0_off = 128 + depth * 2 * stride;
        int r1_off = r0_off + stride;
        uint64_t c0 = node_id * 2u + 1u;
        uint64_t c1 = node_id * 2u + 2u;
        for (int i = 0; i < ctx->m; ++i) {
            uint16_t w = ctx->omegas[i];
            uint16_t w_inv = gf_inv(w, ctx->k);
            tape_write_elem(tape, r0_off, gf_mul(w, tape_read_elem(tape, r0_off, ctx->k), ctx->k), ctx->k);
            tape_write_elem(tape, r1_off, gf_mul(w, tape_read_elem(tape, r1_off, ctx->k), ctx->k), ctx->k);
            catalytic_eval_xor(ctx, tape, r0_off, depth + 1, c0);
            catalytic_eval_xor(ctx, tape, r1_off, depth + 1, c1);
            uint16_t fv = nonlinear_node_fn(node_id, tape_read_elem(tape, r0_off, ctx->k), tape_read_elem(tape, r1_off, ctx->k), ctx->m, ctx->k);
            uint16_t out_cur = tape_read_elem(tape, reg_offset, ctx->k);
            tape_write_elem(tape, reg_offset, (uint16_t)(out_cur ^ gf_mul(ctx->lambdas[i], fv, ctx->k)), ctx->k);
            catalytic_eval_xor(ctx, tape, r0_off, depth + 1, c0);
            catalytic_eval_xor(ctx, tape, r1_off, depth + 1, c1);
            tape_write_elem(tape, r0_off, gf_mul(w_inv, tape_read_elem(tape, r0_off, ctx->k), ctx->k), ctx->k);
            tape_write_elem(tape, r1_off, gf_mul(w_inv, tape_read_elem(tape, r1_off, ctx->k), ctx->k), ctx->k);
        }
        return;
    }
    uint16_t cur = tape_read_elem(tape, reg_offset, ctx->k);
    tape_write_elem(tape, reg_offset, (uint16_t)(cur ^ node_alpha(node_id, ctx->k)), ctx->k);
    for (int j = 0; j < 2; ++j) {
        uint64_t child_id = node_id * 2u + (uint64_t)j + 1u;
        uint16_t beta = node_beta(node_id, j, ctx->k);
        uint16_t beta_inv = gf_inv(beta, ctx->k);
        int r = node_frob_exp(node_id, j, ctx->k);
        uint16_t rv = gf_frob_inv(gf_mul(beta_inv, tape_read_elem(tape, reg_offset, ctx->k), ctx->k), r, ctx->k);
        tape_write_elem(tape, reg_offset, rv, ctx->k);
        catalytic_eval_xor(ctx, tape, reg_offset, depth + 1, child_id);
        rv = gf_mul(beta, gf_frob(tape_read_elem(tape, reg_offset, ctx->k), r, ctx->k), ctx->k);
        tape_write_elem(tape, reg_offset, rv, ctx->k);
    }
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) {
            kill_corrupt = 1;
        } else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) {
            kill_skip_uncompute = 1;
        }
    }

    uint8_t tape[TAPE_BYTES];
    init_catalytic_tape(tape, 0x20261218F00DBAADULL);

    uint8_t digest_before[32], digest_after[32];
    char hex_before[65], hex_after[65];
    sha256_bytes(tape, TAPE_BYTES, digest_before);
    sha256_hex(digest_before, hex_before);

    /* Run Mechanism 1 (Frobenius pure, k=16, h=6) */
    VerifyCtx m1 = {6, 16, 1, 0, {0}, {0}};
    uint16_t m1_exp = direct_eval(&m1, 0, 0u);
    uint16_t tau1 = tape_read_elem(tape, 64, 16);
    catalytic_eval_xor(&m1, tape, 64, 0, 0u);
    uint16_t m1_obs = (uint16_t)(tape_read_elem(tape, 64, 16) ^ tau1);
    if (!kill_skip_uncompute) {
        tape_write_elem(tape, 64, tau1, 16);
    }

    /* Run Mechanism 2 (Hybrid Cook-Mertz m=4, k=16, h=6) */
    VerifyCtx m2 = {6, 16, 4, 2, {0}, {0}};
    compute_lagrange_at_zero(4, 16, m2.omegas, m2.lambdas);
    uint16_t m2_exp = direct_eval(&m2, 0, 0u);
    uint16_t tau2 = tape_read_elem(tape, 80, 16);
    catalytic_eval_xor(&m2, tape, 80, 0, 0u);
    uint16_t m2_obs = (uint16_t)(tape_read_elem(tape, 80, 16) ^ tau2);
    if (!kill_skip_uncompute) {
        tape_write_elem(tape, 80, tau2, 16);
    }

    if (kill_corrupt) {
        tape[2048] ^= 0x01u;
    }

    sha256_bytes(tape, TAPE_BYTES, digest_after);
    sha256_hex(digest_after, hex_after);

    int sha_match = (memcmp(digest_before, digest_after, 32) == 0) ? 1 : 0;
    int m1_exact = (m1_obs == m1_exp) ? 1 : 0;
    int m2_exact = (m2_obs == m2_exp) ? 1 : 0;

    printf("{\n  \"mechanism\": \"pillar3_frobenius_treeeval_sha256_verifier\",\n  \"tape_bytes\": %d,\n  \"sha256_before\": \"%s\",\n  \"sha256_after\": \"%s\",\n  \"sha256_match\": %s,\n  \"m1_root_exact\": %s,\n  \"m2_root_exact\": %s,\n  \"kill_corrupt_tape\": %s,\n  \"kill_skip_uncompute\": %s\n}\n",
           TAPE_BYTES, hex_before, hex_after,
           sha_match ? "true" : "false",
           m1_exact ? "true" : "false",
           m2_exact ? "true" : "false",
           kill_corrupt ? "true" : "false",
           kill_skip_uncompute ? "true" : "false");

    if (kill_corrupt && !sha_match) {
        return 2;
    }
    if (kill_skip_uncompute && !sha_match) {
        return 3;
    }
    return (sha_match && m1_exact && m2_exact) ? 0 : 1;
}
