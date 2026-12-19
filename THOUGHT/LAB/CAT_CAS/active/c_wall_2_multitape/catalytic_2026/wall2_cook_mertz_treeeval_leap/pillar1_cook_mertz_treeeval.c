/*
 * pillar1_cook_mertz_treeeval.c
 * Exact C99 Cook-Mertz (2024) Catalytic TreeEval Engine over GF(2^8) and GF(2^16)
 * with FIPS 180-4 SHA-256 catalytic tape integrity verification and kill controls.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar1_cook_mertz_treeeval.c -o pillar1 -lm
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * FIPS 180-4 SHA-256 Implementation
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
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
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

static void sha256_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    sha256_ctx_t ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, digest);
    for (int i = 0; i < 32; ++i) {
        out_hex[2 * i]     = HEX[(digest[i] >> 4) & 0x0f];
        out_hex[2 * i + 1] = HEX[digest[i] & 0x0f];
    }
    out_hex[64] = '\0';
}

static int sha256_self_test(void) {
    char hex[65];
    const char *msg = "abc";
    sha256_hex((const uint8_t *)msg, 3, hex);
    return strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0;
}

/* =========================================================================
 * SplitMix64 Deterministic PRNG
 * ========================================================================= */

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_catalytic_tape(uint8_t *buf, size_t len, uint64_t seed) {
    uint64_t st = seed;
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t w = splitmix64_next(&st);
        for (int k = 0; k < 8; ++k) {
            buf[i + (size_t)k] = (uint8_t)((w >> (8 * k)) & 0xffu);
        }
        i += 8;
    }
    if (i < len) {
        uint64_t w = splitmix64_next(&st);
        for (size_t k = 0; i + k < len; ++k) {
            buf[i + k] = (uint8_t)((w >> (8 * k)) & 0xffu);
        }
    }
}

/* =========================================================================
 * Exact Finite-Field Arithmetic: GF(2^8) and GF(2^16)
 * ========================================================================= */

static uint8_t gf8_exp[512];
static uint8_t gf8_log[256];

static uint16_t gf16_exp[131072];
static uint16_t gf16_log[65536];

static uint8_t gf8_mul_raw(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (int i = 0; i < 8; ++i) {
        if (b & 1u) r ^= a;
        uint8_t hi = a & 0x80u;
        a <<= 1;
        if (hi) a ^= 0x1bu; /* x^8 + x^4 + x^3 + x + 1 */
        b >>= 1;
    }
    return r;
}

static uint16_t gf16_mul_raw(uint16_t a, uint16_t b) {
    uint16_t r = 0;
    for (int i = 0; i < 16; ++i) {
        if (b & 1u) r ^= a;
        uint16_t hi = a & 0x8000u;
        a <<= 1;
        if (hi) a ^= 0x002du; /* x^16 + x^5 + x^3 + x^2 + 1 */
        b >>= 1;
    }
    return r;
}

static void init_fields(void) {
    /* GF(2^8) generator g = 0x03 (order 255) */
    uint8_t x8 = 1;
    for (int i = 0; i < 255; ++i) {
        gf8_exp[i] = x8;
        gf8_exp[i + 255] = x8;
        gf8_log[x8] = (uint8_t)i;
        x8 = gf8_mul_raw(x8, 0x03u);
    }
    gf8_log[0] = 0;

    /* GF(2^16) generator g = 0x0002 (order 65535) */
    uint16_t x16 = 1;
    for (int i = 0; i < 65535; ++i) {
        gf16_exp[i] = x16;
        gf16_exp[i + 65535] = x16;
        gf16_log[x16] = (uint16_t)i;
        x16 = gf16_mul_raw(x16, 0x0002u);
    }
    gf16_log[0] = 0;
}

static inline uint8_t gf8_mul(uint8_t a, uint8_t b) {
    if (a == 0 || b == 0) return 0;
    return gf8_exp[(int)gf8_log[a] + (int)gf8_log[b]];
}

static inline uint8_t gf8_inv(uint8_t a) {
    return gf8_exp[255 - (int)gf8_log[a]];
}

static inline uint16_t gf16_mul(uint16_t a, uint16_t b) {
    if (a == 0 || b == 0) return 0;
    return gf16_exp[(int)gf16_log[a] + (int)gf16_log[b]];
}

static inline uint16_t gf16_inv(uint16_t a) {
    return gf16_exp[65535 - (int)gf16_log[a]];
}

static int ceil_log2_int(int x) {
    int r = 0;
    int v = 1;
    while (v < x) {
        v <<= 1;
        r++;
    }
    return r;
}

/* =========================================================================
 * TreeEval Problem Definition & Exact Cook-Mertz Engine (GF(2^8) & GF(2^16))
 * ========================================================================= */

#define MAX_D 4
#define MAX_M_ELEMS 32
#define MAX_PTS 16
#define TAPE_BYTES 4096

typedef struct {
    int field_bits;   /* 8 or 16 */
    int h;            /* tree height */
    int d;            /* fan-in */
    int b;            /* bit-width per node */
    int m;            /* field elements per node = b / field_bits */
    int degree;       /* polynomial degree D of f_v */
    int num_pts;      /* M = D + 1 evaluation points */
    int use_roots;    /* 1 = multiplicative subgroup roots of unity, 0 = Lagrange */
    uint16_t pts[MAX_PTS];
    uint16_t inv_pts[MAX_PTS];
    uint16_t weights[MAX_PTS]; /* Lagrange weight at 0 (all 1 for roots of unity) */
    uint64_t tree_seed;
    int kill_skip_uncompute;
    uint64_t leaf_evals;
    uint64_t internal_evals;
} tree_cfg_t;

static inline uint64_t node_mix(uint64_t seed, uint64_t node_id, uint64_t coord, uint64_t tag) {
    uint64_t st = seed ^ (node_id * 0x9e3779b97f4a7c15ULL) ^
                  (coord * 0xbf58476d1ce4e5b9ULL) ^ (tag * 0x94d049bb133111ebULL);
    return splitmix64_next(&st);
}

static void leaf_value(const tree_cfg_t *cfg, uint64_t node_id, uint16_t *out) {
    uint16_t mask = (cfg->field_bits == 8) ? 0x00ffu : 0xffffu;
    for (int j = 0; j < cfg->m; ++j) {
        out[j] = (uint16_t)(node_mix(cfg->tree_seed, node_id, (uint64_t)j, 1u) & mask);
    }
}

static inline uint16_t fmul(const tree_cfg_t *cfg, uint16_t a, uint16_t b) {
    if (cfg->field_bits == 8) {
        return (uint16_t)gf8_mul((uint8_t)a, (uint8_t)b);
    }
    return gf16_mul(a, b);
}

/*
 * Nonlinear degree-D transition polynomial f_v(x_0, ..., x_{d-1}) -> out[0..m-1]
 * Exact total degree = cfg->degree (supported: D = 2, 3, 4).
 */
static void eval_node_poly(const tree_cfg_t *cfg, uint64_t node_id,
                           uint16_t * const child_regs[MAX_D], uint16_t *out) {
    uint16_t mask = (cfg->field_bits == 8) ? 0x00ffu : 0xffffu;
    int m = cfg->m;
    int d = cfg->d;
    for (int j = 0; j < m; ++j) {
        int j1 = (j + 1) % m;
        /* Constant term */
        uint16_t acc = (uint16_t)(node_mix(cfg->tree_seed, node_id, (uint64_t)j, 10u) & mask);
        /* Linear + quadratic cross-child terms */
        for (int a = 0; a < d; ++a) {
            uint16_t ca = (uint16_t)((node_mix(cfg->tree_seed, node_id, (uint64_t)(j * 16 + a), 20u) & mask) | 1u);
            uint16_t cb = (uint16_t)((node_mix(cfg->tree_seed, node_id, (uint64_t)(j * 16 + a), 30u) & mask) | 1u);
            uint16_t xa = child_regs[a][j];
            uint16_t xb = child_regs[(a + 1) % d][j1];
            acc ^= fmul(cfg, ca, xa);
            acc ^= fmul(cfg, cb, fmul(cfg, xa, xb));
        }
        /* Degree 3 term if D >= 3 */
        if (cfg->degree >= 3) {
            uint16_t c3 = (uint16_t)((node_mix(cfg->tree_seed, node_id, (uint64_t)j, 40u) & mask) | 1u);
            uint16_t x0 = child_regs[0][j];
            uint16_t x1 = child_regs[1 % d][j1];
            uint16_t x0_sq = fmul(cfg, x0, x0);
            acc ^= fmul(cfg, c3, fmul(cfg, x0_sq, x1));
        }
        /* Degree 4 term if D >= 4 */
        if (cfg->degree >= 4) {
            uint16_t c4 = (uint16_t)((node_mix(cfg->tree_seed, node_id, (uint64_t)j, 50u) & mask) | 1u);
            uint16_t x0 = child_regs[0][j];
            uint16_t x1 = child_regs[1 % d][j1];
            uint16_t x0_sq = fmul(cfg, x0, x0);
            uint16_t x1_sq = fmul(cfg, x1, x1);
            acc ^= fmul(cfg, c4, fmul(cfg, x0_sq, x1_sq));
        }
        out[j] = acc;
    }
}

/* Setup interpolation points and Lagrange weights at 0 */
static void setup_interpolation(tree_cfg_t *cfg) {
    int M = cfg->degree + 1;
    cfg->num_pts = M;
    if (cfg->use_roots) {
        /* Multiplicative subgroup of order M (must divide 2^k - 1) */
        if (cfg->field_bits == 8) {
            int step = 255 / M;
            for (int i = 0; i < M; ++i) {
                uint8_t p = gf8_exp[(i * step) % 255];
                cfg->pts[i] = p;
                cfg->inv_pts[i] = gf8_inv(p);
                cfg->weights[i] = 1u; /* Odd order M => sum_{t in H} t^0 = 1 mod 2 */
            }
        } else {
            int step = 65535 / M;
            for (int i = 0; i < M; ++i) {
                uint16_t p = gf16_exp[(i * step) % 65535];
                cfg->pts[i] = p;
                cfg->inv_pts[i] = gf16_inv(p);
                cfg->weights[i] = 1u;
            }
        }
    } else {
        /* General distinct nonzero points {1, 2, ..., M} with exact Lagrange weights at 0 */
        for (int i = 0; i < M; ++i) {
            cfg->pts[i] = (uint16_t)(i + 1);
            cfg->inv_pts[i] = (cfg->field_bits == 8) ? (uint16_t)gf8_inv((uint8_t)(i + 1))
                                                     : gf16_inv((uint16_t)(i + 1));
        }
        for (int i = 0; i < M; ++i) {
            uint16_t num = 1u;
            uint16_t den = 1u;
            for (int j = 0; j < M; ++j) {
                if (j == i) continue;
                num = fmul(cfg, num, cfg->pts[j]);
                den = fmul(cfg, den, (uint16_t)(cfg->pts[i] ^ cfg->pts[j]));
            }
            uint16_t den_inv = (cfg->field_bits == 8) ? (uint16_t)gf8_inv((uint8_t)den)
                                                      : gf16_inv(den);
            cfg->weights[i] = fmul(cfg, num, den_inv);
        }
    }
}

/*
 * Exact Cook-Mertz (2024) Catalytic Register-Reuse Evaluator:
 * Adds val(node_id) into regs[target_idx] (XOR in char 2), borrowing the
 * remaining d registers as opaque catalytic scratch and restoring every single
 * one of them bit-for-bit to its exact pre-call value.
 */
static void cook_mertz_eval_add(tree_cfg_t *cfg, int depth, uint64_t node_id,
                                int target_idx, uint16_t *regs[MAX_D + 1]) {
    int m = cfg->m;
    if (depth == cfg->h) {
        uint16_t leaf_tmp[MAX_M_ELEMS];
        leaf_value(cfg, node_id, leaf_tmp);
        for (int j = 0; j < m; ++j) {
            regs[target_idx][j] ^= leaf_tmp[j];
        }
        cfg->leaf_evals++;
        return;
    }

    cfg->internal_evals++;
    int d = cfg->d;
    int child_reg_idx[MAX_D];
    uint16_t *child_ptrs[MAX_D];
    int c = 0;
    for (int r = 0; r <= d; ++r) {
        if (r != target_idx) {
            child_reg_idx[c] = r;
            child_ptrs[c] = regs[r];
            c++;
        }
    }

    uint16_t poly_tmp[MAX_M_ELEMS];
    for (int p = 0; p < cfg->num_pts; ++p) {
        uint16_t t = cfg->pts[p];
        uint16_t t_inv = cfg->inv_pts[p];
        uint16_t w = cfg->weights[p];

        /* Forward: load y_a + t * tau_a into each catalytic child register */
        for (int a = 0; a < d; ++a) {
            uint16_t *R = regs[child_reg_idx[a]];
            for (int j = 0; j < m; ++j) {
                R[j] = fmul(cfg, R[j], t);
            }
            uint64_t child_id = node_id * (uint64_t)d + 1u + (uint64_t)a;
            cook_mertz_eval_add(cfg, depth + 1, child_id, child_reg_idx[a], regs);
        }

        /* Evaluate f_v on the d catalytic registers and accumulate w * f_v into target */
        eval_node_poly(cfg, node_id, child_ptrs, poly_tmp);
        for (int j = 0; j < m; ++j) {
            regs[target_idx][j] ^= fmul(cfg, w, poly_tmp[j]);
        }

        /* Uncompute: restore each catalytic child register to exact tau_a */
        for (int a = d - 1; a >= 0; --a) {
            if (cfg->kill_skip_uncompute && depth == 0 && p == 0 && a == 0) {
                /* Kill control: intentionally skip uncompute to verify SHA-256 catches it */
                continue;
            }
            uint64_t child_id = node_id * (uint64_t)d + 1u + (uint64_t)a;
            cook_mertz_eval_add(cfg, depth + 1, child_id, child_reg_idx[a], regs);
            uint16_t *R = regs[child_reg_idx[a]];
            for (int j = 0; j < m; ++j) {
                R[j] = fmul(cfg, R[j], t_inv);
            }
        }
    }
}

/* Naive clean-space recursive reference evaluator */
static void naive_eval(const tree_cfg_t *cfg, int depth, uint64_t node_id, uint16_t *out) {
    if (depth == cfg->h) {
        leaf_value(cfg, node_id, out);
        return;
    }
    uint16_t child_buf[MAX_D][MAX_M_ELEMS];
    uint16_t *child_ptrs[MAX_D];
    for (int a = 0; a < cfg->d; ++a) {
        child_ptrs[a] = child_buf[a];
        uint64_t child_id = node_id * (uint64_t)cfg->d + 1u + (uint64_t)a;
        naive_eval(cfg, depth + 1, child_id, child_buf[a]);
    }
    eval_node_poly(cfg, node_id, child_ptrs, out);
}

/* Pack/unpack between catalytic byte tape and uint16_t field element registers */
static void unpack_reg(const tree_cfg_t *cfg, const uint8_t *src, uint16_t *dst) {
    if (cfg->field_bits == 8) {
        for (int j = 0; j < cfg->m; ++j) dst[j] = src[j];
    } else {
        for (int j = 0; j < cfg->m; ++j) {
            dst[j] = (uint16_t)((uint16_t)src[2 * j] | ((uint16_t)src[2 * j + 1] << 8));
        }
    }
}

static void pack_reg(const tree_cfg_t *cfg, const uint16_t *src, uint8_t *dst) {
    if (cfg->field_bits == 8) {
        for (int j = 0; j < cfg->m; ++j) dst[j] = (uint8_t)(src[j] & 0xffu);
    } else {
        for (int j = 0; j < cfg->m; ++j) {
            dst[2 * j]     = (uint8_t)(src[j] & 0xffu);
            dst[2 * j + 1] = (uint8_t)((src[j] >> 8) & 0xffu);
        }
    }
}

static void reg_to_hex(const tree_cfg_t *cfg, const uint16_t *reg, char *hex) {
    static const char HEX[] = "0123456789abcdef";
    uint8_t bytes[MAX_M_ELEMS * 2];
    pack_reg(cfg, reg, bytes);
    int nbytes = cfg->b / 8;
    for (int i = 0; i < nbytes; ++i) {
        hex[2 * i]     = HEX[(bytes[i] >> 4) & 0x0f];
        hex[2 * i + 1] = HEX[bytes[i] & 0x0f];
    }
    hex[2 * nbytes] = '\0';
}

typedef struct {
    const char *label;
    int field_bits;
    int h;
    int d;
    int b;
    int degree;
    int use_roots;
    uint64_t tree_seed;
    uint64_t tape_seed;
} test_case_t;

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) {
            kill_corrupt = 1;
        } else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) {
            kill_skip_uncompute = 1;
        } else {
            fprintf(stderr, "Unknown flag: %s\n", argv[i]);
            return 1;
        }
    }

    if (!sha256_self_test()) {
        fprintf(stderr, "FATAL: FIPS 180-4 SHA-256 self-test failed!\n");
        return 1;
    }
    init_fields();

    /* Kill control execution path */
    if (kill_corrupt || kill_skip_uncompute) {
        tree_cfg_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.field_bits = 8;
        cfg.h = 3;
        cfg.d = 2;
        cfg.b = 32;
        cfg.m = 4;
        cfg.degree = 2;
        cfg.use_roots = 1;
        cfg.tree_seed = 0x123456789abcdef0ULL;
        cfg.kill_skip_uncompute = kill_skip_uncompute;
        setup_interpolation(&cfg);

        uint8_t tape[TAPE_BYTES];
        fill_catalytic_tape(tape, TAPE_BYTES, 0xcafebabedeadbeefULL);
        char pre_hash[65], post_hash[65];
        sha256_hex(tape, TAPE_BYTES, pre_hash);

        uint16_t reg_buf[MAX_D + 1][MAX_M_ELEMS];
        uint16_t *regs[MAX_D + 1];
        memset(reg_buf, 0, sizeof(reg_buf));
        for (int r = 0; r <= cfg.d; ++r) regs[r] = reg_buf[r];

        int nbytes = cfg.b / 8;
        for (int a = 0; a < cfg.d; ++a) {
            unpack_reg(&cfg, tape + (size_t)(a * nbytes), regs[a + 1]);
        }

        cook_mertz_eval_add(&cfg, 0, 0, 0, regs);

        for (int a = 0; a < cfg.d; ++a) {
            pack_reg(&cfg, regs[a + 1], tape + (size_t)(a * nbytes));
        }

        if (kill_corrupt) {
            tape[0] ^= 0x01u;
        }

        sha256_hex(tape, TAPE_BYTES, post_hash);
        if (strcmp(pre_hash, post_hash) != 0) {
            fprintf(stderr, "KILL_CONTROL_TRIGGERED (%s): SHA-256 mismatch pre=%s post=%s\n",
                    kill_corrupt ? "corrupt_tape" : "skip_uncompute", pre_hash, post_hash);
            return kill_corrupt ? 2 : 3;
        }
        fprintf(stderr, "ERROR: Kill control failed to trigger!\n");
        return 0;
    }

    const test_case_t cases[] = {
        {"gf8_h3_d2_b8_D2_roots",    8,  3, 2,   8, 2, 1, 0x1001ULL, 0xa1001ULL},
        {"gf8_h4_d2_b32_D2_roots",   8,  4, 2,  32, 2, 1, 0x1002ULL, 0xa1002ULL},
        {"gf8_h5_d2_b64_D2_roots",   8,  5, 2,  64, 2, 1, 0x1003ULL, 0xa1003ULL},
        {"gf8_h5_d2_b256_D2_roots",  8,  5, 2, 256, 2, 1, 0x1004ULL, 0xa1004ULL},
        {"gf8_h6_d2_b128_D2_roots",  8,  6, 2, 128, 2, 1, 0x1005ULL, 0xa1005ULL},
        {"gf8_h4_d3_b64_D2_roots",   8,  4, 3,  64, 2, 1, 0x1006ULL, 0xa1006ULL},
        {"gf8_h4_d2_b64_D4_roots",   8,  4, 2,  64, 4, 1, 0x1007ULL, 0xa1007ULL},
        {"gf8_h4_d2_b64_D3_lagr",    8,  4, 2,  64, 3, 0, 0x1008ULL, 0xa1008ULL},
        {"gf16_h4_d2_b32_D2_roots",  16, 4, 2,  32, 2, 1, 0x2001ULL, 0xb2001ULL},
        {"gf16_h5_d2_b128_D2_roots", 16, 5, 2, 128, 2, 1, 0x2002ULL, 0xb2002ULL},
        {"gf16_h4_d3_b64_D2_roots",  16, 4, 3,  64, 2, 1, 0x2003ULL, 0xb2003ULL},
        {"gf16_h4_d2_b64_D4_roots",  16, 4, 2,  64, 4, 1, 0x2004ULL, 0xb2004ULL}
    };
    int n_cases = (int)(sizeof(cases) / sizeof(cases[0]));

    printf("{\n");
    printf("  \"sha256_nist_self_test\": true,\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"cases\": [\n");

    int all_ok = 1;
    for (int ci = 0; ci < n_cases; ++ci) {
        const test_case_t *tc = &cases[ci];
        tree_cfg_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.field_bits = tc->field_bits;
        cfg.h = tc->h;
        cfg.d = tc->d;
        cfg.b = tc->b;
        cfg.m = tc->b / tc->field_bits;
        cfg.degree = tc->degree;
        cfg.use_roots = tc->use_roots;
        cfg.tree_seed = tc->tree_seed;
        setup_interpolation(&cfg);

        uint8_t tape[TAPE_BYTES];
        uint8_t tape_orig[TAPE_BYTES];
        fill_catalytic_tape(tape, TAPE_BYTES, tc->tape_seed);
        memcpy(tape_orig, tape, TAPE_BYTES);

        char pre_hash[65], post_hash[65];
        sha256_hex(tape, TAPE_BYTES, pre_hash);

        uint16_t reg_buf[MAX_D + 1][MAX_M_ELEMS];
        uint16_t *regs[MAX_D + 1];
        memset(reg_buf, 0, sizeof(reg_buf));
        for (int r = 0; r <= cfg.d; ++r) regs[r] = reg_buf[r];

        int nbytes = cfg.b / 8;
        for (int a = 0; a < cfg.d; ++a) {
            unpack_reg(&cfg, tape + (size_t)(a * nbytes), regs[a + 1]);
        }

        cook_mertz_eval_add(&cfg, 0, 0, 0, regs);

        for (int a = 0; a < cfg.d; ++a) {
            pack_reg(&cfg, regs[a + 1], tape + (size_t)(a * nbytes));
        }

        sha256_hex(tape, TAPE_BYTES, post_hash);
        int tape_exact = (memcmp(tape, tape_orig, TAPE_BYTES) == 0) &&
                         (strcmp(pre_hash, post_hash) == 0);

        uint16_t naive_out[MAX_M_ELEMS];
        memset(naive_out, 0, sizeof(naive_out));
        naive_eval(&cfg, 0, 0, naive_out);

        int val_exact = (memcmp(regs[0], naive_out, (size_t)cfg.m * sizeof(uint16_t)) == 0);
        if (!tape_exact || !val_exact) all_ok = 0;

        /* Exact space accounting (bits) */
        int bits_per_level = ceil_log2_int(cfg.d + 1) + ceil_log2_int(cfg.num_pts) +
                             ceil_log2_int(cfg.d) + 1;
        int clean_stack_bits = cfg.h * bits_per_level;
        int catalytic_reg_bits = cfg.d * cfg.b;
        int naive_pebbling_bits = ((cfg.d - 1) * cfg.h + 1) * cfg.b;
        int naive_rec_bits = cfg.h * cfg.d * cfg.b;
        double compression_vs_pebbling = (double)naive_pebbling_bits / (double)clean_stack_bits;
        double compression_vs_naive_rec = (double)naive_rec_bits / (double)clean_stack_bits;

        char cm_hex[MAX_M_ELEMS * 4 + 1];
        char naive_hex[MAX_M_ELEMS * 4 + 1];
        reg_to_hex(&cfg, regs[0], cm_hex);
        reg_to_hex(&cfg, naive_out, naive_hex);

        printf("    {\n");
        printf("      \"label\": \"%s\",\n", tc->label);
        printf("      \"field\": \"GF(2^%d)\",\n", cfg.field_bits);
        printf("      \"h\": %d, \"d\": %d, \"b\": %d, \"degree\": %d, \"num_pts\": %d,\n",
               cfg.h, cfg.d, cfg.b, cfg.degree, cfg.num_pts);
        printf("      \"interpolation\": \"%s\",\n", cfg.use_roots ? "roots_of_unity" : "lagrange");
        printf("      \"tree_seed\": %llu, \"tape_seed\": %llu,\n",
               (unsigned long long)tc->tree_seed, (unsigned long long)tc->tape_seed);
        printf("      \"cm_out_hex\": \"%s\",\n", cm_hex);
        printf("      \"naive_out_hex\": \"%s\",\n", naive_hex);
        printf("      \"val_exact_match\": %s,\n", val_exact ? "true" : "false");
        printf("      \"pre_sha256\": \"%s\",\n", pre_hash);
        printf("      \"post_sha256\": \"%s\",\n", post_hash);
        printf("      \"tape_exact_restored\": %s,\n", tape_exact ? "true" : "false");
        printf("      \"leaf_evals\": %llu, \"internal_evals\": %llu,\n",
               (unsigned long long)cfg.leaf_evals, (unsigned long long)cfg.internal_evals);
        printf("      \"clean_stack_bits\": %d, \"catalytic_reg_bits\": %d,\n",
               clean_stack_bits, catalytic_reg_bits);
        printf("      \"naive_pebbling_bits\": %d, \"naive_rec_bits\": %d,\n",
               naive_pebbling_bits, naive_rec_bits);
        printf("      \"compression_vs_pebbling\": %.4f,\n", compression_vs_pebbling);
        printf("      \"compression_vs_naive_rec\": %.4f\n", compression_vs_naive_rec);
        printf("    }%s\n", (ci + 1 < n_cases) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"all_cases_verified\": %s\n", all_ok ? "true" : "false");
    printf("}\n");

    return all_ok ? 0 : 1;
}
