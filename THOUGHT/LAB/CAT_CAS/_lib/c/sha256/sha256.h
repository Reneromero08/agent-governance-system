#ifndef CAT_CAS_SHA256_H
#define CAT_CAS_SHA256_H

/*
 * CAT_CAS header-only SHA-256 (FIPS 180-4).
 *
 * All entry points are static inline so a single translation unit can include
 * this header without a separate object file or link step.  The context is a
 * plain value type: copy it, hash two independent streams, and the states stay
 * independent.  Restoration and bit-exactness checks in the timing lane hash
 * tape images with cat_sha256_bytes and compare with cat_sha256_hex.
 *
 * Usage:
 *   cat_sha256_bytes(data, len, digest);
 *   cat_sha256_hex(digest, hex);
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define CAT_SHA256_BLOCK_SIZE 64u
#define CAT_SHA256_DIGEST_SIZE 32u
#define CAT_SHA256_HEX_SIZE 65u

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;                   /* whole blocks already compressed */
    uint8_t block[CAT_SHA256_BLOCK_SIZE];
    size_t block_len;                  /* bytes pending in block[] */
} cat_sha256_ctx_t;

static inline uint32_t cat_sha256_rotr(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32u - n));
}

static inline void cat_sha256_compress(cat_sha256_ctx_t *ctx,
                                       const uint8_t *chunk) {
    static const uint32_t k[64] = {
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
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;
    int i;

    for (i = 0; i < 16; i++) {
        size_t off = (size_t)(4 * i);
        w[i] = ((uint32_t)chunk[off + 0u] << 24) |
               ((uint32_t)chunk[off + 1u] << 16) |
               ((uint32_t)chunk[off + 2u] << 8) |
               ((uint32_t)chunk[off + 3u]);
    }
    for (i = 16; i < 64; i++) {
        uint32_t s0 = cat_sha256_rotr(w[i - 15], 7u) ^
                      cat_sha256_rotr(w[i - 15], 18u) ^
                      (w[i - 15] >> 3);
        uint32_t s1 = cat_sha256_rotr(w[i - 2], 17u) ^
                      cat_sha256_rotr(w[i - 2], 19u) ^
                      (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    a = ctx->state[0];
    b = ctx->state[1];
    c = ctx->state[2];
    d = ctx->state[3];
    e = ctx->state[4];
    f = ctx->state[5];
    g = ctx->state[6];
    h = ctx->state[7];

    for (i = 0; i < 64; i++) {
        uint32_t s1 = cat_sha256_rotr(e, 6u) ^ cat_sha256_rotr(e, 11u) ^
                      cat_sha256_rotr(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + k[i] + w[i];
        uint32_t s0 = cat_sha256_rotr(a, 2u) ^ cat_sha256_rotr(a, 13u) ^
                      cat_sha256_rotr(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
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

static inline void cat_sha256_init(cat_sha256_ctx_t *ctx) {
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
    ctx->bitlen = 0u;
    ctx->block_len = 0u;
    memset(ctx->block, 0, sizeof(ctx->block));
}

static inline void cat_sha256_update(cat_sha256_ctx_t *ctx, const void *data,
                                     size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t i = 0u;

    if (len == 0u) {
        return;
    }
    if (p == NULL) {
        return;
    }

    while (i < len) {
        size_t space = (size_t)CAT_SHA256_BLOCK_SIZE - ctx->block_len;
        size_t take = (len - i < space) ? (len - i) : space;

        memcpy(ctx->block + ctx->block_len, p + i, take);
        ctx->block_len += take;
        i += take;

        if (ctx->block_len == (size_t)CAT_SHA256_BLOCK_SIZE) {
            cat_sha256_compress(ctx, ctx->block);
            ctx->bitlen += (uint64_t)CAT_SHA256_BLOCK_SIZE * 8u;
            ctx->block_len = 0u;
        }
    }
}

static inline void cat_sha256_final(cat_sha256_ctx_t *ctx,
                                    uint8_t out[CAT_SHA256_DIGEST_SIZE]) {
    static const uint8_t zeros[CAT_SHA256_BLOCK_SIZE] = {0};
    uint64_t bits = ctx->bitlen + ((uint64_t)ctx->block_len * 8u);
    uint8_t len_be[8];
    uint8_t one = 0x80u;
    size_t i;

    /* Append 0x80, then zeros until 56 mod 64, then the 64-bit bit count. */
    cat_sha256_update(ctx, &one, 1u);
    if (ctx->block_len > 56u) {
        cat_sha256_update(ctx, zeros,
                          (size_t)CAT_SHA256_BLOCK_SIZE - ctx->block_len);
    }
    if (ctx->block_len < 56u) {
        cat_sha256_update(ctx, zeros, 56u - ctx->block_len);
    }

    for (i = 0u; i < 8u; i++) {
        len_be[i] = (uint8_t)((bits >> (56u - (8u * i))) & 0xffu);
    }
    cat_sha256_update(ctx, len_be, 8u);

    for (i = 0u; i < 8u; i++) {
        out[(4u * i) + 0u] = (uint8_t)(ctx->state[i] >> 24);
        out[(4u * i) + 1u] = (uint8_t)(ctx->state[i] >> 16);
        out[(4u * i) + 2u] = (uint8_t)(ctx->state[i] >> 8);
        out[(4u * i) + 3u] = (uint8_t)(ctx->state[i]);
    }

    ctx->bitlen = 0u;
    ctx->block_len = 0u;
    memset(ctx->block, 0, sizeof(ctx->block));
}

static inline void cat_sha256_bytes(const void *data, size_t len,
                                    uint8_t out[CAT_SHA256_DIGEST_SIZE]) {
    cat_sha256_ctx_t ctx;

    cat_sha256_init(&ctx);
    cat_sha256_update(&ctx, data, len);
    cat_sha256_final(&ctx, out);
}

static inline void cat_sha256_hex(const uint8_t digest[CAT_SHA256_DIGEST_SIZE],
                                  char hex[CAT_SHA256_HEX_SIZE]) {
    static const char digits[] = "0123456789abcdef";
    size_t i;

    for (i = 0u; i < (size_t)CAT_SHA256_DIGEST_SIZE; i++) {
        hex[2u * i] = digits[(digest[i] >> 4) & 0x0fu];
        hex[(2u * i) + 1u] = digits[digest[i] & 0x0fu];
    }
    hex[CAT_SHA256_HEX_SIZE - 1u] = '\0';
}

#endif /* CAT_CAS_SHA256_H */
