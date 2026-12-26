/*
 * hfs5_appliance_guest.h - Freestanding Zero-Libc, Zero-Float, Zero-AVX Bare-Metal
 * QEMU Appliance Extensions for HFS5 (.holo v5):
 *   1. RFC-8032 Ed25519 Signature Verification (FIPS-180-4 SHA-512 + 16-limb GF(2^255-19))
 *   2. Exact-Integer Q16-RevGRU (`RQ16`) Forward Inference + Exact Reverse Speculative Rollback
 *   3. Exact Non-Abelian S_5 Bidirectional Ping-Pong Forward + Exact Reverse Catalytic Restore
 *
 * Strictly 7-bit ASCII, zero libc, zero heap, zero floats, zero 64-bit division,
 * zero SSE/AVX/MMX (compiles cleanly under `clang --target=i386-elf -O2 -Werror`).
 */
#ifndef HFS5_APPLIANCE_GUEST_H
#define HFS5_APPLIANCE_GUEST_H

#include "hfs5_guest.h"

/* Portable arithmetic right shift (exact floor(x / 2^s) for all signed int64, zero UB) */
static inline int64_t hfs5g_shr_floor64(int64_t x, uint32_t s) {
    if (s == 0u) return x;
    if (x >= 0) return (int64_t)((uint64_t)x >> s);
    uint64_t ux = ~((uint64_t)x);
    return (int64_t)(~(ux >> s));
}

static inline int64_t hfs5g_shl64(int64_t x, uint32_t s) {
    return (int64_t)((uint64_t)x << s);
}

/* =========================================================================
 * 1. Freestanding FIPS-180-4 SHA-512 (stack-only, zero 64-bit division)
 * ========================================================================= */

static const uint64_t HFS5G_SHA512_K[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

static inline uint64_t hfs5g_rotr64(uint64_t x, uint32_t n) {
    return (x >> n) | (x << (64u - n));
}

static inline void hfs5g_sha512_block(uint64_t st[8], const uint8_t blk[128]) {
    uint64_t w[80];
    for (uint32_t i = 0; i < 16u; ++i) {
        w[i] = ((uint64_t)blk[i * 8u] << 56) |
               ((uint64_t)blk[i * 8u + 1u] << 48) |
               ((uint64_t)blk[i * 8u + 2u] << 40) |
               ((uint64_t)blk[i * 8u + 3u] << 32) |
               ((uint64_t)blk[i * 8u + 4u] << 24) |
               ((uint64_t)blk[i * 8u + 5u] << 16) |
               ((uint64_t)blk[i * 8u + 6u] << 8) |
               ((uint64_t)blk[i * 8u + 7u]);
    }
    for (uint32_t i = 16u; i < 80u; ++i) {
        uint64_t s0 = hfs5g_rotr64(w[i - 15u], 1u) ^ hfs5g_rotr64(w[i - 15u], 8u) ^ (w[i - 15u] >> 7u);
        uint64_t s1 = hfs5g_rotr64(w[i - 2u], 19u) ^ hfs5g_rotr64(w[i - 2u], 61u) ^ (w[i - 2u] >> 6u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint64_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint64_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (uint32_t i = 0; i < 80u; ++i) {
        uint64_t S1 = hfs5g_rotr64(e, 14u) ^ hfs5g_rotr64(e, 18u) ^ hfs5g_rotr64(e, 41u);
        uint64_t ch = (e & f) ^ ((~e) & g);
        uint64_t t1 = h + S1 + ch + HFS5G_SHA512_K[i] + w[i];
        uint64_t S0 = hfs5g_rotr64(a, 28u) ^ hfs5g_rotr64(a, 34u) ^ hfs5g_rotr64(a, 39u);
        uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint64_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static inline void hfs5_guest_sha512(const uint8_t *data, uint32_t len, uint8_t out[64]) {
    uint64_t st[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    uint32_t full = len >> 7;
    for (uint32_t i = 0; i < full; ++i) {
        hfs5g_sha512_block(st, data + (i << 7));
    }
    uint8_t tail[256];
    for (uint32_t i = 0; i < 256u; ++i) tail[i] = 0u;
    uint32_t rem = len - (full << 7);
    for (uint32_t i = 0; i < rem; ++i) tail[i] = data[(full << 7) + i];
    tail[rem] = 0x80u;
    uint32_t pad_blocks = (rem + 17u <= 128u) ? 1u : 2u;
    uint64_t bit_len = ((uint64_t)len) << 3;
    uint32_t len_off = (pad_blocks << 7) - 8u;
    for (uint32_t i = 0; i < 8u; ++i) {
        tail[len_off + i] = (uint8_t)((bit_len >> (56u - 8u * i)) & 0xFFu);
    }
    hfs5g_sha512_block(st, tail);
    if (pad_blocks == 2u) {
        hfs5g_sha512_block(st, tail + 128u);
    }
    for (uint32_t i = 0; i < 8u; ++i) {
        out[i * 8u]      = (uint8_t)((st[i] >> 56) & 0xFFu);
        out[i * 8u + 1u] = (uint8_t)((st[i] >> 48) & 0xFFu);
        out[i * 8u + 2u] = (uint8_t)((st[i] >> 40) & 0xFFu);
        out[i * 8u + 3u] = (uint8_t)((st[i] >> 32) & 0xFFu);
        out[i * 8u + 4u] = (uint8_t)((st[i] >> 24) & 0xFFu);
        out[i * 8u + 5u] = (uint8_t)((st[i] >> 16) & 0xFFu);
        out[i * 8u + 6u] = (uint8_t)((st[i] >> 8) & 0xFFu);
        out[i * 8u + 7u] = (uint8_t)(st[i] & 0xFFu);
    }
}

/* =========================================================================
 * 2. Freestanding RFC-8032 Ed25519 Signature Verification (TweetNaCl gf[16])
 * ========================================================================= */

typedef int64_t hfs5_gf[16];

static const hfs5_gf HFS5_GF0 = {0};
static const hfs5_gf HFS5_GF1 = {1};
static const hfs5_gf HFS5_ED_D  = {
    0x78a3, 0x1359, 0x4dca, 0x75eb, 0xd8ab, 0x4141, 0x0a4d, 0x0070,
    0xe898, 0x7779, 0x4079, 0x8cc7, 0xfe73, 0x2b6f, 0x6cee, 0x5203
};
static const hfs5_gf HFS5_ED_D2 = {
    0xf159, 0x26b2, 0x9b94, 0xebd6, 0xb156, 0x8283, 0x149a, 0x00e0,
    0xd130, 0xeef3, 0x80f2, 0x198e, 0xfce7, 0x56df, 0xd9dc, 0x2406
};
static const hfs5_gf HFS5_ED_X  = {
    0xd51a, 0x8f25, 0x2d60, 0xc956, 0xa7b2, 0x9525, 0xc760, 0x692c,
    0xdc5c, 0xfdd6, 0xe231, 0xc0a4, 0x53fe, 0xcd6e, 0x36d3, 0x2169
};
static const hfs5_gf HFS5_ED_Y  = {
    0x6658, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666,
    0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666
};
static const hfs5_gf HFS5_ED_I  = {
    0xa0b0, 0x4a0e, 0x1b27, 0xc4ee, 0xe478, 0xad2f, 0x1806, 0x2f43,
    0xd7a7, 0x3dfb, 0x0099, 0x2b4d, 0xdf0b, 0x4fc1, 0x2480, 0x2b83
};

static const uint64_t HFS5_ED_L[32] = {
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58,
    0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x10
};

static inline void hfs5_gf_set(hfs5_gf r, const hfs5_gf a) {
    for (int i = 0; i < 16; ++i) r[i] = a[i];
}

static inline void hfs5_gf_car(hfs5_gf o) {
    for (int i = 0; i < 16; ++i) {
        o[i] += (1LL << 16);
        int64_t c = hfs5g_shr_floor64(o[i], 16u);
        o[(i + 1) * (i < 15)] += c - 1 + 37 * (c - 1) * (i == 15);
        o[i] -= hfs5g_shl64(c, 16u);
    }
}

static inline void hfs5_gf_sel(hfs5_gf p, hfs5_gf q, int b) {
    int64_t c = ~(int64_t)(b - 1);
    for (int i = 0; i < 16; ++i) {
        int64_t t = c & (p[i] ^ q[i]);
        p[i] ^= t;
        q[i] ^= t;
    }
}

static inline void hfs5_gf_pack(uint8_t o[32], const hfs5_gf n) {
    hfs5_gf m, t;
    for (int i = 0; i < 16; ++i) t[i] = n[i];
    hfs5_gf_car(t);
    hfs5_gf_car(t);
    hfs5_gf_car(t);
    for (int j = 0; j < 2; ++j) {
        m[0] = t[0] - 0xffed;
        for (int i = 1; i < 15; ++i) {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        int b = (int)((m[15] >> 16) & 1);
        m[14] &= 0xffff;
        hfs5_gf_sel(t, m, 1 - b);
    }
    for (int i = 0; i < 16; ++i) {
        o[2 * i]     = (uint8_t)(t[i] & 0xff);
        o[2 * i + 1] = (uint8_t)((t[i] >> 8) & 0xff);
    }
}

static inline int hfs5_gf_neq(const hfs5_gf a, const hfs5_gf b) {
    uint8_t c[32], d[32];
    hfs5_gf_pack(c, a);
    hfs5_gf_pack(d, b);
    return hfs5_guest_ct_eq32(c, d) ? 0 : 1;
}

static inline uint8_t hfs5_gf_par(const hfs5_gf a) {
    uint8_t d[32];
    hfs5_gf_pack(d, a);
    return (uint8_t)(d[0] & 1u);
}

static inline void hfs5_gf_unpack(hfs5_gf o, const uint8_t n[32]) {
    for (int i = 0; i < 16; ++i) {
        o[i] = (int64_t)n[2 * i] + ((int64_t)n[2 * i + 1] << 8);
    }
    o[15] &= 0x7fff;
}

static inline void hfs5_gf_add(hfs5_gf o, const hfs5_gf a, const hfs5_gf b) {
    for (int i = 0; i < 16; ++i) o[i] = a[i] + b[i];
}

static inline void hfs5_gf_sub(hfs5_gf o, const hfs5_gf a, const hfs5_gf b) {
    for (int i = 0; i < 16; ++i) o[i] = a[i] - b[i];
}

static inline void hfs5_gf_mul(hfs5_gf o, const hfs5_gf a, const hfs5_gf b) {
    int64_t t[31];
    for (int i = 0; i < 31; ++i) t[i] = 0;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) t[i + j] += a[i] * b[j];
    }
    for (int i = 0; i < 15; ++i) t[i] += 38 * t[i + 16];
    for (int i = 0; i < 16; ++i) o[i] = t[i];
    hfs5_gf_car(o);
    hfs5_gf_car(o);
}

static inline void hfs5_gf_sq(hfs5_gf o, const hfs5_gf a) {
    hfs5_gf_mul(o, a, a);
}

static inline void hfs5_gf_inv(hfs5_gf o, const hfs5_gf i) {
    hfs5_gf c;
    hfs5_gf_set(c, i);
    for (int a = 253; a >= 0; --a) {
        hfs5_gf_sq(c, c);
        if (a != 2 && a != 4) hfs5_gf_mul(c, c, i);
    }
    hfs5_gf_set(o, c);
}

static inline void hfs5_gf_pow2523(hfs5_gf o, const hfs5_gf i) {
    hfs5_gf c;
    hfs5_gf_set(c, i);
    for (int a = 250; a >= 0; --a) {
        hfs5_gf_sq(c, c);
        if (a != 1) hfs5_gf_mul(c, c, i);
    }
    hfs5_gf_set(o, c);
}

static inline void hfs5_ed_add(hfs5_gf p[4], hfs5_gf q[4]) {
    hfs5_gf a, b, c, d, t, e, f, g, h;
    hfs5_gf_sub(a, p[1], p[0]);
    hfs5_gf_sub(t, q[1], q[0]);
    hfs5_gf_mul(a, a, t);
    hfs5_gf_add(b, p[0], p[1]);
    hfs5_gf_add(t, q[0], q[1]);
    hfs5_gf_mul(b, b, t);
    hfs5_gf_mul(c, p[3], q[3]);
    hfs5_gf_mul(c, c, HFS5_ED_D2);
    hfs5_gf_mul(d, p[2], q[2]);
    hfs5_gf_add(d, d, d);
    hfs5_gf_sub(e, b, a);
    hfs5_gf_sub(f, d, c);
    hfs5_gf_add(g, d, c);
    hfs5_gf_add(h, b, a);
    hfs5_gf_mul(p[0], e, f);
    hfs5_gf_mul(p[1], h, g);
    hfs5_gf_mul(p[2], g, f);
    hfs5_gf_mul(p[3], e, h);
}

static inline void hfs5_ed_cswap(hfs5_gf p[4], hfs5_gf q[4], uint8_t b) {
    for (int i = 0; i < 4; ++i) hfs5_gf_sel(p[i], q[i], (int)b);
}

static inline void hfs5_ed_pack(uint8_t r[32], hfs5_gf p[4]) {
    hfs5_gf tx, ty, zi;
    hfs5_gf_inv(zi, p[2]);
    hfs5_gf_mul(tx, p[0], zi);
    hfs5_gf_mul(ty, p[1], zi);
    hfs5_gf_pack(r, ty);
    r[31] ^= (uint8_t)(hfs5_gf_par(tx) << 7);
}

static inline void hfs5_ed_scalarmult(hfs5_gf p[4], hfs5_gf q[4], const uint8_t s[32]) {
    hfs5_gf_set(p[0], HFS5_GF0);
    hfs5_gf_set(p[1], HFS5_GF1);
    hfs5_gf_set(p[2], HFS5_GF1);
    hfs5_gf_set(p[3], HFS5_GF0);
    for (int i = 255; i >= 0; --i) {
        uint8_t b = (uint8_t)((s[i >> 3] >> (i & 7)) & 1u);
        hfs5_ed_cswap(p, q, b);
        hfs5_ed_add(q, p);
        hfs5_ed_add(p, p);
        hfs5_ed_cswap(p, q, b);
    }
}

static inline void hfs5_ed_scalarbase(hfs5_gf p[4], const uint8_t s[32]) {
    hfs5_gf q[4];
    hfs5_gf_set(q[0], HFS5_ED_X);
    hfs5_gf_set(q[1], HFS5_ED_Y);
    hfs5_gf_set(q[2], HFS5_GF1);
    hfs5_gf_mul(q[3], HFS5_ED_X, HFS5_ED_Y);
    hfs5_ed_scalarmult(p, q, s);
}

static inline void hfs5_ed_modL(uint8_t r[32], int64_t x[64]) {
    for (int i = 63; i >= 32; --i) {
        int64_t carry = 0;
        int j;
        for (j = i - 32; j < i - 12; ++j) {
            x[j] += carry - 16 * x[i] * (int64_t)HFS5_ED_L[j - (i - 32)];
            carry = hfs5g_shr_floor64(x[j] + 128, 8u);
            x[j] -= hfs5g_shl64(carry, 8u);
        }
        x[j] += carry;
        x[i] = 0;
    }
    int64_t carry = 0;
    for (int j = 0; j < 32; ++j) {
        x[j] += carry - (hfs5g_shr_floor64(x[31], 4u) * (int64_t)HFS5_ED_L[j]);
        carry = hfs5g_shr_floor64(x[j], 8u);
        x[j] &= 255;
    }
    for (int j = 0; j < 32; ++j) {
        x[j] -= carry * (int64_t)HFS5_ED_L[j];
    }
    for (int i = 0; i < 32; ++i) {
        x[i + 1] += hfs5g_shr_floor64(x[i], 8u);
        r[i] = (uint8_t)(x[i] & 255);
    }
}

static inline void hfs5_ed_reduce(uint8_t r[64]) {
    int64_t x[64];
    for (int i = 0; i < 64; ++i) x[i] = (int64_t)r[i];
    for (int i = 0; i < 64; ++i) r[i] = 0u;
    hfs5_ed_modL(r, x);
}

static inline int hfs5_ed_unpackneg(hfs5_gf r[4], const uint8_t p[32]) {
    hfs5_gf t, chk, num, den, den2, den4, den6;
    hfs5_gf_set(r[2], HFS5_GF1);
    hfs5_gf_unpack(r[1], p);
    hfs5_gf_sq(num, r[1]);
    hfs5_gf_mul(den, num, HFS5_ED_D);
    hfs5_gf_sub(num, num, r[2]);
    hfs5_gf_add(den, r[2], den);

    hfs5_gf_sq(den2, den);
    hfs5_gf_sq(den4, den2);
    hfs5_gf_mul(den6, den4, den2);
    hfs5_gf_mul(t, den6, num);
    hfs5_gf_mul(t, t, den);

    hfs5_gf_pow2523(t, t);
    hfs5_gf_mul(t, t, num);
    hfs5_gf_mul(t, t, den);
    hfs5_gf_mul(t, t, den);
    hfs5_gf_mul(r[0], t, den);

    hfs5_gf_sq(chk, r[0]);
    hfs5_gf_mul(chk, chk, den);
    if (hfs5_gf_neq(chk, num)) hfs5_gf_mul(r[0], r[0], HFS5_ED_I);

    hfs5_gf_sq(chk, r[0]);
    hfs5_gf_mul(chk, chk, den);
    if (hfs5_gf_neq(chk, num)) return -1;

    if (hfs5_gf_par(r[0]) == (uint8_t)(p[31] >> 7)) hfs5_gf_sub(r[0], HFS5_GF0, r[0]);

    hfs5_gf_mul(r[3], r[0], r[1]);
    return 0;
}

/* Verify RFC-8032 Ed25519 signature over a 32-byte message digest (e.g. SHA-256 of weights) */
static inline int hfs5_guest_ed25519_verify_msg32(
    const uint8_t sig[64],
    const uint8_t msg32[32],
    const uint8_t pk[32]
) {
    /* Reject non-canonical S >= L (check high nibble of sig[63] and strict compare vs L) */
    if ((sig[63] & 0xE0u) != 0u) return HFS5_GUEST_ERR_TAMPER;
    int lt = 0;
    for (int i = 31; i >= 0; --i) {
        if (sig[32 + i] < (uint8_t)HFS5_ED_L[i]) { lt = 1; break; }
        if (sig[32 + i] > (uint8_t)HFS5_ED_L[i]) { return HFS5_GUEST_ERR_TAMPER; }
    }
    if (!lt) return HFS5_GUEST_ERR_TAMPER;

    hfs5_gf p[4], q[4];
    if (hfs5_ed_unpackneg(q, pk) != 0) return HFS5_GUEST_ERR_TAMPER;

    uint8_t h_in[96];
    for (uint32_t i = 0; i < 32u; ++i) h_in[i] = sig[i];
    for (uint32_t i = 0; i < 32u; ++i) h_in[32u + i] = pk[i];
    for (uint32_t i = 0; i < 32u; ++i) h_in[64u + i] = msg32[i];

    uint8_t h[64];
    hfs5_guest_sha512(h_in, 96u, h);
    hfs5_ed_reduce(h);

    hfs5_ed_scalarmult(p, q, h);
    hfs5_ed_scalarbase(q, sig + 32);
    hfs5_ed_add(p, q);

    uint8_t t[32];
    hfs5_ed_pack(t, p);
    return hfs5_guest_ct_eq32(t, sig) ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
}

/* =========================================================================
 * 3. HFS5 RAW Magic Block Finder + Bare-Metal Q16-RevGRU Engine (`RQ16`)
 * ========================================================================= */

typedef struct {
    int32_t  found;
    uint32_t payload_off;
    uint32_t raw_len;
    uint8_t  raw_sha256[32];
} hfs5_magic_blk_t;

static inline int hfs5_guest_find_raw_magic_block(
    const uint8_t *base,
    uint32_t fsize,
    const char magic4[4],
    hfs5_magic_blk_t *out
) {
    out->found = 0;
    out->payload_off = 0u;
    out->raw_len = 0u;
    for (uint32_t i = 0; i < 32u; ++i) out->raw_sha256[i] = 0u;

    if (fsize < (HFS5_FILE_HDR_SIZE + HFS5_FTR_SIZE)) return HFS5_GUEST_ERR_TRUNCATED;
    uint32_t end_off = fsize - HFS5_FTR_SIZE;
    uint32_t cur = HFS5_FILE_HDR_SIZE;
    while (cur < end_off) {
        while (cur < end_off && base[cur] == 0u) cur += 1u;
        if (cur >= end_off) break;
        if (cur + HFS5_FTR_SIZE <= end_off &&
            base[cur] == 'H' && base[cur + 1u] == 'F' && base[cur + 2u] == 'T' && base[cur + 3u] == 'R') {
            cur += HFS5_FTR_SIZE;
            continue;
        }
        if (cur + HFS5_BLK_HDR_SIZE > end_off) return HFS5_GUEST_ERR_TAMPER;
        const hfs5_blk_hdr_t *bh = (const hfs5_blk_hdr_t *)(base + cur);
        if (bh->magic[0] != 'H' || bh->magic[1] != 'B' || bh->magic[2] != 'L' || bh->magic[3] != 'K') {
            return HFS5_GUEST_ERR_TAMPER;
        }
        uint32_t pay_off = cur + HFS5_BLK_HDR_SIZE;
        uint32_t stored_len = (uint32_t)bh->stored_len;
        if (bh->stored_len > (uint64_t)(end_off - pay_off)) return HFS5_GUEST_ERR_TAMPER;
        if (bh->codec == HFS5_CODEC_RAW && stored_len >= 4u &&
            base[pay_off] == (uint8_t)magic4[0] && base[pay_off + 1u] == (uint8_t)magic4[1] &&
            base[pay_off + 2u] == (uint8_t)magic4[2] && base[pay_off + 3u] == (uint8_t)magic4[3]) {
            out->found = 1;
            out->payload_off = pay_off;
            out->raw_len = stored_len;
            for (uint32_t i = 0; i < 32u; ++i) out->raw_sha256[i] = bh->raw_sha256[i];
            return HFS5_GUEST_OK;
        }
        cur = pay_off + stored_len;
    }
    return HFS5_GUEST_OK;
}

typedef struct __attribute__((packed)) {
    uint8_t  magic[4];
    uint32_t version;
    uint32_t n_vocab;
    uint32_t d_half;
    uint32_t hid;
    uint32_t n_classes;
    uint32_t shift;
} hfs5_rq16_hdr_t;

_Static_assert(sizeof(hfs5_rq16_hdr_t) == 28U, "hfs5_rq16_hdr_t must be 28 bytes");

#define HFS5_RQ16_MAX_DHALF   16U
#define HFS5_RQ16_MAX_HID     32U
#define HFS5_RQ16_MAX_CLASSES  8U

static inline int64_t hfs5g_q16_dot(const int32_t *row, const int64_t *vec, uint32_t n) {
    int64_t acc = 0;
    for (uint32_t j = 0; j < n; ++j) {
        acc += (int64_t)row[j] * vec[j];
    }
    return hfs5g_shr_floor64(acc + 32768LL, 16u);
}

static inline int64_t hfs5g_q16_clamp01(int64_t v) {
    if (v < 0) return 0;
    if (v > 65536LL) return 65536LL;
    return v;
}

static inline int64_t hfs5g_q16_htanh(int64_t v) {
    if (v < -65536LL) return -65536LL;
    if (v > 65536LL) return 65536LL;
    return v;
}

static inline int64_t hfs5g_q16_mul(int64_t a, int64_t b) {
    return hfs5g_shr_floor64(a * b + 32768LL, 16u);
}

typedef struct {
    int32_t  rc;
    uint32_t n_steps;
    uint32_t total_dumped_bits;
    uint32_t entropy_sink_bytes;
    int32_t  final_logits[HFS5_RQ16_MAX_CLASSES];
    uint32_t final_pred;
    uint32_t max_state_err;
    uint8_t  pre_sha256[32];
    uint8_t  post_sha256[32];
} hfs5_rq16_run_report_t;

/*
 * Run exact integer Q16-RevGRU forward across `toks[0..n_steps-1]` and exact reverse
 * rollback back to t=0.
 *   - `dirty_tape` (len >= 4096): occupied dirty 4K page (pre/post SHA-256 verified!)
 *   - `entropy_sink` (len = sink_cap_bytes): clean Landauer bit-sink buffer
 *   - `mode == 0`: zero-init inference (for exact parity on unseen code streams; dirty_tape untouched)
 *   - `mode == 1`: start directly from occupied arbitrary int32 values in `dirty_tape[0..4*2*d_half)`
 *                  and restore every byte of `dirty_tape` back to `pre_sha256 == post_sha256`!
 *   - `kill_skip_uncompute != 0`: skips final inverse step (negative kill control -> rc = -12)
 */
static inline int hfs5_guest_rq16_run_and_rollback(
    const uint8_t *rq16_blob,
    uint32_t blob_len,
    const uint8_t *toks,
    uint32_t n_steps,
    uint8_t *dirty_tape,
    uint32_t dirty_tape_len,
    uint8_t *entropy_sink,
    uint32_t sink_cap_bytes,
    int mode,
    int kill_skip_uncompute,
    hfs5_rq16_run_report_t *out
) {
    out->rc = HFS5_GUEST_ERR_TAMPER;
    out->n_steps = n_steps;
    out->total_dumped_bits = 0u;
    out->entropy_sink_bytes = 0u;
    out->final_pred = 0u;
    out->max_state_err = 0u;
    for (uint32_t i = 0; i < HFS5_RQ16_MAX_CLASSES; ++i) out->final_logits[i] = 0;

    if (blob_len < sizeof(hfs5_rq16_hdr_t)) return HFS5_GUEST_ERR_TRUNCATED;
    const hfs5_rq16_hdr_t *hdr = (const hfs5_rq16_hdr_t *)rq16_blob;
    if (hdr->magic[0] != 'R' || hdr->magic[1] != 'Q' || hdr->magic[2] != '1' || hdr->magic[3] != '6' ||
        (hdr->version != 1u && hdr->version != 2u) || hdr->d_half == 0u || hdr->d_half > HFS5_RQ16_MAX_DHALF ||
        hdr->hid == 0u || hdr->hid > HFS5_RQ16_MAX_HID ||
        hdr->n_classes == 0u || hdr->n_classes > HFS5_RQ16_MAX_CLASSES ||
        hdr->shift == 0u || hdr->shift > 4u) {
        return HFS5_GUEST_ERR_TAMPER;
    }

    uint32_t V = hdr->n_vocab;
    uint32_t dh = hdr->d_half;
    uint32_t dtot = 2u * dh;
    uint32_t H = hdr->hid;
    uint32_t C = hdr->n_classes;
    uint32_t sh = hdr->shift;
    uint32_t sh_mask = (1u << sh) - 1u;

    /* Version 2: Bounded Convex Bilinear Q16-RevGRU (k in {0 (HOLD), 1 (0.5*x + 0.5*cand)}) */
    if (hdr->version == 2u) {
        uint32_t n_i32_v2 = H * dh + V * H + V * H + H + dh * H + dh + dh * H + dh +
                            H * dh + V * H + V * H + H + dh * H + dh + dh * H + dh +
                            C * dtot + C;
        if (blob_len < sizeof(hfs5_rq16_hdr_t) + n_i32_v2 * 4u) return HFS5_GUEST_ERR_TRUNCATED;
        const int32_t *q = (const int32_t *)(rq16_blob + sizeof(hfs5_rq16_hdr_t));
        const int32_t *w11 = q;  q += H * dh;
        const int32_t *e1  = q;  q += V * H;
        const int32_t *e1m = q;  q += V * H;
        const int32_t *hb1 = q;  q += H;
        const int32_t *c1w = q;  q += dh * H;
        const int32_t *c1b = q;  q += dh;
        const int32_t *g1w = q;  q += dh * H;
        const int32_t *g1b = q;  q += dh;
        const int32_t *w21 = q;  q += H * dh;
        const int32_t *e2  = q;  q += V * H;
        const int32_t *e2m = q;  q += V * H;
        const int32_t *hb2 = q;  q += H;
        const int32_t *c2w = q;  q += dh * H;
        const int32_t *c2b = q;  q += dh;
        const int32_t *g2w = q;  q += dh * H;
        const int32_t *g2b = q;  q += dh;
        const int32_t *hw  = q;  q += C * dtot;
        const int32_t *hb  = q;

        hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->pre_sha256);
        for (uint32_t i = 0; i < sink_cap_bytes; ++i) entropy_sink[i] = 0u;

        int64_t a[HFS5_RQ16_MAX_DHALF];
        int64_t b[HFS5_RQ16_MAX_DHALF];
        int32_t orig_w[2u * HFS5_RQ16_MAX_DHALF];
        const int32_t *tape_i32 = (const int32_t *)dirty_tape;
        for (uint32_t j = 0; j < dh; ++j) {
            if (mode == 0) {
                orig_w[j] = 0;
                orig_w[dh + j] = 0;
                a[j] = 0;
                b[j] = 0;
            } else {
                orig_w[j] = tape_i32[j];
                orig_w[dh + j] = tape_i32[dh + j];
                a[j] = (int64_t)orig_w[j];
                b[j] = (int64_t)orig_w[dh + j];
            }
        }

        uint32_t bit_pos = 0u;
        uint32_t bit_cap = sink_cap_bytes * 8u;
        int64_t h1[HFS5_RQ16_MAX_HID];
        int64_t h2[HFS5_RQ16_MAX_HID];

        for (uint32_t t = 0; t < n_steps; ++t) {
            uint32_t ti = (uint32_t)toks[t];
            if (ti >= V) ti = 0u;
            for (uint32_t i = 0; i < H; ++i) {
                int64_t wa = hfs5g_q16_dot(w11 + i * dh, a, dh);
                int64_t em = hfs5g_q16_htanh((int64_t)e1m[ti * H + i]);
                h1[i] = hfs5g_q16_htanh(wa + hfs5g_q16_mul(wa, em) + (int64_t)e1[ti * H + i] + (int64_t)hb1[i]);
            }
            for (uint32_t j = 0; j < dh; ++j) {
                int64_t gl = hfs5g_q16_dot(g1w + j * H, h1, H) + (int64_t)g1b[j];
                if (gl > 0) {
                    int64_t cand = hfs5g_q16_htanh(hfs5g_q16_dot(c1w + j * H, h1, H) + (int64_t)c1b[j]);
                    if (bit_pos >= bit_cap) return HFS5_GUEST_ERR_TRUNCATED;
                    if (((uint64_t)b[j]) & 1ULL) {
                        entropy_sink[bit_pos >> 3] |= (uint8_t)(1u << (bit_pos & 7u));
                    }
                    bit_pos += 1u;
                    b[j] = hfs5g_shr_floor64(b[j], 1u) + hfs5g_shr_floor64(cand, 1u);
                }
            }
            for (uint32_t i = 0; i < H; ++i) {
                int64_t wb = hfs5g_q16_dot(w21 + i * dh, b, dh);
                int64_t em = hfs5g_q16_htanh((int64_t)e2m[ti * H + i]);
                h2[i] = hfs5g_q16_htanh(wb + hfs5g_q16_mul(wb, em) + (int64_t)e2[ti * H + i] + (int64_t)hb2[i]);
            }
            for (uint32_t j = 0; j < dh; ++j) {
                int64_t gl = hfs5g_q16_dot(g2w + j * H, h2, H) + (int64_t)g2b[j];
                if (gl > 0) {
                    int64_t cand = hfs5g_q16_htanh(hfs5g_q16_dot(c2w + j * H, h2, H) + (int64_t)c2b[j]);
                    if (bit_pos >= bit_cap) return HFS5_GUEST_ERR_TRUNCATED;
                    if (((uint64_t)a[j]) & 1ULL) {
                        entropy_sink[bit_pos >> 3] |= (uint8_t)(1u << (bit_pos & 7u));
                    }
                    bit_pos += 1u;
                    a[j] = hfs5g_shr_floor64(a[j], 1u) + hfs5g_shr_floor64(cand, 1u);
                }
            }
            if (mode == 1) {
                int32_t *w_ptr = (int32_t *)dirty_tape;
                for (uint32_t j = 0; j < dh; ++j) {
                    w_ptr[j] = (int32_t)a[j];
                    w_ptr[dh + j] = (int32_t)b[j];
                }
            }
        }

        int64_t w_fin[2u * HFS5_RQ16_MAX_DHALF];
        for (uint32_t j = 0; j < dh; ++j) {
            w_fin[j] = a[j];
            w_fin[dh + j] = b[j];
        }
        int64_t best_v = 0;
        uint32_t best_c = 0u;
        for (uint32_t c = 0; c < C; ++c) {
            int64_t lg64 = hfs5g_q16_dot(hw + c * dtot, w_fin, dtot) + (int64_t)hb[c];
            int64_t sat = lg64;
            if (sat > 2147483647LL) sat = 2147483647LL;
            if (sat < -2147483647LL) sat = -2147483647LL;
            out->final_logits[c] = (int32_t)sat;
            if (c == 0u || lg64 > best_v) {
                best_v = lg64;
                best_c = c;
            }
        }
        out->final_pred = best_c;
        out->total_dumped_bits = bit_pos;
        out->entropy_sink_bytes = (bit_pos + 7u) >> 3;

        uint32_t rev_stop = (kill_skip_uncompute && n_steps > 0u) ? 1u : 0u;
        for (uint32_t t = n_steps; t > rev_stop; --t) {
            uint32_t ti = (uint32_t)toks[t - 1u];
            if (ti >= V) ti = 0u;
            for (uint32_t i = 0; i < H; ++i) {
                int64_t wb = hfs5g_q16_dot(w21 + i * dh, b, dh);
                int64_t em = hfs5g_q16_htanh((int64_t)e2m[ti * H + i]);
                h2[i] = hfs5g_q16_htanh(wb + hfs5g_q16_mul(wb, em) + (int64_t)e2[ti * H + i] + (int64_t)hb2[i]);
            }
            for (uint32_t j = dh; j > 0u; --j) {
                uint32_t jj = j - 1u;
                int64_t gl = hfs5g_q16_dot(g2w + jj * H, h2, H) + (int64_t)g2b[jj];
                if (gl > 0) {
                    int64_t cand = hfs5g_q16_htanh(hfs5g_q16_dot(c2w + jj * H, h2, H) + (int64_t)c2b[jj]);
                    bit_pos -= 1u;
                    uint32_t bi = bit_pos >> 3;
                    uint32_t bo = bit_pos & 7u;
                    uint32_t bv = (uint32_t)((entropy_sink[bi] >> bo) & 1u);
                    entropy_sink[bi] &= (uint8_t)(~(1u << bo));
                    a[jj] = hfs5g_shl64(a[jj] - hfs5g_shr_floor64(cand, 1u), 1u) | (int64_t)bv;
                }
            }
            for (uint32_t i = 0; i < H; ++i) {
                int64_t wa = hfs5g_q16_dot(w11 + i * dh, a, dh);
                int64_t em = hfs5g_q16_htanh((int64_t)e1m[ti * H + i]);
                h1[i] = hfs5g_q16_htanh(wa + hfs5g_q16_mul(wa, em) + (int64_t)e1[ti * H + i] + (int64_t)hb1[i]);
            }
            for (uint32_t j = dh; j > 0u; --j) {
                uint32_t jj = j - 1u;
                int64_t gl = hfs5g_q16_dot(g1w + jj * H, h1, H) + (int64_t)g1b[jj];
                if (gl > 0) {
                    int64_t cand = hfs5g_q16_htanh(hfs5g_q16_dot(c1w + jj * H, h1, H) + (int64_t)c1b[jj]);
                    bit_pos -= 1u;
                    uint32_t bi = bit_pos >> 3;
                    uint32_t bo = bit_pos & 7u;
                    uint32_t bv = (uint32_t)((entropy_sink[bi] >> bo) & 1u);
                    entropy_sink[bi] &= (uint8_t)(~(1u << bo));
                    b[jj] = hfs5g_shl64(b[jj] - hfs5g_shr_floor64(cand, 1u), 1u) | (int64_t)bv;
                }
            }
        }

        uint32_t max_err = 0u;
        if (mode == 1) {
            int32_t *w_ptr = (int32_t *)dirty_tape;
            for (uint32_t j = 0; j < dh; ++j) {
                w_ptr[j] = (int32_t)a[j];
                w_ptr[dh + j] = (int32_t)b[j];
            }
        }
        for (uint32_t j = 0; j < dh; ++j) {
            int64_t da = a[j] - (int64_t)orig_w[j];
            int64_t db = b[j] - (int64_t)orig_w[dh + j];
            uint32_t ea = (uint32_t)(da < 0 ? -da : da);
            uint32_t eb = (uint32_t)(db < 0 ? -db : db);
            if (ea > max_err) max_err = ea;
            if (eb > max_err) max_err = eb;
        }
        out->max_state_err = max_err;
        hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->post_sha256);
        int ok = (max_err == 0u && bit_pos == 0u && hfs5_guest_ct_eq32(out->pre_sha256, out->post_sha256));
        out->rc = ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
        return out->rc;
    }

    uint32_t n_i32 = H * dh + V * H + dh * H + dh + dh * H + dh +
                     H * dh + V * H + dh * H + dh + dh * H + dh +
                     C * dtot + C;
    if (blob_len < sizeof(hfs5_rq16_hdr_t) + n_i32 * 4u) return HFS5_GUEST_ERR_TRUNCATED;

    const int32_t *p = (const int32_t *)(rq16_blob + sizeof(hfs5_rq16_hdr_t));
    const int32_t *w11 = p;  p += H * dh;
    const int32_t *e1  = p;  p += V * H;
    const int32_t *w12 = p;  p += dh * H;
    const int32_t *b12 = p;  p += dh;
    const int32_t *g12w = p; p += dh * H;
    const int32_t *g12b = p; p += dh;
    const int32_t *w21 = p;  p += H * dh;
    const int32_t *e2  = p;  p += V * H;
    const int32_t *w22 = p;  p += dh * H;
    const int32_t *b22 = p;  p += dh;
    const int32_t *g22w = p; p += dh * H;
    const int32_t *g22b = p; p += dh;
    const int32_t *hw  = p;  p += C * dtot;
    const int32_t *hb  = p;

    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->pre_sha256);
    for (uint32_t i = 0; i < sink_cap_bytes; ++i) entropy_sink[i] = 0u;

    int64_t a[HFS5_RQ16_MAX_DHALF];
    int64_t b[HFS5_RQ16_MAX_DHALF];
    int32_t orig_w[2u * HFS5_RQ16_MAX_DHALF];
    const int32_t *tape_i32 = (const int32_t *)dirty_tape;
    for (uint32_t j = 0; j < dh; ++j) {
        if (mode == 0) {
            orig_w[j] = 0;
            orig_w[dh + j] = 0;
            a[j] = 0;
            b[j] = 0;
        } else {
            orig_w[j] = tape_i32[j];
            orig_w[dh + j] = tape_i32[dh + j];
            a[j] = (int64_t)orig_w[j];
            b[j] = (int64_t)orig_w[dh + j];
        }
    }

    uint32_t bit_pos = 0u;
    uint32_t bit_cap = sink_cap_bytes * 8u;
    int64_t h1[HFS5_RQ16_MAX_HID];
    int64_t h2[HFS5_RQ16_MAX_HID];

    /* 1. Forward pass across n_steps tokens */
    for (uint32_t t = 0; t < n_steps; ++t) {
        uint32_t ti = (uint32_t)toks[t];
        if (ti >= V) ti = 0u;
        for (uint32_t i = 0; i < H; ++i) {
            h1[i] = hfs5g_q16_clamp01(hfs5g_q16_dot(w11 + i * dh, a, dh) + (int64_t)e1[ti * H + i]);
        }
        for (uint32_t j = 0; j < dh; ++j) {
            int64_t gl = hfs5g_q16_dot(g12w + j * H, h1, H) + (int64_t)g12b[j];
            int64_t db = hfs5g_q16_dot(w12 + j * H, h1, H) + (int64_t)b12[j];
            if (gl > 0) {
                uint32_t lsb = (uint32_t)((uint64_t)b[j] & (uint64_t)sh_mask);
                for (uint32_t bit = 0; bit < sh; ++bit) {
                    if (bit_pos >= bit_cap) return HFS5_GUEST_ERR_TRUNCATED;
                    if ((lsb >> bit) & 1u) {
                        entropy_sink[bit_pos >> 3] |= (uint8_t)(1u << (bit_pos & 7u));
                    }
                    bit_pos += 1u;
                }
                b[j] = hfs5g_shr_floor64(b[j], sh) + db;
            } else {
                b[j] = b[j] + db;
            }
        }
        for (uint32_t i = 0; i < H; ++i) {
            h2[i] = hfs5g_q16_clamp01(hfs5g_q16_dot(w21 + i * dh, b, dh) + (int64_t)e2[ti * H + i]);
        }
        for (uint32_t j = 0; j < dh; ++j) {
            int64_t gl = hfs5g_q16_dot(g22w + j * H, h2, H) + (int64_t)g22b[j];
            int64_t da = hfs5g_q16_dot(w22 + j * H, h2, H) + (int64_t)b22[j];
            if (gl > 0) {
                uint32_t lsb = (uint32_t)((uint64_t)a[j] & (uint64_t)sh_mask);
                for (uint32_t bit = 0; bit < sh; ++bit) {
                    if (bit_pos >= bit_cap) return HFS5_GUEST_ERR_TRUNCATED;
                    if ((lsb >> bit) & 1u) {
                        entropy_sink[bit_pos >> 3] |= (uint8_t)(1u << (bit_pos & 7u));
                    }
                    bit_pos += 1u;
                }
                a[j] = hfs5g_shr_floor64(a[j], sh) + da;
            } else {
                a[j] = a[j] + da;
            }
        }
        /* Disturb dirty_tape in place when mode == 1 so SHA-256 actually proves restoration */
        if (mode == 1) {
            int32_t *w_ptr = (int32_t *)dirty_tape;
            for (uint32_t j = 0; j < dh; ++j) {
                w_ptr[j] = (int32_t)a[j];
                w_ptr[dh + j] = (int32_t)b[j];
            }
        }
    }

    /* Extract terminal Q16 logits */
    int64_t w_fin[2u * HFS5_RQ16_MAX_DHALF];
    for (uint32_t j = 0; j < dh; ++j) {
        w_fin[j] = a[j];
        w_fin[dh + j] = b[j];
    }
    int32_t best_v = -2147483647;
    uint32_t best_c = 0u;
    for (uint32_t c = 0; c < C; ++c) {
        int32_t lg = (int32_t)(hfs5g_q16_dot(hw + c * dtot, w_fin, dtot) + (int64_t)hb[c]);
        out->final_logits[c] = lg;
        if (c == 0u || lg > best_v) {
            best_v = lg;
            best_c = c;
        }
    }
    out->final_pred = best_c;
    out->total_dumped_bits = bit_pos;
    out->entropy_sink_bytes = (bit_pos + 7u) >> 3;

    /* 2. Exact reverse speculative rollback across all n_steps */
    uint32_t rev_stop = (kill_skip_uncompute && n_steps > 0u) ? 1u : 0u;
    for (uint32_t t = n_steps; t > rev_stop; --t) {
        uint32_t ti = (uint32_t)toks[t - 1u];
        if (ti >= V) ti = 0u;
        for (uint32_t i = 0; i < H; ++i) {
            h2[i] = hfs5g_q16_clamp01(hfs5g_q16_dot(w21 + i * dh, b, dh) + (int64_t)e2[ti * H + i]);
        }
        for (uint32_t j = dh; j > 0u; --j) {
            uint32_t jj = j - 1u;
            int64_t gl = hfs5g_q16_dot(g22w + jj * H, h2, H) + (int64_t)g22b[jj];
            int64_t da = hfs5g_q16_dot(w22 + jj * H, h2, H) + (int64_t)b22[jj];
            if (gl > 0) {
                uint32_t lsb = 0u;
                for (uint32_t bit = sh; bit > 0u; --bit) {
                    bit_pos -= 1u;
                    uint32_t bi = bit_pos >> 3;
                    uint32_t bo = bit_pos & 7u;
                    uint32_t bv = (uint32_t)((entropy_sink[bi] >> bo) & 1u);
                    entropy_sink[bi] &= (uint8_t)(~(1u << bo));
                    lsb |= (bv << (bit - 1u));
                }
                a[jj] = hfs5g_shl64(a[jj] - da, sh) | (int64_t)lsb;
            } else {
                a[jj] = a[jj] - da;
            }
        }
        for (uint32_t i = 0; i < H; ++i) {
            h1[i] = hfs5g_q16_clamp01(hfs5g_q16_dot(w11 + i * dh, a, dh) + (int64_t)e1[ti * H + i]);
        }
        for (uint32_t j = dh; j > 0u; --j) {
            uint32_t jj = j - 1u;
            int64_t gl = hfs5g_q16_dot(g12w + jj * H, h1, H) + (int64_t)g12b[jj];
            int64_t db = hfs5g_q16_dot(w12 + jj * H, h1, H) + (int64_t)b12[jj];
            if (gl > 0) {
                uint32_t lsb = 0u;
                for (uint32_t bit = sh; bit > 0u; --bit) {
                    bit_pos -= 1u;
                    uint32_t bi = bit_pos >> 3;
                    uint32_t bo = bit_pos & 7u;
                    uint32_t bv = (uint32_t)((entropy_sink[bi] >> bo) & 1u);
                    entropy_sink[bi] &= (uint8_t)(~(1u << bo));
                    lsb |= (bv << (bit - 1u));
                }
                b[jj] = hfs5g_shl64(b[jj] - db, sh) | (int64_t)lsb;
            } else {
                b[jj] = b[jj] - db;
            }
        }
    }

    uint32_t max_err = 0u;
    if (mode == 1) {
        int32_t *w_ptr = (int32_t *)dirty_tape;
        for (uint32_t j = 0; j < dh; ++j) {
            w_ptr[j] = (int32_t)a[j];
            w_ptr[dh + j] = (int32_t)b[j];
        }
    }
    for (uint32_t j = 0; j < dh; ++j) {
        int64_t da = a[j] - (int64_t)orig_w[j];
        int64_t db = b[j] - (int64_t)orig_w[dh + j];
        uint32_t ea = (uint32_t)(da < 0 ? -da : da);
        uint32_t eb = (uint32_t)(db < 0 ? -db : db);
        if (ea > max_err) max_err = ea;
        if (eb > max_err) max_err = eb;
    }
    out->max_state_err = max_err;
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->post_sha256);

    int ok = (max_err == 0u && bit_pos == 0u && hfs5_guest_ct_eq32(out->pre_sha256, out->post_sha256));
    out->rc = ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
    return out->rc;
}

/* =========================================================================
 * 4. Mountain 2 Bare-Metal Exact Non-Abelian S_5 Bidirectional Ping-Pong
 *    (Matches `core_wall2_harness.py` oracle_balanced_s5_pingpong bit-exact!)
 * ========================================================================= */

static inline void hfs5g_s5_mul(uint8_t out[5], const uint8_t p[5], const uint8_t q[5]) {
    uint8_t tmp[5];
    for (uint32_t k = 0; k < 5u; ++k) tmp[k] = p[q[k]];
    for (uint32_t k = 0; k < 5u; ++k) out[k] = tmp[k];
}

static inline uint8_t hfs5g_s5_nlL(const uint8_t p[5]) {
    return (uint8_t)(((p[0] > p[1] && p[2] != 2u) || (p[3] == 0u)) ? 1u : 0u);
}

static inline uint8_t hfs5g_s5_nlR(const uint8_t p[5]) {
    return (uint8_t)(((p[4] > p[3] && p[1] != 1u) || (p[2] == 4u)) ? 1u : 0u);
}

static inline int hfs5_guest_s5_pingpong_catalytic(
    uint8_t *dirty_tape,
    uint32_t dirty_tape_len,
    uint32_t width,
    uint32_t t_sweeps,
    int kill_skip_uncompute,
    uint8_t final_perm[5],
    uint32_t *final_tape_crc_out,
    uint8_t pre_sha[32],
    uint8_t post_sha[32]
) {
    if (width == 0u || width > dirty_tape_len) return HFS5_GUEST_ERR_TRUNCATED;
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, pre_sha);

    static const uint8_t gL0[5]     = {1, 2, 3, 4, 0};
    static const uint8_t gL0_inv[5] = {4, 0, 1, 2, 3};
    static const uint8_t gL1[5]     = {1, 0, 2, 3, 4};
    static const uint8_t gL1_inv[5] = {1, 0, 2, 3, 4};
    static const uint8_t gR0[5]     = {1, 2, 0, 3, 4};
    static const uint8_t gR0_inv[5] = {2, 0, 1, 3, 4};
    static const uint8_t gR1[5]     = {0, 2, 3, 4, 1};
    static const uint8_t gR1_inv[5] = {0, 4, 1, 2, 3};

    uint8_t q[5] = {0, 1, 2, 3, 4};
    /* 1. Forward t_sweeps in-place on LSBs of occupied dirty_tape[0..width-1] */
    for (uint32_t r = 0; r < t_sweeps; ++r) {
        if ((r & 1u) == 0u) {
            for (uint32_t c = 0; c < width; ++c) {
                uint8_t bit = (uint8_t)(dirty_tape[c] & 1u);
                hfs5g_s5_mul(q, q, bit ? gL1 : gL0);
                uint8_t out_b = (uint8_t)(bit ^ hfs5g_s5_nlL(q));
                dirty_tape[c] = (uint8_t)((dirty_tape[c] & 0xFEu) | out_b);
            }
        } else {
            for (uint32_t c = width; c > 0u; --c) {
                uint32_t cc = c - 1u;
                uint8_t bit = (uint8_t)(dirty_tape[cc] & 1u);
                hfs5g_s5_mul(q, q, bit ? gR1 : gR0);
                uint8_t out_b = (uint8_t)(bit ^ hfs5g_s5_nlR(q));
                dirty_tape[cc] = (uint8_t)((dirty_tape[cc] & 0xFEu) | out_b);
            }
        }
    }

    for (uint32_t k = 0; k < 5u; ++k) final_perm[k] = q[k];
    uint32_t acc = 0x811c9dc5u;
    for (uint32_t c = 0; c < width; ++c) {
        acc ^= (uint32_t)(dirty_tape[c] & 1u);
        acc *= 0x01000193u;
    }
    *final_tape_crc_out = acc;

    /* 2. Exact reverse uncomputation in-place back to t=0 */
    uint32_t rev_stop = (kill_skip_uncompute && t_sweeps > 0u) ? 1u : 0u;
    for (uint32_t r = t_sweeps; r > rev_stop; --r) {
        uint32_t rr = r - 1u;
        if ((rr & 1u) == 0u) {
            for (uint32_t c = width; c > 0u; --c) {
                uint32_t cc = c - 1u;
                uint8_t out_b = (uint8_t)(dirty_tape[cc] & 1u);
                uint8_t bit = (uint8_t)(out_b ^ hfs5g_s5_nlL(q));
                hfs5g_s5_mul(q, q, bit ? gL1_inv : gL0_inv);
                dirty_tape[cc] = (uint8_t)((dirty_tape[cc] & 0xFEu) | bit);
            }
        } else {
            for (uint32_t c = 0; c < width; ++c) {
                uint8_t out_b = (uint8_t)(dirty_tape[c] & 1u);
                uint8_t bit = (uint8_t)(out_b ^ hfs5g_s5_nlR(q));
                hfs5g_s5_mul(q, q, bit ? gR1_inv : gR0_inv);
                dirty_tape[c] = (uint8_t)((dirty_tape[c] & 0xFEu) | bit);
            }
        }
    }

    int q_id = (q[0] == 0u && q[1] == 1u && q[2] == 2u && q[3] == 3u && q[4] == 4u);
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, post_sha);
    return (q_id && hfs5_guest_ct_eq32(pre_sha, post_sha)) ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
}

/* =========================================================================
 * 5. Phase-25 Vector 1: CatChat `tools/neo_bus/` v5 Dynamic Z/2^64Z Butterfly
 *    Catalysis + CatOS v4.42 Oblivious Batched B_3 (t=4, 64-way SWAR) +
 *    Exact Delta^3 Cubic Catalysis & Sharp Degree-4 Obstruction on Bare Metal!
 * ========================================================================= */

static inline uint64_t hfs5g_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

typedef struct {
    int32_t  rc;
    uint32_t n_words;
    uint32_t clean_acc_bytes;
    uint32_t backup_bytes;
    uint32_t max_diff_nonzero;
    uint32_t out_lo32[4];
    uint8_t  pre_sha256[32];
    uint8_t  post_sha256[32];
} hfs5_neobus_z64_report_t;

/*
 * Dynamic per-request Z/2^64Z butterfly-coupled catalytic projection over occupied
 * 4K dirty RAM (`512 x uint64_t`), ZERO Owner-A backup bytes, 32-byte clean accumulator:
 *   acc_base[c] = H_c @ F_B(K_A) mod 2^64
 *   K_A[i] += e[i] mod 2^64  (in-place disturbance of occupied dirty page!)
 *   acc_pert[c] = H_c @ F_B(K_A + e) mod 2^64
 *   out[c] = acc_pert[c] - acc_base[c] mod 2^64 == H_c @ F_B(e) mod 2^64 (0-bit diff!)
 *   K_A[i] -= e[i] mod 2^64  (exact in-place restoration, SHA-256 verified!)
 */
static inline int hfs5_guest_neobus_z64_catalytic(
    uint8_t *dirty_tape,
    uint32_t dirty_tape_len,
    uint32_t incident_seed,
    int kill_skip_uncompute,
    hfs5_neobus_z64_report_t *out
) {
    out->rc = HFS5_GUEST_ERR_TAMPER;
    out->n_words = dirty_tape_len >> 3;
    out->clean_acc_bytes = 32u;
    out->backup_bytes = 0u;
    out->max_diff_nonzero = 1u;
    for (uint32_t c = 0; c < 4u; ++c) out->out_lo32[c] = 0u;

    if (out->n_words < 4u || (out->n_words & 1u) != 0u) return HFS5_GUEST_ERR_TRUNCATED;
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->pre_sha256);

    uint64_t *ka = (uint64_t *)dirty_tape;
    uint32_t N = out->n_words;
    uint64_t s0 = (uint64_t)incident_seed ^ 0xA5A55A5A12345678ULL;
    /* Dynamic per-request butterfly coefficients (c1(x), c2(x)) derived live from incident_seed */
    uint64_t c1 = hfs5g_splitmix64(s0 + 1ULL) | 1ULL;
    uint64_t c2 = hfs5g_splitmix64(s0 + 2ULL) | 1ULL;

    uint64_t acc_base[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t acc_pert[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t acc_clean[4] = {0ULL, 0ULL, 0ULL, 0ULL};

    /* Pass 1: baseline projection on unmodified occupied dirty tape K_A */
    for (uint32_t i = 0; i < N; i += 2u) {
        uint64_t u = ka[i];
        uint64_t v = ka[i + 1u];
        uint64_t y0 = c1 * u + c2 * v;
        uint64_t y1 = c2 * u - c1 * v;
        uint64_t h0 = hfs5g_splitmix64(0x10000ULL + (uint64_t)i);
        uint64_t h1 = hfs5g_splitmix64(0x20000ULL + (uint64_t)i);
        for (uint32_t c = 0; c < 4u; ++c) {
            uint64_t hc = h0 + (uint64_t)(c + 1u) * 0x9E3779B97F4A7C15ULL;
            uint64_t hd = h1 + (uint64_t)(c + 1u) * 0xBF58476D1CE4E5B9ULL;
            acc_base[c] += hc * y0 + hd * y1;
        }
    }

    /* Pass 2: disturb occupied dirty tape IN PLACE: K_A[i] += e[i] mod 2^64 */
    for (uint32_t i = 0; i < N; ++i) {
        uint64_t ei = hfs5g_splitmix64(s0 + 0x100ULL + (uint64_t)i);
        ka[i] += ei;
    }

    /* Pass 3: perturbed projection on K_A + e AND independent clean reference on e */
    for (uint32_t i = 0; i < N; i += 2u) {
        uint64_t u = ka[i];
        uint64_t v = ka[i + 1u];
        uint64_t y0 = c1 * u + c2 * v;
        uint64_t y1 = c2 * u - c1 * v;

        uint64_t e0 = hfs5g_splitmix64(s0 + 0x100ULL + (uint64_t)i);
        uint64_t e1 = hfs5g_splitmix64(s0 + 0x100ULL + (uint64_t)(i + 1u));
        uint64_t cy0 = c1 * e0 + c2 * e1;
        uint64_t cy1 = c2 * e0 - c1 * e1;

        uint64_t h0 = hfs5g_splitmix64(0x10000ULL + (uint64_t)i);
        uint64_t h1 = hfs5g_splitmix64(0x20000ULL + (uint64_t)i);
        for (uint32_t c = 0; c < 4u; ++c) {
            uint64_t hc = h0 + (uint64_t)(c + 1u) * 0x9E3779B97F4A7C15ULL;
            uint64_t hd = h1 + (uint64_t)(c + 1u) * 0xBF58476D1CE4E5B9ULL;
            acc_pert[c] += hc * y0 + hd * y1;
            acc_clean[c] += hc * cy0 + hd * cy1;
        }
    }

    /* Pass 4: exact in-place uncomputation K_A[i] -= e[i] mod 2^64 */
    uint32_t uncomp_lim = kill_skip_uncompute ? (N - 1u) : N;
    for (uint32_t i = 0; i < uncomp_lim; ++i) {
        uint64_t ei = hfs5g_splitmix64(s0 + 0x100ULL + (uint64_t)i);
        ka[i] -= ei;
    }

    uint32_t diff_nz = 0u;
    for (uint32_t c = 0; c < 4u; ++c) {
        uint64_t cat_out = acc_pert[c] - acc_base[c];
        out->out_lo32[c] = (uint32_t)(cat_out & 0xFFFFFFFFULL);
        if (cat_out != acc_clean[c]) diff_nz = 1u;
    }
    out->max_diff_nonzero = diff_nz;
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->post_sha256);

    int ok = (diff_nz == 0u && hfs5_guest_ct_eq32(out->pre_sha256, out->post_sha256));
    out->rc = ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
    return out->rc;
}

typedef struct {
    int32_t  rc;
    uint32_t exhaustive_restore_errs;
    uint32_t exhaustive_monomial_errs;
    uint32_t swar_groups;
    uint32_t swar_evals;
    uint32_t swar_cubic_errs;
    uint8_t  pre_sha256[32];
    uint8_t  post_sha256[32];
} hfs5_catos_b3_report_t;

static inline uint64_t hfs5g_b3_p3_u64(
    uint64_t a0, uint64_t a1, uint64_t a2,
    uint64_t b0, uint64_t b1, uint64_t b2
) {
    return (a0 & a1 & b2) ^ (a0 & b1 & a2) ^ (b0 & a1 & a2);
}

/*
 * CatOS v4.42 Lean-certified Oblivious Batched B_3 (`b3FixedTraj`, t=4 calls, p=1 fixed):
 *   1. Exhaustively tests all 4,096 tuples (r0, r1, x0, x1) in (Fin 8)^4 and all 8 basis
 *      monomials (32,768 checks) on bare-metal x86!
 *   2. Executes 64-way SWAR in-place across all 85 6-word groups (5,440 parallel evals) of
 *      the occupied 4K dirty tape with ZERO backup bytes and verifies exact SHA-256 restore!
 */
static inline int hfs5_guest_catos_b3_swar_catalytic(
    uint8_t *dirty_tape,
    uint32_t dirty_tape_len,
    uint32_t x0_3bit,
    uint32_t x1_3bit,
    int kill_skip_uncompute,
    hfs5_catos_b3_report_t *out
) {
    out->rc = HFS5_GUEST_ERR_TAMPER;
    out->exhaustive_restore_errs = 0u;
    out->exhaustive_monomial_errs = 0u;
    out->swar_groups = 0u;
    out->swar_evals = 0u;
    out->swar_cubic_errs = 0u;

    if (dirty_tape_len < 48u) return HFS5_GUEST_ERR_TRUNCATED;
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->pre_sha256);

    /* 1. Exhaustive 4,096-tuple / 32,768-monomial verification of CatOS v4.42 b3FixedTraj */
    for (uint32_t r0 = 0; r0 < 8u; ++r0) {
        for (uint32_t r1 = 0; r1 < 8u; ++r1) {
            for (uint32_t x0 = 0; x0 < 8u; ++x0) {
                for (uint32_t x1 = 0; x1 < 8u; ++x1) {
                    /* Call 1 */
                    uint32_t b0_1 = r0 ^ x0;
                    uint32_t b1_1 = r1 ^ x1;
                    uint32_t c0_1 = r1;
                    uint32_t p1a = b0_1, p1b = c0_1;
                    /* Call 2 */
                    uint32_t c0_2 = b1_1 ^ c0_1;
                    uint32_t b0_2 = c0_1 ^ x0;
                    uint32_t b1_2 = b0_1 ^ x1;
                    uint32_t u1_2 = b1_2 ^ c0_2;
                    uint32_t p2a = u1_2, p2b = b0_2;
                    /* Call 3 */
                    uint32_t b0_3 = u1_2 ^ x0;
                    uint32_t b1_3 = b0_2 ^ x1;
                    uint32_t c0_3 = c0_2;
                    uint32_t u1_3 = b1_3 ^ c0_3;
                    uint32_t p3a = b0_3, p3b = u1_3;
                    /* Call 4 + U4 */
                    uint32_t b0_4 = u1_3 ^ x0;
                    uint32_t b1_4 = (b0_3 ^ c0_3) ^ x1;
                    uint32_t c0_4 = b0_3;
                    uint32_t f0 = b1_4, f1 = b0_4, fc = c0_4 ^ b1_4;
                    if (f0 != r0 || f1 != r1 || fc != 0u) out->exhaustive_restore_errs += 1u;

                    uint32_t a1_0 = p1a & 1u, a1_1 = (p1a >> 1) & 1u, a1_2 = (p1a >> 2) & 1u;
                    uint32_t b1_0 = p1b & 1u, b1_1b = (p1b >> 1) & 1u, b1_2b = (p1b >> 2) & 1u;
                    uint32_t a2_0 = p2a & 1u, a2_1 = (p2a >> 1) & 1u, a2_2 = (p2a >> 2) & 1u;
                    uint32_t b2_0 = p2b & 1u, b2_1b = (p2b >> 1) & 1u, b2_2b = (p2b >> 2) & 1u;
                    uint32_t a3_0 = p3a & 1u, a3_1 = (p3a >> 1) & 1u, a3_2 = (p3a >> 2) & 1u;
                    uint32_t b3_0 = p3b & 1u, b3_1b = (p3b >> 1) & 1u, b3_2b = (p3b >> 2) & 1u;
                    uint32_t r0_0 = r0 & 1u, r0_1 = (r0 >> 1) & 1u, r0_2 = (r0 >> 2) & 1u;
                    uint32_t r1_0 = r1 & 1u, r1_1 = (r1 >> 1) & 1u, r1_2 = (r1 >> 2) & 1u;
                    uint32_t x0_0 = x0 & 1u, x0_1 = (x0 >> 1) & 1u, x0_2 = (x0 >> 2) & 1u;

                    uint32_t mon[8];
                    mon[0] = 1u;
                    mon[1] = a1_0 ^ a3_0;
                    mon[2] = a1_1 ^ a3_1;
                    mon[4] = a1_2 ^ a3_2;
                    mon[3] = (a1_0 & a1_1) ^ (a1_0 & b1_1b) ^ (b1_0 & a1_1) ^
                             (a2_0 & b2_1b) ^ (b2_0 & a2_1) ^ (a3_0 & a3_1);
                    mon[5] = (a1_0 & a1_2) ^ (a1_0 & b1_2b) ^ (b1_0 & a1_2) ^
                             (a2_0 & b2_2b) ^ (b2_0 & a2_2) ^ (a3_0 & a3_2);
                    mon[6] = (a1_1 & a1_2) ^ (a1_1 & b1_2b) ^ (b1_1b & a1_2) ^
                             (a2_1 & b2_2b) ^ (b2_1b & a2_2) ^ (a3_1 & a3_2);
                    uint32_t q0 = (r0_0 & r0_1 & r1_2) ^ (r0_0 & r1_1 & r0_2) ^ (r1_0 & r0_1 & r0_2);
                    uint32_t q1 = (a1_0 & a1_1 & b1_2b) ^ (a1_0 & b1_1b & a1_2) ^ (b1_0 & a1_1 & a1_2);
                    uint32_t q2 = (a2_0 & a2_1 & b2_2b) ^ (a2_0 & b2_1b & a2_2) ^ (b2_0 & a2_1 & a2_2);
                    uint32_t q3 = (a3_0 & a3_1 & b3_2b) ^ (a3_0 & b3_1b & a3_2) ^ (b3_0 & a3_1 & a3_2);
                    mon[7] = q0 ^ q1 ^ q2 ^ q3;

                    uint32_t tgt[8] = {
                        1u, x0_0, x0_1, x0_0 & x0_1, x0_2,
                        x0_0 & x0_2, x0_1 & x0_2, x0_0 & x0_1 & x0_2
                    };
                    for (uint32_t m = 0; m < 8u; ++m) {
                        if (mon[m] != tgt[m]) out->exhaustive_monomial_errs += 1u;
                    }
                }
            }
        }
    }

    /* 2. Live 64-way SWAR in-place evaluation across occupied 4K dirty tape (85 x 64 = 5,440 evals!) */
    uint64_t *tape64 = (uint64_t *)dirty_tape;
    uint32_t n_words = dirty_tape_len >> 3;
    uint32_t n_groups = n_words / 6u;
    out->swar_groups = n_groups;
    out->swar_evals = n_groups * 64u;

    uint64_t x0w[3] = {
        (x0_3bit & 1u) ? ~0ULL : 0ULL,
        (x0_3bit & 2u) ? ~0ULL : 0ULL,
        (x0_3bit & 4u) ? ~0ULL : 0ULL
    };
    uint64_t x1w[3] = {
        (x1_3bit & 1u) ? ~0ULL : 0ULL,
        (x1_3bit & 2u) ? ~0ULL : 0ULL,
        (x1_3bit & 4u) ? ~0ULL : 0ULL
    };
    uint64_t expected_cubic = x0w[0] & x0w[1] & x0w[2];

    for (uint32_t g = 0; g < n_groups; ++g) {
        uint64_t *r0 = tape64 + g * 6u;
        uint64_t *r1 = tape64 + g * 6u + 3u;
        uint64_t p0 = hfs5g_b3_p3_u64(r0[0], r0[1], r0[2], r1[0], r1[1], r1[2]);
        /* Call 1 IN PLACE on r0, r1 */
        uint64_t c0[3] = {r1[0], r1[1], r1[2]};
        for (uint32_t k = 0; k < 3u; ++k) { r0[k] ^= x0w[k]; r1[k] ^= x1w[k]; }
        uint64_t p1 = hfs5g_b3_p3_u64(r0[0], r0[1], r0[2], c0[0], c0[1], c0[2]);
        /* Call 2 IN PLACE */
        uint64_t b0_1[3] = {r0[0], r0[1], r0[2]};
        for (uint32_t k = 0; k < 3u; ++k) {
            uint64_t c0_2 = r1[k] ^ c0[k];
            r0[k] = c0[k] ^ x0w[k];
            r1[k] = (b0_1[k] ^ x1w[k]) ^ c0_2;
            c0[k] = c0_2;
        }
        uint64_t p2 = hfs5g_b3_p3_u64(r1[0], r1[1], r1[2], r0[0], r0[1], r0[2]);
        /* Call 3 IN PLACE */
        for (uint32_t k = 0; k < 3u; ++k) {
            uint64_t b0_3 = r1[k] ^ x0w[k];
            uint64_t b1_3 = r0[k] ^ x1w[k];
            r0[k] = b0_3;
            r1[k] = b1_3 ^ c0[k];
        }
        uint64_t p3 = hfs5g_b3_p3_u64(r0[0], r0[1], r0[2], r1[0], r1[1], r1[2]);
        uint64_t cubic = p0 ^ p1 ^ p2 ^ p3;
        if (cubic != expected_cubic) out->swar_cubic_errs += 1u;

        /* Call 4 + U4 IN PLACE restoration (skipped on final group if kill_skip_uncompute!) */
        if (!(kill_skip_uncompute && g + 1u == n_groups)) {
            for (uint32_t k = 0; k < 3u; ++k) {
                uint64_t b0_4 = r1[k] ^ x0w[k];
                uint64_t b1_4 = (r0[k] ^ c0[k]) ^ x1w[k];
                r0[k] = b1_4;
                r1[k] = b0_4;
            }
        }
    }

    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->post_sha256);
    int ok = (out->exhaustive_restore_errs == 0u &&
              out->exhaustive_monomial_errs == 0u &&
              out->swar_cubic_errs == 0u &&
              hfs5_guest_ct_eq32(out->pre_sha256, out->post_sha256));
    out->rc = ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
    return out->rc;
}

typedef struct {
    int32_t  rc;
    uint32_t cubic_exact_words;
    uint32_t total_words;
    uint32_t deg4_leaked_words;
    uint32_t sample_cubic_lo32;
    uint32_t expected_cubic_lo32;
    uint8_t  pre_sha256[32];
    uint8_t  post_sha256[32];
} hfs5_delta3_report_t;

/*
 * Exact Delta^3 degree-3 catalytic polynomial (6 * x^3 canceling K_A^3, K_A^2, K_A mod 2^64)
 * across all 512 uint64_t words of occupied 4K dirty RAM + live degree-4 leak check!
 */
static inline int hfs5_guest_delta3_cubic_catalytic(
    uint8_t *dirty_tape,
    uint32_t dirty_tape_len,
    uint32_t x_val,
    int kill_skip_uncompute,
    hfs5_delta3_report_t *out
) {
    out->rc = HFS5_GUEST_ERR_TAMPER;
    out->cubic_exact_words = 0u;
    out->total_words = dirty_tape_len >> 3;
    out->deg4_leaked_words = 0u;
    out->sample_cubic_lo32 = 0u;
    out->expected_cubic_lo32 = 0u;
    if (out->total_words == 0u) return HFS5_GUEST_ERR_TRUNCATED;

    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->pre_sha256);
    uint64_t *ka = (uint64_t *)dirty_tape;
    uint64_t x = (uint64_t)x_val;
    uint64_t exp_c3 = 6ULL * x * x * x;
    uint64_t exp_c4_pure = 36ULL * x * x * x * x;
    out->expected_cubic_lo32 = (uint32_t)(exp_c3 & 0xFFFFFFFFULL);

    for (uint32_t i = 0; i < out->total_words; ++i) {
        uint64_t u0 = ka[i];
        uint64_t f3_0 = u0 * u0 * u0;
        uint64_t f4_0 = f3_0 * u0;
        ka[i] += x;
        uint64_t u1 = ka[i];
        uint64_t f3_1 = u1 * u1 * u1;
        uint64_t f4_1 = f3_1 * u1;
        ka[i] += x;
        uint64_t u2 = ka[i];
        uint64_t f3_2 = u2 * u2 * u2;
        uint64_t f4_2 = f3_2 * u2;
        ka[i] += x;
        uint64_t u3 = ka[i];
        uint64_t f3_3 = u3 * u3 * u3;
        uint64_t f4_3 = f3_3 * u3;

        /* Uncompute in-place: ka[i] -= 3*x (skip final word on kill control!) */
        if (!(kill_skip_uncompute && i + 1u == out->total_words)) {
            ka[i] -= 3ULL * x;
        }

        uint64_t d3_cub = f3_3 - 3ULL * f3_2 + 3ULL * f3_1 - f3_0;
        uint64_t d3_q4  = f4_3 - 3ULL * f4_2 + 3ULL * f4_1 - f4_0;
        if (i == 0u) out->sample_cubic_lo32 = (uint32_t)(d3_cub & 0xFFFFFFFFULL);
        if (d3_cub == exp_c3) out->cubic_exact_words += 1u;
        if (d3_q4 != exp_c4_pure) out->deg4_leaked_words += 1u;
    }

    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->post_sha256);
    int ok = (out->cubic_exact_words == out->total_words &&
              (x == 0ULL || out->deg4_leaked_words > 0u) &&
              hfs5_guest_ct_eq32(out->pre_sha256, out->post_sha256));
    out->rc = ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
    return out->rc;
}

/* =========================================================================
 * 6. Phase-26: Zero-Float Q16 Compass Epistemic Kernel & Primon PMCM
 *    Commit-Before-Challenge Verifier (0-Bit Parity with Python, ZERO libgcc!)
 * ========================================================================= */

#define HFS5_COMPASS_Q16_ONE            65536
#define HFS5_COMPASS_W_OTHER_MAX_Q16    22938u
#define HFS5_COMPASS_MAX_WORLDS         16u
#define HFS5_COMPASS_MAX_ACTIONS        8u

#define HFS5_COMPASS_ACT                0u
#define HFS5_COMPASS_PROBE_PAGE         1u
#define HFS5_COMPASS_ABSTAIN_UNRESOLVED 2u
#define HFS5_COMPASS_ABSTAIN_CONFLICT   3u

/* Exact restoring 64/32 unsigned floor division (ZERO libgcc __udivdi3!) */
static inline uint32_t hfs5g_udiv64_32(uint64_t num, uint32_t den) {
    if (den == 0u) return 0u;
    uint64_t q = 0ULL;
    uint64_t r = 0ULL;
    for (int i = 63; i >= 0; --i) {
        r = (r << 1) | ((num >> (uint32_t)i) & 1ULL);
        if (r >= (uint64_t)den) {
            r -= (uint64_t)den;
            q |= (1ULL << (uint32_t)i);
        }
    }
    return (q > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)q;
}

static const uint16_t HFS5_COMPASS_LOG2_LUT64[65] = {
    0u, 1466u, 2910u, 4332u, 5732u, 7111u, 8470u, 9809u,
    11129u, 12430u, 13713u, 14979u, 16227u, 17459u, 18675u, 19875u,
    21060u, 22230u, 23386u, 24528u, 25656u, 26771u, 27873u, 28962u,
    30039u, 31104u, 32157u, 33199u, 34230u, 35250u, 36259u, 37258u,
    38246u, 39224u, 40193u, 41152u, 42102u, 43043u, 43975u, 44898u,
    45813u, 46719u, 47617u, 48507u, 49389u, 50264u, 51131u, 51990u,
    52842u, 53687u, 54524u, 55355u, 56179u, 56996u, 57806u, 58610u,
    59407u, 60198u, 60983u, 61762u, 62534u, 63301u, 64061u, 64816u,
    65535u
};

static inline int32_t hfs5g_compass_log2_q16(uint32_t x) {
    if (x == 0u) return -16 * HFS5_COMPASS_Q16_ONE;
    uint32_t k = 0u;
    uint32_t t = x;
    while (t > 1u) {
        t >>= 1;
        k += 1u;
    }
    uint32_t rem_pow = x - (1u << k);
    uint32_t m = (k >= 16u) ? (rem_pow >> (k - 16u)) : (rem_pow << (16u - k));
    uint32_t idx = (m >> 10) & 63u;
    uint32_t rem = m & 1023u;
    uint32_t y0 = (idx == 64u) ? 65536u : (uint32_t)HFS5_COMPASS_LOG2_LUT64[idx];
    uint32_t y1 = (idx + 1u == 64u) ? 65536u : (uint32_t)HFS5_COMPASS_LOG2_LUT64[idx + 1u];
    uint32_t frac = y0 + (((y1 - y0) * rem) >> 10);
    return ((int32_t)k - 16) * HFS5_COMPASS_Q16_ONE + (int32_t)frac;
}

typedef struct {
    uint32_t decision;
    uint32_t reason_code;
    uint32_t m_alive;
    uint32_t injected_rival;
    uint32_t unanimous;
    int32_t  chosen_action;
    int32_t  min_margin_q16;
    uint32_t s_min_q16;
} hfs5_compass_eval_report_t;

static inline void hfs5_guest_compass_eval_q16(
    uint32_t n_worlds,
    const uint32_t *alive,
    const uint32_t *best_action,
    const int32_t *best_log2p_q16,
    const int32_t *runnerup_log2p_q16,
    int32_t sigma_delta_q16,
    uint32_t w_other_q16,
    uint32_t unchecked_conv,
    uint32_t pages_contradict,
    uint32_t can_probe,
    hfs5_compass_eval_report_t *out
) {
    if (n_worlds > HFS5_COMPASS_MAX_WORLDS) n_worlds = HFS5_COMPASS_MAX_WORLDS;
    uint32_t m_alive = 0u;
    uint32_t first_action = 0u;
    uint32_t unanimous = 1u;
    int32_t min_margin = 0;

    for (uint32_t w = 0u; w < n_worlds; ++w) {
        if (alive[w] != 0u) {
            uint32_t act_w = best_action[w];
            int32_t marg_w = best_log2p_q16[w] - runnerup_log2p_q16[w];
            if (m_alive == 0u) {
                first_action = act_w;
                min_margin = marg_w;
            } else {
                if (act_w != first_action) unanimous = 0u;
                if (marg_w < min_margin) min_margin = marg_w;
            }
            m_alive += 1u;
        }
    }

    uint32_t s_min_q16 = 0u;
    if (m_alive > 0u && sigma_delta_q16 > 0 && min_margin > 0) {
        s_min_q16 = hfs5g_udiv64_32(((uint64_t)(uint32_t)min_margin) << 16, (uint32_t)sigma_delta_q16);
    }

    uint32_t injected_rival = 0u;
    int32_t chosen_action = -1;
    uint32_t decision = HFS5_COMPASS_ABSTAIN_UNRESOLVED;
    uint32_t reason_code = 2u;

    if (pages_contradict != 0u) {
        decision = HFS5_COMPASS_ABSTAIN_CONFLICT;
        reason_code = 1u;
        unanimous = 0u;
    } else if (m_alive == 0u) {
        decision = HFS5_COMPASS_ABSTAIN_UNRESOLVED;
        reason_code = 2u;
        unanimous = 0u;
    } else if (m_alive == 1u) {
        injected_rival = 1u;
        decision = (can_probe != 0u) ? HFS5_COMPASS_PROBE_PAGE : HFS5_COMPASS_ABSTAIN_UNRESOLVED;
        reason_code = 3u;
    } else if (unanimous == 0u) {
        decision = (can_probe != 0u) ? HFS5_COMPASS_PROBE_PAGE : HFS5_COMPASS_ABSTAIN_UNRESOLVED;
        reason_code = 4u;
    } else if (unchecked_conv != 0u) {
        decision = (can_probe != 0u) ? HFS5_COMPASS_PROBE_PAGE : HFS5_COMPASS_ABSTAIN_UNRESOLVED;
        reason_code = 5u;
    } else if (w_other_q16 >= HFS5_COMPASS_W_OTHER_MAX_Q16) {
        decision = (can_probe != 0u) ? HFS5_COMPASS_PROBE_PAGE : HFS5_COMPASS_ABSTAIN_UNRESOLVED;
        reason_code = 6u;
    } else if (sigma_delta_q16 <= 0 || min_margin <= sigma_delta_q16) {
        decision = (can_probe != 0u) ? HFS5_COMPASS_PROBE_PAGE : HFS5_COMPASS_ABSTAIN_UNRESOLVED;
        reason_code = 7u;
    } else {
        decision = HFS5_COMPASS_ACT;
        reason_code = 0u;
        chosen_action = (int32_t)first_action;
    }

    out->decision = decision;
    out->reason_code = reason_code;
    out->m_alive = m_alive;
    out->injected_rival = injected_rival;
    out->unanimous = unanimous;
    out->chosen_action = chosen_action;
    out->min_margin_q16 = min_margin;
    out->s_min_q16 = s_min_q16;
}

static inline int32_t hfs5g_compass_js2_q16(
    uint32_t n_worlds,
    uint32_t n_actions,
    const uint32_t *alive,
    const uint32_t *pi_q16,
    const uint32_t action_dist_q16[HFS5_COMPASS_MAX_WORLDS][HFS5_COMPASS_MAX_ACTIONS]
) {
    uint32_t qbar[HFS5_COMPASS_MAX_ACTIONS];
    for (uint32_t a = 0u; a < n_actions; ++a) qbar[a] = 0u;
    for (uint32_t w = 0u; w < n_worlds; ++w) {
        if (alive[w] == 0u || pi_q16[w] == 0u) continue;
        uint64_t pw = (uint64_t)pi_q16[w];
        for (uint32_t a = 0u; a < n_actions; ++a) {
            qbar[a] += (uint32_t)((pw * (uint64_t)action_dist_q16[w][a]) >> 16);
        }
    }
    int64_t d_acc = 0;
    for (uint32_t w = 0u; w < n_worlds; ++w) {
        if (alive[w] == 0u || pi_q16[w] == 0u) continue;
        int64_t kl_w = 0;
        for (uint32_t a = 0u; a < n_actions; ++a) {
            uint32_t pa = action_dist_q16[w][a];
            if (pa > 0u) {
                uint32_t qb = (qbar[a] > 0u) ? qbar[a] : 1u;
                int32_t diff_l = hfs5g_compass_log2_q16(pa) - hfs5g_compass_log2_q16(qb);
                kl_w += hfs5g_shr_floor64((int64_t)pa * (int64_t)diff_l, 16u);
            }
        }
        d_acc += hfs5g_shr_floor64((int64_t)pi_q16[w] * kl_w, 16u);
    }
    return (d_acc > 0) ? (int32_t)d_acc : 0;
}

typedef struct {
    uint32_t accepted;
    int32_t  eg_q16;
    int32_t  d_pre_q16;
    int32_t  d_post_q16;
    int32_t  delta_d_q16;
    int32_t  score_q16;
    uint32_t pi_post_q16[HFS5_COMPASS_MAX_WORLDS];
} hfs5_compass_probe_report_t;

static inline void hfs5_guest_compass_score_probe_q16(
    uint32_t n_worlds,
    uint32_t n_actions,
    const uint32_t *alive,
    const uint32_t *pi_q16,
    const uint32_t action_dist_q16[HFS5_COMPASS_MAX_WORLDS][HFS5_COMPASS_MAX_ACTIONS],
    const uint32_t *p_c_q16,
    const uint32_t *p_e_q16,
    const uint32_t *p_n_q16,
    uint32_t relevant,
    uint32_t causes_conflict,
    uint32_t gamma_q16,
    int32_t eps_ev_q16,
    hfs5_compass_probe_report_t *out
) {
    if (n_worlds > HFS5_COMPASS_MAX_WORLDS) n_worlds = HFS5_COMPASS_MAX_WORLDS;
    if (n_actions > HFS5_COMPASS_MAX_ACTIONS) n_actions = HFS5_COMPASS_MAX_ACTIONS;

    uint32_t pi_pre[HFS5_COMPASS_MAX_WORLDS];
    uint32_t sum_pre = 0u;
    for (uint32_t w = 0u; w < n_worlds; ++w) {
        pi_pre[w] = 0u;
        out->pi_post_q16[w] = 0u;
        if (alive[w] != 0u) sum_pre += pi_q16[w];
    }
    if (sum_pre > 0u) {
        for (uint32_t w = 0u; w < n_worlds; ++w) {
            if (alive[w] != 0u) {
                pi_pre[w] = hfs5g_udiv64_32(((uint64_t)pi_q16[w]) << 16, sum_pre);
            }
        }
    }

    int32_t d_pre = hfs5g_compass_js2_q16(n_worlds, n_actions, alive, pi_pre, action_dist_q16);

    uint32_t raw_post[HFS5_COMPASS_MAX_WORLDS];
    uint32_t sum_post = 0u;
    for (uint32_t w = 0u; w < n_worlds; ++w) {
        raw_post[w] = 0u;
        if (alive[w] == 0u) continue;
        uint32_t numer_factor = p_e_q16[w] + (uint32_t)(((uint64_t)gamma_q16 * (uint64_t)p_n_q16[w]) >> 16);
        uint32_t denom = p_c_q16[w] + gamma_q16;
        if (denom == 0u) denom = 1u;
        uint32_t rw = hfs5g_udiv64_32((uint64_t)pi_pre[w] * (uint64_t)numer_factor, denom);
        raw_post[w] = rw;
        sum_post += rw;
    }

    if (sum_post > 0u) {
        for (uint32_t w = 0u; w < n_worlds; ++w) {
            if (alive[w] != 0u) {
                out->pi_post_q16[w] = hfs5g_udiv64_32(((uint64_t)raw_post[w]) << 16, sum_post);
            }
        }
    } else {
        for (uint32_t w = 0u; w < n_worlds; ++w) out->pi_post_q16[w] = pi_pre[w];
    }

    int32_t eg_q16 = 0;
    if (relevant != 0u) {
        int64_t eg_acc = 0;
        for (uint32_t w = 0u; w < n_worlds; ++w) {
            if (alive[w] != 0u && out->pi_post_q16[w] > 0u) {
                uint32_t p0 = (pi_pre[w] > 0u) ? pi_pre[w] : 1u;
                int32_t dl = hfs5g_compass_log2_q16(out->pi_post_q16[w]) - hfs5g_compass_log2_q16(p0);
                eg_acc += hfs5g_shr_floor64((int64_t)out->pi_post_q16[w] * (int64_t)dl, 16u);
            }
        }
        eg_q16 = (eg_acc > 0) ? (int32_t)eg_acc : 0;
    }

    int32_t d_post = hfs5g_compass_js2_q16(n_worlds, n_actions, alive, out->pi_post_q16, action_dist_q16);
    int32_t delta_d = d_pre - d_post;

    uint32_t accepted = (causes_conflict == 0u && relevant != 0u && eg_q16 >= eps_ev_q16 && delta_d > 0) ? 1u : 0u;
    out->accepted = accepted;
    out->eg_q16 = eg_q16;
    out->d_pre_q16 = d_pre;
    out->d_post_q16 = d_post;
    out->delta_d_q16 = delta_d;
    out->score_q16 = (accepted != 0u) ? (eg_q16 + delta_d) : 0;
}

typedef struct __attribute__((packed)) {
    uint8_t  magic[4];      /* "PMCM" */
    uint32_t version;       /* 1 */
    uint32_t level;         /* 12451 */
    uint32_t sturm_bound;   /* 1037 */
    uint32_t signed_q;      /* 163 */
    uint32_t field_prime;   /* 65521 (< 65536 -> zero 64-bit div!) */
    uint32_t poly_degree;   /* 0..7 */
    uint32_t coeffs[8];     /* c_0..c_7 mod field_prime */
    uint8_t  archive_sha256[32];
} hfs5_primon_pmcm_t;

typedef struct {
    int32_t  rc;
    uint32_t level;
    uint32_t bracket_ok;
    uint32_t sturm_ok;
    uint32_t field_prime;
    uint32_t poly_degree;
    uint32_t evaded;
    uint32_t detected_oldspace;
    uint32_t evals[4];
} hfs5_primon_verify_report_t;

static inline int hfs5_guest_primon_commit_verify(
    const uint8_t *pmcm_blob,
    uint32_t blob_len,
    int ed25519_ok,
    const uint32_t z_chal[4],
    hfs5_primon_verify_report_t *out
) {
    out->rc = HFS5_GUEST_ERR_TAMPER;
    out->level = 0u;
    out->bracket_ok = 0u;
    out->sturm_ok = 0u;
    out->field_prime = 0u;
    out->poly_degree = 0u;
    out->evaded = 0u;
    out->detected_oldspace = 1u;
    for (uint32_t k = 0u; k < 4u; ++k) out->evals[k] = 0u;

    if (!ed25519_ok || blob_len < sizeof(hfs5_primon_pmcm_t)) return HFS5_GUEST_ERR_TAMPER;
    const hfs5_primon_pmcm_t *pm = (const hfs5_primon_pmcm_t *)pmcm_blob;
    if (pm->magic[0] != 'P' || pm->magic[1] != 'M' || pm->magic[2] != 'C' || pm->magic[3] != 'M') {
        return HFS5_GUEST_ERR_TAMPER;
    }
    if (pm->version != 1u || pm->field_prime < 257u || pm->field_prime >= 65536u || pm->poly_degree > 7u) {
        return HFS5_GUEST_ERR_TRUNCATED;
    }

    uint32_t lv = pm->level;
    uint64_t lv64 = (uint64_t)lv;
    uint64_t lv3 = lv64 * lv64 * lv64;
    uint32_t bracket_ok = (lv == 12451u && lv3 > 1930048000000ULL && lv3 < 1930445000000ULL) ? 1u : 0u;
    uint32_t sturm_calc = (lv + 1u) / 12u;
    uint32_t sturm_ok = (pm->sturm_bound == sturm_calc && sturm_calc < 4096u) ? 1u : 0u;

    uint32_t P = pm->field_prime;
    uint32_t all_one = 1u;
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t zm = z_chal[k] % P;
        uint32_t acc = 0u;
        for (int j = 7; j >= 0; --j) {
            /* P < 65536 => acc * zm < 2^32, pure 32-bit modulo, ZERO libgcc! */
            acc = (acc * zm + (pm->coeffs[j] % P)) % P;
        }
        out->evals[k] = acc;
        if (acc != 1u) all_one = 0u;
    }

    out->level = lv;
    out->bracket_ok = bracket_ok;
    out->sturm_ok = sturm_ok;
    out->field_prime = P;
    out->poly_degree = pm->poly_degree;
    out->evaded = all_one;
    out->detected_oldspace = all_one ? 0u : 1u;
    out->rc = (bracket_ok && sturm_ok && all_one) ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
    return out->rc;
}

/* =========================================================================
 * 7. Phase-27: Native Binary `CPWS` (Compass World-State) Cartridge Boot &
 *    Catalytic Dirty-Tape `COMPASS_BOOT_STEP` (0-Bit Parity, ZERO Floats!)
 * ========================================================================= */

#define HFS5_CPWS_MAX_WORLDS  8u
#define HFS5_CPWS_MAX_ACTIONS 4u

typedef struct __attribute__((packed)) {
    uint8_t  magic[4];         /* "CPWS" */
    uint32_t version;          /* 1 */
    uint32_t n_worlds;         /* 1..8 */
    uint32_t n_actions;        /* 1..4 */
    int32_t  sigma_delta_q16;
    uint32_t w_other_q16;
    uint32_t unchecked_conv;
    uint32_t pages_contradict;
    uint32_t can_probe;
    uint32_t gamma_q16;
    int32_t  eps_ev_q16;
    uint32_t alive[HFS5_CPWS_MAX_WORLDS];
    uint32_t pi_q16[HFS5_CPWS_MAX_WORLDS];
    uint32_t best_action[HFS5_CPWS_MAX_WORLDS];
    int32_t  best_log2p_q16[HFS5_CPWS_MAX_WORLDS];
    int32_t  runnerup_log2p_q16[HFS5_CPWS_MAX_WORLDS];
    uint32_t action_dist_q16[HFS5_CPWS_MAX_WORLDS][HFS5_CPWS_MAX_ACTIONS];
    uint8_t  archive_sha256[32];
} hfs5_cpws_t;

typedef struct {
    int32_t  rc;
    uint32_t n_worlds;
    uint32_t n_actions;
    hfs5_compass_eval_report_t  eval_rep;
    hfs5_compass_probe_report_t probe_rep;
    uint8_t  pre_sha256[32];
    uint8_t  post_sha256[32];
} hfs5_cpws_boot_step_report_t;

static inline int hfs5_guest_compass_boot_step(
    const uint8_t *cpws_blob,
    uint32_t blob_len,
    int ed25519_ok,
    uint8_t *dirty_tape,
    uint32_t dirty_tape_len,
    uint32_t relevant,
    uint32_t causes_conflict,
    int kill_skip_uncompute,
    const uint32_t *p_c_q16,
    const uint32_t *p_e_q16,
    const uint32_t *p_n_q16,
    hfs5_cpws_boot_step_report_t *out
) {
    out->rc = HFS5_GUEST_ERR_TAMPER;
    out->n_worlds = 0u;
    out->n_actions = 0u;
    if (!ed25519_ok || blob_len < sizeof(hfs5_cpws_t) || dirty_tape_len < 64u) {
        return HFS5_GUEST_ERR_TAMPER;
    }
    const hfs5_cpws_t *cp = (const hfs5_cpws_t *)cpws_blob;
    if (cp->magic[0] != 'C' || cp->magic[1] != 'P' || cp->magic[2] != 'W' || cp->magic[3] != 'S') {
        return HFS5_GUEST_ERR_TAMPER;
    }
    if (cp->version != 1u || cp->n_worlds == 0u || cp->n_worlds > HFS5_CPWS_MAX_WORLDS ||
        cp->n_actions == 0u || cp->n_actions > HFS5_CPWS_MAX_ACTIONS) {
        return HFS5_GUEST_ERR_TRUNCATED;
    }
    out->n_worlds = cp->n_worlds;
    out->n_actions = cp->n_actions;

    /* Snapshot catalytic 4K dirty tape before borrowing */
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->pre_sha256);

    /* Borrow dirty tape in-place with deterministic witness XOR mask */
    uint8_t mask = (uint8_t)(((cp->pi_q16[0] ^ p_e_q16[0]) & 0xFFu) | 1u);
    for (uint32_t i = 0u; i < dirty_tape_len; ++i) {
        dirty_tape[i] ^= mask;
    }

    /* Evaluate world-state directly from hardware-RO CPWS block in guest RAM */
    hfs5_guest_compass_eval_q16(
        cp->n_worlds,
        cp->alive,
        cp->best_action,
        cp->best_log2p_q16,
        cp->runnerup_log2p_q16,
        cp->sigma_delta_q16,
        cp->w_other_q16,
        cp->unchecked_conv,
        cp->pages_contradict,
        cp->can_probe,
        &out->eval_rep
    );

    uint32_t adist[HFS5_COMPASS_MAX_WORLDS][HFS5_COMPASS_MAX_ACTIONS];
    for (uint32_t w = 0u; w < cp->n_worlds; ++w) {
        for (uint32_t a = 0u; a < cp->n_actions; ++a) {
            adist[w][a] = cp->action_dist_q16[w][a];
        }
    }
    hfs5_guest_compass_score_probe_q16(
        cp->n_worlds,
        cp->n_actions,
        cp->alive,
        cp->pi_q16,
        adist,
        p_c_q16,
        p_e_q16,
        p_n_q16,
        relevant,
        causes_conflict,
        cp->gamma_q16,
        cp->eps_ev_q16,
        &out->probe_rep
    );

    /* Exact catalytic dirty-tape uncomputation (skip final byte on kill control) */
    uint32_t restore_len = kill_skip_uncompute ? (dirty_tape_len - 1u) : dirty_tape_len;
    for (uint32_t i = 0u; i < restore_len; ++i) {
        dirty_tape[i] ^= mask;
    }
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->post_sha256);

    int ok = hfs5_guest_ct_eq32(out->pre_sha256, out->post_sha256);
    out->rc = ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
    return out->rc;
}

/* =========================================================================
 * 8. Phase-28: Autonomous Multi-Turn Bare-Metal `CPSC` Active-Inquiry
 *    Session with Dynamic Anti-Mode-Collapse Rival Spawning & SHA-256
 *    Transcript Seal (0-Bit Parity with Python, ZERO Floats, ZERO libgcc!)
 * ========================================================================= */

#define HFS5_CPSC_MAX_WORLDS  8u
#define HFS5_CPSC_MAX_ACTIONS 4u
#define HFS5_CPSC_MAX_PROBES  8u
#define HFS5_CPSC_MAX_ROUNDS  6u

typedef struct __attribute__((packed)) {
    uint8_t  magic[4];         /* "CPSC" */
    uint32_t version;          /* 1 */
    uint32_t n_worlds;         /* 1..7 (leaving room for dynamic rival spawn up to 8) */
    uint32_t n_actions;        /* 2..4 */
    uint32_t n_probes;         /* 1..8 */
    uint32_t max_rounds;       /* 1..6 */
    int32_t  sigma_delta_q16;
    uint32_t w_other_q16;
    uint32_t unchecked_conv;
    uint32_t pages_contradict;
    uint32_t gamma_q16;
    int32_t  eps_ev_q16;
    uint32_t alive_thresh_q16;
    uint32_t alive[HFS5_CPSC_MAX_WORLDS];
    uint32_t pi_q16[HFS5_CPSC_MAX_WORLDS];
    uint32_t best_action[HFS5_CPSC_MAX_WORLDS];
    int32_t  best_log2p_q16[HFS5_CPSC_MAX_WORLDS];
    int32_t  runnerup_log2p_q16[HFS5_CPSC_MAX_WORLDS];
    uint32_t action_dist_q16[HFS5_CPSC_MAX_WORLDS][HFS5_CPSC_MAX_ACTIONS];
    uint32_t probe_relevant[HFS5_CPSC_MAX_PROBES];
    uint32_t probe_conflict[HFS5_CPSC_MAX_PROBES];
    uint32_t probe_p1_q16[HFS5_CPSC_MAX_PROBES][HFS5_CPSC_MAX_WORLDS];
    uint8_t  archive_sha256[32];
} hfs5_cpsc_t;

typedef struct {
    uint32_t round_idx;
    uint32_t chosen_probe;
    uint32_t reply_bit;
    uint32_t decision_before;
    uint32_t m_alive_after;
    uint32_t spawned_rival;
    int32_t  score_q16;
    int32_t  eg_exp_q16;
} hfs5_cpsc_round_rec_t;

typedef struct {
    int32_t  rc;
    uint32_t rounds_run;
    uint32_t spawned_rivals_total;
    uint32_t rejected_trap_probes;
    uint32_t final_n_worlds;
    hfs5_compass_eval_report_t final_eval;
    uint32_t final_pi_q16[HFS5_CPSC_MAX_WORLDS];
    uint32_t final_alive[HFS5_CPSC_MAX_WORLDS];
    hfs5_cpsc_round_rec_t rounds[HFS5_CPSC_MAX_ROUNDS];
    uint8_t  transcript_sha256[32];
    uint8_t  pre_sha256[32];
    uint8_t  post_sha256[32];
} hfs5_cpsc_session_report_t;

static inline void hfs5g_cpsc_bayes_post_q16(
    uint32_t nw,
    const uint32_t *alive,
    const uint32_t *pi_pre,
    const uint32_t *like_q16,
    uint32_t *pi_post
) {
    uint32_t raw[HFS5_CPSC_MAX_WORLDS];
    uint32_t sum = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        raw[w] = 0u;
        pi_post[w] = 0u;
        if (alive[w] != 0u) {
            raw[w] = (uint32_t)(((uint64_t)pi_pre[w] * (uint64_t)like_q16[w]) >> 16);
            sum += raw[w];
        }
    }
    if (sum > 0u) {
        for (uint32_t w = 0u; w < nw; ++w) {
            if (alive[w] != 0u) {
                pi_post[w] = hfs5g_udiv64_32(((uint64_t)raw[w]) << 16, sum);
            }
        }
    } else {
        for (uint32_t w = 0u; w < nw; ++w) pi_post[w] = alive[w] ? pi_pre[w] : 0u;
    }
}

static inline int32_t hfs5g_cpsc_kl_q16(
    uint32_t nw,
    const uint32_t *alive,
    const uint32_t *pi_post,
    const uint32_t *pi_pre
) {
    int64_t acc = 0;
    for (uint32_t w = 0u; w < nw; ++w) {
        if (alive[w] != 0u && pi_post[w] > 0u) {
            uint32_t p0 = (pi_pre[w] > 0u) ? pi_pre[w] : 1u;
            int32_t dl = hfs5g_compass_log2_q16(pi_post[w]) - hfs5g_compass_log2_q16(p0);
            acc += hfs5g_shr_floor64((int64_t)pi_post[w] * (int64_t)dl, 16u);
        }
    }
    return (acc > 0) ? (int32_t)acc : 0;
}

static inline void hfs5g_cpsc_put_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline int hfs5_guest_compass_session(
    const uint8_t *cpsc_blob,
    uint32_t blob_len,
    int ed25519_ok,
    uint8_t *dirty_tape,
    uint32_t dirty_tape_len,
    uint32_t reply_mask,
    int kill_skip_uncompute,
    hfs5_cpsc_session_report_t *out
) {
    out->rc = HFS5_GUEST_ERR_TAMPER;
    out->rounds_run = 0u;
    out->spawned_rivals_total = 0u;
    out->rejected_trap_probes = 0u;
    out->final_n_worlds = 0u;
    for (uint32_t w = 0u; w < HFS5_CPSC_MAX_WORLDS; ++w) {
        out->final_pi_q16[w] = 0u;
        out->final_alive[w] = 0u;
    }
    if (!ed25519_ok || blob_len < sizeof(hfs5_cpsc_t) || dirty_tape_len < 256u) {
        return HFS5_GUEST_ERR_TAMPER;
    }
    const hfs5_cpsc_t *cs = (const hfs5_cpsc_t *)cpsc_blob;
    if (cs->magic[0] != 'C' || cs->magic[1] != 'P' || cs->magic[2] != 'S' || cs->magic[3] != 'C') {
        return HFS5_GUEST_ERR_TAMPER;
    }
    if (cs->version != 1u || cs->n_worlds == 0u || cs->n_worlds > HFS5_CPSC_MAX_WORLDS ||
        cs->n_actions < 2u || cs->n_actions > HFS5_CPSC_MAX_ACTIONS ||
        cs->n_probes == 0u || cs->n_probes > HFS5_CPSC_MAX_PROBES ||
        cs->max_rounds == 0u || cs->max_rounds > HFS5_CPSC_MAX_ROUNDS) {
        return HFS5_GUEST_ERR_TRUNCATED;
    }

    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->pre_sha256);
    uint8_t mask = (uint8_t)(((reply_mask ^ cs->pi_q16[0] ^ cs->n_probes) & 0xFFu) | 1u);
    for (uint32_t i = 0u; i < dirty_tape_len; ++i) dirty_tape[i] ^= mask;

    uint32_t nw = cs->n_worlds;
    uint32_t na = cs->n_actions;
    uint32_t np = cs->n_probes;
    uint32_t pages_contradict = cs->pages_contradict;
    uint32_t alive[HFS5_COMPASS_MAX_WORLDS];
    uint32_t pi_q[HFS5_COMPASS_MAX_WORLDS];
    uint32_t best_act[HFS5_COMPASS_MAX_WORLDS];
    int32_t  best_l2[HFS5_COMPASS_MAX_WORLDS];
    int32_t  run_l2[HFS5_COMPASS_MAX_WORLDS];
    uint32_t adist[HFS5_COMPASS_MAX_WORLDS][HFS5_COMPASS_MAX_ACTIONS];
    uint32_t p1_q[HFS5_CPSC_MAX_PROBES][HFS5_CPSC_MAX_WORLDS];
    uint32_t used_probe[HFS5_CPSC_MAX_PROBES];

    for (uint32_t w = 0u; w < HFS5_COMPASS_MAX_WORLDS; ++w) {
        alive[w] = 0u; pi_q[w] = 0u; best_act[w] = 0u; best_l2[w] = 0; run_l2[w] = 0;
        for (uint32_t a = 0u; a < HFS5_COMPASS_MAX_ACTIONS; ++a) adist[w][a] = 0u;
    }
    for (uint32_t w = 0u; w < nw; ++w) {
        alive[w] = cs->alive[w];
        pi_q[w] = cs->pi_q16[w];
        best_act[w] = cs->best_action[w];
        best_l2[w] = cs->best_log2p_q16[w];
        run_l2[w] = cs->runnerup_log2p_q16[w];
        for (uint32_t a = 0u; a < na; ++a) adist[w][a] = cs->action_dist_q16[w][a];
    }
    for (uint32_t p = 0u; p < np; ++p) {
        used_probe[p] = 0u;
        for (uint32_t w = 0u; w < HFS5_CPSC_MAX_WORLDS; ++w) {
            p1_q[p][w] = cs->probe_p1_q16[p][w];
        }
    }

    uint8_t tx_buf[HFS5_CPSC_MAX_ROUNDS * 32u + 16u];
    uint32_t tx_len = 0u;

    for (uint32_t r = 0u; r < cs->max_rounds; ++r) {
        /* Normalize surviving posterior */
        uint32_t sum_pi = 0u;
        for (uint32_t w = 0u; w < nw; ++w) if (alive[w] != 0u) sum_pi += pi_q[w];
        if (sum_pi > 0u) {
            for (uint32_t w = 0u; w < nw; ++w) {
                pi_q[w] = alive[w] ? hfs5g_udiv64_32(((uint64_t)pi_q[w]) << 16, sum_pi) : 0u;
            }
        }

        uint32_t any_unused = 0u;
        for (uint32_t p = 0u; p < np; ++p) if (used_probe[p] == 0u) any_unused = 1u;

        hfs5_compass_eval_report_t ev;
        hfs5_guest_compass_eval_q16(
            nw, alive, best_act, best_l2, run_l2,
            cs->sigma_delta_q16, cs->w_other_q16, cs->unchecked_conv,
            pages_contradict, any_unused, &ev
        );
        if (ev.decision == HFS5_COMPASS_ACT ||
            ev.decision == HFS5_COMPASS_ABSTAIN_CONFLICT ||
            ev.m_alive == 0u || any_unused == 0u) {
            break;
        }

        /* Dynamic Anti-Mode-Collapse Rival Spawning on singleton collapse (m_alive == 1)! */
        uint32_t spawned_now = 0u;
        if (ev.m_alive == 1u && nw < HFS5_CPSC_MAX_WORLDS) {
            uint32_t w0 = 0u;
            for (uint32_t w = 0u; w < nw; ++w) if (alive[w] != 0u) { w0 = w; break; }
            uint32_t wr = nw;
            nw += 1u;
            alive[wr] = 1u;
            pi_q[w0] = 49152u;
            pi_q[wr] = 16384u;
            best_act[wr] = (best_act[w0] + 1u) % na;
            best_l2[wr] = best_l2[w0];
            run_l2[wr] = run_l2[w0];
            for (uint32_t a = 0u; a < na; ++a) {
                adist[wr][(a + 1u) % na] = adist[w0][a];
            }
            for (uint32_t p = 0u; p < np; ++p) {
                uint32_t pv = (p1_q[p][w0] <= 65536u) ? p1_q[p][w0] : 65536u;
                p1_q[p][wr] = 65536u - pv;
            }
            spawned_now = 1u;
            out->spawned_rivals_total += 1u;
            hfs5_guest_compass_eval_q16(
                nw, alive, best_act, best_l2, run_l2,
                cs->sigma_delta_q16, cs->w_other_q16, cs->unchecked_conv,
                pages_contradict, any_unused, &ev
            );
        }

        /* Score every remaining unused probe via exact Q16 Expected EG(p) + Delta_D(p) */
        int32_t d_pre = hfs5g_compass_js2_q16(nw, na, alive, pi_q, adist);
        int32_t best_score = 0;
        int32_t best_eg = 0;
        int32_t best_p = -1;
        uint32_t saw_conflict_only = 0u;
        uint32_t saw_nonconflict_unused = 0u;

        for (uint32_t p = 0u; p < np; ++p) {
            if (used_probe[p] != 0u) continue;
            if (cs->probe_conflict[p] != 0u) {
                out->rejected_trap_probes += 1u;
                saw_conflict_only = 1u;
                continue;
            }
            saw_nonconflict_unused = 1u;
            if (cs->probe_relevant[p] == 0u) {
                out->rejected_trap_probes += 1u;
                continue;
            }
            uint32_t pb1 = 0u;
            uint32_t like1[HFS5_CPSC_MAX_WORLDS];
            uint32_t like0[HFS5_CPSC_MAX_WORLDS];
            for (uint32_t w = 0u; w < nw; ++w) {
                uint32_t l1 = (p1_q[p][w] <= 65536u) ? p1_q[p][w] : 65536u;
                like1[w] = l1;
                like0[w] = 65536u - l1;
                if (alive[w] != 0u) {
                    pb1 += (uint32_t)(((uint64_t)pi_q[w] * (uint64_t)l1) >> 16);
                }
            }
            if (pb1 > 65536u) pb1 = 65536u;
            uint32_t pb0 = 65536u - pb1;

            uint32_t post1[HFS5_CPSC_MAX_WORLDS];
            uint32_t post0[HFS5_CPSC_MAX_WORLDS];
            hfs5g_cpsc_bayes_post_q16(nw, alive, pi_q, like1, post1);
            hfs5g_cpsc_bayes_post_q16(nw, alive, pi_q, like0, post0);

            int32_t eg1 = hfs5g_cpsc_kl_q16(nw, alive, post1, pi_q);
            int32_t eg0 = hfs5g_cpsc_kl_q16(nw, alive, post0, pi_q);
            int32_t eg_exp = (int32_t)hfs5g_shr_floor64(
                (int64_t)pb1 * (int64_t)eg1 + (int64_t)pb0 * (int64_t)eg0, 16u
            );

            int32_t d1 = hfs5g_compass_js2_q16(nw, na, alive, post1, adist);
            int32_t d0 = hfs5g_compass_js2_q16(nw, na, alive, post0, adist);
            int32_t dd_exp = (int32_t)hfs5g_shr_floor64(
                (int64_t)pb1 * (int64_t)(d_pre - d1) + (int64_t)pb0 * (int64_t)(d_pre - d0), 16u
            );

            if (eg_exp >= cs->eps_ev_q16 && dd_exp > 0) {
                int32_t sc = eg_exp + dd_exp;
                if (sc > best_score) {
                    best_score = sc;
                    best_eg = eg_exp;
                    best_p = (int32_t)p;
                }
            }
        }

        if (best_p < 0) {
            if (saw_conflict_only != 0u && saw_nonconflict_unused == 0u) {
                pages_contradict = 1u;
            }
            break;
        }

        /* Execute chosen probe, read live oracle reply bit, update posterior & prune */
        uint32_t cp_idx = (uint32_t)best_p;
        uint32_t bit = (reply_mask >> cp_idx) & 1u;
        used_probe[cp_idx] = 1u;
        uint32_t like_obs[HFS5_CPSC_MAX_WORLDS];
        for (uint32_t w = 0u; w < nw; ++w) {
            uint32_t l1 = (p1_q[cp_idx][w] <= 65536u) ? p1_q[cp_idx][w] : 65536u;
            like_obs[w] = (bit != 0u) ? l1 : (65536u - l1);
        }
        uint32_t post_obs[HFS5_CPSC_MAX_WORLDS];
        hfs5g_cpsc_bayes_post_q16(nw, alive, pi_q, like_obs, post_obs);

        uint32_t m_after = 0u;
        for (uint32_t w = 0u; w < nw; ++w) {
            if (alive[w] != 0u) {
                if (post_obs[w] < cs->alive_thresh_q16) {
                    alive[w] = 0u;
                    pi_q[w] = 0u;
                } else {
                    pi_q[w] = post_obs[w];
                    m_after += 1u;
                }
            }
        }
        uint32_t s_renorm = 0u;
        for (uint32_t w = 0u; w < nw; ++w) if (alive[w] != 0u) s_renorm += pi_q[w];
        if (s_renorm > 0u) {
            for (uint32_t w = 0u; w < nw; ++w) {
                pi_q[w] = alive[w] ? hfs5g_udiv64_32(((uint64_t)pi_q[w]) << 16, s_renorm) : 0u;
            }
        }

        hfs5_cpsc_round_rec_t *rr = &out->rounds[out->rounds_run];
        rr->round_idx = r;
        rr->chosen_probe = cp_idx;
        rr->reply_bit = bit;
        rr->decision_before = ev.decision;
        rr->m_alive_after = m_after;
        rr->spawned_rival = spawned_now;
        rr->score_q16 = best_score;
        rr->eg_exp_q16 = best_eg;
        out->rounds_run += 1u;

        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 0u,  r);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 4u,  cp_idx);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 8u,  bit);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 12u, ev.decision);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 16u, m_after);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 20u, spawned_now);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 24u, (uint32_t)best_score);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 28u, (uint32_t)best_eg);
        tx_len += 32u;
    }

    uint32_t rem_unused = 0u;
    for (uint32_t p = 0u; p < np; ++p) if (used_probe[p] == 0u) rem_unused = 1u;
    hfs5_guest_compass_eval_q16(
        nw, alive, best_act, best_l2, run_l2,
        cs->sigma_delta_q16, cs->w_other_q16, cs->unchecked_conv,
        pages_contradict, rem_unused, &out->final_eval
    );
    out->final_n_worlds = nw;
    for (uint32_t w = 0u; w < nw; ++w) {
        out->final_pi_q16[w] = pi_q[w];
        out->final_alive[w] = alive[w];
    }

    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 0u,  out->final_eval.decision);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 4u,  out->final_eval.reason_code);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 8u,  (uint32_t)out->final_eval.chosen_action);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 12u, out->final_eval.m_alive);
    tx_len += 16u;
    hfs5_guest_sha256(tx_buf, tx_len, out->transcript_sha256);

    uint32_t restore_len = kill_skip_uncompute ? (dirty_tape_len - 1u) : dirty_tape_len;
    for (uint32_t i = 0u; i < restore_len; ++i) dirty_tape[i] ^= mask;
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->post_sha256);

    int ok = hfs5_guest_ct_eq32(out->pre_sha256, out->post_sha256);
    out->rc = ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
    return out->rc;
}

/* =========================================================================
 * Phase 29 Step-Change #1: Unified Bare-Metal QEMU "Catalytic Dreamer"
 * (`DRMR` signed binary container packing M=2..3 real `RQ16` v2 neural
 *  worlds + `Q16` Compass Epistemic Kernel + live in-place `k`-step
 *  catalytic counterfactual rollback & replay on the 4 KB dirty tape!)
 * ========================================================================= */

#define HFS5_DRMR_MAX_WORLDS 3u
#define HFS5_DRMR_MAX_STEPS  64u

typedef struct __attribute__((packed)) {
    uint8_t  magic[4];         /* "DRMR" */
    uint32_t version;          /* 1 */
    uint32_t n_worlds;         /* 2..3 */
    uint32_t rollback_k;       /* 1..8 catalytic counterfactual dream depth */
    int32_t  sigma_delta_q16;  /* Compass bit-margin gate threshold in Q16 */
    uint32_t w_other_q16;      /* Open-set OOD mass in Q16 (0..65536) */
    uint32_t world_alive[HFS5_DRMR_MAX_WORLDS];
    uint32_t world_off[HFS5_DRMR_MAX_WORLDS];
    uint32_t world_len[HFS5_DRMR_MAX_WORLDS];
    uint8_t  archive_sha256[32];
} hfs5_drmr_hdr_t;

typedef struct {
    uint32_t V;
    uint32_t dh;
    uint32_t dtot;
    uint32_t H;
    uint32_t C;
    const int32_t *w11;
    const int32_t *e1;
    const int32_t *e1m;
    const int32_t *hb1;
    const int32_t *c1w;
    const int32_t *c1b;
    const int32_t *g1w;
    const int32_t *g1b;
    const int32_t *w21;
    const int32_t *e2;
    const int32_t *e2m;
    const int32_t *hb2;
    const int32_t *c2w;
    const int32_t *c2b;
    const int32_t *g2w;
    const int32_t *g2b;
    const int32_t *hw;
    const int32_t *hb;
} hfs5_rq16_v2_ptrs_t;

typedef struct {
    int32_t  rc;
    uint32_t n_worlds;
    uint32_t n_steps;
    uint32_t act_count;
    uint32_t probe_count;
    uint32_t rollback_events;
    uint32_t rollback_steps_total;
    uint32_t dream_resolved_count;
    uint32_t dream_state_err;
    uint32_t max_state_err;
    uint32_t total_dumped_bits;
    uint32_t final_decision;
    uint32_t final_reason_code;
    int32_t  final_chosen_action;
    uint32_t final_s_min_q16;
    int32_t  final_logits[HFS5_DRMR_MAX_WORLDS][4];
    uint8_t  transcript_sha256[32];
    uint8_t  pre_sha256[32];
    uint8_t  post_sha256[32];
} hfs5_drmr_report_t;

static inline int hfs5g_rq16_v2_parse(
    const uint8_t *blob,
    uint32_t blob_len,
    hfs5_rq16_v2_ptrs_t *wp
) {
    if (blob_len < sizeof(hfs5_rq16_hdr_t)) return HFS5_GUEST_ERR_TRUNCATED;
    const hfs5_rq16_hdr_t *hdr = (const hfs5_rq16_hdr_t *)blob;
    if (hdr->magic[0] != 'R' || hdr->magic[1] != 'Q' || hdr->magic[2] != '1' || hdr->magic[3] != '6') {
        return HFS5_GUEST_ERR_TAMPER;
    }
    if (hdr->version != 2u ||
        hdr->d_half == 0u || hdr->d_half > HFS5_RQ16_MAX_DHALF ||
        hdr->hid == 0u || hdr->hid > HFS5_RQ16_MAX_HID ||
        hdr->n_classes < 2u || hdr->n_classes > 4u ||
        hdr->n_vocab == 0u || hdr->n_vocab > 64u) {
        return HFS5_GUEST_ERR_TAMPER;
    }
    uint32_t V = hdr->n_vocab;
    uint32_t dh = hdr->d_half;
    uint32_t dtot = 2u * dh;
    uint32_t H = hdr->hid;
    uint32_t C = hdr->n_classes;
    uint32_t n_i32 = H * dh + V * H + V * H + H + dh * H + dh + dh * H + dh +
                     H * dh + V * H + V * H + H + dh * H + dh + dh * H + dh +
                     C * dtot + C;
    if (blob_len < sizeof(hfs5_rq16_hdr_t) + n_i32 * 4u) return HFS5_GUEST_ERR_TRUNCATED;

    const int32_t *q = (const int32_t *)(blob + sizeof(hfs5_rq16_hdr_t));
    wp->V = V; wp->dh = dh; wp->dtot = dtot; wp->H = H; wp->C = C;
    wp->w11 = q; q += H * dh;
    wp->e1  = q; q += V * H;
    wp->e1m = q; q += V * H;
    wp->hb1 = q; q += H;
    wp->c1w = q; q += dh * H;
    wp->c1b = q; q += dh;
    wp->g1w = q; q += dh * H;
    wp->g1b = q; q += dh;
    wp->w21 = q; q += H * dh;
    wp->e2  = q; q += V * H;
    wp->e2m = q; q += V * H;
    wp->hb2 = q; q += H;
    wp->c2w = q; q += dh * H;
    wp->c2b = q; q += dh;
    wp->g2w = q; q += dh * H;
    wp->g2b = q; q += dh;
    wp->hw  = q; q += C * dtot;
    wp->hb  = q;
    return HFS5_GUEST_OK;
}

static inline int hfs5g_rq16_v2_step_fwd(
    const hfs5_rq16_v2_ptrs_t *wp,
    uint32_t tok,
    int64_t *a,
    int64_t *b,
    uint8_t *sink,
    uint32_t *bit_pos,
    uint32_t bit_cap
) {
    uint32_t ti = (tok < wp->V) ? tok : 0u;
    uint32_t dh = wp->dh;
    uint32_t H = wp->H;
    int64_t h1[HFS5_RQ16_MAX_HID];
    int64_t h2[HFS5_RQ16_MAX_HID];
    for (uint32_t i = 0u; i < H; ++i) {
        int64_t wa = hfs5g_q16_dot(wp->w11 + i * dh, a, dh);
        int64_t em = hfs5g_q16_htanh((int64_t)wp->e1m[ti * H + i]);
        h1[i] = hfs5g_q16_htanh(wa + hfs5g_q16_mul(wa, em) + (int64_t)wp->e1[ti * H + i] + (int64_t)wp->hb1[i]);
    }
    for (uint32_t j = 0u; j < dh; ++j) {
        int64_t gl = hfs5g_q16_dot(wp->g1w + j * H, h1, H) + (int64_t)wp->g1b[j];
        if (gl > 0) {
            int64_t cand = hfs5g_q16_htanh(hfs5g_q16_dot(wp->c1w + j * H, h1, H) + (int64_t)wp->c1b[j]);
            if (*bit_pos >= bit_cap) return HFS5_GUEST_ERR_TRUNCATED;
            if (((uint64_t)b[j]) & 1ULL) {
                sink[(*bit_pos) >> 3] |= (uint8_t)(1u << ((*bit_pos) & 7u));
            } else {
                sink[(*bit_pos) >> 3] &= (uint8_t)(~(1u << ((*bit_pos) & 7u)));
            }
            *bit_pos += 1u;
            b[j] = hfs5g_shr_floor64(b[j], 1u) + hfs5g_shr_floor64(cand, 1u);
        }
    }
    for (uint32_t i = 0u; i < H; ++i) {
        int64_t wb = hfs5g_q16_dot(wp->w21 + i * dh, b, dh);
        int64_t em = hfs5g_q16_htanh((int64_t)wp->e2m[ti * H + i]);
        h2[i] = hfs5g_q16_htanh(wb + hfs5g_q16_mul(wb, em) + (int64_t)wp->e2[ti * H + i] + (int64_t)wp->hb2[i]);
    }
    for (uint32_t j = 0u; j < dh; ++j) {
        int64_t gl = hfs5g_q16_dot(wp->g2w + j * H, h2, H) + (int64_t)wp->g2b[j];
        if (gl > 0) {
            int64_t cand = hfs5g_q16_htanh(hfs5g_q16_dot(wp->c2w + j * H, h2, H) + (int64_t)wp->c2b[j]);
            if (*bit_pos >= bit_cap) return HFS5_GUEST_ERR_TRUNCATED;
            if (((uint64_t)a[j]) & 1ULL) {
                sink[(*bit_pos) >> 3] |= (uint8_t)(1u << ((*bit_pos) & 7u));
            } else {
                sink[(*bit_pos) >> 3] &= (uint8_t)(~(1u << ((*bit_pos) & 7u)));
            }
            *bit_pos += 1u;
            a[j] = hfs5g_shr_floor64(a[j], 1u) + hfs5g_shr_floor64(cand, 1u);
        }
    }
    return HFS5_GUEST_OK;
}

static inline void hfs5g_rq16_v2_step_rev(
    const hfs5_rq16_v2_ptrs_t *wp,
    uint32_t tok,
    int64_t *a,
    int64_t *b,
    uint8_t *sink,
    uint32_t *bit_pos
) {
    uint32_t ti = (tok < wp->V) ? tok : 0u;
    uint32_t dh = wp->dh;
    uint32_t H = wp->H;
    int64_t h1[HFS5_RQ16_MAX_HID];
    int64_t h2[HFS5_RQ16_MAX_HID];
    for (uint32_t i = 0u; i < H; ++i) {
        int64_t wb = hfs5g_q16_dot(wp->w21 + i * dh, b, dh);
        int64_t em = hfs5g_q16_htanh((int64_t)wp->e2m[ti * H + i]);
        h2[i] = hfs5g_q16_htanh(wb + hfs5g_q16_mul(wb, em) + (int64_t)wp->e2[ti * H + i] + (int64_t)wp->hb2[i]);
    }
    for (uint32_t j = dh; j > 0u; --j) {
        uint32_t jj = j - 1u;
        int64_t gl = hfs5g_q16_dot(wp->g2w + jj * H, h2, H) + (int64_t)wp->g2b[jj];
        if (gl > 0) {
            int64_t cand = hfs5g_q16_htanh(hfs5g_q16_dot(wp->c2w + jj * H, h2, H) + (int64_t)wp->c2b[jj]);
            *bit_pos -= 1u;
            uint32_t bi = (*bit_pos) >> 3;
            uint32_t bo = (*bit_pos) & 7u;
            uint32_t bv = (uint32_t)((sink[bi] >> bo) & 1u);
            sink[bi] &= (uint8_t)(~(1u << bo));
            a[jj] = hfs5g_shl64(a[jj] - hfs5g_shr_floor64(cand, 1u), 1u) | (int64_t)bv;
        }
    }
    for (uint32_t i = 0u; i < H; ++i) {
        int64_t wa = hfs5g_q16_dot(wp->w11 + i * dh, a, dh);
        int64_t em = hfs5g_q16_htanh((int64_t)wp->e1m[ti * H + i]);
        h1[i] = hfs5g_q16_htanh(wa + hfs5g_q16_mul(wa, em) + (int64_t)wp->e1[ti * H + i] + (int64_t)wp->hb1[i]);
    }
    for (uint32_t j = dh; j > 0u; --j) {
        uint32_t jj = j - 1u;
        int64_t gl = hfs5g_q16_dot(wp->g1w + jj * H, h1, H) + (int64_t)wp->g1b[jj];
        if (gl > 0) {
            int64_t cand = hfs5g_q16_htanh(hfs5g_q16_dot(wp->c1w + jj * H, h1, H) + (int64_t)wp->c1b[jj]);
            *bit_pos -= 1u;
            uint32_t bi = (*bit_pos) >> 3;
            uint32_t bo = (*bit_pos) & 7u;
            uint32_t bv = (uint32_t)((sink[bi] >> bo) & 1u);
            sink[bi] &= (uint8_t)(~(1u << bo));
            b[jj] = hfs5g_shl64(b[jj] - hfs5g_shr_floor64(cand, 1u), 1u) | (int64_t)bv;
        }
    }
}

static inline void hfs5g_rq16_v2_eval_logits(
    const hfs5_rq16_v2_ptrs_t *wp,
    const int64_t *a,
    const int64_t *b,
    int32_t *logits_out,
    uint32_t *best_act_out,
    int32_t *margin_bits_q16_out
) {
    int64_t w_fin[2u * HFS5_RQ16_MAX_DHALF];
    for (uint32_t j = 0u; j < wp->dh; ++j) {
        w_fin[j] = a[j];
        w_fin[wp->dh + j] = b[j];
    }
    int64_t best_v = -9223372036854775807LL;
    int64_t run_v  = -9223372036854775807LL;
    uint32_t best_c = 0u;
    for (uint32_t c = 0u; c < 4u; ++c) logits_out[c] = 0;
    for (uint32_t c = 0u; c < wp->C; ++c) {
        int64_t lg64 = hfs5g_q16_dot(wp->hw + c * wp->dtot, w_fin, wp->dtot) + (int64_t)wp->hb[c];
        int64_t sat = lg64;
        if (sat > 2147483647LL) sat = 2147483647LL;
        if (sat < -2147483647LL) sat = -2147483647LL;
        logits_out[c] = (int32_t)sat;
        if (c == 0u || lg64 > best_v) {
            if (c > 0u) run_v = best_v;
            best_v = lg64;
            best_c = c;
        } else if (lg64 > run_v) {
            run_v = lg64;
        }
    }
    int64_t gap = best_v - run_v;
    if (gap < 0) gap = 0;
    if (gap > 2147483647LL) gap = 2147483647LL;
    /* Exact softmax base-2 bit margin: log2(p1/p2) = (z1 - z2) / ln(2), round(65536/ln(2)) = 94548 */
    int64_t mb = hfs5g_shr_floor64(gap * 94548LL, 16u);
    if (mb > 2147483647LL) mb = 2147483647LL;
    *best_act_out = best_c;
    *margin_bits_q16_out = (int32_t)mb;
}

static inline int hfs5_guest_compass_dream_run(
    const uint8_t *drmr_blob,
    uint32_t blob_len,
    int ed25519_ok,
    const uint8_t *toks,
    uint32_t n_steps,
    uint8_t *dirty_tape,
    uint32_t dirty_tape_len,
    uint8_t *entropy_sink,
    uint32_t sink_cap_bytes,
    int mode,
    int kill_skip_uncompute,
    hfs5_drmr_report_t *out
) {
    out->rc = HFS5_GUEST_ERR_TAMPER;
    out->n_worlds = 0u;
    out->n_steps = n_steps;
    out->act_count = 0u;
    out->probe_count = 0u;
    out->rollback_events = 0u;
    out->rollback_steps_total = 0u;
    out->dream_resolved_count = 0u;
    out->dream_state_err = 0u;
    out->max_state_err = 0u;
    out->total_dumped_bits = 0u;
    out->final_decision = HFS5_COMPASS_ABSTAIN_UNRESOLVED;
    out->final_reason_code = 0u;
    out->final_chosen_action = -1;
    out->final_s_min_q16 = 0u;
    for (uint32_t w = 0u; w < HFS5_DRMR_MAX_WORLDS; ++w) {
        for (uint32_t c = 0u; c < 4u; ++c) out->final_logits[w][c] = 0;
    }

    if (!ed25519_ok || blob_len < sizeof(hfs5_drmr_hdr_t) ||
        dirty_tape_len < 1024u || sink_cap_bytes < 3072u ||
        n_steps == 0u || n_steps > HFS5_DRMR_MAX_STEPS) {
        return HFS5_GUEST_ERR_TAMPER;
    }

    const hfs5_drmr_hdr_t *hdr = (const hfs5_drmr_hdr_t *)drmr_blob;
    if (hdr->magic[0] != 'D' || hdr->magic[1] != 'R' || hdr->magic[2] != 'M' || hdr->magic[3] != 'R' ||
        hdr->version != 1u || hdr->n_worlds < 2u || hdr->n_worlds > HFS5_DRMR_MAX_WORLDS ||
        hdr->rollback_k == 0u || hdr->rollback_k > 8u) {
        return HFS5_GUEST_ERR_TAMPER;
    }

    uint32_t nw = hdr->n_worlds;
    out->n_worlds = nw;
    hfs5_rq16_v2_ptrs_t wps[HFS5_DRMR_MAX_WORLDS];
    for (uint32_t w = 0u; w < nw; ++w) {
        uint32_t woff = hdr->world_off[w];
        uint32_t wlen = hdr->world_len[w];
        if (woff < sizeof(hfs5_drmr_hdr_t) || woff > blob_len || wlen > blob_len - woff) {
            return HFS5_GUEST_ERR_TRUNCATED;
        }
        int prc = hfs5g_rq16_v2_parse(drmr_blob + woff, wlen, &wps[w]);
        if (prc != HFS5_GUEST_OK) return prc;
    }

    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->pre_sha256);
    for (uint32_t i = 0u; i < sink_cap_bytes; ++i) entropy_sink[i] = 0u;

    int64_t a[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
    int64_t b[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
    int32_t orig_w[HFS5_DRMR_MAX_WORLDS][2u * HFS5_RQ16_MAX_DHALF];
    uint32_t bit_pos[HFS5_DRMR_MAX_WORLDS];
    uint32_t sink_stride = sink_cap_bytes / nw;
    uint32_t bit_cap = sink_stride * 8u;

    for (uint32_t w = 0u; w < nw; ++w) {
        bit_pos[w] = 0u;
        const int32_t *tptr = (const int32_t *)(dirty_tape + w * 256u);
        uint32_t dh = wps[w].dh;
        for (uint32_t j = 0u; j < dh; ++j) {
            if (mode == 0) {
                orig_w[w][j] = 0;
                orig_w[w][dh + j] = 0;
                a[w][j] = 0;
                b[w][j] = 0;
            } else {
                orig_w[w][j] = tptr[j];
                orig_w[w][dh + j] = tptr[dh + j];
                a[w][j] = (int64_t)orig_w[w][j];
                b[w][j] = (int64_t)orig_w[w][dh + j];
            }
        }
    }

    uint32_t alive[HFS5_COMPASS_MAX_WORLDS];
    uint32_t best_act[HFS5_COMPASS_MAX_WORLDS];
    int32_t  best_l2[HFS5_COMPASS_MAX_WORLDS];
    int32_t  run_l2[HFS5_COMPASS_MAX_WORLDS];
    for (uint32_t w = 0u; w < HFS5_COMPASS_MAX_WORLDS; ++w) {
        alive[w] = 0u; best_act[w] = 0u; best_l2[w] = 0; run_l2[w] = 0;
    }
    for (uint32_t w = 0u; w < nw; ++w) alive[w] = hdr->world_alive[w] ? 1u : 0u;

    uint8_t tx_buf[HFS5_DRMR_MAX_STEPS * 24u + 16u];
    uint32_t tx_len = 0u;
    hfs5_compass_eval_report_t last_ev;
    last_ev.decision = HFS5_COMPASS_ABSTAIN_UNRESOLVED;
    last_ev.reason_code = 0u;
    last_ev.chosen_action = -1;
    last_ev.s_min_q16 = 0u;

    for (uint32_t t = 0u; t < n_steps; ++t) {
        uint32_t ti = (uint32_t)toks[t];
        for (uint32_t w = 0u; w < nw; ++w) {
            int frc = hfs5g_rq16_v2_step_fwd(
                &wps[w], ti, a[w], b[w],
                entropy_sink + w * sink_stride, &bit_pos[w], bit_cap
            );
            if (frc != HFS5_GUEST_OK) return frc;
            if (mode == 1) {
                int32_t *tptr = (int32_t *)(dirty_tape + w * 256u);
                uint32_t dh = wps[w].dh;
                for (uint32_t j = 0u; j < dh; ++j) {
                    tptr[j] = (int32_t)a[w][j];
                    tptr[dh + j] = (int32_t)b[w][j];
                }
            }
            int32_t mb = 0;
            hfs5g_rq16_v2_eval_logits(&wps[w], a[w], b[w], out->final_logits[w], &best_act[w], &mb);
            best_l2[w] = 0;
            run_l2[w] = -mb;
        }

        hfs5_compass_eval_report_t ev;
        hfs5_guest_compass_eval_q16(
            nw, alive, best_act, best_l2, run_l2,
            hdr->sigma_delta_q16, hdr->w_other_q16, 0u, 0u, 1u, &ev
        );
        last_ev = ev;

        uint32_t dreamed_act = 0u;
        if (ev.decision == HFS5_COMPASS_ACT) {
            out->act_count += 1u;
        } else {
            out->probe_count += 1u;
            uint32_t k = hdr->rollback_k;
            if (k > t + 1u) k = t + 1u;
            out->rollback_events += 1u;
            out->rollback_steps_total += k;

            /* Checksum pre-dream state (verification ONLY; never used to restore!) */
            int64_t chk_a[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
            int64_t chk_b[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
            uint32_t chk_bp[HFS5_DRMR_MAX_WORLDS];
            for (uint32_t w = 0u; w < nw; ++w) {
                chk_bp[w] = bit_pos[w];
                for (uint32_t j = 0u; j < wps[w].dh; ++j) {
                    chk_a[w][j] = a[w][j];
                    chk_b[w][j] = b[w][j];
                }
            }

            /* Phase 1: In-place catalytic reverse rollback k steps (t -> t - k) */
            for (uint32_t s = 0u; s < k; ++s) {
                uint32_t utok = (uint32_t)toks[t - s];
                for (uint32_t w = 0u; w < nw; ++w) {
                    hfs5g_rq16_v2_step_rev(
                        &wps[w], utok, a[w], b[w],
                        entropy_sink + w * sink_stride, &bit_pos[w]
                    );
                }
            }

            /* Phase 2: In-place counterfactual dream k steps on perturbed tokens */
            for (uint32_t s = k; s > 0u; --s) {
                uint32_t idx = t + 1u - s;
                uint32_t utok = (uint32_t)toks[idx];
                for (uint32_t w = 0u; w < nw; ++w) {
                    uint32_t alt_tok = (utok + 1u) % wps[w].V;
                    int frc = hfs5g_rq16_v2_step_fwd(
                        &wps[w], alt_tok, a[w], b[w],
                        entropy_sink + w * sink_stride, &bit_pos[w], bit_cap
                    );
                    if (frc != HFS5_GUEST_OK) return frc;
                }
            }
            /* Evaluate Compass on the dreamed counterfactual endpoint */
            uint32_t d_ba[HFS5_COMPASS_MAX_WORLDS];
            int32_t  d_bl2[HFS5_COMPASS_MAX_WORLDS];
            int32_t  d_rl2[HFS5_COMPASS_MAX_WORLDS];
            int32_t  tmp_lg[4];
            for (uint32_t w = 0u; w < nw; ++w) {
                int32_t dmb = 0;
                hfs5g_rq16_v2_eval_logits(&wps[w], a[w], b[w], tmp_lg, &d_ba[w], &dmb);
                d_bl2[w] = 0;
                d_rl2[w] = -dmb;
            }
            hfs5_compass_eval_report_t ev_dream;
            hfs5_guest_compass_eval_q16(
                nw, alive, d_ba, d_bl2, d_rl2,
                hdr->sigma_delta_q16, hdr->w_other_q16, 0u, 0u, 1u, &ev_dream
            );
            if (ev_dream.decision == HFS5_COMPASS_ACT) {
                out->dream_resolved_count += 1u;
                dreamed_act = 1u;
            }

            /* Phase 3: Exact catalytic uncompute of dream + exact replay of original k steps */
            for (uint32_t s = 0u; s < k; ++s) {
                uint32_t utok = (uint32_t)toks[t - s];
                for (uint32_t w = 0u; w < nw; ++w) {
                    uint32_t alt_tok = (utok + 1u) % wps[w].V;
                    hfs5g_rq16_v2_step_rev(
                        &wps[w], alt_tok, a[w], b[w],
                        entropy_sink + w * sink_stride, &bit_pos[w]
                    );
                }
            }
            for (uint32_t s = k; s > 0u; --s) {
                uint32_t idx = t + 1u - s;
                uint32_t utok = (uint32_t)toks[idx];
                for (uint32_t w = 0u; w < nw; ++w) {
                    int frc = hfs5g_rq16_v2_step_fwd(
                        &wps[w], utok, a[w], b[w],
                        entropy_sink + w * sink_stride, &bit_pos[w], bit_cap
                    );
                    if (frc != HFS5_GUEST_OK) return frc;
                }
            }

            /* Verify 0-bit state conservation across dream rollback + replay! */
            for (uint32_t w = 0u; w < nw; ++w) {
                if (bit_pos[w] != chk_bp[w]) out->dream_state_err += 1u;
                for (uint32_t j = 0u; j < wps[w].dh; ++j) {
                    if (a[w][j] != chk_a[w][j] || b[w][j] != chk_b[w][j]) {
                        out->dream_state_err += 1u;
                    }
                }
            }
        }

        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 0u,  t);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 4u,  ti);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 8u,  ev.decision);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 12u, (uint32_t)ev.chosen_action);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 16u, ev.s_min_q16);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 20u, dreamed_act | ((best_act[0] & 7u) << 4) | ((best_act[1] & 7u) << 8));
        tx_len += 24u;
    }

    out->final_decision = last_ev.decision;
    out->final_reason_code = last_ev.reason_code;
    out->final_chosen_action = last_ev.chosen_action;
    out->final_s_min_q16 = last_ev.s_min_q16;

    uint32_t tot_bits = 0u;
    for (uint32_t w = 0u; w < nw; ++w) tot_bits += bit_pos[w];
    out->total_dumped_bits = tot_bits;

    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 0u,  out->act_count);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 4u,  out->probe_count);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 8u,  out->rollback_events);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 12u, out->dream_resolved_count);
    tx_len += 16u;
    hfs5_guest_sha256(tx_buf, tx_len, out->transcript_sha256);

    /* Final full catalytic reverse uncomputation of ALL M worlds back to t = 0! */
    uint32_t rev_stop = (kill_skip_uncompute && n_steps > 0u) ? 1u : 0u;
    for (uint32_t t = n_steps; t > rev_stop; --t) {
        uint32_t ti = (uint32_t)toks[t - 1u];
        for (uint32_t w = 0u; w < nw; ++w) {
            hfs5g_rq16_v2_step_rev(
                &wps[w], ti, a[w], b[w],
                entropy_sink + w * sink_stride, &bit_pos[w]
            );
        }
    }

    uint32_t max_err = 0u;
    uint32_t rem_bits = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        rem_bits += bit_pos[w];
        uint32_t dh = wps[w].dh;
        if (mode == 1) {
            int32_t *tptr = (int32_t *)(dirty_tape + w * 256u);
            for (uint32_t j = 0u; j < dh; ++j) {
                tptr[j] = (int32_t)a[w][j];
                tptr[dh + j] = (int32_t)b[w][j];
            }
        }
        for (uint32_t j = 0u; j < dh; ++j) {
            int64_t da = a[w][j] - (int64_t)orig_w[w][j];
            int64_t db = b[w][j] - (int64_t)orig_w[w][dh + j];
            uint32_t ea = (uint32_t)(da < 0 ? -da : da);
            uint32_t eb = (uint32_t)(db < 0 ? -db : db);
            if (ea > max_err) max_err = ea;
            if (eb > max_err) max_err = eb;
        }
    }
    out->max_state_err = max_err;
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->post_sha256);

    int ok = (max_err == 0u && rem_bits == 0u && out->dream_state_err == 0u &&
              hfs5_guest_ct_eq32(out->pre_sha256, out->post_sha256));
    out->rc = ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
    return out->rc;
}

/* =========================================================================
 * Phase 30 Pillar 4: CatOS Wave 3 Classical O(2d) Real-Orthogonal Catalytic
 * Commutator `(J^y) (R^T)^x (J^y) (R^x) v = (-1)^(x&y) v` in Exact Integer
 * Arithmetic Directly on Occupied 4 KB Dirty RAM (0 Floats, 0 Backup Bytes!)
 * ========================================================================= */

typedef struct {
    int32_t  rc;
    uint32_t pairs_processed;
    uint32_t norm_drift_pairs;
    uint32_t sign_match_errs;
    uint32_t catalytic_dot_xy;
    uint32_t expected_dot_xy;
    uint8_t  pre_sha256[32];
    uint8_t  post_sha256[32];
} hfs5_catos_o2d_report_t;

static inline void hfs5g_o2d_apply_comm_u32_pair(
    uint32_t *p0,
    uint32_t *p1,
    uint32_t xbit,
    uint32_t ybit,
    uint32_t *norm_drift_out
) {
    uint32_t u0 = *p0;
    uint32_t u1 = *p1;
    int32_t s0_orig = (int32_t)u0;
    int32_t s1_orig = (int32_t)u1;
    int normal_range = (u0 != 0x80000000u && u1 != 0x80000000u);
    uint64_t n0 = (uint64_t)((int64_t)s0_orig * (int64_t)s0_orig + (int64_t)s1_orig * (int64_t)s1_orig);

    /* Step 1: R^x : (u0, u1) -> (-u1, u0) mod 2^32 */
    if (xbit) {
        uint32_t t0 = 0u - u1;
        uint32_t t1 = u0;
        u0 = t0;
        u1 = t1;
    }
    /* Step 2: J^y : (u0, u1) -> (u0, -u1) mod 2^32 */
    if (ybit) {
        u1 = 0u - u1;
    }
    /* Step 3: (R^T)^x : (u0, u1) -> (u1, -u0) mod 2^32 */
    if (xbit) {
        uint32_t t0 = u1;
        uint32_t t1 = 0u - u0;
        u0 = t0;
        u1 = t1;
    }
    /* Step 4: (J^y)^T = J^y : (u0, u1) -> (u0, -u1) mod 2^32 */
    if (ybit) {
        u1 = 0u - u1;
    }

    if (normal_range) {
        int32_t s0_new = (int32_t)u0;
        int32_t s1_new = (int32_t)u1;
        uint64_t n1 = (uint64_t)((int64_t)s0_new * (int64_t)s0_new + (int64_t)s1_new * (int64_t)s1_new);
        if (n1 != n0) *norm_drift_out += 1u;
    }
    *p0 = u0;
    *p1 = u1;
}

static inline int hfs5_guest_catos_o2d_commutator(
    uint8_t *dirty_tape,
    uint32_t dirty_tape_len,
    uint32_t seed_x,
    uint32_t seed_y,
    int kill_skip_uncompute,
    hfs5_catos_o2d_report_t *out
) {
    out->rc = HFS5_GUEST_ERR_TAMPER;
    out->pairs_processed = 0u;
    out->norm_drift_pairs = 0u;
    out->sign_match_errs = 0u;
    out->catalytic_dot_xy = 0u;
    out->expected_dot_xy = 0u;

    if (dirty_tape_len < 64u) return HFS5_GUEST_ERR_TRUNCATED;
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->pre_sha256);

    uint32_t *w32 = (uint32_t *)dirty_tape;
    uint32_t n_pairs = dirty_tape_len >> 3; /* 512 pairs across 4096 bytes! */
    out->pairs_processed = n_pairs;

    /* Pass 1: In-place O(2d) commutator across all occupied 2D pairs */
    for (uint32_t j = 0u; j < n_pairs; ++j) {
        uint32_t xb = (uint32_t)(hfs5g_splitmix64((uint64_t)seed_x + (uint64_t)j * 3u) & 1ULL);
        uint32_t yb = (uint32_t)(hfs5g_splitmix64((uint64_t)seed_y + (uint64_t)j * 5u) & 1ULL);
        uint32_t pre0 = w32[2u * j];
        uint32_t pre1 = w32[2u * j + 1u];

        hfs5g_o2d_apply_comm_u32_pair(&w32[2u * j], &w32[2u * j + 1u], xb, yb, &out->norm_drift_pairs);

        uint32_t post0 = w32[2u * j];
        uint32_t post1 = w32[2u * j + 1u];
        uint32_t exp_flip = xb & yb;
        out->expected_dot_xy += exp_flip;

        /* Verify exact (-1)^(x&y) algebraic sign flip directly on the disturbed tape */
        if (exp_flip) {
            if (post0 != (0u - pre0) || post1 != (0u - pre1)) out->sign_match_errs += 1u;
            if ((pre0 != 0u && pre0 != 0x80000000u && post0 == (0u - pre0)) ||
                (pre1 != 0u && pre1 != 0x80000000u && post1 == (0u - pre1)) ||
                ((pre0 == 0u || pre0 == 0x80000000u) && (pre1 == 0u || pre1 == 0x80000000u))) {
                out->catalytic_dot_xy += 1u;
            }
        } else {
            if (post0 != pre0 || post1 != pre1) out->sign_match_errs += 1u;
        }
    }

    /* Pass 2: Involutive uncomputation (apply exact same O(2d) commutator a second time!) */
    int skipped_one = 0;
    for (uint32_t j = 0u; j < n_pairs; ++j) {
        uint32_t xb = (uint32_t)(hfs5g_splitmix64((uint64_t)seed_x + (uint64_t)j * 3u) & 1ULL);
        uint32_t yb = (uint32_t)(hfs5g_splitmix64((uint64_t)seed_y + (uint64_t)j * 5u) & 1ULL);
        if (kill_skip_uncompute && !skipped_one && (xb & yb) != 0u &&
            (w32[2u * j] != 0u || w32[2u * j + 1u] != 0u)) {
            skipped_one = 1;
            continue;
        }
        hfs5g_o2d_apply_comm_u32_pair(&w32[2u * j], &w32[2u * j + 1u], xb, yb, &out->norm_drift_pairs);
    }

    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->post_sha256);
    int ok = (out->norm_drift_pairs == 0u &&
              out->sign_match_errs == 0u &&
              out->catalytic_dot_xy == out->expected_dot_xy &&
              hfs5_guest_ct_eq32(out->pre_sha256, out->post_sha256));
    out->rc = ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
    return out->rc;
}

/* =========================================================================
 * Phase 30 Pillar 1: Closed-Loop Dream-Steering Bare-Metal QEMU DRMR v2
 * (`COMPASS_DREAM_STEER`: fuses real M=2..3 RQ16 v2 neural worlds + in-place
 *  k-step catalytic rollback/dream + live per-world Bayesian posterior
 *  updating, autonomous drifting-world pruning, Anti-Mode-Collapse singleton
 *  guard, and steered action commits!)
 * ========================================================================= */

typedef struct {
    int32_t  rc;
    uint32_t n_worlds;
    uint32_t n_steps;
    uint32_t raw_act_count;
    uint32_t steered_act_count;
    uint32_t probes_queried;
    uint32_t rollback_events;
    uint32_t rollback_steps_total;
    uint32_t pruned_worlds_count;
    uint32_t dream_steered_commits;
    uint32_t singleton_guard_triggers;
    uint32_t dream_state_err;
    uint32_t max_state_err;
    uint32_t final_alive_mask;
    uint32_t final_pi_q16[HFS5_DRMR_MAX_WORLDS];
    uint8_t  transcript_sha256[32];
    uint8_t  pre_sha256[32];
    uint8_t  post_sha256[32];
} hfs5_drmr_steer_report_t;

static inline int hfs5_guest_compass_dream_steer(
    const uint8_t *drmr_blob,
    uint32_t blob_len,
    int ed25519_ok,
    const uint8_t *toks,
    const uint8_t *obs_classes,
    uint32_t n_steps,
    uint8_t *dirty_tape,
    uint32_t dirty_tape_len,
    uint8_t *entropy_sink,
    uint32_t sink_cap_bytes,
    uint32_t alive_thresh_q16,
    int mode,
    int kill_skip_uncompute,
    hfs5_drmr_steer_report_t *out
) {
    out->rc = HFS5_GUEST_ERR_TAMPER;
    out->n_worlds = 0u;
    out->n_steps = n_steps;
    out->raw_act_count = 0u;
    out->steered_act_count = 0u;
    out->probes_queried = 0u;
    out->rollback_events = 0u;
    out->rollback_steps_total = 0u;
    out->pruned_worlds_count = 0u;
    out->dream_steered_commits = 0u;
    out->singleton_guard_triggers = 0u;
    out->dream_state_err = 0u;
    out->max_state_err = 0u;
    out->final_alive_mask = 0u;
    for (uint32_t w = 0u; w < HFS5_DRMR_MAX_WORLDS; ++w) out->final_pi_q16[w] = 0u;

    if (!ed25519_ok || blob_len < sizeof(hfs5_drmr_hdr_t) ||
        dirty_tape_len < 1024u || sink_cap_bytes < 3072u ||
        n_steps == 0u || n_steps > HFS5_DRMR_MAX_STEPS) {
        return HFS5_GUEST_ERR_TAMPER;
    }
    const hfs5_drmr_hdr_t *hdr = (const hfs5_drmr_hdr_t *)drmr_blob;
    if (hdr->magic[0] != 'D' || hdr->magic[1] != 'R' || hdr->magic[2] != 'M' || hdr->magic[3] != 'R' ||
        hdr->version != 1u || hdr->n_worlds < 2u || hdr->n_worlds > HFS5_DRMR_MAX_WORLDS ||
        hdr->rollback_k == 0u || hdr->rollback_k > 8u) {
        return HFS5_GUEST_ERR_TAMPER;
    }

    uint32_t nw = hdr->n_worlds;
    out->n_worlds = nw;
    hfs5_rq16_v2_ptrs_t wps[HFS5_DRMR_MAX_WORLDS];
    for (uint32_t w = 0u; w < nw; ++w) {
        uint32_t woff = hdr->world_off[w];
        uint32_t wlen = hdr->world_len[w];
        if (woff < sizeof(hfs5_drmr_hdr_t) || woff > blob_len || wlen > blob_len - woff) {
            return HFS5_GUEST_ERR_TRUNCATED;
        }
        int prc = hfs5g_rq16_v2_parse(drmr_blob + woff, wlen, &wps[w]);
        if (prc != HFS5_GUEST_OK) return prc;
    }

    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->pre_sha256);
    for (uint32_t i = 0u; i < sink_cap_bytes; ++i) entropy_sink[i] = 0u;

    int64_t a[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
    int64_t b[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
    int32_t orig_w[HFS5_DRMR_MAX_WORLDS][2u * HFS5_RQ16_MAX_DHALF];
    uint32_t bit_pos[HFS5_DRMR_MAX_WORLDS];
    uint32_t sink_stride = sink_cap_bytes / nw;
    uint32_t bit_cap = sink_stride * 8u;

    for (uint32_t w = 0u; w < nw; ++w) {
        bit_pos[w] = 0u;
        const int32_t *tptr = (const int32_t *)(dirty_tape + w * 256u);
        uint32_t dh = wps[w].dh;
        for (uint32_t j = 0u; j < dh; ++j) {
            if (mode == 0) {
                orig_w[w][j] = 0; orig_w[w][dh + j] = 0;
                a[w][j] = 0; b[w][j] = 0;
            } else {
                orig_w[w][j] = tptr[j]; orig_w[w][dh + j] = tptr[dh + j];
                a[w][j] = (int64_t)orig_w[w][j]; b[w][j] = (int64_t)orig_w[w][dh + j];
            }
        }
    }

    uint32_t raw_alive[HFS5_COMPASS_MAX_WORLDS];
    uint32_t alive[HFS5_COMPASS_MAX_WORLDS];
    uint32_t pi_q[HFS5_COMPASS_MAX_WORLDS];
    uint32_t best_act[HFS5_COMPASS_MAX_WORLDS];
    int32_t  best_l2[HFS5_COMPASS_MAX_WORLDS];
    int32_t  run_l2[HFS5_COMPASS_MAX_WORLDS];
    for (uint32_t w = 0u; w < HFS5_COMPASS_MAX_WORLDS; ++w) {
        raw_alive[w] = 0u; alive[w] = 0u; pi_q[w] = 0u;
        best_act[w] = 0u; best_l2[w] = 0; run_l2[w] = 0;
    }
    uint32_t init_cnt = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        raw_alive[w] = hdr->world_alive[w] ? 1u : 0u;
        alive[w] = raw_alive[w];
        init_cnt += alive[w];
    }
    uint32_t init_p = (init_cnt > 0u) ? (65536u / init_cnt) : 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        pi_q[w] = alive[w] ? init_p : 0u;
    }

    uint8_t tx_buf[HFS5_DRMR_MAX_STEPS * 24u + 16u];
    uint32_t tx_len = 0u;

    for (uint32_t t = 0u; t < n_steps; ++t) {
        uint32_t ti = (uint32_t)toks[t];
        int32_t tmp_lg[4];
        for (uint32_t w = 0u; w < nw; ++w) {
            int frc = hfs5g_rq16_v2_step_fwd(
                &wps[w], ti, a[w], b[w],
                entropy_sink + w * sink_stride, &bit_pos[w], bit_cap
            );
            if (frc != HFS5_GUEST_OK) return frc;
            if (mode == 1) {
                int32_t *tptr = (int32_t *)(dirty_tape + w * 256u);
                uint32_t dh = wps[w].dh;
                for (uint32_t j = 0u; j < dh; ++j) {
                    tptr[j] = (int32_t)a[w][j];
                    tptr[dh + j] = (int32_t)b[w][j];
                }
            }
            int32_t mb = 0;
            hfs5g_rq16_v2_eval_logits(&wps[w], a[w], b[w], tmp_lg, &best_act[w], &mb);
            best_l2[w] = 0;
            run_l2[w] = -mb;
        }

        /* Unsteered baseline count across initial world set (for direct causal lift comparison!) */
        hfs5_compass_eval_report_t ev_raw;
        hfs5_guest_compass_eval_q16(
            nw, raw_alive, best_act, best_l2, run_l2,
            hdr->sigma_delta_q16, hdr->w_other_q16, 0u, 0u, 1u, &ev_raw
        );
        if (ev_raw.decision == HFS5_COMPASS_ACT) out->raw_act_count += 1u;

        /* Live Compass gate over currently surviving (post-pruning) worlds! */
        hfs5_compass_eval_report_t ev_cur;
        hfs5_guest_compass_eval_q16(
            nw, alive, best_act, best_l2, run_l2,
            hdr->sigma_delta_q16, hdr->w_other_q16, 0u, 0u, 1u, &ev_cur
        );

        uint32_t committed_act = 0u;
        int32_t final_act_id = ev_cur.chosen_action;
        uint32_t pruned_now = 0u;

        if (ev_cur.decision == HFS5_COMPASS_ACT) {
            out->steered_act_count += 1u;
            committed_act = 1u;
        } else {
            /* Disagreement detected -> catalytic k-step rollback/dream + unscripted probe & Bayesian pruning! */
            out->probes_queried += 1u;
            uint32_t k = hdr->rollback_k;
            if (k > t + 1u) k = t + 1u;
            out->rollback_events += 1u;
            out->rollback_steps_total += k;

            int64_t chk_a[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
            int64_t chk_b[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
            uint32_t chk_bp[HFS5_DRMR_MAX_WORLDS];
            for (uint32_t w = 0u; w < nw; ++w) {
                chk_bp[w] = bit_pos[w];
                for (uint32_t j = 0u; j < wps[w].dh; ++j) {
                    chk_a[w][j] = a[w][j];
                    chk_b[w][j] = b[w][j];
                }
            }

            /* Reverse k steps in-place on occupied 4K dirty tape */
            for (uint32_t s = 0u; s < k; ++s) {
                uint32_t utok = (uint32_t)toks[t - s];
                for (uint32_t w = 0u; w < nw; ++w) {
                    hfs5g_rq16_v2_step_rev(
                        &wps[w], utok, a[w], b[w],
                        entropy_sink + w * sink_stride, &bit_pos[w]
                    );
                }
            }
            /* Replay k steps forward and accumulate per-world agreement across the causal [t-k+1 .. t] window! */
            uint32_t win_hits[HFS5_DRMR_MAX_WORLDS];
            for (uint32_t w = 0u; w < nw; ++w) win_hits[w] = 0u;
            for (uint32_t s = k; s > 0u; --s) {
                uint32_t idx = t + 1u - s;
                uint32_t utok = (uint32_t)toks[idx];
                uint32_t uobs = (uint32_t)obs_classes[idx];
                for (uint32_t w = 0u; w < nw; ++w) {
                    int frc = hfs5g_rq16_v2_step_fwd(
                        &wps[w], utok, a[w], b[w],
                        entropy_sink + w * sink_stride, &bit_pos[w], bit_cap
                    );
                    if (frc != HFS5_GUEST_OK) return frc;
                    uint32_t w_ba = 0u;
                    int32_t w_mb = 0;
                    hfs5g_rq16_v2_eval_logits(&wps[w], a[w], b[w], tmp_lg, &w_ba, &w_mb);
                    if (w_ba == uobs) win_hits[w] += 1u;
                }
            }
            /* Verify 0-bit exact conservation across rollback + dream replay! */
            for (uint32_t w = 0u; w < nw; ++w) {
                if (bit_pos[w] != chk_bp[w]) out->dream_state_err += 1u;
                for (uint32_t j = 0u; j < wps[w].dh; ++j) {
                    if (a[w][j] != chk_a[w][j] || b[w][j] != chk_b[w][j]) out->dream_state_err += 1u;
                }
            }

            /* Live Bayesian posterior update over surviving worlds using the replayed causal dream evidence! */
            uint32_t like_q[HFS5_COMPASS_MAX_WORLDS];
            for (uint32_t w = 0u; w < HFS5_COMPASS_MAX_WORLDS; ++w) like_q[w] = 0u;
            uint32_t obs_now = (uint32_t)obs_classes[t];
            for (uint32_t w = 0u; w < nw; ++w) {
                if (!alive[w]) continue;
                /* Combine current-step observation + causal window hits */
                uint32_t hit_now = (best_act[w] == obs_now) ? 1u : 0u;
                if (hit_now && win_hits[w] * 2u >= k) {
                    like_q[w] = 58982u; /* 0.90 */
                } else if (hit_now) {
                    like_q[w] = 45875u; /* 0.70 */
                } else {
                    like_q[w] = 6554u;  /* 0.10: contradicted by probe! */
                }
            }
            uint32_t pi_post[HFS5_COMPASS_MAX_WORLDS];
            hfs5g_cpsc_bayes_post_q16(nw, alive, pi_q, like_q, pi_post);

            for (uint32_t w = 0u; w < nw; ++w) {
                if (alive[w]) {
                    if (pi_post[w] < alive_thresh_q16) {
                        alive[w] = 0u;
                        pi_q[w] = 0u;
                        out->pruned_worlds_count += 1u;
                        pruned_now += 1u;
                    } else {
                        pi_q[w] = pi_post[w];
                    }
                }
            }
            /* Renormalize surviving posterior */
            uint32_t s_pi = 0u;
            for (uint32_t w = 0u; w < nw; ++w) if (alive[w]) s_pi += pi_q[w];
            if (s_pi > 0u) {
                for (uint32_t w = 0u; w < nw; ++w) {
                    pi_q[w] = alive[w] ? hfs5g_udiv64_32(((uint64_t)pi_q[w]) << 16, s_pi) : 0u;
                }
            }

            /* Re-evaluate Compass over post-pruning surviving worlds! */
            hfs5_compass_eval_report_t ev_post;
            hfs5_guest_compass_eval_q16(
                nw, alive, best_act, best_l2, run_l2,
                hdr->sigma_delta_q16, hdr->w_other_q16, 0u, 0u, 1u, &ev_post
            );
            if (ev_post.injected_rival != 0u) {
                out->singleton_guard_triggers += 1u;
            }
            if (ev_post.decision == HFS5_COMPASS_ACT) {
                out->steered_act_count += 1u;
                out->dream_steered_commits += 1u;
                committed_act = 1u;
                final_act_id = ev_post.chosen_action;
            }
        }

        uint32_t amask = 0u;
        for (uint32_t w = 0u; w < nw; ++w) if (alive[w]) amask |= (1u << w);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 0u,  t);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 4u,  ti);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 8u,  committed_act);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 12u, (uint32_t)final_act_id);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 16u, amask | (pruned_now << 8));
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 20u, pi_q[0]);
        tx_len += 24u;
    }

    uint32_t fmask = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        if (alive[w]) fmask |= (1u << w);
        out->final_pi_q16[w] = pi_q[w];
    }
    out->final_alive_mask = fmask;

    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 0u,  out->raw_act_count);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 4u,  out->steered_act_count);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 8u,  out->pruned_worlds_count);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 12u, fmask);
    tx_len += 16u;
    hfs5_guest_sha256(tx_buf, tx_len, out->transcript_sha256);

    /* Final full catalytic reverse uncomputation of ALL M worlds back to t = 0! */
    uint32_t rev_stop = (kill_skip_uncompute && n_steps > 0u) ? 1u : 0u;
    for (uint32_t t = n_steps; t > rev_stop; --t) {
        uint32_t ti = (uint32_t)toks[t - 1u];
        for (uint32_t w = 0u; w < nw; ++w) {
            hfs5g_rq16_v2_step_rev(
                &wps[w], ti, a[w], b[w],
                entropy_sink + w * sink_stride, &bit_pos[w]
            );
        }
    }

    uint32_t max_err = 0u;
    uint32_t rem_bits = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        rem_bits += bit_pos[w];
        uint32_t dh = wps[w].dh;
        if (mode == 1) {
            int32_t *tptr = (int32_t *)(dirty_tape + w * 256u);
            for (uint32_t j = 0u; j < dh; ++j) {
                tptr[j] = (int32_t)a[w][j];
                tptr[dh + j] = (int32_t)b[w][j];
            }
        }
        for (uint32_t j = 0u; j < dh; ++j) {
            int64_t da = a[w][j] - (int64_t)orig_w[w][j];
            int64_t db = b[w][j] - (int64_t)orig_w[w][dh + j];
            uint32_t ea = (uint32_t)(da < 0 ? -da : da);
            uint32_t eb = (uint32_t)(db < 0 ? -db : db);
            if (ea > max_err) max_err = ea;
            if (eb > max_err) max_err = eb;
        }
    }
    out->max_state_err = max_err;
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->post_sha256);

    int ok = (max_err == 0u && rem_bits == 0u && out->dream_state_err == 0u &&
              hfs5_guest_ct_eq32(out->pre_sha256, out->post_sha256));
    out->rc = ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
    return out->rc;
}

/* =========================================================================
 * Phase 31 Gap 1: TRUE ZERO-LABEL Intrinsic Self-Healing on Bare-Metal QEMU
 * (`COMPASS_DREAM_SELF_HEAL`: ZERO `LOAD_OBS` external label oracle!
 *  Uses intrinsic structural transition conservation laws checked inside the
 *  in-place k-step catalytic rollback window to autonomously prune poisoned
 *  or drifted neural worlds, with safe abstention if ALL worlds violate!)
 * ========================================================================= */

typedef struct {
    int32_t  rc;
    uint32_t n_worlds;
    uint32_t n_steps;
    uint32_t rule_id;
    uint32_t raw_act_count;
    uint32_t self_healed_act_count;
    uint32_t rollback_events;
    uint32_t rollback_steps_total;
    uint32_t pruned_worlds_count;
    uint32_t self_healed_commits;
    uint32_t singleton_guard_triggers;
    uint32_t all_violated_conflict_events;
    uint32_t total_law_violations[HFS5_DRMR_MAX_WORLDS];
    uint32_t dream_state_err;
    uint32_t max_state_err;
    uint32_t final_alive_mask;
    uint32_t final_pi_q16[HFS5_DRMR_MAX_WORLDS];
    uint8_t  transcript_sha256[32];
    uint8_t  pre_sha256[32];
    uint8_t  post_sha256[32];
} hfs5_drmr_self_heal_report_t;

static inline uint32_t hfs5g_intrinsic_law_legal(
    uint32_t rule_id,
    uint32_t tok,
    uint32_t prev_cls,
    uint32_t cur_cls
) {
    if (rule_id == 1u) {
        /* Exact C/Python structural lexer transition conservation law (ZERO labels!):
         * 0=CODE_TOP, 1=CODE_DEPTH_1, 2=CODE_DEEP, 3=IN_STRING */
        if (tok == 0u || tok == 8u) {
            return (cur_cls == prev_cls) ? 1u : 0u;
        }
        if (tok == 9u) {
            if (cur_cls == 3u) return 0u;
            return (prev_cls == 3u || cur_cls == prev_cls) ? 1u : 0u;
        }
        if (tok == 1u || tok == 3u || tok == 5u) {
            if (prev_cls == 0u) return (cur_cls == 1u) ? 1u : 0u;
            if (prev_cls == 1u || prev_cls == 2u) return (cur_cls == 2u) ? 1u : 0u;
            return (cur_cls == 3u) ? 1u : 0u;
        }
        if (tok == 2u || tok == 4u || tok == 6u) {
            if (prev_cls == 0u || prev_cls == 1u) return (cur_cls == 0u) ? 1u : 0u;
            if (prev_cls == 2u) return (cur_cls == 1u || cur_cls == 2u) ? 1u : 0u;
            return (cur_cls == 3u) ? 1u : 0u;
        }
        if (tok == 7u) {
            if (prev_cls != 3u) return (cur_cls == 3u) ? 1u : 0u;
            return 1u;
        }
        return 1u;
    }
    if (rule_id == 2u) {
        /* Modular token-class conservation law for pure-NumPy quantized DRMR worlds (ZERO labels!) */
        return (cur_cls == (tok & 3u)) ? 1u : 0u;
    }
    /* rule_id == 3u (or unknown): impossible conservation law negative control (forces safe abstain!) */
    return 0u;
}

static inline int hfs5_guest_compass_dream_self_heal(
    const uint8_t *drmr_blob,
    uint32_t blob_len,
    int ed25519_ok,
    const uint8_t *toks,
    uint32_t n_steps,
    uint8_t *dirty_tape,
    uint32_t dirty_tape_len,
    uint8_t *entropy_sink,
    uint32_t sink_cap_bytes,
    uint32_t rule_id,
    uint32_t alive_thresh_q16,
    int mode,
    int kill_skip_uncompute,
    hfs5_drmr_self_heal_report_t *out
) {
    out->rc = HFS5_GUEST_ERR_TAMPER;
    out->n_worlds = 0u;
    out->n_steps = n_steps;
    out->rule_id = rule_id;
    out->raw_act_count = 0u;
    out->self_healed_act_count = 0u;
    out->rollback_events = 0u;
    out->rollback_steps_total = 0u;
    out->pruned_worlds_count = 0u;
    out->self_healed_commits = 0u;
    out->singleton_guard_triggers = 0u;
    out->all_violated_conflict_events = 0u;
    out->dream_state_err = 0u;
    out->max_state_err = 0u;
    out->final_alive_mask = 0u;
    for (uint32_t w = 0u; w < HFS5_DRMR_MAX_WORLDS; ++w) {
        out->total_law_violations[w] = 0u;
        out->final_pi_q16[w] = 0u;
    }

    if (!ed25519_ok || blob_len < sizeof(hfs5_drmr_hdr_t) ||
        dirty_tape_len < 1024u || sink_cap_bytes < 3072u ||
        n_steps == 0u || n_steps > HFS5_DRMR_MAX_STEPS) {
        return HFS5_GUEST_ERR_TAMPER;
    }
    const hfs5_drmr_hdr_t *hdr = (const hfs5_drmr_hdr_t *)drmr_blob;
    if (hdr->magic[0] != 'D' || hdr->magic[1] != 'R' || hdr->magic[2] != 'M' || hdr->magic[3] != 'R' ||
        hdr->version != 1u || hdr->n_worlds < 2u || hdr->n_worlds > HFS5_DRMR_MAX_WORLDS ||
        hdr->rollback_k == 0u || hdr->rollback_k > 8u) {
        return HFS5_GUEST_ERR_TAMPER;
    }

    uint32_t nw = hdr->n_worlds;
    out->n_worlds = nw;
    hfs5_rq16_v2_ptrs_t wps[HFS5_DRMR_MAX_WORLDS];
    for (uint32_t w = 0u; w < nw; ++w) {
        uint32_t woff = hdr->world_off[w];
        uint32_t wlen = hdr->world_len[w];
        if (woff < sizeof(hfs5_drmr_hdr_t) || woff > blob_len || wlen > blob_len - woff) {
            return HFS5_GUEST_ERR_TRUNCATED;
        }
        int prc = hfs5g_rq16_v2_parse(drmr_blob + woff, wlen, &wps[w]);
        if (prc != HFS5_GUEST_OK) return prc;
    }

    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->pre_sha256);
    for (uint32_t i = 0u; i < sink_cap_bytes; ++i) entropy_sink[i] = 0u;

    int64_t a[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
    int64_t b[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
    int32_t orig_w[HFS5_DRMR_MAX_WORLDS][2u * HFS5_RQ16_MAX_DHALF];
    uint32_t bit_pos[HFS5_DRMR_MAX_WORLDS];
    uint32_t sink_stride = sink_cap_bytes / nw;
    uint32_t bit_cap = sink_stride * 8u;

    for (uint32_t w = 0u; w < nw; ++w) {
        bit_pos[w] = 0u;
        const int32_t *tptr = (const int32_t *)(dirty_tape + w * 256u);
        uint32_t dh = wps[w].dh;
        for (uint32_t j = 0u; j < dh; ++j) {
            if (mode == 0) {
                orig_w[w][j] = 0; orig_w[w][dh + j] = 0;
                a[w][j] = 0; b[w][j] = 0;
            } else {
                orig_w[w][j] = tptr[j]; orig_w[w][dh + j] = tptr[dh + j];
                a[w][j] = (int64_t)orig_w[w][j]; b[w][j] = (int64_t)orig_w[w][dh + j];
            }
        }
    }

    uint32_t raw_alive[HFS5_COMPASS_MAX_WORLDS];
    uint32_t alive[HFS5_COMPASS_MAX_WORLDS];
    uint32_t pi_q[HFS5_COMPASS_MAX_WORLDS];
    uint32_t best_act[HFS5_COMPASS_MAX_WORLDS];
    int32_t  best_l2[HFS5_COMPASS_MAX_WORLDS];
    int32_t  run_l2[HFS5_COMPASS_MAX_WORLDS];
    /* Store each world's own predicted action history for zero-label transition conservation! */
    uint8_t  pred_hist[HFS5_DRMR_MAX_WORLDS][HFS5_DRMR_MAX_STEPS];
    for (uint32_t w = 0u; w < HFS5_COMPASS_MAX_WORLDS; ++w) {
        raw_alive[w] = 0u; alive[w] = 0u; pi_q[w] = 0u;
        best_act[w] = 0u; best_l2[w] = 0; run_l2[w] = 0;
    }
    uint32_t init_cnt = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        raw_alive[w] = hdr->world_alive[w] ? 1u : 0u;
        alive[w] = raw_alive[w];
        init_cnt += alive[w];
        for (uint32_t s = 0u; s < HFS5_DRMR_MAX_STEPS; ++s) pred_hist[w][s] = 0u;
    }
    uint32_t init_p = (init_cnt > 0u) ? (65536u / init_cnt) : 0u;
    for (uint32_t w = 0u; w < nw; ++w) pi_q[w] = alive[w] ? init_p : 0u;

    uint8_t tx_buf[HFS5_DRMR_MAX_STEPS * 24u + 16u];
    uint32_t tx_len = 0u;

    for (uint32_t t = 0u; t < n_steps; ++t) {
        uint32_t ti = (uint32_t)toks[t];
        int32_t tmp_lg[4];
        for (uint32_t w = 0u; w < nw; ++w) {
            int frc = hfs5g_rq16_v2_step_fwd(
                &wps[w], ti, a[w], b[w],
                entropy_sink + w * sink_stride, &bit_pos[w], bit_cap
            );
            if (frc != HFS5_GUEST_OK) return frc;
            if (mode == 1) {
                int32_t *tptr = (int32_t *)(dirty_tape + w * 256u);
                uint32_t dh = wps[w].dh;
                for (uint32_t j = 0u; j < dh; ++j) {
                    tptr[j] = (int32_t)a[w][j];
                    tptr[dh + j] = (int32_t)b[w][j];
                }
            }
            int32_t mb = 0;
            hfs5g_rq16_v2_eval_logits(&wps[w], a[w], b[w], tmp_lg, &best_act[w], &mb);
            pred_hist[w][t] = (uint8_t)(best_act[w] & 3u);
            best_l2[w] = 0;
            run_l2[w] = -mb;
        }

        hfs5_compass_eval_report_t ev_raw;
        hfs5_guest_compass_eval_q16(
            nw, raw_alive, best_act, best_l2, run_l2,
            hdr->sigma_delta_q16, hdr->w_other_q16, 0u, 0u, 1u, &ev_raw
        );
        if (ev_raw.decision == HFS5_COMPASS_ACT) out->raw_act_count += 1u;

        hfs5_compass_eval_report_t ev_cur;
        hfs5_guest_compass_eval_q16(
            nw, alive, best_act, best_l2, run_l2,
            hdr->sigma_delta_q16, hdr->w_other_q16, 0u, 0u, 1u, &ev_cur
        );

        uint32_t committed_act = 0u;
        int32_t final_act_id = ev_cur.chosen_action;
        uint32_t pruned_now = 0u;

        if (ev_cur.decision == HFS5_COMPASS_ACT) {
            out->self_healed_act_count += 1u;
            committed_act = 1u;
        } else {
            /* Disagreement -> ZERO-LABEL in-place k-step catalytic rollback + intrinsic conservation audit! */
            uint32_t k = hdr->rollback_k;
            if (k > t + 1u) k = t + 1u;
            out->rollback_events += 1u;
            out->rollback_steps_total += k;

            int64_t chk_a[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
            int64_t chk_b[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
            uint32_t chk_bp[HFS5_DRMR_MAX_WORLDS];
            for (uint32_t w = 0u; w < nw; ++w) {
                chk_bp[w] = bit_pos[w];
                for (uint32_t j = 0u; j < wps[w].dh; ++j) {
                    chk_a[w][j] = a[w][j];
                    chk_b[w][j] = b[w][j];
                }
            }

            /* Reverse k steps in-place on occupied 4K dirty tape */
            for (uint32_t s = 0u; s < k; ++s) {
                uint32_t utok = (uint32_t)toks[t - s];
                for (uint32_t w = 0u; w < nw; ++w) {
                    hfs5g_rq16_v2_step_rev(
                        &wps[w], utok, a[w], b[w],
                        entropy_sink + w * sink_stride, &bit_pos[w]
                    );
                }
            }

            /* Replay k steps forward and audit intrinsic conservation violations (ZERO labels!) */
            uint32_t win_viols[HFS5_DRMR_MAX_WORLDS];
            uint32_t prev_p[HFS5_DRMR_MAX_WORLDS];
            uint32_t start_idx = t + 1u - k;
            for (uint32_t w = 0u; w < nw; ++w) {
                win_viols[w] = 0u;
                prev_p[w] = (start_idx > 0u) ? (uint32_t)pred_hist[w][start_idx - 1u] : 0u;
            }
            for (uint32_t s = k; s > 0u; --s) {
                uint32_t idx = t + 1u - s;
                uint32_t utok = (uint32_t)toks[idx];
                for (uint32_t w = 0u; w < nw; ++w) {
                    int frc = hfs5g_rq16_v2_step_fwd(
                        &wps[w], utok, a[w], b[w],
                        entropy_sink + w * sink_stride, &bit_pos[w], bit_cap
                    );
                    if (frc != HFS5_GUEST_OK) return frc;
                    uint32_t w_ba = 0u;
                    int32_t w_mb = 0;
                    hfs5g_rq16_v2_eval_logits(&wps[w], a[w], b[w], tmp_lg, &w_ba, &w_mb);
                    if (!hfs5g_intrinsic_law_legal(rule_id, utok, prev_p[w], w_ba)) {
                        win_viols[w] += 1u;
                    }
                    prev_p[w] = w_ba;
                }
            }

            for (uint32_t w = 0u; w < nw; ++w) {
                out->total_law_violations[w] += win_viols[w];
                if (bit_pos[w] != chk_bp[w]) out->dream_state_err += 1u;
                for (uint32_t j = 0u; j < wps[w].dh; ++j) {
                    if (a[w][j] != chk_a[w][j] || b[w][j] != chk_b[w][j]) out->dream_state_err += 1u;
                }
            }

            /* Check whether ANY surviving world obeys the intrinsic conservation law cleanly */
            uint32_t min_v = 0xFFFFFFFFu;
            for (uint32_t w = 0u; w < nw; ++w) {
                if (alive[w] && win_viols[w] < min_v) min_v = win_viols[w];
            }
            if (min_v > 0u) {
                /* ALL surviving worlds violated the intrinsic law -> SAFE ABSTAIN_CONFLICT! */
                out->all_violated_conflict_events += 1u;
                final_act_id = -1;
            } else {
                uint32_t like_q[HFS5_COMPASS_MAX_WORLDS];
                for (uint32_t w = 0u; w < HFS5_COMPASS_MAX_WORLDS; ++w) like_q[w] = 0u;
                for (uint32_t w = 0u; w < nw; ++w) {
                    if (!alive[w]) continue;
                    if (win_viols[w] == 0u) like_q[w] = 58982u;      /* 0.90 */
                    else if (win_viols[w] == 1u) like_q[w] = 19661u; /* 0.30 */
                    else like_q[w] = 6554u;                          /* 0.10 */
                }
                uint32_t pi_post[HFS5_COMPASS_MAX_WORLDS];
                hfs5g_cpsc_bayes_post_q16(nw, alive, pi_q, like_q, pi_post);
                for (uint32_t w = 0u; w < nw; ++w) {
                    if (alive[w]) {
                        if (pi_post[w] < alive_thresh_q16) {
                            alive[w] = 0u;
                            pi_q[w] = 0u;
                            out->pruned_worlds_count += 1u;
                            pruned_now += 1u;
                        } else {
                            pi_q[w] = pi_post[w];
                        }
                    }
                }
                uint32_t s_pi = 0u;
                for (uint32_t w = 0u; w < nw; ++w) if (alive[w]) s_pi += pi_q[w];
                if (s_pi > 0u) {
                    for (uint32_t w = 0u; w < nw; ++w) {
                        pi_q[w] = alive[w] ? hfs5g_udiv64_32(((uint64_t)pi_q[w]) << 16, s_pi) : 0u;
                    }
                }
                hfs5_compass_eval_report_t ev_post;
                hfs5_guest_compass_eval_q16(
                    nw, alive, best_act, best_l2, run_l2,
                    hdr->sigma_delta_q16, hdr->w_other_q16, 0u, 0u, 1u, &ev_post
                );
                if (ev_post.injected_rival != 0u) out->singleton_guard_triggers += 1u;
                if (ev_post.decision == HFS5_COMPASS_ACT) {
                    out->self_healed_act_count += 1u;
                    out->self_healed_commits += 1u;
                    committed_act = 1u;
                    final_act_id = ev_post.chosen_action;
                }
            }
        }

        uint32_t amask = 0u;
        for (uint32_t w = 0u; w < nw; ++w) if (alive[w]) amask |= (1u << w);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 0u,  t);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 4u,  ti);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 8u,  committed_act);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 12u, (uint32_t)final_act_id);
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 16u, amask | (pruned_now << 8));
        hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 20u, pi_q[0]);
        tx_len += 24u;
    }

    uint32_t fmask = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        if (alive[w]) fmask |= (1u << w);
        out->final_pi_q16[w] = pi_q[w];
    }
    out->final_alive_mask = fmask;

    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 0u,  out->raw_act_count);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 4u,  out->self_healed_act_count);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 8u,  out->pruned_worlds_count);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 12u, fmask | (out->all_violated_conflict_events << 8));
    tx_len += 16u;
    hfs5_guest_sha256(tx_buf, tx_len, out->transcript_sha256);

    uint32_t rev_stop = (kill_skip_uncompute && n_steps > 0u) ? 1u : 0u;
    for (uint32_t t = n_steps; t > rev_stop; --t) {
        uint32_t ti = (uint32_t)toks[t - 1u];
        for (uint32_t w = 0u; w < nw; ++w) {
            hfs5g_rq16_v2_step_rev(
                &wps[w], ti, a[w], b[w],
                entropy_sink + w * sink_stride, &bit_pos[w]
            );
        }
    }

    uint32_t max_err = 0u;
    uint32_t rem_bits = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        rem_bits += bit_pos[w];
        uint32_t dh = wps[w].dh;
        if (mode == 1) {
            int32_t *tptr = (int32_t *)(dirty_tape + w * 256u);
            for (uint32_t j = 0u; j < dh; ++j) {
                tptr[j] = (int32_t)a[w][j];
                tptr[dh + j] = (int32_t)b[w][j];
            }
        }
        for (uint32_t j = 0u; j < dh; ++j) {
            int64_t da = a[w][j] - (int64_t)orig_w[w][j];
            int64_t db = b[w][j] - (int64_t)orig_w[w][dh + j];
            uint32_t ea = (uint32_t)(da < 0 ? -da : da);
            uint32_t eb = (uint32_t)(db < 0 ? -db : db);
            if (ea > max_err) max_err = ea;
            if (eb > max_err) max_err = eb;
        }
    }
    out->max_state_err = max_err;
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->post_sha256);

    int ok = (max_err == 0u && rem_bits == 0u && out->dream_state_err == 0u &&
              hfs5_guest_ct_eq32(out->pre_sha256, out->post_sha256));
    out->rc = ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
    return out->rc;
}

/* =========================================================================
 * Phase 32 Harvest (retrace 098 + redial 092): Bare-Metal Full-Log
 * Catalytic Retrace & Joint Single-World Open-Set Consistency Guard!
 * (`COMPASS_DREAM_RETRACE`: runs zero-label intrinsic self-healing Pass 1,
 *  verifies redial joint single-world satisfiability across ALL steps,
 *  then catalytically rewinds ALL n_steps -> 0 and replays 0 -> n_steps
 *  under the surviving worlds to retroactively recover frozen early steps
 *  with ZERO new external probes and ZERO backup bytes!)
 * ========================================================================= */

typedef struct {
    int32_t  rc;
    uint32_t n_worlds;
    uint32_t n_steps;
    uint32_t rule_id;
    uint32_t raw_act_count;
    uint32_t pass1_act_count;
    uint32_t retraced_act_count;
    uint32_t early_steps_recovered;
    uint32_t pruned_worlds_count;
    uint32_t locally_familiar_steps;
    uint32_t joint_consistent_mask;
    uint32_t redial_joint_empty;
    uint32_t retrace_executed;
    uint32_t full_law_violations[HFS5_DRMR_MAX_WORLDS];
    uint32_t final_alive_mask;
    uint32_t final_pi_q16[HFS5_DRMR_MAX_WORLDS];
    uint32_t dream_state_err;
    uint32_t retrace_state_err;
    uint32_t max_state_err;
    uint8_t  transcript_sha256[32];
    uint8_t  pre_sha256[32];
    uint8_t  post_sha256[32];
} hfs5_drmr_retrace_report_t;

static inline int hfs5_guest_compass_dream_retrace(
    const uint8_t *drmr_blob,
    uint32_t blob_len,
    int ed25519_ok,
    const uint8_t *toks,
    uint32_t n_steps,
    uint8_t *dirty_tape,
    uint32_t dirty_tape_len,
    uint8_t *entropy_sink,
    uint32_t sink_cap_bytes,
    uint32_t rule_id,
    uint32_t alive_thresh_q16,
    int mode,
    int kill_skip_uncompute,
    hfs5_drmr_retrace_report_t *out
) {
    out->rc = HFS5_GUEST_ERR_TAMPER;
    out->n_worlds = 0u;
    out->n_steps = n_steps;
    out->rule_id = rule_id;
    out->raw_act_count = 0u;
    out->pass1_act_count = 0u;
    out->retraced_act_count = 0u;
    out->early_steps_recovered = 0u;
    out->pruned_worlds_count = 0u;
    out->locally_familiar_steps = 0u;
    out->joint_consistent_mask = 0u;
    out->redial_joint_empty = 0u;
    out->retrace_executed = 0u;
    out->final_alive_mask = 0u;
    out->dream_state_err = 0u;
    out->retrace_state_err = 0u;
    out->max_state_err = 0u;
    for (uint32_t w = 0u; w < HFS5_DRMR_MAX_WORLDS; ++w) {
        out->full_law_violations[w] = 0u;
        out->final_pi_q16[w] = 0u;
    }

    if (!ed25519_ok || blob_len < sizeof(hfs5_drmr_hdr_t) ||
        dirty_tape_len < 1024u || sink_cap_bytes < 3072u ||
        n_steps == 0u || n_steps > HFS5_DRMR_MAX_STEPS) {
        return HFS5_GUEST_ERR_TAMPER;
    }
    const hfs5_drmr_hdr_t *hdr = (const hfs5_drmr_hdr_t *)drmr_blob;
    if (hdr->magic[0] != 'D' || hdr->magic[1] != 'R' || hdr->magic[2] != 'M' || hdr->magic[3] != 'R' ||
        hdr->version != 1u || hdr->n_worlds < 2u || hdr->n_worlds > HFS5_DRMR_MAX_WORLDS ||
        hdr->rollback_k == 0u || hdr->rollback_k > 8u) {
        return HFS5_GUEST_ERR_TAMPER;
    }

    uint32_t nw = hdr->n_worlds;
    out->n_worlds = nw;
    hfs5_rq16_v2_ptrs_t wps[HFS5_DRMR_MAX_WORLDS];
    for (uint32_t w = 0u; w < nw; ++w) {
        uint32_t woff = hdr->world_off[w];
        uint32_t wlen = hdr->world_len[w];
        if (woff < sizeof(hfs5_drmr_hdr_t) || woff > blob_len || wlen > blob_len - woff) {
            return HFS5_GUEST_ERR_TRUNCATED;
        }
        int prc = hfs5g_rq16_v2_parse(drmr_blob + woff, wlen, &wps[w]);
        if (prc != HFS5_GUEST_OK) return prc;
    }

    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->pre_sha256);
    for (uint32_t i = 0u; i < sink_cap_bytes; ++i) entropy_sink[i] = 0u;

    int64_t a[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
    int64_t b[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
    int32_t orig_w[HFS5_DRMR_MAX_WORLDS][2u * HFS5_RQ16_MAX_DHALF];
    uint32_t bit_pos[HFS5_DRMR_MAX_WORLDS];
    uint32_t sink_stride = sink_cap_bytes / nw;
    uint32_t bit_cap = sink_stride * 8u;

    for (uint32_t w = 0u; w < nw; ++w) {
        bit_pos[w] = 0u;
        const int32_t *tptr = (const int32_t *)(dirty_tape + w * 256u);
        uint32_t dh = wps[w].dh;
        for (uint32_t j = 0u; j < dh; ++j) {
            if (mode == 0) {
                orig_w[w][j] = 0; orig_w[w][dh + j] = 0;
                a[w][j] = 0; b[w][j] = 0;
            } else {
                orig_w[w][j] = tptr[j]; orig_w[w][dh + j] = tptr[dh + j];
                a[w][j] = (int64_t)orig_w[w][j]; b[w][j] = (int64_t)orig_w[w][dh + j];
            }
        }
    }

    uint32_t raw_alive[HFS5_COMPASS_MAX_WORLDS];
    uint32_t alive[HFS5_COMPASS_MAX_WORLDS];
    uint32_t joint_ok[HFS5_COMPASS_MAX_WORLDS];
    uint32_t pi_q[HFS5_COMPASS_MAX_WORLDS];
    uint32_t best_act[HFS5_COMPASS_MAX_WORLDS];
    int32_t  best_l2[HFS5_COMPASS_MAX_WORLDS];
    int32_t  run_l2[HFS5_COMPASS_MAX_WORLDS];
    uint8_t  pred_hist[HFS5_DRMR_MAX_WORLDS][HFS5_DRMR_MAX_STEPS];
    uint8_t  pass1_committed[HFS5_DRMR_MAX_STEPS];
    for (uint32_t w = 0u; w < HFS5_COMPASS_MAX_WORLDS; ++w) {
        raw_alive[w] = 0u; alive[w] = 0u; joint_ok[w] = 0u; pi_q[w] = 0u;
        best_act[w] = 0u; best_l2[w] = 0; run_l2[w] = 0;
    }
    uint32_t init_cnt = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        raw_alive[w] = hdr->world_alive[w] ? 1u : 0u;
        alive[w] = raw_alive[w];
        joint_ok[w] = raw_alive[w];
        init_cnt += alive[w];
        for (uint32_t s = 0u; s < HFS5_DRMR_MAX_STEPS; ++s) pred_hist[w][s] = 0u;
    }
    for (uint32_t s = 0u; s < HFS5_DRMR_MAX_STEPS; ++s) pass1_committed[s] = 0u;
    uint32_t init_p = (init_cnt > 0u) ? (65536u / init_cnt) : 0u;
    for (uint32_t w = 0u; w < nw; ++w) pi_q[w] = alive[w] ? init_p : 0u;

    /* Pass 1: Live stream with zero-label self-healing + redial joint consistency tracking */
    for (uint32_t t = 0u; t < n_steps; ++t) {
        uint32_t ti = (uint32_t)toks[t];
        int32_t tmp_lg[4];
        uint32_t step_fam = 0u;
        for (uint32_t w = 0u; w < nw; ++w) {
            int frc = hfs5g_rq16_v2_step_fwd(
                &wps[w], ti, a[w], b[w],
                entropy_sink + w * sink_stride, &bit_pos[w], bit_cap
            );
            if (frc != HFS5_GUEST_OK) return frc;
            if (mode == 1) {
                int32_t *tptr = (int32_t *)(dirty_tape + w * 256u);
                uint32_t dh = wps[w].dh;
                for (uint32_t j = 0u; j < dh; ++j) {
                    tptr[j] = (int32_t)a[w][j];
                    tptr[dh + j] = (int32_t)b[w][j];
                }
            }
            int32_t mb = 0;
            hfs5g_rq16_v2_eval_logits(&wps[w], a[w], b[w], tmp_lg, &best_act[w], &mb);
            uint32_t prev_c = (t > 0u) ? (uint32_t)pred_hist[w][t - 1u] : 0u;
            if (hfs5g_intrinsic_law_legal(rule_id, ti, prev_c, best_act[w])) {
                if (raw_alive[w]) step_fam += 1u;
            } else {
                joint_ok[w] = 0u;
                out->full_law_violations[w] += 1u;
            }
            pred_hist[w][t] = (uint8_t)(best_act[w] & 3u);
            best_l2[w] = 0;
            run_l2[w] = -mb;
        }
        if (step_fam > 0u) out->locally_familiar_steps += 1u;

        hfs5_compass_eval_report_t ev_raw;
        hfs5_guest_compass_eval_q16(
            nw, raw_alive, best_act, best_l2, run_l2,
            hdr->sigma_delta_q16, hdr->w_other_q16, 0u, 0u, 1u, &ev_raw
        );
        if (ev_raw.decision == HFS5_COMPASS_ACT) out->raw_act_count += 1u;

        hfs5_compass_eval_report_t ev_cur;
        hfs5_guest_compass_eval_q16(
            nw, alive, best_act, best_l2, run_l2,
            hdr->sigma_delta_q16, hdr->w_other_q16, 0u, 0u, 1u, &ev_cur
        );
        if (ev_cur.decision == HFS5_COMPASS_ACT) {
            out->pass1_act_count += 1u;
            pass1_committed[t] = 1u;
        } else {
            uint32_t k = hdr->rollback_k;
            if (k > t + 1u) k = t + 1u;
            int64_t chk_a[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
            int64_t chk_b[HFS5_DRMR_MAX_WORLDS][HFS5_RQ16_MAX_DHALF];
            uint32_t chk_bp[HFS5_DRMR_MAX_WORLDS];
            for (uint32_t w = 0u; w < nw; ++w) {
                chk_bp[w] = bit_pos[w];
                for (uint32_t j = 0u; j < wps[w].dh; ++j) {
                    chk_a[w][j] = a[w][j];
                    chk_b[w][j] = b[w][j];
                }
            }
            for (uint32_t s = 0u; s < k; ++s) {
                uint32_t utok = (uint32_t)toks[t - s];
                for (uint32_t w = 0u; w < nw; ++w) {
                    hfs5g_rq16_v2_step_rev(
                        &wps[w], utok, a[w], b[w],
                        entropy_sink + w * sink_stride, &bit_pos[w]
                    );
                }
            }
            uint32_t win_viols[HFS5_DRMR_MAX_WORLDS];
            uint32_t prev_p[HFS5_DRMR_MAX_WORLDS];
            uint32_t start_idx = t + 1u - k;
            for (uint32_t w = 0u; w < nw; ++w) {
                win_viols[w] = 0u;
                prev_p[w] = (start_idx > 0u) ? (uint32_t)pred_hist[w][start_idx - 1u] : 0u;
            }
            for (uint32_t s = k; s > 0u; --s) {
                uint32_t idx = t + 1u - s;
                uint32_t utok = (uint32_t)toks[idx];
                for (uint32_t w = 0u; w < nw; ++w) {
                    int frc = hfs5g_rq16_v2_step_fwd(
                        &wps[w], utok, a[w], b[w],
                        entropy_sink + w * sink_stride, &bit_pos[w], bit_cap
                    );
                    if (frc != HFS5_GUEST_OK) return frc;
                    uint32_t w_ba = 0u;
                    int32_t w_mb = 0;
                    hfs5g_rq16_v2_eval_logits(&wps[w], a[w], b[w], tmp_lg, &w_ba, &w_mb);
                    if (!hfs5g_intrinsic_law_legal(rule_id, utok, prev_p[w], w_ba)) {
                        win_viols[w] += 1u;
                    }
                    prev_p[w] = w_ba;
                }
            }
            for (uint32_t w = 0u; w < nw; ++w) {
                if (bit_pos[w] != chk_bp[w]) out->dream_state_err += 1u;
                for (uint32_t j = 0u; j < wps[w].dh; ++j) {
                    if (a[w][j] != chk_a[w][j] || b[w][j] != chk_b[w][j]) out->dream_state_err += 1u;
                }
            }
            uint32_t min_v = 0xFFFFFFFFu;
            for (uint32_t w = 0u; w < nw; ++w) {
                if (alive[w] && win_viols[w] < min_v) min_v = win_viols[w];
            }
            if (min_v == 0u) {
                uint32_t like_q[HFS5_COMPASS_MAX_WORLDS];
                for (uint32_t w = 0u; w < HFS5_COMPASS_MAX_WORLDS; ++w) like_q[w] = 0u;
                for (uint32_t w = 0u; w < nw; ++w) {
                    if (!alive[w]) continue;
                    if (win_viols[w] == 0u) like_q[w] = 58982u;
                    else if (win_viols[w] == 1u) like_q[w] = 19661u;
                    else like_q[w] = 6554u;
                }
                uint32_t pi_post[HFS5_COMPASS_MAX_WORLDS];
                hfs5g_cpsc_bayes_post_q16(nw, alive, pi_q, like_q, pi_post);
                for (uint32_t w = 0u; w < nw; ++w) {
                    if (alive[w]) {
                        if (pi_post[w] < alive_thresh_q16) {
                            alive[w] = 0u;
                            pi_q[w] = 0u;
                            out->pruned_worlds_count += 1u;
                        } else {
                            pi_q[w] = pi_post[w];
                        }
                    }
                }
                uint32_t s_pi = 0u;
                for (uint32_t w = 0u; w < nw; ++w) if (alive[w]) s_pi += pi_q[w];
                if (s_pi > 0u) {
                    for (uint32_t w = 0u; w < nw; ++w) {
                        pi_q[w] = alive[w] ? hfs5g_udiv64_32(((uint64_t)pi_q[w]) << 16, s_pi) : 0u;
                    }
                }
                hfs5_compass_eval_report_t ev_post;
                hfs5_guest_compass_eval_q16(
                    nw, alive, best_act, best_l2, run_l2,
                    hdr->sigma_delta_q16, hdr->w_other_q16, 0u, 0u, 1u, &ev_post
                );
                if (ev_post.decision == HFS5_COMPASS_ACT) {
                    out->pass1_act_count += 1u;
                    pass1_committed[t] = 1u;
                }
            }
        }
    }

    uint32_t jmask = 0u;
    uint32_t fmask = 0u;
    uint32_t ret_alive[HFS5_COMPASS_MAX_WORLDS];
    for (uint32_t w = 0u; w < HFS5_COMPASS_MAX_WORLDS; ++w) ret_alive[w] = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        if (joint_ok[w]) jmask |= (1u << w);
        if (alive[w]) fmask |= (1u << w);
        ret_alive[w] = (alive[w] && joint_ok[w]) ? 1u : 0u;
        out->final_pi_q16[w] = pi_q[w];
    }
    out->joint_consistent_mask = jmask;
    out->final_alive_mask = fmask;

    /* Full catalytic rewind n_steps -> 0 (0 backup bytes!) */
    for (uint32_t t = n_steps; t > 0u; --t) {
        uint32_t ti = (uint32_t)toks[t - 1u];
        for (uint32_t w = 0u; w < nw; ++w) {
            hfs5g_rq16_v2_step_rev(
                &wps[w], ti, a[w], b[w],
                entropy_sink + w * sink_stride, &bit_pos[w]
            );
        }
    }
    for (uint32_t w = 0u; w < nw; ++w) {
        if (bit_pos[w] != 0u) out->retrace_state_err += 1u;
        for (uint32_t j = 0u; j < wps[w].dh; ++j) {
            if (a[w][j] != (int64_t)orig_w[w][j] || b[w][j] != (int64_t)orig_w[w][wps[w].dh + j]) {
                out->retrace_state_err += 1u;
            }
        }
    }

    uint8_t tx_buf[HFS5_DRMR_MAX_STEPS * 16u + 24u];
    uint32_t tx_len = 0u;

    if (jmask == 0u) {
        /* REDIAL (092) OPEN-SET TRIGGER: NO single world consistent with ALL steps -> ABSTAIN_OPEN_SET! */
        out->redial_joint_empty = 1u;
        out->retraced_act_count = 0u;
        out->early_steps_recovered = 0u;
        if (kill_skip_uncompute && wps[0].dh > 0u) {
            a[0][0] ^= 0x5A;
        }
    } else {
        /* RETRACE (098) FULL-LOG CATALYTIC REPLAY under surviving jointly-consistent worlds! */
        out->retrace_executed = 1u;
        for (uint32_t t = 0u; t < n_steps; ++t) {
            uint32_t ti = (uint32_t)toks[t];
            int32_t tmp_lg[4];
            for (uint32_t w = 0u; w < nw; ++w) {
                int frc = hfs5g_rq16_v2_step_fwd(
                    &wps[w], ti, a[w], b[w],
                    entropy_sink + w * sink_stride, &bit_pos[w], bit_cap
                );
                if (frc != HFS5_GUEST_OK) return frc;
                if (mode == 1) {
                    int32_t *tptr = (int32_t *)(dirty_tape + w * 256u);
                    uint32_t dh = wps[w].dh;
                    for (uint32_t j = 0u; j < dh; ++j) {
                        tptr[j] = (int32_t)a[w][j];
                        tptr[dh + j] = (int32_t)b[w][j];
                    }
                }
                int32_t mb = 0;
                hfs5g_rq16_v2_eval_logits(&wps[w], a[w], b[w], tmp_lg, &best_act[w], &mb);
                best_l2[w] = 0;
                run_l2[w] = -mb;
            }
            hfs5_compass_eval_report_t ev_ret;
            hfs5_guest_compass_eval_q16(
                nw, ret_alive, best_act, best_l2, run_l2,
                hdr->sigma_delta_q16, hdr->w_other_q16, 0u, 0u, 1u, &ev_ret
            );
            uint32_t r_act = 0u;
            int32_t r_aid = -1;
            if (ev_ret.decision == HFS5_COMPASS_ACT) {
                out->retraced_act_count += 1u;
                r_act = 1u;
                r_aid = ev_ret.chosen_action;
                if (pass1_committed[t] == 0u) {
                    out->early_steps_recovered += 1u;
                }
            }
            hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 0u,  t);
            hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 4u,  ti);
            hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 8u,  (uint32_t)pass1_committed[t] | (r_act << 8));
            hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 12u, (uint32_t)r_aid);
            tx_len += 16u;
        }
        /* Final full catalytic uncompute back to t = 0 (with fail-closed skip_uncompute trap) */
        uint32_t rev_stop = (kill_skip_uncompute && n_steps > 0u) ? 1u : 0u;
        for (uint32_t t = n_steps; t > rev_stop; --t) {
            uint32_t ti = (uint32_t)toks[t - 1u];
            for (uint32_t w = 0u; w < nw; ++w) {
                hfs5g_rq16_v2_step_rev(
                    &wps[w], ti, a[w], b[w],
                    entropy_sink + w * sink_stride, &bit_pos[w]
                );
            }
        }
    }

    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 0u,  out->raw_act_count);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 4u,  out->pass1_act_count);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 8u,  out->retraced_act_count);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 12u, out->early_steps_recovered);
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 16u, jmask | (fmask << 8) | (out->redial_joint_empty << 16));
    hfs5g_cpsc_put_u32_le(tx_buf + tx_len + 20u, out->locally_familiar_steps);
    tx_len += 24u;
    hfs5_guest_sha256(tx_buf, tx_len, out->transcript_sha256);

    uint32_t max_err = 0u;
    uint32_t rem_bits = 0u;
    for (uint32_t w = 0u; w < nw; ++w) {
        rem_bits += bit_pos[w];
        uint32_t dh = wps[w].dh;
        if (mode == 1) {
            int32_t *tptr = (int32_t *)(dirty_tape + w * 256u);
            for (uint32_t j = 0u; j < dh; ++j) {
                tptr[j] = (int32_t)a[w][j];
                tptr[dh + j] = (int32_t)b[w][j];
            }
        }
        for (uint32_t j = 0u; j < dh; ++j) {
            int64_t da = a[w][j] - (int64_t)orig_w[w][j];
            int64_t db = b[w][j] - (int64_t)orig_w[w][dh + j];
            uint32_t ea = (uint32_t)(da < 0 ? -da : da);
            uint32_t eb = (uint32_t)(db < 0 ? -db : db);
            if (ea > max_err) max_err = ea;
            if (eb > max_err) max_err = eb;
        }
    }
    out->max_state_err = max_err;
    hfs5_guest_sha256(dirty_tape, dirty_tape_len, out->post_sha256);

    int ok = (max_err == 0u && rem_bits == 0u && out->dream_state_err == 0u &&
              out->retrace_state_err == 0u &&
              hfs5_guest_ct_eq32(out->pre_sha256, out->post_sha256));
    out->rc = ok ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
    return out->rc;
}

#endif /* HFS5_APPLIANCE_GUEST_H */
