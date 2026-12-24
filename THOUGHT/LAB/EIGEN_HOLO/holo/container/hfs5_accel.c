/*
 * hfs5_accel.c - Zero-AVX C11 Accelerator for Unified .holo v5 (HFS5).
 *
 * Strictly compiled with:
 *   -O3 -std=c11 -march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 -Wall -Wextra -Werror
 *
 * Exports:
 *   1. hfs5_sha256                : FIPS-180-4 SHA-256
 *   2. hfs5_phase_batch_sim_q15   : Arbitrary-dim T^D batch cosine similarity
 *   3. hfs5_bf16_palette_decode   : Streaming 3-bit/escape BF16 palette group decoder
 *   4. hfs5_bf16_palette_dot_f32  : Exact HOLO_ARITHMETIC normal BF16 direct-product dot
 *                                   (with explicitly counted IEEE-754 fallback)
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* -------------------------------------------------------------------------
 * 1. FIPS-180-4 SHA-256
 * ------------------------------------------------------------------------- */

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

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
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
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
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
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void hfs5_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    size_t i = 0;
    while (i + 64 <= len) {
        sha256_transform(state, data + i);
        i += 64;
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - i;
    if (rem > 0) {
        memcpy(tail, data + i, rem);
    }
    tail[rem] = 0x80U;
    size_t pad_blocks = (rem < 56) ? 64 : 128;
    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int j = 0; j < 8; ++j) {
        tail[pad_blocks - 8 + (size_t)j] = (uint8_t)(bit_len >> (56 - 8 * j));
    }
    sha256_transform(state, tail);
    if (pad_blocks == 128) {
        sha256_transform(state, tail + 64);
    }
    for (int j = 0; j < 8; ++j) {
        out[4 * j] = (uint8_t)(state[j] >> 24);
        out[4 * j + 1] = (uint8_t)(state[j] >> 16);
        out[4 * j + 2] = (uint8_t)(state[j] >> 8);
        out[4 * j + 3] = (uint8_t)(state[j]);
    }
}

/* -------------------------------------------------------------------------
 * 2. Arbitrary-Dim T^D Batch Cosine Similarity (Q15 int16)
 * ------------------------------------------------------------------------- */

int hfs5_phase_batch_sim_q15(
    const int16_t *query_q15,
    const int16_t *matrix_q15,
    uint32_t n_vecs,
    uint32_t dim,
    float *sims_out
) {
    if (!query_q15 || !matrix_q15 || !sims_out || dim == 0) {
        return -2;
    }
    const double scale = M_PI / 32767.0;
    const double inv_dim = 1.0 / (double)dim;
    for (uint32_t i = 0; i < n_vecs; ++i) {
        const int16_t *row = matrix_q15 + (size_t)i * (size_t)dim;
        double acc = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            double diff = ((double)query_q15[d] - (double)row[d]) * scale;
            acc += cos(diff);
        }
        sims_out[i] = (float)(acc * inv_dim);
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * 3 & 4. HOLO_ARITHMETIC Exact BF16 Palette Codec & Direct-Product Kernel
 *
 * Encoding per group of N weights:
 *   - sf_bytes[N]     : uint8_t where bit 7 = sign s_w, bits 6..0 = fraction f_w
 *   - palette[14]     : uint8_t top-14 exponents sorted by descending frequency
 *   - exp_bits[M]     : little-endian bit stream:
 *                       3-bit primary c0:
 *                         0..6 -> E_w = palette[c0]
 *                         7    -> read 3-bit secondary c1:
 *                                   0..6 -> E_w = palette[7 + c1]
 *                                   7    -> read 8-bit literal E_w
 *
 * Direct product (HOLO_ARITHMETIC.md):
 *   For normal BF16 weight (1 <= E_w <= 254) and normal BF16 activation (1 <= E_x <= 254):
 *     P = (128 + f_w) * (128 + f_x) in [16384, 65025]
 *     b = (P >= 32768) ? 1 : 0
 *     res_exp = E_w + E_x - 127 + b
 *     If 1 <= res_exp <= 254:
 *       bits_f32 = ((s_w ^ s_x) << 31) | (res_exp << 23) | ((P << (9 - b)) - (1u << 23))
 *       Exact real product in FP32 without assembling a BF16 weight word!
 *     Otherwise (zero, subnormal, inf/nan, or out-of-range product exponent):
 *       Explicitly counted IEEE-754 fallback (`*fallback_count += 1`) reconstructing
 *       the exact BF16 weight word to FP32 and multiplying so parity is 100% exact.
 * ------------------------------------------------------------------------- */

typedef struct {
    const uint8_t *buf;
    size_t n_bytes;
    size_t bit_pos;
} BitReader;

static inline int br_read_bits(BitReader *br, uint32_t n_bits, uint32_t *out) {
    if (br->bit_pos + (size_t)n_bits > br->n_bytes * 8U) {
        return -1;
    }
    uint32_t val = 0;
    for (uint32_t i = 0; i < n_bits; ++i) {
        size_t pos = br->bit_pos + (size_t)i;
        uint32_t bit = (uint32_t)((br->buf[pos >> 3] >> (pos & 7U)) & 1U);
        val |= (bit << i);
    }
    br->bit_pos += (size_t)n_bits;
    *out = val;
    return 0;
}

static inline float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

int hfs5_bf16_palette_decode(
    const uint8_t *sf_bytes,
    const uint8_t *exp_bits,
    size_t exp_bytes_len,
    const uint8_t palette[14],
    uint32_t n_weights,
    uint16_t *bf16_out
) {
    if (!sf_bytes || !exp_bits || !palette || !bf16_out) {
        return -2;
    }
    BitReader br = {exp_bits, exp_bytes_len, 0};
    for (uint32_t i = 0; i < n_weights; ++i) {
        uint32_t c0 = 0;
        if (br_read_bits(&br, 3, &c0) != 0) {
            return -12;
        }
        uint32_t ew = 0;
        if (c0 < 7U) {
            ew = palette[c0];
        } else {
            uint32_t c1 = 0;
            if (br_read_bits(&br, 3, &c1) != 0) {
                return -12;
            }
            if (c1 < 7U) {
                ew = palette[7U + c1];
            } else {
                if (br_read_bits(&br, 8, &ew) != 0) {
                    return -12;
                }
            }
        }
        uint8_t sf = sf_bytes[i];
        uint16_t sw = (uint16_t)(sf >> 7);
        uint16_t fw = (uint16_t)(sf & 0x7FU);
        bf16_out[i] = (uint16_t)((sw << 15) | ((uint16_t)(ew & 0xFFU) << 7) | fw);
    }
    return 0;
}

int hfs5_bf16_palette_dot_f32(
    const uint8_t *sf_bytes,
    const uint8_t *exp_bits,
    size_t exp_bytes_len,
    const uint8_t palette[14],
    const uint16_t *x_bf16,
    uint32_t n_weights,
    float *dot_out,
    uint64_t *fallback_count_out
) {
    if (!sf_bytes || !exp_bits || !palette || !x_bf16 || !dot_out || !fallback_count_out) {
        return -2;
    }
    /* Precompute palette exponent table T[c][E_x] = palette[c] + E_x - 127 (int16) */
    int16_t T[14][256];
    for (int c = 0; c < 14; ++c) {
        int base = (int)palette[c] - 127;
        for (int ex = 0; ex < 256; ++ex) {
            T[c][ex] = (int16_t)(base + ex);
        }
    }

    BitReader br = {exp_bits, exp_bytes_len, 0};
    float acc = 0.0f;
    uint64_t fallbacks = 0;

    for (uint32_t i = 0; i < n_weights; ++i) {
        uint32_t c0 = 0;
        if (br_read_bits(&br, 3, &c0) != 0) {
            return -12;
        }
        int code_idx = -1;
        uint32_t ew = 0;
        if (c0 < 7U) {
            code_idx = (int)c0;
            ew = palette[c0];
        } else {
            uint32_t c1 = 0;
            if (br_read_bits(&br, 3, &c1) != 0) {
                return -12;
            }
            if (c1 < 7U) {
                code_idx = (int)(7U + c1);
                ew = palette[7U + c1];
            } else {
                if (br_read_bits(&br, 8, &ew) != 0) {
                    return -12;
                }
            }
        }

        uint8_t sf = sf_bytes[i];
        uint32_t sw = (uint32_t)(sf >> 7);
        uint32_t fw = (uint32_t)(sf & 0x7FU);

        uint16_t xb = x_bf16[i];
        uint32_t sx = (uint32_t)(xb >> 15);
        uint32_t ex = (uint32_t)((xb >> 7) & 0xFFU);
        uint32_t fx = (uint32_t)(xb & 0x7FU);

        if (ew >= 1U && ew <= 254U && ex >= 1U && ex <= 254U) {
            uint32_t P = (128U + fw) * (128U + fx);
            uint32_t b = (P >= 32768U) ? 1U : 0U;
            int res_exp = (code_idx >= 0) ? ((int)T[code_idx][ex] + (int)b) : ((int)ew + (int)ex - 127 + (int)b);
            if (res_exp >= 1 && res_exp <= 254) {
                uint32_t sign = sw ^ sx;
                uint32_t frac = (P << (9U - b)) - (1U << 23);
                uint32_t prod_u32 = (sign << 31) | ((uint32_t)res_exp << 23) | frac;
                acc = acc + u32_to_f32(prod_u32);
                continue;
            }
        }

        /* Explicit counted IEEE-754 fallback for zero/subnormal/inf/nan/out-of-range */
        fallbacks += 1ULL;
        uint32_t w_u32 = (sw << 31) | ((ew & 0xFFU) << 23) | (fw << 16);
        uint32_t x_u32 = ((uint32_t)xb) << 16;
        acc = acc + (u32_to_f32(w_u32) * u32_to_f32(x_u32));
    }

    *dot_out = acc;
    *fallback_count_out = fallbacks;
    return 0;
}
