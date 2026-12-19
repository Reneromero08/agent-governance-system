#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_BYTES 4096
#define FIELD_P 257U
#define MAX_K 3

/* --- FIPS 180-4 SHA-256 --- */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static const uint32_t K256[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7U) ^ rotr32(w[i - 15], 18U) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17U) ^ rotr32(w[i - 2], 19U) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6U) ^ rotr32(e, 11U) ^ rotr32(e, 25U);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = rotr32(a, 2U) ^ rotr32(a, 13U) ^ rotr32(a, 22U);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    ctx->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00;
    for (int j = 7; j >= 0; --j) {
        ctx->data[56 + (7 - j)] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xFFU);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; ++j) {
        hash[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xFFU);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xFFU);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xFFU);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xFFU);
    }
}

static void sha256_hex(const uint8_t *buf, size_t len, char out_hex[65]) {
    Sha256Ctx ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, buf, len);
    sha256_final(&ctx, digest);
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2] = HEX[(digest[i] >> 4) & 0xFU];
        out_hex[i * 2 + 1] = HEX[digest[i] & 0xFU];
    }
    out_hex[64] = '\0';
}

/* --- SplitMix64 Tape & Field/Matrix Helpers --- */
static uint16_t g_inv[FIELD_P];

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init_tape(uint8_t *tape, uint64_t seed) {
    uint64_t st = seed;
    for (size_t i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&st);
        for (size_t j = 0; j < 8; ++j) {
            tape[i + j] = (uint8_t)((v >> (8 * j)) & 0xFFU);
        }
    }
}

static void init_field(void) {
    g_inv[0] = 0;
    for (uint32_t a = 1; a < FIELD_P; ++a) {
        uint32_t r = 1, base = a, exp = FIELD_P - 2;
        while (exp > 0) {
            if (exp & 1U) r = (r * base) % FIELD_P;
            base = (base * base) % FIELD_P;
            exp >>= 1;
        }
        g_inv[a] = (uint16_t)r;
    }
}

static uint32_t read_u32_le(const uint8_t *buf, size_t word_idx) {
    size_t off = word_idx * 4;
    return ((uint32_t)buf[off]) | ((uint32_t)buf[off + 1] << 8) |
           ((uint32_t)buf[off + 2] << 16) | ((uint32_t)buf[off + 3] << 24);
}

static void write_u32_le(uint8_t *buf, size_t word_idx, uint32_t val) {
    size_t off = word_idx * 4;
    buf[off] = (uint8_t)(val & 0xFFU);
    buf[off + 1] = (uint8_t)((val >> 8) & 0xFFU);
    buf[off + 2] = (uint8_t)((val >> 16) & 0xFFU);
    buf[off + 3] = (uint8_t)((val >> 24) & 0xFFU);
}

typedef struct {
    int k;
    uint16_t m[MAX_K][MAX_K];
} Mat;

static Mat mat_mul(const Mat *A, const Mat *B) {
    Mat C;
    C.k = A->k;
    for (int i = 0; i < C.k; ++i) {
        for (int j = 0; j < C.k; ++j) {
            uint32_t acc = 0;
            for (int t = 0; t < C.k; ++t) acc += (uint32_t)A->m[i][t] * (uint32_t)B->m[t][j];
            C.m[i][j] = (uint16_t)(acc % FIELD_P);
        }
    }
    return C;
}

static Mat mat_inv2(const Mat *A) {
    Mat R;
    R.k = 2;
    uint32_t a = A->m[0][0], b = A->m[0][1], c = A->m[1][0], d = A->m[1][1];
    uint32_t det = (a * d + FIELD_P * FIELD_P - b * c) % FIELD_P;
    uint32_t idet = g_inv[det];
    R.m[0][0] = (uint16_t)((d * idet) % FIELD_P);
    R.m[0][1] = (uint16_t)(((FIELD_P - b) % FIELD_P * idet) % FIELD_P);
    R.m[1][0] = (uint16_t)(((FIELD_P - c) % FIELD_P * idet) % FIELD_P);
    R.m[1][1] = (uint16_t)((a * idet) % FIELD_P);
    return R;
}

static Mat encode_gl2(uint32_t val, uint32_t node_id, int child_idx) {
    uint16_t v_lo = (uint16_t)((val & 0xFFU) % FIELD_P);
    uint16_t v_hi = (uint16_t)((((val >> 8) & 0xFFU) + 1U) % FIELD_P);
    uint16_t salt = (uint16_t)(((node_id * 17U + (uint32_t)child_idx * 31U + 5U) % (FIELD_P - 1U)) + 1U);
    Mat U, L;
    U.k = 2; L.k = 2;
    U.m[0][0] = 1; U.m[0][1] = (uint16_t)((v_lo + salt) % FIELD_P);
    U.m[1][0] = 0; U.m[1][1] = 1;
    L.m[0][0] = 1; L.m[0][1] = 0;
    L.m[1][0] = v_hi; L.m[1][1] = 1;
    return mat_mul(&U, &L);
}

static void tape_mul_right(uint8_t *tape, size_t base_word, const Mat *M) {
    Mat R;
    R.k = M->k;
    for (int i = 0; i < R.k; ++i)
        for (int j = 0; j < R.k; ++j)
            R.m[i][j] = (uint16_t)(read_u32_le(tape, base_word + (size_t)(i * R.k + j)) % FIELD_P);
    Mat P = mat_mul(&R, M);
    for (int i = 0; i < P.k; ++i) {
        for (int j = 0; j < P.k; ++j) {
            size_t idx = base_word + (size_t)(i * P.k + j);
            uint32_t q = read_u32_le(tape, idx) / FIELD_P;
            write_u32_le(tape, idx, q * FIELD_P + (uint32_t)P.m[i][j]);
        }
    }
}

static void tape_xor_u16(uint8_t *tape, size_t slot, uint16_t val) {
    size_t off = (slot * 2U) % TAPE_BYTES;
    tape[off] ^= (uint8_t)(val & 0xFFU);
    tape[(off + 1U) % TAPE_BYTES] ^= (uint8_t)((val >> 8) & 0xFFU);
}

static uint32_t leaf_val(uint32_t node_id) {
    uint64_t st = 0x123456789ABCDEF0ULL ^ ((uint64_t)node_id * 0x9E3779B97F4A7C15ULL);
    return (uint32_t)(splitmix64_next(&st) & 0xFFFFU);
}

static uint32_t gate_m1(uint32_t node_id, uint32_t lv, uint32_t rv) {
    uint64_t st = ((uint64_t)node_id << 32) ^ ((uint64_t)lv << 16) ^ (uint64_t)rv ^ 0xA5A5A5A55A5A5A5AULL;
    return (uint32_t)(splitmix64_next(&st) & 0xFFFFU);
}

static uint32_t direct_m1(int depth, int h, uint32_t node_id) {
    if (depth == h) return leaf_val(node_id);
    uint32_t lv = direct_m1(depth + 1, h, node_id * 2U);
    uint32_t rv = direct_m1(depth + 1, h, node_id * 2U + 1U);
    return gate_m1(node_id, lv, rv);
}

static uint32_t cat_m1(uint8_t *tape, int depth, int h, uint32_t node_id, int skip_uncompute) {
    if (depth == h) return leaf_val(node_id);
    size_t reg_base = (size_t)depth * 4U;
    uint32_t lv = cat_m1(tape, depth + 1, h, node_id * 2U, skip_uncompute);
    Mat ML = encode_gl2(lv, node_id, 0);
    tape_mul_right(tape, reg_base, &ML);

    uint32_t rv = cat_m1(tape, depth + 1, h, node_id * 2U + 1U, skip_uncompute);
    Mat MR = encode_gl2(rv, node_id, 1);
    tape_mul_right(tape, reg_base, &MR);

    uint32_t out = gate_m1(node_id, lv, rv);

    if (!skip_uncompute) {
        uint32_t rv2 = cat_m1(tape, depth + 1, h, node_id * 2U + 1U, skip_uncompute);
        Mat MR2 = encode_gl2(rv2, node_id, 1);
        Mat MR_inv = mat_inv2(&MR2);
        tape_mul_right(tape, reg_base, &MR_inv);

        uint32_t lv2 = cat_m1(tape, depth + 1, h, node_id * 2U, skip_uncompute);
        Mat ML2 = encode_gl2(lv2, node_id, 0);
        Mat ML_inv = mat_inv2(&ML2);
        tape_mul_right(tape, reg_base, &ML_inv);
    }
    return out;
}

static uint32_t direct_m2(int depth, int h, uint32_t node_id) {
    if (depth == h) return leaf_val(node_id);
    uint32_t lv = direct_m2(depth + 1, h, node_id * 2U);
    if ((lv & 1U) == 0U) {
        return (lv ^ ((node_id * 37U + 11U) & 0xFFFFU)) & 0xFFFFU;
    }
    uint32_t rv = direct_m2(depth + 1, h, node_id * 2U + 1U);
    return ((lv & 0x3U) ^ rv ^ ((node_id * 53U + 7U) & 0xFFFFU)) & 0xFFFFU;
}

static uint32_t cat_m2(uint8_t *tape, int depth, int h, uint32_t node_id, int skip_uncompute) {
    if (depth == h) return leaf_val(node_id);
    uint32_t lv = cat_m2(tape, depth + 1, h, node_id * 2U, skip_uncompute);
    if ((lv & 1U) == 0U) {
        tape_xor_u16(tape, (size_t)depth, (uint16_t)lv);
        uint32_t out = (lv ^ ((node_id * 37U + 11U) & 0xFFFFU)) & 0xFFFFU;
        if (!skip_uncompute) tape_xor_u16(tape, (size_t)depth, (uint16_t)lv);
        return out;
    }
    uint16_t summary = (uint16_t)(lv & 0x3U);
    tape_xor_u16(tape, (size_t)depth, summary);
    uint32_t rv = cat_m2(tape, depth + 1, h, node_id * 2U + 1U, skip_uncompute);
    uint32_t out = ((uint32_t)summary ^ rv ^ ((node_id * 53U + 7U) & 0xFFFFU)) & 0xFFFFU;
    if (!skip_uncompute) tape_xor_u16(tape, (size_t)depth, summary);
    return out;
}

int main(int argc, char **argv) {
    int kill_corrupt_tape = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt_tape = 1;
        if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip_uncompute = 1;
    }

    init_field();
    uint8_t tape[TAPE_BYTES];
    init_tape(tape, 0x0123456789ABCDEFULL);

    char sha_before[65], sha_after_m1[65], sha_after_m2[65];
    sha256_hex(tape, TAPE_BYTES, sha_before);

    uint32_t ref_m1 = direct_m1(0, 4, 1U);
    uint32_t out_m1 = cat_m1(tape, 0, 4, 1U, kill_skip_uncompute);
    if (kill_corrupt_tape) {
        tape[2048] ^= 0x01U;
    }
    sha256_hex(tape, TAPE_BYTES, sha_after_m1);

    uint32_t ref_m2 = direct_m2(0, 6, 1U);
    uint32_t out_m2 = cat_m2(tape, 0, 6, 1U, kill_skip_uncompute);
    sha256_hex(tape, TAPE_BYTES, sha_after_m2);

    int m1_root_ok = (out_m1 == ref_m1) ? 1 : 0;
    int m2_root_ok = (out_m2 == ref_m2) ? 1 : 0;
    int m1_sha_ok = (strcmp(sha_before, sha_after_m1) == 0) ? 1 : 0;
    int m2_sha_ok = (strcmp(sha_before, sha_after_m2) == 0) ? 1 : 0;

    printf("{\n");
    printf("  \"pillar\": \"pillar3_noncomm_treeeval_sha256_verifier\",\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"kill_corrupt_tape\": %d,\n", kill_corrupt_tape);
    printf("  \"kill_skip_uncompute\": %d,\n", kill_skip_uncompute);
    printf("  \"sha256_before\": \"%s\",\n", sha_before);
    printf("  \"sha256_after_m1\": \"%s\",\n", sha_after_m1);
    printf("  \"sha256_after_m2\": \"%s\",\n", sha_after_m2);
    printf("  \"m1_root_ok\": %d,\n", m1_root_ok);
    printf("  \"m2_root_ok\": %d,\n", m2_root_ok);
    printf("  \"m1_sha_ok\": %d,\n", m1_sha_ok);
    printf("  \"m2_sha_ok\": %d\n", m2_sha_ok);
    printf("}\n");

    if (kill_corrupt_tape) {
        return (!m1_sha_ok || !m2_sha_ok) ? 2 : 1;
    }
    if (kill_skip_uncompute) {
        return (!m1_sha_ok || !m2_sha_ok) ? 3 : 1;
    }
    return (m1_root_ok && m2_root_ok && m1_sha_ok && m2_sha_ok) ? 0 : 1;
}
