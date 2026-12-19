#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_BYTES 4096

/* Minimal FIPS 180-4 SHA-256 implementation (pure C99) */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} sha256_ctx_t;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t *data) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)data[i * 4] << 24)
             | ((uint32_t)data[i * 4 + 1] << 16)
             | ((uint32_t)data[i * 4 + 2] << 8)
             | ((uint32_t)data[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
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

    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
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
    ctx->datalen = 0u;
    ctx->bitlen = 0u;
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64u) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512u;
            ctx->datalen = 0u;
        }
    }
}

static void sha256_final(sha256_ctx_t *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    if (ctx->datalen < 56u) {
        ctx->data[i++] = 0x80u;
        while (i < 56u) ctx->data[i++] = 0x00u;
    } else {
        ctx->data[i++] = 0x80u;
        while (i < 64u) ctx->data[i++] = 0x00u;
        sha256_transform(ctx, ctx->data);
        memset(ctx->data, 0, 56u);
    }

    ctx->bitlen += (uint64_t)ctx->datalen * 8u;
    for (int j = 0; j < 8; j++) {
        ctx->data[63 - j] = (uint8_t)((ctx->bitlen >> (8 * j)) & 0xFFu);
    }
    sha256_transform(ctx, ctx->data);

    for (int j = 0; j < 4; j++) {
        for (int k = 0; k < 8; k++) {
            hash[k * 4 + j] = (uint8_t)((ctx->state[k] >> (24 - j * 8)) & 0xFFu);
        }
    }
}

static void sha256_hex(const uint8_t *data, size_t len, char out[65]) {
    sha256_ctx_t ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[i * 2] = hex[(digest[i] >> 4) & 0x0Fu];
        out[i * 2 + 1] = hex[digest[i] & 0x0Fu];
    }
    out[64] = '\0';
}

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init_tape(uint8_t *tape, uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&st);
        for (int j = 0; j < 8; j++) {
            tape[i + j] = (uint8_t)((v >> (8 * j)) & 0xFFu);
        }
    }
}

static uint32_t ro_gate(uint64_t seed, int node_id, uint32_t x, uint32_t y, int b) {
    uint64_t st = seed
        ^ ((uint64_t)(uint32_t)node_id * 0xD1B54A32D192ED03ULL)
        ^ ((uint64_t)x * 0x9E3779B97F4A7C15ULL)
        ^ ((uint64_t)y * 0xBF58476D1CE4E5B9ULL);
    uint64_t h = splitmix64_next(&st);
    h ^= splitmix64_next(&st);
    return (uint32_t)(h & ((1u << b) - 1u));
}

static uint32_t leaf_val(uint64_t seed, int leaf_id, int b) {
    uint64_t st = seed ^ ((uint64_t)(uint32_t)leaf_id * 0x94D049BB133111EBULL) ^ 0xA5A5A5A5A5A5A5A5ULL;
    return (uint32_t)(splitmix64_next(&st) & ((1u << b) - 1u));
}

static uint32_t eval_direct(uint64_t seed, int level, int node_id, int b) {
    if (level == 0) return leaf_val(seed, node_id, b);
    uint32_t l = eval_direct(seed, level - 1, node_id * 2 + 1, b);
    uint32_t r = eval_direct(seed, level - 1, node_id * 2 + 2, b);
    return ro_gate(seed, node_id, l, r, b);
}

static void eval_multiplex_cat(uint64_t seed, int level, int node_id, int b, int slot, uint32_t *tape_slots) {
    uint32_t mask = (1u << b) - 1u;
    if (level == 0) {
        tape_slots[slot] = (tape_slots[slot] ^ leaf_val(seed, node_id, b)) & 0xFFFFu;
        return;
    }
    int s0 = slot + 1;
    int s1 = slot + 2;
    uint32_t orig0 = tape_slots[s0];
    uint32_t orig1 = tape_slots[s1];

    eval_multiplex_cat(seed, level - 1, node_id * 2 + 1, b, s0, tape_slots);
    eval_multiplex_cat(seed, level - 1, node_id * 2 + 2, b, s1, tape_slots);

    uint32_t v0 = (tape_slots[s0] ^ orig0) & mask;
    uint32_t v1 = (tape_slots[s1] ^ orig1) & mask;
    tape_slots[slot] = (tape_slots[slot] ^ ro_gate(seed, node_id, v0, v1, b)) & 0xFFFFu;

    eval_multiplex_cat(seed, level - 1, node_id * 2 + 2, b, s1, tape_slots);
    eval_multiplex_cat(seed, level - 1, node_id * 2 + 1, b, s0, tape_slots);
}

int main(int argc, char **argv) {
    int kill_root = 0;
    int kill_tape = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-root") == 0) kill_root = 1;
        if (strcmp(argv[i], "--kill-tape") == 0) kill_tape = 1;
    }

    const uint64_t seed = 0x57414C4C334D5558ULL;
    const int h = 6;
    const int b = 16;

    uint8_t tape_before[TAPE_BYTES];
    uint8_t tape_after[TAPE_BYTES];
    init_tape(tape_before, seed);
    memcpy(tape_after, tape_before, TAPE_BYTES);

    uint32_t tape_slots[64];
    for (int s = 0; s < 64; s++) {
        tape_slots[s] = (uint32_t)tape_after[2 * s] | ((uint32_t)tape_after[2 * s + 1] << 8);
    }
    uint32_t orig_target = tape_slots[0];

    uint32_t root_ref = eval_direct(seed, h, 0, b);
    eval_multiplex_cat(seed, h, 0, b, 0, tape_slots);
    uint32_t root_cat = (tape_slots[0] ^ orig_target) & ((1u << b) - 1u);

    /* Restore root slot */
    tape_slots[0] = orig_target;
    for (int s = 0; s < 64; s++) {
        tape_after[2 * s] = (uint8_t)(tape_slots[s] & 0xFFu);
        tape_after[2 * s + 1] = (uint8_t)((tape_slots[s] >> 8) & 0xFFu);
    }

    if (kill_root) {
        root_cat ^= 1u;
    }
    if (kill_tape) {
        tape_after[2048] ^= 0x01u;
    }

    char sha_before[65];
    char sha_after[65];
    sha256_hex(tape_before, TAPE_BYTES, sha_before);
    sha256_hex(tape_after, TAPE_BYTES, sha_after);

    int root_ok = (root_cat == root_ref) ? 1 : 0;
    int tape_ok = (strcmp(sha_before, sha_after) == 0) ? 1 : 0;

    printf("{\n");
    printf("  \"pillar\": \"pillar3_multiplex_treeeval_sha256_verifier\",\n");
    printf("  \"h\": %d,\n", h);
    printf("  \"b\": %d,\n", b);
    printf("  \"root_ref\": %u,\n", root_ref);
    printf("  \"root_cat\": %u,\n", root_cat);
    printf("  \"root_ok\": %s,\n", root_ok ? "true" : "false");
    printf("  \"sha256_tape_before\": \"%s\",\n", sha_before);
    printf("  \"sha256_tape_after\": \"%s\",\n", sha_after);
    printf("  \"tape_ok\": %s,\n", tape_ok ? "true" : "false");
    printf("  \"kill_root\": %s,\n", kill_root ? "true" : "false");
    printf("  \"kill_tape\": %s\n", kill_tape ? "true" : "false");
    printf("}\n");

    if (!root_ok) return 2;
    if (!tape_ok) return 3;
    return 0;
}
