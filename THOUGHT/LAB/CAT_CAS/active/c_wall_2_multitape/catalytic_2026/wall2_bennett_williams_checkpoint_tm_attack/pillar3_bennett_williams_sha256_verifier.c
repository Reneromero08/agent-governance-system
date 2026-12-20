/*
 * Pillar 3: Independent Bit-Exact FIPS 180-4 SHA-256 Verifier
 * for Bennett-Williams Checkpoint TM Attack, with Kill Controls.
 *
 * Verifies:
 *   1. Exact final TM tape state across both families and T = 64..1024
 *   2. 100% reversible scratch pool restoration (all zero bits)
 *   3. 100% catalytic SplitMix64 tape restoration (4,096 bytes)
 *
 * Kill controls:
 *   --kill-state : corrupts 1 bit of final TM tape state -> exits rc=2
 *   --kill-tape  : corrupts 1 bit of restored catalytic tape -> exits rc=3
 *
 * Research-Gate: diagnostic research audit only
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TAPE_BYTES 64
#define CAT_TAPE_BYTES 4096
#define MAX_PEBBLES    128
#define MAX_K          4
#define NUM_T          5

static const int T_VALUES[NUM_T] = {64, 128, 256, 512, 1024};

/* ---------- Standalone FIPS 180-4 SHA-256 ---------- */

static const uint32_t SHA256_K[64] = {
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

typedef struct {
    uint32_t h[8];
    uint64_t bitlen;
    uint8_t buf[64];
    size_t buflen;
} sha256_ctx_t;

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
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
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->h[0] += a; ctx->h[1] += b; ctx->h[2] += c; ctx->h[3] += d;
    ctx->h[4] += e; ctx->h[5] += f; ctx->h[6] += g; ctx->h[7] += h;
}

static void sha256_init(sha256_ctx_t *ctx) {
    ctx->h[0] = 0x6a09e667U; ctx->h[1] = 0xbb67ae85U;
    ctx->h[2] = 0x3c6ef372U; ctx->h[3] = 0xa54ff53aU;
    ctx->h[4] = 0x510e527fU; ctx->h[5] = 0x9b05688cU;
    ctx->h[6] = 0x1f83d9abU; ctx->h[7] = 0x5be0cd19U;
    ctx->bitlen = 0;
    ctx->buflen = 0;
}

static void sha256_update(sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->buf[ctx->buflen++] = data[i];
        if (ctx->buflen == 64) {
            sha256_transform(ctx, ctx->buf);
            ctx->bitlen += 512;
            ctx->buflen = 0;
        }
    }
}

static void sha256_final(sha256_ctx_t *ctx, uint8_t out[32]) {
    ctx->bitlen += (uint64_t)ctx->buflen * 8ULL;
    ctx->buf[ctx->buflen++] = 0x80U;
    if (ctx->buflen > 56) {
        while (ctx->buflen < 64) ctx->buf[ctx->buflen++] = 0;
        sha256_transform(ctx, ctx->buf);
        ctx->buflen = 0;
    }
    while (ctx->buflen < 56) ctx->buf[ctx->buflen++] = 0;
    for (int i = 7; i >= 0; i--) {
        ctx->buf[ctx->buflen++] = (uint8_t)((ctx->bitlen >> (i * 8)) & 0xFFU);
    }
    sha256_transform(ctx, ctx->buf);
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)((ctx->h[i] >> 24) & 0xFFU);
        out[i * 4 + 1] = (uint8_t)((ctx->h[i] >> 16) & 0xFFU);
        out[i * 4 + 2] = (uint8_t)((ctx->h[i] >> 8) & 0xFFU);
        out[i * 4 + 3] = (uint8_t)(ctx->h[i] & 0xFFU);
    }
}

static void bytes_to_hex(const uint8_t *in, size_t len, char *out) {
    static const char HEX[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        out[i * 2]     = HEX[(in[i] >> 4) & 0x0FU];
        out[i * 2 + 1] = HEX[in[i] & 0x0FU];
    }
    out[len * 2] = '\0';
}

/* ---------- TM & Bennett k-Pebbling ---------- */

typedef enum {
    FAM_STRUCTURED_SORTER = 0,
    FAM_ADVERSARIAL_FEISTEL = 1
} tm_family_t;

typedef struct {
    uint8_t tape[MAX_TAPE_BYTES];
    uint16_t len;
    uint16_t head;
    uint16_t state;
    uint64_t step;
} tm_cfg_t;

static uint64_t splitmix64_next(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint16_t active_tape_len(int T) {
    int n = (int)ceil(sqrt((double)T));
    if (n < 8) n = 8;
    if (n & 1) n++;
    if (n > MAX_TAPE_BYTES) n = MAX_TAPE_BYTES;
    return (uint16_t)n;
}

static void init_cat_tape(uint8_t *cat, uint64_t seed) {
    uint64_t s = seed;
    for (int i = 0; i < CAT_TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&s);
        for (int b = 0; b < 8 && (i + b) < CAT_TAPE_BYTES; b++) {
            cat[i + b] = (uint8_t)((v >> (8 * b)) & 0xFFU);
        }
    }
}

static uint8_t feistel_round_fn(uint8_t x, uint16_t state, uint64_t step, int r) {
    uint64_t k = 0x517cc1b727220a95ULL;
    k ^= (uint64_t)x * 0x9e3779b97f4a7c15ULL;
    k ^= ((uint64_t)state << 17) ^ ((step + (uint64_t)r) * 0xbf58476d1ce4e5b9ULL);
    k = (k ^ (k >> 30)) * 0x94d049bb133111ebULL;
    k ^= (k >> 27);
    return (uint8_t)(k & 0xFFU);
}

static void init_tm_cfg(tm_cfg_t *cfg, tm_family_t fam, int T) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->len = active_tape_len(T);
    cfg->head = 0;
    cfg->step = 0;
    if (fam == FAM_STRUCTURED_SORTER) {
        cfg->state = 0x00A1U;
        for (uint16_t i = 0; i < cfg->len; i++) {
            cfg->tape[i] = (uint8_t)(((cfg->len - i) * 3U) & 0x0FU);
        }
    } else {
        uint64_t s = 0xC0FFEE20261218ULL ^ (uint64_t)T * 0x9e3779b97f4a7c15ULL;
        cfg->state = (uint16_t)(splitmix64_next(&s) & 0xFFFFU);
        for (uint16_t i = 0; i < cfg->len; i++) {
            cfg->tape[i] = (uint8_t)(splitmix64_next(&s) & 0xFFU);
        }
    }
}

static void tm_step(tm_cfg_t *cfg, tm_family_t fam) {
    uint16_t len = cfg->len;
    if (fam == FAM_STRUCTURED_SORTER) {
        uint16_t i = cfg->head;
        uint16_t j = (uint16_t)((i + 1U) % len);
        if (i + 1U < len && cfg->tape[i] > cfg->tape[j]) {
            uint8_t tmp = cfg->tape[i];
            cfg->tape[i] = cfg->tape[j];
            cfg->tape[j] = tmp;
            cfg->state = (uint16_t)((cfg->state + 1U) & 0x0FFFU);
        } else {
            cfg->state = (uint16_t)((cfg->state ^ 0x0001U) & 0x0FFFU);
        }
        cfg->head = (uint16_t)((i + 1U) % len);
    } else {
        uint16_t half = (uint16_t)(len / 2U);
        uint16_t l = cfg->head;
        uint16_t r = (uint16_t)((l + half) % len);
        uint8_t a = cfg->tape[l];
        uint8_t b = cfg->tape[r];
        uint8_t f = 0;
        for (int rnd = 0; rnd < 4; rnd++) {
            f = feistel_round_fn(b, cfg->state, cfg->step, rnd);
            uint8_t na = b;
            uint8_t nb = (uint8_t)(a ^ f);
            a = na;
            b = nb;
        }
        cfg->tape[l] = a;
        cfg->tape[r] = b;
        cfg->state = (uint16_t)(((cfg->state << 5) | (cfg->state >> 11)) ^
                                ((uint16_t)a << 8) ^ (uint16_t)b);
        cfg->head = (uint16_t)((l + 1U + (f & 3U)) % len);
    }
    cfg->step++;
}

static void cfg_xor_into(tm_cfg_t *dst, const tm_cfg_t *src) {
    for (uint16_t i = 0; i < MAX_TAPE_BYTES; i++) dst->tape[i] ^= src->tape[i];
    dst->len ^= src->len;
    dst->head ^= src->head;
    dst->state ^= src->state;
    dst->step ^= src->step;
}

static int cfg_is_zero(const tm_cfg_t *c) {
    if (c->len != 0 || c->head != 0 || c->state != 0 || c->step != 0) return 0;
    for (uint16_t i = 0; i < MAX_TAPE_BYTES; i++) {
        if (c->tape[i] != 0) return 0;
    }
    return 1;
}

static void cat_xor_cfg(uint8_t *cat, int slot, const tm_cfg_t *c) {
    int base = (slot * 72) % (CAT_TAPE_BYTES - 72);
    for (int i = 0; i < MAX_TAPE_BYTES; i++) cat[base + i] ^= c->tape[i];
    cat[base + 64] ^= (uint8_t)(c->len & 0xFFU);
    cat[base + 65] ^= (uint8_t)((c->len >> 8) & 0xFFU);
    cat[base + 66] ^= (uint8_t)(c->head & 0xFFU);
    cat[base + 67] ^= (uint8_t)((c->head >> 8) & 0xFFU);
    cat[base + 68] ^= (uint8_t)(c->state & 0xFFU);
    cat[base + 69] ^= (uint8_t)((c->state >> 8) & 0xFFU);
    cat[base + 70] ^= (uint8_t)(c->step & 0xFFU);
    cat[base + 71] ^= (uint8_t)((c->step >> 8) & 0xFFU);
}

typedef struct {
    tm_cfg_t pool[MAX_PEBBLES];
    int used;
    uint8_t *cat_tape;
    tm_family_t fam;
    int max_k;
} bennett_ctx_t;

static void bennett_compute_xor(bennett_ctx_t *ctx,
                                const tm_cfg_t *in_cfg,
                                tm_cfg_t *out_cfg,
                                int t_len) {
    if (t_len <= 1) {
        tm_cfg_t tmp = *in_cfg;
        for (int s = 0; s < t_len; s++) tm_step(&tmp, ctx->fam);
        cfg_xor_into(out_cfg, &tmp);
        return;
    }
    int k = (t_len < ctx->max_k) ? t_len : ctx->max_k;
    int seg[MAX_K] = {0};
    int base = t_len / k, rem = t_len % k;
    for (int i = 0; i < k; i++) seg[i] = base + (i < rem ? 1 : 0);

    int n_mid = k - 1;
    int mid_idx[MAX_K];
    for (int i = 0; i < n_mid; i++) mid_idx[i] = ctx->used++;

    const tm_cfg_t *cur = in_cfg;
    for (int i = 0; i < n_mid; i++) {
        bennett_compute_xor(ctx, cur, &ctx->pool[mid_idx[i]], seg[i]);
        cat_xor_cfg(ctx->cat_tape, mid_idx[i], &ctx->pool[mid_idx[i]]);
        cur = &ctx->pool[mid_idx[i]];
    }
    bennett_compute_xor(ctx, cur, out_cfg, seg[k - 1]);
    for (int i = n_mid - 1; i >= 0; i--) {
        const tm_cfg_t *prev = (i == 0) ? in_cfg : &ctx->pool[mid_idx[i - 1]];
        cat_xor_cfg(ctx->cat_tape, mid_idx[i], &ctx->pool[mid_idx[i]]);
        bennett_compute_xor(ctx, prev, &ctx->pool[mid_idx[i]], seg[i]);
    }
    ctx->used -= n_mid;
}

static void hash_cfg(sha256_ctx_t *h, const tm_cfg_t *c) {
    sha256_update(h, c->tape, c->len);
    uint8_t meta[12];
    meta[0] = (uint8_t)(c->len & 0xFFU);
    meta[1] = (uint8_t)((c->len >> 8) & 0xFFU);
    meta[2] = (uint8_t)(c->head & 0xFFU);
    meta[3] = (uint8_t)((c->head >> 8) & 0xFFU);
    meta[4] = (uint8_t)(c->state & 0xFFU);
    meta[5] = (uint8_t)((c->state >> 8) & 0xFFU);
    for (int i = 0; i < 6; i++) meta[6 + i] = (uint8_t)((c->step >> (8 * i)) & 0xFFU);
    sha256_update(h, meta, sizeof(meta));
}

int main(int argc, char **argv) {
    int kill_state = 0;
    int kill_tape = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-state") == 0) kill_state = 1;
        else if (strcmp(argv[i], "--kill-tape") == 0) kill_tape = 1;
    }

    uint8_t *cat_init = (uint8_t *)malloc(CAT_TAPE_BYTES);
    uint8_t *cat_work = (uint8_t *)malloc(CAT_TAPE_BYTES);
    if (!cat_init || !cat_work) {
        free(cat_init);
        free(cat_work);
        return 1;
    }
    init_cat_tape(cat_init, 0x20261218CAFEBABEULL);

    uint8_t cat_init_digest[32], cat_work_digest[32];
    sha256_ctx_t sc;
    sha256_init(&sc);
    sha256_update(&sc, cat_init, CAT_TAPE_BYTES);
    sha256_final(&sc, cat_init_digest);

    sha256_ctx_t ref_all, sim_all;
    sha256_init(&ref_all);
    sha256_init(&sim_all);

    int scratch_all_ok = 1;
    int cat_all_ok = 1;
    int states_all_ok = 1;

    for (int fi = 0; fi < 2; fi++) {
        tm_family_t fam = (fi == 0) ? FAM_STRUCTURED_SORTER : FAM_ADVERSARIAL_FEISTEL;
        for (int ti = 0; ti < NUM_T; ti++) {
            int T = T_VALUES[ti];
            tm_cfg_t init_cfg, ref_cfg, sim_cfg;
            init_tm_cfg(&init_cfg, fam, T);
            ref_cfg = init_cfg;
            for (int s = 0; s < T; s++) tm_step(&ref_cfg, fam);

            memset(&sim_cfg, 0, sizeof(sim_cfg));
            memcpy(cat_work, cat_init, CAT_TAPE_BYTES);
            bennett_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.cat_tape = cat_work;
            ctx.fam = fam;
            ctx.max_k = 3;
            bennett_compute_xor(&ctx, &init_cfg, &sim_cfg, T);

            if (kill_state && fi == 1 && ti == NUM_T - 1) {
                sim_cfg.tape[0] ^= 0x01U;
            }
            if (kill_tape && fi == 1 && ti == NUM_T - 1) {
                cat_work[17] ^= 0x01U;
            }

            for (int p = 0; p < MAX_PEBBLES; p++) {
                if (!cfg_is_zero(&ctx.pool[p])) scratch_all_ok = 0;
            }
            sha256_init(&sc);
            sha256_update(&sc, cat_work, CAT_TAPE_BYTES);
            sha256_final(&sc, cat_work_digest);
            if (memcmp(cat_work_digest, cat_init_digest, 32) != 0) cat_all_ok = 0;

            if (sim_cfg.len != ref_cfg.len ||
                sim_cfg.head != ref_cfg.head ||
                sim_cfg.state != ref_cfg.state ||
                sim_cfg.step != ref_cfg.step ||
                memcmp(sim_cfg.tape, ref_cfg.tape, ref_cfg.len) != 0) {
                states_all_ok = 0;
            }

            hash_cfg(&ref_all, &ref_cfg);
            hash_cfg(&sim_all, &sim_cfg);
        }
    }

    uint8_t ref_digest[32], sim_digest[32];
    sha256_final(&ref_all, ref_digest);
    sha256_final(&sim_all, sim_digest);
    if (memcmp(ref_digest, sim_digest, 32) != 0) states_all_ok = 0;

    char ref_hex[65], sim_hex[65], cat_hex[65];
    bytes_to_hex(ref_digest, 32, ref_hex);
    bytes_to_hex(sim_digest, 32, sim_hex);
    bytes_to_hex(cat_init_digest, 32, cat_hex);

    int rc = 0;
    if (!states_all_ok) rc = 2;
    else if (!cat_all_ok || !scratch_all_ok) rc = 3;

    printf("{\n");
    printf("  \"pillar\": \"pillar3_bennett_williams_sha256_verifier\",\n");
    printf("  \"fips_180_4_sha256\": \"%s\",\n", sim_hex);
    printf("  \"ref_sha256\": \"%s\",\n", ref_hex);
    printf("  \"cat_tape_sha256\": \"%s\",\n", cat_hex);
    printf("  \"states_verified\": %s,\n", states_all_ok ? "true" : "false");
    printf("  \"scratch_restored\": %s,\n", scratch_all_ok ? "true" : "false");
    printf("  \"cat_tape_restored\": %s,\n", cat_all_ok ? "true" : "false");
    printf("  \"exit_code\": %d\n", rc);
    printf("}\n");

    free(cat_init);
    free(cat_work);
    return rc;
}
