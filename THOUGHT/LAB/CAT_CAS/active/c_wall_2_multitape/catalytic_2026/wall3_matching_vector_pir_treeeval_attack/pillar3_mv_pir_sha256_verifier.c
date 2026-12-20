/*
 * pillar3_mv_pir_sha256_verifier.c
 *
 * Independent FIPS 180-4 SHA-256 verifier of root evaluations and 100%
 * catalytic tape restoration for Z_6 MV-PIR TreeEval, with kill controls:
 *   --kill-root -> rc = 2
 *   --kill-tape -> rc = 3
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror -lm
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_BYTES 4096
#define MAX_B 8

/* FIPS 180-4 SHA-256 */
typedef struct {
    uint32_t h[8];
    uint64_t len;
    uint8_t buf[64];
    size_t buf_len;
} Sha256Ctx;

static const uint32_t K256[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->h[0] = 0x6a09e667U; ctx->h[1] = 0xbb67ae85U;
    ctx->h[2] = 0x3c6ef372U; ctx->h[3] = 0xa54ff53aU;
    ctx->h[4] = 0x510e527fU; ctx->h[5] = 0x9b05688cU;
    ctx->h[6] = 0x1f83d9abU; ctx->h[7] = 0x5be0cd19U;
    ctx->len = 0;
    ctx->buf_len = 0;
}

static void sha256_compress(Sha256Ctx *ctx, const uint8_t *blk) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[4*i] << 24) | ((uint32_t)blk[4*i+1] << 16) |
               ((uint32_t)blk[4*i+2] << 8) | (uint32_t)blk[4*i+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a = ctx->h[0], b = ctx->h[1], c = ctx->h[2], d = ctx->h[3];
    uint32_t e = ctx->h[4], f = ctx->h[5], g = ctx->h[6], h = ctx->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->h[0] += a; ctx->h[1] += b; ctx->h[2] += c; ctx->h[3] += d;
    ctx->h[4] += e; ctx->h[5] += f; ctx->h[6] += g; ctx->h[7] += h;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t n) {
    ctx->len += (uint64_t)n;
    for (size_t i = 0; i < n; i++) {
        ctx->buf[ctx->buf_len++] = data[i];
        if (ctx->buf_len == 64) {
            sha256_compress(ctx, ctx->buf);
            ctx->buf_len = 0;
        }
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t digest[32]) {
    uint64_t bits = ctx->len * 8U;
    uint8_t pad = 0x80;
    sha256_update(ctx, &pad, 1);
    uint8_t zero = 0x00;
    while (ctx->buf_len != 56) sha256_update(ctx, &zero, 1);
    uint8_t len_be[8];
    for (int i = 0; i < 8; i++) len_be[i] = (uint8_t)((bits >> (56 - 8*i)) & 0xFFU);
    sha256_update(ctx, len_be, 8);
    for (int i = 0; i < 8; i++) {
        digest[4*i]   = (uint8_t)((ctx->h[i] >> 24) & 0xFFU);
        digest[4*i+1] = (uint8_t)((ctx->h[i] >> 16) & 0xFFU);
        digest[4*i+2] = (uint8_t)((ctx->h[i] >> 8) & 0xFFU);
        digest[4*i+3] = (uint8_t)(ctx->h[i] & 0xFFU);
    }
}

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static void init_catalytic_tape(uint8_t *tape, uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&st);
        for (int j = 0; j < 8; j++) tape[i + j] = (uint8_t)((v >> (8 * j)) & 0xFFU);
    }
}

static int ncr_mod_p(int n, int r, int p) {
    if (r < 0) return 0;
    int res = 1;
    while (n > 0 || r > 0) {
        int ni = n % p, ri = r % p;
        if (ri > ni) return 0;
        int num = 1, den = 1;
        for (int i = 1; i <= ri; i++) { num = (num * (ni - ri + i)) % p; den = (den * i) % p; }
        int inv = 1;
        for (int i = 0; i < p - 2; i++) inv = (inv * den) % p;
        res = (res * num * inv) % p;
        n /= p; r /= p;
    }
    return res;
}

static int mv_poly_mod_p(int t, int w, int q, int p) {
    int k = q - 1, acc = 0;
    for (int r = 0; r <= k; r++) {
        int bc = ncr_mod_p(w + k - r, k - r, p);
        if (((k - r) & 1) != 0) bc = (p - bc) % p;
        acc = (acc + bc * ncr_mod_p(t, r, p)) % p;
    }
    return (1 - acc + p) % p;
}

static void gen_cw_code(uint32_t *code, int N, int n, int w) {
    uint32_t mask = (1U << w) - 1U;
    uint32_t limit = 1U << n;
    int count = 0;
    while (count < N && mask < limit) {
        code[count++] = mask;
        uint32_t c = mask & (~mask + 1U);
        uint32_t r = mask + c;
        mask = (((r ^ mask) >> 2) / c) | r;
    }
}

static const uint8_t W_POW[4][6] = {
    {1, 1, 1, 1, 1, 1},
    {1, 3, 2, 6, 4, 5},
    {1, 2, 4, 1, 2, 4},
    {1, 6, 1, 6, 1, 6}
};
static const uint8_t DEC_C[4] = {1, 1, 3, 3};

static uint8_t mv_pir_eval(int b, int N, const uint32_t *code, const uint8_t *p6_lut,
                           const uint8_t *table, int idx) {
    uint32_t xi = code[idx];
    uint32_t acc[4][MAX_B];
    memset(acc, 0, sizeof(acc));
    for (int j = 0; j < N; j++) {
        uint8_t val = table[j];
        if (!val) continue;
        uint8_t s = p6_lut[__builtin_popcount(xi & code[j])];
        for (int k = 0; k < b; k++) {
            if ((val >> k) & 1U) {
                acc[0][k] += 1;
                acc[1][k] += W_POW[1][s];
                acc[2][k] += W_POW[2][s];
                acc[3][k] += W_POW[3][s];
            }
        }
    }
    uint8_t out = 0;
    for (int k = 0; k < b; k++) {
        uint32_t res = 0;
        for (int t = 0; t < 4; t++) res += (uint32_t)DEC_C[t] * (acc[t][k] % 7U);
        if ((res % 7U) & 1U) out |= (uint8_t)(1U << k);
    }
    return out;
}

static uint8_t eval_ref(int h, int b, int n_int, const uint8_t *leaves, uint8_t *const *tables,
                        int node, int depth) {
    if (depth == h) return leaves[node - n_int];
    uint8_t l = eval_ref(h, b, n_int, leaves, tables, 2*node+1, depth+1);
    uint8_t r = eval_ref(h, b, n_int, leaves, tables, 2*node+2, depth+1);
    return tables[node][((int)l << b) | (int)r];
}

static void eval_cat(int h, int b, int N, const uint32_t *code, const uint8_t *p6_lut,
                     int n_int, const uint8_t *leaves, uint8_t *const *tables,
                     uint8_t *tape, int node, int depth, int slot) {
    if (depth == h) {
        tape[slot % TAPE_BYTES] ^= leaves[node - n_int];
        return;
    }
    int sl = slot + 1, sr = slot + 2;
    uint8_t mask = (uint8_t)((1U << b) - 1U);
    uint8_t ol = tape[sl % TAPE_BYTES];
    uint8_t or_ = tape[sr % TAPE_BYTES];
    eval_cat(h, b, N, code, p6_lut, n_int, leaves, tables, tape, 2*node+1, depth+1, sl);
    uint8_t vl = (uint8_t)((tape[sl % TAPE_BYTES] ^ ol) & mask);
    eval_cat(h, b, N, code, p6_lut, n_int, leaves, tables, tape, 2*node+2, depth+1, sr);
    uint8_t vr = (uint8_t)((tape[sr % TAPE_BYTES] ^ or_) & mask);
    uint8_t out = mv_pir_eval(b, N, code, p6_lut, tables[node], ((int)vl << b) | (int)vr);
    tape[slot % TAPE_BYTES] ^= out;
    eval_cat(h, b, N, code, p6_lut, n_int, leaves, tables, tape, 2*node+2, depth+1, sr);
    eval_cat(h, b, N, code, p6_lut, n_int, leaves, tables, tape, 2*node+1, depth+1, sl);
}

int main(int argc, char **argv) {
    int kill_root = 0, kill_tape = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-root") == 0) kill_root = 1;
        else if (strcmp(argv[i], "--kill-tape") == 0) kill_tape = 1;
    }

    uint8_t tape_init[TAPE_BYTES], tape_work[TAPE_BYTES];
    init_catalytic_tape(tape_init, UINT64_C(0x20261218C0DE0001));

    Sha256Ctx sha;
    sha256_init(&sha);
    sha256_update(&sha, tape_init, TAPE_BYTES);

    const int bs[3] = {4, 6, 8};
    const int hs[5] = {2, 3, 4, 5, 6};
    int root_ok = 0, tape_ok = 0, total = 0;

    for (int bi = 0; bi < 3; bi++) {
        int b = bs[bi];
        int N = 1 << (2 * b);
        int n = (b == 4) ? 11 : ((b == 6) ? 15 : 19);
        int w = (b == 4) ? 5  : ((b == 6) ? 7  : 9);
        int q1 = (b == 4) ? 2 : 4;
        int q2 = 3;
        uint32_t *code = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
        gen_cw_code(code, N, n, w);
        uint8_t p6_lut[32];
        for (int t = 0; t <= w; t++) {
            p6_lut[t] = (uint8_t)((3 * mv_poly_mod_p(t, w, q1, 2) + 4 * mv_poly_mod_p(t, w, q2, 3)) % 6);
        }

        for (int hi = 0; hi < 5; hi++) {
            int h = hs[hi];
            int n_leaves = 1 << h, n_int = (1 << h) - 1;
            uint64_t st = UINT64_C(0x13579BDF2468ACE0) + (uint64_t)(b * 100 + h);
            uint8_t mask = (uint8_t)((1U << b) - 1U);
            uint8_t *leaves = (uint8_t *)malloc((size_t)n_leaves);
            for (int i = 0; i < n_leaves; i++) leaves[i] = (uint8_t)(splitmix64_next(&st) & mask);
            uint8_t **tables = (uint8_t **)malloc((size_t)n_int * sizeof(uint8_t *));
            for (int u = 0; u < n_int; u++) {
                tables[u] = (uint8_t *)malloc((size_t)N);
                for (int j = 0; j < N; j++) tables[u][j] = (uint8_t)(splitmix64_next(&st) & mask);
            }

            uint8_t ref = eval_ref(h, b, n_int, leaves, tables, 0, 0);
            memcpy(tape_work, tape_init, TAPE_BYTES);
            uint8_t old0 = tape_work[0];
            eval_cat(h, b, N, code, p6_lut, n_int, leaves, tables, tape_work, 0, 0, 0);
            uint8_t cat = (uint8_t)((tape_work[0] ^ old0) & mask);
            tape_work[0] ^= cat;

            if (kill_root && total == 0) cat ^= 1U;
            if (kill_tape && total == 0) tape_work[TAPE_BYTES - 1] ^= 1U;

            int r_ok = (cat == ref) ? 1 : 0;
            int t_ok = (memcmp(tape_work, tape_init, TAPE_BYTES) == 0) ? 1 : 0;
            root_ok += r_ok;
            tape_ok += t_ok;
            total++;

            uint8_t rec[4] = {(uint8_t)b, (uint8_t)h, cat, (uint8_t)t_ok};
            sha256_update(&sha, rec, 4);

            free(leaves);
            for (int u = 0; u < n_int; u++) free(tables[u]);
            free(tables);
        }
        free(code);
    }

    uint8_t digest[32];
    sha256_final(&sha, digest);
    char hex[65];
    for (int i = 0; i < 32; i++) sprintf(hex + 2*i, "%02x", digest[i]);
    hex[64] = '\0';

    int rc = 0;
    if (root_ok != total) rc = 2;
    else if (tape_ok != total) rc = 3;

    printf("{\n");
    printf("  \"pillar\": \"pillar3_mv_pir_sha256_verifier\",\n");
    printf("  \"mode\": \"%s\",\n", kill_root ? "kill_root" : (kill_tape ? "kill_tape" : "nominal"));
    printf("  \"total_instances\": %d,\n", total);
    printf("  \"root_matches\": %d,\n", root_ok);
    printf("  \"tape_restored\": %d,\n", tape_ok);
    printf("  \"sha256_digest\": \"%s\",\n", hex);
    printf("  \"exit_code\": %d\n", rc);
    printf("}\n");
    return rc;
}
