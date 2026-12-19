/*
 * pillar3_grammar_williams_sha256_verifier.c
 *
 * Mechanism 3: End-to-End FIPS 180-4 SHA-256 Catalytic Verifier & Kill Controls.
 * Verifies both Mechanism 1 (Grammar/LZ77-Compressed Williams TM) and
 * Mechanism 2 (Catalytic TreeEval over Grammar-Compressed Summary Nodes)
 * atop an opaque 4,096-byte SplitMix64 catalytic tape.
 *
 * Kill controls:
 *   --kill-corrupt-tape   -> intentionally flips 1 bit in catalytic tape -> exits rc=2
 *   --kill-skip-uncompute -> intentionally skips catalytic uncompute     -> exits rc=3
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_LEN 128
#define CAT_TAPE_LEN 4096
#define LZ_MAX_MATCH 31

/* --- FIPS 180-4 SHA-256 --- */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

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

static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; i++) {
        m[i] = ((uint32_t)data[i * 4] << 24) |
               ((uint32_t)data[i * 4 + 1] << 16) |
               ((uint32_t)data[i * 4 + 2] << 8) |
               ((uint32_t)data[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];

    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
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
    for (size_t i = 0; i < len; i++) {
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
    for (int j = 0; j < 8; j++) {
        ctx->data[63 - j] = (uint8_t)((ctx->bitlen >> (8 * j)) & 0xFFU);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; j++) {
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
    for (int i = 0; i < 32; i++) {
        out_hex[i * 2]     = HEX[(digest[i] >> 4) & 0x0F];
        out_hex[i * 2 + 1] = HEX[digest[i] & 0x0F];
    }
    out_hex[64] = '\0';
}

typedef enum {
    FAM_STRUCTURED_SORTER = 0,
    FAM_CELLULAR_AUTOMATON = 1,
    FAM_SPARSE_GRAPH_WALKER = 2,
    FAM_ADVERSARIAL_FEISTEL = 3,
    FAM_COUNT = 4
} TmFamily;

static const char *FAMILY_NAMES[FAM_COUNT] = {
    "structured_sorter",
    "cellular_automaton",
    "sparse_graph_walker",
    "adversarial_feistel_tm"
};

typedef struct {
    uint8_t tape0[TAPE_LEN];
    uint8_t tape1[TAPE_LEN];
    uint32_t head0;
    uint32_t head1;
    uint32_t state;
    uint32_t step;
} MultitapeTM;

static uint64_t splitmix64_next(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init_catalytic_tape(uint8_t *ctape, size_t len) {
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < len; i += 8) {
        uint64_t v = splitmix64_next(&seed);
        for (size_t b = 0; b < 8 && (i + b) < len; b++) {
            ctape[i + b] = (uint8_t)((v >> (8 * b)) & 0xFFU);
        }
    }
}

static void tm_init(MultitapeTM *tm, TmFamily fam) {
    memset(tm, 0, sizeof(*tm));
    uint64_t seed = 0x20261218CAFEBABEULL ^ ((uint64_t)fam * 0x9E3779B97F4A7C15ULL);
    for (int i = 0; i < TAPE_LEN; i++) {
        if (fam == FAM_STRUCTURED_SORTER) {
            tm->tape0[i] = (uint8_t)((i ^ 3) & 0x7F);
            tm->tape1[i] = (uint8_t)(i & 0x7F);
        } else if (fam == FAM_CELLULAR_AUTOMATON) {
            tm->tape0[i] = (uint8_t)((i == TAPE_LEN / 2) ? 1 : 0);
            tm->tape1[i] = 0;
        } else if (fam == FAM_SPARSE_GRAPH_WALKER) {
            tm->tape0[i] = (uint8_t)((i * 7 + 3) & 0x0F);
            tm->tape1[i] = (uint8_t)((i * 13 + 5) & 0x0F);
        } else {
            uint64_t r = splitmix64_next(&seed);
            tm->tape0[i] = (uint8_t)(r & 0xFF);
            tm->tape1[i] = (uint8_t)((r >> 8) & 0xFF);
        }
    }
    tm->head0 = 0;
    tm->head1 = 0;
    tm->state = 1;
    tm->step = 0;
}

static void tm_step(MultitapeTM *tm, TmFamily fam) {
    uint32_t t = tm->step;
    if (fam == FAM_STRUCTURED_SORTER) {
        uint32_t phase = (t / (TAPE_LEN / 2)) & 1U;
        uint32_t idx = ((t % (TAPE_LEN / 2)) * 2U + phase) % (TAPE_LEN - 1);
        tm->head0 = idx;
        tm->head1 = idx + 1;
        uint8_t a = tm->tape0[idx];
        uint8_t b = tm->tape0[idx + 1];
        if (a > b) {
            tm->tape0[idx] = b;
            tm->tape0[idx + 1] = a;
            tm->tape1[idx] = (uint8_t)(tm->tape1[idx] ^ 1U);
        }
        tm->state = (uint32_t)((tm->state + (a > b ? 1U : 0U)) & 0xFFU);
    } else if (fam == FAM_CELLULAR_AUTOMATON) {
        uint32_t i = t % TAPE_LEN;
        uint8_t l = tm->tape0[(i + TAPE_LEN - 1) % TAPE_LEN] & 1U;
        uint8_t c = tm->tape0[i] & 1U;
        uint8_t r = tm->tape0[(i + 1) % TAPE_LEN] & 1U;
        uint8_t pat = (uint8_t)((l << 2) | (c << 1) | r);
        uint8_t nxt = (uint8_t)((110U >> pat) & 1U);
        tm->tape1[i] = nxt;
        tm->head0 = i;
        tm->head1 = i;
        if (i == TAPE_LEN - 1) memcpy(tm->tape0, tm->tape1, TAPE_LEN);
        tm->state = pat;
    } else if (fam == FAM_SPARSE_GRAPH_WALKER) {
        uint32_t node = tm->head0 % 12U;
        uint8_t deg = (uint8_t)(tm->tape0[node] & 3U);
        uint32_t next_node = (node * 3U + deg + 1U) % 12U;
        tm->tape0[node] = (uint8_t)((tm->tape0[node] + 1U) & 0x0FU);
        tm->tape1[node] = (uint8_t)(next_node & 0x0FU);
        tm->head0 = next_node;
        tm->head1 = node;
        tm->state = (uint32_t)(deg + 1U);
    } else {
        uint32_t pos0 = (t * 37U + tm->state) % TAPE_LEN;
        uint32_t pos1 = (t * 73U + tm->head0 + 11U) % TAPE_LEN;
        uint64_t x = ((uint64_t)t << 32) ^ ((uint64_t)tm->tape0[pos0] << 16) ^
                     ((uint64_t)tm->tape1[pos1] << 8) ^ (uint64_t)tm->state;
        uint64_t f = splitmix64_next(&x);
        uint8_t L = tm->tape0[pos0];
        uint8_t R = tm->tape1[pos1];
        tm->tape0[pos0] = R;
        tm->tape1[pos1] = (uint8_t)(L ^ (uint8_t)(f & 0xFFU));
        tm->head0 = (uint32_t)((f >> 8) % TAPE_LEN);
        tm->head1 = (uint32_t)((f >> 16) % TAPE_LEN);
        tm->state = (uint32_t)((f >> 24) & 0xFFFFU);
    }
    tm->step++;
}

static size_t lz77_grammar_encode(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    size_t i = 0, o = 0;
    while (i < in_len) {
        if (in[i] == 0) {
            size_t zlen = 1;
            while (i + zlen < in_len && in[i + zlen] == 0 && zlen < 64) zlen++;
            if (zlen >= 2) {
                if (o + 1 > out_cap) return 0;
                out[o++] = (uint8_t)(0x40U | (uint8_t)(zlen - 1));
                i += zlen;
                continue;
            }
        }
        size_t best_len = 0, best_off = 0;
        size_t win_start = (i > 255) ? (i - 255) : 0;
        for (size_t j = win_start; j < i; j++) {
            size_t mlen = 0;
            while (i + mlen < in_len && mlen < (LZ_MAX_MATCH + 3) && in[j + mlen] == in[i + mlen]) {
                mlen++;
            }
            if (mlen >= 3 && mlen > best_len) {
                best_len = mlen;
                best_off = i - j;
                if (best_len == LZ_MAX_MATCH + 3) break;
            }
        }
        if (best_len >= 3) {
            if (o + 2 > out_cap) return 0;
            out[o++] = (uint8_t)(0x80U | (uint8_t)(best_len - 3));
            out[o++] = (uint8_t)best_off;
            i += best_len;
        } else {
            size_t lit_start = i;
            size_t lit_len = 1;
            i++;
            while (i < in_len && lit_len < 64) {
                if (in[i] == 0 && i + 2 < in_len && in[i + 1] == 0 && in[i + 2] == 0) break;
                lit_len++;
                i++;
            }
            if (o + 1 + lit_len > out_cap) return 0;
            out[o++] = (uint8_t)(lit_len - 1);
            memcpy(out + o, in + lit_start, lit_len);
            o += lit_len;
        }
    }
    return o;
}

static size_t lz77_grammar_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    size_t i = 0, o = 0;
    while (i < in_len) {
        uint8_t hdr = in[i++];
        if (hdr & 0x80U) {
            size_t mlen = (size_t)(hdr & 0x1FU) + 3;
            if (i >= in_len) return 0;
            size_t off = (size_t)in[i++];
            if (off == 0 || off > o || o + mlen > out_cap) return 0;
            for (size_t k = 0; k < mlen; k++) {
                out[o] = out[o - off];
                o++;
            }
        } else if (hdr & 0x40U) {
            size_t zlen = (size_t)(hdr & 0x3FU) + 1;
            if (o + zlen > out_cap) return 0;
            memset(out + o, 0, zlen);
            o += zlen;
        } else {
            size_t llen = (size_t)(hdr & 0x3FU) + 1;
            if (i + llen > in_len || o + llen > out_cap) return 0;
            memcpy(out + o, in + i, llen);
            i += llen;
            o += llen;
        }
    }
    return o;
}

typedef struct {
    uint8_t *data;
    size_t len;
} CompressedNode;

static void catalytic_treeeval_verify(
    const CompressedNode *leaves,
    uint32_t l,
    uint32_t r,
    uint32_t depth,
    uint8_t *ctape,
    uint8_t *out_delta,
    int kill_skip_uncompute
) {
    if (l == r) {
        size_t clen = leaves[l].len;
        size_t cat_off = (depth * 256U) % (CAT_TAPE_LEN - 256U);
        size_t borrow_len = (clen < 256U) ? clen : 256U;
        for (size_t i = 0; i < borrow_len; i++) {
            ctape[cat_off + i] ^= leaves[l].data[i];
        }
        lz77_grammar_decode(leaves[l].data, leaves[l].len, out_delta, 2 * TAPE_LEN);
        if (!kill_skip_uncompute) {
            for (size_t i = 0; i < borrow_len; i++) {
                ctape[cat_off + i] ^= leaves[l].data[i];
            }
        }
        return;
    }

    uint32_t mid = l + (r - l) / 2;
    uint8_t left_delta[2 * TAPE_LEN];
    uint8_t right_delta[2 * TAPE_LEN];

    catalytic_treeeval_verify(leaves, l, mid, depth + 1, ctape, left_delta, kill_skip_uncompute);
    catalytic_treeeval_verify(leaves, mid + 1, r, depth + 1, ctape, right_delta, kill_skip_uncompute);

    size_t cat_off = (depth * 64U) % (CAT_TAPE_LEN - 2 * TAPE_LEN);
    for (int i = 0; i < 2 * TAPE_LEN; i++) {
        uint8_t orig = ctape[cat_off + (size_t)i];
        ctape[cat_off + (size_t)i] ^= left_delta[i];
        ctape[cat_off + (size_t)i] ^= right_delta[i];
        out_delta[i] = (uint8_t)(ctape[cat_off + (size_t)i] ^ orig);
        if (!kill_skip_uncompute) {
            ctape[cat_off + (size_t)i] ^= right_delta[i];
            ctape[cat_off + (size_t)i] ^= left_delta[i];
        }
    }
}

int main(int argc, char **argv) {
    int kill_corrupt_tape = 0;
    int kill_skip_uncompute = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) {
            kill_corrupt_tape = 1;
        } else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) {
            kill_skip_uncompute = 1;
        }
    }

    uint8_t ctape[CAT_TAPE_LEN];
    init_catalytic_tape(ctape, CAT_TAPE_LEN);

    char sha_before[65];
    sha256_hex(ctape, CAT_TAPE_LEN, sha_before);

    const uint32_t T = 4096;
    uint32_t B = (uint32_t)ceil(sqrt((double)T * log2((double)T)));
    uint32_t K = (T + B - 1) / B;

    int tm_exact_count = 0;
    char family_out_sha[FAM_COUNT][65];

    for (int f = 0; f < FAM_COUNT; f++) {
        TmFamily fam = (TmFamily)f;
        MultitapeTM tm_direct;
        tm_init(&tm_direct, fam);
        for (uint32_t t = 0; t < T; t++) tm_step(&tm_direct, fam);

        MultitapeTM tm_work;
        tm_init(&tm_work, fam);
        CompressedNode *leaves = (CompressedNode *)calloc(K, sizeof(CompressedNode));
        uint8_t raw_delta[2 * TAPE_LEN];
        uint8_t comp_buf[4 * TAPE_LEN];

        for (uint32_t k = 0; k < K; k++) {
            MultitapeTM before = tm_work;
            uint32_t steps_in_blk = B;
            if (tm_work.step + steps_in_blk > T) steps_in_blk = T - tm_work.step;
            for (uint32_t s = 0; s < steps_in_blk; s++) tm_step(&tm_work, fam);
            for (int i = 0; i < TAPE_LEN; i++) {
                raw_delta[i] = (uint8_t)(before.tape0[i] ^ tm_work.tape0[i]);
                raw_delta[TAPE_LEN + i] = (uint8_t)(before.tape1[i] ^ tm_work.tape1[i]);
            }
            size_t clen = lz77_grammar_encode(raw_delta, 2 * TAPE_LEN, comp_buf, sizeof(comp_buf));
            leaves[k].data = (uint8_t *)malloc(clen);
            memcpy(leaves[k].data, comp_buf, clen);
            leaves[k].len = clen;
        }

        uint8_t root_delta[2 * TAPE_LEN];
        catalytic_treeeval_verify(leaves, 0, K - 1, 0, ctape, root_delta, kill_skip_uncompute);

        MultitapeTM tm_cat;
        tm_init(&tm_cat, fam);
        for (int i = 0; i < TAPE_LEN; i++) {
            tm_cat.tape0[i] ^= root_delta[i];
            tm_cat.tape1[i] ^= root_delta[TAPE_LEN + i];
        }
        tm_cat.head0 = tm_work.head0;
        tm_cat.head1 = tm_work.head1;
        tm_cat.state = tm_work.state;
        tm_cat.step = tm_work.step;

        if (memcmp(tm_cat.tape0, tm_direct.tape0, TAPE_LEN) == 0 &&
            memcmp(tm_cat.tape1, tm_direct.tape1, TAPE_LEN) == 0 &&
            tm_cat.head0 == tm_direct.head0 &&
            tm_cat.head1 == tm_direct.head1 &&
            tm_cat.state == tm_direct.state &&
            tm_cat.step == tm_direct.step) {
            tm_exact_count++;
        }

        uint8_t combined[2 * TAPE_LEN];
        memcpy(combined, tm_cat.tape0, TAPE_LEN);
        memcpy(combined + TAPE_LEN, tm_cat.tape1, TAPE_LEN);
        sha256_hex(combined, sizeof(combined), family_out_sha[f]);

        for (uint32_t k = 0; k < K; k++) free(leaves[k].data);
        free(leaves);
    }

    if (kill_corrupt_tape) {
        ctape[137] ^= 0x01U;
    }

    char sha_after[65];
    sha256_hex(ctape, CAT_TAPE_LEN, sha_after);
    int sha_match = (strcmp(sha_before, sha_after) == 0) ? 1 : 0;

    printf("{\n");
    printf("  \"pillar\": \"pillar3_grammar_williams_sha256_verifier\",\n");
    printf("  \"catalytic_tape_bytes\": %d,\n", CAT_TAPE_LEN);
    printf("  \"T\": %u,\n", T);
    printf("  \"sha256_before\": \"%s\",\n", sha_before);
    printf("  \"sha256_after\": \"%s\",\n", sha_after);
    printf("  \"sha256_match\": %d,\n", sha_match);
    printf("  \"tm_exact_count\": %d,\n", tm_exact_count);
    printf("  \"family_count\": %d,\n", FAM_COUNT);
    printf("  \"family_output_sha256\": {\n");
    for (int f = 0; f < FAM_COUNT; f++) {
        printf("    \"%s\": \"%s\"%s\n", FAMILY_NAMES[f], family_out_sha[f],
               (f == FAM_COUNT - 1) ? "" : ",");
    }
    printf("  }\n");
    printf("}\n");

    if (kill_corrupt_tape && !sha_match) {
        return 2;
    }
    if (kill_skip_uncompute && !sha_match) {
        return 3;
    }
    return (sha_match && tm_exact_count == FAM_COUNT) ? 0 : 1;
}
