/*
 * plugin_holo_torus_v4.c - CatOS v4.0 Dynamic Zero-AVX Plugin #7:
 *   Model-Independent ".holo" v4 Merkle/Capability Security + Complex-Phase Torus (T^128)
 *   Associative Memory, Relational Binding/Unbinding, Phase-Interference Credit & Hybrid IDF.
 *
 * Compile (zero AVX/AVX2/BMI1/BMI2, strict C11):
 *   gcc -O3 -std=c11 -march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 \
 *       -Wall -Wextra -Werror -fPIC -shared plugin_holo_torus_v4.c -lm -o plugin_holo_torus_v4.so
 */

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../include/catos_plugin_abi.h"
#include "../include/catos_holo_v4.h"

#define HFS4_PI 3.14159265358979323846
#define HFS4_TWO_PI 6.28318530717958647692
#define HFS4_MAX_TOKS 1024U
#define HFS4_MAX_Q_TOKS 128U

/* ============================================================================
 * 1. Self-Contained FIPS-180-4 SHA-256 (Zero External Dependencies)
 * ========================================================================== */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  data[64];
    size_t   datalen;
} Hfs4ShaCtx;

static const uint32_t HFS4_SHA_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static inline uint32_t hfs4_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void hfs4_sha_transform(Hfs4ShaCtx *ctx, const uint8_t blk[64]) {
    uint32_t m[64];
    for (uint32_t i = 0; i < 16U; i++) {
        m[i] = ((uint32_t)blk[i * 4U] << 24) | ((uint32_t)blk[i * 4U + 1U] << 16) |
               ((uint32_t)blk[i * 4U + 2U] << 8) | (uint32_t)blk[i * 4U + 3U];
    }
    for (uint32_t i = 16U; i < 64U; i++) {
        uint32_t s0 = hfs4_rotr32(m[i - 15U], 7U) ^ hfs4_rotr32(m[i - 15U], 18U) ^ (m[i - 15U] >> 3U);
        uint32_t s1 = hfs4_rotr32(m[i - 2U], 17U) ^ hfs4_rotr32(m[i - 2U], 19U) ^ (m[i - 2U] >> 10U);
        m[i] = m[i - 16U] + s0 + m[i - 7U] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (uint32_t i = 0; i < 64U; i++) {
        uint32_t S1 = hfs4_rotr32(e, 6U) ^ hfs4_rotr32(e, 11U) ^ hfs4_rotr32(e, 25U);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + HFS4_SHA_K[i] + m[i];
        uint32_t S0 = hfs4_rotr32(a, 2U) ^ hfs4_rotr32(a, 13U) ^ hfs4_rotr32(a, 22U);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void hfs4_sha_init(Hfs4ShaCtx *ctx) {
    ctx->datalen = 0ULL;
    ctx->bitlen = 0ULL;
    ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
}

static void hfs4_sha_update(Hfs4ShaCtx *ctx, const uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->data[ctx->datalen++] = buf[i];
        if (ctx->datalen == 64ULL) {
            hfs4_sha_transform(ctx, ctx->data);
            ctx->bitlen += 512ULL;
            ctx->datalen = 0ULL;
        }
    }
}

static void hfs4_sha_final(Hfs4ShaCtx *ctx, uint8_t out[32]) {
    size_t i = ctx->datalen;
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    ctx->data[i++] = 0x80U;
    if (i > 56ULL) {
        while (i < 64ULL) ctx->data[i++] = 0U;
        hfs4_sha_transform(ctx, ctx->data);
        i = 0ULL;
    }
    while (i < 56ULL) ctx->data[i++] = 0U;
    for (int j = 0; j < 8; j++) {
        ctx->data[56 + j] = (uint8_t)((ctx->bitlen >> (56 - j * 8)) & 0xFFULL);
    }
    hfs4_sha_transform(ctx, ctx->data);
    for (uint32_t w = 0; w < 8U; w++) {
        out[w * 4U]     = (uint8_t)((ctx->state[w] >> 24) & 0xFFU);
        out[w * 4U + 1] = (uint8_t)((ctx->state[w] >> 16) & 0xFFU);
        out[w * 4U + 2] = (uint8_t)((ctx->state[w] >> 8) & 0xFFU);
        out[w * 4U + 3] = (uint8_t)(ctx->state[w] & 0xFFU);
    }
}

void hfs4_sha256(const uint8_t *buf, size_t len, uint8_t out[32]) {
    Hfs4ShaCtx ctx;
    hfs4_sha_init(&ctx);
    if (buf && len > 0ULL) hfs4_sha_update(&ctx, buf, len);
    hfs4_sha_final(&ctx, out);
}

/* Binary Merkle tree root over n_leaves 32-byte SHA-256 digests */
int hfs4_merkle_root(const uint8_t *leaf_hashes, uint32_t n_leaves, uint8_t root_out[32]) {
    if (!root_out) return HFS4_ERR_ARG;
    if (n_leaves == 0U) {
        hfs4_sha256((const uint8_t *)"HFS4_EMPTY", 10ULL, root_out);
        return HFS4_OK;
    }
    if (!leaf_hashes) return HFS4_ERR_ARG;

    uint8_t *cur = (uint8_t *)malloc((size_t)n_leaves * 32ULL);
    uint8_t *nxt = (uint8_t *)malloc((size_t)((n_leaves + 1U) / 2U) * 32ULL);
    if (!cur || !nxt) { free(cur); free(nxt); return HFS4_ERR_IO; }
    memcpy(cur, leaf_hashes, (size_t)n_leaves * 32ULL);

    uint32_t cnt = n_leaves;
    while (cnt > 1U) {
        uint32_t out_cnt = (cnt + 1U) / 2U;
        for (uint32_t i = 0; i < out_cnt; i++) {
            uint8_t pair[65];
            pair[0] = 0x01U; /* Domain separation byte for internal nodes */
            memcpy(pair + 1, cur + (size_t)(2U * i) * 32ULL, 32ULL);
            uint32_t r_idx = (2U * i + 1U < cnt) ? (2U * i + 1U) : (2U * i);
            memcpy(pair + 33, cur + (size_t)r_idx * 32ULL, 32ULL);
            hfs4_sha256(pair, 65ULL, nxt + (size_t)i * 32ULL);
        }
        memcpy(cur, nxt, (size_t)out_cnt * 32ULL);
        cnt = out_cnt;
    }
    memcpy(root_out, cur, 32ULL);
    free(cur);
    free(nxt);
    return HFS4_OK;
}

/* Keyed 128-bit SHA-256 tenant capability mint & constant-time verify */
void hfs4_mint_cap(
    uint32_t tenant_id, uint32_t drive_epoch,
    const uint8_t merkle_root[32], const uint8_t master_nonce[16],
    uint8_t cap_out[16]
) {
    uint8_t msg[64];
    memcpy(msg, "HFS4CAP!", 8ULL);
    msg[8]  = (uint8_t)(tenant_id & 0xFFU);
    msg[9]  = (uint8_t)((tenant_id >> 8) & 0xFFU);
    msg[10] = (uint8_t)((tenant_id >> 16) & 0xFFU);
    msg[11] = (uint8_t)((tenant_id >> 24) & 0xFFU);
    msg[12] = (uint8_t)(drive_epoch & 0xFFU);
    msg[13] = (uint8_t)((drive_epoch >> 8) & 0xFFU);
    msg[14] = (uint8_t)((drive_epoch >> 16) & 0xFFU);
    msg[15] = (uint8_t)((drive_epoch >> 24) & 0xFFU);
    memcpy(msg + 16, merkle_root, 32ULL);
    memcpy(msg + 48, master_nonce, 16ULL);
    uint8_t dig[32];
    hfs4_sha256(msg, 64ULL, dig);
    memcpy(cap_out, dig, 16ULL);
}

int hfs4_verify_cap(
    uint32_t req_tid, uint32_t live_tid,
    uint32_t req_epoch, uint32_t live_epoch,
    const uint8_t merkle_root[32], const uint8_t master_nonce[16],
    const uint8_t presented_cap[16]
) {
    if (req_tid != live_tid) return HFS4_TENANT_CAP_DENIED;
    if (req_epoch < live_epoch) return HFS4_STALE_EPOCH_BLOCKED;
    uint8_t exp[16];
    hfs4_mint_cap(live_tid, live_epoch, merkle_root, master_nonce, exp);
    uint8_t diff = 0U;
    for (int i = 0; i < 16; i++) diff |= (uint8_t)(exp[i] ^ presented_cap[i]);
    return (diff == 0U) ? HFS4_OK : HFS4_TENANT_CAP_DENIED;
}

int hfs4_verify_page_bytes(const uint8_t *text, size_t len, const uint8_t expected_sha256[32]) {
    uint8_t got[32];
    hfs4_sha256(text, len, got);
    uint8_t diff = 0U;
    for (int i = 0; i < 32; i++) diff |= (uint8_t)(got[i] ^ expected_sha256[i]);
    return (diff == 0U) ? HFS4_OK : HFS4_TAMPER_DETECTED;
}

/* ============================================================================
 * 2. Complex-Phase Torus (T^128) Hashing, Binding, Unbinding & Hybrid Scoring
 * ========================================================================== */
static inline uint64_t hfs4_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t hfs4_fnv1a64(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int hfs4_is_stopword(const char *s, size_t len) {
    if (len == 1ULL && !isdigit((unsigned char)s[0])) return 1;
    static const char *const STOPS[] = {
        "is","of","in","to","on","at","by","an","as","or","if","it","be","do","no","so","we","he","my","up",
        "the","and","for","that","this","with","from","into","are","was","were",
        "have","has","had","not","but","you","your","can","will","shall","what",
        "which","who","where","when","how","does","did","its","our","out","all",
        "any","one","two","use","using","used","file","lines","line","return",
        "const","static","void","int","char","uint32_t","uint64_t","size_t","def","self"
    };
    for (size_t i = 0; i < sizeof(STOPS) / sizeof(STOPS[0]); i++) {
        if (strlen(STOPS[i]) == len && memcmp(STOPS[i], s, len) == 0) return 1;
    }
    return 0;
}

/* Deterministic token -> T^128 unit-circle phases in (-pi, pi] */
static void hfs4_hash_to_phases(uint64_t tok_hash, double phases_out[HFS4_TORUS_DIM]) {
    uint64_t st = tok_hash ^ 0x243f6a8885a308d3ULL;
    for (uint32_t k = 0; k < HFS4_TORUS_DIM; k++) {
        st = hfs4_splitmix64(st + (uint64_t)k * 0x9e3779b97f4a7c15ULL);
        /* Map top 32 bits uniformly into (-pi, pi] */
        double u = (double)(st >> 32) / 4294967296.0;
        phases_out[k] = (u * HFS4_TWO_PI) - HFS4_PI;
    }
}

static inline int16_t hfs4_rad_to_q15(double rad) {
    while (rad > HFS4_PI) rad -= HFS4_TWO_PI;
    while (rad <= -HFS4_PI) rad += HFS4_TWO_PI;
    double scaled = rad * (32767.0 / HFS4_PI);
    if (scaled > 32767.0) scaled = 32767.0;
    if (scaled < -32767.0) scaled = -32767.0;
    return (int16_t)llround(scaled);
}

static inline double hfs4_q15_to_rad(int16_t q) {
    return ((double)q) * (HFS4_PI / 32767.0);
}

/* Tokenize ASCII/UTF-8 text into lowercase identifier hashes (emitting full token + snake_case parts) */
static uint32_t hfs4_extract_token_hashes(
    const char *text, size_t len, uint64_t *hashes_out, uint32_t max_toks
) {
    uint32_t nt = 0U;
    size_t i = 0ULL;
    while (i < len && nt < max_toks) {
        /* Handle signed integers like -12, -11, -10 explicitly as exact tokens! */
        if (text[i] == '-' && i + 1ULL < len && isdigit((unsigned char)text[i + 1ULL])) {
            size_t j = i + 1ULL;
            while (j < len && isdigit((unsigned char)text[j])) j++;
            char buf[64];
            size_t bl = (j - i < 63ULL) ? (j - i) : 63ULL;
            memcpy(buf, text + i, bl);
            buf[bl] = '\0';
            hashes_out[nt++] = hfs4_fnv1a64(buf, bl);
            i = j;
            continue;
        }
        if (!(isalnum((unsigned char)text[i]) || text[i] == '_')) {
            i++;
            continue;
        }
        size_t start = i;
        while (i < len && (isalnum((unsigned char)text[i]) || text[i] == '_')) i++;
        size_t tlen = i - start;
        char full[128];
        size_t fl = (tlen < 127ULL) ? tlen : 127ULL;
        for (size_t c = 0; c < fl; c++) full[c] = (char)tolower((unsigned char)text[start + c]);
        full[fl] = '\0';
        if (!hfs4_is_stopword(full, fl)) {
            hashes_out[nt++] = hfs4_fnv1a64(full, fl);
        }
        /* Split snake_case identifiers into sub-tokens too so partial code queries match! */
        if (memchr(full, '_', fl) != NULL && nt < max_toks) {
            size_t s0 = 0ULL;
            while (s0 < fl && nt < max_toks) {
                while (s0 < fl && full[s0] == '_') s0++;
                size_t s1 = s0;
                while (s1 < fl && full[s1] != '_') s1++;
                if (s1 > s0 && (s1 - s0) < fl && !hfs4_is_stopword(full + s0, s1 - s0)) {
                    hashes_out[nt++] = hfs4_fnv1a64(full + s0, s1 - s0);
                }
                s0 = s1;
            }
        }
    }
    return nt;
}

uint32_t hfs4_tokenize_hashes(
    const char *text, size_t len, uint64_t *hashes_out, uint32_t max_toks
) {
    if (!text || !hashes_out || len == 0ULL || max_toks == 0U) return 0U;
    return hfs4_extract_token_hashes(text, len, hashes_out, max_toks);
}

/* Encode text onto the unit complex torus T^128 via unigram + phase-bound bigram circular mean */
int hfs4_torus_encode_text(const char *text, size_t len, int16_t phase_q15_out[HFS4_TORUS_DIM]) {
    if (!phase_q15_out) return HFS4_ERR_ARG;
    uint64_t toks[HFS4_MAX_TOKS];
    uint32_t nt = (text && len > 0ULL) ? hfs4_extract_token_hashes(text, len, toks, HFS4_MAX_TOKS) : 0U;
    double re[HFS4_TORUS_DIM], im[HFS4_TORUS_DIM];
    memset(re, 0, sizeof(re));
    memset(im, 0, sizeof(im));

    if (nt == 0U) {
        memset(phase_q15_out, 0, HFS4_TORUS_DIM * sizeof(int16_t));
        return HFS4_OK;
    }

    double ph_prev[HFS4_TORUS_DIM], ph_cur[HFS4_TORUS_DIM];
    for (uint32_t t = 0; t < nt; t++) {
        hfs4_hash_to_phases(toks[t], ph_cur);
        for (uint32_t k = 0; k < HFS4_TORUS_DIM; k++) {
            re[k] += cos(ph_cur[k]);
            im[k] += sin(ph_cur[k]);
        }
        if (t > 0U) {
            /* Phase-bound ordered bigram: z(w_{t-1}) * perm(z(w_t)) on T^128 */
            for (uint32_t k = 0; k < HFS4_TORUS_DIM; k++) {
                double bg = ph_prev[k] + ph_cur[(k + 1U) & (HFS4_TORUS_DIM - 1U)];
                re[k] += 0.35 * cos(bg);
                im[k] += 0.35 * sin(bg);
            }
        }
        memcpy(ph_prev, ph_cur, sizeof(ph_cur));
    }

    for (uint32_t k = 0; k < HFS4_TORUS_DIM; k++) {
        phase_q15_out[k] = hfs4_rad_to_q15(atan2(im[k], re[k]));
    }
    return HFS4_OK;
}

/* Fast 16384-entry cos LUT for zero-AVX C11 torus similarity (~10x faster, <2e-4 err) */
#define HFS4_COS_LUT_SIZE 16384U
#define HFS4_COS_LUT_MASK (HFS4_COS_LUT_SIZE - 1U)
static float HFS4_COS_LUT[HFS4_COS_LUT_SIZE];
static int HFS4_COS_LUT_READY = 0;

static void hfs4_init_cos_lut(void) {
    if (HFS4_COS_LUT_READY) return;
    for (uint32_t i = 0; i < HFS4_COS_LUT_SIZE; i++) {
        HFS4_COS_LUT[i] = (float)cos(((double)i) * (HFS4_TWO_PI / (double)HFS4_COS_LUT_SIZE));
    }
    HFS4_COS_LUT_READY = 1;
}

static inline float hfs4_fast_cos_q15_diff(int16_t a, int16_t b) {
    int32_t d = (int32_t)a - (int32_t)b;
    /* Map Q15 angle difference (period 65534 ~ 65536) directly to [0..16383] */
    uint32_t idx = (uint32_t)((d + 65536) >> 2) & HFS4_COS_LUT_MASK;
    return HFS4_COS_LUT[idx];
}

/* Circular cosine similarity on T^128: (1/D) * sum_k cos(theta_a[k] - theta_b[k]) in [-1, 1] */
float hfs4_torus_similarity(const int16_t a[HFS4_TORUS_DIM], const int16_t b[HFS4_TORUS_DIM]) {
    hfs4_init_cos_lut();
    float acc = 0.0f;
    for (uint32_t k = 0; k < HFS4_TORUS_DIM; k++) {
        acc += hfs4_fast_cos_q15_diff(a[k], b[k]);
    }
    return acc * (1.0f / (float)HFS4_TORUS_DIM);
}

/* Single-call batch torus similarity over n_pages */
int hfs4_torus_batch_similarity(
    const int16_t query_phase[HFS4_TORUS_DIM],
    const int16_t *page_phases,
    uint32_t n_pages,
    float *sims_out
) {
    if (!query_phase || !page_phases || !sims_out) return HFS4_ERR_ARG;
    hfs4_init_cos_lut();
    const float inv_d = 1.0f / (float)HFS4_TORUS_DIM;
    for (uint32_t pg = 0; pg < n_pages; pg++) {
        const int16_t *bp = page_phases + (size_t)pg * HFS4_TORUS_DIM;
        float acc = 0.0f;
        for (uint32_t k = 0; k < HFS4_TORUS_DIM; k++) {
            acc += hfs4_fast_cos_q15_diff(query_phase[k], bp[k]);
        }
        sims_out[pg] = acc * inv_d;
    }
    return HFS4_OK;
}

/* Native C11 multi-base phase-numeric encoder onto T^128 (zero text-hashing of numbers!).
 * Default 32 generic bases exclude all multiples of 12 (anti-shortcut discipline). */
int hfs4_torus_encode_numeric_phases(
    const double *vals, uint32_t n_vals,
    const uint32_t *bases, uint32_t n_bases,
    int16_t phase_q15_out[HFS4_TORUS_DIM]
) {
    static const uint32_t DEF_BASES[32] = {
        2U,3U,4U,5U,6U,7U,8U,9U,10U,11U,13U,14U,15U,16U,17U,18U,
        19U,20U,21U,22U,23U,25U,26U,27U,28U,29U,30U,31U,32U,33U,34U,35U
    };
    if (!phase_q15_out) return HFS4_ERR_ARG;
    if (!vals || n_vals == 0U) {
        memset(phase_q15_out, 0, HFS4_TORUS_DIM * sizeof(int16_t));
        return HFS4_OK;
    }
    const uint32_t *b_arr = (bases && n_bases > 0U) ? bases : DEF_BASES;
    uint32_t nb = (bases && n_bases > 0U) ? n_bases : 32U;

    /* Slot layout across T^128:
     *   - Primary 32 dims per value (up to 4 distinct numeric channels slotted cleanly without collision!)
     *   - If n_vals == 1, fills 4 harmonic octaves (h = 1, 2, 3, 5) across all 128 dims!
     *   - If n_vals > 4, circularly superposes additional values across slots. */
    if (n_vals == 1U) {
        static const double HARMS[4] = {1.0, 2.0, 3.0, 5.0};
        double v = vals[0];
        for (uint32_t k = 0; k < HFS4_TORUS_DIM; k++) {
            uint32_t bi = k % nb;
            uint32_t hi = (k / nb) & 3U;
            double m = (double)(b_arr[bi] > 0U ? b_arr[bi] : 1U);
            double ang = HFS4_TWO_PI * HARMS[hi] * fmod(v, m) / m;
            phase_q15_out[k] = hfs4_rad_to_q15(ang);
        }
        return HFS4_OK;
    }

    double re[HFS4_TORUS_DIM], im[HFS4_TORUS_DIM];
    memset(re, 0, sizeof(re));
    memset(im, 0, sizeof(im));
    uint32_t slots = (n_vals < 4U) ? n_vals : 4U;
    uint32_t per_slot = HFS4_TORUS_DIM / slots;
    for (uint32_t vi = 0; vi < n_vals; vi++) {
        uint32_t s = vi % slots;
        uint32_t base_off = s * per_slot;
        double v = vals[vi];
        double harm = (vi < slots) ? 1.0 : (double)(1U + (vi / slots));
        for (uint32_t j = 0; j < per_slot; j++) {
            uint32_t k = base_off + j;
            double m = (double)(b_arr[j % nb] > 0U ? b_arr[j % nb] : 1U);
            double ang = HFS4_TWO_PI * harm * fmod(v, m) / m;
            re[k] += cos(ang);
            im[k] += sin(ang);
        }
    }
    for (uint32_t k = 0; k < HFS4_TORUS_DIM; k++) {
        phase_q15_out[k] = hfs4_rad_to_q15(atan2(im[k], re[k]));
    }
    return HFS4_OK;
}

/* Native C11 Riemann / L-function log-scale phase encoder onto T^128 */
int hfs4_torus_encode_log_phases(
    const double *vals, uint32_t n_vals,
    double scale,
    int16_t phase_q15_out[HFS4_TORUS_DIM]
) {
    if (!phase_q15_out) return HFS4_ERR_ARG;
    if (!vals || n_vals == 0U) {
        memset(phase_q15_out, 0, HFS4_TORUS_DIM * sizeof(int16_t));
        return HFS4_OK;
    }
    if (scale <= 1e-9) scale = 1.0;
    double re[HFS4_TORUS_DIM], im[HFS4_TORUS_DIM];
    memset(re, 0, sizeof(re));
    memset(im, 0, sizeof(im));
    for (uint32_t vi = 0; vi < n_vals; vi++) {
        double v = vals[vi];
        double sign_shift = (v < 0.0) ? HFS4_PI : 0.0;
        double lv = log(fabs(v) + 1e-9);
        for (uint32_t k = 0; k < HFS4_TORUS_DIM; k++) {
            double freq = (double)((k % 32U) + 1U) * 0.25 * scale;
            double ang = freq * lv + sign_shift + 0.37 * (double)(vi + 1U) * (double)((k / 32U) + 1U);
            re[k] += cos(ang);
            im[k] += sin(ang);
        }
    }
    for (uint32_t k = 0; k < HFS4_TORUS_DIM; k++) {
        phase_q15_out[k] = hfs4_rad_to_q15(atan2(im[k], re[k]));
    }
    return HFS4_OK;
}

/* Bind relational triple (subject, relation, object) onto T^128:
 *   bound[k] = theta(subj)[k] + theta(rel)[(k+3)%D] + theta(obj)[(k+7)%D]  (mod 2*pi) */
int hfs4_torus_bind_edge(
    const char *subj, const char *rel, const char *obj,
    int16_t bound_q15_out[HFS4_TORUS_DIM]
) {
    if (!subj || !rel || !obj || !bound_q15_out) return HFS4_ERR_ARG;
    int16_t ps[HFS4_TORUS_DIM], pr[HFS4_TORUS_DIM], po[HFS4_TORUS_DIM];
    hfs4_torus_encode_text(subj, strlen(subj), ps);
    hfs4_torus_encode_text(rel, strlen(rel), pr);
    hfs4_torus_encode_text(obj, strlen(obj), po);
    for (uint32_t k = 0; k < HFS4_TORUS_DIM; k++) {
        double th = hfs4_q15_to_rad(ps[k])
                  + hfs4_q15_to_rad(pr[(k + 3U) & (HFS4_TORUS_DIM - 1U)])
                  + hfs4_q15_to_rad(po[(k + 7U) & (HFS4_TORUS_DIM - 1U)]);
        bound_q15_out[k] = hfs4_rad_to_q15(th);
    }
    return HFS4_OK;
}

/* Unbind (subject, relation) from a superposed or single bound T^128 edge to recover object phase! */
int hfs4_torus_unbind_object(
    const int16_t bound_q15[HFS4_TORUS_DIM],
    const char *subj, const char *rel,
    int16_t obj_q15_out[HFS4_TORUS_DIM]
) {
    if (!bound_q15 || !subj || !rel || !obj_q15_out) return HFS4_ERR_ARG;
    int16_t ps[HFS4_TORUS_DIM], pr[HFS4_TORUS_DIM];
    hfs4_torus_encode_text(subj, strlen(subj), ps);
    hfs4_torus_encode_text(rel, strlen(rel), pr);
    for (uint32_t k = 0; k < HFS4_TORUS_DIM; k++) {
        double rem = hfs4_q15_to_rad(bound_q15[k])
                   - hfs4_q15_to_rad(ps[k])
                   - hfs4_q15_to_rad(pr[(k + 3U) & (HFS4_TORUS_DIM - 1U)]);
        obj_q15_out[(k + 7U) & (HFS4_TORUS_DIM - 1U)] = hfs4_rad_to_q15(rem);
    }
    return HFS4_OK;
}

/* Phase-interference credit update:
 *   verified_win == 1 -> add constructive phasor e^{i * 0} = (+step, 0)
 *   verified_win == 0 -> add destructive phasor e^{i * pi} = (-step, 0) (or phase-damped penalty) */
void hfs4_torus_update_credit(
    float *credit_re, float *credit_im, float *credit_score,
    int verified_win, float step
) {
    if (!credit_re || !credit_im || !credit_score) return;
    double re = (double)(*credit_re) * 0.92;
    double im = (double)(*credit_im) * 0.92;
    double ang = verified_win ? 0.0 : HFS4_PI;
    re += (double)step * cos(ang);
    im += (double)step * sin(ang);
    double mag = sqrt(re * re + im * im);
    if (mag > 4.0) { re *= 4.0 / mag; im *= 4.0 / mag; }
    *credit_re = (float)re;
    *credit_im = (float)im;
    double sc = tanh(0.65 * re);
    *credit_score = (float)sc;
}

/* Hybrid C scoring over all pages:
 *   mode 0 = hybrid (Torus T^128 + Rare-Symbol IDF + Phase Credit)
 *   mode 1 = pure Torus T^128 (+ credit)
 *   mode 2 = pure Rare-Symbol IDF */
int hfs4_query_pages(
    const char *query_text, size_t query_len,
    const int16_t *page_phases,      /* n_pages * HFS4_TORUS_DIM */
    const float *page_credits,       /* n_pages */
    const uint32_t *page_epochs,     /* n_pages */
    const uint32_t *valid_epochs,    /* n_pages */
    const char *concat_pages_text,   /* Concatenated page text blob */
    const uint64_t *page_text_offs,  /* n_pages offsets into concat_pages_text */
    const uint32_t *page_text_lens,  /* n_pages lengths */
    uint32_t n_pages,
    uint32_t mode,
    uint32_t top_k,
    Hfs4ScoreHit *hits_out,
    uint32_t *n_hits_out
) {
    if (!query_text || !page_phases || !hits_out || !n_hits_out || n_pages == 0U) return HFS4_ERR_ARG;
    if (top_k > n_pages) top_k = n_pages;

    int16_t q_phase[HFS4_TORUS_DIM];
    hfs4_torus_encode_text(query_text, query_len, q_phase);

    uint64_t q_toks[HFS4_MAX_Q_TOKS];
    uint32_t n_qt = hfs4_extract_token_hashes(query_text, query_len, q_toks, HFS4_MAX_Q_TOKS);
    /* Deduplicate query token hashes */
    uint32_t uq = 0U;
    for (uint32_t i = 0; i < n_qt; i++) {
        int dup = 0;
        for (uint32_t j = 0; j < uq; j++) if (q_toks[j] == q_toks[i]) { dup = 1; break; }
        if (!dup) q_toks[uq++] = q_toks[i];
    }

    /* Compute document frequency (df) for each unique query token across valid pages */
    uint32_t df[HFS4_MAX_Q_TOKS];
    memset(df, 0, sizeof(df));
    uint8_t *hit_mat = (uint8_t *)calloc((size_t)n_pages * (size_t)(uq ? uq : 1U), 1ULL);
    if (!hit_mat) return HFS4_ERR_IO;

    /* Build tiny 512-slot open-addressing hash table for O(1) query-token lookup per page token! */
    uint64_t ht_key[512];
    uint16_t ht_idx[512];
    memset(ht_key, 0, sizeof(ht_key));
    for (uint32_t qi = 0; qi < uq; qi++) {
        uint64_t k = q_toks[qi] ? q_toks[qi] : 1ULL;
        uint32_t slot = (uint32_t)(k ^ (k >> 17)) & 511U;
        while (ht_key[slot] != 0ULL) slot = (slot + 1U) & 511U;
        ht_key[slot] = k;
        ht_idx[slot] = (uint16_t)qi;
    }

    uint64_t p_toks[HFS4_MAX_TOKS];
    for (uint32_t pg = 0; pg < n_pages; pg++) {
        if (page_epochs && valid_epochs && page_epochs[pg] < valid_epochs[pg]) continue;
        if (!concat_pages_text || !page_text_offs || !page_text_lens || uq == 0U) continue;
        uint32_t npt = hfs4_extract_token_hashes(
            concat_pages_text + page_text_offs[pg], page_text_lens[pg], p_toks, HFS4_MAX_TOKS
        );
        uint8_t *row = hit_mat + (size_t)pg * uq;
        for (uint32_t pi = 0; pi < npt; pi++) {
            uint64_t k = p_toks[pi] ? p_toks[pi] : 1ULL;
            uint32_t slot = (uint32_t)(k ^ (k >> 17)) & 511U;
            while (ht_key[slot] != 0ULL) {
                if (ht_key[slot] == k) {
                    uint16_t qi = ht_idx[slot];
                    if (!row[qi]) {
                        row[qi] = 1U;
                        df[qi]++;
                    }
                    break;
                }
                slot = (slot + 1U) & 511U;
            }
        }
    }

    double idf_w[HFS4_MAX_Q_TOKS];
    double max_idf = 1e-6;
    double missing_w = log(((double)n_pages + 1.5) / 0.5);
    for (uint32_t qi = 0; qi < uq; qi++) {
        if (df[qi] > 0U) {
            idf_w[qi] = log(((double)n_pages + 1.5) / ((double)df[qi] + 0.5));
            max_idf += idf_w[qi];
        } else {
            /* Absent query tokens keep full missing-term weight in denominator so OOD queries score ~0! */
            idf_w[qi] = 0.0;
            max_idf += missing_w;
        }
    }

    Hfs4ScoreHit *all = (Hfs4ScoreHit *)malloc((size_t)n_pages * sizeof(Hfs4ScoreHit));
    if (!all) { free(hit_mat); return HFS4_ERR_IO; }

    uint32_t n_valid = 0U;
    for (uint32_t pg = 0; pg < n_pages; pg++) {
        if (page_epochs && valid_epochs && page_epochs[pg] < valid_epochs[pg]) continue;
        float t_sc = hfs4_torus_similarity(q_phase, page_phases + (size_t)pg * HFS4_TORUS_DIM);
        double i_sc = 0.0;
        for (uint32_t qi = 0; qi < uq; qi++) {
            if (hit_mat[(size_t)pg * uq + qi]) i_sc += idf_w[qi];
        }
        float idf_norm = (float)(i_sc / max_idf);
        float c_sc = page_credits ? page_credits[pg] : 0.0f;
        float tot = 0.0f;
        if (mode == 1U)      tot = t_sc + 0.18f * c_sc;
        else if (mode == 2U) tot = idf_norm;
        else                 tot = 0.45f * t_sc + 0.85f * idf_norm + 0.18f * c_sc;

        all[n_valid].page_id = pg;
        all[n_valid].total_score = tot;
        all[n_valid].torus_score = t_sc;
        all[n_valid].idf_score = idf_norm;
        all[n_valid].credit_score = c_sc;
        n_valid++;
    }
    free(hit_mat);

    uint32_t out_n = (top_k < n_valid) ? top_k : n_valid;
    for (uint32_t k = 0; k < out_n; k++) {
        uint32_t best = k;
        for (uint32_t j = k + 1U; j < n_valid; j++) {
            if (all[j].total_score > all[best].total_score) best = j;
        }
        if (best != k) {
            Hfs4ScoreHit tmp = all[k];
            all[k] = all[best];
            all[best] = tmp;
        }
        hits_out[k] = all[k];
    }
    free(all);
    *n_hits_out = out_n;
    return HFS4_OK;
}

/* ============================================================================
 * 3. CatOS Dynamic Plugin ABI v1 Descriptor & Self-Test
 * ========================================================================== */
static int hfs4_plugin_exec(CatosPluginCall *c) {
    if (!c) return HFS4_ERR_ARG;
    if (c->param3 == 0U) {
        /* Encode UTF-8 text into T^128 phasors */
        if (!c->in_buf || !c->out_buf || c->out_bytes < HFS4_TORUS_DIM * sizeof(int16_t)) return HFS4_ERR_ARG;
        return hfs4_torus_encode_text((const char *)c->in_buf, c->in_bytes, (int16_t *)c->out_buf);
    }
    if (c->param3 == 1U) {
        /* Compute SHA-256 of buffer */
        if (!c->out_buf || c->out_bytes < 32ULL) return HFS4_ERR_ARG;
        hfs4_sha256((const uint8_t *)c->in_buf, c->in_bytes, (uint8_t *)c->out_buf);
        return HFS4_OK;
    }
    if (c->param3 == 2U) {
        /* Anti-Ghost epoch check: param0 = page_epoch, param1 = valid_epoch */
        return (c->param0 < c->param1) ? HFS4_STALE_EPOCH_BLOCKED : HFS4_OK;
    }
    return HFS4_ERR_ARG;
}

static int hfs4_plugin_selftest(char *json_out, size_t json_cap) {
    /* 1. Verify Merkle root + 1-bit tamper rejection */
    const char *p0 = "[FILE: a.h] #define HFS3_ROPE_MAX 73728U\n";
    const char *p1 = "[FILE: b.c] return -12; /* HFS3_TAMPER_DETECTED */\n";
    uint8_t leaves[64], root0[32], root1[32];
    hfs4_sha256((const uint8_t *)p0, strlen(p0), leaves);
    hfs4_sha256((const uint8_t *)p1, strlen(p1), leaves + 32);
    hfs4_merkle_root(leaves, 2U, root0);
    int page_ok = (hfs4_verify_page_bytes((const uint8_t *)p0, strlen(p0), leaves) == HFS4_OK);
    uint8_t bad_p0[64];
    size_t l0 = strlen(p0);
    memcpy(bad_p0, p0, l0);
    bad_p0[l0 - 2U] ^= 0x01U;
    int tamper_rej = (hfs4_verify_page_bytes(bad_p0, l0, leaves) == HFS4_TAMPER_DETECTED);
    hfs4_sha256(bad_p0, l0, leaves);
    hfs4_merkle_root(leaves, 2U, root1);
    int merkle_diff = (memcmp(root0, root1, 32ULL) != 0);

    /* 2. Verify capability mint/verify + wrong tenant + stale epoch */
    uint8_t nonce[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    uint8_t cap[16];
    hfs4_mint_cap(1U, 3U, root0, nonce, cap);
    int cap_ok = (hfs4_verify_cap(1U, 1U, 3U, 3U, root0, nonce, cap) == HFS4_OK);
    int tid_blk = (hfs4_verify_cap(2U, 1U, 3U, 3U, root0, nonce, cap) == HFS4_TENANT_CAP_DENIED);
    int ep_blk = (hfs4_verify_cap(1U, 1U, 2U, 3U, root0, nonce, cap) == HFS4_STALE_EPOCH_BLOCKED);

    /* 3. Verify T^128 relational binding & unbinding */
    int16_t edge[HFS4_TORUS_DIM], rec[HFS4_TORUS_DIM], obj_true[HFS4_TORUS_DIM], obj_fake[HFS4_TORUS_DIM];
    hfs4_torus_bind_edge("Lyra", "routes_to", "Cedar", edge);
    hfs4_torus_unbind_object(edge, "Lyra", "routes_to", rec);
    hfs4_torus_encode_text("Cedar", 5ULL, obj_true);
    hfs4_torus_encode_text("Falcon", 6ULL, obj_fake);
    float sim_true = hfs4_torus_similarity(rec, obj_true);
    float sim_fake = hfs4_torus_similarity(rec, obj_fake);
    int torus_ok = (sim_true > 0.99f && sim_fake < 0.30f);

    int ok = page_ok && tamper_rej && merkle_diff && cap_ok && tid_blk && ep_blk && torus_ok;
    if (json_out && json_cap > 0ULL) {
        snprintf(json_out, json_cap,
                 "{\"plugin\":\"holo_torus_v4\",\"format\":\"HFS4_v4\",\"torus_dim\":%u,"
                 "\"merkle_tamper_rejected\":%s,\"cap_enforced\":%s,\"stale_epoch_blocked\":%s,"
                 "\"torus_unbind_true\":%.4f,\"torus_unbind_fake\":%.4f,\"passed\":%s}",
                 HFS4_TORUS_DIM,
                 (tamper_rej && merkle_diff) ? "true" : "false",
                 (cap_ok && tid_blk) ? "true" : "false",
                 ep_blk ? "true" : "false",
                 sim_true, sim_fake, ok ? "true" : "false");
    }
    return ok ? HFS4_OK : -1;
}

static const CatosPluginDescriptor HFS4_DESC = {
    CATOS_PLUGIN_ABI_VERSION,
    "holo_torus_v4",
    "4.0.0",
    CATOS_PLUGIN_KIND_HOLO_CODEC,
    CATOS_CAP_CPU_X86_BASE,
    hfs4_plugin_selftest,
    hfs4_plugin_exec
};

const CatosPluginDescriptor *catos_plugin_describe(void) {
    return &HFS4_DESC;
}
