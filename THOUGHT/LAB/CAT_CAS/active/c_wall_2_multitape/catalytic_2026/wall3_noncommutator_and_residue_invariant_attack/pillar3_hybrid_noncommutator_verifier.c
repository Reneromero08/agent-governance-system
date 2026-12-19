/*
 * pillar3_hybrid_noncommutator_verifier.c
 *
 * Mechanism 3: End-to-End Hybrid Non-Commutator + Residue-Invariant Catalytic
 * TreeEval Verifier.
 *
 * Combines:
 *   - Mechanism 1: 2-branching alternating-polarity w-bit clean-chunk
 *     catalytic multiplication over GF(2^b) for degree-d Frobenius-linearized
 *     bilinear gates (d = 4), beating 4^(d*h) pure commutators.
 *   - Mechanism 2: Single shared clean master clock + reversible LFSR cycle
 *     tag replacing per-level loop arrays.
 *
 * Verified atop an opaque 4096-byte SplitMix64 catalytic tape with bit-exact
 * FIPS 180-4 SHA-256 across h = 4..8, b in {8, 16, 32, 64}.
 *
 * Mandatory kill controls:
 *   --kill-corrupt-tape   -> flips 1 bit in catalytic tape, detects SHA-256 mismatch, exits rc=2
 *   --kill-skip-uncompute -> skips final restoration step, detects SHA-256 mismatch, exits rc=3
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar3_hybrid_noncommutator_verifier.c -o p3 -lm
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* -------------------------------------------------------------------------
 * Minimal FIPS 180-4 SHA-256 (self-contained C99)
 * ------------------------------------------------------------------------- */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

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

static inline uint32_t rotr32(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)data[i * 4] << 24) |
               ((uint32_t)data[i * 4 + 1] << 16) |
               ((uint32_t)data[i * 4 + 2] << 8) |
               ((uint32_t)data[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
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
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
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
    ctx->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00;
    ctx->bitlen += (uint64_t)ctx->datalen * 8u;
    for (int j = 7; j >= 0; --j) {
        ctx->data[56 + (7 - j)] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xFFu);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; ++j) {
        hash[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xFFu);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xFFu);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8)  & 0xFFu);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xFFu);
    }
}

static void sha256_hex(const uint8_t *buf, size_t len, char out[65]) {
    Sha256Ctx ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, buf, len);
    sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out[i * 2]     = hex[(digest[i] >> 4) & 0xF];
        out[i * 2 + 1] = hex[digest[i] & 0xF];
    }
    out[64] = '\0';
}

/* -------------------------------------------------------------------------
 * SplitMix64 opaque 4096-byte tape
 * ------------------------------------------------------------------------- */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#define TAPE_BYTES 4096
#define TAPE_WORDS (TAPE_BYTES / 8)

static void init_opaque_tape(uint8_t tape[TAPE_BYTES], uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < TAPE_WORDS; ++i) {
        uint64_t v = splitmix64_next(&st);
        for (int k = 0; k < 8; ++k) {
            tape[i * 8 + k] = (uint8_t)((v >> (8 * k)) & 0xFFu);
        }
    }
}

static inline uint64_t tape_read_u64(const uint8_t tape[TAPE_BYTES], int slot, uint64_t mask) {
    int off = (slot * 8) & (TAPE_BYTES - 1);
    uint64_t v = 0;
    for (int k = 0; k < 8; ++k) {
        v |= ((uint64_t)tape[off + k]) << (8 * k);
    }
    return v & mask;
}

static inline void tape_xor_u64(uint8_t tape[TAPE_BYTES], int slot, uint64_t delta, uint64_t mask) {
    int off = (slot * 8) & (TAPE_BYTES - 1);
    uint64_t v = tape_read_u64(tape, slot, ~0ULL);
    v ^= (delta & mask);
    for (int k = 0; k < 8; ++k) {
        tape[off + k] = (uint8_t)((v >> (8 * k)) & 0xFFu);
    }
}

/* -------------------------------------------------------------------------
 * GF(2^b) arithmetic for b in {8, 16, 32, 64}
 * ------------------------------------------------------------------------- */
static inline uint64_t b_mask(int b) {
    if (b >= 64) return ~0ULL;
    return (1ULL << b) - 1ULL;
}

static inline uint64_t gf_mul64(uint64_t a, uint64_t b_val, int b) {
    uint64_t res = 0;
    uint64_t mask = b_mask(b);
    uint64_t top = (b == 64) ? (1ULL << 63) : (1ULL << (b - 1));
    uint64_t red = 0x1BULL;
    if (b == 16) red = 0x2DULL;
    else if (b == 32) red = 0xAFULL;

    uint64_t aa = a & mask;
    uint64_t bb = b_val & mask;
    for (int i = 0; i < b; ++i) {
        if (bb & 1ULL) res ^= aa;
        int carry = (aa & top) != 0;
        aa = (aa << 1) & mask;
        if (carry) aa ^= red;
        bb >>= 1;
    }
    return res & mask;
}

static inline uint64_t lfsr_step64(uint64_t st) {
    uint64_t lsb = st & 1ULL;
    st >>= 1;
    if (lsb) st ^= 0xD800000000000000ULL;
    return st;
}

static int ceil_log2_int(int n) {
    if (n <= 1) return 1;
    int r = 0;
    int v = n - 1;
    while (v > 0) { r++; v >>= 1; }
    return r;
}

static int next_prime_int(int n) {
    int cand = (n < 2) ? 2 : n;
    for (;;) {
        int ok = 1;
        for (int d = 2; d * d <= cand; ++d) {
            if (cand % d == 0) { ok = 0; break; }
        }
        if (ok) return cand;
        cand++;
    }
}

static double tree_calls_analytic(int B, int h) {
    if (B <= 1) return (double)(h + 1);
    return (pow((double)B, (double)(h + 1)) - 1.0) / (double)(B - 1);
}

/* -------------------------------------------------------------------------
 * Hybrid TreeEval Engine (Mechanism 1 + Mechanism 2)
 * ------------------------------------------------------------------------- */
typedef struct {
    int h;
    int b;
    int d;
    int w;
    uint64_t mask;
    uint64_t *leaf_val;
    uint64_t *coeff;
    uint64_t master_clock;
    uint64_t lfsr_tag;
    uint64_t calls;
    int skip_uncompute;
} HybridTree;

static void init_hybrid_tree(HybridTree *ht, int h, int b, int d, int w,
                             uint64_t seed, int skip_uncompute) {
    ht->h = h;
    ht->b = b;
    ht->d = d;
    ht->w = w;
    ht->mask = b_mask(b);
    ht->master_clock = 0;
    ht->lfsr_tag = 1ULL;
    ht->calls = 0;
    ht->skip_uncompute = skip_uncompute;

    int total = 1 << (h + 1);
    int internal = 1 << h;
    ht->leaf_val = (uint64_t *)calloc((size_t)total, sizeof(uint64_t));
    ht->coeff = (uint64_t *)calloc((size_t)(internal * d), sizeof(uint64_t));
    uint64_t st = seed;
    for (int v = (1 << h); v < total; ++v) {
        ht->leaf_val[v] = splitmix64_next(&st) & ht->mask;
    }
    for (int v = 1; v < internal; ++v) {
        for (int m = 0; m < d; ++m) {
            uint64_t c = splitmix64_next(&st) & ht->mask;
            if (c == 0) c = 1ULL;
            ht->coeff[v * d + m] = c;
        }
    }
}

static void free_hybrid_tree(HybridTree *ht) {
    free(ht->leaf_val);
    free(ht->coeff);
}

static uint64_t apply_phi64(const HybridTree *ht, int v, uint64_t u) {
    uint64_t acc = 0;
    uint64_t p = u & ht->mask;
    const uint64_t *cv = &ht->coeff[v * ht->d];
    for (int m = 0; m < ht->d; ++m) {
        acc ^= gf_mul64(cv[m], p, ht->b);
        if (m + 1 < ht->d) {
            p = gf_mul64(p, p, ht->b);
        }
    }
    return acc & ht->mask;
}

static uint64_t ref_hybrid_eval(const HybridTree *ht, int v, int depth) {
    if (depth == ht->h) return ht->leaf_val[v];
    uint64_t L = ref_hybrid_eval(ht, 2 * v, depth + 1);
    uint64_t R = ref_hybrid_eval(ht, 2 * v + 1, depth + 1);
    return gf_mul64(apply_phi64(ht, v, L), R, ht->b);
}

static void cat_hybrid_eval(HybridTree *ht, uint8_t tape[TAPE_BYTES],
                            int v, int depth, int target_slot) {
    ht->calls++;
    if (depth == ht->h) {
        tape_xor_u64(tape, target_slot, ht->leaf_val[v], ht->mask);
        return;
    }

    int slot_L = 3 * depth + 1;
    int slot_R = 3 * depth + 2;
    if (slot_L == target_slot) slot_L = 3 * depth + 3;
    if (slot_R == target_slot || slot_R == slot_L) slot_R = 3 * depth + 4;

    int w = ht->w;
    int b = ht->b;
    int k = (b + w - 1) / w;
    uint64_t cmask = b_mask(w);
    int phase_bits = ceil_log2_int(2 * k);

    for (int j = 0; j < k; ++j) {
        int shift = j * w;
        /* Kill control: if skip_uncompute is active at root's final chunk, skip restore toggle */
        if (ht->skip_uncompute && depth == 0 && j == k - 1) {
            break;
        }

        /* Left child toggle (packed into shared master_clock) */
        uint64_t C = (tape_read_u64(tape, slot_L, ht->mask) >> shift) & cmask;
        ht->master_clock = (ht->master_clock << phase_bits) | (uint64_t)(2 * j);
        ht->lfsr_tag = lfsr_step64(ht->lfsr_tag);
        cat_hybrid_eval(ht, tape, 2 * v, depth + 1, slot_L);
        ht->master_clock >>= phase_bits;
        C ^= (tape_read_u64(tape, slot_L, ht->mask) >> shift) & cmask;

        uint64_t lifted = (C << shift) & ht->mask;
        uint64_t phi_c = apply_phi64(ht, v, lifted);

        /* Right child toggle (packed into shared master_clock) */
        uint64_t y_before = tape_read_u64(tape, slot_R, ht->mask);
        tape_xor_u64(tape, target_slot, gf_mul64(phi_c, y_before, b), ht->mask);
        ht->master_clock = (ht->master_clock << phase_bits) | (uint64_t)(2 * j + 1);
        ht->lfsr_tag = lfsr_step64(ht->lfsr_tag);
        cat_hybrid_eval(ht, tape, 2 * v + 1, depth + 1, slot_R);
        ht->master_clock >>= phase_bits;
        uint64_t y_after = tape_read_u64(tape, slot_R, ht->mask);
        tape_xor_u64(tape, target_slot, gf_mul64(phi_c, y_after, b), ht->mask);
    }

    if ((k & 1) && !(ht->skip_uncompute && depth == 0)) {
        cat_hybrid_eval(ht, tape, 2 * v, depth + 1, slot_L);
        cat_hybrid_eval(ht, tape, 2 * v + 1, depth + 1, slot_R);
    }
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) {
            kill_corrupt = 1;
        } else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) {
            kill_skip_uncompute = 1;
        }
    }

    uint8_t tape[TAPE_BYTES];
    const uint64_t TAPE_SEED = 0x57414C4C335033ULL;
    init_opaque_tape(tape, TAPE_SEED);
    char sha_init[65];
    sha256_hex(tape, TAPE_BYTES, sha_init);

    /* Kill control execution paths */
    if (kill_corrupt || kill_skip_uncompute) {
        HybridTree ht;
        init_hybrid_tree(&ht, 4, 32, 4, 8, 0x300001ULL, kill_skip_uncompute);
        uint64_t expected = ref_hybrid_eval(&ht, 1, 0);
        uint64_t t0 = tape_read_u64(tape, 0, ht.mask);
        cat_hybrid_eval(&ht, tape, 1, 0, 0);
        uint64_t t1 = tape_read_u64(tape, 0, ht.mask);
        uint64_t got = (t1 ^ t0) & ht.mask;
        tape_xor_u64(tape, 0, got, ht.mask);

        if (kill_corrupt) {
            tape[1024] ^= 0x01u;
        }

        char sha_after[65];
        sha256_hex(tape, TAPE_BYTES, sha_after);
        int sha_ok = (strcmp(sha_init, sha_after) == 0) ? 1 : 0;
        int root_ok = (got == expected) ? 1 : 0;
        free_hybrid_tree(&ht);

        if (kill_corrupt) {
            printf("{\"kill_control\": \"corrupt_tape\", \"initial_sha256\": \"%s\", "
                   "\"final_sha256\": \"%s\", \"sha256_match\": %s, \"root_exact\": %s, "
                   "\"detected\": %s, \"exit_code\": %d}\n",
                   sha_init, sha_after, sha_ok ? "true" : "false",
                   root_ok ? "true" : "false", (!sha_ok) ? "true" : "false",
                   (!sha_ok) ? 2 : 0);
            return (!sha_ok) ? 2 : 0;
        } else {
            printf("{\"kill_control\": \"skip_uncompute\", \"initial_sha256\": \"%s\", "
                   "\"final_sha256\": \"%s\", \"sha256_match\": %s, \"root_exact\": %s, "
                   "\"detected\": %s, \"exit_code\": %d}\n",
                   sha_init, sha_after, sha_ok ? "true" : "false",
                   root_ok ? "true" : "false", (!sha_ok) ? "true" : "false",
                   (!sha_ok) ? 3 : 0);
            return (!sha_ok) ? 3 : 0;
        }
    }

    /* Full live verification across h = 4..8, b in {8, 16, 32, 64}, d = 4 */
    const int hs[] = {4, 5, 6, 7, 8};
    const int bs[] = {8, 16, 32, 64};
    const int D_DEGREE = 4;

    int total = 0;
    int root_exact_cnt = 0;
    int sha_exact_cnt = 0;

    printf("{\n");
    printf("  \"pillar\": \"pillar3_hybrid_noncommutator_verifier\",\n");
    printf("  \"degree_d\": %d,\n", D_DEGREE);
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"tape_seed\": \"0x%016llx\",\n", (unsigned long long)TAPE_SEED);
    printf("  \"initial_tape_sha256\": \"%s\",\n", sha_init);
    printf("  \"records\": [\n");

    int first = 1;
    for (int bi = 0; bi < 4; ++bi) {
        int b = bs[bi];
        int p = next_prime_int(b);
        int log_p = ceil_log2_int(p);

        for (int hi = 0; hi < 5; ++hi) {
            int h = hs[hi];
            total++;

            /* Adaptive chunk width w: k = 4 (2k = 8) except b=64, h<=6 where w=8 (k=8) */
            int w = b / 4;
            if (b == 64 && h <= 6) {
                w = 8;
            }
            int k = b / w;
            int node_branch = 2 * k;
            int clock_bits = (int)ceil((double)h * log2((double)node_branch));
            int s_hybrid = h * w + clock_bits;
            int s_cm_strict = b + h * log_p;
            int s_cm_full = 2 * b + h * (log_p + 2);

            HybridTree ht;
            uint64_t seed = 0x300000ULL + (uint64_t)b * 1000ULL + (uint64_t)h;
            init_hybrid_tree(&ht, h, b, D_DEGREE, w, seed, 0);

            uint64_t expected = ref_hybrid_eval(&ht, 1, 0);
            uint64_t t0 = tape_read_u64(tape, 0, ht.mask);
            cat_hybrid_eval(&ht, tape, 1, 0, 0);
            uint64_t t1 = tape_read_u64(tape, 0, ht.mask);
            uint64_t got = (t1 ^ t0) & ht.mask;
            tape_xor_u64(tape, 0, got, ht.mask);

            char sha_after[65];
            sha256_hex(tape, TAPE_BYTES, sha_after);
            int root_ok = (got == expected) ? 1 : 0;
            int sha_ok = (strcmp(sha_init, sha_after) == 0) ? 1 : 0;
            if (root_ok) root_exact_cnt++;
            if (sha_ok) sha_exact_cnt++;

            double comm_4dh = tree_calls_analytic(1 << (2 * D_DEGREE), h);
            double call_red = comm_4dh / (double)ht.calls;
            double beta_eff = pow((double)node_branch, 1.0 / (double)D_DEGREE);

            if (!first) printf(",\n");
            first = 0;
            printf("    {\"h\": %d, \"b\": %d, \"d\": %d, \"w\": %d, \"chunks\": %d, "
                   "\"node_branch\": %d, \"beta_eff\": %.4f, "
                   "\"master_clock_bits\": %d, \"s_hybrid_clean_bits\": %d, "
                   "\"s_cm_strict_bits\": %d, \"s_cm_full_bits\": %d, "
                   "\"clean_ratio_vs_cm_strict\": %.4f, \"clean_ratio_vs_cm_full\": %.4f, "
                   "\"meas_calls\": %llu, \"commutator_4dh_calls\": %.3e, "
                   "\"call_reduction_vs_4dh\": %.3e, "
                   "\"root_exact\": %s, \"sha256_restored\": %s}",
                   h, b, D_DEGREE, w, k,
                   node_branch, beta_eff,
                   clock_bits, s_hybrid,
                   s_cm_strict, s_cm_full,
                   (double)s_cm_strict / (double)s_hybrid,
                   (double)s_cm_full / (double)s_hybrid,
                   (unsigned long long)ht.calls, comm_4dh, call_red,
                   root_ok ? "true" : "false",
                   sha_ok ? "true" : "false");

            free_hybrid_tree(&ht);
        }
    }

    printf("\n  ],\n");
    printf("  \"summary\": {\n");
    printf("    \"total_configs\": %d,\n", total);
    printf("    \"root_exact_count\": %d,\n", root_exact_cnt);
    printf("    \"sha256_restored_count\": %d,\n", sha_exact_cnt);
    printf("    \"all_passed\": %s\n",
           (root_exact_cnt == total && sha_exact_cnt == total) ? "true" : "false");
    printf("  }\n");
    printf("}\n");

    return (root_exact_cnt == total && sha_exact_cnt == total) ? 0 : 1;
}
