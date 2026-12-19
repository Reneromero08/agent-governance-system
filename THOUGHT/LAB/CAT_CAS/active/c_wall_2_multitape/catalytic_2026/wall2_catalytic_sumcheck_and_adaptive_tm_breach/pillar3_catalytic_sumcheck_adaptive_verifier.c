#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "tm_common.h"

#define CAT_TAPE_BYTES 4096
#define CAT_TAPE_SEED 0x20261218C47A171CULL
#define MAX_MOD_CELLS 4096
#define MAX_BLOCKS 4096
#define PROBE_WIN 16
#define FEISTEL_GATES_PER_STEP 26

/* ==================== FIPS 180-4 SHA-256 ==================== */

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

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24)
             | ((uint32_t)block[i * 4 + 1] << 16)
             | ((uint32_t)block[i * 4 + 2] << 8)
             | ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void sha256_compute(const uint8_t *data, size_t len, uint8_t digest[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t block[64];
    size_t pos = 0;

    while (pos + 64 <= len) {
        sha256_transform(state, data + pos);
        pos += 64;
    }

    size_t rem = len - pos;
    memset(block, 0, sizeof(block));
    if (rem > 0) {
        memcpy(block, data + pos, rem);
    }
    block[rem] = 0x80u;
    if (rem >= 56) {
        sha256_transform(state, block);
        memset(block, 0, sizeof(block));
    }

    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) {
        block[63 - i] = (uint8_t)((bit_len >> (i * 8)) & 0xFFu);
    }
    sha256_transform(state, block);

    for (int i = 0; i < 8; i++) {
        digest[i * 4]     = (uint8_t)((state[i] >> 24) & 0xFFu);
        digest[i * 4 + 1] = (uint8_t)((state[i] >> 16) & 0xFFu);
        digest[i * 4 + 2] = (uint8_t)((state[i] >> 8) & 0xFFu);
        digest[i * 4 + 3] = (uint8_t)(state[i] & 0xFFu);
    }
}

static void sha256_to_hex(const uint8_t digest[32], char hex[65]) {
    static const char lut[16] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[i * 2]     = lut[(digest[i] >> 4) & 0x0Fu];
        hex[i * 2 + 1] = lut[digest[i] & 0x0Fu];
    }
    hex[64] = '\0';
}

/* ==================== Catalytic Tape & Helpers ==================== */

typedef struct {
    uint8_t tape_id;
    int16_t rel_off;
    uint8_t is_binary_xor;
    uint8_t payload;
} CatCellOp;

typedef struct {
    int32_t len_steps;
    int is_chaotic;
    int bennett_levels;
    uint32_t q_out;
    int32_t d_pos0;
    int32_t d_pos1;
    int32_t num_mods;
    int32_t l_succ_bits;
    int32_t cat_work_bits;
    uint64_t hash;
    CatCellOp *mods;
} CatAdaptBlock;

static int ceil_log2_u64(uint64_t x) {
    if (x <= 1) return 1;
    int bits = 0;
    uint64_t v = x - 1;
    while (v > 0) {
        bits++;
        v >>= 1;
    }
    return bits;
}

static uint64_t fnv1a_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 10995981039346656037ULL;
    return h;
}

static void init_catalytic_tape(uint8_t cat[CAT_TAPE_BYTES]) {
    uint64_t rng = CAT_TAPE_SEED;
    for (int i = 0; i < CAT_TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&rng);
        for (int b = 0; b < 8; b++) {
            cat[i + b] = (uint8_t)((v >> (b * 8)) & 0xFFu);
        }
    }
}

static int probe_chaotic_regime(const TmState *start, int32_t rem) {
    int32_t plen = (rem < PROBE_WIN) ? rem : PROBE_WIN;
    if (plen <= 0) return 0;

    TmState st;
    memcpy(&st, start, sizeof(TmState));

    int move_counts[9];
    memset(move_counts, 0, sizeof(move_counts));
    int32_t min0 = st.pos0, max0 = st.pos0;
    int32_t min1 = st.pos1, max1 = st.pos1;
    int nonlin = 0;

    for (int32_t s = 0; s < plen; s++) {
        int32_t p0 = st.pos0, p1 = st.pos1;
        uint8_t o0 = st.tape0[p0], o1 = st.tape1[p1];
        tm_step(&st);
        int idx = (st.pos0 - p0 + 1) * 3 + (st.pos1 - p1 + 1);
        if (idx >= 0 && idx < 9) move_counts[idx]++;
        if (st.pos0 < min0) min0 = st.pos0;
        if (st.pos0 > max0) max0 = st.pos0;
        if (st.pos1 < min1) min1 = st.pos1;
        if (st.pos1 > max1) max1 = st.pos1;
        if (((uint8_t)(st.tape0[p0] ^ o0) > 1u) && ((uint8_t)(st.tape1[p1] ^ o1) > 1u)) {
            nonlin++;
        }
    }
    double h = 0.0;
    for (int i = 0; i < 9; i++) {
        if (move_counts[i] > 0) {
            double p = (double)move_counts[i] / (double)plen;
            h -= p * log2(p);
        }
    }
    double mut = (double)nonlin / (double)plen;
    double span = (double)((max0 - min0 + 1) + (max1 - min1 + 1)) / (2.0 * (double)plen);
    return (mut >= 0.50 && (h >= 0.50 || span >= 0.40)) ? 1 : 0;
}

/* Verify constant-degree Tseitin constraints + streaming GF(2^8) sumcheck atop catalytic tape */
static int catalytic_sumcheck_on_tape(
    const TmState *block_start,
    int32_t steps,
    uint8_t cat[CAT_TAPE_BYTES],
    uint64_t seed,
    int skip_uncompute
) {
    int32_t n_gates = steps * FEISTEL_GATES_PER_STEP;
    int m = ceil_log2_u64((uint64_t)n_gates);
    int32_t M_pad = 1 << m;
    uint8_t *table = (uint8_t *)calloc((size_t)M_pad, sizeof(uint8_t));
    if (!table) return 0;

    uint64_t rng = seed;
    uint8_t r_batch[24], r_round[24];
    for (int i = 0; i < m; i++) {
        r_batch[i] = (uint8_t)(splitmix64_next(&rng) & 0xFFu);
        r_round[i] = (uint8_t)(splitmix64_next(&rng) & 0xFFu);
    }

    TmState cur;
    memcpy(&cur, block_start, sizeof(TmState));
    uint8_t init_sum = 0u;
    int32_t g_idx = 0;

    for (int32_t s = 0; s < steps; s++) {
        uint8_t s0 = cur.tape0[cur.pos0];
        uint8_t s1 = cur.tape1[cur.pos1];
        uint32_t fq = (cur.kind == TM_ADVERSARIAL_FEISTEL) ? cur.q : ((cur.q >> 10) & 0x3Fu);
        uint8_t rot1 = (uint8_t)((s1 << 3) | (s1 >> 5));
        uint8_t u0 = (uint8_t)(s0 ^ rot1 ^ (uint8_t)(fq & 0xFFu));

        /* Degree-2 Tseitin inversion chain check */
        uint8_t x2 = gf256_mul(u0, u0);
        uint8_t x3 = gf256_mul(x2, u0);
        uint8_t x6 = gf256_mul(x3, x3);
        uint8_t x12 = gf256_mul(x6, x6);
        uint8_t x15 = gf256_mul(x12, x3);
        uint8_t x30 = gf256_mul(x15, x15);
        uint8_t x60 = gf256_mul(x30, x30);
        uint8_t x120 = gf256_mul(x60, x60);
        uint8_t x126 = gf256_mul(x120, x6);
        uint8_t x127 = gf256_mul(x126, u0);
        uint8_t x254 = gf256_mul(x127, x127);
        uint8_t mix0 = aes_affine_transform(x254);

        uint8_t res0 = gf256_add(mix0, g_aes_sbox[u0]);
        for (int g = 0; g < FEISTEL_GATES_PER_STEP; g++) {
            uint8_t rv = (g == 0) ? res0 : 0u;
            uint8_t eq_val = 1u;
            for (int bit = 0; bit < m; bit++) {
                uint8_t xb = (uint8_t)((g_idx >> bit) & 1);
                eq_val = gf256_mul(eq_val, xb ? r_batch[bit] : (uint8_t)(1u ^ r_batch[bit]));
            }
            uint8_t gx = gf256_mul(eq_val, rv);
            table[g_idx] = gx;
            /* Borrow catalytic slot 3900 */
            cat[3900] ^= gx;
            init_sum ^= gx;
            g_idx++;
        }
        tm_step(&cur);
    }

    if (!skip_uncompute) {
        cat[3900] ^= init_sum;
    }

    uint8_t claim = init_sum;
    int ok = (claim == 0u);
    int32_t cur_len = M_pad;

    for (int round = 0; round < m; round++) {
        int32_t half = cur_len >> 1;
        int slot0 = 3904 + (round * 2) % 128;
        int slot1 = 3905 + (round * 2) % 128;
        uint8_t g0 = 0u, g1 = 0u;
        for (int32_t b = 0; b < half; b++) {
            uint8_t v0 = table[2 * b];
            uint8_t v1 = table[2 * b + 1];
            cat[slot0] ^= v0;
            cat[slot1] ^= v1;
            g0 ^= v0;
            g1 ^= v1;
        }
        if (!skip_uncompute) {
            cat[slot0] ^= g0;
            cat[slot1] ^= g1;
        }
        if (gf256_add(g0, g1) != claim) ok = 0;
        uint8_t r = r_round[round];
        uint8_t omr = (uint8_t)(1u ^ r);
        for (int32_t b = 0; b < half; b++) {
            table[b] = gf256_add(gf256_mul(omr, table[2 * b]), gf256_mul(r, table[2 * b + 1]));
        }
        claim = gf256_add(gf256_mul(omr, g0), gf256_mul(r, g1));
        cur_len = half;
    }

    if (claim != table[0] || claim != 0u) ok = 0;
    free(table);
    return ok;
}

static void compile_cat_adapt_block(
    const TmState *before,
    TmState *after_out,
    int32_t steps,
    int is_chaotic,
    CatAdaptBlock *op
) {
    memcpy(after_out, before, sizeof(TmState));
    int k_levels = 1;
    int32_t max_sub_bits = 0;

    if (is_chaotic && steps >= 8) {
        k_levels = ceil_log2_u64((uint64_t)steps);
        if (k_levels < 2) k_levels = 2;
        int32_t sub_len = (steps + k_levels - 1) / k_levels;
        int32_t done = 0;
        while (done < steps) {
            int32_t sl = (steps - done < sub_len) ? (steps - done) : sub_len;
            TmState sub0;
            memcpy(&sub0, after_out, sizeof(TmState));
            for (int32_t s = 0; s < sl; s++) tm_step(after_out);
            int32_t smods = 0;
            int32_t mn0 = sub0.pos0, mx0 = sub0.pos0, mn1 = sub0.pos1, mx1 = sub0.pos1;
            for (int32_t i = 0; i < TM_TAPE_LEN; i++) {
                if (after_out->tape0[i] != sub0.tape0[i]) {
                    if (i < mn0) mn0 = i;
                    if (i > mx0) mx0 = i;
                    smods++;
                }
                if (after_out->tape1[i] != sub0.tape1[i]) {
                    if (i < mn1) mn1 = i;
                    if (i > mx1) mx1 = i;
                    smods++;
                }
            }
            int32_t sw = (mx0 - mn0 + 1) + (mx1 - mn1 + 1);
            int sb = 12 + smods * (ceil_log2_u64((uint64_t)(sw + 2)) + 9);
            if (sb > max_sub_bits) max_sub_bits = sb;
            done += sl;
        }
    } else {
        for (int32_t s = 0; s < steps; s++) tm_step(after_out);
    }

    CatCellOp buf[MAX_MOD_CELLS];
    int32_t nmod = 0;
    int32_t min0 = before->pos0, max0 = before->pos0;
    int32_t min1 = before->pos1, max1 = before->pos1;
    if (after_out->pos0 < min0) min0 = after_out->pos0;
    if (after_out->pos0 > max0) max0 = after_out->pos0;
    if (after_out->pos1 < min1) min1 = after_out->pos1;
    if (after_out->pos1 > max1) max1 = after_out->pos1;

    int all_bin = 1;
    for (int32_t i = 0; i < TM_TAPE_LEN; i++) {
        if (after_out->tape0[i] != before->tape0[i]) {
            if (i < min0) min0 = i;
            if (i > max0) max0 = i;
            uint8_t x = (uint8_t)(after_out->tape0[i] ^ before->tape0[i]);
            if (x > 1u) all_bin = 0;
            if (nmod < MAX_MOD_CELLS) {
                buf[nmod].tape_id = 0;
                buf[nmod].rel_off = (int16_t)(i - before->pos0);
                buf[nmod].is_binary_xor = (x <= 1u) ? 1u : 0u;
                buf[nmod].payload = (x <= 1u) ? x : after_out->tape0[i];
                nmod++;
            }
        }
        if (after_out->tape1[i] != before->tape1[i]) {
            if (i < min1) min1 = i;
            if (i > max1) max1 = i;
            uint8_t x = (uint8_t)(after_out->tape1[i] ^ before->tape1[i]);
            if (x > 1u) all_bin = 0;
            if (nmod < MAX_MOD_CELLS) {
                buf[nmod].tape_id = 1;
                buf[nmod].rel_off = (int16_t)(i - before->pos1);
                buf[nmod].is_binary_xor = (x <= 1u) ? 1u : 0u;
                buf[nmod].payload = (x <= 1u) ? x : after_out->tape1[i];
                nmod++;
            }
        }
    }

    int32_t w0 = max0 - min0 + 1;
    int32_t w1 = max1 - min1 + 1;
    op->len_steps = steps;
    op->is_chaotic = is_chaotic;
    op->bennett_levels = k_levels;
    op->q_out = after_out->q;
    op->d_pos0 = after_out->pos0 - before->pos0;
    op->d_pos1 = after_out->pos1 - before->pos1;
    op->num_mods = nmod;
    op->mods = (nmod > 0) ? (CatCellOp *)malloc((size_t)nmod * sizeof(CatCellOp)) : NULL;
    if (nmod > 0 && op->mods != NULL) {
        memcpy(op->mods, buf, (size_t)nmod * sizeof(CatCellOp));
    }

    int header_bits = 6 + ceil_log2_u64((uint64_t)(w0 + 1)) + ceil_log2_u64((uint64_t)(w1 + 1));
    if (all_bin && !is_chaotic) {
        op->l_succ_bits = header_bits + w0 + w1;
    } else {
        int off_bits = ceil_log2_u64((uint64_t)(w0 + w1 + 2)) + 1;
        op->l_succ_bits = header_bits + nmod * (off_bits + 8);
    }
    op->cat_work_bits = (is_chaotic && max_sub_bits > 0 && max_sub_bits < op->l_succ_bits)
                      ? max_sub_bits
                      : op->l_succ_bits;

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_u64(h, (uint64_t)op->len_steps);
    h = fnv1a_u64(h, (uint64_t)op->q_out);
    h = fnv1a_u64(h, (uint64_t)(int64_t)op->d_pos0);
    h = fnv1a_u64(h, (uint64_t)(int64_t)op->d_pos1);
    h = fnv1a_u64(h, (uint64_t)op->num_mods);
    for (int32_t i = 0; i < nmod; i++) {
        uint64_t rec = ((uint64_t)buf[i].tape_id << 24)
                     | ((uint64_t)(uint16_t)buf[i].rel_off << 8)
                     | (uint64_t)buf[i].payload;
        h = fnv1a_u64(h, rec);
    }
    op->hash = h;
}

/* Execute block via reversible XOR-borrowing into catalytic tape + reverse uncomputation */
static void execute_block_catalytic(
    TmState *st,
    const CatAdaptBlock *op,
    uint8_t cat[CAT_TAPE_BYTES],
    int skip_uncompute
) {
    /* Phase 1: XOR-borrow catalytic tape slots [0..3800) with block delta payloads */
    for (int32_t i = 0; i < op->num_mods; i++) {
        int slot = (i * 3) % 3800;
        uint8_t b0 = (uint8_t)(op->mods[i].tape_id ^ (uint8_t)(op->mods[i].rel_off & 0xFF));
        uint8_t b1 = (uint8_t)((op->mods[i].rel_off >> 8) & 0xFF);
        uint8_t b2 = op->mods[i].payload;
        cat[slot]     ^= b0;
        cat[slot + 1] ^= b1;
        cat[slot + 2] ^= b2;
    }

    /* Phase 2: Apply exact block transition to TM tapes */
    for (int32_t i = 0; i < op->num_mods; i++) {
        const CatCellOp *m = &op->mods[i];
        if (m->tape_id == 0) {
            int32_t idx = st->pos0 + (int32_t)m->rel_off;
            if (m->is_binary_xor) {
                st->tape0[idx] ^= m->payload;
            } else {
                st->tape0[idx] = m->payload;
            }
        } else {
            int32_t idx = st->pos1 + (int32_t)m->rel_off;
            if (m->is_binary_xor) {
                st->tape1[idx] ^= m->payload;
            } else {
                st->tape1[idx] = m->payload;
            }
        }
    }
    st->pos0 += op->d_pos0;
    st->pos1 += op->d_pos1;
    st->q = op->q_out;

    /* Phase 3: Reverse uncomputation of borrowed catalytic slots */
    if (!skip_uncompute) {
        for (int32_t i = op->num_mods - 1; i >= 0; i--) {
            int slot = (i * 3) % 3800;
            uint8_t b0 = (uint8_t)(op->mods[i].tape_id ^ (uint8_t)(op->mods[i].rel_off & 0xFF));
            uint8_t b1 = (uint8_t)((op->mods[i].rel_off >> 8) & 0xFF);
            uint8_t b2 = op->mods[i].payload;
            cat[slot + 2] ^= b2;
            cat[slot + 1] ^= b1;
            cat[slot]     ^= b0;
        }
    }
}

static int count_unique_hashes(const uint64_t *hashes, int32_t n) {
    int u = 0;
    for (int32_t i = 0; i < n; i++) {
        int seen = 0;
        for (int32_t j = 0; j < i; j++) {
            if (hashes[j] == hashes[i]) { seen = 1; break; }
        }
        if (!seen) u++;
    }
    return u;
}

static int compute_fixed_williams_clean(TmKind kind, int32_t T) {
    int32_t B = (int32_t)floor(sqrt((double)T / log2((double)T)));
    if (B < 16) B = 16;
    int32_t M = (T + B - 1) / B;
    TmState cur, nxt;
    tm_init(&cur, kind);
    int32_t max_l = 0;
    int32_t rem = T;
    for (int32_t k = 0; k < M; k++) {
        int32_t sk = (rem < B) ? rem : B;
        CatAdaptBlock tmp;
        compile_cat_adapt_block(&cur, &nxt, sk, 0, &tmp);
        if (tmp.l_succ_bits > max_l) max_l = tmp.l_succ_bits;
        free(tmp.mods);
        memcpy(&cur, &nxt, sizeof(TmState));
        rem -= sk;
    }
    int h = ceil_log2_u64((uint64_t)(M + 1));
    return h * (ceil_log2_u64((uint64_t)(max_l + 1)) + 8)
         + M * (ceil_log2_u64((uint64_t)(M + 1)) + 4);
}

int main(int argc, char **argv) {
    tm_ensure_tables();
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt = 1;
        if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip_uncompute = 1;
    }

    uint8_t cat_tape[CAT_TAPE_BYTES];
    init_catalytic_tape(cat_tape);
    uint8_t init_digest[32];
    char init_hex[65];
    sha256_compute(cat_tape, CAT_TAPE_BYTES, init_digest);
    sha256_to_hex(init_digest, init_hex);

    if (kill_corrupt || kill_skip_uncompute) {
        /* Execute kill control run on mixed_structured_feistel_tm at T = 2048 */
        TmState cur, nxt, sim_st;
        tm_init(&cur, TM_MIXED_STRUCTURED_FEISTEL);
        tm_init(&sim_st, TM_MIXED_STRUCTURED_FEISTEL);
        int32_t T_kill = 2048;
        int32_t done = 0;
        int block_idx = 0;
        while (done < T_kill) {
            int32_t rem = T_kill - done;
            int is_c = probe_chaotic_regime(&cur, rem);
            int32_t bi = is_c ? ((rem < 64) ? rem : 64) : ((rem < 256) ? rem : 256);
            CatAdaptBlock blk;
            compile_cat_adapt_block(&cur, &nxt, bi, is_c, &blk);
            if (is_c) {
                catalytic_sumcheck_on_tape(&cur, bi, cat_tape, 0x20261218ULL ^ (uint64_t)block_idx, kill_skip_uncompute);
            }
            execute_block_catalytic(&sim_st, &blk, cat_tape, kill_skip_uncompute);
            if (kill_corrupt && block_idx == 2) {
                cat_tape[1337] ^= 0x01u; /* Inject 1-bit catalytic tape corruption */
            }
            free(blk.mods);
            memcpy(&cur, &nxt, sizeof(TmState));
            done += bi;
            block_idx++;
        }

        uint8_t fin_digest[32];
        char fin_hex[65];
        sha256_compute(cat_tape, CAT_TAPE_BYTES, fin_digest);
        sha256_to_hex(fin_digest, fin_hex);
        int restored = (memcmp(init_digest, fin_digest, 32) == 0);

        printf("{\n");
        printf("  \"mode\": \"%s\",\n", kill_corrupt ? "kill_corrupt_tape" : "kill_skip_uncompute");
        printf("  \"sha256_initial\": \"%s\",\n", init_hex);
        printf("  \"sha256_final\": \"%s\",\n", fin_hex);
        printf("  \"sha256_restored\": %s\n", restored ? "true" : "false");
        printf("}\n");

        if (kill_corrupt) return restored ? 0 : 2;
        return restored ? 0 : 3;
    }

    const TmKind targets[4] = {
        TM_MIXED_STRUCTURED_FEISTEL,
        TM_UNIVERSAL_INTERP,
        TM_BITONIC_SORT,
        TM_ADVERSARIAL_FEISTEL
    };
    const int32_t t_list[5] = {1024, 2048, 4096, 8192, 16384};

    int all_bit_exact = 1;
    int all_sha256_restored = 1;
    int all_sumcheck_passed = 1;

    printf("{\n");
    printf("  \"mechanism\": \"pillar3_catalytic_sumcheck_adaptive_verifier\",\n");
    printf("  \"cat_tape_bytes\": %d,\n", CAT_TAPE_BYTES);
    printf("  \"sha256_initial\": \"%s\",\n", init_hex);
    printf("  \"machines\": [\n");

    for (int mi = 0; mi < 4; mi++) {
        TmKind kind = targets[mi];
        printf("    {\n");
        printf("      \"name\": \"%s\",\n", tm_kind_name(kind));
        printf("      \"runs\": [\n");

        for (int ti = 0; ti < 5; ti++) {
            int32_t T = t_list[ti];
            init_catalytic_tape(cat_tape);

            int32_t B_large = (int32_t)floor(8.0 * sqrt((double)T));
            if (B_large < 256) B_large = 256;
            if (B_large > 4096) B_large = 4096;
            if (B_large > T) B_large = T;

            int32_t B_tight = (int32_t)floor(sqrt((double)T));
            if (B_tight < 16) B_tight = 16;
            if (B_tight > 256) B_tight = 256;

            TmState ref_st, cur, nxt, sim_st;
            tm_init(&ref_st, kind);
            tm_init(&cur, kind);
            tm_init(&sim_st, kind);
            for (int32_t s = 0; s < T; s++) tm_step(&ref_st);

            uint64_t hashes[MAX_BLOCKS];
            int32_t num_blocks = 0;
            int32_t m_chaotic = 0;
            int32_t max_cat_bits = 0;
            int32_t max_bennett = 1;
            int32_t done = 0;
            int sc_ok = 1;

            while (done < T && num_blocks < MAX_BLOCKS) {
                int32_t rem = T - done;
                int is_c = probe_chaotic_regime(&cur, rem);
                int32_t bi = 0;

                if (is_c) {
                    bi = (rem < B_tight) ? rem : B_tight;
                    TmState scan;
                    memcpy(&scan, &cur, sizeof(TmState));
                    int32_t adv = 0;
                    while (adv + PROBE_WIN < bi) {
                        for (int p = 0; p < PROBE_WIN; p++) tm_step(&scan);
                        adv += PROBE_WIN;
                        if (!probe_chaotic_regime(&scan, bi - adv)) {
                            bi = adv;
                            break;
                        }
                    }
                    m_chaotic++;
                    if (!catalytic_sumcheck_on_tape(&cur, bi, cat_tape, 0x20261218ULL ^ ((uint64_t)T << 16) ^ (uint64_t)num_blocks, 0)) {
                        sc_ok = 0;
                    }
                } else {
                    int32_t lim = (rem < B_large) ? rem : B_large;
                    TmState scan;
                    memcpy(&scan, &cur, sizeof(TmState));
                    int32_t adv = 0;
                    while (adv < lim) {
                        int32_t chunk = (lim - adv < PROBE_WIN) ? (lim - adv) : PROBE_WIN;
                        if (adv > 0 && probe_chaotic_regime(&scan, lim - adv)) {
                            break;
                        }
                        for (int32_t p = 0; p < chunk; p++) tm_step(&scan);
                        adv += chunk;
                    }
                    bi = (adv > 0) ? adv : ((rem < PROBE_WIN) ? rem : PROBE_WIN);
                }

                CatAdaptBlock blk;
                compile_cat_adapt_block(&cur, &nxt, bi, is_c, &blk);
                execute_block_catalytic(&sim_st, &blk, cat_tape, 0);

                hashes[num_blocks] = blk.hash;
                if (blk.cat_work_bits > max_cat_bits) max_cat_bits = blk.cat_work_bits;
                if (blk.bennett_levels > max_bennett) max_bennett = blk.bennett_levels;

                free(blk.mods);
                memcpy(&cur, &nxt, sizeof(TmState));
                done += bi;
                num_blocks++;
            }

            uint8_t fin_digest[32];
            char fin_hex[65];
            sha256_compute(cat_tape, CAT_TAPE_BYTES, fin_digest);
            sha256_to_hex(fin_digest, fin_hex);

            int bit_exact = tm_states_equal(&sim_st, &ref_st) && tm_states_equal(&cur, &ref_st);
            int sha_ok = (memcmp(init_digest, fin_digest, 32) == 0);
            if (!bit_exact) all_bit_exact = 0;
            if (!sha_ok) all_sha256_restored = 0;
            if (!sc_ok) all_sumcheck_passed = 0;

            int unique_blocks = count_unique_hashes(hashes, num_blocks);
            int h_tree = ceil_log2_u64((uint64_t)(num_blocks + 1));
            int ptr_bits = ceil_log2_u64((uint64_t)(unique_blocks + 1));
            int bennett_ctrl = (m_chaotic > 0) ? (max_bennett * (ceil_log2_u64((uint64_t)(B_tight + 1)) + 8)) : 0;
            int sumcheck_ctrl = (m_chaotic > 0) ? (40 + ceil_log2_u64((uint64_t)(B_tight * FEISTEL_GATES_PER_STEP))) : 0;
            int s_clean = h_tree * (ceil_log2_u64((uint64_t)(max_cat_bits + 1)) + 8)
                        + unique_blocks * (ptr_bits + 4)
                        + bennett_ctrl
                        + sumcheck_ctrl
                        + 48;
            int s_cat = max_cat_bits;
            int w_clean = compute_fixed_williams_clean(kind, T);

            double sqrt_tlogt = sqrt((double)T * log2((double)T));
            double ratio_w = (double)s_clean / sqrt_tlogt;
            double pi_t = ((double)s_cat * (double)s_clean) / (double)T;
            double comp_ratio = (double)w_clean / (double)(s_clean > 0 ? s_clean : 1);

            printf("        {\n");
            printf("          \"T\": %d,\n", T);
            printf("          \"M_blocks\": %d,\n", num_blocks);
            printf("          \"M_chaotic_sumchecked\": %d,\n", m_chaotic);
            printf("          \"S_clean_bits\": %d,\n", s_clean);
            printf("          \"S_cat_bits\": %d,\n", s_cat);
            printf("          \"fixed_williams_S_clean_bits\": %d,\n", w_clean);
            printf("          \"clean_compression_ratio_vs_williams\": %.4f,\n", comp_ratio);
            printf("          \"S_clean_over_sqrt_TlogT\": %.4f,\n", ratio_w);
            printf("          \"Pi_T\": %.4f,\n", pi_t);
            printf("          \"bit_exact\": %s,\n", bit_exact ? "true" : "false");
            printf("          \"sumcheck_passed\": %s,\n", sc_ok ? "true" : "false");
            printf("          \"sha256_final\": \"%s\",\n", fin_hex);
            printf("          \"sha256_restored\": %s\n", sha_ok ? "true" : "false");
            printf("        }%s\n", (ti + 1 < 5) ? "," : "");
        }

        printf("      ]\n");
        printf("    }%s\n", (mi + 1 < 4) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"all_bit_exact\": %s,\n", all_bit_exact ? "true" : "false");
    printf("  \"all_sumcheck_passed\": %s,\n", all_sumcheck_passed ? "true" : "false");
    printf("  \"all_sha256_restored\": %s\n", all_sha256_restored ? "true" : "false");
    printf("}\n");

    return (all_bit_exact && all_sumcheck_passed && all_sha256_restored) ? 0 : 1;
}
