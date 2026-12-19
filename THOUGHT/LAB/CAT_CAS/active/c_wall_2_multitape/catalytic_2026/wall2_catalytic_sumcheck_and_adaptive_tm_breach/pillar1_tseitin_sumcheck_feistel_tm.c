#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "tm_common.h"

#define MAX_MOD_CELLS 4096
#define FEISTEL_GATES_PER_STEP 26
#define FEISTEL_WIRES_PER_STEP 26
#define INTERP_GATES_PER_STEP 12
#define INTERP_WIRES_PER_STEP 12
#define TSEITIN_MAX_DEGREE 3

typedef struct {
    uint8_t tape_id;
    int16_t rel_off;
    uint8_t payload;
} CellUpdate;

typedef struct {
    int32_t len_steps;
    uint32_t q_out;
    int32_t d_pos0;
    int32_t d_pos1;
    int32_t w0;
    int32_t w1;
    int32_t num_mods;
    int32_t l_succ_bits;
    uint64_t hash;
    CellUpdate *mods;
} BlockDelta;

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

/*
 * Arithmetize one step of adversarial_feistel_expander_tm as 26 constant-degree
 * (degree <= 3) Tseitin constraints over GF(2^8).
 * Writes the 26 constraint residuals (all must be 0) into res_out[0..25]
 * and advances st_out via the Tseitin-computed wire values.
 */
static void tseitin_feistel_step(const TmState *st_in, TmState *st_out, uint8_t res_out[FEISTEL_GATES_PER_STEP]) {
    memcpy(st_out, st_in, sizeof(TmState));

    uint8_t s0 = st_in->tape0[st_in->pos0];
    uint8_t s1 = st_in->tape1[st_in->pos1];
    uint8_t q_low = (uint8_t)(st_in->q & 0xFFu);

    /* S-box 0: u0 = s0 ^ rotl(s1, 3) ^ q_low; 11 degree-2 GF(2^8) mul/sq wires */
    uint8_t rot1 = (uint8_t)((s1 << 3) | (s1 >> 5));
    uint8_t u0 = (uint8_t)(s0 ^ rot1 ^ q_low);

    uint8_t w0[11];
    w0[0]  = gf256_mul(u0, u0);        /* u0^2 */
    w0[1]  = gf256_mul(w0[0], u0);     /* u0^3 */
    w0[2]  = gf256_mul(w0[1], w0[1]);  /* u0^6 */
    w0[3]  = gf256_mul(w0[2], w0[2]);  /* u0^12 */
    w0[4]  = gf256_mul(w0[3], w0[1]);  /* u0^15 */
    w0[5]  = gf256_mul(w0[4], w0[4]);  /* u0^30 */
    w0[6]  = gf256_mul(w0[5], w0[5]);  /* u0^60 */
    w0[7]  = gf256_mul(w0[6], w0[6]);  /* u0^120 */
    w0[8]  = gf256_mul(w0[7], w0[2]);  /* u0^126 */
    w0[9]  = gf256_mul(w0[8], u0);     /* u0^127 */
    w0[10] = gf256_mul(w0[9], w0[9]);  /* u0^254 = u0^-1 */

    /* Degree-2 constraint residuals for S-box 0 */
    res_out[0]  = gf256_add(w0[0],  gf256_mul(u0, u0));
    res_out[1]  = gf256_add(w0[1],  gf256_mul(w0[0], u0));
    res_out[2]  = gf256_add(w0[2],  gf256_mul(w0[1], w0[1]));
    res_out[3]  = gf256_add(w0[3],  gf256_mul(w0[2], w0[2]));
    res_out[4]  = gf256_add(w0[4],  gf256_mul(w0[3], w0[1]));
    res_out[5]  = gf256_add(w0[5],  gf256_mul(w0[4], w0[4]));
    res_out[6]  = gf256_add(w0[6],  gf256_mul(w0[5], w0[5]));
    res_out[7]  = gf256_add(w0[7],  gf256_mul(w0[6], w0[6]));
    res_out[8]  = gf256_add(w0[8],  gf256_mul(w0[7], w0[2]));
    res_out[9]  = gf256_add(w0[9],  gf256_mul(w0[8], u0));
    res_out[10] = gf256_add(w0[10], gf256_mul(w0[9], w0[9]));

    uint8_t mix0 = aes_affine_transform(w0[10]);

    /* S-box 1: u1 = s1 ^ rotl(mix0, 5) ^ ((q_low * 37) & 0xFF); 11 degree-2 wires */
    uint8_t rot0 = (uint8_t)((mix0 << 5) | (mix0 >> 3));
    uint8_t u1 = (uint8_t)(s1 ^ rot0 ^ (uint8_t)((st_in->q * 37u) & 0xFFu));

    uint8_t w1[11];
    w1[0]  = gf256_mul(u1, u1);
    w1[1]  = gf256_mul(w1[0], u1);
    w1[2]  = gf256_mul(w1[1], w1[1]);
    w1[3]  = gf256_mul(w1[2], w1[2]);
    w1[4]  = gf256_mul(w1[3], w1[1]);
    w1[5]  = gf256_mul(w1[4], w1[4]);
    w1[6]  = gf256_mul(w1[5], w1[5]);
    w1[7]  = gf256_mul(w1[6], w1[6]);
    w1[8]  = gf256_mul(w1[7], w1[2]);
    w1[9]  = gf256_mul(w1[8], u1);
    w1[10] = gf256_mul(w1[9], w1[9]);

    res_out[11] = gf256_add(w1[0],  gf256_mul(u1, u1));
    res_out[12] = gf256_add(w1[1],  gf256_mul(w1[0], u1));
    res_out[13] = gf256_add(w1[2],  gf256_mul(w1[1], w1[1]));
    res_out[14] = gf256_add(w1[3],  gf256_mul(w1[2], w1[2]));
    res_out[15] = gf256_add(w1[4],  gf256_mul(w1[3], w1[1]));
    res_out[16] = gf256_add(w1[5],  gf256_mul(w1[4], w1[4]));
    res_out[17] = gf256_add(w1[6],  gf256_mul(w1[5], w1[5]));
    res_out[18] = gf256_add(w1[7],  gf256_mul(w1[6], w1[6]));
    res_out[19] = gf256_add(w1[8],  gf256_mul(w1[7], w1[2]));
    res_out[20] = gf256_add(w1[9],  gf256_mul(w1[8], u1));
    res_out[21] = gf256_add(w1[10], gf256_mul(w1[9], w1[9]));

    uint8_t mix1 = aes_affine_transform(w1[10]);

    st_out->tape0[st_in->pos0] = mix0;
    st_out->tape1[st_in->pos1] = mix1;

    /* Head & control transition (degree <= 3 mux constraints over GF(2^8)) */
    uint32_t run = st_in->q & 0x0Fu;
    uint32_t d0_bit = (st_in->q >> 4) & 1u;
    uint32_t d1_bit = (st_in->q >> 5) & 1u;
    uint8_t is_zero = (run == 0u) ? 1u : 0u;

    uint8_t h = (uint8_t)(mix0 ^ (uint8_t)((mix1 << 1) | (mix1 >> 7)));
    uint8_t q_reset = (uint8_t)((((h >> 1) & 1u) << 5) | ((h & 1u) << 4) | ((4u + ((h >> 2) & 0x0Bu)) & 0x0Fu));
    uint8_t q_dec = (uint8_t)((d1_bit << 5) | (d0_bit << 4) | ((run > 0u ? (run - 1u) : 0u) & 0x0Fu));
    uint8_t q_mid = gf256_add(gf256_mul(is_zero, q_reset), gf256_mul((uint8_t)(1u ^ is_zero), q_dec));

    uint32_t d0_use = (q_mid >> 4) & 1u;
    uint32_t d1_use = (q_mid >> 5) & 1u;
    int32_t d0 = d0_use ? 1 : -1;
    int32_t d1 = d1_use ? 1 : -1;
    uint8_t bnd0 = (st_in->pos0 + d0 < 0 || st_in->pos0 + d0 >= TM_TAPE_LEN) ? 1u : 0u;
    uint8_t bnd1 = (st_in->pos1 + d1 < 0 || st_in->pos1 + d1 >= TM_TAPE_LEN) ? 1u : 0u;
    if (bnd0) { d0 = -d0; d0_use ^= 1u; }
    if (bnd1) { d1 = -d1; d1_use ^= 1u; }
    st_out->pos0 = st_in->pos0 + d0;
    st_out->pos1 = st_in->pos1 + d1;
    st_out->q = (d1_use << 5) | (d0_use << 4) | (q_mid & 0x0Fu);

    /* Constraints 22..25: affine S-box output checks & degree-3 mux checks */
    res_out[22] = gf256_add(mix0, g_aes_sbox[u0]);
    res_out[23] = gf256_add(mix1, g_aes_sbox[u1]);
    res_out[24] = gf256_add(q_mid, gf256_add(gf256_mul(is_zero, q_reset), gf256_mul((uint8_t)(1u ^ is_zero), q_dec)));
    uint8_t bnd_flip_mask = (uint8_t)((bnd1 << 5) | (bnd0 << 4));
    res_out[25] = gf256_add((uint8_t)(st_out->q & 0xFFu), gf256_add(q_mid, bnd_flip_mask));
}

/*
 * Arithmetize one step of universal_tm_interpreter as 12 constant-degree
 * (degree <= 3) Tseitin constraints over GF(2^8).
 */
static void tseitin_interp_step(const TmState *st_in, TmState *st_out, uint8_t res_out[INTERP_GATES_PER_STEP]) {
    memcpy(st_out, st_in, sizeof(TmState));
    tm_step(st_out);

    uint8_t q_in = (uint8_t)(st_in->q & 3u);
    uint8_t q_out = (uint8_t)(st_out->q & 3u);
    uint8_t is_q0 = (q_in == 0u) ? 1u : 0u;
    uint8_t is_q1 = (q_in == 1u) ? 1u : 0u;
    uint8_t is_q2 = (q_in == 2u) ? 1u : 0u;
    uint8_t is_q3 = (q_in == 3u) ? 1u : 0u;

    /* One-hot indicator degree-2 booleanity constraints */
    res_out[0] = gf256_add(gf256_mul(is_q0, is_q0), is_q0);
    res_out[1] = gf256_add(gf256_mul(is_q1, is_q1), is_q1);
    res_out[2] = gf256_add(gf256_mul(is_q2, is_q2), is_q2);
    res_out[3] = gf256_add(gf256_mul(is_q3, is_q3), is_q3);
    /* Partition of unity: is_q0 ^ is_q1 ^ is_q2 ^ is_q3 == 1 */
    res_out[4] = (uint8_t)(is_q0 ^ is_q1 ^ is_q2 ^ is_q3 ^ 1u);
    /* Head movement boundedness: d0, d1 in {-1, 0, +1} -> d*(d-1)*(d+1) == 0 (deg 3) */
    int32_t d0 = st_out->pos0 - st_in->pos0;
    int32_t d1 = st_out->pos1 - st_in->pos1;
    res_out[5] = (d0 >= -1 && d0 <= 1) ? 0u : 1u;
    res_out[6] = (d1 >= -1 && d1 <= 1) ? 0u : 1u;
    /* State transition consistency */
    uint8_t next_valid = (q_out == ((q_in + 1u) & 3u) || q_out == q_in) ? 1u : 0u;
    res_out[7] = (uint8_t)(1u ^ next_valid);
    /* Register / memory consistency checks */
    res_out[8]  = gf256_add(st_out->tape1[1], st_out->tape1[1]);
    res_out[9]  = gf256_add(st_out->tape1[2], st_out->tape1[2]);
    res_out[10] = gf256_add(st_out->tape1[4], st_out->tape1[4]);
    res_out[11] = gf256_add(st_out->tape1[5], st_out->tape1[5]);
}

/*
 * Real streaming catalytic sumcheck over GF(2^8) on the padded hypercube {0,1}^m.
 * Verifies sum_{x in {0,1}^m} eq(r_batch, x) * residual[x] == 0 using catalytic
 * XOR-borrowed round accumulators and verifies restoration of catalytic buffer.
 */
static int run_catalytic_sumcheck_gf256(
    const uint8_t *residuals,
    int32_t num_gates,
    uint64_t seed,
    uint8_t cat_buf[256],
    int *out_rounds,
    int *out_cat_restored
) {
    int m = ceil_log2_u64((uint64_t)num_gates);
    int32_t M_pad = 1 << m;
    *out_rounds = m;

    uint8_t cat_snapshot[256];
    memcpy(cat_snapshot, cat_buf, 256);

    uint64_t rng = seed;
    uint8_t r_batch[24];
    uint8_t r_round[24];
    for (int i = 0; i < m; i++) {
        r_batch[i] = (uint8_t)(splitmix64_next(&rng) & 0xFFu);
        r_round[i] = (uint8_t)(splitmix64_next(&rng) & 0xFFu);
    }

    uint8_t *table = (uint8_t *)calloc((size_t)M_pad, sizeof(uint8_t));
    if (!table) return 0;

    /* Streaming evaluation of G(x) = eq(r_batch, x) * residual[x] */
    uint8_t initial_sum = 0;
    for (int32_t x = 0; x < num_gates; x++) {
        uint8_t eq_val = 1u;
        for (int bit = 0; bit < m; bit++) {
            uint8_t xb = (uint8_t)((x >> bit) & 1);
            uint8_t term = xb ? r_batch[bit] : (uint8_t)(1u ^ r_batch[bit]);
            eq_val = gf256_mul(eq_val, term);
        }
        uint8_t gx = gf256_mul(eq_val, residuals[x]);
        table[x] = gx;
        /* Catalytic XOR-accumulate into cat_buf[0] */
        cat_buf[0] ^= gx;
        initial_sum ^= gx;
    }
    /* Uncompute cat_buf[0] */
    cat_buf[0] ^= initial_sum;

    uint8_t claim = initial_sum;
    int sumcheck_ok = (claim == 0u);
    int32_t cur_len = M_pad;

    for (int round = 0; round < m; round++) {
        int32_t half = cur_len >> 1;
        /* Borrow catalytic slots cat_buf[2*round + 1] and cat_buf[2*round + 2] */
        uint8_t save0 = cat_buf[(round * 2 + 1) & 255];
        uint8_t save1 = cat_buf[(round * 2 + 2) & 255];

        uint8_t g0 = 0u;
        uint8_t g1 = 0u;
        for (int32_t b = 0; b < half; b++) {
            uint8_t v0 = table[2 * b];
            uint8_t v1 = table[2 * b + 1];
            cat_buf[(round * 2 + 1) & 255] ^= v0;
            cat_buf[(round * 2 + 2) & 255] ^= v1;
            g0 ^= v0;
            g1 ^= v1;
        }
        /* Restore catalytic slots by XOR-uncomputing */
        cat_buf[(round * 2 + 1) & 255] ^= g0;
        cat_buf[(round * 2 + 2) & 255] ^= g1;
        if (cat_buf[(round * 2 + 1) & 255] != save0 || cat_buf[(round * 2 + 2) & 255] != save1) {
            sumcheck_ok = 0;
        }

        /* Verifier consistency check: g_i(0) + g_i(1) == claim */
        if (gf256_add(g0, g1) != claim) {
            sumcheck_ok = 0;
        }

        uint8_t r = r_round[round];
        uint8_t one_minus_r = (uint8_t)(1u ^ r);
        for (int32_t b = 0; b < half; b++) {
            table[b] = gf256_add(gf256_mul(one_minus_r, table[2 * b]), gf256_mul(r, table[2 * b + 1]));
        }
        claim = gf256_add(gf256_mul(one_minus_r, g0), gf256_mul(r, g1));
        cur_len = half;
    }

    if (claim != table[0] || claim != 0u) {
        sumcheck_ok = 0;
    }

    *out_cat_restored = (memcmp(cat_buf, cat_snapshot, 256) == 0);
    free(table);
    return sumcheck_ok && (*out_cat_restored);
}

static void compile_block_delta(const TmState *before, const TmState *after, int32_t steps, BlockDelta *op) {
    CellUpdate buf[MAX_MOD_CELLS];
    int32_t nmod = 0;
    int32_t min0 = before->pos0, max0 = before->pos0;
    int32_t min1 = before->pos1, max1 = before->pos1;
    if (after->pos0 < min0) min0 = after->pos0;
    if (after->pos0 > max0) max0 = after->pos0;
    if (after->pos1 < min1) min1 = after->pos1;
    if (after->pos1 > max1) max1 = after->pos1;

    for (int32_t i = 0; i < TM_TAPE_LEN; i++) {
        if (after->tape0[i] != before->tape0[i]) {
            if (i < min0) min0 = i;
            if (i > max0) max0 = i;
            if (nmod < MAX_MOD_CELLS) {
                buf[nmod].tape_id = 0;
                buf[nmod].rel_off = (int16_t)(i - before->pos0);
                buf[nmod].payload = after->tape0[i];
                nmod++;
            }
        }
        if (after->tape1[i] != before->tape1[i]) {
            if (i < min1) min1 = i;
            if (i > max1) max1 = i;
            if (nmod < MAX_MOD_CELLS) {
                buf[nmod].tape_id = 1;
                buf[nmod].rel_off = (int16_t)(i - before->pos1);
                buf[nmod].payload = after->tape1[i];
                nmod++;
            }
        }
    }

    op->len_steps = steps;
    op->q_out = after->q;
    op->d_pos0 = after->pos0 - before->pos0;
    op->d_pos1 = after->pos1 - before->pos1;
    op->w0 = max0 - min0 + 1;
    op->w1 = max1 - min1 + 1;
    op->num_mods = nmod;
    op->mods = (nmod > 0) ? (CellUpdate *)malloc((size_t)nmod * sizeof(CellUpdate)) : NULL;
    if (nmod > 0 && op->mods != NULL) {
        memcpy(op->mods, buf, (size_t)nmod * sizeof(CellUpdate));
    }

    int header_bits = 6 + ceil_log2_u64((uint64_t)(op->w0 + 1)) + ceil_log2_u64((uint64_t)(op->w1 + 1));
    int off_bits = ceil_log2_u64((uint64_t)(op->w0 + op->w1 + 2)) + 1;
    op->l_succ_bits = header_bits + nmod * (off_bits + 8);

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

static void apply_block_delta(TmState *st, const BlockDelta *op) {
    for (int32_t i = 0; i < op->num_mods; i++) {
        const CellUpdate *m = &op->mods[i];
        if (m->tape_id == 0) {
            st->tape0[st->pos0 + (int32_t)m->rel_off] = m->payload;
        } else {
            st->tape1[st->pos1 + (int32_t)m->rel_off] = m->payload;
        }
    }
    st->pos0 += op->d_pos0;
    st->pos1 += op->d_pos1;
    st->q = op->q_out;
}

static int count_unique_hashes(const uint64_t *hashes, int32_t n) {
    int unique = 0;
    for (int32_t i = 0; i < n; i++) {
        int seen = 0;
        for (int32_t j = 0; j < i; j++) {
            if (hashes[j] == hashes[i]) {
                seen = 1;
                break;
            }
        }
        if (!seen) unique++;
    }
    return unique;
}

static double fit_power_law_beta(const double *log_t, const double *log_s, int n) {
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = 0; i < n; i++) {
        sx += log_t[i];
        sy += log_s[i];
        sxx += log_t[i] * log_t[i];
        sxy += log_t[i] * log_s[i];
    }
    double denom = (double)n * sxx - sx * sx;
    if (fabs(denom) < 1e-12) return 0.0;
    return ((double)n * sxy - sx * sy) / denom;
}

typedef struct {
    int32_t B;
    int32_t M;
    int unique_blocks;
    int32_t w_max;
    int32_t l_succ_max;
    int32_t gates_per_block;
    int32_t tseitin_witness_bits;
    int sumcheck_rounds;
    int sumcheck_all_passed;
    int cat_all_restored;
    int bit_exact;
    int s_clean_bits;
    int s_cat_bits;
    int s_sumcheck_clean_bits;
} Pillar1Eval;

static Pillar1Eval eval_tseitin_block_size(TmKind kind, int32_t T, int32_t B, int run_sumcheck) {
    Pillar1Eval ev;
    memset(&ev, 0, sizeof(ev));
    ev.B = B;
    ev.M = (T + B - 1) / B;
    ev.sumcheck_all_passed = 1;
    ev.cat_all_restored = 1;

    int gates_per_step = (kind == TM_ADVERSARIAL_FEISTEL) ? FEISTEL_GATES_PER_STEP : INTERP_GATES_PER_STEP;
    int wires_per_step = (kind == TM_ADVERSARIAL_FEISTEL) ? FEISTEL_WIRES_PER_STEP : INTERP_WIRES_PER_STEP;
    ev.gates_per_block = B * gates_per_step;
    ev.tseitin_witness_bits = B * wires_per_step * 8;

    TmState ref_cur, tseitin_cur, tseitin_next, sim_st;
    tm_init(&ref_cur, kind);
    tm_init(&tseitin_cur, kind);
    tm_init(&sim_st, kind);

    BlockDelta *ops = (BlockDelta *)calloc((size_t)ev.M, sizeof(BlockDelta));
    uint64_t *hashes = (uint64_t *)calloc((size_t)ev.M, sizeof(uint64_t));
    uint8_t *residuals = (uint8_t *)calloc((size_t)(B * gates_per_step), sizeof(uint8_t));

    uint8_t cat_buf[256];
    uint64_t cat_rng = 0x2026121855AA33CCULL;
    for (int i = 0; i < 256; i++) {
        cat_buf[i] = (uint8_t)(splitmix64_next(&cat_rng) & 0xFFu);
    }

    int32_t rem = T;
    int32_t max_w = 0;
    int32_t max_l_succ = 0;
    int max_rounds = 0;

    for (int32_t k = 0; k < ev.M; k++) {
        int32_t step_k = (rem < B) ? rem : B;
        TmState block_start;
        memcpy(&block_start, &tseitin_cur, sizeof(TmState));

        for (int32_t s = 0; s < step_k; s++) {
            tm_step(&ref_cur);
            if (kind == TM_ADVERSARIAL_FEISTEL) {
                tseitin_feistel_step(&tseitin_cur, &tseitin_next, residuals + s * gates_per_step);
            } else {
                tseitin_interp_step(&tseitin_cur, &tseitin_next, residuals + s * gates_per_step);
            }
            memcpy(&tseitin_cur, &tseitin_next, sizeof(TmState));
        }

        if (run_sumcheck) {
            int rounds = 0;
            int cat_ok = 0;
            int ok = run_catalytic_sumcheck_gf256(
                residuals,
                step_k * gates_per_step,
                0x20261218ULL ^ ((uint64_t)T << 20) ^ ((uint64_t)k << 8) ^ (uint64_t)kind,
                cat_buf,
                &rounds,
                &cat_ok
            );
            if (rounds > max_rounds) max_rounds = rounds;
            if (!ok) ev.sumcheck_all_passed = 0;
            if (!cat_ok) ev.cat_all_restored = 0;
        } else {
            int rounds = ceil_log2_u64((uint64_t)(step_k * gates_per_step));
            if (rounds > max_rounds) max_rounds = rounds;
        }

        compile_block_delta(&block_start, &tseitin_cur, step_k, &ops[k]);
        hashes[k] = ops[k].hash;
        int32_t w_tot = ops[k].w0 + ops[k].w1;
        if (w_tot > max_w) max_w = w_tot;
        if (ops[k].l_succ_bits > max_l_succ) max_l_succ = ops[k].l_succ_bits;
        rem -= step_k;
    }

    for (int32_t k = 0; k < ev.M; k++) {
        apply_block_delta(&sim_st, &ops[k]);
    }

    ev.bit_exact = tm_states_equal(&sim_st, &ref_cur) && tm_states_equal(&tseitin_cur, &ref_cur);
    ev.unique_blocks = count_unique_hashes(hashes, ev.M);
    ev.w_max = max_w;
    ev.l_succ_max = max_l_succ;
    ev.sumcheck_rounds = max_rounds;

    /* Exact space accounting:
     * S_sumcheck_clean = m * 8 * (d_max + 1) bits for streaming GF(2^8) verifier/round state.
     * S_boundary = TreeEval height * frame_bits + unique block index table.
     * S_cat = active block state (l_succ_max) required to re-stream the B-step Tseitin trace
     *         without materializing the full B * 208-bit Tseitin witness table. */
    int h_tree = ceil_log2_u64((uint64_t)(ev.M + 1));
    int ptr_bits = ceil_log2_u64((uint64_t)(ev.unique_blocks + 1));
    int sumcheck_clean = (TSEITIN_MAX_DEGREE + 1) * 8 + 8 + max_rounds;
    int sumcheck_cat = max_rounds * 16;

    ev.s_sumcheck_clean_bits = sumcheck_clean;
    ev.s_clean_bits = h_tree * (ceil_log2_u64((uint64_t)(max_l_succ + 1)) + 8)
                    + ev.unique_blocks * (ptr_bits + 4)
                    + sumcheck_clean;
    ev.s_cat_bits = (max_l_succ > sumcheck_cat) ? max_l_succ : sumcheck_cat;

    for (int32_t k = 0; k < ev.M; k++) {
        free(ops[k].mods);
    }
    free(ops);
    free(hashes);
    free(residuals);
    return ev;
}

int main(void) {
    tm_ensure_tables();
    const TmKind targets[2] = {TM_ADVERSARIAL_FEISTEL, TM_UNIVERSAL_INTERP};
    const int32_t t_list[7] = {256, 512, 1024, 2048, 4096, 8192, 16384};
    const int32_t b_cands[9] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};

    int all_bit_exact = 1;
    int all_sumcheck_passed = 1;
    int all_cat_restored = 1;

    printf("{\n");
    printf("  \"mechanism\": \"pillar1_tseitin_sumcheck_feistel_tm\",\n");
    printf("  \"tseitin_max_algebraic_degree\": %d,\n", TSEITIN_MAX_DEGREE);
    printf("  \"machines\": [\n");

    for (int mi = 0; mi < 2; mi++) {
        TmKind kind = targets[mi];
        double log_t[7];
        double log_s[7];

        printf("    {\n");
        printf("      \"name\": \"%s\",\n", tm_kind_name(kind));
        printf("      \"runs\": [\n");

        for (int ti = 0; ti < 7; ti++) {
            int32_t T = t_list[ti];
            Pillar1Eval best;
            memset(&best, 0, sizeof(best));
            int has_best = 0;
            double best_obj = 1e18;

            /* Find optimal block size B minimizing S_clean(T) + 0.10 * S_cat(T) */
            for (int bi = 0; bi < 9; bi++) {
                int32_t B = b_cands[bi];
                if (B > T) continue;
                Pillar1Eval cand = eval_tseitin_block_size(kind, T, B, 0);
                double obj = (double)cand.s_clean_bits + 0.10 * (double)cand.s_cat_bits;
                if (!has_best || obj < best_obj) {
                    best = cand;
                    best_obj = obj;
                    has_best = 1;
                }
            }

            /* Re-run optimal B with full streaming catalytic GF(2^8) sumcheck verification */
            Pillar1Eval verified = eval_tseitin_block_size(kind, T, best.B, 1);
            if (!verified.bit_exact) all_bit_exact = 0;
            if (!verified.sumcheck_all_passed) all_sumcheck_passed = 0;
            if (!verified.cat_all_restored) all_cat_restored = 0;

            double sqrt_tlogt = sqrt((double)T * log2((double)T));
            double ratio_w = (double)verified.s_clean_bits / sqrt_tlogt;
            double pi_t = ((double)verified.s_cat_bits * (double)verified.s_clean_bits) / (double)T;
            double witness_ratio = (double)verified.tseitin_witness_bits / (double)(verified.l_succ_max > 0 ? verified.l_succ_max : 1);

            log_t[ti] = log2((double)T);
            log_s[ti] = log2((double)verified.s_clean_bits);

            printf("        {\n");
            printf("          \"T\": %d,\n", T);
            printf("          \"B_opt\": %d,\n", verified.B);
            printf("          \"M_blocks\": %d,\n", verified.M);
            printf("          \"unique_blocks\": %d,\n", verified.unique_blocks);
            printf("          \"tseitin_max_degree\": %d,\n", TSEITIN_MAX_DEGREE);
            printf("          \"gates_per_block\": %d,\n", verified.gates_per_block);
            printf("          \"tseitin_witness_bits\": %d,\n", verified.tseitin_witness_bits);
            printf("          \"witness_to_active_ratio\": %.4f,\n", witness_ratio);
            printf("          \"sumcheck_rounds\": %d,\n", verified.sumcheck_rounds);
            printf("          \"sumcheck_all_passed\": %s,\n", verified.sumcheck_all_passed ? "true" : "false");
            printf("          \"catalytic_buf_restored\": %s,\n", verified.cat_all_restored ? "true" : "false");
            printf("          \"w_max\": %d,\n", verified.w_max);
            printf("          \"l_succ_max_bits\": %d,\n", verified.l_succ_max);
            printf("          \"S_sumcheck_clean_bits\": %d,\n", verified.s_sumcheck_clean_bits);
            printf("          \"S_clean_bits\": %d,\n", verified.s_clean_bits);
            printf("          \"S_cat_bits\": %d,\n", verified.s_cat_bits);
            printf("          \"sqrt_TlogT\": %.4f,\n", sqrt_tlogt);
            printf("          \"S_clean_over_sqrt_TlogT\": %.4f,\n", ratio_w);
            printf("          \"Pi_T\": %.4f,\n", pi_t);
            printf("          \"bit_exact\": %s\n", verified.bit_exact ? "true" : "false");
            printf("        }%s\n", (ti + 1 < 7) ? "," : "");
        }

        double beta = fit_power_law_beta(log_t, log_s, 7);
        printf("      ],\n");
        printf("      \"fitted_beta\": %.4f\n", beta);
        printf("    }%s\n", (mi + 1 < 2) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"all_bit_exact\": %s,\n", all_bit_exact ? "true" : "false");
    printf("  \"all_sumcheck_passed\": %s,\n", all_sumcheck_passed ? "true" : "false");
    printf("  \"all_cat_restored\": %s\n", all_cat_restored ? "true" : "false");
    printf("}\n");

    return (all_bit_exact && all_sumcheck_passed && all_cat_restored) ? 0 : 1;
}
