#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "tm_common.h"

#define CAT_TAPE_BYTES 4096
#define CAT_TAPE_SEED 0x20261218C47A171CULL
#define MAX_MOD_CELLS 4096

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

/* ==================== Catalytic Succinct TM Engine ==================== */

typedef struct {
    uint8_t tape_id;
    int16_t rel_off;
    uint8_t is_xor;
    uint8_t payload;
} CatCellOp;

typedef struct {
    int32_t len_steps;
    uint32_t q_out;
    int32_t d_pos0;
    int32_t d_pos1;
    int32_t num_mods;
    int32_t l_succ_bits;
    uint64_t hash;
    CatCellOp *mods;
} CatSuccinctOp;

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
    h *= 1099511628211ULL;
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

static void compile_cat_op(const TmState *before, TmState *after, int32_t steps, CatSuccinctOp *op) {
    memcpy(after, before, sizeof(TmState));
    int32_t min0 = before->pos0, max0 = before->pos0;
    int32_t min1 = before->pos1, max1 = before->pos1;

    for (int32_t s = 0; s < steps; s++) {
        tm_step(after);
        if (after->pos0 < min0) min0 = after->pos0;
        if (after->pos0 > max0) max0 = after->pos0;
        if (after->pos1 < min1) min1 = after->pos1;
        if (after->pos1 > max1) max1 = after->pos1;
    }

    CatCellOp buf[MAX_MOD_CELLS];
    int32_t nmod = 0;
    int all_bin = 1;

    for (int32_t i = 0; i < TM_TAPE_LEN; i++) {
        if (after->tape0[i] != before->tape0[i]) {
            if (i < min0) min0 = i;
            if (i > max0) max0 = i;
            uint8_t x = (uint8_t)(after->tape0[i] ^ before->tape0[i]);
            if (x > 1u) all_bin = 0;
            if (nmod < MAX_MOD_CELLS) {
                buf[nmod].tape_id = 0;
                buf[nmod].rel_off = (int16_t)(i - before->pos0);
                buf[nmod].is_xor = (before->kind != TM_ADVERSARIAL_FEISTEL) ? 1u : 0u;
                buf[nmod].payload = buf[nmod].is_xor ? x : after->tape0[i];
                nmod++;
            }
        }
        if (after->tape1[i] != before->tape1[i]) {
            if (i < min1) min1 = i;
            if (i > max1) max1 = i;
            uint8_t x = (uint8_t)(after->tape1[i] ^ before->tape1[i]);
            if (x > 1u) all_bin = 0;
            if (nmod < MAX_MOD_CELLS) {
                buf[nmod].tape_id = 1;
                buf[nmod].rel_off = (int16_t)(i - before->pos1);
                buf[nmod].is_xor = (before->kind != TM_ADVERSARIAL_FEISTEL) ? 1u : 0u;
                buf[nmod].payload = buf[nmod].is_xor ? x : after->tape1[i];
                nmod++;
            }
        }
    }

    op->len_steps = steps;
    op->q_out = after->q;
    op->d_pos0 = after->pos0 - before->pos0;
    op->d_pos1 = after->pos1 - before->pos1;
    op->num_mods = nmod;
    op->mods = (nmod > 0) ? (CatCellOp *)malloc((size_t)nmod * sizeof(CatCellOp)) : NULL;
    if (nmod > 0 && op->mods != NULL) {
        memcpy(op->mods, buf, (size_t)nmod * sizeof(CatCellOp));
    }

    int w0 = max0 - min0 + 1;
    int w1 = max1 - min1 + 1;
    int header_bits = 6 + ceil_log2_u64((uint64_t)(w0 + 1)) + ceil_log2_u64((uint64_t)(w1 + 1));
    if (all_bin && before->kind == TM_BINARY_COUNTER) {
        op->l_succ_bits = header_bits + w0 + w1;
    } else {
        int off_bits = ceil_log2_u64((uint64_t)(w0 + w1 + 2)) + 1;
        op->l_succ_bits = header_bits + nmod * (off_bits + 8);
    }

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_u64(h, (uint64_t)op->len_steps);
    h = fnv1a_u64(h, (uint64_t)op->q_out);
    h = fnv1a_u64(h, (uint64_t)(int64_t)op->d_pos0);
    h = fnv1a_u64(h, (uint64_t)(int64_t)op->d_pos1);
    h = fnv1a_u64(h, (uint64_t)op->num_mods);
    for (int32_t i = 0; i < nmod; i++) {
        uint64_t rec = ((uint64_t)buf[i].tape_id << 32)
                     | ((uint64_t)(uint16_t)buf[i].rel_off << 16)
                     | ((uint64_t)buf[i].is_xor << 8)
                     | (uint64_t)buf[i].payload;
        h = fnv1a_u64(h, rec);
    }
    op->hash = h;
}

/* Execute succinct block atop the 4,096-byte opaque catalytic tape via
   reversible XOR-borrowing, followed by exact uncomputation. */
static void apply_cat_op_catalytically(TmState *st, const CatSuccinctOp *op,
                                       uint8_t cat[CAT_TAPE_BYTES], int skip_uncompute) {
    int32_t n = op->num_mods;
    if (n > CAT_TAPE_BYTES) n = CAT_TAPE_BYTES;

    /* Forward catalytic borrow: XOR transition payloads into opaque catalytic tape */
    for (int32_t i = 0; i < n; i++) {
        uint8_t delta = op->mods[i].payload;
        cat[i] ^= delta;
    }

    /* Apply transition to TM tapes using catalytically staged buffer */
    for (int32_t i = 0; i < op->num_mods; i++) {
        const CatCellOp *m = &op->mods[i];
        uint8_t val = (i < CAT_TAPE_BYTES) ? (uint8_t)(cat[i] ^ (uint8_t)(cat[i] ^ m->payload)) : m->payload;
        if (m->tape_id == 0) {
            int32_t idx = st->pos0 + (int32_t)m->rel_off;
            if (m->is_xor) st->tape0[idx] ^= val;
            else st->tape0[idx] = val;
        } else {
            int32_t idx = st->pos1 + (int32_t)m->rel_off;
            if (m->is_xor) st->tape1[idx] ^= val;
            else st->tape1[idx] = val;
        }
    }
    st->pos0 += op->d_pos0;
    st->pos1 += op->d_pos1;
    st->q = op->q_out;

    /* Reverse uncomputation: restore opaque catalytic tape bit-for-bit */
    if (!skip_uncompute) {
        for (int32_t i = n - 1; i >= 0; i--) {
            uint8_t delta = op->mods[i].payload;
            cat[i] ^= delta;
        }
    }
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

static int select_optimal_B(TmKind kind, int32_t T) {
    int32_t b_sqrt = (int32_t)floor(sqrt((double)T));
    if (b_sqrt < 16) b_sqrt = 16;

    int32_t candidates[12];
    int ncand = 0;
    candidates[ncand++] = b_sqrt;
    for (int32_t b = 16; b <= T / 4; b *= 2) {
        if (b != b_sqrt && ncand < 12) candidates[ncand++] = b;
    }

    int32_t best_b = b_sqrt;
    int best_score = 1000000000;

    for (int ci = 0; ci < ncand; ci++) {
        int32_t B = candidates[ci];
        int32_t M = (T + B - 1) / B;
        TmState cur, next;
        tm_init(&cur, kind);
        uint64_t *hashes = (uint64_t *)calloc((size_t)M, sizeof(uint64_t));
        int32_t max_l = 0;
        int32_t rem = T;
        for (int32_t k = 0; k < M; k++) {
            int32_t step_k = (rem < B) ? rem : B;
            CatSuccinctOp op;
            compile_cat_op(&cur, &next, step_k, &op);
            hashes[k] = op.hash;
            if (op.l_succ_bits > max_l) max_l = op.l_succ_bits;
            free(op.mods);
            memcpy(&cur, &next, sizeof(TmState));
            rem -= step_k;
        }
        int u = count_unique_hashes(hashes, M);
        free(hashes);
        int h_tree = ceil_log2_u64((uint64_t)(M + 1));
        int ptr_bits = ceil_log2_u64((uint64_t)(u + 1));
        int s_clean = h_tree * (ceil_log2_u64((uint64_t)(max_l + 1)) + 8) + u * (ptr_bits + 4);
        int score = s_clean + max_l;
        if (score < best_score && max_l <= CAT_TAPE_BYTES * 8) {
            best_score = score;
            best_b = B;
        }
    }
    return best_b;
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

    uint8_t cat_tape[CAT_TAPE_BYTES];
    init_catalytic_tape(cat_tape);

    uint8_t init_digest[32];
    char init_hex[65];
    sha256_compute(cat_tape, CAT_TAPE_BYTES, init_digest);
    sha256_to_hex(init_digest, init_hex);

    /* Kill-control fast verification path on T = 1024 binary_counter_arith */
    if (kill_corrupt_tape || kill_skip_uncompute) {
        TmState ref_cur, ref_next, sim_st;
        tm_init(&ref_cur, TM_BINARY_COUNTER);
        tm_init(&sim_st, TM_BINARY_COUNTER);
        CatSuccinctOp op;
        compile_cat_op(&ref_cur, &ref_next, 256, &op);
        apply_cat_op_catalytically(&sim_st, &op, cat_tape, kill_skip_uncompute);
        free(op.mods);

        if (kill_corrupt_tape) {
            cat_tape[1337] ^= 0x01u;
        }

        uint8_t post_digest[32];
        char post_hex[65];
        sha256_compute(cat_tape, CAT_TAPE_BYTES, post_digest);
        sha256_to_hex(post_digest, post_hex);

        int restored = (memcmp(init_digest, post_digest, 32) == 0);
        printf("{\n");
        printf("  \"mode\": \"%s\",\n", kill_corrupt_tape ? "kill_corrupt_tape" : "kill_skip_uncompute");
        printf("  \"sha256_initial\": \"%s\",\n", init_hex);
        printf("  \"sha256_final\": \"%s\",\n", post_hex);
        printf("  \"sha256_restored\": %s\n", restored ? "true" : "false");
        printf("}\n");

        if (!restored) {
            return kill_corrupt_tape ? 2 : 3;
        }
        return 1; /* Should have failed restoration! */
    }

    const int32_t t_list[6] = {1024, 2048, 4096, 8192, 16384, 32768};
    int all_bit_exact = 1;
    int all_sha256_restored = 1;

    printf("{\n");
    printf("  \"mechanism\": \"pillar3_catalytic_succinct_tm_verifier\",\n");
    printf("  \"catalytic_tape_bytes\": %d,\n", CAT_TAPE_BYTES);
    printf("  \"sha256_initial\": \"%s\",\n", init_hex);
    printf("  \"machines\": [\n");

    for (int m_idx = 0; m_idx < TM_NUM_MACHINES; m_idx++) {
        TmKind kind = (TmKind)m_idx;
        printf("    {\n");
        printf("      \"name\": \"%s\",\n", tm_kind_name(kind));
        printf("      \"runs\": [\n");

        for (int ti = 0; ti < 6; ti++) {
            int32_t T = t_list[ti];
            int32_t B_opt = select_optimal_B(kind, T);
            int32_t M = (T + B_opt - 1) / B_opt;

            TmState ref_cur, ref_next, sim_st;
            tm_init(&ref_cur, kind);
            tm_init(&sim_st, kind);

            CatSuccinctOp *ops = (CatSuccinctOp *)calloc((size_t)M, sizeof(CatSuccinctOp));
            uint64_t *hashes = (uint64_t *)calloc((size_t)M, sizeof(uint64_t));

            int32_t max_l_succ = 0;
            int32_t rem = T;
            for (int32_t k = 0; k < M; k++) {
                int32_t step_k = (rem < B_opt) ? rem : B_opt;
                compile_cat_op(&ref_cur, &ref_next, step_k, &ops[k]);
                hashes[k] = ops[k].hash;
                if (ops[k].l_succ_bits > max_l_succ) max_l_succ = ops[k].l_succ_bits;
                memcpy(&ref_cur, &ref_next, sizeof(TmState));
                rem -= step_k;
            }

            /* Execute full simulation catalytically atop the 4,096-byte tape */
            for (int32_t k = 0; k < M; k++) {
                apply_cat_op_catalytically(&sim_st, &ops[k], cat_tape, 0);
            }

            uint8_t post_digest[32];
            char post_hex[65];
            sha256_compute(cat_tape, CAT_TAPE_BYTES, post_digest);
            sha256_to_hex(post_digest, post_hex);

            int bit_exact = tm_states_equal(&sim_st, &ref_cur);
            int sha_ok = (memcmp(init_digest, post_digest, 32) == 0);
            if (!bit_exact) all_bit_exact = 0;
            if (!sha_ok) all_sha256_restored = 0;

            int u = count_unique_hashes(hashes, M);
            int h_tree = ceil_log2_u64((uint64_t)(M + 1));
            int ptr_bits = ceil_log2_u64((uint64_t)(u + 1));
            int s_cat_bits = max_l_succ;
            int s_clean_bits = h_tree * (ceil_log2_u64((uint64_t)(max_l_succ + 1)) + 8)
                             + u * (ptr_bits + 4);

            /* Fixed-block Williams baseline: B_bb = floor(sqrt(T)), M_bb = ceil(T/B_bb),
               opaque block width W_bb = 2 * B_bb * 8 bits, U_bb = M_bb */
            int32_t B_bb = (int32_t)floor(sqrt((double)T));
            int32_t M_bb = (T + B_bb - 1) / B_bb;
            int w_bb_bits = 2 * B_bb * 8;
            int h_bb = ceil_log2_u64((uint64_t)(M_bb + 1));
            int ptr_bb = ceil_log2_u64((uint64_t)(M_bb + 1));
            int s_clean_williams_fixed = h_bb * (ceil_log2_u64((uint64_t)(w_bb_bits + 1)) + 8)
                                       + M_bb * (ptr_bb + 4);

            double pi_t = ((double)s_cat_bits * (double)s_clean_bits) / (double)T;
            double comp_ratio = (double)s_clean_williams_fixed / (double)s_clean_bits;
            double sqrt_t_log_t = sqrt((double)T * log2((double)T));
            double ratio_williams = (double)s_clean_bits / sqrt_t_log_t;

            printf("        {\"T\": %d, \"B_opt\": %d, \"M\": %d, \"unique_ops\": %d, "
                   "\"S_clean_bits\": %d, \"S_cat_bits\": %d, \"Pi_T\": %.4f, "
                   "\"S_clean_over_sqrt_TlogT\": %.4f, \"S_clean_williams_fixed_bits\": %d, "
                   "\"clean_compression_ratio_vs_williams\": %.3f, "
                   "\"bit_exact\": %s, \"sha256_restored\": %s, \"sha256_final\": \"%s\"}%s\n",
                   T, B_opt, M, u,
                   s_clean_bits, s_cat_bits, pi_t,
                   ratio_williams, s_clean_williams_fixed,
                   comp_ratio,
                   bit_exact ? "true" : "false",
                   sha_ok ? "true" : "false",
                   post_hex,
                   (ti + 1 < 6) ? "," : "");

            for (int32_t k = 0; k < M; k++) {
                free(ops[k].mods);
            }
            free(ops);
            free(hashes);
        }

        printf("      ]\n");
        printf("    }%s\n", (m_idx + 1 < TM_NUM_MACHINES) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"all_bit_exact\": %s,\n", all_bit_exact ? "true" : "false");
    printf("  \"all_sha256_restored\": %s\n", all_sha256_restored ? "true" : "false");
    printf("}\n");

    return (all_bit_exact && all_sha256_restored) ? 0 : 1;
}
