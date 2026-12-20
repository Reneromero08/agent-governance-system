/*
 * pillar1_z6_mv_pir_catalytic_treeeval.c
 *
 * Explicit composite-modulus Z_6 matching-vector (MV) family constructor
 * (CRT + Lucas + Vandermonde expansion) and 3-adaptive+1-static query
 * Z_6 MV-PIR catalytic TreeEval engine on general random-oracle gate tables
 * (d = 2, h = 2..6, b = 4, 6, 8).
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_BYTES 4096
#define MAX_B 8
#define MAX_H 6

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
        for (int j = 0; j < 8; j++) {
            tape[i + j] = (uint8_t)((v >> (8 * j)) & 0xFFU);
        }
    }
}

static uint64_t ncr_u64(int n, int r) {
    if (r < 0 || r > n) return 0;
    if (r > n - r) r = n - r;
    uint64_t res = 1;
    for (int i = 1; i <= r; i++) {
        res = (res * (uint64_t)(n - r + i)) / (uint64_t)i;
    }
    return res;
}

static int ncr_mod_p(int n, int r, int p) {
    if (r < 0) return 0;
    int res = 1;
    while (n > 0 || r > 0) {
        int ni = n % p;
        int ri = r % p;
        if (ri > ni) return 0;
        int num = 1, den = 1;
        for (int i = 1; i <= ri; i++) {
            num = (num * (ni - ri + i)) % p;
            den = (den * i) % p;
        }
        int inv = 1;
        for (int i = 0; i < p - 2; i++) inv = (inv * den) % p;
        res = (res * num * inv) % p;
        n /= p;
        r /= p;
    }
    return res;
}

/* Compute P_p(t) = 1 - C(t - w - 1, q - 1) mod p via Vandermonde expansion. */
static int mv_poly_mod_p(int t, int w, int q, int p) {
    int k = q - 1;
    int acc = 0;
    for (int r = 0; r <= k; r++) {
        int b_coeff = ncr_mod_p(w + k - r, k - r, p);
        if (((k - r) & 1) != 0) b_coeff = (p - b_coeff) % p;
        int ct = ncr_mod_p(t, r, p);
        acc = (acc + b_coeff * ct) % p;
    }
    return (1 - acc + p) % p;
}

/* Generate the first N constant-weight binary vectors of length n, weight w. */
static void gen_cw_code(uint32_t *code, int N, int n, int w) {
    uint32_t mask = (w == 0) ? 0U : ((1U << w) - 1U);
    uint32_t limit = 1U << n;
    int count = 0;
    while (count < N && mask < limit) {
        code[count++] = mask;
        if (mask == 0U) break;
        uint32_t c = mask & (~mask + 1U);
        uint32_t r = mask + c;
        mask = (((r ^ mask) >> 2) / c) | r;
    }
    if (count < N) {
        fprintf(stderr, "ERROR: constant weight code C(%d,%d) < %d\n", n, w, N);
        exit(1);
    }
}

/* Enumerate all subsets of [0..n-1] with size <= max_sz. */
static int enumerate_subsets(int n, int max_sz, uint32_t *out, int *out_sz) {
    int cnt = 0;
    uint32_t limit = 1U << n;
    for (uint32_t m = 0; m < limit; m++) {
        int pc = __builtin_popcount(m);
        if (pc <= max_sz) {
            out[cnt++] = m;
        }
    }
    *out_sz = cnt;
    return cnt;
}

typedef struct {
    int b;
    int N;      /* 2^(2b) */
    int n;      /* codeword length */
    int w;      /* Hamming weight */
    int q1;     /* power of 2 */
    int q2;     /* power of 3 */
    int m2;     /* mod-2 coordinate count */
    int m3;     /* mod-3 coordinate count */
    int m_mv;   /* total Z_6 MV dimension = m2 + m3 */
    uint32_t *code;
    uint8_t p6_lut[32];
} MVParams;

static void init_mv_params(MVParams *mp, int b) {
    mp->b = b;
    mp->N = 1 << (2 * b);
    if (b == 4) {
        mp->n = 11; mp->w = 5; mp->q1 = 2; mp->q2 = 3;
    } else if (b == 6) {
        mp->n = 15; mp->w = 7; mp->q1 = 4; mp->q2 = 3;
    } else {
        mp->n = 19; mp->w = 9; mp->q1 = 4; mp->q2 = 3;
    }
    mp->m2 = 0;
    for (int r = 0; r < mp->q1; r++) mp->m2 += (int)ncr_u64(mp->n, r);
    mp->m3 = 0;
    for (int r = 0; r < mp->q2; r++) mp->m3 += (int)ncr_u64(mp->n, r);
    mp->m_mv = mp->m2 + mp->m3;
    mp->code = (uint32_t *)malloc((size_t)mp->N * sizeof(uint32_t));
    gen_cw_code(mp->code, mp->N, mp->n, mp->w);
    for (int t = 0; t <= mp->w; t++) {
        int p2 = mv_poly_mod_p(t, mp->w, mp->q1, 2);
        int p3 = mv_poly_mod_p(t, mp->w, mp->q2, 3);
        mp->p6_lut[t] = (uint8_t)((3 * p2 + 4 * p3) % 6);
    }
}

static void free_mv_params(MVParams *mp) {
    free(mp->code);
    mp->code = NULL;
}

/* Explicitly construct Z_6^{m_mv} vectors and verify MV property. */
static int verify_explicit_z6_mv(const MVParams *mp, int sample_pairs, int *out_diag_ok,
                                 int *out_off_ok, int *out_lut_ok,
                                 uint8_t *out_u_sample, uint8_t *out_v_sample) {
    int n = mp->n, w = mp->w, q1 = mp->q1, q2 = mp->q2;
    int m2 = mp->m2, m3 = mp->m3, m_mv = mp->m_mv;

    uint32_t *subs2 = (uint32_t *)malloc((size_t)m2 * sizeof(uint32_t));
    uint32_t *subs3 = (uint32_t *)malloc((size_t)m3 * sizeof(uint32_t));
    int s2c = 0, s3c = 0;
    enumerate_subsets(n, q1 - 1, subs2, &s2c);
    enumerate_subsets(n, q2 - 1, subs3, &s3c);

    int alpha2[16], alpha3[16];
    for (int r = 0; r < q1; r++) {
        int b_coeff = ncr_mod_p(w + q1 - 1 - r, q1 - 1 - r, 2);
        alpha2[r] = (r == 0) ? ((1 - b_coeff + 2) % 2) : ((2 - b_coeff) % 2);
    }
    for (int r = 0; r < q2; r++) {
        int k = q2 - 1;
        int b_coeff = ncr_mod_p(w + k - r, k - r, 3);
        if (((k - r) & 1) != 0) b_coeff = (3 - b_coeff) % 3;
        alpha3[r] = (r == 0) ? ((1 - b_coeff + 3) % 3) : ((3 - b_coeff) % 3);
    }

    uint8_t *u = (uint8_t *)malloc((size_t)m_mv);
    uint8_t *v = (uint8_t *)malloc((size_t)m_mv);

    int diag_ok = 0, off_ok = 0, lut_ok = 0, total_checked = 0;
    uint64_t rng = UINT64_C(0xC0FFEE1234567890) ^ (uint64_t)mp->b;

    int diag_count = (mp->N < sample_pairs) ? mp->N : sample_pairs;
    for (int i = 0; i < diag_count; i++) {
        uint32_t xi = mp->code[i];
        for (int c = 0; c < m2; c++) {
            int sub = __builtin_popcount(subs2[c]);
            uint8_t bit = ((xi & subs2[c]) == subs2[c]) ? 1U : 0U;
            u[c] = (uint8_t)((3 * alpha2[sub] * bit) % 6);
            v[c] = bit;
        }
        for (int c = 0; c < m3; c++) {
            int sub = __builtin_popcount(subs3[c]);
            uint8_t bit = ((xi & subs3[c]) == subs3[c]) ? 1U : 0U;
            u[m2 + c] = (uint8_t)((4 * alpha3[sub] * bit) % 6);
            v[m2 + c] = bit;
        }
        if (i == 0 && out_u_sample && out_v_sample) {
            memcpy(out_u_sample, u, (size_t)m_mv);
            memcpy(out_v_sample, v, (size_t)m_mv);
        }
        int dot = 0;
        for (int c = 0; c < m_mv; c++) dot = (dot + u[c] * v[c]) % 6;
        if (dot == 0) diag_ok++;
        if (dot == mp->p6_lut[w]) lut_ok++;
        total_checked++;
    }

    int off_count = sample_pairs;
    for (int t = 0; t < off_count; t++) {
        int i = (int)(splitmix64_next(&rng) % (uint64_t)mp->N);
        int j = (int)(splitmix64_next(&rng) % (uint64_t)mp->N);
        if (i == j) j = (j + 1) % mp->N;
        uint32_t xi = mp->code[i];
        uint32_t xj = mp->code[j];
        for (int c = 0; c < m2; c++) {
            int sub = __builtin_popcount(subs2[c]);
            uint8_t bi = ((xi & subs2[c]) == subs2[c]) ? 1U : 0U;
            uint8_t bj = ((xj & subs2[c]) == subs2[c]) ? 1U : 0U;
            u[c] = (uint8_t)((3 * alpha2[sub] * bi) % 6);
            v[c] = bj;
        }
        for (int c = 0; c < m3; c++) {
            int sub = __builtin_popcount(subs3[c]);
            uint8_t bi = ((xi & subs3[c]) == subs3[c]) ? 1U : 0U;
            uint8_t bj = ((xj & subs3[c]) == subs3[c]) ? 1U : 0U;
            u[m2 + c] = (uint8_t)((4 * alpha3[sub] * bi) % 6);
            v[m2 + c] = bj;
        }
        int dot = 0;
        for (int c = 0; c < m_mv; c++) dot = (dot + u[c] * v[c]) % 6;
        int ip = __builtin_popcount(xi & xj);
        if (dot == 1 || dot == 3 || dot == 4) off_ok++;
        if (dot == mp->p6_lut[ip]) lut_ok++;
        total_checked++;
    }

    free(subs2);
    free(subs3);
    free(u);
    free(v);

    *out_diag_ok = diag_ok;
    *out_off_ok = off_ok;
    *out_lut_ok = (lut_ok == total_checked) ? 1 : 0;
    return (diag_ok == diag_count && off_ok == off_count && lut_ok == total_checked) ? 1 : 0;
}

/*
 * Exact Z_6 MV-PIR decoder over F_7 (omega = 3 mod 7, order 6).
 * P4(X) = 1 + X + 3X^2 + 3X^3 (mod 7) satisfies:
 *   P4(w^0) = 1, P4(w^1) = 0, P4(w^3) = 0, P4(w^4) = 0 (mod 7).
 * Uses 3 adaptive queries (t = 1, 2, 3) + 1 static parity query (t = 0).
 */
static const uint8_t W_POW[4][6] = {
    {1, 1, 1, 1, 1, 1}, /* t=0 */
    {1, 3, 2, 6, 4, 5}, /* t=1 */
    {1, 2, 4, 1, 2, 4}, /* t=2 */
    {1, 6, 1, 6, 1, 6}  /* t=3 */
};
static const uint8_t DEC_C[4] = {1, 1, 3, 3};

static uint8_t mv_pir_eval_gate(const MVParams *mp, const uint8_t *table, int idx) {
    uint32_t xi = mp->code[idx];
    uint32_t acc[4][MAX_B];
    memset(acc, 0, sizeof(acc));
    int b = mp->b;
    int N = mp->N;
    for (int j = 0; j < N; j++) {
        uint8_t val = table[j];
        if (val == 0) continue;
        int ip = __builtin_popcount(xi & mp->code[j]);
        uint8_t s = mp->p6_lut[ip];
        uint8_t wt0 = 1;
        uint8_t wt1 = W_POW[1][s];
        uint8_t wt2 = W_POW[2][s];
        uint8_t wt3 = W_POW[3][s];
        for (int k = 0; k < b; k++) {
            if ((val >> k) & 1U) {
                acc[0][k] += wt0;
                acc[1][k] += wt1;
                acc[2][k] += wt2;
                acc[3][k] += wt3;
            }
        }
    }
    uint8_t out = 0;
    for (int k = 0; k < b; k++) {
        uint32_t res = 0;
        for (int t = 0; t < 4; t++) {
            res += (uint32_t)DEC_C[t] * (acc[t][k] % 7U);
        }
        uint8_t bit = (uint8_t)(res % 7U);
        if (bit & 1U) out |= (uint8_t)(1U << k);
    }
    return out;
}

typedef struct {
    int h;
    int b;
    int n_internal;
    int n_leaves;
    uint8_t *leaves;
    uint8_t **tables; /* one random-oracle table of size 2^(2b) per internal node */
} TreeInstance;

static void init_tree(TreeInstance *tr, int h, int b, uint64_t seed) {
    tr->h = h;
    tr->b = b;
    tr->n_leaves = 1 << h;
    tr->n_internal = (1 << h) - 1;
    uint64_t st = seed;
    uint8_t mask = (uint8_t)((1U << b) - 1U);
    tr->leaves = (uint8_t *)malloc((size_t)tr->n_leaves);
    for (int i = 0; i < tr->n_leaves; i++) {
        tr->leaves[i] = (uint8_t)(splitmix64_next(&st) & mask);
    }
    int tbl_sz = 1 << (2 * b);
    tr->tables = (uint8_t **)malloc((size_t)tr->n_internal * sizeof(uint8_t *));
    for (int u = 0; u < tr->n_internal; u++) {
        tr->tables[u] = (uint8_t *)malloc((size_t)tbl_sz);
        for (int j = 0; j < tbl_sz; j++) {
            tr->tables[u][j] = (uint8_t)(splitmix64_next(&st) & mask);
        }
    }
}

static void free_tree(TreeInstance *tr) {
    free(tr->leaves);
    for (int u = 0; u < tr->n_internal; u++) free(tr->tables[u]);
    free(tr->tables);
}

static uint8_t eval_ref(const TreeInstance *tr, int node, int depth) {
    if (depth == tr->h) {
        return tr->leaves[node - tr->n_internal];
    }
    uint8_t l = eval_ref(tr, 2 * node + 1, depth + 1);
    uint8_t r = eval_ref(tr, 2 * node + 2, depth + 1);
    int idx = ((int)l << tr->b) | (int)r;
    return tr->tables[node][idx];
}

typedef struct {
    const TreeInstance *tr;
    const MVParams *mp;
    uint8_t *tape;
    uint64_t eval_calls;
    uint64_t pir_queries;
    int max_slot_used;
    int max_clean_bits;
} CatCtx;

static void tape_xor_reg(uint8_t *tape, int slot, uint8_t val) {
    int byte_idx = slot % TAPE_BYTES;
    tape[byte_idx] ^= val;
}

static uint8_t tape_read_reg(const uint8_t *tape, int slot) {
    int byte_idx = slot % TAPE_BYTES;
    return tape[byte_idx];
}

/*
 * Catalytic XOR-reversible TreeEval using Z_6 MV-PIR gate evaluation.
 * Adds the evaluated node value XORed into tape[dest_slot].
 * Because general random-oracle gates are non-linear, each internal node
 * must compute both children, query Z_6 MV-PIR, and uncompute both children,
 * giving T_eval(h) = (4^(h+1) - 1) / 3 recursive calls.
 */
static void eval_cat_xor(CatCtx *ctx, int node, int depth, int dest_slot, int clean_stack_bits) {
    ctx->eval_calls++;
    if (dest_slot > ctx->max_slot_used) ctx->max_slot_used = dest_slot;
    int cur_clean = clean_stack_bits + ctx->tr->b + 2;
    if (cur_clean > ctx->max_clean_bits) ctx->max_clean_bits = cur_clean;

    if (depth == ctx->tr->h) {
        uint8_t lv = ctx->tr->leaves[node - ctx->tr->n_internal];
        tape_xor_reg(ctx->tape, dest_slot, lv);
        return;
    }

    int slot_l = dest_slot + 1;
    int slot_r = dest_slot + 2;
    uint8_t mask = (uint8_t)((1U << ctx->tr->b) - 1U);

    uint8_t old_l = tape_read_reg(ctx->tape, slot_l);
    uint8_t old_r = tape_read_reg(ctx->tape, slot_r);

    eval_cat_xor(ctx, 2 * node + 1, depth + 1, slot_l, clean_stack_bits + 2);
    uint8_t vl = (uint8_t)((tape_read_reg(ctx->tape, slot_l) ^ old_l) & mask);

    eval_cat_xor(ctx, 2 * node + 2, depth + 1, slot_r, clean_stack_bits + 2);
    uint8_t vr = (uint8_t)((tape_read_reg(ctx->tape, slot_r) ^ old_r) & mask);

    int idx = ((int)vl << ctx->tr->b) | (int)vr;
    uint8_t out = mv_pir_eval_gate(ctx->mp, ctx->tr->tables[node], idx);
    ctx->pir_queries += 4; /* 3 adaptive + 1 static parity query */
    tape_xor_reg(ctx->tape, dest_slot, out);

    /* Reverse-uncompute both children to restore catalytic slots. */
    eval_cat_xor(ctx, 2 * node + 2, depth + 1, slot_r, clean_stack_bits + 2);
    eval_cat_xor(ctx, 2 * node + 1, depth + 1, slot_l, clean_stack_bits + 2);
}

static int parity_u8(uint8_t x) {
    return __builtin_popcount((unsigned)x) & 1;
}

int main(void) {
    uint8_t tape_init[TAPE_BYTES];
    uint8_t tape_work[TAPE_BYTES];
    init_catalytic_tape(tape_init, UINT64_C(0x20261218C0DE0001));

    const int bs[3] = {4, 6, 8};
    const int hs[5] = {2, 3, 4, 5, 6};

    printf("{\n");
    printf("  \"pillar\": \"pillar1_z6_mv_pir_catalytic_treeeval\",\n");
    printf("  \"modulus\": 6,\n");
    printf("  \"pir_field\": 7,\n");
    printf("  \"pir_omega\": 3,\n");
    printf("  \"decoder_coeffs\": [1, 1, 3, 3],\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);

    printf("  \"mv_families\": [\n");
    MVParams mps[3];
    for (int bi = 0; bi < 3; bi++) {
        init_mv_params(&mps[bi], bs[bi]);
        int diag_ok = 0, off_ok = 0, lut_ok = 0;
        int sample_pairs = (bs[bi] == 4) ? 256 : 128;
        int mv_ok = verify_explicit_z6_mv(&mps[bi], sample_pairs, &diag_ok, &off_ok, &lut_ok, NULL, NULL);
        int s_cat_bits = 3 * mps[bi].m_mv; /* ceil(log2(6)) = 3 bits per Z_6 coord */
        double ratio_onehot = (double)s_cat_bits / (double)mps[bi].N;
        double poly_b = (double)(bs[bi] * bs[bi]);
        double ratio_poly = (double)s_cat_bits / poly_b;
        printf("    {\"b\": %d, \"N\": %d, \"n\": %d, \"w\": %d, \"q1\": %d, \"q2\": %d, "
               "\"m2\": %d, \"m3\": %d, \"m_mv\": %d, \"s_cat_bits\": %d, "
               "\"onehot_bits\": %d, \"ratio_vs_onehot\": %.6f, \"ratio_vs_b2\": %.4f, "
               "\"diag_checked\": %d, \"diag_ok\": %d, \"off_checked\": %d, \"off_ok\": %d, "
               "\"lut_exact_match\": %s, \"mv_verified\": %s}%s\n",
               mps[bi].b, mps[bi].N, mps[bi].n, mps[bi].w, mps[bi].q1, mps[bi].q2,
               mps[bi].m2, mps[bi].m3, mps[bi].m_mv, s_cat_bits,
               mps[bi].N, ratio_onehot, ratio_poly,
               sample_pairs, diag_ok, sample_pairs, off_ok,
               lut_ok ? "true" : "false", mv_ok ? "true" : "false",
               (bi < 2) ? "," : "");
    }
    printf("  ],\n");

    printf("  \"instances\": [\n");
    int total = 0, root_matches = 0, parity_matches = 0, tape_restored_cnt = 0;
    for (int bi = 0; bi < 3; bi++) {
        for (int hi = 0; hi < 5; hi++) {
            int b = bs[bi];
            int h = hs[hi];
            uint64_t seed = UINT64_C(0x13579BDF2468ACE0) + (uint64_t)(b * 100 + h);
            TreeInstance tr;
            init_tree(&tr, h, b, seed);

            uint8_t ref_root = eval_ref(&tr, 0, 0);
            int ref_par = parity_u8(ref_root);

            memcpy(tape_work, tape_init, TAPE_BYTES);
            uint8_t mask = (uint8_t)((1U << b) - 1U);
            uint8_t old_root_slot = tape_read_reg(tape_work, 0);

            CatCtx ctx;
            ctx.tr = &tr;
            ctx.mp = &mps[bi];
            ctx.tape = tape_work;
            ctx.eval_calls = 0;
            ctx.pir_queries = 0;
            ctx.max_slot_used = 0;
            ctx.max_clean_bits = 0;

            eval_cat_xor(&ctx, 0, 0, 0, 0);
            uint8_t cat_root = (uint8_t)((tape_read_reg(tape_work, 0) ^ old_root_slot) & mask);
            int cat_par = parity_u8(cat_root);

            /* Restore root slot to verify 100% catalytic tape restoration. */
            tape_xor_reg(tape_work, 0, cat_root);
            int tape_ok = (memcmp(tape_work, tape_init, TAPE_BYTES) == 0) ? 1 : 0;

            int r_ok = (cat_root == ref_root) ? 1 : 0;
            int p_ok = (cat_par == ref_par) ? 1 : 0;
            total++;
            root_matches += r_ok;
            parity_matches += p_ok;
            tape_restored_cnt += tape_ok;

            uint64_t dh = UINT64_C(1) << h;
            uint64_t h4 = UINT64_C(1) << (2 * h);
            double ratio_dh = (double)ctx.eval_calls / (double)dh;
            double ratio_4h = (double)ctx.eval_calls / (double)h4;
            int s_clean_bits = b + 2 * h + (int)ceil(log2((double)(ctx.max_slot_used + 1)));
            int cook_mertz_bits = (int)ceil(2.0 * (double)b + (double)h + log2((double)h + 1.0) * log2(log2((double)h + 2.0) + 1.0));
            int s_cat_bits = 3 * mps[bi].m_mv;

            printf("    {\"b\": %d, \"h\": %d, \"ref_root\": %u, \"cat_root\": %u, "
                   "\"ref_parity\": %d, \"cat_parity\": %d, \"root_match\": %s, "
                   "\"parity_match\": %s, \"tape_restored\": %s, "
                   "\"eval_calls\": %llu, \"d_pow_h\": %llu, \"four_pow_h\": %llu, "
                   "\"ratio_vs_dh\": %.4f, \"ratio_vs_4h\": %.4f, "
                   "\"pir_queries\": %llu, \"s_clean_bits\": %d, "
                   "\"cook_mertz_bits\": %d, \"s_cat_bits\": %d}%s\n",
                   b, h, (unsigned)ref_root, (unsigned)cat_root,
                   ref_par, cat_par,
                   r_ok ? "true" : "false", p_ok ? "true" : "false",
                   tape_ok ? "true" : "false",
                   (unsigned long long)ctx.eval_calls,
                   (unsigned long long)dh, (unsigned long long)h4,
                   ratio_dh, ratio_4h,
                   (unsigned long long)ctx.pir_queries,
                   s_clean_bits, cook_mertz_bits, s_cat_bits,
                   (total < 15) ? "," : "");

            free_tree(&tr);
        }
    }
    printf("  ],\n");

    printf("  \"total_instances\": %d,\n", total);
    printf("  \"root_matches\": %d,\n", root_matches);
    printf("  \"parity_matches\": %d,\n", parity_matches);
    printf("  \"tape_restored\": %d\n", tape_restored_cnt);
    printf("}\n");

    for (int bi = 0; bi < 3; bi++) free_mv_params(&mps[bi]);
    return (root_matches == total && parity_matches == total && tape_restored_cnt == total) ? 0 : 1;
}
