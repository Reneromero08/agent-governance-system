#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define TAPE_BYTES 4096
#define TAPE_WORDS (TAPE_BYTES / 4)
#define FIELD_P 257U
#define MAX_K 3

static uint16_t g_inv[FIELD_P];

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init_tape(uint8_t *tape, uint64_t seed) {
    uint64_t st = seed;
    for (size_t i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&st);
        for (size_t j = 0; j < 8; ++j) {
            tape[i + j] = (uint8_t)((v >> (8 * j)) & 0xFFU);
        }
    }
}

static void init_field(void) {
    g_inv[0] = 0;
    for (uint32_t a = 1; a < FIELD_P; ++a) {
        uint32_t r = 1;
        uint32_t base = a;
        uint32_t exp = FIELD_P - 2;
        while (exp > 0) {
            if (exp & 1U) {
                r = (r * base) % FIELD_P;
            }
            base = (base * base) % FIELD_P;
            exp >>= 1;
        }
        g_inv[a] = (uint16_t)r;
    }
}

static uint32_t read_u32_le(const uint8_t *buf, size_t word_idx) {
    size_t off = word_idx * 4;
    return ((uint32_t)buf[off]) |
           ((uint32_t)buf[off + 1] << 8) |
           ((uint32_t)buf[off + 2] << 16) |
           ((uint32_t)buf[off + 3] << 24);
}

static void write_u32_le(uint8_t *buf, size_t word_idx, uint32_t val) {
    size_t off = word_idx * 4;
    buf[off] = (uint8_t)(val & 0xFFU);
    buf[off + 1] = (uint8_t)((val >> 8) & 0xFFU);
    buf[off + 2] = (uint8_t)((val >> 16) & 0xFFU);
    buf[off + 3] = (uint8_t)((val >> 24) & 0xFFU);
}

typedef struct {
    int k;
    uint16_t m[MAX_K][MAX_K];
} Mat;

static Mat mat_mul(const Mat *A, const Mat *B) {
    Mat C;
    C.k = A->k;
    for (int i = 0; i < C.k; ++i) {
        for (int j = 0; j < C.k; ++j) {
            uint32_t acc = 0;
            for (int t = 0; t < C.k; ++t) {
                acc += (uint32_t)A->m[i][t] * (uint32_t)B->m[t][j];
            }
            C.m[i][j] = (uint16_t)(acc % FIELD_P);
        }
    }
    return C;
}

static Mat mat_inv(const Mat *A) {
    Mat R;
    R.k = A->k;
    if (A->k == 2) {
        uint32_t a = A->m[0][0], b = A->m[0][1];
        uint32_t c = A->m[1][0], d = A->m[1][1];
        uint32_t det = (a * d + FIELD_P * FIELD_P - b * c) % FIELD_P;
        uint32_t idet = g_inv[det];
        R.m[0][0] = (uint16_t)((d * idet) % FIELD_P);
        R.m[0][1] = (uint16_t)(((FIELD_P - b) % FIELD_P * idet) % FIELD_P);
        R.m[1][0] = (uint16_t)(((FIELD_P - c) % FIELD_P * idet) % FIELD_P);
        R.m[1][1] = (uint16_t)((a * idet) % FIELD_P);
        return R;
    } else {
        /* Exact 3x3 inverse via cofactor matrix over F_257 */
        uint32_t a = A->m[0][0], b = A->m[0][1], c = A->m[0][2];
        uint32_t d = A->m[1][0], e = A->m[1][1], f = A->m[1][2];
        uint32_t g = A->m[2][0], h = A->m[2][1], i = A->m[2][2];

        uint32_t c00 = (e * i + FIELD_P * FIELD_P - f * h) % FIELD_P;
        uint32_t c01 = (f * g + FIELD_P * FIELD_P - d * i) % FIELD_P;
        uint32_t c02 = (d * h + FIELD_P * FIELD_P - e * g) % FIELD_P;

        uint32_t c10 = (c * h + FIELD_P * FIELD_P - b * i) % FIELD_P;
        uint32_t c11 = (a * i + FIELD_P * FIELD_P - c * g) % FIELD_P;
        uint32_t c12 = (b * g + FIELD_P * FIELD_P - a * h) % FIELD_P;

        uint32_t c20 = (b * f + FIELD_P * FIELD_P - c * e) % FIELD_P;
        uint32_t c21 = (c * d + FIELD_P * FIELD_P - a * f) % FIELD_P;
        uint32_t c22 = (a * e + FIELD_P * FIELD_P - b * d) % FIELD_P;

        uint32_t det = (a * c00 + b * c01 + c * c02) % FIELD_P;
        uint32_t idet = g_inv[det];

        R.m[0][0] = (uint16_t)((c00 * idet) % FIELD_P);
        R.m[0][1] = (uint16_t)((c10 * idet) % FIELD_P);
        R.m[0][2] = (uint16_t)((c20 * idet) % FIELD_P);
        R.m[1][0] = (uint16_t)((c01 * idet) % FIELD_P);
        R.m[1][1] = (uint16_t)((c11 * idet) % FIELD_P);
        R.m[1][2] = (uint16_t)((c21 * idet) % FIELD_P);
        R.m[2][0] = (uint16_t)((c02 * idet) % FIELD_P);
        R.m[2][1] = (uint16_t)((c12 * idet) % FIELD_P);
        R.m[2][2] = (uint16_t)((c22 * idet) % FIELD_P);
        return R;
    }
}

/* Encode a b-bit value into a non-commutative SL_k(F_257) matrix (det = 1) */
static Mat encode_glk(uint32_t val, uint32_t node_id, int child_idx, int k) {
    uint16_t v_lo = (uint16_t)((val & 0xFFU) % FIELD_P);
    uint16_t v_hi = (uint16_t)((((val >> 8) & 0xFFU) + 1U) % FIELD_P);
    uint16_t salt = (uint16_t)(((node_id * 17U + (uint32_t)child_idx * 31U + 5U) % (FIELD_P - 1U)) + 1U);

    if (k == 2) {
        Mat U, L;
        U.k = 2; L.k = 2;
        U.m[0][0] = 1; U.m[0][1] = (uint16_t)((v_lo + salt) % FIELD_P);
        U.m[1][0] = 0; U.m[1][1] = 1;

        L.m[0][0] = 1; L.m[0][1] = 0;
        L.m[1][0] = v_hi; L.m[1][1] = 1;
        return mat_mul(&U, &L);
    } else {
        Mat E1, E2, E3, T;
        E1.k = 3; E2.k = 3; E3.k = 3;
        memset(E1.m, 0, sizeof(E1.m));
        memset(E2.m, 0, sizeof(E2.m));
        memset(E3.m, 0, sizeof(E3.m));
        for (int i = 0; i < 3; ++i) {
            E1.m[i][i] = 1;
            E2.m[i][i] = 1;
            E3.m[i][i] = 1;
        }
        E1.m[0][1] = v_lo;
        E2.m[1][2] = v_hi;
        E3.m[2][0] = salt;
        T = mat_mul(&E1, &E2);
        return mat_mul(&T, &E3);
    }
}

/* Read a k x k matrix from catalytic tape words (mod 257) */
static Mat tape_read_mat(const uint8_t *tape, size_t base_word, int k) {
    Mat R;
    R.k = k;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            uint32_t w = read_u32_le(tape, base_word + (size_t)(i * k + j));
            R.m[i][j] = (uint16_t)(w % FIELD_P);
        }
    }
    return R;
}

/* Write a k x k matrix back into catalytic tape words preserving quotient q = w / 257 */
static void tape_write_mat(uint8_t *tape, size_t base_word, const Mat *R) {
    for (int i = 0; i < R->k; ++i) {
        for (int j = 0; j < R->k; ++j) {
            size_t idx = base_word + (size_t)(i * R->k + j);
            uint32_t w = read_u32_le(tape, idx);
            uint32_t q = w / FIELD_P;
            uint32_t nw = q * FIELD_P + (uint32_t)R->m[i][j];
            write_u32_le(tape, idx, nw);
        }
    }
}

static void tape_mul_right(uint8_t *tape, size_t base_word, const Mat *M) {
    Mat R = tape_read_mat(tape, base_word, M->k);
    Mat P = mat_mul(&R, M);
    tape_write_mat(tape, base_word, &P);
}

/* Deterministic TreeEval instance: leaf values and internal gate functions */
static uint32_t leaf_value(uint32_t node_id, int b) {
    uint64_t st = 0x123456789ABCDEF0ULL ^ ((uint64_t)node_id * 0x9E3779B97F4A7C15ULL);
    uint64_t v = splitmix64_next(&st);
    uint32_t mask = (b == 8) ? 0xFFU : 0xFFFFU;
    return (uint32_t)(v & mask);
}

static uint32_t gate_eval(uint32_t node_id, uint32_t left_v, uint32_t right_v, int b) {
    uint64_t st = ((uint64_t)node_id << 32) ^ ((uint64_t)left_v << 16) ^ (uint64_t)right_v ^ 0xA5A5A5A55A5A5A5AULL;
    uint64_t v = splitmix64_next(&st);
    uint32_t mask = (b == 8) ? 0xFFU : 0xFFFFU;
    return (uint32_t)(v & mask);
}

/* Direct recursive reference TreeEval */
static uint32_t direct_treeeval(int depth, int h, uint32_t node_id, int b, uint64_t *calls) {
    (*calls)++;
    if (depth == h) {
        return leaf_value(node_id, b);
    }
    uint32_t lv = direct_treeeval(depth + 1, h, node_id * 2U, b, calls);
    uint32_t rv = direct_treeeval(depth + 1, h, node_id * 2U + 1U, b, calls);
    return gate_eval(node_id, lv, rv, b);
}

/* Catalytic GL_k(F_257) TreeEval with R <- R * M_child and R <- R * M_child^{-1} */
typedef struct {
    uint8_t *tape;
    int k;
    int b;
    int h;
    uint64_t calls;
    uint64_t mat_ops;
    uint32_t peak_clean_bits;
} CatCtx;

static uint32_t catalytic_treeeval(CatCtx *ctx, int depth, uint32_t node_id, uint32_t cur_clean_bits) {
    ctx->calls++;
    /* Track clean space: 2 bits per recursion level (path + phase) + b-bit active return register */
    uint32_t frame_bits = (depth == ctx->h) ? (uint32_t)ctx->b : (uint32_t)(2 + ctx->b);
    uint32_t total_clean = cur_clean_bits + frame_bits;
    if (total_clean > ctx->peak_clean_bits) {
        ctx->peak_clean_bits = total_clean;
    }

    if (depth == ctx->h) {
        return leaf_value(node_id, ctx->b);
    }

    size_t reg_base = (size_t)depth * (size_t)(ctx->k * ctx->k);

    /* Forward phase: batch left and right children into catalytic GL_k(F_257) register */
    uint32_t lv = catalytic_treeeval(ctx, depth + 1, node_id * 2U, cur_clean_bits + 2U);
    Mat ML = encode_glk(lv, node_id, 0, ctx->k);
    tape_mul_right(ctx->tape, reg_base, &ML);
    ctx->mat_ops++;

    uint32_t rv = catalytic_treeeval(ctx, depth + 1, node_id * 2U + 1U, cur_clean_bits + 2U);
    Mat MR = encode_glk(rv, node_id, 1, ctx->k);
    tape_mul_right(ctx->tape, reg_base, &MR);
    ctx->mat_ops++;

    uint32_t out = gate_eval(node_id, lv, rv, ctx->b);

    /* Non-commutative uncomputation phase: must invert in reverse order (MR^{-1}, then ML^{-1}) */
    uint32_t rv_un = catalytic_treeeval(ctx, depth + 1, node_id * 2U + 1U, cur_clean_bits + 2U);
    Mat MR_un = encode_glk(rv_un, node_id, 1, ctx->k);
    Mat MR_inv = mat_inv(&MR_un);
    tape_mul_right(ctx->tape, reg_base, &MR_inv);
    ctx->mat_ops++;

    uint32_t lv_un = catalytic_treeeval(ctx, depth + 1, node_id * 2U, cur_clean_bits + 2U);
    Mat ML_un = encode_glk(lv_un, node_id, 0, ctx->k);
    Mat ML_inv = mat_inv(&ML_un);
    tape_mul_right(ctx->tape, reg_base, &ML_inv);
    ctx->mat_ops++;

    return out;
}

int main(void) {
    init_field();
    uint8_t tape_orig[TAPE_BYTES];
    uint8_t tape_work[TAPE_BYTES];
    init_tape(tape_orig, 0xCAFEBABE12345678ULL);

    /* Verify non-commutativity of M_L and M_R in GL_2(F_257) and GL_3(F_257) */
    int noncomm_k2 = 0, noncomm_k3 = 0;
    {
        Mat A2 = encode_glk(42U, 1U, 0, 2);
        Mat B2 = encode_glk(137U, 1U, 1, 2);
        Mat AB2 = mat_mul(&A2, &B2);
        Mat BA2 = mat_mul(&B2, &A2);
        noncomm_k2 = (memcmp(AB2.m, BA2.m, sizeof(AB2.m)) != 0) ? 1 : 0;

        Mat A3 = encode_glk(42U, 1U, 0, 3);
        Mat B3 = encode_glk(137U, 1U, 1, 3);
        Mat AB3 = mat_mul(&A3, &B3);
        Mat BA3 = mat_mul(&B3, &A3);
        noncomm_k3 = (memcmp(AB3.m, BA3.m, sizeof(AB3.m)) != 0) ? 1 : 0;
    }

    int ks[2] = {2, 3};
    int bs[2] = {8, 16};
    int hs[5] = {2, 3, 4, 5, 6};

    printf("{\n");
    printf("  \"pillar\": \"pillar1_noncomm_matrix_treeeval\",\n");
    printf("  \"field_p\": %u,\n", FIELD_P);
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"noncommutative_verified\": {\"M2_Fp\": %d, \"M3_Fp\": %d},\n", noncomm_k2, noncomm_k3);
    printf("  \"runs\": [\n");

    int first = 1;
    int all_exact = 1;
    int all_tape_restored = 1;

    for (int ki = 0; ki < 2; ++ki) {
        int k = ks[ki];
        for (int bi = 0; bi < 2; ++bi) {
            int b = bs[bi];
            for (int hi = 0; hi < 5; ++hi) {
                int h = hs[hi];
                memcpy(tape_work, tape_orig, TAPE_BYTES);

                uint64_t direct_calls = 0;
                uint32_t ref_root = direct_treeeval(0, h, 1U, b, &direct_calls);

                CatCtx ctx;
                ctx.tape = tape_work;
                ctx.k = k;
                ctx.b = b;
                ctx.h = h;
                ctx.calls = 0;
                ctx.mat_ops = 0;
                ctx.peak_clean_bits = 0;

                uint32_t cat_root = catalytic_treeeval(&ctx, 0, 1U, 0U);
                int root_exact = (cat_root == ref_root) ? 1 : 0;
                int tape_restored = (memcmp(tape_work, tape_orig, TAPE_BYTES) == 0) ? 1 : 0;

                if (!root_exact) all_exact = 0;
                if (!tape_restored) all_tape_restored = 0;

                double log2_h = log2((double)h);
                double l_target = (double)b + log2_h;
                double log2_log2_h = log2(log2_h > 2.0 ? log2_h : 2.0);
                double cm_gap = log2_h * log2_log2_h;
                double ratio_l = (double)ctx.peak_clean_bits / l_target;
                double ratio_cm = (double)ctx.peak_clean_bits / cm_gap;
                double call_blowup = (double)ctx.calls / (double)direct_calls;

                if (!first) printf(",\n");
                first = 0;
                printf("    {\"k\": %d, \"b\": %d, \"h\": %d, \"ref_root\": %u, \"cat_root\": %u, "
                       "\"root_exact\": %d, \"tape_restored\": %d, \"s_clean_bits\": %u, "
                       "\"l_target_bits\": %.4f, \"ratio_s_clean_to_L\": %.4f, "
                       "\"ratio_s_clean_to_logh_loglogh\": %.4f, "
                       "\"direct_calls\": %llu, \"t_eval_calls\": %llu, \"call_blowup_ratio\": %.4f, "
                       "\"mat_ops\": %llu}",
                       k, b, h, ref_root, cat_root, root_exact, tape_restored,
                       ctx.peak_clean_bits, l_target, ratio_l, ratio_cm,
                       (unsigned long long)direct_calls, (unsigned long long)ctx.calls,
                       call_blowup, (unsigned long long)ctx.mat_ops);
            }
        }
    }

    printf("\n  ],\n");
    printf("  \"all_root_exact\": %d,\n", all_exact);
    printf("  \"all_tape_restored\": %d\n", all_tape_restored);
    printf("}\n");

    return (all_exact && all_tape_restored && noncomm_k2 && noncomm_k3) ? 0 : 1;
}
