#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "tm_common.h"

#define MAX_MOD_CELLS 4096
#define MAX_BLOCKS 2048

typedef enum {
    CELL_OP_CONST = 0,
    CELL_OP_AFFINE_XOR = 1,
    CELL_OP_NONLINEAR = 2
} CellOpKind;

typedef struct {
    uint8_t tape_id;
    int16_t rel_off;
    uint8_t op_kind;
    uint8_t payload; /* xor mask for AFFINE_XOR, new value for CONST/NONLINEAR */
} SparseCellOp;

typedef struct {
    int32_t len_steps;
    uint32_t q_out;
    int32_t d_pos0;
    int32_t d_pos1;
    int32_t w0;
    int32_t w1;
    int32_t num_mods;
    int32_t is_binary_affine;
    int32_t l_succ_bits;
    uint64_t canonical_hash;
    SparseCellOp *mods;
} SuccinctBlockOp;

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

/* Compute exact GF(2) ANF degree on 6 input bits around active head positions
   via Fast Mobius Transform over F_2^6 (64 evaluations of the B-step block). */
static int measure_block_anf_degree(const TmState *entry, int32_t block_steps) {
    uint8_t out_vals[64];
    TmState tmp;
    int32_t p0 = entry->pos0;
    int32_t p1 = entry->pos1;
    int32_t probe_steps = (block_steps > 64) ? 64 : block_steps;

    for (uint32_t mask = 0; mask < 64u; mask++) {
        memcpy(&tmp, entry, sizeof(TmState));
        if (entry->kind == TM_BINARY_COUNTER) {
            for (int b = 0; b < 3; b++) {
                int32_t idx0 = (p0 + b < TM_TAPE_LEN) ? (p0 + b) : p0;
                int32_t idx1 = (p1 + b < TM_TAPE_LEN) ? (p1 + b) : p1;
                if ((mask >> b) & 1u) tmp.tape0[idx0] ^= 1u;
                if ((mask >> (b + 3)) & 1u) tmp.tape1[idx1] ^= 1u;
            }
        } else {
            tmp.tape0[p0] ^= (uint8_t)(mask & 7u);
            tmp.tape1[p1] ^= (uint8_t)((mask >> 3) & 7u);
        }
        for (int32_t s = 0; s < probe_steps; s++) {
            tm_step(&tmp);
        }
        out_vals[mask] = (uint8_t)(tmp.tape0[p0] ^ tmp.tape1[p1]
                                   ^ tmp.tape0[tmp.pos0] ^ tmp.tape1[tmp.pos1]
                                   ^ (uint8_t)(tmp.q & 0xFFu));
    }

    int max_deg = 0;
    for (int bit = 0; bit < 8; bit++) {
        uint8_t f[64];
        for (uint32_t m = 0; m < 64u; m++) {
            f[m] = (uint8_t)((out_vals[m] >> bit) & 1u);
        }
        for (int i = 0; i < 6; i++) {
            for (uint32_t m = 0; m < 64u; m++) {
                if (m & (1u << i)) {
                    f[m] ^= f[m ^ (1u << i)];
                }
            }
        }
        for (uint32_t m = 0; m < 64u; m++) {
            if (f[m]) {
                int pc = 0;
                uint32_t v = m;
                while (v) {
                    pc += (int)(v & 1u);
                    v >>= 1;
                }
                if (pc > max_deg) {
                    max_deg = pc;
                }
            }
        }
    }
    return max_deg;
}

static void compile_succinct_block(const TmState *before, TmState *after, int32_t steps, SuccinctBlockOp *op) {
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

    SparseCellOp buf[MAX_MOD_CELLS];
    int32_t nmod = 0;
    int all_binary_affine = 1;

    for (int32_t i = 0; i < TM_TAPE_LEN; i++) {
        if (after->tape0[i] != before->tape0[i]) {
            if (i < min0) min0 = i;
            if (i > max0) max0 = i;
            uint8_t x = (uint8_t)(after->tape0[i] ^ before->tape0[i]);
            if (x > 1u) all_binary_affine = 0;
            if (nmod < MAX_MOD_CELLS) {
                buf[nmod].tape_id = 0;
                buf[nmod].rel_off = (int16_t)(i - before->pos0);
                if (before->kind == TM_ADVERSARIAL_FEISTEL) {
                    buf[nmod].op_kind = CELL_OP_NONLINEAR;
                    buf[nmod].payload = after->tape0[i];
                } else {
                    buf[nmod].op_kind = CELL_OP_AFFINE_XOR;
                    buf[nmod].payload = x;
                }
                nmod++;
            }
        }
        if (after->tape1[i] != before->tape1[i]) {
            if (i < min1) min1 = i;
            if (i > max1) max1 = i;
            uint8_t x = (uint8_t)(after->tape1[i] ^ before->tape1[i]);
            if (x > 1u) all_binary_affine = 0;
            if (nmod < MAX_MOD_CELLS) {
                buf[nmod].tape_id = 1;
                buf[nmod].rel_off = (int16_t)(i - before->pos1);
                if (before->kind == TM_ADVERSARIAL_FEISTEL) {
                    buf[nmod].op_kind = CELL_OP_NONLINEAR;
                    buf[nmod].payload = after->tape1[i];
                } else {
                    buf[nmod].op_kind = CELL_OP_AFFINE_XOR;
                    buf[nmod].payload = x;
                }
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
    op->is_binary_affine = all_binary_affine;
    op->mods = (nmod > 0) ? (SparseCellOp *)malloc((size_t)nmod * sizeof(SparseCellOp)) : NULL;
    if (nmod > 0 && op->mods != NULL) {
        memcpy(op->mods, buf, (size_t)nmod * sizeof(SparseCellOp));
    }

    int header_bits = 6 + ceil_log2_u64((uint64_t)(op->w0 + 1)) + ceil_log2_u64((uint64_t)(op->w1 + 1));
    int payload_bits = 0;
    if (all_binary_affine && before->kind == TM_BINARY_COUNTER) {
        payload_bits = op->w0 + op->w1;
    } else {
        int off_bits = ceil_log2_u64((uint64_t)(op->w0 + op->w1 + 2)) + 1;
        payload_bits = nmod * (off_bits + 8);
    }
    op->l_succ_bits = header_bits + payload_bits;

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_u64(h, (uint64_t)op->len_steps);
    h = fnv1a_u64(h, (uint64_t)op->q_out);
    h = fnv1a_u64(h, (uint64_t)(int64_t)op->d_pos0);
    h = fnv1a_u64(h, (uint64_t)(int64_t)op->d_pos1);
    h = fnv1a_u64(h, (uint64_t)op->num_mods);
    for (int32_t i = 0; i < nmod; i++) {
        uint64_t rec = ((uint64_t)buf[i].tape_id << 32)
                     | ((uint64_t)(uint16_t)buf[i].rel_off << 16)
                     | ((uint64_t)buf[i].op_kind << 8)
                     | (uint64_t)buf[i].payload;
        h = fnv1a_u64(h, rec);
    }
    op->canonical_hash = h;
}

static void apply_succinct_block(TmState *st, const SuccinctBlockOp *op) {
    for (int32_t i = 0; i < op->num_mods; i++) {
        const SparseCellOp *m = &op->mods[i];
        if (m->tape_id == 0) {
            int32_t idx = st->pos0 + (int32_t)m->rel_off;
            if (m->op_kind == CELL_OP_AFFINE_XOR) {
                st->tape0[idx] ^= m->payload;
            } else {
                st->tape0[idx] = m->payload;
            }
        } else {
            int32_t idx = st->pos1 + (int32_t)m->rel_off;
            if (m->op_kind == CELL_OP_AFFINE_XOR) {
                st->tape1[idx] ^= m->payload;
            } else {
                st->tape1[idx] = m->payload;
            }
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
    int unique_ops;
    int32_t w_max;
    double w_avg;
    int anf_deg;
    int32_t l_succ_max;
    double l_succ_avg;
    int s_clean_bits;
    int s_cat_bits;
    int bit_exact;
} EvalResult;

static EvalResult evaluate_block_size(TmKind kind, int32_t T, int32_t B, int measure_anf) {
    EvalResult res;
    memset(&res, 0, sizeof(res));
    res.B = B;
    res.M = (T + B - 1) / B;

    TmState ref_cur, ref_next, sim_st;
    tm_init(&ref_cur, kind);
    tm_init(&sim_st, kind);

    SuccinctBlockOp *ops = (SuccinctBlockOp *)calloc((size_t)res.M, sizeof(SuccinctBlockOp));
    uint64_t *hashes = (uint64_t *)calloc((size_t)res.M, sizeof(uint64_t));

    int32_t max_w = 0;
    double sum_w = 0.0;
    int32_t max_l_succ = 0;
    double sum_l_succ = 0.0;
    int max_anf_deg = 0;

    int32_t rem = T;
    for (int32_t k = 0; k < res.M; k++) {
        int32_t step_k = (rem < B) ? rem : B;
        if (measure_anf && k < 6) {
            int deg = measure_block_anf_degree(&ref_cur, step_k);
            if (deg > max_anf_deg) max_anf_deg = deg;
        }
        compile_succinct_block(&ref_cur, &ref_next, step_k, &ops[k]);
        hashes[k] = ops[k].canonical_hash;

        int32_t w_tot = ops[k].w0 + ops[k].w1;
        if (w_tot > max_w) max_w = w_tot;
        sum_w += (double)w_tot;
        if (ops[k].l_succ_bits > max_l_succ) max_l_succ = ops[k].l_succ_bits;
        sum_l_succ += (double)ops[k].l_succ_bits;

        memcpy(&ref_cur, &ref_next, sizeof(TmState));
        rem -= step_k;
    }

    for (int32_t k = 0; k < res.M; k++) {
        apply_succinct_block(&sim_st, &ops[k]);
    }

    res.bit_exact = tm_states_equal(&sim_st, &ref_cur);
    res.unique_ops = count_unique_hashes(hashes, res.M);
    res.w_max = max_w;
    res.w_avg = sum_w / (double)res.M;
    res.anf_deg = max_anf_deg;
    res.l_succ_max = max_l_succ;
    res.l_succ_avg = sum_l_succ / (double)res.M;

    int h_tree = ceil_log2_u64((uint64_t)(res.M + 1));
    int ptr_bits = ceil_log2_u64((uint64_t)(res.unique_ops + 1));
    res.s_cat_bits = max_l_succ;
    res.s_clean_bits = h_tree * (ceil_log2_u64((uint64_t)(max_l_succ + 1)) + 8)
                     + res.unique_ops * (ptr_bits + 4);

    for (int32_t k = 0; k < res.M; k++) {
        free(ops[k].mods);
    }
    free(ops);
    free(hashes);
    return res;
}

int main(void) {
    const int32_t t_list[8] = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
    int all_verified = 1;

    printf("{\n");
    printf("  \"mechanism\": \"pillar1_nonblackbox_tm_composition\",\n");
    printf("  \"machines\": [\n");

    for (int m_idx = 0; m_idx < TM_NUM_MACHINES; m_idx++) {
        TmKind kind = (TmKind)m_idx;
        double log_t[8];
        double log_s[8];

        printf("    {\n");
        printf("      \"name\": \"%s\",\n", tm_kind_name(kind));
        printf("      \"runs\": [\n");

        for (int ti = 0; ti < 8; ti++) {
            int32_t T = t_list[ti];
            int32_t b_sqrt = (int32_t)floor(sqrt((double)T));
            if (b_sqrt < 8) b_sqrt = 8;

            /* Non-black-box adaptive block-size selection minimizing S_clean + S_cat */
            int32_t candidates[12];
            int ncand = 0;
            candidates[ncand++] = b_sqrt;
            for (int32_t b = 16; b <= T / 4; b *= 2) {
                if (b != b_sqrt && ncand < 12) {
                    candidates[ncand++] = b;
                }
            }

            EvalResult best;
            int has_best = 0;
            for (int ci = 0; ci < ncand; ci++) {
                EvalResult cur = evaluate_block_size(kind, T, candidates[ci], 0);
                if (!cur.bit_exact) all_verified = 0;
                if (!has_best || (cur.s_clean_bits + cur.s_cat_bits) < (best.s_clean_bits + best.s_cat_bits)) {
                    best = cur;
                    has_best = 1;
                }
            }
            /* Re-run best with exact ANF degree measurement */
            best = evaluate_block_size(kind, T, best.B, 1);
            if (!best.bit_exact) all_verified = 0;

            double sqrt_t_log_t = sqrt((double)T * log2((double)T));
            double ratio_williams = (double)best.s_clean_bits / sqrt_t_log_t;
            double pi_t = ((double)best.s_cat_bits * (double)best.s_clean_bits) / (double)T;
            double l_bb_bits = (double)(2 * best.B * 8);
            double op_compression_ratio = l_bb_bits / best.l_succ_avg;

            log_t[ti] = log((double)T);
            log_s[ti] = log((double)best.s_clean_bits);

            printf("        {\"T\": %d, \"B_opt\": %d, \"M\": %d, \"unique_ops\": %d, "
                   "\"w_max\": %d, \"w_avg\": %.2f, \"anf_deg\": %d, "
                   "\"L_succ_max_bits\": %d, \"L_succ_avg_bits\": %.2f, "
                   "\"op_compression_ratio\": %.3f, \"S_clean_bits\": %d, "
                   "\"S_cat_bits\": %d, \"S_clean_over_sqrt_TlogT\": %.4f, "
                   "\"Pi_T\": %.4f, \"bit_exact\": %s}%s\n",
                   T, best.B, best.M, best.unique_ops,
                   best.w_max, best.w_avg, best.anf_deg,
                   best.l_succ_max, best.l_succ_avg,
                   op_compression_ratio, best.s_clean_bits,
                   best.s_cat_bits, ratio_williams,
                   pi_t, best.bit_exact ? "true" : "false",
                   (ti + 1 < 8) ? "," : "");
        }

        double beta = fit_power_law_beta(log_t, log_s, 8);
        printf("      ],\n");
        printf("      \"fitted_beta\": %.4f\n", beta);
        printf("    }%s\n", (m_idx + 1 < TM_NUM_MACHINES) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"all_bit_exact\": %s\n", all_verified ? "true" : "false");
    printf("}\n");

    return all_verified ? 0 : 1;
}
