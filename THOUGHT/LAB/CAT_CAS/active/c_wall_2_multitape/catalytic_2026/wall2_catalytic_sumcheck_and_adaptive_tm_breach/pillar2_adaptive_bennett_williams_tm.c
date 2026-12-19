#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "tm_common.h"

#define MAX_MOD_CELLS 4096
#define MAX_ADAPT_BLOCKS 4096
#define PROBE_WIN 16

typedef struct {
    uint8_t tape_id;
    int16_t rel_off;
    uint8_t is_binary_xor;
    uint8_t payload;
} AdaptCellOp;

typedef struct {
    int32_t len_steps;
    int is_chaotic;
    int bennett_levels;
    double h_head;
    uint32_t q_out;
    int32_t d_pos0;
    int32_t d_pos1;
    int32_t w0;
    int32_t w1;
    int32_t num_mods;
    int32_t l_succ_bits;
    int32_t bennett_sub_l_succ_bits;
    uint64_t hash;
    AdaptCellOp *mods;
} AdaptBlockOp;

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
 * Probe a short lookahead window of len_probe steps to compute:
 * - Shannon entropy H(head_i) of 2-tape head movement pairs (d0, d1)
 * - Nonlinear byte mutation fraction and head span ratio
 * Returns 1 if chaotic expander burst detected, 0 if structured/local regime.
 */
static int probe_local_regime(const TmState *start, int32_t rem, double *out_h_head, double *out_mut_rate) {
    int32_t plen = (rem < PROBE_WIN) ? rem : PROBE_WIN;
    if (plen <= 0) {
        *out_h_head = 0.0;
        *out_mut_rate = 0.0;
        return 0;
    }

    TmState st;
    memcpy(&st, start, sizeof(TmState));

    int move_counts[9];
    memset(move_counts, 0, sizeof(move_counts));

    int32_t min0 = st.pos0, max0 = st.pos0;
    int32_t min1 = st.pos1, max1 = st.pos1;
    int nonlin_writes = 0;

    for (int32_t s = 0; s < plen; s++) {
        int32_t p0 = st.pos0;
        int32_t p1 = st.pos1;
        uint8_t old0 = st.tape0[p0];
        uint8_t old1 = st.tape1[p1];

        tm_step(&st);

        int32_t d0 = st.pos0 - p0;
        int32_t d1 = st.pos1 - p1;
        int idx = (d0 + 1) * 3 + (d1 + 1);
        if (idx >= 0 && idx < 9) {
            move_counts[idx]++;
        }

        if (st.pos0 < min0) min0 = st.pos0;
        if (st.pos0 > max0) max0 = st.pos0;
        if (st.pos1 < min1) min1 = st.pos1;
        if (st.pos1 > max1) max1 = st.pos1;

        uint8_t diff0 = (uint8_t)(st.tape0[p0] ^ old0);
        uint8_t diff1 = (uint8_t)(st.tape1[p1] ^ old1);
        if (diff0 > 1u && diff1 > 1u) {
            nonlin_writes++;
        }
    }

    double h_head = 0.0;
    for (int i = 0; i < 9; i++) {
        if (move_counts[i] > 0) {
            double p = (double)move_counts[i] / (double)plen;
            h_head -= p * log2(p);
        }
    }

    double mut_rate = (double)nonlin_writes / (double)plen;
    double span_ratio = (double)((max0 - min0 + 1) + (max1 - min1 + 1)) / (2.0 * (double)plen);

    *out_h_head = h_head;
    *out_mut_rate = mut_rate;

    /* Chaotic expander burst iff high nonlinear dual-tape mutation AND dispersive walk */
    return (mut_rate >= 0.50 && (h_head >= 0.50 || span_ratio >= 0.40)) ? 1 : 0;
}

static void compile_adapt_block(
    const TmState *before,
    TmState *after_out,
    int32_t steps,
    int is_chaotic,
    double h_head,
    AdaptBlockOp *op
) {
    memcpy(after_out, before, sizeof(TmState));

    int k_levels = 1;
    int32_t max_sub_l_succ = 0;

    if (is_chaotic && steps >= 8) {
        /* Bennett k-level reversible pebbling over subsegments of length ceil(steps / k) */
        k_levels = ceil_log2_u64((uint64_t)steps);
        if (k_levels < 2) k_levels = 2;
        int32_t sub_len = (steps + k_levels - 1) / k_levels;
        int32_t done = 0;
        while (done < steps) {
            int32_t sl = (steps - done < sub_len) ? (steps - done) : sub_len;
            TmState sub_start;
            memcpy(&sub_start, after_out, sizeof(TmState));
            for (int32_t s = 0; s < sl; s++) {
                tm_step(after_out);
            }
            int32_t sub_mods = 0;
            int32_t smin0 = sub_start.pos0, smax0 = sub_start.pos0;
            int32_t smin1 = sub_start.pos1, smax1 = sub_start.pos1;
            for (int32_t i = 0; i < TM_TAPE_LEN; i++) {
                if (after_out->tape0[i] != sub_start.tape0[i]) {
                    if (i < smin0) smin0 = i;
                    if (i > smax0) smax0 = i;
                    sub_mods++;
                }
                if (after_out->tape1[i] != sub_start.tape1[i]) {
                    if (i < smin1) smin1 = i;
                    if (i > smax1) smax1 = i;
                    sub_mods++;
                }
            }
            int32_t sw = (smax0 - smin0 + 1) + (smax1 - smin1 + 1);
            int sub_bits = 12 + sub_mods * (ceil_log2_u64((uint64_t)(sw + 2)) + 9);
            if (sub_bits > max_sub_l_succ) max_sub_l_succ = sub_bits;
            done += sl;
        }
    } else {
        for (int32_t s = 0; s < steps; s++) {
            tm_step(after_out);
        }
    }

    AdaptCellOp buf[MAX_MOD_CELLS];
    int32_t nmod = 0;
    int32_t min0 = before->pos0, max0 = before->pos0;
    int32_t min1 = before->pos1, max1 = before->pos1;
    if (after_out->pos0 < min0) min0 = after_out->pos0;
    if (after_out->pos0 > max0) max0 = after_out->pos0;
    if (after_out->pos1 < min1) min1 = after_out->pos1;
    if (after_out->pos1 > max1) max1 = after_out->pos1;

    int all_binary = 1;
    for (int32_t i = 0; i < TM_TAPE_LEN; i++) {
        if (after_out->tape0[i] != before->tape0[i]) {
            if (i < min0) min0 = i;
            if (i > max0) max0 = i;
            uint8_t x = (uint8_t)(after_out->tape0[i] ^ before->tape0[i]);
            if (x > 1u) all_binary = 0;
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
            if (x > 1u) all_binary = 0;
            if (nmod < MAX_MOD_CELLS) {
                buf[nmod].tape_id = 1;
                buf[nmod].rel_off = (int16_t)(i - before->pos1);
                buf[nmod].is_binary_xor = (x <= 1u) ? 1u : 0u;
                buf[nmod].payload = (x <= 1u) ? x : after_out->tape1[i];
                nmod++;
            }
        }
    }

    op->len_steps = steps;
    op->is_chaotic = is_chaotic;
    op->bennett_levels = k_levels;
    op->h_head = h_head;
    op->q_out = after_out->q;
    op->d_pos0 = after_out->pos0 - before->pos0;
    op->d_pos1 = after_out->pos1 - before->pos1;
    op->w0 = max0 - min0 + 1;
    op->w1 = max1 - min1 + 1;
    op->num_mods = nmod;
    op->mods = (nmod > 0) ? (AdaptCellOp *)malloc((size_t)nmod * sizeof(AdaptCellOp)) : NULL;
    if (nmod > 0 && op->mods != NULL) {
        memcpy(op->mods, buf, (size_t)nmod * sizeof(AdaptCellOp));
    }

    int header_bits = 6 + ceil_log2_u64((uint64_t)(op->w0 + 1)) + ceil_log2_u64((uint64_t)(op->w1 + 1));
    if (all_binary && !is_chaotic) {
        op->l_succ_bits = header_bits + op->w0 + op->w1;
    } else {
        int off_bits = ceil_log2_u64((uint64_t)(op->w0 + op->w1 + 2)) + 1;
        op->l_succ_bits = header_bits + nmod * (off_bits + 8);
    }
    op->bennett_sub_l_succ_bits = (is_chaotic && max_sub_l_succ > 0 && max_sub_l_succ < op->l_succ_bits)
                                ? max_sub_l_succ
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

static void apply_adapt_block(TmState *st, const AdaptBlockOp *op) {
    for (int32_t i = 0; i < op->num_mods; i++) {
        const AdaptCellOp *m = &op->mods[i];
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

/* Uniform fixed-block Williams baseline for direct comparison */
static void compute_uniform_williams_baseline(TmKind kind, int32_t T, int *out_s_clean, int *out_s_cat) {
    int32_t B_unif = (int32_t)floor(sqrt((double)T / log2((double)T)));
    if (B_unif < 16) B_unif = 16;
    int32_t M_unif = (T + B_unif - 1) / B_unif;

    TmState cur, nxt;
    tm_init(&cur, kind);
    int32_t max_l = 0;
    int32_t rem = T;
    for (int32_t k = 0; k < M_unif; k++) {
        int32_t sk = (rem < B_unif) ? rem : B_unif;
        AdaptBlockOp tmp;
        compile_adapt_block(&cur, &nxt, sk, 0, 0.0, &tmp);
        if (tmp.l_succ_bits > max_l) max_l = tmp.l_succ_bits;
        free(tmp.mods);
        memcpy(&cur, &nxt, sizeof(TmState));
        rem -= sk;
    }
    int h_tree = ceil_log2_u64((uint64_t)(M_unif + 1));
    *out_s_cat = max_l;
    *out_s_clean = h_tree * (ceil_log2_u64((uint64_t)(max_l + 1)) + 8)
                 + M_unif * (ceil_log2_u64((uint64_t)(M_unif + 1)) + 4);
}

int main(void) {
    tm_ensure_tables();
    const TmKind targets[4] = {
        TM_MIXED_STRUCTURED_FEISTEL,
        TM_UNIVERSAL_INTERP,
        TM_BITONIC_SORT,
        TM_ADVERSARIAL_FEISTEL
    };
    const int32_t t_list[8] = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768};

    int all_bit_exact = 1;

    printf("{\n");
    printf("  \"mechanism\": \"pillar2_adaptive_bennett_williams_tm\",\n");
    printf("  \"machines\": [\n");

    for (int mi = 0; mi < 4; mi++) {
        TmKind kind = targets[mi];
        double log_t[8];
        double log_s[8];

        printf("    {\n");
        printf("      \"name\": \"%s\",\n", tm_kind_name(kind));
        printf("      \"runs\": [\n");

        for (int ti = 0; ti < 8; ti++) {
            int32_t T = t_list[ti];

            /* Online adaptive block bounds */
            int32_t B_large = (int32_t)floor(8.0 * sqrt((double)T));
            if (B_large < 256) B_large = 256;
            if (B_large > 4096) B_large = 4096;
            if (B_large > T) B_large = T;

            int32_t B_tight = (int32_t)floor(sqrt((double)T));
            if (B_tight < 16) B_tight = 16;
            if (B_tight > 256) B_tight = 256;

            TmState ref_cur, cur, nxt, sim_st;
            tm_init(&ref_cur, kind);
            tm_init(&cur, kind);
            tm_init(&sim_st, kind);

            for (int32_t s = 0; s < T; s++) {
                tm_step(&ref_cur);
            }

            AdaptBlockOp *blocks = (AdaptBlockOp *)calloc(MAX_ADAPT_BLOCKS, sizeof(AdaptBlockOp));
            uint64_t *hashes = (uint64_t *)calloc(MAX_ADAPT_BLOCKS, sizeof(uint64_t));
            int32_t num_blocks = 0;
            int32_t m_structured = 0;
            int32_t m_chaotic = 0;
            int64_t sum_b_struct = 0;
            int64_t sum_b_chaotic = 0;
            double sum_h_head = 0.0;

            int32_t steps_done = 0;
            int32_t max_cat_bits = 0;
            int32_t max_bennett_levels = 1;
            int32_t max_w = 0;

            while (steps_done < T && num_blocks < MAX_ADAPT_BLOCKS) {
                int32_t rem = T - steps_done;
                double h_head = 0.0, mut_rate = 0.0;
                int is_chaotic = probe_local_regime(&cur, rem, &h_head, &mut_rate);

                int32_t b_i = 0;
                if (is_chaotic) {
                    /* Tight Bennett-pebbled block during chaotic expander burst */
                    b_i = (rem < B_tight) ? rem : B_tight;
                    /* Check if burst ends early before B_tight */
                    TmState scan;
                    memcpy(&scan, &cur, sizeof(TmState));
                    int32_t adv = 0;
                    while (adv + PROBE_WIN < b_i) {
                        for (int p = 0; p < PROBE_WIN; p++) tm_step(&scan);
                        adv += PROBE_WIN;
                        double h2 = 0.0, m2 = 0.0;
                        if (!probe_local_regime(&scan, b_i - adv, &h2, &m2)) {
                            b_i = adv;
                            break;
                        }
                    }
                    m_chaotic++;
                    sum_b_chaotic += b_i;
                } else {
                    /* Grow large succinct block online until B_large or chaotic burst detected */
                    int32_t lim = (rem < B_large) ? rem : B_large;
                    TmState scan;
                    memcpy(&scan, &cur, sizeof(TmState));
                    int32_t adv = 0;
                    while (adv < lim) {
                        int32_t chunk = (lim - adv < PROBE_WIN) ? (lim - adv) : PROBE_WIN;
                        if (adv > 0) {
                            double h2 = 0.0, m2 = 0.0;
                            if (probe_local_regime(&scan, lim - adv, &h2, &m2)) {
                                break;
                            }
                        }
                        for (int32_t p = 0; p < chunk; p++) tm_step(&scan);
                        adv += chunk;
                    }
                    b_i = (adv > 0) ? adv : ((rem < PROBE_WIN) ? rem : PROBE_WIN);
                    m_structured++;
                    sum_b_struct += b_i;
                }

                compile_adapt_block(&cur, &nxt, b_i, is_chaotic, h_head, &blocks[num_blocks]);
                hashes[num_blocks] = blocks[num_blocks].hash;
                sum_h_head += h_head;

                int32_t w_tot = blocks[num_blocks].w0 + blocks[num_blocks].w1;
                if (w_tot > max_w) max_w = w_tot;
                int32_t cat_need = blocks[num_blocks].bennett_sub_l_succ_bits;
                if (cat_need > max_cat_bits) max_cat_bits = cat_need;
                if (blocks[num_blocks].bennett_levels > max_bennett_levels) {
                    max_bennett_levels = blocks[num_blocks].bennett_levels;
                }

                memcpy(&cur, &nxt, sizeof(TmState));
                steps_done += b_i;
                num_blocks++;
            }

            for (int32_t k = 0; k < num_blocks; k++) {
                apply_adapt_block(&sim_st, &blocks[k]);
            }

            int bit_exact = tm_states_equal(&sim_st, &ref_cur) && tm_states_equal(&cur, &ref_cur);
            if (!bit_exact) all_bit_exact = 0;

            int unique_blocks = count_unique_hashes(hashes, num_blocks);
            int h_tree = ceil_log2_u64((uint64_t)(num_blocks + 1));
            int ptr_bits = ceil_log2_u64((uint64_t)(unique_blocks + 1));
            int bennett_ctrl_bits = (m_chaotic > 0)
                                  ? (max_bennett_levels * (ceil_log2_u64((uint64_t)(B_tight + 1)) + 8))
                                  : 0;
            /* Online entropy probe state: 9 small counters + 2 window bounds = 48 bits */
            int probe_clean_bits = 48;

            int s_clean_bits = h_tree * (ceil_log2_u64((uint64_t)(max_cat_bits + 1)) + 8)
                             + unique_blocks * (ptr_bits + 4)
                             + bennett_ctrl_bits
                             + probe_clean_bits;
            int s_cat_bits = max_cat_bits;

            int unif_clean = 0, unif_cat = 0;
            compute_uniform_williams_baseline(kind, T, &unif_clean, &unif_cat);

            double sqrt_tlogt = sqrt((double)T * log2((double)T));
            double ratio_w = (double)s_clean_bits / sqrt_tlogt;
            double pi_t = ((double)s_cat_bits * (double)s_clean_bits) / (double)T;
            double ratio_vs_unif = (double)unif_clean / (double)(s_clean_bits > 0 ? s_clean_bits : 1);

            log_t[ti] = log2((double)T);
            log_s[ti] = log2((double)s_clean_bits);

            double avg_b_struct = (m_structured > 0) ? ((double)sum_b_struct / (double)m_structured) : 0.0;
            double avg_b_chaotic = (m_chaotic > 0) ? ((double)sum_b_chaotic / (double)m_chaotic) : 0.0;
            double avg_h = (num_blocks > 0) ? (sum_h_head / (double)num_blocks) : 0.0;

            printf("        {\n");
            printf("          \"T\": %d,\n", T);
            printf("          \"M_blocks\": %d,\n", num_blocks);
            printf("          \"M_structured\": %d,\n", m_structured);
            printf("          \"M_chaotic\": %d,\n", m_chaotic);
            printf("          \"unique_blocks\": %d,\n", unique_blocks);
            printf("          \"B_avg_structured\": %.2f,\n", avg_b_struct);
            printf("          \"B_avg_chaotic\": %.2f,\n", avg_b_chaotic);
            printf("          \"H_head_avg\": %.4f,\n", avg_h);
            printf("          \"max_bennett_levels\": %d,\n", max_bennett_levels);
            printf("          \"w_max\": %d,\n", max_w);
            printf("          \"S_clean_bits\": %d,\n", s_clean_bits);
            printf("          \"S_cat_bits\": %d,\n", s_cat_bits);
            printf("          \"uniform_williams_S_clean_bits\": %d,\n", unif_clean);
            printf("          \"adaptive_clean_reduction_vs_uniform\": %.4f,\n", ratio_vs_unif);
            printf("          \"sqrt_TlogT\": %.4f,\n", sqrt_tlogt);
            printf("          \"S_clean_over_sqrt_TlogT\": %.4f,\n", ratio_w);
            printf("          \"Pi_T\": %.4f,\n", pi_t);
            printf("          \"bit_exact\": %s\n", bit_exact ? "true" : "false");
            printf("        }%s\n", (ti + 1 < 8) ? "," : "");

            for (int32_t k = 0; k < num_blocks; k++) {
                free(blocks[k].mods);
            }
            free(blocks);
            free(hashes);
        }

        double beta = fit_power_law_beta(log_t, log_s, 8);
        printf("      ],\n");
        printf("      \"fitted_beta\": %.4f\n", beta);
        printf("    }%s\n", (mi + 1 < 4) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"all_bit_exact\": %s\n", all_bit_exact ? "true" : "false");
    printf("}\n");

    return all_bit_exact ? 0 : 1;
}
