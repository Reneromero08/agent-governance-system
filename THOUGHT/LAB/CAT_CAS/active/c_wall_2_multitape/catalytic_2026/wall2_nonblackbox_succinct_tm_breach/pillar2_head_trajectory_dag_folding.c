#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "tm_common.h"

#define MAX_MOD_CELLS 4096
#define MAX_SEQ_LEN 4096
#define MAX_DAG_NODES 8192

typedef struct {
    uint8_t tape_id;
    int16_t rel_off;
    uint8_t is_xor;
    uint8_t payload;
} DagCellOp;

typedef struct {
    int32_t len_steps;
    uint32_t q_out;
    int32_t d_pos0;
    int32_t d_pos1;
    int32_t num_mods;
    int32_t l_succ_bits;
    uint64_t hash;
    DagCellOp *mods;
} LeafBlock;

typedef struct {
    int is_leaf;
    int leaf_idx;
    int left_node;
    int right_node;
} DagNode;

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

/* Non-oblivious deterministic head-trajectory landmark detector */
static int is_trajectory_landmark(const TmState *st, int32_t peak_excursion, int32_t target_excursion) {
    if (st->kind == TM_BINARY_COUNTER) {
        return (st->q == 0 && st->pos0 == 0 && peak_excursion >= target_excursion);
    } else if (st->kind == TM_BITONIC_SORT) {
        return (st->q == 0 && (st->tape1[2] & 3u) == 0);
    } else if (st->kind == TM_UNIVERSAL_INTERP) {
        return (st->q == 0 && st->tape1[0] == 0);
    } else {
        return ((st->q & 0x0Fu) == 0);
    }
}

static void compile_leaf_block(const TmState *before, TmState *after, int32_t steps, LeafBlock *leaf) {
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

    DagCellOp buf[MAX_MOD_CELLS];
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

    leaf->len_steps = steps;
    leaf->q_out = after->q;
    leaf->d_pos0 = after->pos0 - before->pos0;
    leaf->d_pos1 = after->pos1 - before->pos1;
    leaf->num_mods = nmod;
    leaf->mods = (nmod > 0) ? (DagCellOp *)malloc((size_t)nmod * sizeof(DagCellOp)) : NULL;
    if (nmod > 0 && leaf->mods != NULL) {
        memcpy(leaf->mods, buf, (size_t)nmod * sizeof(DagCellOp));
    }

    int w0 = max0 - min0 + 1;
    int w1 = max1 - min1 + 1;
    int header_bits = 6 + ceil_log2_u64((uint64_t)(w0 + 1)) + ceil_log2_u64((uint64_t)(w1 + 1));
    if (all_bin && before->kind == TM_BINARY_COUNTER) {
        leaf->l_succ_bits = header_bits + w0 + w1;
    } else {
        int off_bits = ceil_log2_u64((uint64_t)(w0 + w1 + 2)) + 1;
        leaf->l_succ_bits = header_bits + nmod * (off_bits + 8);
    }

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_u64(h, (uint64_t)leaf->q_out);
    h = fnv1a_u64(h, (uint64_t)(int64_t)leaf->d_pos0);
    h = fnv1a_u64(h, (uint64_t)(int64_t)leaf->d_pos1);
    h = fnv1a_u64(h, (uint64_t)leaf->num_mods);
    for (int32_t i = 0; i < nmod; i++) {
        uint64_t rec = ((uint64_t)buf[i].tape_id << 32)
                     | ((uint64_t)(uint16_t)buf[i].rel_off << 16)
                     | ((uint64_t)buf[i].is_xor << 8)
                     | (uint64_t)buf[i].payload;
        h = fnv1a_u64(h, rec);
    }
    leaf->hash = h;
}

static int leaf_equal(const LeafBlock *a, const LeafBlock *b) {
    if (a->hash != b->hash || a->q_out != b->q_out ||
        a->d_pos0 != b->d_pos0 || a->d_pos1 != b->d_pos1 ||
        a->num_mods != b->num_mods) {
        return 0;
    }
    for (int32_t i = 0; i < a->num_mods; i++) {
        if (a->mods[i].tape_id != b->mods[i].tape_id ||
            a->mods[i].rel_off != b->mods[i].rel_off ||
            a->mods[i].is_xor != b->mods[i].is_xor ||
            a->mods[i].payload != b->mods[i].payload) {
            return 0;
        }
    }
    return 1;
}

static void apply_leaf(TmState *st, const LeafBlock *leaf) {
    for (int32_t i = 0; i < leaf->num_mods; i++) {
        const DagCellOp *m = &leaf->mods[i];
        if (m->tape_id == 0) {
            int32_t idx = st->pos0 + (int32_t)m->rel_off;
            if (m->is_xor) st->tape0[idx] ^= m->payload;
            else st->tape0[idx] = m->payload;
        } else {
            int32_t idx = st->pos1 + (int32_t)m->rel_off;
            if (m->is_xor) st->tape1[idx] ^= m->payload;
            else st->tape1[idx] = m->payload;
        }
    }
    st->pos0 += leaf->d_pos0;
    st->pos1 += leaf->d_pos1;
    st->q = leaf->q_out;
}

static void eval_dag_node(TmState *st, const DagNode *nodes, const LeafBlock *leaves, int node_id, int depth, int *max_depth) {
    if (depth > *max_depth) *max_depth = depth;
    if (nodes[node_id].is_leaf) {
        apply_leaf(st, &leaves[nodes[node_id].leaf_idx]);
    } else {
        eval_dag_node(st, nodes, leaves, nodes[node_id].left_node, depth + 1, max_depth);
        eval_dag_node(st, nodes, leaves, nodes[node_id].right_node, depth + 1, max_depth);
    }
}

/* Iterative Re-Pair grammar DAG folding over node ID sequence */
static int repair_fold_sequence(int *seq, int seq_len, DagNode *nodes, int *num_nodes) {
    while (seq_len >= 2 && *num_nodes < MAX_DAG_NODES - 1) {
        int best_a = -1, best_b = -1, best_cnt = 1;
        for (int i = 0; i < seq_len - 1; i++) {
            int a = seq[i];
            int b = seq[i + 1];
            int cnt = 0;
            for (int j = i; j < seq_len - 1; j++) {
                if (seq[j] == a && seq[j + 1] == b) {
                    cnt++;
                    j++;
                }
            }
            if (cnt > best_cnt) {
                best_cnt = cnt;
                best_a = a;
                best_b = b;
            }
        }
        if (best_cnt < 2) {
            break;
        }
        int new_id = (*num_nodes)++;
        nodes[new_id].is_leaf = 0;
        nodes[new_id].leaf_idx = -1;
        nodes[new_id].left_node = best_a;
        nodes[new_id].right_node = best_b;

        int out_len = 0;
        for (int i = 0; i < seq_len; i++) {
            if (i + 1 < seq_len && seq[i] == best_a && seq[i + 1] == best_b) {
                seq[out_len++] = new_id;
                i++;
            } else {
                seq[out_len++] = seq[i];
            }
        }
        seq_len = out_len;
    }
    return seq_len;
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

int main(void) {
    const int32_t t_list[8] = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
    int all_verified = 1;

    printf("{\n");
    printf("  \"mechanism\": \"pillar2_head_trajectory_dag_folding\",\n");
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
            int32_t B_target = (int32_t)floor(sqrt((double)T));
            if (B_target < 16) B_target = 16;
            int32_t B_min = (kind == TM_BINARY_COUNTER) ? 16 : B_target;
            int32_t B_max = (kind == TM_BINARY_COUNTER) ? (B_target * 2) : (B_target * 2);
            int32_t target_exc = (kind == TM_BINARY_COUNTER) ? 4 : 0;
            int32_t M_williams = (T + B_target - 1) / B_target;

            TmState cur, next, probe, sim_st;
            tm_init(&cur, kind);
            tm_init(&sim_st, kind);

            LeafBlock *unique_leaves = (LeafBlock *)calloc(MAX_SEQ_LEN, sizeof(LeafBlock));
            int num_unique_leaves = 0;
            DagNode *nodes = (DagNode *)calloc(MAX_DAG_NODES, sizeof(DagNode));
            int num_nodes = 0;
            int seq[MAX_SEQ_LEN];
            int seq_len = 0;

            int32_t steps_done = 0;
            int32_t max_l_succ = 0;

            while (steps_done < T && seq_len < MAX_SEQ_LEN) {
                int32_t rem = T - steps_done;
                int32_t lim = (rem < B_max) ? rem : B_max;
                int32_t seg_len = lim;

                if (lim > B_min) {
                    memcpy(&probe, &cur, sizeof(TmState));
                    int32_t peak_exc = 0;
                    for (int32_t s = 1; s <= lim; s++) {
                        tm_step(&probe);
                        int32_t exc = abs(probe.pos0 - cur.pos0);
                        if (exc > peak_exc) peak_exc = exc;
                        if (s >= B_min && is_trajectory_landmark(&probe, peak_exc, target_exc)) {
                            seg_len = s;
                            break;
                        }
                    }
                }

                LeafBlock cand;
                compile_leaf_block(&cur, &next, seg_len, &cand);
                if (cand.l_succ_bits > max_l_succ) max_l_succ = cand.l_succ_bits;

                int found_idx = -1;
                for (int u = 0; u < num_unique_leaves; u++) {
                    if (leaf_equal(&unique_leaves[u], &cand)) {
                        found_idx = u;
                        break;
                    }
                }
                if (found_idx >= 0) {
                    free(cand.mods);
                    seq[seq_len++] = found_idx;
                } else {
                    int idx = num_unique_leaves++;
                    unique_leaves[idx] = cand;
                    nodes[num_nodes].is_leaf = 1;
                    nodes[num_nodes].leaf_idx = idx;
                    nodes[num_nodes].left_node = -1;
                    nodes[num_nodes].right_node = -1;
                    seq[seq_len++] = num_nodes;
                    num_nodes++;
                }

                memcpy(&cur, &next, sizeof(TmState));
                steps_done += seg_len;
            }

            int raw_blocks = seq_len;
            int root_seq_len = repair_fold_sequence(seq, seq_len, nodes, &num_nodes);
            int internal_nodes = num_nodes - num_unique_leaves;

            int max_depth = 0;
            for (int i = 0; i < root_seq_len; i++) {
                eval_dag_node(&sim_st, nodes, unique_leaves, seq[i], 1, &max_depth);
            }

            int bit_exact = tm_states_equal(&sim_st, &cur);
            if (!bit_exact) all_verified = 0;

            /* Non-redundant effective DAG size M_eff(T) */
            int m_eff = (num_unique_leaves + internal_nodes > root_seq_len)
                      ? (num_unique_leaves + internal_nodes)
                      : root_seq_len;
            double fold_ratio = (double)m_eff / (double)M_williams;

            /* Exact clean space for folded DAG evaluation (no double-counting when unfolded) */
            int id_bits = ceil_log2_u64((uint64_t)(num_nodes + 1));
            int s_clean_bits = 0;
            if (num_unique_leaves < raw_blocks) {
                s_clean_bits = num_unique_leaves * (id_bits + 4)
                             + internal_nodes * (2 * id_bits)
                             + root_seq_len * id_bits
                             + max_depth * (id_bits + 4);
            } else {
                /* Unfolded: sequential schedule of raw_blocks distinct leaves */
                s_clean_bits = raw_blocks * (id_bits + 4) + max_depth * (id_bits + 4);
            }

            double sqrt_t_log_t = sqrt((double)T * log2((double)T));
            double ratio_williams = (double)s_clean_bits / sqrt_t_log_t;
            double pi_t = ((double)max_l_succ * (double)s_clean_bits) / (double)T;

            log_t[ti] = log((double)T);
            log_s[ti] = log((double)s_clean_bits);

            printf("        {\"T\": %d, \"B_target\": %d, \"M_williams\": %d, \"raw_seg_blocks\": %d, "
                   "\"unique_leaves\": %d, \"dag_internal_nodes\": %d, \"root_seq_len\": %d, "
                   "\"M_eff\": %d, \"M_eff_over_T_div_B\": %.4f, \"dag_depth\": %d, "
                   "\"S_clean_bits\": %d, \"S_cat_bits\": %d, \"S_clean_over_sqrt_TlogT\": %.4f, "
                   "\"Pi_T\": %.4f, \"bit_exact\": %s}%s\n",
                   T, B_target, M_williams, raw_blocks,
                   num_unique_leaves, internal_nodes, root_seq_len,
                   m_eff, fold_ratio, max_depth,
                   s_clean_bits, max_l_succ, ratio_williams,
                   pi_t, bit_exact ? "true" : "false",
                   (ti + 1 < 8) ? "," : "");

            for (int u = 0; u < num_unique_leaves; u++) {
                free(unique_leaves[u].mods);
            }
            free(unique_leaves);
            free(nodes);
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
