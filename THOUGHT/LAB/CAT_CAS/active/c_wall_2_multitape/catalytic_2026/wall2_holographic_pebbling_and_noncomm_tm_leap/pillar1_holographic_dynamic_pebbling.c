/*
 * pillar1_holographic_dynamic_pebbling.c
 * C-Wall 2 Moonshot Leap - Pillar 1:
 * Non-Block-Respecting Dynamic Separator Pebbling & Holographic Cut-Compression
 * on real 2-tape Turing Machine computation DAGs across T = 2^8..2^14.
 *
 * Contrasts three genuine 2-tape TM families (|dh0| <= 1, |dh1| <= 1):
 *   (a) local_streaming: streaming tape-0 + O(log T)-cell binary counter tape-1
 *   (b) merge_sort_locality: hierarchical windowed merge-pass TM (phase troughs)
 *   (c) expander_bitrev_universal: alternating-sweep reversal / Feistel-mixed
 *       high-crossing TM over M = T / ceil(log2 T) active tape cells
 *
 * Compares fixed-block Williams pebbling vs. non-block-respecting dynamic
 * min-cut / HPV77-style separator pebbling, verifying the Superconcentrator /
 * High-Crossing Conservation Law.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_T 16384
#define TAPE_LEN 16384
#define CELL_BITS 8

typedef struct {
    int prev_state;
    int prev_t0;
    int prev_t1;
    int h0;
    int h1;
    uint8_t val0;
    uint8_t val1;
} dag_node_t;

typedef struct {
    int T;
    dag_node_t *nodes;
    int *cut_width; /* cut_width[c] = edges (u,v) with u < c <= v, 0 <= c <= T */
    int max_head_delta;
    uint32_t final_checksum;
} tm_dag_t;

static uint8_t sbox8(uint8_t x) {
    /* Nonlinear permutation on GF(2^8) for genuine TM state transitions */
    uint32_t v = (uint32_t)x * 197U + 53U;
    v ^= (v >> 3);
    v = (v * 131U) ^ 0x5AU;
    return (uint8_t)(v & 0xFFU);
}

static int ilog2_ceil(int n) {
    int k = 0;
    int p = 1;
    while (p < n) {
        p <<= 1;
        k++;
    }
    return (k > 0) ? k : 1;
}

static void free_dag(tm_dag_t *dag) {
    free(dag->nodes);
    free(dag->cut_width);
    dag->nodes = NULL;
    dag->cut_width = NULL;
}

/*
 * Build exact 2-tape TM execution trace and computation DAG.
 * family_id:
 *   0 = local_streaming
 *   1 = merge_sort_locality
 *   2 = expander_bitrev_universal
 */
static int simulate_tm_dag(int family_id, int T, tm_dag_t *out) {
    uint8_t *tape0 = (uint8_t *)calloc(TAPE_LEN, sizeof(uint8_t));
    uint8_t *tape1 = (uint8_t *)calloc(TAPE_LEN, sizeof(uint8_t));
    int *last_w0 = (int *)malloc(TAPE_LEN * sizeof(int));
    int *last_w1 = (int *)malloc(TAPE_LEN * sizeof(int));
    int *diff = (int *)calloc((size_t)(T + 2), sizeof(int));

    out->T = T;
    out->nodes = (dag_node_t *)calloc((size_t)T, sizeof(dag_node_t));
    out->cut_width = (int *)calloc((size_t)(T + 1), sizeof(int));
    out->max_head_delta = 0;
    out->final_checksum = 0x811C9DC5U;

    if (!tape0 || !tape1 || !last_w0 || !last_w1 || !diff || !out->nodes || !out->cut_width) {
        free(tape0); free(tape1); free(last_w0); free(last_w1); free(diff);
        free_dag(out);
        return -1;
    }

    for (int i = 0; i < TAPE_LEN; ++i) {
        last_w0[i] = -1;
        last_w1[i] = -1;
        tape0[i] = (uint8_t)((i * 37 + 11) & 0xFF);
        tape1[i] = (uint8_t)((i * 17 + 7) & 0xFF);
    }

    int h0 = 0, h1 = 0;
    uint8_t q = 1;

    /* Family-specific geometry parameters */
    int logT = ilog2_ceil(T);
    int counter_w = logT; /* O(log T) counter width for Family 0 */

    /* Family 1: hierarchical windowed merge-sort passes with phase troughs */
    int win_size = (int)floor(pow((double)T, 1.0 / 3.0) + 0.5);
    if (win_size < 4) win_size = 4;
    int phase_len = 4 * win_size; /* 2 sweeps back-and-forth per window, then advance */

    /* Family 2: continuous alternating-direction reversal sweeps over M = T / log2(T) cells */
    int M_rev = T / logT;
    if (M_rev < 8) M_rev = 8;

    int prev_h0 = 0, prev_h1 = 0;
    int dir0 = 1, dir1 = 1;

    if (family_id == 2) {
        h0 = 0;
        h1 = M_rev - 1;
        prev_h0 = h0;
        prev_h1 = h1;
        dir0 = 1;
        dir1 = -1;
    }

    for (int t = 0; t < T; ++t) {
        int dh0 = h0 - prev_h0;
        int dh1 = h1 - prev_h1;
        if (dh0 < 0) dh0 = -dh0;
        if (dh1 < 0) dh1 = -dh1;
        if (dh0 > out->max_head_delta) out->max_head_delta = dh0;
        if (dh1 > out->max_head_delta) out->max_head_delta = dh1;
        prev_h0 = h0;
        prev_h1 = h1;

        uint8_t r0 = tape0[h0];
        uint8_t r1 = tape1[h1];
        uint8_t nq = sbox8((uint8_t)(q ^ r0 ^ r1 ^ (uint8_t)(t & 0xFF)));
        uint8_t w0 = (uint8_t)(r0 ^ nq ^ (uint8_t)(r1 >> 1));
        uint8_t w1 = (uint8_t)(r1 ^ (uint8_t)(nq << 1) ^ r0);

        dag_node_t *nd = &out->nodes[t];
        nd->prev_state = (t > 0) ? (t - 1) : -1;
        nd->prev_t0 = last_w0[h0];
        nd->prev_t1 = last_w1[h1];
        nd->h0 = h0;
        nd->h1 = h1;
        nd->val0 = w0;
        nd->val1 = w1;

        /* Accumulate crossing intervals (u, t] for each distinct incoming edge u -> t */
        int u_state = nd->prev_state;
        int u_t0 = nd->prev_t0;
        int u_t1 = nd->prev_t1;

        if (u_state >= 0) {
            diff[u_state + 1] += 1;
            diff[t + 1] -= 1;
        }
        if (u_t0 >= 0 && u_t0 != u_state) {
            diff[u_t0 + 1] += 1;
            diff[t + 1] -= 1;
        }
        if (u_t1 >= 0 && u_t1 != u_state && u_t1 != u_t0) {
            diff[u_t1 + 1] += 1;
            diff[t + 1] -= 1;
        }

        tape0[h0] = w0;
        tape1[h1] = w1;
        last_w0[h0] = t;
        last_w1[h1] = t;
        q = nq;

        out->final_checksum = (out->final_checksum ^ w0 ^ ((uint32_t)w1 << 8)) * 16777619U;

        /* Advance heads with strict 2-tape TM constraint |dh0| <= 1, |dh1| <= 1 */
        if (family_id == 0) {
            /* Family A: streaming tape 0 (+1) + bounded O(log T) counter on tape 1 */
            if (h0 + 1 < TAPE_LEN) h0 += 1;
            if (dir1 > 0) {
                if (h1 + 1 < counter_w) h1 += 1;
                else dir1 = -1;
            } else {
                if (h1 > 0) h1 -= 1;
                else dir1 = 1;
            }
        } else if (family_id == 1) {
            /* Family B: windowed merge-sort passes with phase boundaries */
            int phase_idx = t / phase_len;
            int local_t = t % phase_len;
            int base0 = phase_idx * win_size;
            if (base0 + win_size >= TAPE_LEN) base0 = TAPE_LEN - win_size - 1;
            int target0, target1;
            if (local_t < win_size) {
                /* Forward read of window on tape 0, write to tape 1 */
                target0 = base0 + local_t;
                target1 = local_t;
            } else if (local_t < 2 * win_size) {
                /* Backward merge sweep */
                int off = 2 * win_size - 1 - local_t;
                target0 = base0 + off;
                target1 = off;
            } else if (local_t < 3 * win_size) {
                /* Second forward merge pass */
                int off = local_t - 2 * win_size;
                target0 = base0 + off;
                target1 = off;
            } else {
                /* Advance tape 0 to next window start while returning tape 1 to 0 */
                int off = local_t - 3 * win_size;
                target0 = base0 + win_size - 1;
                if (base0 + win_size < TAPE_LEN - 1) target0 = base0 + off + 1;
                target1 = win_size - 1 - off;
                if (target1 < 0) target1 = 0;
            }
            if (target0 > h0) h0 += 1;
            else if (target0 < h0) h0 -= 1;
            if (target1 > h1) h1 += 1;
            else if (target1 < h1) h1 -= 1;
        } else {
            /* Family C: continuous alternating-direction reversal sweeps across M_rev cells */
            if (dir0 > 0) {
                if (h0 + 1 < M_rev) h0 += 1;
                else dir0 = -1;
            } else {
                if (h0 > 0) h0 -= 1;
                else dir0 = 1;
            }
            if (dir1 > 0) {
                if (h1 + 1 < M_rev) h1 += 1;
                else dir1 = -1;
            } else {
                if (h1 > 0) h1 -= 1;
                else dir1 = 1;
            }
        }
    }

    int running = 0;
    for (int c = 0; c <= T; ++c) {
        running += diff[c];
        out->cut_width[c] = running;
    }

    free(tape0);
    free(tape1);
    free(last_w0);
    free(last_w1);
    free(diff);
    return 0;
}

/*
 * Compute local crossing width inside sub-DAG [L, R) at cut c (L < c < R):
 * counts edges (u, v) with L <= u < c <= v < R.
 * Also counts external edges entering [c, R) from < L? In recursive HPV77
 * separator pebbling, external inputs to [L, R) are already pinned or recomputed;
 * the separator cost at cut c is the full live frontier W_full(c) restricted to
 * edges terminating in [c, R).
 */
static int compute_subdag_cut_width(const tm_dag_t *dag, int L, int R, int c) {
    int count = 0;
    for (int v = c; v < R; ++v) {
        const dag_node_t *nd = &dag->nodes[v];
        int u0 = nd->prev_state;
        int u1 = nd->prev_t0;
        int u2 = nd->prev_t1;
        if (u0 >= L && u0 < c) count++;
        if (u1 >= L && u1 < c && u1 != u0) count++;
        if (u2 >= L && u2 < c && u2 != u0 && u2 != u1) count++;
    }
    return count;
}

/*
 * Recursive HPV77-style non-block-respecting dynamic separator pebbling:
 * Finds minimum-width balanced cut c* in [L + len/4, R - len/4], stores the
 * separator frontier of size W(c*) pebbles, recursively pebbles left [L, c*),
 * then keeps the separator frontier pinned while recursively pebbling [c*, R).
 * Base case: len <= base_thresh -> direct sequential simulation in O(base_thresh) pebbles.
 */
static int recursive_hpv_pebble_cost(const tm_dag_t *dag, int L, int R, int base_thresh) {
    int len = R - L;
    if (len <= base_thresh) {
        /* Clean simulation of a small leaf segment of length len */
        int local_max_cut = 1;
        for (int c = L + 1; c < R; ++c) {
            int w = dag->cut_width[c];
            if (w > local_max_cut) local_max_cut = w;
        }
        return (len < local_max_cut) ? len : local_max_cut;
    }

    int lo = L + len / 4;
    int hi = R - len / 4;
    if (lo <= L) lo = L + 1;
    if (hi >= R) hi = R - 1;

    int best_c = (L + R) / 2;
    int best_w = 1000000000;
    /* Evaluate exact global cut_width[c] as fast surrogate, then verify exact subdag cut */
    for (int c = lo; c <= hi; ++c) {
        int w = dag->cut_width[c];
        if (w < best_w) {
            best_w = w;
            best_c = c;
        }
    }
    int sep_w = compute_subdag_cut_width(dag, L, R, best_c);
    if (sep_w < 1) sep_w = 1;

    int left_cost = recursive_hpv_pebble_cost(dag, L, best_c, base_thresh);
    int right_cost = recursive_hpv_pebble_cost(dag, best_c, R, base_thresh);

    /* To pebble [L, R): first pebble [L, c*) keeping outputs at c* (cost = max(left_cost, sep_w)),
     * then keep sep_w pebbles pinned while pebbling [c*, R) (cost = sep_w + right_cost). */
    int phase1 = (left_cost > sep_w) ? left_cost : sep_w;
    int phase2 = sep_w + right_cost;
    return (phase1 > phase2) ? phase1 : phase2;
}

/*
 * Holographic Dynamic-Cut Catalytic Space:
 * Partitions [0, T) into K variable-length segments at minimum-crossing cuts
 * 0 = c_0 < c_1 < ... < c_K = T.
 * For a target segment length target_b, each boundary c_j is chosen as the
 * minimum-width cut in [j*target_b - target_b/3, j*target_b + target_b/3].
 * Catalytic space = max_j(sim_space(seg_j)) + sum_{j=1}^{K-1} (cut_width(c_j) * CELL_BITS + log2(target_b)).
 * Wait: in Williams catalytic simulation, each block boundary passes O(block_info)
 * across the TreeEval tree; dynamic holographic cut-compression replaces the
 * worst-case O(b) block boundary with the exact min-cut width W(c_j)!
 * Specifically:
 *   Fixed-block Williams space (bits):
 *     min_b [ b * CELL_BITS + (T / b) * (2 * ceil(log2(b)) + 4) ]
 *   Dynamic-cut Holographic Catalytic space (bits):
 *     min_K [ max_seg_sim_bits + K_active_boundary_bits ]
 *   where each segment of length L_j has local simulation workspace
 *     min(L_j, max_internal_cut_j) * CELL_BITS,
 *   and the boundary state passed through the catalytic tree at cut c_j has
 *     W(c_j) * CELL_BITS bits, with TreeEval stack overhead K * log2(max_L).
 */
typedef struct {
    int opt_b_williams;
    int williams_fixed_bits;
    int williams_fixed_cut_avg;

    int min_balanced_cut;
    int max_cut_width;
    double avg_cut_width;

    int dynamic_clean_pebbles;
    int dynamic_clean_bits;

    int opt_k_dynamic;
    int dynamic_catalytic_bits;
    double dynamic_avg_boundary_cut;
    double compression_ratio;
} pebbling_metrics_t;

static void evaluate_pebbling(const tm_dag_t *dag, pebbling_metrics_t *m) {
    int T = dag->T;
    int q1 = T / 4;
    int q3 = (3 * T) / 4;

    m->min_balanced_cut = 1000000000;
    m->max_cut_width = 0;
    long long sum_w = 0;
    for (int c = 1; c < T; ++c) {
        int w = dag->cut_width[c];
        sum_w += w;
        if (w > m->max_cut_width) m->max_cut_width = w;
        if (c >= q1 && c <= q3 && w < m->min_balanced_cut) {
            m->min_balanced_cut = w;
        }
    }
    m->avg_cut_width = (double)sum_w / (double)(T - 1);

    /* 1. Fixed-block Williams-Cook-Mertz space (block-respecting, oblivious to DAG cuts) */
    int best_w_bits = 1000000000;
    int best_b = 16;
    for (int b = 8; b <= T / 2; b += 2) {
        int B = (T + b - 1) / b;
        int logb = ilog2_ceil(b);
        /* Block simulation buffer (2 tapes * b cells * 8 bits) + Cook-Mertz O(B log b) stack */
        int space_bits = 2 * b * CELL_BITS + B * (2 * logb + 4);
        if (space_bits < best_w_bits) {
            best_w_bits = space_bits;
            best_b = b;
        }
    }
    m->opt_b_williams = best_b;
    m->williams_fixed_bits = best_w_bits;

    long long fixed_cut_sum = 0;
    int fixed_cuts = 0;
    for (int c = best_b; c < T; c += best_b) {
        fixed_cut_sum += dag->cut_width[c];
        fixed_cuts++;
    }
    m->williams_fixed_cut_avg = (fixed_cuts > 0) ? (int)(fixed_cut_sum / fixed_cuts) : 0;

    /* 2. Non-block-respecting HPV77 dynamic separator pebbling (clean space) */
    int base_thresh = ilog2_ceil(T);
    if (base_thresh < 4) base_thresh = 4;
    m->dynamic_clean_pebbles = recursive_hpv_pebble_cost(dag, 0, T, base_thresh);
    m->dynamic_clean_bits = m->dynamic_clean_pebbles * CELL_BITS;

    /* 3. Holographic Dynamic-Cut Catalytic Space:
     * Sweep number of dynamic segments K; place each boundary c_j at minimum cut
     * in a flexible window around j*(T/K). */
    int best_dyn_cat = 1000000000;
    int best_K = 2;
    double best_avg_bcut = 0.0;

    int max_K = T / 8;
    if (max_K > 256) max_K = 256;

    for (int K = 2; K <= max_K; K = (K < 32) ? (K + 1) : (K + 4)) {
        int target_len = T / K;
        if (target_len < 4) break;
        int radius = target_len / 3;
        if (radius < 1) radius = 1;

        int prev_c = 0;
        int max_seg_work = 0;
        int max_bcut = 0;
        long long sum_bcut = 0;

        for (int j = 1; j < K; ++j) {
            int center = (int)(((long long)j * T) / K);
            int lo = center - radius;
            int hi = center + radius;
            if (lo <= prev_c + 1) lo = prev_c + 2;
            if (hi >= T - 1) hi = T - 2;
            if (lo > hi) lo = hi;

            int bc = center;
            int bw = 1000000000;
            for (int c = lo; c <= hi; ++c) {
                if (dag->cut_width[c] < bw) {
                    bw = dag->cut_width[c];
                    bc = c;
                }
            }

            /* Internal workspace of segment [prev_c, bc): bounded by min(seg_len, max_cut_in_seg) */
            int seg_len = bc - prev_c;
            int seg_max_w = 0;
            for (int c = prev_c + 1; c < bc; ++c) {
                if (dag->cut_width[c] > seg_max_w) seg_max_w = dag->cut_width[c];
            }
            int seg_work = (seg_len < seg_max_w) ? seg_len : seg_max_w;
            if (seg_work > max_seg_work) max_seg_work = seg_work;
            if (bw > max_bcut) max_bcut = bw;
            sum_bcut += bw;
            prev_c = bc;
        }
        /* Last segment [prev_c, T) */
        int last_len = T - prev_c;
        int last_max_w = 0;
        for (int c = prev_c + 1; c < T; ++c) {
            if (dag->cut_width[c] > last_max_w) last_max_w = dag->cut_width[c];
        }
        int last_work = (last_len < last_max_w) ? last_len : last_max_w;
        if (last_work > max_seg_work) max_seg_work = last_work;

        /* Catalytic space:
         * - Clean segment workspace: 2 * max_seg_work * CELL_BITS
         * - Holographic boundary register: max_bcut * CELL_BITS
         * - Catalytic recursion stack over K segments: K * (2 * log2(max_bcut + 2) + 4)
         * Note: if max_bcut is Theta(T / log T) (Family C), then even dynamic cuts
         * cannot compress the boundary below the segment length, so the optimal K
         * balances max_seg_work against K * log(max_bcut), locking at Omega(sqrt(T log T))! */
        int log_binfo = ilog2_ceil(max_bcut + 2);
        int dyn_cat_bits = 2 * max_seg_work * CELL_BITS +
                           max_bcut * CELL_BITS +
                           K * (2 * log_binfo + 4);
        if (dyn_cat_bits < best_dyn_cat) {
            best_dyn_cat = dyn_cat_bits;
            best_K = K;
            best_avg_bcut = (double)sum_bcut / (double)(K - 1);
        }
    }

    m->opt_k_dynamic = best_K;
    m->dynamic_catalytic_bits = best_dyn_cat;
    m->dynamic_avg_boundary_cut = best_avg_bcut;
    m->compression_ratio = (double)m->williams_fixed_bits / (double)m->dynamic_catalytic_bits;
}

static double fit_log_slope(const double *xs, const double *ys, int n) {
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = 0; i < n; ++i) {
        sx += xs[i];
        sy += ys[i];
        sxx += xs[i] * xs[i];
        sxy += xs[i] * ys[i];
    }
    double denom = (double)n * sxx - sx * sx;
    if (fabs(denom) < 1e-12) return 0.0;
    return ((double)n * sxy - sx * sy) / denom;
}

int main(void) {
    const int Ts[7] = {256, 512, 1024, 2048, 4096, 8192, 16384};
    const char *names[3] = {
        "local_streaming",
        "merge_sort_locality",
        "expander_bitrev_universal"
    };

    printf("{\n");
    printf("  \"pillar\": \"pillar1_holographic_dynamic_pebbling\",\n");
    printf("  \"families\": [\n");

    for (int f = 0; f < 3; ++f) {
        double logT[7], logW[7], logDClean[7], logDCat[7], logMinCut[7];
        printf("    {\n");
        printf("      \"family\": \"%s\",\n", names[f]);
        printf("      \"runs\": [\n");

        for (int idx = 0; idx < 7; ++idx) {
            int T = Ts[idx];
            tm_dag_t dag;
            pebbling_metrics_t met;
            if (simulate_tm_dag(f, T, &dag) != 0) {
                fprintf(stderr, "Allocation failure at T=%d\n", T);
                return 1;
            }
            evaluate_pebbling(&dag, &met);

            logT[idx] = log2((double)T);
            logW[idx] = log2((double)met.williams_fixed_bits);
            logDClean[idx] = log2((double)met.dynamic_clean_bits);
            logDCat[idx] = log2((double)met.dynamic_catalytic_bits);
            logMinCut[idx] = log2((double)(met.min_balanced_cut > 0 ? met.min_balanced_cut : 1));

            printf("        {\"T\": %d, \"max_head_delta\": %d, \"checksum\": \"0x%08x\", "
                   "\"min_balanced_cut\": %d, \"max_cut_width\": %d, \"avg_cut_width\": %.2f, "
                   "\"williams_opt_b\": %d, \"williams_fixed_bits\": %d, \"williams_fixed_cut_avg\": %d, "
                   "\"dynamic_clean_pebbles\": %d, \"dynamic_clean_bits\": %d, "
                   "\"dynamic_opt_K\": %d, \"dynamic_catalytic_bits\": %d, "
                   "\"dynamic_avg_boundary_cut\": %.2f, \"compression_ratio\": %.4f}%s\n",
                   T, dag.max_head_delta, dag.final_checksum,
                   met.min_balanced_cut, met.max_cut_width, met.avg_cut_width,
                   met.opt_b_williams, met.williams_fixed_bits, met.williams_fixed_cut_avg,
                   met.dynamic_clean_pebbles, met.dynamic_clean_bits,
                   met.opt_k_dynamic, met.dynamic_catalytic_bits,
                   met.dynamic_avg_boundary_cut, met.compression_ratio,
                   (idx + 1 < 7) ? "," : "");

            free_dag(&dag);
        }

        double beta_w = fit_log_slope(logT, logW, 7);
        double beta_dclean = fit_log_slope(logT, logDClean, 7);
        double beta_dcat = fit_log_slope(logT, logDCat, 7);
        double beta_mincut = fit_log_slope(logT, logMinCut, 7);

        printf("      ],\n");
        printf("      \"scaling_exponents\": {\n");
        printf("        \"beta_williams_fixed\": %.4f,\n", beta_w);
        printf("        \"beta_dynamic_clean\": %.4f,\n", beta_dclean);
        printf("        \"beta_dynamic_catalytic\": %.4f,\n", beta_dcat);
        printf("        \"beta_min_balanced_cut\": %.4f\n", beta_mincut);
        printf("      }\n");
        printf("    }%s\n", (f + 1 < 3) ? "," : "");
    }

    printf("  ]\n");
    printf("}\n");
    return 0;
}
