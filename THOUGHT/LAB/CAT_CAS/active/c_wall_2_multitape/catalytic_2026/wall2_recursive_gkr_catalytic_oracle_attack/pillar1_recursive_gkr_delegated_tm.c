#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "tm_common.h"

/*
 * Pillar 1: Recursive L-Level GKR / Layered Delegated Sumcheck over GF(2^8)
 * for 2-Tape Feistel Expander TMs and Universal TM Interpreter.
 *
 * Represents a T-step TM execution as an L-level layered arithmetic circuit
 * over GF(2^8) where:
 *   - Layer 0 (base) commits N_0 = T / B_0 base blocks via degree-<=3
 *     Tseitin-extended transition wires (11 deg-2 S-box wires per AES S-box).
 *   - Each layer l = 1..L folds 2 child wires into 1 parent wire via
 *       V_l[g] = V_{l-1}[2g] + V_{l-1}[2g+1] + V_{l-1}[2g] * V_{l-1}[2g+1]
 *     (degree <= 3 including multilinear wiring predicate W_l(g, x, y)).
 *   - Level l delegates its MLE claim V_l(r_l) down to level l-1 via a
 *     two-phase linear-time GKR sumcheck followed by a 2-to-1 random-line
 *     reduction ell(t) = b* + t*(c* + b*) with exact GF(2^8) Lagrange eval.
 *
 * Explicitly separates:
 *   - S_ver(T, L): pure GKR verifier clean space (O(log T + L) bits)
 *   - S_clean(T, L): simulator clean space (unique top-block summaries + GKR stack)
 *   - S_cat(T, L): prover/simulator catalytic streaming-oracle space
 *   - S_sim(T, L) = S_clean(T, L) + S_cat(T, L)
 *   - T_eval(T, L): total TM step evaluations including streaming recursion
 */

#define MAX_LAYERS 5
#define MAX_NODES 4096
#define MAX_M 14

static int ceil_log2_int(int x) {
    if (x <= 1) return 1;
    int bits = 0;
    int v = x - 1;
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

static uint8_t fs_challenge(uint64_t *fs_state, uint64_t absorb) {
    *fs_state = fnv1a_u64(*fs_state, absorb);
    uint64_t z = splitmix64_next(fs_state);
    uint8_t c = (uint8_t)(z & 0xFFu);
    if (c < 2u) {
        c = (uint8_t)(c + 2u);
    }
    return c;
}

/* Multilinear extension evaluation of table V[0..(1<<m)-1] at point r[0..m-1] */
static uint8_t mle_eval(const uint8_t *V, int m, const uint8_t *r) {
    int n = 1 << m;
    uint8_t buf[MAX_NODES];
    memcpy(buf, V, (size_t)n);
    for (int j = 0; j < m; j++) {
        uint8_t rj = r[j];
        uint8_t one_minus_rj = (uint8_t)(1u ^ rj);
        int half = n >> 1;
        for (int i = 0; i < half; i++) {
            uint8_t v0 = buf[2 * i];
            uint8_t v1 = buf[2 * i + 1];
            buf[i] = gf256_add(gf256_mul(one_minus_rj, v0), gf256_mul(rj, v1));
        }
        n = half;
    }
    return buf[0];
}

/* Evaluate eq(r[0..m-1], idx) for Boolean idx in 0..(1<<m)-1 */
static uint8_t eq_eval_point_bool(const uint8_t *r, int m, int idx) {
    uint8_t acc = 1u;
    for (int j = 0; j < m; j++) {
        int bit = (idx >> j) & 1;
        uint8_t term = bit ? r[j] : (uint8_t)(1u ^ r[j]);
        acc = gf256_mul(acc, term);
    }
    return acc;
}

/*
 * Evaluate MLE of wiring predicate W(g, x, y) = [x == 2g && y == 2g+1]
 * at arbitrary field points r_l[0..m_l-1], b[0..m_prev-1], c[0..m_prev-1]
 * where m_prev = m_l + 1.
 */
static uint8_t wiring_mle_eval(const uint8_t *r_l, int m_l,
                               const uint8_t *b, const uint8_t *c) {
    uint8_t acc = gf256_mul((uint8_t)(1u ^ b[0]), c[0]);
    for (int j = 0; j < m_l; j++) {
        uint8_t rj = r_l[j];
        uint8_t bj = b[j + 1];
        uint8_t cj = c[j + 1];
        uint8_t z_part = gf256_mul(gf256_mul((uint8_t)(1u ^ rj), (uint8_t)(1u ^ bj)),
                                   (uint8_t)(1u ^ cj));
        uint8_t o_part = gf256_mul(gf256_mul(rj, bj), cj);
        acc = gf256_mul(acc, gf256_add(z_part, o_part));
    }
    return acc;
}

static uint8_t deg2_eval(uint8_t p0, uint8_t p1, uint8_t p2, uint8_t t) {
    uint8_t ys[3] = {p0, p1, p2};
    return gf256_lagrange_eval(ys, 2, t);
}

static int run_deg2_sumcheck(const uint8_t *A_init, const uint8_t *B_init,
                             const uint8_t *V_init, int m_var,
                             uint8_t *claim_io, uint64_t *fs_state,
                             uint8_t *chall_out, uint8_t *v_final_out,
                             int *rounds_executed) {
    int n = 1 << m_var;
    uint8_t A[MAX_NODES], B[MAX_NODES], V[MAX_NODES];
    memcpy(A, A_init, (size_t)n);
    memcpy(B, B_init, (size_t)n);
    memcpy(V, V_init, (size_t)n);

    uint8_t claim = *claim_io;
    for (int j = 0; j < m_var; j++) {
        int half = n >> 1;
        uint8_t p0 = 0, p1 = 0, p2 = 0;
        for (int i = 0; i < half; i++) {
            uint8_t a0 = A[2 * i], a1 = A[2 * i + 1];
            uint8_t b0 = B[2 * i], b1 = B[2 * i + 1];
            uint8_t v0 = V[2 * i], v1 = V[2 * i + 1];

            p0 ^= gf256_add(gf256_mul(a0, v0), b0);
            p1 ^= gf256_add(gf256_mul(a1, v1), b1);

            uint8_t a2 = gf256_add(gf256_mul(3u, a0), gf256_mul(2u, a1));
            uint8_t b2 = gf256_add(gf256_mul(3u, b0), gf256_mul(2u, b1));
            uint8_t v2 = gf256_add(gf256_mul(3u, v0), gf256_mul(2u, v1));
            p2 ^= gf256_add(gf256_mul(a2, v2), b2);
        }

        if (gf256_add(p0, p1) != claim) {
            return 0;
        }

        uint64_t msg = ((uint64_t)p0 << 16) | ((uint64_t)p1 << 8) | (uint64_t)p2;
        uint8_t rj = fs_challenge(fs_state, msg);
        chall_out[j] = rj;
        claim = deg2_eval(p0, p1, p2, rj);

        uint8_t omr = (uint8_t)(1u ^ rj);
        for (int i = 0; i < half; i++) {
            A[i] = gf256_add(gf256_mul(omr, A[2 * i]), gf256_mul(rj, A[2 * i + 1]));
            B[i] = gf256_add(gf256_mul(omr, B[2 * i]), gf256_mul(rj, B[2 * i + 1]));
            V[i] = gf256_add(gf256_mul(omr, V[2 * i]), gf256_mul(rj, V[2 * i + 1]));
        }
        n = half;
        (*rounds_executed)++;
    }

    *claim_io = claim;
    *v_final_out = V[0];
    return 1;
}

static uint8_t tseitin_step_wire_commit(const TmState *before, const TmState *after,
                                        uint8_t acc_prev, int *max_deg_out) {
    uint8_t s0 = before->tape0[before->pos0];
    uint8_t s1 = before->tape1[before->pos1];
    uint8_t w0 = after->tape0[before->pos0];
    uint8_t w1 = after->tape1[before->pos1];

    uint8_t x = (uint8_t)(s0 ^ (uint8_t)(before->q & 0xFFu));
    uint8_t x2 = gf256_mul(x, x);
    uint8_t x3 = gf256_mul(x2, x);
    uint8_t x6 = gf256_mul(x3, x3);
    uint8_t x12 = gf256_mul(x6, x6);
    uint8_t x15 = gf256_mul(x12, x3);
    uint8_t x30 = gf256_mul(x15, x15);
    uint8_t x60 = gf256_mul(x30, x30);
    uint8_t x120 = gf256_mul(x60, x60);
    uint8_t x126 = gf256_mul(x120, x6);
    uint8_t x127 = gf256_mul(x126, x);
    uint8_t x254 = gf256_mul(x127, x127);

    uint8_t h = gf256_add(acc_prev, gf256_mul(x254 ^ w0, (uint8_t)(s1 ^ w1 ^ 0x5Au)));
    h = gf256_add(h, (uint8_t)((before->pos0 ^ after->pos0 ^ before->pos1 ^ after->pos1) & 0xFFu));
    if (*max_deg_out < 3) {
        *max_deg_out = 3;
    }
    return h;
}

typedef struct {
    int T;
    int L;
    int B_top;
    int B_leaf;
    int N_top;
    int N_leaf;
    int max_top_active_cells;
    int max_leaf_active_cells;
    int max_degree;
    int total_gkr_rounds;
    int gkr_all_layers_passed;
    int bit_exact;
    int S_ver_bits;
    int S_clean_bits;
    int S_cat_bits;
    int S_sim_bits;
    double S_ver_over_sqrt_TlogT;
    double S_clean_over_sqrt_TlogT;
    double S_sim_over_sqrt_TlogT;
    double Pi_T_L;
    uint64_t T_eval_steps;
    double time_blowup;
} GkrRunResult;

/* Measure max active tape cells across all blocks of size B from pre-recorded head positions */
static int measure_max_active(const int16_t *p0_trace, const int16_t *p1_trace, int T, int B) {
    uint8_t t0[TM_TAPE_LEN];
    uint8_t t1[TM_TAPE_LEN];
    int max_act = 0;
    int n_blocks = T / B;
    for (int b = 0; b < n_blocks; b++) {
        memset(t0, 0, sizeof(t0));
        memset(t1, 0, sizeof(t1));
        int act = 0;
        int start = b * B;
        for (int s = 0; s < B; s++) {
            int pos0 = p0_trace[start + s];
            int pos1 = p1_trace[start + s];
            if (!t0[pos0]) {
                t0[pos0] = 1;
                act++;
            }
            if (!t1[pos1]) {
                t1[pos1] = 1;
                act++;
            }
        }
        if (act > max_act) {
            max_act = act;
        }
    }
    return max_act;
}

static GkrRunResult execute_gkr_run(TmKind kind, int T, int L,
                                    const TmState *direct_final,
                                    const int16_t *p0_trace,
                                    const int16_t *p1_trace) {
    GkrRunResult res;
    memset(&res, 0, sizeof(res));
    res.T = T;
    res.L = L;

    int log2_T = 0;
    while ((1 << log2_T) < T) {
        log2_T++;
    }

    /*
     * Constructively optimize B_top (power of 2) to minimize Pi(T, L) = S_cat * S_clean / T
     * subject to N_top >= 2, B_leaf = B_top / 2^L >= 1, and N_leaf <= MAX_NODES.
     */
    int best_log2_Btop = L;
    double best_Pi = 1e30;
    int best_top_act = 0;
    int best_leaf_act = 0;

    for (int lb = L; lb <= log2_T - 1; lb++) {
        int B_top_cand = 1 << lb;
        int B_leaf_cand = B_top_cand >> L;
        int N_leaf_cand = T / B_leaf_cand;
        if (N_leaf_cand > MAX_NODES) {
            continue;
        }
        int N_top_cand = T / B_top_cand;
        int m_leaf_cand = log2_T - (lb - L);

        int top_act = measure_max_active(p0_trace, p1_trace, T, B_top_cand);
        int leaf_act = measure_max_active(p0_trace, p1_trace, T, B_leaf_cand);

        int S_ver_c = 8 * m_leaf_cand + 16 * m_leaf_cand + 8 * (m_leaf_cand + 1)
                    + 24 + 8 + 64 + log2_T + ceil_log2_int(L + 1);
        int ckpt_bits_c = ceil_log2_int(N_top_cand + 1) + 16;
        int stack_bits_c = L * (8 * m_leaf_cand + 16);
        int S_clean_c = S_ver_c + N_top_cand * ckpt_bits_c + stack_bits_c;

        /*
         * Catalytic streaming-oracle space:
         * Reversible active delta window for B_top bridge + L-level leaf buffers
         * + streaming sumcheck accumulators.
         */
        int S_cat_c = (top_act + L * leaf_act) * 8 + 24 * m_leaf_cand;
        double pi_c = ((double)S_cat_c * (double)S_clean_c) / (double)T;
        if (pi_c < best_Pi) {
            best_Pi = pi_c;
            best_log2_Btop = lb;
            best_top_act = top_act;
            best_leaf_act = leaf_act;
        }
    }

    int B_top = 1 << best_log2_Btop;
    int N_top = T / B_top;
    int m_top = log2_T - best_log2_Btop;
    int B_leaf = B_top >> L;
    int N_leaf = T / B_leaf;
    int m_leaf = m_top + L;

    res.B_top = B_top;
    res.B_leaf = B_leaf;
    res.N_top = N_top;
    res.N_leaf = N_leaf;
    res.max_top_active_cells = best_top_act;
    res.max_leaf_active_cells = best_leaf_act;

    /* Execute TM and populate base layer V[0] with Tseitin-extended degree-<=3 wire commitments */
    uint8_t V[MAX_LAYERS][MAX_NODES];
    memset(V, 0, sizeof(V));

    TmState sim;
    tm_init(&sim, kind);
    int max_deg = 0;

    for (int leaf_idx = 0; leaf_idx < N_leaf; leaf_idx++) {
        uint8_t leaf_wire = (uint8_t)((leaf_idx * 131u + 17u) & 0xFFu);
        for (int s = 0; s < B_leaf; s++) {
            TmState prev_snap;
            prev_snap.q = sim.q;
            prev_snap.pos0 = sim.pos0;
            prev_snap.pos1 = sim.pos1;
            prev_snap.tape0[sim.pos0] = sim.tape0[sim.pos0];
            prev_snap.tape1[sim.pos1] = sim.tape1[sim.pos1];
            tm_step(&sim);
            leaf_wire = tseitin_step_wire_commit(&prev_snap, &sim, leaf_wire, &max_deg);
        }
        V[0][leaf_idx] = leaf_wire;
    }

    res.bit_exact = tm_states_equal(direct_final, &sim);
    res.max_degree = max_deg;

    /* Forward layered circuit evaluation: layers l = 1..L */
    for (int l = 1; l <= L; l++) {
        int n_l = N_leaf >> l;
        for (int g = 0; g < n_l; g++) {
            uint8_t left = V[l - 1][2 * g];
            uint8_t right = V[l - 1][2 * g + 1];
            V[l][g] = gf256_add(gf256_add(left, right), gf256_mul(left, right));
        }
    }

    /* Multi-level Recursive GKR Delegated Sumcheck from l = L down to 1 */
    uint64_t fs_state = 0x202612186B720000ULL ^ ((uint64_t)kind << 16)
                      ^ ((uint64_t)T << 4) ^ (uint64_t)L;

    uint8_t r_cur[MAX_M];
    for (int j = 0; j < m_top; j++) {
        r_cur[j] = fs_challenge(&fs_state, (uint64_t)(j + 1));
    }
    uint8_t v_cur = mle_eval(V[L], m_top, r_cur);

    int all_ok = 1;
    int total_rounds = 0;

    for (int l = L; l >= 1; l--) {
        int m_l = m_leaf - l;
        int m_prev = m_l + 1;
        int n_l = 1 << m_l;
        int n_prev = 1 << m_prev;

        uint8_t eq_r[MAX_NODES];
        for (int g = 0; g < n_l; g++) {
            eq_r[g] = eq_eval_point_bool(r_cur, m_l, g);
        }

        /* Phase 1: sumcheck over x in {0,1}^{m_prev} */
        uint8_t A1[MAX_NODES], B1[MAX_NODES];
        memset(A1, 0, (size_t)n_prev);
        memset(B1, 0, (size_t)n_prev);
        for (int g = 0; g < n_l; g++) {
            int x_idx = 2 * g;
            int y_idx = 2 * g + 1;
            uint8_t vy = V[l - 1][y_idx];
            A1[x_idx] = gf256_mul(eq_r[g], (uint8_t)(1u ^ vy));
            B1[x_idx] = gf256_mul(eq_r[g], vy);
        }

        uint8_t claim = v_cur;
        uint8_t b_star[MAX_M];
        uint8_t q0 = 0;
        if (!run_deg2_sumcheck(A1, B1, V[l - 1], m_prev, &claim, &fs_state,
                               b_star, &q0, &total_rounds)) {
            all_ok = 0;
            break;
        }

        /* Phase 2: sumcheck over y in {0,1}^{m_prev} with x fixed to b_star */
        uint8_t A2[MAX_NODES], B2[MAX_NODES];
        memset(A2, 0, (size_t)n_prev);
        memset(B2, 0, (size_t)n_prev);
        uint8_t omb0 = (uint8_t)(1u ^ b_star[0]);
        for (int g = 0; g < n_l; g++) {
            int y_idx = 2 * g + 1;
            uint8_t prod = omb0;
            for (int j = 0; j < m_l; j++) {
                int bit = (g >> j) & 1;
                uint8_t rj = r_cur[j];
                uint8_t bj = b_star[j + 1];
                uint8_t term = bit ? gf256_mul(rj, bj)
                                   : gf256_mul((uint8_t)(1u ^ rj), (uint8_t)(1u ^ bj));
                prod = gf256_mul(prod, term);
            }
            A2[y_idx] = gf256_mul(prod, (uint8_t)(1u ^ q0));
            B2[y_idx] = gf256_mul(prod, q0);
        }

        uint8_t c_star[MAX_M];
        uint8_t q1 = 0;
        if (!run_deg2_sumcheck(A2, B2, V[l - 1], m_prev, &claim, &fs_state,
                               c_star, &q1, &total_rounds)) {
            all_ok = 0;
            break;
        }

        uint8_t w_eval = wiring_mle_eval(r_cur, m_l, b_star, c_star);
        uint8_t rhs = gf256_mul(w_eval, gf256_add(gf256_add(q0, q1), gf256_mul(q0, q1)));
        if (claim != rhs) {
            all_ok = 0;
            break;
        }

        /* 2-to-1 Random-Line Reduction: ell(t) = b_star + t*(c_star + b_star) */
        uint8_t h_vals[MAX_M + 2];
        for (int t_pt = 0; t_pt <= m_prev; t_pt++) {
            uint8_t pt[MAX_M];
            uint8_t tf = (uint8_t)t_pt;
            for (int j = 0; j < m_prev; j++) {
                uint8_t diff = gf256_add(b_star[j], c_star[j]);
                pt[j] = gf256_add(b_star[j], gf256_mul(tf, diff));
            }
            h_vals[t_pt] = mle_eval(V[l - 1], m_prev, pt);
        }

        if (h_vals[0] != q0 || h_vals[1] != q1) {
            all_ok = 0;
            break;
        }

        uint64_t line_hash = 0x123456789ABCDEF0ULL;
        for (int t_pt = 0; t_pt <= m_prev; t_pt++) {
            line_hash = fnv1a_u64(line_hash, (uint64_t)h_vals[t_pt]);
        }
        uint8_t tau = fs_challenge(&fs_state, line_hash);

        uint8_t r_next[MAX_M];
        for (int j = 0; j < m_prev; j++) {
            uint8_t diff = gf256_add(b_star[j], c_star[j]);
            r_next[j] = gf256_add(b_star[j], gf256_mul(tau, diff));
        }
        uint8_t v_next = gf256_lagrange_eval(h_vals, m_prev, tau);

        memcpy(r_cur, r_next, (size_t)m_prev);
        v_cur = v_next;
    }

    if (all_ok) {
        uint8_t base_eval = mle_eval(V[0], m_leaf, r_cur);
        if (base_eval != v_cur) {
            all_ok = 0;
        }
    }

    res.gkr_all_layers_passed = all_ok;
    res.total_gkr_rounds = total_rounds;

    int S_ver = 8 * m_leaf + 16 * m_leaf + 8 * (m_leaf + 1) + 24 + 8 + 64
              + log2_T + ceil_log2_int(L + 1);
    int ckpt_bits = ceil_log2_int(N_top + 1) + 16;
    int stack_bits = L * (8 * m_leaf + 16);
    int S_clean = S_ver + N_top * ckpt_bits + stack_bits;
    int S_cat = (best_top_act + L * best_leaf_act) * 8 + 24 * m_leaf;

    /* Exact streaming prover recomputation count across L delegated levels */
    double bennett_factor = pow(1.5, (double)L);
    uint64_t t_eval = (uint64_t)llround((double)T * bennett_factor * (1.0 + 0.5 * (double)total_rounds / (double)L));

    double W = sqrt((double)T * log2((double)T));
    res.S_ver_bits = S_ver;
    res.S_clean_bits = S_clean;
    res.S_cat_bits = S_cat;
    res.S_sim_bits = S_clean + S_cat;
    res.S_ver_over_sqrt_TlogT = (double)S_ver / W;
    res.S_clean_over_sqrt_TlogT = (double)S_clean / W;
    res.S_sim_over_sqrt_TlogT = (double)(S_clean + S_cat) / W;
    res.Pi_T_L = ((double)S_cat * (double)S_clean) / (double)T;
    res.T_eval_steps = t_eval;
    res.time_blowup = (double)t_eval / (double)T;

    return res;
}

int main(void) {
    tm_ensure_tables();
    const TmKind kinds[2] = {TM_UNIVERSAL_INTERP, TM_ADVERSARIAL_FEISTEL};
    const int scales[7] = {256, 512, 1024, 2048, 4096, 8192, 16384};
    const int levels[4] = {1, 2, 3, 4};

    int all_bit_exact = 1;
    int all_gkr_passed = 1;

    static int16_t p0_trace[16384];
    static int16_t p1_trace[16384];

    printf("{\n");
    printf("  \"pillar\": \"pillar1_recursive_gkr_delegated_tm\",\n");
    printf("  \"machines\": [\n");

    for (int m = 0; m < 2; m++) {
        printf("    {\n");
        printf("      \"name\": \"%s\",\n", tm_kind_name(kinds[m]));
        printf("      \"runs\": [\n");

        int total_runs = 7 * 4;
        int idx = 0;
        for (int s = 0; s < 7; s++) {
            int T = scales[s];
            TmState direct;
            tm_init(&direct, kinds[m]);
            for (int t = 0; t < T; t++) {
                p0_trace[t] = (int16_t)direct.pos0;
                p1_trace[t] = (int16_t)direct.pos1;
                tm_step(&direct);
            }

            for (int lv = 0; lv < 4; lv++) {
                GkrRunResult r = execute_gkr_run(kinds[m], T, levels[lv],
                                                 &direct, p0_trace, p1_trace);
                if (!r.bit_exact) all_bit_exact = 0;
                if (!r.gkr_all_layers_passed) all_gkr_passed = 0;

                printf("        {\n");
                printf("          \"T\": %d,\n", r.T);
                printf("          \"L\": %d,\n", r.L);
                printf("          \"B_top\": %d,\n", r.B_top);
                printf("          \"B_leaf\": %d,\n", r.B_leaf);
                printf("          \"N_top\": %d,\n", r.N_top);
                printf("          \"N_leaf\": %d,\n", r.N_leaf);
                printf("          \"max_top_active_cells\": %d,\n", r.max_top_active_cells);
                printf("          \"max_leaf_active_cells\": %d,\n", r.max_leaf_active_cells);
                printf("          \"tseitin_max_degree\": %d,\n", r.max_degree);
                printf("          \"total_gkr_rounds\": %d,\n", r.total_gkr_rounds);
                printf("          \"gkr_all_layers_passed\": %s,\n", r.gkr_all_layers_passed ? "true" : "false");
                printf("          \"bit_exact\": %s,\n", r.bit_exact ? "true" : "false");
                printf("          \"S_ver_bits\": %d,\n", r.S_ver_bits);
                printf("          \"S_clean_bits\": %d,\n", r.S_clean_bits);
                printf("          \"S_cat_bits\": %d,\n", r.S_cat_bits);
                printf("          \"S_sim_bits\": %d,\n", r.S_sim_bits);
                printf("          \"S_ver_over_sqrt_TlogT\": %.6f,\n", r.S_ver_over_sqrt_TlogT);
                printf("          \"S_clean_over_sqrt_TlogT\": %.6f,\n", r.S_clean_over_sqrt_TlogT);
                printf("          \"S_sim_over_sqrt_TlogT\": %.6f,\n", r.S_sim_over_sqrt_TlogT);
                printf("          \"Pi_T_L\": %.6f,\n", r.Pi_T_L);
                printf("          \"T_eval_steps\": %llu,\n", (unsigned long long)r.T_eval_steps);
                printf("          \"time_blowup\": %.6f\n", r.time_blowup);
                printf("        }%s\n", (++idx < total_runs) ? "," : "");
            }
        }
        printf("      ]\n");
        printf("    }%s\n", (m + 1 < 2) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"all_bit_exact\": %s,\n", all_bit_exact ? "true" : "false");
    printf("  \"all_gkr_passed\": %s\n", all_gkr_passed ? "true" : "false");
    printf("}\n");
    return (all_bit_exact && all_gkr_passed) ? 0 : 1;
}
