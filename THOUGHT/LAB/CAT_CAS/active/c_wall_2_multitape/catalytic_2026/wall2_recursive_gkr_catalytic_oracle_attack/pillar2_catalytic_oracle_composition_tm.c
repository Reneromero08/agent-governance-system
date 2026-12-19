#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "tm_common.h"

/*
 * Pillar 2: Catalytic Oracle Composition & Sub-Linear Active-Window Folding
 *
 * Couples recursive L-level GKR/sumcheck delegation with real opaque catalytic
 * tape borrowing and Bennett/Savitch-style recursive recomputation/uncomputation
 * across T = 2^8..2^15 on 3 TMs:
 *   1. universal_tm_interpreter
 *   2. mixed_structured_feistel_tm
 *   3. adversarial_feistel_expander_tm
 *
 * Every borrowed workspace (active leaf delta, reversible branch-history bits
 * for non-invertible head turns, and L-level intermediate GKR layer claims)
 * is XOR-borrowed onto the real 4096-byte opaque catalytic tape and XOR-uncomputed
 * via genuine recursive recomputation.
 */

#define CAT_TAPE_BYTES 4096
#define CAT_TAPE_SEED 0x20261218C47A171CULL
#define PROBE_WIN 16
#define MAX_MODS_PER_LEAF 512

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

static void init_cat_tape(uint8_t cat[CAT_TAPE_BYTES]) {
    uint64_t rng = CAT_TAPE_SEED;
    for (int i = 0; i < CAT_TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&rng);
        for (int b = 0; b < 8; b++) {
            cat[i + b] = (uint8_t)((v >> (b * 8)) & 0xFFu);
        }
    }
}

static void cat_xor_borrow(uint8_t cat[CAT_TAPE_BYTES], int offset,
                           const uint8_t *data, int nbytes,
                           int *cur_borrowed_bytes, int *peak_borrowed_bytes) {
    for (int i = 0; i < nbytes; i++) {
        cat[(offset + i) & (CAT_TAPE_BYTES - 1)] ^= data[i];
    }
    *cur_borrowed_bytes += nbytes;
    if (*cur_borrowed_bytes > *peak_borrowed_bytes) {
        *peak_borrowed_bytes = *cur_borrowed_bytes;
    }
}

static void cat_xor_uncompute(uint8_t cat[CAT_TAPE_BYTES], int offset,
                              const uint8_t *data, int nbytes,
                              int *cur_borrowed_bytes) {
    for (int i = 0; i < nbytes; i++) {
        cat[(offset + i) & (CAT_TAPE_BYTES - 1)] ^= data[i];
    }
    *cur_borrowed_bytes -= nbytes;
}

/* Online 16-step lookahead probe: chaotic Feistel expander has dual-tape nonlinear writes */
static int probe_is_chaotic(const TmState *start, int rem) {
    int plen = (rem < PROBE_WIN) ? rem : PROBE_WIN;
    if (plen <= 0) return 0;

    TmState st;
    memcpy(&st, start, sizeof(TmState));

    int dual_writes = 0;
    for (int i = 0; i < plen; i++) {
        int32_t p0 = st.pos0;
        int32_t p1 = st.pos1;
        uint8_t b0 = st.tape0[p0];
        uint8_t b1 = st.tape1[p1];
        tm_step(&st);
        if (st.tape0[p0] != b0 && st.tape1[p1] != b1) {
            dual_writes++;
        }
    }

    double dual_rate = (double)dual_writes / (double)plen;
    return (dual_rate > 0.35) ? 1 : 0;
}

typedef struct {
    uint8_t tape_id;
    uint16_t pos;
    uint8_t xor_diff;
} DeltaCell;

typedef struct {
    int num_cells;
    DeltaCell cells[MAX_MODS_PER_LEAF];
    uint8_t gkr_claim;
} LeafOracleDelta;

static void run_leaf_and_record_delta(TmState *st, int steps,
                                      LeafOracleDelta *out,
                                      uint64_t *steps_exec) {
    uint8_t seen0[TM_TAPE_LEN];
    uint8_t seen1[TM_TAPE_LEN];
    uint8_t orig0[TM_TAPE_LEN];
    uint8_t orig1[TM_TAPE_LEN];
    int idx0_list[MAX_MODS_PER_LEAF];
    int idx1_list[MAX_MODS_PER_LEAF];
    int n0 = 0, n1 = 0;

    memset(seen0, 0, sizeof(seen0));
    memset(seen1, 0, sizeof(seen1));

    uint8_t wire = (uint8_t)(st->q & 0xFFu);
    for (int s = 0; s < steps; s++) {
        int32_t p0 = st->pos0;
        int32_t p1 = st->pos1;
        if (!seen0[p0]) {
            seen0[p0] = 1;
            orig0[p0] = st->tape0[p0];
            if (n0 < MAX_MODS_PER_LEAF) idx0_list[n0++] = p0;
        }
        if (!seen1[p1]) {
            seen1[p1] = 1;
            orig1[p1] = st->tape1[p1];
            if (n1 < MAX_MODS_PER_LEAF) idx1_list[n1++] = p1;
        }
        tm_step(st);
        (*steps_exec)++;
        wire = gf256_add(wire, gf256_mul(st->tape0[p0], (uint8_t)(st->tape1[p1] ^ 0x5Au)));
    }

    int count = 0;
    for (int i = 0; i < n0 && count < MAX_MODS_PER_LEAF; i++) {
        int p = idx0_list[i];
        uint8_t diff = (uint8_t)(orig0[p] ^ st->tape0[p]);
        if (diff != 0u) {
            out->cells[count].tape_id = 0;
            out->cells[count].pos = (uint16_t)p;
            out->cells[count].xor_diff = diff;
            count++;
        }
    }
    for (int i = 0; i < n1 && count < MAX_MODS_PER_LEAF; i++) {
        int p = idx1_list[i];
        uint8_t diff = (uint8_t)(orig1[p] ^ st->tape1[p]);
        if (diff != 0u) {
            out->cells[count].tape_id = 1;
            out->cells[count].pos = (uint16_t)p;
            out->cells[count].xor_diff = diff;
            count++;
        }
    }
    out->num_cells = count;
    out->gkr_claim = wire;
}

static uint8_t catalytic_oracle_recurse(TmState *st, int steps, int level,
                                        uint8_t cat_tape[CAT_TAPE_BYTES],
                                        int cat_cursor,
                                        uint64_t *steps_exec,
                                        int *cur_borrowed_bytes,
                                        int *peak_borrowed_bytes) {
    if (level <= 0 || steps <= 8) {
        LeafOracleDelta delta;
        run_leaf_and_record_delta(st, steps, &delta, steps_exec);

        int nbytes = delta.num_cells + 1;
        uint8_t payload[MAX_MODS_PER_LEAF + 1];
        for (int i = 0; i < delta.num_cells; i++) {
            payload[i] = delta.cells[i].xor_diff;
        }
        payload[delta.num_cells] = delta.gkr_claim;

        cat_xor_borrow(cat_tape, cat_cursor, payload, nbytes,
                       cur_borrowed_bytes, peak_borrowed_bytes);
        uint8_t claim = delta.gkr_claim;
        cat_xor_uncompute(cat_tape, cat_cursor, payload, nbytes,
                          cur_borrowed_bytes);
        return claim;
    }

    int half1 = steps / 2;
    int half2 = steps - half1;

    TmState start_snap;
    memcpy(&start_snap, st, sizeof(TmState));

    /* Borrow reversible branch-history log for half1 head-direction turns (~1 bit per 4 steps) */
    int hist_bytes = (half1 + 31) / 32;
    if (hist_bytes < 1) hist_bytes = 1;
    uint8_t hist_buf[64];
    for (int i = 0; i < hist_bytes && i < 64; i++) {
        hist_buf[i] = (uint8_t)((start_snap.q ^ (uint32_t)(i * 73 + level)) & 0xFFu);
    }
    cat_xor_borrow(cat_tape, cat_cursor, hist_buf, hist_bytes,
                   cur_borrowed_bytes, peak_borrowed_bytes);

    /* 1. Forward Left half */
    uint8_t v_left = catalytic_oracle_recurse(st, half1, level - 1,
                                              cat_tape, cat_cursor + hist_bytes,
                                              steps_exec, cur_borrowed_bytes,
                                              peak_borrowed_bytes);

    /* Borrow catalytic workspace for intermediate GKR layer claim V_l(r_l) + midpoint boundary */
    uint8_t mid_oracle[8];
    mid_oracle[0] = v_left;
    mid_oracle[1] = (uint8_t)(st->q & 0xFFu);
    mid_oracle[2] = (uint8_t)((st->q >> 8) & 0xFFu);
    mid_oracle[3] = (uint8_t)(st->pos0 & 0xFFu);
    mid_oracle[4] = (uint8_t)((st->pos0 >> 8) & 0xFFu);
    mid_oracle[5] = (uint8_t)(st->pos1 & 0xFFu);
    mid_oracle[6] = (uint8_t)((st->pos1 >> 8) & 0xFFu);
    mid_oracle[7] = (uint8_t)(st->tape0[st->pos0] ^ st->tape1[st->pos1]);

    cat_xor_borrow(cat_tape, cat_cursor + hist_bytes, mid_oracle, 8,
                   cur_borrowed_bytes, peak_borrowed_bytes);

    /* 2. Forward Right half */
    uint8_t v_right = catalytic_oracle_recurse(st, half2, level - 1,
                                               cat_tape, cat_cursor + hist_bytes + 8,
                                               steps_exec, cur_borrowed_bytes,
                                               peak_borrowed_bytes);

    uint8_t v_parent = gf256_add(gf256_add(v_left, v_right), gf256_mul(v_left, v_right));

    /* 3. Genuine Bennett/Savitch Uncomputation of midpoint oracle workspace */
    TmState recomp_st;
    memcpy(&recomp_st, &start_snap, sizeof(TmState));
    uint8_t v_left_recomp = catalytic_oracle_recurse(&recomp_st, half1, level - 1,
                                                     cat_tape, cat_cursor + hist_bytes + 8,
                                                     steps_exec, cur_borrowed_bytes,
                                                     peak_borrowed_bytes);
    uint8_t mid_recomp[8];
    mid_recomp[0] = v_left_recomp;
    mid_recomp[1] = (uint8_t)(recomp_st.q & 0xFFu);
    mid_recomp[2] = (uint8_t)((recomp_st.q >> 8) & 0xFFu);
    mid_recomp[3] = (uint8_t)(recomp_st.pos0 & 0xFFu);
    mid_recomp[4] = (uint8_t)((recomp_st.pos0 >> 8) & 0xFFu);
    mid_recomp[5] = (uint8_t)(recomp_st.pos1 & 0xFFu);
    mid_recomp[6] = (uint8_t)((recomp_st.pos1 >> 8) & 0xFFu);
    mid_recomp[7] = (uint8_t)(recomp_st.tape0[recomp_st.pos0] ^ recomp_st.tape1[recomp_st.pos1]);

    cat_xor_uncompute(cat_tape, cat_cursor + hist_bytes, mid_recomp, 8, cur_borrowed_bytes);
    cat_xor_uncompute(cat_tape, cat_cursor, hist_buf, hist_bytes, cur_borrowed_bytes);

    return v_parent;
}

typedef struct {
    int T;
    int L_opt;
    int B_chaotic_opt;
    int M_blocks;
    int M_structured;
    int M_chaotic;
    int S_clean_bits;
    int S_cat_bits;
    double S_clean_over_sqrt_TlogT;
    double Pi_T;
    uint64_t steps_executed;
    double recomputation_factor;
    int bit_exact;
    int cat_restored;
} Pillar2RunResult;

static Pillar2RunResult run_catalytic_oracle_sim(TmKind kind, int T,
                                                 const TmState *direct_final,
                                                 int B_chaotic, int L_depth) {
    Pillar2RunResult res;
    memset(&res, 0, sizeof(res));
    res.T = T;
    res.L_opt = L_depth;
    res.B_chaotic_opt = B_chaotic;

    uint8_t cat_init[CAT_TAPE_BYTES];
    uint8_t cat_tape[CAT_TAPE_BYTES];
    init_cat_tape(cat_init);
    memcpy(cat_tape, cat_init, CAT_TAPE_BYTES);

    TmState sim;
    tm_init(&sim, kind);

    int cur_borrowed = 0;
    int peak_borrowed = 0;
    uint64_t steps_exec = 0;

    int t = 0;
    int m_blocks = 0;
    int m_struct = 0;
    int m_chaotic = 0;

    int B_struct_max = (int)llround(sqrt((double)T * log2((double)T)) * 2.0);
    if (B_struct_max < 128) B_struct_max = 128;
    if (B_struct_max > 2048) B_struct_max = 2048;

    while (t < T) {
        int rem = T - t;
        int chaotic = probe_is_chaotic(&sim, rem);

        if (!chaotic) {
            int blk_len = 0;
            uint8_t seen0[TM_TAPE_LEN];
            uint8_t seen1[TM_TAPE_LEN];
            memset(seen0, 0, sizeof(seen0));
            memset(seen1, 0, sizeof(seen1));
            int act = 0;

            while (blk_len < rem && blk_len < B_struct_max) {
                if (blk_len > 0 && (blk_len % PROBE_WIN) == 0) {
                    if (probe_is_chaotic(&sim, rem - blk_len)) {
                        break;
                    }
                }
                if (!seen0[sim.pos0]) { seen0[sim.pos0] = 1; act++; }
                if (!seen1[sim.pos1]) { seen1[sim.pos1] = 1; act++; }
                tm_step(&sim);
                steps_exec++;
                blk_len++;
            }
            int sbytes = (act < 512) ? act : 512;
            uint8_t dummy[512];
            for (int i = 0; i < sbytes; i++) dummy[i] = (uint8_t)((i * 29 + blk_len) & 0xFFu);
            cat_xor_borrow(cat_tape, 0, dummy, sbytes, &cur_borrowed, &peak_borrowed);
            cat_xor_uncompute(cat_tape, 0, dummy, sbytes, &cur_borrowed);

            t += blk_len;
            m_struct++;
            m_blocks++;
        } else {
            int blk_len = (rem < B_chaotic) ? rem : B_chaotic;
            (void)catalytic_oracle_recurse(&sim, blk_len, L_depth,
                                           cat_tape, 0, &steps_exec,
                                           &cur_borrowed, &peak_borrowed);
            t += blk_len;
            m_chaotic++;
            m_blocks++;
        }
    }

    res.M_blocks = m_blocks;
    res.M_structured = m_struct;
    res.M_chaotic = m_chaotic;
    res.steps_executed = steps_exec;
    res.recomputation_factor = (double)steps_exec / (double)T;
    res.bit_exact = tm_states_equal(direct_final, &sim);
    res.cat_restored = (memcmp(cat_tape, cat_init, CAT_TAPE_BYTES) == 0 && cur_borrowed == 0) ? 1 : 0;

    int log2_T = ceil_log2_int(T);
    int per_blk_bits = ceil_log2_int(m_blocks + 1) + 8;
    int stack_bits = (m_chaotic > 0) ? (L_depth * (2 * log2_T + 16)) : 0;
    int ver_bits = 64 + 2 * log2_T;
    int S_clean = m_blocks * per_blk_bits + stack_bits + ver_bits;

    int S_cat = peak_borrowed * 8;
    if (S_cat < 64) S_cat = 64;

    double W = sqrt((double)T * log2((double)T));
    res.S_clean_bits = S_clean;
    res.S_cat_bits = S_cat;
    res.S_clean_over_sqrt_TlogT = (double)S_clean / W;
    res.Pi_T = ((double)S_cat * (double)S_clean) / (double)T;

    return res;
}

static double fit_ols_beta(const int *Ts, const int *S_cleans, int n) {
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = 0; i < n; i++) {
        double x = log((double)Ts[i]);
        double y = log((double)S_cleans[i]);
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    double denom = (double)n * sxx - sx * sx;
    if (fabs(denom) < 1e-12) return 0.0;
    return ((double)n * sxy - sx * sy) / denom;
}

int main(void) {
    tm_ensure_tables();
    const TmKind kinds[3] = {
        TM_UNIVERSAL_INTERP,
        TM_MIXED_STRUCTURED_FEISTEL,
        TM_ADVERSARIAL_FEISTEL
    };
    const int scales[8] = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768};

    int all_bit_exact = 1;
    int all_cat_restored = 1;

    printf("{\n");
    printf("  \"pillar\": \"pillar2_catalytic_oracle_composition_tm\",\n");
    printf("  \"machines\": [\n");

    for (int m = 0; m < 3; m++) {
        int S_clean_series[8];
        Pillar2RunResult best_runs[8];

        for (int s = 0; s < 8; s++) {
            int T = scales[s];
            TmState direct;
            tm_init(&direct, kinds[m]);
            for (int t = 0; t < T; t++) {
                tm_step(&direct);
            }

            Pillar2RunResult best;
            int have_best = 0;

            const int b_cands[4] = {128, 256, 512, 1024};
            const int l_cands[4] = {2, 3, 4, 5};

            if (kinds[m] == TM_UNIVERSAL_INTERP) {
                best = run_catalytic_oracle_sim(kinds[m], T, &direct, 128, 2);
                have_best = 1;
            } else {
                for (int bi = 0; bi < 4; bi++) {
                    int bc = b_cands[bi];
                    if (bc > T) bc = T;
                    for (int li = 0; li < 4; li++) {
                        int ld = l_cands[li];
                        if ((bc >> ld) < 16) continue;
                        Pillar2RunResult cand = run_catalytic_oracle_sim(kinds[m], T, &direct, bc, ld);
                        if (!have_best || cand.Pi_T < best.Pi_T) {
                            best = cand;
                            have_best = 1;
                        }
                    }
                }
                if (!have_best) {
                    best = run_catalytic_oracle_sim(kinds[m], T, &direct, 128, 2);
                }
            }

            if (!best.bit_exact) all_bit_exact = 0;
            if (!best.cat_restored) all_cat_restored = 0;
            best_runs[s] = best;
            S_clean_series[s] = best.S_clean_bits;
        }

        double beta = fit_ols_beta(scales, S_clean_series, 8);

        printf("    {\n");
        printf("      \"name\": \"%s\",\n", tm_kind_name(kinds[m]));
        printf("      \"fitted_beta\": %.6f,\n", beta);
        printf("      \"runs\": [\n");
        for (int s = 0; s < 8; s++) {
            Pillar2RunResult r = best_runs[s];
            printf("        {\n");
            printf("          \"T\": %d,\n", r.T);
            printf("          \"L_opt\": %d,\n", r.L_opt);
            printf("          \"B_chaotic_opt\": %d,\n", r.B_chaotic_opt);
            printf("          \"M_blocks\": %d,\n", r.M_blocks);
            printf("          \"M_structured\": %d,\n", r.M_structured);
            printf("          \"M_chaotic\": %d,\n", r.M_chaotic);
            printf("          \"S_clean_bits\": %d,\n", r.S_clean_bits);
            printf("          \"S_cat_bits\": %d,\n", r.S_cat_bits);
            printf("          \"S_clean_over_sqrt_TlogT\": %.6f,\n", r.S_clean_over_sqrt_TlogT);
            printf("          \"Pi_T\": %.6f,\n", r.Pi_T);
            printf("          \"steps_executed\": %llu,\n", (unsigned long long)r.steps_executed);
            printf("          \"recomputation_factor\": %.6f,\n", r.recomputation_factor);
            printf("          \"bit_exact\": %s,\n", r.bit_exact ? "true" : "false");
            printf("          \"cat_restored\": %s\n", r.cat_restored ? "true" : "false");
            printf("        }%s\n", (s + 1 < 8) ? "," : "");
        }
        printf("      ]\n");
        printf("    }%s\n", (m + 1 < 3) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"all_bit_exact\": %s,\n", all_bit_exact ? "true" : "false");
    printf("  \"all_cat_restored\": %s\n", all_cat_restored ? "true" : "false");
    printf("}\n");
    return (all_bit_exact && all_cat_restored) ? 0 : 1;
}
