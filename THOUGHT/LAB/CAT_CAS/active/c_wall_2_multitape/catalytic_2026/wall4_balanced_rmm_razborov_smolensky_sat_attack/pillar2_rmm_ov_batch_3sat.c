/*
 * pillar2_rmm_ov_batch_3sat.c
 * Balanced n/2-Split Orthogonal-Vectors / Four-Russians RMM Batch 3-SAT Solver
 * vs. Complete DPLL across n = 16, 18, 20, 22, 24.
 * Compiles with: gcc -std=c99 -O3 -Wall -Wextra -Werror -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t sm64_state = 0x243f6a8885a308d3ULL;

static uint64_t splitmix64_next(void) {
    uint64_t z = (sm64_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#define MAX_VARS 28
#define MAX_CLAUSES 160

typedef struct {
    int var[3];
    int neg[3]; /* 1 if negated, 0 if positive */
} Clause;

typedef struct {
    int n;
    int m;
    Clause clauses[MAX_CLAUSES];
} CNF;

static int eval_cnf(const CNF *cnf, uint32_t x) {
    for (int c = 0; c < cnf->m; c++) {
        int sat = 0;
        for (int k = 0; k < 3; k++) {
            int val = (int)((x >> cnf->clauses[c].var[k]) & 1U);
            if (val ^ cnf->clauses[c].neg[k]) {
                sat = 1;
                break;
            }
        }
        if (!sat) return 0;
    }
    return 1;
}

static void generate_cnf(CNF *cnf, int n, int m, int planted, uint64_t seed) {
    sm64_state = seed;
    cnf->n = n;
    cnf->m = m;
    uint32_t planted_x = (uint32_t)(splitmix64_next() & ((1U << n) - 1U));

    for (int c = 0; c < m; c++) {
        int v0 = (int)(splitmix64_next() % (uint64_t)n);
        int v1 = (int)(splitmix64_next() % (uint64_t)n);
        while (v1 == v0) v1 = (v1 + 1) % n;
        int v2 = (int)(splitmix64_next() % (uint64_t)n);
        while (v2 == v0 || v2 == v1) v2 = (v2 + 1) % n;

        cnf->clauses[c].var[0] = v0;
        cnf->clauses[c].var[1] = v1;
        cnf->clauses[c].var[2] = v2;
        for (int k = 0; k < 3; k++) {
            cnf->clauses[c].neg[k] = (int)(splitmix64_next() & 1U);
        }
        if (planted) {
            int ok = 0;
            for (int k = 0; k < 3; k++) {
                int val = (int)((planted_x >> cnf->clauses[c].var[k]) & 1U);
                if (val ^ cnf->clauses[c].neg[k]) { ok = 1; break; }
            }
            if (!ok) {
                cnf->clauses[c].neg[0] ^= 1;
            }
        }
    }
}

/* Complete DPLL solver with unit propagation */
static int dpll_rec(const CNF *cnf, int8_t *assign, uint64_t *ops) {
    int8_t local[MAX_VARS];
    memcpy(local, assign, (size_t)cnf->n);

    /* Unit propagation loop */
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int c = 0; c < cnf->m; c++) {
            (*ops)++;
            int sat = 0;
            int unassigned_cnt = 0;
            int last_var = -1;
            int last_val = 0;
            for (int k = 0; k < 3; k++) {
                int v = cnf->clauses[c].var[k];
                int neg = cnf->clauses[c].neg[k];
                if (local[v] == -1) {
                    unassigned_cnt++;
                    last_var = v;
                    last_val = 1 - neg;
                } else if ((local[v] ^ neg) == 1) {
                    sat = 1;
                    break;
                }
            }
            if (sat) continue;
            if (unassigned_cnt == 0) return 0; /* Conflict */
            if (unassigned_cnt == 1) {
                local[last_var] = (int8_t)last_val;
                changed = 1;
            }
        }
    }

    /* Pick first unassigned variable */
    int pick = -1;
    for (int v = 0; v < cnf->n; v++) {
        if (local[v] == -1) { pick = v; break; }
    }
    if (pick == -1) {
        memcpy(assign, local, (size_t)cnf->n);
        return 1;
    }

    local[pick] = 1;
    if (dpll_rec(cnf, local, ops)) {
        memcpy(assign, local, (size_t)cnf->n);
        return 1;
    }
    local[pick] = 0;
    if (dpll_rec(cnf, local, ops)) {
        memcpy(assign, local, (size_t)cnf->n);
        return 1;
    }
    return 0;
}

static int solve_dpll(const CNF *cnf, uint32_t *out_witness, uint64_t *out_ops) {
    int8_t assign[MAX_VARS];
    memset(assign, -1, sizeof(assign));
    uint64_t ops = 0;
    int sat = dpll_rec(cnf, assign, &ops);
    *out_ops = ops;
    if (sat) {
        uint32_t w = 0;
        for (int v = 0; v < cnf->n; v++) {
            if (assign[v] == 1) w |= (1U << v);
        }
        *out_witness = w;
    }
    return sat;
}

/*
 * Balanced n/2-Split Orthogonal-Vectors / Four-Russians RMM Batch 3-SAT Solver:
 * - Split variables into x_L (0..nL-1) and x_R (nL..n-1).
 * - Pre-filter x_L against C_L and x_R against C_R.
 * - Encode cross-clauses C_cross (size M_cross) as binary failure vectors u(x_L), v(x_R).
 * - Pack V_T[c] as 64-bit word bitsets over surviving R_valid assignments.
 * - Use Four-Russians (t=4 clause grouping) to batch-OR V_T across 64 x_R assignments per op.
 */
static int solve_rmm_ov_3sat(
    const CNF *cnf,
    uint32_t *out_witness,
    uint64_t *out_ops,
    int *out_M_cross,
    int *out_L_valid,
    int *out_R_valid
) {
    int n = cnf->n;
    int nL = n / 2;
    int nR = n - nL;
    int NL = 1 << nL;
    int NR = 1 << nR;

    int cl_L[MAX_CLAUSES], n_clL = 0;
    int cl_R[MAX_CLAUSES], n_clR = 0;
    int cl_X[MAX_CLAUSES], n_clX = 0;

    for (int c = 0; c < cnf->m; c++) {
        int hasL = 0, hasR = 0;
        for (int k = 0; k < 3; k++) {
            if (cnf->clauses[c].var[k] < nL) hasL = 1;
            else hasR = 1;
        }
        if (hasL && !hasR) cl_L[n_clL++] = c;
        else if (!hasL && hasR) cl_R[n_clR++] = c;
        else cl_X[n_clX++] = c;
    }
    *out_M_cross = n_clX;

    uint64_t ops = 0;
    uint32_t *validL = (uint32_t *)malloc((size_t)NL * sizeof(uint32_t));
    uint32_t *validR = (uint32_t *)malloc((size_t)NR * sizeof(uint32_t));
    int nValidL = 0, nValidR = 0;

    for (int xL = 0; xL < NL; xL++) {
        int ok = 1;
        for (int i = 0; i < n_clL; i++) {
            const Clause *cl = &cnf->clauses[cl_L[i]];
            int sat = 0;
            for (int k = 0; k < 3; k++) {
                int val = (int)(((uint32_t)xL >> cl->var[k]) & 1U);
                if (val ^ cl->neg[k]) { sat = 1; break; }
            }
            if (!sat) { ok = 0; break; }
        }
        ops++;
        if (ok) validL[nValidL++] = (uint32_t)xL;
    }

    for (int xR = 0; xR < NR; xR++) {
        int ok = 1;
        for (int i = 0; i < n_clR; i++) {
            const Clause *cl = &cnf->clauses[cl_R[i]];
            int sat = 0;
            for (int k = 0; k < 3; k++) {
                int val = (int)(((uint32_t)xR >> (cl->var[k] - nL)) & 1U);
                if (val ^ cl->neg[k]) { sat = 1; break; }
            }
            if (!sat) { ok = 0; break; }
        }
        ops++;
        if (ok) validR[nValidR++] = (uint32_t)xR;
    }

    *out_L_valid = nValidL;
    *out_R_valid = nValidR;

    if (nValidL == 0 || nValidR == 0) {
        *out_ops = ops;
        free(validL); free(validR);
        return 0;
    }
    if (n_clX == 0) {
        *out_witness = (validR[0] << nL) | validL[0];
        *out_ops = ops;
        free(validL); free(validR);
        return 1;
    }

    int R_words = (nValidR + 63) / 64;
    uint64_t last_word_mask = (nValidR % 64 == 0) ? ~0ULL : ((1ULL << (nValidR % 64)) - 1ULL);

    /* Build transposed failure bitsets V_T[c][w]: bit r is 1 iff validR[r] fails R-literals of cl_X[c] */
    uint64_t *V_T = (uint64_t *)calloc((size_t)n_clX * (size_t)R_words, sizeof(uint64_t));
    for (int ci = 0; ci < n_clX; ci++) {
        const Clause *cl = &cnf->clauses[cl_X[ci]];
        for (int r = 0; r < nValidR; r++) {
            uint32_t xR = validR[r];
            int satR = 0;
            for (int k = 0; k < 3; k++) {
                if (cl->var[k] >= nL) {
                    int val = (int)((xR >> (cl->var[k] - nL)) & 1U);
                    if (val ^ cl->neg[k]) { satR = 1; break; }
                }
            }
            if (!satR) {
                V_T[(size_t)ci * (size_t)R_words + (size_t)(r >> 6)] |= (1ULL << (r & 63));
            }
        }
        ops += (uint64_t)R_words;
    }

    /* Four-Russians precomputation: group cross-clauses in blocks of t = 4 */
    const int t = 4;
    int num_blocks = (n_clX + t - 1) / t;
    uint64_t *FR_tbl = (uint64_t *)calloc((size_t)num_blocks * 16ULL * (size_t)R_words, sizeof(uint64_t));

    for (int b = 0; b < num_blocks; b++) {
        int c0 = b * t;
        int cb = (c0 + t <= n_clX) ? t : (n_clX - c0);
        int states = 1 << cb;
        for (int s = 1; s < states; s++) {
            int lsb = __builtin_ctz((unsigned)s);
            int prev = s ^ (1 << lsb);
            uint64_t *dst = &FR_tbl[((size_t)b * 16ULL + (size_t)s) * (size_t)R_words];
            const uint64_t *src1 = &FR_tbl[((size_t)b * 16ULL + (size_t)prev) * (size_t)R_words];
            const uint64_t *src2 = &V_T[(size_t)(c0 + lsb) * (size_t)R_words];
            for (int w = 0; w < R_words; w++) {
                dst[w] = src1[w] | src2[w];
            }
            ops += (uint64_t)R_words;
        }
    }

    /* Batch-evaluate orthogonal vectors for each surviving x_L */
    int found = 0;
    uint32_t witness = 0;
    uint8_t *block_idx = (uint8_t *)malloc((size_t)num_blocks);

    for (int li = 0; li < nValidL && !found; li++) {
        uint32_t xL = validL[li];
        for (int b = 0; b < num_blocks; b++) {
            int c0 = b * t;
            int cb = (c0 + t <= n_clX) ? t : (n_clX - c0);
            uint8_t idx = 0;
            for (int bit = 0; bit < cb; bit++) {
                const Clause *cl = &cnf->clauses[cl_X[c0 + bit]];
                int satL = 0;
                for (int k = 0; k < 3; k++) {
                    if (cl->var[k] < nL) {
                        int val = (int)((xL >> cl->var[k]) & 1U);
                        if (val ^ cl->neg[k]) { satL = 1; break; }
                    }
                }
                if (!satL) idx |= (uint8_t)(1U << bit);
            }
            block_idx[b] = idx;
        }

        for (int w = 0; w < R_words; w++) {
            uint64_t acc = 0ULL;
            uint64_t valid_mask = (w == R_words - 1) ? last_word_mask : ~0ULL;
            for (int b = 0; b < num_blocks; b++) {
                uint8_t idx = block_idx[b];
                if (idx != 0) {
                    acc |= FR_tbl[((size_t)b * 16ULL + (size_t)idx) * (size_t)R_words + (size_t)w];
                    ops++;
                    if ((acc & valid_mask) == valid_mask) break; /* Early exit for this 64-pack */
                }
            }
            uint64_t ok_bits = (~acc) & valid_mask;
            if (ok_bits != 0ULL) {
                int bit = __builtin_ctzll(ok_bits);
                int r_idx = (w << 6) | bit;
                witness = (validR[r_idx] << nL) | xL;
                found = 1;
                break;
            }
        }
    }

    *out_witness = witness;
    *out_ops = ops;

    free(block_idx);
    free(FR_tbl);
    free(V_T);
    free(validL);
    free(validR);
    return found;
}

int main(void) {
    int ns[] = {16, 18, 20, 22, 24};
    int num_n = 5;
    const char *families[] = {"critical_3sat_4.26", "planted_3sat_4.26", "sparse_3cnf_2.0"};

    printf("{\n  \"pillar\": \"pillar2_rmm_ov_batch_3sat\",\n  \"results\": [\n");
    int first = 1;
    int total_cases = 0;
    int exact_matches = 0;

    for (int ni = 0; ni < num_n; ni++) {
        int n = ns[ni];
        for (int fi = 0; fi < 3; fi++) {
            int m = (fi == 2) ? (int)(2.0 * n) : (int)round(4.26 * n);
            int planted = (fi == 1) ? 1 : 0;
            CNF cnf;
            uint64_t seed = 0x500000ULL + (uint64_t)n * 1000ULL + (uint64_t)fi * 77ULL;
            generate_cnf(&cnf, n, m, planted, seed);

            uint32_t dpll_w = 0, ov_w = 0;
            uint64_t ops_dpll = 0, ops_ov = 0;
            int M_cross = 0, L_valid = 0, R_valid = 0;

            int dpll_sat = solve_dpll(&cnf, &dpll_w, &ops_dpll);
            int ov_sat = solve_rmm_ov_3sat(&cnf, &ov_w, &ops_ov, &M_cross, &L_valid, &R_valid);

            int parity_ok = (dpll_sat == ov_sat) && (!ov_sat || eval_cnf(&cnf, ov_w));
            total_cases++;
            if (parity_ok) exact_matches++;

            double c_ov = log2((double)(ops_ov > 0 ? ops_ov : 1)) / (double)n;
            double b_eff = pow((double)(ops_ov > 0 ? ops_ov : 1), 1.0 / (double)n);
            double b_dpll = pow((double)(ops_dpll > 0 ? ops_dpll : 1), 1.0 / (double)n);
            double ratio_vs_2n = pow(2.0, (double)n) / (double)(ops_ov > 0 ? ops_ov : 1);

            if (!first) printf(",\n");
            first = 0;
            printf("    {\"n\": %d, \"m\": %d, \"family\": \"%s\", \"M_cross\": %d, "
                   "\"L_valid\": %d, \"R_valid\": %d, \"dpll_sat\": %d, \"ov_sat\": %d, "
                   "\"parity_ok\": %d, \"ops_ov\": %llu, \"ops_dpll\": %llu, "
                   "\"c_ov\": %.6f, \"b_eff\": %.6f, \"b_dpll\": %.6f, \"ratio_vs_2n\": %.4f}",
                   n, m, families[fi], M_cross, L_valid, R_valid, dpll_sat, ov_sat, parity_ok,
                   (unsigned long long)ops_ov, (unsigned long long)ops_dpll,
                   c_ov, b_eff, b_dpll, ratio_vs_2n);
        }
    }
    printf("\n  ],\n  \"total_cases\": %d,\n  \"exact_matches\": %d\n}\n", total_cases, exact_matches);
    return (total_cases == exact_matches) ? 0 : 1;
}
