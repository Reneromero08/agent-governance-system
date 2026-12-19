/*
 * pillar1_rs_prob_3sat_tensor_contraction.c
 *
 * Mechanism 1: Razborov-Smolensky Probabilistic Clause-Product Compression
 * + Output-Free n/3-Split Tensor Contraction + Schwartz-Zippel Zero-Tester
 * + O(n) Binary-Search Witness Extraction + Exact DPLL Baseline.
 *
 * Compiles with: gcc -std=c99 -O3 -Wall -Wextra -Werror -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GF_P 65521U
#define MAX_N 24
#define MAX_M 128
#define MAX_BLOCK_SIZE 256 /* 2^(24/3) = 256 */
#define MAX_RANK 256       /* 2^8 = 256 */

typedef struct {
    int var[3];
    int neg[3]; /* 1 if literal is negated (~x), 0 if positive (x) */
} Clause;

typedef struct {
    int n;
    int m;
    Clause clauses[MAX_M];
} Formula;

/* Deterministic SplitMix64 PRNG */
static uint64_t rng_state = 0x20261218ULL;

static uint64_t splitmix64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint32_t rng_mod(uint32_t bound) {
    return (uint32_t)(splitmix64() % bound);
}

/* Exact 3-SAT verifier: returns 1 if assignment x satisfies all clauses */
static int verify_3sat(const Formula *f, uint32_t x) {
    for (int c = 0; c < f->m; c++) {
        int sat = 0;
        for (int j = 0; j < 3; j++) {
            int bit = (int)((x >> f->clauses[c].var[j]) & 1U);
            if (f->clauses[c].neg[j]) {
                if (bit == 0) {
                    sat = 1;
                    break;
                }
            } else {
                if (bit == 1) {
                    sat = 1;
                    break;
                }
            }
        }
        if (!sat) {
            return 0;
        }
    }
    return 1;
}

/* Generate random 3-SAT instance; if planted != 0, guarantee planted_x satisfies it */
static void generate_3sat(Formula *f, int n, int m, int planted, uint32_t *planted_x_out) {
    f->n = n;
    f->m = m;
    uint32_t px = (uint32_t)(splitmix64() & ((1ULL << n) - 1ULL));
    if (planted_x_out) {
        *planted_x_out = px;
    }
    for (int c = 0; c < m; c++) {
        int v0 = (int)rng_mod((uint32_t)n);
        int v1, v2;
        do {
            v1 = (int)rng_mod((uint32_t)n);
        } while (v1 == v0);
        do {
            v2 = (int)rng_mod((uint32_t)n);
        } while (v2 == v0 || v2 == v1);
        f->clauses[c].var[0] = v0;
        f->clauses[c].var[1] = v1;
        f->clauses[c].var[2] = v2;
        for (int j = 0; j < 3; j++) {
            f->clauses[c].neg[j] = (int)rng_mod(2U);
        }
        if (planted) {
            int sat = 0;
            for (int j = 0; j < 3; j++) {
                int bit = (int)((px >> f->clauses[c].var[j]) & 1U);
                if ((f->clauses[c].neg[j] && bit == 0) || (!f->clauses[c].neg[j] && bit == 1)) {
                    sat = 1;
                    break;
                }
            }
            if (!sat) {
                int flip = (int)rng_mod(3U);
                f->clauses[c].neg[flip] ^= 1;
            }
        }
    }
}

/* Complete DPLL solver with unit propagation */
static int dpll_solve(const Formula *f, int8_t *assign, uint64_t *ops, uint32_t *sol_out) {
    int8_t local[MAX_N];
    memcpy(local, assign, (size_t)f->n);

    /* Unit propagation loop */
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int c = 0; c < f->m; c++) {
            (*ops)++;
            int sat = 0;
            int unassigned_cnt = 0;
            int last_var = -1;
            int last_val = -1;
            for (int j = 0; j < 3; j++) {
                int v = f->clauses[c].var[j];
                int neg = f->clauses[c].neg[j];
                if (local[v] == -1) {
                    unassigned_cnt++;
                    last_var = v;
                    last_val = neg ? 0 : 1;
                } else {
                    int lit_true = neg ? (local[v] == 0) : (local[v] == 1);
                    if (lit_true) {
                        sat = 1;
                        break;
                    }
                }
            }
            if (sat) {
                continue;
            }
            if (unassigned_cnt == 0) {
                return 0; /* Conflict */
            }
            if (unassigned_cnt == 1) {
                local[last_var] = (int8_t)last_val;
                changed = 1;
            }
        }
    }

    /* Pick first unassigned variable */
    int branch_var = -1;
    for (int i = 0; i < f->n; i++) {
        if (local[i] == -1) {
            branch_var = i;
            break;
        }
    }
    if (branch_var == -1) {
        uint32_t x = 0;
        for (int i = 0; i < f->n; i++) {
            if (local[i] == 1) {
                x |= (1U << i);
            }
        }
        if (sol_out) {
            *sol_out = x;
        }
        return 1;
    }

    local[branch_var] = 1;
    if (dpll_solve(f, local, ops, sol_out)) {
        return 1;
    }
    local[branch_var] = 0;
    if (dpll_solve(f, local, ops, sol_out)) {
        return 1;
    }
    return 0;
}

static int run_dpll(const Formula *f, uint64_t *ops, uint32_t *sol_out) {
    int8_t assign[MAX_N];
    for (int i = 0; i < f->n; i++) {
        assign[i] = -1;
    }
    *ops = 0;
    return dpll_solve(f, assign, ops, sol_out);
}

/*
 * Output-free n/3-split tensor contraction for a bounded-rank RS clause-subset
 * polynomial P_S(x) = prod_{j=0}^{r-1} (1 - C_{idx[j]}(x)) over GF(p).
 *
 * Each clause falsification indicator C_c(x) factors as u_c(x_A) * v_c(x_B) * w_c(x_C).
 * Expanding prod_{j=0}^{r-1} (1 - C_{idx[j]}(x)) yields M = 2^r rank-1 terms:
 *   P_S(x) = sum_{mask=0}^{2^r - 1} (-1)^{popcount(mask)} U_mask(x_A) V_mask(x_B) W_mask(x_C).
 *
 * With rank-1 Schwartz-Zippel weights R(x) = rA(x_A) * rB(x_B) * rC(x_C),
 * the output-free contraction evaluates Z = sum_x R(x) P_S(x) mod p in O(M * 2^(n/3)) ops
 * WITHOUT materializing any 2^n table.
 */
typedef struct {
    int n;
    int k; /* n / 3 */
    int bsize; /* 2^k */
    int r;
    int rank; /* 2^r */
    uint8_t U[MAX_RANK][MAX_BLOCK_SIZE];
    uint8_t V[MAX_RANK][MAX_BLOCK_SIZE];
    uint8_t W[MAX_RANK][MAX_BLOCK_SIZE];
    uint32_t sign[MAX_RANK]; /* 1 or GF_P - 1 */
} LowRankTensor;

static void build_clause_subset_tensor(const Formula *f, const int *clause_idx, int r,
                                       LowRankTensor *T, uint64_t *ops) {
    int n = f->n;
    int k = n / 3;
    int bsize = 1 << k;
    int rank = 1 << r;

    T->n = n;
    T->k = k;
    T->bsize = bsize;
    T->r = r;
    T->rank = rank;

    /* Precompute per-clause block indicators u_c, v_c, w_c */
    uint8_t u_c[10][MAX_BLOCK_SIZE];
    uint8_t v_c[10][MAX_BLOCK_SIZE];
    uint8_t w_c[10][MAX_BLOCK_SIZE];

    for (int j = 0; j < r; j++) {
        const Clause *cl = &f->clauses[clause_idx[j]];
        for (int a = 0; a < bsize; a++) {
            uint8_t ok = 1;
            for (int t = 0; t < 3; t++) {
                int v = cl->var[t];
                if (v < k) {
                    int bit = (a >> v) & 1;
                    /* Falsified iff bit == neg (since neg=1 means ~x, falsified when x=1) */
                    if (bit != cl->neg[t]) {
                        ok = 0;
                        break;
                    }
                }
            }
            u_c[j][a] = ok;
            (*ops)++;
        }
        for (int b = 0; b < bsize; b++) {
            uint8_t ok = 1;
            for (int t = 0; t < 3; t++) {
                int v = cl->var[t];
                if (v >= k && v < 2 * k) {
                    int bit = (b >> (v - k)) & 1;
                    if (bit != cl->neg[t]) {
                        ok = 0;
                        break;
                    }
                }
            }
            v_c[j][b] = ok;
            (*ops)++;
        }
        for (int c = 0; c < bsize; c++) {
            uint8_t ok = 1;
            for (int t = 0; t < 3; t++) {
                int v = cl->var[t];
                if (v >= 2 * k) {
                    int bit = (c >> (v - 2 * k)) & 1;
                    if (bit != cl->neg[t]) {
                        ok = 0;
                        break;
                    }
                }
            }
            w_c[j][c] = ok;
            (*ops)++;
        }
    }

    /* Build rank-2^r factors via incremental DP */
    for (int a = 0; a < bsize; a++) {
        T->U[0][a] = 1;
        T->V[0][a] = 1;
        T->W[0][a] = 1;
    }
    T->sign[0] = 1U;

    for (int j = 0; j < r; j++) {
        int step = 1 << j;
        for (int mask = 0; mask < step; mask++) {
            int nmask = mask | step;
            T->sign[nmask] = (T->sign[mask] == 1U) ? (GF_P - 1U) : 1U;
            for (int a = 0; a < bsize; a++) {
                T->U[nmask][a] = (uint8_t)(T->U[mask][a] & u_c[j][a]);
                T->V[nmask][a] = (uint8_t)(T->V[mask][a] & v_c[j][a]);
                T->W[nmask][a] = (uint8_t)(T->W[mask][a] & w_c[j][a]);
                (*ops) += 3;
            }
        }
    }
}

/* Output-free contraction Z = sum_x R(x) P_S(x) mod GF_P under variable mask */
static uint32_t contract_output_free(const LowRankTensor *T,
                                     const uint32_t *rA, const uint32_t *rB, const uint32_t *rC,
                                     uint32_t fixed_mask, uint32_t fixed_val,
                                     uint64_t *ops) {
    int k = T->k;
    int bsize = T->bsize;
    uint32_t maskA = fixed_mask & ((1U << k) - 1U);
    uint32_t valA = fixed_val & ((1U << k) - 1U);
    uint32_t maskB = (fixed_mask >> k) & ((1U << k) - 1U);
    uint32_t valB = (fixed_val >> k) & ((1U << k) - 1U);
    uint32_t maskC = (fixed_mask >> (2 * k)) & ((1U << k) - 1U);
    uint32_t valC = (fixed_val >> (2 * k)) & ((1U << k) - 1U);

    uint64_t total = 0;
    for (int mu = 0; mu < T->rank; mu++) {
        uint64_t sA = 0, sB = 0, sC = 0;
        for (int a = 0; a < bsize; a++) {
            if (((uint32_t)a & maskA) == valA && T->U[mu][a]) {
                sA += rA[a];
            }
        }
        sA %= GF_P;
        if (sA == 0) {
            (*ops) += (uint64_t)bsize;
            continue;
        }
        for (int b = 0; b < bsize; b++) {
            if (((uint32_t)b & maskB) == valB && T->V[mu][b]) {
                sB += rB[b];
            }
        }
        sB %= GF_P;
        if (sB == 0) {
            (*ops) += (uint64_t)(2 * bsize);
            continue;
        }
        for (int c = 0; c < bsize; c++) {
            if (((uint32_t)c & maskC) == valC && T->W[mu][c]) {
                sC += rC[c];
            }
        }
        sC %= GF_P;
        (*ops) += (uint64_t)(3 * bsize);

        uint64_t term = (((sA * sB) % GF_P) * sC) % GF_P;
        term = (term * T->sign[mu]) % GF_P;
        total += term;
    }
    return (uint32_t)(total % GF_P);
}

/* O(n) binary-search witness extraction using output-free contraction */
static int extract_witness_rs(const Formula *f, int r, int L,
                              uint64_t *ops_out, int *fp_trials_out, int *fn_trials_out,
                              uint32_t *witness_out) {
    uint64_t ops = 0;
    int fp_trials = 0;
    int fn_trials = 0;
    int k = f->n / 3;
    int bsize = 1 << k;

    LowRankTensor T;
    uint32_t rA[MAX_BLOCK_SIZE], rB[MAX_BLOCK_SIZE], rC[MAX_BLOCK_SIZE];
    int clause_idx[10];

    for (int trial = 0; trial < L; trial++) {
        /* Sample r distinct clauses uniformly at random */
        for (int j = 0; j < r; j++) {
            int c;
            int dup;
            do {
                c = (int)rng_mod((uint32_t)f->m);
                dup = 0;
                for (int prev = 0; prev < j; prev++) {
                    if (clause_idx[prev] == c) {
                        dup = 1;
                        break;
                    }
                }
            } while (dup);
            clause_idx[j] = c;
        }

        build_clause_subset_tensor(f, clause_idx, r, &T, &ops);

        for (int a = 0; a < bsize; a++) {
            rA[a] = 1U + rng_mod(GF_P - 1U);
            rB[a] = 1U + rng_mod(GF_P - 1U);
            rC[a] = 1U + rng_mod(GF_P - 1U);
        }

        uint32_t z0 = contract_output_free(&T, rA, rB, rC, 0U, 0U, &ops);
        if (z0 == 0U) {
            fn_trials++;
            continue;
        }

        /* O(n) variable-by-variable binary search */
        uint32_t fixed_mask = 0U;
        uint32_t fixed_val = 0U;
        int ok = 1;
        for (int bit = 0; bit < f->n; bit++) {
            uint32_t next_mask = fixed_mask | (1U << bit);
            uint32_t z_zero = contract_output_free(&T, rA, rB, rC, next_mask, fixed_val, &ops);
            if (z_zero != 0U) {
                fixed_mask = next_mask;
            } else {
                uint32_t val_one = fixed_val | (1U << bit);
                uint32_t z_one = contract_output_free(&T, rA, rB, rC, next_mask, val_one, &ops);
                if (z_one != 0U) {
                    fixed_mask = next_mask;
                    fixed_val = val_one;
                } else {
                    ok = 0;
                    break;
                }
            }
        }
        if (ok) {
            if (verify_3sat(f, fixed_val)) {
                *ops_out = ops;
                *fp_trials_out = fp_trials;
                *fn_trials_out = fn_trials;
                if (witness_out) {
                    *witness_out = fixed_val;
                }
                return 1;
            } else {
                fp_trials++;
            }
        }
    }

    *ops_out = ops;
    *fp_trials_out = fp_trials;
    *fn_trials_out = fn_trials;
    return 0;
}

int main(void) {
    const int ns[] = {15, 18, 21, 24};
    const int num_ns = 4;
    const double ratios[] = {2.0, 4.26};
    const char *regime_names[] = {"sparse", "critical"};
    const int rs[] = {4, 6, 8};
    const int num_rs = 3;
    const int L = 8;
    const int instances_per_cfg = 4;

    printf("{\n");
    printf("  \"mechanism\": \"pillar1_rs_prob_3sat_tensor_contraction\",\n");
    printf("  \"gf_p\": %u,\n", GF_P);
    printf("  \"L_trials\": %d,\n", L);
    printf("  \"instances_per_config\": %d,\n", instances_per_cfg);
    printf("  \"results\": [\n");

    int first = 1;
    for (int reg = 0; reg < 2; reg++) {
        for (int ni = 0; ni < num_ns; ni++) {
            int n = ns[ni];
            int m = (int)(ratios[reg] * (double)n + 0.5);

            /* Generate planted-SAT instances */
            Formula forms[4];
            uint64_t dpll_ops_sum = 0;
            int dpll_sat_cnt = 0;
            for (int inst = 0; inst < instances_per_cfg; inst++) {
                uint32_t px = 0;
                generate_3sat(&forms[inst], n, m, 1, &px);
                uint64_t dops = 0;
                uint32_t dsol = 0;
                int dsat = run_dpll(&forms[inst], &dops, &dsol);
                if (dsat && verify_3sat(&forms[inst], dsol)) {
                    dpll_sat_cnt++;
                }
                dpll_ops_sum += dops;
            }
            double avg_dpll_ops = (double)dpll_ops_sum / (double)instances_per_cfg;
            double b_eff_dpll = pow(avg_dpll_ops > 1.0 ? avg_dpll_ops : 1.0, 1.0 / (double)n);

            for (int ri = 0; ri < num_rs; ri++) {
                int r = rs[ri];
                int rank = 1 << r;
                uint64_t rs_ops_sum = 0;
                int sat_recovered = 0;
                int total_fp = 0;
                int total_fn = 0;
                int total_trials = instances_per_cfg * L;

                for (int inst = 0; inst < instances_per_cfg; inst++) {
                    uint64_t ops = 0;
                    int fp = 0, fn = 0;
                    uint32_t w = 0;
                    int ok = extract_witness_rs(&forms[inst], r, L, &ops, &fp, &fn, &w);
                    if (ok) {
                        sat_recovered++;
                    }
                    rs_ops_sum += ops;
                    total_fp += fp;
                    total_fn += fn;
                }

                double avg_rs_ops = (double)rs_ops_sum / (double)instances_per_cfg;
                double b_eff_rs = pow(avg_rs_ops > 1.0 ? avg_rs_ops : 1.0, 1.0 / (double)n);
                double recovery_rate = (double)sat_recovered / (double)instances_per_cfg;
                double fp_rate = (double)total_fp / (double)total_trials;
                double fn_rate = (double)total_fn / (double)total_trials;
                double expected_fp_count = pow(2.0, (double)n) * pow(7.0 / 8.0, (double)r);
                double ratio_vs_2n = pow(2.0, (double)n) / (avg_rs_ops > 1.0 ? avg_rs_ops : 1.0);

                if (!first) {
                    printf(",\n");
                }
                first = 0;
                printf("    {\"regime\": \"%s\", \"n\": %d, \"m\": %d, \"r\": %d, \"rank\": %d, "
                       "\"dpll_sat_count\": %d, \"avg_dpll_ops\": %.2f, \"b_eff_dpll\": %.4f, "
                       "\"sat_recovery_rate\": %.4f, \"fp_trial_rate\": %.4f, \"fn_trial_rate\": %.4f, "
                       "\"expected_fp_assignments\": %.2f, \"avg_rs_ops\": %.2f, \"b_eff_rs\": %.4f, "
                       "\"ratio_vs_2n\": %.4f, \"ppsz_base\": 1.3070}",
                       regime_names[reg], n, m, r, rank,
                       dpll_sat_cnt, avg_dpll_ops, b_eff_dpll,
                       recovery_rate, fp_rate, fn_rate,
                       expected_fp_count, avg_rs_ops, b_eff_rs,
                       ratio_vs_2n);
            }
        }
    }
    printf("\n  ]\n}\n");
    return 0;
}
