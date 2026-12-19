/*
 * pillar2_clause_hash_tensor_pruning_3sat.c
 *
 * Mechanism 2: Randomized Clause-Subset Hashing / Conflict-Guided Low-Rank
 * Tensor Pruning 3-SAT Solver across n = 15, 18, 21, 24 (sparse m/n=2.0 and
 * critical m/n=4.26, planted-SAT and UNSAT), with 100% exact SAT/UNSAT parity
 * vs. complete DPLL.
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
#define CHI_MAX 4096       /* Bounded active bond dimension per chunk */

typedef struct {
    int var[3];
    int neg[3];
} Clause;

typedef struct {
    int n;
    int m;
    Clause clauses[MAX_M];
} Formula;

static uint64_t rng_state = 0x20261219ULL;

static uint64_t splitmix64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint32_t rng_mod(uint32_t bound) {
    return (uint32_t)(splitmix64() % bound);
}

static int verify_3sat(const Formula *f, uint32_t x) {
    for (int c = 0; c < f->m; c++) {
        int sat = 0;
        for (int j = 0; j < 3; j++) {
            int bit = (int)((x >> f->clauses[c].var[j]) & 1U);
            if ((f->clauses[c].neg[j] && bit == 0) || (!f->clauses[c].neg[j] && bit == 1)) {
                sat = 1;
                break;
            }
        }
        if (!sat) {
            return 0;
        }
    }
    return 1;
}

static void generate_3sat(Formula *f, int n, int m, int planted) {
    f->n = n;
    f->m = m;
    uint32_t px = (uint32_t)(splitmix64() & ((1ULL << n) - 1ULL));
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

/* Complete DPLL baseline */
static int dpll_solve(const Formula *f, int8_t *assign, uint64_t *ops, uint32_t *sol_out) {
    int8_t local[MAX_N];
    memcpy(local, assign, (size_t)f->n);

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
                return 0;
            }
            if (unassigned_cnt == 1) {
                local[last_var] = (int8_t)last_val;
                changed = 1;
            }
        }
    }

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

typedef struct {
    int sat;
    uint32_t sol;
    uint64_t ops;
    int chi_peak;
    double surv_A;
    double surv_B;
    double surv_C;
    double surv_AB;
    int intra_clauses;
    int cross_clauses;
} HashPruneStats;

static int flush_chunk_against_C(const Formula *f, int k,
                                 const uint32_t *chunk_ab, int chunk_len,
                                 const uint16_t *S_C, int cntC,
                                 const int *cl_cross, int nCross,
                                 const uint32_t *w_hash,
                                 uint64_t *ops, uint32_t *sol_out) {
    for (int q = 0; q < chunk_len; q++) {
        uint32_t cur_ab = chunk_ab[q];
        uint32_t force_mask = 0U;
        uint32_t force_val = 0U;
        int conflict = 0;
        int rem_cross[MAX_M];
        int nRem = 0;

        for (int i = 0; i < nCross; i++) {
            const Clause *cl = &f->clauses[cl_cross[i]];
            (*ops)++;
            int sat_ab = 0;
            int c_lits = 0;
            int c_var = 0;
            int c_req = 0;
            for (int j = 0; j < 3; j++) {
                int v = cl->var[j];
                if (v < 2 * k) {
                    int bit = (int)((cur_ab >> v) & 1U);
                    if ((cl->neg[j] && bit == 0) || (!cl->neg[j] && bit == 1)) {
                        sat_ab = 1;
                        break;
                    }
                } else {
                    c_lits++;
                    c_var = v - 2 * k;
                    c_req = cl->neg[j] ? 0 : 1;
                }
            }
            if (sat_ab) {
                continue;
            }
            if (c_lits == 1) {
                uint32_t bitmask = 1U << c_var;
                if (force_mask & bitmask) {
                    if (((force_val >> c_var) & 1U) != (uint32_t)c_req) {
                        conflict = 1;
                        break;
                    }
                } else {
                    force_mask |= bitmask;
                    if (c_req) {
                        force_val |= bitmask;
                    }
                }
            } else {
                rem_cross[nRem++] = i;
            }
        }
        if (conflict) {
            continue;
        }

        for (int ic = 0; ic < cntC; ic++) {
            uint32_t c_assign = S_C[ic];
            if ((c_assign & force_mask) != force_val) {
                continue;
            }
            uint32_t full_x = cur_ab | (c_assign << (2 * k));
            uint64_t h_sum = 0;
            for (int r = 0; r < nRem; r++) {
                int ci = rem_cross[r];
                const Clause *cl = &f->clauses[cl_cross[ci]];
                (*ops)++;
                int sat = 0;
                for (int j = 0; j < 3; j++) {
                    int bit = (int)((full_x >> cl->var[j]) & 1U);
                    if ((cl->neg[j] && bit == 0) || (!cl->neg[j] && bit == 1)) {
                        sat = 1;
                        break;
                    }
                }
                if (!sat) {
                    h_sum += w_hash[ci];
                }
            }
            if ((h_sum % GF_P) == 0 && verify_3sat(f, full_x)) {
                *sol_out = full_x;
                return 1;
            }
        }
    }
    return 0;
}

static void solve_hash_tensor_prune(const Formula *f, HashPruneStats *st) {
    memset(st, 0, sizeof(*st));
    int n = f->n;
    int k = n / 3;
    int bsize = 1 << k;
    uint64_t ops = 0;

    int cl_A[MAX_M], nA = 0;
    int cl_B[MAX_M], nB = 0;
    int cl_C[MAX_M], nC = 0;
    int cl_AB[MAX_M], nAB = 0;
    int cl_cross[MAX_M], nCross = 0;

    for (int c = 0; c < f->m; c++) {
        int hasA = 0, hasB = 0, hasC = 0;
        for (int j = 0; j < 3; j++) {
            int v = f->clauses[c].var[j];
            if (v < k) {
                hasA = 1;
            } else if (v < 2 * k) {
                hasB = 1;
            } else {
                hasC = 1;
            }
        }
        if (hasA && !hasB && !hasC) {
            cl_A[nA++] = c;
        } else if (!hasA && hasB && !hasC) {
            cl_B[nB++] = c;
        } else if (!hasA && !hasB && hasC) {
            cl_C[nC++] = c;
        } else if (!hasC) {
            cl_AB[nAB++] = c;
        } else {
            cl_cross[nCross++] = c;
        }
    }
    st->intra_clauses = nA + nB + nC;
    st->cross_clauses = nAB + nCross;

    /* Step 1: Intra-block tensor contraction for A, B, C */
    uint16_t S_A[MAX_BLOCK_SIZE], S_B[MAX_BLOCK_SIZE], S_C[MAX_BLOCK_SIZE];
    int cntA = 0, cntB = 0, cntC = 0;

    for (int a = 0; a < bsize; a++) {
        int ok = 1;
        for (int i = 0; i < nA; i++) {
            const Clause *cl = &f->clauses[cl_A[i]];
            ops++;
            int sat = 0;
            for (int j = 0; j < 3; j++) {
                int bit = (a >> cl->var[j]) & 1;
                if ((cl->neg[j] && bit == 0) || (!cl->neg[j] && bit == 1)) {
                    sat = 1;
                    break;
                }
            }
            if (!sat) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            S_A[cntA++] = (uint16_t)a;
        }
    }

    for (int b = 0; b < bsize; b++) {
        int ok = 1;
        for (int i = 0; i < nB; i++) {
            const Clause *cl = &f->clauses[cl_B[i]];
            ops++;
            int sat = 0;
            for (int j = 0; j < 3; j++) {
                int bit = (b >> (cl->var[j] - k)) & 1;
                if ((cl->neg[j] && bit == 0) || (!cl->neg[j] && bit == 1)) {
                    sat = 1;
                    break;
                }
            }
            if (!sat) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            S_B[cntB++] = (uint16_t)b;
        }
    }

    for (int c = 0; c < bsize; c++) {
        int ok = 1;
        for (int i = 0; i < nC; i++) {
            const Clause *cl = &f->clauses[cl_C[i]];
            ops++;
            int sat = 0;
            for (int j = 0; j < 3; j++) {
                int bit = (c >> (cl->var[j] - 2 * k)) & 1;
                if ((cl->neg[j] && bit == 0) || (!cl->neg[j] && bit == 1)) {
                    sat = 1;
                    break;
                }
            }
            if (!sat) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            S_C[cntC++] = (uint16_t)c;
        }
    }

    st->surv_A = (double)cntA / (double)bsize;
    st->surv_B = (double)cntB / (double)bsize;
    st->surv_C = (double)cntC / (double)bsize;

    if (cntA == 0 || cntB == 0 || cntC == 0) {
        st->sat = 0;
        st->ops = ops;
        return;
    }

    uint32_t w_hash[MAX_M];
    for (int i = 0; i < nCross; i++) {
        w_hash[i] = 1U + rng_mod(GF_P - 1U);
    }

    uint32_t chunk_ab[CHI_MAX];
    int chunk_len = 0;
    uint64_t total_surv_AB = 0;
    int chi_peak = 0;
    uint32_t sol = 0;

    for (int ia = 0; ia < cntA; ia++) {
        uint32_t a = S_A[ia];
        for (int ib = 0; ib < cntB; ib++) {
            uint32_t b = S_B[ib];
            uint32_t ab = a | (b << k);
            int ok = 1;
            for (int i = 0; i < nAB; i++) {
                const Clause *cl = &f->clauses[cl_AB[i]];
                ops++;
                int sat = 0;
                for (int j = 0; j < 3; j++) {
                    int bit = (int)((ab >> cl->var[j]) & 1U);
                    if ((cl->neg[j] && bit == 0) || (!cl->neg[j] && bit == 1)) {
                        sat = 1;
                        break;
                    }
                }
                if (!sat) {
                    ok = 0;
                    break;
                }
            }
            if (!ok) {
                continue;
            }
            total_surv_AB++;
            chunk_ab[chunk_len++] = ab;
            if (chunk_len > chi_peak) {
                chi_peak = chunk_len;
            }

            if (chunk_len == CHI_MAX) {
                if (flush_chunk_against_C(f, k, chunk_ab, chunk_len, S_C, cntC,
                                          cl_cross, nCross, w_hash, &ops, &sol)) {
                    st->sat = 1;
                    st->sol = sol;
                    st->ops = ops;
                    st->chi_peak = chi_peak;
                    st->surv_AB = (double)total_surv_AB / (double)(bsize * bsize);
                    return;
                }
                chunk_len = 0;
            }
        }
    }

    if (chunk_len > 0) {
        if (flush_chunk_against_C(f, k, chunk_ab, chunk_len, S_C, cntC,
                                  cl_cross, nCross, w_hash, &ops, &sol)) {
            st->sat = 1;
            st->sol = sol;
            st->ops = ops;
            st->chi_peak = chi_peak;
            st->surv_AB = (double)total_surv_AB / (double)(bsize * bsize);
            return;
        }
    }

    st->sat = 0;
    st->ops = ops;
    st->chi_peak = chi_peak;
    st->surv_AB = (double)total_surv_AB / (double)(bsize * bsize);
}

int main(void) {
    const int ns[] = {15, 18, 21, 24};
    const int num_ns = 4;
    const double ratios[] = {2.0, 4.26};
    const char *regime_names[] = {"sparse", "critical"};
    const int instances_per_cfg = 4; /* 2 planted-SAT + 2 random */

    printf("{\n");
    printf("  \"mechanism\": \"pillar2_clause_hash_tensor_pruning_3sat\",\n");
    printf("  \"chi_max_cap\": %d,\n", CHI_MAX);
    printf("  \"gf_p\": %u,\n", GF_P);
    printf("  \"instances_per_config\": %d,\n", instances_per_cfg);
    printf("  \"results\": [\n");

    int first = 1;
    int total_parity_ok = 0;
    int total_instances = 0;

    for (int reg = 0; reg < 2; reg++) {
        for (int ni = 0; ni < num_ns; ni++) {
            int n = ns[ni];
            int m = (int)(ratios[reg] * (double)n + 0.5);

            uint64_t dpll_ops_sum = 0;
            uint64_t p2_ops_sum = 0;
            int parity_ok = 0;
            int sat_cnt = 0;
            int unsat_cnt = 0;
            int max_chi = 0;
            double surv_A_sum = 0.0, surv_B_sum = 0.0, surv_C_sum = 0.0, surv_AB_sum = 0.0;
            double cross_frac_sum = 0.0;

            for (int inst = 0; inst < instances_per_cfg; inst++) {
                Formula f;
                int planted = (inst < 2) ? 1 : 0;
                generate_3sat(&f, n, m, planted);

                uint64_t dops = 0;
                uint32_t dsol = 0;
                int dsat = run_dpll(&f, &dops, &dsol);

                HashPruneStats st;
                solve_hash_tensor_prune(&f, &st);

                int ok = (dsat == st.sat);
                if (st.sat && !verify_3sat(&f, st.sol)) {
                    ok = 0;
                }
                if (ok) {
                    parity_ok++;
                    total_parity_ok++;
                }
                total_instances++;
                if (dsat) {
                    sat_cnt++;
                } else {
                    unsat_cnt++;
                }

                dpll_ops_sum += dops;
                p2_ops_sum += st.ops;
                if (st.chi_peak > max_chi) {
                    max_chi = st.chi_peak;
                }
                surv_A_sum += st.surv_A;
                surv_B_sum += st.surv_B;
                surv_C_sum += st.surv_C;
                surv_AB_sum += st.surv_AB;
                cross_frac_sum += (double)st.cross_clauses / (double)f.m;
            }

            double avg_dpll_ops = (double)dpll_ops_sum / (double)instances_per_cfg;
            double avg_p2_ops = (double)p2_ops_sum / (double)instances_per_cfg;
            double b_eff_dpll = pow(avg_dpll_ops > 1.0 ? avg_dpll_ops : 1.0, 1.0 / (double)n);
            double b_eff_p2 = pow(avg_p2_ops > 1.0 ? avg_p2_ops : 1.0, 1.0 / (double)n);
            double ratio_vs_2n = pow(2.0, (double)n) / (avg_p2_ops > 1.0 ? avg_p2_ops : 1.0);

            if (!first) {
                printf(",\n");
            }
            first = 0;
            printf("    {\"regime\": \"%s\", \"n\": %d, \"m\": %d, "
                   "\"sat_count\": %d, \"unsat_count\": %d, \"parity_exact\": %d, "
                   "\"chi_peak\": %d, \"avg_surv_A\": %.4f, \"avg_surv_B\": %.4f, "
                   "\"avg_surv_C\": %.4f, \"avg_surv_AB\": %.4f, \"cross_clause_frac\": %.4f, "
                   "\"avg_dpll_ops\": %.2f, \"b_eff_dpll\": %.4f, "
                   "\"avg_p2_ops\": %.2f, \"b_eff_p2\": %.4f, \"ratio_vs_2n\": %.4f, "
                   "\"ppsz_base\": 1.3070}",
                   regime_names[reg], n, m,
                   sat_cnt, unsat_cnt, parity_ok,
                   max_chi,
                   surv_A_sum / instances_per_cfg,
                   surv_B_sum / instances_per_cfg,
                   surv_C_sum / instances_per_cfg,
                   surv_AB_sum / instances_per_cfg,
                   cross_frac_sum / instances_per_cfg,
                   avg_dpll_ops, b_eff_dpll,
                   avg_p2_ops, b_eff_p2, ratio_vs_2n);
        }
    }
    printf("\n  ],\n");
    printf("  \"total_parity_ok\": %d,\n", total_parity_ok);
    printf("  \"total_instances\": %d\n", total_instances);
    printf("}\n");
    return 0;
}
