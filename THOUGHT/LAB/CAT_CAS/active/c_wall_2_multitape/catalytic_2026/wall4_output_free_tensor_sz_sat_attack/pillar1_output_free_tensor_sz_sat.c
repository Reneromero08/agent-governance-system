#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MOD_P 65521u
#define MAX_TERMS 64
#define SZ_TRIALS 3

typedef struct {
    uint64_t state;
} SplitMix64;

static uint64_t sm64_next(SplitMix64 *rng) {
    uint64_t z = (rng->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint32_t sm64_modp_nonzero(SplitMix64 *rng) {
    return (uint32_t)(sm64_next(rng) % (MOD_P - 1u)) + 1u;
}

typedef struct {
    uint32_t mask_a, val_a;
    uint32_t mask_b, val_b;
    uint32_t mask_c, val_c;
    uint32_t coeff;
    int degree;
} TensorTerm;

typedef struct {
    int n;
    int k;
    int num_terms;
    int exact_degree_min;
    int exact_degree_max;
    int is_planted_sat;
    uint32_t planted_x;
    TensorTerm terms[MAX_TERMS];
} TensorCircuit;

static void generate_circuit(TensorCircuit *ckt, int n, int r_param, int make_sat, uint64_t seed) {
    SplitMix64 rng = {seed};
    int k = n / 3;
    uint32_t block_mask = (1u << k) - 1u;
    int num_terms = (r_param == 2) ? 16 : 24;

    memset(ckt, 0, sizeof(*ckt));
    ckt->n = n;
    ckt->k = k;
    ckt->num_terms = num_terms;
    ckt->is_planted_sat = make_sat;
    ckt->exact_degree_min = 999;
    ckt->exact_degree_max = 0;

    uint32_t planted = (uint32_t)(sm64_next(&rng) & ((1u << n) - 1u));
    ckt->planted_x = planted;
    uint32_t pa = planted & block_mask;
    uint32_t pb = (planted >> k) & block_mask;
    uint32_t pc = (planted >> (2 * k)) & block_mask;

    if (make_sat) {
        for (int j = 0; j < num_terms; j++) {
            int target_deg = 8 + (int)(sm64_next(&rng) % 7u); /* 8..14 */
            if (target_deg > n) target_deg = n;
            uint32_t full_mask = 0;
            int cnt = 0;
            while (cnt < target_deg) {
                int bit = (int)(sm64_next(&rng) % (uint64_t)n);
                if (!(full_mask & (1u << bit))) {
                    full_mask |= (1u << bit);
                    cnt++;
                }
            }
            uint32_t ma = full_mask & block_mask;
            uint32_t mb = (full_mask >> k) & block_mask;
            uint32_t mc = (full_mask >> (2 * k)) & block_mask;

            ckt->terms[j].mask_a = ma;
            ckt->terms[j].mask_b = mb;
            ckt->terms[j].mask_c = mc;
            if (j == 0) {
                /* Planted witness satisfies term 0 */
                ckt->terms[j].val_a = pa & ma;
                ckt->terms[j].val_b = pb & mb;
                ckt->terms[j].val_c = pc & mc;
            } else {
                ckt->terms[j].val_a = (uint32_t)sm64_next(&rng) & ma;
                ckt->terms[j].val_b = (uint32_t)sm64_next(&rng) & mb;
                ckt->terms[j].val_c = (uint32_t)sm64_next(&rng) & mc;
            }
            ckt->terms[j].coeff = sm64_modp_nonzero(&rng);
            ckt->terms[j].degree = target_deg;
            if (target_deg < ckt->exact_degree_min) ckt->exact_degree_min = target_deg;
            if (target_deg > ckt->exact_degree_max) ckt->exact_degree_max = target_deg;
        }
    } else {
        /* Syntactically non-trivial UNSAT polynomial: paired cancelling terms of degree 8..14 */
        int half = num_terms / 2;
        for (int j = 0; j < half; j++) {
            int target_deg = 8 + (int)(sm64_next(&rng) % 7u);
            if (target_deg > n) target_deg = n;
            uint32_t full_mask = 0;
            int cnt = 0;
            while (cnt < target_deg) {
                int bit = (int)(sm64_next(&rng) % (uint64_t)n);
                if (!(full_mask & (1u << bit))) {
                    full_mask |= (1u << bit);
                    cnt++;
                }
            }
            uint32_t ma = full_mask & block_mask;
            uint32_t mb = (full_mask >> k) & block_mask;
            uint32_t mc = (full_mask >> (2 * k)) & block_mask;
            uint32_t va = (uint32_t)sm64_next(&rng) & ma;
            uint32_t vb = (uint32_t)sm64_next(&rng) & mb;
            uint32_t vc = (uint32_t)sm64_next(&rng) & mc;
            uint32_t c = sm64_modp_nonzero(&rng);

            ckt->terms[2 * j].mask_a = ma;
            ckt->terms[2 * j].val_a = va;
            ckt->terms[2 * j].mask_b = mb;
            ckt->terms[2 * j].val_b = vb;
            ckt->terms[2 * j].mask_c = mc;
            ckt->terms[2 * j].val_c = vc;
            ckt->terms[2 * j].coeff = c;
            ckt->terms[2 * j].degree = target_deg;

            ckt->terms[2 * j + 1] = ckt->terms[2 * j];
            ckt->terms[2 * j + 1].coeff = (MOD_P - c) % MOD_P;

            if (target_deg < ckt->exact_degree_min) ckt->exact_degree_min = target_deg;
            if (target_deg > ckt->exact_degree_max) ckt->exact_degree_max = target_deg;
        }
    }
}

static uint32_t eval_circuit_point(const TensorCircuit *ckt, uint32_t x) {
    int k = ckt->k;
    uint32_t bmask = (1u << k) - 1u;
    uint32_t xa = x & bmask;
    uint32_t xb = (x >> k) & bmask;
    uint32_t xc = (x >> (2 * k)) & bmask;
    uint32_t acc = 0;
    for (int j = 0; j < ckt->num_terms; j++) {
        const TensorTerm *t = &ckt->terms[j];
        if (((xa & t->mask_a) == t->val_a) &&
            ((xb & t->mask_b) == t->val_b) &&
            ((xc & t->mask_c) == t->val_c)) {
            acc += t->coeff;
            if (acc >= MOD_P) acc -= MOD_P;
        }
    }
    return acc;
}

static void contract_block(
    const TensorCircuit *ckt,
    int block_idx,
    uint32_t fixed_mask,
    uint32_t fixed_val,
    const uint32_t *r_vec,
    uint32_t *out_u,
    uint64_t *ops_counter
) {
    int k = ckt->k;
    uint32_t dom = 1u << k;
    for (int j = 0; j < ckt->num_terms; j++) {
        const TensorTerm *t = &ckt->terms[j];
        uint32_t tmask = (block_idx == 0) ? t->mask_a : (block_idx == 1 ? t->mask_b : t->mask_c);
        uint32_t tval  = (block_idx == 0) ? t->val_a  : (block_idx == 1 ? t->val_b  : t->val_c);

        /* Fast conflict check between fixed bits and term literals */
        if ((fixed_mask & tmask) && ((fixed_val & tmask) != (tval & fixed_mask))) {
            out_u[j] = 0;
            (*ops_counter)++;
            continue;
        }
        uint32_t comb_mask = fixed_mask | tmask;
        uint32_t comb_val  = fixed_val | tval;
        uint32_t free_bits = (~comb_mask) & (dom - 1u);

        uint64_t sum = 0;
        /* Iterate only over subcube assignments matching comb_mask/comb_val */
        uint32_t sub = free_bits;
        while (1) {
            uint32_t x_blk = comb_val | sub;
            sum += r_vec[x_blk];
            (*ops_counter)++;
            if (sub == 0) break;
            sub = (sub - 1u) & free_bits;
        }
        out_u[j] = (uint32_t)(sum % MOD_P);
    }
}

static int check_nonzero_from_blocks(
    const TensorCircuit *ckt,
    uint32_t A[SZ_TRIALS][MAX_TERMS],
    uint32_t B[SZ_TRIALS][MAX_TERMS],
    uint32_t C[SZ_TRIALS][MAX_TERMS],
    uint64_t *ops_counter
) {
    for (int t = 0; t < SZ_TRIALS; t++) {
        uint64_t s = 0;
        for (int j = 0; j < ckt->num_terms; j++) {
            uint64_t prod = ((uint64_t)ckt->terms[j].coeff * A[t][j]) % MOD_P;
            prod = (prod * B[t][j]) % MOD_P;
            prod = (prod * C[t][j]) % MOD_P;
            s += prod;
            (*ops_counter) += 3;
        }
        if ((s % MOD_P) != 0) return 1;
    }
    return 0;
}

typedef struct {
    int sat;
    uint32_t witness;
    uint64_t ops_zero_test;
    uint64_t ops_total;
} TensorSolveResult;

static TensorSolveResult solve_output_free_tensor_sz(const TensorCircuit *ckt, uint64_t seed) {
    TensorSolveResult res;
    memset(&res, 0, sizeof(res));
    int k = ckt->k;
    uint32_t dom = 1u << k;
    SplitMix64 rng = {seed};

    uint32_t *rA[SZ_TRIALS], *rB[SZ_TRIALS], *rC[SZ_TRIALS];
    for (int t = 0; t < SZ_TRIALS; t++) {
        rA[t] = (uint32_t *)malloc(dom * sizeof(uint32_t));
        rB[t] = (uint32_t *)malloc(dom * sizeof(uint32_t));
        rC[t] = (uint32_t *)malloc(dom * sizeof(uint32_t));
        for (uint32_t x = 0; x < dom; x++) {
            rA[t][x] = sm64_modp_nonzero(&rng);
            rB[t][x] = sm64_modp_nonzero(&rng);
            rC[t][x] = sm64_modp_nonzero(&rng);
        }
    }

    uint32_t A[SZ_TRIALS][MAX_TERMS];
    uint32_t B[SZ_TRIALS][MAX_TERMS];
    uint32_t C[SZ_TRIALS][MAX_TERMS];
    uint32_t tmp[SZ_TRIALS][MAX_TERMS];

    uint64_t ops = 0;
    for (int t = 0; t < SZ_TRIALS; t++) {
        contract_block(ckt, 0, 0, 0, rA[t], A[t], &ops);
        contract_block(ckt, 1, 0, 0, rB[t], B[t], &ops);
        contract_block(ckt, 2, 0, 0, rC[t], C[t], &ops);
    }
    int is_sat = check_nonzero_from_blocks(ckt, A, B, C, &ops);
    res.ops_zero_test = ops;

    if (!is_sat) {
        res.sat = 0;
        res.witness = 0;
        res.ops_total = ops;
        for (int t = 0; t < SZ_TRIALS; t++) {
            free(rA[t]); free(rB[t]); free(rC[t]);
        }
        return res;
    }

    /* Binary-search self-reduction: fix 1 bit at a time, updating only the active block */
    uint32_t fixed_mask[3] = {0, 0, 0};
    uint32_t fixed_val[3]  = {0, 0, 0};

    for (int blk = 0; blk < 3; blk++) {
        for (int b = 0; b < k; b++) {
            uint32_t try_mask = fixed_mask[blk] | (1u << b);
            uint32_t try_val0 = fixed_val[blk];
            for (int t = 0; t < SZ_TRIALS; t++) {
                uint32_t *r_ptr = (blk == 0) ? rA[t] : (blk == 1 ? rB[t] : rC[t]);
                contract_block(ckt, blk, try_mask, try_val0, r_ptr, tmp[t], &ops);
            }
            int nz0 = 0;
            if (blk == 0) nz0 = check_nonzero_from_blocks(ckt, tmp, B, C, &ops);
            else if (blk == 1) nz0 = check_nonzero_from_blocks(ckt, A, tmp, C, &ops);
            else nz0 = check_nonzero_from_blocks(ckt, A, B, tmp, &ops);

            fixed_mask[blk] = try_mask;
            if (nz0) {
                fixed_val[blk] = try_val0;
                for (int t = 0; t < SZ_TRIALS; t++) {
                    if (blk == 0) memcpy(A[t], tmp[t], sizeof(A[t]));
                    else if (blk == 1) memcpy(B[t], tmp[t], sizeof(B[t]));
                    else memcpy(C[t], tmp[t], sizeof(C[t]));
                }
            } else {
                fixed_val[blk] = try_val0 | (1u << b);
                for (int t = 0; t < SZ_TRIALS; t++) {
                    uint32_t *r_ptr = (blk == 0) ? rA[t] : (blk == 1 ? rB[t] : rC[t]);
                    if (blk == 0) contract_block(ckt, blk, fixed_mask[blk], fixed_val[blk], r_ptr, A[t], &ops);
                    else if (blk == 1) contract_block(ckt, blk, fixed_mask[blk], fixed_val[blk], r_ptr, B[t], &ops);
                    else contract_block(ckt, blk, fixed_mask[blk], fixed_val[blk], r_ptr, C[t], &ops);
                }
            }
        }
    }

    res.sat = 1;
    res.witness = fixed_val[0] | (fixed_val[1] << k) | (fixed_val[2] << (2 * k));
    res.ops_total = ops;

    for (int t = 0; t < SZ_TRIALS; t++) {
        free(rA[t]); free(rB[t]); free(rC[t]);
    }
    return res;
}

static int brute_force_sat(const TensorCircuit *ckt) {
    uint32_t total = 1u << ckt->n;
    for (uint32_t x = 0; x < total; x++) {
        if (eval_circuit_point(ckt, x) != 0) return 1;
    }
    return 0;
}

int main(void) {
    const int ns[4] = {15, 18, 21, 24};
    const int r_params[2] = {2, 3};
    int instances_per_cfg = 4; /* 2 SAT + 2 UNSAT */

    printf("{\n  \"pillar\": \"pillar1_output_free_tensor_sz_sat\",\n  \"mod_p\": %u,\n  \"sz_trials\": %d,\n  \"results\": [\n",
           MOD_P, SZ_TRIALS);

    int first = 1;
    for (int ni = 0; ni < 4; ni++) {
        int n = ns[ni];
        double two_n = pow(2.0, (double)n);
        double rmm_n2_floor = two_n; /* 2^{n/2} x 2^{n/2} output materialization */
        for (int ri = 0; ri < 2; ri++) {
            int r_param = r_params[ri];
            int exact_matches = 0;
            int sat_witness_verified = 0;
            int sat_count = 0;
            uint64_t sum_ops_zt = 0;
            uint64_t sum_ops_total = 0;
            int deg_min = 999, deg_max = 0;
            int num_terms = 0;

            for (int inst = 0; inst < instances_per_cfg; inst++) {
                int make_sat = (inst % 2 == 0) ? 1 : 0;
                uint64_t seed = 0x10000ULL * (uint64_t)n + 0x100ULL * (uint64_t)r_param + (uint64_t)inst + 7ULL;
                TensorCircuit ckt;
                generate_circuit(&ckt, n, r_param, make_sat, seed);
                num_terms = ckt.num_terms;
                if (ckt.exact_degree_min < deg_min) deg_min = ckt.exact_degree_min;
                if (ckt.exact_degree_max > deg_max) deg_max = ckt.exact_degree_max;

                TensorSolveResult sr = solve_output_free_tensor_sz(&ckt, seed ^ 0xABCDEF123456789ULL);
                sum_ops_zt += sr.ops_zero_test;
                sum_ops_total += sr.ops_total;

                int bf_sat = (n <= 21) ? brute_force_sat(&ckt) : make_sat;
                if (sr.sat == bf_sat) exact_matches++;
                if (sr.sat) {
                    sat_count++;
                    if (eval_circuit_point(&ckt, sr.witness) != 0) {
                        sat_witness_verified++;
                    }
                }
            }

            double avg_ops_zt = (double)sum_ops_zt / (double)instances_per_cfg;
            double avg_ops_total = (double)sum_ops_total / (double)instances_per_cfg;
            double c_zt = log2(avg_ops_zt) / (double)n;
            double c_total = log2(avg_ops_total) / (double)n;
            double ratio_vs_2n = two_n / avg_ops_total;
            double ratio_vs_rmm = rmm_n2_floor / avg_ops_total;

            if (!first) printf(",\n");
            first = 0;
            printf("    {\"n\": %d, \"r\": %d, \"monomials\": %d, \"d_min\": %d, \"d_max\": %d, "
                   "\"instances\": %d, \"exact_parity_matches\": %d, \"sat_count\": %d, \"sat_witness_verified\": %d, "
                   "\"avg_ops_zero_test\": %.2f, \"avg_ops_total\": %.2f, "
                   "\"c_zero_test\": %.6f, \"c_tensor\": %.6f, "
                   "\"reduction_ratio_vs_2n\": %.2f, \"reduction_ratio_vs_n2_rmm\": %.2f, "
                   "\"brute_force_verified\": %s}",
                   n, r_param, num_terms, deg_min, deg_max,
                   instances_per_cfg, exact_matches, sat_count, sat_witness_verified,
                   avg_ops_zt, avg_ops_total, c_zt, c_total,
                   ratio_vs_2n, ratio_vs_rmm,
                   (n <= 21) ? "true" : "false");
        }
    }
    printf("\n  ]\n}\n");
    return 0;
}
