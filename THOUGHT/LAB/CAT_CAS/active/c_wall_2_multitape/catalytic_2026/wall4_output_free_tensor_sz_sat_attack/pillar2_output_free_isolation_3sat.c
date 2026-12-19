#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MOD_P 65521u
#define MAX_VARS 28
#define MAX_CLAUSES 160
#define MAX_TENSORS 256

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
    int var[3];
    int neg[3]; /* 1 if negated literal (~x), 0 if positive (x) */
} Clause3;

typedef struct {
    int n;
    int m;
    Clause3 clauses[MAX_CLAUSES];
} CNF3;

static void generate_random_3sat(CNF3 *cnf, int n, int m, uint64_t seed) {
    SplitMix64 rng = {seed};
    cnf->n = n;
    cnf->m = m;
    for (int c = 0; c < m; c++) {
        int v0 = (int)(sm64_next(&rng) % (uint64_t)n);
        int v1, v2;
        do { v1 = (int)(sm64_next(&rng) % (uint64_t)n); } while (v1 == v0);
        do { v2 = (int)(sm64_next(&rng) % (uint64_t)n); } while (v2 == v0 || v2 == v1);
        cnf->clauses[c].var[0] = v0;
        cnf->clauses[c].var[1] = v1;
        cnf->clauses[c].var[2] = v2;
        cnf->clauses[c].neg[0] = (int)(sm64_next(&rng) & 1ULL);
        cnf->clauses[c].neg[1] = (int)(sm64_next(&rng) & 1ULL);
        cnf->clauses[c].neg[2] = (int)(sm64_next(&rng) & 1ULL);
    }
}

/* Complete DPLL with unit propagation */
static int dpll_recurse(const CNF3 *cnf, int8_t *assign, uint64_t *ops) {
    int8_t local[MAX_VARS];
    memcpy(local, assign, (size_t)cnf->n);

    /* Unit propagation loop */
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int c = 0; c < cnf->m; c++) {
            (*ops)++;
            int sat = 0;
            int unassigned = 0;
            int last_v = -1, last_val = 0;
            for (int k = 0; k < 3; k++) {
                int v = cnf->clauses[c].var[k];
                int req = cnf->clauses[c].neg[k] ? 0 : 1;
                if (local[v] == req) {
                    sat = 1;
                    break;
                } else if (local[v] == -1) {
                    unassigned++;
                    last_v = v;
                    last_val = req;
                }
            }
            if (sat) continue;
            if (unassigned == 0) return 0; /* conflict */
            if (unassigned == 1) {
                local[last_v] = (int8_t)last_val;
                changed = 1;
            }
        }
    }

    /* Pick first unassigned variable */
    int pick = -1;
    for (int v = 0; v < cnf->n; v++) {
        if (local[v] == -1) {
            pick = v;
            break;
        }
    }
    if (pick == -1) return 1; /* SAT */

    local[pick] = 1;
    if (dpll_recurse(cnf, local, ops)) return 1;
    local[pick] = 0;
    return dpll_recurse(cnf, local, ops);
}

static int solve_dpll(const CNF3 *cnf, uint64_t *ops_out) {
    int8_t assign[MAX_VARS];
    for (int i = 0; i < cnf->n; i++) assign[i] = -1;
    uint64_t ops = 0;
    int sat = dpll_recurse(cnf, assign, &ops);
    *ops_out = ops;
    return sat;
}

/* Output-Free Variable-Elimination Tensor Contraction over GF(p) */
typedef struct {
    uint32_t scope;
    int dim;
    uint32_t *data;
    int active;
} Tensor;

static int popcnt32(uint32_t x) {
    int c = 0;
    while (x) {
        x &= (x - 1u);
        c++;
    }
    return c;
}

typedef struct {
    int sat;
    uint32_t max_chi;
    int treewidth;
    uint64_t ops;
} Tensor3SatResult;

static uint32_t contract_3sat_once(
    const CNF3 *cnf,
    uint64_t seed,
    uint32_t *max_chi_out,
    int *tw_out,
    uint64_t *ops_out
) {
    SplitMix64 rng = {seed};
    Tensor tensors[MAX_TENSORS];
    int num_tensors = 0;
    memset(tensors, 0, sizeof(tensors));

    /* 1. Add Valiant-Vazirani style rank-1 random GF(p) weight tensors W_i(x_i) */
    for (int v = 0; v < cnf->n; v++) {
        Tensor *t = &tensors[num_tensors++];
        t->scope = (1u << v);
        t->dim = 1;
        t->data = (uint32_t *)malloc(2 * sizeof(uint32_t));
        t->data[0] = 1u;
        t->data[1] = sm64_modp_nonzero(&rng);
        t->active = 1;
    }

    /* 2. Add clause indicator tensors (1 - C_c(x)) */
    for (int c = 0; c < cnf->m; c++) {
        int vars[3] = {cnf->clauses[c].var[0], cnf->clauses[c].var[1], cnf->clauses[c].var[2]};
        int negs[3] = {cnf->clauses[c].neg[0], cnf->clauses[c].neg[1], cnf->clauses[c].neg[2]};
        /* Sort vars ascending so local bit 0 corresponds to lowest variable index */
        for (int a = 0; a < 3; a++) {
            for (int b = a + 1; b < 3; b++) {
                if (vars[b] < vars[a]) {
                    int tv = vars[a]; vars[a] = vars[b]; vars[b] = tv;
                    int tn = negs[a]; negs[a] = negs[b]; negs[b] = tn;
                }
            }
        }
        uint32_t scope = (1u << vars[0]) | (1u << vars[1]) | (1u << vars[2]);
        /* Check if an active tensor with the exact same scope already exists; if so, multiply in place */
        int found = -1;
        for (int i = cnf->n; i < num_tensors; i++) {
            if (tensors[i].active && tensors[i].scope == scope) {
                found = i;
                break;
            }
        }
        uint32_t falsify_idx = 0;
        for (int k = 0; k < 3; k++) {
            /* Clause is falsified when x_k == negs[k] */
            if (negs[k]) falsify_idx |= (1u << k);
        }
        if (found >= 0) {
            tensors[found].data[falsify_idx] = 0u;
        } else {
            Tensor *t = &tensors[num_tensors++];
            t->scope = scope;
            t->dim = 3;
            t->data = (uint32_t *)malloc(8 * sizeof(uint32_t));
            for (uint32_t idx = 0; idx < 8u; idx++) t->data[idx] = 1u;
            t->data[falsify_idx] = 0u;
            t->active = 1;
        }
    }

    int eliminated[MAX_VARS];
    memset(eliminated, 0, sizeof(eliminated));
    uint32_t max_chi = 1;
    int max_tw = 0;
    uint64_t ops = 0;

    /* 3. Greedy min-degree / min-scope variable elimination */
    for (int step = 0; step < cnf->n; step++) {
        int best_v = -1;
        int best_deg = 999;
        for (int v = 0; v < cnf->n; v++) {
            if (eliminated[v]) continue;
            uint32_t uscope = 0;
            for (int i = 0; i < num_tensors; i++) {
                if (tensors[i].active && (tensors[i].scope & (1u << v))) {
                    uscope |= tensors[i].scope;
                }
            }
            int deg = popcnt32(uscope & ~(1u << v));
            if (deg < best_deg) {
                best_deg = deg;
                best_v = v;
            }
        }
        eliminated[best_v] = 1;

        int bucket[MAX_TENSORS];
        int bcount = 0;
        uint32_t uscope = 0;
        for (int i = 0; i < num_tensors; i++) {
            if (tensors[i].active && (tensors[i].scope & (1u << best_v))) {
                bucket[bcount++] = i;
                uscope |= tensors[i].scope;
                tensors[i].active = 0;
            }
        }
        if (bcount == 0) continue;

        uint32_t new_scope = uscope & ~(1u << best_v);
        int d_union = popcnt32(uscope);
        int d_new = popcnt32(new_scope);
        uint32_t chi = 1u << d_new;
        if (chi > max_chi) max_chi = chi;
        if (d_new > max_tw) max_tw = d_new;

        /* Map each variable in uscope to its bit index 0..d_union-1 */
        int var_to_ubit[MAX_VARS];
        int u_idx = 0;
        int v_ubit = 0;
        for (int v = 0; v < cnf->n; v++) {
            if (uscope & (1u << v)) {
                var_to_ubit[v] = u_idx;
                if (v == best_v) v_ubit = u_idx;
                u_idx++;
            } else {
                var_to_ubit[v] = -1;
            }
        }

        /* Precompute bit-position lists for each tensor in bucket */
        int t_dim[MAX_TENSORS];
        int t_ubits[MAX_TENSORS][MAX_VARS];
        for (int bi = 0; bi < bcount; bi++) {
            Tensor *t = &tensors[bucket[bi]];
            int pos = 0;
            for (int v = 0; v < cnf->n; v++) {
                if (t->scope & (1u << v)) {
                    t_ubits[bi][pos++] = var_to_ubit[v];
                }
            }
            t_dim[bi] = pos;
        }

        uint32_t *new_data = (uint32_t *)calloc(chi, sizeof(uint32_t));
        uint32_t total_u = 1u << d_union;
        uint32_t low_mask = (1u << v_ubit) - 1u;

        for (uint32_t u = 0; u < total_u; u++) {
            uint64_t prod = 1u;
            for (int bi = 0; bi < bcount; bi++) {
                uint32_t tidx = 0;
                int dm = t_dim[bi];
                for (int k = 0; k < dm; k++) {
                    tidx |= ((u >> t_ubits[bi][k]) & 1u) << k;
                }
                uint32_t val = tensors[bucket[bi]].data[tidx];
                ops++;
                if (val == 0u) {
                    prod = 0u;
                    break;
                }
                prod = (prod * val) % MOD_P;
            }
            if (prod != 0u) {
                uint32_t out_idx = (u & low_mask) | ((u >> 1) & ~low_mask);
                uint32_t acc = new_data[out_idx] + (uint32_t)prod;
                if (acc >= MOD_P) acc -= MOD_P;
                new_data[out_idx] = acc;
            }
        }

        /* Free bucket tensors */
        for (int bi = 0; bi < bcount; bi++) {
            free(tensors[bucket[bi]].data);
            tensors[bucket[bi]].data = NULL;
        }

        Tensor *nt = &tensors[num_tensors++];
        nt->scope = new_scope;
        nt->dim = d_new;
        nt->data = new_data;
        nt->active = 1;
    }

    uint64_t final_val = 1u;
    for (int i = 0; i < num_tensors; i++) {
        if (tensors[i].active) {
            final_val = (final_val * tensors[i].data[0]) % MOD_P;
            free(tensors[i].data);
            tensors[i].data = NULL;
        }
    }

    *max_chi_out = max_chi;
    *tw_out = max_tw;
    *ops_out = ops;
    return (uint32_t)final_val;
}

static Tensor3SatResult solve_tensor_3sat(const CNF3 *cnf, uint64_t seed) {
    Tensor3SatResult res;
    memset(&res, 0, sizeof(res));
    uint32_t chi1 = 1;
    int tw1 = 0;
    uint64_t ops1 = 0;
    uint32_t z1 = contract_3sat_once(cnf, seed, &chi1, &tw1, &ops1);
    res.max_chi = chi1;
    res.treewidth = tw1;
    res.ops = ops1;
    if (z1 != 0u) {
        res.sat = 1;
        return res;
    }
    /* Second independent GF(p) weight trial if z1 == 0 to rule out mod-p cancellation */
    uint32_t chi2 = 1;
    int tw2 = 0;
    uint64_t ops2 = 0;
    uint32_t z2 = contract_3sat_once(cnf, seed ^ 0x55AA55AA12345678ULL, &chi2, &tw2, &ops2);
    if (chi2 > res.max_chi) res.max_chi = chi2;
    if (tw2 > res.treewidth) res.treewidth = tw2;
    res.ops += ops2;
    res.sat = (z2 != 0u) ? 1 : 0;
    return res;
}

int main(void) {
    const int ns[4] = {15, 18, 21, 24};
    const double ratios[2] = {2.0, 4.26};
    const char *regimes[2] = {"sparse_2.0", "critical_4.26"};
    int instances_per_cfg = 4;

    printf("{\n  \"pillar\": \"pillar2_output_free_isolation_3sat\",\n  \"mod_p\": %u,\n  \"ppsz_base\": 1.307,\n  \"results\": [\n", MOD_P);

    int first = 1;
    for (int ri = 0; ri < 2; ri++) {
        for (int ni = 0; ni < 4; ni++) {
            int n = ns[ni];
            int m = (int)llround(ratios[ri] * (double)n);
            int parity_matches = 0;
            int sat_count = 0;
            double sum_chi = 0.0;
            double sum_tw = 0.0;
            double sum_ops = 0.0;
            double sum_dpll_ops = 0.0;

            for (int inst = 0; inst < instances_per_cfg; inst++) {
                uint64_t seed = 0x20000ULL * (uint64_t)n + 0x1000ULL * (uint64_t)(ri + 1) + (uint64_t)inst + 19ULL;
                CNF3 cnf;
                generate_random_3sat(&cnf, n, m, seed);

                uint64_t dpll_ops = 0;
                int dpll_sat = solve_dpll(&cnf, &dpll_ops);
                Tensor3SatResult tr = solve_tensor_3sat(&cnf, seed ^ 0x9988776655443322ULL);

                if (tr.sat == dpll_sat) parity_matches++;
                if (dpll_sat) sat_count++;
                sum_chi += (double)tr.max_chi;
                sum_tw += (double)tr.treewidth;
                sum_ops += (double)tr.ops;
                sum_dpll_ops += (double)dpll_ops;
            }

            double avg_chi = sum_chi / (double)instances_per_cfg;
            double avg_tw = sum_tw / (double)instances_per_cfg;
            double avg_ops = sum_ops / (double)instances_per_cfg;
            double avg_dpll = sum_dpll_ops / (double)instances_per_cfg;
            double c_exp = log2(avg_ops) / (double)n;
            double b_eff = pow(avg_ops, 1.0 / (double)n);
            double b_dpll = pow(avg_dpll, 1.0 / (double)n);
            double ratio_vs_2n = pow(2.0, (double)n) / avg_ops;

            if (!first) printf(",\n");
            first = 0;
            printf("    {\"regime\": \"%s\", \"m_over_n\": %.2f, \"n\": %d, \"m\": %d, "
                   "\"instances\": %d, \"sat_count\": %d, \"dpll_parity_matches\": %d, "
                   "\"avg_chi\": %.2f, \"avg_treewidth\": %.2f, \"avg_ops\": %.2f, "
                   "\"c_exp\": %.6f, \"b_eff\": %.4f, \"dpll_avg_ops\": %.2f, \"dpll_b_eff\": %.4f, "
                   "\"reduction_ratio_vs_2n\": %.2f}",
                   regimes[ri], ratios[ri], n, m,
                   instances_per_cfg, sat_count, parity_matches,
                   avg_chi, avg_tw, avg_ops,
                   c_exp, b_eff, avg_dpll, b_dpll, ratio_vs_2n);
        }
    }
    printf("\n  ]\n}\n");
    return 0;
}
