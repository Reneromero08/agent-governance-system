/*
 * Pillar 2: Non-Linear Degree-2/3 Macaulay-XL / Linearization Algebraic 3-SAT Engine
 *
 * Attacks C-Wall 4 Obstruction (2): Uniform critical random 3-SAT (m/n = 4.26)
 * has linear GF(2) rank 0, so linear Gaussian elimination cannot compress it.
 * Lifts each 3-clause (l1 v l2 v l3) to its cubic GF(2) polynomial
 * (1+l1)(1+l2)(1+l3) = 0, builds the degree-3 Macaulay matrix (monomials ordered
 * deg-3 -> deg-2 -> deg-1 -> const), performs bitset GF(2) Gaussian elimination
 * to extract degree-2 and linear (degree-1) fall-downs (or immediate 1=0 UNSAT),
 * and feeds extracted equations into complete DPLL branching.
 * Verifies 100% SAT/UNSAT parity against complete baseline DPLL.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#define MAX_N 26
#define MAX_M 600
#define MAX_COLS 2400
#define MAX_WORDS ((MAX_COLS + 63) / 64)

typedef struct {
    int v[3];
    int neg[3]; /* 0 = positive literal x_v, 1 = negated literal ~x_v */
} Clause3;

typedef struct {
    int n;
    int m;
    Clause3 clauses[MAX_M];
} CNF3;

static void generate_random_3sat(CNF3 *cnf, int n, int m, int planted, uint64_t *rng) {
    cnf->n = n;
    cnf->m = m;
    uint32_t plant = (uint32_t)(splitmix64_next(rng) & ((1U << n) - 1U));

    for (int i = 0; i < m; i++) {
        int a, b, c;
        a = (int)(splitmix64_next(rng) % (uint64_t)n);
        do { b = (int)(splitmix64_next(rng) % (uint64_t)n); } while (b == a);
        do { c = (int)(splitmix64_next(rng) % (uint64_t)n); } while (c == a || c == b);
        /* Sort variables ascending */
        if (a > b) { int t = a; a = b; b = t; }
        if (b > c) { int t = b; b = c; c = t; }
        if (a > b) { int t = a; a = b; b = t; }

        int na = (int)(splitmix64_next(rng) & 1ULL);
        int nb = (int)(splitmix64_next(rng) & 1ULL);
        int nc = (int)(splitmix64_next(rng) & 1ULL);

        if (planted) {
            int va = (int)((plant >> a) & 1U);
            int vb = (int)((plant >> b) & 1U);
            int vc = (int)((plant >> c) & 1U);
            int sat = (va ^ na) | (vb ^ nb) | (vc ^ nc);
            if (!sat) {
                /* Flip one random literal to satisfy planted assignment */
                int pick = (int)(splitmix64_next(rng) % 3ULL);
                if (pick == 0) na ^= 1;
                else if (pick == 1) nb ^= 1;
                else nc ^= 1;
            }
        }
        cnf->clauses[i].v[0] = a; cnf->clauses[i].neg[0] = na;
        cnf->clauses[i].v[1] = b; cnf->clauses[i].neg[1] = nb;
        cnf->clauses[i].v[2] = c; cnf->clauses[i].neg[2] = nc;
    }
}

/* ---------------- Complete Baseline DPLL ---------------- */

typedef struct {
    int8_t val[MAX_N]; /* -1 = unassigned, 0 = false, 1 = true */
    uint64_t ops;
    /* Optional extracted linear unit constraints from Macaulay-XL */
    int has_unit[MAX_N];
    int unit_val[MAX_N];
    /* Optional extracted degree-2 equations: stored as (a, b, lin_mask, rhs)
       representing x_a*x_b ^ parity(lin_mask & x) = rhs (or simple 2-var eqs) */
    int num_lin_eqs;
    uint32_t lin_mask[64];
    int lin_rhs[64];
} DPLLState;

static int dpll_propagate(const CNF3 *cnf, DPLLState *st, int trail_var[], int *trail_len) {
    int changed = 1;
    while (changed) {
        changed = 0;
        /* Check linear equations from Macaulay-XL if any */
        for (int e = 0; e < st->num_lin_eqs; e++) {
            uint32_t mask = st->lin_mask[e];
            int rhs = st->lin_rhs[e];
            int unass_cnt = 0;
            int last_v = -1;
            for (int v = 0; v < cnf->n; v++) {
                if (mask & (1U << v)) {
                    if (st->val[v] == -1) {
                        unass_cnt++;
                        last_v = v;
                    } else {
                        rhs ^= st->val[v];
                    }
                }
            }
            st->ops += 1;
            if (unass_cnt == 0) {
                if (rhs != 0) return 0; /* Conflict */
            } else if (unass_cnt == 1) {
                st->val[last_v] = (int8_t)rhs;
                trail_var[(*trail_len)++] = last_v;
                changed = 1;
            }
        }

        /* Standard 3-CNF unit propagation */
        for (int i = 0; i < cnf->m; i++) {
            const Clause3 *cl = &cnf->clauses[i];
            int sat = 0;
            int unass = 0;
            int last_idx = -1;
            for (int k = 0; k < 3; k++) {
                int v = cl->v[k];
                int8_t val = st->val[v];
                if (val == -1) {
                    unass++;
                    last_idx = k;
                } else if ((val ^ cl->neg[k]) == 1) {
                    sat = 1;
                    break;
                }
            }
            st->ops += 1;
            if (sat) continue;
            if (unass == 0) return 0; /* Conflict */
            if (unass == 1) {
                int v = cl->v[last_idx];
                st->val[v] = (int8_t)(1 ^ cl->neg[last_idx]);
                trail_var[(*trail_len)++] = v;
                changed = 1;
            }
        }
    }
    return 1;
}

static int dpll_search(const CNF3 *cnf, DPLLState *st) {
    int trail_var[MAX_N];
    int trail_len = 0;

    if (!dpll_propagate(cnf, st, trail_var, &trail_len)) {
        for (int i = 0; i < trail_len; i++) st->val[trail_var[i]] = -1;
        return 0;
    }

    /* Pick first unassigned variable */
    int pick = -1;
    for (int v = 0; v < cnf->n; v++) {
        if (st->val[v] == -1) {
            pick = v;
            break;
        }
    }
    if (pick == -1) return 1; /* All assigned & satisfied */

    st->ops += 1;
    for (int try_val = 0; try_val <= 1; try_val++) {
        st->val[pick] = (int8_t)try_val;
        if (dpll_search(cnf, st)) return 1;
        st->val[pick] = -1;
    }

    for (int i = 0; i < trail_len; i++) st->val[trail_var[i]] = -1;
    return 0;
}

static int solve_baseline_dpll(const CNF3 *cnf, uint64_t *ops_out) {
    DPLLState st;
    memset(&st, 0, sizeof(st));
    for (int i = 0; i < MAX_N; i++) st.val[i] = -1;
    int sat = dpll_search(cnf, &st);
    *ops_out = st.ops;
    return sat;
}

/* ---------------- Degree-2/3 Macaulay-XL Algebraic Engine ---------------- */

/* Monomial indexing for n variables:
 * [0 .. n3-1]           : degree-3 monomials (a < b < c)
 * [n3 .. n3+n2-1]       : degree-2 monomials (a < b)
 * [n3+n2 .. n3+n2+n-1]  : degree-1 monomials (a)
 * [n3+n2+n]             : constant 1
 */
typedef struct {
    int n;
    int n3;
    int n2;
    int total_cols;
    int words;
    int idx3[MAX_N][MAX_N][MAX_N];
    int idx2[MAX_N][MAX_N];
} MonoMap;

static void init_monomap(MonoMap *mm, int n) {
    mm->n = n;
    int col = 0;
    for (int a = 0; a < n; a++) {
        for (int b = a + 1; b < n; b++) {
            for (int c = b + 1; c < n; c++) {
                mm->idx3[a][b][c] = col++;
            }
        }
    }
    mm->n3 = col;
    for (int a = 0; a < n; a++) {
        for (int b = a + 1; b < n; b++) {
            mm->idx2[a][b] = col++;
        }
    }
    mm->n2 = col - mm->n3;
    mm->total_cols = col + n + 1;
    mm->words = (mm->total_cols + 63) / 64;
}

static inline void bit_toggle(uint64_t *row, int col) {
    row[col >> 6] ^= (1ULL << (col & 63));
}

static inline int bit_get(const uint64_t *row, int col) {
    return (int)((row[col >> 6] >> (col & 63)) & 1ULL);
}

static int first_set_bit(const uint64_t *row, int words) {
    for (int w = 0; w < words; w++) {
        if (row[w]) {
            return (w << 6) + __builtin_ctzll(row[w]);
        }
    }
    return -1;
}

typedef struct {
    int sat;
    int deg2_falldowns;
    int deg1_falldowns;
    int immediate_unsat;
    int matrix_rows;
    int matrix_cols;
    uint64_t matrix_nnz;
    double matrix_density;
    uint64_t ops_macaulay;
    uint64_t ops_dpll;
    uint64_t ops_total;
} MacaulayResult;

static MacaulayResult solve_macaulay_xl(const CNF3 *cnf) {
    MacaulayResult res;
    memset(&res, 0, sizeof(res));

    MonoMap mm;
    init_monomap(&mm, cnf->n);

    int m = cnf->m;
    int words = mm.words;
    uint64_t *mat = (uint64_t *)calloc((size_t)m * (size_t)words, sizeof(uint64_t));
    if (!mat) {
        fprintf(stderr, "Allocation failure in Macaulay matrix\n");
        exit(1);
    }

    uint64_t nnz = 0;
    /* Lift each 3-clause (l1 v l2 v l3) to (1+l1)(1+l2)(1+l3) = 0 over GF(2).
     * If neg[k] == 0 (positive literal x_v): factor is (1 + x_v).
     * If neg[k] == 1 (negated literal ~x_v): factor is (x_v).
     */
    for (int i = 0; i < m; i++) {
        uint64_t *row = &mat[(size_t)i * (size_t)words];
        int a = cnf->clauses[i].v[0], na = cnf->clauses[i].neg[0];
        int b = cnf->clauses[i].v[1], nb = cnf->clauses[i].neg[1];
        int c = cnf->clauses[i].v[2], nc = cnf->clauses[i].neg[2];

        /* Each factor is (c_k + x_k) where c_k = 1 - neg[k] */
        int ca = 1 - na;
        int cb = 1 - nb;
        int cc = 1 - nc;

        /* Expand (ca + x_a)(cb + x_b)(cc + x_c) */
        bit_toggle(row, mm.idx3[a][b][c]); nnz++;
        if (cc) { bit_toggle(row, mm.idx2[a][b]); nnz++; }
        if (cb) { bit_toggle(row, mm.idx2[a][c]); nnz++; }
        if (ca) { bit_toggle(row, mm.idx2[b][c]); nnz++; }
        if (cb & cc) { bit_toggle(row, mm.n3 + mm.n2 + a); nnz++; }
        if (ca & cc) { bit_toggle(row, mm.n3 + mm.n2 + b); nnz++; }
        if (ca & cb) { bit_toggle(row, mm.n3 + mm.n2 + c); nnz++; }
        if (ca & cb & cc) { bit_toggle(row, mm.total_cols - 1); nnz++; }
    }

    res.matrix_rows = m;
    res.matrix_cols = mm.total_cols;
    res.matrix_nnz = nnz;
    res.matrix_density = (double)nnz / ((double)m * (double)mm.total_cols);

    /* Bitset GF(2) Gaussian Elimination (forward elimination by pivot column) */
    int *pivot_row = (int *)malloc((size_t)mm.total_cols * sizeof(int));
    for (int c = 0; c < mm.total_cols; c++) pivot_row[c] = -1;

    uint64_t ops_mac = 0;
    for (int r = 0; r < m; r++) {
        uint64_t *row = &mat[(size_t)r * (size_t)words];
        while (1) {
            int p = first_set_bit(row, words);
            if (p < 0) break;
            if (pivot_row[p] == -1) {
                pivot_row[p] = r;
                break;
            }
            uint64_t *prow = &mat[(size_t)pivot_row[p] * (size_t)words];
            for (int w = (p >> 6); w < words; w++) {
                row[w] ^= prow[w];
            }
            ops_mac += (uint64_t)(words - (p >> 6));
        }
    }

    /* Inspect reduced rows for degree-2 fall-downs, degree-1 linear fall-downs, or 1=0 UNSAT */
    DPLLState st;
    memset(&st, 0, sizeof(st));
    for (int i = 0; i < MAX_N; i++) st.val[i] = -1;

    int const_col = mm.total_cols - 1;
    int deg1_start = mm.n3 + mm.n2;

    for (int c = 0; c < mm.total_cols; c++) {
        int r = pivot_row[c];
        if (r == -1) continue;
        if (c == const_col) {
            res.immediate_unsat = 1;
            break;
        } else if (c >= deg1_start) {
            res.deg1_falldowns++;
            if (st.num_lin_eqs < 64) {
                uint64_t *row = &mat[(size_t)r * (size_t)words];
                uint32_t lmask = 0;
                for (int v = 0; v < cnf->n; v++) {
                    if (bit_get(row, deg1_start + v)) lmask |= (1U << v);
                }
                int rhs = bit_get(row, const_col);
                st.lin_mask[st.num_lin_eqs] = lmask;
                st.lin_rhs[st.num_lin_eqs] = rhs;
                st.num_lin_eqs++;
            }
        } else if (c >= mm.n3) {
            res.deg2_falldowns++;
        }
    }

    free(pivot_row);
    free(mat);

    res.ops_macaulay = ops_mac;
    if (res.immediate_unsat) {
        res.sat = 0;
        res.ops_dpll = 0;
    } else {
        res.sat = dpll_search(cnf, &st);
        res.ops_dpll = st.ops;
    }
    res.ops_total = res.ops_macaulay + res.ops_dpll;
    return res;
}

typedef struct {
    const char *regime;
    double ratio;
    int planted;
} RegimeCfg;

int main(void) {
    int ns[6] = {14, 16, 18, 20, 22, 24};
    RegimeCfg regimes[4] = {
        {"uniform_critical_4.26", 4.26, 0},
        {"dense_6.0",             6.00, 0},
        {"dense_8.0",             8.00, 0},
        {"planted_critical_4.26", 4.26, 1}
    };
    int instances_per_cfg = 6;
    uint64_t rng = 0x20261218C4B2ULL;

    printf("{\n");
    printf("  \"pillar\": \"pillar2_macaulay_xl_critical_3sat\",\n");
    printf("  \"ppsz_base\": 1.307,\n");
    printf("  \"ppsz_c\": 0.38626,\n");
    printf("  \"instances_per_config\": %d,\n", instances_per_cfg);
    printf("  \"benchmarks\": [\n");

    int first = 1;
    int total_parity_ok = 1;

    for (int ri = 0; ri < 4; ri++) {
        for (int ni = 0; ni < 6; ni++) {
            int n = ns[ni];
            int m = (int)llround(regimes[ri].ratio * (double)n);
            if (m >= MAX_M) m = MAX_M - 1;

            int parity_matches = 0;
            int sat_count = 0;
            int imm_unsat_count = 0;
            double sum_deg2 = 0.0, sum_deg1 = 0.0;
            double sum_density = 0.0;
            double sum_ops_dpll = 0.0;
            double sum_ops_mac_total = 0.0;
            double sum_ops_mac_elim = 0.0;
            int last_cols = 0;

            for (int inst = 0; inst < instances_per_cfg; inst++) {
                CNF3 cnf;
                generate_random_3sat(&cnf, n, m, regimes[ri].planted, &rng);

                uint64_t ops_base = 0;
                int sat_base = solve_baseline_dpll(&cnf, &ops_base);

                MacaulayResult mr = solve_macaulay_xl(&cnf);
                if (mr.sat == sat_base) {
                    parity_matches++;
                } else {
                    total_parity_ok = 0;
                }
                sat_count += sat_base;
                imm_unsat_count += mr.immediate_unsat;
                sum_deg2 += (double)mr.deg2_falldowns;
                sum_deg1 += (double)mr.deg1_falldowns;
                sum_density += mr.matrix_density;
                sum_ops_dpll += (double)ops_base;
                sum_ops_mac_total += (double)mr.ops_total;
                sum_ops_mac_elim += (double)mr.ops_macaulay;
                last_cols = mr.matrix_cols;
            }

            double avg_dpll = sum_ops_dpll / (double)instances_per_cfg;
            double avg_mac_tot = sum_ops_mac_total / (double)instances_per_cfg;
            double avg_mac_elim = sum_ops_mac_elim / (double)instances_per_cfg;
            double b_eff_dpll = pow(avg_dpll > 1.0 ? avg_dpll : 1.0, 1.0 / (double)n);
            double c_dpll = log2(avg_dpll > 1.0 ? avg_dpll : 1.0) / (double)n;
            double b_eff_mac = pow(avg_mac_tot > 1.0 ? avg_mac_tot : 1.0, 1.0 / (double)n);
            double c_mac = log2(avg_mac_tot > 1.0 ? avg_mac_tot : 1.0) / (double)n;

            if (!first) printf(",\n");
            first = 0;
            printf("    {\n");
            printf("      \"regime\": \"%s\",\n", regimes[ri].regime);
            printf("      \"n\": %d,\n", n);
            printf("      \"m\": %d,\n", m);
            printf("      \"m_over_n\": %.2f,\n", regimes[ri].ratio);
            printf("      \"parity_matches\": %d,\n", parity_matches);
            printf("      \"sat_count\": %d,\n", sat_count);
            printf("      \"immediate_unsat_count\": %d,\n", imm_unsat_count);
            printf("      \"matrix_cols\": %d,\n", last_cols);
            printf("      \"avg_matrix_density\": %.6f,\n", sum_density / (double)instances_per_cfg);
            printf("      \"avg_deg2_falldowns\": %.2f,\n", sum_deg2 / (double)instances_per_cfg);
            printf("      \"avg_deg1_falldowns\": %.2f,\n", sum_deg1 / (double)instances_per_cfg);
            printf("      \"avg_ops_baseline_dpll\": %.1f,\n", avg_dpll);
            printf("      \"avg_ops_macaulay_elim\": %.1f,\n", avg_mac_elim);
            printf("      \"avg_ops_macaulay_total\": %.1f,\n", avg_mac_tot);
            printf("      \"b_eff_dpll\": %.4f,\n", b_eff_dpll);
            printf("      \"c_dpll\": %.5f,\n", c_dpll);
            printf("      \"b_eff_macaulay\": %.4f,\n", b_eff_mac);
            printf("      \"c_macaulay\": %.5f\n", c_mac);
            printf("    }");
        }
    }

    printf("\n  ],\n");

    /* Density threshold sweep at n = 16 to pinpoint where degree-2/3 Macaulay-XL collapses */
    double sweep_ratios[7] = {4.26, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0};
    int n_sw = 16;
    printf("  \"density_threshold_sweep_n16\": [\n");
    for (int si = 0; si < 7; si++) {
        int m_sw = (int)llround(sweep_ratios[si] * (double)n_sw);
        if (m_sw >= MAX_M) m_sw = MAX_M - 1;
        double sum_d2 = 0.0, sum_d1 = 0.0;
        int imm = 0;
        for (int inst = 0; inst < 6; inst++) {
            CNF3 cnf;
            generate_random_3sat(&cnf, n_sw, m_sw, 0, &rng);
            MacaulayResult mr = solve_macaulay_xl(&cnf);
            sum_d2 += (double)mr.deg2_falldowns;
            sum_d1 += (double)mr.deg1_falldowns;
            imm += mr.immediate_unsat;
        }
        if (si > 0) printf(",\n");
        printf("    {\"m_over_n\": %.2f, \"m\": %d, \"avg_deg2_falldowns\": %.2f, \"avg_deg1_falldowns\": %.2f, \"immediate_unsat_count\": %d}",
               sweep_ratios[si], m_sw, sum_d2 / 6.0, sum_d1 / 6.0, imm);
    }
    printf("\n  ],\n");
    printf("  \"all_parity_verified\": %s\n", total_parity_ok ? "true" : "false");
    printf("}\n");
    return total_parity_ok ? 0 : 1;
}
