/*
 * pillar1_hybrid_ppsz_tensor_3sat.c
 *
 * Hybrid PPSZ + Bounded-Bond-Dimension Tensor-Contraction 3-SAT Solver.
 * Compares exact complete DPLL, bounded-width resolution + PPSZ search,
 * and Hybrid PPSZ -> Min-Fill Boolean Tensor Contraction across
 * n = 16, 20, 24, 28 on general random critical 3-SAT (m/n = 4.26)
 * plus structured_xor_hybrid controls.
 *
 * Strict C99, 7-bit ASCII only.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_VARS 32
#define MAX_CLAUSES 256
#define MAX_CLAUSE_LEN 4
#define MAX_FACTORS 512
#define TW_MAX_DEFAULT 10
#define N_HANDOFF_DEFAULT 10

/* Deterministic SplitMix64 PRNG */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

/* Literal encoding: var in [0, n-1], sign in {0=pos, 1=neg}, lit = 2*var + sign */
static inline int lit_make(int var, int is_neg) { return (var << 1) | (is_neg & 1); }
static inline int lit_var(int lit) { return lit >> 1; }
static inline int lit_neg_flag(int lit) { return lit & 1; }
static inline int lit_not(int lit) { return lit ^ 1; }

typedef struct {
    int n;
    int m;
    int len[MAX_CLAUSES];
    int lits[MAX_CLAUSES][MAX_CLAUSE_LEN];
} CNF;

static void cnf_init(CNF *f, int n) {
    memset(f, 0, sizeof(*f));
    f->n = n;
}

static int cnf_add_clause(CNF *f, const int *lits, int len) {
    if (f->m >= MAX_CLAUSES || len > MAX_CLAUSE_LEN) return -1;
    int tmp[MAX_CLAUSE_LEN];
    int tlen = 0;
    for (int i = 0; i < len; i++) {
        int l = lits[i];
        int dup = 0;
        for (int j = 0; j < tlen; j++) {
            if (tmp[j] == l) { dup = 1; break; }
            if (tmp[j] == lit_not(l)) return 0; /* tautology */
        }
        if (!dup) tmp[tlen++] = l;
    }
    int idx = f->m++;
    f->len[idx] = tlen;
    for (int i = 0; i < tlen; i++) f->lits[idx][i] = tmp[i];
    return 1;
}

static int cnf_verify_assignment(const CNF *f, const int8_t *asgn) {
    for (int i = 0; i < f->m; i++) {
        int sat = 0;
        for (int j = 0; j < f->len[i]; j++) {
            int l = f->lits[i][j];
            int v = lit_var(l);
            if (asgn[v] < 0) return 0;
            int val = asgn[v] ^ lit_neg_flag(l);
            if (val == 1) { sat = 1; break; }
        }
        if (!sat) return 0;
    }
    return 1;
}

/* Generate unplanted general random critical 3-SAT at m/n = 4.26 */
static void gen_random_3sat(CNF *f, int n, int m, uint64_t seed) {
    uint64_t st = seed;
    cnf_init(f, n);
    int safety = 0;
    while (f->m < m && safety < m * 20) {
        safety++;
        int v0 = (int)(splitmix64_next(&st) % (uint64_t)n);
        int v1 = (int)(splitmix64_next(&st) % (uint64_t)n);
        int v2 = (int)(splitmix64_next(&st) % (uint64_t)n);
        if (v0 == v1 || v0 == v2 || v1 == v2) continue;
        uint64_t sbits = splitmix64_next(&st);
        int cl[3];
        cl[0] = lit_make(v0, (int)(sbits & 1ULL));
        cl[1] = lit_make(v1, (int)((sbits >> 1) & 1ULL));
        cl[2] = lit_make(v2, (int)((sbits >> 2) & 1ULL));
        cnf_add_clause(f, cl, 3);
    }
}

/* Generate structured_xor_hybrid control (chain of 3-XOR blocks + random 3-clauses) */
static void gen_structured_xor_hybrid(CNF *f, int n, uint64_t seed, int make_sat) {
    uint64_t st = seed;
    cnf_init(f, n);
    int8_t sol[MAX_VARS];
    for (int i = 0; i < n; i++) sol[i] = (int8_t)(splitmix64_next(&st) & 1ULL);

    /* Add XOR-3 chain encoded as 4 3-CNF clauses per block */
    int n_blocks = (n - 2) / 2;
    if (n_blocks < 2) n_blocks = 2;
    if (n_blocks > 8) n_blocks = 8;
    for (int b = 0; b < n_blocks; b++) {
        int a = (2 * b) % n;
        int c = (2 * b + 1) % n;
        int d = (2 * b + 2) % n;
        int parity = sol[a] ^ sol[c] ^ sol[d];
        if (!make_sat && b == n_blocks - 1) parity ^= 1;
        /* Forbid assignments with x_a ^ x_c ^ x_d != parity */
        for (int mask = 0; mask < 8; mask++) {
            int xa = (mask >> 0) & 1;
            int xc = (mask >> 1) & 1;
            int xd = (mask >> 2) & 1;
            if ((xa ^ xc ^ xd) != parity) {
                int cl[3];
                cl[0] = lit_make(a, xa);
                cl[1] = lit_make(c, xc);
                cl[2] = lit_make(d, xd);
                cnf_add_clause(f, cl, 3);
            }
        }
    }
    /* Sprinkle random 3-clauses consistent with sol */
    int extra = n;
    for (int k = 0; k < extra && f->m < MAX_CLAUSES; k++) {
        int v0 = (int)(splitmix64_next(&st) % (uint64_t)n);
        int v1 = (int)(splitmix64_next(&st) % (uint64_t)n);
        int v2 = (int)(splitmix64_next(&st) % (uint64_t)n);
        if (v0 == v1 || v0 == v2 || v1 == v2) continue;
        uint64_t sbits = splitmix64_next(&st);
        int cl[3];
        cl[0] = lit_make(v0, (int)(sbits & 1ULL));
        cl[1] = lit_make(v1, (int)((sbits >> 1) & 1ULL));
        cl[2] = lit_make(v2, (int)((sbits >> 2) & 1ULL));
        int ok = ((sol[v0] ^ lit_neg_flag(cl[0])) |
                  (sol[v1] ^ lit_neg_flag(cl[1])) |
                  (sol[v2] ^ lit_neg_flag(cl[2])));
        if (!ok) {
            int flip = (int)((sbits >> 3) % 3ULL);
            cl[flip] = lit_not(cl[flip]);
        }
        cnf_add_clause(f, cl, 3);
    }
}

/* ---------------- Exact Complete DPLL ---------------- */

typedef struct {
    uint64_t nodes;
    uint64_t ops;
} SolverStats;

static int dpll_propagate(const CNF *f, int8_t *asgn, int *trail, int *trail_top, SolverStats *st) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i < f->m; i++) {
            st->ops++;
            int sat = 0;
            int unassigned = 0;
            int last_lit = -1;
            for (int j = 0; j < f->len[i]; j++) {
                int l = f->lits[i][j];
                int v = lit_var(l);
                if (asgn[v] < 0) {
                    unassigned++;
                    last_lit = l;
                } else if ((asgn[v] ^ lit_neg_flag(l)) == 1) {
                    sat = 1;
                    break;
                }
            }
            if (sat) continue;
            if (unassigned == 0) return 0;
            if (unassigned == 1) {
                int v = lit_var(last_lit);
                int val = 1 ^ lit_neg_flag(last_lit);
                asgn[v] = (int8_t)val;
                trail[(*trail_top)++] = v;
                changed = 1;
            }
        }
    }
    return 1;
}

static int dpll_rec(const CNF *f, int8_t *asgn, int *trail, int trail_top, SolverStats *st, int8_t *out_sol) {
    st->nodes++;
    int saved_top = trail_top;
    if (!dpll_propagate(f, asgn, trail, &trail_top, st)) {
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 0;
    }
    /* Choose unassigned variable with highest occurrence in unsatisfied clauses */
    int score[MAX_VARS];
    memset(score, 0, sizeof(score));
    int best_v = -1;
    int best_s = -1;
    int all_sat = 1;
    for (int i = 0; i < f->m; i++) {
        int sat = 0;
        int ucnt = 0;
        for (int j = 0; j < f->len[i]; j++) {
            int l = f->lits[i][j];
            int v = lit_var(l);
            if (asgn[v] < 0) ucnt++;
            else if ((asgn[v] ^ lit_neg_flag(l)) == 1) { sat = 1; break; }
        }
        if (!sat) {
            all_sat = 0;
            int w = (ucnt == 2) ? 4 : 1;
            for (int j = 0; j < f->len[i]; j++) {
                int v = lit_var(f->lits[i][j]);
                if (asgn[v] < 0) score[v] += w;
            }
        }
    }
    if (all_sat) {
        for (int v = 0; v < f->n; v++) out_sol[v] = (asgn[v] < 0) ? 0 : asgn[v];
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 1;
    }
    for (int v = 0; v < f->n; v++) {
        if (asgn[v] < 0 && score[v] > best_s) {
            best_s = score[v];
            best_v = v;
        }
    }
    if (best_v < 0) {
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 0;
    }

    for (int val = 0; val <= 1; val++) {
        int branch_top = trail_top;
        asgn[best_v] = (int8_t)val;
        trail[trail_top++] = best_v;
        if (dpll_rec(f, asgn, trail, trail_top, st, out_sol)) {
            while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
            return 1;
        }
        while (trail_top > branch_top) asgn[trail[--trail_top]] = -1;
    }
    while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
    return 0;
}

static int solve_dpll(const CNF *f, SolverStats *st, int8_t *out_sol) {
    memset(st, 0, sizeof(*st));
    int8_t asgn[MAX_VARS];
    int trail[MAX_VARS];
    for (int i = 0; i < MAX_VARS; i++) asgn[i] = -1;
    return dpll_rec(f, asgn, trail, 0, st, out_sol);
}

/* ---------------- Bounded-Width Resolution (w = 3, 4) ---------------- */

static int clause_exists(const CNF *f, const int *lits, int len) {
    for (int i = 0; i < f->m; i++) {
        if (f->len[i] != len) continue;
        int match = 1;
        for (int j = 0; j < len; j++) {
            int found = 0;
            for (int k = 0; k < len; k++) {
                if (f->lits[i][k] == lits[j]) { found = 1; break; }
            }
            if (!found) { match = 0; break; }
        }
        if (match) return 1;
    }
    return 0;
}

/* Derives unit and short clauses of width <= w_max */
static int bounded_resolution(const CNF *in, CNF *out, int w_max, int max_derived, uint64_t *ops) {
    *out = *in;
    int derived = 0;
    int limit = out->m + max_derived;
    if (limit > MAX_CLAUSES) limit = MAX_CLAUSES;

    for (int i = 0; i < out->m && out->m < limit; i++) {
        if (out->len[i] > w_max) continue;
        for (int j = i + 1; j < out->m && out->m < limit; j++) {
            if (out->len[j] > w_max) continue;
            (*ops)++;
            int pivot_cnt = 0;
            int pivot_lit = -1;
            for (int a = 0; a < out->len[i]; a++) {
                for (int b = 0; b < out->len[j]; b++) {
                    if (out->lits[i][a] == lit_not(out->lits[j][b])) {
                        pivot_cnt++;
                        pivot_lit = out->lits[i][a];
                    }
                }
            }
            if (pivot_cnt != 1) continue;
            int res[MAX_CLAUSE_LEN * 2] = {0};
            int rlen = 0;
            int taut = 0;
            for (int a = 0; a < out->len[i]; a++) {
                int l = out->lits[i][a];
                if (l == pivot_lit) continue;
                res[rlen++] = l;
            }
            for (int b = 0; b < out->len[j]; b++) {
                int l = out->lits[j][b];
                if (l == lit_not(pivot_lit)) continue;
                int dup = 0;
                for (int c = 0; c < rlen; c++) {
                    if (res[c] == l) { dup = 1; break; }
                    if (res[c] == lit_not(l)) { taut = 1; break; }
                }
                if (taut) break;
                if (!dup) {
                    if (rlen >= w_max) { taut = 1; break; }
                    res[rlen++] = l;
                }
            }
            if (taut) continue;
            if (rlen == 0) {
                /* Empty clause derived: immediate UNSAT */
                out->len[0] = 0;
                return -1;
            }
            /* Focus on unit and binary resolvents (most informative for PPSZ forcing) */
            if (rlen <= 2 && !clause_exists(out, res, rlen)) {
                cnf_add_clause(out, res, rlen);
                derived++;
            }
        }
    }
    return derived;
}

/* ---------------- Min-Fill Residual Treewidth ---------------- */

static int compute_minfill_tw(int nr, uint32_t adj_in[MAX_VARS], int order[MAX_VARS]) {
    uint32_t adj[MAX_VARS];
    int alive[MAX_VARS];
    for (int i = 0; i < nr; i++) {
        adj[i] = adj_in[i];
        alive[i] = 1;
    }
    int max_deg = 0;
    for (int step = 0; step < nr; step++) {
        int best_v = -1;
        int best_fill = 1000000;
        int best_deg = 1000000;
        for (int v = 0; v < nr; v++) {
            if (!alive[v]) continue;
            int nb[MAX_VARS];
            int deg = 0;
            uint32_t mask = adj[v];
            for (int u = 0; u < nr; u++) {
                if (alive[u] && ((mask >> u) & 1U)) nb[deg++] = u;
            }
            int fill = 0;
            for (int a = 0; a < deg; a++) {
                for (int b = a + 1; b < deg; b++) {
                    if (!((adj[nb[a]] >> nb[b]) & 1U)) fill++;
                }
            }
            if (fill < best_fill || (fill == best_fill && deg < best_deg)) {
                best_fill = fill;
                best_deg = deg;
                best_v = v;
            }
        }
        order[step] = best_v;
        if (best_deg > max_deg) max_deg = best_deg;
        int nb[MAX_VARS];
        int deg = 0;
        uint32_t mask = adj[best_v];
        for (int u = 0; u < nr; u++) {
            if (alive[u] && ((mask >> u) & 1U)) nb[deg++] = u;
        }
        /* Clique-fill neighbors */
        for (int a = 0; a < deg; a++) {
            for (int b = a + 1; b < deg; b++) {
                adj[nb[a]] |= (1U << nb[b]);
                adj[nb[b]] |= (1U << nb[a]);
            }
        }
        alive[best_v] = 0;
    }
    return max_deg;
}

/* Build residual CNF under current partial assignment */
typedef struct {
    int nr;
    int mr;
    int local_to_global[MAX_VARS];
    int len[MAX_CLAUSES];
    int lits[MAX_CLAUSES][MAX_CLAUSE_LEN];
    uint32_t adj[MAX_VARS];
} ResidualCNF;

static int build_residual(const CNF *f, const int8_t *asgn, ResidualCNF *res) {
    memset(res, 0, sizeof(*res));
    int g2l[MAX_VARS];
    for (int v = 0; v < f->n; v++) g2l[v] = -1;

    for (int i = 0; i < f->m; i++) {
        int sat = 0;
        int tmp[MAX_CLAUSE_LEN];
        int tlen = 0;
        for (int j = 0; j < f->len[i]; j++) {
            int l = f->lits[i][j];
            int v = lit_var(l);
            if (asgn[v] >= 0) {
                if ((asgn[v] ^ lit_neg_flag(l)) == 1) { sat = 1; break; }
            } else {
                tmp[tlen++] = l;
            }
        }
        if (sat) continue;
        if (tlen == 0) return -1; /* UNSAT */
        int ci = res->mr++;
        res->len[ci] = tlen;
        for (int j = 0; j < tlen; j++) {
            int v = lit_var(tmp[j]);
            if (g2l[v] < 0) {
                g2l[v] = res->nr;
                res->local_to_global[res->nr] = v;
                res->nr++;
            }
            res->lits[ci][j] = lit_make(g2l[v], lit_neg_flag(tmp[j]));
        }
    }
    for (int i = 0; i < res->mr; i++) {
        for (int a = 0; a < res->len[i]; a++) {
            int va = lit_var(res->lits[i][a]);
            for (int b = a + 1; b < res->len[i]; b++) {
                int vb = lit_var(res->lits[i][b]);
                res->adj[va] |= (1U << vb);
                res->adj[vb] |= (1U << va);
            }
        }
    }
    return 0;
}

/* ---------------- Exact Boolean Tensor Contraction ---------------- */

typedef struct {
    int alive;
    uint32_t scope_mask;
    int k;
    int vars[MAX_VARS];
    uint8_t *tbl; /* size = 1u << k */
} Factor;

typedef struct {
    int elim_var;
    int k;
    int vars[MAX_VARS];
    uint8_t *choice; /* size = 1u << k, stores 0 or 1 witness for elim_var */
} ElimTrace;

static int factor_eval(const Factor *fac, uint32_t full_asgn_bits) {
    uint32_t idx = 0;
    for (int i = 0; i < fac->k; i++) {
        if ((full_asgn_bits >> fac->vars[i]) & 1U) idx |= (1U << i);
    }
    return fac->tbl[idx];
}

/* Returns 1=SAT (fills local_sol), 0=UNSAT, -1=bond-dimension exceeded */
static int tensor_contract_residual(
    const ResidualCNF *res,
    const int order[MAX_VARS],
    int tw_max,
    uint64_t *tc_ops,
    uint64_t *chi_peak,
    int8_t *local_sol
) {
    if (res->nr == 0) return 1;
    if (res->mr == 0) {
        for (int i = 0; i < res->nr; i++) local_sol[i] = 0;
        return 1;
    }

    Factor facs[MAX_FACTORS];
    int nfac = 0;
    memset(facs, 0, sizeof(facs));

    for (int i = 0; i < res->mr; i++) {
        if (nfac >= MAX_FACTORS) return -1;
        Factor *fc = &facs[nfac++];
        fc->alive = 1;
        fc->k = res->len[i];
        fc->scope_mask = 0;
        for (int j = 0; j < fc->k; j++) {
            int v = lit_var(res->lits[i][j]);
            fc->vars[j] = v;
            fc->scope_mask |= (1U << v);
        }
        uint32_t sz = 1U << fc->k;
        fc->tbl = (uint8_t *)malloc(sz);
        if (!fc->tbl) return -1;
        for (uint32_t idx = 0; idx < sz; idx++) {
            int sat = 0;
            for (int j = 0; j < fc->k; j++) {
                int val = (int)((idx >> j) & 1U);
                if ((val ^ lit_neg_flag(res->lits[i][j])) == 1) { sat = 1; break; }
            }
            fc->tbl[idx] = (uint8_t)sat;
        }
        (*tc_ops) += sz;
    }

    ElimTrace trace[MAX_VARS];
    memset(trace, 0, sizeof(trace));
    int ntrace = 0;
    int sat_result = 1;

    for (int step = 0; step < res->nr; step++) {
        int ev = order[step];
        int sel[MAX_FACTORS];
        int nsel = 0;
        uint32_t union_mask = 0;
        for (int i = 0; i < nfac; i++) {
            if (facs[i].alive && ((facs[i].scope_mask >> ev) & 1U)) {
                sel[nsel++] = i;
                union_mask |= facs[i].scope_mask;
            }
        }
        if (nsel == 0) {
            trace[ntrace].elim_var = ev;
            trace[ntrace].k = 0;
            trace[ntrace].choice = (uint8_t *)malloc(1);
            if (trace[ntrace].choice) trace[ntrace].choice[0] = 0;
            ntrace++;
            continue;
        }
        uint32_t rem_mask = union_mask & ~(1U << ev);
        int rem_vars[MAX_VARS];
        int rk = 0;
        for (int v = 0; v < res->nr; v++) {
            if ((rem_mask >> v) & 1U) rem_vars[rk++] = v;
        }
        if (rk > tw_max) {
            sat_result = -1;
            break;
        }
        uint32_t rsz = 1U << rk;
        if ((uint64_t)rsz > *chi_peak) *chi_peak = (uint64_t)rsz;

        uint8_t *new_tbl = (uint8_t *)malloc(rsz);
        uint8_t *choice = (uint8_t *)malloc(rsz);
        if (!new_tbl || !choice) {
            free(new_tbl);
            free(choice);
            sat_result = -1;
            break;
        }

        int any_one = 0;
        for (uint32_t ridx = 0; ridx < rsz; ridx++) {
            uint32_t base_bits = 0;
            for (int j = 0; j < rk; j++) {
                if ((ridx >> j) & 1U) base_bits |= (1U << rem_vars[j]);
            }
            int ok0 = 1;
            for (int s = 0; s < nsel; s++) {
                (*tc_ops)++;
                if (!factor_eval(&facs[sel[s]], base_bits)) { ok0 = 0; break; }
            }
            if (ok0) {
                new_tbl[ridx] = 1;
                choice[ridx] = 0;
                any_one = 1;
                continue;
            }
            uint32_t bits1 = base_bits | (1U << ev);
            int ok1 = 1;
            for (int s = 0; s < nsel; s++) {
                (*tc_ops)++;
                if (!factor_eval(&facs[sel[s]], bits1)) { ok1 = 0; break; }
            }
            if (ok1) {
                new_tbl[ridx] = 1;
                choice[ridx] = 1;
                any_one = 1;
            } else {
                new_tbl[ridx] = 0;
                choice[ridx] = 0;
            }
        }

        for (int s = 0; s < nsel; s++) {
            facs[sel[s]].alive = 0;
            free(facs[sel[s]].tbl);
            facs[sel[s]].tbl = NULL;
        }

        trace[ntrace].elim_var = ev;
        trace[ntrace].k = rk;
        for (int j = 0; j < rk; j++) trace[ntrace].vars[j] = rem_vars[j];
        trace[ntrace].choice = choice;
        ntrace++;

        if (!any_one) {
            free(new_tbl);
            sat_result = 0;
            break;
        }
        if (rk > 0) {
            if (nfac >= MAX_FACTORS) {
                free(new_tbl);
                sat_result = -1;
                break;
            }
            Factor *nf = &facs[nfac++];
            nf->alive = 1;
            nf->scope_mask = rem_mask;
            nf->k = rk;
            for (int j = 0; j < rk; j++) nf->vars[j] = rem_vars[j];
            nf->tbl = new_tbl;
        } else {
            free(new_tbl);
        }
    }

    if (sat_result == 1) {
        for (int v = 0; v < res->nr; v++) local_sol[v] = 0;
        for (int t = ntrace - 1; t >= 0; t--) {
            uint32_t idx = 0;
            for (int j = 0; j < trace[t].k; j++) {
                if (local_sol[trace[t].vars[j]]) idx |= (1U << j);
            }
            local_sol[trace[t].elim_var] = (int8_t)trace[t].choice[idx];
        }
    }

    for (int i = 0; i < nfac; i++) {
        if (facs[i].tbl) free(facs[i].tbl);
    }
    for (int t = 0; t < ntrace; t++) {
        if (trace[t].choice) free(trace[t].choice);
    }
    return sat_result;
}

/* ---------------- Hybrid PPSZ + Tensor Contraction Solver ---------------- */

typedef struct {
    uint64_t ops;
    uint64_t tc_ops;
    uint64_t branch_nodes;
    uint64_t tc_calls;
    uint64_t chi_peak;
    int forced_root;
    int tw_root;
    int n_res_root;
    int tw_max;
    int n_handoff;
} HybridStats;

static int hybrid_rec(
    const CNF *f,
    int8_t *asgn,
    int *trail,
    int trail_top,
    const int *ppsz_order,
    HybridStats *hs,
    int8_t *out_sol,
    int is_root
) {
    hs->branch_nodes++;
    int saved_top = trail_top;
    SolverStats dummy;
    dummy.ops = 0;
    if (!dpll_propagate(f, asgn, trail, &trail_top, &dummy)) {
        hs->ops += dummy.ops;
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 0;
    }
    hs->ops += dummy.ops;

    ResidualCNF res;
    int rc = build_residual(f, asgn, &res);
    if (rc < 0) {
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 0;
    }
    if (res.nr == 0) {
        for (int v = 0; v < f->n; v++) out_sol[v] = (asgn[v] < 0) ? 0 : asgn[v];
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 1;
    }

    int order[MAX_VARS];
    int tw_res = compute_minfill_tw(res.nr, res.adj, order);
    hs->ops += (uint64_t)res.nr * (uint64_t)res.nr;

    if (is_root) {
        hs->forced_root = f->n - res.nr;
        hs->tw_root = tw_res;
        hs->n_res_root = res.nr;
    }

    /* Handoff to exact bounded-bond-dimension tensor contraction */
    if (res.nr <= hs->n_handoff || tw_res <= hs->tw_max) {
        int8_t lsol[MAX_VARS];
        uint64_t tc_ops_local = 0;
        hs->tc_calls++;
        int trc = tensor_contract_residual(&res, order, hs->tw_max, &tc_ops_local, &hs->chi_peak, lsol);
        hs->tc_ops += tc_ops_local;
        hs->ops += tc_ops_local;
        if (trc >= 0) {
            if (trc == 1) {
                for (int v = 0; v < f->n; v++) out_sol[v] = (asgn[v] < 0) ? 0 : asgn[v];
                for (int i = 0; i < res.nr; i++) out_sol[res.local_to_global[i]] = lsol[i];
            }
            while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
            return trc;
        }
    }

    /* Pick next unassigned variable along PPSZ-guided order (prefer highest degree in residual) */
    int pick_v = -1;
    int best_deg = -1;
    for (int i = 0; i < f->n; i++) {
        int v = ppsz_order[i];
        if (asgn[v] >= 0) continue;
        /* Count occurrences in residual */
        int occ = 0;
        for (int c = 0; c < res.mr; c++) {
            for (int j = 0; j < res.len[c]; j++) {
                if (res.local_to_global[lit_var(res.lits[c][j])] == v) occ++;
            }
        }
        if (occ > best_deg) {
            best_deg = occ;
            pick_v = v;
        }
    }
    if (pick_v < 0) {
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 0;
    }

    for (int val = 0; val <= 1; val++) {
        int branch_top = trail_top;
        asgn[pick_v] = (int8_t)val;
        trail[trail_top++] = pick_v;
        if (hybrid_rec(f, asgn, trail, trail_top, ppsz_order, hs, out_sol, 0)) {
            while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
            return 1;
        }
        while (trail_top > branch_top) asgn[trail[--trail_top]] = -1;
    }

    while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
    return 0;
}

static int solve_hybrid_ppsz_tensor(const CNF *f, uint64_t seed, int tw_max, int n_handoff, HybridStats *hs, int8_t *out_sol) {
    memset(hs, 0, sizeof(*hs));
    hs->tw_max = tw_max;
    hs->n_handoff = n_handoff;

    CNF f_res;
    uint64_t res_ops = 0;
    int rrc = bounded_resolution(f, &f_res, 4, 64, &res_ops);
    hs->ops += res_ops;
    if (rrc < 0) {
        hs->forced_root = f->n;
        hs->tw_root = 0;
        hs->n_res_root = 0;
        return 0;
    }

    uint64_t st = seed ^ UINT64_C(0x517cc1b727220a95);
    int order[MAX_VARS];
    for (int i = 0; i < f->n; i++) order[i] = i;
    for (int i = f->n - 1; i > 0; i--) {
        int j = (int)(splitmix64_next(&st) % (uint64_t)(i + 1));
        int t = order[i]; order[i] = order[j]; order[j] = t;
    }

    int8_t asgn[MAX_VARS];
    int trail[MAX_VARS];
    for (int i = 0; i < MAX_VARS; i++) asgn[i] = -1;
    return hybrid_rec(&f_res, asgn, trail, 0, order, hs, out_sol, 1);
}

/* Standalone PPSZ random-order complete solver (w=3,4 resolution + random order branching, no tensor handoff) */
static int ppsz_rec(const CNF *f, int8_t *asgn, int *trail, int trail_top, const int *order, int ord_pos, SolverStats *st, int8_t *out_sol) {
    st->nodes++;
    int saved_top = trail_top;
    if (!dpll_propagate(f, asgn, trail, &trail_top, st)) {
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 0;
    }
    while (ord_pos < f->n && asgn[order[ord_pos]] >= 0) ord_pos++;
    if (ord_pos >= f->n) {
        for (int v = 0; v < f->n; v++) out_sol[v] = (asgn[v] < 0) ? 0 : asgn[v];
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 1;
    }
    int v = order[ord_pos];
    for (int val = 0; val <= 1; val++) {
        int branch_top = trail_top;
        asgn[v] = (int8_t)val;
        trail[trail_top++] = v;
        if (ppsz_rec(f, asgn, trail, trail_top, order, ord_pos + 1, st, out_sol)) {
            while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
            return 1;
        }
        while (trail_top > branch_top) asgn[trail[--trail_top]] = -1;
    }
    while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
    return 0;
}

static int solve_ppsz_tree(const CNF *f, uint64_t seed, SolverStats *st, int8_t *out_sol) {
    memset(st, 0, sizeof(*st));
    CNF f_res;
    uint64_t res_ops = 0;
    int rrc = bounded_resolution(f, &f_res, 4, 64, &res_ops);
    st->ops += res_ops;
    if (rrc < 0) return 0;

    uint64_t rng = seed ^ UINT64_C(0x517cc1b727220a95);
    int order[MAX_VARS];
    for (int i = 0; i < f->n; i++) order[i] = i;
    for (int i = f->n - 1; i > 0; i--) {
        int j = (int)(splitmix64_next(&rng) % (uint64_t)(i + 1));
        int t = order[i]; order[i] = order[j]; order[j] = t;
    }
    int8_t asgn[MAX_VARS];
    int trail[MAX_VARS];
    for (int i = 0; i < MAX_VARS; i++) asgn[i] = -1;
    return ppsz_rec(&f_res, asgn, trail, 0, order, 0, st, out_sol);
}

int main(void) {
    const int ns[4] = {16, 20, 24, 28};
    const int tw_max = TW_MAX_DEFAULT;
    const int n_handoff = N_HANDOFF_DEFAULT;
    int total_inst = 0;
    int exact_parity = 0;
    int sat_verified = 0;

    printf("{\n");
    printf("  \"pillar\": \"pillar1_hybrid_ppsz_tensor_3sat\",\n");
    printf("  \"tw_max\": %d,\n", tw_max);
    printf("  \"chi_max\": %d,\n", 1 << tw_max);
    printf("  \"n_handoff\": %d,\n", n_handoff);
    printf("  \"ppsz_theoretical_base\": 1.307,\n");
    printf("  \"sizes\": [\n");

    for (int ni = 0; ni < 4; ni++) {
        int n = ns[ni];
        int m = (int)llround(4.26 * (double)n);
        int n_rand = 8;
        int n_xor = 2;

        double sum_f_forced_rand = 0.0, sum_tw_res_rand = 0.0;
        double sum_b_dpll_rand = 0.0, sum_b_ppsz_rand = 0.0, sum_b_hyb_rand = 0.0;
        double sum_ops_dpll_rand = 0.0, sum_ops_ppsz_rand = 0.0, sum_ops_hyb_rand = 0.0;
        double sum_b_hyb_sat = 0.0, sum_b_hyb_unsat = 0.0;
        int cnt_sat_rand = 0, cnt_unsat_rand = 0;

        double sum_f_forced_xor = 0.0, sum_tw_res_xor = 0.0, sum_b_hyb_xor = 0.0, sum_b_dpll_xor = 0.0;
        int size_parity = 0;

        for (int k = 0; k < n_rand + n_xor; k++) {
            CNF f;
            int is_xor = (k >= n_rand);
            uint64_t seed = UINT64_C(0xA11CE42600000000) ^ ((uint64_t)n << 16) ^ (uint64_t)(k + 1);
            if (!is_xor) {
                gen_random_3sat(&f, n, m, seed);
            } else {
                gen_structured_xor_hybrid(&f, n, seed, (k % 2 == 0));
            }

            SolverStats dpll_st, ppsz_st;
            HybridStats hyb_st;
            int8_t sol_dpll[MAX_VARS], sol_ppsz[MAX_VARS], sol_hyb[MAX_VARS];

            int r_dpll = solve_dpll(&f, &dpll_st, sol_dpll);
            int r_ppsz = solve_ppsz_tree(&f, seed, &ppsz_st, sol_ppsz);
            int r_hyb = solve_hybrid_ppsz_tensor(&f, seed, tw_max, n_handoff, &hyb_st, sol_hyb);

            int ok = (r_dpll == r_ppsz) && (r_dpll == r_hyb);
            if (r_dpll == 1) {
                if (!cnf_verify_assignment(&f, sol_dpll)) ok = 0;
                if (!cnf_verify_assignment(&f, sol_ppsz)) ok = 0;
                if (!cnf_verify_assignment(&f, sol_hyb)) ok = 0;
                if (ok) sat_verified++;
            }
            total_inst++;
            if (ok) { exact_parity++; size_parity++; }

            double b_dpll = pow((double)(dpll_st.ops > 0 ? dpll_st.ops : 1), 1.0 / (double)n);
            double b_ppsz = pow((double)(ppsz_st.ops > 0 ? ppsz_st.ops : 1), 1.0 / (double)n);
            double b_hyb = pow((double)(hyb_st.ops > 0 ? hyb_st.ops : 1), 1.0 / (double)n);
            double f_forced = (double)hyb_st.forced_root / (double)n;

            if (!is_xor) {
                sum_f_forced_rand += f_forced;
                sum_tw_res_rand += (double)hyb_st.tw_root;
                sum_b_dpll_rand += b_dpll;
                sum_b_ppsz_rand += b_ppsz;
                sum_b_hyb_rand += b_hyb;
                sum_ops_dpll_rand += (double)dpll_st.ops;
                sum_ops_ppsz_rand += (double)ppsz_st.ops;
                sum_ops_hyb_rand += (double)hyb_st.ops;
                if (r_dpll == 1) { sum_b_hyb_sat += b_hyb; cnt_sat_rand++; }
                else { sum_b_hyb_unsat += b_hyb; cnt_unsat_rand++; }
            } else {
                sum_f_forced_xor += f_forced;
                sum_tw_res_xor += (double)hyb_st.tw_root;
                sum_b_hyb_xor += b_hyb;
                sum_b_dpll_xor += b_dpll;
            }
        }

        double avg_b_hyb_rand = sum_b_hyb_rand / (double)n_rand;
        double avg_b_ppsz_rand = sum_b_ppsz_rand / (double)n_rand;
        double avg_b_dpll_rand = sum_b_dpll_rand / (double)n_rand;
        double avg_f_forced_rand = sum_f_forced_rand / (double)n_rand;
        double avg_tw_res_rand = sum_tw_res_rand / (double)n_rand;
        double avg_b_hyb_sat = cnt_sat_rand > 0 ? (sum_b_hyb_sat / (double)cnt_sat_rand) : 0.0;
        double avg_b_hyb_unsat = cnt_unsat_rand > 0 ? (sum_b_hyb_unsat / (double)cnt_unsat_rand) : 0.0;

        printf("    {\n");
        printf("      \"n\": %d, \"m\": %d, \"density\": %.4f,\n", n, m, (double)m / (double)n);
        printf("      \"instances_total\": %d, \"exact_parity\": %d,\n", n_rand + n_xor, size_parity);
        printf("      \"random_critical_sat_count\": %d, \"random_critical_unsat_count\": %d,\n", cnt_sat_rand, cnt_unsat_rand);
        printf("      \"random_f_forced_mean\": %.4f,\n", avg_f_forced_rand);
        printf("      \"random_tw_res_mean\": %.3f,\n", avg_tw_res_rand);
        printf("      \"random_dpll_ops_mean\": %.1f, \"random_dpll_b_eff\": %.4f,\n", sum_ops_dpll_rand / (double)n_rand, avg_b_dpll_rand);
        printf("      \"random_ppsz_ops_mean\": %.1f, \"random_ppsz_b_eff\": %.4f,\n", sum_ops_ppsz_rand / (double)n_rand, avg_b_ppsz_rand);
        printf("      \"random_hybrid_ops_mean\": %.1f, \"random_hybrid_b_eff\": %.4f,\n", sum_ops_hyb_rand / (double)n_rand, avg_b_hyb_rand);
        printf("      \"random_hybrid_sat_b_eff\": %.4f, \"random_hybrid_unsat_b_eff\": %.4f,\n", avg_b_hyb_sat, avg_b_hyb_unsat);
        printf("      \"random_breaks_1307\": %s,\n", avg_b_hyb_rand < 1.307 ? "true" : "false");
        printf("      \"xor_hybrid_f_forced_mean\": %.4f,\n", sum_f_forced_xor / (double)n_xor);
        printf("      \"xor_hybrid_tw_res_mean\": %.3f,\n", sum_tw_res_xor / (double)n_xor);
        printf("      \"xor_hybrid_dpll_b_eff\": %.4f,\n", sum_b_dpll_xor / (double)n_xor);
        printf("      \"xor_hybrid_b_eff\": %.4f\n", sum_b_hyb_xor / (double)n_xor);
        printf("    }%s\n", (ni < 3) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"total_instances\": %d,\n", total_inst);
    printf("  \"exact_parity_total\": %d,\n", exact_parity);
    printf("  \"sat_witnesses_verified\": %d\n", sat_verified);
    printf("}\n");
    return (exact_parity == total_inst) ? 0 : 1;
}
