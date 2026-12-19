/*
 * pillar2_backbone_implication_tensor_3sat.c
 *
 * Clause-Backbone Implication-Graph (BIG) Compression via Tarjan SCC
 * + Critical-Clause Density Audit + Exact Boolean Tensor-Core Solver.
 *
 * Compares exact BIG SCC collapse + tensor contraction against complete DPLL
 * across n = 16, 20, 24, 28 on general random critical 3-SAT (m/n = 4.26)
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
#define MAX_LITS (2 * MAX_VARS)
#define MAX_CLAUSES 256
#define MAX_CLAUSE_LEN 4
#define MAX_FACTORS 512
#define TW_MAX_DEFAULT 10

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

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
            if (tmp[j] == lit_not(l)) return 0;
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
            if ((asgn[v] ^ lit_neg_flag(l)) == 1) { sat = 1; break; }
        }
        if (!sat) return 0;
    }
    return 1;
}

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

static void gen_structured_xor_hybrid(CNF *f, int n, uint64_t seed, int make_sat) {
    uint64_t st = seed;
    cnf_init(f, n);
    int8_t sol[MAX_VARS];
    for (int i = 0; i < n; i++) sol[i] = (int8_t)(splitmix64_next(&st) & 1ULL);

    int n_blocks = (n - 2) / 2;
    if (n_blocks < 2) n_blocks = 2;
    if (n_blocks > 8) n_blocks = 8;
    for (int b = 0; b < n_blocks; b++) {
        int a = (2 * b) % n;
        int c = (2 * b + 1) % n;
        int d = (2 * b + 2) % n;
        int parity = sol[a] ^ sol[c] ^ sol[d];
        if (!make_sat && b == n_blocks - 1) parity ^= 1;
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

/* ---------------- DPLL Reference ---------------- */

static int dpll_propagate(const CNF *f, int8_t *asgn, int *trail, int *trail_top, uint64_t *ops) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i < f->m; i++) {
            (*ops)++;
            int sat = 0, ucnt = 0, last_lit = -1;
            for (int j = 0; j < f->len[i]; j++) {
                int l = f->lits[i][j];
                int v = lit_var(l);
                if (asgn[v] < 0) { ucnt++; last_lit = l; }
                else if ((asgn[v] ^ lit_neg_flag(l)) == 1) { sat = 1; break; }
            }
            if (sat) continue;
            if (ucnt == 0) return 0;
            if (ucnt == 1) {
                int v = lit_var(last_lit);
                asgn[v] = (int8_t)(1 ^ lit_neg_flag(last_lit));
                trail[(*trail_top)++] = v;
                changed = 1;
            }
        }
    }
    return 1;
}

static int dpll_rec(const CNF *f, int8_t *asgn, int *trail, int trail_top, uint64_t *ops, int8_t *out_sol) {
    int saved_top = trail_top;
    if (!dpll_propagate(f, asgn, trail, &trail_top, ops)) {
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 0;
    }
    int score[MAX_VARS];
    memset(score, 0, sizeof(score));
    int all_sat = 1;
    for (int i = 0; i < f->m; i++) {
        int sat = 0, ucnt = 0;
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
    int best_v = -1, best_s = -1;
    for (int v = 0; v < f->n; v++) {
        if (asgn[v] < 0 && score[v] > best_s) { best_s = score[v]; best_v = v; }
    }
    if (best_v < 0) {
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 0;
    }
    for (int val = 0; val <= 1; val++) {
        int btop = trail_top;
        asgn[best_v] = (int8_t)val;
        trail[trail_top++] = best_v;
        if (dpll_rec(f, asgn, trail, trail_top, ops, out_sol)) {
            while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
            return 1;
        }
        while (trail_top > btop) asgn[trail[--trail_top]] = -1;
    }
    while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
    return 0;
}

static int solve_dpll(const CNF *f, uint64_t *ops, int8_t *out_sol) {
    *ops = 0;
    int8_t asgn[MAX_VARS];
    int trail[MAX_VARS];
    for (int i = 0; i < MAX_VARS; i++) asgn[i] = -1;
    return dpll_rec(f, asgn, trail, 0, ops, out_sol);
}

/* ---------------- Tarjan SCC on Binary Implication Graph (BIG) ---------------- */

typedef struct {
    int n_lits;
    uint64_t adj[MAX_LITS]; /* bitmask of outgoing implications */
    int index_cnt;
    int idx[MAX_LITS];
    int low[MAX_LITS];
    int on_stack[MAX_LITS];
    int stack[MAX_LITS];
    int sp;
    int scc_id[MAX_LITS];
    int n_scc;
} BIG;

static void tarjan_dfs(BIG *g, int u) {
    g->idx[u] = g->low[u] = g->index_cnt++;
    g->stack[g->sp++] = u;
    g->on_stack[u] = 1;
    uint64_t mask = g->adj[u];
    for (int v = 0; v < g->n_lits; v++) {
        if (!((mask >> v) & 1ULL)) continue;
        if (g->idx[v] < 0) {
            tarjan_dfs(g, v);
            if (g->low[v] < g->low[u]) g->low[u] = g->low[v];
        } else if (g->on_stack[v]) {
            if (g->idx[v] < g->low[u]) g->low[u] = g->idx[v];
        }
    }
    if (g->low[u] == g->idx[u]) {
        int cid = g->n_scc++;
        while (1) {
            int w = g->stack[--g->sp];
            g->on_stack[w] = 0;
            g->scc_id[w] = cid;
            if (w == u) break;
        }
    }
}

static void big_run_tarjan(BIG *g) {
    g->index_cnt = 0;
    g->sp = 0;
    g->n_scc = 0;
    for (int i = 0; i < g->n_lits; i++) {
        g->idx[i] = -1;
        g->low[i] = -1;
        g->on_stack[i] = 0;
        g->scc_id[i] = -1;
    }
    for (int i = 0; i < g->n_lits; i++) {
        if (g->idx[i] < 0) tarjan_dfs(g, i);
    }
}

/* Compute transitive closure on BIG (n_lits <= 64, single uint64_t bitmask!) */
static void big_transitive_closure(BIG *g, uint64_t *ops) {
    for (int k = 0; k < g->n_lits; k++) {
        for (int i = 0; i < g->n_lits; i++) {
            (*ops)++;
            if ((g->adj[i] >> k) & 1ULL) {
                g->adj[i] |= g->adj[k];
            }
        }
    }
}

/*
 * Extract backbone (forced variables + equivalent literal chains via Tarjan SCC).
 * rep_lit[l] maps each literal to its canonical representative literal.
 * fixed_asgn[v] is -1 if free, 0 or 1 if forced.
 * Returns 0 on UNSAT, 1 on consistent compression.
 */
typedef struct {
    int forced_count;
    int equiv_count;
    int n_res;
    int m_res;
    int n_binary_derived;
    int tw_res;
    uint64_t ops;
    uint64_t tc_ops;
    uint64_t branch_nodes;
} BIGStats;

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

static int compress_with_big_scc(
    const CNF *in,
    CNF *out,
    int8_t fixed_asgn[MAX_VARS],
    int rep_lit[MAX_LITS],
    BIGStats *bs
) {
    CNF work = *in;
    for (int v = 0; v < in->n; v++) fixed_asgn[v] = -1;
    for (int l = 0; l < 2 * in->n; l++) rep_lit[l] = l;

    /* 1. Bounded-width resolution w=3 to expose binary implications & units */
    int limit = work.m + 48;
    if (limit > MAX_CLAUSES) limit = MAX_CLAUSES;
    for (int i = 0; i < work.m && work.m < limit; i++) {
        if (work.len[i] > 3) continue;
        for (int j = i + 1; j < work.m && work.m < limit; j++) {
            if (work.len[j] > 3) continue;
            bs->ops++;
            int pcnt = 0, plit = -1;
            for (int a = 0; a < work.len[i]; a++) {
                for (int b = 0; b < work.len[j]; b++) {
                    if (work.lits[i][a] == lit_not(work.lits[j][b])) {
                        pcnt++;
                        plit = work.lits[i][a];
                    }
                }
            }
            if (pcnt != 1) continue;
            int res[MAX_CLAUSE_LEN * 2] = {0};
            int rlen = 0, taut = 0;
            for (int a = 0; a < work.len[i]; a++) {
                int l = work.lits[i][a];
                if (l != plit) res[rlen++] = l;
            }
            for (int b = 0; b < work.len[j]; b++) {
                int l = work.lits[j][b];
                if (l == lit_not(plit)) continue;
                int dup = 0;
                for (int c = 0; c < rlen; c++) {
                    if (res[c] == l) { dup = 1; break; }
                    if (res[c] == lit_not(l)) { taut = 1; break; }
                }
                if (taut) break;
                if (!dup) {
                    if (rlen >= 2) { taut = 1; break; }
                    res[rlen++] = l;
                }
            }
            if (taut) continue;
            if (rlen == 0) return 0; /* UNSAT */
            if (!clause_exists(&work, res, rlen)) {
                cnf_add_clause(&work, res, rlen);
                if (rlen == 2) bs->n_binary_derived++;
            }
        }
    }

    /* 2. Build BIG and run Tarjan SCC + reachability fixpoint */
    int changed = 1;
    while (changed) {
        changed = 0;
        BIG g;
        memset(&g, 0, sizeof(g));
        g.n_lits = 2 * in->n;

        /* Simplify work clauses under fixed_asgn and rep_lit */
        CNF simp;
        cnf_init(&simp, in->n);
        for (int i = 0; i < work.m; i++) {
            bs->ops++;
            int sat = 0;
            int tmp[MAX_CLAUSE_LEN];
            int tlen = 0;
            for (int j = 0; j < work.len[i]; j++) {
                int l = rep_lit[work.lits[i][j]];
                int v = lit_var(l);
                if (fixed_asgn[v] >= 0) {
                    if ((fixed_asgn[v] ^ lit_neg_flag(l)) == 1) { sat = 1; break; }
                } else {
                    int dup = 0;
                    for (int k = 0; k < tlen; k++) {
                        if (tmp[k] == l) { dup = 1; break; }
                        if (tmp[k] == lit_not(l)) { sat = 1; break; }
                    }
                    if (sat) break;
                    if (!dup) tmp[tlen++] = l;
                }
            }
            if (sat) continue;
            if (tlen == 0) return 0; /* UNSAT */
            if (tlen == 1) {
                int l = tmp[0];
                int v = lit_var(l);
                int val = 1 ^ lit_neg_flag(l);
                if (fixed_asgn[v] >= 0 && fixed_asgn[v] != val) return 0;
                if (fixed_asgn[v] < 0) {
                    fixed_asgn[v] = (int8_t)val;
                    bs->forced_count++;
                    changed = 1;
                }
                continue;
            }
            if (tlen == 2) {
                int u = tmp[0], w = tmp[1];
                g.adj[lit_not(u)] |= (1ULL << w);
                g.adj[lit_not(w)] |= (1ULL << u);
            }
            cnf_add_clause(&simp, tmp, tlen);
        }
        work = simp;
        if (changed) continue;

        /* Run Tarjan SCC on BIG */
        big_run_tarjan(&g);
        for (int v = 0; v < in->n; v++) {
            if (fixed_asgn[v] >= 0) continue;
            int lp = lit_make(v, 0);
            int ln = lit_make(v, 1);
            if (g.scc_id[lp] == g.scc_id[ln]) return 0; /* UNSAT via SCC contradiction */
        }

        /* Collapse equivalent literals in same SCC */
        for (int l = 0; l < 2 * in->n; l++) {
            int v = lit_var(l);
            if (fixed_asgn[v] >= 0) continue;
            int best = l;
            for (int l2 = 0; l2 < l; l2++) {
                if (fixed_asgn[lit_var(l2)] >= 0) continue;
                if (g.scc_id[l2] == g.scc_id[l]) {
                    best = l2;
                    break;
                }
            }
            if (best < l && rep_lit[l] != rep_lit[best]) {
                int r_new = rep_lit[best];
                int r_old = rep_lit[l];
                if (r_old != r_new) {
                    for (int k = 0; k < 2 * in->n; k++) {
                        if (rep_lit[k] == r_old) rep_lit[k] = r_new;
                        if (rep_lit[k] == lit_not(r_old)) rep_lit[k] = lit_not(r_new);
                    }
                    bs->equiv_count++;
                    changed = 1;
                }
            }
        }

        /* Transitive closure to detect forced backbone literals (x => ~x) */
        big_transitive_closure(&g, &bs->ops);
        for (int v = 0; v < in->n; v++) {
            if (fixed_asgn[v] >= 0) continue;
            int lp = lit_make(v, 0);
            int ln = lit_make(v, 1);
            int pos_to_neg = (int)((g.adj[lp] >> ln) & 1ULL);
            int neg_to_pos = (int)((g.adj[ln] >> lp) & 1ULL);
            if (pos_to_neg && neg_to_pos) return 0;
            if (pos_to_neg) {
                fixed_asgn[v] = 0;
                bs->forced_count++;
                changed = 1;
            } else if (neg_to_pos) {
                fixed_asgn[v] = 1;
                bs->forced_count++;
                changed = 1;
            }
        }
    }

    *out = work;
    /* Count active variables in residual core */
    int used[MAX_VARS];
    memset(used, 0, sizeof(used));
    for (int i = 0; i < out->m; i++) {
        for (int j = 0; j < out->len[i]; j++) {
            used[lit_var(out->lits[i][j])] = 1;
        }
    }
    int nr = 0;
    for (int v = 0; v < in->n; v++) {
        if (used[v] && fixed_asgn[v] < 0) nr++;
    }
    bs->n_res = nr;
    bs->m_res = out->m;
    return 1;
}

/* ---------------- Min-Fill TW & Exact Boolean Tensor Contraction ---------------- */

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
        int sat = 0, tlen = 0, tmp[MAX_CLAUSE_LEN];
        for (int j = 0; j < f->len[i]; j++) {
            int l = f->lits[i][j];
            int v = lit_var(l);
            if (asgn[v] >= 0) {
                if ((asgn[v] ^ lit_neg_flag(l)) == 1) { sat = 1; break; }
            } else tmp[tlen++] = l;
        }
        if (sat) continue;
        if (tlen == 0) return -1;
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

static int compute_minfill_tw(int nr, uint32_t adj_in[MAX_VARS], int order[MAX_VARS]) {
    uint32_t adj[MAX_VARS];
    int alive[MAX_VARS];
    for (int i = 0; i < nr; i++) { adj[i] = adj_in[i]; alive[i] = 1; }
    int max_deg = 0;
    for (int step = 0; step < nr; step++) {
        int best_v = -1, best_fill = 1000000, best_deg = 1000000;
        for (int v = 0; v < nr; v++) {
            if (!alive[v]) continue;
            int nb[MAX_VARS], deg = 0;
            for (int u = 0; u < nr; u++) {
                if (alive[u] && ((adj[v] >> u) & 1U)) nb[deg++] = u;
            }
            int fill = 0;
            for (int a = 0; a < deg; a++)
                for (int b = a + 1; b < deg; b++)
                    if (!((adj[nb[a]] >> nb[b]) & 1U)) fill++;
            if (fill < best_fill || (fill == best_fill && deg < best_deg)) {
                best_fill = fill; best_deg = deg; best_v = v;
            }
        }
        order[step] = best_v;
        if (best_deg > max_deg) max_deg = best_deg;
        int nb[MAX_VARS], deg = 0;
        for (int u = 0; u < nr; u++)
            if (alive[u] && ((adj[best_v] >> u) & 1U)) nb[deg++] = u;
        for (int a = 0; a < deg; a++)
            for (int b = a + 1; b < deg; b++) {
                adj[nb[a]] |= (1U << nb[b]);
                adj[nb[b]] |= (1U << nb[a]);
            }
        alive[best_v] = 0;
    }
    return max_deg;
}

typedef struct {
    int alive;
    uint32_t scope_mask;
    int k;
    int vars[MAX_VARS];
    uint8_t *tbl;
} Factor;

typedef struct {
    int elim_var;
    int k;
    int vars[MAX_VARS];
    uint8_t *choice;
} ElimTrace;

static int factor_eval(const Factor *fac, uint32_t bits) {
    uint32_t idx = 0;
    for (int i = 0; i < fac->k; i++)
        if ((bits >> fac->vars[i]) & 1U) idx |= (1U << i);
    return fac->tbl[idx];
}

static int tensor_contract_residual(
    const ResidualCNF *res, const int order[MAX_VARS], int tw_max,
    uint64_t *tc_ops, int8_t *local_sol
) {
    if (res->nr == 0) return 1;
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
            for (int j = 0; j < fc->k; j++)
                if ((((idx >> j) & 1U) ^ (uint32_t)lit_neg_flag(res->lits[i][j])) == 1U) { sat = 1; break; }
            fc->tbl[idx] = (uint8_t)sat;
        }
        (*tc_ops) += sz;
    }

    ElimTrace trace[MAX_VARS];
    memset(trace, 0, sizeof(trace));
    int ntrace = 0, sat_result = 1;

    for (int step = 0; step < res->nr; step++) {
        int ev = order[step];
        int sel[MAX_FACTORS], nsel = 0;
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
        int rem_vars[MAX_VARS], rk = 0;
        for (int v = 0; v < res->nr; v++)
            if ((rem_mask >> v) & 1U) rem_vars[rk++] = v;
        if (rk > tw_max) { sat_result = -1; break; }
        uint32_t rsz = 1U << rk;
        uint8_t *new_tbl = (uint8_t *)malloc(rsz);
        uint8_t *choice = (uint8_t *)malloc(rsz);
        if (!new_tbl || !choice) { free(new_tbl); free(choice); sat_result = -1; break; }

        int any_one = 0;
        for (uint32_t ridx = 0; ridx < rsz; ridx++) {
            uint32_t base = 0;
            for (int j = 0; j < rk; j++)
                if ((ridx >> j) & 1U) base |= (1U << rem_vars[j]);
            int ok0 = 1;
            for (int s = 0; s < nsel; s++) {
                (*tc_ops)++;
                if (!factor_eval(&facs[sel[s]], base)) { ok0 = 0; break; }
            }
            if (ok0) { new_tbl[ridx] = 1; choice[ridx] = 0; any_one = 1; continue; }
            uint32_t b1 = base | (1U << ev);
            int ok1 = 1;
            for (int s = 0; s < nsel; s++) {
                (*tc_ops)++;
                if (!factor_eval(&facs[sel[s]], b1)) { ok1 = 0; break; }
            }
            if (ok1) { new_tbl[ridx] = 1; choice[ridx] = 1; any_one = 1; }
            else { new_tbl[ridx] = 0; choice[ridx] = 0; }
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
        if (!any_one) { free(new_tbl); sat_result = 0; break; }
        if (rk > 0) {
            if (nfac >= MAX_FACTORS) { free(new_tbl); sat_result = -1; break; }
            Factor *nf = &facs[nfac++];
            nf->alive = 1;
            nf->scope_mask = rem_mask;
            nf->k = rk;
            for (int j = 0; j < rk; j++) nf->vars[j] = rem_vars[j];
            nf->tbl = new_tbl;
        } else free(new_tbl);
    }

    if (sat_result == 1) {
        for (int v = 0; v < res->nr; v++) local_sol[v] = 0;
        for (int t = ntrace - 1; t >= 0; t--) {
            uint32_t idx = 0;
            for (int j = 0; j < trace[t].k; j++)
                if (local_sol[trace[t].vars[j]]) idx |= (1U << j);
            local_sol[trace[t].elim_var] = (int8_t)trace[t].choice[idx];
        }
    }
    for (int i = 0; i < nfac; i++) if (facs[i].tbl) free(facs[i].tbl);
    for (int t = 0; t < ntrace; t++) if (trace[t].choice) free(trace[t].choice);
    return sat_result;
}

static int solve_core_rec(const CNF *f, int8_t *asgn, int *trail, int trail_top, int tw_max, BIGStats *bs, int8_t *out_sol) {
    bs->branch_nodes++;
    int saved_top = trail_top;
    if (!dpll_propagate(f, asgn, trail, &trail_top, &bs->ops)) {
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 0;
    }
    ResidualCNF res;
    if (build_residual(f, asgn, &res) < 0) {
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 0;
    }
    if (res.nr == 0) {
        for (int v = 0; v < f->n; v++) out_sol[v] = (asgn[v] < 0) ? 0 : asgn[v];
        while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
        return 1;
    }
    int order[MAX_VARS];
    int tw = compute_minfill_tw(res.nr, res.adj, order);
    bs->ops += (uint64_t)res.nr * (uint64_t)res.nr;
    if (res.nr <= 10 || tw <= tw_max) {
        int8_t lsol[MAX_VARS];
        uint64_t tc_local = 0;
        int trc = tensor_contract_residual(&res, order, tw_max, &tc_local, lsol);
        bs->tc_ops += tc_local;
        bs->ops += tc_local;
        if (trc >= 0) {
            if (trc == 1) {
                for (int v = 0; v < f->n; v++) out_sol[v] = (asgn[v] < 0) ? 0 : asgn[v];
                for (int i = 0; i < res.nr; i++) out_sol[res.local_to_global[i]] = lsol[i];
            }
            while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
            return trc;
        }
    }
    /* Pick highest-degree variable in residual core */
    int pick_v = res.local_to_global[0], best_deg = -1;
    for (int i = 0; i < res.nr; i++) {
        int deg = 0;
        for (int j = 0; j < res.nr; j++) if ((res.adj[i] >> j) & 1U) deg++;
        if (deg > best_deg) { best_deg = deg; pick_v = res.local_to_global[i]; }
    }
    for (int val = 0; val <= 1; val++) {
        int btop = trail_top;
        asgn[pick_v] = (int8_t)val;
        trail[trail_top++] = pick_v;
        if (solve_core_rec(f, asgn, trail, trail_top, tw_max, bs, out_sol)) {
            while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
            return 1;
        }
        while (trail_top > btop) asgn[trail[--trail_top]] = -1;
    }
    while (trail_top > saved_top) asgn[trail[--trail_top]] = -1;
    return 0;
}

static int solve_big_scc_tensor(const CNF *f, int tw_max, BIGStats *bs, int8_t *out_sol) {
    memset(bs, 0, sizeof(*bs));
    CNF comp;
    int8_t fixed_asgn[MAX_VARS];
    int rep_lit[MAX_LITS];
    int ok = compress_with_big_scc(f, &comp, fixed_asgn, rep_lit, bs);
    if (!ok) return 0;

    ResidualCNF root_res;
    if (build_residual(&comp, fixed_asgn, &root_res) < 0) return 0;
    int order[MAX_VARS];
    bs->tw_res = (root_res.nr > 0) ? compute_minfill_tw(root_res.nr, root_res.adj, order) : 0;
    bs->n_res = root_res.nr;
    bs->m_res = root_res.mr;

    int8_t asgn[MAX_VARS];
    int trail[MAX_VARS];
    for (int v = 0; v < f->n; v++) asgn[v] = fixed_asgn[v];
    int8_t core_sol[MAX_VARS];
    memset(core_sol, 0, sizeof(core_sol));
    int sat = solve_core_rec(&comp, asgn, trail, 0, tw_max, bs, core_sol);
    if (!sat) return 0;

    /* Reconstruct original variable assignment via rep_lit mapping */
    for (int v = 0; v < f->n; v++) {
        if (fixed_asgn[v] >= 0) {
            out_sol[v] = fixed_asgn[v];
        } else {
            int rl = rep_lit[lit_make(v, 0)];
            int rv = lit_var(rl);
            out_sol[v] = (int8_t)(core_sol[rv] ^ lit_neg_flag(rl));
        }
    }
    return 1;
}

int main(void) {
    const int ns[4] = {16, 20, 24, 28};
    const int tw_max = TW_MAX_DEFAULT;
    int total_inst = 0, exact_parity = 0, sat_verified = 0;

    printf("{\n");
    printf("  \"pillar\": \"pillar2_backbone_implication_tensor_3sat\",\n");
    printf("  \"tw_max\": %d,\n", tw_max);
    printf("  \"ppsz_theoretical_base\": 1.307,\n");
    printf("  \"sizes\": [\n");

    for (int ni = 0; ni < 4; ni++) {
        int n = ns[ni];
        int m = (int)llround(4.26 * (double)n);
        int n_rand = 8, n_xor = 2;

        double sum_collapse = 0.0, sum_density_res = 0.0, sum_tw = 0.0;
        double sum_forced = 0.0, sum_equiv = 0.0, sum_bin = 0.0;
        double sum_b_big = 0.0, sum_b_dpll = 0.0;
        double sum_ops_big = 0.0, sum_ops_dpll = 0.0;
        double sum_collapse_xor = 0.0, sum_b_big_xor = 0.0;
        int size_parity = 0;

        for (int k = 0; k < n_rand + n_xor; k++) {
            CNF f;
            int is_xor = (k >= n_rand);
            uint64_t seed = UINT64_C(0xA11CE42600000000) ^ ((uint64_t)n << 16) ^ (uint64_t)(k + 1);
            if (!is_xor) gen_random_3sat(&f, n, m, seed);
            else gen_structured_xor_hybrid(&f, n, seed, (k % 2 == 0));

            uint64_t dpll_ops = 0;
            BIGStats bs;
            int8_t sol_dpll[MAX_VARS], sol_big[MAX_VARS];

            int r_dpll = solve_dpll(&f, &dpll_ops, sol_dpll);
            int r_big = solve_big_scc_tensor(&f, tw_max, &bs, sol_big);

            int ok = (r_dpll == r_big);
            if (r_dpll == 1) {
                if (!cnf_verify_assignment(&f, sol_dpll)) ok = 0;
                if (!cnf_verify_assignment(&f, sol_big)) ok = 0;
                if (ok) sat_verified++;
            }
            total_inst++;
            if (ok) { exact_parity++; size_parity++; }

            double collapse = (double)(n - bs.n_res) / (double)n;
            double dens_res = (bs.n_res > 0) ? ((double)bs.m_res / (double)bs.n_res) : 0.0;
            double b_dpll = pow((double)(dpll_ops > 0 ? dpll_ops : 1), 1.0 / (double)n);
            double b_big = pow((double)(bs.ops > 0 ? bs.ops : 1), 1.0 / (double)n);

            if (!is_xor) {
                sum_collapse += collapse;
                sum_density_res += dens_res;
                sum_tw += (double)bs.tw_res;
                sum_forced += (double)bs.forced_count;
                sum_equiv += (double)bs.equiv_count;
                sum_bin += (double)bs.n_binary_derived;
                sum_b_big += b_big;
                sum_b_dpll += b_dpll;
                sum_ops_big += (double)bs.ops;
                sum_ops_dpll += (double)dpll_ops;
            } else {
                sum_collapse_xor += collapse;
                sum_b_big_xor += b_big;
            }
        }

        double avg_b_big = sum_b_big / (double)n_rand;
        printf("    {\n");
        printf("      \"n\": %d, \"m\": %d,\n", n, m);
        printf("      \"instances_total\": %d, \"exact_parity\": %d,\n", n_rand + n_xor, size_parity);
        printf("      \"random_var_collapse_ratio\": %.4f,\n", sum_collapse / (double)n_rand);
        printf("      \"random_residual_clause_density\": %.3f,\n", sum_density_res / (double)n_rand);
        printf("      \"random_tw_compressed_mean\": %.3f,\n", sum_tw / (double)n_rand);
        printf("      \"random_scc_forced_mean\": %.2f,\n", sum_forced / (double)n_rand);
        printf("      \"random_scc_equiv_mean\": %.2f,\n", sum_equiv / (double)n_rand);
        printf("      \"random_binary_derived_mean\": %.2f,\n", sum_bin / (double)n_rand);
        printf("      \"random_dpll_ops_mean\": %.1f, \"random_dpll_b_eff\": %.4f,\n", sum_ops_dpll / (double)n_rand, sum_b_dpll / (double)n_rand);
        printf("      \"random_big_scc_ops_mean\": %.1f, \"random_big_scc_b_eff\": %.4f,\n", sum_ops_big / (double)n_rand, avg_b_big);
        printf("      \"random_breaks_1307\": %s,\n", avg_b_big < 1.307 ? "true" : "false");
        printf("      \"xor_hybrid_var_collapse_ratio\": %.4f,\n", sum_collapse_xor / (double)n_xor);
        printf("      \"xor_hybrid_big_scc_b_eff\": %.4f\n", sum_b_big_xor / (double)n_xor);
        printf("    }%s\n", (ni < 3) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"total_instances\": %d,\n", total_inst);
    printf("  \"exact_parity_total\": %d,\n", exact_parity);
    printf("  \"sat_witnesses_verified\": %d\n", sat_verified);
    printf("}\n");
    return (exact_parity == total_inst) ? 0 : 1;
}
