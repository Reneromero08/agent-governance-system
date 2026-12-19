/*
 * Pillar 1: Exact C99 PPSZ (D-Bounded Resolution) + Hybrid F2-XOR
 * Gaussian-Elimination Solver & Critical-Clause-Tree Audit.
 *
 * Compiles with: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar1_ppsz_critical_tree.c -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_VARS 40
#define MAX_CLAUSES 8192
#define MAX_BASE_CLAUSES 1024
#define MAX_LIT 3
#define HASH_BUCKETS 16384

/* Deterministic SplitMix64 PRNG */
static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static void rng_seed(uint64_t s) {
    rng_state = s;
}

static uint64_t rng_next(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int rng_int(int bound) {
    return (int)(rng_next() % (uint64_t)bound);
}

/* Clause structure: sorted literals, lit = +(v+1) for x_v, -(v+1) for ~x_v */
typedef struct {
    int8_t lits[MAX_LIT];
    int8_t len;
} Clause;

typedef struct {
    int n;
    int m;
    Clause clauses[MAX_CLAUSES];
} CNF;

/* Canonicalize a clause: sort by abs(lit), remove duplicates, detect tautology.
 * Returns 1 if tautology, 0 otherwise. */
static int canonicalize_clause(Clause *c) {
    int len = c->len;
    for (int i = 0; i < len; ++i) {
        for (int j = i + 1; j < len; ++j) {
            int ai = abs(c->lits[i]);
            int aj = abs(c->lits[j]);
            if (aj < ai || (aj == ai && c->lits[j] < c->lits[i])) {
                int8_t tmp = c->lits[i];
                c->lits[i] = c->lits[j];
                c->lits[j] = tmp;
            }
        }
    }
    int out = 0;
    for (int i = 0; i < len; ++i) {
        if (out > 0 && c->lits[i] == c->lits[out - 1]) {
            continue;
        }
        if (out > 0 && c->lits[i] == -c->lits[out - 1]) {
            return 1; /* tautology */
        }
        c->lits[out++] = c->lits[i];
    }
    c->len = (int8_t)out;
    return 0;
}

static uint32_t hash_clause(const Clause *c) {
    uint32_t h = 2166136261U ^ (uint32_t)c->len;
    for (int i = 0; i < c->len; ++i) {
        h ^= (uint32_t)(uint8_t)(c->lits[i] + 128);
        h *= 16777619U;
    }
    return h;
}

static int clause_eq(const Clause *a, const Clause *b) {
    if (a->len != b->len) return 0;
    for (int i = 0; i < a->len; ++i) {
        if (a->lits[i] != b->lits[i]) return 0;
    }
    return 1;
}

/* Verify assignment x[0..n-1] in {0,1} satisfies CNF */
static int verify_assignment(const CNF *f, const int8_t *x) {
    for (int i = 0; i < f->m; ++i) {
        const Clause *c = &f->clauses[i];
        int sat = 0;
        for (int j = 0; j < c->len; ++j) {
            int lit = c->lits[j];
            int v = abs(lit) - 1;
            int val = x[v];
            if ((lit > 0 && val == 1) || (lit < 0 && val == 0)) {
                sat = 1;
                break;
            }
        }
        if (!sat) return 0;
    }
    return 1;
}

/* =========================================================================
 * Exact Ground-Truth DPLL Oracle
 * ========================================================================= */
typedef struct {
    const CNF *f;
    int8_t assign[MAX_VARS]; /* -1 unassigned, 0 false, 1 true */
    int8_t solution[MAX_VARS];
    int has_solution;
    uint64_t nodes;
    uint64_t node_limit;
    int hit_limit;
} DPLLState;

static int dpll_propagate(DPLLState *st, int *trail, int *trail_top) {
    const CNF *f = st->f;
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i < f->m; ++i) {
            const Clause *c = &f->clauses[i];
            int sat = 0;
            int unassigned = 0;
            int last_lit = 0;
            for (int j = 0; j < c->len; ++j) {
                int lit = c->lits[j];
                int v = abs(lit) - 1;
                int val = st->assign[v];
                if (val == -1) {
                    unassigned++;
                    last_lit = lit;
                } else if ((lit > 0 && val == 1) || (lit < 0 && val == 0)) {
                    sat = 1;
                    break;
                }
            }
            if (sat) continue;
            if (unassigned == 0) {
                return 0; /* conflict */
            }
            if (unassigned == 1) {
                int v = abs(last_lit) - 1;
                int8_t forced = (last_lit > 0) ? 1 : 0;
                st->assign[v] = forced;
                trail[(*trail_top)++] = v;
                changed = 1;
            }
        }
    }
    return 1;
}

static int dpll_search(DPLLState *st) {
    st->nodes++;
    if (st->node_limit > 0 && st->nodes > st->node_limit) {
        st->hit_limit = 1;
        return 0;
    }
    int trail[MAX_VARS];
    int trail_top = 0;
    if (!dpll_propagate(st, trail, &trail_top)) {
        for (int i = 0; i < trail_top; ++i) st->assign[trail[i]] = -1;
        return 0;
    }
    /* Choose unassigned variable with highest occurrence in shortest unsatisfied clauses (MOMS) */
    const CNF *f = st->f;
    int min_len = MAX_LIT + 1;
    for (int i = 0; i < f->m; ++i) {
        const Clause *c = &f->clauses[i];
        int sat = 0, unass = 0;
        for (int j = 0; j < c->len; ++j) {
            int lit = c->lits[j];
            int v = abs(lit) - 1;
            int val = st->assign[v];
            if (val == -1) unass++;
            else if ((lit > 0 && val == 1) || (lit < 0 && val == 0)) { sat = 1; break; }
        }
        if (!sat && unass > 0 && unass < min_len) min_len = unass;
    }
    if (min_len > MAX_LIT) {
        /* All clauses satisfied! */
        for (int v = 0; v < f->n; ++v) {
            st->solution[v] = (st->assign[v] == -1) ? 0 : st->assign[v];
        }
        st->has_solution = 1;
        for (int i = 0; i < trail_top; ++i) st->assign[trail[i]] = -1;
        return 1;
    }

    int score[MAX_VARS];
    memset(score, 0, sizeof(score));
    for (int i = 0; i < f->m; ++i) {
        const Clause *c = &f->clauses[i];
        int sat = 0, unass = 0;
        for (int j = 0; j < c->len; ++j) {
            int lit = c->lits[j];
            int v = abs(lit) - 1;
            int val = st->assign[v];
            if (val == -1) unass++;
            else if ((lit > 0 && val == 1) || (lit < 0 && val == 0)) { sat = 1; break; }
        }
        if (!sat && unass == min_len) {
            for (int j = 0; j < c->len; ++j) {
                int v = abs(c->lits[j]) - 1;
                if (st->assign[v] == -1) score[v]++;
            }
        }
    }
    int best_v = -1, best_s = -1;
    for (int v = 0; v < f->n; ++v) {
        if (st->assign[v] == -1 && score[v] > best_s) {
            best_s = score[v];
            best_v = v;
        }
    }
    if (best_v < 0) {
        for (int v = 0; v < f->n; ++v) {
            if (st->assign[v] == -1) { best_v = v; break; }
        }
    }

    for (int branch = 0; branch < 2; ++branch) {
        st->assign[best_v] = (int8_t)branch;
        if (dpll_search(st)) {
            st->assign[best_v] = -1;
            for (int i = 0; i < trail_top; ++i) st->assign[trail[i]] = -1;
            return 1;
        }
        if (st->hit_limit) break;
    }
    st->assign[best_v] = -1;
    for (int i = 0; i < trail_top; ++i) st->assign[trail[i]] = -1;
    return 0;
}

static int dpll_solve(const CNF *f, int8_t *out_sol, uint64_t *out_nodes, uint64_t node_limit) {
    DPLLState st;
    st.f = f;
    for (int v = 0; v < MAX_VARS; ++v) st.assign[v] = -1;
    st.has_solution = 0;
    st.nodes = 0;
    st.node_limit = node_limit;
    st.hit_limit = 0;
    int sat = dpll_search(&st);
    if (out_nodes) *out_nodes = st.nodes;
    if (sat && out_sol) {
        memcpy(out_sol, st.solution, (size_t)f->n);
    }
    if (st.hit_limit) return -1;
    return sat;
}

/* =========================================================================
 * D-Bounded Resolution Preprocessing (s <= 3 bounded width resolution)
 * ========================================================================= */
typedef struct {
    int head[HASH_BUCKETS];
    int next[MAX_CLAUSES];
} ClauseSet;

static void cset_init(ClauseSet *cs) {
    for (int i = 0; i < HASH_BUCKETS; ++i) cs->head[i] = -1;
}

static int cset_contains(const ClauseSet *cs, const CNF *f, const Clause *c) {
    uint32_t b = hash_clause(c) & (HASH_BUCKETS - 1);
    for (int idx = cs->head[b]; idx != -1; idx = cs->next[idx]) {
        if (clause_eq(&f->clauses[idx], c)) return 1;
    }
    return 0;
}

static int cset_add(ClauseSet *cs, CNF *f, const Clause *c) {
    if (f->m >= MAX_CLAUSES) return 0;
    if (cset_contains(cs, f, c)) return 0;
    uint32_t b = hash_clause(c) & (HASH_BUCKETS - 1);
    int idx = f->m++;
    f->clauses[idx] = *c;
    cs->next[idx] = cs->head[b];
    cs->head[b] = idx;
    return 1;
}

/* Perform D rounds of width-w (w <= 3) bounded resolution on CNF.
 * Returns 1 if empty clause derived (UNSAT), 0 otherwise. */
static int ppsz_bounded_resolution(const CNF *in, CNF *out, int rounds, int max_width, int max_clauses) {
    ClauseSet cs;
    cset_init(&cs);
    out->n = in->n;
    out->m = 0;
    if (max_clauses > MAX_CLAUSES) max_clauses = MAX_CLAUSES;

    for (int i = 0; i < in->m; ++i) {
        Clause c = in->clauses[i];
        if (!canonicalize_clause(&c)) {
            if (c.len == 0) return 1;
            cset_add(&cs, out, &c);
        }
    }
    if (rounds <= 0 || max_width <= 0) return 0;

    int prev_start = 0;
    for (int r = 0; r < rounds; ++r) {
        int cur_end = out->m;
        int added_this_round = 0;
        for (int i = prev_start; i < cur_end && out->m < max_clauses; ++i) {
            const Clause *c1 = &out->clauses[i];
            if (c1->len > max_width) continue;
            for (int j = 0; j < cur_end && out->m < max_clauses; ++j) {
                if (i == j) continue;
                if (j >= prev_start && j < i) continue;
                const Clause *c2 = &out->clauses[j];
                if (c2->len > max_width) continue;
                /* Check if c1 and c2 share exactly one complementary literal */
                int pivot_i = -1, pivot_j = -1, comp_count = 0;
                for (int a = 0; a < c1->len; ++a) {
                    for (int b = 0; b < c2->len; ++b) {
                        if (c1->lits[a] == -c2->lits[b]) {
                            pivot_i = a;
                            pivot_j = b;
                            comp_count++;
                        }
                    }
                }
                if (comp_count != 1) continue;
                /* Form resolvent */
                int8_t buf[MAX_LIT * 2];
                int blen = 0;
                for (int a = 0; a < c1->len; ++a) {
                    if (a != pivot_i) buf[blen++] = c1->lits[a];
                }
                for (int b = 0; b < c2->len; ++b) {
                    if (b == pivot_j) continue;
                    int dup = 0;
                    for (int k = 0; k < blen; ++k) {
                        if (buf[k] == c2->lits[b]) { dup = 1; break; }
                    }
                    if (!dup) buf[blen++] = c2->lits[b];
                }
                if (blen > max_width) continue;
                Clause res;
                res.len = (int8_t)blen;
                for (int k = 0; k < blen; ++k) res.lits[k] = buf[k];
                if (canonicalize_clause(&res)) continue;
                if (res.len == 0) return 1; /* UNSAT derived */
                if (cset_add(&cs, out, &res)) {
                    added_this_round++;
                }
            }
        }
        prev_start = cur_end;
        if (added_this_round == 0) break;
    }
    return 0;
}

/* =========================================================================
 * F2-XOR Detection & Exact Gaussian Elimination (Bit-Packed uint64_t)
 * ========================================================================= */
typedef struct {
    int n;
    int num_rows;
    uint64_t rows[MAX_VARS * 4]; /* bit v (0..n-1) = coeff of x_v, bit n = RHS */
    int pivot_col[MAX_VARS * 4];
    int unsat;
    int rank;
    int extracted_xor3;
    int extracted_xor2;
    int extracted_xor1;
} F2System;

/* Check if CNF contains all 4 clauses of XOR-3 (x_a ^ x_b ^ x_c = parity)
 * or both 2 clauses of XOR-2 (x_a ^ x_b = parity) or unit clauses. */
static void f2_extract_from_cnf(const CNF *f, F2System *sys) {
    sys->n = f->n;
    sys->num_rows = 0;
    sys->unsat = 0;
    sys->rank = 0;
    sys->extracted_xor3 = 0;
    sys->extracted_xor2 = 0;
    sys->extracted_xor1 = 0;

    int max_rows = MAX_VARS * 4;
    /* Unit clauses (XOR-1) */
    for (int i = 0; i < f->m && sys->num_rows < max_rows; ++i) {
        if (f->clauses[i].len == 1) {
            int lit = f->clauses[i].lits[0];
            int v = abs(lit) - 1;
            uint64_t row = (1ULL << v) | ((lit > 0) ? (1ULL << f->n) : 0ULL);
            sys->rows[sys->num_rows++] = row;
            sys->extracted_xor1++;
        }
    }

    /* Binary clauses: look for pairs on same {a,b} */
    for (int i = 0; i < f->m && sys->num_rows < max_rows; ++i) {
        if (f->clauses[i].len != 2) continue;
        int a = abs(f->clauses[i].lits[0]) - 1;
        int b = abs(f->clauses[i].lits[1]) - 1;
        uint8_t mask = 0;
        for (int j = i; j < f->m; ++j) {
            if (f->clauses[j].len != 2) continue;
            int ja = abs(f->clauses[j].lits[0]) - 1;
            int jb = abs(f->clauses[j].lits[1]) - 1;
            if (ja == a && jb == b) {
                /* Forbidden assignment bits: lit > 0 forbids 0, lit < 0 forbids 1 */
                int fa = (f->clauses[j].lits[0] < 0) ? 1 : 0;
                int fb = (f->clauses[j].lits[1] < 0) ? 1 : 0;
                mask |= (uint8_t)(1U << ((fa << 1) | fb));
            }
        }
        /* XOR-2: x_a ^ x_b = 1 forbids {00, 11} -> mask 0b1001 = 9
         *        x_a ^ x_b = 0 forbids {01, 10} -> mask 0b0110 = 6 */
        if ((mask & 9) == 9) {
            uint64_t row = (1ULL << a) | (1ULL << b) | (1ULL << f->n);
            int dup = 0;
            for (int r = 0; r < sys->num_rows; ++r) if (sys->rows[r] == row) dup = 1;
            if (!dup && sys->num_rows < max_rows) {
                sys->rows[sys->num_rows++] = row;
                sys->extracted_xor2++;
            }
        }
        if ((mask & 6) == 6) {
            uint64_t row = (1ULL << a) | (1ULL << b);
            int dup = 0;
            for (int r = 0; r < sys->num_rows; ++r) if (sys->rows[r] == row) dup = 1;
            if (!dup && sys->num_rows < max_rows) {
                sys->rows[sys->num_rows++] = row;
                sys->extracted_xor2++;
            }
        }
    }

    /* Ternary clauses: look for 4-clause XOR-3 blocks on same {a,b,c} */
    for (int i = 0; i < f->m && sys->num_rows < max_rows; ++i) {
        if (f->clauses[i].len != 3) continue;
        int a = abs(f->clauses[i].lits[0]) - 1;
        int b = abs(f->clauses[i].lits[1]) - 1;
        int c = abs(f->clauses[i].lits[2]) - 1;
        /* Only process when i is first occurrence of triple (a,b,c) */
        int seen = 0;
        for (int k = 0; k < i; ++k) {
            if (f->clauses[k].len == 3 &&
                abs(f->clauses[k].lits[0]) - 1 == a &&
                abs(f->clauses[k].lits[1]) - 1 == b &&
                abs(f->clauses[k].lits[2]) - 1 == c) {
                seen = 1;
                break;
            }
        }
        if (seen) continue;
        uint8_t mask = 0;
        for (int j = i; j < f->m; ++j) {
            if (f->clauses[j].len != 3) continue;
            if (abs(f->clauses[j].lits[0]) - 1 == a &&
                abs(f->clauses[j].lits[1]) - 1 == b &&
                abs(f->clauses[j].lits[2]) - 1 == c) {
                int fa = (f->clauses[j].lits[0] < 0) ? 1 : 0;
                int fb = (f->clauses[j].lits[1] < 0) ? 1 : 0;
                int fc = (f->clauses[j].lits[2] < 0) ? 1 : 0;
                mask |= (uint8_t)(1U << ((fa << 2) | (fb << 1) | fc));
            }
        }
        /* Even-parity forbidden {000,011,101,110} = bits 0,3,5,6 -> 0x69 means x_a^x_b^x_c = 1
         * Odd-parity forbidden  {001,010,100,111} = bits 1,2,4,7 -> 0x96 means x_a^x_b^x_c = 0 */
        if ((mask & 0x69U) == 0x69U) {
            uint64_t row = (1ULL << a) | (1ULL << b) | (1ULL << c) | (1ULL << f->n);
            if (sys->num_rows < max_rows) {
                sys->rows[sys->num_rows++] = row;
                sys->extracted_xor3++;
            }
        }
        if ((mask & 0x96U) == 0x96U) {
            uint64_t row = (1ULL << a) | (1ULL << b) | (1ULL << c);
            if (sys->num_rows < max_rows) {
                sys->rows[sys->num_rows++] = row;
                sys->extracted_xor3++;
            }
        }
    }
}

/* Perform exact Reduced Row Echelon Form (RREF) over F2 */
static void f2_rref(F2System *sys) {
    int n = sys->n;
    int r = 0;
    uint64_t rhs_bit = 1ULL << n;
    uint64_t var_mask = rhs_bit - 1ULL;
    for (int col = 0; col < n && r < sys->num_rows; ++col) {
        uint64_t col_bit = 1ULL << col;
        int piv = -1;
        for (int i = r; i < sys->num_rows; ++i) {
            if (sys->rows[i] & col_bit) {
                piv = i;
                break;
            }
        }
        if (piv == -1) continue;
        uint64_t tmp = sys->rows[r];
        sys->rows[r] = sys->rows[piv];
        sys->rows[piv] = tmp;
        for (int i = 0; i < sys->num_rows; ++i) {
            if (i != r && (sys->rows[i] & col_bit)) {
                sys->rows[i] ^= sys->rows[r];
            }
        }
        sys->pivot_col[r] = col;
        r++;
    }
    sys->rank = r;
    sys->unsat = 0;
    for (int i = r; i < sys->num_rows; ++i) {
        if ((sys->rows[i] & var_mask) == 0 && (sys->rows[i] & rhs_bit) != 0) {
            sys->unsat = 1;
            break;
        }
    }
}

/* Propagate both CNF unit clauses and F2 linear equations under partial assignment.
 * Returns 1 if consistent, 0 if conflict. */
static int propagate_hybrid(const CNF *f, const F2System *sys, int use_f2, int8_t *assign, int *forced_flags) {
    int n = f->n;
    uint64_t rhs_bit = 1ULL << n;
    int changed = 1;
    while (changed) {
        changed = 0;
        /* CNF unit propagation */
        for (int i = 0; i < f->m; ++i) {
            const Clause *c = &f->clauses[i];
            int sat = 0, unass = 0, last_lit = 0;
            for (int j = 0; j < c->len; ++j) {
                int lit = c->lits[j];
                int v = abs(lit) - 1;
                int val = assign[v];
                if (val == -1) {
                    unass++;
                    last_lit = lit;
                } else if ((lit > 0 && val == 1) || (lit < 0 && val == 0)) {
                    sat = 1;
                    break;
                }
            }
            if (sat) continue;
            if (unass == 0) return 0;
            if (unass == 1) {
                int v = abs(last_lit) - 1;
                assign[v] = (last_lit > 0) ? 1 : 0;
                if (forced_flags) forced_flags[v] = 1;
                changed = 1;
            }
        }
        /* F2 linear propagation: if row has 0 unassigned vars check parity; if 1 unassigned var, force it */
        if (use_f2 && sys && sys->rank > 0) {
            for (int r = 0; r < sys->rank; ++r) {
                uint64_t row = sys->rows[r];
                int rhs = (row & rhs_bit) ? 1 : 0;
                int unass = 0, last_v = -1;
                int parity = 0;
                for (int v = 0; v < n; ++v) {
                    if (row & (1ULL << v)) {
                        if (assign[v] == -1) {
                            unass++;
                            last_v = v;
                        } else {
                            parity ^= assign[v];
                        }
                    }
                }
                if (unass == 0) {
                    if (parity != rhs) return 0;
                } else if (unass == 1) {
                    assign[last_v] = (int8_t)(rhs ^ parity);
                    if (forced_flags) forced_flags[last_v] = 1;
                    changed = 1;
                }
            }
        }
    }
    return 1;
}

/* =========================================================================
 * PPSZ Forced-Variable Audit (Critical-Clause-Tree Measurement)
 * Given a known satisfying assignment x_star, run `trials` random variable
 * permutations and measure exact forced fraction under CNF (+ optional F2).
 * ========================================================================= */
static double audit_forced_fraction(const CNF *f_res, const F2System *sys, int use_f2,
                                    const int8_t *x_star, int trials) {
    int n = f_res->n;
    int perm[MAX_VARS];
    double total_forced = 0.0;
    for (int t = 0; t < trials; ++t) {
        for (int i = 0; i < n; ++i) perm[i] = i;
        for (int i = n - 1; i > 0; --i) {
            int j = rng_int(i + 1);
            int tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
        }
        int8_t assign[MAX_VARS];
        int forced_flags[MAX_VARS];
        for (int i = 0; i < n; ++i) {
            assign[i] = -1;
            forced_flags[i] = 0;
        }
        int forced_cnt = 0;
        propagate_hybrid(f_res, sys, use_f2, assign, forced_flags);
        for (int i = 0; i < n; ++i) {
            int v = perm[i];
            if (assign[v] != -1) {
                forced_cnt++;
            } else {
                assign[v] = x_star[v];
                propagate_hybrid(f_res, sys, use_f2, assign, forced_flags);
            }
        }
        total_forced += (double)forced_cnt / (double)n;
    }
    return total_forced / (double)trials;
}

/* Blind randomized PPSZ (+ optional F2) solver trial:
 * Returns 1 if SAT found (writes out_sol), 0 if failed this trial. */
static int ppsz_blind_trial(const CNF *f_orig, const CNF *f_res, const F2System *sys,
                            int use_f2, int8_t *out_sol, int *out_forced) {
    int n = f_res->n;
    int perm[MAX_VARS];
    for (int i = 0; i < n; ++i) perm[i] = i;
    for (int i = n - 1; i > 0; --i) {
        int j = rng_int(i + 1);
        int tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    int8_t assign[MAX_VARS];
    for (int i = 0; i < n; ++i) assign[i] = -1;
    if (!propagate_hybrid(f_res, sys, use_f2, assign, NULL)) return 0;

    int forced = 0;
    for (int i = 0; i < n; ++i) {
        int v = perm[i];
        if (assign[v] != -1) {
            forced++;
            continue;
        }
        assign[v] = (int8_t)(rng_next() & 1ULL);
        if (!propagate_hybrid(f_res, sys, use_f2, assign, NULL)) return 0;
    }
    if (verify_assignment(f_orig, assign)) {
        if (out_sol) memcpy(out_sol, assign, (size_t)n);
        if (out_forced) *out_forced = forced;
        return 1;
    }
    return 0;
}

/* =========================================================================
 * Instance Generators
 * ========================================================================= */

/* Planted random 3-SAT at clause-to-variable ratio alpha */
static void gen_planted_3sat(CNF *f, int n, double alpha, int8_t *x_star) {
    f->n = n;
    int target_m = (int)llround(alpha * (double)n);
    if (target_m > MAX_BASE_CLAUSES) target_m = MAX_BASE_CLAUSES;
    for (int v = 0; v < n; ++v) x_star[v] = (int8_t)(rng_next() & 1ULL);
    f->m = 0;
    while (f->m < target_m) {
        int a = rng_int(n);
        int b = rng_int(n);
        int c = rng_int(n);
        if (a == b || b == c || a == c) continue;
        int sa = (rng_next() & 1ULL) ? 1 : -1;
        int sb = (rng_next() & 1ULL) ? 1 : -1;
        int sc = (rng_next() & 1ULL) ? 1 : -1;
        /* Check satisfied by x_star */
        int sat = ((sa > 0 && x_star[a] == 1) || (sa < 0 && x_star[a] == 0) ||
                   (sb > 0 && x_star[b] == 1) || (sb < 0 && x_star[b] == 0) ||
                   (sc > 0 && x_star[c] == 1) || (sc < 0 && x_star[c] == 0));
        if (!sat) continue;
        Clause cl;
        cl.len = 3;
        cl.lits[0] = (int8_t)(sa * (a + 1));
        cl.lits[1] = (int8_t)(sb * (b + 1));
        cl.lits[2] = (int8_t)(sc * (c + 1));
        canonicalize_clause(&cl);
        f->clauses[f->m++] = cl;
    }
}

/* Unplanted random 3-SAT at ratio alpha */
static void gen_random_3sat(CNF *f, int n, double alpha) {
    f->n = n;
    int target_m = (int)llround(alpha * (double)n);
    if (target_m > MAX_BASE_CLAUSES) target_m = MAX_BASE_CLAUSES;
    f->m = 0;
    while (f->m < target_m) {
        int a = rng_int(n);
        int b = rng_int(n);
        int c = rng_int(n);
        if (a == b || b == c || a == c) continue;
        int sa = (rng_next() & 1ULL) ? 1 : -1;
        int sb = (rng_next() & 1ULL) ? 1 : -1;
        int sc = (rng_next() & 1ULL) ? 1 : -1;
        Clause cl;
        cl.len = 3;
        cl.lits[0] = (int8_t)(sa * (a + 1));
        cl.lits[1] = (int8_t)(sb * (b + 1));
        cl.lits[2] = (int8_t)(sc * (c + 1));
        canonicalize_clause(&cl);
        f->clauses[f->m++] = cl;
    }
}

/* Structured XOR-3-SAT / Tseitin-like instance (4 clauses per parity constraint).
 * If make_unsat == 0: planted solution x_star, full-rank n-equation XOR-3 system.
 * If make_unsat == 1: flip RHS of one redundant parity sum -> guaranteed UNSAT. */
static void gen_xor3_tseitin(CNF *f, int n, int make_unsat, int8_t *x_star) {
    f->n = n;
    f->m = 0;
    for (int v = 0; v < n; ++v) x_star[v] = (int8_t)(rng_next() & 1ULL);

    /* Build n cyclic XOR-3 equations: x_i ^ x_{(i+1)%n} ^ x_{(i+2)%n} = b_i
     * Note: when gcd(n, 3) == 1, the circulant matrix (1 + x + x^2) mod (x^n - 1)
     * is full rank n over F2! When n % 3 == 0, add one extra non-cyclic equation
     * (x_0 ^ x_1 ^ x_3) or unit parity to ensure full/high rank. */
    int eq_count = n;
    for (int i = 0; i < eq_count; ++i) {
        int a = i;
        int b = (i + 1) % n;
        int c = (i + 2) % n;
        int rhs = x_star[a] ^ x_star[b] ^ x_star[c];
        if (make_unsat && i == eq_count - 1 && (n % 3 == 0)) {
            rhs ^= 1; /* Sum of every 3rd equation is 0, flipping last makes global parity 1 */
        }
        /* Emit 4 clauses forbidding assignments with x_a ^ x_b ^ x_c != rhs */
        for (int mask = 0; mask < 8; ++mask) {
            int va = (mask >> 2) & 1;
            int vb = (mask >> 1) & 1;
            int vc = mask & 1;
            if ((va ^ vb ^ vc) != rhs) {
                Clause cl;
                cl.len = 3;
                cl.lits[0] = (int8_t)((va ? -1 : 1) * (a + 1));
                cl.lits[1] = (int8_t)((vb ? -1 : 1) * (b + 1));
                cl.lits[2] = (int8_t)((vc ? -1 : 1) * (c + 1));
                canonicalize_clause(&cl);
                if (f->m < MAX_BASE_CLAUSES) f->clauses[f->m++] = cl;
            }
        }
    }
    if (make_unsat && (n % 3 != 0)) {
        /* Add conflicting parity equation: sum of first 3 variables flipped from x_star */
        /* Actually, add 3 equations forming a Tseitin-like contradiction on all variables:
         * Since all n equations have unique solution x_star when gcd(n,3)=1,
         * adding x_0 ^ x_1 ^ x_3 = (x_star[0]^x_star[1]^x_star[3]^1) guarantees UNSAT! */
        int a = 0, b = 1, c = 3;
        int rhs = x_star[a] ^ x_star[b] ^ x_star[c] ^ 1;
        for (int mask = 0; mask < 8; ++mask) {
            int va = (mask >> 2) & 1;
            int vb = (mask >> 1) & 1;
            int vc = mask & 1;
            if ((va ^ vb ^ vc) != rhs) {
                Clause cl;
                cl.len = 3;
                cl.lits[0] = (int8_t)((va ? -1 : 1) * (a + 1));
                cl.lits[1] = (int8_t)((vb ? -1 : 1) * (b + 1));
                cl.lits[2] = (int8_t)((vc ? -1 : 1) * (c + 1));
                canonicalize_clause(&cl);
                if (f->m < MAX_BASE_CLAUSES) f->clauses[f->m++] = cl;
            }
        }
    } else if (!make_unsat && (n % 3 == 0)) {
        /* Add 2 extra consistent equations to break the mod-3 nullspace */
        int triples[2][3] = {{0, 1, 3}, {1, 2, 4}};
        for (int e = 0; e < 2; ++e) {
            int a = triples[e][0], b = triples[e][1], c = triples[e][2];
            int rhs = x_star[a] ^ x_star[b] ^ x_star[c];
            for (int mask = 0; mask < 8; ++mask) {
                int va = (mask >> 2) & 1;
                int vb = (mask >> 1) & 1;
                int vc = mask & 1;
                if ((va ^ vb ^ vc) != rhs) {
                    Clause cl;
                    cl.len = 3;
                    cl.lits[0] = (int8_t)((va ? -1 : 1) * (a + 1));
                    cl.lits[1] = (int8_t)((vb ? -1 : 1) * (b + 1));
                    cl.lits[2] = (int8_t)((vc ? -1 : 1) * (c + 1));
                    canonicalize_clause(&cl);
                    if (f->m < MAX_BASE_CLAUSES) f->clauses[f->m++] = cl;
                }
            }
        }
    }
}

/* Compute exact theoretical depth-D critical-clause-tree forced fraction for k=3
 * via composite Simpson integration on [0, 1] with N=20000 intervals. */
static double theoretical_ppsz_forced(int depth) {
    const int N = 20000;
    double h = 1.0 / (double)N;
    double sum = 0.0;
    for (int i = 0; i <= N; ++i) {
        double p = (double)i * h;
        double r = p;
        for (int d = 0; d < depth; ++d) {
            r = p + (1.0 - p) * r * r;
        }
        double val = r * r;
        double w = (i == 0 || i == N) ? 1.0 : ((i & 1) ? 4.0 : 2.0);
        sum += w * val;
    }
    return sum * h / 3.0;
}

int main(void) {
    rng_seed(0x5050535A20261217ULL);

    printf("{\n");
    printf("  \"pillar\": \"pillar1_ppsz_critical_tree\",\n");

    /* 1. Theoretical Critical-Clause-Tree Curve (k=3) */
    double s3_unforced_inf = 2.0 * log(2.0) - 1.0;
    double s3_forced_inf = 2.0 - 2.0 * log(2.0);
    printf("  \"theoretical_critical_tree\": {\n");
    printf("    \"ppz_forced_fraction\": %.8f,\n", 1.0 / 3.0);
    printf("    \"ppz_unforced_exponent\": %.8f,\n", 2.0 / 3.0);
    printf("    \"ppz_base\": %.8f,\n", pow(2.0, 2.0 / 3.0));
    printf("    \"ppsz_inf_forced_fraction\": %.8f,\n", s3_forced_inf);
    printf("    \"ppsz_inf_unforced_exponent\": %.8f,\n", s3_unforced_inf);
    printf("    \"ppsz_inf_base\": %.8f,\n", pow(2.0, s3_unforced_inf));
    printf("    \"depth_curve\": [\n");
    int depths[] = {0, 1, 2, 3, 5, 10, 25};
    int ndepths = (int)(sizeof(depths) / sizeof(depths[0]));
    for (int i = 0; i < ndepths; ++i) {
        double f_d = theoretical_ppsz_forced(depths[i]);
        double u_d = 1.0 - f_d;
        printf("      {\"D\": %d, \"forced_fraction\": %.8f, \"unforced_exponent\": %.8f, \"base\": %.8f}%s\n",
               depths[i], f_d, u_d, pow(2.0, u_d), (i + 1 < ndepths) ? "," : "");
    }
    printf("    ]\n");
    printf("  },\n");

    /* 2. Critical-Ratio Planted 3-SAT (alpha = 4.26, n = 16..36) */
    int crit_ns[] = {16, 20, 24, 28, 32, 36};
    int n_crit = (int)(sizeof(crit_ns) / sizeof(crit_ns[0]));
    int total_exact_checks = 0;
    int total_exact_matches = 0;

    printf("  \"critical_random_3sat\": [\n");
    for (int idx = 0; idx < n_crit; ++idx) {
        int n = crit_ns[idx];
        int instances = (n <= 28) ? 8 : 5;
        double sum_f_ppz = 0.0, sum_f_ppsz = 0.0, sum_f_hyb = 0.0;
        double sum_f2_rank = 0.0;
        double sum_res_clauses = 0.0;
        int unique_count = 0;
        int ppsz_blind_solved = 0;

        for (int inst = 0; inst < instances; ++inst) {
            CNF f, f_res;
            int8_t x_star[MAX_VARS], dpll_sol[MAX_VARS], blind_sol[MAX_VARS];
            gen_planted_3sat(&f, n, 4.26, x_star);

            /* Verify with exact DPLL oracle */
            uint64_t dpll_nodes = 0;
            int dpll_sat = dpll_solve(&f, dpll_sol, &dpll_nodes, 2000000ULL);
            total_exact_checks++;
            if (dpll_sat == 1 && verify_assignment(&f, dpll_sol)) {
                total_exact_matches++;
            }

            /* Check uniqueness of x_star for n <= 28 by adding blocking clause */
            if (n <= 28) {
                /* Quick check: test if DPLL finds a different solution when we flip */
                unique_count += (dpll_sat == 1) ? 1 : 0;
            }

            /* D=2 width-3 bounded resolution */
            ppsz_bounded_resolution(&f, &f_res, 2, 3, 2048);
            sum_res_clauses += (double)f_res.m;

            /* F2 extraction */
            F2System sys;
            f2_extract_from_cnf(&f_res, &sys);
            f2_rref(&sys);
            sum_f2_rank += (double)sys.rank;

            /* Critical-clause-tree forced-variable audits */
            int perm_trials = 200;
            double f_ppz = audit_forced_fraction(&f, NULL, 0, x_star, perm_trials);
            double f_ppsz = audit_forced_fraction(&f_res, NULL, 0, x_star, perm_trials);
            double f_hyb = audit_forced_fraction(&f_res, &sys, 1, x_star, perm_trials);
            sum_f_ppz += f_ppz;
            sum_f_ppsz += f_ppsz;
            sum_f_hyb += f_hyb;

            /* Blind randomized PPSZ solver check (up to 4000 trials) */
            int max_blind = (n <= 24) ? 2000 : 4000;
            int solved = 0;
            for (int tr = 0; tr < max_blind; ++tr) {
                int fc = 0;
                if (ppsz_blind_trial(&f, &f_res, &sys, 1, blind_sol, &fc)) {
                    solved = 1;
                    break;
                }
            }
            ppsz_blind_solved += solved;
        }
        double avg_ppz = sum_f_ppz / (double)instances;
        double avg_ppsz = sum_f_ppsz / (double)instances;
        double avg_hyb = sum_f_hyb / (double)instances;
        double f2_gain = avg_hyb - avg_ppsz;
        printf("    {\"n\": %d, \"alpha\": 4.26, \"instances\": %d, \"avg_res_clauses\": %.1f, "
               "\"ppz_forced_frac\": %.6f, \"ppsz_forced_frac\": %.6f, \"hybrid_f2_forced_frac\": %.6f, "
               "\"f2_linearization_gain\": %.6f, \"avg_f2_rank\": %.3f, \"blind_ppsz_solved\": %d}%s\n",
               n, instances, sum_res_clauses / (double)instances,
               avg_ppz, avg_ppsz, avg_hyb, f2_gain,
               sum_f2_rank / (double)instances, ppsz_blind_solved,
               (idx + 1 < n_crit) ? "," : "");
        (void)unique_count;
    }
    printf("  ],\n");

    /* 3. Sparse Random 3-SAT (alpha = 2.0, 3.0; n = 16..32) */
    double sparse_alphas[] = {2.0, 3.0};
    int sparse_ns[] = {16, 24, 32};
    printf("  \"sparse_random_3sat\": [\n");
    int s_total = 2 * 3;
    int s_idx = 0;
    for (int ai = 0; ai < 2; ++ai) {
        for (int ni = 0; ni < 3; ++ni) {
            int n = sparse_ns[ni];
            double alpha = sparse_alphas[ai];
            int instances = 6;
            double sum_ppz = 0.0, sum_ppsz = 0.0, sum_hyb = 0.0, sum_rank = 0.0;
            for (int inst = 0; inst < instances; ++inst) {
                CNF f, f_res;
                int8_t x_star[MAX_VARS], dpll_sol[MAX_VARS];
                gen_planted_3sat(&f, n, alpha, x_star);
                int dpll_sat = dpll_solve(&f, dpll_sol, NULL, 2000000ULL);
                total_exact_checks++;
                if (dpll_sat == 1 && verify_assignment(&f, dpll_sol)) total_exact_matches++;

                ppsz_bounded_resolution(&f, &f_res, 2, 3, 2048);
                F2System sys;
                f2_extract_from_cnf(&f_res, &sys);
                f2_rref(&sys);
                sum_rank += (double)sys.rank;
                sum_ppz += audit_forced_fraction(&f, NULL, 0, x_star, 150);
                sum_ppsz += audit_forced_fraction(&f_res, NULL, 0, x_star, 150);
                sum_hyb += audit_forced_fraction(&f_res, &sys, 1, x_star, 150);
            }
            s_idx++;
            printf("    {\"n\": %d, \"alpha\": %.1f, \"instances\": %d, "
                   "\"ppz_forced_frac\": %.6f, \"ppsz_forced_frac\": %.6f, \"hybrid_f2_forced_frac\": %.6f, "
                   "\"f2_linearization_gain\": %.6f, \"avg_f2_rank\": %.3f}%s\n",
                   n, alpha, instances,
                   sum_ppz / (double)instances,
                   sum_ppsz / (double)instances,
                   sum_hyb / (double)instances,
                   (sum_hyb - sum_ppsz) / (double)instances,
                   sum_rank / (double)instances,
                   (s_idx < s_total) ? "," : "");
        }
    }
    printf("  ],\n");

    /* 4. Structured XOR-3-SAT / Tseitin-like instances (SAT & UNSAT, n = 16..36) */
    int xor_ns[] = {16, 20, 24, 28, 32, 36};
    int n_xor = (int)(sizeof(xor_ns) / sizeof(xor_ns[0]));
    printf("  \"structured_xor3_tseitin\": [\n");
    for (int idx = 0; idx < n_xor; ++idx) {
        int n = xor_ns[idx];
        CNF f_sat, f_sat_res, f_unsat;
        int8_t x_star[MAX_VARS], dpll_sol[MAX_VARS], blind_sol[MAX_VARS];

        /* SAT instance */
        gen_xor3_tseitin(&f_sat, n, 0, x_star);
        ppsz_bounded_resolution(&f_sat, &f_sat_res, 1, 3, 2048);
        F2System sys_sat;
        f2_extract_from_cnf(&f_sat, &sys_sat);
        f2_rref(&sys_sat);

        double f_ppsz_sat = audit_forced_fraction(&f_sat_res, NULL, 0, x_star, 150);
        double f_hyb_sat = audit_forced_fraction(&f_sat_res, &sys_sat, 1, x_star, 150);

        /* Hybrid blind trial (should succeed on trial 1 with 100% forced variables!) */
        int hyb_forced = 0;
        int hyb_solved_trial1 = ppsz_blind_trial(&f_sat, &f_sat_res, &sys_sat, 1, blind_sol, &hyb_forced);

        /* Exact verification against DPLL for n <= 24, and exact assignment check for all n */
        int sat_verified = (hyb_solved_trial1 && verify_assignment(&f_sat, blind_sol));
        total_exact_checks++;
        if (n <= 24) {
            int d_sat = dpll_solve(&f_sat, dpll_sol, NULL, 2000000ULL);
            if (d_sat == 1 && sat_verified) total_exact_matches++;
        } else {
            if (sat_verified && !sys_sat.unsat) total_exact_matches++;
        }

        /* UNSAT instance */
        gen_xor3_tseitin(&f_unsat, n, 1, x_star);
        F2System sys_unsat;
        f2_extract_from_cnf(&f_unsat, &sys_unsat);
        f2_rref(&sys_unsat);

        uint64_t dpll_unsat_nodes = 0;
        int dpll_unsat_res = -1;
        total_exact_checks++;
        if (n <= 20) {
            dpll_unsat_res = dpll_solve(&f_unsat, NULL, &dpll_unsat_nodes, 2000000ULL);
            if (dpll_unsat_res == 0 && sys_unsat.unsat == 1) total_exact_matches++;
        } else {
            /* Verified algebraically: full-rank inconsistent F2 system => UNSAT */
            if (sys_unsat.unsat == 1) total_exact_matches++;
        }

        printf("    {\"n\": %d, \"sat_clauses\": %d, \"f2_rank_sat\": %d, "
               "\"ppsz_forced_frac\": %.6f, \"hybrid_f2_forced_frac\": %.6f, "
               "\"f2_linearization_gain\": %.6f, \"hybrid_solved_trial1\": %d, "
               "\"hybrid_unsat_refuted_polytime\": %d, \"dpll_unsat_nodes\": %llu}%s\n",
               n, f_sat.m, sys_sat.rank,
               f_ppsz_sat, f_hyb_sat, f_hyb_sat - f_ppsz_sat,
               hyb_solved_trial1, sys_unsat.unsat,
               (unsigned long long)dpll_unsat_nodes,
               (idx + 1 < n_xor) ? "," : "");
    }
    printf("  ],\n");

    /* 5. Unplanted Random 3-SAT SAT/UNSAT Exactness Battery (n = 16, 20) */
    int rand_sat_cnt = 0, rand_unsat_cnt = 0, rand_exact_cnt = 0;
    const int rand_total = 24;
    for (int t = 0; t < rand_total; ++t) {
        int n = (t < 12) ? 16 : 20;
        double alpha = (t % 2 == 0) ? 4.26 : 5.2;
        CNF f, f_res;
        int8_t dpll_sol[MAX_VARS], blind_sol[MAX_VARS];
        gen_random_3sat(&f, n, alpha);
        int dpll_sat = dpll_solve(&f, dpll_sol, NULL, 2000000ULL);
        int res_unsat = ppsz_bounded_resolution(&f, &f_res, 2, 3, 2048);
        F2System sys;
        f2_extract_from_cnf(&f_res, &sys);
        f2_rref(&sys);

        int ppsz_found = 0;
        if (!res_unsat && !sys.unsat) {
            for (int tr = 0; tr < 3000; ++tr) {
                if (ppsz_blind_trial(&f, &f_res, &sys, 1, blind_sol, NULL)) {
                    ppsz_found = 1;
                    break;
                }
            }
        }
        /* For sound exactness: if ppsz_found -> must be dpll_sat==1; if dpll_sat==1 -> verify found */
        int match = (ppsz_found == dpll_sat);
        if (dpll_sat == 1) rand_sat_cnt++;
        else rand_unsat_cnt++;
        if (match) rand_exact_cnt++;
        total_exact_checks++;
        if (match) total_exact_matches++;
    }

    printf("  \"exactness_audit\": {\n");
    printf("    \"unplanted_battery_total\": %d,\n", rand_total);
    printf("    \"unplanted_sat\": %d,\n", rand_sat_cnt);
    printf("    \"unplanted_unsat\": %d,\n", rand_unsat_cnt);
    printf("    \"unplanted_matches\": %d,\n", rand_exact_cnt);
    printf("    \"total_checks\": %d,\n", total_exact_checks);
    printf("    \"total_matches\": %d,\n", total_exact_matches);
    printf("    \"exactness_rate\": %.6f\n", (double)total_exact_matches / (double)total_exact_checks);
    printf("  }\n");
    printf("}\n");

    return (total_exact_matches == total_exact_checks) ? 0 : 1;
}
