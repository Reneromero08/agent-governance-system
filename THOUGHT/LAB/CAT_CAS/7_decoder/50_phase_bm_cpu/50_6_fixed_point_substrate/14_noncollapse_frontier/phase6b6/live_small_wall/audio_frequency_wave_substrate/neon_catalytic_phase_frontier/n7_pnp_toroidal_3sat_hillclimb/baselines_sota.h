/*
 * baselines_sota.h - Six zero-cheat, unrestricted-RAM SOTA baselines in -O3 C:
 *   1. CDCL_UIP           : 2-watched literals, 1-UIP learning, VSIDS heap, phase saving, Luby restarts
 *   2. PROBSAT            : Balint-Schoning ProbSAT (cb=2.3) with O(deg) incremental break counts
 *   3. WALKSAT_SKC        : WalkSAT/SKC (p=0.57) with O(deg) incremental break counts
 *   4. CTDS_TOROCZKAI     : Ercsey-Ravasz & Toroczkai (Nature Physics 2011) analog ODE (adaptive RK23)
 *   5. DMM_BEARDEN        : Bearden, Pei & Di Ventra (Sci Rep 2020) digital memcomputing ODE
 *   6. PRIOR_EXACT_PROD_S1: Faithful C port of lab's prior 4866d1764 exact-product S^1 phase flow
 */

#ifndef CATCAS_BASELINES_SOTA_H
#define CATCAS_BASELINES_SOTA_H

#include "sat_common.h"

/* ============================================================================
 * 1. Industrial-Style CDCL (2-Watched Literals, 1-UIP, VSIDS Heap, Luby)
 * ============================================================================ */

typedef struct {
    int *lits;       /* internal literal encoding: lit = 2*var + (sign < 0 ? 1 : 0) */
    int len;
    int learned;
    float activity;
} CdclClause;

typedef struct {
    int *data;
    int len, cap;
} IntVec;

static inline void ivec_push(IntVec *v, int x) {
    if (v->len >= v->cap) {
        v->cap = v->cap ? v->cap * 2 : 8;
        v->data = (int*)realloc(v->data, (size_t)v->cap * sizeof(int));
    }
    v->data[v->len++] = x;
}

typedef struct {
    int n;
    int n_orig;
    CdclClause *clauses;
    int n_clauses, cap_clauses;
    IntVec *watches;      /* indexed by literal [0..2*n-1], holds clause ids */

    int8_t *val;          /* 0=unassigned, +1=true, -1=false */
    int8_t *saved_phase;  /* +1 or -1 */
    int *level;           /* decision level of variable */
    int *reason;          /* clause id that implied variable, -1 if decision */

    int *trail;
    int trail_len;
    int *trail_lim;       /* trail index where each decision level starts */
    int dec_level;
    int qhead;

    /* VSIDS max-heap */
    double *activity;
    double var_inc;
    int *heap;
    int *heap_pos;
    int heap_len;

    /* Conflict analysis scratch */
    uint8_t *seen;
    int *learnt;
    int learnt_len;
    int *analyze_stack;

    uint64_t conflicts;
    uint64_t decisions;
    uint64_t propagations;
} CdclSolver;

static inline int cdcl_lit_var(int l) { return l >> 1; }
static inline int cdcl_lit_neg(int l) { return l ^ 1; }
static inline int cdcl_lit_val(const CdclSolver *s, int l) {
    int8_t v = s->val[l >> 1];
    return (l & 1) ? -v : v;
}

static void cdcl_heap_swap(CdclSolver *s, int i, int j) {
    int vi = s->heap[i], vj = s->heap[j];
    s->heap[i] = vj; s->heap[j] = vi;
    s->heap_pos[vj] = i; s->heap_pos[vi] = j;
}

static void cdcl_heap_up(CdclSolver *s, int i) {
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (s->activity[s->heap[i]] <= s->activity[s->heap[p]]) break;
        cdcl_heap_swap(s, i, p);
        i = p;
    }
}

static void cdcl_heap_down(CdclSolver *s, int i) {
    while (1) {
        int l = 2 * i + 1, r = l + 1, best = i;
        if (l < s->heap_len && s->activity[s->heap[l]] > s->activity[s->heap[best]]) best = l;
        if (r < s->heap_len && s->activity[s->heap[r]] > s->activity[s->heap[best]]) best = r;
        if (best == i) break;
        cdcl_heap_swap(s, i, best);
        i = best;
    }
}

static void cdcl_heap_insert(CdclSolver *s, int v) {
    if (s->heap_pos[v] >= 0) return;
    int idx = s->heap_len++;
    s->heap[idx] = v;
    s->heap_pos[v] = idx;
    cdcl_heap_up(s, idx);
}

static int cdcl_heap_pop(CdclSolver *s) {
    int top = s->heap[0];
    s->heap_pos[top] = -1;
    s->heap_len--;
    if (s->heap_len > 0) {
        int last = s->heap[s->heap_len];
        s->heap[0] = last;
        s->heap_pos[last] = 0;
        cdcl_heap_down(s, 0);
    }
    return top;
}

static void cdcl_bump_var(CdclSolver *s, int v) {
    s->activity[v] += s->var_inc;
    if (s->activity[v] > 1e100) {
        for (int i = 0; i < s->n; ++i) s->activity[i] *= 1e-100;
        s->var_inc *= 1e-100;
    }
    if (s->heap_pos[v] >= 0) cdcl_heap_up(s, s->heap_pos[v]);
}

static int cdcl_enqueue(CdclSolver *s, int lit, int reason) {
    int v = cdcl_lit_var(lit);
    int8_t tv = (lit & 1) ? -1 : 1;
    if (s->val[v] != 0) return (s->val[v] == tv) ? 1 : 0;
    s->val[v] = tv;
    s->saved_phase[v] = tv;
    s->level[v] = s->dec_level;
    s->reason[v] = reason;
    s->trail[s->trail_len++] = lit;
    return 1;
}

static int cdcl_add_clause(CdclSolver *s, const int *lits, int len, int learned) {
    if (s->n_clauses >= s->cap_clauses) {
        s->cap_clauses = s->cap_clauses ? s->cap_clauses * 2 : 1024;
        s->clauses = (CdclClause*)realloc(s->clauses, (size_t)s->cap_clauses * sizeof(CdclClause));
    }
    int cid = s->n_clauses++;
    CdclClause *c = &s->clauses[cid];
    c->lits = (int*)malloc((size_t)(len > 0 ? len : 1) * sizeof(int));
    memcpy(c->lits, lits, (size_t)len * sizeof(int));
    c->len = len;
    c->learned = learned;
    c->activity = 0.0f;
    if (len >= 2) {
        ivec_push(&s->watches[cdcl_lit_neg(lits[0])], cid);
        ivec_push(&s->watches[cdcl_lit_neg(lits[1])], cid);
    }
    return cid;
}

/* Returns conflict clause id, or -1 if propagation succeeded without conflict */
static int cdcl_propagate(CdclSolver *s) {
    while (s->qhead < s->trail_len) {
        int p = s->trail[s->qhead++];
        s->propagations++;
        IntVec *ws = &s->watches[p];
        int neg_p = cdcl_lit_neg(p);
        int i = 0, j = 0;
        int confl = -1;
        while (i < ws->len) {
            int cid = ws->data[i++];
            CdclClause *c = &s->clauses[cid];
            if (c->len < 2) continue;
            /* Ensure false literal neg_p is at c->lits[1] */
            if (c->lits[0] == neg_p) {
                int tmp = c->lits[0]; c->lits[0] = c->lits[1]; c->lits[1] = tmp;
            }
            if (cdcl_lit_val(s, c->lits[0]) > 0) {
                ws->data[j++] = cid;
                continue;
            }
            /* Search for a non-false replacement watch */
            int found = 0;
            for (int k = 2; k < c->len; ++k) {
                if (cdcl_lit_val(s, c->lits[k]) >= 0) {
                    int tmp = c->lits[1]; c->lits[1] = c->lits[k]; c->lits[k] = tmp;
                    ivec_push(&s->watches[cdcl_lit_neg(c->lits[1])], cid);
                    found = 1;
                    break;
                }
            }
            if (found) continue;
            /* No replacement: keep watch, clause is unit or conflicting */
            ws->data[j++] = cid;
            if (cdcl_lit_val(s, c->lits[0]) < 0) {
                confl = cid;
                while (i < ws->len) ws->data[j++] = ws->data[i++];
                break;
            } else {
                cdcl_enqueue(s, c->lits[0], cid);
            }
        }
        ws->len = j;
        if (confl >= 0) {
            s->qhead = s->trail_len;
            return confl;
        }
    }
    return -1;
}

static void cdcl_backtrack(CdclSolver *s, int target_lvl) {
    if (s->dec_level <= target_lvl) return;
    int lim = s->trail_lim[target_lvl];
    for (int i = s->trail_len - 1; i >= lim; --i) {
        int v = cdcl_lit_var(s->trail[i]);
        s->val[v] = 0;
        s->reason[v] = -1;
        cdcl_heap_insert(s, v);
    }
    s->trail_len = lim;
    s->qhead = lim;
    s->dec_level = target_lvl;
}

/* 1-UIP Conflict Analysis: fills s->learnt[0..learnt_len-1], returns backtrack level */
static int cdcl_analyze(CdclSolver *s, int confl) {
    int pathC = 0;
    int p = -1;
    s->learnt_len = 1; /* reserve slot 0 for asserting literal */
    int idx = s->trail_len - 1;
    int cid = confl;

    do {
        CdclClause *c = &s->clauses[cid];
        int start = (p == -1) ? 0 : 1;
        for (int j = start; j < c->len; ++j) {
            int q = c->lits[j];
            int v = cdcl_lit_var(q);
            if (!s->seen[v] && s->level[v] > 0) {
                cdcl_bump_var(s, v);
                s->seen[v] = 1;
                if (s->level[v] >= s->dec_level) {
                    pathC++;
                } else {
                    s->learnt[s->learnt_len++] = q;
                }
            }
        }
        while (!s->seen[cdcl_lit_var(s->trail[idx])]) idx--;
        p = s->trail[idx--];
        int vp = cdcl_lit_var(p);
        s->seen[vp] = 0;
        cid = s->reason[vp];
        pathC--;
    } while (pathC > 0);

    s->learnt[0] = cdcl_lit_neg(p);

    /* Clear seen flags for remaining learnt literals and compute backtrack level */
    int bt_lvl = 0;
    if (s->learnt_len > 1) {
        int max_i = 1;
        for (int i = 1; i < s->learnt_len; ++i) {
            int v = cdcl_lit_var(s->learnt[i]);
            s->seen[v] = 0;
            if (s->level[v] > s->level[cdcl_lit_var(s->learnt[max_i])]) max_i = i;
        }
        int tmp = s->learnt[1]; s->learnt[1] = s->learnt[max_i]; s->learnt[max_i] = tmp;
        bt_lvl = s->level[cdcl_lit_var(s->learnt[1])];
    }
    return bt_lvl;
}

static uint64_t cdcl_luby(uint64_t i) {
    uint64_t size = 1, seq = 0;
    while (size < i + 1) { seq++; size = 2 * size + 1; }
    while (size - 1 != i) {
        size = (size - 1) >> 1;
        seq--;
        if (i >= size) i -= size;
    }
    return 1ULL << seq;
}

static void cdcl_free(CdclSolver *s) {
    for (int i = 0; i < s->n_clauses; ++i) free(s->clauses[i].lits);
    free(s->clauses);
    for (int l = 0; l < 2 * s->n; ++l) free(s->watches[l].data);
    free(s->watches);
    free(s->val); free(s->saved_phase); free(s->level); free(s->reason);
    free(s->trail); free(s->trail_lim);
    free(s->activity); free(s->heap); free(s->heap_pos);
    free(s->seen); free(s->learnt); free(s->analyze_stack);
}

static SolveResult solve_cdcl_uip(const CNF *cnf, int8_t *out_assign, double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec();
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    int n = cnf->n;

    CdclSolver s;
    memset(&s, 0, sizeof(s));
    s.n = n;
    s.watches = (IntVec*)calloc((size_t)(2 * n), sizeof(IntVec));
    s.val = (int8_t*)calloc((size_t)n, sizeof(int8_t));
    s.saved_phase = (int8_t*)malloc((size_t)n);
    s.level = (int*)calloc((size_t)n, sizeof(int));
    s.reason = (int*)malloc((size_t)n * sizeof(int));
    s.trail = (int*)malloc((size_t)n * sizeof(int));
    s.trail_lim = (int*)malloc((size_t)(n + 2) * sizeof(int));
    s.activity = (double*)calloc((size_t)n, sizeof(double));
    s.var_inc = 1.0;
    s.heap = (int*)malloc((size_t)n * sizeof(int));
    s.heap_pos = (int*)malloc((size_t)n * sizeof(int));
    s.seen = (uint8_t*)calloc((size_t)n, 1);
    s.learnt = (int*)malloc((size_t)(n + 2) * sizeof(int));
    s.analyze_stack = (int*)malloc((size_t)(n + 2) * sizeof(int));

    uint64_t rng = seed ? seed : 0xC0DEC123ULL;
    for (int v = 0; v < n; ++v) {
        s.reason[v] = -1;
        s.heap_pos[v] = -1;
        s.saved_phase[v] = (sat_rng_next(&rng) & 1) ? 1 : -1;
        /* Tiny tie-breaking jitter */
        s.activity[v] = 1e-6 * sat_rng_u01(&rng);
    }

    int unsat_init = 0;
    for (int c = 0; c < cnf->m; ++c) {
        int lits[3];
        int len = 0;
        int taut = 0;
        for (int j = 0; j < cnf->cl[c].len; ++j) {
            int l = 2 * cnf->cl[c].var[j] + (cnf->cl[c].sign[j] < 0 ? 1 : 0);
            int dup = 0;
            for (int k = 0; k < len; ++k) {
                if (lits[k] == l) { dup = 1; break; }
                if (lits[k] == (l ^ 1)) { taut = 1; break; }
            }
            if (taut) break;
            if (!dup) lits[len++] = l;
        }
        if (taut) continue;
        if (len == 0) { unsat_init = 1; break; }
        if (len == 1) {
            if (!cdcl_enqueue(&s, lits[0], -1)) { unsat_init = 1; break; }
        } else {
            cdcl_add_clause(&s, lits, len, 0);
            for (int j = 0; j < len; ++j) s.activity[cdcl_lit_var(lits[j])] += 1.0;
        }
    }
    s.n_orig = s.n_clauses;

    if (unsat_init) {
        res.unsat_proven = 1;
        res.elapsed_sec = sat_now_sec() - t0;
        cdcl_free(&s);
        return res;
    }

    for (int v = 0; v < n; ++v) {
        if (s.val[v] == 0) cdcl_heap_insert(&s, v);
    }

    uint64_t restart_idx = 0;
    uint64_t restart_lim = 100 * cdcl_luby(restart_idx);
    uint64_t confl_since_restart = 0;
    uint64_t check_mask = 255;

    while (1) {
        int confl = cdcl_propagate(&s);
        if (confl >= 0) {
            s.conflicts++;
            confl_since_restart++;
            if ((s.conflicts & check_mask) == 0) {
                if (sat_now_sec() - t0 >= timeout_sec) break;
            }
            if (s.dec_level == 0) {
                res.unsat_proven = 1;
                break;
            }
            int bt_lvl = cdcl_analyze(&s, confl);
            cdcl_backtrack(&s, bt_lvl);
            if (s.learnt_len == 1) {
                cdcl_enqueue(&s, s.learnt[0], -1);
            } else {
                int lcid = cdcl_add_clause(&s, s.learnt, s.learnt_len, 1);
                cdcl_enqueue(&s, s.learnt[0], lcid);
            }
            s.var_inc *= (1.0 / 0.95);
            if (confl_since_restart >= restart_lim) {
                cdcl_backtrack(&s, 0);
                restart_idx++;
                restart_lim = 100 * cdcl_luby(restart_idx);
                confl_since_restart = 0;
            }
        } else {
            /* Pick next unassigned variable from VSIDS heap */
            int next_v = -1;
            while (s.heap_len > 0) {
                int cand = cdcl_heap_pop(&s);
                if (s.val[cand] == 0) { next_v = cand; break; }
            }
            if (next_v < 0) {
                /* ALL variables assigned without conflict -> SAT! */
                for (int v = 0; v < n; ++v) out_assign[v] = s.val[v];
                int u = cnf_count_unsat(cnf, out_assign);
                if (u == 0) {
                    res.solved = 1;
                    res.verified_unsat = 0;
                    res.best_unsat = 0;
                }
                break;
            }
            s.decisions++;
            s.trail_lim[s.dec_level++] = s.trail_len;
            int lit = 2 * next_v + (s.saved_phase[next_v] < 0 ? 1 : 0);
            cdcl_enqueue(&s, lit, -1);
        }
    }

    res.elapsed_sec = sat_now_sec() - t0;
    res.steps = s.conflicts + s.decisions;
    cdcl_free(&s);
    return res;
}

/* ============================================================================
 * 2 & 3. Fast Incremental SLS Engine (ProbSAT cb=2.3 & WalkSAT/SKC p=0.57)
 *        Uses O(deg) sat_count + sat_xor break-count maintenance.
 * ============================================================================ */

typedef struct {
    const CNF *cnf;
    int8_t *val;
    int *sat_cnt;
    int *sat_xor;      /* XOR of satisfied variable ids in clause c */
    int *brk_cnt;      /* exact break count for every variable v */
    int *unsat_list;
    int *unsat_pos;
    int n_unsat;
} SlsState;

static void sls_init(SlsState *st, const CNF *cnf, uint64_t *rng) {
    st->cnf = cnf;
    int n = cnf->n, m = cnf->m;
    st->val = (int8_t*)malloc((size_t)n);
    st->sat_cnt = (int*)calloc((size_t)m, sizeof(int));
    st->sat_xor = (int*)calloc((size_t)m, sizeof(int));
    st->brk_cnt = (int*)calloc((size_t)n, sizeof(int));
    st->unsat_list = (int*)malloc((size_t)(m + 1) * sizeof(int));
    st->unsat_pos = (int*)malloc((size_t)m * sizeof(int));
    st->n_unsat = 0;

    for (int v = 0; v < n; ++v) st->val[v] = (sat_rng_next(rng) & 1) ? 1 : -1;
    for (int c = 0; c < m; ++c) {
        int sc = 0, sx = 0;
        for (int j = 0; j < cnf->cl[c].len; ++j) {
            int v = cnf->cl[c].var[j];
            if (st->val[v] == cnf->cl[c].sign[j]) { sc++; sx ^= v; }
        }
        st->sat_cnt[c] = sc;
        st->sat_xor[c] = sx;
        if (sc == 0) {
            st->unsat_pos[c] = st->n_unsat;
            st->unsat_list[st->n_unsat++] = c;
        } else {
            st->unsat_pos[c] = -1;
            if (sc == 1) st->brk_cnt[sx]++;
        }
    }
}

static inline void sls_flip(SlsState *st, int v) {
    const CNF *cnf = st->cnf;
    int8_t old_val = st->val[v];
    int8_t new_val = -old_val;
    st->val[v] = new_val;
    int start = cnf->occ_off[v], end = cnf->occ_off[v + 1];
    for (int idx = start; idx < end; ++idx) {
        int c = cnf->occ_cl[idx];
        int sgn = cnf->occ_sign[idx];
        int sc = st->sat_cnt[c];
        if (new_val == sgn) {
            /* Literal just became TRUE */
            if (sc == 0) {
                /* Remove c from unsat_list */
                int pos = st->unsat_pos[c];
                int last_c = st->unsat_list[--st->n_unsat];
                st->unsat_list[pos] = last_c;
                st->unsat_pos[last_c] = pos;
                st->unsat_pos[c] = -1;
                st->brk_cnt[v]++;
            } else if (sc == 1) {
                st->brk_cnt[st->sat_xor[c]]--;
            }
            st->sat_cnt[c] = sc + 1;
            st->sat_xor[c] ^= v;
        } else {
            /* Literal just became FALSE */
            st->sat_cnt[c] = sc - 1;
            st->sat_xor[c] ^= v;
            if (sc == 1) {
                /* Clause just became UNSAT */
                st->brk_cnt[v]--;
                st->unsat_pos[c] = st->n_unsat;
                st->unsat_list[st->n_unsat++] = c;
            } else if (sc == 2) {
                st->brk_cnt[st->sat_xor[c]]++;
            }
        }
    }
}

static void sls_free(SlsState *st) {
    free(st->val); free(st->sat_cnt); free(st->sat_xor);
    free(st->brk_cnt); free(st->unsat_list); free(st->unsat_pos);
}

static SolveResult solve_probsat(const CNF *cnf, int8_t *out_assign, double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec();
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    uint64_t rng = seed ? seed : 0x50B5A711ULL;

    /* Precompute poly weights (1.0 + b)^(-2.3) for fast lookup */
    double wtab[256];
    for (int b = 0; b < 256; ++b) wtab[b] = pow(1.0 + (double)b, -2.3);

    SlsState st;
    sls_init(&st, cnf, &rng);
    res.best_unsat = st.n_unsat;

    uint64_t flips = 0;
    while (st.n_unsat > 0) {
        if ((flips & 4095ULL) == 0 && sat_now_sec() - t0 >= timeout_sec) break;
        int c = st.unsat_list[sat_rng_next(&rng) % (uint64_t)st.n_unsat];
        const Clause *cl = &cnf->cl[c];
        double w[3], wsum = 0.0;
        for (int j = 0; j < cl->len; ++j) {
            int b = st.brk_cnt[cl->var[j]];
            w[j] = (b < 256) ? wtab[b] : pow(1.0 + (double)b, -2.3);
            wsum += w[j];
        }
        double r = sat_rng_u01(&rng) * wsum;
        int pick = cl->len - 1;
        double acc = 0.0;
        for (int j = 0; j < cl->len; ++j) {
            acc += w[j];
            if (r <= acc) { pick = j; break; }
        }
        sls_flip(&st, cl->var[pick]);
        flips++;
        if (st.n_unsat < res.best_unsat) res.best_unsat = st.n_unsat;
    }

    if (st.n_unsat == 0) {
        memcpy(out_assign, st.val, (size_t)cnf->n);
        res.verified_unsat = cnf_count_unsat(cnf, out_assign);
        res.solved = (res.verified_unsat == 0) ? 1 : 0;
    }
    res.steps = flips;
    res.elapsed_sec = sat_now_sec() - t0;
    sls_free(&st);
    return res;
}

static SolveResult solve_walksat_skc(const CNF *cnf, int8_t *out_assign, double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec();
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    uint64_t rng = seed ? seed : 0x9A1C5A77ULL;
    const double p_noise = 0.57;

    SlsState st;
    sls_init(&st, cnf, &rng);
    res.best_unsat = st.n_unsat;

    uint64_t flips = 0;
    while (st.n_unsat > 0) {
        if ((flips & 4095ULL) == 0 && sat_now_sec() - t0 >= timeout_sec) break;
        int c = st.unsat_list[sat_rng_next(&rng) % (uint64_t)st.n_unsat];
        const Clause *cl = &cnf->cl[c];
        int min_b = 1000000000;
        int best_idx[3], n_best = 0;
        for (int j = 0; j < cl->len; ++j) {
            int b = st.brk_cnt[cl->var[j]];
            if (b < min_b) { min_b = b; best_idx[0] = j; n_best = 1; }
            else if (b == min_b) { best_idx[n_best++] = j; }
        }
        int pick;
        if (min_b == 0 || sat_rng_u01(&rng) >= p_noise) {
            pick = best_idx[sat_rng_next(&rng) % (uint64_t)n_best];
        } else {
            pick = (int)(sat_rng_next(&rng) % (uint64_t)cl->len);
        }
        sls_flip(&st, cl->var[pick]);
        flips++;
        if (st.n_unsat < res.best_unsat) res.best_unsat = st.n_unsat;
    }

    if (st.n_unsat == 0) {
        memcpy(out_assign, st.val, (size_t)cnf->n);
        res.verified_unsat = cnf_count_unsat(cnf, out_assign);
        res.solved = (res.verified_unsat == 0) ? 1 : 0;
    }
    res.steps = flips;
    res.elapsed_sec = sat_now_sec() - t0;
    sls_free(&st);
    return res;
}

/* ============================================================================
 * 4. CTDS_TOROCZKAI (Ercsey-Ravasz & Toroczkai, Nature Physics 2011)
 *    Exact continuous-time dynamical system with adaptive RK23 + exact
 *    global scale time-reparameterization (prevents IEEE-754 overflow).
 * ============================================================================ */

static void ctds_rhs(const CNF *cnf, const double *s, const double *a,
                     double *ds, double *da) {
    int n = cnf->n, m = cnf->m;
    memset(ds, 0, (size_t)n * sizeof(double));
    for (int c = 0; c < m; ++c) {
        const Clause *cl = &cnf->cl[c];
        int k = cl->len;
        double u[3];
        double Km = 1.0;
        for (int j = 0; j < k; ++j) {
            double sc = s[cl->var[j]];
            if (sc > 1.0) sc = 1.0; else if (sc < -1.0) sc = -1.0;
            u[j] = 0.5 * (1.0 - (double)cl->sign[j] * sc);
            Km *= u[j];
        }
        da[c] = a[c] * Km;
        double pref = 2.0 * a[c] * Km;
        if (k == 3) {
            ds[cl->var[0]] += pref * 0.5 * (double)cl->sign[0] * (u[1] * u[2]);
            ds[cl->var[1]] += pref * 0.5 * (double)cl->sign[1] * (u[0] * u[2]);
            ds[cl->var[2]] += pref * 0.5 * (double)cl->sign[2] * (u[0] * u[1]);
        } else if (k == 2) {
            ds[cl->var[0]] += pref * 0.5 * (double)cl->sign[0] * u[1];
            ds[cl->var[1]] += pref * 0.5 * (double)cl->sign[1] * u[0];
        } else if (k == 1) {
            ds[cl->var[0]] += pref * 0.5 * (double)cl->sign[0];
        }
    }
}

static SolveResult solve_ctds_toroczkai(const CNF *cnf, int8_t *out_assign, double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec();
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    int n = cnf->n, m = cnf->m;
    uint64_t rng = seed ? seed : 0xC7D52011ULL;

    double *s = (double*)malloc((size_t)n * sizeof(double));
    double *a = (double*)malloc((size_t)m * sizeof(double));
    double *s_tmp = (double*)malloc((size_t)n * sizeof(double));
    double *a_tmp = (double*)malloc((size_t)m * sizeof(double));
    double *k1s = (double*)malloc((size_t)n * sizeof(double));
    double *k2s = (double*)malloc((size_t)n * sizeof(double));
    double *k3s = (double*)malloc((size_t)n * sizeof(double));
    double *k1a = (double*)malloc((size_t)m * sizeof(double));
    double *k2a = (double*)malloc((size_t)m * sizeof(double));
    double *k3a = (double*)malloc((size_t)m * sizeof(double));
    int8_t *cand = (int8_t*)malloc((size_t)n);

    for (int v = 0; v < n; ++v) s[v] = 2.0 * sat_rng_u01(&rng) - 1.0;
    for (int c = 0; c < m; ++c) a[c] = 1.0;

    double dt = 0.05;
    uint64_t steps = 0;

    while (1) {
        if ((steps & 31ULL) == 0 && sat_now_sec() - t0 >= timeout_sec) break;

        /* Bogacki-Shampine RK23 adaptive step */
        ctds_rhs(cnf, s, a, k1s, k1a);
        for (int v = 0; v < n; ++v) {
            double x = s[v] + 0.5 * dt * k1s[v];
            s_tmp[v] = x > 1.0 ? 1.0 : (x < -1.0 ? -1.0 : x);
        }
        for (int c = 0; c < m; ++c) a_tmp[c] = a[c] + 0.5 * dt * k1a[c];

        ctds_rhs(cnf, s_tmp, a_tmp, k2s, k2a);
        for (int v = 0; v < n; ++v) {
            double x = s[v] + 0.75 * dt * k2s[v];
            s_tmp[v] = x > 1.0 ? 1.0 : (x < -1.0 ? -1.0 : x);
        }
        for (int c = 0; c < m; ++c) a_tmp[c] = a[c] + 0.75 * dt * k2a[c];

        ctds_rhs(cnf, s_tmp, a_tmp, k3s, k3a);

        double err = 0.0;
        for (int v = 0; v < n; ++v) {
            double s3 = s[v] + dt * ((2.0/9.0)*k1s[v] + (1.0/3.0)*k2s[v] + (4.0/9.0)*k3s[v]);
            double s2 = s[v] + dt * (0.25*k1s[v] + 0.5*k2s[v] + 0.25*k3s[v]);
            double e = fabs(s3 - s2);
            if (e > err) err = e;
        }
        if (err > 0.05 && dt > 1e-5) {
            dt *= 0.5;
            continue;
        }

        double max_a = 1.0;
        for (int v = 0; v < n; ++v) {
            double x = s[v] + dt * ((2.0/9.0)*k1s[v] + (1.0/3.0)*k2s[v] + (4.0/9.0)*k3s[v]);
            if (x > 1.0) x = 1.0; else if (x < -1.0) x = -1.0;
            s[v] = x;
            cand[v] = (x >= 0.0) ? 1 : -1;
        }
        for (int c = 0; c < m; ++c) {
            double x = a[c] + dt * ((2.0/9.0)*k1a[c] + (1.0/3.0)*k2a[c] + (4.0/9.0)*k3a[c]);
            if (x < 1e-12) x = 1e-12;
            a[c] = x;
            if (x > max_a) max_a = x;
        }
        /* Exact time-reparameterization: global scale normalization keeps relative a_m exact */
        if (max_a > 1e4) {
            double inv = 1.0 / max_a;
            for (int c = 0; c < m; ++c) {
                a[c] *= inv;
                if (a[c] < 1e-12) a[c] = 1e-12;
            }
        }

        steps++;
        if (err < 0.005 && dt < 0.25) dt *= 1.25;

        int u = cnf_count_unsat(cnf, cand);
        if (u < res.best_unsat) res.best_unsat = u;
        if (u == 0) {
            memcpy(out_assign, cand, (size_t)n);
            res.solved = 1;
            res.verified_unsat = 0;
            break;
        }
    }

    res.steps = steps;
    res.elapsed_sec = sat_now_sec() - t0;
    free(s); free(a); free(s_tmp); free(a_tmp);
    free(k1s); free(k2s); free(k3s); free(k1a); free(k2a); free(k3a); free(cand);
    return res;
}

/* ============================================================================
 * 5. DMM_BEARDEN (Bearden, Pei & Di Ventra, Scientific Reports 2020)
 *    Exact digital memcomputing equations with short-term (x_s) and
 *    long-term (x_l) clause memories and min-clause gradient/rigidity.
 * ============================================================================ */

static SolveResult solve_dmm_bearden(const CNF *cnf, int8_t *out_assign, double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec();
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    int n = cnf->n, m = cnf->m;
    uint64_t rng = seed ? seed : 0xD33B2020ULL;

    const double alpha = 5.0;
    const double beta = 20.0;
    const double gamma = 0.25;
    const double delta = 0.05;
    const double eps = 1e-3;
    const double zeta = 0.1;
    const double xl_max = 1e4 * (double)m;

    double *v = (double*)malloc((size_t)n * sizeof(double));
    double *dv = (double*)malloc((size_t)n * sizeof(double));
    double *xs = (double*)malloc((size_t)m * sizeof(double));
    double *xl = (double*)malloc((size_t)m * sizeof(double));
    double *dxs_arr = (double*)malloc((size_t)m * sizeof(double));
    double *dxl_arr = (double*)malloc((size_t)m * sizeof(double));
    int8_t *cand = (int8_t*)malloc((size_t)n);

    for (int i = 0; i < n; ++i) v[i] = 2.0 * sat_rng_u01(&rng) - 1.0;
    for (int c = 0; c < m; ++c) { xs[c] = 0.5; xl[c] = 1.0; }

    double dt = 0.05;
    uint64_t steps = 0;

    while (1) {
        if ((steps & 31ULL) == 0 && sat_now_sec() - t0 >= timeout_sec) break;

        memset(dv, 0, (size_t)n * sizeof(double));
        double max_dv = 0.0;

        for (int c = 0; c < m; ++c) {
            const Clause *cl = &cnf->cl[c];
            int k = cl->len;
            double d[3];
            int best_j = 0;
            double min1 = 1e9, min2 = 1e9;
            for (int j = 0; j < k; ++j) {
                d[j] = 0.5 * (1.0 - (double)cl->sign[j] * v[cl->var[j]]);
                if (d[j] < min1) { min2 = min1; min1 = d[j]; best_j = j; }
                else if (d[j] < min2) { min2 = d[j]; }
            }
            double Cm = min1;
            if (k == 1) min2 = 1.0;

            double xsm = xs[c], xlm = xl[c];
            double wG = xlm * xsm;
            double wR = (1.0 + zeta * xlm) * (1.0 - xsm);

            for (int j = 0; j < k; ++j) {
                double other_min = (j == best_j) ? min2 : min1;
                double G = 0.5 * (double)cl->sign[j] * other_min;
                double R = (j == best_j) ? (0.5 * ((double)cl->sign[j] - v[cl->var[j]])) : 0.0;
                dv[cl->var[j]] += wG * G + wR * R;
            }

            dxs_arr[c] = beta * (xsm + eps) * (Cm - gamma);
            dxl_arr[c] = alpha * (Cm - delta);
        }

        for (int i = 0; i < n; ++i) {
            double a = fabs(dv[i]);
            if (a > max_dv) max_dv = a;
        }
        /* Bearden adaptive step size: keep max |dv| * dt bounded <= 0.25 */
        double eff_dt = dt;
        if (max_dv * eff_dt > 0.25) eff_dt = 0.25 / max_dv;
        if (eff_dt < 1e-6) eff_dt = 1e-6;

        for (int i = 0; i < n; ++i) {
            double nv = v[i] + eff_dt * dv[i];
            if (nv > 1.0) nv = 1.0; else if (nv < -1.0) nv = -1.0;
            v[i] = nv;
            cand[i] = (nv >= 0.0) ? 1 : -1;
        }
        for (int c = 0; c < m; ++c) {
            double nxs = xs[c] + eff_dt * dxs_arr[c];
            if (nxs < 0.0) nxs = 0.0; else if (nxs > 1.0) nxs = 1.0;
            double nxl = xl[c] + eff_dt * dxl_arr[c];
            if (nxl < 1.0) nxl = 1.0; else if (nxl > xl_max) nxl = xl_max;
            xs[c] = nxs;
            xl[c] = nxl;
        }
        if (max_dv > 1e-9) {
            double target = 0.15 / max_dv;
            if (target > 0.5) target = 0.5;
            if (target < 1e-5) target = 1e-5;
            dt = 0.8 * dt + 0.2 * target;
        }

        steps++;
        int u = cnf_count_unsat(cnf, cand);
        if (u < res.best_unsat) res.best_unsat = u;
        if (u == 0) {
            memcpy(out_assign, cand, (size_t)n);
            res.solved = 1;
            res.verified_unsat = 0;
            break;
        }
    }

    res.steps = steps;
    res.elapsed_sec = sat_now_sec() - t0;
    free(v); free(dv); free(xs); free(xl); free(dxs_arr); free(dxl_arr); free(cand);
    return res;
}

/* ============================================================================
 * 6. PRIOR_EXACT_PROD_S1: Faithful -O3 C port of lab's 4866d1764
 *    (polynomial_phase_selector_flow.py)
 * ============================================================================ */

static void prior_s1_rhs(const CNF *cnf, const double *th, const double *xs,
                         const double *xl, const double *w,
                         double *c_val, double *s_val, double *F, double *Csum,
                         double *dth, double *dxs, double *dxl, double *dw) {
    int n = cnf->n, m = cnf->m;
    const double alpha = 5.0, beta = 20.0, gamma = 0.25, delta = 0.05;
    const double zeta = 0.1, sel_rate = 20.0, rel_rate = 10.0, truth_gain = 4.0;
    const double xl_cap = 1e4 * (double)m;

    memset(F, 0, (size_t)n * sizeof(double));
    memset(Csum, 0, (size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) { c_val[i] = cos(th[i]); s_val[i] = sin(th[i]); }

    for (int c = 0; c < m; ++c) {
        const Clause *cl = &cnf->cl[c];
        int k = cl->len;
        double d[3], u[3];
        double prod_u = 1.0;
        for (int j = 0; j < k; ++j) {
            double q = (double)cl->sign[j];
            d[j] = 1.0 - q * c_val[cl->var[j]];
            u[j] = 0.5 * d[j];
            prod_u *= u[j];
        }
        double Cm = truth_gain * prod_u;

        double xsm = xs[c], xlm = xl[c];
        double wG = xlm * xsm;
        double wR = (1.0 + zeta * xlm) * (1.0 - xsm);

        double wbar = 0.0;
        for (int j = 0; j < k; ++j) wbar += w[3 * c + j] * d[j];

        for (int j = 0; j < k; ++j) {
            int vi = cl->var[j];
            double q = (double)cl->sign[j];
            double other_prod = 1.0;
            for (int r = 0; r < k; ++r) if (r != j) other_prod *= u[r];
            double G = 2.0 * q * other_prod;
            double R = 0.5 * (q - c_val[vi]) * w[3 * c + j];
            F[vi] += wG * G + wR * R;
            Csum[vi] += Cm;
            dw[3 * c + j] = sel_rate * w[3 * c + j] * (wbar - d[j]);
        }
        for (int j = k; j < 3; ++j) dw[3 * c + j] = 0.0;

        dxs[c] = beta * (Cm - gamma) * xsm * (1.0 - xsm);
        dxl[c] = alpha * (Cm - delta) * xlm * (1.0 - xlm / xl_cap);
    }

    for (int i = 0; i < n; ++i) {
        dth[i] = -s_val[i] * F[i] + rel_rate * c_val[i] * Csum[i];
    }
}

static SolveResult solve_prior_exact_prod_s1(const CNF *cnf, int8_t *out_assign, double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec();
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    int n = cnf->n, m = cnf->m;
    uint64_t rng = seed ? seed : 0x4866D176ULL;
    const double xl_cap = 1e4 * (double)m;

    double *th = (double*)malloc((size_t)n * sizeof(double));
    double *xs = (double*)malloc((size_t)m * sizeof(double));
    double *xl = (double*)malloc((size_t)m * sizeof(double));
    double *w  = (double*)malloc((size_t)(3 * m) * sizeof(double));

    double *th_t = (double*)malloc((size_t)n * sizeof(double));
    double *xs_t = (double*)malloc((size_t)m * sizeof(double));
    double *xl_t = (double*)malloc((size_t)m * sizeof(double));
    double *w_t  = (double*)malloc((size_t)(3 * m) * sizeof(double));

    double *k1th = (double*)malloc((size_t)n * sizeof(double));
    double *k2th = (double*)malloc((size_t)n * sizeof(double));
    double *k1xs = (double*)malloc((size_t)m * sizeof(double));
    double *k2xs = (double*)malloc((size_t)m * sizeof(double));
    double *k1xl = (double*)malloc((size_t)m * sizeof(double));
    double *k2xl = (double*)malloc((size_t)m * sizeof(double));
    double *k1w  = (double*)malloc((size_t)(3 * m) * sizeof(double));
    double *k2w  = (double*)malloc((size_t)(3 * m) * sizeof(double));
    double *c_val = (double*)malloc((size_t)n * sizeof(double));
    double *s_val = (double*)malloc((size_t)n * sizeof(double));
    double *F     = (double*)malloc((size_t)n * sizeof(double));
    double *Csum  = (double*)malloc((size_t)n * sizeof(double));
    int8_t *cand = (int8_t*)malloc((size_t)n);

    for (int i = 0; i < n; ++i) th[i] = 6.283185307179586 * sat_rng_u01(&rng);
    for (int c = 0; c < m; ++c) {
        xs[c] = 0.5;
        xl[c] = 1.0;
        int k = cnf->cl[c].len;
        for (int j = 0; j < 3; ++j) w[3 * c + j] = (j < k) ? (1.0 / (double)k) : 0.0;
    }

    double dt = 0.02;
    uint64_t steps = 0;

    while (1) {
        if ((steps & 31ULL) == 0 && sat_now_sec() - t0 >= timeout_sec) break;

        /* Adaptive Heun RK2(1) on S^1 */
        prior_s1_rhs(cnf, th, xs, xl, w, c_val, s_val, F, Csum, k1th, k1xs, k1xl, k1w);

        double max_rate = 1e-9;
        for (int i = 0; i < n; ++i) {
            double a = fabs(k1th[i]);
            if (a > max_rate) max_rate = a;
        }
        double eff_dt = dt;
        if (max_rate * eff_dt > 0.35) eff_dt = 0.35 / max_rate;
        if (eff_dt < 1e-6) eff_dt = 1e-6;

        for (int i = 0; i < n; ++i) th_t[i] = th[i] + eff_dt * k1th[i];
        for (int c = 0; c < m; ++c) {
            double x = xs[c] + eff_dt * k1xs[c];
            xs_t[c] = x < 1e-6 ? 1e-6 : (x > 1.0 - 1e-6 ? 1.0 - 1e-6 : x);
            double l = xl[c] + eff_dt * k1xl[c];
            xl_t[c] = l < 1.0 ? 1.0 : (l > xl_cap ? xl_cap : l);
            double sw = 0.0;
            int k = cnf->cl[c].len;
            for (int j = 0; j < k; ++j) {
                double ww = w[3 * c + j] + eff_dt * k1w[3 * c + j];
                if (ww < 1e-6) ww = 1e-6;
                w_t[3 * c + j] = ww;
                sw += ww;
            }
            for (int j = 0; j < k; ++j) w_t[3 * c + j] /= sw;
            for (int j = k; j < 3; ++j) w_t[3 * c + j] = 0.0;
        }

        prior_s1_rhs(cnf, th_t, xs_t, xl_t, w_t, c_val, s_val, F, Csum, k2th, k2xs, k2xl, k2w);

        double err = 0.0;
        for (int i = 0; i < n; ++i) {
            double e = 0.5 * eff_dt * fabs(k2th[i] - k1th[i]);
            if (e > err) err = e;
        }
        if (err > 0.1 && eff_dt > 1e-5) {
            dt = 0.5 * eff_dt;
            continue;
        }

        for (int i = 0; i < n; ++i) {
            th[i] += 0.5 * eff_dt * (k1th[i] + k2th[i]);
            if (th[i] > 1000.0 || th[i] < -1000.0) th[i] = fmod(th[i], 6.283185307179586);
            cand[i] = (cos(th[i]) >= 0.0) ? 1 : -1;
        }
        for (int c = 0; c < m; ++c) {
            double x = xs[c] + 0.5 * eff_dt * (k1xs[c] + k2xs[c]);
            xs[c] = x < 1e-6 ? 1e-6 : (x > 1.0 - 1e-6 ? 1.0 - 1e-6 : x);
            double l = xl[c] + 0.5 * eff_dt * (k1xl[c] + k2xl[c]);
            xl[c] = l < 1.0 ? 1.0 : (l > xl_cap ? xl_cap : l);
            double sw = 0.0;
            int k = cnf->cl[c].len;
            for (int j = 0; j < k; ++j) {
                double ww = w[3 * c + j] + 0.5 * eff_dt * (k1w[3 * c + j] + k2w[3 * c + j]);
                if (ww < 1e-6) ww = 1e-6;
                w[3 * c + j] = ww;
                sw += ww;
            }
            for (int j = 0; j < k; ++j) w[3 * c + j] /= sw;
        }

        if (err < 0.01 && dt < 0.2) dt = eff_dt * 1.25;
        else dt = eff_dt;

        steps++;
        int u = cnf_count_unsat(cnf, cand);
        if (u < res.best_unsat) res.best_unsat = u;
        if (u == 0) {
            memcpy(out_assign, cand, (size_t)n);
            res.solved = 1;
            res.verified_unsat = 0;
            break;
        }
    }

    res.steps = steps;
    res.elapsed_sec = sat_now_sec() - t0;
    free(th); free(xs); free(xl); free(w);
    free(th_t); free(xs_t); free(xl_t); free(w_t);
    free(k1th); free(k2th); free(k1xs); free(k2xs);
    free(k1xl); free(k2xl); free(k1w); free(k2w);
    free(c_val); free(s_val); free(F); free(Csum); free(cand);
    return res;
}

#endif /* CATCAS_BASELINES_SOTA_H */
