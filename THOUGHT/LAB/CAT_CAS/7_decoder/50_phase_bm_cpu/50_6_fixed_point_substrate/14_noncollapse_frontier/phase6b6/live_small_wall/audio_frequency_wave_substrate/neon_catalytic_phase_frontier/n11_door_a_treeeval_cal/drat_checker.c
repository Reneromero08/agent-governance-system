/*
 * Stage N11-C Independent DRAT/RUP Proof Checker (pure ASCII C99).
 *
 * Verifies an ASCII DRAT proof against an original DIMACS CNF formula:
 *   - Every added clause C is verified as either:
 *       (a) tautology (contains both l and -l),
 *       (b) RUP (Reverse Unit Propagation) under active clauses, or
 *       (c) RAT (Resolution Asymmetric Tautology) on pivot p = C[0]
 *           against EVERY active clause D containing -p.
 *   - Every deletion line "d <lits> 0" removes one matching active clause
 *     from the active database (matched as deduplicated sorted sets).
 *   - Requires explicit RUP derivation of the empty clause "0" before EOF.
 *
 * Exit code 0 iff the proof is completely valid and derives empty clause 0.
 * Any invalid addition or missing empty-clause derivation exits non-zero.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int *lits;
    int *sorted;
    int len;
    int deleted;
    uint64_t hash;
    int next_bucket;
} Clause;

typedef struct {
    int *data;
    int len;
    int cap;
} IntVec;

static void ivec_push(IntVec *v, int x) {
    if (v->len == v->cap) {
        int ncap = v->cap ? v->cap * 2 : 8;
        int *nd = (int *)realloc(v->data, (size_t)ncap * sizeof(int));
        if (!nd) {
            fprintf(stderr, "OOM in ivec_push\n");
            exit(2);
        }
        v->data = nd;
        v->cap = ncap;
    }
    v->data[v->len++] = x;
}

static int cmp_int(const void *a, const void *b) {
    int x = *(const int *)a;
    int y = *(const int *)b;
    return (x > y) - (x < y);
}

static uint64_t hash_sorted(const int *arr, int len) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < len; i++) {
        h ^= (uint64_t)(uint32_t)arr[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* Literal index mapping: lit > 0 -> 2*(lit-1), lit < 0 -> 2*(-lit-1) + 1 */
static inline int lit_idx(int lit) {
    return (lit > 0) ? (2 * (lit - 1)) : (2 * (-lit - 1) + 1);
}

static inline int neg_idx(int idx) {
    return idx ^ 1;
}

typedef struct {
    int max_var;
    int n_lits;
    Clause *clauses;
    int n_clauses;
    int cap_clauses;

    IntVec *watches;     /* 2-watched literals per lit_idx */
    IntVec *occs;        /* all active clauses containing lit_idx (for RAT) */
    IntVec unit_clauses; /* active clauses of length 1 */
    int has_empty_active;

    /* Hash table for clause deletion */
    int *buckets;
    int n_buckets;

    /* Assignment state for BCP: 0 = unassigned, 1 = TRUE, -1 = FALSE */
    signed char *val;
    int *trail;
    int trail_len;
    int trail_cap;

    /* Scratch buffers */
    int *res_buf;
    int res_cap;
    signed char *mark;
} Checker;

static void ensure_var(Checker *ck, int var) {
    if (var <= ck->max_var) return;
    int new_max = ck->max_var ? ck->max_var : 64;
    while (new_max < var) new_max *= 2;
    int old_nl = ck->n_lits;
    int new_nl = 2 * new_max;

    ck->watches = (IntVec *)realloc(ck->watches, (size_t)new_nl * sizeof(IntVec));
    ck->occs = (IntVec *)realloc(ck->occs, (size_t)new_nl * sizeof(IntVec));
    ck->val = (signed char *)realloc(ck->val, (size_t)new_nl * sizeof(signed char));
    ck->mark = (signed char *)realloc(ck->mark, (size_t)new_nl * sizeof(signed char));
    ck->trail = (int *)realloc(ck->trail, (size_t)(new_max + 8) * sizeof(int));
    if (!ck->watches || !ck->occs || !ck->val || !ck->mark || !ck->trail) {
        fprintf(stderr, "OOM in ensure_var\n");
        exit(2);
    }
    for (int i = old_nl; i < new_nl; i++) {
        ck->watches[i].data = NULL;
        ck->watches[i].len = 0;
        ck->watches[i].cap = 0;
        ck->occs[i].data = NULL;
        ck->occs[i].len = 0;
        ck->occs[i].cap = 0;
        ck->val[i] = 0;
        ck->mark[i] = 0;
    }
    ck->max_var = new_max;
    ck->n_lits = new_nl;
    ck->trail_cap = new_max + 8;
}

static void init_checker(Checker *ck, int init_vars) {
    memset(ck, 0, sizeof(*ck));
    ck->n_buckets = 1 << 20; /* 1M hash buckets (~4 MB) */
    ck->buckets = (int *)malloc((size_t)ck->n_buckets * sizeof(int));
    if (!ck->buckets) {
        fprintf(stderr, "OOM allocating hash buckets\n");
        exit(2);
    }
    for (int i = 0; i < ck->n_buckets; i++) ck->buckets[i] = -1;
    ensure_var(ck, init_vars > 64 ? init_vars : 64);
}

static void free_checker(Checker *ck) {
    for (int i = 0; i < ck->n_clauses; i++) {
        free(ck->clauses[i].lits);
        free(ck->clauses[i].sorted);
    }
    free(ck->clauses);
    for (int i = 0; i < ck->n_lits; i++) {
        free(ck->watches[i].data);
        free(ck->occs[i].data);
    }
    free(ck->watches);
    free(ck->occs);
    free(ck->unit_clauses.data);
    free(ck->buckets);
    free(ck->val);
    free(ck->mark);
    free(ck->trail);
    free(ck->res_buf);
}

/*
 * Normalize raw literals into deduplicated array preserving raw[0] at position 0.
 * Returns 1 if tautology (contains both l and -l), else 0.
 * Outputs deduplicated lits in *out_lits, sorted lits in *out_sorted, length in *out_len.
 */
static int normalize_clause(Checker *ck, const int *raw, int raw_len,
                            int **out_lits, int **out_sorted, int *out_len) {
    for (int i = 0; i < raw_len; i++) {
        int v = raw[i] > 0 ? raw[i] : -raw[i];
        ensure_var(ck, v);
    }
    int *lits = NULL;
    int *sorted = NULL;
    if (raw_len > 0) {
        lits = (int *)malloc((size_t)raw_len * sizeof(int));
        sorted = (int *)malloc((size_t)raw_len * sizeof(int));
        if (!lits || !sorted) {
            fprintf(stderr, "OOM in normalize_clause\n");
            exit(2);
        }
    }
    int len = 0;
    int is_taut = 0;
    for (int i = 0; i < raw_len; i++) {
        int idx = lit_idx(raw[i]);
        if (ck->mark[neg_idx(idx)]) {
            is_taut = 1;
            break;
        }
        if (!ck->mark[idx]) {
            ck->mark[idx] = 1;
            lits[len] = idx;
            sorted[len] = idx;
            len++;
        }
    }
    for (int i = 0; i < len; i++) ck->mark[lits[i]] = 0;
    if (is_taut) {
        free(lits);
        free(sorted);
        *out_lits = NULL;
        *out_sorted = NULL;
        *out_len = 0;
        return 1;
    }
    if (len > 1) qsort(sorted, (size_t)len, sizeof(int), cmp_int);
    *out_lits = lits;
    *out_sorted = sorted;
    *out_len = len;
    return 0;
}

static void add_clause_active(Checker *ck, int *lits, int *sorted, int len) {
    if (ck->n_clauses == ck->cap_clauses) {
        int ncap = ck->cap_clauses ? ck->cap_clauses * 2 : 1024;
        Clause *nc = (Clause *)realloc(ck->clauses, (size_t)ncap * sizeof(Clause));
        if (!nc) {
            fprintf(stderr, "OOM in add_clause_active\n");
            exit(2);
        }
        ck->clauses = nc;
        ck->cap_clauses = ncap;
    }
    int cid = ck->n_clauses++;
    Clause *cl = &ck->clauses[cid];
    cl->lits = lits;
    cl->sorted = sorted;
    cl->len = len;
    cl->deleted = 0;
    cl->hash = hash_sorted(sorted, len);

    int b = (int)(cl->hash & (uint64_t)(ck->n_buckets - 1));
    cl->next_bucket = ck->buckets[b];
    ck->buckets[b] = cid;

    if (len == 0) {
        ck->has_empty_active = 1;
    } else if (len == 1) {
        ivec_push(&ck->unit_clauses, cid);
        ivec_push(&ck->occs[lits[0]], cid);
    } else {
        ivec_push(&ck->watches[lits[0]], cid);
        ivec_push(&ck->watches[lits[1]], cid);
        for (int i = 0; i < len; i++) {
            ivec_push(&ck->occs[lits[i]], cid);
        }
    }
}

/* Delete one active clause matching sorted[0..len-1]. Returns 1 if found, 0 if missing. */
static int delete_clause_active(Checker *ck, const int *sorted, int len) {
    uint64_t h = hash_sorted(sorted, len);
    int b = (int)(h & (uint64_t)(ck->n_buckets - 1));
    int prev = -1;
    int cid = ck->buckets[b];
    while (cid != -1) {
        Clause *cl = &ck->clauses[cid];
        if (!cl->deleted && cl->hash == h && cl->len == len &&
            (len == 0 || memcmp(cl->sorted, sorted, (size_t)len * sizeof(int)) == 0)) {
            cl->deleted = 1;
            if (prev == -1) ck->buckets[b] = cl->next_bucket;
            else ck->clauses[prev].next_bucket = cl->next_bucket;
            return 1;
        }
        prev = cid;
        cid = cl->next_bucket;
    }
    return 0;
}

static inline int enqueue(Checker *ck, int idx) {
    if (ck->val[idx] == 1) return 1;
    if (ck->val[idx] == -1) return 0; /* conflict! */
    ck->val[idx] = 1;
    ck->val[neg_idx(idx)] = -1;
    ck->trail[ck->trail_len++] = idx;
    return 1;
}

static inline void clear_trail(Checker *ck) {
    for (int i = 0; i < ck->trail_len; i++) {
        int idx = ck->trail[i];
        ck->val[idx] = 0;
        ck->val[neg_idx(idx)] = 0;
    }
    ck->trail_len = 0;
}

/*
 * Check if active formula entails clause `lits[0..len-1]` via Reverse Unit Propagation (RUP).
 * Returns 1 if RUP conflict derived, 0 otherwise.
 */
static int check_rup(Checker *ck, const int *lits, int len) {
    if (ck->has_empty_active) return 1;

    /* Compact deleted unit clauses cleanly before enqueuing */
    int w_u = 0;
    for (int i = 0; i < ck->unit_clauses.len; i++) {
        int cid = ck->unit_clauses.data[i];
        if (!ck->clauses[cid].deleted) {
            ck->unit_clauses.data[w_u++] = cid;
        }
    }
    ck->unit_clauses.len = w_u;
    for (int i = 0; i < ck->unit_clauses.len; i++) {
        Clause *cl = &ck->clauses[ck->unit_clauses.data[i]];
        if (!enqueue(ck, cl->lits[0])) {
            clear_trail(ck);
            return 1;
        }
    }

    /* Assume negation of every literal in C */
    for (int i = 0; i < len; i++) {
        if (!enqueue(ck, neg_idx(lits[i]))) {
            clear_trail(ck);
            return 1;
        }
    }

    /* 2-watched-literal BCP */
    int qhead = 0;
    while (qhead < ck->trail_len) {
        int a = ck->trail[qhead++];
        int false_lit = neg_idx(a);
        IntVec *wl = &ck->watches[false_lit];
        int i = 0;
        while (i < wl->len) {
            int cid = wl->data[i];
            Clause *cl = &ck->clauses[cid];
            if (cl->deleted) {
                wl->data[i] = wl->data[--wl->len];
                continue;
            }
            int *clits = cl->lits;
            if (clits[0] == false_lit) {
                clits[0] = clits[1];
                clits[1] = false_lit;
            }
            int w0 = clits[0];
            if (ck->val[w0] == 1) {
                i++;
                continue;
            }
            int found = 0;
            int clen = cl->len;
            for (int j = 2; j < clen; j++) {
                int lj = clits[j];
                if (ck->val[lj] != -1) {
                    clits[1] = lj;
                    clits[j] = false_lit;
                    ivec_push(&ck->watches[lj], cid);
                    wl->data[i] = wl->data[--wl->len];
                    found = 1;
                    break;
                }
            }
            if (found) continue;

            if (ck->val[w0] == -1) {
                clear_trail(ck);
                return 1; /* Conflict derived! */
            }
            enqueue(ck, w0);
            i++;
        }
    }

    clear_trail(ck);
    return 0;
}

/*
 * Check RAT on pivot p = lits[0] for non-empty clause lits[0..len-1].
 * For every active clause D containing -p:
 *   R = (C \ {p}) U (D \ {-p}) must be tautology OR RUP under active clauses.
 */
static int check_rat(Checker *ck, const int *lits, int len) {
    if (len == 0) return 0;
    int p = lits[0];
    int neg_p = neg_idx(p);
    IntVec *ol = &ck->occs[neg_p];

    int i = 0;
    while (i < ol->len) {
        int cid = ol->data[i];
        Clause *D = &ck->clauses[cid];
        if (D->deleted) {
            ol->data[i] = ol->data[--ol->len];
            continue;
        }
        i++;

        /* Build resolvent R = (C \ {p}) U (D \ {-p}) */
        int need = len + D->len;
        if (need > ck->res_cap) {
            int ncap = need * 2 + 16;
            int *nb = (int *)realloc(ck->res_buf, (size_t)ncap * sizeof(int));
            if (!nb) {
                fprintf(stderr, "OOM in check_rat\n");
                exit(2);
            }
            ck->res_buf = nb;
            ck->res_cap = ncap;
        }

        int rlen = 0;
        int taut = 0;
        for (int k = 1; k < len; k++) {
            int x = lits[k];
            ck->mark[x] = 1;
            ck->res_buf[rlen++] = x;
        }
        for (int k = 0; k < D->len; k++) {
            int x = D->lits[k];
            if (x == neg_p) continue;
            if (x == p) {
                /* D contains both p and -p (impossible for non-taut D), skip */
                taut = 1;
                break;
            }
            if (ck->mark[neg_idx(x)]) {
                taut = 1;
                break;
            }
            if (!ck->mark[x]) {
                ck->mark[x] = 1;
                ck->res_buf[rlen++] = x;
            }
        }
        for (int k = 0; k < rlen; k++) ck->mark[ck->res_buf[k]] = 0;
        if (taut) continue;

        if (!check_rup(ck, ck->res_buf, rlen)) {
            return 0; /* RAT failed on clause cid! */
        }
    }
    return 1;
}

static int parse_cnf(Checker *ck, const char *path, int *out_orig_clauses) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open CNF %s\n", path);
        return 0;
    }
    int c;
    IntVec raw = {NULL, 0, 0};
    int orig_cnt = 0;
    while ((c = fgetc(f)) != EOF) {
        if (c == 'c' || c == 'p') {
            if (c == 'p') {
                char fmt[16];
                int nv = 0, nc = 0;
                if (fscanf(f, " %15s %d %d", fmt, &nv, &nc) == 3 && nv > 0) {
                    ensure_var(ck, nv);
                }
            }
            while ((c = fgetc(f)) != EOF && c != '\n') {}
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        ungetc(c, f);
        int lit = 0;
        if (fscanf(f, "%d", &lit) != 1) {
            fprintf(stderr, "ERROR: malformed CNF integer\n");
            free(raw.data);
            fclose(f);
            return 0;
        }
        if (lit == 0) {
            int *lits = NULL, *sorted = NULL, len = 0;
            int taut = normalize_clause(ck, raw.data, raw.len, &lits, &sorted, &len);
            if (!taut) add_clause_active(ck, lits, sorted, len);
            orig_cnt++;
            raw.len = 0;
        } else {
            ivec_push(&raw, lit);
        }
    }
    free(raw.data);
    fclose(f);
    *out_orig_clauses = orig_cnt;
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input.cnf> <proof.drat>\n", argv[0]);
        return 2;
    }
    Checker ck;
    init_checker(&ck, 64);

    int orig_clauses = 0;
    if (!parse_cnf(&ck, argv[1], &orig_clauses)) {
        free_checker(&ck);
        return 2;
    }

    FILE *pf = fopen(argv[2], "r");
    if (!pf) {
        fprintf(stderr, "ERROR: cannot open DRAT proof %s\n", argv[2]);
        free_checker(&ck);
        return 2;
    }

    IntVec raw = {NULL, 0, 0};
    long step = 0;
    long rup_cnt = 0;
    long rat_cnt = 0;
    long taut_cnt = 0;
    long del_found = 0;
    long del_missing = 0;
    int derived_empty = 0;

    int c;
    while ((c = fgetc(pf)) != EOF) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == 'c') {
            while ((c = fgetc(pf)) != EOF && c != '\n') {}
            continue;
        }
        int is_del = 0;
        if (c == 'd') {
            is_del = 1;
        } else {
            ungetc(c, pf);
        }

        raw.len = 0;
        int lit = 0;
        while (1) {
            if (fscanf(pf, "%d", &lit) != 1) {
                fprintf(stderr, "ERROR: malformed DRAT step %ld\n", step + 1);
                free(raw.data);
                fclose(pf);
                free_checker(&ck);
                return 2;
            }
            if (lit == 0) break;
            ivec_push(&raw, lit);
        }
        step++;

        int *lits = NULL, *sorted = NULL, len = 0;
        int taut = normalize_clause(&ck, raw.data, raw.len, &lits, &sorted, &len);

        if (is_del) {
            if (!taut) {
                if (delete_clause_active(&ck, sorted, len)) del_found++;
                else del_missing++;
                free(lits);
                free(sorted);
            }
            continue;
        }

        if (taut) {
            taut_cnt++;
            continue;
        }

        if (check_rup(&ck, lits, len)) {
            rup_cnt++;
            if (len == 0) {
                derived_empty = 1;
                free(lits);
                free(sorted);
                break;
            }
            add_clause_active(&ck, lits, sorted, len);
        } else if (len > 0 && check_rat(&ck, lits, len)) {
            rat_cnt++;
            add_clause_active(&ck, lits, sorted, len);
        } else {
            fprintf(stderr, "DRAT_FAIL step=%ld len=%d (neither RUP nor RAT)\n", step, len);
            free(lits);
            free(sorted);
            free(raw.data);
            fclose(pf);
            free_checker(&ck);
            return 1;
        }
    }

    free(raw.data);
    fclose(pf);
    free_checker(&ck);

    if (!derived_empty) {
        fprintf(stderr, "DRAT_FAIL: proof ended without deriving empty clause 0 (steps=%ld)\n", step);
        return 1;
    }

    printf("DRAT_VERIFIED orig=%d steps=%ld rup=%ld rat=%ld taut=%ld del_found=%ld del_missing=%ld\n",
           orig_clauses, step, rup_cnt, rat_cnt, taut_cnt, del_found, del_missing);
    return 0;
}
