/*
 * n9a_common.h
 *
 * Stage N9-A general arbitrary-clause-length CNF representation, exact DIMACS I/O,
 * deterministic zero-cheat generators (Factoring Tseitin multiplier matching N7,
 * Barthel quiet-planted 3-SAT, 3-regular Tseitin expanders, canonical PHP(m,m-1),
 * Balanced-XOR-3SAT hybrids, Random 3-SAT), and shared benchmark harness.
 */

#ifndef N9A_COMMON_H
#define N9A_COMMON_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* Literal encoding: var = lit >> 1, is_neg = lit & 1, sign = (lit & 1) ? -1 : +1, neg(lit) = lit ^ 1 */
static inline int lit_make(int var, int sign) { return (var << 1) | (sign < 0 ? 1 : 0); }
static inline int lit_var(int lit) { return lit >> 1; }
static inline int lit_sign(int lit) { return (lit & 1) ? -1 : 1; }
static inline int lit_neg(int lit) { return lit ^ 1; }
static inline int lit_from_dimacs(int d) { return ((abs(d) - 1) << 1) | (d < 0 ? 1 : 0); }
static inline int lit_to_dimacs(int l) { return (l & 1) ? -((l >> 1) + 1) : ((l >> 1) + 1); }

typedef struct {
    int n;
    int m;
    int total_lits;
    int max_cl_len;
    int *cl_off;   /* length m + 1 */
    int *cl_lits;  /* length total_lits */
    /* CSR variable-to-clause occurrence lists */
    int *occ_off;  /* length n + 1 */
    int *occ_cl;   /* length total_lits */
    int *occ_lit;  /* length total_lits */
} CNF;

typedef struct {
    int solved;
    int unsat_proven;
    int verified_unsat;
    double elapsed_sec;
    uint64_t steps;
    int best_unsat;
} SolveResult;

static inline double sat_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint64_t sat_rng_next(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double sat_rng_u01(uint64_t *st) {
    return (double)(sat_rng_next(st) >> 11) * (1.0 / 9007199254740992.0);
}

static void cnf_build_index(CNF *cnf) {
    free(cnf->occ_off); free(cnf->occ_cl); free(cnf->occ_lit);
    cnf->occ_off = (int*)calloc((size_t)(cnf->n + 1), sizeof(int));
    int max_l = 0;
    for (int c = 0; c < cnf->m; ++c) {
        int a = cnf->cl_off[c], b = cnf->cl_off[c + 1];
        if (b - a > max_l) max_l = b - a;
        for (int p = a; p < b; ++p) {
            int v = lit_var(cnf->cl_lits[p]);
            cnf->occ_off[v + 1]++;
        }
    }
    cnf->max_cl_len = max_l;
    for (int v = 0; v < cnf->n; ++v) cnf->occ_off[v + 1] += cnf->occ_off[v];
    cnf->total_lits = cnf->cl_off[cnf->m];
    int tot = cnf->total_lits > 0 ? cnf->total_lits : 1;
    cnf->occ_cl  = (int*)malloc((size_t)tot * sizeof(int));
    cnf->occ_lit = (int*)malloc((size_t)tot * sizeof(int));
    int *cur = (int*)malloc((size_t)(cnf->n > 0 ? cnf->n : 1) * sizeof(int));
    if (cnf->n > 0) memcpy(cur, cnf->occ_off, (size_t)cnf->n * sizeof(int));
    for (int c = 0; c < cnf->m; ++c) {
        for (int p = cnf->cl_off[c]; p < cnf->cl_off[c + 1]; ++p) {
            int l = cnf->cl_lits[p];
            int v = lit_var(l);
            int idx = cur[v]++;
            cnf->occ_cl[idx] = c;
            cnf->occ_lit[idx] = l;
        }
    }
    free(cur);
}

static void cnf_free(CNF *cnf) {
    free(cnf->cl_off); free(cnf->cl_lits);
    free(cnf->occ_off); free(cnf->occ_cl); free(cnf->occ_lit);
    memset(cnf, 0, sizeof(*cnf));
}

/* Exact zero-cheat arbitrary-length clause verifier: assign[v] in {-1, +1} */
static int cnf_count_unsat(const CNF *cnf, const int8_t *assign) {
    int unsat = 0;
    for (int c = 0; c < cnf->m; ++c) {
        int sat = 0;
        for (int p = cnf->cl_off[c]; p < cnf->cl_off[c + 1]; ++p) {
            int l = cnf->cl_lits[p];
            if (assign[lit_var(l)] == lit_sign(l)) { sat = 1; break; }
        }
        if (!sat) unsat++;
    }
    return unsat;
}

/* Dynamic CNF builder supporting arbitrary clause length */
typedef struct {
    int n, m, m_cap;
    int *cl_off;
    int *lits;
    int l_len, l_cap;
} CnfBuilder;

static void cb_init(CnfBuilder *b, int init_n) {
    memset(b, 0, sizeof(*b));
    b->n = init_n;
    b->m_cap = 256;
    b->cl_off = (int*)malloc((size_t)(b->m_cap + 1) * sizeof(int));
    b->cl_off[0] = 0;
    b->l_cap = 1024;
    b->lits = (int*)malloc((size_t)b->l_cap * sizeof(int));
}

static void cb_add_clause_dimacs(CnfBuilder *b, const int *dlits, int len) {
    if (b->m + 1 >= b->m_cap) {
        b->m_cap *= 2;
        b->cl_off = (int*)realloc(b->cl_off, (size_t)(b->m_cap + 1) * sizeof(int));
    }
    if (b->l_len + len > b->l_cap) {
        while (b->l_len + len > b->l_cap) b->l_cap *= 2;
        b->lits = (int*)realloc(b->lits, (size_t)b->l_cap * sizeof(int));
    }
    for (int i = 0; i < len; ++i) {
        int d = dlits[i];
        int v = abs(d);
        if (v > b->n) b->n = v;
        b->lits[b->l_len++] = lit_from_dimacs(d);
    }
    b->m++;
    b->cl_off[b->m] = b->l_len;
}

static void cb_add_clause_lits(CnfBuilder *b, const int *lits, int len) {
    if (b->m + 1 >= b->m_cap) {
        b->m_cap *= 2;
        b->cl_off = (int*)realloc(b->cl_off, (size_t)(b->m_cap + 1) * sizeof(int));
    }
    if (b->l_len + len > b->l_cap) {
        while (b->l_len + len > b->l_cap) b->l_cap *= 2;
        b->lits = (int*)realloc(b->lits, (size_t)b->l_cap * sizeof(int));
    }
    for (int i = 0; i < len; ++i) b->lits[b->l_len++] = lits[i];
    b->m++;
    b->cl_off[b->m] = b->l_len;
}

static void cb_add3(CnfBuilder *b, int l0, int l1, int l2) {
    int tmp[3], k = 0;
    if (l0 != 0) tmp[k++] = l0;
    if (l1 != 0) tmp[k++] = l1;
    if (l2 != 0) tmp[k++] = l2;
    cb_add_clause_dimacs(b, tmp, k);
}

static int cb_new_var(CnfBuilder *b) { return ++b->n; } /* 1-indexed */

static void cb_finish(CnfBuilder *b, CNF *cnf) {
    memset(cnf, 0, sizeof(*cnf));
    cnf->n = b->n;
    cnf->m = b->m;
    cnf->total_lits = b->l_len;
    cnf->cl_off = b->cl_off;
    cnf->cl_lits = b->lits;
    b->cl_off = NULL;
    b->lits = NULL;
    cnf_build_index(cnf);
}

static int cnf_save_dimacs(const CNF *cnf, const char *path) {
    FILE *fp = fopen(path, "w");
    if (!fp) return -1;
    fprintf(fp, "p cnf %d %d\n", cnf->n, cnf->m);
    for (int c = 0; c < cnf->m; ++c) {
        for (int p = cnf->cl_off[c]; p < cnf->cl_off[c + 1]; ++p) {
            fprintf(fp, "%d ", lit_to_dimacs(cnf->cl_lits[p]));
        }
        fprintf(fp, "0\n");
    }
    fclose(fp);
    return 0;
}

static int cnf_load_dimacs(CNF *cnf, const char *path) {
    memset(cnf, 0, sizeof(*cnf));
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    CnfBuilder b;
    cb_init(&b, 0);
    int header_n = 0, header_m = 0;
    int *cur = (int*)malloc(256 * sizeof(int));
    int cur_len = 0, cur_cap = 256;
    char line[65536];
    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == 'c' || *p == '\n' || *p == '\r' || *p == '\0') continue;
        if (*p == 'p') {
            if (sscanf(p, "p cnf %d %d", &header_n, &header_m) != 2) {
                free(cur); free(b.cl_off); free(b.lits); fclose(fp); return -1;
            }
            b.n = header_n;
            continue;
        }
        while (*p) {
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
            if (!*p || *p == '%') break;
            char *endp = NULL;
            long val = strtol(p, &endp, 10);
            if (endp == p) break;
            p = endp;
            if (val == 0) {
                cb_add_clause_lits(&b, cur, cur_len);
                cur_len = 0;
            } else {
                int v = (int)(val > 0 ? val : -val);
                if (v > b.n) b.n = v;
                if (cur_len >= cur_cap) {
                    cur_cap *= 2;
                    cur = (int*)realloc(cur, (size_t)cur_cap * sizeof(int));
                }
                cur[cur_len++] = lit_from_dimacs((int)val);
            }
        }
    }
    if (cur_len > 0) cb_add_clause_lits(&b, cur, cur_len);
    free(cur);
    fclose(fp);
    cb_finish(&b, cnf);
    return 0;
}

/* ============================================================================
 * GENERATORS (ZERO WITNESS LEAKAGE)
 * ============================================================================ */

static void gen_random_3sat(CNF *cnf, int n, int m, uint64_t seed) {
    CnfBuilder b; cb_init(&b, n);
    uint64_t rng = seed;
    for (int c = 0; c < m; ++c) {
        int v0 = (int)(sat_rng_next(&rng) % (uint64_t)n);
        int v1, v2;
        do { v1 = (int)(sat_rng_next(&rng) % (uint64_t)n); } while (v1 == v0);
        do { v2 = (int)(sat_rng_next(&rng) % (uint64_t)n); } while (v2 == v0 || v2 == v1);
        int ls[3] = {
            lit_make(v0, (sat_rng_next(&rng) & 1) ? 1 : -1),
            lit_make(v1, (sat_rng_next(&rng) & 1) ? 1 : -1),
            lit_make(v2, (sat_rng_next(&rng) & 1) ? 1 : -1)
        };
        cb_add_clause_lits(&b, ls, 3);
    }
    cb_finish(&b, cnf);
}

static void gen_barthel_3sat(CNF *cnf, int n, int m, double p0, uint64_t seed) {
    CnfBuilder b; cb_init(&b, n);
    uint64_t rng = seed;
    int8_t *planted = (int8_t*)malloc((size_t)n);
    for (int v = 0; v < n; ++v) planted[v] = (sat_rng_next(&rng) & 1) ? 1 : -1;

    double q1 = 0.5 + p0;
    double q2 = 0.5 - 2.0 * p0;
    for (int c = 0; c < m; ++c) {
        int v[3];
        v[0] = (int)(sat_rng_next(&rng) % (uint64_t)n);
        do { v[1] = (int)(sat_rng_next(&rng) % (uint64_t)n); } while (v[1] == v[0]);
        do { v[2] = (int)(sat_rng_next(&rng) % (uint64_t)n); } while (v[2] == v[0] || v[2] == v[1]);
        double u = sat_rng_u01(&rng);
        int n_sat = (u < q1) ? 1 : ((u < q1 + q2) ? 2 : 3);
        int perm[3] = {0, 1, 2};
        for (int i = 2; i > 0; --i) {
            int j = (int)(sat_rng_next(&rng) % (uint64_t)(i + 1));
            int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        int ls[3];
        for (int i = 0; i < 3; ++i) {
            int idx = perm[i];
            int s = (i < n_sat) ? planted[v[idx]] : -planted[v[idx]];
            ls[idx] = lit_make(v[idx], s);
        }
        cb_add_clause_lits(&b, ls, 3);
    }
    memset(planted, 0, (size_t)n);
    free(planted);
    cb_finish(&b, cnf);
}

/* Exact N7 Tseitin multiplier encoding for factoring N = p * q (public N, kp, kq only) */
static int cb_and_g(CnfBuilder *b, int x, int y) {
    int z = cb_new_var(b);
    cb_add3(b, -z, x, 0);
    cb_add3(b, -z, y, 0);
    cb_add3(b, z, -x, -y);
    return z;
}
static int cb_xor2_g(CnfBuilder *b, int x, int y) {
    int z = cb_new_var(b);
    cb_add3(b, -z, -x, -y);
    cb_add3(b, -z,  x,  y);
    cb_add3(b,  z, -x,  y);
    cb_add3(b,  z,  x, -y);
    return z;
}
static void cb_half_adder_g(CnfBuilder *b, int x, int y, int *sum, int *carry) {
    *sum = cb_xor2_g(b, x, y);
    *carry = cb_and_g(b, x, y);
}
static void cb_full_adder_g(CnfBuilder *b, int x, int y, int cin, int *sum, int *carry) {
    int t = cb_xor2_g(b, x, y);
    *sum = cb_xor2_g(b, t, cin);
    int c1 = cb_and_g(b, x, y);
    int c2 = cb_and_g(b, t, cin);
    int co = cb_new_var(b);
    cb_add3(b, -c1, co, 0);
    cb_add3(b, -c2, co, 0);
    cb_add3(b, -co, c1, c2);
    *carry = co;
}

static void gen_factoring_cnf(CNF *cnf, uint64_t N, int kp, int kq) {
    CnfBuilder b; cb_init(&b, 0);
    int *p = (int*)malloc((size_t)kp * sizeof(int));
    int *q = (int*)malloc((size_t)kq * sizeof(int));
    for (int i = 0; i < kp; ++i) p[i] = cb_new_var(&b);
    for (int j = 0; j < kq; ++j) q[j] = cb_new_var(&b);

    cb_add3(&b, p[0], 0, 0);
    cb_add3(&b, p[kp - 1], 0, 0);
    cb_add3(&b, q[0], 0, 0);
    cb_add3(&b, q[kq - 1], 0, 0);

    int nb = kp + kq;
    int *col_bits[80];
    int col_len[80] = {0};
    for (int k = 0; k < nb + 2; ++k) col_bits[k] = (int*)malloc(128 * sizeof(int));

    for (int i = 0; i < kp; ++i) {
        for (int j = 0; j < kq; ++j) {
            int pp = cb_and_g(&b, p[i], q[j]);
            col_bits[i + j][col_len[i + j]++] = pp;
        }
    }

    int out_bit[80] = {0};
    for (int col = 0; col < nb; ++col) {
        while (col_len[col] > 1) {
            if (col_len[col] >= 3) {
                int x = col_bits[col][--col_len[col]];
                int y = col_bits[col][--col_len[col]];
                int z = col_bits[col][--col_len[col]];
                int s, co;
                cb_full_adder_g(&b, x, y, z, &s, &co);
                col_bits[col][col_len[col]++] = s;
                col_bits[col + 1][col_len[col + 1]++] = co;
            } else {
                int x = col_bits[col][--col_len[col]];
                int y = col_bits[col][--col_len[col]];
                int s, co;
                cb_half_adder_g(&b, x, y, &s, &co);
                col_bits[col][col_len[col]++] = s;
                col_bits[col + 1][col_len[col + 1]++] = co;
            }
        }
        if (col_len[col] > 0) {
            out_bit[col] = col_bits[col][0];
            int target = (int)((N >> col) & 1ULL);
            cb_add3(&b, target ? out_bit[col] : -out_bit[col], 0, 0);
        }
    }
    for (int j = 0; j < col_len[nb]; ++j) {
        cb_add3(&b, -col_bits[nb][j], 0, 0);
    }
    for (int k = 0; k < nb + 2; ++k) free(col_bits[k]);
    free(p); free(q);
    cb_finish(&b, cnf);
}

static int cnf_verify_factoring(const CNF *cnf, const int8_t *assign,
                                uint64_t N, int kp, int kq,
                                uint64_t *p_out, uint64_t *q_out) {
    if (cnf_count_unsat(cnf, assign) != 0) return 0;
    uint64_t pv = 0, qv = 0;
    for (int i = 0; i < kp; ++i) if (assign[i] > 0) pv |= (1ULL << i);
    for (int j = 0; j < kq; ++j) if (assign[kp + j] > 0) qv |= (1ULL << j);
    if (p_out) *p_out = pv;
    if (q_out) *q_out = qv;
    return (pv > 1 && qv > 1 && pv < N && qv < N && pv * qv == N) ? 1 : 0;
}

/* Connected random simple 3-regular expander Tseitin formula:
 * n_v vertices (even), n_e = 3*n_v/2 variables, 4*n_v 3-CNF clauses.
 * odd_charge == 0 -> SAT (even total charge); odd_charge == 1 -> UNSAT (odd total charge). */
static void gen_tseitin_3reg_expander(CNF *cnf, int n_v, int odd_charge, uint64_t seed) {
    uint64_t rng = seed;
    int n_e = (3 * n_v) / 2;
    int *stubs = (int*)malloc((size_t)(3 * n_v) * sizeof(int));
    int *inc = (int*)malloc((size_t)(3 * n_v) * sizeof(int));
    int *deg = (int*)malloc((size_t)n_v * sizeof(int));
    int *adj_v = (int*)malloc((size_t)(3 * n_v) * sizeof(int));
    int *bfs_q = (int*)malloc((size_t)n_v * sizeof(int));
    uint8_t *vis = (uint8_t*)malloc((size_t)n_v);

    while (1) {
        for (int v = 0; v < n_v; ++v) {
            stubs[3 * v] = v; stubs[3 * v + 1] = v; stubs[3 * v + 2] = v;
        }
        for (int i = 3 * n_v - 1; i > 0; --i) {
            int j = (int)(sat_rng_next(&rng) % (uint64_t)(i + 1));
            int t = stubs[i]; stubs[i] = stubs[j]; stubs[j] = t;
        }
        memset(deg, 0, (size_t)n_v * sizeof(int));
        int simple = 1;
        for (int e = 0; e < n_e; ++e) {
            int u = stubs[2 * e], w = stubs[2 * e + 1];
            if (u == w) { simple = 0; break; }
            for (int k = 0; k < deg[u]; ++k) if (adj_v[3 * u + k] == w) { simple = 0; break; }
            if (!simple) break;
            adj_v[3 * u + deg[u]] = w; inc[3 * u + deg[u]] = e; deg[u]++;
            adj_v[3 * w + deg[w]] = u; inc[3 * w + deg[w]] = e; deg[w]++;
        }
        if (!simple) continue;
        /* Check connectivity via BFS */
        memset(vis, 0, (size_t)n_v);
        int qh = 0, qt = 0;
        vis[0] = 1; bfs_q[qt++] = 0;
        while (qh < qt) {
            int u = bfs_q[qh++];
            for (int k = 0; k < 3; ++k) {
                int w = adj_v[3 * u + k];
                if (!vis[w]) { vis[w] = 1; bfs_q[qt++] = w; }
            }
        }
        if (qt == n_v) break;
    }

    int *charge = (int*)malloc((size_t)n_v * sizeof(int));
    int parity = 0;
    for (int v = 0; v < n_v - 1; ++v) {
        charge[v] = (int)(sat_rng_next(&rng) & 1ULL);
        parity ^= charge[v];
    }
    charge[n_v - 1] = parity ^ (odd_charge & 1);

    CnfBuilder b; cb_init(&b, n_e);
    for (int v = 0; v < n_v; ++v) {
        int e0 = inc[3 * v], e1 = inc[3 * v + 1], e2 = inc[3 * v + 2];
        int rhs = charge[v];
        for (int mask = 0; mask < 8; ++mask) {
            int a0 = (mask >> 0) & 1, a1 = (mask >> 1) & 1, a2 = (mask >> 2) & 1;
            if ((a0 ^ a1 ^ a2) != rhs) {
                int ls[3] = {
                    lit_make(e0, a0 ? -1 : 1),
                    lit_make(e1, a1 ? -1 : 1),
                    lit_make(e2, a2 ? -1 : 1)
                };
                cb_add_clause_lits(&b, ls, 3);
            }
        }
    }
    cb_finish(&b, cnf);
    free(stubs); free(inc); free(deg); free(adj_v); free(bfs_q); free(vis); free(charge);
}

/* Standard canonical Pigeonhole Principle PHP(pigeons, holes) UNSAT */
static void gen_php_cnf(CNF *cnf, int pigeons, int holes) {
    CnfBuilder b; cb_init(&b, pigeons * holes);
    int *cl = (int*)malloc((size_t)holes * sizeof(int));
    /* Each pigeon i in 0..pigeons-1 must sit in at least one hole j in 0..holes-1 */
    for (int i = 0; i < pigeons; ++i) {
        for (int j = 0; j < holes; ++j) {
            cl[j] = lit_make(i * holes + j, 1);
        }
        cb_add_clause_lits(&b, cl, holes);
    }
    /* No two pigeons i < i' share hole j */
    for (int j = 0; j < holes; ++j) {
        for (int i = 0; i < pigeons; ++i) {
            for (int ip = i + 1; ip < pigeons; ++ip) {
                int bin[2] = {
                    lit_make(i * holes + j, -1),
                    lit_make(ip * holes + j, -1)
                };
                cb_add_clause_lits(&b, bin, 2);
            }
        }
    }
    free(cl);
    cb_finish(&b, cnf);
}

/* Balanced-XOR-3SAT Hybrid (SAT):
 * 50% 3-XOR clauses (m_xor = n/2 equations -> 2*n clauses) +
 * 50% zero-bias planted 3-SAT clauses (m_3sat = 2*n clauses, Barthel p0=0.08).
 * Hidden planted witness immediately wiped! */
static void gen_balanced_xor_3sat(CNF *cnf, int n, uint64_t seed) {
    CnfBuilder b; cb_init(&b, n);
    uint64_t rng = seed;
    int8_t *planted = (int8_t*)malloc((size_t)n);
    for (int v = 0; v < n; ++v) planted[v] = (sat_rng_next(&rng) & 1) ? 1 : -1;

    int m_xor = n / 2;
    int m_sat = 2 * n;
    for (int e = 0; e < m_xor; ++e) {
        int v0 = (int)(sat_rng_next(&rng) % (uint64_t)n);
        int v1, v2;
        do { v1 = (int)(sat_rng_next(&rng) % (uint64_t)n); } while (v1 == v0);
        do { v2 = (int)(sat_rng_next(&rng) % (uint64_t)n); } while (v2 == v0 || v2 == v1);
        int rhs = ((planted[v0] > 0) ? 1 : 0) ^ ((planted[v1] > 0) ? 1 : 0) ^ ((planted[v2] > 0) ? 1 : 0);
        for (int mask = 0; mask < 8; ++mask) {
            int a0 = (mask >> 0) & 1, a1 = (mask >> 1) & 1, a2 = (mask >> 2) & 1;
            if ((a0 ^ a1 ^ a2) != rhs) {
                int ls[3] = {
                    lit_make(v0, a0 ? -1 : 1),
                    lit_make(v1, a1 ? -1 : 1),
                    lit_make(v2, a2 ? -1 : 1)
                };
                cb_add_clause_lits(&b, ls, 3);
            }
        }
    }

    double p0 = 0.08, q1 = 0.5 + p0, q2 = 0.5 - 2.0 * p0;
    for (int c = 0; c < m_sat; ++c) {
        int v[3];
        v[0] = (int)(sat_rng_next(&rng) % (uint64_t)n);
        do { v[1] = (int)(sat_rng_next(&rng) % (uint64_t)n); } while (v[1] == v[0]);
        do { v[2] = (int)(sat_rng_next(&rng) % (uint64_t)n); } while (v[2] == v[0] || v[2] == v[1]);
        double u = sat_rng_u01(&rng);
        int n_sat = (u < q1) ? 1 : ((u < q1 + q2) ? 2 : 3);
        int perm[3] = {0, 1, 2};
        for (int i = 2; i > 0; --i) {
            int j = (int)(sat_rng_next(&rng) % (uint64_t)(i + 1));
            int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        int ls[3];
        for (int i = 0; i < 3; ++i) {
            int idx = perm[i];
            int s = (i < n_sat) ? planted[v[idx]] : -planted[v[idx]];
            ls[idx] = lit_make(v[idx], s);
        }
        cb_add_clause_lits(&b, ls, 3);
    }

    memset(planted, 0, (size_t)n);
    free(planted);
    cb_finish(&b, cnf);
}

/* ============================================================================
 * SHARED ZERO-CHEAT BENCHMARK HARNESS
 * ============================================================================ */

typedef struct {
    char id[128];
    char family[32];
    char path[512];
    int size_param;
    int n;
    int m;
    int is_unsat;
    uint64_t N_fact;
    int kp, kq;
} HarnessEntry;

typedef SolveResult (*HarnessSolverFn)(const CNF*, int8_t*, double, uint64_t);

typedef struct {
    const char *name;
    HarnessSolverFn fn;
} HarnessSolver;

static int harness_cmp_dbl(const void *a, const void *b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static HarnessEntry *harness_load_manifest(const char *corpus_dir, int *out_count) {
    char man_path[512];
    snprintf(man_path, sizeof(man_path), "%s/manifest.csv", corpus_dir);
    FILE *fp = fopen(man_path, "r");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", man_path); exit(1); }
    HarnessEntry *arr = NULL;
    int cnt = 0, cap = 0;
    char line[1024];
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); *out_count = 0; return NULL; }
    while (fgets(line, sizeof(line), fp)) {
        HarnessEntry e;
        memset(&e, 0, sizeof(e));
        char rel[256];
        unsigned long long nf = 0;
        if (sscanf(line, "%127[^,],%31[^,],%d,%d,%d,%d,%llu,%d,%d,%255s",
                   e.id, e.family, &e.size_param, &e.n, &e.m, &e.is_unsat,
                   &nf, &e.kp, &e.kq, rel) == 10) {
            e.N_fact = (uint64_t)nf;
            snprintf(e.path, sizeof(e.path), "%s/%s", corpus_dir, rel);
            if (cnt >= cap) {
                cap = cap ? cap * 2 : 256;
                arr = (HarnessEntry*)realloc(arr, (size_t)cap * sizeof(HarnessEntry));
            }
            arr[cnt++] = e;
        }
    }
    fclose(fp);
    *out_count = cnt;
    return arr;
}

static int harness_run_suite(const char *corpus_dir, const char *out_json,
                             const char *witness_jsonl, double timeout_sec,
                             double fact36_timeout_sec,
                             const HarnessSolver *solvers, int n_solvers,
                             const char *only_solver, const char *only_family) {
    int n_entries = 0;
    HarnessEntry *entries = harness_load_manifest(corpus_dir, &n_entries);
    printf("[HARNESS] Loaded %d instances from %s (timeout=%.2fs, fact36_tmo=%.2fs)\n",
           n_entries, corpus_dir, timeout_sec, fact36_timeout_sec);

    FILE *jf = fopen(out_json, "w");
    if (!jf) { fprintf(stderr, "Cannot open %s\n", out_json); free(entries); return 1; }
    FILE *wf = witness_jsonl ? fopen(witness_jsonl, "w") : NULL;
    fprintf(jf, "{\n  \"timeout_sec\": %.3f,\n  \"fact36_timeout_sec\": %.3f,\n  \"results\": [\n",
            timeout_sec, fact36_timeout_sec);
    int first_json = 1;

    for (int s = 0; s < n_solvers; ++s) {
        if (only_solver && strcmp(solvers[s].name, only_solver) != 0) continue;
        printf("\n==================== SOLVER: %s ====================\n", solvers[s].name);
        printf("%-20s %6s | %8s | %10s | %10s | %10s | %s\n",
               "Family", "Size", "Solved", "MedTime(s)", "MedSteps", "AvgBestU", "Verify");
        fflush(stdout);

        int idx = 0;
        while (idx < n_entries) {
            const char *fam = entries[idx].family;
            int sz = entries[idx].size_param;
            int end = idx;
            while (end < n_entries && strcmp(entries[end].family, fam) == 0 && entries[end].size_param == sz) end++;
            if (only_family && strcmp(fam, only_family) != 0) { idx = end; continue; }
            int cnt = end - idx;

            double *times = (double*)malloc((size_t)cnt * sizeof(double));
            double *utimes = (double*)malloc((size_t)cnt * sizeof(double));
            double *steps = (double*)malloc((size_t)cnt * sizeof(double));
            int solved_cnt = 0, unsat_proven_cnt = 0, false_pos = 0, fact_ok = 0;
            double sum_best_u = 0.0;

            for (int i = idx; i < end; ++i) {
                CNF cnf;
                if (cnf_load_dimacs(&cnf, entries[i].path) != 0) {
                    fprintf(stderr, "Failed to load %s\n", entries[i].path);
                    exit(1);
                }
                double eff_tmo = timeout_sec;
                if (strcmp(fam, "factoring_3sat") == 0 && sz >= 36 && fact36_timeout_sec > 0.0) {
                    eff_tmo = fact36_timeout_sec;
                }
                int8_t *assign = (int8_t*)calloc((size_t)(cnf.n > 0 ? cnf.n : 1), 1);
                SolveResult r = solvers[s].fn(&cnf, assign, eff_tmo, 0x100001ULL + (uint64_t)i);

                int verified = 0;
                if (r.solved) {
                    int u = cnf_count_unsat(&cnf, assign);
                    if (u != 0 || entries[i].is_unsat) {
                        false_pos++;
                    } else if (strcmp(fam, "factoring_3sat") == 0) {
                        uint64_t rp = 0, rq = 0;
                        if (cnf_verify_factoring(&cnf, assign, entries[i].N_fact, entries[i].kp, entries[i].kq, &rp, &rq)) {
                            verified = 1;
                            fact_ok++;
                        } else {
                            false_pos++;
                        }
                    } else {
                        verified = 1;
                    }
                }
                if (verified) {
                    times[solved_cnt] = r.elapsed_sec;
                    steps[solved_cnt] = (double)r.steps;
                    solved_cnt++;
                    if (wf) {
                        fprintf(wf, "{\"solver\":\"%s\",\"id\":\"%s\",\"assign\":\"", solvers[s].name, entries[i].id);
                        for (int v = 0; v < cnf.n; ++v) fputc(assign[v] > 0 ? '+' : '-', wf);
                        fprintf(wf, "\"}\n");
                    }
                }
                if (r.unsat_proven) {
                    if (!entries[i].is_unsat) false_pos++; /* Unsound UNSAT claim on SAT instance! */
                    utimes[unsat_proven_cnt++] = r.elapsed_sec;
                }
                sum_best_u += (double)r.best_unsat;

                if (!first_json) fprintf(jf, ",\n");
                first_json = 0;
                fprintf(jf, "    {\"solver\":\"%s\",\"id\":\"%s\",\"family\":\"%s\",\"size\":%d,\"n\":%d,\"m\":%d,\"is_unsat\":%d,\"solved\":%d,\"unsat_proven\":%d,\"false_pos\":%d,\"time_sec\":%.6f,\"steps\":%llu,\"best_unsat\":%d,\"timeout_sec\":%.3f}",
                        solvers[s].name, entries[i].id, fam, sz, cnf.n, cnf.m, entries[i].is_unsat,
                        verified, r.unsat_proven,
                        ((r.solved && !verified) || (r.unsat_proven && !entries[i].is_unsat)) ? 1 : 0,
                        r.elapsed_sec, (unsigned long long)r.steps, r.best_unsat, eff_tmo);

                free(assign);
                cnf_free(&cnf);
            }

            double med_t = -1.0, med_s = -1.0;
            if (solved_cnt > 0) {
                qsort(times, (size_t)solved_cnt, sizeof(double), harness_cmp_dbl);
                qsort(steps, (size_t)solved_cnt, sizeof(double), harness_cmp_dbl);
                med_t = times[solved_cnt / 2];
                med_s = steps[solved_cnt / 2];
            } else if (entries[idx].is_unsat && unsat_proven_cnt > 0) {
                qsort(utimes, (size_t)unsat_proven_cnt, sizeof(double), harness_cmp_dbl);
                med_t = utimes[unsat_proven_cnt / 2];
            }
            char vmsg[64];
            if (entries[idx].is_unsat) {
                snprintf(vmsg, sizeof(vmsg), "FP=%d UNSAT=%d/%d", false_pos, unsat_proven_cnt, cnt);
            } else if (strcmp(fam, "factoring_3sat") == 0) {
                snprintf(vmsg, sizeof(vmsg), "FP=%d p*q=N:%d/%d", false_pos, fact_ok, solved_cnt);
            } else {
                snprintf(vmsg, sizeof(vmsg), "FP=%d", false_pos);
            }
            printf("%-20s %6d | %3d/%-4d | %10.5f | %10.0f | %10.2f | %s\n",
                   fam, sz, entries[idx].is_unsat ? unsat_proven_cnt : solved_cnt, cnt,
                   med_t, med_s, sum_best_u / (double)cnt, vmsg);
            fflush(stdout);

            free(times); free(utimes); free(steps);
            idx = end;
        }
    }

    fprintf(jf, "\n  ]\n}\n");
    fclose(jf);
    if (wf) fclose(wf);
    free(entries);
    return 0;
}

#endif /* N9A_COMMON_H */
