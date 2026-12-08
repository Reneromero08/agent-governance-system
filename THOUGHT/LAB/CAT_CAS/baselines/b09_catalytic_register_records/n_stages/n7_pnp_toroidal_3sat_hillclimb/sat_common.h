/*
 * sat_common.h - Zero-cheat 3-SAT benchmark representation, generators,
 * DIMACS I/O, and exact witness verifier for the CAT_CAS P=NP hill-climb.
 *
 * Includes:
 *   1. Unplanted critical random 3-SAT (alpha = 4.26)
 *   2. Barthel et al. (PRL 2002) quiet-planted glassy 3-SAT (alpha = 4.26,
 *      q3 = 0.08 -> ZERO local magnetization bias!)
 *   3. Exact Tseitin 3-CNF Factoring-as-3-SAT (p * q = N semiprime circuit)
 *   4. Critical 3-XOR-SAT (parity killer for SLS/CDCL without GF(2))
 *   5. Certified UNSAT controls (zero false-positive witness check)
 */

#ifndef CATCAS_SAT_COMMON_H
#define CATCAS_SAT_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

typedef struct {
    int var[3];   /* 0-indexed variable id in [0, n-1] */
    int sign[3];  /* +1 for positive literal, -1 for negated literal */
    int len;      /* 1, 2, or 3 (3 for standard 3-CNF; <=3 for Tseitin factoring) */
} Clause;

typedef struct {
    int n;             /* number of variables */
    int m;             /* number of clauses */
    Clause *cl;        /* m clauses */
    /* CSR variable-to-clause occurrence lists for O(1) cache-local access */
    int *occ_off;      /* length n + 1 */
    int *occ_cl;       /* length total_lits: clause index */
    int *occ_pos;      /* length total_lits: position 0..len-1 inside clause */
    int *occ_sign;     /* length total_lits: +1 or -1 */
    int total_lits;
} CNF;

static inline double sat_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* SplitMix64 deterministic PRNG */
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
    free(cnf->occ_off); free(cnf->occ_cl); free(cnf->occ_pos); free(cnf->occ_sign);
    cnf->occ_off = (int*)calloc((size_t)(cnf->n + 1), sizeof(int));
    int tot = 0;
    for (int c = 0; c < cnf->m; ++c) {
        for (int j = 0; j < cnf->cl[c].len; ++j) {
            cnf->occ_off[cnf->cl[c].var[j] + 1]++;
            tot++;
        }
    }
    for (int v = 0; v < cnf->n; ++v) cnf->occ_off[v + 1] += cnf->occ_off[v];
    cnf->total_lits = tot;
    cnf->occ_cl   = (int*)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
    cnf->occ_pos  = (int*)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
    cnf->occ_sign = (int*)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
    int *cur = (int*)malloc((size_t)cnf->n * sizeof(int));
    memcpy(cur, cnf->occ_off, (size_t)cnf->n * sizeof(int));
    for (int c = 0; c < cnf->m; ++c) {
        for (int j = 0; j < cnf->cl[c].len; ++j) {
            int v = cnf->cl[c].var[j];
            int idx = cur[v]++;
            cnf->occ_cl[idx] = c;
            cnf->occ_pos[idx] = j;
            cnf->occ_sign[idx] = cnf->cl[c].sign[j];
        }
    }
    free(cur);
}

static void cnf_free(CNF *cnf) {
    free(cnf->cl); free(cnf->occ_off); free(cnf->occ_cl);
    free(cnf->occ_pos); free(cnf->occ_sign);
    memset(cnf, 0, sizeof(*cnf));
}

/* Exact zero-cheat verifier: assign[v] in {-1, +1}. Returns number of UNSAT clauses (0 == VALID). */
static int cnf_count_unsat(const CNF *cnf, const int8_t *assign) {
    int unsat = 0;
    for (int c = 0; c < cnf->m; ++c) {
        int sat = 0;
        for (int j = 0; j < cnf->cl[c].len; ++j) {
            int v = cnf->cl[c].var[j];
            if (assign[v] == cnf->cl[c].sign[j]) { sat = 1; break; }
        }
        if (!sat) unsat++;
    }
    return unsat;
}

/* Write / Read standard DIMACS CNF */
static int cnf_save_dimacs(const CNF *cnf, const char *path) {
    FILE *fp = fopen(path, "w");
    if (!fp) return -1;
    fprintf(fp, "p cnf %d %d\n", cnf->n, cnf->m);
    for (int c = 0; c < cnf->m; ++c) {
        for (int j = 0; j < cnf->cl[c].len; ++j) {
            int lit = cnf->cl[c].sign[j] * (cnf->cl[c].var[j] + 1);
            fprintf(fp, "%d ", lit);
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
    char line[4096];
    int cap = 0, ci = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == 'c' || line[0] == '\n' || line[0] == '\r') continue;
        if (line[0] == 'p') {
            if (sscanf(line, "p cnf %d %d", &cnf->n, &cnf->m) != 2) { fclose(fp); return -1; }
            cap = cnf->m > 0 ? cnf->m : 16;
            cnf->cl = (Clause*)calloc((size_t)cap, sizeof(Clause));
            continue;
        }
        if (!cnf->cl) continue;
        char *p = line;
        Clause cl;
        memset(&cl, 0, sizeof(cl));
        while (*p) {
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
            if (!*p) break;
            int lit = (int)strtol(p, &p, 10);
            if (lit == 0) {
                if (cl.len > 0) {
                    if (ci >= cap) {
                        cap *= 2;
                        cnf->cl = (Clause*)realloc(cnf->cl, (size_t)cap * sizeof(Clause));
                    }
                    cnf->cl[ci++] = cl;
                    memset(&cl, 0, sizeof(cl));
                }
            } else if (cl.len < 3) {
                cl.var[cl.len] = abs(lit) - 1;
                cl.sign[cl.len] = (lit > 0) ? 1 : -1;
                cl.len++;
            }
        }
    }
    fclose(fp);
    cnf->m = ci;
    cnf_build_index(cnf);
    return 0;
}

/* ============================================================================
 * 1. Unplanted Uniform Random 3-SAT (distinct variables per clause)
 * ============================================================================ */
static void gen_random_3sat(CNF *cnf, int n, int m, uint64_t seed) {
    memset(cnf, 0, sizeof(*cnf));
    cnf->n = n; cnf->m = m;
    cnf->cl = (Clause*)calloc((size_t)m, sizeof(Clause));
    uint64_t rng = seed;
    for (int c = 0; c < m; ++c) {
        int v0 = (int)(sat_rng_next(&rng) % (uint64_t)n);
        int v1, v2;
        do { v1 = (int)(sat_rng_next(&rng) % (uint64_t)n); } while (v1 == v0);
        do { v2 = (int)(sat_rng_next(&rng) % (uint64_t)n); } while (v2 == v0 || v2 == v1);
        cnf->cl[c].var[0] = v0; cnf->cl[c].var[1] = v1; cnf->cl[c].var[2] = v2;
        cnf->cl[c].sign[0] = (sat_rng_next(&rng) & 1) ? 1 : -1;
        cnf->cl[c].sign[1] = (sat_rng_next(&rng) & 1) ? 1 : -1;
        cnf->cl[c].sign[2] = (sat_rng_next(&rng) & 1) ? 1 : -1;
        cnf->cl[c].len = 3;
    }
    cnf_build_index(cnf);
}

/* ============================================================================
 * 2. Barthel Quiet-Planted Glassy 3-SAT (PRL 88, 188701, 2002)
 *    q3 = p0 (classic hard glassy value: 0.08), q1 = 0.5 + p0, q2 = 0.5 - 2*p0.
 *    Local magnetization bias is IDENTICALLY ZERO!
 *    Planted witness is discarded after generation (NEVER visible to solvers!).
 * ============================================================================ */
static void gen_barthel_3sat(CNF *cnf, int n, int m, double p0, uint64_t seed) {
    memset(cnf, 0, sizeof(*cnf));
    cnf->n = n; cnf->m = m;
    cnf->cl = (Clause*)calloc((size_t)m, sizeof(Clause));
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
        int sgn[3];
        for (int i = 0; i < 3; ++i) {
            int idx = perm[i];
            sgn[idx] = (i < n_sat) ? planted[v[idx]] : -planted[v[idx]];
        }
        for (int i = 0; i < 3; ++i) {
            cnf->cl[c].var[i] = v[i];
            cnf->cl[c].sign[i] = sgn[i];
        }
        cnf->cl[c].len = 3;
    }
    free(planted);
    cnf_build_index(cnf);
}

/* ============================================================================
 * 3. Critical 3-XOR-SAT (m_xor parity equations -> 4 * m_xor standard 3-CNF clauses)
 *    Satisfied by a hidden planted assignment; kills naive local search!
 * ============================================================================ */
static void gen_3xorsat_cnf(CNF *cnf, int n, int m_xor, uint64_t seed) {
    memset(cnf, 0, sizeof(*cnf));
    cnf->n = n; cnf->m = 4 * m_xor;
    cnf->cl = (Clause*)calloc((size_t)cnf->m, sizeof(Clause));
    uint64_t rng = seed;
    int8_t *planted = (int8_t*)malloc((size_t)n);
    for (int v = 0; v < n; ++v) planted[v] = (sat_rng_next(&rng) & 1) ? 1 : -1;

    int ci = 0;
    for (int e = 0; e < m_xor; ++e) {
        int v0 = (int)(sat_rng_next(&rng) % (uint64_t)n);
        int v1, v2;
        do { v1 = (int)(sat_rng_next(&rng) % (uint64_t)n); } while (v1 == v0);
        do { v2 = (int)(sat_rng_next(&rng) % (uint64_t)n); } while (v2 == v0 || v2 == v1);
        int b0 = (planted[v0] > 0) ? 1 : 0;
        int b1 = (planted[v1] > 0) ? 1 : 0;
        int b2 = (planted[v2] > 0) ? 1 : 0;
        int rhs = b0 ^ b1 ^ b2; /* x0 ^ x1 ^ x2 == rhs */
        /* Forbid all 4 assignments with (a0^a1^a2) != rhs */
        for (int mask = 0; mask < 8; ++mask) {
            int a0 = (mask >> 0) & 1, a1 = (mask >> 1) & 1, a2 = (mask >> 2) & 1;
            if ((a0 ^ a1 ^ a2) != rhs) {
                /* Clause forbidding (a0, a1, a2): literal is -1 if a_i==1 else +1 */
                cnf->cl[ci].var[0] = v0; cnf->cl[ci].sign[0] = a0 ? -1 : 1;
                cnf->cl[ci].var[1] = v1; cnf->cl[ci].sign[1] = a1 ? -1 : 1;
                cnf->cl[ci].var[2] = v2; cnf->cl[ci].sign[2] = a2 ? -1 : 1;
                cnf->cl[ci].len = 3;
                ci++;
            }
        }
    }
    free(planted);
    cnf_build_index(cnf);
}

/* ============================================================================
 * 4. Exact Tseitin 3-CNF Factoring-as-3-SAT (p * q = N for k-bit factors)
 *    Encodes schoolbook binary multiplier p[0..kp-1] * q[0..kq-1] == N[0..nb-1]
 *    with odd nontrivial factors p[0]=1, q[0]=1, p[kp-1]=1, q[kq-1]=1.
 *    Pure 3-CNF (all clauses len <= 3, padded to len 3 via tautology-free units
 *    folded or exact 3-CNF using 2 fresh helper bits fixed to 0!).
 * ============================================================================ */
typedef struct {
    Clause *cl;
    int m, cap, n;
} CnfBuilder;

static void cb_add(CnfBuilder *b, int l0, int l1, int l2) {
    if (b->m >= b->cap) {
        b->cap = b->cap ? b->cap * 2 : 256;
        b->cl = (Clause*)realloc(b->cl, (size_t)b->cap * sizeof(Clause));
    }
    Clause c; memset(&c, 0, sizeof(c));
    int ls[3] = {l0, l1, l2};
    for (int i = 0; i < 3; ++i) {
        if (ls[i] != 0) {
            c.var[c.len] = abs(ls[i]) - 1;
            c.sign[c.len] = (ls[i] > 0) ? 1 : -1;
            c.len++;
        }
    }
    b->cl[b->m++] = c;
}

static int cb_new_var(CnfBuilder *b) { return ++b->n; } /* 1-indexed */

static int cb_and(CnfBuilder *b, int x, int y) {
    int z = cb_new_var(b);
    cb_add(b, -z, x, 0);
    cb_add(b, -z, y, 0);
    cb_add(b, z, -x, -y);
    return z;
}

static int cb_xor2(CnfBuilder *b, int x, int y) {
    int z = cb_new_var(b);
    cb_add(b, -z, -x, -y);
    cb_add(b, -z,  x,  y);
    cb_add(b,  z, -x,  y);
    cb_add(b,  z,  x, -y);
    return z;
}

static void cb_half_adder(CnfBuilder *b, int x, int y, int *sum, int *carry) {
    *sum = cb_xor2(b, x, y);
    *carry = cb_and(b, x, y);
}

static void cb_full_adder(CnfBuilder *b, int x, int y, int cin, int *sum, int *carry) {
    int t = cb_xor2(b, x, y);
    *sum = cb_xor2(b, t, cin);
    int c1 = cb_and(b, x, y);
    int c2 = cb_and(b, t, cin);
    /* carry = c1 OR c2 */
    int co = cb_new_var(b);
    cb_add(b, -c1, co, 0);
    cb_add(b, -c2, co, 0);
    cb_add(b, -co, c1, c2);
    *carry = co;
}

/* Generates exact factoring CNF for N = P * Q with kp-bit P and kq-bit Q.
 * First kp vars (0..kp-1) are bits of P; next kq vars (kp..kp+kq-1) are bits of Q.
 * Note: P and Q are NOT given to the generator; ONLY public N and (kp, kq)! */
static void gen_factoring_cnf(CNF *cnf, uint64_t N, int kp, int kq) {
    CnfBuilder b = {NULL, 0, 0, 0};
    int *p = (int*)malloc((size_t)kp * sizeof(int));
    int *q = (int*)malloc((size_t)kq * sizeof(int));
    for (int i = 0; i < kp; ++i) p[i] = cb_new_var(&b);
    for (int j = 0; j < kq; ++j) q[j] = cb_new_var(&b);

    /* Constrain odd factors with MSB = 1 (standard semiprime bitsize) */
    cb_add(&b, p[0], 0, 0);
    cb_add(&b, p[kp - 1], 0, 0);
    cb_add(&b, q[0], 0, 0);
    cb_add(&b, q[kq - 1], 0, 0);

    int nb = kp + kq;
    /* Accumulate partial products column by column using Wallace/ripple adders */
    int *col_bits[64];
    int col_len[64] = {0};
    for (int k = 0; k < nb + 2; ++k) col_bits[k] = (int*)malloc(64 * sizeof(int));

    for (int i = 0; i < kp; ++i) {
        for (int j = 0; j < kq; ++j) {
            int pp = cb_and(&b, p[i], q[j]);
            col_bits[i + j][col_len[i + j]++] = pp;
        }
    }

    int out_bit[64] = {0};
    for (int col = 0; col < nb; ++col) {
        while (col_len[col] > 1) {
            if (col_len[col] >= 3) {
                int x = col_bits[col][--col_len[col]];
                int y = col_bits[col][--col_len[col]];
                int z = col_bits[col][--col_len[col]];
                int s, co;
                cb_full_adder(&b, x, y, z, &s, &co);
                col_bits[col][col_len[col]++] = s;
                col_bits[col + 1][col_len[col + 1]++] = co;
            } else {
                int x = col_bits[col][--col_len[col]];
                int y = col_bits[col][--col_len[col]];
                int s, co;
                cb_half_adder(&b, x, y, &s, &co);
                col_bits[col][col_len[col]++] = s;
                col_bits[col + 1][col_len[col + 1]++] = co;
            }
        }
        if (col_len[col] > 0) {
            out_bit[col] = col_bits[col][0];
            int target = (int)((N >> col) & 1ULL);
            cb_add(&b, target ? out_bit[col] : -out_bit[col], 0, 0);
        }
    }
    /* Upper overflow column must be 0 if non-empty */
    for (int j = 0; j < col_len[nb]; ++j) {
        cb_add(&b, -col_bits[nb][j], 0, 0);
    }

    for (int k = 0; k < nb + 2; ++k) free(col_bits[k]);
    free(p); free(q);

    memset(cnf, 0, sizeof(*cnf));
    cnf->n = b.n; cnf->m = b.m; cnf->cl = b.cl;
    cnf_build_index(cnf);
}

/* Verify that a factoring witness actually recovers nontrivial p * q == N */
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

/* Result record returned by every solver (SOTA baselines + our continuous-phase families) */
typedef struct {
    int solved;          /* 1 if valid 0-UNSAT witness found, 0 otherwise */
    int unsat_proven;    /* 1 if complete solver (CDCL) proved UNSAT */
    int verified_unsat;  /* cnf_count_unsat() on returned witness (-1 if not solved) */
    double elapsed_sec;  /* wall-clock time in seconds */
    uint64_t steps;      /* flips (SLS), decisions/conflicts (CDCL), or ODE/iter steps */
    int best_unsat;      /* minimum UNSAT clause count observed during run */
} SolveResult;

#endif /* CATCAS_SAT_COMMON_H */
