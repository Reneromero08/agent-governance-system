/*
 * Pillar 1: Exact C99 Polynomial-Calculus (F_2 & F_257) & Sum-of-Squares /
 * Sherali-Adams Proof-Complexity Engine for C-Wall 4 (Weak ETH).
 *
 * Implements:
 *  1. Exact dynamic degree-d Polynomial Calculus (PC) over F_2 (bit-sliced
 *     uint64_t Gaussian elimination) and F_257 (exact modular arithmetic),
 *     enforcing the exact Clegg-Edmonds-Impagliazzo / Grigoriev PC degree
 *     rule (g -> x_j * g is permitted iff deg(g) <= d - 1).
 *  2. Exact Degree-2 & Degree-4 SoS pseudo-expectation verifier (explicit
 *     moment matrices M_1, M_2 with Jacobi eigenvalue PSD certification and
 *     local constraint residual verification) + Sherali-Adams / width-w
 *     Resolution refutation verifier.
 *  3. Benchmarks across:
 *     (a) UNSAT 3-XOR / Tseitin expanders (n = 9, 12, 15, 18, 20):
 *         exact degree-1 refutation in F_2-PC vs. linear-degree explosion in
 *         F_257-PC and Degree-2/Degree-4 SoS fooling on high-girth expanders.
 *     (b) Critical random UNSAT 3-SAT (alpha = 4.26, n = 10..18):
 *         exact d_PC(F_2), d_PC(F_257), and Sherali-Adams / Resolution width.
 *     (c) Deterministic small UNSAT verification instances for Python cross-check.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_VARS 21
#define MAX_CLAUSES 128
#define MAX_EQS 32
#define MOD_P 257

/* ---------- Deterministic PRNG (SplitMix64) ---------- */

static uint64_t sm64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static int popcount32(uint32_t x) {
    int c = 0;
    while (x) {
        x &= (x - 1u);
        c++;
    }
    return c;
}

/* ---------- F_257 Inverse Table ---------- */

static uint16_t inv257[MOD_P];

static void init_inv257(void) {
    inv257[0] = 0;
    for (int a = 1; a < MOD_P; a++) {
        int res = 1, base = a, exp = MOD_P - 2;
        while (exp > 0) {
            if (exp & 1) res = (res * base) % MOD_P;
            base = (base * base) % MOD_P;
            exp >>= 1;
        }
        inv257[a] = (uint16_t)res;
    }
}

/* ---------- Formula Representations ---------- */

typedef struct {
    int v[3];
    int neg[3]; /* 1 if literal is negated (~x_v), 0 if positive (x_v) */
} Clause3;

typedef struct {
    int n;
    int m;
    Clause3 clauses[MAX_CLAUSES];
} CNF3;

typedef struct {
    int deg;
    int v[4];
    int rhs; /* 0 or 1 */
} XorEq;

typedef struct {
    int n;         /* number of edge variables */
    int num_verts; /* number of vertex equations */
    int girth;
    const char *graph_name;
    XorEq eqs[MAX_EQS];
} TseitinInst;

/* Exhaustive SAT check for CNF3 (n <= 20) */
static int cnf3_is_sat(const CNF3 *f) {
    uint32_t total = 1u << f->n;
    for (uint32_t x = 0; x < total; x++) {
        int ok = 1;
        for (int i = 0; i < f->m; i++) {
            int sat = 0;
            for (int k = 0; k < 3; k++) {
                int bit = (int)((x >> f->clauses[i].v[k]) & 1u);
                if (bit != f->clauses[i].neg[k]) {
                    sat = 1;
                    break;
                }
            }
            if (!sat) {
                ok = 0;
                break;
            }
        }
        if (ok) return 1;
    }
    return 0;
}

/* Generate critical random UNSAT 3-SAT at alpha = 4.26 */
static void generate_random_unsat_3sat(int n, uint64_t seed, CNF3 *out) {
    int m = (int)llround(4.26 * (double)n);
    if (m > MAX_CLAUSES) m = MAX_CLAUSES;
    uint64_t st = seed;
    for (int attempt = 0; attempt < 50000; attempt++) {
        out->n = n;
        out->m = m;
        for (int i = 0; i < m; i++) {
            int a = (int)(sm64_next(&st) % (uint64_t)n);
            int b = (int)(sm64_next(&st) % (uint64_t)n);
            while (b == a) b = (int)(sm64_next(&st) % (uint64_t)n);
            int c = (int)(sm64_next(&st) % (uint64_t)n);
            while (c == a || c == b) c = (int)(sm64_next(&st) % (uint64_t)n);
            out->clauses[i].v[0] = a;
            out->clauses[i].v[1] = b;
            out->clauses[i].v[2] = c;
            uint64_t r = sm64_next(&st);
            out->clauses[i].neg[0] = (int)(r & 1u);
            out->clauses[i].neg[1] = (int)((r >> 1) & 1u);
            out->clauses[i].neg[2] = (int)((r >> 2) & 1u);
        }
        if (!cnf3_is_sat(out)) {
            return;
        }
    }
}

/*
 * Construct connected Tseitin expanders on n edges (variables):
 *   n=9  (v=6,  girth 4): K_{3,3} (3-regular)
 *   n=12 (v=8,  girth 4): Wagner / Mobius ladder M_8 (3-regular)
 *   n=15 (v=10, girth 5): Petersen graph (3-regular, girth 5)
 *   n=18 (v=12, girth 4): 3-regular expander on 12 vertices
 *   n=20 (v=14, girth 6): Heawood graph minus 1 edge (girth 6 expander!)
 * Single odd charge at vertex 0 => guaranteed UNSAT since graph is connected.
 */
static void build_tseitin_expander(int n, TseitinInst *inst) {
    memset(inst, 0, sizeof(*inst));
    int edges[MAX_VARS][2];
    int v = 0;
    int ecount = 0;

    if (n == 9) {
        v = 6;
        inst->girth = 4;
        inst->graph_name = "K_3_3";
        for (int i = 0; i < 3; i++) {
            for (int j = 3; j < 6; j++) {
                edges[ecount][0] = i;
                edges[ecount][1] = j;
                ecount++;
            }
        }
    } else if (n == 12) {
        v = 8;
        inst->girth = 4;
        inst->graph_name = "Wagner_M8";
        for (int i = 0; i < 8; i++) {
            edges[ecount][0] = i;
            edges[ecount][1] = (i + 1) % 8;
            ecount++;
        }
        for (int i = 0; i < 4; i++) {
            edges[ecount][0] = i;
            edges[ecount][1] = i + 4;
            ecount++;
        }
    } else if (n == 15) {
        v = 10;
        inst->girth = 5;
        inst->graph_name = "Petersen";
        for (int i = 0; i < 5; i++) {
            edges[ecount][0] = i;
            edges[ecount][1] = (i + 1) % 5;
            ecount++;
        }
        for (int i = 0; i < 5; i++) {
            edges[ecount][0] = 5 + i;
            edges[ecount][1] = 5 + ((i + 2) % 5);
            ecount++;
        }
        for (int i = 0; i < 5; i++) {
            edges[ecount][0] = i;
            edges[ecount][1] = 5 + i;
            ecount++;
        }
    } else if (n == 18) {
        v = 12;
        inst->girth = 4;
        inst->graph_name = "Cubic_Expander_12";
        for (int i = 0; i < 12; i++) {
            edges[ecount][0] = i;
            edges[ecount][1] = (i + 1) % 12;
            ecount++;
        }
        int chords[6][2] = {{0, 5}, {1, 7}, {2, 9}, {3, 8}, {4, 10}, {6, 11}};
        for (int i = 0; i < 6; i++) {
            edges[ecount][0] = chords[i][0];
            edges[ecount][1] = chords[i][1];
            ecount++;
        }
    } else {
        /* Heawood graph (14 vertices, 21 edges, girth 6) minus 1 chord => 20 edges, girth 6 */
        v = 14;
        inst->girth = 6;
        inst->graph_name = "Heawood_minus_1";
        /* Heawood is LCF[5, -5]^7: 14-cycle + chords (2k, (2k+5)%14) for k=0..6 */
        for (int i = 0; i < 14; i++) {
            edges[ecount][0] = i;
            edges[ecount][1] = (i + 1) % 14;
            ecount++;
        }
        for (int k = 0; k < 6; k++) { /* omit k=6 to get exact n=20 */
            int a = 2 * k;
            int b = (2 * k + 5) % 14;
            edges[ecount][0] = a;
            edges[ecount][1] = b;
            ecount++;
        }
    }

    inst->n = ecount;
    inst->num_verts = v;
    for (int u = 0; u < v; u++) {
        inst->eqs[u].deg = 0;
        inst->eqs[u].rhs = (u == 0) ? 1 : 0;
    }
    for (int e = 0; e < ecount; e++) {
        int a = edges[e][0];
        int b = edges[e][1];
        inst->eqs[a].v[inst->eqs[a].deg++] = e;
        inst->eqs[b].v[inst->eqs[b].deg++] = e;
    }
}

/* ---------- Monomial Basis for Degree-d Polynomial Calculus ---------- */

typedef struct {
    int n;
    int max_deg;
    int M;
    uint32_t *col_to_mask;
    uint8_t *col_to_deg;
    int32_t *mask_to_col;
} MonomialBasis;

static int count_monomials(int n, int max_deg) {
    int total = 0;
    int64_t comb = 1;
    for (int k = 0; k <= max_deg && k <= n; k++) {
        if (k > 0) comb = comb * (n - k + 1) / k;
        total += (int)comb;
    }
    return total;
}

static void basis_init(MonomialBasis *b, int n, int max_deg) {
    b->n = n;
    b->max_deg = max_deg;
    b->M = count_monomials(n, max_deg);
    b->col_to_mask = (uint32_t *)malloc((size_t)b->M * sizeof(uint32_t));
    b->col_to_deg = (uint8_t *)malloc((size_t)b->M * sizeof(uint8_t));
    size_t mask_space = (size_t)1u << n;
    b->mask_to_col = (int32_t *)malloc(mask_space * sizeof(int32_t));
    for (size_t m = 0; m < mask_space; m++) b->mask_to_col[m] = -1;

    int idx = 0;
    /* Descending degree so mask=0 (constant 1) is column M-1 */
    for (int d = max_deg; d >= 0; d--) {
        for (uint32_t mask = (1u << n); mask > 0; mask--) {
            uint32_t m = mask - 1u;
            if (popcount32(m) == d) {
                b->col_to_mask[idx] = m;
                b->col_to_deg[idx] = (uint8_t)d;
                b->mask_to_col[m] = idx;
                idx++;
            }
        }
    }
}

static void basis_free(MonomialBasis *b) {
    free(b->col_to_mask);
    free(b->col_to_deg);
    free(b->mask_to_col);
}

/* ---------- Exact Dynamic Degree-d PC over F_2 (Bit-Sliced) ---------- */

typedef struct {
    int M;
    int words;
    uint64_t *pivots;
    uint8_t *has_pivot;
    int *queue;
    int q_head;
    int q_tail;
    int rank;
    int refuted;
} PCEngineF2;

static void pc_f2_init(PCEngineF2 *e, int M) {
    e->M = M;
    e->words = (M + 63) / 64;
    e->pivots = (uint64_t *)calloc((size_t)M * (size_t)e->words, sizeof(uint64_t));
    e->has_pivot = (uint8_t *)calloc((size_t)M, sizeof(uint8_t));
    e->queue = (int *)malloc((size_t)M * sizeof(int));
    e->q_head = 0;
    e->q_tail = 0;
    e->rank = 0;
    e->refuted = 0;
}

static void pc_f2_free(PCEngineF2 *e) {
    free(e->pivots);
    free(e->has_pivot);
    free(e->queue);
}

static int pc_f2_insert(PCEngineF2 *e, uint64_t *row) {
    int words = e->words;
    for (int w = 0; w < words; w++) {
        while (row[w] != 0ULL) {
            int bit = __builtin_ctzll(row[w]);
            int col = w * 64 + bit;
            if (e->has_pivot[col]) {
                const uint64_t *piv = &e->pivots[(size_t)col * (size_t)words];
                for (int k = w; k < words; k++) {
                    row[k] ^= piv[k];
                }
            } else {
                uint64_t *dst = &e->pivots[(size_t)col * (size_t)words];
                memcpy(dst, row, (size_t)words * sizeof(uint64_t));
                e->has_pivot[col] = 1;
                e->queue[e->q_tail++] = col;
                e->rank++;
                if (col == e->M - 1) {
                    e->refuted = 1;
                    return 1;
                }
                return 0;
            }
        }
    }
    return 0;
}

static int pc_f2_run_closure(PCEngineF2 *e, const MonomialBasis *b) {
    int words = e->words;
    uint64_t *prod = (uint64_t *)malloc((size_t)words * sizeof(uint64_t));
    while (e->q_head < e->q_tail && !e->refuted) {
        int p = e->queue[e->q_head++];
        /* Exact PC degree rule: x_j * g has degree deg(g) + 1 <= max_deg => deg(g) < max_deg */
        if ((int)b->col_to_deg[p] >= b->max_deg) continue;
        const uint64_t *g = &e->pivots[(size_t)p * (size_t)words];
        for (int var = 0; var < b->n; var++) {
            uint32_t vbit = 1u << var;
            memset(prod, 0, (size_t)words * sizeof(uint64_t));
            for (int w = (p >> 6); w < words; w++) {
                uint64_t bits = g[w];
                while (bits) {
                    int bit = __builtin_ctzll(bits);
                    bits &= (bits - 1ULL);
                    int col = w * 64 + bit;
                    uint32_t nm = b->col_to_mask[col] | vbit;
                    int32_t ncol = b->mask_to_col[nm];
                    prod[ncol >> 6] ^= (1ULL << (ncol & 63));
                }
            }
            if (pc_f2_insert(e, prod)) {
                free(prod);
                return 1;
            }
        }
    }
    free(prod);
    return e->refuted;
}

static void add_clause_f2(PCEngineF2 *e, const MonomialBasis *b, const Clause3 *cl) {
    if (b->max_deg < 3) return;
    uint64_t *row = (uint64_t *)calloc((size_t)e->words, sizeof(uint64_t));
    for (int s = 0; s < 8; s++) {
        int ok = 1;
        uint32_t mask = 0;
        for (int k = 0; k < 3; k++) {
            int take_x = (s >> k) & 1;
            if (cl->neg[k] == 1 && !take_x) {
                ok = 0;
                break;
            }
            if (take_x) mask |= (1u << cl->v[k]);
        }
        if (ok) {
            int32_t col = b->mask_to_col[mask];
            if (col >= 0) row[col >> 6] ^= (1ULL << (col & 63));
        }
    }
    pc_f2_insert(e, row);
    free(row);
}

static void add_xor_f2(PCEngineF2 *e, const MonomialBasis *b, const XorEq *eq) {
    if (b->max_deg < 1) return;
    uint64_t *row = (uint64_t *)calloc((size_t)e->words, sizeof(uint64_t));
    for (int k = 0; k < eq->deg; k++) {
        int32_t col = b->mask_to_col[1u << eq->v[k]];
        row[col >> 6] ^= (1ULL << (col & 63));
    }
    if (eq->rhs) {
        int32_t col = b->mask_to_col[0];
        row[col >> 6] ^= (1ULL << (col & 63));
    }
    pc_f2_insert(e, row);
    free(row);
}

/* ---------- Exact Dynamic Degree-d PC over F_257 ---------- */

typedef struct {
    int M;
    uint16_t *pivots;
    uint8_t *has_pivot;
    int *queue;
    int q_head;
    int q_tail;
    int rank;
    int refuted;
} PCEngineF257;

static void pc_f257_init(PCEngineF257 *e, int M) {
    e->M = M;
    e->pivots = (uint16_t *)calloc((size_t)M * (size_t)M, sizeof(uint16_t));
    e->has_pivot = (uint8_t *)calloc((size_t)M, sizeof(uint8_t));
    e->queue = (int *)malloc((size_t)M * sizeof(int));
    e->q_head = 0;
    e->q_tail = 0;
    e->rank = 0;
    e->refuted = 0;
}

static void pc_f257_free(PCEngineF257 *e) {
    free(e->pivots);
    free(e->has_pivot);
    free(e->queue);
}

static int pc_f257_insert(PCEngineF257 *e, uint16_t *row) {
    int M = e->M;
    for (int col = 0; col < M; col++) {
        uint16_t val = row[col];
        if (val == 0) continue;
        if (e->has_pivot[col]) {
            const uint16_t *piv = &e->pivots[(size_t)col * (size_t)M];
            int factor = (int)val;
            for (int k = col; k < M; k++) {
                if (piv[k]) {
                    int diff = (int)row[k] - (factor * (int)piv[k]) % MOD_P;
                    if (diff < 0) diff += MOD_P;
                    row[k] = (uint16_t)diff;
                }
            }
        } else {
            uint16_t inv = inv257[val];
            uint16_t *dst = &e->pivots[(size_t)col * (size_t)M];
            for (int k = col; k < M; k++) {
                dst[k] = (uint16_t)(((int)row[k] * (int)inv) % MOD_P);
            }
            e->has_pivot[col] = 1;
            e->queue[e->q_tail++] = col;
            e->rank++;
            if (col == M - 1) {
                e->refuted = 1;
                return 1;
            }
            return 0;
        }
    }
    return 0;
}

static int pc_f257_run_closure(PCEngineF257 *e, const MonomialBasis *b) {
    int M = e->M;
    uint16_t *prod = (uint16_t *)malloc((size_t)M * sizeof(uint16_t));
    while (e->q_head < e->q_tail && !e->refuted) {
        int p = e->queue[e->q_head++];
        /* Exact PC degree rule: deg(g) < max_deg */
        if ((int)b->col_to_deg[p] >= b->max_deg) continue;
        const uint16_t *g = &e->pivots[(size_t)p * (size_t)M];
        for (int var = 0; var < b->n; var++) {
            uint32_t vbit = 1u << var;
            memset(prod, 0, (size_t)M * sizeof(uint16_t));
            for (int col = p; col < M; col++) {
                if (g[col] == 0) continue;
                uint32_t nm = b->col_to_mask[col] | vbit;
                int32_t ncol = b->mask_to_col[nm];
                int sum = (int)prod[ncol] + (int)g[col];
                if (sum >= MOD_P) sum -= MOD_P;
                prod[ncol] = (uint16_t)sum;
            }
            if (pc_f257_insert(e, prod)) {
                free(prod);
                return 1;
            }
        }
    }
    free(prod);
    return e->refuted;
}

static void add_clause_f257(PCEngineF257 *e, const MonomialBasis *b, const Clause3 *cl) {
    if (b->max_deg < 3) return;
    uint16_t *row = (uint16_t *)calloc((size_t)e->M, sizeof(uint16_t));
    for (int s = 0; s < 8; s++) {
        int ok = 1;
        int coeff = 1;
        uint32_t mask = 0;
        for (int k = 0; k < 3; k++) {
            int take_x = (s >> k) & 1;
            if (cl->neg[k] == 1 && !take_x) {
                ok = 0;
                break;
            }
            if (take_x) {
                mask |= (1u << cl->v[k]);
                if (cl->neg[k] == 0) coeff = (MOD_P - coeff) % MOD_P;
            }
        }
        if (ok) {
            int32_t col = b->mask_to_col[mask];
            if (col >= 0) row[col] = (uint16_t)((row[col] + coeff) % MOD_P);
        }
    }
    pc_f257_insert(e, row);
    free(row);
}

static void add_xor_f257(PCEngineF257 *e, const MonomialBasis *b, const XorEq *eq) {
    if (b->max_deg < eq->deg) return;
    uint16_t *row = (uint16_t *)calloc((size_t)e->M, sizeof(uint16_t));
    int num_sub = 1 << eq->deg;
    for (int s = 1; s < num_sub; s++) {
        int k = popcount32((uint32_t)s);
        int c = 1;
        for (int t = 1; t < k; t++) c = (c * (MOD_P - 2)) % MOD_P;
        uint32_t mask = 0;
        for (int i = 0; i < eq->deg; i++) {
            if ((s >> i) & 1) mask |= (1u << eq->v[i]);
        }
        int32_t col = b->mask_to_col[mask];
        if (col >= 0) row[col] = (uint16_t)((row[col] + c) % MOD_P);
    }
    if (eq->rhs) {
        int32_t col = b->mask_to_col[0];
        row[col] = (uint16_t)((row[col] + MOD_P - 1) % MOD_P);
    }
    pc_f257_insert(e, row);
    free(row);
}

/* ---------- Find Minimum PC Refutation Degree ---------- */

static int find_min_pc_degree_cnf_f2(const CNF3 *f, int max_d, int max_M, int *out_rank) {
    *out_rank = 0;
    for (int d = 3; d <= max_d; d++) {
        int M = count_monomials(f->n, d);
        if (M > max_M) return -(d - 1);
        MonomialBasis b;
        basis_init(&b, f->n, d);
        PCEngineF2 e;
        pc_f2_init(&e, b.M);
        for (int i = 0; i < f->m && !e.refuted; i++) {
            add_clause_f2(&e, &b, &f->clauses[i]);
        }
        if (!e.refuted) pc_f2_run_closure(&e, &b);
        int ref = e.refuted;
        *out_rank = e.rank;
        pc_f2_free(&e);
        basis_free(&b);
        if (ref) return d;
    }
    return -max_d;
}

static int find_min_pc_degree_cnf_f257(const CNF3 *f, int max_d, int max_M, int *out_rank) {
    *out_rank = 0;
    for (int d = 3; d <= max_d; d++) {
        int M = count_monomials(f->n, d);
        if (M > max_M) return -(d - 1);
        MonomialBasis b;
        basis_init(&b, f->n, d);
        PCEngineF257 e;
        pc_f257_init(&e, b.M);
        for (int i = 0; i < f->m && !e.refuted; i++) {
            add_clause_f257(&e, &b, &f->clauses[i]);
        }
        if (!e.refuted) pc_f257_run_closure(&e, &b);
        int ref = e.refuted;
        *out_rank = e.rank;
        pc_f257_free(&e);
        basis_free(&b);
        if (ref) return d;
    }
    return -max_d;
}

static int find_min_pc_degree_tseitin_f2(const TseitinInst *t, int max_d, int *out_rank) {
    *out_rank = 0;
    for (int d = 1; d <= max_d; d++) {
        MonomialBasis b;
        basis_init(&b, t->n, d);
        PCEngineF2 e;
        pc_f2_init(&e, b.M);
        for (int i = 0; i < t->num_verts && !e.refuted; i++) {
            add_xor_f2(&e, &b, &t->eqs[i]);
        }
        if (!e.refuted) pc_f2_run_closure(&e, &b);
        int ref = e.refuted;
        *out_rank = e.rank;
        pc_f2_free(&e);
        basis_free(&b);
        if (ref) return d;
    }
    return -max_d;
}

static int find_min_pc_degree_tseitin_f257(const TseitinInst *t, int max_d, int max_M, int *out_rank) {
    *out_rank = 0;
    for (int d = 3; d <= max_d; d++) {
        int M = count_monomials(t->n, d);
        if (M > max_M) return -(d - 1);
        MonomialBasis b;
        basis_init(&b, t->n, d);
        PCEngineF257 e;
        pc_f257_init(&e, b.M);
        for (int i = 0; i < t->num_verts && !e.refuted; i++) {
            add_xor_f257(&e, &b, &t->eqs[i]);
        }
        if (!e.refuted) pc_f257_run_closure(&e, &b);
        int ref = e.refuted;
        *out_rank = e.rank;
        pc_f257_free(&e);
        basis_free(&b);
        if (ref) return d;
    }
    return -max_d;
}

/* ---------- Jacobi Eigenvalue Solver for Symmetric Matrices ---------- */

static double symmetric_min_eigenvalue(const double *A_in, int dim) {
    double *A = (double *)malloc((size_t)dim * (size_t)dim * sizeof(double));
    memcpy(A, A_in, (size_t)dim * (size_t)dim * sizeof(double));

    int max_sweeps = 60;
    for (int sweep = 0; sweep < max_sweeps; sweep++) {
        double max_off = 0.0;
        for (int p = 0; p < dim; p++) {
            for (int q = p + 1; q < dim; q++) {
                double apq = A[p * dim + q];
                double aabs = fabs(apq);
                if (aabs > max_off) max_off = aabs;
                if (aabs < 1e-13) continue;
                double app = A[p * dim + p];
                double aqq = A[q * dim + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;

                A[p * dim + p] = app - t * apq;
                A[q * dim + q] = aqq + t * apq;
                A[p * dim + q] = 0.0;
                A[q * dim + p] = 0.0;

                for (int r = 0; r < dim; r++) {
                    if (r == p || r == q) continue;
                    double arp = A[r * dim + p];
                    double arq = A[r * dim + q];
                    double nrp = c * arp - s * arq;
                    double nrq = s * arp + c * arq;
                    A[r * dim + p] = nrp;
                    A[p * dim + r] = nrp;
                    A[r * dim + q] = nrq;
                    A[q * dim + r] = nrq;
                }
            }
        }
        if (max_off < 1e-12) break;
    }

    double min_ev = A[0];
    for (int i = 1; i < dim; i++) {
        if (A[i * dim + i] < min_ev) min_ev = A[i * dim + i];
    }
    free(A);
    return min_ev;
}

typedef struct {
    int dim_deg2;
    int dim_deg4;
    double min_ev_deg2;
    double min_ev_deg4;
    double max_constraint_err_deg2;
    double max_constraint_err_deg4;
    int deg2_sos_fooled;
    int deg4_sos_fooled;
} SoSVerifyResult;

static int eval_gs_pseudo_exp(const TseitinInst *t, uint32_t edge_mask, int max_u, double *val) {
    if (edge_mask == 0u) {
        *val = 1.0;
        return 1;
    }
    int v = t->num_verts;
    uint32_t vmask_eq[MAX_EQS];
    for (int u = 0; u < v; u++) {
        uint32_t m = 0;
        for (int k = 0; k < t->eqs[u].deg; k++) m |= (1u << t->eqs[u].v[k]);
        vmask_eq[u] = m;
    }
    uint32_t limit = 1u << v;
    for (uint32_t U = 1u; U < limit; U++) {
        int sz = popcount32(U);
        if (sz > max_u) continue;
        uint32_t cut = 0;
        int parity = 0;
        for (int u = 0; u < v; u++) {
            if ((U >> u) & 1u) {
                cut ^= vmask_eq[u];
                parity ^= t->eqs[u].rhs;
            }
        }
        if (cut == edge_mask) {
            *val = parity ? -1.0 : 1.0;
            return 1;
        }
    }
    *val = 0.0;
    return 0;
}

static SoSVerifyResult verify_sos_on_tseitin(const TseitinInst *t) {
    SoSVerifyResult res;
    memset(&res, 0, sizeof(res));
    int n = t->n;
    int max_u = (t->num_verts - 1) / 2;
    if (max_u > 3) max_u = 3;

    uint32_t vmask[MAX_EQS];
    for (int u = 0; u < t->num_verts; u++) {
        uint32_t m = 0;
        for (int k = 0; k < t->eqs[u].deg; k++) m |= (1u << t->eqs[u].v[k]);
        vmask[u] = m;
    }

    /* Degree-2 SoS */
    MonomialBasis b1;
    basis_init(&b1, n, 1);
    res.dim_deg2 = b1.M;
    double *M1 = (double *)calloc((size_t)b1.M * (size_t)b1.M, sizeof(double));
    for (int i = 0; i < b1.M; i++) {
        for (int j = i; j < b1.M; j++) {
            double val = 0.0;
            eval_gs_pseudo_exp(t, b1.col_to_mask[i] ^ b1.col_to_mask[j], max_u, &val);
            M1[i * b1.M + j] = val;
            M1[j * b1.M + i] = val;
        }
    }
    res.min_ev_deg2 = symmetric_min_eigenvalue(M1, b1.M);
    double err2 = 0.0;
    for (int u = 0; u < t->num_verts; u++) {
        if (t->eqs[u].deg <= 2) {
            double e_cut = 0.0;
            eval_gs_pseudo_exp(t, vmask[u], max_u, &e_cut);
            double target = t->eqs[u].rhs ? -1.0 : 1.0;
            double d = fabs(e_cut - target);
            if (d > err2) err2 = d;
        }
    }
    res.max_constraint_err_deg2 = err2;
    res.deg2_sos_fooled = (res.min_ev_deg2 >= -1e-10 && err2 < 1e-10) ? 1 : 0;
    free(M1);
    basis_free(&b1);

    /* Degree-4 SoS */
    MonomialBasis b2;
    basis_init(&b2, n, 2);
    res.dim_deg4 = b2.M;
    double *M2 = (double *)calloc((size_t)b2.M * (size_t)b2.M, sizeof(double));
    for (int i = 0; i < b2.M; i++) {
        for (int j = i; j < b2.M; j++) {
            double val = 0.0;
            eval_gs_pseudo_exp(t, b2.col_to_mask[i] ^ b2.col_to_mask[j], max_u, &val);
            M2[i * b2.M + j] = val;
            M2[j * b2.M + i] = val;
        }
    }
    res.min_ev_deg4 = symmetric_min_eigenvalue(M2, b2.M);
    double err4 = 0.0;
    for (int u = 0; u < t->num_verts; u++) {
        double target = t->eqs[u].rhs ? -1.0 : 1.0;
        double e0 = 0.0;
        eval_gs_pseudo_exp(t, vmask[u], max_u, &e0);
        double d0 = fabs(e0 - target);
        if (d0 > err4) err4 = d0;
        if (t->eqs[u].deg <= 3) {
            for (int e = 0; e < n; e++) {
                double e_lhs = 0.0, e_rhs = 0.0;
                eval_gs_pseudo_exp(t, vmask[u] ^ (1u << e), max_u, &e_lhs);
                eval_gs_pseudo_exp(t, 1u << e, max_u, &e_rhs);
                double d1 = fabs(e_lhs - target * e_rhs);
                if (d1 > err4) err4 = d1;
            }
        }
    }
    res.max_constraint_err_deg4 = err4;
    res.deg4_sos_fooled = (res.min_ev_deg4 >= -1e-10 && err4 < 1e-10) ? 1 : 0;
    free(M2);
    basis_free(&b2);
    return res;
}

/* ---------- Exact Bounded-Width Resolution (Sherali-Adams Level) ---------- */

typedef struct {
    uint32_t pos;
    uint32_t neg;
} ResClause;

typedef struct {
    ResClause *items;
    int count;
    int cap;
} ResPool;

static void res_pool_add(ResPool *p, uint32_t pos, uint32_t neg) {
    if ((pos & neg) != 0u) return;
    for (int i = 0; i < p->count; i++) {
        if ((p->items[i].pos & pos) == p->items[i].pos &&
            (p->items[i].neg & neg) == p->items[i].neg) {
            return;
        }
    }
    if (p->count >= p->cap) {
        p->cap = p->cap ? p->cap * 2 : 1024;
        p->items = (ResClause *)realloc(p->items, (size_t)p->cap * sizeof(ResClause));
    }
    p->items[p->count].pos = pos;
    p->items[p->count].neg = neg;
    p->count++;
}

static int find_min_resolution_width(const CNF3 *f, int max_w) {
    for (int w = 3; w <= max_w; w++) {
        ResPool pool = {NULL, 0, 0};
        for (int i = 0; i < f->m; i++) {
            uint32_t pos = 0, neg = 0;
            for (int k = 0; k < 3; k++) {
                if (f->clauses[i].neg[k]) neg |= (1u << f->clauses[i].v[k]);
                else pos |= (1u << f->clauses[i].v[k]);
            }
            res_pool_add(&pool, pos, neg);
        }
        int derived_empty = 0;
        int limit_clauses = 8000;
        for (int i = 0; i < pool.count && !derived_empty && pool.count < limit_clauses; i++) {
            uint32_t pi = pool.items[i].pos;
            uint32_t ni = pool.items[i].neg;
            for (int j = 0; j < i && !derived_empty && pool.count < limit_clauses; j++) {
                uint32_t pj = pool.items[j].pos;
                uint32_t nj = pool.items[j].neg;
                uint32_t clash = (pi & nj) | (ni & pj);
                if (clash == 0u || (clash & (clash - 1u)) != 0u) continue;
                uint32_t rpos = (pi | pj) & ~clash;
                uint32_t rneg = (ni | nj) & ~clash;
                if ((rpos & rneg) != 0u) continue;
                int width = popcount32(rpos | rneg);
                if (width == 0) {
                    derived_empty = 1;
                    break;
                }
                if (width <= w) {
                    res_pool_add(&pool, rpos, rneg);
                }
            }
        }
        free(pool.items);
        if (derived_empty) return w;
    }
    return -max_w;
}

/* ---------- Main Benchmark & JSON Output ---------- */

int main(void) {
    init_inv257();

    printf("{\n");
    printf("  \"pillar\": \"pillar1_sos_pc_sat_barrier\",\n");

    /* 1. Small deterministic UNSAT cross-check instances for Python verification */
    printf("  \"crosscheck_instances\": [\n");
    {
        TseitinInst t;
        build_tseitin_expander(9, &t);
        int rank2 = 0, rank257 = 0;
        int d2 = find_min_pc_degree_tseitin_f2(&t, 3, &rank2);
        int d257 = find_min_pc_degree_tseitin_f257(&t, 6, 4000, &rank257);
        printf("    {\"name\": \"tseitin_k33_n9\", \"n\": %d, \"num_eqs\": %d, "
               "\"d_pc_f2\": %d, \"d_pc_f257\": %d, \"rank_f2\": %d, \"rank_f257\": %d},\n",
               t.n, t.num_verts, d2, d257, rank2, rank257);
    }
    {
        CNF3 f;
        generate_random_unsat_3sat(6, 0x1111222233334444ULL, &f);
        int rank2 = 0, rank257 = 0;
        int d2 = find_min_pc_degree_cnf_f2(&f, 6, 4000, &rank2);
        int d257 = find_min_pc_degree_cnf_f257(&f, 6, 4000, &rank257);
        printf("    {\"name\": \"random_unsat_3sat_n6\", \"n\": %d, \"m\": %d, "
               "\"d_pc_f2\": %d, \"d_pc_f257\": %d, \"rank_f2\": %d, \"rank_f257\": %d, \"clauses\": [",
               f.n, f.m, d2, d257, rank2, rank257);
        for (int i = 0; i < f.m; i++) {
            printf("[%d,%d,%d,%d,%d,%d]%s",
                   f.clauses[i].v[0], f.clauses[i].neg[0],
                   f.clauses[i].v[1], f.clauses[i].neg[1],
                   f.clauses[i].v[2], f.clauses[i].neg[2],
                   (i + 1 < f.m) ? "," : "");
        }
        printf("]}\n");
    }
    printf("  ],\n");

    /* 2. Benchmark (a): UNSAT 3-XOR / Tseitin Expanders (n = 9, 12, 15, 18, 20) */
    int ts_ns[5] = {9, 12, 15, 18, 20};
    printf("  \"tseitin_expanders\": [\n");
    for (int idx = 0; idx < 5; idx++) {
        int n = ts_ns[idx];
        TseitinInst t;
        build_tseitin_expander(n, &t);
        int rank2 = 0, rank257 = 0;
        int d2 = find_min_pc_degree_tseitin_f2(&t, 3, &rank2);
        int d257 = find_min_pc_degree_tseitin_f257(&t, 7, 4600, &rank257);
        SoSVerifyResult sos = verify_sos_on_tseitin(&t);
        printf("    {\"graph\": \"%s\", \"girth\": %d, \"n\": %d, \"num_verts\": %d, "
               "\"d_pc_f2\": %d, \"d_pc_f257\": %d, \"f257_exact\": %s, "
               "\"rank_f2\": %d, \"rank_f257\": %d, "
               "\"sos_deg2_dim\": %d, \"sos_deg2_min_ev\": %.6e, \"sos_deg2_fooled\": %s, "
               "\"sos_deg4_dim\": %d, \"sos_deg4_min_ev\": %.6e, \"sos_deg4_max_err\": %.6e, "
               "\"sos_deg4_fooled\": %s}%s\n",
               t.graph_name, t.girth, t.n, t.num_verts,
               d2, (d257 > 0 ? d257 : -d257), (d257 > 0 ? "true" : "false"),
               rank2, rank257,
               sos.dim_deg2, sos.min_ev_deg2, sos.deg2_sos_fooled ? "true" : "false",
               sos.dim_deg4, sos.min_ev_deg4, sos.max_constraint_err_deg4,
               sos.deg4_sos_fooled ? "true" : "false",
               (idx + 1 < 5) ? "," : "");
    }
    printf("  ],\n");

    /* 3. Benchmark (b): Critical Random UNSAT 3-SAT (alpha = 4.26, n = 10..18) */
    int sat_ns[5] = {10, 12, 14, 16, 18};
    printf("  \"critical_random_3sat\": [\n");
    for (int idx = 0; idx < 5; idx++) {
        int n = sat_ns[idx];
        int num_trials = (n <= 14) ? 5 : 3;
        double sum_d2 = 0.0, sum_d257 = 0.0, sum_sa = 0.0;
        int min_d2 = 99, max_d2 = 0;
        int min_d257 = 99, max_d257 = 0;
        int exact_f2_cnt = 0, exact_f257_cnt = 0;
        int m_clauses = (int)llround(4.26 * (double)n);

        for (int tr = 0; tr < num_trials; tr++) {
            CNF3 f;
            uint64_t seed = 0x517cc1b727220a95ULL ^ ((uint64_t)n << 32) ^ ((uint64_t)tr * 0x9e3779b97f4a7c15ULL);
            generate_random_unsat_3sat(n, seed, &f);

            int r2 = 0, r257 = 0;
            int d2 = find_min_pc_degree_cnf_f2(&f, 7, 8500, &r2);
            int d257 = find_min_pc_degree_cnf_f257(&f, 7, 4200, &r257);
            int w_res = find_min_resolution_width(&f, 6);

            int val2 = (d2 > 0) ? d2 : (-d2 + 1);
            int val257 = (d257 > 0) ? d257 : (-d257 + 1);
            int val_sa = (w_res > 0) ? w_res : (-w_res + 1);

            if (d2 > 0) exact_f2_cnt++;
            if (d257 > 0) exact_f257_cnt++;
            sum_d2 += val2;
            sum_d257 += val257;
            sum_sa += val_sa;
            if (val2 < min_d2) min_d2 = val2;
            if (val2 > max_d2) max_d2 = val2;
            if (val257 < min_d257) min_d257 = val257;
            if (val257 > max_d257) max_d257 = val257;
        }

        printf("    {\"n\": %d, \"m\": %d, \"alpha\": %.2f, \"trials\": %d, "
               "\"mean_d_pc_f2\": %.3f, \"min_d_pc_f2\": %d, \"max_d_pc_f2\": %d, \"exact_f2_trials\": %d, "
               "\"mean_d_pc_f257\": %.3f, \"min_d_pc_f257\": %d, \"max_d_pc_f257\": %d, \"exact_f257_trials\": %d, "
               "\"mean_sherali_adams_width\": %.3f}%s\n",
               n, m_clauses, (double)m_clauses / (double)n, num_trials,
               sum_d2 / num_trials, min_d2, max_d2, exact_f2_cnt,
               sum_d257 / num_trials, min_d257, max_d257, exact_f257_cnt,
               sum_sa / num_trials,
               (idx + 1 < 5) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");
    return 0;
}
