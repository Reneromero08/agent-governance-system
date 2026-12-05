/*
 * Stage N11-B: High-Speed Exact Multi-Prime Augmented-Rank Engine (`fast_universal_comm.c`)
 *
 * Builds the exact monomial expansion matrix A for weight <= 2 passive commutative programs
 * (y_k = u + b_k * x, V_{k,a} = v_a + Q_k^{(a)}(x, u)) directly over 61-bit Crandall primes
 * p = 2^61 - c (c in {1, 31, 45, 229, 259}) with division-free modular multiplication,
 * deg_v-descending block ordering, active-nonzero sparse row elimination, and 24-core OpenMP.
 *
 * Supports:
 *   - General mode (eliminate_k0 = 1 when b_0 == 0 and Q_0 == 0, or 0 for full system)
 *   - Exact symmetric-path parity mode (sym_mode = 1 for b_{t-1-k} = -b_k with signed Q_mid)
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -o fast_universal_comm.so fast_universal_comm.c
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <omp.h>

#define MAX_K1 8
#define MAX_D  16
#define MAX_V  25   /* 1 (x) + MAX_K1 + MAX_D */
#define MAX_N  64

static const uint64_t MASK61 = (1ULL << 61) - 1ULL;

/* Division-free multiplication mod p = 2^61 - c (c <= 259) */
static inline uint64_t cmul(uint64_t a, uint64_t b, uint64_t p, uint64_t c) {
    __uint128_t prod = (__uint128_t)a * (__uint128_t)b;
    uint64_t lo = (uint64_t)prod & MASK61;
    uint64_t hi = (uint64_t)(prod >> 61);
    __uint128_t s = (__uint128_t)hi * c + lo;
    uint64_t lo2 = (uint64_t)s & MASK61;
    uint64_t hi2 = (uint64_t)(s >> 61);
    uint64_t res = lo2 + hi2 * c;
    if (res >= p) res -= p;
    if (res >= p) res -= p;
    return res;
}

static inline uint64_t cadd(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t s = a + b;
    return s >= p ? s - p : s;
}

static inline uint64_t cmod_i64(int64_t v, uint64_t p) {
    int64_t r = v % (int64_t)p;
    return r < 0 ? (uint64_t)(r + (int64_t)p) : (uint64_t)r;
}

static uint64_t crandall_pow(uint64_t base, uint64_t exp, uint64_t p, uint64_t c) {
    uint64_t res = 1;
    base %= p;
    while (exp > 0) {
        if (exp & 1) res = cmul(res, base, p, c);
        base = cmul(base, base, p, c);
        exp >>= 1;
    }
    return res;
}

static uint64_t cinv(uint64_t a, uint64_t p, uint64_t c) {
    return crandall_pow(a, p - 2, p, c);
}

/* Monomial struct */
typedef struct {
    uint8_t e[MAX_V];
    int16_t deg_v;
} mon_t;

/* Dense-bucketed or hash-merged multiplication of two small (x, u) polynomials */
static inline uint64_t hash_bytes(const uint8_t *e, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; i++) {
        h ^= (uint64_t)e[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* Open-addressing hash table for row lookup */
typedef struct {
    size_t mask;
    int32_t *slots; /* -1 if empty, else row index */
    const mon_t *mons;
    int dim;
} row_ht_t;

static void row_ht_build(row_ht_t *ht, const mon_t *mons, int nrow, int dim) {
    size_t sz = 16;
    while (sz < (size_t)nrow * 2 + 16) sz <<= 1;
    ht->mask = sz - 1;
    ht->slots = (int32_t *)malloc(sz * sizeof(int32_t));
    memset(ht->slots, 0xFF, sz * sizeof(int32_t));
    ht->mons = mons;
    ht->dim = dim;
    for (int i = 0; i < nrow; i++) {
        size_t pos = (size_t)hash_bytes(mons[i].e, dim) & ht->mask;
        while (ht->slots[pos] != -1) pos = (pos + 1) & ht->mask;
        ht->slots[pos] = i;
    }
}

static inline int32_t row_ht_find(const row_ht_t *ht, const uint8_t *e) {
    size_t pos = (size_t)hash_bytes(e, ht->dim) & ht->mask;
    while (1) {
        int32_t idx = ht->slots[pos];
        if (idx == -1) return -1;
        if (memcmp(ht->mons[idx].e, e, (size_t)ht->dim) == 0) return idx;
        pos = (pos + 1) & ht->mask;
    }
}

static void row_ht_free(row_ht_t *ht) {
    free(ht->slots);
    ht->slots = NULL;
}

/* Recursive monomial generator */
typedef struct {
    mon_t *arr;
    int count;
    int cap;
    int n1;
    int n2;
    int exact_wt;
    int filter_degx_pos; /* if 1, require e[0] > 0 */
    int sym_parity;      /* if 1, require (sum_{u} + sum_{sgn_v==-1}) % 2 == 0 */
    int has_x;           /* 1 for row_mons (idx 0 is x), 0 for out_mons */
    const int *sgn_v;
    uint8_t cur[MAX_V];
} mon_gen_t;

static void gen_mons_rec(mon_gen_t *g, int idx, int rem) {
    int m = g->n1 + g->n2;
    if (idx == m) {
        if (rem != 0) return;
        if (g->filter_degx_pos && g->cur[0] == 0) return;
        if (g->sym_parity) {
            int par = 0;
            int u_start = g->has_x ? 1 : 0;
            for (int i = u_start; i < g->n1; i++) par += g->cur[i];
            for (int a = 0; a < g->n2; a++) {
                if (g->sgn_v[a] == -1) par += g->cur[g->n1 + a];
            }
            if (par & 1) return;
        }
        if (g->arr) {
            if (g->count >= g->cap) return;
            mon_t *dst = &g->arr[g->count];
            memcpy(dst->e, g->cur, (size_t)m);
            int dv = 0;
            for (int a = 0; a < g->n2; a++) dv += g->cur[g->n1 + a];
            dst->deg_v = (int16_t)dv;
        }
        g->count++;
        return;
    }
    int w = (idx < g->n1) ? 1 : 2;
    if (idx == m - 1) {
        if (rem % w == 0) {
            g->cur[idx] = (uint8_t)(rem / w);
            gen_mons_rec(g, idx + 1, 0);
        }
        return;
    }
    int lim = rem / w;
    for (int e = 0; e <= lim; e++) {
        g->cur[idx] = (uint8_t)e;
        gen_mons_rec(g, idx + 1, rem - e * w);
    }
}

/* Sort monomials by deg_v DESCENDING so block-triangular structure is preserved! */
static int cmp_mon_degv_desc(const void *pa, const void *pb) {
    const mon_t *a = (const mon_t *)pa;
    const mon_t *b = (const mon_t *)pb;
    if (a->deg_v != b->deg_v) return (b->deg_v - a->deg_v);
    return memcmp(a->e, b->e, MAX_V);
}

/* Multiply polynomial P (over x, u_0..u_{k1-1}) by sparse polynomial Q into out_terms (dense-ish hash per thread) */
typedef struct {
    int k1;
    int xu_dim;
    int max_deg;
    /* Precomputed monomial index table for ALL (x, u) monomials of total degree <= N */
    int n_xu;
    uint8_t (*xu_mons)[MAX_K1 + 1];
    size_t ht_mask;
    int32_t *ht_slots;
    int *deg_offset; /* offset in xu_mons for each total degree 0..N+1 */
} xu_index_t;

static void gen_xu_rec(int dim, int idx, int rem, uint8_t *cur, uint8_t (*out)[MAX_K1 + 1], int *cnt) {
    if (idx == dim - 1) {
        cur[idx] = (uint8_t)rem;
        if (out) memcpy(out[*cnt], cur, (size_t)dim);
        (*cnt)++;
        return;
    }
    for (int e = 0; e <= rem; e++) {
        cur[idx] = (uint8_t)e;
        gen_xu_rec(dim, idx + 1, rem - e, cur, out, cnt);
    }
}

static void xu_index_build(xu_index_t *xi, int k1, int max_deg) {
    xi->k1 = k1;
    xi->xu_dim = k1 + 1;
    xi->max_deg = max_deg;
    xi->deg_offset = (int *)malloc((size_t)(max_deg + 2) * sizeof(int));
    uint8_t cur[MAX_K1 + 1] = {0};
    int total = 0;
    for (int d = 0; d <= max_deg; d++) {
        xi->deg_offset[d] = total;
        int c = 0;
        gen_xu_rec(xi->xu_dim, 0, d, cur, NULL, &c);
        total += c;
    }
    xi->deg_offset[max_deg + 1] = total;
    xi->n_xu = total;
    xi->xu_mons = (uint8_t (*)[MAX_K1 + 1])malloc((size_t)total * (MAX_K1 + 1));
    for (int d = 0; d <= max_deg; d++) {
        int c = xi->deg_offset[d];
        gen_xu_rec(xi->xu_dim, 0, d, cur, xi->xu_mons, &c);
    }
    size_t sz = 16;
    while (sz < (size_t)total * 2 + 16) sz <<= 1;
    xi->ht_mask = sz - 1;
    xi->ht_slots = (int32_t *)malloc(sz * sizeof(int32_t));
    memset(xi->ht_slots, 0xFF, sz * sizeof(int32_t));
    for (int i = 0; i < total; i++) {
        size_t pos = (size_t)hash_bytes(xi->xu_mons[i], xi->xu_dim) & xi->ht_mask;
        while (xi->ht_slots[pos] != -1) pos = (pos + 1) & xi->ht_mask;
        xi->ht_slots[pos] = i;
    }
}

static inline int32_t xu_find(const xu_index_t *xi, const uint8_t *e) {
    size_t pos = (size_t)hash_bytes(e, xi->xu_dim) & xi->ht_mask;
    while (1) {
        int32_t idx = xi->ht_slots[pos];
        if (idx == -1) return -1;
        if (memcmp(xi->xu_mons[idx], e, (size_t)xi->xu_dim) == 0) return idx;
        pos = (pos + 1) & xi->ht_mask;
    }
}

static void xu_index_free(xu_index_t *xi) {
    free(xi->deg_offset);
    free(xi->xu_mons);
    free(xi->ht_slots);
}

/* Sparse (x,u) poly indexed by xu_index_t */
typedef struct {
    int n;
    int32_t *idx;
    uint64_t *cf;
} sp_xu_t;

static sp_xu_t sp_xu_mul(const xu_index_t *xi, const sp_xu_t *A, const sp_xu_t *B,
                         int deg_out, uint64_t p, uint64_t c, uint64_t *scratch) {
    int off = xi->deg_offset[deg_out];
    int len = xi->deg_offset[deg_out + 1] - off;
    memset(scratch, 0, (size_t)len * sizeof(uint64_t));
    uint8_t sum_e[MAX_K1 + 1];
    int xu_dim = xi->xu_dim;
    for (int i = 0; i < A->n; i++) {
        const uint8_t *ea = xi->xu_mons[A->idx[i]];
        uint64_t ca = A->cf[i];
        for (int j = 0; j < B->n; j++) {
            const uint8_t *eb = xi->xu_mons[B->idx[j]];
            for (int l = 0; l < xu_dim; l++) sum_e[l] = (uint8_t)(ea[l] + eb[l]);
            int32_t pos = xu_find(xi, sum_e) - off;
            uint64_t prod = cmul(ca, B->cf[j], p, c);
            scratch[pos] = cadd(scratch[pos], prod, p);
        }
    }
    int nnz = 0;
    for (int i = 0; i < len; i++) if (scratch[i] != 0) nnz++;
    sp_xu_t res;
    res.n = nnz;
    res.idx = (int32_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int32_t));
    res.cf = (uint64_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(uint64_t));
    int w = 0;
    for (int i = 0; i < len; i++) {
        if (scratch[i] != 0) {
            res.idx[w] = off + i;
            res.cf[w] = scratch[i];
            w++;
        }
    }
    return res;
}

static void sp_xu_free(sp_xu_t *P) {
    free(P->idx);
    free(P->cf);
    P->idx = NULL;
    P->cf = NULL;
    P->n = 0;
}

/* DFS over r_a in 0..beta_a for one column (k, out_mon) */
typedef struct {
    const xu_index_t *xi;
    const row_ht_t *rht;
    const sp_xu_t *Q_k; /* Q_k[a] for a=0..d-1 */
    const uint64_t (*binom)[MAX_N + 1];
    int k1, d, N;
    int col_j;
    int stride; /* ncol + 1 */
    uint64_t *M;
    uint64_t p, c;
    int eliminate_k0;
    int sym_mode;
    const int *sgn_v;
    uint8_t beta[MAX_D];
    uint8_t gamma[MAX_D];
    uint64_t *scratch_levels[MAX_D + 1];
} dfs_ctx_t;

static void dfs_expand_v(dfs_ctx_t *ctx, int a, const sp_xu_t *cur_poly, int cur_deg, uint64_t mult_cf) {
    if (a == ctx->d) {
        /* Write cur_poly * mult_cf * v^gamma into matrix M[:, col_j] */
        uint8_t full_e[MAX_V];
        int xu_dim = ctx->xi->xu_dim;
        for (int b = 0; b < ctx->d; b++) full_e[xu_dim + b] = ctx->gamma[b];
        int v_par = 0;
        if (ctx->sym_mode) {
            for (int b = 0; b < ctx->d; b++) {
                if (ctx->sgn_v[b] == -1) v_par += ctx->gamma[b];
            }
        }
        for (int i = 0; i < cur_poly->n; i++) {
            const uint8_t *exu = ctx->xi->xu_mons[cur_poly->idx[i]];
            if (ctx->eliminate_k0 && exu[0] == 0) continue;
            if (ctx->sym_mode) {
                int par = v_par;
                for (int u = 1; u < xu_dim; u++) par += exu[u];
                if (par & 1) continue;
            }
            memcpy(full_e, exu, (size_t)xu_dim);
            int32_t row_i = row_ht_find(ctx->rht, full_e);
            if (row_i >= 0) {
                uint64_t val = cmul(cur_poly->cf[i], mult_cf, ctx->p, ctx->c);
                size_t idx = (size_t)row_i * (size_t)ctx->stride + (size_t)ctx->col_j;
                ctx->M[idx] = cadd(ctx->M[idx], val, ctx->p);
            }
        }
        return;
    }

    int ba = ctx->beta[a];
    if (ba == 0) {
        ctx->gamma[a] = 0;
        dfs_expand_v(ctx, a + 1, cur_poly, cur_deg, mult_cf);
        return;
    }

    /* Iterate r = 0..ba, maintaining poly_r = cur_poly * (Q_k[a])^r */
    sp_xu_t poly_r;
    poly_r.n = cur_poly->n;
    poly_r.idx = (int32_t *)malloc((size_t)(poly_r.n > 0 ? poly_r.n : 1) * sizeof(int32_t));
    poly_r.cf = (uint64_t *)malloc((size_t)(poly_r.n > 0 ? poly_r.n : 1) * sizeof(uint64_t));
    memcpy(poly_r.idx, cur_poly->idx, (size_t)poly_r.n * sizeof(int32_t));
    memcpy(poly_r.cf, cur_poly->cf, (size_t)poly_r.n * sizeof(uint64_t));

    for (int r = 0; r <= ba; r++) {
        ctx->gamma[a] = (uint8_t)(ba - r);
        uint64_t cf_r = cmul(mult_cf, ctx->binom[ba][r], ctx->p, ctx->c);
        if (poly_r.n > 0 && cf_r != 0) {
            dfs_expand_v(ctx, a + 1, &poly_r, cur_deg + 2 * r, cf_r);
        }
        if (r < ba) {
            if (ctx->Q_k[a].n == 0) {
                sp_xu_free(&poly_r);
                return;
            }
            sp_xu_t next_p = sp_xu_mul(ctx->xi, &poly_r, &ctx->Q_k[a],
                                       cur_deg + 2 * (r + 1), ctx->p, ctx->c,
                                       ctx->scratch_levels[a]);
            sp_xu_free(&poly_r);
            poly_r = next_p;
        }
    }
    sp_xu_free(&poly_r);
}

/*
 * Fast OpenMP sparse-accelerated one-pass augmented row-echelon elimination on M (R x (C+1)).
 * Eliminates columns 0..C-1; returns rank(A) in *out_rk_A and rank([A|e]) in *out_rk_aug.
 * Uses active nonzero-column list of pivot row for massive speedup on sparse polynomial matrices!
 */
static void crandall_aug_rank(uint64_t *M, int R, int C, uint64_t p, uint64_t c_mod,
                              int *out_rk_A, int *out_rk_aug) {
    int stride = C + 1;
    int *nz_cols = (int *)malloc((size_t)stride * sizeof(int));
    int row = 0;

    for (int col = 0; col < C && row < R; col++) {
        int piv = -1;
        for (int r = row; r < R; r++) {
            if (M[(size_t)r * stride + col] != 0) {
                piv = r;
                break;
            }
        }
        if (piv < 0) continue;

        if (piv != row) {
            uint64_t *r1 = M + (size_t)row * stride;
            uint64_t *r2 = M + (size_t)piv * stride;
            for (int j = col; j < stride; j++) {
                uint64_t tmp = r1[j];
                r1[j] = r2[j];
                r2[j] = tmp;
            }
        }

        uint64_t *prow = M + (size_t)row * stride;
        uint64_t inv = cinv(prow[col], p, c_mod);
        int nnz = 0;
        if (inv != 1) {
            for (int j = col; j < stride; j++) {
                uint64_t v = prow[j];
                if (v != 0) {
                    v = cmul(v, inv, p, c_mod);
                    prow[j] = v;
                    if (j > col) nz_cols[nnz++] = j;
                }
            }
        } else {
            for (int j = col + 1; j < stride; j++) {
                if (prow[j] != 0) nz_cols[nnz++] = j;
            }
        }

        int rem_rows = R - (row + 1);
        if (rem_rows > 0 && nnz > 0) {
            #pragma omp parallel for schedule(static) num_threads(16) if ((size_t)rem_rows * (size_t)nnz > 250000ULL)
            for (int r = row + 1; r < R; r++) {
                uint64_t *cur = M + (size_t)r * stride;
                uint64_t f = cur[col];
                if (f == 0) continue;
                cur[col] = 0;
                uint64_t neg_f = p - f;
                for (int t = 0; t < nnz; t++) {
                    int j = nz_cols[t];
                    uint64_t prod = cmul(neg_f, prow[j], p, c_mod);
                    cur[j] = cadd(cur[j], prod, p);
                }
            }
        } else if (rem_rows > 0) {
            for (int r = row + 1; r < R; r++) M[(size_t)r * stride + col] = 0;
        }
        row++;
    }

    free(nz_cols);
    *out_rk_A = row;
    int rhs_nz = 0;
    for (int r = row; r < R; r++) {
        if (M[(size_t)r * stride + C] != 0) {
            rhs_nz = 1;
            break;
        }
    }
    *out_rk_aug = row + rhs_nz;
}

/*
 * Exported C API:
 *   t           : number of segments (input accesses)
 *   k1          : number of weight-1 work registers
 *   d           : number of weight-2 work registers
 *   N           : target degree of x^N
 *   b_flat      : int64_t[t * k1], path coordinates b_k[i]
 *   q2_pairs    : int32_t[q2 * 2], ordered quadratic pairs (i0, i1) in (x, u_0..u_{k1-1})
 *   q2          : C(k1 + 2, 2)
 *   Q_flat      : int64_t[d * t * q2], exact integer coefficients of Q_k^{(a)} on q2_pairs
 *   eliminate_k0: 1 if b_0 == 0 and Q_0 == 0 (general mode), 0 otherwise
 *   sym_mode    : 1 for exact symmetric-parity mode (requires b_{t-1-k}=-b_k & signed Q_mid)
 *   sgn_v       : int32_t[d] (+1 or -1 for sym_mode, ignored if sym_mode == 0)
 *   prime_c     : uint64_t c where p = 2^61 - c
 *   out_info    : int64_t[5] -> [nrow, ncol, rank_A, rank_aug, solvable]
 */
int eval_universal_modp(
    int t, int k1, int d, int N,
    const int64_t *b_flat,
    const int32_t *q2_pairs, int q2,
    const int64_t *Q_flat,
    int eliminate_k0,
    int sym_mode,
    const int32_t *sgn_v_in,
    uint64_t prime_c,
    int64_t *out_info
) {
    if (k1 <= 0 || k1 > MAX_K1 || d < 0 || d > MAX_D || N <= 0 || N >= MAX_N) {
        return -1;
    }
    uint64_t p = (1ULL << 61) - prime_c;
    int dim = 1 + k1 + d;
    int sgn_v[MAX_D];
    for (int a = 0; a < d; a++) sgn_v[a] = sgn_v_in ? sgn_v_in[a] : 1;

    /* 1. Generate row_mons (weight N in x, u, v) sorted by deg_v DESCENDING */
    mon_gen_t rg;
    memset(&rg, 0, sizeof(rg));
    rg.n1 = 1 + k1;
    rg.n2 = d;
    rg.exact_wt = N;
    rg.filter_degx_pos = eliminate_k0 ? 1 : 0;
    rg.sym_parity = sym_mode ? 1 : 0;
    rg.has_x = 1;
    rg.sgn_v = sgn_v;
    gen_mons_rec(&rg, 0, N);
    int nrow = rg.count;
    mon_t *row_mons = (mon_t *)malloc((size_t)(nrow > 0 ? nrow : 1) * sizeof(mon_t));
    rg.arr = row_mons;
    rg.cap = nrow;
    rg.count = 0;
    gen_mons_rec(&rg, 0, N);
    qsort(row_mons, (size_t)nrow, sizeof(mon_t), cmp_mon_degv_desc);

    row_ht_t rht;
    row_ht_build(&rht, row_mons, nrow, dim);

    uint8_t tgt_e[MAX_V] = {0};
    tgt_e[0] = (uint8_t)N;
    int32_t tgt_row = row_ht_find(&rht, tgt_e);
    if (tgt_row < 0) {
        row_ht_free(&rht);
        free(row_mons);
        return -2;
    }

    /* 2. Generate out_mons (weight N in y, V) sorted by deg_v DESCENDING */
    mon_gen_t og;
    memset(&og, 0, sizeof(og));
    og.n1 = k1;
    og.n2 = d;
    og.exact_wt = N;
    og.filter_degx_pos = 0;
    og.sym_parity = 0;
    og.has_x = 0;
    og.sgn_v = sgn_v;
    gen_mons_rec(&og, 0, N);
    int n_out = og.count;
    mon_t *out_mons = (mon_t *)malloc((size_t)(n_out > 0 ? n_out : 1) * sizeof(mon_t));
    og.arr = out_mons;
    og.cap = n_out;
    og.count = 0;
    gen_mons_rec(&og, 0, N);
    qsort(out_mons, (size_t)n_out, sizeof(mon_t), cmp_mon_degv_desc);

    /* Determine active column list (k, mi) */
    int k_start = eliminate_k0 ? 1 : 0;
    int k_end = sym_mode ? ((t + 1) / 2) : t;
    int max_cols = (k_end - k_start) * n_out;
    int *col_k = (int *)malloc((size_t)(max_cols > 0 ? max_cols : 1) * sizeof(int));
    int *col_mi = (int *)malloc((size_t)(max_cols > 0 ? max_cols : 1) * sizeof(int));
    int ncol = 0;
    /* Group by out_mon FIRST (deg_v descending across ALL k!) so block structure is tightest! */
    for (int mi = 0; mi < n_out; mi++) {
        int par_out = 0;
        if (sym_mode) {
            for (int i = 0; i < k1; i++) par_out += out_mons[mi].e[i];
            for (int a = 0; a < d; a++) if (sgn_v[a] == -1) par_out += out_mons[mi].e[k1 + a];
        }
        for (int k = k_start; k < k_end; k++) {
            if (sym_mode && (t & 1) && k == (t / 2) && (par_out & 1)) continue;
            col_k[ncol] = k;
            col_mi[ncol] = mi;
            ncol++;
        }
    }

    int stride = ncol + 1;
    size_t mem_bytes = (size_t)nrow * (size_t)stride * sizeof(uint64_t);
    uint64_t *M = (uint64_t *)calloc((size_t)nrow * (size_t)stride, sizeof(uint64_t));
    if (!M) {
        fprintf(stderr, "OOM allocating %zu MB (%d x %d)\n", mem_bytes >> 20, nrow, stride);
        row_ht_free(&rht);
        free(row_mons);
        free(out_mons);
        free(col_k);
        free(col_mi);
        return -3;
    }
    M[(size_t)tgt_row * stride + ncol] = 1ULL;

    /* 3. Build xu_index and precompute Q_k[a] and y_{k,i}^e polynomials */
    xu_index_t xi;
    xu_index_build(&xi, k1, N);

    uint64_t binom[MAX_N + 1][MAX_N + 1];
    memset(binom, 0, sizeof(binom));
    for (int n = 0; n <= N; n++) {
        binom[n][0] = 1;
        for (int r = 1; r <= n; r++) {
            binom[n][r] = cadd(binom[n - 1][r - 1], binom[n - 1][r], p);
        }
    }

    /* Precompute Q_sp[k * d + a] */
    sp_xu_t *Q_sp = (sp_xu_t *)calloc((size_t)t * (size_t)(d > 0 ? d : 1), sizeof(sp_xu_t));
    for (int k = 0; k < t; k++) {
        for (int a = 0; a < d; a++) {
            const int64_t *qvec = Q_flat + ((size_t)a * t + k) * q2;
            int nnz = 0;
            for (int r = 0; r < q2; r++) if (cmod_i64(qvec[r], p) != 0) nnz++;
            sp_xu_t *dst = &Q_sp[k * d + a];
            dst->n = nnz;
            dst->idx = (int32_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int32_t));
            dst->cf = (uint64_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(uint64_t));
            int w = 0;
            for (int r = 0; r < q2; r++) {
                uint64_t v = cmod_i64(qvec[r], p);
                if (v != 0) {
                    uint8_t ex[MAX_K1 + 1] = {0};
                    ex[q2_pairs[2 * r]]++;
                    ex[q2_pairs[2 * r + 1]]++;
                    dst->idx[w] = xu_find(&xi, ex);
                    dst->cf[w] = v;
                    w++;
                }
            }
        }
    }

    /* Precompute y_pows[k][i][e] = (u_i + b_{k,i} * x)^e */
    int max_deg_len = 0;
    for (int deg = 0; deg <= N; deg++) {
        int l = xi.deg_offset[deg + 1] - xi.deg_offset[deg];
        if (l > max_deg_len) max_deg_len = l;
    }

    sp_xu_t *y_pows = (sp_xu_t *)calloc((size_t)t * k1 * (N + 1), sizeof(sp_xu_t));
    for (int k = 0; k < t; k++) {
        for (int i = 0; i < k1; i++) {
            uint64_t bki = cmod_i64(b_flat[k * k1 + i], p);
            for (int e = 0; e <= N; e++) {
                sp_xu_t *dst = &y_pows[(k * k1 + i) * (N + 1) + e];
                int max_t = (bki == 0) ? 1 : (e + 1);
                dst->idx = (int32_t *)malloc((size_t)max_t * sizeof(int32_t));
                dst->cf = (uint64_t *)malloc((size_t)max_t * sizeof(uint64_t));
                int w = 0;
                uint64_t bpow = 1;
                for (int r = 0; r <= e; r++) {
                    if (r > 0 && bki == 0) break;
                    uint64_t cf = cmul(binom[e][r], bpow, p, prime_c);
                    if (cf != 0) {
                        uint8_t ex[MAX_K1 + 1] = {0};
                        ex[0] = (uint8_t)r;
                        ex[1 + i] = (uint8_t)(e - r);
                        dst->idx[w] = xu_find(&xi, ex);
                        dst->cf[w] = cf;
                        w++;
                    }
                    bpow = cmul(bpow, bki, p, prime_c);
                }
                dst->n = w;
            }
        }
    }

    /* 4. Fill matrix M in parallel over columns! */
    #pragma omp parallel num_threads(16) if (ncol > 512)
    {
        uint64_t *y_scratch = (uint64_t *)malloc((size_t)max_deg_len * sizeof(uint64_t));
        uint64_t *lvl_scratch[MAX_D + 1];
        for (int a = 0; a <= d; a++) {
            lvl_scratch[a] = (uint64_t *)malloc((size_t)max_deg_len * sizeof(uint64_t));
        }

        #pragma omp for schedule(dynamic, 16)
        for (int cj = 0; cj < ncol; cj++) {
            int k = col_k[cj];
            const mon_t *om = &out_mons[col_mi[cj]];
            /* Build y_prod = prod_{i=0}^{k1-1} y_{k,i}^{om->e[i]} */
            sp_xu_t y_prod;
            y_prod.n = 1;
            y_prod.idx = (int32_t *)malloc(sizeof(int32_t));
            y_prod.cf = (uint64_t *)malloc(sizeof(uint64_t));
            uint8_t z0[MAX_K1 + 1] = {0};
            y_prod.idx[0] = xu_find(&xi, z0);
            y_prod.cf[0] = 1ULL;
            int y_deg = 0;
            for (int i = 0; i < k1; i++) {
                int ei = om->e[i];
                if (ei > 0) {
                    const sp_xu_t *yp = &y_pows[(k * k1 + i) * (N + 1) + ei];
                    sp_xu_t nxt = sp_xu_mul(&xi, &y_prod, yp, y_deg + ei, p, prime_c, y_scratch);
                    sp_xu_free(&y_prod);
                    y_prod = nxt;
                    y_deg += ei;
                }
            }

            dfs_ctx_t ctx;
            ctx.xi = &xi;
            ctx.rht = &rht;
            ctx.Q_k = &Q_sp[k * d];
            ctx.binom = binom;
            ctx.k1 = k1;
            ctx.d = d;
            ctx.N = N;
            ctx.col_j = cj;
            ctx.stride = stride;
            ctx.M = M;
            ctx.p = p;
            ctx.c = prime_c;
            ctx.eliminate_k0 = eliminate_k0;
            ctx.sym_mode = sym_mode;
            ctx.sgn_v = sgn_v;
            for (int a = 0; a < d; a++) ctx.beta[a] = om->e[k1 + a];
            for (int a = 0; a <= d; a++) ctx.scratch_levels[a] = lvl_scratch[a];

            dfs_expand_v(&ctx, 0, &y_prod, y_deg, 1ULL);
            sp_xu_free(&y_prod);
        }

        free(y_scratch);
        for (int a = 0; a <= d; a++) free(lvl_scratch[a]);
    }

    /* 5. Exact one-pass augmented rank */
    int rk_A = 0, rk_aug = 0;
    crandall_aug_rank(M, nrow, ncol, p, prime_c, &rk_A, &rk_aug);

    out_info[0] = nrow;
    out_info[1] = ncol;
    out_info[2] = rk_A;
    out_info[3] = rk_aug;
    out_info[4] = (rk_A == rk_aug) ? 1 : 0;

    /* Cleanup */
    free(M);
    for (int k = 0; k < t * d; k++) sp_xu_free(&Q_sp[k]);
    free(Q_sp);
    for (int i = 0; i < t * k1 * (N + 1); i++) sp_xu_free(&y_pows[i]);
    free(y_pows);
    xu_index_free(&xi);
    row_ht_free(&rht);
    free(row_mons);
    free(out_mons);
    free(col_k);
    free(col_mi);
    return 0;
}
