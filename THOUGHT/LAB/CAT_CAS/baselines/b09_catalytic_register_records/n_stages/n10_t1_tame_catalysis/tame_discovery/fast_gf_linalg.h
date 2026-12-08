#ifndef FAST_GF_LINALG_H
#define FAST_GF_LINALG_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <omp.h>

static inline uint64_t mod_add(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t s = a + b;
    return s >= p ? s - p : s;
}

static inline uint64_t mod_sub(uint64_t a, uint64_t b, uint64_t p) {
    return a >= b ? (a - b) : (a + p - b);
}

static inline uint64_t mod_mul(uint64_t a, uint64_t b, uint64_t p) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % p);
}

static inline uint64_t mod_pow(uint64_t base, uint64_t exp, uint64_t p) {
    uint64_t res = 1;
    base %= p;
    while (exp > 0) {
        if (exp & 1) res = mod_mul(res, base, p);
        base = mod_mul(base, base, p);
        exp >>= 1;
    }
    return res;
}

static inline uint64_t mod_inv(uint64_t a, uint64_t p) {
    return mod_pow(a % p, p - 2, p);
}

/* SplitMix64 deterministic RNG */
typedef struct {
    uint64_t state;
} rng64_t;

static inline uint64_t rng64_next(rng64_t *rng) {
    uint64_t z = (rng->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t rng64_mod(rng64_t *rng, uint64_t p) {
    return 1 + (rng64_next(rng) % (p - 1));
}

/*
 * Fast OpenMP-parallel RREF on matrix M of shape (R_fit, C_tot) stored row-major,
 * eliminating columns 0 .. C_lhs - 1.
 * Returns rank, fills piv_cols[0..rank-1] if non-NULL.
 * Mutates M in place!
 */
static int gf_rref_partial(uint64_t *M, int R_fit, int C_lhs, int C_tot, uint64_t p, int *piv_cols) {
    int row = 0;
    for (int c = 0; c < C_lhs && row < R_fit; c++) {
        int piv = -1;
        for (int r = row; r < R_fit; r++) {
            if (M[(size_t)r * C_tot + c] != 0) {
                piv = r;
                break;
            }
        }
        if (piv < 0) continue;
        if (piv != row) {
            uint64_t *r1 = M + (size_t)row * C_tot;
            uint64_t *r2 = M + (size_t)piv * C_tot;
            for (int j = c; j < C_tot; j++) {
                uint64_t tmp = r1[j];
                r1[j] = r2[j];
                r2[j] = tmp;
            }
        }
        uint64_t *prow = M + (size_t)row * C_tot;
        uint64_t inv = mod_inv(prow[c], p);
        if (inv != 1) {
            for (int j = c; j < C_tot; j++) {
                prow[j] = mod_mul(prow[j], inv, p);
            }
        }
        #pragma omp parallel for schedule(static) if (R_fit > 64 && (C_tot - c) > 32)
        for (int r = 0; r < R_fit; r++) {
            if (r == row) continue;
            uint64_t *cur = M + (size_t)r * C_tot;
            uint64_t f = cur[c];
            if (f == 0) continue;
            uint64_t neg_f = p - f;
            for (int j = c; j < C_tot; j++) {
                /* cur[j] = (cur[j] + (p - f) * prow[j]) % p */
                uint64_t prod = (uint64_t)(((__uint128_t)neg_f * (__uint128_t)prow[j]) % p);
                uint64_t s = cur[j] + prod;
                cur[j] = s >= p ? s - p : s;
            }
        }
        if (piv_cols) piv_cols[row] = c;
        row++;
    }
    return row;
}

/*
 * Row-echelon rank only (faster when we don't need full RREF, e.g. Jacobian rank!).
 * Eliminates only rows below pivot (2x faster than full RREF).
 */
static int gf_rank_only(uint64_t *M, int R, int C, uint64_t p) {
    int row = 0;
    for (int c = 0; c < C && row < R; c++) {
        int piv = -1;
        for (int r = row; r < R; r++) {
            if (M[(size_t)r * C + c] != 0) {
                piv = r;
                break;
            }
        }
        if (piv < 0) continue;
        if (piv != row) {
            uint64_t *r1 = M + (size_t)row * C;
            uint64_t *r2 = M + (size_t)piv * C;
            for (int j = c; j < C; j++) {
                uint64_t tmp = r1[j];
                r1[j] = r2[j];
                r2[j] = tmp;
            }
        }
        uint64_t *prow = M + (size_t)row * C;
        uint64_t inv = mod_inv(prow[c], p);
        #pragma omp parallel for schedule(static) if ((R - row) > 64 && (C - c) > 32)
        for (int r = row + 1; r < R; r++) {
            uint64_t *cur = M + (size_t)r * C;
            uint64_t f = cur[c];
            if (f == 0) continue;
            uint64_t scale = mod_mul(f, inv, p);
            uint64_t neg_s = p - scale;
            cur[c] = 0;
            for (int j = c + 1; j < C; j++) {
                uint64_t prod = (uint64_t)(((__uint128_t)neg_s * (__uint128_t)prow[j]) % p);
                uint64_t s = cur[j] + prod;
                cur[j] = s >= p ? s - p : s;
            }
        }
        row++;
    }
    return row;
}

/*
 * Compute nullspace of M_in (R, C) mod p.
 * Allocates *null_out of shape (nullity, C) row-major (caller frees!).
 * Returns rank; sets *out_nullity = C - rank.
 */
static int gf_nullspace(const uint64_t *M_in, int R, int C, uint64_t p,
                        uint64_t **null_out, int *out_nullity) {
    uint64_t *M = (uint64_t *)malloc((size_t)R * C * sizeof(uint64_t));
    memcpy(M, M_in, (size_t)R * C * sizeof(uint64_t));
    int *pivs = (int *)malloc((size_t)(R < C ? R : C) * sizeof(int));
    int rank = gf_rref_partial(M, R, C, C, p, pivs);
    int nullity = C - rank;
    *out_nullity = nullity;
    if (nullity == 0) {
        *null_out = NULL;
        free(M);
        free(pivs);
        return rank;
    }
    unsigned char *is_piv = (unsigned char *)calloc(C, 1);
    for (int i = 0; i < rank; i++) is_piv[pivs[i]] = 1;
    uint64_t *N = (uint64_t *)calloc((size_t)nullity * C, sizeof(uint64_t));
    int fi = 0;
    for (int c = 0; c < C; c++) {
        if (is_piv[c]) continue;
        uint64_t *nrow = N + (size_t)fi * C;
        nrow[c] = 1;
        for (int ri = 0; ri < rank; ri++) {
            uint64_t v = M[(size_t)ri * C + c];
            if (v != 0) nrow[pivs[ri]] = p - v;
        }
        fi++;
    }
    *null_out = N;
    free(is_piv);
    free(M);
    free(pivs);
    return rank;
}

/*
 * Test which right-hand sides x^1 .. x^{max_N} lie in col(A) mod p,
 * with strict independent holdout verification on rows R_fit .. R_tot - 1!
 * A has shape (R_tot, C) row-major. x_vals has length R_tot.
 * hits_mask[n] (1 <= n <= max_N) is set to 1 if verified hit, 0 otherwise.
 * Also returns rank of A[:R_fit, :].
 */
static int gf_eval_hits(const uint64_t *A, int R_fit, int R_tot, int C,
                        const uint64_t *x_vals, int max_N, uint64_t p,
                        unsigned char *hits_mask) {
    int C_tot = C + max_N;
    uint64_t *B = (uint64_t *)malloc((size_t)R_fit * C_tot * sizeof(uint64_t));
    for (int r = 0; r < R_fit; r++) {
        memcpy(B + (size_t)r * C_tot, A + (size_t)r * C, (size_t)C * sizeof(uint64_t));
        uint64_t xp = 1;
        uint64_t xv = x_vals[r] % p;
        for (int n = 1; n <= max_N; n++) {
            xp = mod_mul(xp, xv, p);
            B[(size_t)r * C_tot + C + n - 1] = xp;
        }
    }
    int *pivs = (int *)malloc((size_t)(R_fit < C ? R_fit : C) * sizeof(int));
    int rank = gf_rref_partial(B, R_fit, C, C_tot, p, pivs);

    uint64_t *sol = (uint64_t *)malloc((size_t)C * sizeof(uint64_t));
    memset(hits_mask, 0, (size_t)(max_N + 1));
    for (int n = 1; n <= max_N; n++) {
        int ok = 1;
        for (int r = rank; r < R_fit; r++) {
            if (B[(size_t)r * C_tot + C + n - 1] != 0) {
                ok = 0;
                break;
            }
        }
        if (!ok) continue;
        memset(sol, 0, (size_t)C * sizeof(uint64_t));
        for (int ri = 0; ri < rank; ri++) {
            sol[pivs[ri]] = B[(size_t)ri * C_tot + C + n - 1];
        }
        /* Independent holdout verification on rows R_fit .. R_tot - 1 */
        for (int r = R_fit; r < R_tot; r++) {
            __uint128_t acc = 0;
            const uint64_t *arow = A + (size_t)r * C;
            for (int c = 0; c < C; c++) {
                if (sol[c]) {
                    acc += (__uint128_t)arow[c] * (__uint128_t)sol[c];
                    if ((c & 15) == 15) acc %= p;
                }
            }
            uint64_t pred = (uint64_t)(acc % p);
            uint64_t truth = mod_pow(x_vals[r], (uint64_t)n, p);
            if (pred != truth) {
                ok = 0;
                break;
            }
        }
        if (ok) hits_mask[n] = 1;
    }
    free(sol);
    free(pivs);
    free(B);
    return rank;
}

#endif /* FAST_GF_LINALG_H */
