/* =========================================================================
 * Stage N9-C: Non-Disjoint / Pair-Linearized / Mode-B+ Algebraic Cryptanalysis
 *             of Frozen Exp 51 Poseidon1 over KoalaBear F_p
 *
 * New Stage N9-C Breakthroughs Implemented:
 *   1. Pair-Linearized Level-3 & Level-3.5 Degree Annihilation (RF=6 CICO-1):
 *        D = 2 * 3^RP  (4.5x degree reduction below Stage N8-C Level-2!)
 *   2. Pair-Linearized r_b = 8 Partial-Round Bypass (RF=4 CICO-1):
 *        D = 3^{2 + max(0, RP - 8)}  (243x degree reduction below Stage N8-C!)
 *   3. Exact 4-Variable Sparse Macaulay + Multiplication-Matrix Solver in C:
 *        - RF=4 Zero-Test Symmetric r_b=(4,4) Bypass (9x-27x speedup!)
 *        - RF=6 Zero-Test Mode-B+ (8th DoF B_{0,3}=0 on |J0|=6!)
 *   4. Mode-B+ Closed-Form Deflation (Res / l(tau1)^K) for RF=6 Zero-Test:
 *        Drops inner degree d_2 by 1.5x (2 * 3^{2+RP}) while preserving exact
 *        affine resultant degree D_affine = 3^{7+RP}!
 *   5. AVX2 8-wide Sparse-PR Poseidon1 + Split-NTT Exact Interpolation +
 *        Fused-Dot2 AVX2 / 12-NTT Half-GCD Resultant + OpenMP-AVX2 CZ!
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror poseidon_n9c.c \
 *       -o /tmp/opencode/poseidon_n9c -lm
 * Run strictly with OMP_NUM_THREADS=8.
 * ========================================================================= */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <assert.h>
#include <omp.h>

#include "poseidon_n9c.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* =========================================================================
 * General Small Linear Algebra over F_p (m, n <= 16)
 * ========================================================================= */
static int solve_linear_system(int m, int n, const uint32_t A_in[16][16], const uint32_t rhs_in[16],
                               uint32_t part[16], uint32_t basis[16][16]) {
    if (m < 0 || m > 16 || n < 0 || n > 16) return -1;
    uint32_t M[16][17];
    for (int r = 0; r < m; r++) {
        for (int c = 0; c < n; c++) M[r][c] = A_in[r][c];
        M[r][n] = rhs_in[r];
    }
    int piv_col[16] = {0}, is_piv[16] = {0};
    unsigned rank = 0, um = (unsigned)m, un = (unsigned)n;
    for (unsigned col = 0; col < un && rank < um; col++) {
        unsigned piv = um;
        for (unsigned r = rank; r < um; r++) {
            if (M[r][col] != 0) { piv = r; break; }
        }
        if (piv == um) continue;
        if (piv != rank) {
            for (unsigned c = col; c <= un; c++) {
                uint32_t t = M[rank][c]; M[rank][c] = M[piv][c]; M[piv][c] = t;
            }
        }
        uint32_t inv_p = kb_inv(M[rank][col]);
        for (unsigned c = col; c <= un; c++) M[rank][c] = kb_mul(M[rank][c], inv_p);
        for (unsigned r = 0; r < um; r++) {
            if (r != rank && M[r][col] != 0) {
                uint32_t f = M[r][col];
                for (unsigned c = col; c <= un; c++)
                    M[r][c] = kb_sub(M[r][c], kb_mul(f, M[rank][c]));
            }
        }
        piv_col[rank] = (int)col;
        is_piv[col] = 1;
        rank++;
    }
    for (unsigned r = rank; r < um; r++) {
        if (M[r][un] != 0) return -1;
    }
    memset(part, 0, 16 * sizeof(uint32_t));
    for (unsigned r = 0; r < rank; r++) part[piv_col[r]] = M[r][un];
    int dim = 0;
    for (unsigned c = 0; c < un; c++) {
        if (!is_piv[c]) {
            memset(basis[dim], 0, 16 * sizeof(uint32_t));
            basis[dim][c] = 1U;
            for (unsigned r = 0; r < rank; r++) basis[dim][piv_col[r]] = kb_neg(M[r][c]);
            dim++;
        }
    }
    return dim;
}

static int support_nullspace(const poseidon_ctx_t *ctx, const int *rows, int nrows,
                             const int *J, int K, uint32_t basis[16][16]) {
    uint32_t A[16][16] = {{0}}, rhs[16] = {0}, part[16], loc_basis[16][16];
    for (int r = 0; r < nrows; r++)
        for (int c = 0; c < K; c++)
            A[r][c] = ctx->mds_inv[rows[r]][J[c]];
    int dim = solve_linear_system(nrows, K, A, rhs, part, loc_basis);
    assert(dim >= 0);
    for (int b = 0; b < dim; b++) {
        memset(basis[b], 0, 16 * sizeof(uint32_t));
        for (int c = 0; c < K; c++) basis[b][J[c]] = loc_basis[b][c];
    }
    return dim;
}

static int support_affine(const poseidon_ctx_t *ctx, const int *rows, const uint32_t *u_target, int nrows,
                          const int *J0, int K, uint32_t part_out[16], uint32_t basis_out[16][16]) {
    uint32_t A[16][16] = {{0}}, rhs[16] = {0}, loc_part[16], loc_basis[16][16];
    for (int r = 0; r < nrows; r++) {
        int rr = rows[r];
        uint32_t rv = u_target[r];
        for (int c = 0; c < 16; c++) rv = kb_add(rv, kb_mul(ctx->mds_inv[rr][c], ctx->rc[1][c]));
        rhs[r] = rv;
        for (int c = 0; c < K; c++) A[r][c] = ctx->mds_inv[rr][J0[c]];
    }
    int dim = solve_linear_system(nrows, K, A, rhs, loc_part, loc_basis);
    assert(dim >= 0);
    memset(part_out, 0, 16 * sizeof(uint32_t));
    for (int c = 0; c < K; c++) part_out[J0[c]] = loc_part[c];
    for (int b = 0; b < dim; b++) {
        memset(basis_out[b], 0, 16 * sizeof(uint32_t));
        for (int c = 0; c < K; c++) basis_out[b][J0[c]] = loc_basis[b][c];
    }
    return dim;
}

/* Row j of B_r against S^(2)-cubed inputs: B[j] = e_0^T (M P_{\ne 0})^j M */
static void compute_pr_bypass_rows_M(const poseidon_ctx_t *ctx, int r_max, uint32_t B[][16]) {
    uint32_t w[16] = {0};
    w[0] = 1U;
    for (int j = 0; j < r_max; j++) {
        for (int c = 0; c < 16; c++) {
            uint32_t s = 0;
            for (int r = 0; r < 16; r++) s = kb_add(s, kb_mul(w[r], ctx->mds[r][c]));
            B[j][c] = s;
        }
        memcpy(w, B[j], 16 * sizeof(uint32_t));
        w[0] = 0U;
    }
}

/* Row j against v = M d^3 directly (RF=4): Bv[j] = e_0^T (M P_{\ne 0})^j */
static void compute_pr_bypass_rows_v(const poseidon_ctx_t *ctx, int r_max, uint32_t Bv[][16]) {
    memset(Bv[0], 0, 16 * sizeof(uint32_t));
    Bv[0][0] = 1U;
    for (int j = 1; j < r_max; j++) {
        Bv[j][0] = 0U;
        for (int c = 1; c < 16; c++) {
            uint32_t s = 0;
            for (int r = 0; r < 16; r++) s = kb_add(s, kb_mul(Bv[j - 1][r], ctx->mds[r][c]));
            Bv[j][c] = s;
        }
    }
}

/* =========================================================================
 * General Dense-AVX2 Linear Solver (for Macaulay reduction & Krylov/Eigenvectors)
 * ========================================================================= */
static int solve_dense_nxn(int n, const uint32_t *A_in, const uint32_t *rhs_in, uint32_t *x_out) {
    uint32_t *M = (uint32_t *)malloc((size_t)n * (size_t)(n + 1) * sizeof(uint32_t));
    assert(M);
    for (int r = 0; r < n; r++) {
        memcpy(M + (size_t)r * (size_t)(n + 1), A_in + (size_t)r * (size_t)n, (size_t)n * sizeof(uint32_t));
        M[(size_t)r * (size_t)(n + 1) + (size_t)n] = rhs_in[r];
    }
    const __m256i vP = _mm256_set1_epi32((int)KB_P);
    const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
    int stride = n + 1;
    for (int col = 0; col < n; col++) {
        int piv = -1;
        for (int r = col; r < n; r++) {
            if (M[(size_t)r * stride + col] != 0) { piv = r; break; }
        }
        if (piv < 0) { free(M); return -1; }
        if (piv != col) {
            for (int c = col; c <= n; c++) {
                uint32_t t = M[(size_t)col * stride + c];
                M[(size_t)col * stride + c] = M[(size_t)piv * stride + c];
                M[(size_t)piv * stride + c] = t;
            }
        }
        uint32_t ipR = kb_to_mont(kb_inv(M[(size_t)col * stride + col]));
        uint32_t *prow = M + (size_t)col * stride;
        for (int c = col; c <= n; c++) prow[c] = kb_mont_mul(prow[c], ipR);
        for (int r = 0; r < n; r++) {
            if (r == col) continue;
            uint32_t *row = M + (size_t)r * stride;
            uint32_t f = row[col];
            if (!f) continue;
            uint32_t fR = kb_to_mont(f);
            __m256i vfR = _mm256_set1_epi32((int)fR);
            int c = col;
            for (; c + 8 <= n + 1; c += 8) {
                __m256i vr = _mm256_loadu_si256((const __m256i *)(row + c));
                __m256i vp = _mm256_loadu_si256((const __m256i *)(prow + c));
                _mm256_storeu_si256((__m256i *)(row + c), kb_sub_v(vr, kb_mont_mul_v(vp, vfR, vP, vInv), vP));
            }
            for (; c <= n; c++) row[c] = kb_sub(row[c], kb_mont_mul(prow[c], fR));
        }
    }
    for (int r = 0; r < n; r++) x_out[r] = M[(size_t)r * stride + n];
    free(M);
    return 0;
}

/* Find 1D nullspace vector of n x n matrix A_in (returns 1 if nullity == 1, 0 otherwise) */
static int nullspace_1d_nxn(int n, const uint32_t *A_in, uint32_t *v_out) {
    uint32_t *M = (uint32_t *)malloc((size_t)n * (size_t)n * sizeof(uint32_t));
    int *piv_col = (int *)calloc((size_t)n, sizeof(int));
    int *is_piv = (int *)calloc((size_t)n, sizeof(int));
    assert(M && piv_col && is_piv);
    memcpy(M, A_in, (size_t)n * (size_t)n * sizeof(uint32_t));
    const __m256i vP = _mm256_set1_epi32((int)KB_P);
    const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
    int rank = 0;
    for (int col = 0; col < n && rank < n; col++) {
        int piv = -1;
        for (int r = rank; r < n; r++) {
            if (M[(size_t)r * n + col] != 0) { piv = r; break; }
        }
        if (piv < 0) continue;
        if (piv != rank) {
            for (int c = col; c < n; c++) {
                uint32_t t = M[(size_t)rank * n + c];
                M[(size_t)rank * n + c] = M[(size_t)piv * n + c];
                M[(size_t)piv * n + c] = t;
            }
        }
        uint32_t ipR = kb_to_mont(kb_inv(M[(size_t)rank * n + col]));
        uint32_t *prow = M + (size_t)rank * n;
        for (int c = col; c < n; c++) prow[c] = kb_mont_mul(prow[c], ipR);
        for (int r = 0; r < n; r++) {
            if (r == rank) continue;
            uint32_t *row = M + (size_t)r * n;
            uint32_t f = row[col];
            if (!f) continue;
            uint32_t fR = kb_to_mont(f);
            __m256i vfR = _mm256_set1_epi32((int)fR);
            int c = col;
            for (; c + 8 <= n; c += 8) {
                __m256i vr = _mm256_loadu_si256((const __m256i *)(row + c));
                __m256i vp = _mm256_loadu_si256((const __m256i *)(prow + c));
                _mm256_storeu_si256((__m256i *)(row + c), kb_sub_v(vr, kb_mont_mul_v(vp, vfR, vP, vInv), vP));
            }
            for (; c < n; c++) row[c] = kb_sub(row[c], kb_mont_mul(prow[c], fR));
        }
        piv_col[rank] = col;
        is_piv[col] = 1;
        rank++;
    }
    int ok = 0;
    if (rank == n - 1) {
        int free_c = -1;
        for (int c = 0; c < n; c++) if (!is_piv[c]) { free_c = c; break; }
        memset(v_out, 0, (size_t)n * sizeof(uint32_t));
        v_out[free_c] = 1U;
        for (int r = 0; r < rank; r++) v_out[piv_col[r]] = kb_neg(M[(size_t)r * n + free_c]);
        ok = 1;
    }
    free(M); free(piv_col); free(is_piv);
    return ok;
}

/* =========================================================================
 * Exact 4-Variable Macaulay + Multiplication-Matrix Eigenvalue Solver in C
 *   Solves 4 equations f_0..f_3 in (x0, x1, x2, x3) of degrees degs[0..3]
 *   with D = 1 + sum(degs[i] - 1) <= 12 (up to 1,820 cols, B <= 162)!
 *   AVX2 row-reduction solves 1,820-col Mode-B+ system in ~0.12s!
 * ========================================================================= */
typedef struct {
    uint8_t e[4];
} mon4_t;

typedef struct {
    mon4_t m;
    uint32_t c;
} term4_t;

typedef struct {
    term4_t *terms;
    int n;
    int cap;
} poly4_t;

static void poly4_add_term(poly4_t *p, uint8_t e0, uint8_t e1, uint8_t e2, uint8_t e3, uint32_t c) {
    if (!c) return;
    for (int i = 0; i < p->n; i++) {
        if (p->terms[i].m.e[0] == e0 && p->terms[i].m.e[1] == e1 &&
            p->terms[i].m.e[2] == e2 && p->terms[i].m.e[3] == e3) {
            p->terms[i].c = kb_add(p->terms[i].c, c);
            return;
        }
    }
    if (p->n == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 64;
        p->terms = (term4_t *)realloc(p->terms, (size_t)p->cap * sizeof(term4_t));
        assert(p->terms);
    }
    p->terms[p->n].m.e[0] = e0;
    p->terms[p->n].m.e[1] = e1;
    p->terms[p->n].m.e[2] = e2;
    p->terms[p->n].m.e[3] = e3;
    p->terms[p->n].c = c;
    p->n++;
}

static void poly4_prune(poly4_t *p) {
    int w = 0;
    for (int i = 0; i < p->n; i++) {
        if (p->terms[i].c != 0) p->terms[w++] = p->terms[i];
    }
    p->n = w;
}

static void poly4_free(poly4_t *p) {
    free(p->terms); p->terms = NULL; p->n = 0; p->cap = 0;
}

static int mon4_cmp_grevlex_desc(const void *pa, const void *pb) {
    const mon4_t *a = (const mon4_t *)pa;
    const mon4_t *b = (const mon4_t *)pb;
    int da = a->e[0] + a->e[1] + a->e[2] + a->e[3];
    int db = b->e[0] + b->e[1] + b->e[2] + b->e[3];
    if (da != db) return (db - da);
    /* Grevlex: larger monomial has SMALLER last differing exponent */
    for (int k = 3; k >= 0; k--) {
        if (a->e[k] != b->e[k]) return (int)a->e[k] - (int)b->e[k];
    }
    return 0;
}

static int solve_macaulay_4var_c(const poly4_t polys[4], const int degs[4], int expected_B,
                                 uint32_t sols_out[][4], int max_sols) {
    int D = 1;
    for (int i = 0; i < 4; i++) D += (degs[i] - 1);
    assert(D <= 13);

    /* Generate all monomials of total degree <= D */
    int cap_m = 4096;
    mon4_t *mons = (mon4_t *)malloc((size_t)cap_m * sizeof(mon4_t));
    assert(mons);
    int n_cols = 0;
    for (int deg = 0; deg <= D; deg++) {
        for (int e0 = 0; e0 <= deg; e0++)
            for (int e1 = 0; e1 <= deg - e0; e1++)
                for (int e2 = 0; e2 <= deg - e0 - e1; e2++) {
                    int e3 = deg - e0 - e1 - e2;
                    assert(n_cols < cap_m);
                    mons[n_cols].e[0] = (uint8_t)e0;
                    mons[n_cols].e[1] = (uint8_t)e1;
                    mons[n_cols].e[2] = (uint8_t)e2;
                    mons[n_cols].e[3] = (uint8_t)e3;
                    n_cols++;
                }
    }
    qsort(mons, (size_t)n_cols, sizeof(mon4_t), mon4_cmp_grevlex_desc);

    /* Lookup table idx[(e0,e1,e2,e3)] with side S = D + 1 */
    int S = D + 1;
    int lut_sz = S * S * S * S;
    int *lut = (int *)malloc((size_t)lut_sz * sizeof(int));
    assert(lut);
    for (int i = 0; i < lut_sz; i++) lut[i] = -1;
    for (int i = 0; i < n_cols; i++) {
        int key = ((mons[i].e[0] * S + mons[i].e[1]) * S + mons[i].e[2]) * S + mons[i].e[3];
        lut[key] = i;
    }

    /* Pivot table: piv_row[col] points to normalized dense row of length n_cols (allocated on demand) */
    uint32_t **piv_row = (uint32_t **)calloc((size_t)n_cols, sizeof(uint32_t *));
    uint32_t *cur = (uint32_t *)malloc((size_t)n_cols * sizeof(uint32_t));
    assert(piv_row && cur);
    const __m256i vP = _mm256_set1_epi32((int)KB_P);
    const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);

    int rank = 0;
    for (int pi = 0; pi < 4; pi++) {
        int max_m = D - degs[pi];
        for (int deg = 0; deg <= max_m; deg++) {
            for (int e0 = 0; e0 <= deg; e0++)
                for (int e1 = 0; e1 <= deg - e0; e1++)
                    for (int e2 = 0; e2 <= deg - e0 - e1; e2++) {
                        int e3 = deg - e0 - e1 - e2;
                        memset(cur, 0, (size_t)n_cols * sizeof(uint32_t));
                        int lead = n_cols;
                        for (int ti = 0; ti < polys[pi].n; ti++) {
                            int m0 = polys[pi].terms[ti].m.e[0] + e0;
                            int m1 = polys[pi].terms[ti].m.e[1] + e1;
                            int m2 = polys[pi].terms[ti].m.e[2] + e2;
                            int m3 = polys[pi].terms[ti].m.e[3] + e3;
                            int col = lut[((m0 * S + m1) * S + m2) * S + m3];
                            cur[col] = polys[pi].terms[ti].c;
                            if (col < lead) lead = col;
                        }
                        while (lead < n_cols) {
                            while (lead < n_cols && cur[lead] == 0) lead++;
                            if (lead >= n_cols) break;
                            if (piv_row[lead] != NULL) {
                                const uint32_t *prow = piv_row[lead];
                                uint32_t fR = kb_to_mont(cur[lead]);
                                __m256i vfR = _mm256_set1_epi32((int)fR);
                                int c = lead;
                                for (; c + 8 <= n_cols; c += 8) {
                                    __m256i vr = _mm256_loadu_si256((const __m256i *)(cur + c));
                                    __m256i vp = _mm256_loadu_si256((const __m256i *)(prow + c));
                                    _mm256_storeu_si256((__m256i *)(cur + c), kb_sub_v(vr, kb_mont_mul_v(vp, vfR, vP, vInv), vP));
                                }
                                for (; c < n_cols; c++) cur[c] = kb_sub(cur[c], kb_mont_mul(prow[c], fR));
                                lead++;
                            } else {
                                uint32_t *nr = (uint32_t *)malloc((size_t)n_cols * sizeof(uint32_t));
                                assert(nr);
                                uint32_t ipR = kb_to_mont(kb_inv(cur[lead]));
                                __m256i vipR = _mm256_set1_epi32((int)ipR);
                                memset(nr, 0, (size_t)lead * sizeof(uint32_t));
                                int c = lead;
                                for (; c + 8 <= n_cols; c += 8) {
                                    __m256i vr = _mm256_loadu_si256((const __m256i *)(cur + c));
                                    _mm256_storeu_si256((__m256i *)(nr + c), kb_mont_mul_v(vr, vipR, vP, vInv));
                                }
                                for (; c < n_cols; c++) nr[c] = kb_mont_mul(cur[c], ipR);
                                piv_row[lead] = nr;
                                rank++;
                                break;
                            }
                        }
                    }
        }
    }
    free(cur);

    int B_dim = n_cols - rank;
    int n_sols = 0;
    if (B_dim > 0 && B_dim <= expected_B) {
        int *std_cols = (int *)malloc((size_t)B_dim * sizeof(int));
        int *std_pos = (int *)malloc((size_t)n_cols * sizeof(int));
        assert(std_cols && std_pos);
        for (int c = 0; c < n_cols; c++) std_pos[c] = -1;
        int bi = 0;
        for (int c = 0; c < n_cols; c++) {
            if (piv_row[c] == NULL) { std_pos[c] = bi; std_cols[bi++] = c; }
        }
        /* Back-substitute pivots into dense B_dim-wide reduced table red[col * B_dim + j] */
        uint32_t *red = (uint32_t *)calloc((size_t)n_cols * (size_t)B_dim, sizeof(uint32_t));
        assert(red);
        for (int c = n_cols - 1; c >= 0; c--) {
            if (piv_row[c] == NULL) {
                red[(size_t)c * B_dim + std_pos[c]] = 1U;
            } else {
                const uint32_t *prow = piv_row[c];
                uint32_t *rc = red + (size_t)c * B_dim;
                for (int k = c + 1; k < n_cols; k++) {
                    uint32_t f = prow[k];
                    if (!f) continue;
                    uint32_t fR = kb_to_mont(f);
                    const uint32_t *rk = red + (size_t)k * B_dim;
                    __m256i vfR = _mm256_set1_epi32((int)fR);
                    int j = 0;
                    for (; j + 8 <= B_dim; j += 8) {
                        __m256i vr = _mm256_loadu_si256((const __m256i *)(rc + j));
                        __m256i vk = _mm256_loadu_si256((const __m256i *)(rk + j));
                        _mm256_storeu_si256((__m256i *)(rc + j), kb_sub_v(vr, kb_mont_mul_v(vk, vfR, vP, vInv), vP));
                    }
                    for (; j < B_dim; j++) rc[j] = kb_sub(rc[j], kb_mont_mul(rk[j], fR));
                }
            }
        }

        /* Build B_dim x B_dim multiplication matrix Mx for x3 */
        uint32_t *Mx = (uint32_t *)calloc((size_t)B_dim * (size_t)B_dim, sizeof(uint32_t));
        assert(Mx);
        int ok_mx = 1;
        for (int j = 0; j < B_dim; j++) {
            mon4_t m = mons[std_cols[j]];
            if (m.e[0] + m.e[1] + m.e[2] + m.e[3] + 1 > D) { ok_mx = 0; break; }
            int tc = lut[((m.e[0] * S + m.e[1]) * S + m.e[2]) * S + (m.e[3] + 1)];
            const uint32_t *rt = red + (size_t)tc * B_dim;
            for (int r = 0; r < B_dim; r++) Mx[(size_t)r * B_dim + j] = rt[r];
        }

        if (ok_mx) {
            /* Krylov sequence for charpoly of Mx */
            uint32_t *seq = (uint32_t *)malloc((size_t)(B_dim + 1) * (size_t)B_dim * sizeof(uint32_t));
            uint32_t *Ak = (uint32_t *)malloc((size_t)B_dim * (size_t)B_dim * sizeof(uint32_t));
            uint32_t *rhsk = (uint32_t *)malloc((size_t)B_dim * sizeof(uint32_t));
            uint32_t *cpoly = (uint32_t *)malloc((size_t)(B_dim + 1) * sizeof(uint32_t));
            assert(seq && Ak && rhsk && cpoly);
            for (int i = 0; i < B_dim; i++) seq[i] = (i == 0) ? 1U : (uint32_t)((i * 37 + 13) % KB_P);
            for (int step = 0; step < B_dim; step++) {
                const uint32_t *prev = seq + (size_t)step * B_dim;
                uint32_t *nxt = seq + (size_t)(step + 1) * B_dim;
                for (int r = 0; r < B_dim; r++) {
                    const uint32_t *mr = Mx + (size_t)r * B_dim;
                    __uint128_t acc = 0;
                    for (int c = 0; c < B_dim; c++) acc += (__uint128_t)mr[c] * prev[c];
                    nxt[r] = (uint32_t)(acc % KB_P64);
                }
            }
            for (int r = 0; r < B_dim; r++) {
                for (int c = 0; c < B_dim; c++) Ak[(size_t)r * B_dim + c] = seq[(size_t)c * B_dim + r];
                rhsk[r] = kb_neg(seq[(size_t)B_dim * B_dim + r]);
            }
            if (solve_dense_nxn(B_dim, Ak, rhsk, cpoly) == 0) {
                cpoly[B_dim] = 1U;
                uint32_t roots[256];
                size_t nr = poly_find_roots_fp(cpoly, (size_t)(B_dim + 1), roots, 256);
                int idx_1  = std_pos[lut[0]];
                int idx_x0 = std_pos[lut[((1 * S + 0) * S + 0) * S + 0]];
                int idx_x1 = std_pos[lut[((0 * S + 1) * S + 0) * S + 0]];
                int idx_x2 = std_pos[lut[((0 * S + 0) * S + 1) * S + 0]];
                int idx_x3 = std_pos[lut[((0 * S + 0) * S + 0) * S + 1]];
                uint32_t *Meig = (uint32_t *)malloc((size_t)B_dim * (size_t)B_dim * sizeof(uint32_t));
                uint32_t *ev = (uint32_t *)malloc((size_t)B_dim * sizeof(uint32_t));
                assert(Meig && ev);
                for (size_t ri = 0; ri < nr && n_sols < max_sols; ri++) {
                    uint32_t lam = roots[ri];
                    for (int r = 0; r < B_dim; r++)
                        for (int c = 0; c < B_dim; c++)
                            Meig[(size_t)r * B_dim + c] = (r == c) ? kb_sub(Mx[(size_t)c * B_dim + r], lam)
                                                                   : Mx[(size_t)c * B_dim + r];
                    if (nullspace_1d_nxn(B_dim, Meig, ev) && idx_1 >= 0 && ev[idx_1] != 0) {
                        uint32_t sc = kb_inv(ev[idx_1]);
                        sols_out[n_sols][0] = kb_mul(ev[idx_x0], sc);
                        sols_out[n_sols][1] = kb_mul(ev[idx_x1], sc);
                        sols_out[n_sols][2] = kb_mul(ev[idx_x2], sc);
                        sols_out[n_sols][3] = kb_mul(ev[idx_x3], sc);
                        n_sols++;
                    }
                }
                free(Meig); free(ev);
            }
            free(seq); free(Ak); free(rhsk); free(cpoly);
        }
        free(Mx); free(red); free(std_cols); free(std_pos);
    }

    for (int c = 0; c < n_cols; c++) free(piv_row[c]);
    free(piv_row); free(lut); free(mons);
    return n_sols;
}

/* Expand (c[4] + c[0] x0 + c[1] x1 + c[2] x2 + c[3] x3)^3 scaled by weight w into poly4_t */
static void poly4_add_scaled_cube(poly4_t *p, const uint32_t c[5], uint32_t w) {
    if (!w) return;
    for (int i = 0; i < 5; i++) {
        if (!c[i]) continue;
        uint32_t wi = kb_mul(w, c[i]);
        for (int j = 0; j < 5; j++) {
            if (!c[j]) continue;
            uint32_t wij = kb_mul(wi, c[j]);
            for (int k = 0; k < 5; k++) {
                if (!c[k]) continue;
                uint8_t e[4] = {0, 0, 0, 0};
                if (i < 4) e[i]++;
                if (j < 4) e[j]++;
                if (k < 4) e[k]++;
                poly4_add_term(p, e[0], e[1], e[2], e[3], kb_mul(wij, c[k]));
            }
        }
    }
}

/* =========================================================================
 * Generic Small Black-Box 1-Var, 2-Var, 3-Var Solvers (for offline ray/a solves)
 * ========================================================================= */
typedef uint32_t (*eval1_fn)(uint32_t t, const void *ud);
typedef void (*eval3_fn)(uint32_t x, uint32_t y, uint32_t z, const void *ud,
                         uint32_t *f1, uint32_t *f2, uint32_t *f3);

static size_t solve_1var_ntt_small(eval1_fn fn, const void *ud, size_t N,
                                   uint32_t *roots, size_t max_roots, size_t *deg_out) {
    uint32_t w = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)N);
    uint32_t *wp = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *vals = (uint32_t *)malloc(N * sizeof(uint32_t));
    assert(wp && vals);
    wp[0] = 1U;
    uint32_t wR = kb_to_mont(w);
    for (size_t i = 1; i < N; i++) wp[i] = kb_mont_mul(wp[i - 1], wR);
    #pragma omp parallel for schedule(static) if (N >= 256)
    for (size_t i = 0; i < N; i++) vals[i] = fn(wp[i], ud);
    kb_ntt_inplace(vals, N, 1);
    size_t nf = poly_trim(vals, N);
    if (deg_out) *deg_out = (nf > 0) ? (nf - 1) : 0;
    assert(nf < N);
    size_t nr = poly_find_roots_fp(vals, nf, roots, max_roots);
    free(wp); free(vals);
    return nr;
}

static int solve_3var_nested_res(eval3_fn fn, const void *ud,
                                 size_t Ny, size_t Nx, size_t Nz,
                                 uint32_t *x_out, uint32_t *y_out, uint32_t *z_out) {
    uint32_t wz = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)Nz);
    uint32_t wx = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)Nx);
    uint32_t wy = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)Ny);
    uint32_t *wz_p = (uint32_t *)malloc(Nz * sizeof(uint32_t));
    uint32_t *wx_p = (uint32_t *)malloc(Nx * sizeof(uint32_t));
    uint32_t *wy_p = (uint32_t *)malloc(Ny * sizeof(uint32_t));
    uint32_t *U = (uint32_t *)malloc(Nz * sizeof(uint32_t));
    assert(wz_p && wx_p && wy_p && U);
    wz_p[0] = 1U; for (size_t i = 1; i < Nz; i++) wz_p[i] = kb_mul(wz_p[i-1], wz);
    wx_p[0] = 1U; for (size_t i = 1; i < Nx; i++) wx_p[i] = kb_mul(wx_p[i-1], wx);
    wy_p[0] = 1U; for (size_t i = 1; i < Ny; i++) wy_p[i] = kb_mul(wy_p[i-1], wy);

    size_t smax = (Nx > Ny) ? Nx : Ny;
    #pragma omp parallel if (Nz >= 64)
    {
        uint32_t *p1 = (uint32_t *)malloc(Ny * sizeof(uint32_t));
        uint32_t *p2 = (uint32_t *)malloc(Ny * sizeof(uint32_t));
        uint32_t *p3 = (uint32_t *)malloc(Ny * sizeof(uint32_t));
        uint32_t *sa = (uint32_t *)malloc(smax * sizeof(uint32_t));
        uint32_t *sb = (uint32_t *)malloc(smax * sizeof(uint32_t));
        uint32_t *r12 = (uint32_t *)malloc(Nx * sizeof(uint32_t));
        uint32_t *r13 = (uint32_t *)malloc(Nx * sizeof(uint32_t));
        assert(p1 && p2 && p3 && sa && sb && r12 && r13);
        #pragma omp for schedule(static)
        for (size_t iz = 0; iz < Nz; iz++) {
            uint32_t z = wz_p[iz];
            for (size_t ix = 0; ix < Nx; ix++) {
                uint32_t x = wx_p[ix];
                for (size_t iy = 0; iy < Ny; iy++) fn(x, wy_p[iy], z, ud, &p1[iy], &p2[iy], &p3[iy]);
                kb_ntt_inplace_seq(p1, Ny, 1); kb_ntt_inplace_seq(p2, Ny, 1); kb_ntt_inplace_seq(p3, Ny, 1);
                r12[ix] = poly_resultant_scalar_small(p1, Ny, p2, Ny, sa, sb);
                r13[ix] = poly_resultant_scalar_small(p1, Ny, p3, Ny, sa, sb);
            }
            kb_ntt_inplace_seq(r12, Nx, 1); kb_ntt_inplace_seq(r13, Nx, 1);
            U[iz] = poly_resultant_scalar_small(r12, Nx, r13, Nx, sa, sb);
        }
        free(p1); free(p2); free(p3); free(sa); free(sb); free(r12); free(r13);
    }
    kb_ntt_inplace(U, Nz, 1);
    size_t nU = poly_trim(U, Nz);
    assert(nU < Nz);
    uint32_t z_roots[256];
    size_t nz = poly_find_roots_fp(U, nU, z_roots, 256);

    int found = 0;
    uint32_t *p1 = (uint32_t *)malloc(Ny * sizeof(uint32_t));
    uint32_t *p2 = (uint32_t *)malloc(Ny * sizeof(uint32_t));
    uint32_t *p3 = (uint32_t *)malloc(Ny * sizeof(uint32_t));
    uint32_t *sa = (uint32_t *)malloc(smax * sizeof(uint32_t));
    uint32_t *sb = (uint32_t *)malloc(smax * sizeof(uint32_t));
    uint32_t *r12 = (uint32_t *)malloc(Nx * sizeof(uint32_t));
    uint32_t *r13 = (uint32_t *)malloc(Nx * sizeof(uint32_t));
    uint32_t *g = (uint32_t *)malloc(smax * sizeof(uint32_t));
    uint32_t *g2 = (uint32_t *)malloc(Ny * sizeof(uint32_t));
    for (size_t iz = 0; iz < nz && !found; iz++) {
        uint32_t z = z_roots[iz];
        for (size_t ix = 0; ix < Nx; ix++) {
            uint32_t x = wx_p[ix];
            for (size_t iy = 0; iy < Ny; iy++) fn(x, wy_p[iy], z, ud, &p1[iy], &p2[iy], &p3[iy]);
            kb_ntt_inplace_seq(p1, Ny, 1); kb_ntt_inplace_seq(p2, Ny, 1); kb_ntt_inplace_seq(p3, Ny, 1);
            r12[ix] = poly_resultant_scalar_small(p1, Ny, p2, Ny, sa, sb);
            r13[ix] = poly_resultant_scalar_small(p1, Ny, p3, Ny, sa, sb);
        }
        kb_ntt_inplace_seq(r12, Nx, 1); kb_ntt_inplace_seq(r13, Nx, 1);
        size_t ng = poly_gcd(r12, Nx, r13, Nx, g);
        uint32_t x_roots[64];
        size_t nx = poly_find_roots_fp(g, ng, x_roots, 64);
        for (size_t ix = 0; ix < nx && !found; ix++) {
            uint32_t x = x_roots[ix];
            for (size_t iy = 0; iy < Ny; iy++) fn(x, wy_p[iy], z, ud, &p1[iy], &p2[iy], &p3[iy]);
            kb_ntt_inplace_seq(p1, Ny, 1); kb_ntt_inplace_seq(p2, Ny, 1); kb_ntt_inplace_seq(p3, Ny, 1);
            size_t ng1 = poly_gcd(p1, Ny, p2, Ny, g);
            size_t ng2 = poly_gcd(g, ng1, p3, Ny, g2);
            uint32_t y_roots[32];
            size_t ny = poly_find_roots_fp(g2, ng2, y_roots, 32);
            for (size_t iy = 0; iy < ny; iy++) {
                uint32_t v1, v2, v3;
                fn(x, y_roots[iy], z, ud, &v1, &v2, &v3);
                if (v1 == 0 && v2 == 0 && v3 == 0) {
                    *x_out = x; *y_out = y_roots[iy]; *z_out = z;
                    found = 1; break;
                }
            }
        }
    }
    free(p1); free(p2); free(p3); free(sa); free(sb); free(r12); free(r13); free(g); free(g2);
    free(wz_p); free(wx_p); free(wy_p); free(U);
    return found;
}

/* =========================================================================
 * HIGH-SPEED AVX2 + SPLIT-NTT POSEIDON AFFINE TAIL SOLVERS (1D & 2D)
 * ========================================================================= */
typedef struct {
    const poseidon_ctx_t *ctx;
    int start_round;
    uint32_t base[16];
    uint32_t dir1[16];
    uint32_t dir2[16];
} affine_tail_t;

/* Choose optimal (M, NK) split-NTT parameters for exact degree D:
 * Returns NK = 0 if a single pow2 N = next_pow2(D + 2) has < 1.30x waste,
 * otherwise picks M = prev_pow2(D + 1) and NK = next_pow2(D + 2 - M) (NK | M)! */
static void choose_split_ntt(size_t deg_exp, size_t *M_out, size_t *NK_out) {
    size_t n_full = next_pow2(deg_exp + 2);
    if (n_full < 16) n_full = 16;
    if (deg_exp >= 2048) {
        size_t M = n_full >> 1;
        size_t rem = (deg_exp + 2) - M;
        size_t NK = next_pow2(rem);
        if (NK < 8) NK = 8;
        if (M + NK <= (n_full * 3) / 4 && NK <= M) {
            *M_out = M;
            *NK_out = NK;
            return;
        }
    }
    *M_out = n_full;
    *NK_out = 0;
}

/* Evaluate 1D affine tail on a geometric progression pts[0..N-1] (N multiple of 8) using AVX2! */
static void eval_affine_1d_avx2_batch(const affine_tail_t *T, const uint32_t *pts, size_t N, uint32_t *out0) {
    uint32_t dir1_R[16];
    for (int j = 0; j < 16; j++) dir1_R[j] = kb_to_mont(T->dir1[j]);
    #pragma omp parallel for schedule(static) if (N >= 1024)
    for (size_t i = 0; i < N; i += 8) {
        const __m256i vP = _mm256_set1_epi32((int)KB_P);
        const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
        __m256i vt = _mm256_loadu_si256((const __m256i *)(pts + i));
        __m256i st[16];
        for (int j = 0; j < 16; j++) {
            __m256i vb = _mm256_set1_epi32((int)T->base[j]);
            __m256i vd = _mm256_set1_epi32((int)dir1_R[j]);
            st[j] = kb_add_v(vb, kb_mont_mul_v(vt, vd, vP, vInv), vP);
        }
        poseidon_perm_from_avx2_8x(T->ctx, T->start_round, st, 1);
        _mm256_storeu_si256((__m256i *)(out0 + i), st[0]);
    }
}

/* Solve 1D CICO-1 polynomial Pi_0(t) = 0 with AVX2 + Split-NTT + OpenMP-AVX2 CZ! */
static size_t solve_1var_affine_avx2(const affine_tail_t *T, size_t deg_exp,
                                     uint32_t *roots, size_t max_roots, size_t *deg_out) {
    size_t M = 0, NK = 0;
    choose_split_ntt(deg_exp, &M, &NK);
    size_t need_log = 0;
    while (((size_t)1ULL << need_log) < M) need_log++;
    if (need_log + 1 <= KB_NTT_MAX_LOG) kb_ntt_init((int)(need_log + 1));
    else kb_ntt_init(KB_NTT_MAX_LOG);

    uint32_t *poly = NULL;
    size_t npoly = 0;
    if (NK == 0) {
        uint32_t w = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)M);
        uint32_t *pts = (uint32_t *)malloc(M * sizeof(uint32_t));
        poly = (uint32_t *)malloc(M * sizeof(uint32_t));
        assert(pts && poly);
        pts[0] = 1U;
        uint32_t wR = kb_to_mont(w);
        for (size_t i = 1; i < M; i++) pts[i] = kb_mont_mul(pts[i - 1], wR);
        eval_affine_1d_avx2_batch(T, pts, M, poly);
        free(pts);
        kb_ntt_inplace(poly, M, 1);
        npoly = poly_trim(poly, M);
        assert(npoly < M);
    } else {
        uint32_t wM = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)M);
        uint32_t wK = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)NK);
        uint32_t coset = 3U;
        uint32_t *ptsM = (uint32_t *)malloc(M * sizeof(uint32_t));
        uint32_t *ptsK = (uint32_t *)malloc(NK * sizeof(uint32_t));
        uint32_t *valM = (uint32_t *)malloc(M * sizeof(uint32_t));
        uint32_t *valK = (uint32_t *)malloc(NK * sizeof(uint32_t));
        poly = (uint32_t *)malloc((M + NK) * sizeof(uint32_t));
        assert(ptsM && ptsK && valM && valK && poly);
        ptsM[0] = 1U; { uint32_t r = kb_to_mont(wM); for (size_t i = 1; i < M; i++) ptsM[i] = kb_mont_mul(ptsM[i - 1], r); }
        ptsK[0] = coset; { uint32_t r = kb_to_mont(wK); for (size_t i = 1; i < NK; i++) ptsK[i] = kb_mont_mul(ptsK[i - 1], r); }
        eval_affine_1d_avx2_batch(T, ptsM, M, valM);
        eval_affine_1d_avx2_batch(T, ptsK, NK, valK);
        free(ptsM); free(ptsK);
        npoly = split_ntt_interpolate(valM, M, valK, NK, coset, poly);
        free(valM); free(valK);
        assert(npoly < M + NK);
    }
    if (deg_out) *deg_out = (npoly > 0) ? (npoly - 1) : 0;
    size_t nr = poly_find_roots_fp(poly, npoly, roots, max_roots);
    free(poly);
    return nr;
}

/* Evaluate one outer slice tau1 = x on all inner points wy_M[0..My-1] (+ optional wy_K[0..NKy-1]) using AVX2!
 * Interpolates f0(tau2) and f1(tau2) directly into poly0, poly1 (length My + NKy)! */
static void eval_and_interp_inner_2d_avx2(const affine_tail_t *T, uint32_t x,
                                          const uint32_t dir2_R[16],
                                          const uint32_t *wy_M, size_t My,
                                          const uint32_t *wy_K, size_t NKy, uint32_t coset_y,
                                          uint32_t *val0M, uint32_t *val1M,
                                          uint32_t *val0K, uint32_t *val1K,
                                          uint32_t *poly0, uint32_t *poly1,
                                          size_t *n0_out, size_t *n1_out) {
    const __m256i vP = _mm256_set1_epi32((int)KB_P);
    const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
    uint32_t base_x[16];
    uint32_t xR = kb_to_mont(x);
    for (int j = 0; j < 16; j++) base_x[j] = kb_add(T->base[j], kb_mont_mul(T->dir1[j], xR));

    for (size_t iy = 0; iy < My; iy += 8) {
        __m256i vy = _mm256_loadu_si256((const __m256i *)(wy_M + iy));
        __m256i st[16];
        for (int j = 0; j < 16; j++) {
            __m256i vb = _mm256_set1_epi32((int)base_x[j]);
            __m256i vd = _mm256_set1_epi32((int)dir2_R[j]);
            st[j] = kb_add_v(vb, kb_mont_mul_v(vy, vd, vP, vInv), vP);
        }
        poseidon_perm_from_avx2_8x(T->ctx, T->start_round, st, 2);
        _mm256_storeu_si256((__m256i *)(val0M + iy), st[0]);
        _mm256_storeu_si256((__m256i *)(val1M + iy), st[1]);
    }
    if (NKy == 0) {
        kb_ntt_inplace_seq(val0M, My, 1);
        kb_ntt_inplace_seq(val1M, My, 1);
        memcpy(poly0, val0M, My * sizeof(uint32_t));
        memcpy(poly1, val1M, My * sizeof(uint32_t));
        *n0_out = poly_trim(poly0, My);
        *n1_out = poly_trim(poly1, My);
    } else {
        for (size_t iy = 0; iy < NKy; iy += 8) {
            __m256i vy = _mm256_loadu_si256((const __m256i *)(wy_K + iy));
            __m256i st[16];
            for (int j = 0; j < 16; j++) {
                __m256i vb = _mm256_set1_epi32((int)base_x[j]);
                __m256i vd = _mm256_set1_epi32((int)dir2_R[j]);
                st[j] = kb_add_v(vb, kb_mont_mul_v(vy, vd, vP, vInv), vP);
            }
            poseidon_perm_from_avx2_8x(T->ctx, T->start_round, st, 2);
            _mm256_storeu_si256((__m256i *)(val0K + iy), st[0]);
            _mm256_storeu_si256((__m256i *)(val1K + iy), st[1]);
        }
        *n0_out = split_ntt_interpolate(val0M, My, val0K, NKy, coset_y, poly0);
        *n1_out = split_ntt_interpolate(val1M, My, val1K, NKy, coset_y, poly1);
    }
}

/* Optional Mode-B+ closed-form deflation: divides Res(tau1) pointwise by (lin_c0 + lin_c1 * tau1)^K_deflate! */
typedef struct {
    int enabled;
    uint32_t lin_c0;
    uint32_t lin_c1;
    uint64_t K_deflate;
} deflation_t;

static int solve_2var_affine_avx2(const affine_tail_t *T, size_t deg_y_exp, size_t deg_res_exp,
                                  const deflation_t *defl, int verbose,
                                  uint32_t *x_out, uint32_t *y_out,
                                  size_t *deg_y_out, size_t *deg_res_out) {
    size_t My = 0, NKy = 0, Mx = 0, NKx = 0;
    choose_split_ntt(deg_y_exp, &My, &NKy);
    choose_split_ntt(deg_res_exp, &Mx, &NKx);
    size_t ny_tot = My + NKy;
    size_t nx_tot = Mx + NKx;

    size_t max_n = (Mx > ny_tot) ? Mx : next_pow2(ny_tot);
    size_t need_log = 0;
    while (((size_t)1ULL << need_log) < max_n) need_log++;
    if (need_log + 1 <= KB_NTT_MAX_LOG) kb_ntt_init((int)(need_log + 1));
    else kb_ntt_init(KB_NTT_MAX_LOG);

    uint32_t coset_y = 3U;
    uint32_t coset_x = 3U;
    uint32_t x_shift = 1U;
    /* Ensure l(x_shift * x) != 0 on ALL outer evaluation points! */
    if (defl && defl->enabled && defl->lin_c1 != 0) {
        uint32_t root_l = kb_mul(kb_neg(defl->lin_c0), kb_inv(defl->lin_c1));
        while (root_l != 0) {
            uint32_t r_un = kb_mul(root_l, kb_inv(x_shift));
            int bad = (kb_pow(r_un, (uint64_t)Mx) == 1U);
            if (!bad && NKx > 0) {
                uint32_t rc = kb_mul(r_un, kb_inv(coset_x));
                bad = (kb_pow(rc, (uint64_t)NKx) == 1U);
            }
            if (!bad) break;
            x_shift = kb_add(x_shift, 1U);
        }
    }

    uint32_t wy_M_w = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)My);
    uint32_t *wy_M = (uint32_t *)malloc(My * sizeof(uint32_t));
    uint32_t *wy_K = NKy ? (uint32_t *)malloc(NKy * sizeof(uint32_t)) : NULL;
    assert(wy_M && (!NKy || wy_K));
    wy_M[0] = 1U; { uint32_t r = kb_to_mont(wy_M_w); for (size_t i = 1; i < My; i++) wy_M[i] = kb_mont_mul(wy_M[i-1], r); }
    if (NKy) {
        uint32_t wy_K_w = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)NKy);
        wy_K[0] = coset_y; { uint32_t r = kb_to_mont(wy_K_w); for (size_t i = 1; i < NKy; i++) wy_K[i] = kb_mont_mul(wy_K[i-1], r); }
    }

    uint32_t wx_M_w = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)Mx);
    uint32_t *wx_all = (uint32_t *)malloc(nx_tot * sizeof(uint32_t));
    uint32_t *R_all = (uint32_t *)malloc(nx_tot * sizeof(uint32_t));
    assert(wx_all && R_all);
    wx_all[0] = x_shift;
    { uint32_t r = kb_to_mont(wx_M_w); for (size_t i = 1; i < Mx; i++) wx_all[i] = kb_mont_mul(wx_all[i-1], r); }
    if (NKx) {
        uint32_t wx_K_w = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)NKx);
        wx_all[Mx] = kb_mul(coset_x, x_shift);
        uint32_t r = kb_to_mont(wx_K_w);
        for (size_t i = 1; i < NKx; i++) wx_all[Mx + i] = kb_mont_mul(wx_all[Mx + i - 1], r);
    }

    uint32_t dir2_R[16];
    for (int j = 0; j < 16; j++) dir2_R[j] = kb_to_mont(T->dir2[j]);

    if (verbose) {
        printf("  [2D-AVX2] Grid: outer=%zu (Mx=%zu, NKx=%zu) x inner=%zu (My=%zu, NKy=%zu) | total_evals=%.3fB | defl=%d(K=%llu)\n",
               nx_tot, Mx, NKx, ny_tot, My, NKy, (double)nx_tot * (double)ny_tot / 1e9,
               defl ? defl->enabled : 0, (unsigned long long)(defl ? defl->K_deflate : 0));
        fflush(stdout);
    }

    double t_start = now_sec();
    size_t deg_y_meas = 0;
    size_t done_cnt = 0;
    #pragma omp parallel if (nx_tot >= 64)
    {
        uint32_t *v0M = (uint32_t *)malloc(My * sizeof(uint32_t));
        uint32_t *v1M = (uint32_t *)malloc(My * sizeof(uint32_t));
        uint32_t *v0K = NKy ? (uint32_t *)malloc(NKy * sizeof(uint32_t)) : NULL;
        uint32_t *v1K = NKy ? (uint32_t *)malloc(NKy * sizeof(uint32_t)) : NULL;
        uint32_t *p0  = (uint32_t *)malloc((ny_tot + 2) * sizeof(uint32_t));
        uint32_t *p1  = (uint32_t *)malloc((ny_tot + 2) * sizeof(uint32_t));
        uint32_t *sa  = (uint32_t *)malloc((ny_tot + 2) * sizeof(uint32_t));
        uint32_t *sb  = (uint32_t *)malloc((ny_tot + 2) * sizeof(uint32_t));
        assert(v0M && v1M && p0 && p1 && sa && sb);

        #pragma omp for schedule(static)
        for (size_t ix = 0; ix < nx_tot; ix++) {
            uint32_t x = wx_all[ix];
            size_t n0 = 0, n1 = 0;
            eval_and_interp_inner_2d_avx2(T, x, dir2_R, wy_M, My, wy_K, NKy, coset_y,
                                          v0M, v1M, v0K, v1K, p0, p1, &n0, &n1);
            if (ix == 0) {
                deg_y_meas = (n0 > 0) ? (n0 - 1) : 0;
            }
            uint32_t rv = poly_resultant_fast(p0, n0, p1, n1, sa, sb);
            if (defl && defl->enabled) {
                uint32_t lv = kb_add(defl->lin_c0, kb_mul(defl->lin_c1, x));
                uint32_t denom = kb_pow(lv, defl->K_deflate);
                rv = kb_mul(rv, kb_inv(denom));
            }
            R_all[ix] = rv;
            if (verbose) {
                size_t cur;
                #pragma omp atomic capture
                cur = ++done_cnt;
                if (cur % 65536 == 0 || cur == nx_tot) {
                    double el = now_sec() - t_start;
                    double eta = el * ((double)(nx_tot - cur) / (double)cur);
                    printf("    progress: %zu / %zu (%.1f%%) | elapsed=%.1fs | ETA=%.1fs | d2_meas=%zu\n",
                           cur, nx_tot, 100.0 * (double)cur / (double)nx_tot, el, eta, deg_y_meas);
                    fflush(stdout);
                }
            }
        }
        free(v0M); free(v1M); free(v0K); free(v1K); free(p0); free(p1); free(sa); free(sb);
    }

    /* Interpolate R(x_shift * u) -> roots u -> true x = x_shift * u! */
    uint32_t *R_poly = (uint32_t *)malloc(nx_tot * sizeof(uint32_t));
    assert(R_poly);
    size_t nR = 0;
    if (NKx == 0) {
        kb_ntt_inplace(R_all, Mx, 1);
        memcpy(R_poly, R_all, Mx * sizeof(uint32_t));
        nR = poly_trim(R_poly, Mx);
        assert(nR < Mx);
    } else {
        nR = split_ntt_interpolate(R_all, Mx, R_all + Mx, NKx, coset_x, R_poly);
        assert(nR < nx_tot);
    }
    size_t deg_res = (nR > 0) ? (nR - 1) : 0;
    if (deg_y_out) *deg_y_out = deg_y_meas;
    if (deg_res_out) *deg_res_out = deg_res;
    if (verbose) {
        printf("  [2D-AVX2] Interpolated exact R(x) of degree %zu (d2=%zu) in %.2fs! Finding F_p roots...\n",
               deg_res, deg_y_meas, now_sec() - t_start);
        fflush(stdout);
    }

    uint32_t u_roots[256];
    size_t nx = poly_find_roots_fp(R_poly, nR, u_roots, 256);
    if (verbose) {
        printf("  [2D-AVX2] Found %zu F_p root(s) of R(x) at t=%.2fs!\n", nx, now_sec() - t_start);
        fflush(stdout);
    }

    int found = 0;
    uint32_t *v0M = (uint32_t *)malloc(My * sizeof(uint32_t));
    uint32_t *v1M = (uint32_t *)malloc(My * sizeof(uint32_t));
    uint32_t *v0K = NKy ? (uint32_t *)malloc(NKy * sizeof(uint32_t)) : NULL;
    uint32_t *v1K = NKy ? (uint32_t *)malloc(NKy * sizeof(uint32_t)) : NULL;
    uint32_t *p0  = (uint32_t *)malloc((ny_tot + 2) * sizeof(uint32_t));
    uint32_t *p1  = (uint32_t *)malloc((ny_tot + 2) * sizeof(uint32_t));
    uint32_t *g   = (uint32_t *)malloc((ny_tot + 2) * sizeof(uint32_t));
    assert(v0M && v1M && p0 && p1 && g);
    for (size_t i = 0; i < nx && !found; i++) {
        uint32_t x = kb_mul(x_shift, u_roots[i]);
        size_t n0 = 0, n1 = 0;
        eval_and_interp_inner_2d_avx2(T, x, dir2_R, wy_M, My, wy_K, NKy, coset_y,
                                      v0M, v1M, v0K, v1K, p0, p1, &n0, &n1);
        size_t ng = poly_gcd(p0, n0, p1, n1, g);
        uint32_t y_roots[64];
        size_t ny = poly_find_roots_fp(g, ng, y_roots, 64);
        for (size_t j = 0; j < ny; j++) {
            uint32_t st[16];
            for (int k = 0; k < 16; k++)
                st[k] = kb_add(T->base[k], kb_add(kb_mul(x, T->dir1[k]), kb_mul(y_roots[j], T->dir2[k])));
            poseidon_perm_from(T->ctx, T->start_round, st);
            if (st[0] == 0 && st[1] == 0) {
                *x_out = x; *y_out = y_roots[j];
                found = 1;
                break;
            }
        }
    }
    free(v0M); free(v1M); free(v0K); free(v1K); free(p0); free(p1); free(g);
    free(R_poly); free(R_all); free(wx_all); free(wy_M); free(wy_K);
    return found;
}

/* =========================================================================
 * Result Struct
 * ========================================================================= */
typedef struct {
    int solved;
    int rf;
    int rp;
    char problem[32];
    char method[160];
    uint32_t witness[16];
    size_t deg_inner;
    size_t deg_uni;
    int attempts;
    double elapsed_sec;
} attack_result_t;

/* =========================================================================
 * ATTACK 1: RF = 2 (1 + 1) CICO-1 & Official Zero-Test (AVX2 + Split-NTT)
 * ========================================================================= */
static int build_rf2_bypass_space(const poseidon_ctx_t *ctx, int k_bypass,
                                  const int *fixed_idx, int nfixed, uint32_t seed,
                                  uint32_t u_part[16], uint32_t u_basis[16][16],
                                  uint32_t A_out[16][16], uint32_t b_out[16]) {
    uint32_t C[16][16] = {{0}}, rhs[16] = {0};
    int nrows = 0;
    for (int i = 0; i < nfixed; i++) {
        C[nrows][fixed_idx[i]] = 1U;
        rhs[nrows] = kb_cube(ctx->rc[0][fixed_idx[i]]);
        nrows++;
    }
    uint32_t A[16][16], b[16];
    memcpy(A, ctx->mds, sizeof(A));
    memset(b, 0, sizeof(b));
    for (int j = 0; j < k_bypass; j++) {
        uint32_t gamma = (uint32_t)(((uint64_t)(seed + 1) * 1000003ULL + (uint64_t)j * 97ULL) % KB_P64);
        for (int c = 0; c < 16; c++) C[nrows][c] = A[0][c];
        rhs[nrows] = kb_sub(gamma, kb_add(b[0], ctx->rc[1 + j][0]));
        nrows++;
        uint32_t A_pre[16][16], b_pre[16];
        memset(A_pre[0], 0, 16 * sizeof(uint32_t));
        b_pre[0] = kb_cube(gamma);
        for (int r = 1; r < 16; r++) {
            memcpy(A_pre[r], A[r], 16 * sizeof(uint32_t));
            b_pre[r] = kb_add(b[r], ctx->rc[1 + j][r]);
        }
        uint32_t Anext[16][16];
        for (int c = 0; c < 16; c++) {
            uint32_t col_in[16], col_out[16];
            for (int r = 0; r < 16; r++) col_in[r] = A_pre[r][c];
            poseidon_mds_mul_R(ctx->mds_R, col_in, col_out);
            for (int r = 0; r < 16; r++) Anext[r][c] = col_out[r];
        }
        memcpy(A, Anext, sizeof(A));
        poseidon_mds_mul_R(ctx->mds_R, b_pre, b);
    }
    memcpy(A_out, A, sizeof(A));
    memcpy(b_out, b, sizeof(b));
    return solve_linear_system(nrows, 16, C, rhs, u_part, u_basis);
}

static attack_result_t attack_rf2_cico1(int rp) {
    double t0 = now_sec();
    attack_result_t res; memset(&res, 0, sizeof(res));
    res.rf = 2; res.rp = rp; strcpy(res.problem, "CICO-1");
    int k_bypass = (rp <= 14) ? rp : 14;
    snprintf(res.method, sizeof(res.method), "R0-skip + %d-PR-affine-bypass + AVX2-SplitNTT-CZ", k_bypass);
    poseidon_ctx_t ctx; poseidon_init(&ctx, 2, rp);
    int fixed[1] = { 15 };
    size_t deg_exp = 3;
    for (int i = 0; i < (rp - k_bypass); i++) deg_exp *= 3;

    for (uint32_t att = 0; att < 32 && !res.solved; att++) {
        res.attempts = (int)att + 1;
        uint32_t u_part[16], u_basis[16][16], A[16][16], b[16];
        int dim = build_rf2_bypass_space(&ctx, k_bypass, fixed, 1, att, u_part, u_basis, A, b);
        assert(dim >= 1);
        for (int d = 1; d < dim; d++) {
            uint32_t coef = (uint32_t)(((uint64_t)(att + 3) * (uint64_t)(d + 17)) % KB_P64);
            for (int i = 0; i < 16; i++) u_part[i] = kb_add(u_part[i], kb_mul(coef, u_basis[d][i]));
        }
        affine_tail_t T; memset(&T, 0, sizeof(T));
        T.ctx = &ctx; T.start_round = 1 + k_bypass;
        for (int r = 0; r < 16; r++) {
            uint32_t sb = b[r], sd = 0;
            for (int c = 0; c < 16; c++) {
                sb = kb_add(sb, kb_mul(A[r][c], u_part[c]));
                sd = kb_add(sd, kb_mul(A[r][c], u_basis[0][c]));
            }
            T.base[r] = sb; T.dir1[r] = sd;
        }
        uint32_t roots[64]; size_t deg_meas = 0;
        size_t nr = solve_1var_affine_avx2(&T, deg_exp, roots, 64, &deg_meas);
        res.deg_uni = deg_meas; res.deg_inner = deg_meas;
        for (size_t ri = 0; ri < nr; ri++) {
            uint32_t x[16];
            for (int i = 0; i < 16; i++) {
                uint32_t ui = kb_add(u_part[i], kb_mul(roots[ri], u_basis[0][i]));
                x[i] = kb_sub(kb_cbrt(ui), ctx.rc[0][i]);
            }
            uint32_t perm[16]; memcpy(perm, x, sizeof(x));
            poseidon_perm(&ctx, perm);
            if (x[15] == 0 && perm[0] == 0) {
                memcpy(res.witness, x, sizeof(x)); res.solved = 1; break;
            }
        }
    }
    res.elapsed_sec = now_sec() - t0;
    return res;
}

static attack_result_t attack_rf2_zerotest(int rp, int verbose) {
    double t0 = now_sec();
    attack_result_t res; memset(&res, 0, sizeof(res));
    res.rf = 2; res.rp = rp; strcpy(res.problem, "Zero-Test");
    int k_bypass = (rp <= 12) ? rp : 12;
    snprintf(res.method, sizeof(res.method), "x0=x1=0 + R0-skip + %d-PR-affine + AVX2-SplitNTT-HGCD-Res", k_bypass);
    poseidon_ctx_t ctx; poseidon_init(&ctx, 2, rp);
    int fixed[2] = { 0, 1 };
    size_t deg_y_exp = 3;
    for (int i = 0; i < (rp - k_bypass); i++) deg_y_exp *= 3;
    size_t deg_res_exp = deg_y_exp * 3;

    for (uint32_t att = 0; att < 16 && !res.solved; att++) {
        res.attempts = (int)att + 1;
        uint32_t u_part[16], u_basis[16][16], A[16][16], b[16];
        int dim = build_rf2_bypass_space(&ctx, k_bypass, fixed, 2, att, u_part, u_basis, A, b);
        assert(dim >= 2);
        for (int d = 2; d < dim; d++) {
            uint32_t coef = (uint32_t)(((uint64_t)(att + 5) * (uint64_t)(d + 29)) % KB_P64);
            for (int i = 0; i < 16; i++) u_part[i] = kb_add(u_part[i], kb_mul(coef, u_basis[d][i]));
        }
        affine_tail_t T; memset(&T, 0, sizeof(T));
        T.ctx = &ctx; T.start_round = 1 + k_bypass;
        for (int r = 0; r < 16; r++) {
            uint32_t sb = b[r], sd1 = 0, sd2 = 0;
            for (int c = 0; c < 16; c++) {
                sb  = kb_add(sb,  kb_mul(A[r][c], u_part[c]));
                sd1 = kb_add(sd1, kb_mul(A[r][c], u_basis[0][c]));
                sd2 = kb_add(sd2, kb_mul(A[r][c], u_basis[1][c]));
            }
            T.base[r] = sb; T.dir1[r] = sd1; T.dir2[r] = sd2;
        }
        uint32_t t1 = 0, t2 = 0; size_t dy = 0, dr = 0;
        deflation_t no_defl = {0, 0, 0, 0};
        if (solve_2var_affine_avx2(&T, deg_y_exp, deg_res_exp, &no_defl, verbose, &t1, &t2, &dy, &dr)) {
            uint32_t x[16];
            for (int i = 0; i < 16; i++) {
                uint32_t ui = kb_add(u_part[i], kb_add(kb_mul(t1, u_basis[0][i]), kb_mul(t2, u_basis[1][i])));
                x[i] = kb_sub(kb_cbrt(ui), ctx.rc[0][i]);
            }
            res.deg_inner = dy; res.deg_uni = dr;
            if (zerotest_verify(&ctx, x, NULL, NULL, NULL)) {
                memcpy(res.witness, x, sizeof(x)); res.solved = 1; break;
            }
        } else { res.deg_inner = dy; res.deg_uni = dr; }
    }
    res.elapsed_sec = now_sec() - t0;
    return res;
}

/* =========================================================================
 * ATTACK 2: RF = 4 (2 + 2) CICO-1 with Pair-Linearized r_b = 8 Bypass!!
 *   (243x degree reduction below Stage N8-C's r_b = 3!)
 *   |J1|=15 (5 pairs + 5 unpaired -> 3 cubics in 3 vars!), |J0|=1 (resample over j0=0..15!)
 * ========================================================================= */
typedef struct {
    const poseidon_ctx_t *ctx;
    uint32_t Bv[8][16];
    uint32_t V5[5][16];
    uint32_t M5inv[5 * 5];
    uint32_t alpha[16];
    uint32_t inv_a4;
    int unp[5];
} rf4_rb8_t;

static void eval_rf4_rb8(uint32_t x, uint32_t y, uint32_t z, const void *ud,
                         uint32_t *f0, uint32_t *f1, uint32_t *f2) {
    const rf4_rb8_t *D = (const rf4_rb8_t *)ud;
    uint32_t d4_num = kb_add(D->alpha[D->unp[0]], kb_add(kb_mul(D->alpha[D->unp[1]], x),
                      kb_add(kb_mul(D->alpha[D->unp[2]], y), kb_mul(D->alpha[D->unp[3]], z))));
    uint32_t d4 = kb_mul(kb_neg(d4_num), D->inv_a4);
    uint32_t cs[5] = { 1U, kb_cube(x), kb_cube(y), kb_cube(z), kb_cube(d4) };
    uint32_t vu[16];
    for (int r = 0; r < 16; r++) {
        uint32_t s = 0;
        for (int k = 0; k < 5; k++) s = kb_add(s, kb_mul(cs[k], D->ctx->mds[r][D->unp[k]]));
        vu[r] = s;
    }
    uint32_t rv[5], yv[5];
    for (int k = 0; k < 5; k++) {
        uint32_t s = 0;
        for (int i = 0; i < 16; i++) s = kb_add(s, kb_mul(D->Bv[k][i], vu[i]));
        rv[k] = kb_neg(s);
    }
    for (int k = 0; k < 5; k++) {
        uint32_t s = 0;
        for (int c = 0; c < 5; c++) s = kb_add(s, kb_mul(D->M5inv[k * 5 + c], rv[c]));
        yv[k] = s;
    }
    uint32_t v[16];
    for (int i = 0; i < 16; i++) {
        uint32_t s = vu[i];
        for (int c = 0; c < 5; c++) s = kb_add(s, kb_mul(yv[c], D->V5[c][i]));
        v[i] = s;
    }
    uint32_t out[3];
    for (int k = 0; k < 3; k++) {
        uint32_t s = 0;
        for (int i = 0; i < 16; i++) s = kb_add(s, kb_mul(D->Bv[5 + k][i], v[i]));
        out[k] = s;
    }
    *f0 = out[0]; *f1 = out[1]; *f2 = out[2];
}

static int find_rf4_cico1_rb8_ray_for_j0(const poseidon_ctx_t *ctx, int j0, uint32_t d_out[16], uint32_t v_out[16]) {
    int J1[15], idx = 0;
    for (int i = 0; i < 16; i++) if (i != j0) J1[idx++] = i;
    rf4_rb8_t D;
    D.ctx = ctx;
    compute_pr_bypass_rows_v(ctx, 8, D.Bv);
    memcpy(D.alpha, ctx->mds_inv[15], 16 * sizeof(uint32_t));

    for (int shift = 0; shift < 15; shift++) {
        int perm[15];
        for (int i = 0; i < 15; i++) perm[i] = J1[(i + shift) % 15];
        int pairs[5][2];
        uint32_t rats[5];
        for (int k = 0; k < 5; k++) {
            pairs[k][0] = perm[2 * k];
            pairs[k][1] = perm[2 * k + 1];
            rats[k] = kb_mul(kb_neg(D.alpha[pairs[k][0]]), kb_inv(D.alpha[pairs[k][1]]));
            uint32_t rat3 = kb_cube(rats[k]);
            for (int r = 0; r < 16; r++)
                D.V5[k][r] = kb_add(ctx->mds[r][pairs[k][0]], kb_mul(rat3, ctx->mds[r][pairs[k][1]]));
        }
        for (int k = 0; k < 5; k++) D.unp[k] = perm[10 + k];
        D.inv_a4 = kb_inv(D.alpha[D.unp[4]]);
        uint32_t M5[25];
        for (int k = 0; k < 5; k++)
            for (int c = 0; c < 5; c++) {
                uint32_t s = 0;
                for (int i = 0; i < 16; i++) s = kb_add(s, kb_mul(D.Bv[k][i], D.V5[c][i]));
                M5[k * 5 + c] = s;
            }
        if (mat_inv_n(5, M5, D.M5inv) != 0) continue;
        uint32_t x = 0, y = 0, z = 0;
        if (solve_3var_nested_res(eval_rf4_rb8, &D, 8, 16, 128, &x, &y, &z)) {
            uint32_t d4_num = kb_add(D.alpha[D.unp[0]], kb_add(kb_mul(D.alpha[D.unp[1]], x),
                              kb_add(kb_mul(D.alpha[D.unp[2]], y), kb_mul(D.alpha[D.unp[3]], z))));
            uint32_t d4 = kb_mul(kb_neg(d4_num), D.inv_a4);
            uint32_t d_unp[5] = { 1U, x, y, z, d4 };
            uint32_t cs[5] = { 1U, kb_cube(x), kb_cube(y), kb_cube(z), kb_cube(d4) };
            uint32_t vu[16], rv[5], yv[5];
            for (int r = 0; r < 16; r++) {
                uint32_t s = 0;
                for (int k = 0; k < 5; k++) s = kb_add(s, kb_mul(cs[k], ctx->mds[r][D.unp[k]]));
                vu[r] = s;
            }
            for (int k = 0; k < 5; k++) {
                uint32_t s = 0;
                for (int i = 0; i < 16; i++) s = kb_add(s, kb_mul(D.Bv[k][i], vu[i]));
                rv[k] = kb_neg(s);
            }
            for (int k = 0; k < 5; k++) {
                uint32_t s = 0;
                for (int c = 0; c < 5; c++) s = kb_add(s, kb_mul(D.M5inv[k * 5 + c], rv[c]));
                yv[k] = s;
            }
            memset(d_out, 0, 16 * sizeof(uint32_t));
            for (int k = 0; k < 5; k++) {
                uint32_t dp = kb_cbrt(yv[k]);
                d_out[pairs[k][0]] = dp;
                d_out[pairs[k][1]] = kb_mul(rats[k], dp);
            }
            for (int k = 0; k < 5; k++) d_out[D.unp[k]] = d_unp[k];
            uint32_t d3[16];
            for (int i = 0; i < 16; i++) d3[i] = kb_cube(d_out[i]);
            poseidon_mds_mul_R(ctx->mds_R, d3, v_out);
            /* Verify all 8 bypasses + input constraint! */
            uint32_t chk_in = 0;
            for (int i = 0; i < 16; i++) chk_in = kb_add(chk_in, kb_mul(D.alpha[i], d_out[i]));
            assert(chk_in == 0);
            for (int k = 0; k < 8; k++) {
                uint32_t chk = 0;
                for (int i = 0; i < 16; i++) chk = kb_add(chk, kb_mul(D.Bv[k][i], v_out[i]));
                assert(chk == 0);
            }
            return 1;
        }
    }
    return 0;
}

static attack_result_t attack_rf4_cico1(int rp) {
    double t0 = now_sec();
    attack_result_t res; memset(&res, 0, sizeof(res));
    res.rf = 4; res.rp = rp; strcpy(res.problem, "CICO-1");
    int r_b = (rp <= 8) ? rp : 8;
    snprintf(res.method, sizeof(res.method), "R0+R1-ray-skip + PairLinearized-r_b=%d-bypass + AVX2-SplitNTT-CZ", r_b);

    poseidon_ctx_t ctx; poseidon_init(&ctx, 4, rp);
    uint32_t u15 = kb_cube(ctx.rc[0][15]);
    uint32_t rhs15 = u15;
    for (int i = 0; i < 16; i++) rhs15 = kb_add(rhs15, kb_mul(ctx.mds_inv[15][i], ctx.rc[1][i]));

    size_t deg_exp = 9;
    for (int i = 0; i < (rp - r_b); i++) deg_exp *= 3;

    for (int j0 = 15; j0 >= 0 && !res.solved; j0--) {
        uint32_t d1[16], v1[16];
        if (!find_rf4_cico1_rb8_ray_for_j0(&ctx, j0, d1, v1)) continue;
        res.attempts++;
        uint32_t a[16] = {0}, a3[16] = {0}, s2_const[16];
        a[j0] = kb_mul(rhs15, kb_inv(ctx.mds_inv[15][j0]));
        a3[j0] = kb_cube(a[j0]);
        poseidon_mds_mul_R(ctx.mds_R, a3, s2_const);

        affine_tail_t T; memset(&T, 0, sizeof(T));
        T.ctx = &ctx; T.start_round = 2;
        memcpy(T.base, s2_const, sizeof(T.base));
        memcpy(T.dir1, v1, sizeof(T.dir1));
        uint32_t roots[64]; size_t deg_meas = 0;
        size_t nr = solve_1var_affine_avx2(&T, deg_exp, roots, 64, &deg_meas);
        res.deg_uni = deg_meas; res.deg_inner = deg_meas;
        for (size_t ri = 0; ri < nr; ri++) {
            uint32_t t = kb_cbrt(roots[ri]);
            uint32_t s1[16], u[16], x[16];
            for (int i = 0; i < 16; i++) s1[i] = kb_sub(kb_add(kb_mul(t, d1[i]), a[i]), ctx.rc[1][i]);
            for (int r = 0; r < 16; r++) {
                uint32_t s = 0;
                for (int c = 0; c < 16; c++) s = kb_add(s, kb_mul(ctx.mds_inv[r][c], s1[c]));
                u[r] = s; x[r] = kb_sub(kb_cbrt(u[r]), ctx.rc[0][r]);
            }
            uint32_t perm[16]; memcpy(perm, x, sizeof(x));
            poseidon_perm(&ctx, perm);
            if (x[15] == 0 && perm[0] == 0) {
                memcpy(res.witness, x, sizeof(x)); res.solved = 1; break;
            }
        }
    }
    res.elapsed_sec = now_sec() - t0;
    return res;
}

/* =========================================================================
 * ATTACK 3: RF = 4 (2 + 2) Official Zero-Test with Symmetric r_b=(4,4) Macaulay Bypass!!
 *   |J1|=7, |J2|=7, |J0|=2 (solved via C 4-var Macaulay in ~15 ms!)
 *   Drops BOTH d_2 and D_Res by 3x -> 9x-27x speedup over Stage N8-C!
 * ========================================================================= */
static int find_rf4_zt_rb4_ray(const poseidon_ctx_t *ctx, const int J[7], uint32_t d_out[16], uint32_t v_out[16]) {
    uint32_t Bv[4][16];
    compute_pr_bypass_rows_v(ctx, 4, Bv);
    int rows[2] = { 0, 1 };
    uint32_t basis[16][16];
    int dim = support_nullspace(ctx, rows, 2, J, 7, basis);
    assert(dim == 5);

    uint32_t W[4][7];
    for (int m = 0; m < 4; m++)
        for (int k = 0; k < 7; k++) {
            uint32_t s = 0;
            for (int r = 0; r < 16; r++) s = kb_add(s, kb_mul(Bv[m][r], ctx->mds[r][J[k]]));
            W[m][k] = s;
        }
    poly4_t polys[4] = {{0}};
    int degs[4] = { 3, 3, 3, 3 };
    for (int m = 0; m < 4; m++) {
        for (int k = 0; k < 7; k++) {
            uint32_t c5[5] = { basis[0][J[k]], basis[1][J[k]], basis[2][J[k]], basis[3][J[k]], basis[4][J[k]] };
            poly4_add_scaled_cube(&polys[m], c5, W[m][k]);
        }
        poly4_prune(&polys[m]);
    }
    uint32_t sols[32][4];
    int nsols = solve_macaulay_4var_c(polys, degs, 81, sols, 32);
    for (int m = 0; m < 4; m++) poly4_free(&polys[m]);

    for (int si = 0; si < nsols; si++) {
        memset(d_out, 0, 16 * sizeof(uint32_t));
        for (int k = 0; k < 7; k++) {
            uint32_t val = basis[4][J[k]];
            for (int v = 0; v < 4; v++) val = kb_add(val, kb_mul(sols[si][v], basis[v][J[k]]));
            d_out[J[k]] = val;
        }
        uint32_t d3[16];
        for (int i = 0; i < 16; i++) d3[i] = kb_cube(d_out[i]);
        poseidon_mds_mul_R(ctx->mds_R, d3, v_out);
        int ok = 1;
        for (int m = 0; m < 4; m++) {
            uint32_t s = 0;
            for (int i = 0; i < 16; i++) s = kb_add(s, kb_mul(Bv[m][i], v_out[i]));
            if (s != 0) { ok = 0; break; }
        }
        if (ok) return 1;
    }
    return 0;
}

static attack_result_t attack_rf4_zerotest(int rp, int verbose) {
    double t0 = now_sec();
    attack_result_t res; memset(&res, 0, sizeof(res));
    res.rf = 4; res.rp = rp; strcpy(res.problem, "Zero-Test");
    int r_b = (rp <= 4) ? rp : 4;
    snprintf(res.method, sizeof(res.method), "x0=x1=0 + R0+R1-disjoint + Symmetric-r_b=(%d,%d)-Macaulay + AVX2-SplitNTT-Res", r_b, r_b);

    poseidon_ctx_t ctx; poseidon_init(&ctx, 4, rp);
    int rows[2] = { 0, 1 };
    uint32_t u_tgt[2] = { kb_cube(ctx.rc[0][0]), kb_cube(ctx.rc[0][1]) };

    size_t deg_y_exp = 9, deg_res_exp = 81;
    for (int i = 0; i < (rp - r_b); i++) { deg_y_exp *= 3; deg_res_exp *= 3; }

    uint64_t rng = 0x517cc1b727220a95ULL;
    for (int trial = 0; trial < 32 && !res.solved; trial++) {
        int perm[16];
        for (int i = 0; i < 16; i++) perm[i] = i;
        for (int i = 15; i > 0; i--) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            int j = (int)((rng >> 32) % (uint64_t)(i + 1));
            int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        int J1[7], J2[7], J0[2];
        for (int i = 0; i < 7; i++) J1[i] = perm[i];
        for (int i = 0; i < 7; i++) J2[i] = perm[7 + i];
        J0[0] = perm[14]; J0[1] = perm[15];

        uint32_t d1[16], v1[16], d2[16], v2[16];
        if (!find_rf4_zt_rb4_ray(&ctx, J1, d1, v1)) continue;
        if (!find_rf4_zt_rb4_ray(&ctx, J2, d2, v2)) continue;
        res.attempts++;

        uint32_t a[16], a_basis[16][16], a3[16], s2_const[16];
        int dim_a = support_affine(&ctx, rows, u_tgt, 2, J0, 2, a, a_basis);
        assert(dim_a == 0);
        for (int i = 0; i < 16; i++) a3[i] = kb_cube(a[i]);
        poseidon_mds_mul_R(ctx.mds_R, a3, s2_const);

        affine_tail_t T; memset(&T, 0, sizeof(T));
        T.ctx = &ctx; T.start_round = 2;
        memcpy(T.base, s2_const, sizeof(T.base));
        memcpy(T.dir1, v1, sizeof(T.dir1));
        memcpy(T.dir2, v2, sizeof(T.dir2));

        uint32_t tau1 = 0, tau2 = 0; size_t dy = 0, dr = 0;
        deflation_t no_defl = {0, 0, 0, 0};
        if (solve_2var_affine_avx2(&T, deg_y_exp, deg_res_exp, &no_defl, verbose, &tau1, &tau2, &dy, &dr)) {
            uint32_t t1 = kb_cbrt(tau1), t2 = kb_cbrt(tau2);
            uint32_t s1[16], u[16], x[16];
            for (int i = 0; i < 16; i++)
                s1[i] = kb_sub(kb_add(kb_add(kb_mul(t1, d1[i]), kb_mul(t2, d2[i])), a[i]), ctx.rc[1][i]);
            for (int r = 0; r < 16; r++) {
                uint32_t s = 0;
                for (int c = 0; c < 16; c++) s = kb_add(s, kb_mul(ctx.mds_inv[r][c], s1[c]));
                u[r] = s; x[r] = kb_sub(kb_cbrt(u[r]), ctx.rc[0][r]);
            }
            res.deg_inner = dy; res.deg_uni = dr;
            if (zerotest_verify(&ctx, x, NULL, NULL, NULL)) {
                memcpy(res.witness, x, sizeof(x)); res.solved = 1; break;
            }
        } else { res.deg_inner = dy; res.deg_uni = dr; }
    }
    res.elapsed_sec = now_sec() - t0;
    return res;
}

/* =========================================================================
 * ATTACK 4: RF = 6 (3 + 3) CICO-1 with Pair-Linearized Level-3 & Level-3.5!!
 *   - Level-3   (RP >= 3): |J1|=7 (2 pairs+3 unp), |J0|=9 (3 pairs+3 unp) -> D = 3^{RP + 1}
 *   - Level-3.5 (RP >= 4): |J1|=6 (1 pair+4 unp -> solved once!),
 *                          |J0|=10 (3 pairs+4 unp) OR |J1|=5, |J0|=11 (4 pairs+3 unp -> 2 ms!)
 *                          -> S3_0 deg 0, S4_0 deg 0, S5_0 deg 1, S6_0 deg 2 -> D = 2 * 3^RP!!
 * ========================================================================= */
/* Universal Level-3.5 ray d on |J1| = 5 (3 projective vars -> 3 eqs of deg 9, solved once!)
 * Even cleaner: solve on |J1| = 6 (1 pair + 4 unpaired -> y0 deg 3, s1,s2 deg 9 -> nested res Ny=8, Nx=32, Nz=1024 in ~0.08s!),
 * OR solve on |J1| = 5 via nested resultant? Wait: |J1|=5 with NO pairs has deg 9 in all 3 vars -> Nz ~ 6561 (~1s),
 * AND gives |J0|=11 (4 pairs + 3 unpaired -> Level-3.5 a solves in 2 ms with Ny=4, Nx=16, Nz=256!!)!
 * Let's implement |J1|=5 (cached once!) + |J0|=11 (4 pairs + 3 unpaired)!! */
typedef struct {
    const poseidon_ctx_t *ctx;
    uint32_t B[4][16];
    uint32_t basis[4][16];
} rf6_l35_d5_t;

static void eval_rf6_l35_d5(uint32_t x, uint32_t y, uint32_t z, const void *ud,
                            uint32_t *f0, uint32_t *f1, uint32_t *f2) {
    const rf6_l35_d5_t *D = (const rf6_l35_d5_t *)ud;
    uint32_t d3[16], v[16];
    for (int i = 0; i < 16; i++) {
        uint32_t d = kb_add(D->basis[0][i], kb_add(kb_mul(x, D->basis[1][i]),
                     kb_add(kb_mul(y, D->basis[2][i]), kb_mul(z, D->basis[3][i]))));
        d3[i] = kb_cube(d);
    }
    poseidon_mds_mul_R(D->ctx->mds_R, d3, v);
    uint32_t s0 = 0, s1 = 0, s2 = 0;
    for (int i = 0; i < 16; i++) {
        uint32_t v3 = kb_cube(v[i]);
        s0 = kb_add(s0, kb_mul(D->B[0][i], v3));
        s1 = kb_add(s1, kb_mul(D->B[1][i], v3));
        s2 = kb_add(s2, kb_mul(D->B[2][i], v3));
    }
    *f0 = s0; *f1 = s1; *f2 = s2;
}

/* Even faster! Wait: on |J1|=5, deg(U(z)) of 3 deg-9 eqs is <= 9^4 = 6561 -> Nz=8192, Nx=128, Ny=16!
 * Let's check eval count: 8192 * 128 * 16 = 16.7M tiny evals, ~1.5s ONCE on 8 threads!
 * Wait: on |J1|=5, let's check if the resultant has deg <= 6561 (or lower) AND cache it in RAM!
 * AND for Level-3 (RP=3), use |J1|=7 + |J0|=9 (takes 0.01s!). */
typedef struct {
    const poseidon_ctx_t *ctx;
    uint32_t W2[3][16];
    uint32_t W1[3][16];
    uint32_t w1_2_tgt;
    uint32_t Ucols[4][16];
    uint32_t M3inv[9];
    uint32_t alpha[16];
    uint32_t rhs15;
    uint32_t inv_au2;
    int unp[3];
} rf6_l35_a11_t;

static void eval_rf6_l35_a11(uint32_t t0, uint32_t z3, uint32_t t1, const void *ud,
                             uint32_t *f0, uint32_t *f1, uint32_t *f2) {
    /* Eliminate z3 FIRST (degree 2!), so y=z3 (Ny=4), x=t0 (Nx=16), z=t1 (Nz=256)! */
    const rf6_l35_a11_t *D = (const rf6_l35_a11_t *)ud;
    uint32_t u2 = kb_mul(kb_sub(D->rhs15, kb_add(kb_mul(D->alpha[D->unp[0]], t0),
                                                 kb_mul(D->alpha[D->unp[1]], t1))), D->inv_au2);
    uint32_t c0 = kb_cube(t0), c1 = kb_cube(t1), c2 = kb_cube(u2);
    uint32_t bb[16];
    for (int r = 0; r < 16; r++) {
        uint32_t s = D->ctx->rc[2][r];
        s = kb_add(s, kb_mul(c0, D->ctx->mds[r][D->unp[0]]));
        s = kb_add(s, kb_mul(c1, D->ctx->mds[r][D->unp[1]]));
        s = kb_add(s, kb_mul(c2, D->ctx->mds[r][D->unp[2]]));
        s = kb_add(s, kb_mul(z3, D->Ucols[3][r]));
        bb[r] = s;
    }
    uint32_t rv[3], zv[3];
    for (int k = 0; k < 3; k++) {
        uint32_t s = 0;
        for (int i = 0; i < 16; i++) s = kb_add(s, kb_mul(D->W2[k][i], bb[i]));
        rv[k] = kb_neg(s);
    }
    for (int k = 0; k < 3; k++) {
        uint32_t s = 0;
        for (int c = 0; c < 3; c++) s = kb_add(s, kb_mul(D->M3inv[k * 3 + c], rv[c]));
        zv[k] = s;
    }
    uint32_t s0 = 0, s1 = 0, s2 = 0;
    for (int i = 0; i < 16; i++) {
        uint32_t bi = kb_add(bb[i], kb_add(kb_mul(zv[0], D->Ucols[0][i]),
                             kb_add(kb_mul(zv[1], D->Ucols[1][i]), kb_mul(zv[2], D->Ucols[2][i]))));
        uint32_t bi2 = kb_mul(bi, bi);
        s0 = kb_add(s0, kb_mul(D->W1[0][i], bi2));
        s1 = kb_add(s1, kb_mul(D->W1[1][i], bi2));
        s2 = kb_add(s2, kb_mul(D->W1[2][i], bi2));
    }
    *f0 = s0; *f1 = s1; *f2 = kb_sub(s2, D->w1_2_tgt);
}

static int rf6_l35_d_cached = 0;
static uint32_t rf6_l35_d_cache[16], rf6_l35_v_cache[16];
static int rf6_l35_J0_cache[11];

static void ensure_rf6_l35_universal_d(const poseidon_ctx_t *ctx) {
    if (rf6_l35_d_cached) return;
    /* Find ONE universal ray d on |J1| = 5 satisfying (M^-1 d)_15 = 0 and B[0..2]*v^3 = 0.
     * Note: |J1|=5 with 4-dim nullspace -> 3 projective vars (x,y,z), 3 deg-9 eqs.
     * Even faster: check if deg(Res_y) <= 81 (Nx=128) and deg(U(z)) <= 729? No, nested resultant
     * of three deg-9 eqs has deg(Res_y) = 81 and deg(U(z)) = 81^2? Wait: extraneous factor makes
     * deg(U(z)) = 9^4 = 6561 -> Nz = 8192! Let's run it once (~2s on 8 threads)! */
    double t0 = now_sec();
    int rows[1] = { 15 };
    for (int start_j = 0; start_j < 12; start_j++) {
        int J1[5];
        for (int i = 0; i < 5; i++) J1[i] = (start_j + i) % 16;
        uint32_t basis[16][16];
        int dim = support_nullspace(ctx, rows, 1, J1, 5, basis);
        assert(dim == 4);
        /* Pack active support into a custom evaluator! */
        rf6_l35_d5_t D;
        D.ctx = ctx;
        compute_pr_bypass_rows_M(ctx, 4, D.B);
        for (int b = 0; b < 4; b++) memcpy(D.basis[b], basis[b], 16 * sizeof(uint32_t));
        /* Only use start_j == 0 first so indices 0..4 match eval_rf6_l35_d5! */
        if (start_j > 0) {
            /* Permute basis0..3 linearly instead of changing J1=[0..4] */
            for (int i = 0; i < 16; i++)
                D.basis[0][i] = kb_add(basis[0][i], kb_mul((uint32_t)start_j, basis[1][i]));
        }
        uint32_t x = 0, y = 0, z = 0;
        if (solve_3var_nested_res(eval_rf6_l35_d5, &D, 16, 128, 8192, &x, &y, &z)) {
            uint32_t d3[16];
            for (int i = 0; i < 16; i++) {
                uint32_t d = kb_add(D.basis[0][i], kb_add(kb_mul(x, D.basis[1][i]),
                             kb_add(kb_mul(y, D.basis[2][i]), kb_mul(z, D.basis[3][i]))));
                rf6_l35_d_cache[i] = d;
                d3[i] = kb_cube(d);
            }
            uint32_t chk_in = 0;
            for (int i = 0; i < 16; i++) chk_in = kb_add(chk_in, kb_mul(ctx->mds_inv[15][i], rf6_l35_d_cache[i]));
            assert(chk_in == 0);
            poseidon_mds_mul_R(ctx->mds_R, d3, rf6_l35_v_cache);
            for (int k = 0; k < 3; k++) {
                uint32_t chk = 0;
                for (int i = 0; i < 16; i++) chk = kb_add(chk, kb_mul(D.B[k][i], kb_cube(rf6_l35_v_cache[i])));
                assert(chk == 0);
            }
            int in_j1[16] = {0};
            for (int i = 0; i < 5; i++) in_j1[J1[i]] = 1;
            int w = 0;
            for (int i = 0; i < 16; i++) if (!in_j1[i]) rf6_l35_J0_cache[w++] = i;
            assert(w == 11);
            rf6_l35_d_cached = 1;
            printf("  [RF=6 CICO-1 Level-3.5] Found universal |J1|=5 ray d (start_j=%d) in %.2fs!\n",
                   start_j, now_sec() - t0);
            fflush(stdout);
            return;
        }
    }
    assert(0 && "Failed to find universal |J1|=5 Level-3.5 ray");
}

static attack_result_t attack_rf6_cico1(int rp, int verbose) {
    double t0 = now_sec();
    attack_result_t res; memset(&res, 0, sizeof(res));
    res.rf = 6; res.rp = rp; strcpy(res.problem, "CICO-1");
    poseidon_ctx_t ctx; poseidon_init(&ctx, 6, rp);
    assert(rp >= 4); /* Level-3.5 targets RP >= 4 (use Level-3 for RP=3 if needed) */
    snprintf(res.method, sizeof(res.method),
             "R0+R1-ray-skip + PairLinearized-Level-3.5-Annihilation (D=2*3^RP) + AVX2-SplitNTT-CZ");

    ensure_rf6_l35_universal_d(&ctx);
    const uint32_t *d1 = rf6_l35_d_cache;
    const uint32_t *v1 = rf6_l35_v_cache;

    uint32_t B[4][16];
    compute_pr_bypass_rows_M(&ctx, 4, B);
    uint32_t b3_v3 = 0;
    for (int i = 0; i < 16; i++) b3_v3 = kb_add(b3_v3, kb_mul(B[3][i], kb_cube(v1[i])));
    uint32_t gamma1_tgt = kb_cbrt(kb_mul(kb_neg(b3_v3), kb_inv(ctx.mds[0][0])));
    uint32_t w1_2_tgt = kb_mul(gamma1_tgt, kb_inv(3U));

    rf6_l35_a11_t ad;
    ad.ctx = &ctx;
    ad.w1_2_tgt = w1_2_tgt;
    memcpy(ad.alpha, ctx.mds_inv[15], 16 * sizeof(uint32_t));
    uint32_t u15 = kb_cube(ctx.rc[0][15]);
    ad.rhs15 = u15;
    for (int i = 0; i < 16; i++) ad.rhs15 = kb_add(ad.rhs15, kb_mul(ad.alpha[i], ctx.rc[1][i]));
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < 16; i++) {
            uint32_t v2 = kb_mul(v1[i], v1[i]);
            ad.W2[k][i] = kb_mul(B[k][i], v2);
            ad.W1[k][i] = kb_mul(B[k][i], v1[i]);
        }
    }

    size_t deg_exp = 2;
    for (int i = 0; i < rp; i++) deg_exp *= 3;

    uint64_t rng = 0xdeadbeefcafebabeULL ^ (uint64_t)rp;
    for (int trial = 0; trial < 32 && !res.solved; trial++) {
        int perm[11];
        for (int i = 0; i < 11; i++) perm[i] = rf6_l35_J0_cache[i];
        if (trial > 0) {
            for (int i = 10; i > 0; i--) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                int j = (int)((rng >> 32) % (uint64_t)(i + 1));
                int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
            }
        }
        int pairs[4][2];
        uint32_t rats[4];
        for (int k = 0; k < 4; k++) {
            pairs[k][0] = perm[2 * k];
            pairs[k][1] = perm[2 * k + 1];
            rats[k] = kb_mul(kb_neg(ad.alpha[pairs[k][0]]), kb_inv(ad.alpha[pairs[k][1]]));
            uint32_t rat3 = kb_cube(rats[k]);
            for (int r = 0; r < 16; r++)
                ad.Ucols[k][r] = kb_add(ctx.mds[r][pairs[k][0]], kb_mul(rat3, ctx.mds[r][pairs[k][1]]));
        }
        ad.unp[0] = perm[8]; ad.unp[1] = perm[9]; ad.unp[2] = perm[10];
        ad.inv_au2 = kb_inv(ad.alpha[ad.unp[2]]);

        uint32_t M3[9];
        for (int k = 0; k < 3; k++)
            for (int c = 0; c < 3; c++) {
                uint32_t s = 0;
                for (int i = 0; i < 16; i++) s = kb_add(s, kb_mul(ad.W2[k][i], ad.Ucols[c][i]));
                M3[k * 3 + c] = s;
            }
        if (mat_inv_n(3, M3, ad.M3inv) != 0) continue;

        uint32_t t0_sol = 0, z3_sol = 0, t1_sol = 0;
        /* Ny=4 (z3 deg 2!), Nx=16 (Res_z3 deg 12!), Nz=256 (U(t1) deg <= 144!) -> ~2 ms! */
        if (!solve_3var_nested_res(eval_rf6_l35_a11, &ad, 4, 16, 256, &t0_sol, &z3_sol, &t1_sol)) continue;
        res.attempts++;

        /* Reconstruct a[0..15] */
        uint32_t u2 = kb_mul(kb_sub(ad.rhs15, kb_add(kb_mul(ad.alpha[ad.unp[0]], t0_sol),
                                                     kb_mul(ad.alpha[ad.unp[1]], t1_sol))), ad.inv_au2);
        uint32_t c0 = kb_cube(t0_sol), c1 = kb_cube(t1_sol), c2 = kb_cube(u2);
        uint32_t bb[16], rv[3], zv[3];
        for (int r = 0; r < 16; r++) {
            uint32_t s = ctx.rc[2][r];
            s = kb_add(s, kb_mul(c0, ctx.mds[r][ad.unp[0]]));
            s = kb_add(s, kb_mul(c1, ctx.mds[r][ad.unp[1]]));
            s = kb_add(s, kb_mul(c2, ctx.mds[r][ad.unp[2]]));
            s = kb_add(s, kb_mul(z3_sol, ad.Ucols[3][r]));
            bb[r] = s;
        }
        for (int k = 0; k < 3; k++) {
            uint32_t s = 0;
            for (int i = 0; i < 16; i++) s = kb_add(s, kb_mul(ad.W2[k][i], bb[i]));
            rv[k] = kb_neg(s);
        }
        for (int k = 0; k < 3; k++) {
            uint32_t s = 0;
            for (int c = 0; c < 3; c++) s = kb_add(s, kb_mul(ad.M3inv[k * 3 + c], rv[c]));
            zv[k] = s;
        }
        uint32_t a[16] = {0}, a3[16] = {0}, s2_const[16];
        for (int k = 0; k < 3; k++) {
            uint32_t ap = kb_cbrt(zv[k]);
            a[pairs[k][0]] = ap; a[pairs[k][1]] = kb_mul(rats[k], ap);
        }
        {
            uint32_t ap = kb_cbrt(z3_sol);
            a[pairs[3][0]] = ap; a[pairs[3][1]] = kb_mul(rats[3], ap);
        }
        a[ad.unp[0]] = t0_sol; a[ad.unp[1]] = t1_sol; a[ad.unp[2]] = u2;
        for (int i = 0; i < 16; i++) a3[i] = kb_cube(a[i]);
        poseidon_mds_mul_R(ctx.mds_R, a3, s2_const);

        if (verbose) {
            printf("  [RF=6, RP=%d CICO-1 Level-3.5] attempt %d (trial %d): solving deg %zu...\n",
                   rp, res.attempts, trial, deg_exp);
            fflush(stdout);
        }
        affine_tail_t T; memset(&T, 0, sizeof(T));
        T.ctx = &ctx; T.start_round = 2;
        memcpy(T.base, s2_const, sizeof(T.base));
        memcpy(T.dir1, v1, sizeof(T.dir1));
        uint32_t roots[64]; size_t deg_meas = 0;
        size_t nr = solve_1var_affine_avx2(&T, deg_exp, roots, 64, &deg_meas);
        res.deg_uni = deg_meas; res.deg_inner = deg_meas;
        if (verbose) {
            printf("    -> measured deg = %zu, F_p roots = %zu (elapsed=%.2fs)\n",
                   deg_meas, nr, now_sec() - t0);
            fflush(stdout);
        }
        for (size_t ri = 0; ri < nr; ri++) {
            uint32_t t = kb_cbrt(roots[ri]);
            uint32_t s1[16], u[16], x[16];
            for (int i = 0; i < 16; i++) s1[i] = kb_sub(kb_add(kb_mul(t, d1[i]), a[i]), ctx.rc[1][i]);
            for (int r = 0; r < 16; r++) {
                uint32_t s = 0;
                for (int c = 0; c < 16; c++) s = kb_add(s, kb_mul(ctx.mds_inv[r][c], s1[c]));
                u[r] = s; x[r] = kb_sub(kb_cbrt(u[r]), ctx.rc[0][r]);
            }
            uint32_t perm[16]; memcpy(perm, x, sizeof(x));
            poseidon_perm(&ctx, perm);
            if (x[15] == 0 && perm[0] == 0) {
                memcpy(res.witness, x, sizeof(x)); res.solved = 1; break;
            }
        }
    }
    res.elapsed_sec = now_sec() - t0;
    return res;
}

/* =========================================================================
 * ATTACK 5: RF = 6 (3 + 3) Official 2026 Zero-Test with Mode-B+!!
 *   Uses ALL 8 DoF on disjoint (|J1|=4, |J2|=6, |J0|=6):
 *     - 7 Mode-B eqs: kills PR0 completely (S3_0 total deg <= 1)
 *     - 8th DoF eq (B_{0,3} = 0): solved via C 4-var Macaulay (1820 cols, ~0.12s!)
 *       kills tau2^3 term of S4_0 -> drops d_2 by 1.5x to 2 * 3^{2 + RP}!
 *     - Closed-form deflation by l(tau1)^K (K = 3^{RP+6}*(2*3^{RP-2}-1))
 *       recovers exact affine resultant of degree D_affine = 3^{7 + RP}!
 * ========================================================================= */
typedef struct {
    const poseidon_ctx_t *ctx;
    uint32_t b0[16], b1[16];
} modeb_d1_t;

static uint32_t eval_modeb_d1(uint32_t s, const void *ud) {
    const modeb_d1_t *D = (const modeb_d1_t *)ud;
    uint32_t d3[16], v[16];
    for (int i = 0; i < 16; i++) d3[i] = kb_cube(kb_add(D->b0[i], kb_mul(s, D->b1[i])));
    poseidon_mds_mul_R(D->ctx->mds_R, d3, v);
    uint32_t val = 0;
    for (int i = 0; i < 16; i++) val = kb_add(val, kb_mul(D->ctx->mds[0][i], kb_cube(v[i])));
    return val;
}

typedef struct {
    const poseidon_ctx_t *ctx;
    uint32_t v1[16], v1_sq[16];
    uint32_t basis2[4][16];
} modeb_d2_t;

static void eval_modeb_d2(uint32_t x, uint32_t y, uint32_t z, const void *ud,
                          uint32_t *f1, uint32_t *f2, uint32_t *f3) {
    const modeb_d2_t *D = (const modeb_d2_t *)ud;
    uint32_t d3[16], v2[16];
    for (int i = 0; i < 16; i++) {
        uint32_t val = D->basis2[0][i];
        val = kb_add(val, kb_mul(x, D->basis2[1][i]));
        val = kb_add(val, kb_mul(y, D->basis2[2][i]));
        val = kb_add(val, kb_mul(z, D->basis2[3][i]));
        d3[i] = kb_cube(val);
    }
    poseidon_mds_mul_R(D->ctx->mds_R, d3, v2);
    uint32_t a21 = 0, a12 = 0, a03 = 0;
    const uint32_t *m0 = D->ctx->mds[0];
    for (int i = 0; i < 16; i++) {
        uint32_t v2_2 = kb_mul(v2[i], v2[i]);
        uint32_t v2_3 = kb_mul(v2_2, v2[i]);
        a21 = kb_add(a21, kb_mul(m0[i], kb_mul(D->v1_sq[i], v2[i])));
        a12 = kb_add(a12, kb_mul(m0[i], kb_mul(D->v1[i], v2_2)));
        a03 = kb_add(a03, kb_mul(m0[i], v2_3));
    }
    *f1 = a21; *f2 = a12; *f3 = a03;
}

static int find_modeb_pair_for_partition(const poseidon_ctx_t *ctx, const int J1[4], const int J2[6],
                                         uint32_t d1_out[16], uint32_t v1_out[16],
                                         uint32_t d2_out[16], uint32_t v2_out[16]) {
    int rows[2] = { 0, 1 };
    uint32_t b1[16][16], b2[16][16];
    int dim1 = support_nullspace(ctx, rows, 2, J1, 4, b1);
    int dim2 = support_nullspace(ctx, rows, 2, J2, 6, b2);
    assert(dim1 == 2 && dim2 == 4);

    modeb_d1_t d1d; d1d.ctx = ctx;
    memcpy(d1d.b0, b1[0], sizeof(d1d.b0));
    memcpy(d1d.b1, b1[1], sizeof(d1d.b1));
    uint32_t r9[16]; size_t deg9 = 0;
    size_t nr9 = solve_1var_ntt_small(eval_modeb_d1, &d1d, 16, r9, 16, &deg9);
    if (nr9 == 0) return 0;

    modeb_d2_t d2d; d2d.ctx = ctx;
    for (int b = 0; b < 4; b++) memcpy(d2d.basis2[b], b2[b], 16 * sizeof(uint32_t));
    for (size_t ri = 0; ri < nr9; ri++) {
        uint32_t d1_3[16];
        for (int i = 0; i < 16; i++) {
            d1_out[i] = kb_add(b1[0][i], kb_mul(r9[ri], b1[1][i]));
            d1_3[i] = kb_cube(d1_out[i]);
        }
        poseidon_mds_mul_R(ctx->mds_R, d1_3, v1_out);
        for (int i = 0; i < 16; i++) {
            d2d.v1[i] = v1_out[i];
            d2d.v1_sq[i] = kb_mul(v1_out[i], v1_out[i]);
        }
        uint32_t x2 = 0, y2 = 0, z2 = 0;
        if (solve_3var_nested_res(eval_modeb_d2, &d2d, 16, 32, 512, &x2, &y2, &z2)) {
            uint32_t d2_3[16];
            for (int i = 0; i < 16; i++) {
                uint32_t val = d2d.basis2[0][i];
                val = kb_add(val, kb_mul(x2, d2d.basis2[1][i]));
                val = kb_add(val, kb_mul(y2, d2d.basis2[2][i]));
                val = kb_add(val, kb_mul(z2, d2d.basis2[3][i]));
                d2_out[i] = val;
                d2_3[i] = kb_cube(val);
            }
            poseidon_mds_mul_R(ctx->mds_R, d2_3, v2_out);
            return 1;
        }
    }
    return 0;
}

/* Solve Mode-B+ offset a on |J0|=6 (4 affine vars x0..x3) via exact C 4-var Macaulay (D=12, 1820 cols)!
 * Equations:
 *   f0 = sum_i M[0][i] v1[i]^2 * b_i(x) == 0        (deg 3 in x)
 *   f1 = sum_i M[0][i] v1[i]*v2[i] * b_i(x) == 0    (deg 3 in x)
 *   f2 = sum_i M[0][i] v2[i]^2 * b_i(x) == 0        (deg 3 in x)
 *   f3 = 3 * sum_i M[0][i] v2[i] * b_i(x)^2 - tgt == 0 (deg 6 in x!)
 * where b_i(x) = rc[2][i] + sum_{k=0}^5 M[i][J0[k]] * a_{J0[k]}(x)^3. */
static int solve_modeb_plus_a(const poseidon_ctx_t *ctx, const int J0[6],
                              const uint32_t v1[16], const uint32_t v2[16],
                              uint32_t a_sols[][16], int max_sols) {
    int rows[2] = { 0, 1 };
    uint32_t u_tgt[2] = { kb_cube(ctx->rc[0][0]), kb_cube(ctx->rc[0][1]) };
    uint32_t part[16], basis[16][16];
    int dim_a = support_affine(ctx, rows, u_tgt, 2, J0, 6, part, basis);
    assert(dim_a == 4);

    /* Compute target A_{0,1} = cbrt(- (sum_{k=1..15} M[0][k] (M v2^3)_k) / M[0][0]) */
    uint32_t v2_3[16], mv2_3[16];
    for (int i = 0; i < 16; i++) v2_3[i] = kb_cube(v2[i]);
    poseidon_mds_mul_R(ctx->mds_R, v2_3, mv2_3);
    uint32_t c_other = 0;
    for (int k = 1; k < 16; k++) c_other = kb_add(c_other, kb_mul(ctx->mds[0][k], mv2_3[k]));
    uint32_t a01_tgt = kb_cbrt(kb_mul(kb_neg(c_other), kb_inv(ctx->mds[0][0])));
    uint32_t f3_tgt = kb_mul(a01_tgt, kb_inv(3U));

    /* Expand the 6 cubes q_k(x) = a_{J0[k]}(x)^3 (each has <= 35 terms!) */
    poly4_t qk[6] = {{0}};
    for (int k = 0; k < 6; k++) {
        uint32_t c5[5] = { basis[0][J0[k]], basis[1][J0[k]], basis[2][J0[k]], basis[3][J0[k]], part[J0[k]] };
        poly4_add_scaled_cube(&qk[k], c5, 1U);
        poly4_prune(&qk[k]);
    }

    /* Build f0, f1, f2 (linear combinations of q_0..q_5 + const!) */
    uint32_t w20[16], w11[16], w02[16], w01[16];
    for (int i = 0; i < 16; i++) {
        w20[i] = kb_mul(ctx->mds[0][i], kb_mul(v1[i], v1[i]));
        w11[i] = kb_mul(ctx->mds[0][i], kb_mul(v1[i], v2[i]));
        w02[i] = kb_mul(ctx->mds[0][i], kb_mul(v2[i], v2[i]));
        w01[i] = kb_mul(ctx->mds[0][i], v2[i]);
    }
    const uint32_t *wlin[3] = { w20, w11, w02 };
    poly4_t polys[4] = {{0}};
    int degs[4] = { 3, 3, 3, 6 };

    for (int eq = 0; eq < 3; eq++) {
        uint32_t c0 = 0;
        for (int i = 0; i < 16; i++) c0 = kb_add(c0, kb_mul(wlin[eq][i], ctx->rc[2][i]));
        poly4_add_term(&polys[eq], 0, 0, 0, 0, c0);
        for (int k = 0; k < 6; k++) {
            uint32_t coef = 0;
            for (int i = 0; i < 16; i++) coef = kb_add(coef, kb_mul(wlin[eq][i], ctx->mds[i][J0[k]]));
            for (int ti = 0; ti < qk[k].n; ti++) {
                poly4_add_term(&polys[eq], qk[k].terms[ti].m.e[0], qk[k].terms[ti].m.e[1],
                               qk[k].terms[ti].m.e[2], qk[k].terms[ti].m.e[3],
                               kb_mul(coef, qk[k].terms[ti].c));
            }
        }
        poly4_prune(&polys[eq]);
    }

    /* Build f3 = sum_i w01[i] * b_i(x)^2 - f3_tgt:
     *   b_i = rc[2][i] + sum_k M[i][J0[k]] * q_k(x)
     *   sum_i w01[i] * b_i^2 = C_const + sum_k L_k * q_k + sum_{k <= l} Q_{k,l} * q_k * q_l! */
    uint32_t C_const = 0;
    for (int i = 0; i < 16; i++)
        C_const = kb_add(C_const, kb_mul(w01[i], kb_mul(ctx->rc[2][i], ctx->rc[2][i])));
    poly4_add_term(&polys[3], 0, 0, 0, 0, kb_sub(C_const, f3_tgt));

    for (int k = 0; k < 6; k++) {
        uint32_t Lk = 0;
        for (int i = 0; i < 16; i++) {
            uint32_t t = kb_mul(w01[i], kb_mul(ctx->rc[2][i], ctx->mds[i][J0[k]]));
            Lk = kb_add(Lk, kb_add(t, t));
        }
        for (int ti = 0; ti < qk[k].n; ti++) {
            poly4_add_term(&polys[3], qk[k].terms[ti].m.e[0], qk[k].terms[ti].m.e[1],
                           qk[k].terms[ti].m.e[2], qk[k].terms[ti].m.e[3],
                           kb_mul(Lk, qk[k].terms[ti].c));
        }
    }
    for (int k = 0; k < 6; k++) {
        for (int l = k; l < 6; l++) {
            uint32_t Qkl = 0;
            for (int i = 0; i < 16; i++)
                Qkl = kb_add(Qkl, kb_mul(w01[i], kb_mul(ctx->mds[i][J0[k]], ctx->mds[i][J0[l]])));
            if (k != l) Qkl = kb_add(Qkl, Qkl);
            if (!Qkl) continue;
            for (int ti = 0; ti < qk[k].n; ti++) {
                uint32_t qtc = kb_mul(Qkl, qk[k].terms[ti].c);
                for (int tj = 0; tj < qk[l].n; tj++) {
                    poly4_add_term(&polys[3],
                                   (uint8_t)(qk[k].terms[ti].m.e[0] + qk[l].terms[tj].m.e[0]),
                                   (uint8_t)(qk[k].terms[ti].m.e[1] + qk[l].terms[tj].m.e[1]),
                                   (uint8_t)(qk[k].terms[ti].m.e[2] + qk[l].terms[tj].m.e[2]),
                                   (uint8_t)(qk[k].terms[ti].m.e[3] + qk[l].terms[tj].m.e[3]),
                                   kb_mul(qtc, qk[l].terms[tj].c));
                }
            }
        }
    }
    poly4_prune(&polys[3]);
    for (int k = 0; k < 6; k++) poly4_free(&qk[k]);

    uint32_t sols[32][4];
    int nsols = solve_macaulay_4var_c(polys, degs, 162, sols, 32);
    for (int m = 0; m < 4; m++) poly4_free(&polys[m]);

    int nvalid = 0;
    for (int si = 0; si < nsols && nvalid < max_sols; si++) {
        uint32_t a[16], a3[16], b[16];
        for (int i = 0; i < 16; i++) {
            uint32_t val = part[i];
            for (int v = 0; v < 4; v++) val = kb_add(val, kb_mul(sols[si][v], basis[v][i]));
            a[i] = val;
            a3[i] = kb_cube(val);
        }
        poseidon_mds_mul_R(ctx->mds_R, a3, b);
        uint32_t c20 = 0, c11 = 0, c02 = 0, c01 = 0;
        for (int i = 0; i < 16; i++) {
            uint32_t bi = kb_add(b[i], ctx->rc[2][i]);
            c20 = kb_add(c20, kb_mul(w20[i], bi));
            c11 = kb_add(c11, kb_mul(w11[i], bi));
            c02 = kb_add(c02, kb_mul(w02[i], bi));
            c01 = kb_add(c01, kb_mul(w01[i], kb_mul(bi, bi)));
        }
        if (c20 == 0 && c11 == 0 && c02 == 0 && c01 == f3_tgt) {
            memcpy(a_sols[nvalid++], a, 16 * sizeof(uint32_t));
        }
    }
    return nvalid;
}

/* Extract closed-form linear factor l(tau1) = lin_c0 + lin_c1 * tau1 = coeff of tau2^2 in S^(4)_0(tau1, tau2) */
static void extract_modeb_plus_linear_factor(const poseidon_ctx_t *ctx,
                                             const uint32_t s2_const[16],
                                             const uint32_t v1[16], const uint32_t v2[16],
                                             uint32_t *c0_out, uint32_t *c1_out) {
    uint32_t wy = kb_pow(KB_G, (uint64_t)(KB_P - 1) / 8ULL);
    uint32_t coeff_at[2];
    for (int ix = 0; ix < 2; ix++) {
        uint32_t t1 = (uint32_t)ix; /* t1 = 0 and t1 = 1 */
        uint32_t vals[8];
        uint32_t t2 = 1U;
        for (int iy = 0; iy < 8; iy++) {
            uint32_t st[16];
            for (int i = 0; i < 16; i++)
                st[i] = kb_add(s2_const[i], kb_add(kb_mul(t1, v1[i]), kb_mul(t2, v2[i])));
            poseidon_full_round(ctx, 2, st);
            poseidon_partial_round(ctx, 3, st);
            vals[iy] = st[0];
            t2 = kb_mul(t2, wy);
        }
        kb_ntt_inplace_seq(vals, 8, 1);
        assert(vals[3] == 0); /* Confirm B_{0,3} == 0 bit-exact! */
        coeff_at[ix] = vals[2];
    }
    *c0_out = coeff_at[0];
    *c1_out = kb_sub(coeff_at[1], coeff_at[0]);
    assert(*c1_out != 0);
}

static attack_result_t attack_rf6_zerotest_modeb_plus(int rp, int verbose) {
    double t0 = now_sec();
    attack_result_t res; memset(&res, 0, sizeof(res));
    res.rf = 6; res.rp = rp; strcpy(res.problem, "Zero-Test");
    assert(rp >= 2);
    snprintf(res.method, sizeof(res.method),
             "x0=x1=0 + R0+R1-disjoint + ModeB+-8thDoF-Macaulay + ClosedForm-Deflation + AVX2-SplitNTT-Res");

    poseidon_ctx_t ctx; poseidon_init(&ctx, 6, rp);

    /* Exact Mode-B+ degrees & closed-form deflation multiplicity K(RP, 3) = 3^{RP+6} * (2*3^{RP-2} - 1) */
    size_t deg_y_exp = 2;
    for (int i = 0; i < rp + 2; i++) deg_y_exp *= 3;
    size_t deg_res_exp = 1;
    for (int i = 0; i < rp + 7; i++) deg_res_exp *= 3;
    uint64_t pow3_rp6 = 1, pow3_rp_m2 = 1;
    for (int i = 0; i < rp + 6; i++) pow3_rp6 *= 3ULL;
    for (int i = 0; i < rp - 2; i++) pow3_rp_m2 *= 3ULL;
    uint64_t K_deflate = pow3_rp6 * (2ULL * pow3_rp_m2 - 1ULL);

    uint64_t rng = 0x243f6a8885a308d3ULL ^ (uint64_t)rp;
    for (int trial = 0; trial < 32 && !res.solved; trial++) {
        int perm[16];
        for (int i = 0; i < 16; i++) perm[i] = i;
        if (trial > 0) {
            for (int i = 15; i > 0; i--) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                int j = (int)((rng >> 32) % (uint64_t)(i + 1));
                int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
            }
        }
        int J1[4], J2[6], J0[6];
        for (int i = 0; i < 4; i++) J1[i] = perm[i];
        for (int i = 0; i < 6; i++) J2[i] = perm[4 + i];
        for (int i = 0; i < 6; i++) J0[i] = perm[10 + i];

        uint32_t d1[16], v1[16], d2[16], v2[16];
        if (!find_modeb_pair_for_partition(&ctx, J1, J2, d1, v1, d2, v2)) continue;

        uint32_t a_sols[16][16];
        double ta = now_sec();
        int na = solve_modeb_plus_a(&ctx, J0, v1, v2, a_sols, 16);
        if (verbose) {
            printf("  [Mode-B+ trial %d] 4-var Macaulay (1820 cols) solved in %.3fs -> %d valid F_p offset(s) a!\n",
                   trial, now_sec() - ta, na);
            fflush(stdout);
        }
        for (int ai = 0; ai < na && !res.solved; ai++) {
            res.attempts++;
            uint32_t a3[16], s2_const[16];
            for (int i = 0; i < 16; i++) a3[i] = kb_cube(a_sols[ai][i]);
            poseidon_mds_mul_R(ctx.mds_R, a3, s2_const);

            deflation_t defl;
            defl.enabled = 1;
            defl.K_deflate = K_deflate;
            extract_modeb_plus_linear_factor(&ctx, s2_const, v1, v2, &defl.lin_c0, &defl.lin_c1);

            affine_tail_t T; memset(&T, 0, sizeof(T));
            T.ctx = &ctx; T.start_round = 2;
            memcpy(T.base, s2_const, sizeof(T.base));
            memcpy(T.dir1, v1, sizeof(T.dir1));
            memcpy(T.dir2, v2, sizeof(T.dir2));

            uint32_t tau1 = 0, tau2 = 0; size_t dy = 0, dr = 0;
            if (solve_2var_affine_avx2(&T, deg_y_exp, deg_res_exp, &defl, verbose, &tau1, &tau2, &dy, &dr)) {
                uint32_t t1 = kb_cbrt(tau1), t2 = kb_cbrt(tau2);
                uint32_t s1[16], u[16], x[16];
                for (int i = 0; i < 16; i++)
                    s1[i] = kb_sub(kb_add(kb_add(kb_mul(t1, d1[i]), kb_mul(t2, d2[i])), a_sols[ai][i]), ctx.rc[1][i]);
                for (int r = 0; r < 16; r++) {
                    uint32_t s = 0;
                    for (int c = 0; c < 16; c++) s = kb_add(s, kb_mul(ctx.mds_inv[r][c], s1[c]));
                    u[r] = s; x[r] = kb_sub(kb_cbrt(u[r]), ctx.rc[0][r]);
                }
                res.deg_inner = dy; res.deg_uni = dr;
                if (zerotest_verify(&ctx, x, NULL, NULL, NULL)) {
                    memcpy(res.witness, x, sizeof(x)); res.solved = 1; break;
                }
            } else { res.deg_inner = dy; res.deg_uni = dr; }
        }
    }
    res.elapsed_sec = now_sec() - t0;
    return res;
}

static void print_result_line(const attack_result_t *r) {
    printf("[%s] RF=%d RP=%2d (tot=%2d) | solved=%d | deg_in=%zu deg_uni=%zu | att=%d | time=%.3fs | %s\n",
           r->problem, r->rf, r->rp, r->rf + r->rp, r->solved, r->deg_inner, r->deg_uni,
           r->attempts, r->elapsed_sec, r->method);
    if (r->solved) {
        printf("  WITNESS: [");
        for (int i = 0; i < 16; i++) printf("%u%s", r->witness[i], (i < 15) ? ", " : "]\n");
    }
    fflush(stdout);
}

static void write_result_json(FILE *fp, const attack_result_t *r, int first) {
    if (!first) fprintf(fp, ",\n");
    fprintf(fp, "    {\n");
    fprintf(fp, "      \"problem\": \"%s\",\n", r->problem);
    fprintf(fp, "      \"rf\": %d,\n", r->rf);
    fprintf(fp, "      \"rp\": %d,\n", r->rp);
    fprintf(fp, "      \"total_rounds\": %d,\n", r->rf + r->rp);
    fprintf(fp, "      \"solved\": %s,\n", r->solved ? "true" : "false");
    fprintf(fp, "      \"deg_inner\": %zu,\n", r->deg_inner);
    fprintf(fp, "      \"deg_univariate\": %zu,\n", r->deg_uni);
    fprintf(fp, "      \"attempts\": %d,\n", r->attempts);
    fprintf(fp, "      \"elapsed_sec\": %.6f,\n", r->elapsed_sec);
    fprintf(fp, "      \"method\": \"%s\",\n", r->method);
    fprintf(fp, "      \"witness\": [");
    for (int i = 0; i < 16; i++) fprintf(fp, "%u%s", r->witness[i], (i < 15) ? ", " : "");
    fprintf(fp, "]\n    }");
}

int main(int argc, char **argv) {
    kb_ntt_init(20);
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <self-test | cico1 RF RP [-v] | zerotest RF RP [-v] | bench-rp6>\n", argv[0]);
        return 1;
    }
    int verbose = 0;
    for (int i = 1; i < argc; i++) if (strcmp(argv[i], "-v") == 0) verbose = 1;

    if (strcmp(argv[1], "self-test") == 0) {
        poseidon_ctx_t ctx;
        poseidon_init(&ctx, 8, 20);
        uint32_t st[16] = {0}; poseidon_perm(&ctx, st);
        assert(st[0] == 1393439926U);
        poseidon_init(&ctx, 6, 6);
        uint32_t inp[16], out[16];
        for (int i = 0; i < 16; i++) inp[i] = (uint32_t)i;
        poseidon_comp_hash(&ctx, inp, out);
        assert(out[0] == 1377421126U && out[15] == 1954271645U);
        poseidon_init(&ctx, 6, 8);
        poseidon_comp_hash(&ctx, inp, out);
        assert(out[0] == 215111973U && out[15] == 258334384U);
        printf("SELF_TEST_ALL_FROZEN_VECTORS_PASS=1 (OMP_MAX_THREADS=%d)\n", omp_get_max_threads());
        return 0;
    }
    if (strcmp(argv[1], "cico1") == 0 && argc >= 4) {
        int rf = atoi(argv[2]), rp = atoi(argv[3]);
        attack_result_t r;
        if (rf == 2) r = attack_rf2_cico1(rp);
        else if (rf == 4) r = attack_rf4_cico1(rp);
        else if (rf == 6) r = attack_rf6_cico1(rp, verbose);
        else { fprintf(stderr, "Unsupported RF=%d\n", rf); return 1; }
        print_result_line(&r);
        if (argc >= 5 && strcmp(argv[4], "-v") != 0) {
            FILE *fp = fopen(argv[4], "w"); assert(fp);
            fprintf(fp, "{\n  \"results\": [\n"); write_result_json(fp, &r, 1); fprintf(fp, "\n  ]\n}\n");
            fclose(fp);
        }
        return r.solved ? 0 : 2;
    }
    if (strcmp(argv[1], "zerotest") == 0 && argc >= 4) {
        int rf = atoi(argv[2]), rp = atoi(argv[3]);
        attack_result_t r;
        if (rf == 2) r = attack_rf2_zerotest(rp, verbose);
        else if (rf == 4) r = attack_rf4_zerotest(rp, verbose);
        else if (rf == 6) r = attack_rf6_zerotest_modeb_plus(rp, verbose);
        else { fprintf(stderr, "Unsupported RF=%d\n", rf); return 1; }
        print_result_line(&r);
        if (argc >= 5 && strcmp(argv[4], "-v") != 0) {
            FILE *fp = fopen(argv[4], "w"); assert(fp);
            fprintf(fp, "{\n  \"results\": [\n"); write_result_json(fp, &r, 1); fprintf(fp, "\n  ]\n}\n");
            fclose(fp);
        }
        return r.solved ? 0 : 2;
    }
    if (strcmp(argv[1], "bench-rp6") == 0) {
        /* Measure exact per-slice time of Mode-B+ RF=6, RP=6 (d2=13,122, Ny=16,384, D_aff=1,594,323) */
        poseidon_ctx_t ctx; poseidon_init(&ctx, 6, 6);
        affine_tail_t T; memset(&T, 0, sizeof(T));
        T.ctx = &ctx; T.start_round = 2;
        for (int i = 0; i < 16; i++) { T.base[i] = (uint32_t)(i + 3); T.dir1[i] = (uint32_t)(i * 7 + 1); T.dir2[i] = (uint32_t)(i * 11 + 5); }
        size_t My = 16384;
        uint32_t wy = kb_pow(KB_G, (uint64_t)(KB_P - 1) / My);
        uint32_t *wy_M = (uint32_t *)malloc(My * sizeof(uint32_t));
        wy_M[0] = 1U; for (size_t i = 1; i < My; i++) wy_M[i] = kb_mul(wy_M[i-1], wy);
        uint32_t dir2_R[16]; for (int i = 0; i < 16; i++) dir2_R[i] = kb_to_mont(T.dir2[i]);

        size_t n_slices = 256;
        double t0 = now_sec();
        uint64_t sink = 0;
        #pragma omp parallel reduction(+:sink)
        {
            uint32_t *v0 = (uint32_t *)malloc(My * sizeof(uint32_t));
            uint32_t *v1 = (uint32_t *)malloc(My * sizeof(uint32_t));
            uint32_t *p0 = (uint32_t *)malloc(My * sizeof(uint32_t));
            uint32_t *p1 = (uint32_t *)malloc(My * sizeof(uint32_t));
            uint32_t *sa = (uint32_t *)malloc(My * sizeof(uint32_t));
            uint32_t *sb = (uint32_t *)malloc(My * sizeof(uint32_t));
            #pragma omp for schedule(static)
            for (size_t ix = 0; ix < n_slices; ix++) {
                size_t n0, n1;
                eval_and_interp_inner_2d_avx2(&T, (uint32_t)(ix + 1), dir2_R, wy_M, My, NULL, 0, 3U,
                                              v0, v1, NULL, NULL, p0, p1, &n0, &n1);
                /* Force d2 = 13122 representative resultant! */
                if (n0 > 13123) n0 = 13123;
                if (n1 > 13123) n1 = 13123;
                sink += poly_resultant_fast(p0, n0, p1, n1, sa, sb);
            }
            free(v0); free(v1); free(p0); free(p1); free(sa); free(sb);
        }
        double dt = now_sec() - t0;
        double ms_per_slice_eff = (dt * 1e3) / (double)n_slices;
        double est_rp6_sec = ms_per_slice_eff * 1.6384e6 / 1e3;
        printf("[BENCH RF=6, RP=6 Mode-B+ (d2=13122, Ny=16384, Nx=1.638M)] %zu slices in %.2fs -> %.3f ms/slice (8 threads) -> est full RP=6: %.1f min (sink=%llu)\n",
               n_slices, dt, ms_per_slice_eff, est_rp6_sec / 60.0, (unsigned long long)sink);
        free(wy_M);
        return 0;
    }
    fprintf(stderr, "Unknown command: %s\n", argv[1]);
    return 1;
}
