/* =========================================================================
 * Stage N8-C: Real Algebraic Cryptanalysis of Poseidon1 over KoalaBear F_p
 *
 * Implements:
 *   1. Exact Affine Partial-Round Linearization Subspace Trails (RF=2)
 *   2. Disjoint-Support Homogeneous Ray Full-Round-1 Bypass +
 *      Multi-Partial-Round Nested-Resultant Bypass (RF=4, r_b <= 3)
 *   3. Sanso-Vitto Level-1 & Level-2 Degree Annihilation (RF=6 CICO-1)
 *   4. Mode-B Full 2D Partial-Round-0 Degree Annihilation (RF=6 Zero-Test)
 *   5. OpenMP-Parallel KoalaBear NTT Evaluation-Interpolation Bivariate
 *      Resultant Solver + Fast Half-GCD Cantor-Zassenhaus Root Finder
 *
 * Zero relaxations. Every witness is verified bit-exact against the frozen
 * official Poseidon1 compression-mode and Zero-Test specification.
 * ========================================================================= */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <assert.h>
#include <omp.h>

#include "poseidon_c.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* =========================================================================
 * General Linear Algebra over F_p (for affine subspaces & nullspaces)
 * ========================================================================= */

/* Solve A * x = rhs where A is m x n (m <= 16, n <= 16).
 * Returns dimension of nullspace (>= 0), or -1 if inconsistent.
 * Stores particular solution in part[0..n-1] and nullspace basis in basis[0..dim-1][0..n-1]. */
static int solve_linear_system(int m, int n, const uint32_t A_in[16][16], const uint32_t rhs_in[16],
                               uint32_t part[16], uint32_t basis[16][16]) {
    if (m < 0 || m > 16 || n < 0 || n > 16) return -1;
    uint32_t M[16][17];
    for (int r = 0; r < m; r++) {
        for (int c = 0; c < n; c++) M[r][c] = A_in[r][c];
        M[r][n] = rhs_in[r];
    }
    int piv_col[16] = {0};
    int is_piv[16] = {0};
    unsigned rank = 0;
    unsigned um = (unsigned)m, un = (unsigned)n;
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
                for (unsigned c = col; c <= un; c++) {
                    M[r][c] = kb_sub(M[r][c], kb_mul(f, M[rank][c]));
                }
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
            for (unsigned r = 0; r < rank; r++) {
                basis[dim][piv_col[r]] = kb_neg(M[r][c]);
            }
            dim++;
        }
    }
    return dim;
}

/* Compute nullspace on support J[0..K-1] for rows[0..nrows-1] of M^{-1} */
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

/* Compute affine space on support J0[0..K-1] for (M^{-1}(a - c1))[rows[r]] = u_target[r] */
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

/* =========================================================================
 * Generic Black-Box 1-Var, 2-Var (Resultant), and 3-Var (Nested Resultant) Solvers
 * ========================================================================= */
typedef uint32_t (*eval1_fn)(uint32_t t, const void *ud);
typedef void (*eval2_fn)(uint32_t x, uint32_t y, const void *ud, uint32_t *f0, uint32_t *f1);
typedef void (*eval3_fn)(uint32_t x, uint32_t y, uint32_t z, const void *ud,
                         uint32_t *f1, uint32_t *f2, uint32_t *f3);

static size_t solve_1var_ntt(eval1_fn fn, const void *ud, size_t N,
                             uint32_t *roots, size_t max_roots, size_t *deg_out) {
    uint32_t w = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)N);
    uint32_t *wp = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *vals = (uint32_t *)malloc(N * sizeof(uint32_t));
    assert(wp && vals);
    wp[0] = 1U;
    uint32_t wR = kb_to_mont(w);
    for (size_t i = 1; i < N; i++) wp[i] = kb_mont_mul(wp[i - 1], wR);

    #pragma omp parallel for schedule(static) if (N >= 256)
    for (size_t i = 0; i < N; i++) {
        vals[i] = fn(wp[i], ud);
    }
    kb_ntt_inplace(vals, N, 1);
    size_t nf = poly_trim(vals, N);
    if (deg_out) *deg_out = (nf > 0) ? (nf - 1) : 0;
    assert(nf < N); /* Guarantee ZERO aliasing! */
    size_t nr = poly_find_roots_fp(vals, nf, roots, max_roots);
    free(wp); free(vals);
    return nr;
}

/* Bivariate resultant solver over F_p: finds exact (x*, y*) with f0(x*,y*) = f1(x*,y*) = 0.
 * Uses OpenMP across Nx outer evaluation points. */
static int solve_2var_resultant(eval2_fn fn, const void *ud, size_t Ny, size_t Nx,
                                uint32_t *x_out, uint32_t *y_out,
                                size_t *deg_y_out, size_t *deg_res_out) {
    uint32_t wx = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)Nx);
    uint32_t wy = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)Ny);
    uint32_t *wx_p = (uint32_t *)malloc(Nx * sizeof(uint32_t));
    uint32_t *wy_p = (uint32_t *)malloc(Ny * sizeof(uint32_t));
    uint32_t *R = (uint32_t *)malloc(Nx * sizeof(uint32_t));
    assert(wx_p && wy_p && R);
    wx_p[0] = 1U; { uint32_t r = kb_to_mont(wx); for (size_t i = 1; i < Nx; i++) wx_p[i] = kb_mont_mul(wx_p[i-1], r); }
    wy_p[0] = 1U; { uint32_t r = kb_to_mont(wy); for (size_t i = 1; i < Ny; i++) wy_p[i] = kb_mont_mul(wy_p[i-1], r); }

    size_t deg_y = 0;
    #pragma omp parallel if (Nx >= 64)
    {
        uint32_t *f0 = (uint32_t *)malloc(Ny * sizeof(uint32_t));
        uint32_t *f1 = (uint32_t *)malloc(Ny * sizeof(uint32_t));
        uint32_t *sa = (uint32_t *)malloc(Ny * sizeof(uint32_t));
        uint32_t *sb = (uint32_t *)malloc(Ny * sizeof(uint32_t));
        assert(f0 && f1 && sa && sb);
        #pragma omp for schedule(static)
        for (size_t ix = 0; ix < Nx; ix++) {
            uint32_t x = wx_p[ix];
            for (size_t iy = 0; iy < Ny; iy++) {
                fn(x, wy_p[iy], ud, &f0[iy], &f1[iy]);
            }
            kb_ntt_inplace(f0, Ny, 1);
            kb_ntt_inplace(f1, Ny, 1);
            if (ix == 0) {
                size_t n0 = poly_trim(f0, Ny);
                deg_y = (n0 > 0) ? (n0 - 1) : 0;
            }
            R[ix] = poly_resultant_scalar(f0, Ny, f1, Ny, sa, sb);
        }
        free(f0); free(f1); free(sa); free(sb);
    }
    kb_ntt_inplace(R, Nx, 1);
    size_t nR = poly_trim(R, Nx);
    size_t deg_res = (nR > 0) ? (nR - 1) : 0;
    if (deg_y_out) *deg_y_out = deg_y;
    if (deg_res_out) *deg_res_out = deg_res;
    assert(deg_y + 1 < Ny);
    assert(nR < Nx); /* Guarantee ZERO aliasing! */

    uint32_t x_roots[256];
    size_t nx = poly_find_roots_fp(R, nR, x_roots, 256);

    int found = 0;
    uint32_t *f0 = (uint32_t *)malloc(Ny * sizeof(uint32_t));
    uint32_t *f1 = (uint32_t *)malloc(Ny * sizeof(uint32_t));
    uint32_t *g = (uint32_t *)malloc(Ny * sizeof(uint32_t));
    assert(f0 && f1 && g);
    for (size_t i = 0; i < nx && !found; i++) {
        uint32_t x = x_roots[i];
        for (size_t iy = 0; iy < Ny; iy++) fn(x, wy_p[iy], ud, &f0[iy], &f1[iy]);
        kb_ntt_inplace(f0, Ny, 1);
        kb_ntt_inplace(f1, Ny, 1);
        size_t ng = poly_gcd(f0, Ny, f1, Ny, g);
        uint32_t y_roots[64];
        size_t ny = poly_find_roots_fp(g, ng, y_roots, 64);
        for (size_t j = 0; j < ny; j++) {
            uint32_t v0, v1;
            fn(x, y_roots[j], ud, &v0, &v1);
            if (v0 == 0 && v1 == 0) {
                *x_out = x; *y_out = y_roots[j];
                found = 1;
                break;
            }
        }
    }
    free(f0); free(f1); free(g);
    free(wx_p); free(wy_p); free(R);
    return found;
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
                for (size_t iy = 0; iy < Ny; iy++) {
                    fn(x, wy_p[iy], z, ud, &p1[iy], &p2[iy], &p3[iy]);
                }
                kb_ntt_inplace(p1, Ny, 1);
                kb_ntt_inplace(p2, Ny, 1);
                kb_ntt_inplace(p3, Ny, 1);
                r12[ix] = poly_resultant_scalar(p1, Ny, p2, Ny, sa, sb);
                r13[ix] = poly_resultant_scalar(p1, Ny, p3, Ny, sa, sb);
            }
            kb_ntt_inplace(r12, Nx, 1);
            kb_ntt_inplace(r13, Nx, 1);
            U[iz] = poly_resultant_scalar(r12, Nx, r13, Nx, sa, sb);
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
            kb_ntt_inplace(p1, Ny, 1); kb_ntt_inplace(p2, Ny, 1); kb_ntt_inplace(p3, Ny, 1);
            r12[ix] = poly_resultant_scalar(p1, Ny, p2, Ny, sa, sb);
            r13[ix] = poly_resultant_scalar(p1, Ny, p3, Ny, sa, sb);
        }
        kb_ntt_inplace(r12, Nx, 1); kb_ntt_inplace(r13, Nx, 1);
        size_t ng = poly_gcd(r12, Nx, r13, Nx, g);
        uint32_t x_roots[64];
        size_t nx = poly_find_roots_fp(g, ng, x_roots, 64);
        for (size_t ix = 0; ix < nx && !found; ix++) {
            uint32_t x = x_roots[ix];
            for (size_t iy = 0; iy < Ny; iy++) fn(x, wy_p[iy], z, ud, &p1[iy], &p2[iy], &p3[iy]);
            kb_ntt_inplace(p1, Ny, 1); kb_ntt_inplace(p2, Ny, 1); kb_ntt_inplace(p3, Ny, 1);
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
 * Result Struct for Attack Runs
 * ========================================================================= */
typedef struct {
    int solved;
    int rf;
    int rp;
    char problem[32];
    char method[128];
    uint32_t witness[16];
    size_t deg_inner;
    size_t deg_uni;
    int attempts;
    double elapsed_sec;
} attack_result_t;

/* =========================================================================
 * ATTACK 1: RF = 2 (1 + 1) Exact Partial-Round Linearization (CICO-1 & Zero-Test)
 * ========================================================================= */
typedef struct {
    const poseidon_ctx_t *ctx;
    int start_round;
    uint32_t base[16];
    uint32_t dir1[16];
    uint32_t dir2[16];
} affine_tail_t;

static uint32_t eval_affine_tail_1(uint32_t t, const void *ud) {
    const affine_tail_t *T = (const affine_tail_t *)ud;
    uint32_t st[16];
    uint32_t tR = kb_to_mont(t);
    for (int i = 0; i < 16; i++) st[i] = kb_add(T->base[i], kb_mont_mul(T->dir1[i], tR));
    poseidon_perm_from(T->ctx, T->start_round, st);
    return st[0];
}

static void eval_affine_tail_2(uint32_t t1, uint32_t t2, const void *ud, uint32_t *f0, uint32_t *f1) {
    const affine_tail_t *T = (const affine_tail_t *)ud;
    uint32_t st[16];
    uint32_t t1R = kb_to_mont(t1), t2R = kb_to_mont(t2);
    for (int i = 0; i < 16; i++) {
        uint32_t v = kb_add(T->base[i], kb_mont_mul(T->dir1[i], t1R));
        st[i] = kb_add(v, kb_mont_mul(T->dir2[i], t2R));
    }
    poseidon_perm_from(T->ctx, T->start_round, st);
    *f0 = st[0];
    *f1 = st[1];
}

/* Build affine map S^{(1+k)}(u) = A_cur * u + b_cur while imposing:
 *   - fixed input constraints u[fixed_idx[i]] = (rc[0][fixed_idx[i]])^3
 *   - k partial-round lane-0 bypass equations (S^{(1+j)}_0 + c = gamma_j) */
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
        /* Lane 0 S-box input: A[0][:] * u + b[0] + rc[1+j][0] == gamma */
        for (int c = 0; c < 16; c++) C[nrows][c] = A[0][c];
        rhs[nrows] = kb_sub(gamma, kb_add(b[0], ctx->rc[1 + j][0]));
        nrows++;
        /* Advance affine map through partial round (1 + j) */
        uint32_t A_pre[16][16], b_pre[16];
        memset(A_pre[0], 0, 16 * sizeof(uint32_t));
        b_pre[0] = kb_cube(gamma);
        for (int r = 1; r < 16; r++) {
            memcpy(A_pre[r], A[r], 16 * sizeof(uint32_t));
            b_pre[r] = kb_add(b[r], ctx->rc[1 + j][r]);
        }
        /* A <- MDS * A_pre, b <- MDS * b_pre */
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
    attack_result_t res;
    memset(&res, 0, sizeof(res));
    res.rf = 2; res.rp = rp;
    strcpy(res.problem, "CICO-1");
    int k_bypass = (rp <= 14) ? rp : 14;
    snprintf(res.method, sizeof(res.method), "R0-skip + %d-PR-affine-bypass + NTT-CZ", k_bypass);

    poseidon_ctx_t ctx;
    poseidon_init(&ctx, 2, rp);
    int fixed[1] = { 15 };
    size_t deg_exp = 3;
    for (int i = 0; i < (rp - k_bypass); i++) deg_exp *= 3;
    size_t N = next_pow2(deg_exp + 2);
    if (N < 8) N = 8;

    for (uint32_t att = 0; att < 32 && !res.solved; att++) {
        res.attempts = (int)att + 1;
        uint32_t u_part[16], u_basis[16][16], A[16][16], b[16];
        int dim = build_rf2_bypass_space(&ctx, k_bypass, fixed, 1, att, u_part, u_basis, A, b);
        assert(dim >= 1);
        /* Shift u_part slightly using extra basis vectors if available */
        for (int d = 1; d < dim; d++) {
            uint32_t coef = (uint32_t)(((uint64_t)(att + 3) * (uint64_t)(d + 17)) % KB_P64);
            for (int i = 0; i < 16; i++) u_part[i] = kb_add(u_part[i], kb_mul(coef, u_basis[d][i]));
        }
        affine_tail_t T;
        T.ctx = &ctx; T.start_round = 1 + k_bypass;
        for (int r = 0; r < 16; r++) {
            uint32_t sb = b[r], sd = 0;
            for (int c = 0; c < 16; c++) {
                sb = kb_add(sb, kb_mul(A[r][c], u_part[c]));
                sd = kb_add(sd, kb_mul(A[r][c], u_basis[0][c]));
            }
            T.base[r] = sb; T.dir1[r] = sd;
        }
        uint32_t roots[64];
        size_t deg_meas = 0;
        size_t nr = solve_1var_ntt(eval_affine_tail_1, &T, N, roots, 64, &deg_meas);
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
                memcpy(res.witness, x, sizeof(x));
                res.solved = 1;
                break;
            }
        }
    }
    res.elapsed_sec = now_sec() - t0;
    return res;
}

static attack_result_t attack_rf2_zerotest(int rp) {
    double t0 = now_sec();
    attack_result_t res;
    memset(&res, 0, sizeof(res));
    res.rf = 2; res.rp = rp;
    strcpy(res.problem, "Zero-Test");
    int k_bypass = (rp <= 12) ? rp : 12;
    snprintf(res.method, sizeof(res.method), "x0=x1=0 + R0-skip + %d-PR-affine-bypass + 2D-Resultant", k_bypass);

    poseidon_ctx_t ctx;
    poseidon_init(&ctx, 2, rp);
    int fixed[2] = { 0, 1 };
    size_t deg_y_exp = 3;
    for (int i = 0; i < (rp - k_bypass); i++) deg_y_exp *= 3;
    size_t deg_res_exp = deg_y_exp * 3;
    size_t Ny = next_pow2(deg_y_exp + 2); if (Ny < 8) Ny = 8;
    size_t Nx = next_pow2(deg_res_exp + 2); if (Nx < 16) Nx = 16;

    for (uint32_t att = 0; att < 32 && !res.solved; att++) {
        res.attempts = (int)att + 1;
        uint32_t u_part[16], u_basis[16][16], A[16][16], b[16];
        int dim = build_rf2_bypass_space(&ctx, k_bypass, fixed, 2, att, u_part, u_basis, A, b);
        assert(dim >= 2);
        for (int d = 2; d < dim; d++) {
            uint32_t coef = (uint32_t)(((uint64_t)(att + 5) * (uint64_t)(d + 29)) % KB_P64);
            for (int i = 0; i < 16; i++) u_part[i] = kb_add(u_part[i], kb_mul(coef, u_basis[d][i]));
        }
        affine_tail_t T;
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
        uint32_t t1 = 0, t2 = 0;
        size_t dy = 0, dr = 0;
        if (solve_2var_resultant(eval_affine_tail_2, &T, Ny, Nx, &t1, &t2, &dy, &dr)) {
            uint32_t x[16];
            for (int i = 0; i < 16; i++) {
                uint32_t ui = kb_add(u_part[i], kb_add(kb_mul(t1, u_basis[0][i]), kb_mul(t2, u_basis[1][i])));
                x[i] = kb_sub(kb_cbrt(ui), ctx.rc[0][i]);
            }
            res.deg_inner = dy; res.deg_uni = dr;
            if (zerotest_verify(&ctx, x, NULL, NULL, NULL)) {
                memcpy(res.witness, x, sizeof(x));
                res.solved = 1;
                break;
            }
        } else {
            res.deg_inner = dy; res.deg_uni = dr;
        }
    }
    res.elapsed_sec = now_sec() - t0;
    return res;
}

/* =========================================================================
 * ATTACK 2: RF = 4 (2 + 2) Disjoint-Ray Bypass + r_b <= 3 Partial-Round Bypass
 * ========================================================================= */

/* Compute row j of B_r: row[j] = e_0^T (M P_{\ne 0})^j M */
static void compute_pr_bypass_rows(const poseidon_ctx_t *ctx, int r_max, uint32_t B[][16]) {
    /* Maintain row vector w^T; initially w^T = e_0^T */
    uint32_t w[16] = {0};
    w[0] = 1U;
    for (int j = 0; j < r_max; j++) {
        /* B[j] = w^T * M */
        for (int c = 0; c < 16; c++) {
            uint32_t s = 0;
            for (int r = 0; r < 16; r++) s = kb_add(s, kb_mul(w[r], ctx->mds[r][c]));
            B[j][c] = s;
        }
        /* Next w^T = (w^T * M) * P_{\ne 0}, i.e., zero out entry 0 */
        memcpy(w, B[j], 16 * sizeof(uint32_t));
        w[0] = 0U;
    }
}

typedef struct {
    uint32_t B[3][16];
    uint32_t basis[4][16];
} rf4_ray_data_t;

static uint32_t eval_rf4_ray1(uint32_t x, const void *ud) {
    const rf4_ray_data_t *D = (const rf4_ray_data_t *)ud;
    uint32_t s = 0;
    for (int i = 0; i < 16; i++) {
        uint32_t d = kb_add(D->basis[0][i], kb_mul(x, D->basis[1][i]));
        s = kb_add(s, kb_mul(D->B[0][i], kb_cube(d)));
    }
    return s;
}

static void eval_rf4_ray2(uint32_t x, uint32_t y, const void *ud, uint32_t *f0, uint32_t *f1) {
    const rf4_ray_data_t *D = (const rf4_ray_data_t *)ud;
    uint32_t s0 = 0, s1 = 0;
    for (int i = 0; i < 16; i++) {
        uint32_t d = kb_add(D->basis[0][i], kb_add(kb_mul(x, D->basis[1][i]), kb_mul(y, D->basis[2][i])));
        uint32_t d3 = kb_cube(d);
        s0 = kb_add(s0, kb_mul(D->B[0][i], d3));
        s1 = kb_add(s1, kb_mul(D->B[1][i], d3));
    }
    *f0 = s0; *f1 = s1;
}

static void eval_rf4_ray3(uint32_t x, uint32_t y, uint32_t z, const void *ud,
                          uint32_t *f0, uint32_t *f1, uint32_t *f2) {
    const rf4_ray_data_t *D = (const rf4_ray_data_t *)ud;
    uint32_t s0 = 0, s1 = 0, s2 = 0;
    for (int i = 0; i < 16; i++) {
        uint32_t d = kb_add(D->basis[0][i], kb_add(kb_mul(x, D->basis[1][i]),
                            kb_add(kb_mul(y, D->basis[2][i]), kb_mul(z, D->basis[3][i]))));
        uint32_t d3 = kb_cube(d);
        s0 = kb_add(s0, kb_mul(D->B[0][i], d3));
        s1 = kb_add(s1, kb_mul(D->B[1][i], d3));
        s2 = kb_add(s2, kb_mul(D->B[2][i], d3));
    }
    *f0 = s0; *f1 = s1; *f2 = s2;
}

/* Find a ray d supported on J[0..K-1] satisfying M^{-1}[rows]*d = 0 AND r_b partial-round bypasses */
static int find_rf4_bypass_ray(const poseidon_ctx_t *ctx, const int *rows, int nrows,
                               const int *J, int K, int r_b, uint32_t d_out[16]) {
    uint32_t basis[16][16];
    int dim = support_nullspace(ctx, rows, nrows, J, K, basis);
    assert(dim >= r_b + 1);
    if (r_b == 0) {
        memcpy(d_out, basis[0], 16 * sizeof(uint32_t));
        return 1;
    }
    rf4_ray_data_t D;
    compute_pr_bypass_rows(ctx, r_b, D.B);
    /* Try up to 8 basis linear combinations / permutations if a slice has 0 F_p roots */
    for (int shift = 0; shift < 8; shift++) {
        for (int b = 0; b <= r_b; b++) {
            for (int i = 0; i < 16; i++) {
                uint32_t v = basis[b][i];
                if (b == 0 && shift > 0 && dim > r_b + 1) {
                    v = kb_add(v, kb_mul((uint32_t)shift, basis[r_b + 1][i]));
                }
                D.basis[b][i] = v;
            }
        }
        if (r_b == 1) {
            uint32_t r[8]; size_t deg = 0;
            size_t nr = solve_1var_ntt(eval_rf4_ray1, &D, 8, r, 8, &deg);
            if (nr > 0) {
                for (int i = 0; i < 16; i++) d_out[i] = kb_add(D.basis[0][i], kb_mul(r[0], D.basis[1][i]));
                return 1;
            }
        } else if (r_b == 2) {
            uint32_t x = 0, y = 0;
            if (solve_2var_resultant(eval_rf4_ray2, &D, 8, 16, &x, &y, NULL, NULL)) {
                for (int i = 0; i < 16; i++)
                    d_out[i] = kb_add(D.basis[0][i], kb_add(kb_mul(x, D.basis[1][i]), kb_mul(y, D.basis[2][i])));
                return 1;
            }
        } else if (r_b == 3) {
            uint32_t x = 0, y = 0, z = 0;
            if (solve_3var_nested_res(eval_rf4_ray3, &D, 8, 16, 128, &x, &y, &z)) {
                for (int i = 0; i < 16; i++)
                    d_out[i] = kb_add(D.basis[0][i], kb_add(kb_mul(x, D.basis[1][i]),
                                      kb_add(kb_mul(y, D.basis[2][i]), kb_mul(z, D.basis[3][i]))));
                return 1;
            }
        }
        /* Also try rotating basis[0] with basis[1] if no extra dim */
        if (dim == r_b + 1) {
            uint32_t tmp[16]; memcpy(tmp, basis[0], sizeof(tmp));
            for (int b = 0; b < r_b; b++) memcpy(basis[b], basis[b + 1], sizeof(tmp));
            memcpy(basis[r_b], tmp, sizeof(tmp));
            for (int i = 0; i < 16; i++) basis[0][i] = kb_add(basis[0][i], kb_mul((uint32_t)(shift + 2), basis[1][i]));
        }
    }
    return 0;
}

static attack_result_t attack_rf4_cico1(int rp) {
    double t0 = now_sec();
    attack_result_t res;
    memset(&res, 0, sizeof(res));
    res.rf = 4; res.rp = rp;
    strcpy(res.problem, "CICO-1");
    int r_b = (rp <= 3) ? rp : 3;
    snprintf(res.method, sizeof(res.method), "R0+R1-ray-skip + %d-PR-cubic-bypass + NTT-CZ", r_b);

    poseidon_ctx_t ctx;
    poseidon_init(&ctx, 4, rp);
    int rows[1] = { 15 };
    uint32_t u_tgt[1] = { kb_cube(ctx.rc[0][15]) };
    int J1[6] = { 0, 1, 2, 3, 4, 5 };
    int J0[10] = { 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    uint32_t d1[16];
    int ok_ray = find_rf4_bypass_ray(&ctx, rows, 1, J1, 6, r_b, d1);
    assert(ok_ray);
    uint32_t d1_3[16], v1[16];
    for (int i = 0; i < 16; i++) d1_3[i] = kb_cube(d1[i]);
    poseidon_mds_mul_R(ctx.mds_R, d1_3, v1);

    uint32_t a_part[16], a_basis[16][16];
    int dim_a = support_affine(&ctx, rows, u_tgt, 1, J0, 10, a_part, a_basis);
    assert(dim_a >= 1);

    size_t deg_exp = 9;
    for (int i = 0; i < (rp - r_b); i++) deg_exp *= 3;
    size_t N = next_pow2(deg_exp + 2); if (N < 16) N = 16;

    for (uint32_t att = 0; att < 32 && !res.solved; att++) {
        res.attempts = (int)att + 1;
        uint32_t a[16], a3[16], s2_const[16];
        for (int i = 0; i < 16; i++) {
            uint32_t val = a_part[i];
            val = kb_add(val, kb_mul(att, a_basis[0][i]));
            if (dim_a >= 2) val = kb_add(val, kb_mul(kb_mul(att, att), a_basis[1][i]));
            a[i] = val;
            a3[i] = kb_cube(val);
        }
        poseidon_mds_mul_R(ctx.mds_R, a3, s2_const);
        affine_tail_t T;
        T.ctx = &ctx; T.start_round = 2;
        memcpy(T.base, s2_const, sizeof(T.base));
        memcpy(T.dir1, v1, sizeof(T.dir1));
        uint32_t roots[64]; size_t deg_meas = 0;
        size_t nr = solve_1var_ntt(eval_affine_tail_1, &T, N, roots, 64, &deg_meas);
        res.deg_uni = deg_meas; res.deg_inner = deg_meas;
        for (size_t ri = 0; ri < nr; ri++) {
            uint32_t t = kb_cbrt(roots[ri]);
            uint32_t s1[16], u[16], x[16];
            for (int i = 0; i < 16; i++) s1[i] = kb_sub(kb_add(kb_mul(t, d1[i]), a[i]), ctx.rc[1][i]);
            for (int r = 0; r < 16; r++) {
                uint32_t s = 0;
                for (int c = 0; c < 16; c++) s = kb_add(s, kb_mul(ctx.mds_inv[r][c], s1[c]));
                u[r] = s;
                x[r] = kb_sub(kb_cbrt(u[r]), ctx.rc[0][r]);
            }
            uint32_t perm[16]; memcpy(perm, x, sizeof(x));
            poseidon_perm(&ctx, perm);
            if (x[15] == 0 && perm[0] == 0) {
                memcpy(res.witness, x, sizeof(x));
                res.solved = 1;
                break;
            }
        }
    }
    res.elapsed_sec = now_sec() - t0;
    return res;
}

static int rf4_zt_cached[4] = {0};
static int rf4_zt_J0_cache[4][4];
static uint32_t rf4_zt_d1_cache[4][16], rf4_zt_d2_cache[4][16];
static uint32_t rf4_zt_v1_cache[4][16], rf4_zt_v2_cache[4][16];

static void ensure_rf4_zt_rays(const poseidon_ctx_t *ctx, int r_b) {
    if (rf4_zt_cached[r_b]) return;
    int rows[2] = { 0, 1 };
    uint64_t rng = 0x517cc1b727220a95ULL ^ (uint64_t)r_b;
    for (int trial = 0; trial < 64; trial++) {
        int perm[16];
        for (int i = 0; i < 16; i++) perm[i] = i;
        if (trial > 0) {
            for (int i = 15; i > 0; i--) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                int j = (int)((rng >> 32) % (uint64_t)(i + 1));
                int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
            }
        }
        int J1[6], J2[6], J0[4];
        for (int i = 0; i < 6; i++) J1[i] = perm[i];
        for (int i = 0; i < 6; i++) J2[i] = perm[6 + i];
        for (int i = 0; i < 4; i++) J0[i] = perm[12 + i];
        uint32_t d1[16], d2[16];
        if (!find_rf4_bypass_ray(ctx, rows, 2, J1, 6, r_b, d1)) continue;
        if (!find_rf4_bypass_ray(ctx, rows, 2, J2, 6, r_b, d2)) continue;
        uint32_t d1_3[16], d2_3[16];
        for (int i = 0; i < 16; i++) { d1_3[i] = kb_cube(d1[i]); d2_3[i] = kb_cube(d2[i]); }
        memcpy(rf4_zt_J0_cache[r_b], J0, sizeof(J0));
        memcpy(rf4_zt_d1_cache[r_b], d1, sizeof(d1));
        memcpy(rf4_zt_d2_cache[r_b], d2, sizeof(d2));
        poseidon_mds_mul_R(ctx->mds_R, d1_3, rf4_zt_v1_cache[r_b]);
        poseidon_mds_mul_R(ctx->mds_R, d2_3, rf4_zt_v2_cache[r_b]);
        rf4_zt_cached[r_b] = 1;
        return;
    }
    assert(0 && "Failed to find disjoint RF=4 bypass rays");
}

static attack_result_t attack_rf4_zerotest(int rp) {
    double t0 = now_sec();
    attack_result_t res;
    memset(&res, 0, sizeof(res));
    res.rf = 4; res.rp = rp;
    strcpy(res.problem, "Zero-Test");
    int r_b = (rp <= 3) ? rp : 3;
    snprintf(res.method, sizeof(res.method), "x0=x1=0 + R0+R1-disjoint-rays + %d-PR-bypass + 2D-Resultant", r_b);

    poseidon_ctx_t ctx;
    poseidon_init(&ctx, 4, rp);
    int rows[2] = { 0, 1 };
    uint32_t u_tgt[2] = { kb_cube(ctx.rc[0][0]), kb_cube(ctx.rc[0][1]) };
    ensure_rf4_zt_rays(&ctx, r_b);
    const uint32_t *d1 = rf4_zt_d1_cache[r_b], *d2 = rf4_zt_d2_cache[r_b];
    const uint32_t *v1 = rf4_zt_v1_cache[r_b], *v2 = rf4_zt_v2_cache[r_b];

    uint32_t a_part[16], a_basis[16][16];
    int dim_a = support_affine(&ctx, rows, u_tgt, 2, rf4_zt_J0_cache[r_b], 4, a_part, a_basis);
    assert(dim_a >= 2);

    size_t deg_y_exp = 9;
    for (int i = 0; i < (rp - r_b); i++) deg_y_exp *= 3;
    size_t deg_res_exp = 81;
    for (int i = 0; i < (rp - r_b); i++) deg_res_exp *= 3;
    size_t Ny = next_pow2(deg_y_exp + 2); if (Ny < 16) Ny = 16;
    size_t Nx = next_pow2(deg_res_exp + 2); if (Nx < 128) Nx = 128;

    for (uint32_t att = 0; att < 32 && !res.solved; att++) {
        res.attempts = (int)att + 1;
        uint32_t a[16], a3[16], s2_const[16];
        for (int i = 0; i < 16; i++) {
            uint32_t val = kb_add(a_part[i], kb_add(kb_mul(att, a_basis[0][i]),
                                                    kb_mul(att * 7U + 1U, a_basis[1][i])));
            a[i] = val;
            a3[i] = kb_cube(val);
        }
        poseidon_mds_mul_R(ctx.mds_R, a3, s2_const);
        affine_tail_t T;
        T.ctx = &ctx; T.start_round = 2;
        memcpy(T.base, s2_const, sizeof(T.base));
        memcpy(T.dir1, v1, sizeof(T.dir1));
        memcpy(T.dir2, v2, sizeof(T.dir2));
        uint32_t tau1 = 0, tau2 = 0; size_t dy = 0, dr = 0;
        if (solve_2var_resultant(eval_affine_tail_2, &T, Ny, Nx, &tau1, &tau2, &dy, &dr)) {
            uint32_t t1 = kb_cbrt(tau1), t2 = kb_cbrt(tau2);
            uint32_t s1[16], u[16], x[16];
            for (int i = 0; i < 16; i++)
                s1[i] = kb_sub(kb_add(kb_add(kb_mul(t1, d1[i]), kb_mul(t2, d2[i])), a[i]), ctx.rc[1][i]);
            for (int r = 0; r < 16; r++) {
                uint32_t s = 0;
                for (int c = 0; c < 16; c++) s = kb_add(s, kb_mul(ctx.mds_inv[r][c], s1[c]));
                u[r] = s;
                x[r] = kb_sub(kb_cbrt(u[r]), ctx.rc[0][r]);
            }
            res.deg_inner = dy; res.deg_uni = dr;
            if (zerotest_verify(&ctx, x, NULL, NULL, NULL)) {
                memcpy(res.witness, x, sizeof(x));
                res.solved = 1;
                break;
            }
        } else {
            res.deg_inner = dy; res.deg_uni = dr;
        }
    }
    res.elapsed_sec = now_sec() - t0;
    return res;
}

/* =========================================================================
 * ATTACK 3: RF = 6 (3 + 3) CICO-1 with Level-1 & Level-2 Degree Annihilation!
 *   Level-1 (RP >= 1): e_0^T w_3 = 0, e_0^T w_2 = 0  -> deg(Pi_0) = 3^{RP + 3}
 *   Level-2 (RP >= 2): e_0^T w_3 = 0, e_0^T M P_{\ne 0} w_3 = 0,
 *                      e_0^T w_2 = 0, e_0^T M P_{\ne 0} w_2 = 0, e_0^T w_1 = 0
 *                      -> lane 0 of S^(3) is CONSTANT (deg 0) AND lane 0 of S^(4) has deg <= 1!
 *                      -> BOTH PR 0 AND PR 1 100% ANNIHILATED -> deg(Pi_0) = 3^{RP + 2}!!
 * ========================================================================= */
typedef struct {
    const poseidon_ctx_t *ctx;
    uint32_t B[2][16]; /* row 0 = e_0^T M, row 1 = e_0^T M P_{\ne 0} M */
    uint32_t basis[3][16];
} rf6_c1_d_t;

static void eval_rf6_c1_d_lvl2(uint32_t x, uint32_t y, const void *ud, uint32_t *f0, uint32_t *f1) {
    const rf6_c1_d_t *D = (const rf6_c1_d_t *)ud;
    uint32_t d3[16], v[16];
    for (int i = 0; i < 16; i++) {
        uint32_t d = kb_add(D->basis[0][i], kb_add(kb_mul(x, D->basis[1][i]), kb_mul(y, D->basis[2][i])));
        d3[i] = kb_cube(d);
    }
    poseidon_mds_mul_R(D->ctx->mds_R, d3, v);
    uint32_t s0 = 0, s1 = 0;
    for (int i = 0; i < 16; i++) {
        uint32_t v3 = kb_cube(v[i]);
        s0 = kb_add(s0, kb_mul(D->B[0][i], v3));
        s1 = kb_add(s1, kb_mul(D->B[1][i], v3));
    }
    *f0 = s0; *f1 = s1;
}

typedef struct {
    const poseidon_ctx_t *ctx;
    uint32_t w2_0[16]; /* B[0][i] * v[i]^2 */
    uint32_t w2_1[16]; /* B[1][i] * v[i]^2 */
    uint32_t w1_0[16]; /* B[0][i] * v[i]   */
    uint32_t part[16];
    uint32_t basis[16][16];
    uint32_t c_fix;
} rf6_c1_a_t;

static void eval_rf6_c1_a_lvl2(uint32_t x, uint32_t y, uint32_t z, const void *ud,
                               uint32_t *f0, uint32_t *f1, uint32_t *f2) {
    const rf6_c1_a_t *D = (const rf6_c1_a_t *)ud;
    uint32_t a3[16], b[16];
    for (int i = 0; i < 16; i++) {
        uint32_t a = kb_add(D->part[i], kb_mul(D->c_fix, D->basis[3][i]));
        a = kb_add(a, kb_mul(x, D->basis[0][i]));
        a = kb_add(a, kb_mul(y, D->basis[1][i]));
        a = kb_add(a, kb_mul(z, D->basis[2][i]));
        a3[i] = kb_cube(a);
    }
    poseidon_mds_mul_R(D->ctx->mds_R, a3, b);
    uint32_t s0 = 0, s1 = 0, s2 = 0;
    for (int i = 0; i < 16; i++) {
        uint32_t bi = kb_add(b[i], D->ctx->rc[2][i]);
        s0 = kb_add(s0, kb_mul(D->w2_0[i], bi));
        s1 = kb_add(s1, kb_mul(D->w2_1[i], bi));
        s2 = kb_add(s2, kb_mul(D->w1_0[i], kb_mul(bi, bi)));
    }
    *f0 = s0; *f1 = s1; *f2 = s2;
}

static uint32_t eval_rf6_c1_d_lvl1(uint32_t x, const void *ud) {
    const rf6_c1_d_t *D = (const rf6_c1_d_t *)ud;
    uint32_t d3[16], v[16];
    for (int i = 0; i < 16; i++) {
        uint32_t d = kb_add(D->basis[0][i], kb_mul(x, D->basis[1][i]));
        d3[i] = kb_cube(d);
    }
    poseidon_mds_mul_R(D->ctx->mds_R, d3, v);
    uint32_t s0 = 0;
    for (int i = 0; i < 16; i++) s0 = kb_add(s0, kb_mul(D->B[0][i], kb_cube(v[i])));
    return s0;
}

static uint32_t eval_rf6_c1_a_lvl1(uint32_t x, const void *ud) {
    const rf6_c1_a_t *D = (const rf6_c1_a_t *)ud;
    uint32_t a3[16], b[16];
    for (int i = 0; i < 16; i++) {
        uint32_t a = kb_add(D->part[i], kb_add(kb_mul(D->c_fix, D->basis[1][i]), kb_mul(x, D->basis[0][i])));
        a3[i] = kb_cube(a);
    }
    poseidon_mds_mul_R(D->ctx->mds_R, a3, b);
    uint32_t s0 = 0;
    for (int i = 0; i < 16; i++) {
        uint32_t bi = kb_add(b[i], D->ctx->rc[2][i]);
        s0 = kb_add(s0, kb_mul(D->w2_0[i], bi));
    }
    return s0;
}

static attack_result_t attack_rf6_cico1(int rp) {
    double t0 = now_sec();
    attack_result_t res;
    memset(&res, 0, sizeof(res));
    res.rf = 6; res.rp = rp;
    strcpy(res.problem, "CICO-1");

    poseidon_ctx_t ctx;
    poseidon_init(&ctx, 6, rp);
    int rows[1] = { 15 };
    uint32_t u_tgt[1] = { kb_cube(ctx.rc[0][15]) };
    int lvl = (rp >= 2) ? 2 : rp; /* 0 for RP=0, 1 for RP=1, 2 for RP>=2! */
    snprintf(res.method, sizeof(res.method), "R0+R1-ray-skip + Level-%d-DegreeAnnihilation + NTT-CZ", lvl);

    int J1[4] = { 0, 1, 2, 3 };
    int J0[12] = { 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    uint32_t basis_d[16][16];
    int dim_d = support_nullspace(&ctx, rows, 1, J1, 4, basis_d);
    assert(dim_d == 3);

    uint32_t d1[16], v1[16];
    rf6_c1_d_t dd;
    dd.ctx = &ctx;
    compute_pr_bypass_rows(&ctx, 2, dd.B);
    for (int b = 0; b < 3; b++) memcpy(dd.basis[b], basis_d[b], 16 * sizeof(uint32_t));

    if (lvl == 0) {
        memcpy(d1, basis_d[0], sizeof(d1));
    } else if (lvl == 1) {
        uint32_t r[16]; size_t deg = 0;
        size_t nr = solve_1var_ntt(eval_rf6_c1_d_lvl1, &dd, 16, r, 16, &deg);
        assert(nr > 0);
        for (int i = 0; i < 16; i++) d1[i] = kb_add(dd.basis[0][i], kb_mul(r[0], dd.basis[1][i]));
    } else {
        uint32_t xd = 0, yd = 0;
        int ok = solve_2var_resultant(eval_rf6_c1_d_lvl2, &dd, 16, 128, &xd, &yd, NULL, NULL);
        assert(ok);
        for (int i = 0; i < 16; i++)
            d1[i] = kb_add(dd.basis[0][i], kb_add(kb_mul(xd, dd.basis[1][i]), kb_mul(yd, dd.basis[2][i])));
    }
    uint32_t d1_3[16];
    for (int i = 0; i < 16; i++) d1_3[i] = kb_cube(d1[i]);
    poseidon_mds_mul_R(ctx.mds_R, d1_3, v1);

    rf6_c1_a_t ad;
    ad.ctx = &ctx;
    for (int i = 0; i < 16; i++) {
        uint32_t v1_2 = kb_mul(v1[i], v1[i]);
        ad.w2_0[i] = kb_mul(dd.B[0][i], v1_2);
        ad.w2_1[i] = kb_mul(dd.B[1][i], v1_2);
        ad.w1_0[i] = kb_mul(dd.B[0][i], v1[i]);
    }
    int dim_a = support_affine(&ctx, rows, u_tgt, 1, J0, 12, ad.part, ad.basis);
    assert(dim_a >= 4);

    size_t deg_exp = 81;
    for (int i = 0; i < (rp - lvl); i++) deg_exp *= 3;
    size_t N = next_pow2(deg_exp + 2); if (N < 128) N = 128;

    for (uint32_t att = 0; att < 32 && !res.solved; att++) {
        res.attempts = (int)att + 1;
        ad.c_fix = att;
        uint32_t a[16], a3[16], s2_const[16];
        if (lvl == 0) {
            for (int i = 0; i < 16; i++) a[i] = kb_add(ad.part[i], kb_mul(att, ad.basis[0][i]));
        } else if (lvl == 1) {
            uint32_t r[8]; size_t deg = 0;
            size_t nr = solve_1var_ntt(eval_rf6_c1_a_lvl1, &ad, 8, r, 8, &deg);
            if (nr == 0) continue;
            for (int i = 0; i < 16; i++)
                a[i] = kb_add(ad.part[i], kb_add(kb_mul(ad.c_fix, ad.basis[1][i]), kb_mul(r[0], ad.basis[0][i])));
        } else {
            uint32_t xa = 0, ya = 0, za = 0;
            /* Degrees (3, 3, 6): Res_y(f0,f1) deg 9, Res_y(f0,f2) deg 18 -> U(z) deg <= 162 -> Nz=256 */
            if (!solve_3var_nested_res(eval_rf6_c1_a_lvl2, &ad, 8, 32, 256, &xa, &ya, &za)) continue;
            for (int i = 0; i < 16; i++) {
                uint32_t val = kb_add(ad.part[i], kb_mul(ad.c_fix, ad.basis[3][i]));
                val = kb_add(val, kb_mul(xa, ad.basis[0][i]));
                val = kb_add(val, kb_mul(ya, ad.basis[1][i]));
                val = kb_add(val, kb_mul(za, ad.basis[2][i]));
                a[i] = val;
            }
        }
        for (int i = 0; i < 16; i++) a3[i] = kb_cube(a[i]);
        poseidon_mds_mul_R(ctx.mds_R, a3, s2_const);

        affine_tail_t T;
        T.ctx = &ctx; T.start_round = 2;
        memcpy(T.base, s2_const, sizeof(T.base));
        memcpy(T.dir1, v1, sizeof(T.dir1));
        uint32_t roots[64]; size_t deg_meas = 0;
        size_t nr = solve_1var_ntt(eval_affine_tail_1, &T, N, roots, 64, &deg_meas);
        res.deg_uni = deg_meas; res.deg_inner = deg_meas;
        for (size_t ri = 0; ri < nr; ri++) {
            uint32_t t = kb_cbrt(roots[ri]);
            uint32_t s1[16], u[16], x[16];
            for (int i = 0; i < 16; i++) s1[i] = kb_sub(kb_add(kb_mul(t, d1[i]), a[i]), ctx.rc[1][i]);
            for (int r = 0; r < 16; r++) {
                uint32_t s = 0;
                for (int c = 0; c < 16; c++) s = kb_add(s, kb_mul(ctx.mds_inv[r][c], s1[c]));
                u[r] = s;
                x[r] = kb_sub(kb_cbrt(u[r]), ctx.rc[0][r]);
            }
            uint32_t perm[16]; memcpy(perm, x, sizeof(x));
            poseidon_perm(&ctx, perm);
            if (x[15] == 0 && perm[0] == 0) {
                memcpy(res.witness, x, sizeof(x));
                res.solved = 1;
                break;
            }
        }
    }
    res.elapsed_sec = now_sec() - t0;
    return res;
}

/* =========================================================================
 * ATTACK 4: RF = 6 (3 + 3) OFFICIAL 2026 ZERO-TEST with Mode-B 2D Annihilation!
 *   Universal Mode-B pair (d1, d2) kills ALL 4 cubic terms of lane 0 of S^(3)(t1, t2)
 *   Offset a solves 3 quadratic terms -> lane 0 of S^(3)(t1, t2) has TOTAL DEGREE <= 1!
 *   Drops deg_t2 3x (3^{3+RP}) and deg(Res) 3x (3^{7+RP}) -> 27x total speedup!!
 * ========================================================================= */
typedef struct {
    const poseidon_ctx_t *ctx;
    uint32_t v1[16];
    uint32_t v1_sq[16];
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

typedef struct {
    const poseidon_ctx_t *ctx;
    uint32_t w20[16], w11[16], w02[16];
    uint32_t part[16];
    uint32_t basis[16][16];
    uint32_t c_fix;
} modeb_a_t;

static void eval_modeb_a(uint32_t x, uint32_t y, uint32_t z, const void *ud,
                         uint32_t *f1, uint32_t *f2, uint32_t *f3) {
    const modeb_a_t *D = (const modeb_a_t *)ud;
    uint32_t a3[16], b[16];
    for (int i = 0; i < 16; i++) {
        uint32_t val = kb_add(D->part[i], kb_mul(D->c_fix, D->basis[3][i]));
        val = kb_add(val, kb_mul(x, D->basis[0][i]));
        val = kb_add(val, kb_mul(y, D->basis[1][i]));
        val = kb_add(val, kb_mul(z, D->basis[2][i]));
        a3[i] = kb_cube(val);
    }
    poseidon_mds_mul_R(D->ctx->mds_R, a3, b);
    uint32_t a20 = 0, a11 = 0, a02 = 0;
    for (int i = 0; i < 16; i++) {
        uint32_t bi = kb_add(b[i], D->ctx->rc[2][i]);
        a20 = kb_add(a20, kb_mul(D->w20[i], bi));
        a11 = kb_add(a11, kb_mul(D->w11[i], bi));
        a02 = kb_add(a02, kb_mul(D->w02[i], bi));
    }
    *f1 = a20; *f2 = a11; *f3 = a02;
}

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

/* Cached universal Mode-B pair (d1, d2) — depends ONLY on Cauchy MDS M! */
static int modeb_pair_cached = 0;
static uint32_t modeb_d1_cache[16], modeb_d2_cache[16];
static uint32_t modeb_v1_cache[16], modeb_v2_cache[16];

static void ensure_modeb_universal_pair(const poseidon_ctx_t *ctx) {
    if (modeb_pair_cached) return;
    int rows[2] = { 0, 1 };
    int J1[4] = { 0, 1, 2, 3 };
    int J2[6] = { 4, 5, 6, 7, 8, 9 };
    uint32_t b1[16][16], b2[16][16];
    int dim1 = support_nullspace(ctx, rows, 2, J1, 4, b1);
    int dim2 = support_nullspace(ctx, rows, 2, J2, 6, b2);
    assert(dim1 == 2 && dim2 == 4);

    modeb_d1_t d1d; d1d.ctx = ctx;
    memcpy(d1d.b0, b1[0], sizeof(d1d.b0));
    memcpy(d1d.b1, b1[1], sizeof(d1d.b1));
    uint32_t r9[16]; size_t deg9 = 0;
    size_t nr9 = solve_1var_ntt(eval_modeb_d1, &d1d, 16, r9, 16, &deg9);
    assert(nr9 > 0);

    modeb_d2_t d2d; d2d.ctx = ctx;
    for (int b = 0; b < 4; b++) memcpy(d2d.basis2[b], b2[b], 16 * sizeof(uint32_t));
    for (size_t ri = 0; ri < nr9; ri++) {
        uint32_t d1_3[16];
        for (int i = 0; i < 16; i++) {
            modeb_d1_cache[i] = kb_add(b1[0][i], kb_mul(r9[ri], b1[1][i]));
            d1_3[i] = kb_cube(modeb_d1_cache[i]);
        }
        poseidon_mds_mul_R(ctx->mds_R, d1_3, modeb_v1_cache);
        for (int i = 0; i < 16; i++) {
            d2d.v1[i] = modeb_v1_cache[i];
            d2d.v1_sq[i] = kb_mul(modeb_v1_cache[i], modeb_v1_cache[i]);
        }
        uint32_t x2 = 0, y2 = 0, z2 = 0;
        if (solve_3var_nested_res(eval_modeb_d2, &d2d, 16, 32, 512, &x2, &y2, &z2)) {
            uint32_t d2_3[16];
            for (int i = 0; i < 16; i++) {
                uint32_t val = d2d.basis2[0][i];
                val = kb_add(val, kb_mul(x2, d2d.basis2[1][i]));
                val = kb_add(val, kb_mul(y2, d2d.basis2[2][i]));
                val = kb_add(val, kb_mul(z2, d2d.basis2[3][i]));
                modeb_d2_cache[i] = val;
                d2_3[i] = kb_cube(val);
            }
            poseidon_mds_mul_R(ctx->mds_R, d2_3, modeb_v2_cache);
            modeb_pair_cached = 1;
            return;
        }
    }
    assert(0 && "Mode-B universal pair search failed");
}

static attack_result_t attack_rf6_zerotest(int rp) {
    double t0 = now_sec();
    attack_result_t res;
    memset(&res, 0, sizeof(res));
    res.rf = 6; res.rp = rp;
    strcpy(res.problem, "Zero-Test");

    poseidon_ctx_t ctx;
    poseidon_init(&ctx, 6, rp);
    int rows[2] = { 0, 1 };
    uint32_t u_tgt[2] = { kb_cube(ctx.rc[0][0]), kb_cube(ctx.rc[0][1]) };
    int J0[6] = { 10, 11, 12, 13, 14, 15 };

    if (rp == 0) {
        strcpy(res.method, "x0=x1=0 + R0+R1-disjoint-rays + 2D-Resultant");
        int J1[4] = { 0, 1, 2, 3 };
        int J2[6] = { 4, 5, 6, 7, 8, 9 };
        uint32_t b1[16][16], b2[16][16];
        support_nullspace(&ctx, rows, 2, J1, 4, b1);
        support_nullspace(&ctx, rows, 2, J2, 6, b2);
        uint32_t d1[16], d2[16], d1_3[16], d2_3[16], v1[16], v2[16];
        memcpy(d1, b1[0], sizeof(d1)); memcpy(d2, b2[0], sizeof(d2));
        for (int i = 0; i < 16; i++) { d1_3[i] = kb_cube(d1[i]); d2_3[i] = kb_cube(d2[i]); }
        poseidon_mds_mul_R(ctx.mds_R, d1_3, v1);
        poseidon_mds_mul_R(ctx.mds_R, d2_3, v2);
        uint32_t a_part[16], a_basis[16][16];
        support_affine(&ctx, rows, u_tgt, 2, J0, 6, a_part, a_basis);
        for (uint32_t att = 0; att < 16 && !res.solved; att++) {
            res.attempts = (int)att + 1;
            uint32_t a[16], a3[16], s2_const[16];
            for (int i = 0; i < 16; i++) {
                a[i] = kb_add(a_part[i], kb_mul(att, a_basis[0][i]));
                a3[i] = kb_cube(a[i]);
            }
            poseidon_mds_mul_R(ctx.mds_R, a3, s2_const);
            affine_tail_t T; T.ctx = &ctx; T.start_round = 2;
            memcpy(T.base, s2_const, sizeof(T.base));
            memcpy(T.dir1, v1, sizeof(T.dir1));
            memcpy(T.dir2, v2, sizeof(T.dir2));
            uint32_t tau1 = 0, tau2 = 0; size_t dy = 0, dr = 0;
            if (solve_2var_resultant(eval_affine_tail_2, &T, 128, 8192, &tau1, &tau2, &dy, &dr)) {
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

    /* RP >= 1: Mode-B Full 2D Partial-Round-0 Degree Annihilation! */
    strcpy(res.method, "x0=x1=0 + R0+R1-disjoint-rays + ModeB-2D-PR0-Annihilation + 2D-Resultant");
    ensure_modeb_universal_pair(&ctx);

    modeb_a_t ad;
    ad.ctx = &ctx;
    for (int i = 0; i < 16; i++) {
        ad.w20[i] = kb_mul(ctx.mds[0][i], kb_mul(modeb_v1_cache[i], modeb_v1_cache[i]));
        ad.w11[i] = kb_mul(ctx.mds[0][i], kb_mul(modeb_v1_cache[i], modeb_v2_cache[i]));
        ad.w02[i] = kb_mul(ctx.mds[0][i], kb_mul(modeb_v2_cache[i], modeb_v2_cache[i]));
    }
    int dim_a = support_affine(&ctx, rows, u_tgt, 2, J0, 6, ad.part, ad.basis);
    assert(dim_a == 4);

    size_t deg_y_exp = 81;
    size_t deg_res_exp = 6561;
    for (int i = 1; i < rp; i++) { deg_y_exp *= 3; deg_res_exp *= 3; }
    size_t Ny = next_pow2(deg_y_exp + 2);
    size_t Nx = next_pow2(deg_res_exp + 2);

    for (uint32_t cf = 0; cf < 16 && !res.solved; cf++) {
        ad.c_fix = cf;
        uint32_t xa = 0, ya = 0, za = 0;
        if (!solve_3var_nested_res(eval_modeb_a, &ad, 8, 16, 128, &xa, &ya, &za)) continue;
        res.attempts++;
        uint32_t a[16], a3[16], s2_const[16];
        for (int i = 0; i < 16; i++) {
            uint32_t val = kb_add(ad.part[i], kb_mul(ad.c_fix, ad.basis[3][i]));
            val = kb_add(val, kb_mul(xa, ad.basis[0][i]));
            val = kb_add(val, kb_mul(ya, ad.basis[1][i]));
            val = kb_add(val, kb_mul(za, ad.basis[2][i]));
            a[i] = val;
            a3[i] = kb_cube(val);
        }
        poseidon_mds_mul_R(ctx.mds_R, a3, s2_const);

        affine_tail_t T; T.ctx = &ctx; T.start_round = 2;
        memcpy(T.base, s2_const, sizeof(T.base));
        memcpy(T.dir1, modeb_v1_cache, sizeof(T.dir1));
        memcpy(T.dir2, modeb_v2_cache, sizeof(T.dir2));

        uint32_t tau1 = 0, tau2 = 0; size_t dy = 0, dr = 0;
        if (solve_2var_resultant(eval_affine_tail_2, &T, Ny, Nx, &tau1, &tau2, &dy, &dr)) {
            uint32_t t1 = kb_cbrt(tau1), t2 = kb_cbrt(tau2);
            uint32_t s1[16], u[16], x[16];
            for (int i = 0; i < 16; i++)
                s1[i] = kb_sub(kb_add(kb_add(kb_mul(t1, modeb_d1_cache[i]),
                                             kb_mul(t2, modeb_d2_cache[i])), a[i]), ctx.rc[1][i]);
            for (int r = 0; r < 16; r++) {
                uint32_t s = 0;
                for (int c = 0; c < 16; c++) s = kb_add(s, kb_mul(ctx.mds_inv[r][c], s1[c]));
                u[r] = s; x[r] = kb_sub(kb_cbrt(u[r]), ctx.rc[0][r]);
            }
            res.deg_inner = dy; res.deg_uni = dr;
            if (zerotest_verify(&ctx, x, NULL, NULL, NULL)) {
                memcpy(res.witness, x, sizeof(x)); res.solved = 1; break;
            }
        } else {
            res.deg_inner = dy; res.deg_uni = dr;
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
    kb_ntt_init(22); /* Supports NTT up to size 2^22 = 4,194,304! */
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <self-test | cico1 RF RP | zerotest RF RP | ladder OUT.json>\n", argv[0]);
        return 1;
    }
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
        printf("SELF_TEST_ALL_FROZEN_VECTORS_PASS=1\n");
        return 0;
    }
    if (strcmp(argv[1], "cico1") == 0 && argc == 4) {
        int rf = atoi(argv[2]), rp = atoi(argv[3]);
        attack_result_t r;
        if (rf == 2) r = attack_rf2_cico1(rp);
        else if (rf == 4) r = attack_rf4_cico1(rp);
        else if (rf == 6) r = attack_rf6_cico1(rp);
        else { fprintf(stderr, "Unsupported RF=%d\n", rf); return 1; }
        print_result_line(&r);
        return r.solved ? 0 : 2;
    }
    if (strcmp(argv[1], "zerotest") == 0 && argc == 4) {
        int rf = atoi(argv[2]), rp = atoi(argv[3]);
        attack_result_t r;
        if (rf == 2) r = attack_rf2_zerotest(rp);
        else if (rf == 4) r = attack_rf4_zerotest(rp);
        else if (rf == 6) r = attack_rf6_zerotest(rp);
        else { fprintf(stderr, "Unsupported RF=%d\n", rf); return 1; }
        print_result_line(&r);
        return r.solved ? 0 : 2;
    }
    if (strcmp(argv[1], "ladder") == 0 && argc == 3) {
        FILE *fp = fopen(argv[2], "w");
        assert(fp != NULL);
        fprintf(fp, "{\n  \"prime\": %u,\n  \"width\": 16,\n  \"alpha\": 3,\n  \"threads\": %d,\n  \"results\": [\n",
                KB_P, omp_get_max_threads());
        int first = 1;
        /* --- CICO-1 Ladder --- */
        int rf2_c1[] = { 0, 7, 14, 15, 16, 18, 20, 22, 24, 25 };
        for (size_t i = 0; i < sizeof(rf2_c1)/sizeof(rf2_c1[0]); i++) {
            attack_result_t r = attack_rf2_cico1(rf2_c1[i]);
            print_result_line(&r); write_result_json(fp, &r, first); first = 0; fflush(fp);
        }
        int rf4_c1[] = { 0, 3, 4, 6, 8, 10, 12, 13 };
        for (size_t i = 0; i < sizeof(rf4_c1)/sizeof(rf4_c1[0]); i++) {
            attack_result_t r = attack_rf4_cico1(rf4_c1[i]);
            print_result_line(&r); write_result_json(fp, &r, first); first = 0; fflush(fp);
        }
        int rf6_c1[] = { 0, 1, 2, 4, 6, 8, 9, 10 };
        for (size_t i = 0; i < sizeof(rf6_c1)/sizeof(rf6_c1[0]); i++) {
            attack_result_t r = attack_rf6_cico1(rf6_c1[i]);
            print_result_line(&r); write_result_json(fp, &r, first); first = 0; fflush(fp);
        }
        /* --- Official Zero-Test Ladder --- */
        int rf2_zt[] = { 0, 6, 12, 13, 14, 15, 16, 17, 18, 19 };
        for (size_t i = 0; i < sizeof(rf2_zt)/sizeof(rf2_zt[0]); i++) {
            attack_result_t r = attack_rf2_zerotest(rf2_zt[i]);
            print_result_line(&r); write_result_json(fp, &r, first); first = 0; fflush(fp);
        }
        int rf4_zt[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8 };
        for (size_t i = 0; i < sizeof(rf4_zt)/sizeof(rf4_zt[0]); i++) {
            attack_result_t r = attack_rf4_zerotest(rf4_zt[i]);
            print_result_line(&r); write_result_json(fp, &r, first); first = 0; fflush(fp);
        }
        int rf6_zt[] = { 0, 1, 2, 3 };
        for (size_t i = 0; i < sizeof(rf6_zt)/sizeof(rf6_zt[0]); i++) {
            attack_result_t r = attack_rf6_zerotest(rf6_zt[i]);
            print_result_line(&r); write_result_json(fp, &r, first); first = 0; fflush(fp);
        }
        fprintf(fp, "\n  ]\n}\n");
        fclose(fp);
        printf("LADDER_COMPLETE -> %s\n", argv[2]);
        return 0;
    }
    fprintf(stderr, "Unknown command: %s\n", argv[1]);
    return 1;
}
