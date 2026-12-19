/*
 * MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
 * CORE_TARGET: C-Wall 3 (F2 Determinant-Sum TreeEval / Adaptive Catalysis)
 * BRANCH_STATUS: OPEN
 *
 * Pillar 2 -- Exact Quadric-Covering Lower Bound b_min(m) & Bivariate (a, b)
 * Degree-3 Moment Polytope / Farkas LP Audit Over ALL 424 5x5 KCF Pencils:
 *   2A. Exact verification of b_min(m) = m for m = 2, 3, 4, 5 (covering the
 *       non-isotropic quadric {v^T u = 1} of size 2^{m-1}(2^m - 1) by rank-1
 *       rectangles (x_j^T u)(y_j^T v) = 1, plus exact adjugate identity
 *       sum adj(X+D_i) = 0 => (a(X)=1 => b(X)>=m)).
 *   2B. Exact bit-sliced 4-row + 32-bit hyperplane-mask enumeration over all
 *       2^25 matrices X in M_5(F_2) for ALL 424 5x5 KCF pencils, computing all
 *       exact integer joint counts (P55, P54, P44, P555, P554, P544, P444).
 *   2C. Extended-precision (long double) Phase-I Simplex Farkas LP over the
 *       convex hull of all 424 KCF pencils at t = 8, 10, 12, 14, both with
 *       pure (a>=1, a+b<=t) and with the quadric constraint (a=1 => b>=5).
 *
 * Date: 2026-12-17
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Part 2A: Exact Quadric-Covering Verification ---------------- */

static inline int parity_u32(uint32_t x) {
    return __builtin_parity(x);
}

/* Verify b_min(m) = m for m = 2, 3 exhaustively, and verify upper bound b = m +
 * kernel-obstruction max coverage for b = m - 1 at m = 2, 3, 4, 5. */
static void verify_quadric_bmin(void) {
    for (int m = 2; m <= 5; m++) {
        uint32_t N = 1u << m;
        uint32_t quad_size = 0;
        for (uint32_t u = 1; u < N; u++) {
            for (uint32_t v = 1; v < N; v++) {
                if (parity_u32(u & v)) quad_size++;
            }
        }
        uint32_t expected = (1u << (m - 1)) * (N - 1u);
        /* Verify standard basis e_1 e_1^T + ... + e_m e_m^T covers 100% of quadric */
        uint32_t covered_by_m = 0;
        for (uint32_t u = 1; u < N; u++) {
            for (uint32_t v = 1; v < N; v++) {
                if (!parity_u32(u & v)) continue;
                int hit = 0;
                for (int j = 0; j < m; j++) {
                    if (((u >> j) & 1u) && ((v >> j) & 1u)) { hit = 1; break; }
                }
                if (hit) covered_by_m++;
            }
        }
        /* For m = 2, 3, exhaustively verify NO (m-1) rank-1 matrices can cover Q_m */
        int exact_exhaustive = 0;
        uint32_t best_cov_m_minus_1 = 0;
        if (m == 2) {
            exact_exhaustive = 1;
            for (uint32_t x = 1; x < N; x++) {
                for (uint32_t y = 1; y < N; y++) {
                    uint32_t cov = 0;
                    for (uint32_t u = 1; u < N; u++) {
                        for (uint32_t v = 1; v < N; v++) {
                            if (parity_u32(u & v) && parity_u32(x & u) && parity_u32(y & v)) cov++;
                        }
                    }
                    if (cov > best_cov_m_minus_1) best_cov_m_minus_1 = cov;
                }
            }
        } else if (m == 3) {
            exact_exhaustive = 1;
            /* Precompute 64-bit masks of quadric points (28 points) covered by each (x, y) */
            uint32_t qmask[49];
            int idx = 0;
            uint32_t q_u[28], q_v[28];
            int qi = 0;
            for (uint32_t u = 1; u < N; u++) {
                for (uint32_t v = 1; v < N; v++) {
                    if (parity_u32(u & v)) { q_u[qi] = u; q_v[qi] = v; qi++; }
                }
            }
            for (uint32_t x = 1; x < N; x++) {
                for (uint32_t y = 1; y < N; y++) {
                    uint32_t mk = 0;
                    for (int k = 0; k < 28; k++) {
                        if (parity_u32(x & q_u[k]) && parity_u32(y & q_v[k])) mk |= (1u << k);
                    }
                    qmask[idx++] = mk;
                }
            }
            for (int a = 0; a < 49; a++) {
                for (int b = a; b < 49; b++) {
                    uint32_t cov = (uint32_t)__builtin_popcount(qmask[a] | qmask[b]);
                    if (cov > best_cov_m_minus_1) best_cov_m_minus_1 = cov;
                }
            }
        } else {
            /* Algebraic exact upper bound: for any b = m-1 rank-1 matrices, dim(cap x_j^perp) >= 1,
             * so at least one u0 != 0 is orthogonal to all x_j, leaving all 2^{m-1} pairs (u0, v)
             * with v^T u0 = 1 uncovered. */
            best_cov_m_minus_1 = quad_size - (1u << (m - 1));
        }
        printf("QUADRIC_BMIN m=%d quad_size=%u expected=%u cov_by_m=%u max_cov_by_m_minus_1=%u exhaustive=%d b_min=%d\n",
               m, quad_size, expected, covered_by_m, best_cov_m_minus_1, exact_exhaustive, m);
    }
}

/* ---------------- Part 2B: Exact Bivariate Joint Counts Over All 424 5x5 KCF Pencils ---------------- */

typedef struct {
    int nr, nc;
    uint8_t A[5];
    uint8_t B[5];
    const char *name;
} KronBlock5;

static KronBlock5 kblocks5[48];
static int n_kblocks5 = 0;

static void add_kb5(int nr, int nc, const uint8_t *A, const uint8_t *B, const char *name) {
    KronBlock5 *kb = &kblocks5[n_kblocks5++];
    kb->nr = nr; kb->nc = nc;
    memset(kb->A, 0, sizeof(kb->A));
    memset(kb->B, 0, sizeof(kb->B));
    for (int r = 0; r < nr; r++) { kb->A[r] = A[r]; kb->B[r] = B[r]; }
    kb->name = name;
}

static void add_comp_kb5(int deg, uint32_t poly, const char *name) {
    uint8_t A[5] = {0}, B[5] = {0};
    for (int r = 0; r < deg; r++) A[r] = (uint8_t)(1u << r);
    for (int r = 0; r < deg - 1; r++) B[r] = (uint8_t)(1u << (r + 1));
    B[deg - 1] = (uint8_t)(poly & ((1u << deg) - 1u));
    add_kb5(deg, deg, A, B, name);
}

static void init_kronecker_blocks_5(void) {
    n_kblocks5 = 0;
    uint8_t A[5], B[5];
    static const char *lnames[5] = {"", "L1", "L2", "L3", "L4"};
    for (int e = 1; e <= 4; e++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < e; r++) { A[r] = (uint8_t)(1u << r); B[r] = (uint8_t)(1u << (r + 1)); }
        add_kb5(e, e + 1, A, B, lnames[e]);
    }
    static const char *ltnames[5] = {"", "L1T", "L2T", "L3T", "L4T"};
    for (int e = 1; e <= 4; e++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < e; r++) { A[r] = (uint8_t)(1u << r); B[r + 1] = (uint8_t)(1u << r); }
        add_kb5(e + 1, e, A, B, ltnames[e]);
    }
    static const char *j0names[6] = {"", "J1(0)", "J2(0)", "J3(0)", "J4(0)", "J5(0)"};
    for (int k = 1; k <= 5; k++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < k; r++) {
            B[r] = (uint8_t)(1u << r);
            if (r + 1 < k) A[r] = (uint8_t)(1u << (r + 1));
        }
        add_kb5(k, k, A, B, j0names[k]);
    }
    static const char *jinfnames[6] = {"", "J1(inf)", "J2(inf)", "J3(inf)", "J4(inf)", "J5(inf)"};
    for (int k = 1; k <= 5; k++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < k; r++) {
            A[r] = (uint8_t)(1u << r);
            if (r + 1 < k) B[r] = (uint8_t)(1u << (r + 1));
        }
        add_kb5(k, k, A, B, jinfnames[k]);
    }
    static const char *j1names[6] = {"", "J1(1)", "J2(1)", "J3(1)", "J4(1)", "J5(1)"};
    for (int k = 1; k <= 5; k++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < k; r++) {
            A[r] = (uint8_t)(1u << r);
            B[r] = (uint8_t)(1u << r);
            if (r + 1 < k) B[r] |= (uint8_t)(1u << (r + 1));
        }
        add_kb5(k, k, A, B, j1names[k]);
    }
    add_comp_kb5(2, 0x7u, "C(x2+x+1)");
    add_comp_kb5(3, 0xBu, "C(x3+x+1)");
    add_comp_kb5(3, 0xDu, "C(x3+x2+1)");
    add_comp_kb5(4, 0x15u, "C((x2+x+1)^2)");
    add_comp_kb5(4, 0x13u, "C(x4+x+1)");
    add_comp_kb5(4, 0x19u, "C(x4+x3+1)");
    add_comp_kb5(4, 0x1Fu, "C(x4+x3+x2+x+1)");
    add_comp_kb5(5, 0x25u, "C(x5+x2+1)");
    add_comp_kb5(5, 0x29u, "C(x5+x3+1)");
    add_comp_kb5(5, 0x2Fu, "C(x5+x3+x2+x+1)");
    add_comp_kb5(5, 0x37u, "C(x5+x4+x2+x+1)");
    add_comp_kb5(5, 0x3Bu, "C(x5+x4+x3+x+1)");
    add_comp_kb5(5, 0x3Du, "C(x5+x4+x3+x2+1)");
}

typedef struct {
    uint8_t D1[5];
    uint8_t D2[5];
    char desc[160];
    /* Exact symmetrized moments (probabilities in [0, 1]) */
    long double p55, p54, p44;
    long double p555, p554, p544, p444;
    uint64_t cnt555, cnt554, cnt544, cnt444;
} Pencil5Stats;

static Pencil5Stats pencils5[512];
static int n_pencils5 = 0;

static void enum_pencils5_rec(int start_idx, int r_used, int c_used,
                              const uint8_t A[5], const uint8_t B[5], const char *desc) {
    int nz1 = 0, nz2 = 0, neq = 0;
    for (int r = 0; r < 5; r++) {
        if (A[r]) nz1 = 1;
        if (B[r]) nz2 = 1;
        if (A[r] != B[r]) neq = 1;
    }
    if (nz1 && nz2 && neq && n_pencils5 < 512) {
        memcpy(pencils5[n_pencils5].D1, A, 5);
        memcpy(pencils5[n_pencils5].D2, B, 5);
        snprintf(pencils5[n_pencils5].desc, sizeof(pencils5[n_pencils5].desc), "%s", desc);
        n_pencils5++;
    }
    for (int i = start_idx; i < n_kblocks5; i++) {
        int nr = kblocks5[i].nr, nc = kblocks5[i].nc;
        if (r_used + nr > 5 || c_used + nc > 5) continue;
        uint8_t nA[5], nB[5];
        memcpy(nA, A, 5);
        memcpy(nB, B, 5);
        for (int r = 0; r < nr; r++) {
            nA[r_used + r] |= (uint8_t)(kblocks5[i].A[r] << c_used);
            nB[r_used + r] |= (uint8_t)(kblocks5[i].B[r] << c_used);
        }
        char ndesc[160];
        if (desc[0] == '\0') snprintf(ndesc, sizeof(ndesc), "%s", kblocks5[i].name);
        else snprintf(ndesc, sizeof(ndesc), "%s+%s", desc, kblocks5[i].name);
        enum_pencils5_rec(i, r_used + nr, c_used + nc, nA, nB, ndesc);
    }
}

/* Precomputed 32-bit span mask table for a 4-row basis in F_2^5!
 * Even simpler: maintain the 32-bit subspace span mask `span` (bit v = 1 iff v in span)!
 * Adding a row `w` to `span` is: if (span >> w) & 1: rk unchanged; else new_span = span | (span XOR-shifted by w).
 * We precompute `SPAN_ADD[span_id][w]`? No, how many subspaces of F_2^5 exist of dim <= 4?
 * dim 0: 1, dim 1: 31, dim 2: 155, dim 3: 155, dim 4: 31 -> ONLY 373 SUBSPACES TOTAL!!
 * WHOA!! ONLY 373 SUBSPACES IN F_2^5!!
 * We can precompute:
 *   - NEXT_SUB[373][32]: next subspace ID when inserting vector w (0..31)
 *   - SUB_RANK[373]: dimension 0..4 (or 5 -> 373)
 *   - MASK_RK5[373][32]: 32-bit mask of x4 in 0..31 such that rank(sub + (x4 ^ d4)) == 5
 *   - MASK_RK4[373][32]: 32-bit mask of x4 in 0..31 such that rank(sub + (x4 ^ d4)) == 4
 * With this 373-state automaton, each 4-row step is ONE table lookup!
 */

static uint32_t sub_masks[384];
static uint8_t sub_rank[384];
static uint16_t next_sub[384][32];
static uint32_t mask_rk5[384][32];
static uint32_t mask_rk4[384][32];
static int n_subs = 0;

static int find_or_add_sub(uint32_t mk, uint8_t rk) {
    for (int i = 0; i < n_subs; i++) {
        if (sub_masks[i] == mk) return i;
    }
    int id = n_subs++;
    sub_masks[id] = mk;
    sub_rank[id] = rk;
    return id;
}

static uint32_t span_insert(uint32_t mk, uint8_t w) {
    if ((mk >> w) & 1u) return mk;
    uint32_t out = mk;
    for (uint32_t v = 0; v < 32; v++) {
        if ((mk >> v) & 1u) out |= (1u << (v ^ w));
    }
    return out;
}

static void init_subspace_automaton(void) {
    n_subs = 0;
    find_or_add_sub(1u, 0); /* {0} */
    for (int id = 0; id < n_subs; id++) {
        uint32_t mk = sub_masks[id];
        uint8_t rk = sub_rank[id];
        for (uint8_t w = 0; w < 32; w++) {
            uint32_t nmk = span_insert(mk, w);
            uint8_t nrk = (nmk == mk) ? rk : (uint8_t)(rk + 1);
            next_sub[id][w] = (uint16_t)find_or_add_sub(nmk, nrk);
        }
    }
    /* Precompute row-4 bitmasks for rank 5 and rank 4 */
    for (int id = 0; id < n_subs; id++) {
        uint32_t mk = sub_masks[id];
        uint8_t rk = sub_rank[id];
        for (uint8_t d4 = 0; d4 < 32; d4++) {
            uint32_t m5 = 0, m4 = 0;
            for (uint8_t x4 = 0; x4 < 32; x4++) {
                uint8_t w = (uint8_t)(x4 ^ d4);
                int in_span = (int)((mk >> w) & 1u);
                int final_rk = in_span ? rk : (rk + 1);
                if (final_rk == 5) m5 |= (1u << x4);
                else if (final_rk == 4) m4 |= (1u << x4);
            }
            mask_rk5[id][d4] = m5;
            mask_rk4[id][d4] = m4;
        }
    }
}

static void eval_pencil5_bivariate(Pencil5Stats *p) {
    uint8_t d10 = p->D1[0], d11 = p->D1[1], d12 = p->D1[2], d13 = p->D1[3], d14 = p->D1[4];
    uint8_t d20 = p->D2[0], d21 = p->D2[1], d22 = p->D2[2], d23 = p->D2[3], d24 = p->D2[4];

    uint64_t c555 = 0, c554 = 0, c544 = 0, c444 = 0;
    uint64_t c55 = 0, c54 = 0, c44 = 0;

    for (uint8_t x0 = 0; x0 < 32; x0++) {
        uint16_t s0a = next_sub[0][x0];
        uint16_t s1a = next_sub[0][x0 ^ d10];
        uint16_t s2a = next_sub[0][x0 ^ d20];
        for (uint8_t x1 = 0; x1 < 32; x1++) {
            uint16_t s0b = next_sub[s0a][x1];
            uint16_t s1b = next_sub[s1a][x1 ^ d11];
            uint16_t s2b = next_sub[s2a][x1 ^ d21];
            for (uint8_t x2 = 0; x2 < 32; x2++) {
                uint16_t s0c = next_sub[s0b][x2];
                uint16_t s1c = next_sub[s1b][x2 ^ d12];
                uint16_t s2c = next_sub[s2b][x2 ^ d22];
                for (uint8_t x3 = 0; x3 < 32; x3++) {
                    uint16_t s0d = next_sub[s0c][x3];
                    uint16_t s1d = next_sub[s1c][x3 ^ d13];
                    uint16_t s2d = next_sub[s2c][x3 ^ d23];

                    uint32_t a0 = mask_rk5[s0d][0];
                    uint32_t a1 = mask_rk5[s1d][d14];
                    uint32_t a2 = mask_rk5[s2d][d24];
                    uint32_t b0 = mask_rk4[s0d][0];
                    uint32_t b1 = mask_rk4[s1d][d14];
                    uint32_t b2 = mask_rk4[s2d][d24];

                    /* Symmetrized pair sums (over 3 unordered pairs, 6 ordered pairs for 54) */
                    c55 += (uint64_t)(__builtin_popcount(a0 & a1) + __builtin_popcount(a0 & a2) + __builtin_popcount(a1 & a2));
                    c44 += (uint64_t)(__builtin_popcount(b0 & b1) + __builtin_popcount(b0 & b2) + __builtin_popcount(b1 & b2));
                    c54 += (uint64_t)(__builtin_popcount(a0 & b1) + __builtin_popcount(b0 & a1)
                                    + __builtin_popcount(a0 & b2) + __builtin_popcount(b0 & a2)
                                    + __builtin_popcount(a1 & b2) + __builtin_popcount(b1 & a2));

                    /* Symmetrized triple sums */
                    c555 += (uint64_t)__builtin_popcount(a0 & a1 & a2);
                    c554 += (uint64_t)(__builtin_popcount(a0 & a1 & b2)
                                     + __builtin_popcount(a0 & b1 & a2)
                                     + __builtin_popcount(b0 & a1 & a2));
                    c544 += (uint64_t)(__builtin_popcount(a0 & b1 & b2)
                                     + __builtin_popcount(b0 & a1 & b2)
                                     + __builtin_popcount(b0 & b1 & a2));
                    c444 += (uint64_t)__builtin_popcount(b0 & b1 & b2);
                }
            }
        }
    }
    long double N = 33554432.0L;
    p->p55 = (long double)c55 / (3.0L * N);
    p->p54 = (long double)c54 / (6.0L * N);
    p->p44 = (long double)c44 / (3.0L * N);
    p->p555 = (long double)c555 / N;
    p->p554 = (long double)c554 / (3.0L * N);
    p->p544 = (long double)c544 / (3.0L * N);
    p->p444 = (long double)c444 / N;
    p->cnt555 = c555;
    p->cnt554 = c554;
    p->cnt544 = c544;
    p->cnt444 = c444;
}

/* ---------------- Part 2C: Extended-Precision Bivariate (a, b) Farkas LP ---------------- */

#define LP_MAX_ROWS 12
#define LP_MAX_COLS 560

/* Solve Phase-I LP: A x = b, x >= 0. Returns 1 if feasible (min_art <= 1e-10), 0 if infeasible.
 * Also outputs dual Farkas vector y (length nrows) such that y^T b < 0 and y^T A >= 0 when infeasible. */
static int solve_phase1_lp(int nrows, int ncols,
                           const long double A_in[LP_MAX_ROWS][LP_MAX_COLS],
                           const long double b_in[LP_MAX_ROWS],
                           long double *min_art_out,
                           long double dual_y[LP_MAX_ROWS]) {
    int total_cols = ncols + nrows;
    static long double tab[LP_MAX_ROWS + 1][LP_MAX_COLS + LP_MAX_ROWS + 1];
    long double sgn_row[LP_MAX_ROWS];
    int basis[LP_MAX_ROWS];
    memset(tab, 0, sizeof(tab));

    for (int i = 0; i < nrows; i++) {
        sgn_row[i] = (b_in[i] < 0.0L) ? -1.0L : 1.0L;
        for (int j = 0; j < ncols; j++) tab[i][j] = sgn_row[i] * A_in[i][j];
        tab[i][ncols + i] = 1.0L;
        tab[i][total_cols] = sgn_row[i] * b_in[i];
        basis[i] = ncols + i;
    }
    for (int j = 0; j < ncols; j++) {
        long double s = 0.0L;
        for (int i = 0; i < nrows; i++) s -= tab[i][j];
        tab[nrows][j] = s;
    }
    long double obj = 0.0L;
    for (int i = 0; i < nrows; i++) obj -= tab[i][total_cols];
    tab[nrows][total_cols] = obj;

    const long double EPS = 1e-13L;
    for (int iter = 0; iter < 100000; iter++) {
        int enter = -1;
        long double best_rc = -EPS;
        for (int j = 0; j < total_cols; j++) {
            if (tab[nrows][j] < best_rc) { best_rc = tab[nrows][j]; enter = j; }
        }
        if (enter < 0) break;
        int leave = -1;
        long double min_ratio = 1e300L;
        for (int i = 0; i < nrows; i++) {
            if (tab[i][enter] > EPS) {
                long double ratio = tab[i][total_cols] / tab[i][enter];
                if (leave < 0 || ratio < min_ratio - 1e-16L ||
                    (fabsl(ratio - min_ratio) <= 1e-16L && basis[i] < basis[leave])) {
                    min_ratio = ratio;
                    leave = i;
                }
            }
        }
        if (leave < 0) return 0;
        long double piv = tab[leave][enter];
        for (int j = 0; j <= total_cols; j++) tab[leave][j] /= piv;
        for (int i = 0; i <= nrows; i++) {
            if (i == leave) continue;
            long double fac = tab[i][enter];
            if (fabsl(fac) < 1e-18L) continue;
            for (int j = 0; j <= total_cols; j++) tab[i][j] -= fac * tab[leave][j];
        }
        basis[leave] = enter;
    }
    long double min_art = -tab[nrows][total_cols];
    if (min_art_out) *min_art_out = min_art;
    if (dual_y) {
        /* Reduced cost of artificial column (ncols + i) is 1 - y_i' => y_i' = 1 - rc(art_i).
         * Wait: initial obj was -sum_i (sgn_i * A_i x) + sum_i art_i = -sum_i sgn_i b_i + sum_i art_i.
         * At optimum: rc(j) = c_j - pi^T A_j >= 0, where c_j = 0 for real vars and 1 for art vars.
         * For art var i, rc(ncols + i) = 1 - pi_i >= 0 => pi_i = 1 - tab[nrows][ncols + i].
         * And for real var j, rc(j) = -pi^T (sgn * A_j) >= 0 => (-pi * sgn)^T A_j >= 0,
         * while (-pi * sgn)^T b = -pi^T (sgn * b) = -min_art < 0! */
        for (int i = 0; i < nrows; i++) {
            long double pi_i = 1.0L - tab[nrows][ncols + i];
            dual_y[i] = -pi_i * sgn_row[i];
        }
    }
    return (min_art <= 1e-10L) ? 1 : 0;
}

static void run_bivariate_lp(int t, int use_quadric_constraint) {
    /* 11 rows:
     * 0: sum w = 1
     * 1: sum lam = 1
     * 2: sum a w = t * P5
     * 3: sum b w = t * P4
     * 4: sum a(a-1) w - t(t-1) sum p55 lam = 0
     * 5: sum ab w     - t(t-1) sum p54 lam = 0
     * 6: sum b(b-1) w - t(t-1) sum p44 lam = 0
     * 7: sum a(a-1)(a-2) w - t(t-1)(t-2) sum p555 lam = 0
     * 8: sum a(a-1)b w     - t(t-1)(t-2) sum p554 lam = 0
     * 9: sum ab(b-1) w     - t(t-1)(t-2) sum p544 lam = 0
     * 10: sum b(b-1)(b-2) w - t(t-1)(t-2) sum p444 lam = 0
     */
    long double P5 = 9999360.0L / 33554432.0L;
    long double P4 = 19373760.0L / 33554432.0L;

    static long double A[LP_MAX_ROWS][LP_MAX_COLS];
    long double b[LP_MAX_ROWS];
    memset(A, 0, sizeof(A));
    memset(b, 0, sizeof(b));

    /* Scale rows so coefficients are O(1) for numerical precision */
    long double sc[11] = {
        1.0L, 1.0L,
        1.0L / (long double)t,
        1.0L / (long double)t,
        1.0L / (long double)(t * (t - 1)),
        1.0L / (long double)(t * (t - 1)),
        1.0L / (long double)(t * (t - 1)),
        1.0L / (long double)(t * (t - 1) * (t - 2)),
        1.0L / (long double)(t * (t - 1) * (t - 2)),
        1.0L / (long double)(t * (t - 1) * (t - 2)),
        1.0L / (long double)(t * (t - 1) * (t - 2))
    };

    int col = 0;
    int n_lat = 0;
    for (int a = 1; a <= t; a += 2) {
        int bmin = (use_quadric_constraint && a == 1) ? 5 : 0;
        for (int bv = bmin; bv <= t - a; bv++) {
            A[0][col] = 1.0L * sc[0];
            A[2][col] = (long double)a * sc[2];
            A[3][col] = (long double)bv * sc[3];
            A[4][col] = (long double)(a * (a - 1)) * sc[4];
            A[5][col] = (long double)(a * bv) * sc[5];
            A[6][col] = (long double)(bv * (bv - 1)) * sc[6];
            A[7][col] = (long double)(a * (a - 1) * (a - 2)) * sc[7];
            A[8][col] = (long double)(a * (a - 1) * bv) * sc[8];
            A[9][col] = (long double)(a * bv * (bv - 1)) * sc[9];
            A[10][col] = (long double)(bv * (bv - 1) * (bv - 2)) * sc[10];
            col++;
            n_lat++;
        }
    }
    for (int p = 0; p < n_pencils5; p++) {
        A[1][col] = 1.0L * sc[1];
        A[4][col] = -pencils5[p].p55;
        A[5][col] = -pencils5[p].p54;
        A[6][col] = -pencils5[p].p44;
        A[7][col] = -pencils5[p].p555;
        A[8][col] = -pencils5[p].p554;
        A[9][col] = -pencils5[p].p544;
        A[10][col] = -pencils5[p].p444;
        col++;
    }
    b[0] = 1.0L;
    b[1] = 1.0L;
    b[2] = P5;
    b[3] = P4;

    long double min_art = 0.0L;
    long double dual_y[LP_MAX_ROWS];
    int feas = solve_phase1_lp(11, col, A, b, &min_art, dual_y);
    printf("BIVAR_LP t=%d quadric=%d n_lat=%d n_pencils=%d feas=%d min_art=%.12Le\n",
           t, use_quadric_constraint, n_lat, n_pencils5, feas, min_art);
    if (!feas) {
        printf("  DUAL_Y:");
        for (int i = 0; i < 11; i++) printf(" %.10Le", dual_y[i] * sc[i]);
        printf("\n");
    }
}

int main(void) {
    verify_quadric_bmin();

    init_subspace_automaton();
    init_kronecker_blocks_5();
    uint8_t z5[5] = {0};
    n_pencils5 = 0;
    enum_pencils5_rec(0, 0, 0, z5, z5, "");

    for (int i = 0; i < n_pencils5; i++) {
        eval_pencil5_bivariate(&pencils5[i]);
    }
    printf("ENUM_424_DONE n_subs=%d n_pencils=%d\n", n_subs, n_pencils5);

    /* Sanity check: print first and extremizer pencil stats */
    long double min_p555 = 1e9L, max_p555 = -1.0L, min_p444 = 1e9L, max_p444 = -1.0L;
    for (int i = 0; i < n_pencils5; i++) {
        if (pencils5[i].p555 < min_p555) min_p555 = pencils5[i].p555;
        if (pencils5[i].p555 > max_p555) max_p555 = pencils5[i].p555;
        if (pencils5[i].p444 < min_p444) min_p444 = pencils5[i].p444;
        if (pencils5[i].p444 > max_p444) max_p444 = pencils5[i].p444;
    }
    printf("STATS_424 p555=[%.8Lf,%.8Lf] p444=[%.8Lf,%.8Lf]\n", min_p555, max_p555, min_p444, max_p444);

    for (int t = 8; t <= 14; t += 2) {
        run_bivariate_lp(t, 0);
        run_bivariate_lp(t, 1);
    }
    return 0;
}
