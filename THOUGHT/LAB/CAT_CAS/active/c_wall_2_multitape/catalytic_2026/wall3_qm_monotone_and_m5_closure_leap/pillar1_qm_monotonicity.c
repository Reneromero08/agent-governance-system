/*
 * MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
 * CORE_TARGET: C-Wall 3 (F2 Determinant-Sum TreeEval / Adaptive Catalysis)
 * BRANCH_STATUS: OPEN
 *
 * Pillar 1 -- Finite-m Monotonicity q_m(D1, D2) <= q_inf and Conditional Rank
 * Monotonicity f_{D1, D2}(k) Audit Across m = 2, 3, 4, 5, 6, 7:
 *   1A. Exhaustive KCF enumeration at m = 2, 3, 4 (all pencils, exact f(k) for
 *       every k = 0..min(R,C), exact q_m vs q_inf).
 *   1B. Exact f(k) audit on m = 5 KCF pencils (all RC <= 16 exact + key full-rank
 *       irreducible companion and C(x^2+x+1) block pencils exact over all 2^25).
 *   1C. High-precision GL_m Monte Carlo audit at m = 6, 7 on adversarial
 *       high-rank, irreducible companion, C(x^2+x+1)-block, and singular
 *       Kronecker pencils.
 *
 * Date: 2026-12-17
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static long double rho_ld(int r) {
    long double p = 1.0L;
    for (int j = 1; j <= r; j++) p *= (1.0L - ldexpl(1.0L, -j));
    return p;
}

static int mat_rank_u16(const uint16_t *rows_in, int nrows, int ncols) {
    uint16_t r[16];
    for (int i = 0; i < nrows; i++) r[i] = rows_in[i];
    int rk = 0;
    for (int c = 0; c < ncols && rk < nrows; c++) {
        int piv = -1;
        for (int i = rk; i < nrows; i++) {
            if ((r[i] >> c) & 1u) { piv = i; break; }
        }
        if (piv < 0) continue;
        uint16_t tmp = r[rk]; r[rk] = r[piv]; r[piv] = tmp;
        for (int i = rk + 1; i < nrows; i++) {
            if ((r[i] >> c) & 1u) r[i] ^= r[rk];
        }
        rk++;
    }
    return rk;
}

static void get_invariants(const uint16_t *D1, const uint16_t *D2, int m,
                           int *r1, int *r2, int *r3, int *R, int *C) {
    uint16_t D3[16], stack_r[32], stack_c[32];
    for (int i = 0; i < m; i++) D3[i] = (uint16_t)(D1[i] ^ D2[i]);
    *r1 = mat_rank_u16(D1, m, m);
    *r2 = mat_rank_u16(D2, m, m);
    *r3 = mat_rank_u16(D3, m, m);
    /* C = dim(row(D1) + row(D2)) */
    for (int i = 0; i < m; i++) {
        stack_r[i] = D1[i];
        stack_r[m + i] = D2[i];
    }
    *C = mat_rank_u16(stack_r, 2 * m, m);
    /* R = dim(col(D1) + col(D2)) = row rank of [D1^T; D2^T] */
    memset(stack_c, 0, sizeof(stack_c));
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) {
            if ((D1[i] >> j) & 1u) stack_c[j] |= (uint16_t)(1u << i);
            if ((D2[i] >> j) & 1u) stack_c[m + j] |= (uint16_t)(1u << i);
        }
    }
    *R = mat_rank_u16(stack_c, 2 * m, m);
}

/* Compact (D1, D2) to its R x C support block (assuming KCF blocks live in top-left R x C) */
static void get_rc_support(const uint16_t *D1, const uint16_t *D2, int m, int *R_out, int *C_out) {
    int max_r = 0, max_c = 0;
    for (int i = 0; i < m; i++) {
        uint16_t u = (uint16_t)(D1[i] | D2[i]);
        if (u) {
            max_r = i + 1;
            for (int j = 0; j < m; j++) {
                if ((u >> j) & 1u && j + 1 > max_c) max_c = j + 1;
            }
        }
    }
    *R_out = max_r;
    *C_out = max_c;
}

/* Compute exact f_{D1,D2}(k) for k = 0..min(R,C) by exhaustive enumeration over A in M_{C x R}(F_2).
 * Event E(A): det(I_R + B1 * A) = 1 AND det(I_R + B2 * A) = 1, where B1, B2 are R x C.
 * Only call when R * C <= 20 (or <= 16 for batch).
 */
static void exact_fk_enum(const uint16_t *B1, const uint16_t *B2, int R, int C,
                          uint64_t total_by_k[8], uint64_t hit_by_k[8]) {
    memset(total_by_k, 0, 8 * sizeof(uint64_t));
    memset(hit_by_k, 0, 8 * sizeof(uint64_t));
    int bits = R * C;
    uint64_t n_all = 1ULL << bits;
    uint16_t A[8], M1[8], M2[8];
    uint16_t rmask = (uint16_t)((1u << R) - 1u);

    for (uint64_t mask = 0; mask < n_all; mask++) {
        for (int i = 0; i < C; i++) {
            A[i] = (uint16_t)((mask >> (i * R)) & rmask);
        }
        int k = mat_rank_u16(A, C, R);
        total_by_k[k]++;

        /* Compute M1 = I_R + B1 * A and M2 = I_R + B2 * A (R x R) */
        for (int i = 0; i < R; i++) {
            uint16_t row1 = (uint16_t)(1u << i);
            uint16_t row2 = (uint16_t)(1u << i);
            uint16_t b1 = B1[i], b2 = B2[i];
            for (int j = 0; j < C; j++) {
                if ((b1 >> j) & 1u) row1 ^= A[j];
                if ((b2 >> j) & 1u) row2 ^= A[j];
            }
            M1[i] = row1;
            M2[i] = row2;
        }
        if (mat_rank_u16(M1, R, R) == R && mat_rank_u16(M2, R, R) == R) {
            hit_by_k[k]++;
        }
    }
}

/* Compute exact q_m from exact hit_by_k / total_by_k using exact rank weight w_m(R, C; k). */
static long double qm_from_fk(int m, int R, int C,
                              const uint64_t total_by_k[8], const uint64_t hit_by_k[8]) {
    int kmin = R + C - m;
    if (kmin < 0) kmin = 0;
    int kmax = (R < C) ? R : C;
    long double denom = ldexpl(1.0L, R * C);
    long double num_pref = rho_ld(m - R) * rho_ld(m - C) / rho_ld(m);
    long double qm = 0.0L;
    for (int k = kmin; k <= kmax; k++) {
        if (total_by_k[k] == 0) continue;
        long double wk = num_pref / rho_ld(m - R - C + k);
        qm += wk * ((long double)hit_by_k[k] / denom);
    }
    return qm;
}

static long double qinf_from_fk(int R, int C, const uint64_t hit_by_k[8]) {
    int kmax = (R < C) ? R : C;
    uint64_t hits = 0;
    for (int k = 0; k <= kmax; k++) hits += hit_by_k[k];
    return (long double)hits / ldexpl(1.0L, R * C);
}

/* ---------------- Kronecker Canonical Form Pencil Generator for m <= 5 ---------------- */

typedef struct {
    int nr, nc;
    uint16_t A[6];
    uint16_t B[6];
    const char *name;
} KronBlock;

static KronBlock kblocks[64];
static int n_kblocks = 0;

static void add_kb(int nr, int nc, const uint16_t *A, const uint16_t *B, const char *name) {
    KronBlock *kb = &kblocks[n_kblocks++];
    kb->nr = nr; kb->nc = nc;
    memset(kb->A, 0, sizeof(kb->A));
    memset(kb->B, 0, sizeof(kb->B));
    for (int r = 0; r < nr; r++) { kb->A[r] = A[r]; kb->B[r] = B[r]; }
    kb->name = name;
}

static void add_comp_kb(int deg, uint32_t poly, const char *name) {
    uint16_t A[6] = {0}, B[6] = {0};
    for (int r = 0; r < deg; r++) A[r] = (uint16_t)(1u << r);
    for (int r = 0; r < deg - 1; r++) B[r] = (uint16_t)(1u << (r + 1));
    B[deg - 1] = (uint16_t)(poly & ((1u << deg) - 1u));
    add_kb(deg, deg, A, B, name);
}

static void init_kronecker_blocks(int max_m) {
    n_kblocks = 0;
    uint16_t A[6], B[6];
    static const char *lnames[6] = {"", "L1", "L2", "L3", "L4", "L5"};
    for (int e = 1; e < max_m; e++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < e; r++) { A[r] = (uint16_t)(1u << r); B[r] = (uint16_t)(1u << (r + 1)); }
        add_kb(e, e + 1, A, B, lnames[e]);
    }
    static const char *ltnames[6] = {"", "L1T", "L2T", "L3T", "L4T", "L5T"};
    for (int e = 1; e < max_m; e++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < e; r++) { A[r] = (uint16_t)(1u << r); B[r + 1] = (uint16_t)(1u << r); }
        add_kb(e + 1, e, A, B, ltnames[e]);
    }
    static const char *j0names[6] = {"", "J1(0)", "J2(0)", "J3(0)", "J4(0)", "J5(0)"};
    for (int k = 1; k <= max_m; k++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < k; r++) {
            B[r] = (uint16_t)(1u << r);
            if (r + 1 < k) A[r] = (uint16_t)(1u << (r + 1));
        }
        add_kb(k, k, A, B, j0names[k]);
    }
    static const char *jinfnames[6] = {"", "J1(inf)", "J2(inf)", "J3(inf)", "J4(inf)", "J5(inf)"};
    for (int k = 1; k <= max_m; k++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < k; r++) {
            A[r] = (uint16_t)(1u << r);
            if (r + 1 < k) B[r] = (uint16_t)(1u << (r + 1));
        }
        add_kb(k, k, A, B, jinfnames[k]);
    }
    static const char *j1names[6] = {"", "J1(1)", "J2(1)", "J3(1)", "J4(1)", "J5(1)"};
    for (int k = 1; k <= max_m; k++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < k; r++) {
            A[r] = (uint16_t)(1u << r);
            B[r] = (uint16_t)(1u << r);
            if (r + 1 < k) B[r] |= (uint16_t)(1u << (r + 1));
        }
        add_kb(k, k, A, B, j1names[k]);
    }
    if (max_m >= 2) add_comp_kb(2, 0x7u, "C(x2+x+1)");
    if (max_m >= 3) {
        add_comp_kb(3, 0xBu, "C(x3+x+1)");
        add_comp_kb(3, 0xDu, "C(x3+x2+1)");
    }
    if (max_m >= 4) {
        add_comp_kb(4, 0x15u, "C((x2+x+1)^2)");
        add_comp_kb(4, 0x13u, "C(x4+x+1)");
        add_comp_kb(4, 0x19u, "C(x4+x3+1)");
        add_comp_kb(4, 0x1Fu, "C(x4+x3+x2+x+1)");
    }
    if (max_m >= 5) {
        add_comp_kb(5, 0x25u, "C(x5+x2+1)");
        add_comp_kb(5, 0x29u, "C(x5+x3+1)");
        add_comp_kb(5, 0x2Fu, "C(x5+x3+x2+x+1)");
        add_comp_kb(5, 0x37u, "C(x5+x4+x2+x+1)");
        add_comp_kb(5, 0x3Bu, "C(x5+x4+x3+x+1)");
        add_comp_kb(5, 0x3Du, "C(x5+x4+x3+x2+1)");
    }
}

typedef struct {
    uint16_t D1[6];
    uint16_t D2[6];
    char desc[160];
} Pencil;

static Pencil pencils[1024];
static int n_pencils = 0;

static void enum_pencils_rec(int max_m, int start_idx, int r_used, int c_used,
                             const uint16_t A[6], const uint16_t B[6], const char *desc) {
    int nz1 = 0, nz2 = 0, neq = 0;
    for (int r = 0; r < max_m; r++) {
        if (A[r]) nz1 = 1;
        if (B[r]) nz2 = 1;
        if (A[r] != B[r]) neq = 1;
    }
    if (nz1 && nz2 && neq && n_pencils < 1024) {
        memcpy(pencils[n_pencils].D1, A, sizeof(pencils[n_pencils].D1));
        memcpy(pencils[n_pencils].D2, B, sizeof(pencils[n_pencils].D2));
        snprintf(pencils[n_pencils].desc, sizeof(pencils[n_pencils].desc), "%s", desc);
        n_pencils++;
    }
    for (int i = start_idx; i < n_kblocks; i++) {
        int nr = kblocks[i].nr, nc = kblocks[i].nc;
        if (r_used + nr > max_m || c_used + nc > max_m) continue;
        uint16_t nA[6], nB[6];
        memcpy(nA, A, sizeof(nA));
        memcpy(nB, B, sizeof(nB));
        for (int r = 0; r < nr; r++) {
            nA[r_used + r] |= (uint16_t)(kblocks[i].A[r] << c_used);
            nB[r_used + r] |= (uint16_t)(kblocks[i].B[r] << c_used);
        }
        char ndesc[160];
        if (desc[0] == '\0') snprintf(ndesc, sizeof(ndesc), "%s", kblocks[i].name);
        else snprintf(ndesc, sizeof(ndesc), "%s+%s", desc, kblocks[i].name);
        enum_pencils_rec(max_m, i, r_used + nr, c_used + nc, nA, nB, ndesc);
    }
}

static void audit_kcf_exact(int m) {
    init_kronecker_blocks(m);
    uint16_t z6[6] = {0};
    n_pencils = 0;
    enum_pencils_rec(m, 0, 0, 0, z6, z6, "");

    int non_mono_cnt = 0;
    int qm_gt_qinf_cnt = 0;
    long double max_qm_minus_qinf = -1e9L;
    char max_qm_desc[160] = "";
    long double max_fk_jump = 0.0L;
    char max_fk_desc[160] = "";
    int max_fk_k = -1;
    long double max_fk_lo = 0.0L, max_fk_hi = 0.0L;

    for (int i = 0; i < n_pencils; i++) {
        int R_sup, C_sup;
        get_rc_support(pencils[i].D1, pencils[i].D2, m, &R_sup, &C_sup);
        int r1, r2, r3, R, C;
        get_invariants(pencils[i].D1, pencils[i].D2, m, &r1, &r2, &r3, &R, &C);
        /* For KCF blocks without zero blocks, R_sup == R and C_sup == C */
        if (R_sup * C_sup > 16) continue;

        uint64_t tot_k[8], hit_k[8];
        exact_fk_enum(pencils[i].D1, pencils[i].D2, R_sup, C_sup, tot_k, hit_k);
        int kmax = (R_sup < C_sup) ? R_sup : C_sup;
        int is_non_mono = 0;
        for (int k = 1; k <= kmax; k++) {
            long double fk_prev = (long double)hit_k[k - 1] / (long double)tot_k[k - 1];
            long double fk_curr = (long double)hit_k[k] / (long double)tot_k[k];
            if (fk_curr > fk_prev + 1e-12L) {
                is_non_mono = 1;
                if (fk_curr - fk_prev > max_fk_jump) {
                    max_fk_jump = fk_curr - fk_prev;
                    snprintf(max_fk_desc, sizeof(max_fk_desc), "%s", pencils[i].desc);
                    max_fk_k = k;
                    max_fk_lo = fk_prev;
                    max_fk_hi = fk_curr;
                }
            }
        }
        if (is_non_mono) non_mono_cnt++;

        long double qm = qm_from_fk(m, R_sup, C_sup, tot_k, hit_k);
        long double qinf = qinf_from_fk(R_sup, C_sup, hit_k);
        if (qm > qinf + 1e-12L) qm_gt_qinf_cnt++;
        if (qm - qinf > max_qm_minus_qinf) {
            max_qm_minus_qinf = qm - qinf;
            snprintf(max_qm_desc, sizeof(max_qm_desc), "%s", pencils[i].desc);
        }

        if (m == 2 && strcmp(pencils[i].desc, "C(x2+x+1)") == 0) {
            printf("EXACT_M2_CE: desc=%s f0=%llu/%llu f1=%llu/%llu f2=%llu/%llu q2=%.10Lf qinf=%.10Lf diff=%+.10Lf\n",
                   pencils[i].desc,
                   (unsigned long long)hit_k[0], (unsigned long long)tot_k[0],
                   (unsigned long long)hit_k[1], (unsigned long long)tot_k[1],
                   (unsigned long long)hit_k[2], (unsigned long long)tot_k[2],
                   qm, qinf, qm - qinf);
        }
    }

    printf("KCF_EXACT m=%d n_pencils=%d fk_non_mono=%d qm_gt_qinf=%d max_qm_minus_qinf=%+.10Lf max_qm_desc=%s max_fk_jump=%.10Lf max_fk_desc=%s k=%d f_prev=%.6Lf f_curr=%.6Lf\n",
           m, n_pencils, non_mono_cnt, qm_gt_qinf_cnt, max_qm_minus_qinf, max_qm_desc,
           max_fk_jump, max_fk_desc, max_fk_k, max_fk_lo, max_fk_hi);
}

/* Exact 5x5 full-rank f(k) audit for selected high-rank pencils over all 2^25 matrices A in M_5(F_2) */
static inline int rank5_u8(const uint8_t rows_in[5]) {
    uint8_t r[5] = {rows_in[0], rows_in[1], rows_in[2], rows_in[3], rows_in[4]};
    int rk = 0;
    for (int c = 0; c < 5 && rk < 5; c++) {
        int piv = -1;
        for (int i = rk; i < 5; i++) if ((r[i] >> c) & 1u) { piv = i; break; }
        if (piv < 0) continue;
        uint8_t t = r[rk]; r[rk] = r[piv]; r[piv] = t;
        for (int i = rk + 1; i < 5; i++) if ((r[i] >> c) & 1u) r[i] ^= r[rk];
        rk++;
    }
    return rk;
}

static void exact_fk_5x5_single(const char *label, const uint8_t B1[5], const uint8_t B2[5]) {
    uint64_t tot_k[6] = {0}, hit_k[6] = {0};
    /* Iterate over all 2^25 5x5 matrices A */
    uint8_t A[5], M1[5], M2[5];
    for (uint32_t r0 = 0; r0 < 32; r0++) {
        A[0] = (uint8_t)r0;
        for (uint32_t r1 = 0; r1 < 32; r1++) {
            A[1] = (uint8_t)r1;
            for (uint32_t r2 = 0; r2 < 32; r2++) {
                A[2] = (uint8_t)r2;
                for (uint32_t r3 = 0; r3 < 32; r3++) {
                    A[3] = (uint8_t)r3;
                    for (uint32_t r4 = 0; r4 < 32; r4++) {
                        A[4] = (uint8_t)r4;
                        int k = rank5_u8(A);
                        tot_k[k]++;
                        for (int i = 0; i < 5; i++) {
                            uint8_t v1 = (uint8_t)(1u << i);
                            uint8_t v2 = (uint8_t)(1u << i);
                            uint8_t b1 = B1[i], b2 = B2[i];
                            for (int j = 0; j < 5; j++) {
                                if ((b1 >> j) & 1u) v1 ^= A[j];
                                if ((b2 >> j) & 1u) v2 ^= A[j];
                            }
                            M1[i] = v1;
                            M2[i] = v2;
                        }
                        if (rank5_u8(M1) == 5 && rank5_u8(M2) == 5) hit_k[k]++;
                    }
                }
            }
        }
    }
    uint64_t total_hits = 0;
    for (int k = 0; k <= 5; k++) total_hits += hit_k[k];
    long double qinf = (long double)total_hits / 33554432.0L;
    long double q5 = (long double)hit_k[5] / (long double)tot_k[5];
    int non_mono = 0;
    for (int k = 1; k <= 5; k++) {
        if ((long double)hit_k[k] / (long double)tot_k[k] >
            (long double)hit_k[k - 1] / (long double)tot_k[k - 1] + 1e-12L) {
            non_mono = 1;
        }
    }
    printf("EXACT_5X5_FK label=%s non_mono=%d f0=%.6Lf f1=%.6Lf f2=%.6Lf f3=%.6Lf f4=%.6Lf f5=%.6Lf q5=%.8Lf qinf=%.8Lf diff=%+.8Lf\n",
           label, non_mono,
           (long double)hit_k[0] / (long double)tot_k[0],
           (long double)hit_k[1] / (long double)tot_k[1],
           (long double)hit_k[2] / (long double)tot_k[2],
           (long double)hit_k[3] / (long double)tot_k[3],
           (long double)hit_k[4] / (long double)tot_k[4],
           (long double)hit_k[5] / (long double)tot_k[5],
           q5, qinf, q5 - qinf);
}

/* ---------------- Part 1C: High-Precision MC Audit at m = 6, 7 ---------------- */

static void mc_audit_pencil(int m, const char *label, const uint16_t *D1, const uint16_t *D2,
                            int n_trials, uint64_t *rng) {
    uint16_t X[16], Y1[16], Y2[16];
    uint16_t mask = (uint16_t)((1u << m) - 1u);
    int gl_cnt = 0, both_gl = 0;
    int all_cnt = 0, qinf_hits = 0;

    for (int t = 0; t < n_trials; t++) {
        for (int i = 0; i < m; i++) X[i] = (uint16_t)(xorshift64(rng) & mask);
        /* Evaluate q_m on GL_m samples */
        if (mat_rank_u16(X, m, m) == m) {
            gl_cnt++;
            for (int i = 0; i < m; i++) {
                Y1[i] = (uint16_t)(X[i] ^ D1[i]);
                Y2[i] = (uint16_t)(X[i] ^ D2[i]);
            }
            if (mat_rank_u16(Y1, m, m) == m && mat_rank_u16(Y2, m, m) == m) both_gl++;
        }
        /* Simultaneously evaluate q_inf = P_{A in M_m}[det(I + D1 A)=1, det(I + D2 A)=1] */
        all_cnt++;
        for (int i = 0; i < m; i++) {
            uint16_t v1 = (uint16_t)(1u << i);
            uint16_t v2 = (uint16_t)(1u << i);
            uint16_t d1 = D1[i], d2 = D2[i];
            for (int j = 0; j < m; j++) {
                if ((d1 >> j) & 1u) v1 ^= X[j];
                if ((d2 >> j) & 1u) v2 ^= X[j];
            }
            Y1[i] = v1;
            Y2[i] = v2;
        }
        if (mat_rank_u16(Y1, m, m) == m && mat_rank_u16(Y2, m, m) == m) qinf_hits++;
    }
    double qm = (double)both_gl / (double)gl_cnt;
    double se_qm = sqrt(qm * (1.0 - qm) / (double)gl_cnt);
    double qinf = (double)qinf_hits / (double)all_cnt;
    double se_qinf = sqrt(qinf * (1.0 - qinf) / (double)all_cnt);
    printf("MC_M%d label=%s gl_n=%d qm=%.6f se_qm=%.6f qinf=%.6f se_qinf=%.6f diff=%+.6f\n",
           m, label, gl_cnt, qm, se_qm, qinf, se_qinf, qm - qinf);
}

int main(void) {
    /* Part 1A: Exact KCF f(k) & q_m vs q_inf at m = 2, 3, 4 */
    audit_kcf_exact(2);
    audit_kcf_exact(3);
    audit_kcf_exact(4);

    /* Part 1B: Exact 5x5 full-rank f(k) on key adversarial pencils */
    /* 1. I_5 vs irreducible companion C(x^5 + x^2 + 1) */
    uint8_t I5[5] = {1, 2, 4, 8, 16};
    uint8_t C5[5] = {2, 4, 8, 16, 0x05};
    exact_fk_5x5_single("C(x5+x2+1)", I5, C5);
    /* 2. C(x^2+x+1) + C(x^3+x+1) */
    uint8_t B2_23[5] = {2, 3, 8, 16, 0x0C};
    exact_fk_5x5_single("C(x2+x+1)+C(x3+x+1)", I5, B2_23);
    /* 3. C(x^2+x+1) + C(x^2+x+1) + J1(0) */
    uint8_t B1_220[5] = {1, 2, 4, 8, 0};
    uint8_t B2_220[5] = {2, 3, 8, 12, 16};
    exact_fk_5x5_single("C(x2+x+1)^2+J1(0)", B1_220, B2_220);

    /* Part 1C: High-precision MC audit at m = 6, 7 */
    uint64_t rng = 0x20261217CAFEBABEULL;
    /* m = 6 pencils */
    uint16_t I6[6] = {1, 2, 4, 8, 16, 32};
    uint16_t C6_irred[6] = {2, 4, 8, 16, 32, 0x03}; /* x^6 + x + 1 */
    uint16_t C6_f4x3[6] = {2, 3, 8, 12, 32, 48};   /* C(x^2+x+1)^3 */
    uint16_t L6_A[6] = {1, 2, 4, 0, 8, 16};        /* L3 + L2T */
    uint16_t L6_B[6] = {2, 4, 8, 8, 16, 32};
    mc_audit_pencil(6, "C(x6+x+1)", I6, C6_irred, 500000, &rng);
    mc_audit_pencil(6, "C(x2+x+1)^3", I6, C6_f4x3, 500000, &rng);
    mc_audit_pencil(6, "L3+L2T", L6_A, L6_B, 500000, &rng);

    /* m = 7 pencils */
    uint16_t I7[7] = {1, 2, 4, 8, 16, 32, 64};
    uint16_t C7_irred[7] = {2, 4, 8, 16, 32, 64, 0x03}; /* x^7 + x + 1 */
    uint16_t C7_f4f4f8[7] = {2, 3, 8, 12, 32, 64, 0x30}; /* C(x^2+x+1)^2 + C(x^3+x+1) */
    uint16_t L7_A[7] = {1, 2, 4, 8, 0, 16, 32};
    uint16_t L7_B[7] = {2, 4, 8, 16, 16, 32, 64};
    mc_audit_pencil(7, "C(x7+x+1)", I7, C7_irred, 500000, &rng);
    mc_audit_pencil(7, "C(x2+x+1)^2+C(x3+x+1)", I7, C7_f4f4f8, 500000, &rng);
    mc_audit_pencil(7, "L4+L2T", L7_A, L7_B, 500000, &rng);

    return 0;
}
