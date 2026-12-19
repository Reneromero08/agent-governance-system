/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Triple-Correlation Proof & Non-Uniform Gluing Leap)
 * CORE_TARGET: Pillar 1 -- Unconditional Triple-Correlation Theorem: Exact 5-Rank-Invariant Collapsed Mobius Formula, 100% Exhaustive 5x5 KCF Audit (Exact m=5 & m->inf, All 424 Pencils), Exact Block Direct-Sum Additivity, and Exact + MC Audit of Singular Sums L_eps (+) L_eta^T up to d=10
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 14

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static double c_inf_val(void) {
    double p = 1.0;
    for (int j = 1; j <= 62; j++) p *= (1.0 - ldexp(1.0, -j));
    return p;
}

static long double rho_ld(int r) {
    long double p = 1.0L;
    for (int j = 1; j <= r; j++) p *= (1.0L - ldexpl(1.0L, -j));
    return p;
}

static long double qbinom_ld(int n, int k) {
    if (k < 0 || k > n) return 0.0L;
    if (k == 0 || k == n) return 1.0L;
    if (k > n - k) k = n - k;
    long double res = 1.0L;
    for (int i = 0; i < k; i++) {
        res *= (ldexpl(1.0L, n - i) - 1.0L) / (ldexpl(1.0L, i + 1) - 1.0L);
    }
    return res;
}

/* Exact closed-form 2-index collapsed formula for q(r1, r2, r3, R, C) (Theorem 1).
 * Preconditions: 1 <= r1 <= r2 <= r3 <= R <= C, R + C <= r1 + r2 + r3. */
static long double q_collapsed_5inv(int r1, int r2, int r3, int R, int C) {
    /* Canonicalize order: sort (r1, r2, r3) ascending, sort (R, C) ascending */
    int rs[3] = {r1, r2, r3};
    if (rs[0] > rs[1]) { int t = rs[0]; rs[0] = rs[1]; rs[1] = t; }
    if (rs[1] > rs[2]) { int t = rs[1]; rs[1] = rs[2]; rs[2] = t; }
    if (rs[0] > rs[1]) { int t = rs[0]; rs[0] = rs[1]; rs[1] = t; }
    if (R > C) { int t = R; R = C; C = t; }
    r1 = rs[0]; r2 = rs[1]; r3 = rs[2];

    int I = r1 + r2 - R;
    int k3 = C - r3;
    long double outer = 0.0L;
    for (int c = 0; c <= k3; c++) {
        long double wc = qbinom_ld(k3, c);
        long double inner = 0.0L;
        for (int t = 0; t <= I - c; t++) {
            long double wt = qbinom_ld(I - c, t);
            int exp2 = c * (c - 1) - C * c + (t * (t - 1)) / 2 - (r1 - c) * t;
            long double term = wc * wt * rho_ld(r2 - c - t) * ldexpl(1.0L, exp2);
            if (t & 1) inner -= term;
            else inner += term;
        }
        outer += inner;
    }
    return rho_ld(r1 - I) * outer;
}

static long double exact_P00_mobius(int m, int r) {
    long double f[MAXD + 1][MAXD + 1];
    long double P[MAXD + 1][MAXD + 1];
    memset(f, 0, sizeof(f));
    memset(P, 0, sizeof(P));
    for (int a0 = 0; a0 <= m; a0++) {
        for (int a1 = 0; a1 <= m; a1++) {
            long double sum = 0.0L;
            int cmax = a0 < a1 ? a0 : a1;
            if (m - r < cmax) cmax = m - r;
            for (int c = 0; c <= cmax; c++) {
                if (a0 + a1 - c > m) continue;
                long double ways = qbinom_ld(m - r, c) * qbinom_ld(m - c, a0 - c) * qbinom_ld(m - a0, a1 - c);
                int exp2 = (a0 - c) * (a1 - c) - m * (a0 + a1 - c);
                sum += ways * ldexpl(1.0L, exp2);
            }
            f[a0][a1] = sum;
        }
    }
    for (int d0 = m; d0 >= 0; d0--) {
        for (int d1 = m; d1 >= 0; d1--) {
            long double val = f[d0][d1];
            for (int e0 = d0; e0 <= m; e0++) {
                long double q0 = qbinom_ld(e0, d0);
                for (int e1 = d1; e1 <= m; e1++) {
                    if (e0 == d0 && e1 == d1) continue;
                    val -= P[e0][e1] * q0 * qbinom_ld(e1, d1);
                }
            }
            P[d0][d1] = val;
        }
    }
    return P[0][0];
}

static int rank_rows(const uint16_t *rows_in, int nr, int nc) {
    uint16_t rows[MAXD];
    for (int i = 0; i < nr; i++) rows[i] = rows_in[i];
    int rk = 0;
    for (int c = 0; c < nc && rk < nr; c++) {
        int piv = -1;
        for (int r = rk; r < nr; r++) {
            if ((rows[r] >> c) & 1u) { piv = r; break; }
        }
        if (piv < 0) continue;
        uint16_t tmp = rows[rk]; rows[rk] = rows[piv]; rows[piv] = tmp;
        for (int r = rk + 1; r < nr; r++) {
            if ((rows[r] >> c) & 1u) rows[r] ^= rows[rk];
        }
        rk++;
    }
    return rk;
}

static inline int det_rows(const uint16_t *rows_in, int d) {
    return rank_rows(rows_in, d, d) == d;
}

static inline void mul_rows(const uint16_t *A, const uint16_t *B, uint16_t *C, int d) {
    for (int r = 0; r < d; r++) {
        uint16_t ar = A[r];
        uint16_t out = 0;
        for (int k = 0; k < d; k++) {
            if ((ar >> k) & 1u) out ^= B[k];
        }
        C[r] = out;
    }
}

/* ---------------- Fast Exact Row-by-Row Pruned Solver for d = 5 ---------------- */

static uint8_t normal_from_rref4_d5(const uint8_t b[5]) {
    uint8_t rref[5];
    for (int i = 0; i < 5; i++) rref[i] = b[i];
    int free_c = -1;
    for (int c = 0; c < 5; c++) if (!rref[c]) free_c = c;
    for (int c = 0; c < 5; c++) {
        if (!rref[c]) continue;
        for (int p = 0; p < 5; p++) {
            if (p != c && rref[p] && ((rref[p] >> c) & 1u)) rref[p] ^= rref[c];
        }
    }
    uint8_t h = (uint8_t)(1u << free_c);
    for (int c = 0; c < 5; c++) {
        if (rref[c] && ((rref[c] >> free_c) & 1u)) h |= (uint8_t)(1u << c);
    }
    return h;
}

static inline int insert_basis5(uint8_t b[5], uint8_t v) {
    for (int c = 0; c < 5; c++) {
        if ((v >> c) & 1u) {
            if (b[c]) v ^= b[c];
            else { b[c] = v; return 1; }
        }
    }
    return 0;
}

static uint8_t mat_vec5(const uint16_t D[5], uint8_t h) {
    uint8_t out = 0;
    for (int r = 0; r < 5; r++) {
        if (__builtin_parity(D[r] & h)) out |= (uint8_t)(1u << r);
    }
    return out;
}

static inline uint32_t count_2eq_d5(uint8_t a1, uint8_t b1, uint8_t a2, uint8_t b2) {
    if (a1 == 0) {
        if (b1) return 0;
        if (a2 == 0) return b2 ? 0 : 32;
        return 16;
    }
    if (a2 == 0) return b2 ? 0 : 16;
    if (a1 == a2) return (b1 == b2) ? 16 : 0;
    return 8;
}

static inline uint32_t count_3eq_d5(uint8_t h0, uint8_t b0,
                                    uint8_t h1, uint8_t b1,
                                    uint8_t h2, uint8_t b2) {
    uint8_t A[3] = {h0, h1, h2};
    uint8_t B[3] = {b0, b1, b2};
    int rk = 0;
    for (int i = 0; i < 3; i++) {
        uint8_t a = A[i], b = B[i];
        for (int j = 0; j < rk; j++) {
            uint8_t piv = A[j] & (uint8_t)(-A[j]);
            if (a & piv) { a ^= A[j]; b ^= B[j]; }
        }
        if (a == 0) { if (b) return 0; }
        else { A[rk] = a; B[rk] = b; rk++; }
    }
    return 1u << (5 - rk);
}

typedef struct {
    uint8_t u1[5][32];
    uint8_t u2[5][32];
    uint8_t d1h[32];
    uint8_t d2h[32];
    uint8_t D1row[5];
    uint8_t D2row[5];
} Exact5Ctx;

static uint64_t exact_q5_rec(const Exact5Ctx *ctx, int r,
                             const uint8_t b1[5], const uint8_t b2[5]) {
    if (r == 4) {
        uint8_t h1 = normal_from_rref4_d5(b1);
        uint8_t h2 = normal_from_rref4_d5(b2);
        return count_2eq_d5(ctx->d1h[h1], (uint8_t)(1u ^ ((h1 >> 4) & 1u)),
                            ctx->d2h[h2], (uint8_t)(1u ^ ((h2 >> 4) & 1u)));
    }
    uint64_t total = 0;
    for (int z = 0; z < 32; z++) {
        uint8_t nb1[5];
        memcpy(nb1, b1, 5);
        if (!insert_basis5(nb1, ctx->u1[r][z])) continue;
        uint8_t nb2[5];
        memcpy(nb2, b2, 5);
        if (!insert_basis5(nb2, ctx->u2[r][z])) continue;
        total += exact_q5_rec(ctx, r + 1, nb1, nb2);
    }
    return total;
}

static uint64_t exact_m5_rec(const Exact5Ctx *ctx, int r,
                             const uint8_t b0[5], const uint8_t b1[5], const uint8_t b2[5]) {
    if (r == 4) {
        uint8_t h0 = normal_from_rref4_d5(b0);
        uint8_t h1 = normal_from_rref4_d5(b1);
        uint8_t h2 = normal_from_rref4_d5(b2);
        return count_3eq_d5(h0, 1u,
                            h1, (uint8_t)(1u ^ __builtin_parity(h1 & ctx->D1row[4])),
                            h2, (uint8_t)(1u ^ __builtin_parity(h2 & ctx->D2row[4])));
    }
    uint64_t total = 0;
    uint8_t d1r = ctx->D1row[r];
    uint8_t d2r = ctx->D2row[r];
    for (uint8_t x = 0; x < 32; x++) {
        uint8_t nb0[5];
        memcpy(nb0, b0, 5);
        if (!insert_basis5(nb0, x)) continue;
        uint8_t nb1[5];
        memcpy(nb1, b1, 5);
        if (!insert_basis5(nb1, (uint8_t)(x ^ d1r))) continue;
        uint8_t nb2[5];
        memcpy(nb2, b2, 5);
        if (!insert_basis5(nb2, (uint8_t)(x ^ d2r))) continue;
        total += exact_m5_rec(ctx, r + 1, nb0, nb1, nb2);
    }
    return total;
}

static void exact_eval_d5(const uint16_t D1[5], const uint16_t D2[5],
                          uint64_t *cnt_q_out, uint64_t *cnt_m5_out) {
    Exact5Ctx ctx;
    for (int r = 0; r < 5; r++) {
        ctx.D1row[r] = (uint8_t)(D1[r] & 31u);
        ctx.D2row[r] = (uint8_t)(D2[r] & 31u);
    }
    for (int z = 0; z < 32; z++) {
        uint8_t zd1 = 0, zd2 = 0;
        for (int k = 0; k < 5; k++) {
            if ((z >> k) & 1u) {
                zd1 ^= ctx.D1row[k];
                zd2 ^= ctx.D2row[k];
            }
        }
        for (int r = 0; r < 5; r++) {
            ctx.u1[r][z] = (uint8_t)((1u << r) ^ zd1);
            ctx.u2[r][z] = (uint8_t)((1u << r) ^ zd2);
        }
    }
    for (int h = 0; h < 32; h++) {
        ctx.d1h[h] = mat_vec5(D1, (uint8_t)h);
        ctx.d2h[h] = mat_vec5(D2, (uint8_t)h);
    }
    uint8_t z5[5] = {0, 0, 0, 0, 0};
    *cnt_q_out = exact_q5_rec(&ctx, 0, z5, z5);
    *cnt_m5_out = exact_m5_rec(&ctx, 0, z5, z5, z5);
}

/* ---------------- Complete 5x5 Kronecker Canonical Block Library ---------------- */

typedef struct {
    int nr, nc;
    uint16_t A[5];
    uint16_t B[5];
    const char *name;
} KronBlock5;

static KronBlock5 kblocks5[48];
static int n_kblocks5 = 0;

static void add_kb5(int nr, int nc, const uint16_t *A, const uint16_t *B, const char *name) {
    KronBlock5 *kb = &kblocks5[n_kblocks5++];
    kb->nr = nr; kb->nc = nc;
    memset(kb->A, 0, sizeof(kb->A));
    memset(kb->B, 0, sizeof(kb->B));
    for (int r = 0; r < nr; r++) { kb->A[r] = A[r]; kb->B[r] = B[r]; }
    kb->name = name;
}

static void add_comp_kb5(int deg, uint32_t poly, const char *name) {
    uint16_t A[5] = {0}, B[5] = {0};
    for (int r = 0; r < deg; r++) A[r] = (uint16_t)(1u << r);
    for (int r = 0; r < deg - 1; r++) B[r] = (uint16_t)(1u << (r + 1));
    B[deg - 1] = (uint16_t)(poly & ((1u << deg) - 1u));
    add_kb5(deg, deg, A, B, name);
}

static void init_kronecker_blocks_5(void) {
    n_kblocks5 = 0;
    uint16_t A[5], B[5];

    static const char *lnames[5] = {"", "L1", "L2", "L3", "L4"};
    for (int e = 1; e <= 4; e++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < e; r++) {
            A[r] = (uint16_t)(1u << r);
            B[r] = (uint16_t)(1u << (r + 1));
        }
        add_kb5(e, e + 1, A, B, lnames[e]);
    }
    static const char *ltnames[5] = {"", "L1T", "L2T", "L3T", "L4T"};
    for (int e = 1; e <= 4; e++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < e; r++) {
            A[r] = (uint16_t)(1u << r);
            B[r + 1] = (uint16_t)(1u << r);
        }
        add_kb5(e + 1, e, A, B, ltnames[e]);
    }
    static const char *j0names[6] = {"", "J1(0)", "J2(0)", "J3(0)", "J4(0)", "J5(0)"};
    for (int k = 1; k <= 5; k++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < k; r++) {
            B[r] = (uint16_t)(1u << r);
            if (r + 1 < k) A[r] = (uint16_t)(1u << (r + 1));
        }
        add_kb5(k, k, A, B, j0names[k]);
    }
    static const char *jinfnames[6] = {"", "J1(inf)", "J2(inf)", "J3(inf)", "J4(inf)", "J5(inf)"};
    for (int k = 1; k <= 5; k++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < k; r++) {
            A[r] = (uint16_t)(1u << r);
            if (r + 1 < k) B[r] = (uint16_t)(1u << (r + 1));
        }
        add_kb5(k, k, A, B, jinfnames[k]);
    }
    static const char *j1names[6] = {"", "J1(1)", "J2(1)", "J3(1)", "J4(1)", "J5(1)"};
    for (int k = 1; k <= 5; k++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < k; r++) {
            A[r] = (uint16_t)(1u << r);
            B[r] = (uint16_t)(1u << r);
            if (r + 1 < k) B[r] |= (uint16_t)(1u << (r + 1));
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
    uint16_t D1[5];
    uint16_t D2[5];
    int r_used, c_used;
    char desc[160];
} Pencil5;

static Pencil5 pencils5[4096];
static int n_pencils5 = 0;

static void enum_pencils5_rec(int start_idx, int r_used, int c_used,
                              const uint16_t A[5], const uint16_t B[5], const char *desc) {
    int nz1 = 0, nz2 = 0, neq = 0;
    for (int r = 0; r < 5; r++) {
        if (A[r]) nz1 = 1;
        if (B[r]) nz2 = 1;
        if (A[r] != B[r]) neq = 1;
    }
    if (nz1 && nz2 && neq) {
        if (n_pencils5 < 4096) {
            memcpy(pencils5[n_pencils5].D1, A, sizeof(pencils5[n_pencils5].D1));
            memcpy(pencils5[n_pencils5].D2, B, sizeof(pencils5[n_pencils5].D2));
            pencils5[n_pencils5].r_used = r_used;
            pencils5[n_pencils5].c_used = c_used;
            snprintf(pencils5[n_pencils5].desc, sizeof(pencils5[n_pencils5].desc), "%s", desc);
            n_pencils5++;
        }
    }
    for (int idx = start_idx; idx < n_kblocks5; idx++) {
        int nr = kblocks5[idx].nr;
        int nc = kblocks5[idx].nc;
        if (r_used + nr > 5 || c_used + nc > 5) continue;
        uint16_t nA[5], nB[5];
        memcpy(nA, A, sizeof(nA));
        memcpy(nB, B, sizeof(nB));
        for (int r = 0; r < nr; r++) {
            nA[r_used + r] |= (uint16_t)(kblocks5[idx].A[r] << c_used);
            nB[r_used + r] |= (uint16_t)(kblocks5[idx].B[r] << c_used);
        }
        char ndesc[160];
        if (desc[0] == '\0') snprintf(ndesc, sizeof(ndesc), "%s", kblocks5[idx].name);
        else snprintf(ndesc, sizeof(ndesc), "%s+%s", desc, kblocks5[idx].name);
        enum_pencils5_rec(idx, r_used + nr, c_used + nc, nA, nB, ndesc);
    }
}

int main(void) {
    double c_inf = c_inf_val();
    double target_q = c_inf - c_inf * c_inf;
    double target_p = c_inf * target_q;
    double thresh14_q = (57.0 * 14.0 * c_inf - 105.0) / (2184.0 * c_inf);
    printf("CONSTANTS c_inf=%.12f target_q=%.12f target_p=%.12f thresh14_q=%.12f\n",
           c_inf, target_q, target_p, thresh14_q);

    /* ---------------- Part 1: 100% Exhaustive 5x5 KCF Audit & 5-Invariant Collapse Verification ---------------- */
    init_kronecker_blocks_5();
    uint16_t Z5[5] = {0, 0, 0, 0, 0};
    n_pencils5 = 0;
    enum_pencils5_rec(0, 0, 0, Z5, Z5, "");

    double p00_m5[6];
    for (int r = 1; r <= 5; r++) p00_m5[r] = (double)exact_P00_mobius(5, r);

    double min_inf5_q = 1e9, min_m5_p = 1e9, min_gen5_q = 1e9;
    int best_inf5_idx = -1, best_m5_idx = -1, best_gen5_idx = -1;
    int best_inf5_r[3] = {0, 0, 0}, best_m5_r[3] = {0, 0, 0}, best_gen5_r[3] = {0, 0, 0};
    uint64_t best_inf5_cnt = 0, best_m5_cnt = 0, best_gen5_cnt = 0;
    int viol_inf5 = 0, viol_m5 = 0, viol_t14_inf5 = 0;
    int formula_mismatches = 0;

    for (int pi = 0; pi < n_pencils5; pi++) {
        uint16_t D3[5], hstack[5], vstack[10];
        for (int r = 0; r < 5; r++) {
            D3[r] = (uint16_t)(pencils5[pi].D1[r] ^ pencils5[pi].D2[r]);
            hstack[r] = (uint16_t)(pencils5[pi].D1[r] | (pencils5[pi].D2[r] << 5));
            vstack[r] = pencils5[pi].D1[r];
            vstack[5 + r] = pencils5[pi].D2[r];
        }
        int r1 = rank_rows(pencils5[pi].D1, 5, 5);
        int r2 = rank_rows(pencils5[pi].D2, 5, 5);
        int r3 = rank_rows(D3, 5, 5);
        int R = rank_rows(hstack, 5, 10);
        int C = rank_rows(vstack, 10, 5);

        uint64_t cnt_q = 0, cnt_m5 = 0;
        exact_eval_d5(pencils5[pi].D1, pencils5[pi].D2, &cnt_q, &cnt_m5);

        double q_inf = (double)cnt_q / 33554432.0;
        double q_th = (double)q_collapsed_5inv(r1, r2, r3, R, C);
        if (fabs(q_inf - q_th) > 1e-12) formula_mismatches++;

        double avg_rho = (double)(rho_ld(r1) + rho_ld(r2) + rho_ld(r3)) / 3.0;
        double diff_q = avg_rho - q_inf;

        if (diff_q < target_q - 1e-12) viol_inf5++;
        if (diff_q < thresh14_q - 1e-12) viol_t14_inf5++;
        if (diff_q < min_inf5_q) {
            min_inf5_q = diff_q;
            best_inf5_idx = pi;
            best_inf5_cnt = cnt_q;
            best_inf5_r[0] = r1; best_inf5_r[1] = r2; best_inf5_r[2] = r3;
        }
        if ((pencils5[pi].r_used == 5 || pencils5[pi].c_used == 5) && diff_q < min_gen5_q) {
            min_gen5_q = diff_q;
            best_gen5_idx = pi;
            best_gen5_cnt = cnt_q;
            best_gen5_r[0] = r1; best_gen5_r[1] = r2; best_gen5_r[2] = r3;
        }

        double p000_m5 = (double)cnt_m5 / 33554432.0;
        double avg_p00_m5 = (p00_m5[r1] + p00_m5[r2] + p00_m5[r3]) / 3.0;
        double diff_m5 = avg_p00_m5 - p000_m5;
        if (diff_m5 < target_p - 1e-12) viol_m5++;
        if (diff_m5 < min_m5_p) {
            min_m5_p = diff_m5;
            best_m5_idx = pi;
            best_m5_cnt = cnt_m5;
            best_m5_r[0] = r1; best_m5_r[1] = r2; best_m5_r[2] = r3;
        }
    }

    printf("EXHAUSTIVE_5X5_KCF n_pencils=%d viol_inf=%d viol_t14_inf=%d viol_m5=%d formula_mismatches=%d\n",
           n_pencils5, viol_inf5, viol_t14_inf5, viol_m5, formula_mismatches);
    printf("EXTREMIZER_5X5_INF desc=%s ranks=(%d,%d,%d) cnt_q=%llu/33554432 diff_q=%.10f margin_q=%+.10f diff_p=%.10f margin_p=%+.10f\n",
           pencils5[best_inf5_idx].desc, best_inf5_r[0], best_inf5_r[1], best_inf5_r[2],
           (unsigned long long)best_inf5_cnt, min_inf5_q, min_inf5_q - target_q,
           c_inf * min_inf5_q, c_inf * (min_inf5_q - target_q));
    printf("EXTREMIZER_5X5_GEN5 desc=%s ranks=(%d,%d,%d) cnt_q=%llu/33554432 diff_q=%.10f margin_q=%+.10f\n",
           pencils5[best_gen5_idx].desc, best_gen5_r[0], best_gen5_r[1], best_gen5_r[2],
           (unsigned long long)best_gen5_cnt, min_gen5_q, min_gen5_q - target_q);
    printf("EXTREMIZER_5X5_M5 desc=%s ranks=(%d,%d,%d) cnt_m5=%llu/33554432 diff_m5=%.10f margin_p=%+.10f\n",
           pencils5[best_m5_idx].desc, best_m5_r[0], best_m5_r[1], best_m5_r[2],
           (unsigned long long)best_m5_cnt, min_m5_p, min_m5_p - target_p);

    /* ---------------- Part 2: Exact + MC Audit of Singular Sums L_eps (+) L_eta^T up to d = 10 ---------------- */
    uint64_t rng = 0x20261217CAFEBABEULL;
    double min_exact_sing_diff = 1e9;
    int min_sing_d = 0;
    int sing_pairs = 0;
    for (int d = 3; d <= 10; d++) {
        uint16_t mask = (uint16_t)((1u << d) - 1u);
        uint16_t Imat[MAXD];
        for (int r = 0; r < d; r++) Imat[r] = (uint16_t)(1u << r);
        double q_exact = (double)q_collapsed_5inv(d - 1, d - 1, d - 1, d, d);
        double diff_exact = (double)rho_ld(d - 1) - q_exact;
        if (diff_exact < min_exact_sing_diff) { min_exact_sing_diff = diff_exact; min_sing_d = d; }

        for (int eps = 1; eps <= (d - 1) / 2; eps++) {
            int eta = d - 1 - eps;
            uint16_t D1[MAXD], D2[MAXD];
            memset(D1, 0, sizeof(D1));
            memset(D2, 0, sizeof(D2));
            for (int r = 0; r < eps; r++) {
                D1[r] = (uint16_t)(1u << r);
                D2[r] = (uint16_t)(1u << (r + 1));
            }
            for (int r = 0; r < eta; r++) {
                D1[eps + r] |= (uint16_t)(1u << (eps + 1 + r));
                D2[eps + r + 1] |= (uint16_t)(1u << (eps + 1 + r));
            }
            const int NTRIALS = 200000;
            int hits = 0;
            uint16_t Z[MAXD], M1[MAXD], M2[MAXD];
            for (int tr = 0; tr < NTRIALS; tr++) {
                for (int r = 0; r < d; r++) Z[r] = (uint16_t)(xorshift64(&rng) & mask);
                mul_rows(Z, D1, M1, d);
                for (int r = 0; r < d; r++) M1[r] ^= Imat[r];
                if (!det_rows(M1, d)) continue;
                mul_rows(Z, D2, M2, d);
                for (int r = 0; r < d; r++) M2[r] ^= Imat[r];
                if (det_rows(M2, d)) hits++;
            }
            double q_mc = (double)hits / (double)NTRIALS;
            double se = sqrt(q_exact * (1.0 - q_exact) / (double)NTRIALS);
            double z_score = (q_mc - q_exact) / se;
            sing_pairs++;
            printf("SING_SUM d=%d L%d+L%dT q_exact=%.10f q_mc=%.6f z=%.2f diff_exact=%.10f margin_q=%+.10f margin_t14=%+.10f\n",
                   d, eps, eta, q_exact, q_mc, z_score, diff_exact, diff_exact - target_q, diff_exact - thresh14_q);
        }
    }
    printf("SING_SUM_SUMMARY pairs=%d min_d=%d min_diff_exact=%.10f margin_q=%+.10f margin_t14=%+.10f\n",
           sing_pairs, min_sing_d, min_exact_sing_diff, min_exact_sing_diff - target_q, min_exact_sing_diff - thresh14_q);

    return 0;
}
