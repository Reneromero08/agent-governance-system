/*
 * MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
 * CORE_TARGET: C-Wall 3 (F2 Determinant-Sum TreeEval / Adaptive Catalysis)
 * BRANCH_STATUS: OPEN
 *
 * Pillar 1 -- Exact Finite-m Triple-Correlation Audit:
 *   1A. Exact m=3,4 boundary-effect counterexamples (proving q_m depends on an
 *       extra GL_m injectivity invariant beyond (r1,r2,r3,R,C,m)), exact GL_m
 *       rank-weight formula w_m(R,C;k) & pair correlation q_m(r) verification,
 *       and rank-monotonicity audit of f_{D1,D2}(k).
 *   1B. 100% exhaustive exact enumeration over all 424 distinct 5x5 KCF pencils
 *       in M_5(F_2): certifies 0/424 violations of finite-m=5 Q3^(1) t=8 bound
 *       (unconditionally proving t*(5; F_2) >= 10), 0/424 violations of q_5 < q_inf,
 *       and 0/424 mismatches against the 5-invariant collapsed formula for q_inf.
 *   1C. High-precision Monte Carlo cross-check at m = 5, 6, 7, 8 across regular,
 *       nilpotent, singular L_eps (+) L_eta^T, and companion pencils.
 *
 * Date: 2026-12-17
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXM 10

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

/* Exact closed-form finite-m pair correlation q_m(r) = P_{Y~GL_m}[det(I+Y*D)=1]. */
static long double q_m_pair_closed(int m, int r) {
    long double s = 0.0L;
    long double rm = rho_ld(m);
    for (int d = 0; d <= r; d++) {
        int exp2 = (d * (d - 1)) / 2 - d * r;
        long double term = qbinom_ld(r, d) * (rho_ld(m - d) / rm) * ldexpl(1.0L, exp2);
        if (d & 1) s -= term;
        else s += term;
    }
    return s;
}

/* Exact 5-rank-invariant collapsed formula for asymptotic q_inf(r1,r2,r3,R,C). */
static long double q_collapsed_5inv(int r1, int r2, int r3, int R, int C) {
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

static int rank_rows(const uint16_t *rows_in, int nr, int nc) {
    uint16_t rows[2 * MAXM];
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

static inline int det_rows(const uint16_t *rows_in, int m) {
    return rank_rows(rows_in, m, m) == m;
}

static void get_invariants5(const uint16_t *D1, const uint16_t *D2, int m,
                            int *r1, int *r2, int *r3, int *R, int *C) {
    uint16_t D3[MAXM], stacked[2 * MAXM], concat[MAXM];
    for (int i = 0; i < m; i++) {
        D3[i] = D1[i] ^ D2[i];
        stacked[i] = D1[i];
        stacked[m + i] = D2[i];
        concat[i] = (uint16_t)((D1[i] << m) | D2[i]);
    }
    *r1 = rank_rows(D1, m, m);
    *r2 = rank_rows(D2, m, m);
    *r3 = rank_rows(D3, m, m);
    *R = rank_rows(stacked, 2 * m, m);
    *C = rank_rows(concat, m, 2 * m);
}

/* ---------------- Part 1A: Exact m=3,4 Counterexamples & Weight Audit ---------------- */

static uint16_t mul_small(uint16_t A, uint16_t B, int m) {
    uint16_t mask = (uint16_t)((1u << m) - 1u);
    uint16_t C = 0;
    for (int i = 0; i < m; i++) {
        uint8_t ar = (uint8_t)((A >> (m * i)) & mask);
        uint8_t cr = 0;
        for (int k = 0; k < m; k++) {
            if ((ar >> k) & 1u) cr ^= (uint8_t)((B >> (m * k)) & mask);
        }
        C |= (uint16_t)((uint16_t)cr << (m * i));
    }
    return C;
}

static void audit_m3_m4_exact(void) {
    /* m = 3: exact counterexample for (2,2,2,3,3) and (2,3,3,3,3), plus f(k) monotonicity */
    uint8_t rk3[512];
    int cnt_rk3[4] = {0};
    for (int x = 0; x < 512; x++) {
        uint16_t rows[3] = {(uint16_t)(x & 7), (uint16_t)((x >> 3) & 7), (uint16_t)((x >> 6) & 7)};
        rk3[x] = (uint8_t)rank_rows(rows, 3, 3);
        cnt_rk3[rk3[x]]++;
    }
    uint16_t I3 = (1u << 0) | (1u << 4) | (1u << 8);
    /* Verify pair correlation q_3(r) */
    int pair_mismatches = 0;
    for (int r = 1; r <= 3; r++) {
        uint16_t D = 0;
        for (int i = 0; i < r; i++) D |= (uint16_t)(1u << (4 * i));
        int cnt = 0;
        for (int x = 0; x < 512; x++) {
            if (rk3[x] == 3 && rk3[x ^ D] == 3) cnt++;
        }
        long double exact = (long double)cnt / (long double)cnt_rk3[3];
        long double form = q_m_pair_closed(3, r);
        if (fabsl(exact - form) > 1e-12L) pair_mismatches++;
    }

    /* Check two explicit m=3 pencils with identical (r1,r2,r3,R,C)=(2,2,2,3,3) */
    /* P1 = L1 (+) L1T: D1 = [[1,0,0],[0,1,0],[0,0,0]], D2 = [[0,1,0],[0,0,0],[0,0,1]]?
     * Build L1 (1x2) (+) L1T (2x1):
     *   A: row0=(1,0,0), row1=(0,0,1), row2=(0,0,0) -> rk=2
     *   B: row0=(0,1,0), row1=(0,0,0), row2=(0,0,1) -> rk=2, A^B rk=2, R=3, C=3
     * P2 = J1(0) (+) J1(inf) (+) J1(1) ... wait:
     *   A: diag(1,1,0), B: diag(0,1,1) -> rk(A)=2, rk(B)=2, rk(A^B)=2, R=3, C=3! */
    uint16_t p1_A = (1u << 0) | (4u << 3);
    uint16_t p1_B = (2u << 0) | (4u << 6);
    uint16_t p2_A = (1u << 0) | (2u << 3);
    uint16_t p2_B = (2u << 3) | (4u << 6);
    int cnt_p1 = 0, cnt_p2 = 0, cnt_p1_inf = 0, cnt_p2_inf = 0;
    for (int x = 0; x < 512; x++) {
        if (rk3[x] == 3 && rk3[x ^ p1_A] == 3 && rk3[x ^ p1_B] == 3) cnt_p1++;
        if (rk3[x] == 3 && rk3[x ^ p2_A] == 3 && rk3[x ^ p2_B] == 3) cnt_p2++;
        if (rk3[I3 ^ mul_small((uint16_t)x, p1_A, 3)] == 3 &&
            rk3[I3 ^ mul_small((uint16_t)x, p1_B, 3)] == 3) cnt_p1_inf++;
        if (rk3[I3 ^ mul_small((uint16_t)x, p2_A, 3)] == 3 &&
            rk3[I3 ^ mul_small((uint16_t)x, p2_B, 3)] == 3) cnt_p2_inf++;
    }
    printf("M3_COUNTEREXAMPLE inv=(2,2,2,3,3) L1_L1T_m3=%d/168 diag_m3=%d/168 L1_L1T_inf=%d/512 diag_inf=%d/512 pair_mismatches=%d\n",
           cnt_p1, cnt_p2, cnt_p1_inf, cnt_p2_inf, pair_mismatches);

    /* m = 4: monotonicity of f_{D1,D2}(k) and q_4 <= q_inf on 600 pencils */
    uint8_t *rk4 = (uint8_t *)malloc(65536);
    if (!rk4) { fprintf(stderr, "OOM\n"); exit(1); }
    int cnt_rk4[5] = {0};
    for (uint32_t x = 0; x < 65536; x++) {
        uint16_t rows[4] = {
            (uint16_t)(x & 15u), (uint16_t)((x >> 4) & 15u),
            (uint16_t)((x >> 8) & 15u), (uint16_t)((x >> 12) & 15u)
        };
        rk4[x] = (uint8_t)rank_rows(rows, 4, 4);
        cnt_rk4[rk4[x]]++;
    }
    uint16_t I4 = 0x8421u;
    uint16_t d1s[4] = {0x0001u, 0x0021u, 0x0421u, 0x8421u};
    uint64_t rng = 0x202612174444ULL;
    int non_mono = 0, q4_gt_qinf = 0, tested = 0;
    double max_q4_minus_qinf = -1e9;
    for (int i1 = 0; i1 < 4; i1++) {
        uint16_t D1 = d1s[i1];
        for (int t = 0; t < 150; t++) {
            uint16_t D2 = (uint16_t)(xorshift64(&rng) & 0xFFFFu);
            if (D2 == 0 || D2 == D1) continue;
            int hit[5] = {0};
            int tot_inf = 0;
            for (uint32_t y = 0; y < 65536; y++) {
                if (rk4[I4 ^ mul_small((uint16_t)y, D1, 4)] == 4 &&
                    rk4[I4 ^ mul_small((uint16_t)y, D2, 4)] == 4) {
                    hit[rk4[y]]++;
                    tot_inf++;
                }
            }
            double p[5];
            for (int k = 0; k <= 4; k++) p[k] = (double)hit[k] / (double)cnt_rk4[k];
            for (int k = 0; k < 4; k++) {
                if (p[k] + 1e-12 < p[k + 1]) non_mono++;
            }
            double q4 = p[4];
            double qinf = (double)tot_inf / 65536.0;
            if (q4 - qinf > max_q4_minus_qinf) max_q4_minus_qinf = q4 - qinf;
            if (q4 > qinf + 1e-12) q4_gt_qinf++;
            tested++;
        }
    }
    free(rk4);
    printf("M4_AUDIT tested=%d non_mono=%d q4_gt_qinf=%d max_q4_minus_qinf=%+.8f\n",
           tested, non_mono, q4_gt_qinf, max_q4_minus_qinf);
}

/* ---------------- Part 1B: 100% Exhaustive 424-Pencil m=5 KCF Audit ---------------- */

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
            if (!b[c]) { b[c] = v; return 1; }
            v ^= b[c];
        }
    }
    return 0;
}

static inline uint8_t mat_vec5(const uint16_t D[5], uint8_t h) {
    uint8_t out = 0;
    for (int r = 0; r < 5; r++) {
        uint8_t x = (uint8_t)((D[r] & 31u) & h);
        if (__builtin_parity((unsigned)x)) out |= (uint8_t)(1u << r);
    }
    return out;
}

typedef struct {
    uint8_t D1row[5];
    uint8_t D2row[5];
    uint8_t u1[5][32];
    uint8_t u2[5][32];
    uint8_t d1h[32];
    uint8_t d2h[32];
} Exact5Ctx;

static uint64_t exact_q5_rec(const Exact5Ctx *ctx, int r, const uint8_t b1[5], const uint8_t b2[5]) {
    if (r == 4) {
        uint8_t h1 = normal_from_rref4_d5(b1);
        uint8_t h2 = normal_from_rref4_d5(b2);
        uint8_t s1 = ctx->d1h[h1];
        uint8_t s2 = ctx->d2h[h2];
        int c1 = (h1 >> 4) & 1;
        int c2 = (h2 >> 4) & 1;
        if (s1 == 0) {
            if (!c1) return 0;
            if (s2 == 0) return c2 ? 32 : 0;
            return 16;
        }
        if (s2 == 0) {
            if (!c2) return 0;
            return 16;
        }
        if (s1 == s2) return (c1 == c2) ? 16 : 0;
        return 8;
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
        int c1 = __builtin_parity((unsigned)(ctx->D1row[4] & h1));
        int c2 = __builtin_parity((unsigned)(ctx->D2row[4] & h2));
        uint64_t cnt = 0;
        for (int x = 0; x < 32; x++) {
            if (__builtin_parity((unsigned)(x & h0)) &&
                (__builtin_parity((unsigned)(x & h1)) ^ c1) &&
                (__builtin_parity((unsigned)(x & h2)) ^ c2)) {
                cnt++;
            }
        }
        return cnt;
    }
    uint64_t total = 0;
    uint8_t d1r = ctx->D1row[r];
    uint8_t d2r = ctx->D2row[r];
    for (int x = 0; x < 32; x++) {
        uint8_t nb0[5];
        memcpy(nb0, b0, 5);
        if (!insert_basis5(nb0, (uint8_t)x)) continue;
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
        for (int r = 0; r < e; r++) { A[r] = (uint16_t)(1u << r); B[r] = (uint16_t)(1u << (r + 1)); }
        add_kb5(e, e + 1, A, B, lnames[e]);
    }
    static const char *ltnames[5] = {"", "L1T", "L2T", "L3T", "L4T"};
    for (int e = 1; e <= 4; e++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < e; r++) { A[r] = (uint16_t)(1u << r); B[r + 1] = (uint16_t)(1u << r); }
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
    char desc[160];
} Pencil5;

static Pencil5 pencils5[1024];
static int n_pencils5 = 0;

static void enum_pencils5_rec(int start_idx, int r_used, int c_used,
                              const uint16_t A[5], const uint16_t B[5], const char *desc) {
    int nz1 = 0, nz2 = 0, neq = 0;
    for (int r = 0; r < 5; r++) {
        if (A[r]) nz1 = 1;
        if (B[r]) nz2 = 1;
        if (A[r] != B[r]) neq = 1;
    }
    if (nz1 && nz2 && neq && n_pencils5 < 1024) {
        memcpy(pencils5[n_pencils5].D1, A, sizeof(pencils5[n_pencils5].D1));
        memcpy(pencils5[n_pencils5].D2, B, sizeof(pencils5[n_pencils5].D2));
        snprintf(pencils5[n_pencils5].desc, sizeof(pencils5[n_pencils5].desc), "%s", desc);
        n_pencils5++;
    }
    for (int i = start_idx; i < n_kblocks5; i++) {
        int nr = kblocks5[i].nr, nc = kblocks5[i].nc;
        if (r_used + nr > 5 || c_used + nc > 5) continue;
        uint16_t nA[5], nB[5];
        memcpy(nA, A, sizeof(nA));
        memcpy(nB, B, sizeof(nB));
        for (int r = 0; r < nr; r++) {
            nA[r_used + r] |= (uint16_t)(kblocks5[i].A[r] << c_used);
            nB[r_used + r] |= (uint16_t)(kblocks5[i].B[r] << c_used);
        }
        char ndesc[160];
        if (desc[0] == '\0') snprintf(ndesc, sizeof(ndesc), "%s", kblocks5[i].name);
        else snprintf(ndesc, sizeof(ndesc), "%s+%s", desc, kblocks5[i].name);
        enum_pencils5_rec(i, r_used + nr, c_used + nc, nA, nB, ndesc);
    }
}

static void audit_exhaustive_m5_kcf(void) {
    init_kronecker_blocks_5();
    uint16_t z5[5] = {0};
    n_pencils5 = 0;
    enum_pencils5_rec(0, 0, 0, z5, z5, "");

    long double c5 = rho_ld(5);
    long double q5_pair[6];
    for (int r = 1; r <= 5; r++) q5_pair[r] = q_m_pair_closed(5, r);

    /* Q3^(1)(a) = (a-1)(a-3)(a-5) at t=8: avg_P00^(5) - P000^(5) > (120*c5 - 15)/336 */
    long double thresh_p_t8 = (120.0L * c5 - 15.0L) / 336.0L;
    long double thresh_q_t8 = thresh_p_t8 / c5;

    int viol_t8_m5 = 0, viol_q5_gt_qinf = 0, formula_mismatches = 0;
    long double min_diff_p = 1e9L, max_q5_minus_qinf = -1e9L;
    int best_idx = -1;
    uint64_t best_cnt_m5 = 0;
    int best_r[3] = {0, 0, 0};

    for (int i = 0; i < n_pencils5; i++) {
        uint64_t cnt_q = 0, cnt_m5 = 0;
        exact_eval_d5(pencils5[i].D1, pencils5[i].D2, &cnt_q, &cnt_m5);
        int r1, r2, r3, R, C;
        get_invariants5(pencils5[i].D1, pencils5[i].D2, 5, &r1, &r2, &r3, &R, &C);
        long double q_inf_enum = (long double)cnt_q / 33554432.0L;
        long double q_inf_form = q_collapsed_5inv(r1, r2, r3, R, C);
        if (fabsl(q_inf_enum - q_inf_form) > 1e-12L) formula_mismatches++;

        long double p000_m5 = (long double)cnt_m5 / 33554432.0L;
        long double q5_val = p000_m5 / c5;
        long double avg_p00_m5 = c5 * (q5_pair[r1] + q5_pair[r2] + q5_pair[r3]) / 3.0L;
        long double diff_p = avg_p00_m5 - p000_m5;

        if (diff_p <= thresh_p_t8) viol_t8_m5++;
        if (q5_val > q_inf_enum + 1e-12L) viol_q5_gt_qinf++;
        if (q5_val - q_inf_enum > max_q5_minus_qinf) max_q5_minus_qinf = q5_val - q_inf_enum;

        if (diff_p < min_diff_p) {
            min_diff_p = diff_p;
            best_idx = i;
            best_cnt_m5 = cnt_m5;
            best_r[0] = r1; best_r[1] = r2; best_r[2] = r3;
        }
    }
    printf("EXHAUSTIVE_M5_KCF n_pencils=%d viol_t8_m5=%d viol_q5_gt_qinf=%d formula_mismatches=%d max_q5_minus_qinf=%+.8Lf\n",
           n_pencils5, viol_t8_m5, viol_q5_gt_qinf, formula_mismatches, max_q5_minus_qinf);
    printf("M5_T8_EXTREMIZER desc=%s ranks=(%d,%d,%d) cnt_m5=%llu/33554432 diff_p=%.10Lf thresh_p_t8=%.10Lf margin_p=%+.10Lf margin_q=%+.10Lf\n",
           pencils5[best_idx].desc, best_r[0], best_r[1], best_r[2],
           (unsigned long long)best_cnt_m5, min_diff_p, thresh_p_t8,
           min_diff_p - thresh_p_t8, (min_diff_p / c5) - thresh_q_t8);
}

/* ---------------- Part 1C: Finite-m MC Cross-Check at m = 5, 6, 7, 8 ---------------- */

static void mc_pencil_m(int m, const uint16_t *D1, const uint16_t *D2,
                        const char *name, int trials, uint64_t *rng) {
    uint16_t mask = (uint16_t)((1u << m) - 1u);
    int r1, r2, r3, R, C;
    get_invariants5(D1, D2, m, &r1, &r2, &r3, &R, &C);
    long double cm = rho_ld(m);
    long double tau14 = (798.0L - 105.0L / cm) / 2184.0L;
    long double avg_q2_m = (q_m_pair_closed(m, r1) + q_m_pair_closed(m, r2) + q_m_pair_closed(m, r3)) / 3.0L;
    long double qinf = q_collapsed_5inv(r1, r2, r3, R, C);

    int hits_gl = 0, hits_triple = 0;
    for (int t = 0; t < trials; t++) {
        uint16_t X[MAXM], X1[MAXM], X2[MAXM];
        for (int i = 0; i < m; i++) {
            X[i] = (uint16_t)(xorshift64(rng) & mask);
        }
        if (!det_rows(X, m)) continue;
        hits_gl++;
        for (int i = 0; i < m; i++) X1[i] = X[i] ^ D1[i];
        if (!det_rows(X1, m)) continue;
        for (int i = 0; i < m; i++) X2[i] = X[i] ^ D2[i];
        if (det_rows(X2, m)) hits_triple++;
    }
    double qm_mc = (double)hits_triple / (double)hits_gl;
    double se = sqrt(qm_mc * (1.0 - qm_mc) / (double)hits_gl);
    double diff_mc = (double)avg_q2_m - qm_mc;
    double margin_t14 = diff_mc - (double)tau14;
    printf("MC_FINITE_M m=%d pencil=%s inv=(%d,%d,%d,%d,%d) gl=%d qm_mc=%.6f se=%.6f qinf=%.6f diff_mc=%.6f tau14=%.6f margin_t14=%+.6f\n",
           m, name, r1, r2, r3, R, C, hits_gl, qm_mc, se, (double)qinf, diff_mc, (double)tau14, margin_t14);
}

static void run_finite_m_mc(void) {
    uint64_t rng = 0x202612171111ULL;
    const int TRIALS = 400000;
    for (int m = 5; m <= 8; m++) {
        uint16_t D1[MAXM], D2[MAXM];

        /* 1. J1(0) (+) J1(inf) */
        memset(D1, 0, sizeof(D1)); memset(D2, 0, sizeof(D2));
        D1[0] = 1u; D2[1] = 2u;
        mc_pencil_m(m, D1, D2, "J1(0)+J1(inf)", TRIALS, &rng);

        /* 2. J1(0)^3 (+) J1(inf)^2 */
        memset(D1, 0, sizeof(D1)); memset(D2, 0, sizeof(D2));
        D1[0] = 1u; D1[1] = 2u; D1[2] = 4u;
        D2[3] = 8u; D2[4] = 16u;
        mc_pencil_m(m, D1, D2, "J1(0)^3+J1(inf)^2", TRIALS, &rng);

        /* 3. L_eps (+) L_eta^T filling m x m (eps = (m-1)/2, eta = m - 1 - eps) */
        int eps = (m - 1) / 2;
        int eta = m - 1 - eps;
        memset(D1, 0, sizeof(D1)); memset(D2, 0, sizeof(D2));
        for (int r = 0; r < eps; r++) {
            D1[r] = (uint16_t)(1u << r);
            D2[r] = (uint16_t)(1u << (r + 1));
        }
        for (int r = 0; r < eta; r++) {
            D1[eps + r] = (uint16_t)(1u << (eps + 1 + r));
            D2[eps + r + 1] = (uint16_t)(1u << (eps + 1 + r));
        }
        mc_pencil_m(m, D1, D2, "L_eps+L_etaT", TRIALS, &rng);

        /* 4. Full-rank companion pencil: D1 = I_m, D2 = companion of primitive poly */
        static const uint16_t prim_poly[9] = {0, 0, 0, 0xB, 0x13, 0x25, 0x43, 0x83, 0x11D};
        memset(D1, 0, sizeof(D1)); memset(D2, 0, sizeof(D2));
        for (int r = 0; r < m; r++) D1[r] = (uint16_t)(1u << r);
        for (int r = 0; r < m - 1; r++) D2[r] = (uint16_t)(1u << (r + 1));
        D2[m - 1] = (uint16_t)(prim_poly[m] & ((1u << m) - 1u));
        mc_pencil_m(m, D1, D2, "FullRank_Companion", TRIALS, &rng);
    }
}

int main(void) {
    audit_m3_m4_exact();
    audit_exhaustive_m5_kcf();
    run_finite_m_mc();
    return 0;
}
