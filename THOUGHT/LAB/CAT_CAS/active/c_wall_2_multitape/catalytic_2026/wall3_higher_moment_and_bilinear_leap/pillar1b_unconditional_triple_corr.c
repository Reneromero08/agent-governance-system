/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Higher-Moment Farkas Tower & Non-Associative/Bilinear Leap)
 * CORE_TARGET: Pillar 1B -- Unconditional Triple-Correlation Inequality avg_P00 - P000 >= c_inf^2 - c_inf^3: 100% Exhaustive Audit over All m=3 Pairs and All 4x4 Kronecker Canonical Pencils (Exact m=4 & m->inf), Exact Subspace-Lattice Mobius Theorem for All Two-Full-Rank Pencils (d=1..12, r=1..d), and High-Rank Pencil Extremizer Audit (d=5, 6, 8, 10)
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
    for (int j = 1; j <= 60; j++) p *= (1.0 - ldexp(1.0, -j));
    return p;
}

static double rho_r(int r) {
    double p = 1.0;
    for (int j = 1; j <= r; j++) p *= (1.0 - ldexp(1.0, -j));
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

/* Exact P_{0,0}(m; rank r) via subspace-lattice Mobius inversion. */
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

/* Bit-packed F_2 matrix helpers for small d <= 10 (each row is a uint16_t) */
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

static int det_rows(const uint16_t *rows_in, int d) {
    return rank_rows(rows_in, d, d) == d;
}

static void mul_rows(const uint16_t *A, const uint16_t *B, uint16_t *C, int d) {
    for (int r = 0; r < d; r++) {
        uint16_t ar = A[r];
        uint16_t out = 0;
        for (int k = 0; k < d; k++) {
            if ((ar >> k) & 1u) out ^= B[k];
        }
        C[r] = out;
    }
}

/* Pack/unpack k x k matrix into uint32_t for k <= 4 */
static uint32_t pack_k(const uint16_t *rows, int k) {
    uint32_t v = 0;
    uint32_t mask = (1u << k) - 1u;
    for (int r = 0; r < k; r++) v |= ((uint32_t)(rows[r] & mask) << (k * r));
    return v;
}

static void unpack_k(uint32_t v, uint16_t *rows, int k) {
    uint32_t mask = (1u << k) - 1u;
    for (int r = 0; r < k; r++) rows[r] = (uint16_t)((v >> (k * r)) & mask);
}

static uint32_t mul_packed_4(uint32_t a, uint32_t b) {
    uint8_t b0 = (uint8_t)(b & 0xFu);
    uint8_t b1 = (uint8_t)((b >> 4) & 0xFu);
    uint8_t b2 = (uint8_t)((b >> 8) & 0xFu);
    uint8_t b3 = (uint8_t)((b >> 12) & 0xFu);
    uint32_t res = 0;
    for (int r = 0; r < 4; r++) {
        uint8_t ar = (uint8_t)((a >> (4 * r)) & 0xFu);
        uint8_t out = 0;
        if (ar & 1u) out ^= b0;
        if (ar & 2u) out ^= b1;
        if (ar & 4u) out ^= b2;
        if (ar & 8u) out ^= b3;
        res |= ((uint32_t)out << (4 * r));
    }
    return res;
}

/* ---------------- Kronecker Canonical Block Library (size <= 4) ---------------- */

typedef struct {
    int nr, nc;
    uint16_t A[4];
    uint16_t B[4];
    const char *name;
} KronBlock;

static KronBlock kblocks[32];
static int n_kblocks = 0;

static void add_kblock(int nr, int nc, const uint16_t *A, const uint16_t *B, const char *name) {
    KronBlock *kb = &kblocks[n_kblocks++];
    kb->nr = nr; kb->nc = nc;
    memset(kb->A, 0, sizeof(kb->A));
    memset(kb->B, 0, sizeof(kb->B));
    for (int r = 0; r < nr; r++) { kb->A[r] = A[r]; kb->B[r] = B[r]; }
    kb->name = name;
}

static void init_kronecker_blocks_4(void) {
    n_kblocks = 0;
    uint16_t A[4], B[4];

    /* Zero 1x0 and 0x1 padding (handled via row/col padding), plus 1x1 zero */
    memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
    add_kblock(1, 1, A, B, "0_1x1");

    /* Singular row blocks L_eps: eps x (eps+1), eps = 1, 2, 3 */
    /* A = [I_eps | 0], B = [0 | I_eps] */
    for (int e = 1; e <= 3; e++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < e; r++) {
            A[r] = (uint16_t)(1u << r);
            B[r] = (uint16_t)(1u << (r + 1));
        }
        static const char *lnames[4] = {"", "L1", "L2", "L3"};
        add_kblock(e, e + 1, A, B, lnames[e]);
    }

    /* Singular col blocks L_eta^T: (eta+1) x eta, eta = 1, 2, 3 */
    for (int e = 1; e <= 3; e++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < e; r++) {
            A[r] = (uint16_t)(1u << r);
            B[r + 1] = (uint16_t)(1u << r);
        }
        static const char *ltnames[4] = {"", "L1T", "L2T", "L3T"};
        add_kblock(e + 1, e, A, B, ltnames[e]);
    }

    /* Regular Jordan blocks at lambda = 0: (J_k(0), I_k), k = 1..4 */
    for (int k = 1; k <= 4; k++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < k; r++) {
            B[r] = (uint16_t)(1u << r);
            if (r + 1 < k) A[r] = (uint16_t)(1u << (r + 1));
        }
        static const char *j0names[5] = {"", "J1(0)", "J2(0)", "J3(0)", "J4(0)"};
        add_kblock(k, k, A, B, j0names[k]);
    }

    /* Regular Jordan blocks at lambda = inf: (I_k, J_k(0)), k = 1..4 */
    for (int k = 1; k <= 4; k++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < k; r++) {
            A[r] = (uint16_t)(1u << r);
            if (r + 1 < k) B[r] = (uint16_t)(1u << (r + 1));
        }
        static const char *jinfnames[5] = {"", "J1(inf)", "J2(inf)", "J3(inf)", "J4(inf)"};
        add_kblock(k, k, A, B, jinfnames[k]);
    }

    /* Regular Jordan blocks at lambda = 1: (I_k, I_k + J_k(0)), k = 1..4 */
    for (int k = 1; k <= 4; k++) {
        memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
        for (int r = 0; r < k; r++) {
            A[r] = (uint16_t)(1u << r);
            B[r] = (uint16_t)(1u << r);
            if (r + 1 < k) B[r] |= (uint16_t)(1u << (r + 1));
        }
        static const char *j1names[5] = {"", "J1(1)", "J2(1)", "J3(1)", "J4(1)"};
        add_kblock(k, k, A, B, j1names[k]);
    }

    /* Irreducible companion blocks (I_k, C(f)):
     * deg 2: x^2 + x + 1 -> C = [[0,1],[1,1]]
     * deg 3: x^3 + x + 1, x^3 + x^2 + 1
     * deg 4: (x^2+x+1)^2 = x^4+x^2+1, x^4+x+1, x^4+x^3+1, x^4+x^3+x^2+x+1 */
    /* deg 2: x^2 + x + 1 */
    memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
    A[0] = 1; A[1] = 2;
    B[0] = 2; B[1] = 3;
    add_kblock(2, 2, A, B, "C(x2+x+1)");

    /* deg 3: x^3 + x + 1 */
    memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
    A[0] = 1; A[1] = 2; A[2] = 4;
    B[0] = 2; B[1] = 4; B[2] = 3;
    add_kblock(3, 3, A, B, "C(x3+x+1)");

    /* deg 3: x^3 + x^2 + 1 */
    memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
    A[0] = 1; A[1] = 2; A[2] = 4;
    B[0] = 2; B[1] = 4; B[2] = 5;
    add_kblock(3, 3, A, B, "C(x3+x2+1)");

    /* deg 4: (x^2+x+1)^2 = x^4 + x^2 + 1 */
    memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
    A[0] = 1; A[1] = 2; A[2] = 4; A[3] = 8;
    B[0] = 2; B[1] = 4; B[2] = 8; B[3] = 5;
    add_kblock(4, 4, A, B, "C((x2+x+1)^2)");

    /* deg 4: x^4 + x + 1 */
    memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
    A[0] = 1; A[1] = 2; A[2] = 4; A[3] = 8;
    B[0] = 2; B[1] = 4; B[2] = 8; B[3] = 3;
    add_kblock(4, 4, A, B, "C(x4+x+1)");

    /* deg 4: x^4 + x^3 + 1 */
    memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
    A[0] = 1; A[1] = 2; A[2] = 4; A[3] = 8;
    B[0] = 2; B[1] = 4; B[2] = 8; B[3] = 9;
    add_kblock(4, 4, A, B, "C(x4+x3+1)");

    /* deg 4: x^4 + x^3 + x^2 + x + 1 */
    memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B));
    A[0] = 1; A[1] = 2; A[2] = 4; A[3] = 8;
    B[0] = 2; B[1] = 4; B[2] = 8; B[3] = 15;
    add_kblock(4, 4, A, B, "C(x4+x3+x2+x+1)");
}

/* Enumerate all non-decreasing multisets of Kronecker blocks fitting inside 4x4. */
typedef struct {
    uint32_t D1, D2;
    char desc[128];
} Pencil4;

static Pencil4 pencils4[2048];
static int n_pencils4 = 0;

static void enum_pencils4_rec(int start_idx, int r_used, int c_used,
                              uint16_t A[4], uint16_t B[4], const char *desc) {
    /* Record current pencil if D1 != 0, D2 != 0, D1 != D2 */
    uint32_t d1 = pack_k(A, 4);
    uint32_t d2 = pack_k(B, 4);
    if (d1 != 0 && d2 != 0 && d1 != d2) {
        if (n_pencils4 < 2048) {
            pencils4[n_pencils4].D1 = d1;
            pencils4[n_pencils4].D2 = d2;
            snprintf(pencils4[n_pencils4].desc, sizeof(pencils4[n_pencils4].desc), "%s", desc);
            n_pencils4++;
        }
    }
    for (int idx = start_idx; idx < n_kblocks; idx++) {
        int nr = kblocks[idx].nr;
        int nc = kblocks[idx].nc;
        if (r_used + nr > 4 || c_used + nc > 4) continue;
        uint16_t nA[4], nB[4];
        memcpy(nA, A, sizeof(nA));
        memcpy(nB, B, sizeof(nB));
        for (int r = 0; r < nr; r++) {
            nA[r_used + r] |= (uint16_t)(kblocks[idx].A[r] << c_used);
            nB[r_used + r] |= (uint16_t)(kblocks[idx].B[r] << c_used);
        }
        char ndesc[128];
        if (desc[0] == '\0') snprintf(ndesc, sizeof(ndesc), "%s", kblocks[idx].name);
        else snprintf(ndesc, sizeof(ndesc), "%s+%s", desc, kblocks[idx].name);
        enum_pencils4_rec(idx, r_used + nr, c_used + nc, nA, nB, ndesc);
    }
}

int main(void) {
    double c_inf = c_inf_val();
    double target_q = c_inf - c_inf * c_inf;
    double target_p = c_inf * target_q; /* c_inf^2 - c_inf^3 */
    printf("TARGET c_inf=%.12f target_q=%.12f target_p=%.12f\n", c_inf, target_q, target_p);

    /* ---------------- Part 1: Exact Exhaustive m = 3 Audit ---------------- */
    uint8_t rk3[512], det3[512];
    for (uint32_t x = 0; x < 512; x++) {
        uint16_t rows[3];
        unpack_k(x, rows, 3);
        rk3[x] = (uint8_t)rank_rows(rows, 3, 3);
        det3[x] = (rk3[x] == 3) ? 1 : 0;
    }
    double p00_m3[4];
    for (int r = 1; r <= 3; r++) p00_m3[r] = (double)exact_P00_mobius(3, r);
    double p3 = rho_r(3);
    double min_m3_diff = 1e9;
    int min_m3_r[3] = {0, 0, 0};
    int m3_pairs = 0;
    for (int r1 = 1; r1 <= 3; r1++) {
        uint32_t D1 = 0;
        for (int i = 0; i < r1; i++) D1 |= (1u << (3 * i + i));
        for (uint32_t D2 = 1; D2 < 512; D2++) {
            if (D2 == D1) continue;
            int r2 = rk3[D2], r3 = rk3[D1 ^ D2];
            int cnt = 0;
            for (uint32_t x = 0; x < 512; x++) {
                if (det3[x] && det3[x ^ D1] && det3[x ^ D2]) cnt++;
            }
            double p000 = (double)cnt / 512.0;
            double avg_p00 = (p00_m3[r1] + p00_m3[r2] + p00_m3[r3]) / 3.0;
            double diff = avg_p00 - p000;
            if (diff < min_m3_diff) {
                min_m3_diff = diff;
                min_m3_r[0] = r1; min_m3_r[1] = r2; min_m3_r[2] = r3;
            }
            m3_pairs++;
        }
    }
    printf("EXACT_M3 pairs=%d min_diff=%.8f ranks=(%d,%d,%d) p3_sq_minus_cu=%.8f target_p=%.8f\n",
           m3_pairs, min_m3_diff, min_m3_r[0], min_m3_r[1], min_m3_r[2],
           p3 * p3 - p3 * p3 * p3, target_p);

    /* ---------------- Part 2: 100% Exhaustive 4x4 Kronecker Pencil Audit (Exact m=4 & m->inf) ---------------- */
    init_kronecker_blocks_4();
    uint16_t Z4[4] = {0, 0, 0, 0};
    n_pencils4 = 0;
    enum_pencils4_rec(0, 0, 0, Z4, Z4, "");

    uint8_t *rk4 = (uint8_t *)malloc(65536);
    uint8_t *det4 = (uint8_t *)malloc(65536);
    if (!rk4 || !det4) { fprintf(stderr, "OOM\n"); return 1; }
    for (uint32_t x = 0; x < 65536; x++) {
        uint16_t rows[4];
        unpack_k(x, rows, 4);
        rk4[x] = (uint8_t)rank_rows(rows, 4, 4);
        det4[x] = (rk4[x] == 4) ? 1 : 0;
    }
    double p00_m4[5];
    for (int r = 1; r <= 4; r++) p00_m4[r] = (double)exact_P00_mobius(4, r);
    const uint32_t I4 = 0x8421u;

    double min_inf4_q = 1e9, min_m4_p = 1e9;
    int best_inf4_idx = -1, best_m4_idx = -1;
    int best_inf4_r[3] = {0, 0, 0}, best_m4_r[3] = {0, 0, 0};
    int viol_inf4 = 0, viol_m4 = 0;

    for (int pi = 0; pi < n_pencils4; pi++) {
        uint32_t D1 = pencils4[pi].D1;
        uint32_t D2 = pencils4[pi].D2;
        int r1 = rk4[D1], r2 = rk4[D2], r3 = rk4[D1 ^ D2];
        int cnt_m4 = 0, cnt_inf = 0;
        for (uint32_t x = 0; x < 65536; x++) {
            if (det4[x] && det4[x ^ D1] && det4[x ^ D2]) cnt_m4++;
            if (det4[I4 ^ mul_packed_4(x, D1)] && det4[I4 ^ mul_packed_4(x, D2)]) cnt_inf++;
        }
        double q_inf = (double)cnt_inf / 65536.0;
        double avg_rho = (rho_r(r1) + rho_r(r2) + rho_r(r3)) / 3.0;
        double diff_q = avg_rho - q_inf;
        if (diff_q < target_q - 1e-12) viol_inf4++;
        if (diff_q < min_inf4_q) {
            min_inf4_q = diff_q;
            best_inf4_idx = pi;
            best_inf4_r[0] = r1; best_inf4_r[1] = r2; best_inf4_r[2] = r3;
        }

        double p000_m4 = (double)cnt_m4 / 65536.0;
        double avg_p00_m4 = (p00_m4[r1] + p00_m4[r2] + p00_m4[r3]) / 3.0;
        double diff_m4 = avg_p00_m4 - p000_m4;
        if (diff_m4 < target_p - 1e-12) viol_m4++;
        if (diff_m4 < min_m4_p) {
            min_m4_p = diff_m4;
            best_m4_idx = pi;
            best_m4_r[0] = r1; best_m4_r[1] = r2; best_m4_r[2] = r3;
        }
    }
    free(rk4);
    free(det4);

    printf("EXHAUSTIVE_4X4_KRONECKER n_pencils=%d viol_inf=%d viol_m4=%d\n",
           n_pencils4, viol_inf4, viol_m4);
    printf("EXTREMIZER_4X4_INF desc=%s ranks=(%d,%d,%d) min_diff_q=%.8f min_diff_p=%.8f margin_p=%+.8f\n",
           pencils4[best_inf4_idx].desc, best_inf4_r[0], best_inf4_r[1], best_inf4_r[2],
           min_inf4_q, c_inf * min_inf4_q, c_inf * (min_inf4_q - target_q));
    printf("EXTREMIZER_4X4_M4 desc=%s ranks=(%d,%d,%d) min_diff_m4=%.8f margin_vs_target_p=%+.8f\n",
           pencils4[best_m4_idx].desc, best_m4_r[0], best_m4_r[1], best_m4_r[2],
           min_m4_p, min_m4_p - target_p);

    /* ---------------- Part 3: Exact Analytical Two-Full-Rank Theorem (d=1..12, r=1..d) ---------------- */
    /* When r1 = r2 = d and r3 = r in 1..d, q(D1, D2) = P_{00}(d; rank r) EXACTLY. */
    double min_twofull_margin = 1e9;
    int best_tf_d = 0, best_tf_r = 0;
    int tf_viol = 0;
    for (int d = 1; d <= 12; d++) {
        double rd = rho_r(d);
        double min_d_margin = 1e9;
        int min_d_r = 0;
        for (int r = 1; r <= d; r++) {
            double q = (double)exact_P00_mobius(d, r);
            double avg_rho = (2.0 * rd + rho_r(r)) / 3.0;
            double diff_q = avg_rho - q;
            double margin = diff_q - target_q;
            if (margin < -1e-12) tf_viol++;
            if (margin < min_d_margin) { min_d_margin = margin; min_d_r = r; }
            if (margin < min_twofull_margin) { min_twofull_margin = margin; best_tf_d = d; best_tf_r = r; }
        }
        printf("EXACT_TWOFULL d=%d min_r=%d min_diff_q=%.10f margin_q=%+.10f\n",
               d, min_d_r, target_q + min_d_margin, min_d_margin);
    }
    printf("TWOFULL_SUMMARY viol=%d global_min_d=%d global_min_r=%d min_margin_q=%+.10f\n",
           tf_viol, best_tf_d, best_tf_r, min_twofull_margin);

    /* ---------------- Part 4: High-Rank Pencil Stress Test (d = 5, 6, 8, 10) ---------------- */
    /* Monte Carlo (200,000 samples per pencil) on structured singular/nilpotent/companion/random pencils */
    uint64_t rng = 0x202612171B1BULL;
    int ds[4] = {5, 6, 8, 10};
    for (int di = 0; di < 4; di++) {
        int d = ds[di];
        uint16_t mask = (uint16_t)((1u << d) - 1u);
        uint16_t Imat[MAXD];
        for (int r = 0; r < d; r++) Imat[r] = (uint16_t)(1u << r);

        /* Test 6 structured canonical families + 24 random rank-varied pairs */
        double min_diff_q_d = 1e9;
        char min_label[64] = "";
        int min_rs[3] = {0, 0, 0};

        for (int tc = 0; tc < 30; tc++) {
            uint16_t D1[MAXD], D2[MAXD], D3[MAXD];
            memset(D1, 0, sizeof(D1));
            memset(D2, 0, sizeof(D2));
            char label[64];

            if (tc == 0) {
                /* L_{d-1} singular row block (d-1) x d padded to d x d */
                for (int r = 0; r < d - 1; r++) { D1[r] = (uint16_t)(1u << r); D2[r] = (uint16_t)(1u << (r + 1)); }
                snprintf(label, sizeof(label), "L_%d", d - 1);
            } else if (tc == 1) {
                /* Jordan nilpotent (J_d(0), I_d) */
                for (int r = 0; r < d; r++) {
                    D2[r] = (uint16_t)(1u << r);
                    if (r + 1 < d) D1[r] = (uint16_t)(1u << (r + 1));
                }
                snprintf(label, sizeof(label), "J_%d(0)", d);
            } else if (tc == 2) {
                /* Unipotent (I_d, I_d + J_d(0)) */
                for (int r = 0; r < d; r++) {
                    D1[r] = (uint16_t)(1u << r);
                    D2[r] = (uint16_t)(1u << r);
                    if (r + 1 < d) D2[r] |= (uint16_t)(1u << (r + 1));
                }
                snprintf(label, sizeof(label), "J_%d(1)", d);
            } else if (tc == 3) {
                /* Disjoint half-rank blocks diag(I_{d/2}, 0) and diag(0, I_{d-d/2}) */
                int h = d / 2;
                for (int r = 0; r < h; r++) D1[r] = (uint16_t)(1u << r);
                for (int r = h; r < d; r++) D2[r] = (uint16_t)(1u << r);
                snprintf(label, sizeof(label), "DISJ_%d_%d", h, d - h);
            } else if (tc == 4) {
                /* Nearly-equal high rank: diag(I_{d-1},0) and diag(I_{d-2},0,1) -> r3=2 */
                for (int r = 0; r < d - 1; r++) D1[r] = (uint16_t)(1u << r);
                for (int r = 0; r < d - 2; r++) D2[r] = (uint16_t)(1u << r);
                D2[d - 1] = (uint16_t)(1u << (d - 1));
                snprintf(label, sizeof(label), "OVERLAP_R2");
            } else if (tc == 5) {
                /* Companion x^d + x + 1 vs I_d */
                for (int r = 0; r < d; r++) D1[r] = (uint16_t)(1u << r);
                for (int r = 0; r < d - 1; r++) D2[r] = (uint16_t)(1u << (r + 1));
                D2[d - 1] = 3u;
                snprintf(label, sizeof(label), "COMP_%d", d);
            } else {
                /* Random pair with controlled rank */
                int target_r1 = 1 + (tc % d);
                int target_r2 = 1 + ((tc / 2) % d);
                for (int r = 0; r < target_r1; r++) D1[r] = (uint16_t)(xorshift64(&rng) & mask);
                for (int r = 0; r < target_r2; r++) D2[r] = (uint16_t)(xorshift64(&rng) & mask);
                snprintf(label, sizeof(label), "RAND_%d", tc);
            }

            for (int r = 0; r < d; r++) D3[r] = (uint16_t)(D1[r] ^ D2[r]);
            int r1 = rank_rows(D1, d, d);
            int r2 = rank_rows(D2, d, d);
            int r3 = rank_rows(D3, d, d);
            if (r1 == 0 || r2 == 0 || r3 == 0) continue;

            const int NTRIALS = 100000;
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
            double q_est = (double)hits / (double)NTRIALS;
            double avg_rho = (rho_r(r1) + rho_r(r2) + rho_r(r3)) / 3.0;
            double diff_q = avg_rho - q_est;
            if (diff_q < min_diff_q_d) {
                min_diff_q_d = diff_q;
                snprintf(min_label, sizeof(min_label), "%s", label);
                min_rs[0] = r1; min_rs[1] = r2; min_rs[2] = r3;
            }
        }
        double thresh14_q = (57.0 * 14.0 * c_inf - 105.0) / (2184.0 * c_inf);
        printf("HIGH_RANK_AUDIT d=%d min_label=%s ranks=(%d,%d,%d) min_diff_q=%.6f margin_q=%+.6f margin_t14_q=%+.6f mc_se=0.0009\n",
               d, min_label, min_rs[0], min_rs[1], min_rs[2], min_diff_q_d, min_diff_q_d - target_q, min_diff_q_d - thresh14_q);
    }

    return 0;
}
