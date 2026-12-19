/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Triple-Correlation Proof & Non-Uniform Gluing Leap)
 * CORE_TARGET: Pillar 2B -- High-Speed C99 Exact Degree-2 Linear-Collapse + Hard det-sum=1 Invariant Search (with SA + Low-Rank-M Escape & Exact S14/S20 Self-Test) for m=5 (t=12) and m=6 (t=18) Initialized from Hybrid Block-Glued Cores
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng_st = 0x202612172B2B2B2BULL;

static inline uint64_t xorshift64(void) {
    uint64_t x = rng_st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_st = x;
    return x;
}

static inline double rand_u01(void) {
    return (double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0);
}

static uint8_t det3_lut[512];
static uint8_t det4_lut[65536];

static uint8_t det_small(const uint8_t *rows_in, int k) {
    uint8_t a[6];
    for (int i = 0; i < k; i++) a[i] = rows_in[i];
    for (int c = 0; c < k; c++) {
        int piv = -1;
        for (int r = c; r < k; r++) if ((a[r] >> c) & 1u) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != c) { uint8_t t = a[c]; a[c] = a[piv]; a[piv] = t; }
        for (int r = c + 1; r < k; r++) if ((a[r] >> c) & 1u) a[r] ^= a[c];
    }
    return 1;
}

static void init_luts(void) {
    for (uint32_t x = 0; x < 512; x++) {
        uint8_t r[3] = {(uint8_t)(x & 7u), (uint8_t)((x >> 3) & 7u), (uint8_t)((x >> 6) & 7u)};
        det3_lut[x] = det_small(r, 3);
    }
    for (uint32_t x = 0; x < 65536; x++) {
        uint8_t r[4] = {
            (uint8_t)(x & 15u), (uint8_t)((x >> 4) & 15u),
            (uint8_t)((x >> 8) & 15u), (uint8_t)((x >> 12) & 15u)
        };
        det4_lut[x] = det_small(r, 4);
    }
}

static inline uint8_t det5_u32(uint32_t x) {
    uint8_t r[5];
    for (int i = 0; i < 5; i++) r[i] = (uint8_t)((x >> (5 * i)) & 31u);
    return det_small(r, 5);
}

static inline uint8_t det6_u64(uint64_t x) {
    uint8_t r[6];
    for (int i = 0; i < 6; i++) r[i] = (uint8_t)((x >> (6 * i)) & 63u);
    return det_small(r, 6);
}

/* ---------------- Canonical Building Blocks for Hybrid Core Seeding ---------------- */

static void mat_mul_u8(const uint8_t *A, const uint8_t *B, uint8_t *C, int k) {
    for (int r = 0; r < k; r++) {
        uint8_t out = 0;
        for (int j = 0; j < k; j++) if ((A[r] >> j) & 1u) out ^= B[j];
        C[r] = out;
    }
}

static void build_s4(uint8_t out[4][2]) {
    uint8_t d[4][2] = {{0, 0}, {1, 2}, {2, 3}, {3, 1}};
    memcpy(out, d, sizeof(d));
}

static void build_odd_k(int k, uint8_t out[][6]) {
    int N = (1 << k) - 1;
    uint8_t g[6] = {0};
    for (int r = 0; r < k - 1; r++) g[r] = (uint8_t)(1u << (r + 1));
    g[k - 1] = 3u;
    uint8_t pw[8][6];
    memset(pw, 0, sizeof(pw));
    for (int r = 0; r < k; r++) pw[0][r] = (uint8_t)(1u << r);
    for (int i = 1; i < N; i++) mat_mul_u8(pw[i - 1], g, pw[i], k);

    uint8_t E1[6] = {0}, E2[6] = {0};
    for (int r = 0; r < k - 1; r++) E1[r] = (uint8_t)(1u << r);
    E2[k - 1] = (uint8_t)(1u << (k - 1));
    uint8_t mkm1 = (uint8_t)((1u << (k - 1)) - 1u);

    int idx = 0;
    for (int i = 0; i < N; i++) {
        uint8_t t1[6], tl1[6], t2[6], tl2[6];
        mat_mul_u8(pw[i], E1, t1, k); mat_mul_u8(t1, pw[i], tl1, k);
        mat_mul_u8(pw[i], E2, t2, k); mat_mul_u8(t2, pw[i], tl2, k);
        memset(out[idx], 0, 6);
        memset(out[idx + 1], 0, 6);
        for (int r = 0; r < k; r++) {
            uint8_t tr = (uint8_t)((pw[i][r] & mkm1) << k);
            out[idx][r] = (uint8_t)(tl1[r] | tr);
            out[idx + 1][r] = (uint8_t)(tl2[r] | tr);
        }
        for (int r = 0; r < k - 1; r++) {
            out[idx][k + r] = pw[i][r];
            out[idx + 1][k + r] = pw[i][r];
        }
        idx += 2;
    }
}

static void build_alt4_s8(uint8_t out[8][4]) {
    uint8_t P[4] = {1u, 4u, 8u, 6u}, PT[4] = {0};
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++)
            if ((P[r] >> c) & 1u) PT[c] |= (uint8_t)(1u << r);
    uint8_t A[4] = {2u, 1u, 8u, 4u};
    memset(out[0], 0, 4);
    for (int k = 1; k < 8; k++) {
        memcpy(out[k], A, 4);
        uint8_t tmp[4], nxt[4];
        mat_mul_u8(P, A, tmp, 4);
        mat_mul_u8(tmp, PT, nxt, 4);
        memcpy(A, nxt, 4);
    }
}

static void build_s20_m6(uint8_t out[20][6], uint8_t S6[6][6]) {
    uint8_t g[3] = {2u, 4u, 3u};
    uint8_t pw[7][3];
    memset(pw, 0, sizeof(pw));
    pw[0][0] = 1u; pw[0][1] = 2u; pw[0][2] = 4u;
    for (int i = 1; i < 7; i++) mat_mul_u8(pw[i - 1], g, pw[i], 3);
    int idx = 0;
    for (int i = 0; i < 7; i++) {
        int i2 = (2 * i) % 7;
        for (int r = 0; r < 3; r++) {
            uint8_t yr = (uint8_t)(pw[i][r] << 3);
            out[idx][r] = yr;
            out[idx + 1][r] = (uint8_t)(pw[i2][r] | yr);
            out[idx][3 + r] = pw[i][r];
            out[idx + 1][3 + r] = pw[i][r];
        }
        idx += 2;
    }
    for (int i = 0; i < 6; i++) {
        for (int r = 0; r < 3; r++) {
            out[idx][r] = S6[i][r];
            out[idx][3 + r] = (uint8_t)(1u << (3 + r));
        }
        idx++;
    }
}

static uint32_t pack5(const uint8_t r[5]) {
    uint32_t v = 0;
    for (int i = 0; i < 5; i++) v |= ((uint32_t)(r[i] & 31u) << (5 * i));
    return v;
}

static uint64_t pack6(const uint8_t r[6]) {
    uint64_t v = 0;
    for (int i = 0; i < 6; i++) v |= ((uint64_t)(r[i] & 63u) << (6 * i));
    return v;
}

/* ---------------- Part A: Exact Degree-2 Linear Collapse at m = 5, t = 12 ---------------- */

static int p5_00[100], p5_01[100], p5_10[100], p5_11[100];
static int sub3_5_r[100][3], sub3_5_c[100][3];
static int sub4_5_r[25][4], sub4_5_c[25][4];

static void init_m5_tables(void) {
    int n = 0;
    for (int r0 = 0; r0 < 5; r0++)
        for (int r1 = r0 + 1; r1 < 5; r1++)
            for (int c0 = 0; c0 < 5; c0++)
                for (int c1 = c0 + 1; c1 < 5; c1++) {
                    p5_00[n] = 5 * r0 + c0; p5_01[n] = 5 * r0 + c1;
                    p5_10[n] = 5 * r1 + c0; p5_11[n] = 5 * r1 + c1;
                    n++;
                }
    int n3 = 0;
    for (int r0 = 0; r0 < 5; r0++)
        for (int r1 = r0 + 1; r1 < 5; r1++)
            for (int r2 = r1 + 1; r2 < 5; r2++)
                for (int c0 = 0; c0 < 5; c0++)
                    for (int c1 = c0 + 1; c1 < 5; c1++)
                        for (int c2 = c1 + 1; c2 < 5; c2++) {
                            sub3_5_r[n3][0] = r0; sub3_5_r[n3][1] = r1; sub3_5_r[n3][2] = r2;
                            sub3_5_c[n3][0] = c0; sub3_5_c[n3][1] = c1; sub3_5_c[n3][2] = c2;
                            n3++;
                        }
    int n4 = 0;
    for (int dr = 0; dr < 5; dr++) {
        for (int dc = 0; dc < 5; dc++) {
            int rp = 0, cp = 0;
            for (int r = 0; r < 5; r++) if (r != dr) sub4_5_r[n4][rp++] = r;
            for (int c = 0; c < 5; c++) if (c != dc) sub4_5_c[n4][cp++] = c;
            n4++;
        }
    }
}

static inline uint32_t m2_5(uint32_t u, int e) {
    return (((u >> p5_00[e]) & 1u) & ((u >> p5_11[e]) & 1u))
         ^ (((u >> p5_01[e]) & 1u) & ((u >> p5_10[e]) & 1u));
}

static int solve_b2_m5(uint32_t M, const uint8_t rhs[100],
                       int *rk_out, uint32_t *x0_out, uint32_t ns_out[25], int *nf_out) {
    uint32_t basis[25];
    memset(basis, 0, sizeof(basis));
    int rk = 0, inc = 0;
    for (int e = 0; e < 100; e++) {
        uint32_t row = 0;
        if ((M >> p5_00[e]) & 1u) row ^= (1u << p5_11[e]);
        if ((M >> p5_11[e]) & 1u) row ^= (1u << p5_00[e]);
        if ((M >> p5_01[e]) & 1u) row ^= (1u << p5_10[e]);
        if ((M >> p5_10[e]) & 1u) row ^= (1u << p5_01[e]);
        uint32_t eq = row | ((uint32_t)rhs[e] << 25);
        while (eq & 0x1FFFFFFu) {
            int col = 31 - __builtin_clz(eq & 0x1FFFFFFu);
            if (basis[col]) eq ^= basis[col];
            else { basis[col] = eq; rk++; eq = 0; break; }
        }
        if (eq >> 25) inc++;
    }
    if (rk_out) *rk_out = rk;
    if (inc > 0 || !x0_out) return inc;
    for (int col = 0; col < 25; col++) {
        if (!basis[col]) continue;
        for (int hi = col + 1; hi < 25; hi++) {
            if (basis[hi] && ((basis[hi] >> col) & 1u)) basis[hi] ^= basis[col];
        }
    }
    uint32_t x0 = 0;
    int nf = 0;
    for (int col = 0; col < 25; col++) {
        if (basis[col]) {
            if ((basis[col] >> 25) & 1u) x0 |= (1u << col);
        } else if (ns_out) {
            uint32_t v = (1u << col);
            for (int p = 0; p < 25; p++) {
                if (basis[p] && ((basis[p] >> col) & 1u)) v |= (1u << p);
            }
            ns_out[nf++] = v;
        }
    }
    *x0_out = x0;
    if (nf_out) *nf_out = nf;
    return 0;
}

static int eval_higher_m5(const uint32_t *S, int t, int *v3_out, int *v4_out) {
    int v3 = 0, v4 = 0;
    for (int e = 0; e < 100; e++) {
        uint8_t s = 0;
        for (int k = 1; k < t; k++) {
            uint32_t m = S[k], sub = 0;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    sub |= (((m >> (5 * sub3_5_r[e][i] + sub3_5_c[e][j])) & 1u) << (3 * i + j));
            s ^= det3_lut[sub];
        }
        if (s) v3++;
    }
    for (int e = 0; e < 25; e++) {
        uint8_t s = 0;
        for (int k = 1; k < t; k++) {
            uint32_t m = S[k], sub = 0;
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    sub |= (((m >> (5 * sub4_5_r[e][i] + sub4_5_c[e][j])) & 1u) << (4 * i + j));
            s ^= det4_lut[sub];
        }
        if (s) v4++;
    }
    if (v3_out) *v3_out = v3;
    if (v4_out) *v4_out = v4;
    return v3 + v4;
}

static int verify_m5_random_B(const uint32_t *S, int t, int n_trials) {
    int fails = 0;
    for (int tr = 0; tr < n_trials; tr++) {
        uint32_t B = (uint32_t)(xorshift64() & 0x1FFFFFFu);
        uint8_t s = 0;
        for (int i = 0; i < t; i++) s ^= det5_u32(S[i] ^ B);
        if (s != 1u) fails++;
    }
    return fails;
}

static void run_m5_t12_search(void) {
    clock_t t0 = clock();
    uint8_t S4[4][2], S6[6][6], S8[8][4], S14[14][6];
    build_s4(S4);
    build_odd_k(2, S6);
    build_alt4_s8(S8);
    build_odd_k(3, S14);

    uint32_t s14_p[14];
    for (int i = 0; i < 14; i++) s14_p[i] = pack5(S14[i]);
    uint32_t sh = s14_p[0];
    for (int i = 0; i < 14; i++) s14_p[i] ^= sh;

    /* Exact self-test: verify solve_b2_m5 recovers (s14_p[12], s14_p[13]) from s14_p[1..11] */
    {
        uint32_t M = 0;
        for (int i = 1; i <= 11; i++) M ^= s14_p[i];
        uint8_t rhs[100];
        for (int e = 0; e < 100; e++) {
            uint32_t s = m2_5(M, e);
            for (int i = 1; i <= 11; i++) s ^= m2_5(s14_p[i], e);
            rhs[e] = (uint8_t)s;
        }
        uint32_t x0 = 0, ns[25];
        int nf = 0, rk = 0;
        int inc = solve_b2_m5(M, rhs, &rk, &x0, ns, &nf);
        int recovered = 0;
        if (inc == 0) {
            for (uint32_t mask = 0; mask < (1u << nf); mask++) {
                uint32_t x12 = x0;
                for (int f = 0; f < nf; f++) if ((mask >> f) & 1u) x12 ^= ns[f];
                uint32_t x13 = M ^ x12;
                if ((x12 == s14_p[12] && x13 == s14_p[13]) || (x12 == s14_p[13] && x13 == s14_p[12])) {
                    recovered = 1;
                }
            }
        }
        int v3 = 0, v4 = 0;
        int vh = eval_higher_m5(s14_p, 14, &v3, &v4);
        int rf = verify_m5_random_B(s14_p, 14, 10000);
        printf("SELF_TEST_S14 m=5 t=14 inc=%d rk=%d nullity=%d recovered=%d higher_viol=%d rand_fail=%d\n",
               inc, rk, nf, recovered, vh, rf);
    }

    uint64_t evals = 0;
    int min_inc = 100;
    int consistent_hits = 0, distinct_hits = 0, det1_hits = 0;
    int best_higher = 125, best_v3 = 100, best_v4 = 25;
    int exact_witnesses = 0;

    const int NRESTARTS = 1200;
    const int NSTEPS = 900;
    for (int rep = 0; rep < NRESTARTS; rep++) {
        uint32_t X[9];
        int mode = rep % 5;
        if (mode == 0) {
            /* Hybrid S4 (+) S6 with non-zero off-diagonal couplings */
            for (int i = 0; i < 9; i++) {
                uint8_t rows[5];
                int a = (int)(xorshift64() % 4u), b = (int)(xorshift64() % 6u);
                rows[0] = (uint8_t)(S4[a][0] | ((xorshift64() & 7u) << 2));
                rows[1] = (uint8_t)(S4[a][1] | ((xorshift64() & 7u) << 2));
                for (int r = 0; r < 3; r++) rows[2 + r] = (uint8_t)((xorshift64() & 3u) | (S6[b][r] << 2));
                X[i] = pack5(rows);
            }
        } else if (mode == 1) {
            /* Hybrid Alt4_S8 (+) S2 border-coupled */
            for (int i = 0; i < 9; i++) {
                uint8_t rows[5];
                int a = (int)(xorshift64() % 8u);
                for (int r = 0; r < 4; r++) rows[r] = (uint8_t)(S8[a][r] | ((xorshift64() & 1u) << 4));
                rows[4] = (uint8_t)(xorshift64() & 31u);
                X[i] = pack5(rows);
            }
        } else if (mode == 2) {
            /* S14 truncated core + light perturbation */
            int perm[13];
            for (int i = 0; i < 13; i++) perm[i] = i + 1;
            for (int i = 12; i > 0; i--) {
                int j = (int)(xorshift64() % (uint64_t)(i + 1));
                int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
            }
            for (int i = 0; i < 9; i++) {
                X[i] = s14_p[perm[i]];
                if (i >= 7) X[i] ^= (1u << (xorshift64() % 25u));
            }
        } else if (mode == 3) {
            /* Low-rank-M hybrid seed: pair 4 coupled matrices + 1 low-rank matrix so rank(M)<=2 */
            for (int i = 0; i < 4; i++) {
                uint8_t rows[5];
                int a = (int)(xorshift64() % 4u), b = (int)(xorshift64() % 6u);
                rows[0] = (uint8_t)(S4[a][0] | ((xorshift64() & 7u) << 2));
                rows[1] = (uint8_t)(S4[a][1] | ((xorshift64() & 7u) << 2));
                for (int r = 0; r < 3; r++) rows[2 + r] = (uint8_t)((xorshift64() & 3u) | (S6[b][r] << 2));
                uint32_t base = pack5(rows);
                X[2 * i] = base;
                X[2 * i + 1] = base ^ (1u << (xorshift64() % 25u));
            }
            X[8] = s14_p[1 + (xorshift64() % 13u)];
        } else {
            /* Non-uniform mix: 3 from S4+S6, 3 from Alt4_S8+S2, 3 from S14 */
            for (int i = 0; i < 3; i++) {
                uint8_t rows[5];
                int a = (int)(xorshift64() % 4u), b = (int)(xorshift64() % 6u);
                rows[0] = (uint8_t)(S4[a][0] | ((xorshift64() & 7u) << 2));
                rows[1] = (uint8_t)(S4[a][1] | ((xorshift64() & 7u) << 2));
                for (int r = 0; r < 3; r++) rows[2 + r] = (uint8_t)((xorshift64() & 3u) | (S6[b][r] << 2));
                X[i] = pack5(rows);
            }
            for (int i = 3; i < 6; i++) {
                uint8_t rows[5];
                int a = (int)(xorshift64() % 8u);
                for (int r = 0; r < 4; r++) rows[r] = (uint8_t)(S8[a][r] | ((xorshift64() & 1u) << 4));
                rows[4] = (uint8_t)(xorshift64() & 31u);
                X[i] = pack5(rows);
            }
            for (int i = 6; i < 9; i++) X[i] = s14_p[1 + (xorshift64() % 13u)];
        }

        uint8_t rhs[100];
        uint32_t M = 0;
        for (int i = 0; i < 9; i++) M ^= X[i];
        for (int e = 0; e < 100; e++) {
            uint32_t s = m2_5(M, e);
            for (int i = 0; i < 9; i++) s ^= m2_5(X[i], e);
            rhs[e] = (uint8_t)s;
        }
        int cur_inc = solve_b2_m5(M, rhs, NULL, NULL, NULL, NULL);
        evals++;
        if (cur_inc < min_inc) min_inc = cur_inc;

        for (int step = 0; step < NSTEPS; step++) {
            if (cur_inc == 0) break;
            double temp = 1.5 * (1.0 - (double)step / (double)NSTEPS) + 0.05;
            int idx = (int)(xorshift64() % 9u);
            int bit = (int)(xorshift64() % 25u);
            X[idx] ^= (1u << bit);
            uint32_t nM = M ^ (1u << bit);
            uint8_t nrhs[100];
            for (int e = 0; e < 100; e++) {
                uint32_t s = m2_5(nM, e);
                for (int i = 0; i < 9; i++) s ^= m2_5(X[i], e);
                nrhs[e] = (uint8_t)s;
            }
            int n_inc = solve_b2_m5(nM, nrhs, NULL, NULL, NULL, NULL);
            evals++;
            int delta = n_inc - cur_inc;
            if (delta <= 0 || rand_u01() < exp(-(double)delta / temp)) {
                cur_inc = n_inc;
                M = nM;
                memcpy(rhs, nrhs, 100);
                if (cur_inc < min_inc) min_inc = cur_inc;
            } else {
                X[idx] ^= (1u << bit);
            }
        }
        if (cur_inc == 0) {
            consistent_hits++;
            uint32_t x0 = 0, ns[25];
            int nf = 0;
            solve_b2_m5(M, rhs, NULL, &x0, ns, &nf);
            if (nf <= 9) {
                uint32_t nsol = 1u << nf;
                uint8_t d0 = 0;
                for (int i = 0; i < 9; i++) d0 ^= det5_u32(X[i]);
                for (uint32_t mask = 0; mask < nsol; mask++) {
                    uint32_t x10 = x0;
                    for (int f = 0; f < nf; f++) if ((mask >> f) & 1u) x10 ^= ns[f];
                    uint32_t x11 = M ^ x10;
                    uint32_t S12[12];
                    S12[0] = 0;
                    for (int i = 0; i < 9; i++) S12[i + 1] = X[i];
                    S12[10] = x10; S12[11] = x11;
                    int dup = 0;
                    for (int i = 0; i < 12 && !dup; i++)
                        for (int j = i + 1; j < 12; j++)
                            if (S12[i] == S12[j]) { dup = 1; break; }
                    if (dup) continue;
                    distinct_hits++;
                    if ((d0 ^ det5_u32(x10) ^ det5_u32(x11)) == 1u) {
                        det1_hits++;
                        int v3 = 0, v4 = 0;
                        int vh = eval_higher_m5(S12, 12, &v3, &v4);
                        if (vh < best_higher) { best_higher = vh; best_v3 = v3; best_v4 = v4; }
                        if (vh == 0) {
                            int fails = verify_m5_random_B(S12, 12, 1000000);
                            if (fails == 0) exact_witnesses++;
                        }
                    }
                }
            }
        }
    }
    double dt = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    printf("M5_T12_DEG2_SEARCH restarts=%d evals=%llu min_inc=%d consistent_hits=%d distinct_hits=%d det1_hits=%d min_higher_viol=%d best_v3=%d best_v4=%d exact_witnesses=%d elapsed=%.2fs\n",
           NRESTARTS, (unsigned long long)evals, min_inc, consistent_hits, distinct_hits, det1_hits,
           best_higher, best_v3, best_v4, exact_witnesses, dt);
}

/* ---------------- Part B: Exact Degree-2 Linear Collapse at m = 6, t = 18 ---------------- */

static int p6_00[225], p6_01[225], p6_10[225], p6_11[225];

static void init_m6_tables(void) {
    int n = 0;
    for (int r0 = 0; r0 < 6; r0++)
        for (int r1 = r0 + 1; r1 < 6; r1++)
            for (int c0 = 0; c0 < 6; c0++)
                for (int c1 = c0 + 1; c1 < 6; c1++) {
                    p6_00[n] = 6 * r0 + c0; p6_01[n] = 6 * r0 + c1;
                    p6_10[n] = 6 * r1 + c0; p6_11[n] = 6 * r1 + c1;
                    n++;
                }
}

static inline uint64_t m2_6(uint64_t u, int e) {
    return (((u >> p6_00[e]) & 1ULL) & ((u >> p6_11[e]) & 1ULL))
         ^ (((u >> p6_01[e]) & 1ULL) & ((u >> p6_10[e]) & 1ULL));
}

static int solve_b2_m6(uint64_t M, const uint8_t rhs[225],
                       int *rk_out, uint64_t *x0_out, uint64_t ns_out[36], int *nf_out) {
    uint64_t basis[36];
    memset(basis, 0, sizeof(basis));
    const uint64_t MASK36 = (1ULL << 36) - 1ULL;
    int rk = 0, inc = 0;
    for (int e = 0; e < 225; e++) {
        uint64_t row = 0;
        if ((M >> p6_00[e]) & 1ULL) row ^= (1ULL << p6_11[e]);
        if ((M >> p6_11[e]) & 1ULL) row ^= (1ULL << p6_00[e]);
        if ((M >> p6_01[e]) & 1ULL) row ^= (1ULL << p6_10[e]);
        if ((M >> p6_10[e]) & 1ULL) row ^= (1ULL << p6_01[e]);
        uint64_t eq = row | ((uint64_t)rhs[e] << 36);
        while (eq & MASK36) {
            int col = 63 - __builtin_clzll(eq & MASK36);
            if (basis[col]) eq ^= basis[col];
            else { basis[col] = eq; rk++; eq = 0; break; }
        }
        if (eq >> 36) inc++;
    }
    if (rk_out) *rk_out = rk;
    if (inc > 0 || !x0_out) return inc;
    for (int col = 0; col < 36; col++) {
        if (!basis[col]) continue;
        for (int hi = col + 1; hi < 36; hi++) {
            if (basis[hi] && ((basis[hi] >> col) & 1ULL)) basis[hi] ^= basis[col];
        }
    }
    uint64_t x0 = 0;
    int nf = 0;
    for (int col = 0; col < 36; col++) {
        if (basis[col]) {
            if ((basis[col] >> 36) & 1ULL) x0 |= (1ULL << col);
        } else if (ns_out) {
            uint64_t v = (1ULL << col);
            for (int p = 0; p < 36; p++) {
                if (basis[p] && ((basis[p] >> col) & 1ULL)) v |= (1ULL << p);
            }
            ns_out[nf++] = v;
        }
    }
    *x0_out = x0;
    if (nf_out) *nf_out = nf;
    return 0;
}

static int eval_deg3_m6(const uint64_t *S, int t) {
    int v3 = 0;
    for (int r0 = 0; r0 < 6; r0++)
        for (int r1 = r0 + 1; r1 < 6; r1++)
            for (int r2 = r1 + 1; r2 < 6; r2++)
                for (int c0 = 0; c0 < 6; c0++)
                    for (int c1 = c0 + 1; c1 < 6; c1++)
                        for (int c2 = c1 + 1; c2 < 6; c2++) {
                            uint8_t s = 0;
                            int rs[3] = {r0, r1, r2}, cs[3] = {c0, c1, c2};
                            for (int k = 1; k < t; k++) {
                                uint64_t m = S[k];
                                uint32_t sub = 0;
                                for (int i = 0; i < 3; i++)
                                    for (int j = 0; j < 3; j++)
                                        sub |= (uint32_t)(((m >> (6 * rs[i] + cs[j])) & 1ULL) << (3 * i + j));
                                s ^= det3_lut[sub];
                            }
                            if (s) v3++;
                        }
    return v3;
}

static int verify_m6_random_B(const uint64_t *S, int t, int n_trials) {
    int fails = 0;
    const uint64_t MASK36 = (1ULL << 36) - 1ULL;
    for (int tr = 0; tr < n_trials; tr++) {
        uint64_t B = xorshift64() & MASK36;
        uint8_t s = 0;
        for (int i = 0; i < t; i++) s ^= det6_u64(S[i] ^ B);
        if (s != 1u) fails++;
    }
    return fails;
}

static void run_m6_t18_search(void) {
    uint8_t zrhs[225];
    memset(zrhs, 0, sizeof(zrhs));
    for (int r = 0; r <= 6; r++) {
        uint64_t M = 0;
        for (int i = 0; i < r; i++) M |= (1ULL << (6 * i + i));
        int rk = 0;
        solve_b2_m6(M, zrhs, &rk, NULL, NULL, NULL);
        printf("B2_RANK_NULLITY m=6 rank_M=%d rank_LM=%d nullity=%d compat_eqs=%d\n",
               r, rk, 36 - rk, 225 - rk);
    }

    clock_t t0 = clock();
    uint8_t S4[4][2], S6[6][6], S8[8][4], S14[14][6], S20[20][6];
    build_s4(S4);
    build_odd_k(2, S6);
    build_alt4_s8(S8);
    build_odd_k(3, S14);
    build_s20_m6(S20, S6);

    uint64_t s20_p[20];
    for (int i = 0; i < 20; i++) s20_p[i] = pack6(S20[i]);
    uint64_t sh = s20_p[0];
    for (int i = 0; i < 20; i++) s20_p[i] ^= sh;

    /* Exact self-test on S20 */
    {
        uint64_t M = 0;
        for (int i = 1; i <= 17; i++) M ^= s20_p[i];
        uint8_t rhs[225];
        for (int e = 0; e < 225; e++) {
            uint64_t s = m2_6(M, e);
            for (int i = 1; i <= 17; i++) s ^= m2_6(s20_p[i], e);
            rhs[e] = (uint8_t)s;
        }
        uint64_t x0 = 0, ns[36];
        int nf = 0, rk = 0;
        int inc = solve_b2_m6(M, rhs, &rk, &x0, ns, &nf);
        int recovered = 0;
        if (inc == 0) {
            for (uint32_t mask = 0; mask < (1u << nf); mask++) {
                uint64_t x18 = x0;
                for (int f = 0; f < nf; f++) if ((mask >> f) & 1u) x18 ^= ns[f];
                uint64_t x19 = M ^ x18;
                if ((x18 == s20_p[18] && x19 == s20_p[19]) || (x18 == s20_p[19] && x19 == s20_p[18])) {
                    recovered = 1;
                }
            }
        }
        int v3 = eval_deg3_m6(s20_p, 20);
        int rf = verify_m6_random_B(s20_p, 20, 10000);
        printf("SELF_TEST_S20 m=6 t=20 inc=%d rk=%d nullity=%d recovered=%d deg3_viol=%d rand_fail=%d\n",
               inc, rk, nf, recovered, v3, rf);
    }

    uint64_t evals = 0;
    int min_inc = 225;
    int consistent_hits = 0, distinct_hits = 0, det1_hits = 0;
    int best_v3 = 400, exact_witnesses = 0;

    const int NRESTARTS = 500;
    const int NSTEPS = 700;
    for (int rep = 0; rep < NRESTARTS; rep++) {
        uint64_t X[15];
        int mode = rep % 5;
        if (mode == 0) {
            for (int i = 0; i < 15; i++) {
                uint8_t rows[6];
                int a = (int)(xorshift64() % 4u), b = (int)(xorshift64() % 8u);
                rows[0] = (uint8_t)(S4[a][0] | ((xorshift64() & 15u) << 2));
                rows[1] = (uint8_t)(S4[a][1] | ((xorshift64() & 15u) << 2));
                for (int r = 0; r < 4; r++) rows[2 + r] = (uint8_t)((xorshift64() & 3u) | (S8[b][r] << 2));
                X[i] = pack6(rows);
            }
        } else if (mode == 1) {
            for (int i = 0; i < 15; i++) {
                uint8_t rows[6];
                int a = (int)(xorshift64() % 6u), b = (int)(xorshift64() % 6u);
                for (int r = 0; r < 3; r++) rows[r] = (uint8_t)(S6[a][r] | ((xorshift64() & 7u) << 3));
                for (int r = 0; r < 3; r++) rows[3 + r] = (uint8_t)((xorshift64() & 7u) | (S6[b][r] << 3));
                X[i] = pack6(rows);
            }
        } else if (mode == 2) {
            for (int i = 0; i < 15; i++) {
                uint8_t rows[6];
                int a = (int)(xorshift64() % 14u);
                for (int r = 0; r < 5; r++) rows[r] = (uint8_t)(S14[a][r] | ((xorshift64() & 1u) << 5));
                rows[5] = (uint8_t)(xorshift64() & 63u);
                X[i] = pack6(rows);
            }
        } else if (mode == 3) {
            /* Low-rank-M paired hybrid seed */
            for (int i = 0; i < 7; i++) {
                uint8_t rows[6];
                int a = (int)(xorshift64() % 4u), b = (int)(xorshift64() % 8u);
                rows[0] = (uint8_t)(S4[a][0] | ((xorshift64() & 15u) << 2));
                rows[1] = (uint8_t)(S4[a][1] | ((xorshift64() & 15u) << 2));
                for (int r = 0; r < 4; r++) rows[2 + r] = (uint8_t)((xorshift64() & 3u) | (S8[b][r] << 2));
                uint64_t base = pack6(rows);
                X[2 * i] = base;
                X[2 * i + 1] = base ^ (1ULL << (xorshift64() % 36u));
            }
            X[14] = s20_p[1 + (xorshift64() % 19u)];
        } else {
            int perm[19];
            for (int i = 0; i < 19; i++) perm[i] = i + 1;
            for (int i = 18; i > 0; i--) {
                int j = (int)(xorshift64() % (uint64_t)(i + 1));
                int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
            }
            for (int i = 0; i < 15; i++) {
                X[i] = s20_p[perm[i]];
                if (i >= 13) X[i] ^= (1ULL << (xorshift64() % 36u));
            }
        }

        uint8_t rhs[225];
        uint64_t M = 0;
        for (int i = 0; i < 15; i++) M ^= X[i];
        for (int e = 0; e < 225; e++) {
            uint64_t s = m2_6(M, e);
            for (int i = 0; i < 15; i++) s ^= m2_6(X[i], e);
            rhs[e] = (uint8_t)s;
        }
        int cur_inc = solve_b2_m6(M, rhs, NULL, NULL, NULL, NULL);
        evals++;
        if (cur_inc < min_inc) min_inc = cur_inc;

        for (int step = 0; step < NSTEPS; step++) {
            if (cur_inc == 0) break;
            double temp = 1.8 * (1.0 - (double)step / (double)NSTEPS) + 0.05;
            int idx = (int)(xorshift64() % 15u);
            int bit = (int)(xorshift64() % 36u);
            X[idx] ^= (1ULL << bit);
            uint64_t nM = M ^ (1ULL << bit);
            uint8_t nrhs[225];
            for (int e = 0; e < 225; e++) {
                uint64_t s = m2_6(nM, e);
                for (int i = 0; i < 15; i++) s ^= m2_6(X[i], e);
                nrhs[e] = (uint8_t)s;
            }
            int n_inc = solve_b2_m6(nM, nrhs, NULL, NULL, NULL, NULL);
            evals++;
            int delta = n_inc - cur_inc;
            if (delta <= 0 || rand_u01() < exp(-(double)delta / temp)) {
                cur_inc = n_inc;
                M = nM;
                memcpy(rhs, nrhs, 225);
                if (cur_inc < min_inc) min_inc = cur_inc;
            } else {
                X[idx] ^= (1ULL << bit);
            }
        }
        if (cur_inc == 0) {
            consistent_hits++;
            uint64_t x0 = 0, ns[36];
            int nf = 0;
            solve_b2_m6(M, rhs, NULL, &x0, ns, &nf);
            if (nf <= 8) {
                uint32_t nsol = 1u << nf;
                uint8_t d0 = 0;
                for (int i = 0; i < 15; i++) d0 ^= det6_u64(X[i]);
                for (uint32_t mask = 0; mask < nsol; mask++) {
                    uint64_t x16 = x0;
                    for (int f = 0; f < nf; f++) if ((mask >> f) & 1u) x16 ^= ns[f];
                    uint64_t x17 = M ^ x16;
                    uint64_t S18[18];
                    S18[0] = 0;
                    for (int i = 0; i < 15; i++) S18[i + 1] = X[i];
                    S18[16] = x16; S18[17] = x17;
                    int dup = 0;
                    for (int i = 0; i < 18 && !dup; i++)
                        for (int j = i + 1; j < 18; j++)
                            if (S18[i] == S18[j]) { dup = 1; break; }
                    if (dup) continue;
                    distinct_hits++;
                    if ((d0 ^ det6_u64(x16) ^ det6_u64(x17)) == 1u) {
                        det1_hits++;
                        int v3 = eval_deg3_m6(S18, 18);
                        if (v3 < best_v3) best_v3 = v3;
                        if (v3 == 0) {
                            int fails = verify_m6_random_B(S18, 18, 1000000);
                            if (fails == 0) exact_witnesses++;
                        }
                    }
                }
            }
        }
    }
    double dt = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    printf("M6_T18_DEG2_SEARCH restarts=%d evals=%llu min_inc=%d consistent_hits=%d distinct_hits=%d det1_hits=%d min_deg3_viol=%d exact_witnesses=%d elapsed=%.2fs\n",
           NRESTARTS, (unsigned long long)evals, min_inc, consistent_hits, distinct_hits, det1_hits,
           best_v3, exact_witnesses, dt);
}

int main(void) {
    init_luts();
    init_m5_tables();
    init_m6_tables();
    run_m5_t12_search();
    run_m6_t18_search();
    return 0;
}
