#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

/*
 * Schur-Complement Parameterization Test for m = 4 (k=2, t=8) and m = 6 (k=3, t=16)!
 *   A(0, b1..bk) = [ 0,   U0 ]
 *                  [ V0,  C0 + Q(V1 * U1) ]
 *   A(1, b1..bk) = [ I_k, U1 ]
 *                  [ V1,  C1 + V1 * U1 ]
 * where:
 *   - row i of U0 is u0[i] * b_{i+1}
 *   - row i of U1 is u1c[i] + u1l[i] * b_{i+1}
 *   - col j of V0 is v0[j] * b_{pi[j]+1}
 *   - col j of V1 is v1c[j] + v1l[j] * b_{pi[j]+1}
 *   - C0 is linear (no const) in b1..bk, C1 is affine in b1..bk
 *   - Q(V1 * U1) is the quadratic (b_a * b_b) part of V1 * U1, so A(b0..bk) has EXACT degree <= 2!
 */

/* --- m = 4 quick test --- */
static int COMB2_4[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
static int COMB3_4[4][3] = {{1,2,3},{0,2,3},{0,1,3},{0,1,2}};
static inline int det_k4(int k, const uint8_t r[4]) {
    uint8_t a[4]; for (int i = 0; i < k; i++) a[i] = r[i];
    int rk = 0;
    for (int c = 0; c < k; c++) {
        int piv = -1;
        for (int i = rk; i < k; i++) if ((a[i] >> c) & 1) { piv = i; break; }
        if (piv < 0) return 0;
        uint8_t t = a[rk]; a[rk] = a[piv]; a[piv] = t;
        for (int i = rk + 1; i < k; i++) if ((a[i] >> c) & 1) a[i] ^= a[rk];
        rk++;
    }
    return 1;
}
static uint64_t minors4(const uint8_t r[4]) {
    uint64_t m = 0; int bit = 0;
    for (int rp = 0; rp < 6; rp++)
        for (int cp = 0; cp < 6; cp++) {
            int r0 = COMB2_4[rp][0], r1 = COMB2_4[rp][1], c0 = COMB2_4[cp][0], c1 = COMB2_4[cp][1];
            int d = (((r[r0] >> c0) & 1) & ((r[r1] >> c1) & 1)) ^ (((r[r0] >> c1) & 1) & ((r[r1] >> c0) & 1));
            if (d) m |= (1ULL << bit);
            bit++;
        }
    for (int rt = 0; rt < 4; rt++)
        for (int ct = 0; ct < 4; ct++) {
            uint8_t sub[4];
            for (int i = 0; i < 3; i++) {
                uint8_t v = 0;
                for (int j = 0; j < 3; j++) if ((r[COMB3_4[rt][i]] >> COMB3_4[ct][j]) & 1) v |= (uint8_t)(1 << j);
                sub[i] = v;
            }
            if (det_k4(3, sub)) m |= (1ULL << bit);
            bit++;
        }
    if (det_k4(4, r)) m |= (1ULL << 52);
    return m;
}

static uint64_t rng_s = 20261216ULL;
static inline uint64_t xorshift64(void) { uint64_t x = rng_s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; rng_s = x; return x; }

static void eval_schur_m4(const uint8_t p[44], uint8_t A[8][4]) {
    /* p layout (44 bits):
     * 0..3: u0 (2x2), 4..7: u1c (2x2), 8..11: u1l (2x2)
     * 12..15: v0 (2x2), 16..19: v1c (2x2), 20..23: v1l (2x2)
     * 24..31: c0 (2x2 x 2 lin), 32..43: c1 (2x2 x 3 aff) */
    int pi[2] = {1, 0};
    /* Compute quadratic part of V1 * U1: only b1*b2 exists! */
    uint8_t q_vu[2][2] = {{0}};
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            uint8_t acc = 0;
            for (int k = 0; k < 2; k++) {
                /* V1[i][k] has linear var pi[k]+1; U1[k][j] has linear var k+1. Since pi[k]!=k, product is b1*b2! */
                acc ^= (uint8_t)(p[20 + 2*i + k] & p[8 + 2*k + j]);
            }
            q_vu[i][j] = acc;
        }
    for (int b = 0; b < 8; b++) {
        int b0 = b & 1, bv[2] = {(b >> 1) & 1, (b >> 2) & 1};
        memset(A[b], 0, 4);
        if (b0 == 0) {
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++) {
                    if (p[0 + 2*i + j] & bv[i]) A[b][i] |= (uint8_t)(1 << (2 + j));
                    if (p[12 + 2*i + j] & bv[pi[j]]) A[b][2 + i] |= (uint8_t)(1 << j);
                    int w = (p[24 + 2*(2*i+j) + 0] & bv[0]) ^ (p[24 + 2*(2*i+j) + 1] & bv[1]) ^ (q_vu[i][j] & bv[0] & bv[1]);
                    if (w) A[b][2 + i] |= (uint8_t)(1 << (2 + j));
                }
        } else {
            A[b][0] |= 1; A[b][1] |= 2;
            uint8_t u1[2][2], v1[2][2];
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++) {
                    u1[i][j] = (uint8_t)(p[4 + 2*i + j] ^ (p[8 + 2*i + j] & bv[i]));
                    v1[i][j] = (uint8_t)(p[16 + 2*i + j] ^ (p[20 + 2*i + j] & bv[pi[j]]));
                    if (u1[i][j]) A[b][i] |= (uint8_t)(1 << (2 + j));
                    if (v1[i][j]) A[b][2 + i] |= (uint8_t)(1 << j);
                }
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++) {
                    int vu = (v1[i][0] & u1[0][j]) ^ (v1[i][1] & u1[1][j]);
                    int c1 = p[32 + 3*(2*i+j) + 0] ^ (p[32 + 3*(2*i+j) + 1] & bv[0]) ^ (p[32 + 3*(2*i+j) + 2] & bv[1]);
                    if (vu ^ c1) A[b][2 + i] |= (uint8_t)(1 << (2 + j));
                }
        }
    }
}

static void test_m4(void) {
    int solved = 0;
    for (int rep = 0; rep < 20; rep++) {
        uint8_t p[44];
        for (int i = 0; i < 44; i++) p[i] = (uint8_t)(xorshift64() & 1);
        uint8_t A[8][4];
        eval_schur_m4(p, A);
        uint64_t S = 0; int d0 = 0, d1 = 0;
        for (int b = 0; b < 8; b++) { uint64_t m = minors4(A[b]); S ^= m; if (b&1) d1 ^= (int)(m>>52); else d0 ^= (int)(m>>52); }
        int cur_E = __builtin_popcountll(S ^ (1ULL << 52)) + 20 * (d0 ^ 1) + 20 * d1;
        for (int step = 0; step < 30000; step++) {
            double T = 3.0 * pow(0.05 / 3.0, (double)step / 30000.0);
            int idx = (int)(xorshift64() % 44ULL);
            p[idx] ^= 1;
            eval_schur_m4(p, A);
            uint64_t nS = 0; int nd0 = 0, nd1 = 0;
            for (int b = 0; b < 8; b++) { uint64_t m = minors4(A[b]); nS ^= m; if (b&1) nd1 ^= (int)(m>>52); else nd0 ^= (int)(m>>52); }
            int nE = __builtin_popcountll(nS ^ (1ULL << 52)) + 20 * (nd0 ^ 1) + 20 * nd1;
            int dE = nE - cur_E;
            if (dE <= 0 || ((double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0) < exp(-(double)dE / T))) {
                S = nS; d0 = nd0; d1 = nd1; cur_E = nE;
                if (S == (1ULL << 52)) { solved++; break; }
            } else p[idx] ^= 1;
        }
    }
    printf("m=4 Schur-complement SA solved %d/20 restarts!\n", solved);
}

int main(void) {
    test_m4();
    return 0;
}
