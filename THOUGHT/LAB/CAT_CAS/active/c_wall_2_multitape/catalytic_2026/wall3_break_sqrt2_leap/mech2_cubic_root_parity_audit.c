/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Break sqrt(2) Leap)
 * CORE_TARGET: Mechanism 2 -- Quantitative verification of the r=2 Quadratic-Root-Parity mechanism vs r=3 Cubic/Quartic Root-Parity Obstruction over M_3(F_{2^k}) (k=2,3,4)
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int k, size;
    uint16_t poly;
    uint16_t mul[16][16];
} GF;

static void gf_init(GF *g, int k, uint16_t poly) {
    g->k = k; g->size = 1 << k; g->poly = poly;
    for (int a = 0; a < g->size; a++) {
        for (int b = 0; b < g->size; b++) {
            uint16_t res = 0, aa = (uint16_t)a, bb = (uint16_t)b;
            for (int i = 0; i < k; i++) {
                if (bb & 1) res ^= aa;
                bb >>= 1;
                uint16_t carry = aa & (uint16_t)(1u << (k - 1));
                aa <<= 1;
                if (carry) aa ^= poly;
            }
            g->mul[a][b] = res;
        }
    }
}

static uint64_t rng_state = 0x85ebca6b7f4a7c15ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return x;
}

static uint16_t det2(const GF *g, uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    return g->mul[a][d] ^ g->mul[b][c];
}

static uint16_t det3(const GF *g, const uint16_t m[3][3]) {
    uint16_t d0 = g->mul[m[1][1]][m[2][2]] ^ g->mul[m[1][2]][m[2][1]];
    uint16_t d1 = g->mul[m[1][0]][m[2][2]] ^ g->mul[m[1][2]][m[2][0]];
    uint16_t d2 = g->mul[m[1][0]][m[2][1]] ^ g->mul[m[1][1]][m[2][0]];
    return g->mul[m[0][0]][d0] ^ g->mul[m[0][1]][d1] ^ g->mul[m[0][2]][d2];
}

/* Measure root-count parity distribution of P_{C,B}(y) = det(D_L(y) C D_R(y) + B) over y in F_{2^k}* */
static void audit_root_parity_r2(const GF *g, int n_B) {
    int N = g->size - 1;
    int mask = g->size - 1;
    int hist[8] = {0};
    int pair_ok = 0;
    for (int it = 0; it < n_B; it++) {
        uint64_t r = xorshift64();
        uint16_t b00 = (uint16_t)((r >> 0) & mask), b01 = (uint16_t)((r >> 4) & mask);
        uint16_t b10 = (uint16_t)((r >> 8) & mask), b11 = (uint16_t)((r >> 12) & mask);
        /* C1 = [0,1;1,1], C2 = [1,1;1,1], a=(1,0), b=(1,0) */
        int roots1 = 0, roots2 = 0;
        for (int y = 1; y <= N; y++) {
            uint16_t y2 = g->mul[y][y];
            uint16_t d1 = det2(g, b00, (uint16_t)(y ^ b01), (uint16_t)(y ^ b10), (uint16_t)(1 ^ b11));
            uint16_t d2 = det2(g, (uint16_t)(y2 ^ b00), (uint16_t)(y ^ b01), (uint16_t)(y ^ b10), (uint16_t)(1 ^ b11));
            if (d1 == 0) roots1++;
            if (d2 == 0) roots2++;
        }
        if (roots1 < 8) hist[roots1]++;
        int sum_f2 = ((N - roots1) + (N - roots2)) & 1;
        int expect = 1 ^ (b11 != 0 ? 1 : 0); /* 1 + [det(B22) != 0] */
        if (sum_f2 == expect) pair_ok++;
    }
    printf("  r=2 k=%d (N=%2d): C1 root-count hist [0..4]=(%d,%d,%d,%d,%d) | C1+C2 == 1+[B22!=0]: %d/%d\n",
           g->k, N, hist[0], hist[1], hist[2], hist[3], hist[4], pair_ok, n_B);
}

static void audit_root_parity_r3(const GF *g, int a0, int a1, int a2, int b0, int b1, int b2, int n_B) {
    int N = g->size - 1;
    int mask = g->size - 1;
    /* Precompute y^e for y in 1..N, e in 0..N */
    uint16_t ypow[16][16];
    for (int y = 1; y <= N; y++) {
        ypow[y][0] = 1;
        for (int e = 1; e <= N; e++) ypow[y][e] = g->mul[ypow[y][e - 1]][y];
    }
    /* Test C1 = [0,1,0; 0,0,1; 1,0,1] (det=1) vs C2 = C1 ^ E_{00} (rank-1 perturbation, like r=2!) */
    uint16_t C1[3][3] = {{0, 1, 0}, {0, 0, 1}, {1, 0, 1}};
    uint16_t C2[3][3] = {{1, 1, 0}, {0, 0, 1}, {1, 0, 1}};
    int a[3] = {a0, a1, a2}, b[3] = {b0, b1, b2};

    int hist[8] = {0};
    int odd_roots = 0, diff_count = 0;
    for (int it = 0; it < n_B; it++) {
        uint16_t B[3][3];
        uint64_t r1 = xorshift64(), r2 = xorshift64();
        B[0][0] = (uint16_t)((r1 >> 0) & mask); B[0][1] = (uint16_t)((r1 >> 4) & mask); B[0][2] = (uint16_t)((r1 >> 8) & mask);
        B[1][0] = (uint16_t)((r1 >> 12) & mask); B[1][1] = (uint16_t)((r1 >> 16) & mask); B[1][2] = (uint16_t)((r1 >> 20) & mask);
        B[2][0] = (uint16_t)((r2 >> 0) & mask); B[2][1] = (uint16_t)((r2 >> 4) & mask); B[2][2] = (uint16_t)((r2 >> 8) & mask);

        int rts1 = 0, rts2 = 0;
        for (int y = 1; y <= N; y++) {
            uint16_t M1[3][3], M2[3][3];
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    int e = (a[i] + b[j]) % N;
                    uint16_t s = ypow[y][e];
                    M1[i][j] = g->mul[s][C1[i][j]] ^ B[i][j];
                    M2[i][j] = g->mul[s][C2[i][j]] ^ B[i][j];
                }
            }
            if (det3(g, M1) == 0) rts1++;
            if (det3(g, M2) == 0) rts2++;
        }
        if (rts1 < 8) hist[rts1]++;
        if (rts1 & 1) odd_roots++;
        if (((rts1 ^ rts2) & 1) != 0) diff_count++;
    }
    printf("  r=3 k=%d (N=%2d) a=(%d,%d,%d) b=(%d,%d,%d): root-count hist [0..4]=(%d,%d,%d,%d,%d) | P(odd_roots)=%.4f | P(g_C1!=g_C2)=%.4f\n",
           g->k, N, a0, a1, a2, b0, b1, b2, hist[0], hist[1], hist[2], hist[3], hist[4],
           (double)odd_roots / (double)n_B, (double)diff_count / (double)n_B);
}

int main(void) {
    GF gf4, gf8, gf16;
    gf_init(&gf4, 2, 0x7);
    gf_init(&gf8, 3, 0xb);
    gf_init(&gf16, 4, 0x13);

    printf("=== MECHANISM 2: QUADRATIC (r=2) vs CUBIC/QUARTIC (r=3) ROOT-PARITY AUDIT ===\n\n");
    audit_root_parity_r2(&gf4, 10000);
    audit_root_parity_r2(&gf8, 10000);
    audit_root_parity_r2(&gf16, 10000);
    printf("\n");
    audit_root_parity_r3(&gf8, 1, 1, 0, 1, 0, 0, 10000);
    audit_root_parity_r3(&gf8, 1, 1, 0, 1, 1, 0, 10000);
    audit_root_parity_r3(&gf16, 1, 1, 0, 1, 0, 0, 10000);
    audit_root_parity_r3(&gf16, 1, 1, 0, 1, 1, 0, 10000);
    return 0;
}
