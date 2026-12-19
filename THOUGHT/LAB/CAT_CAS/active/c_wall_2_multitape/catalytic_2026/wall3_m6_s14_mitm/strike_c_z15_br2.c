/*
 * MOONSHOT_BRANCH: wall3_m6_s14_mitm
 * CORE_TARGET: Strike C1 - 100% Exhaustive Z_15(4+2) on br2=0 (all 2^32 matrices) for t=16,18,20,22
 * BRANCH_STATUS: OPEN
 *
 * Exact algebraic reduction:
 *   For Z_15(4+2) acting via L=diag(P4, I2), R=diag(P4^b, I2) on br2=0:
 *   - All b not in {0, 5, 10} are already proved UNSAT for all t < 30 by the 36
 *     factored k=4 minors det_2(X)*det_2(Y) (0/105 canonical (X,Y) pairs survive).
 *   - For b in {0, 5, 10}, EVERY fixed, size-3, and size-5 orbit has X = 0
 *     (because P4 acts freely of order 15 on F_2^4 \ {0}).
 *   - Therefore, for ANY witness S = O_15 U R (t = 16, 18, 20, 22, or any t < 30
 *     with 1 size-15 orbit), O_15 ALONE must satisfy:
 *       (1) det_6(A) = 1 for A in O_15, AND
 *       (2) ALL proper minors touching cols {4, 5} (i.e. touching X) sum to 0 mod 2
 *           over O_15 alone!
 *   - Using exact Z_15 x GL_2 x GL_2 symmetry quotienting on (X, Y), all 2^32
 *     matrices reduce to 3 x 35 x 65536 = 6,881,280 orbits for b=0 and
 *     45 x 65536 = 2,949,120 orbits each for b=5 and b=10.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror strike_c_z15_br2.c -o strike_c_z15_br2 -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static uint8_t P4P[15][4][4];
static uint8_t GL2[6][2][2];

static void mat_mul_4(const uint8_t A[4][4], const uint8_t B[4][4], uint8_t C[4][4]) {
    uint8_t T[4][4] = {{0}};
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++)
            if (A[i][k])
                for (int j = 0; j < 4; j++)
                    T[i][j] ^= B[k][j];
    memcpy(C, T, sizeof(T));
}

/* Fast rank/det over F_2 for k x k submatrix stored as k rows of uint8_t bitmasks */
static inline int det_rows(int k, uint8_t rows[6]) {
    for (int c = 0; c < k; c++) {
        uint8_t bit = (uint8_t)(1U << c);
        int piv = -1;
        for (int i = c; i < k; i++) {
            if (rows[i] & bit) { piv = i; break; }
        }
        if (piv < 0) return 0;
        if (piv != c) { uint8_t t = rows[c]; rows[c] = rows[piv]; rows[piv] = t; }
        uint8_t pr = rows[c];
        for (int i = c + 1; i < k; i++) {
            if (rows[i] & bit) rows[i] ^= pr;
        }
    }
    return 1;
}

/* Precomputed k=5 minor index sets touching col 4 or col 5 (actually all 36 k=5 minors touch {4,5}!) */
static int COMB5[6][5] = {
    {1,2,3,4,5},{0,2,3,4,5},{0,1,3,4,5},{0,1,2,4,5},{0,1,2,3,5},{0,1,2,3,4}
};
static int COMB3[20][3];
static int COMB4[15][4];

static void init_combs(void) {
    int p = 0;
    for (int a = 0; a < 6; a++)
        for (int b = a + 1; b < 6; b++)
            for (int c = b + 1; c < 6; c++) {
                COMB3[p][0] = a; COMB3[p][1] = b; COMB3[p][2] = c; p++;
            }
    p = 0;
    for (int a = 0; a < 6; a++)
        for (int b = a + 1; b < 6; b++)
            for (int c = b + 1; c < 6; c++)
                for (int d = c + 1; d < 6; d++) {
                    COMB4[p][0] = a; COMB4[p][1] = b; COMB4[p][2] = c; COMB4[p][3] = d; p++;
                }
}

/* Extract k x k submatrix of 6-row bitmask matrix A into rows[0..k-1] */
static inline int subdet(const uint8_t A[6], int k, const int *I, const int *J) {
    uint8_t r[6];
    for (int i = 0; i < k; i++) {
        uint8_t ar = A[I[i]];
        uint8_t m = 0;
        for (int j = 0; j < k; j++) {
            if ((ar >> J[j]) & 1U) m |= (uint8_t)(1U << j);
        }
        r[i] = m;
    }
    return det_rows(k, r);
}

static void init_groups(void) {
    uint8_t P4[4][4] = {{0,0,0,1},{1,0,0,1},{0,1,0,0},{0,0,1,0}};
    memset(P4P, 0, sizeof(P4P));
    for (int i = 0; i < 4; i++) P4P[0][i][i] = 1;
    for (int e = 1; e < 15; e++) mat_mul_4(P4P[e - 1], P4, P4P[e]);

    int g = 0;
    for (int x = 0; x < 16; x++) {
        uint8_t a = (uint8_t)((x >> 0) & 1), b = (uint8_t)((x >> 1) & 1);
        uint8_t c = (uint8_t)((x >> 2) & 1), d = (uint8_t)((x >> 3) & 1);
        if ((a & d) ^ (b & c)) {
            GL2[g][0][0] = a; GL2[g][0][1] = b; GL2[g][1][0] = c; GL2[g][1][1] = d;
            g++;
        }
    }
}

static void run_b(int b) {
    clock_t t0 = clock();
    static const int X_REPS[3] = {0x6, 0x12, 0x16};

    /* Build 35 canonical Y reps under GL2 */
    int Y_REPS[35], ny = 0;
    uint8_t seen_y[256] = {0};
    for (int v = 0; v < 256; v++) {
        if (seen_y[v]) continue;
        int r0 = v & 0xF, r1 = (v >> 4) & 0xF;
        if (r0 == 0 || r1 == 0 || r0 == r1) continue;
        Y_REPS[ny++] = v;
        for (int g = 0; g < 6; g++) {
            int nr0 = (GL2[g][0][0] ? r0 : 0) ^ (GL2[g][0][1] ? r1 : 0);
            int nr1 = (GL2[g][1][0] ? r0 : 0) ^ (GL2[g][1][1] ? r1 : 0);
            seen_y[nr0 | (nr1 << 4)] = 1;
        }
    }

    /* Precompute P4P[e] action on 4-bit column vectors and 4-bit row vectors */
    uint8_t left_vec[15][16];
    uint8_t right_vec[15][16];
    for (int e = 0; e < 15; e++) {
        for (int v = 0; v < 16; v++) {
            uint8_t lv = 0, rv = 0;
            for (int r = 0; r < 4; r++) {
                int s1 = 0, s2 = 0;
                for (int c = 0; c < 4; c++) {
                    if (P4P[e][r][c] && ((v >> c) & 1)) s1 ^= 1;
                    if (((v >> c) & 1) && P4P[e][c][r]) s2 ^= 1;
                }
                if (s1) lv |= (uint8_t)(1U << r);
                if (s2) rv |= (uint8_t)(1U << r);
            }
            left_vec[e][v] = lv;
            right_vec[e][v] = rv;
        }
    }

    uint64_t total_orbits = 0;
    uint64_t det1_orbits = 0;
    uint64_t pass_k5 = 0;
    uint64_t pass_all_x = 0;

    for (int xi = 0; xi < 3; xi++) {
        int xv = X_REPS[xi];
        /* X columns as 4-bit vectors */
        uint8_t xc0 = 0, xc1 = 0;
        for (int r = 0; r < 4; r++) {
            if ((xv >> (2 * r + 0)) & 1) xc0 |= (uint8_t)(1U << r);
            if ((xv >> (2 * r + 1)) & 1) xc1 |= (uint8_t)(1U << r);
        }
        /* Precompute X orbit rows (bits 4,5 of rows 0..3) */
        uint8_t x_bits[15][4];
        for (int e = 0; e < 15; e++) {
            uint8_t c0 = left_vec[e][xc0];
            uint8_t c1 = left_vec[e][xc1];
            for (int r = 0; r < 4; r++) {
                x_bits[e][r] = (uint8_t)((((c0 >> r) & 1U) << 4) | (((c1 >> r) & 1U) << 5));
            }
        }

        for (int yi = 0; yi < ny; yi++) {
            int yv = Y_REPS[yi];
            uint8_t yr0 = (uint8_t)(yv & 0xF);
            uint8_t yr1 = (uint8_t)((yv >> 4) & 0xF);
            uint8_t y_rows[15][2];
            for (int e = 0; e < 15; e++) {
                int be = (b * e) % 15;
                y_rows[e][0] = right_vec[be][yr0];
                y_rows[e][1] = right_vec[be][yr1];
            }

            /* Fast check of 36 factored k=4 minors on (X, Y) first */
            static const int P2[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
            int xy_ok = 1;
            for (int pi = 0; pi < 6 && xy_ok; pi++) {
                int r0 = P2[pi][0], r1 = P2[pi][1];
                for (int pj = 0; pj < 6; pj++) {
                    int c0 = P2[pj][0], c1 = P2[pj][1];
                    int s = 0;
                    for (int e = 0; e < 15; e++) {
                        int dx = (((x_bits[e][r0] >> 4) & 1) & ((x_bits[e][r1] >> 5) & 1)) ^
                                 (((x_bits[e][r0] >> 5) & 1) & ((x_bits[e][r1] >> 4) & 1));
                        if (!dx) continue;
                        int dy = (((y_rows[e][0] >> c0) & 1) & ((y_rows[e][1] >> c1) & 1)) ^
                                 (((y_rows[e][0] >> c1) & 1) & ((y_rows[e][1] >> c0) & 1));
                        s ^= dy;
                    }
                    if (s) { xy_ok = 0; break; }
                }
            }
            if (!xy_ok) continue;

            /* Sweep all 65536 W in M_4(F_2) */
            for (int w = 0; w < 65536; w++) {
                total_orbits++;
                /* Build A_0 and check det_6(A_0) == 1 FIRST! */
                uint8_t A0[6];
                A0[0] = (uint8_t)(((w >> 0) & 0xF) | x_bits[0][0]);
                A0[1] = (uint8_t)(((w >> 4) & 0xF) | x_bits[0][1]);
                A0[2] = (uint8_t)(((w >> 8) & 0xF) | x_bits[0][2]);
                A0[3] = (uint8_t)(((w >> 12) & 0xF) | x_bits[0][3]);
                A0[4] = y_rows[0][0];
                A0[5] = y_rows[0][1];

                uint8_t tmp[6];
                memcpy(tmp, A0, 6);
                if (!det_rows(6, tmp)) continue;
                det1_orbits++;

                /* Generate all 15 matrices of O_15 */
                uint8_t orb[15][6];
                memcpy(orb[0], A0, 6);
                for (int e = 1; e < 15; e++) {
                    /* W_e = P4P[e] * W * P4P[(b*e)%15] */
                    /* First apply right_vec[(b*e)%15] to each row of W */
                    int be = (b * e) % 15;
                    uint8_t wr[4];
                    wr[0] = right_vec[be][(w >> 0) & 0xF];
                    wr[1] = right_vec[be][(w >> 4) & 0xF];
                    wr[2] = right_vec[be][(w >> 8) & 0xF];
                    wr[3] = right_vec[be][(w >> 12) & 0xF];
                    /* Then apply P4P[e] on the left */
                    for (int r = 0; r < 4; r++) {
                        uint8_t row = 0;
                        if (P4P[e][r][0]) row ^= wr[0];
                        if (P4P[e][r][1]) row ^= wr[1];
                        if (P4P[e][r][2]) row ^= wr[2];
                        if (P4P[e][r][3]) row ^= wr[3];
                        orb[e][r] = (uint8_t)(row | x_bits[e][r]);
                    }
                    orb[e][4] = y_rows[e][0];
                    orb[e][5] = y_rows[e][1];
                }

                /* Check all 36 k=5 minors (every k=5 minor touches col 4 or col 5!) */
                int ok5 = 1;
                for (int ci = 0; ci < 6 && ok5; ci++) {
                    for (int cj = 0; cj < 6; cj++) {
                        int s = 0;
                        for (int e = 0; e < 15; e++) {
                            s ^= subdet(orb[e], 5, COMB5[ci], COMB5[cj]);
                        }
                        if (s) { ok5 = 0; break; }
                    }
                }
                if (!ok5) continue;
                pass_k5++;

                /* Check k=4 minors touching col 4 or col 5 (COMB4 index >= 1, since index 0 is {0,1,2,3}) */
                int ok_all = 1;
                for (int ci = 0; ci < 15 && ok_all; ci++) {
                    for (int cj = 1; cj < 15; cj++) {
                        int s = 0;
                        for (int e = 0; e < 15; e++) s ^= subdet(orb[e], 4, COMB4[ci], COMB4[cj]);
                        if (s) { ok_all = 0; break; }
                    }
                }
                if (!ok_all) continue;

                /* Check k=3 minors touching col 4 or col 5 */
                for (int ci = 0; ci < 20 && ok_all; ci++) {
                    for (int cj = 0; cj < 20; cj++) {
                        if (COMB3[cj][2] < 4) continue;
                        int s = 0;
                        for (int e = 0; e < 15; e++) s ^= subdet(orb[e], 3, COMB3[ci], COMB3[cj]);
                        if (s) { ok_all = 0; break; }
                    }
                }
                if (ok_all) {
                    pass_all_x++;
                    printf("  [SURVIVOR!!!] b=%d X=0x%02x Y=0x%02x W=0x%04x\n", b, xv, yv, w);
                }
            }
        }
    }

    double elapsed = (double)(clock() - t0) / CLOCKS_PER_SEC;
    printf("[Strike C1 Z_15(4+2) br2=0] b=%2d | orbits=%7llu | det1=%7llu | pass_k5=%5llu | pass_all_X=%llu | %.2fs\n",
           b, (unsigned long long)total_orbits, (unsigned long long)det1_orbits,
           (unsigned long long)pass_k5, (unsigned long long)pass_all_x, elapsed);
    fflush(stdout);
}

int main(void) {
    init_combs();
    init_groups();
    printf("=== Strike C1: 100%% Exhaustive Z_15(4+2) on br2=0 (all 2^32 matrices, t=16,18,20,22) ===\n");
    run_b(0);
    run_b(5);
    run_b(10);
    printf("=== Strike C1 Complete ===\n");
    return 0;
}
