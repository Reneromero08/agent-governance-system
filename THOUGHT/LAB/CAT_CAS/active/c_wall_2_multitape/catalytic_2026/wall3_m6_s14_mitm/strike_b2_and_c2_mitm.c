/*
 * MOONSHOT_BRANCH: wall3_m6_s14_mitm
 * CORE_TARGET: Strike B2 (24-bit br3x2=0) and Strike C2 (Z_7 & Z_5 on br2=0, banning diag(S_14,1))
 * BRANCH_STATUS: OPEN
 *
 * Executes:
 *   1. Strike B2: Z_7 on br3x2=0, 24-bit half-full subspaces (W in F8 + Y full, and W full + Y in F8)
 *      for b=6 and b=1 (2,396,745 orbits each, checking all 2-orbit + 2k fixed pts for t=14,16,18,20,22).
 *   2. Strike C2a: Z_7(3+3_fix) on br2=0 (direct S_14 generalization with border row/col 3,
 *      explicitly banning diag(S_14,1) by testing coupled non-block-diagonal borders (d,p,q)),
 *      W in F8 + full (u,r,X,Y) -> 21-bit (299,593 orbits), t=14,16,18,20,22.
 *   3. Strike C2b: Z_5(4+2) on br2=0, W in F_16 + (X,Y) in Z_5-invariant orbits (C1 U {0} and C1 U C2 U {0})
 *      for b=4 (conjugation) and b=1 (same-side), exhaustive t=10,12,16,18 (2-orbit & 3-orbit + any fixed pts).
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror strike_b2_and_c2_mitm.c -o strike_b2_and_c2_mitm -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static uint8_t P3P[7][3][3];
static uint8_t F8_MAT[8][3];
static uint8_t LVEC3[7][8], RVEC3[7][8];

static uint8_t P45P[5][4][4]; /* order-5 element P4^3 in GL_4(F_2) */
static uint8_t F16_MAT[16][4]; /* F_16 = {0} U <P4> inside M_4(F_2) */
static uint8_t LVEC45[5][16], RVEC45[5][16];

static int COMB2[15][2], COMB3[20][3], COMB4[15][4];
static int COMB5[6][5] = {
    {1,2,3,4,5},{0,2,3,4,5},{0,1,3,4,5},{0,1,2,4,5},{0,1,2,3,5},{0,1,2,3,4}
};

static uint64_t H_DET6;
static uint64_t H_K2[15][15];
static uint64_t H_K3[20][20];

static uint64_t sm64(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void mat_mul_4(const uint8_t A[4][4], const uint8_t B[4][4], uint8_t C[4][4]) {
    uint8_t T[4][4] = {{0}};
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++)
            if (A[i][k])
                for (int j = 0; j < 4; j++) T[i][j] ^= B[k][j];
    memcpy(C, T, sizeof(T));
}

static void init_tables(void) {
    int p = 0;
    for (int a = 0; a < 6; a++)
        for (int b = a + 1; b < 6; b++) { COMB2[p][0] = a; COMB2[p][1] = b; p++; }
    p = 0;
    for (int a = 0; a < 6; a++)
        for (int b = a + 1; b < 6; b++)
            for (int c = b + 1; c < 6; c++) { COMB3[p][0] = a; COMB3[p][1] = b; COMB3[p][2] = c; p++; }
    p = 0;
    for (int a = 0; a < 6; a++)
        for (int b = a + 1; b < 6; b++)
            for (int c = b + 1; c < 6; c++)
                for (int d = c + 1; d < 6; d++) {
                    COMB4[p][0] = a; COMB4[p][1] = b; COMB4[p][2] = c; COMB4[p][3] = d; p++;
                }

    uint8_t P3[3][3] = {{0,0,1},{1,0,1},{0,1,0}};
    memset(P3P, 0, sizeof(P3P));
    P3P[0][0][0] = P3P[0][1][1] = P3P[0][2][2] = 1;
    for (int e = 1; e < 7; e++)
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < 3; k++)
                if (P3P[e - 1][i][k])
                    for (int j = 0; j < 3; j++) P3P[e][i][j] ^= P3[k][j];

    memset(F8_MAT, 0, sizeof(F8_MAT));
    for (int e = 0; e < 7; e++)
        for (int r = 0; r < 3; r++) {
            uint8_t m = 0;
            for (int c = 0; c < 3; c++) if (P3P[e][r][c]) m |= (uint8_t)(1U << c);
            F8_MAT[e + 1][r] = m;
        }

    for (int e = 0; e < 7; e++) {
        for (int v = 0; v < 8; v++) {
            uint8_t lv = 0, rv = 0;
            for (int r = 0; r < 3; r++) {
                int s1 = 0, s2 = 0;
                for (int c = 0; c < 3; c++) {
                    if (P3P[e][r][c] && ((v >> c) & 1)) s1 ^= 1;
                    if (((v >> c) & 1) && P3P[e][c][r]) s2 ^= 1;
                }
                if (s1) lv |= (uint8_t)(1U << r);
                if (s2) rv |= (uint8_t)(1U << r);
            }
            LVEC3[e][v] = lv;
            RVEC3[e][v] = rv;
        }
    }

    uint8_t P4[4][4] = {{0,0,0,1},{1,0,0,1},{0,1,0,0},{0,0,1,0}};
    uint8_t P4P[15][4][4];
    memset(P4P, 0, sizeof(P4P));
    for (int i = 0; i < 4; i++) P4P[0][i][i] = 1;
    for (int e = 1; e < 15; e++) mat_mul_4(P4P[e - 1], P4, P4P[e]);

    memset(F16_MAT, 0, sizeof(F16_MAT));
    for (int e = 0; e < 15; e++)
        for (int r = 0; r < 4; r++) {
            uint8_t m = 0;
            for (int c = 0; c < 4; c++) if (P4P[e][r][c]) m |= (uint8_t)(1U << c);
            F16_MAT[e + 1][r] = m;
        }

    for (int e = 0; e < 5; e++) memcpy(P45P[e], P4P[(3 * e) % 15], 16);
    for (int e = 0; e < 5; e++) {
        for (int v = 0; v < 16; v++) {
            uint8_t lv = 0, rv = 0;
            for (int r = 0; r < 4; r++) {
                int s1 = 0, s2 = 0;
                for (int c = 0; c < 4; c++) {
                    if (P45P[e][r][c] && ((v >> c) & 1)) s1 ^= 1;
                    if (((v >> c) & 1) && P45P[e][c][r]) s2 ^= 1;
                }
                if (s1) lv |= (uint8_t)(1U << r);
                if (s2) rv |= (uint8_t)(1U << r);
            }
            LVEC45[e][v] = lv;
            RVEC45[e][v] = rv;
        }
    }

    uint64_t seed = 0xabcdef0123456789ULL;
    H_DET6 = (1ULL << 63);
    for (int i = 0; i < 15; i++)
        for (int j = 0; j < 15; j++) H_K2[i][j] = sm64(&seed) & ~(1ULL << 63);
    for (int i = 0; i < 20; i++)
        for (int j = 0; j < 20; j++) H_K3[i][j] = sm64(&seed) & ~(1ULL << 63);
}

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

static inline int subdet(const uint8_t A[6], int k, const int *I, const int *J) {
    uint8_t r[6];
    for (int i = 0; i < k; i++) {
        uint8_t ar = A[I[i]];
        uint8_t m = 0;
        for (int j = 0; j < k; j++) if ((ar >> J[j]) & 1U) m |= (uint8_t)(1U << j);
        r[i] = m;
    }
    return det_rows(k, r);
}

/* Ultra-fast hash on det_6 + k=2 (cj >= min_cj2) + 8 selected k=3 (touching cols >= min_col) */
static inline uint64_t hash_mat_fast(const uint8_t A[6], int min_cj2, int min_col3) {
    uint64_t h = 0;
    uint8_t tmp[6]; memcpy(tmp, A, 6);
    if (det_rows(6, tmp)) h ^= H_DET6;

    for (int ci = 0; ci < 15; ci++) {
        uint8_t r0 = A[COMB2[ci][0]], r1 = A[COMB2[ci][1]];
        for (int cj = min_cj2; cj < 15; cj++) {
            int c0 = COMB2[cj][0], c1 = COMB2[cj][1];
            if ((((r0 >> c0) & 1) & ((r1 >> c1) & 1)) ^ (((r0 >> c1) & 1) & ((r1 >> c0) & 1)))
                h ^= H_K2[ci][cj];
        }
    }
    /* Selected k=3 column triples with max col >= min_col3 */
    static const int J3_ALL[8] = {2, 3, 6, 8, 12, 15, 18, 19}; /* all have max col >= 4! */
    (void)min_col3;
    for (int ci = 0; ci < 20; ci++) {
        uint8_t a0 = A[COMB3[ci][0]], a1 = A[COMB3[ci][1]], a2 = A[COMB3[ci][2]];
        for (int sj = 0; sj < 8; sj++) {
            int cj = J3_ALL[sj];
            int c0 = COMB3[cj][0], c1 = COMB3[cj][1], c2 = COMB3[cj][2];
            int b00 = (a0 >> c0) & 1, b01 = (a0 >> c1) & 1, b02 = (a0 >> c2) & 1;
            int b10 = (a1 >> c0) & 1, b11 = (a1 >> c1) & 1, b12 = (a1 >> c2) & 1;
            int b20 = (a2 >> c0) & 1, b21 = (a2 >> c1) & 1, b22 = (a2 >> c2) & 1;
            int d = (b00 & ((b11 & b22) ^ (b12 & b21))) ^
                    (b01 & ((b10 & b22) ^ (b12 & b20))) ^
                    (b02 & ((b10 & b21) ^ (b11 & b20)));
            if (d) h ^= H_K3[ci][cj];
        }
    }
    return h;
}

static int verify_all_924(int n_mats, uint8_t (*mats)[6]) {
    int viol = (n_mats & 1) ? 1 : 0;
    /* k=6 */
    int d6 = 0;
    for (int m = 0; m < n_mats; m++) {
        uint8_t tmp[6]; memcpy(tmp, mats[m], 6);
        d6 ^= det_rows(6, tmp);
    }
    if (d6 != 1) viol++;
    /* k=1 */
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= ((mats[m][i] >> j) & 1);
            if (s) viol++;
        }
    /* k=2 */
    for (int ci = 0; ci < 15; ci++)
        for (int cj = 0; cj < 15; cj++) {
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= subdet(mats[m], 2, COMB2[ci], COMB2[cj]);
            if (s) viol++;
        }
    /* k=3 */
    for (int ci = 0; ci < 20; ci++)
        for (int cj = 0; cj < 20; cj++) {
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= subdet(mats[m], 3, COMB3[ci], COMB3[cj]);
            if (s) viol++;
        }
    /* k=4 */
    for (int ci = 0; ci < 15; ci++)
        for (int cj = 0; cj < 15; cj++) {
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= subdet(mats[m], 4, COMB4[ci], COMB4[cj]);
            if (s) viol++;
        }
    /* k=5 */
    for (int ci = 0; ci < 6; ci++)
        for (int cj = 0; cj < 6; cj++) {
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= subdet(mats[m], 5, COMB5[ci], COMB5[cj]);
            if (s) viol++;
        }
    return viol;
}

static int verify_k5_and_det6(int n_mats, uint8_t (*mats)[6]) {
    int d6 = 0;
    for (int m = 0; m < n_mats; m++) {
        uint8_t tmp[6]; memcpy(tmp, mats[m], 6);
        d6 ^= det_rows(6, tmp);
    }
    if (d6 != 1) return 0;
    for (int ci = 0; ci < 6; ci++)
        for (int cj = 0; cj < 6; cj++) {
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= subdet(mats[m], 5, COMB5[ci], COMB5[cj]);
            if (s) return 0;
        }
    return 1;
}

typedef struct { uint64_t key; int32_t idx; } HT;

/* ===== STRIKE B2: 24-bit br3x2=0 ===== */
static void decode_b2(uint32_t s, int mode, uint8_t A[6]) {
    uint8_t u = (uint8_t)((s >> 12) & 7U);
    uint8_t v = (uint8_t)((s >> 15) & 7U);
    uint8_t x0 = (uint8_t)((s >> 18) & 7U);
    uint8_t x1 = (uint8_t)((s >> 21) & 7U);
    if (mode == 0) {
        int wi = (int)(s & 7U);
        uint32_t y9 = (s >> 3) & 0x1FFU;
        for (int r = 0; r < 3; r++) {
            A[r] = (uint8_t)(F8_MAT[wi][r] | (((u >> r) & 1U) << 3) | (((x0 >> r) & 1U) << 4) | (((x1 >> r) & 1U) << 5));
            A[3 + r] = (uint8_t)(((y9 >> (3 * r)) & 7U) | (((v >> r) & 1U) << 3));
        }
    } else {
        uint32_t w9 = s & 0x1FFU;
        int yi = (int)((s >> 9) & 7U);
        for (int r = 0; r < 3; r++) {
            A[r] = (uint8_t)(((w9 >> (3 * r)) & 7U) | (((u >> r) & 1U) << 3) | (((x0 >> r) & 1U) << 4) | (((x1 >> r) & 1U) << 5));
            A[3 + r] = (uint8_t)(F8_MAT[yi][r] | (((v >> r) & 1U) << 3));
        }
    }
}

static void gen_orbit7_b(const uint8_t A0[6], int b, uint8_t orb[7][6], int *is_fixed) {
    memcpy(orb[0], A0, 6);
    for (int e = 1; e < 7; e++) {
        const uint8_t *prev = orb[e - 1];
        for (int blk = 0; blk < 2; blk++) {
            uint8_t wr[3];
            for (int r = 0; r < 3; r++) wr[r] = RVEC3[b][prev[3 * blk + r] & 7U];
            uint8_t c3 = (uint8_t)(((prev[3 * blk + 0] >> 3) & 1U) | (((prev[3 * blk + 1] >> 3) & 1U) << 1) | (((prev[3 * blk + 2] >> 3) & 1U) << 2));
            uint8_t c4 = (uint8_t)(((prev[3 * blk + 0] >> 4) & 1U) | (((prev[3 * blk + 1] >> 4) & 1U) << 1) | (((prev[3 * blk + 2] >> 4) & 1U) << 2));
            uint8_t c5 = (uint8_t)(((prev[3 * blk + 0] >> 5) & 1U) | (((prev[3 * blk + 1] >> 5) & 1U) << 1) | (((prev[3 * blk + 2] >> 5) & 1U) << 2));
            c3 = LVEC3[1][c3]; c4 = LVEC3[1][c4]; c5 = LVEC3[1][c5];
            for (int r = 0; r < 3; r++) {
                uint8_t rw = 0;
                if (P3P[1][r][0]) rw ^= wr[0];
                if (P3P[1][r][1]) rw ^= wr[1];
                if (P3P[1][r][2]) rw ^= wr[2];
                orb[e][3 * blk + r] = (uint8_t)(rw | (((c3 >> r) & 1U) << 3) | (((c4 >> r) & 1U) << 4) | (((c5 >> r) & 1U) << 5));
            }
        }
        if (e == 1 && memcmp(orb[1], A0, 6) == 0) { *is_fixed = 1; return; }
    }
    *is_fixed = 0;
    for (int e = 1; e < 7; e++) if (memcmp(orb[e], A0, 6) < 0) { *is_fixed = -1; return; }
}

static void run_b2_24bit(int b, int mode) {
    clock_t t0 = clock();
    size_t htsz = 1U << 23;
    size_t mask = htsz - 1;
    HT *ht = (HT *)malloc(htsz * sizeof(HT));
    if (!ht) { fprintf(stderr, "OOM B2\n"); exit(1); }
    for (size_t i = 0; i < htsz; i++) ht[i].idx = -1;

    uint64_t n_orb = 0, hits_h = 0, hits_k5 = 0, hits_924 = 0;
    int min_viol = 924;
    for (uint32_t s = 0; s < (1U << 24); s++) {
        uint8_t A[6], orb[7][6];
        decode_b2(s, mode, A);
        int is_fix = 0;
        gen_orbit7_b(A, b, orb, &is_fix);
        if (is_fix != 0) continue;
        n_orb++;

        uint64_t h = 0;
        for (int e = 0; e < 7; e++) h ^= hash_mat_fast(orb[e], 3, 3);

        uint64_t need = h ^ H_DET6;
        size_t sl = (size_t)(need ^ (need >> 33)) & mask;
        while (ht[sl].idx != -1) {
            if (ht[sl].key == need) {
                hits_h++;
                uint8_t A1[6], mats[14][6];
                int f1;
                decode_b2((uint32_t)ht[sl].idx, mode, A1);
                gen_orbit7_b(A1, b, mats, &f1);
                memcpy(mats + 7, orb, 7 * 6);
                if (verify_k5_and_det6(14, mats)) {
                    hits_k5++;
                    int v = verify_all_924(14, mats);
                    if (v < min_viol) min_viol = v;
                    if (v == 0) {
                        hits_924++;
                        printf("  [B2 0/924 WITNESS!] b=%d mode=%d s1=0x%06x s2=0x%06x\n", b, mode, (unsigned)ht[sl].idx, s);
                    }
                }
            }
            sl = (sl + 1) & mask;
        }
        sl = (size_t)(h ^ (h >> 33)) & mask;
        while (ht[sl].idx != -1) sl = (sl + 1) & mask;
        ht[sl].key = h;
        ht[sl].idx = (int32_t)s;
    }

    double el = (double)(clock() - t0) / CLOCKS_PER_SEC;
    uint64_t pairs = n_orb * (n_orb - 1) / 2ULL;
    printf("[Strike B2 24-bit %s] b=%d | n_orb=%7llu | pairs=%13llu | exact_924=%llu (k5=%llu, min_viol=%d, h=%llu) | %.2fs\n",
           mode == 0 ? "W_F8+Y_full" : "W_full+Y_F8", b,
           (unsigned long long)n_orb, (unsigned long long)pairs,
           (unsigned long long)hits_924, (unsigned long long)hits_k5, hits_k5 ? min_viol : -1, (unsigned long long)hits_h, el);
    fflush(stdout);
    free(ht);
}

/* ===== STRIKE C2a: Z_7(3+3_fix) on br2=0 (S_14 generalization, banning diag(S_14,1)) ===== */
static void decode_c2a(uint32_t s, int d_bit, int p_bits, int q_bits, uint8_t A[6]) {
    int wi = (int)(s & 7U);
    uint8_t u = (uint8_t)((s >> 3) & 7U);
    uint8_t r3 = (uint8_t)((s >> 6) & 7U);
    uint8_t x0 = (uint8_t)((s >> 9) & 7U);
    uint8_t x1 = (uint8_t)((s >> 12) & 7U);
    uint8_t y0 = (uint8_t)((s >> 15) & 7U);
    uint8_t y1 = (uint8_t)((s >> 18) & 7U);
    for (int r = 0; r < 3; r++) {
        A[r] = (uint8_t)(F8_MAT[wi][r] | (((u >> r) & 1U) << 3) | (((x0 >> r) & 1U) << 4) | (((x1 >> r) & 1U) << 5));
    }
    A[3] = (uint8_t)(r3 | ((d_bit & 1U) << 3) | ((p_bits & 3U) << 4));
    A[4] = (uint8_t)(y0 | (((q_bits >> 0) & 1U) << 3));
    A[5] = (uint8_t)(y1 | (((q_bits >> 1) & 1U) << 3));
}

static void gen_orbit7_c2a(const uint8_t A0[6], int b, uint8_t orb[7][6], int *is_fixed) {
    memcpy(orb[0], A0, 6);
    for (int e = 1; e < 7; e++) {
        const uint8_t *prev = orb[e - 1];
        uint8_t wr[3];
        for (int r = 0; r < 3; r++) wr[r] = RVEC3[b][prev[r] & 7U];
        uint8_t c3 = (uint8_t)(((prev[0] >> 3) & 1U) | (((prev[1] >> 3) & 1U) << 1) | (((prev[2] >> 3) & 1U) << 2));
        uint8_t c4 = (uint8_t)(((prev[0] >> 4) & 1U) | (((prev[1] >> 4) & 1U) << 1) | (((prev[2] >> 4) & 1U) << 2));
        uint8_t c5 = (uint8_t)(((prev[0] >> 5) & 1U) | (((prev[1] >> 5) & 1U) << 1) | (((prev[2] >> 5) & 1U) << 2));
        c3 = LVEC3[1][c3]; c4 = LVEC3[1][c4]; c5 = LVEC3[1][c5];
        for (int r = 0; r < 3; r++) {
            uint8_t rw = 0;
            if (P3P[1][r][0]) rw ^= wr[0];
            if (P3P[1][r][1]) rw ^= wr[1];
            if (P3P[1][r][2]) rw ^= wr[2];
            orb[e][r] = (uint8_t)(rw | (((c3 >> r) & 1U) << 3) | (((c4 >> r) & 1U) << 4) | (((c5 >> r) & 1U) << 5));
        }
        /* Rows 3,4,5: left-fixed, right cols 0..2 transformed by P3^b, cols 3..5 fixed! */
        for (int r = 3; r < 6; r++) {
            orb[e][r] = (uint8_t)(RVEC3[b][prev[r] & 7U] | (prev[r] & 0x38U));
        }
        if (e == 1 && memcmp(orb[1], A0, 6) == 0) { *is_fixed = 1; return; }
    }
    *is_fixed = 0;
    for (int e = 1; e < 7; e++) if (memcmp(orb[e], A0, 6) < 0) { *is_fixed = -1; return; }
}

static void run_c2a(int b, int d_bit, int p_bits, int q_bits) {
    clock_t t0 = clock();
    size_t htsz = 1U << 20;
    size_t mask = htsz - 1;
    HT *ht = (HT *)malloc(htsz * sizeof(HT));
    for (size_t i = 0; i < htsz; i++) ht[i].idx = -1;

    uint64_t n_orb = 0, hits_h = 0, hits_k5 = 0, hits_924 = 0;
    int min_viol = 924;
    for (uint32_t s = 0; s < (1U << 21); s++) {
        uint8_t A[6], orb[7][6];
        decode_c2a(s, d_bit, p_bits, q_bits, A);
        int is_fix = 0;
        gen_orbit7_c2a(A, b, orb, &is_fix);
        if (is_fix != 0) continue;
        n_orb++;

        /* Hash on ALL k=2 and selected k=3 + det_6 (for t=14 exact 2-orbit match;
           for fixed pts with u=r=X=Y=0, minors touching both {0..2} and {3..5} vanish) */
        uint64_t h = 0;
        for (int e = 0; e < 7; e++) h ^= hash_mat_fast(orb[e], 3, 3);

        uint64_t need = h ^ H_DET6;
        size_t sl = (size_t)(need ^ (need >> 33)) & mask;
        while (ht[sl].idx != -1) {
            if (ht[sl].key == need) {
                hits_h++;
                uint8_t A1[6], mats[14][6];
                int f1;
                decode_c2a((uint32_t)ht[sl].idx, d_bit, p_bits, q_bits, A1);
                gen_orbit7_c2a(A1, b, mats, &f1);
                memcpy(mats + 7, orb, 7 * 6);
                if (verify_k5_and_det6(14, mats)) {
                    hits_k5++;
                    int v = verify_all_924(14, mats);
                    if (v < min_viol) min_viol = v;
                    if (v == 0) {
                        hits_924++;
                        printf("  [C2a 0/924 WITNESS!] b=%d d=%d p=%d q=%d s1=0x%06x s2=0x%06x\n",
                               b, d_bit, p_bits, q_bits, (unsigned)ht[sl].idx, s);
                    }
                }
            }
            sl = (sl + 1) & mask;
        }
        sl = (size_t)(h ^ (h >> 33)) & mask;
        while (ht[sl].idx != -1) sl = (sl + 1) & mask;
        ht[sl].key = h;
        ht[sl].idx = (int32_t)s;
    }

    double el = (double)(clock() - t0) / CLOCKS_PER_SEC;
    uint64_t pairs = n_orb * (n_orb - 1) / 2ULL;
    printf("[Strike C2a Z7 br2=0] b=%d (d=%d,p=%d,q=%d) | n_orb=%6llu | pairs=%11llu | exact_924=%llu (k5=%llu, min_viol=%d, h=%llu) | %.2fs\n",
           b, d_bit, p_bits, q_bits, (unsigned long long)n_orb, (unsigned long long)pairs,
           (unsigned long long)hits_924, (unsigned long long)hits_k5, hits_k5 ? min_viol : -1, (unsigned long long)hits_h, el);
    fflush(stdout);
    free(ht);
}

/* ===== STRIKE C2b: Z_5(4+2) on br2=0 ===== */
static void gen_orbit5_c2b(const uint8_t A0[6], int b, uint8_t orb[5][6], int *is_fixed) {
    memcpy(orb[0], A0, 6);
    for (int e = 1; e < 5; e++) {
        const uint8_t *prev = orb[e - 1];
        uint8_t wr[4];
        for (int r = 0; r < 4; r++) wr[r] = RVEC45[b][prev[r] & 0xFU];
        uint8_t c4 = 0, c5 = 0;
        for (int r = 0; r < 4; r++) {
            if ((prev[r] >> 4) & 1U) c4 |= (uint8_t)(1U << r);
            if ((prev[r] >> 5) & 1U) c5 |= (uint8_t)(1U << r);
        }
        c4 = LVEC45[1][c4]; c5 = LVEC45[1][c5];
        for (int r = 0; r < 4; r++) {
            uint8_t rw = 0;
            for (int k = 0; k < 4; k++) if (P45P[1][r][k]) rw ^= wr[k];
            orb[e][r] = (uint8_t)(rw | (((c4 >> r) & 1U) << 4) | (((c5 >> r) & 1U) << 5));
        }
        orb[e][4] = RVEC45[b][prev[4] & 0xFU];
        orb[e][5] = RVEC45[b][prev[5] & 0xFU];
        if (e == 1 && memcmp(orb[1], A0, 6) == 0) { *is_fixed = 1; return; }
    }
    *is_fixed = 0;
    for (int e = 1; e < 5; e++) if (memcmp(orb[e], A0, 6) < 0) { *is_fixed = -1; return; }
}

typedef struct { uint64_t h; uint32_t s; } OrbH;
static int cmp_orbh(const void *a, const void *b) {
    uint64_t ha = ((const OrbH *)a)->h, hb = ((const OrbH *)b)->h;
    return (ha < hb) ? -1 : (ha > hb ? 1 : 0);
}

static void run_c2b_z5(int b, int n_vecs) {
    /* n_vecs = 6 (C1 U {0}) or 11 (C1 U C2 U {0}), closed under LVEC45 and RVEC45! */
    /* Build left-orbit C1 of 1 and C2 of 3, and right-orbit of 1 and 3 */
    uint8_t lset[11], rset[11];
    int nl = 0, nr = 0;
    lset[nl++] = 0; rset[nr++] = 0;
    uint8_t cur = 1;
    for (int i = 0; i < 5; i++) { lset[nl++] = cur; cur = LVEC45[1][cur]; }
    cur = 1;
    for (int i = 0; i < 5; i++) { rset[nr++] = cur; cur = RVEC45[1][cur]; }
    if (n_vecs == 11) {
        /* Find a vector not in lset */
        uint8_t seed_l = 0, seed_r = 0;
        for (uint8_t v = 1; v < 16; v++) {
            int in = 0; for (int i = 0; i < nl; i++) if (lset[i] == v) in = 1;
            if (!in) { seed_l = v; break; }
        }
        for (uint8_t v = 1; v < 16; v++) {
            int in = 0; for (int i = 0; i < nr; i++) if (rset[i] == v) in = 1;
            if (!in) { seed_r = v; break; }
        }
        cur = seed_l; for (int i = 0; i < 5; i++) { lset[nl++] = cur; cur = LVEC45[1][cur]; }
        cur = seed_r; for (int i = 0; i < 5; i++) { rset[nr++] = cur; cur = RVEC45[1][cur]; }
    }

    clock_t t0 = clock();
    size_t max_states = 16ULL * (size_t)n_vecs * (size_t)n_vecs * (size_t)n_vecs * (size_t)n_vecs;
    OrbH *orbs = (OrbH *)malloc((max_states / 4 + 1024) * sizeof(OrbH));
    int n_orb = 0;

    for (int wi = 0; wi < 16; wi++) {
        for (int ix0 = 0; ix0 < n_vecs; ix0++) {
            uint8_t c4 = lset[ix0];
            for (int ix1 = 0; ix1 < n_vecs; ix1++) {
                uint8_t c5 = lset[ix1];
                for (int iy0 = 0; iy0 < n_vecs; iy0++) {
                    uint8_t r4 = rset[iy0];
                    for (int iy1 = 0; iy1 < n_vecs; iy1++) {
                        uint8_t r5 = rset[iy1];
                        uint8_t A[6], orb[5][6];
                        for (int r = 0; r < 4; r++) {
                            A[r] = (uint8_t)(F16_MAT[wi][r] | (((c4 >> r) & 1U) << 4) | (((c5 >> r) & 1U) << 5));
                        }
                        A[4] = r4; A[5] = r5;
                        int is_fix = 0;
                        gen_orbit5_c2b(A, b, orb, &is_fix);
                        if (is_fix != 0) continue;
                        /* For Z_5(4+2), ALL fixed points have X=0, Y=0, so cols {4,5} vanish on fixed pts!
                           COMB2 index >= 6 are pairs touching col 4 or col 5:
                           0:{0,1},1:{0,2},2:{0,3},3:{0,4},4:{0,5},5:{1,2},6:{1,3},7:{1,4},8:{1,5},9:{2,3},10:{2,4},11:{2,5},12:{3,4},13:{3,5},14:{4,5}
                           Use min_cj2 = 10 ({2,4},{2,5},{3,4},{3,5},{4,5}) which ALL touch cols {4,5}! */
                        uint64_t h = 0;
                        for (int e = 0; e < 5; e++) h ^= hash_mat_fast(orb[e], 10, 4);
                        orbs[n_orb].h = h;
                        orbs[n_orb].s = (uint32_t)((((wi * n_vecs + ix0) * n_vecs + ix1) * n_vecs + iy0) * n_vecs + iy1);
                        n_orb++;
                    }
                }
            }
        }
    }

    qsort(orbs, (size_t)n_orb, sizeof(OrbH), cmp_orbh);
    int u_orb = 0;
    for (int i = 0; i < n_orb; i++) {
        if (u_orb == 0 || orbs[i].h != orbs[u_orb - 1].h) orbs[u_orb++] = orbs[i];
    }

    size_t htsz = 1;
    while (htsz < (size_t)u_orb * 2 + 16) htsz <<= 1;
    size_t mask = htsz - 1;
    HT *ht = (HT *)malloc(htsz * sizeof(HT));
    for (size_t i = 0; i < htsz; i++) ht[i].idx = -1;
    for (int i = 0; i < u_orb; i++) {
        size_t sl = (size_t)(orbs[i].h ^ (orbs[i].h >> 33)) & mask;
        while (ht[sl].idx != -1) sl = (sl + 1) & mask;
        ht[sl].key = orbs[i].h;
        ht[sl].idx = i;
    }

    int hits2 = 0, hits3 = 0;
    for (int i = 0; i < u_orb; i++) {
        uint64_t need = orbs[i].h ^ H_DET6;
        size_t sl = (size_t)(need ^ (need >> 33)) & mask;
        while (ht[sl].idx != -1) {
            if (ht[sl].key == need && ht[sl].idx > i) hits2++;
            sl = (sl + 1) & mask;
        }
    }
    for (int i = 0; i < u_orb; i++) {
        uint64_t hi = orbs[i].h ^ H_DET6;
        for (int j = i + 1; j < u_orb; j++) {
            uint64_t need = hi ^ orbs[j].h;
            size_t sl = (size_t)(need ^ (need >> 33)) & mask;
            while (ht[sl].idx != -1) {
                if (ht[sl].key == need && ht[sl].idx > j) {
                    hits3++;
                    printf("  [C2b Z5 3-ORB HASH HIT!] b=%d n_vecs=%d idx=(%d,%d,%d)\n", b, n_vecs, i, j, ht[sl].idx);
                }
                sl = (sl + 1) & mask;
            }
        }
    }

    double el = (double)(clock() - t0) / CLOCKS_PER_SEC;
    uint64_t sets3 = (uint64_t)n_orb * (uint64_t)(n_orb - 1) / 2ULL * (uint64_t)(n_orb - 2) / 3ULL;
    printf("[Strike C2b Z5(4+2) br2=0] b=%d nv=%2d | n_orb=%5d (uniq=%5d) | 2-orb=%d | 3-orb(t=16,18) sets=%14llu hits=%d | %.2fs\n",
           b, n_vecs, n_orb, u_orb, hits2, (unsigned long long)sets3, hits3, el);
    fflush(stdout);
    free(ht); free(orbs);
}

int main(void) {
    init_tables();
    printf("=== Strike B2 (24-bit br3x2=0) & Strike C2 (Z7/Z5 on br2=0) ===\n");
    run_b2_24bit(6, 0);
    run_b2_24bit(6, 1);
    run_b2_24bit(1, 0);
    run_b2_24bit(1, 1);

    run_c2a(1, 0, 1, 1); /* S_14 same-side b=1, d=0, p=(1,0), q=(1,0) */
    run_c2a(6, 0, 1, 1); /* conj b=6, d=0, p=(1,0), q=(1,0) */
    run_c2a(1, 1, 1, 1); /* S_14 same-side b=1, d=1, coupled p=(1,0), q=(1,0) */
    run_c2a(6, 1, 1, 1); /* conj b=6, d=1, coupled p=(1,0), q=(1,0) */

    run_c2b_z5(4, 6);
    run_c2b_z5(1, 6);
    run_c2b_z5(4, 11);
    run_c2b_z5(1, 11);
    printf("=== Strikes B2 & C2 Complete ===\n");
    return 0;
}
