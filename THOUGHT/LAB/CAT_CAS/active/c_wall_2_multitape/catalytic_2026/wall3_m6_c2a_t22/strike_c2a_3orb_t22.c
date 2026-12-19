/*
 * MOONSHOT_BRANCH: wall3_m6_c2a_t22
 * CORE_TARGET: Attack 1 -- Exact C99 MITM for C2a 3-orbit + 1 fixed matrix (t=22 = 7+7+7+1) on br2=0
 * BRANCH_STATUS: OPEN
 *
 * Exhaustively searches ALL 3-orbit + 1 fixed matrix sets (t=22) in C2a (Z_7(3+3_fix), b=1, W in F_8)
 * across all 299,593 size-7 orbits = 37,449 Class-0 (W=0, det_3=0) + 262,144 Class-1 (W=I_3, det_3=1),
 * exploiting:
 *   1. Exact fixed-point theorem for b=1: F has W=0, u=r3=X=Y=0, (d_F,p_F,q_F)=(d,p,q), so F vanishes
 *      on all k>=3 minors and all 221 k=2 minors outside {3,4,5}x{3,4,5}.
 *   2. Exact det_3(W) parity: sum det_3(W) = 0 mod 2 forces Case (0,0,0) or Case (1,1,0).
 *   3. Exact det_6 parity: sum det_6 = 1 mod 2 splits into 5 exact subcases.
 *   4. Exact Frobenius Z_3 symmetry diag(F, I_3) A diag(F^-1, I_3) (F*P3*F^-1 = P3^2) reducing Class-0
 *      by ~3x without losing a single witness.
 *   5. L2-cache-resident 22-bit Bloom filter + chained hash table for >200M lookups/sec.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror strike_c2a_3orb_t22.c -o strike_c2a_3orb_t22 -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static uint8_t P3P[7][3][3];
static uint8_t LVEC3[7][8], RVEC3[7][8];
static uint8_t FROB_L[8], FROB_R[8]; /* F*v and v*F^-1 for Frobenius F = [[1,0,1],[0,1,1],[1,0,0]] */

static int COMB2[15][2], COMB3[20][3], COMB4[15][4];
static int COMB5[6][5] = {
    {1,2,3,4,5},{0,2,3,4,5},{0,1,3,4,5},{0,1,2,4,5},{0,1,2,3,5},{0,1,2,3,4}
};

static uint64_t H_SIG19[19];
static uint64_t K2_HASH[15][64][64];
static uint64_t H_K3[20][4];
static uint8_t DET3_TBL[512];

static uint64_t sm64(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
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

    /* Frobenius F = [[1,0,1],[0,1,1],[1,0,0]], F^-1 = F^2 = [[0,0,1],[1,1,1],[1,0,1]] */
    uint8_t F[3][3] = {{1,0,1},{0,1,1},{1,0,0}};
    uint8_t Finv[3][3] = {{0,0,1},{1,1,1},{1,0,1}};
    for (int v = 0; v < 8; v++) {
        uint8_t fl = 0, fr = 0;
        for (int r = 0; r < 3; r++) {
            int s1 = 0, s2 = 0;
            for (int c = 0; c < 3; c++) {
                if (F[r][c] && ((v >> c) & 1)) s1 ^= 1;
                if (((v >> c) & 1) && Finv[c][r]) s2 ^= 1;
            }
            if (s1) fl |= (uint8_t)(1U << r);
            if (s2) fr |= (uint8_t)(1U << r);
        }
        FROB_L[v] = fl;
        FROB_R[v] = fr;
    }

    for (int w = 0; w < 512; w++) {
        uint8_t r[6] = {(uint8_t)(w & 7), (uint8_t)((w >> 3) & 7), (uint8_t)((w >> 6) & 7), 0, 0, 0};
        DET3_TBL[w] = (uint8_t)det_rows(3, r);
    }

    uint64_t seed = 0x20261217beef0001ULL;
    for (int i = 0; i < 19; i++) H_SIG19[i] = sm64(&seed);
    for (int i = 0; i < 20; i++)
        for (int j = 0; j < 4; j++) H_K3[i][j] = sm64(&seed);

    /* Hash ONLY k=2 minors that vanish on F: exclude (ci >= 12 && cj >= 12) which are in {3,4,5}x{3,4,5} */
    uint64_t hk2[15][15];
    for (int i = 0; i < 15; i++)
        for (int j = 0; j < 15; j++)
            hk2[i][j] = (i >= 12 && j >= 12) ? 0ULL : sm64(&seed);

    for (int ci = 0; ci < 15; ci++) {
        for (int r0 = 0; r0 < 64; r0++) {
            for (int r1 = 0; r1 < 64; r1++) {
                uint64_t h = 0;
                for (int cj = 0; cj < 15; cj++) {
                    if (hk2[ci][cj] == 0) continue;
                    int c0 = COMB2[cj][0], c1 = COMB2[cj][1];
                    if ((((r0 >> c0) & 1) & ((r1 >> c1) & 1)) ^ (((r0 >> c1) & 1) & ((r1 >> c0) & 1)))
                        h ^= hk2[ci][cj];
                }
                K2_HASH[ci][r0][r1] = h;
            }
        }
    }
}

static inline void decode_c2a_w(uint32_t w9, uint32_t v18, int d_bit, int p_bits, int q_bits, uint8_t A[6]) {
    uint8_t u  = (uint8_t)(v18 & 7U);
    uint8_t r3 = (uint8_t)((v18 >> 3) & 7U);
    uint8_t x0 = (uint8_t)((v18 >> 6) & 7U);
    uint8_t x1 = (uint8_t)((v18 >> 9) & 7U);
    uint8_t y0 = (uint8_t)((v18 >> 12) & 7U);
    uint8_t y1 = (uint8_t)((v18 >> 15) & 7U);
    for (int r = 0; r < 3; r++) {
        A[r] = (uint8_t)(((w9 >> (3 * r)) & 7U) |
                         (((u >> r) & 1U) << 3) |
                         (((x0 >> r) & 1U) << 4) |
                         (((x1 >> r) & 1U) << 5));
    }
    A[3] = (uint8_t)(r3 | ((d_bit & 1U) << 3) | ((p_bits & 3U) << 4));
    A[4] = (uint8_t)(y0 | (((q_bits >> 0) & 1U) << 3));
    A[5] = (uint8_t)(y1 | (((q_bits >> 1) & 1U) << 3));
}

static inline void gen_orbit7_b1(const uint8_t A0[6], uint8_t orb[7][6]) {
    memcpy(orb[0], A0, 6);
    for (int e = 1; e < 7; e++) {
        const uint8_t *prev = orb[e - 1];
        uint8_t wr0 = RVEC3[1][prev[0] & 7U];
        uint8_t wr1 = RVEC3[1][prev[1] & 7U];
        uint8_t wr2 = RVEC3[1][prev[2] & 7U];
        uint8_t c3 = (uint8_t)(((prev[0] >> 3) & 1U) | (((prev[1] >> 3) & 1U) << 1) | (((prev[2] >> 3) & 1U) << 2));
        uint8_t c4 = (uint8_t)(((prev[0] >> 4) & 1U) | (((prev[1] >> 4) & 1U) << 1) | (((prev[2] >> 4) & 1U) << 2));
        uint8_t c5 = (uint8_t)(((prev[0] >> 5) & 1U) | (((prev[1] >> 5) & 1U) << 1) | (((prev[2] >> 5) & 1U) << 2));
        c3 = LVEC3[1][c3]; c4 = LVEC3[1][c4]; c5 = LVEC3[1][c5];
        orb[e][0] = (uint8_t)(wr2 | (((c3 >> 0) & 1U) << 3) | (((c4 >> 0) & 1U) << 4) | (((c5 >> 0) & 1U) << 5));
        orb[e][1] = (uint8_t)((wr0 ^ wr2) | (((c3 >> 1) & 1U) << 3) | (((c4 >> 1) & 1U) << 4) | (((c5 >> 1) & 1U) << 5));
        orb[e][2] = (uint8_t)(wr1 | (((c3 >> 2) & 1U) << 3) | (((c4 >> 2) & 1U) << 4) | (((c5 >> 2) & 1U) << 5));
        orb[e][3] = (uint8_t)(RVEC3[1][prev[3] & 7U] | (prev[3] & 0x38U));
        orb[e][4] = (uint8_t)(RVEC3[1][prev[4] & 7U] | (prev[4] & 0x38U));
        orb[e][5] = (uint8_t)(RVEC3[1][prev[5] & 7U] | (prev[5] & 0x38U));
    }
}

static inline uint32_t compute_sig19(const uint8_t A[6], uint32_t w9) {
    uint32_t sig = DET3_TBL[w9];
    int bit = 1;
    for (int ir = 0; ir < 3; ir++) {
        int r3 = 3 + ir;
        for (int jc = 0; jc < 3; jc++) {
            int c3 = 3 + jc;
            uint8_t m[6];
            m[0] = (uint8_t)((A[0] & 7U) | (((A[0] >> c3) & 1U) << 3));
            m[1] = (uint8_t)((A[1] & 7U) | (((A[1] >> c3) & 1U) << 3));
            m[2] = (uint8_t)((A[2] & 7U) | (((A[2] >> c3) & 1U) << 3));
            m[3] = (uint8_t)((A[r3] & 7U) | (((A[r3] >> c3) & 1U) << 3));
            if (det_rows(4, m)) sig |= (1U << bit);
            bit++;
        }
    }
    static const int P2[3][2] = {{4, 5}, {3, 5}, {3, 4}};
    for (int ir = 0; ir < 3; ir++) {
        int rA = P2[ir][0], rB = P2[ir][1];
        for (int jc = 0; jc < 3; jc++) {
            int cA = P2[jc][0], cB = P2[jc][1];
            uint8_t m[6];
            m[0] = (uint8_t)((A[0] & 7U) | (((A[0] >> cA) & 1U) << 3) | (((A[0] >> cB) & 1U) << 4));
            m[1] = (uint8_t)((A[1] & 7U) | (((A[1] >> cA) & 1U) << 3) | (((A[1] >> cB) & 1U) << 4));
            m[2] = (uint8_t)((A[2] & 7U) | (((A[2] >> cA) & 1U) << 3) | (((A[2] >> cB) & 1U) << 4));
            m[3] = (uint8_t)((A[rA] & 7U) | (((A[rA] >> cA) & 1U) << 3) | (((A[rA] >> cB) & 1U) << 4));
            m[4] = (uint8_t)((A[rB] & 7U) | (((A[rB] >> cA) & 1U) << 3) | (((A[rB] >> cB) & 1U) << 4));
            if (det_rows(5, m)) sig |= (1U << bit);
            bit++;
        }
    }
    return sig;
}

static inline uint64_t hash_orbit_t22(const uint8_t orb[7][6], uint32_t sig19) {
    uint64_t h = 0;
    for (int i = 0; i < 19; i++) {
        if ((sig19 >> i) & 1U) h ^= H_SIG19[i];
    }
    static const int J3[4][3] = {{0,1,4}, {0,2,5}, {1,3,4}, {2,3,5}};
    for (int e = 0; e < 7; e++) {
        const uint8_t *M = orb[e];
        for (int ci = 0; ci < 15; ci++) {
            h ^= K2_HASH[ci][M[COMB2[ci][0]]][M[COMB2[ci][1]]];
        }
        for (int ci = 0; ci < 20; ci++) {
            uint8_t a0 = M[COMB3[ci][0]], a1 = M[COMB3[ci][1]], a2 = M[COMB3[ci][2]];
            for (int sj = 0; sj < 4; sj++) {
                int c0 = J3[sj][0], c1 = J3[sj][1], c2 = J3[sj][2];
                int w = (((a0 >> c0) & 1) << 0) | (((a0 >> c1) & 1) << 1) | (((a0 >> c2) & 1) << 2) |
                        (((a1 >> c0) & 1) << 3) | (((a1 >> c1) & 1) << 4) | (((a1 >> c2) & 1) << 5) |
                        (((a2 >> c0) & 1) << 6) | (((a2 >> c1) & 1) << 7) | (((a2 >> c2) & 1) << 8);
                if (DET3_TBL[w]) h ^= H_K3[ci][sj];
            }
        }
    }
    return h;
}

static int verify_all_924(int n_mats, uint8_t (*mats)[6]) {
    int viol = (n_mats & 1) ? 1 : 0;
    int d6 = 0;
    for (int m = 0; m < n_mats; m++) {
        uint8_t tmp[6]; memcpy(tmp, mats[m], 6);
        d6 ^= det_rows(6, tmp);
    }
    if (d6 != 1) viol++;
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= ((mats[m][i] >> j) & 1);
            if (s) viol++;
        }
    for (int ci = 0; ci < 15; ci++)
        for (int cj = 0; cj < 15; cj++) {
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= subdet(mats[m], 2, COMB2[ci], COMB2[cj]);
            if (s) viol++;
        }
    for (int ci = 0; ci < 20; ci++)
        for (int cj = 0; cj < 20; cj++) {
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= subdet(mats[m], 3, COMB3[ci], COMB3[cj]);
            if (s) viol++;
        }
    for (int ci = 0; ci < 15; ci++)
        for (int cj = 0; cj < 15; cj++) {
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= subdet(mats[m], 4, COMB4[ci], COMB4[cj]);
            if (s) viol++;
        }
    for (int ci = 0; ci < 6; ci++)
        for (int cj = 0; cj < 6; cj++) {
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= subdet(mats[m], 5, COMB5[ci], COMB5[cj]);
            if (s) viol++;
        }
    return viol;
}

static inline uint32_t v18_min_z7(uint32_t v) {
    uint8_t u = (uint8_t)(v & 7U), r3 = (uint8_t)((v >> 3) & 7U);
    uint8_t x0 = (uint8_t)((v >> 6) & 7U), x1 = (uint8_t)((v >> 9) & 7U);
    uint8_t y0 = (uint8_t)((v >> 12) & 7U), y1 = (uint8_t)((v >> 15) & 7U);
    uint32_t mn = v;
    for (int e = 1; e < 7; e++) {
        u = LVEC3[1][u]; x0 = LVEC3[1][x0]; x1 = LVEC3[1][x1];
        r3 = RVEC3[1][r3]; y0 = RVEC3[1][y0]; y1 = RVEC3[1][y1];
        uint32_t ve = (uint32_t)u | ((uint32_t)r3 << 3) | ((uint32_t)x0 << 6) |
                      ((uint32_t)x1 << 9) | ((uint32_t)y0 << 12) | ((uint32_t)y1 << 15);
        if (ve < mn) mn = ve;
    }
    return mn;
}

static inline uint32_t v18_frob(uint32_t v) {
    uint8_t u  = FROB_L[v & 7U];
    uint8_t r3 = FROB_R[(v >> 3) & 7U];
    uint8_t x0 = FROB_L[(v >> 6) & 7U];
    uint8_t x1 = FROB_L[(v >> 9) & 7U];
    uint8_t y0 = FROB_R[(v >> 12) & 7U];
    uint8_t y1 = FROB_R[(v >> 15) & 7U];
    return (uint32_t)u | ((uint32_t)r3 << 3) | ((uint32_t)x0 << 6) |
           ((uint32_t)x1 << 9) | ((uint32_t)y0 << 12) | ((uint32_t)y1 << 15);
}

typedef struct { uint64_t h; uint32_t v18; uint8_t is_w1; } Orb;

/* Compact Bloom + Chained Hash Table for fast 3-SUM lookups */
#define BLOOM_BITS 22
#define BLOOM_WORDS (1U << (BLOOM_BITS - 6))
#define BLOOM_MASK ((1U << BLOOM_BITS) - 1U)

typedef struct {
    uint64_t *bloom;
    int32_t *head;
    int32_t *next;
    size_t ht_mask;
    const Orb *arr;
    int n;
} FastSet;

static void fastset_init(FastSet *fs, const Orb *arr, int n) {
    fs->arr = arr;
    fs->n = n;
    fs->bloom = (uint64_t *)calloc(BLOOM_WORDS, sizeof(uint64_t));
    size_t htsz = 1;
    while (htsz < (size_t)n * 2 + 16) htsz <<= 1;
    fs->ht_mask = htsz - 1;
    fs->head = (int32_t *)malloc(htsz * sizeof(int32_t));
    fs->next = (int32_t *)malloc(((size_t)n + 1) * sizeof(int32_t));
    for (size_t i = 0; i < htsz; i++) fs->head[i] = -1;
    for (int i = 0; i < n; i++) {
        uint64_t h = arr[i].h;
        uint32_t b1 = (uint32_t)(h & BLOOM_MASK);
        uint32_t b2 = (uint32_t)((h >> 22) & BLOOM_MASK);
        fs->bloom[b1 >> 6] |= (1ULL << (b1 & 63U));
        fs->bloom[b2 >> 6] |= (1ULL << (b2 & 63U));
        size_t sl = (size_t)(h ^ (h >> 33)) & fs->ht_mask;
        fs->next[i] = fs->head[sl];
        fs->head[sl] = i;
    }
}

static void fastset_free(FastSet *fs) {
    free(fs->bloom); free(fs->head); free(fs->next);
}

static inline int fastset_probe(const FastSet *fs, uint64_t need) {
    uint32_t b1 = (uint32_t)(need & BLOOM_MASK);
    if (!((fs->bloom[b1 >> 6] >> (b1 & 63U)) & 1ULL)) return -1;
    uint32_t b2 = (uint32_t)((need >> 22) & BLOOM_MASK);
    if (!((fs->bloom[b2 >> 6] >> (b2 & 63U)) & 1ULL)) return -1;
    size_t sl = (size_t)(need ^ (need >> 33)) & fs->ht_mask;
    return fs->head[sl];
}

static void check_hit(const Orb *o1, const Orb *o2, const Orb *o3,
                      int d_bit, int p_bits, int q_bits,
                      uint64_t *hits_h, uint64_t *hits_924, int *min_viol) {
    /* Ensure all 3 orbits are distinct */
    if (o1->is_w1 == o2->is_w1 && o1->v18 == o2->v18) return;
    if (o1->is_w1 == o3->is_w1 && o1->v18 == o3->v18) return;
    if (o2->is_w1 == o3->is_w1 && o2->v18 == o3->v18) return;

    (*hits_h)++;
    uint8_t mats[22][6];
    uint8_t A[6];
    const Orb *os[3] = {o1, o2, o3};
    for (int k = 0; k < 3; k++) {
        uint32_t w9 = os[k]->is_w1 ? 0x111U : 0U; /* I_3 = 0b001_010_100 = 0x111? WAIT: row0=1, row1=2, row2=4 -> 1 | (2<<3) | (4<<6) = 1 + 16 + 256 = 273 = 0x111! */
        decode_c2a_w(w9, os[k]->v18, d_bit, p_bits, q_bits, A);
        gen_orbit7_b1(A, mats + 7 * k);
    }
    /* Fixed point F: W=0, v18=0, same (d, p, q) */
    decode_c2a_w(0U, 0U, d_bit, p_bits, q_bits, mats[21]);

    int v = verify_all_924(22, mats);
    if (v < *min_viol) *min_viol = v;
    if (v == 0) {
        (*hits_924)++;
        printf("  [C2a t=22 0/924 WITNESS!!] d=%d p=%d q=%d | (%d,0x%05x) (%d,0x%05x) (%d,0x%05x)\n",
               d_bit, p_bits, q_bits,
               o1->is_w1, o1->v18, o2->is_w1, o2->v18, o3->is_w1, o3->v18);
        fflush(stdout);
    }
}

static void run_3orb_t22(int d_bit, int p_bits, int q_bits) {
    clock_t t0 = clock();

    Orb *c0_d0 = (Orb *)malloc(40000 * sizeof(Orb));
    Orb *c0_d1 = (Orb *)malloc(10000 * sizeof(Orb));
    Orb *c0_d0_frob = (Orb *)malloc(15000 * sizeof(Orb));
    Orb *c0_d1_frob = (Orb *)malloc(5000 * sizeof(Orb));
    Orb *c1_d0 = (Orb *)malloc(262144 * sizeof(Orb));
    Orb *c1_d1 = (Orb *)malloc(262144 * sizeof(Orb));
    int n00 = 0, n01 = 0, n00f = 0, n01f = 0, n10 = 0, n11 = 0;

    /* Enumerate Class 0 (W=0): 37,449 canonical Z_7 orbits */
    for (uint32_t v = 1; v < (1U << 18); v++) {
        if (v18_min_z7(v) != v) continue;
        uint8_t A[6], tmp[6], orb[7][6];
        decode_c2a_w(0U, v, d_bit, p_bits, q_bits, A);
        memcpy(tmp, A, 6);
        int d6 = det_rows(6, tmp);
        uint32_t sig19 = compute_sig19(A, 0U);
        gen_orbit7_b1(A, orb);
        uint64_t h = hash_orbit_t22(orb, sig19);
        Orb o = {h, v, 0};

        /* Check Frobenius canonicality */
        uint32_t f1 = v18_min_z7(v18_frob(v));
        uint32_t f2 = v18_min_z7(v18_frob(f1));
        int is_frob_min = (v <= f1 && v <= f2);

        if (d6) {
            c0_d1[n01++] = o;
            if (is_frob_min) c0_d1_frob[n01f++] = o;
        } else {
            c0_d0[n00++] = o;
            if (is_frob_min) c0_d0_frob[n00f++] = o;
        }
    }

    /* Enumerate Class 1 (W=I_3 = 0x111): all 262,144 orbits */
    for (uint32_t v = 0; v < (1U << 18); v++) {
        uint8_t A[6], tmp[6], orb[7][6];
        decode_c2a_w(0x111U, v, d_bit, p_bits, q_bits, A);
        memcpy(tmp, A, 6);
        int d6 = det_rows(6, tmp);
        uint32_t sig19 = compute_sig19(A, 0x111U);
        gen_orbit7_b1(A, orb);
        uint64_t h = hash_orbit_t22(orb, sig19);
        Orb o = {h, v, 1};
        if (d6) c1_d1[n11++] = o;
        else c1_d0[n10++] = o;
    }

    FastSet fs00, fs01, fs10, fs11;
    fastset_init(&fs00, c0_d0, n00);
    fastset_init(&fs01, c0_d1, n01);
    fastset_init(&fs10, c1_d0, n10);
    fastset_init(&fs11, c1_d1, n11);

    uint64_t hits_h = 0, hits_924 = 0;
    int min_viol = 924;

    /* Subcase (0,0,0)-A: c0_d1_frob x c0_d0 -> c0_d0 */
    for (int i = 0; i < n01f; i++) {
        uint64_t hi = c0_d1_frob[i].h;
        for (int j = 0; j < n00; j++) {
            uint64_t need = hi ^ c0_d0[j].h;
            for (int32_t idx = fastset_probe(&fs00, need); idx != -1; idx = fs00.next[idx]) {
                if (idx > j && c0_d0[idx].h == need)
                    check_hit(&c0_d1_frob[i], &c0_d0[j], &c0_d0[idx], d_bit, p_bits, q_bits, &hits_h, &hits_924, &min_viol);
            }
        }
    }

    /* Subcase (0,0,0)-B: c0_d1_frob x c0_d1 -> c0_d1 */
    for (int i = 0; i < n01f; i++) {
        uint64_t hi = c0_d1_frob[i].h;
        for (int j = 0; j < n01; j++) {
            if (c0_d1[j].v18 <= c0_d1_frob[i].v18) continue;
            uint64_t need = hi ^ c0_d1[j].h;
            for (int32_t idx = fastset_probe(&fs01, need); idx != -1; idx = fs01.next[idx]) {
                if (idx > j && c0_d1[idx].h == need)
                    check_hit(&c0_d1_frob[i], &c0_d1[j], &c0_d1[idx], d_bit, p_bits, q_bits, &hits_h, &hits_924, &min_viol);
            }
        }
    }

    /* Subcase (1,1,0)-A: c0_d1_frob x c1_d1 -> c1_d1 */
    for (int i = 0; i < n01f; i++) {
        uint64_t hi = c0_d1_frob[i].h;
        for (int j = 0; j < n11; j++) {
            uint64_t need = hi ^ c1_d1[j].h;
            for (int32_t idx = fastset_probe(&fs11, need); idx != -1; idx = fs11.next[idx]) {
                if (idx > j && c1_d1[idx].h == need)
                    check_hit(&c0_d1_frob[i], &c1_d1[j], &c1_d1[idx], d_bit, p_bits, q_bits, &hits_h, &hits_924, &min_viol);
            }
        }
    }

    /* Subcase (1,1,0)-B: c0_d1_frob x c1_d0 -> c1_d0 */
    for (int i = 0; i < n01f; i++) {
        uint64_t hi = c0_d1_frob[i].h;
        for (int j = 0; j < n10; j++) {
            uint64_t need = hi ^ c1_d0[j].h;
            for (int32_t idx = fastset_probe(&fs10, need); idx != -1; idx = fs10.next[idx]) {
                if (idx > j && c1_d0[idx].h == need)
                    check_hit(&c0_d1_frob[i], &c1_d0[j], &c1_d0[idx], d_bit, p_bits, q_bits, &hits_h, &hits_924, &min_viol);
            }
        }
    }

    /* Subcase (1,1,0)-C: c0_d0_frob x c1_d1 -> c1_d0 */
    for (int i = 0; i < n00f; i++) {
        uint64_t hi = c0_d0_frob[i].h;
        for (int j = 0; j < n11; j++) {
            uint64_t need = hi ^ c1_d1[j].h;
            for (int32_t idx = fastset_probe(&fs10, need); idx != -1; idx = fs10.next[idx]) {
                if (c1_d0[idx].h == need)
                    check_hit(&c0_d0_frob[i], &c1_d1[j], &c1_d0[idx], d_bit, p_bits, q_bits, &hits_h, &hits_924, &min_viol);
            }
        }
    }

    double el = (double)(clock() - t0) / CLOCKS_PER_SEC;
    uint64_t total_sets =
        (uint64_t)n01 * (uint64_t)n00 * (uint64_t)(n00 - 1) / 2ULL +
        (uint64_t)n01 * (uint64_t)(n01 - 1) * (uint64_t)(n01 - 2) / 6ULL +
        (uint64_t)n01 * (uint64_t)n11 * (uint64_t)(n11 - 1) / 2ULL +
        (uint64_t)n01 * (uint64_t)n10 * (uint64_t)(n10 - 1) / 2ULL +
        (uint64_t)n00 * (uint64_t)n11 * (uint64_t)n10;

    printf("[Attack 1 C2a 3-orb+F t=22] b=1 (d=%d,p=%d,q=%d) | C0=(d1:%d/%d, d0:%d/%d) C1=(d1:%d, d0:%d) | sets=%llu | exact_924=%llu (h=%llu, min_viol=%d) | %.2fs\n",
           d_bit, p_bits, q_bits, n01f, n01, n00f, n00, n11, n10,
           (unsigned long long)total_sets,
           (unsigned long long)hits_924, (unsigned long long)hits_h,
           hits_h ? min_viol : -1, el);
    fflush(stdout);

    fastset_free(&fs00); fastset_free(&fs01); fastset_free(&fs10); fastset_free(&fs11);
    free(c0_d0); free(c0_d1); free(c0_d0_frob); free(c0_d1_frob); free(c1_d0); free(c1_d1);
}

int main(void) {
    init_tables();
    printf("=== Attack 1: C2a 3-Orbit + 1 Fixed Matrix (t=22 = 7+7+7+1) on br2=0 ===\n");
    fflush(stdout);
    run_3orb_t22(0, 1, 1);
    run_3orb_t22(1, 1, 1);
    run_3orb_t22(0, 1, 0);
    run_3orb_t22(1, 1, 0);
    run_3orb_t22(0, 0, 0);
    run_3orb_t22(1, 0, 0);
    printf("=== Attack 1 Complete ===\n");
    return 0;
}
