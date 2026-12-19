/*
 * MOONSHOT_BRANCH: wall3_break_br3_trap
 * CORE_TARGET: Attack 2 -- m=6, t=22 Mixed-(p_i, q_i) Border Z_7(3+3_fix) on br2=0 (Escaping Theorem 2 / br3=0)
 * BRANCH_STATUS: OPEN
 *
 * Exhaustively searches ALL 4 canonical equivalence classes of k=2-valid mixed-(p_i, q_i)
 * border triples on br2=0 (928 valid triples out of 4096 collapse to 4 canonical classes
 * under translation, GL_2 x GL_2 on rows/cols {4,5}, S_3 orbit permutation, and transpose):
 *   - Class 0 (16 triples):  (0,0), (0,0), (0,0) -> F=(0,0)  [mixed d_i escaping br3=0]
 *   - Class 1 (288 triples): (0,0), (0,0), (0,1) -> F=(0,1)  [varying q_i]
 *   - Class 2 (432 triples): (0,0), (0,0), (1,1) -> F=(1,1)  [varying p_i and q_i]
 *   - Class 3 (192 triples): (0,0), (0,1), (0,2) -> F=(0,3)  [3 distinct q_i + 4th in F]
 *
 * Tests BOTH:
 *   - Mode "f8_01" / "f8_23": Full W in F_8 ({0, I_3}) with ALL mixed d_i in {0,1} (WLOG d_A=0).
 *   - Mode "nonf8": All 3 non-F_8 rank-3 pair-diff W-orbits {0, I_3=0x111, F=0x075, F^2=0x19a}
 *     across mixed Classes 1, 2, 3 (d_i = 0).
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror attack2_m6_mixed_border_t22.c -o attack2_m6_mixed_border_t22 -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static uint8_t P3P[7][3][3];
static uint8_t LVEC3[7][8], RVEC3[7][8];
static uint8_t FROB_L[8], FROB_R[8];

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

    uint64_t seed = 0x20261217beef0002ULL;
    for (int i = 0; i < 19; i++) H_SIG19[i] = sm64(&seed);
    for (int i = 0; i < 20; i++)
        for (int j = 0; j < 4; j++) H_K3[i][j] = sm64(&seed);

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

static inline void decode_br2(uint32_t w9, uint32_t v18, int d_bit, int p_bits, int q_bits, uint8_t A[6]) {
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
    /* Ban any duplicate matrices */
    for (int i = 0; i < n_mats; i++) {
        for (int j = i + 1; j < n_mats; j++) {
            if (memcmp(mats[i], mats[j], 6) == 0) return 999;
        }
    }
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

typedef struct {
    uint64_t h;
    uint32_t v18;
    uint16_t w9;
    uint8_t d_bit;
    uint8_t pq; /* p | (q << 2) */
} Orb;

#define BLOOM_BITS 23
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
        uint32_t b2 = (uint32_t)((h >> 23) & BLOOM_MASK);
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
    uint32_t b2 = (uint32_t)((need >> 23) & BLOOM_MASK);
    if (!((fs->bloom[b2 >> 6] >> (b2 & 63U)) & 1ULL)) return -1;
    size_t sl = (size_t)(need ^ (need >> 33)) & fs->ht_mask;
    return fs->head[sl];
}

static inline int same_orb(const Orb *a, const Orb *b) {
    return a->w9 == b->w9 && a->v18 == b->v18 && a->d_bit == b->d_bit && a->pq == b->pq;
}

static void check_hit(const Orb *o1, const Orb *o2, const Orb *o3,
                      const char *label, int ban_all_d0,
                      uint64_t *hits_h, uint64_t *hits_924, int *min_viol) {
    if (same_orb(o1, o2) || same_orb(o1, o3) || same_orb(o2, o3)) return;
    if (ban_all_d0 && o1->d_bit == 0 && o2->d_bit == 0 && o3->d_bit == 0) return;
    (*hits_h)++;
    uint8_t mats[22][6];
    uint8_t A[6];
    const Orb *os[3] = {o1, o2, o3};
    for (int k = 0; k < 3; k++) {
        int p = os[k]->pq & 3, q = (os[k]->pq >> 2) & 3;
        decode_br2(os[k]->w9, os[k]->v18, os[k]->d_bit, p, q, A);
        gen_orbit7_b1(A, mats + 7 * k);
    }
    int d_f = (o1->d_bit ^ o2->d_bit ^ o3->d_bit) & 1;
    int p_f = (o1->pq ^ o2->pq ^ o3->pq) & 3;
    int q_f = ((o1->pq ^ o2->pq ^ o3->pq) >> 2) & 3;
    decode_br2(0U, 0U, d_f, p_f, q_f, mats[21]);

    int v = verify_all_924(22, mats);
    if (v < *min_viol) *min_viol = v;
    if (v == 0) {
        (*hits_924)++;
        if (*hits_924 <= 3) {
        printf("\n*** [%s 0/924 WITNESS!!] ***\n", label);
        for (int k = 0; k < 3; k++) {
            printf("  O%d: w=0x%03x d=%d p=%d q=%d v18=0x%05x\n", k + 1,
                   os[k]->w9, os[k]->d_bit, os[k]->pq & 3, (os[k]->pq >> 2) & 3, os[k]->v18);
        }
        printf("  F:  w=0x000 d=%d p=%d q=%d\n", d_f, p_f, q_f);
        printf("  22 MATRICES (6x6 rows as 6-bit hex):\n");
        for (int m = 0; m < 22; m++) {
            uint64_t packed = 0;
            for (int r = 0; r < 6; r++) packed |= ((uint64_t)mats[m][r] << (6 * r));
            printf("    0x%09llx%s", (unsigned long long)packed, (m % 4 == 3 || m == 21) ? "\n" : "");
        }
        fflush(stdout);
        }
    }
}

typedef struct {
    Orb *d0; int n0;
    Orb *d1; int n1;
    Orb *d0_frob; int n0f;
    Orb *d1_frob; int n1f;
} Pool;

static void build_w0_pool(Pool *pl, int p_bits, int q_bits, int d_lo, int d_hi) {
    int n_d = d_hi - d_lo + 1;
    pl->d0 = (Orb *)malloc((size_t)(40000 * n_d) * sizeof(Orb));
    pl->d1 = (Orb *)malloc((size_t)(10000 * n_d) * sizeof(Orb));
    pl->d0_frob = (Orb *)malloc((size_t)(15000 * n_d) * sizeof(Orb));
    pl->d1_frob = (Orb *)malloc((size_t)(5000 * n_d) * sizeof(Orb));
    pl->n0 = pl->n1 = pl->n0f = pl->n1f = 0;
    uint8_t pq = (uint8_t)((p_bits & 3) | ((q_bits & 3) << 2));

    for (int d_bit = d_lo; d_bit <= d_hi; d_bit++) {
        for (uint32_t v = 1; v < (1U << 18); v++) {
            if (v18_min_z7(v) != v) continue;
            uint8_t A[6], tmp[6], orb[7][6];
            decode_br2(0U, v, d_bit, p_bits, q_bits, A);
            memcpy(tmp, A, 6);
            int d6 = det_rows(6, tmp);
            uint32_t sig19 = compute_sig19(A, 0U);
            gen_orbit7_b1(A, orb);
            uint64_t h = hash_orbit_t22(orb, sig19);
            Orb o = {h, v, 0, (uint8_t)d_bit, pq};

            uint32_t f1 = v18_min_z7(v18_frob(v));
            uint32_t f2 = v18_min_z7(v18_frob(f1));
            int is_frob = (v <= f1 && v <= f2);

            if (d6) {
                pl->d1[pl->n1++] = o;
                if (is_frob) pl->d1_frob[pl->n1f++] = o;
            } else {
                pl->d0[pl->n0++] = o;
                if (is_frob) pl->d0_frob[pl->n0f++] = o;
            }
        }
    }
}

static void build_w1_pool(Pool *pl, const uint16_t *w1_list, int n_w1,
                          int p_bits, int q_bits, int d_lo, int d_hi) {
    int n_d = d_hi - d_lo + 1;
    pl->d0 = (Orb *)malloc((size_t)(262144 * n_w1 * n_d) * sizeof(Orb));
    pl->d1 = (Orb *)malloc((size_t)(262144 * n_w1 * n_d) * sizeof(Orb));
    pl->d0_frob = NULL; pl->d1_frob = NULL;
    pl->n0 = pl->n1 = pl->n0f = pl->n1f = 0;
    uint8_t pq = (uint8_t)((p_bits & 3) | ((q_bits & 3) << 2));

    for (int d_bit = d_lo; d_bit <= d_hi; d_bit++) {
        for (int iw = 0; iw < n_w1; iw++) {
            uint16_t w9 = w1_list[iw];
            for (uint32_t v = 0; v < (1U << 18); v++) {
                uint8_t A[6], tmp[6], orb[7][6];
                decode_br2(w9, v, d_bit, p_bits, q_bits, A);
                memcpy(tmp, A, 6);
                int d6 = det_rows(6, tmp);
                uint32_t sig19 = compute_sig19(A, w9);
                gen_orbit7_b1(A, orb);
                uint64_t h = hash_orbit_t22(orb, sig19);
                Orb o = {h, v, w9, (uint8_t)d_bit, pq};
                if (d6) pl->d1[pl->n1++] = o;
                else    pl->d0[pl->n0++] = o;
            }
        }
    }
}

static void free_pool(Pool *pl) {
    free(pl->d0); free(pl->d1);
    free(pl->d0_frob); free(pl->d1_frob);
}

static void probe_2_vs_1(const Orb *A, int nA, const Orb *B, int nB, const FastSet *fsC,
                         const char *label, int ban_all_d0,
                         uint64_t *hits_h, uint64_t *hits_924, int *min_viol) {
    for (int i = 0; i < nA; i++) {
        uint64_t ha = A[i].h;
        for (int j = 0; j < nB; j++) {
            uint64_t need = ha ^ B[j].h;
            int idx = fastset_probe(fsC, need);
            while (idx >= 0) {
                if (fsC->arr[idx].h == need) {
                    check_hit(&A[i], &B[j], &fsC->arr[idx], label, ban_all_d0,
                              hits_h, hits_924, min_viol);
                }
                idx = fsC->next[idx];
            }
        }
    }
}

/* Search one (W=0 on B1, W in W1 on B2, W in W1 on B3) + optionally (W=0, W=0, W=0) */
static void run_assignment(const char *label, const uint16_t *w1_list, int n_w1,
                           int p1, int q1, int p2, int q2, int p3, int q3,
                           int d_hi_23, int do_w000, int ban_all_d0) {
    clock_t t0 = clock();
    Pool pA, pB, pC;
    /* WLOG d_1 = 0 by translation S -> S + diag(0,0,0,d_1,0,0) */
    build_w0_pool(&pA, p1, q1, 0, 0);

    uint64_t hits_h = 0, hits_924 = 0;
    int min_viol = 999;
    double sets_checked = 0.0;

    if (do_w000) {
        Pool pB0, pC0;
        build_w0_pool(&pB0, p2, q2, 0, d_hi_23);
        build_w0_pool(&pC0, p3, q3, 0, d_hi_23);
        FastSet fsB0, fsC0, fsC1;
        fastset_init(&fsB0, pB0.d0, pB0.n0);
        fastset_init(&fsC0, pC0.d0, pC0.n0);
        fastset_init(&fsC1, pC0.d1, pC0.n1);

        probe_2_vs_1(pA.d1_frob, pA.n1f, pB0.d0, pB0.n0, &fsC0, label, ban_all_d0, &hits_h, &hits_924, &min_viol);
        probe_2_vs_1(pA.d0_frob, pA.n0f, pB0.d1, pB0.n1, &fsC0, label, ban_all_d0, &hits_h, &hits_924, &min_viol);
        probe_2_vs_1(pA.d0_frob, pA.n0f, pC0.d1, pC0.n1, &fsB0, label, ban_all_d0, &hits_h, &hits_924, &min_viol);
        probe_2_vs_1(pA.d1_frob, pA.n1f, pB0.d1, pB0.n1, &fsC1, label, ban_all_d0, &hits_h, &hits_924, &min_viol);

        sets_checked += (double)(pA.n0 + pA.n1) * (double)(pB0.n0 + pB0.n1) * (double)(pC0.n0 + pC0.n1);
        fastset_free(&fsB0); fastset_free(&fsC0); fastset_free(&fsC1);
        free_pool(&pB0); free_pool(&pC0);
    }

    build_w1_pool(&pB, w1_list, n_w1, p2, q2, 0, d_hi_23);
    int same_bc = (p2 == p3 && q2 == q3);
    if (!same_bc) {
        build_w1_pool(&pC, w1_list, n_w1, p3, q3, 0, d_hi_23);
    } else {
        pC = pB;
    }

    FastSet fsB0, fsC0, fsC1;
    fastset_init(&fsB0, pB.d0, pB.n0);
    if (same_bc) {
        fsC0 = fsB0;
    } else {
        fastset_init(&fsC0, pC.d0, pC.n0);
    }
    fastset_init(&fsC1, pC.d1, pC.n1);

    /* 4 det_6=1 parity splits: (1,0,0), (0,1,0), (0,0,1) [as A0 x C1 -> B0], (1,1,1) */
    probe_2_vs_1(pA.d1_frob, pA.n1f, pB.d0, pB.n0, &fsC0, label, ban_all_d0, &hits_h, &hits_924, &min_viol);
    probe_2_vs_1(pA.d0_frob, pA.n0f, pB.d1, pB.n1, &fsC0, label, ban_all_d0, &hits_h, &hits_924, &min_viol);
    if (!same_bc) {
        probe_2_vs_1(pA.d0_frob, pA.n0f, pC.d1, pC.n1, &fsB0, label, ban_all_d0, &hits_h, &hits_924, &min_viol);
    }
    probe_2_vs_1(pA.d1_frob, pA.n1f, pB.d1, pB.n1, &fsC1, label, ban_all_d0, &hits_h, &hits_924, &min_viol);

    /* Multiply by 2 for translation d_1 in {0,1} */
    double nA_tot = (double)(pA.n0 + pA.n1);
    double nB_tot = (double)(pB.n0 + pB.n1);
    double nC_tot = (double)(pC.n0 + pC.n1);
    sets_checked += (same_bc ? 0.5 : 1.0) * nA_tot * nB_tot * nC_tot;
    double dt = (double)(clock() - t0) / CLOCKS_PER_SEC;

    printf("[%s] B=(%d,%d)(%d,%d)(%d,%d) n_w1=%d d23=0..%d | A=(%d/%d,%d/%d) B=(%d,%d) C=(%d,%d) | sets=%.3e | hits=%llu exact=%llu min_viol=%d | %.2fs\n",
           label, p1, q1, p2, q2, p3, q3, n_w1, d_hi_23,
           pA.n1f, pA.n1, pA.n0f, pA.n0, pB.n1, pB.n0, pC.n1, pC.n0,
           sets_checked, (unsigned long long)hits_h, (unsigned long long)hits_924, min_viol, dt);
    fflush(stdout);

    fastset_free(&fsB0);
    if (!same_bc) fastset_free(&fsC0);
    fastset_free(&fsC1);
    free_pool(&pA);
    free_pool(&pB);
    if (!same_bc) free_pool(&pC);
}

int main(int argc, char **argv) {
    init_tables();
    const char *mode = (argc > 1) ? argv[1] : "all";
    static const uint16_t W_F8[1] = {0x111};
    static const uint16_t W_RK3[3] = {0x111, 0x075, 0x19a};

    printf("=== Attack 2: m=6, t=22 Mixed-(p_i, q_i) Border Z_7(3+3_fix) on br2=0 (mode=%s) ===\n", mode);

    if (strcmp(mode, "all") == 0 || strcmp(mode, "f8_01") == 0) {
        /* Class 0: (0,0),(0,0),(0,0) with mixed d_i (ban all-d0 which is br3=0) */
        run_assignment("C0_F8_mixd", W_F8, 1, 0,0, 0,0, 0,0, 1, 1, 1);
        /* Class 1: (0,0),(0,0),(0,1) -> 2 assignments of W=0 */
        run_assignment("C1a_F8_mixd", W_F8, 1, 0,0, 0,0, 0,1, 1, 1, 0);
        run_assignment("C1b_F8_mixd", W_F8, 1, 0,1, 0,0, 0,0, 1, 0, 0);
    }

    if (strcmp(mode, "all") == 0 || strcmp(mode, "f8_23") == 0) {
        /* Class 2: (0,0),(0,0),(1,1) -> 2 assignments of W=0 */
        run_assignment("C2a_F8_mixd", W_F8, 1, 0,0, 0,0, 1,1, 1, 1, 0);
        run_assignment("C2b_F8_mixd", W_F8, 1, 1,1, 0,0, 0,0, 1, 0, 0);
        /* Class 3: (0,0),(0,1),(0,2) -> 3 assignments of W=0 */
        run_assignment("C3a_F8_mixd", W_F8, 1, 0,0, 0,1, 0,2, 1, 1, 0);
        run_assignment("C3b_F8_mixd", W_F8, 1, 0,1, 0,0, 0,2, 1, 0, 0);
        run_assignment("C3c_F8_mixd", W_F8, 1, 0,2, 0,0, 0,1, 1, 0, 0);
    }

    if (strcmp(mode, "c3c") == 0) {
        run_assignment("C3c_F8_mixd", W_F8, 1, 0,2, 0,0, 0,1, 1, 0, 0);
    }

    if (strcmp(mode, "all") == 0 || strcmp(mode, "nonf8") == 0) {
        /* Non-F_8 rank-3-diff W in {0, I_3, F, F^2} across mixed Classes 1, 2, 3 (d_i = 0) */
        run_assignment("C1a_nonF8_d0", W_RK3, 3, 0,0, 0,0, 0,1, 0, 0, 0);
        run_assignment("C1b_nonF8_d0", W_RK3, 3, 0,1, 0,0, 0,0, 0, 0, 0);
        run_assignment("C2a_nonF8_d0", W_RK3, 3, 0,0, 0,0, 1,1, 0, 0, 0);
        run_assignment("C2b_nonF8_d0", W_RK3, 3, 1,1, 0,0, 0,0, 0, 0, 0);
        run_assignment("C3a_nonF8_d0", W_RK3, 3, 0,0, 0,1, 0,2, 0, 0, 0);
        run_assignment("C3b_nonF8_d0", W_RK3, 3, 0,1, 0,0, 0,2, 0, 0, 0);
        run_assignment("C3c_nonF8_d0", W_RK3, 3, 0,2, 0,0, 0,1, 0, 0, 0);
    }

    printf("=== Attack 2 (mode=%s) Complete ===\n", mode);
    return 0;
}
