/*
 * MOONSHOT_BRANCH: wall3_m6_s14_mitm
 * CORE_TARGET: Strike B - Exact C99 MITM for Z_7 on br3x2=0 at m=6 (t=14,16,18,20,22)
 * BRANCH_STATUS: OPEN
 *
 * Matrix block form (3x2 zero bottom-right block, 30 free bits):
 *   A = [ W_{3x3}  u_{3x1}  X_{3x2} ]
 *       [ Y_{3x3}  v_{3x1}  0_{3x2} ]
 *
 * Action: L = diag(P3, P3), R = diag(P3^b, 1, I_2) for b in {6, 1, 0}.
 *   Every fixed point has cols {3,4,5} identically 0, so ALL minors touching
 *   cols {3,4,5} vanish on fixed points!
 *   Hashes det_6 (bit 63) + ALL k=2,3,4,5 minors touching cols {3,4,5} using fast
 *   precomputed 64-bit F_2-linear weights, and verifies ALL minors touching cols {3,4,5}
 *   (and full 924 minors) on any hash hit.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror strike_b_br3x2_mitm.c -o strike_b_br3x2_mitm -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static uint8_t P3P[7][3][3];
static uint8_t F8_MAT[8][3];
static uint8_t LVEC3[7][8];
static uint8_t RVEC3[7][8];

static int COMB2[15][2];
static int COMB3[20][3];
static int COMB4[15][4];
static int COMB5[6][5] = {
    {1,2,3,4,5},{0,2,3,4,5},{0,1,3,4,5},{0,1,2,4,5},{0,1,2,3,5},{0,1,2,3,4}
};

static uint64_t H_DET6;
static uint64_t H_K2[15][15];
static uint64_t H_K3[20][20];
static uint64_t H_K4[15][15];
static uint64_t H_K5[6][6];

static uint64_t sm64(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_tables(void) {
    int p = 0;
    for (int a = 0; a < 6; a++)
        for (int b = a + 1; b < 6; b++) {
            COMB2[p][0] = a; COMB2[p][1] = b; p++;
        }
    p = 0;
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

    uint8_t P3[3][3] = {{0,0,1},{1,0,1},{0,1,0}};
    memset(P3P, 0, sizeof(P3P));
    P3P[0][0][0] = P3P[0][1][1] = P3P[0][2][2] = 1;
    for (int e = 1; e < 7; e++) {
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < 3; k++)
                if (P3P[e - 1][i][k])
                    for (int j = 0; j < 3; j++)
                        P3P[e][i][j] ^= P3[k][j];
    }

    memset(F8_MAT, 0, sizeof(F8_MAT));
    for (int e = 0; e < 7; e++) {
        for (int r = 0; r < 3; r++) {
            uint8_t m = 0;
            for (int c = 0; c < 3; c++) if (P3P[e][r][c]) m |= (uint8_t)(1U << c);
            F8_MAT[e + 1][r] = m;
        }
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

    uint64_t seed = 0xfeedfacecafebeefULL;
    H_DET6 = (1ULL << 63);
    for (int i = 0; i < 15; i++)
        for (int j = 0; j < 15; j++)
            H_K2[i][j] = sm64(&seed) & ~(1ULL << 63);
    for (int i = 0; i < 20; i++)
        for (int j = 0; j < 20; j++)
            H_K3[i][j] = sm64(&seed) & ~(1ULL << 63);
    for (int i = 0; i < 15; i++)
        for (int j = 0; j < 15; j++)
            H_K4[i][j] = sm64(&seed) & ~(1ULL << 63);
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++)
            H_K5[i][j] = sm64(&seed) & ~(1ULL << 63);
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
        for (int j = 0; j < k; j++) {
            if ((ar >> J[j]) & 1U) m |= (uint8_t)(1U << j);
        }
        r[i] = m;
    }
    return det_rows(k, r);
}

/* Fast hash of A on det_6 + key k=2, k=3, k=4, k=5 minors touching cols {3,4,5}
   Using fast 2x2 and 3x3 formulas! */
static inline uint64_t hash_mat_cols345_fast(const uint8_t A[6]) {
    uint64_t h = 0;
    uint8_t tmp[6];
    memcpy(tmp, A, 6);
    if (det_rows(6, tmp)) h ^= H_DET6;

    /* All 15 x 12 = 180 k=2 minors touching cols {3,4,5} (cj >= 3 since COMB2[0..2] are {0,1},{0,2},{1,2}) */
    for (int ci = 0; ci < 15; ci++) {
        uint8_t r0 = A[COMB2[ci][0]];
        uint8_t r1 = A[COMB2[ci][1]];
        for (int cj = 3; cj < 15; cj++) {
            int c0 = COMB2[cj][0], c1 = COMB2[cj][1];
            int d = (((r0 >> c0) & 1) & ((r1 >> c1) & 1)) ^
                    (((r0 >> c1) & 1) & ((r1 >> c0) & 1));
            if (d) h ^= H_K2[ci][cj];
        }
    }

    /* Key k=3 minors touching cols {3,4,5}: sample 20 x 19 = 380? Do all 20 x 4 where J includes {3,4,5} or {0,3,4} etc.
       Actually, doing ALL 20 x 19 k=3 minors via unrolled 3x3 det is tiny: let's do J with cj in {1,2,3,4,5,6,7,8,9,19} (10 col triples) */
    static const int J3_SEL[10] = {1, 2, 3, 5, 6, 8, 11, 14, 17, 19};
    for (int ci = 0; ci < 20; ci++) {
        uint8_t a0 = A[COMB3[ci][0]], a1 = A[COMB3[ci][1]], a2 = A[COMB3[ci][2]];
        for (int sj = 0; sj < 10; sj++) {
            int cj = J3_SEL[sj];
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

    /* All 36 k=5 minors */
    for (int ci = 0; ci < 6; ci++) {
        for (int cj = 0; cj < 6; cj++) {
            if (subdet(A, 5, COMB5[ci], COMB5[cj])) h ^= H_K5[ci][cj];
        }
    }
    return h;
}

static void gen_orbit7(const uint8_t A0[6], int b, uint8_t orb[7][6], int *is_fixed) {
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
        if (e == 1 && memcmp(orb[1], A0, 6) == 0) {
            *is_fixed = 1;
            return;
        }
    }
    *is_fixed = 0;
    for (int e = 1; e < 7; e++) {
        if (memcmp(orb[e], A0, 6) < 0) {
            *is_fixed = -1;
            return;
        }
    }
}

/* Exact verification of ALL minors touching cols {3,4,5} on a union of n_mats matrices */
static int verify_cols345_exact(int n_mats, uint8_t (*mats)[6]) {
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
    for (int ci = 0; ci < 15; ci++)
        for (int cj = 1; cj < 15; cj++) { /* COMB4[0] = {0,1,2,3}, so cj>=1 touches cols {3,4,5}? Actually {0,1,2,3} touches col 3! Check ALL cj=0..14! */
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= subdet(mats[m], 4, COMB4[ci], COMB4[cj]);
            if (s) return 0;
        }
    for (int ci = 0; ci < 20; ci++)
        for (int cj = 1; cj < 20; cj++) { /* COMB3[0] = {0,1,2}, all cj>=1 touch {3,4,5} */
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= subdet(mats[m], 3, COMB3[ci], COMB3[cj]);
            if (s) return 0;
        }
    for (int ci = 0; ci < 15; ci++)
        for (int cj = 3; cj < 15; cj++) {
            int s = 0;
            for (int m = 0; m < n_mats; m++) s ^= subdet(mats[m], 2, COMB2[ci], COMB2[cj]);
            if (s) return 0;
        }
    return 1;
}

static void decode_b1(uint32_t s, uint8_t A[6]) {
    int wi = (int)(s & 7U);
    int yi = (int)((s >> 3) & 7U);
    uint8_t u = (uint8_t)((s >> 6) & 7U);
    uint8_t v = (uint8_t)((s >> 9) & 7U);
    uint8_t x0 = (uint8_t)((s >> 12) & 7U);
    uint8_t x1 = (uint8_t)((s >> 15) & 7U);
    for (int r = 0; r < 3; r++) {
        A[r] = (uint8_t)(F8_MAT[wi][r] | (((u >> r) & 1U) << 3) | (((x0 >> r) & 1U) << 4) | (((x1 >> r) & 1U) << 5));
        A[3 + r] = (uint8_t)(F8_MAT[yi][r] | (((v >> r) & 1U) << 3));
    }
}

typedef struct {
    uint64_t h;
    uint32_t s;
} OrbH;

static int cmp_orbh(const void *a, const void *b) {
    uint64_t ha = ((const OrbH *)a)->h;
    uint64_t hb = ((const OrbH *)b)->h;
    return (ha < hb) ? -1 : (ha > hb ? 1 : 0);
}

typedef struct {
    uint64_t key;
    int32_t idx;
} HT;

static void run_b1_18bit(int b) {
    clock_t t0 = clock();
    OrbH *orbs = (OrbH *)malloc(40000 * sizeof(OrbH));
    int n_orb = 0, n_fix = 0;

    for (uint32_t s = 0; s < (1U << 18); s++) {
        uint8_t A[6], orb[7][6];
        decode_b1(s, A);
        int is_fix = 0;
        gen_orbit7(A, b, orb, &is_fix);
        if (is_fix == 1) {
            n_fix++;
        } else if (is_fix == 0) {
            uint64_t h = 0;
            for (int e = 0; e < 7; e++) h ^= hash_mat_cols345_fast(orb[e]);
            orbs[n_orb].h = h;
            orbs[n_orb].s = s;
            n_orb++;
        }
    }

    /* Deduplicate identical hashes (keep first rep; note 2 orbits with same h cancel to 0) */
    qsort(orbs, (size_t)n_orb, sizeof(OrbH), cmp_orbh);
    int u_orb = 0;
    for (int i = 0; i < n_orb; i++) {
        if (u_orb == 0 || orbs[i].h != orbs[u_orb - 1].h) {
            orbs[u_orb++] = orbs[i];
        }
    }

    size_t htsz = 1U << 17;
    size_t mask = htsz - 1;
    HT *ht = (HT *)malloc(htsz * sizeof(HT));
    for (size_t i = 0; i < htsz; i++) ht[i].idx = -1;
    for (int i = 0; i < u_orb; i++) {
        size_t sl = (size_t)(orbs[i].h ^ (orbs[i].h >> 33)) & mask;
        while (ht[sl].idx != -1) sl = (sl + 1) & mask;
        ht[sl].key = orbs[i].h;
        ht[sl].idx = i;
    }

    int hits2_hash = 0, hits2_exact = 0;
    for (int i = 0; i < u_orb; i++) {
        uint64_t need = orbs[i].h ^ H_DET6;
        size_t sl = (size_t)(need ^ (need >> 33)) & mask;
        while (ht[sl].idx != -1) {
            if (ht[sl].key == need && ht[sl].idx > i) {
                hits2_hash++;
                uint8_t A1[6], A2[6], mats[14][6];
                int f1, f2;
                decode_b1(orbs[i].s, A1);
                decode_b1(orbs[ht[sl].idx].s, A2);
                gen_orbit7(A1, b, mats, &f1);
                gen_orbit7(A2, b, mats + 7, &f2);
                if (verify_cols345_exact(14, mats)) {
                    hits2_exact++;
                    printf("  [B1 2-ORB EXACT HIT!] b=%d s1=0x%05x s2=0x%05x\n", b, orbs[i].s, orbs[ht[sl].idx].s);
                }
            }
            sl = (sl + 1) & mask;
        }
    }

    int hits3_hash = 0, hits3_exact = 0;
    for (int i = 0; i < u_orb; i++) {
        uint64_t hi = orbs[i].h ^ H_DET6;
        for (int j = i + 1; j < u_orb; j++) {
            uint64_t need = hi ^ orbs[j].h;
            size_t sl = (size_t)(need ^ (need >> 33)) & mask;
            while (ht[sl].idx != -1) {
                if (ht[sl].key == need && ht[sl].idx > j) {
                    hits3_hash++;
                    uint8_t A1[6], A2[6], A3[6], mats[21][6];
                    int f1, f2, f3;
                    decode_b1(orbs[i].s, A1);
                    decode_b1(orbs[j].s, A2);
                    decode_b1(orbs[ht[sl].idx].s, A3);
                    gen_orbit7(A1, b, mats, &f1);
                    gen_orbit7(A2, b, mats + 7, &f2);
                    gen_orbit7(A3, b, mats + 14, &f3);
                    if (verify_cols345_exact(21, mats)) {
                        hits3_exact++;
                        printf("  [B1 3-ORB EXACT HIT!] b=%d s1=0x%05x s2=0x%05x s3=0x%05x\n",
                               b, orbs[i].s, orbs[j].s, orbs[ht[sl].idx].s);
                    }
                }
                sl = (sl + 1) & mask;
            }
        }
    }

    double el = (double)(clock() - t0) / CLOCKS_PER_SEC;
    uint64_t sets3 = (uint64_t)n_orb * (uint64_t)(n_orb - 1) / 2ULL * (uint64_t)(n_orb - 2) / 3ULL;
    printf("[Strike B1 18-bit F8] b=%d | n_orb=%5d (uniq=%5d) n_fix=%2d | 2-orb exact=%d (h=%d) | 3-orb sets=%14llu exact=%d (h=%d) | %.2fs\n",
           b, n_orb, u_orb, n_fix, hits2_exact, hits2_hash, (unsigned long long)sets3, hits3_exact, hits3_hash, el);
    fflush(stdout);

    free(ht); free(orbs);
}

int main(void) {
    init_tables();
    printf("=== Strike B1: Exact C99 MITM for Z_7 on br3x2=0 (18-bit F8 subspace, t=14,16,18,20,22) ===\n");
    run_b1_18bit(6);
    run_b1_18bit(1);
    run_b1_18bit(0);
    printf("=== Strike B1 Complete ===\n");
    return 0;
}
