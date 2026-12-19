/*
 * MOONSHOT_BRANCH: wall3_m6_c2a_t22
 * CORE_TARGET: Attack 2A -- Exact C99 MITM for C2a (Z_7(3+3_fix) on br2=0) with FULL W in M_3(F_2) at t=14 (7+7)
 * BRANCH_STATUS: OPEN
 *
 * Two-pass exact MITM:
 *   Pass 1: Enumerate all canonical Z_7-orbits with det_6(A0) == 1, compute exact 19-bit
 *           Z_7-invariant minor signature (det_3(W), 9 k=4, 9 k=5) + 64-bit hash over
 *           all 225 k=2 minors + 19 invariant minors + 20 selected k=3 minors, and store
 *           in a chained hash table (O(1) insert, zero linear-probing clustering).
 *   Pass 2: Enumerate all canonical Z_7-orbits with det_6(A0) == 0; prefilter by sig19
 *           presence bitmask, then probe chained hash table and run full 924-minor check.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror strike_c2a_fullw_t14.c -o strike_c2a_fullw_t14 -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static uint8_t P3P[7][3][3];
static uint8_t LVEC3[7][8], RVEC3[7][8];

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

    for (int w = 0; w < 512; w++) {
        uint8_t r[6] = {(uint8_t)(w & 7), (uint8_t)((w >> 3) & 7), (uint8_t)((w >> 6) & 7), 0, 0, 0};
        DET3_TBL[w] = (uint8_t)det_rows(3, r);
    }

    uint64_t seed = 0x20261217cafe0001ULL;
    for (int i = 0; i < 19; i++) H_SIG19[i] = sm64(&seed);
    for (int i = 0; i < 20; i++)
        for (int j = 0; j < 4; j++) H_K3[i][j] = sm64(&seed);

    uint64_t hk2[15][15];
    for (int i = 0; i < 15; i++)
        for (int j = 0; j < 15; j++) hk2[i][j] = sm64(&seed);

    for (int ci = 0; ci < 15; ci++) {
        for (int r0 = 0; r0 < 64; r0++) {
            for (int r1 = 0; r1 < 64; r1++) {
                uint64_t h = 0;
                for (int cj = 0; cj < 15; cj++) {
                    int c0 = COMB2[cj][0], c1 = COMB2[cj][1];
                    if ((((r0 >> c0) & 1) & ((r1 >> c1) & 1)) ^ (((r0 >> c1) & 1) & ((r1 >> c0) & 1)))
                        h ^= hk2[ci][cj];
                }
                K2_HASH[ci][r0][r1] = h;
            }
        }
    }
}

static inline uint32_t act_w3(uint32_t w, int b) {
    uint8_t wr0 = RVEC3[b][w & 7U];
    uint8_t wr1 = RVEC3[b][(w >> 3) & 7U];
    uint8_t wr2 = RVEC3[b][(w >> 6) & 7U];
    return (uint32_t)wr2 | ((uint32_t)(wr0 ^ wr2) << 3) | ((uint32_t)wr1 << 6);
}

static inline void decode_fullw(uint32_t w9, uint32_t v18, int d_bit, int p_bits, int q_bits, uint8_t A[6]) {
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

static inline void gen_orbit7_c2a(const uint8_t A0[6], int b, uint8_t orb[7][6]) {
    memcpy(orb[0], A0, 6);
    for (int e = 1; e < 7; e++) {
        const uint8_t *prev = orb[e - 1];
        uint8_t wr0 = RVEC3[b][prev[0] & 7U];
        uint8_t wr1 = RVEC3[b][prev[1] & 7U];
        uint8_t wr2 = RVEC3[b][prev[2] & 7U];
        uint8_t c3 = (uint8_t)(((prev[0] >> 3) & 1U) | (((prev[1] >> 3) & 1U) << 1) | (((prev[2] >> 3) & 1U) << 2));
        uint8_t c4 = (uint8_t)(((prev[0] >> 4) & 1U) | (((prev[1] >> 4) & 1U) << 1) | (((prev[2] >> 4) & 1U) << 2));
        uint8_t c5 = (uint8_t)(((prev[0] >> 5) & 1U) | (((prev[1] >> 5) & 1U) << 1) | (((prev[2] >> 5) & 1U) << 2));
        c3 = LVEC3[1][c3]; c4 = LVEC3[1][c4]; c5 = LVEC3[1][c5];
        orb[e][0] = (uint8_t)(wr2 | (((c3 >> 0) & 1U) << 3) | (((c4 >> 0) & 1U) << 4) | (((c5 >> 0) & 1U) << 5));
        orb[e][1] = (uint8_t)((wr0 ^ wr2) | (((c3 >> 1) & 1U) << 3) | (((c4 >> 1) & 1U) << 4) | (((c5 >> 1) & 1U) << 5));
        orb[e][2] = (uint8_t)(wr1 | (((c3 >> 2) & 1U) << 3) | (((c4 >> 2) & 1U) << 4) | (((c5 >> 2) & 1U) << 5));
        orb[e][3] = (uint8_t)(RVEC3[b][prev[3] & 7U] | (prev[3] & 0x38U));
        orb[e][4] = (uint8_t)(RVEC3[b][prev[4] & 7U] | (prev[4] & 0x38U));
        orb[e][5] = (uint8_t)(RVEC3[b][prev[5] & 7U] | (prev[5] & 0x38U));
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

static inline uint64_t hash_orbit_full(const uint8_t orb[7][6], uint32_t sig19) {
    uint64_t h = 0;
    for (int i = 0; i < 19; i++) {
        if ((sig19 >> i) & 1U) h ^= H_SIG19[i];
    }
    /* All 225 k=2 minors + 4 column-triples x 20 row-triples = 80 k=3 minors */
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

typedef struct { uint64_t h; uint32_t state; int32_t next; } Node;

static void run_fullw_t14(int b, int d_bit, int p_bits, int q_bits) {
    clock_t t0 = clock();

    uint8_t seen_w[512] = {0};
    uint32_t w_fix[16], w_orb[80];
    int n_wfix = 0, n_worb = 0;
    for (uint32_t w = 0; w < 512; w++) {
        if (seen_w[w]) continue;
        uint32_t cur = w;
        int sz = 0;
        for (int e = 0; e < 7; e++) {
            if (!seen_w[cur]) { seen_w[cur] = 1; sz++; }
            cur = act_w3(cur, b);
        }
        if (sz == 1) w_fix[n_wfix++] = w;
        else w_orb[n_worb++] = w;
    }

    uint32_t *v18_can = (uint32_t *)malloc(40000 * sizeof(uint32_t));
    int n_v18 = 0;
    for (uint32_t v = 1; v < (1U << 18); v++) {
        uint8_t u = (uint8_t)(v & 7U), r3 = (uint8_t)((v >> 3) & 7U);
        uint8_t x0 = (uint8_t)((v >> 6) & 7U), x1 = (uint8_t)((v >> 9) & 7U);
        uint8_t y0 = (uint8_t)((v >> 12) & 7U), y1 = (uint8_t)((v >> 15) & 7U);
        int is_min = 1;
        for (int e = 1; e < 7; e++) {
            u = LVEC3[1][u]; x0 = LVEC3[1][x0]; x1 = LVEC3[1][x1];
            r3 = RVEC3[b][r3]; y0 = RVEC3[b][y0]; y1 = RVEC3[b][y1];
            uint32_t ve = (uint32_t)u | ((uint32_t)r3 << 3) | ((uint32_t)x0 << 6) |
                          ((uint32_t)x1 << 9) | ((uint32_t)y0 << 12) | ((uint32_t)y1 << 15);
            if (ve < v) { is_min = 0; break; }
        }
        if (is_min) v18_can[n_v18++] = v;
    }

    /* Chained hash table for det_6 == 1 orbits only */
    size_t htsz = 1ULL << 23;
    size_t mask = htsz - 1;
    int32_t *head = (int32_t *)malloc(htsz * sizeof(int32_t));
    uint8_t *has_sig19 = (uint8_t *)calloc(1U << 19, 1);
    size_t cap = 6000000;
    Node *nodes = (Node *)malloc(cap * sizeof(Node));
    if (!head || !has_sig19 || !nodes) { fprintf(stderr, "OOM\n"); exit(1); }
    for (size_t i = 0; i < htsz; i++) head[i] = -1;

    uint64_t n_orb1 = 0, n_orb0 = 0, n_sig0_pass = 0, hits_h = 0, hits_924 = 0;
    int min_viol = 924;

    /* Pass 1: det_6 == 1 */
    for (int phase = 0; phase < 2; phase++) {
        int nw = (phase == 0) ? n_wfix : n_worb;
        int nv = (phase == 0) ? n_v18 : (1 << 18);
        for (int iw = 0; iw < nw; iw++) {
            uint32_t w9 = (phase == 0) ? w_fix[iw] : w_orb[iw];
            for (int iv = 0; iv < nv; iv++) {
                uint32_t v18 = (phase == 0) ? v18_can[iv] : (uint32_t)iv;
                uint8_t A[6], tmp[6];
                decode_fullw(w9, v18, d_bit, p_bits, q_bits, A);
                memcpy(tmp, A, 6);
                if (!det_rows(6, tmp)) continue;

                uint32_t sig19 = compute_sig19(A, w9);
                has_sig19[sig19] = 1;

                uint8_t orb[7][6];
                gen_orbit7_c2a(A, b, orb);
                uint64_t h = hash_orbit_full(orb, sig19);

                if (n_orb1 == cap) {
                    cap *= 2;
                    nodes = (Node *)realloc(nodes, cap * sizeof(Node));
                    if (!nodes) { fprintf(stderr, "OOM realloc\n"); exit(1); }
                }
                size_t sl = (size_t)(h ^ (h >> 33)) & mask;
                nodes[n_orb1].h = h;
                nodes[n_orb1].state = (w9 << 18) | v18;
                nodes[n_orb1].next = head[sl];
                head[sl] = (int32_t)n_orb1;
                n_orb1++;
            }
        }
    }

    /* Pass 2: det_6 == 0 */
    for (int phase = 0; phase < 2; phase++) {
        int nw = (phase == 0) ? n_wfix : n_worb;
        int nv = (phase == 0) ? n_v18 : (1 << 18);
        for (int iw = 0; iw < nw; iw++) {
            uint32_t w9 = (phase == 0) ? w_fix[iw] : w_orb[iw];
            for (int iv = 0; iv < nv; iv++) {
                uint32_t v18 = (phase == 0) ? v18_can[iv] : (uint32_t)iv;
                uint8_t A[6], tmp[6];
                decode_fullw(w9, v18, d_bit, p_bits, q_bits, A);
                memcpy(tmp, A, 6);
                if (det_rows(6, tmp)) continue;
                n_orb0++;

                uint32_t sig19 = compute_sig19(A, w9);
                if (!has_sig19[sig19]) continue;
                n_sig0_pass++;

                uint8_t orb[7][6];
                gen_orbit7_c2a(A, b, orb);
                uint64_t h = hash_orbit_full(orb, sig19);

                size_t sl = (size_t)(h ^ (h >> 33)) & mask;
                for (int32_t idx = head[sl]; idx != -1; idx = nodes[idx].next) {
                    if (nodes[idx].h == h) {
                        hits_h++;
                        uint32_t st1 = nodes[idx].state;
                        uint8_t A1[6], mats[14][6];
                        decode_fullw(st1 >> 18, st1 & 0x3FFFFU, d_bit, p_bits, q_bits, A1);
                        gen_orbit7_c2a(A1, b, mats);
                        memcpy(mats + 7, orb, 7 * 6);
                        int v = verify_all_924(14, mats);
                        if (v < min_viol) min_viol = v;
                        if (v == 0) {
                            hits_924++;
                            printf("  [FULL-W t=14 0/924 WITNESS!!] b=%d d=%d p=%d q=%d st1=0x%07x st2=0x%07x\n",
                                   b, d_bit, p_bits, q_bits, st1, (w9 << 18) | v18);
                            fflush(stdout);
                        }
                    }
                }
            }
        }
    }

    double el = (double)(clock() - t0) / CLOCKS_PER_SEC;
    uint64_t n_orb = n_orb1 + n_orb0;
    uint64_t pairs = n_orb * (n_orb - 1) / 2ULL;
    printf("[Attack 2A Full-W t=14] b=%d (d=%d,p=%d,q=%d) | n_orb=%llu (d1=%llu, d0=%llu, sig0=%llu) | pairs=%llu | exact_924=%llu (h=%llu, min_viol=%d) | %.2fs\n",
           b, d_bit, p_bits, q_bits,
           (unsigned long long)n_orb, (unsigned long long)n_orb1,
           (unsigned long long)n_orb0, (unsigned long long)n_sig0_pass,
           (unsigned long long)pairs,
           (unsigned long long)hits_924, (unsigned long long)hits_h,
           hits_h ? min_viol : -1, el);
    fflush(stdout);
    free(head); free(has_sig19); free(nodes); free(v18_can);
}

int main(void) {
    init_tables();
    printf("=== Attack 2A: C2a Full W in M_3(F_2) at t=14 (7+7) ===\n");
    fflush(stdout);
    run_fullw_t14(1, 0, 1, 1);
    run_fullw_t14(1, 1, 1, 1);
    run_fullw_t14(6, 0, 1, 1);
    run_fullw_t14(6, 1, 1, 1);
    run_fullw_t14(1, 0, 1, 0);
    run_fullw_t14(1, 1, 1, 0);
    run_fullw_t14(1, 0, 0, 0);
    run_fullw_t14(1, 1, 0, 0);
    printf("=== Attack 2A Complete ===\n");
    return 0;
}
