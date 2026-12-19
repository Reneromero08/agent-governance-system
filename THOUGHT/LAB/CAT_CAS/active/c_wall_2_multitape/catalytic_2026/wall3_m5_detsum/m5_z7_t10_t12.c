#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

/*
 * Check Z_7 actions for:
 *   - t = 10: 1 orbit of size 7 + 3 fixed matrices (including 0)
 *   - t = 12: 1 orbit of size 7 + 5 fixed matrices (including 0)
 *   - Also Z_5 left (Q = I_5) for t = 10 (5+5) and t = 12 (5+5+2 fixed)
 */

static uint8_t det3_lut[512];
static uint8_t det4_lut[65536];
static const int PAIRS[10][2] = {
    {0,1},{0,2},{0,3},{0,4},{1,2},{1,3},{1,4},{2,3},{2,4},{3,4}
};
static const int TRIPLES[10][3] = {
    {0,1,2},{0,1,3},{0,1,4},{0,2,3},{0,2,4},{0,3,4},{1,2,3},{1,2,4},{1,3,4},{2,3,4}
};
static const int QUADS[5][4] = {
    {1,2,3,4},{0,2,3,4},{0,1,3,4},{0,1,2,4},{0,1,2,3}
};
static uint8_t row_to_2[10][32];
static uint8_t row_to_3[10][32];
static uint8_t row_to_4[5][32];

static int rank_small(uint8_t rows[5], int m) {
    uint8_t a[5];
    for (int i = 0; i < m; i++) a[i] = rows[i];
    int r = 0;
    for (int c = 0; c < m; c++) {
        int piv = -1;
        for (int i = r; i < m; i++) if ((a[i] >> c) & 1) { piv = i; break; }
        if (piv < 0) continue;
        uint8_t tmp = a[r]; a[r] = a[piv]; a[piv] = tmp;
        for (int i = 0; i < m; i++) if (i != r && ((a[i] >> c) & 1)) a[i] ^= a[r];
        r++;
    }
    return r;
}

static void init_luts(void) {
    for (int x = 0; x < 512; x++) {
        uint8_t rows[5] = {(uint8_t)(x & 7), (uint8_t)((x >> 3) & 7), (uint8_t)((x >> 6) & 7), 0, 0};
        det3_lut[x] = (uint8_t)(rank_small(rows, 3) == 3 ? 1 : 0);
    }
    for (int x = 0; x < 65536; x++) {
        uint8_t rows[5] = {
            (uint8_t)(x & 15), (uint8_t)((x >> 4) & 15),
            (uint8_t)((x >> 8) & 15), (uint8_t)((x >> 12) & 15), 0
        };
        det4_lut[x] = (uint8_t)(rank_small(rows, 4) == 4 ? 1 : 0);
    }
    for (int p = 0; p < 10; p++) {
        for (int v = 0; v < 32; v++) {
            row_to_2[p][v] = (uint8_t)(((v >> PAIRS[p][0]) & 1) | (((v >> PAIRS[p][1]) & 1) << 1));
            row_to_3[p][v] = (uint8_t)(((v >> TRIPLES[p][0]) & 1) |
                                       (((v >> TRIPLES[p][1]) & 1) << 1) |
                                       (((v >> TRIPLES[p][2]) & 1) << 2));
        }
    }
    for (int q = 0; q < 5; q++) {
        for (int v = 0; v < 32; v++) {
            row_to_4[q][v] = (uint8_t)(((v >> QUADS[q][0]) & 1) |
                                       (((v >> QUADS[q][1]) & 1) << 1) |
                                       (((v >> QUADS[q][2]) & 1) << 2) |
                                       (((v >> QUADS[q][3]) & 1) << 3));
        }
    }
}

static inline uint8_t det5(uint32_t A) {
    uint8_t r0 = (uint8_t)(A & 31);
    if (r0 == 0) return 0;
    uint8_t r1 = (uint8_t)((A >> 5) & 31);
    uint8_t r2 = (uint8_t)((A >> 10) & 31);
    uint8_t r3 = (uint8_t)((A >> 15) & 31);
    uint8_t r4 = (uint8_t)((A >> 20) & 31);
    uint8_t d = 0;
    for (int c = 0; c < 5; c++) {
        if ((r0 >> c) & 1) {
            int sub = row_to_4[c][r1] | (row_to_4[c][r2] << 4) |
                      (row_to_4[c][r3] << 8) | (row_to_4[c][r4] << 12);
            d ^= det4_lut[sub];
        }
    }
    return d;
}

typedef struct { uint64_t w[4]; } Vec252;

static inline Vec252 minors252(uint32_t A) {
    uint8_t r[5] = {
        (uint8_t)(A & 31), (uint8_t)((A >> 5) & 31), (uint8_t)((A >> 10) & 31),
        (uint8_t)((A >> 15) & 31), (uint8_t)((A >> 20) & 31)
    };
    Vec252 v = {{0, (uint64_t)A << 36, 0, 0}};
    int idx = 0;
    for (int rp = 0; rp < 10; rp++) {
        uint8_t a = r[PAIRS[rp][0]], b = r[PAIRS[rp][1]];
        for (int cp = 0; cp < 10; cp++) {
            uint8_t x = row_to_2[cp][a], y = row_to_2[cp][b];
            uint64_t det = (uint64_t)(((x & 1) & (y >> 1)) ^ ((x >> 1) & (y & 1)));
            if (idx < 64) v.w[0] |= (det << idx);
            else v.w[1] |= (det << (idx - 64));
            idx++;
        }
    }
    idx = 0;
    for (int rt = 0; rt < 10; rt++) {
        uint8_t r0 = r[TRIPLES[rt][0]], r1 = r[TRIPLES[rt][1]], r2 = r[TRIPLES[rt][2]];
        for (int ct = 0; ct < 10; ct++) {
            int sub = row_to_3[ct][r0] | (row_to_3[ct][r1] << 3) | (row_to_3[ct][r2] << 6);
            uint64_t d = det3_lut[sub];
            if (idx < 64) v.w[2] |= (d << idx);
            else v.w[3] |= (d << (idx - 64));
            idx++;
        }
    }
    int bit4 = 36;
    for (int rq = 0; rq < 5; rq++) {
        uint8_t r0 = r[QUADS[rq][0]], r1 = r[QUADS[rq][1]], r2 = r[QUADS[rq][2]], r3 = r[QUADS[rq][3]];
        for (int cq = 0; cq < 5; cq++) {
            int sub = row_to_4[cq][r0] | (row_to_4[cq][r1] << 4) |
                      (row_to_4[cq][r2] << 8) | (row_to_4[cq][r3] << 12);
            v.w[3] |= ((uint64_t)det4_lut[sub] << bit4);
            bit4++;
        }
    }
    v.w[3] |= ((uint64_t)det5(A) << 61);
    return v;
}

static inline Vec252 v_xor(Vec252 a, Vec252 b) {
    Vec252 c = {{a.w[0]^b.w[0], a.w[1]^b.w[1], a.w[2]^b.w[2], a.w[3]^b.w[3]}};
    return c;
}

static inline uint64_t hash_v(Vec252 v) {
    uint64_t h = v.w[0] * 0x9e3779b97f4a7c15ULL;
    h ^= (v.w[1] + 0xbf58476d1ce4e5b9ULL) * 0x94d049bb133111ebULL;
    h ^= (v.w[2] * 0x517cc1b727220a95ULL);
    h ^= (v.w[3] * 0x2545f4914f6cdd1dULL);
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
    return h;
}

static uint32_t mat_mul5(uint32_t A, uint32_t B) {
    uint32_t C = 0;
    for (int i = 0; i < 5; i++) {
        uint8_t ra = (uint8_t)((A >> (5 * i)) & 31), rc = 0;
        for (int k = 0; k < 5; k++) if ((ra >> k) & 1) rc ^= (uint8_t)((B >> (5 * k)) & 31);
        C |= ((uint32_t)rc << (5 * i));
    }
    return C;
}

static uint32_t mat_pow5(uint32_t A, int e) {
    uint32_t R = (1u<<0)|(1u<<6)|(1u<<12)|(1u<<18)|(1u<<24), B = A;
    while (e > 0) { if (e & 1) R = mat_mul5(R, B); B = mat_mul5(B, B); e >>= 1; }
    return R;
}

static void decompose(uint32_t P, uint32_t Q, uint32_t fix_b[25], int *fd, uint32_t comp_b[25], int *cd) {
    uint32_t cols[25], rows[25];
    for (int b = 0; b < 25; b++) cols[b] = mat_mul5(mat_mul5(P, 1u << b), Q) ^ (1u << b);
    for (int r = 0; r < 25; r++) {
        uint32_t rw = 0;
        for (int c = 0; c < 25; c++) if ((cols[c] >> r) & 1) rw |= (1u << c);
        rows[r] = rw;
    }
    int piv_col[25], is_piv[25] = {0}, rk = 0;
    for (int c = 0; c < 25 && rk < 25; c++) {
        int piv = -1;
        for (int r = rk; r < 25; r++) if ((rows[r] >> c) & 1) { piv = r; break; }
        if (piv < 0) continue;
        uint32_t tmp = rows[rk]; rows[rk] = rows[piv]; rows[piv] = tmp;
        for (int r = 0; r < 25; r++) if (r != rk && ((rows[r] >> c) & 1)) rows[r] ^= rows[rk];
        piv_col[rk] = c; is_piv[c] = 1; rk++;
    }
    int f = 0, cm = 0;
    for (int c = 0; c < 25; c++) {
        if (!is_piv[c]) {
            uint32_t v = 1u << c;
            for (int r = 0; r < rk; r++) if ((rows[r] >> c) & 1) v |= (1u << piv_col[r]);
            fix_b[f++] = v;
        } else comp_b[cm++] = 1u << c;
    }
    *fd = f; *cd = cm;
}

typedef struct { Vec252 key; uint32_t mat; uint8_t used; } HEntry;

static int verify_exhaustive_m5(const uint32_t *S, int t) {
    uint32_t bad = 0;
    for (uint32_t B = 0; B < (1u << 25); B++) {
        uint8_t s = 0;
        for (int i = 0; i < t; i++) s ^= det5(S[i] ^ B);
        if (s != 1) bad++;
    }
    return (int)bad;
}

static uint32_t mat_from_rows(const uint8_t r[5]) {
    return (uint32_t)r[0] | ((uint32_t)r[1]<<5) | ((uint32_t)r[2]<<10) |
           ((uint32_t)r[3]<<15) | ((uint32_t)r[4]<<20);
}

/* Check Z7 conj (P, P^6): fix_dim=7 (128 fixed matrices), comp_dim=18 (262,144 orbits).
 * By shifting by a fixed matrix, WLOG the orbit A has fixed-part = 0!
 * Then the k=1 sum of O(A) is 0! So the 3 fixed matrices {C1, C2, C3} (for t=10) MUST satisfy C1^C2^C3 = 0,
 * and the 5 fixed matrices {C1..C5} (for t=12) MUST satisfy C1^C2^C3^C4^C5 = 0!
 * Wait: there are only 128 fixed matrices!
 *   - For t=10 (3 fixed with XOR=0): C1 < C2, C3 = C1^C2 -> only 128*127/6 = 2,709 triples!
 *   - For t=12 (5 fixed with XOR=0): C1<C2<C3<C4, C5=C1^C2^C3^C4 -> only ~10.6M tuples (check in 0.2s)!
 */
static void check_z7_conj_plus_fixed(uint32_t P, uint32_t Q) {
    uint32_t Ps[7], Qs[7];
    for (int k = 0; k < 7; k++) { Ps[k] = mat_pow5(P, k); Qs[k] = mat_pow5(Q, k); }
    uint32_t fix_b[25], comp_b[25];
    int fd = 0, cd = 0;
    decompose(P, Q, fix_b, &fd, comp_b, &cd);
    printf("[Z7 conj + fixed] fd=%d cd=%d\n", fd, cd);

    uint32_t N = 1u << cd;
    uint32_t cap = N * 2, mask = cap - 1;
    HEntry *ht = (HEntry *)calloc(cap, sizeof(HEntry));
    for (uint32_t idx = 0; idx < N; idx++) {
        uint32_t A = 0, x = idx;
        while (x) { int b = __builtin_ctz(x); A ^= comp_b[b]; x &= x - 1; }
        Vec252 orb = {{0, 0, 0, 0}};
        for (int k = 0; k < 7; k++) orb = v_xor(orb, minors252(mat_mul5(mat_mul5(Ps[k], A), Qs[k])));
        uint32_t h = (uint32_t)(hash_v(orb) & mask);
        while (ht[h].used) h = (h + 1) & mask;
        ht[h].key = orb; ht[h].mat = A; ht[h].used = 1;
    }

    int nfix = 1 << fd;
    uint32_t fix_m[128];
    Vec252 fix_v[128];
    for (int i = 0; i < nfix; i++) {
        uint32_t C = 0;
        for (int b = 0; b < fd; b++) if ((i >> b) & 1) C ^= fix_b[b];
        fix_m[i] = C;
        fix_v[i] = minors252(C);
    }
    Vec252 target = {{0, 0, 0, 1ULL << 61}};

    /* t = 10: 7 + 3 fixed with XOR = 0 */
    int hits10 = 0;
    for (int i = 0; i < nfix; i++) {
        for (int j = i + 1; j < nfix; j++) {
            int k = i ^ j;
            if (k <= j) continue;
            Vec252 need = v_xor(target, v_xor(fix_v[i], v_xor(fix_v[j], fix_v[k])));
            uint32_t h = (uint32_t)(hash_v(need) & mask);
            while (ht[h].used) {
                if (ht[h].key.w[0]==need.w[0] && ht[h].key.w[1]==need.w[1] &&
                    ht[h].key.w[2]==need.w[2] && ht[h].key.w[3]==need.w[3]) {
                    uint32_t A = ht[h].mat;
                    uint32_t S[10];
                    for (int t = 0; t < 7; t++) S[t] = mat_mul5(mat_mul5(Ps[t], A), Qs[t]);
                    S[7] = fix_m[i]; S[8] = fix_m[j]; S[9] = fix_m[k];
                    printf("\n*** EXACT Z7+3fix m=5, t=10 WITNESS FOUND! ***\n");
                    for (int t = 0; t < 10; t++) printf("0x%07x ", S[t]);
                    printf("\nExhaustive bad=%d\n", verify_exhaustive_m5(S, 10));
                    hits10++;
                }
                h = (h + 1) & mask;
            }
        }
    }
    printf("  t=10 (7 + 3 fixed): hits=%d\n", hits10);

    /* t = 12: 7 + 5 fixed with XOR = 0 */
    int hits12 = 0;
    for (int a = 0; a < nfix; a++) {
        for (int b = a + 1; b < nfix; b++) {
            Vec252 vab = v_xor(target, v_xor(fix_v[a], fix_v[b]));
            for (int c = b + 1; c < nfix; c++) {
                Vec252 vabc = v_xor(vab, fix_v[c]);
                int xabc = a ^ b ^ c;
                for (int d = c + 1; d < nfix; d++) {
                    int e = xabc ^ d;
                    if (e <= d) continue;
                    Vec252 need = v_xor(vabc, v_xor(fix_v[d], fix_v[e]));
                    uint32_t h = (uint32_t)(hash_v(need) & mask);
                    while (ht[h].used) {
                        if (ht[h].key.w[0]==need.w[0] && ht[h].key.w[1]==need.w[1] &&
                            ht[h].key.w[2]==need.w[2] && ht[h].key.w[3]==need.w[3]) {
                            uint32_t A = ht[h].mat;
                            uint32_t S[12];
                            for (int t = 0; t < 7; t++) S[t] = mat_mul5(mat_mul5(Ps[t], A), Qs[t]);
                            S[7]=fix_m[a]; S[8]=fix_m[b]; S[9]=fix_m[c]; S[10]=fix_m[d]; S[11]=fix_m[e];
                            printf("\n*** EXACT Z7+5fix m=5, t=12 WITNESS FOUND! ***\n");
                            for (int t = 0; t < 12; t++) printf("0x%07x ", S[t]);
                            printf("\nExhaustive bad=%d\n", verify_exhaustive_m5(S, 12));
                            hits12++;
                            goto done12;
                        }
                        h = (h + 1) & mask;
                    }
                }
            }
        }
    }
done12:
    printf("  t=12 (7 + 5 fixed): hits=%d\n", hits12);
    free(ht);
}

int main(void) {
    init_luts();
    const uint8_t rP7[5] = {2, 4, 3, 8, 16};
    uint32_t P7 = mat_from_rows(rP7);
    check_z7_conj_plus_fixed(P7, mat_pow5(P7, 6));
    return 0;
}
