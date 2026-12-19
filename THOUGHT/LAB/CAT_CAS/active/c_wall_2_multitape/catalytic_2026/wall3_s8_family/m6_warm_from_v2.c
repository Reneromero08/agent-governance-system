#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

/*
 * Warm-Start Strike from the 922/924 (viol=2, k5=2) m=6 t=16 degree-2 polynomial witness!
 * Tests:
 *   Mode A: General degree <= 2 polynomial on F_2^4 (360 params, all k=0,1 auto-0)
 *   Mode B: General degree <= 3 polynomial on F_2^4 (504 params, all k=0,1 auto-0)
 *   Mode C: Direct 16-matrix (576 bits) with k1=0 preserved via pair-flips
 */

static int COMB2[15][2], COMB3[20][3], COMB4[15][4], COMB5[6][5];
static int IDX2[6][6], IDX3[6][6][6], IDX4[6][6][6][6];
static uint16_t det2_pair_lut[4096];
static uint32_t exp2to3_lo[6][256], exp2to3_hi[6][128];
static uint16_t exp3to4_lo[6][1024], exp3to4_hi[6][1024];
static uint8_t  exp4to5_lo[6][256], exp4to5_hi[6][128];
static int C3_FIRST[20], C3_REST[20], C4_FIRST[15], C4_REST[15], C5_FIRST[6], C5_REST[6];

static void init_tables(void) {
    int idx;
    memset(IDX2, -1, sizeof(IDX2)); memset(IDX3, -1, sizeof(IDX3)); memset(IDX4, -1, sizeof(IDX4));
    idx = 0;
    for (int a = 0; a < 6; a++) for (int b = a + 1; b < 6; b++) { COMB2[idx][0] = a; COMB2[idx][1] = b; IDX2[a][b] = idx++; }
    idx = 0;
    for (int a = 0; a < 6; a++) for (int b = a + 1; b < 6; b++) for (int c = b + 1; c < 6; c++) {
        COMB3[idx][0] = a; COMB3[idx][1] = b; COMB3[idx][2] = c; IDX3[a][b][c] = idx; C3_FIRST[idx] = a; C3_REST[idx] = IDX2[b][c]; idx++;
    }
    idx = 0;
    for (int a = 0; a < 6; a++) for (int b = a + 1; b < 6; b++) for (int c = b + 1; c < 6; c++) for (int d = c + 1; d < 6; d++) {
        COMB4[idx][0] = a; COMB4[idx][1] = b; COMB4[idx][2] = c; COMB4[idx][3] = d; IDX4[a][b][c][d] = idx; C4_FIRST[idx] = a; C4_REST[idx] = IDX3[b][c][d]; idx++;
    }
    for (int skip = 0; skip < 6; skip++) {
        int k = 0; for (int i = 0; i < 6; i++) if (i != skip) COMB5[skip][k++] = i;
        C5_FIRST[skip] = COMB5[skip][0]; C5_REST[skip] = IDX4[COMB5[skip][1]][COMB5[skip][2]][COMB5[skip][3]][COMB5[skip][4]];
    }
    for (int ra = 0; ra < 64; ra++) for (int rb = 0; rb < 64; rb++) {
        uint16_t mask = 0;
        for (int cp = 0; cp < 15; cp++) {
            int c0 = COMB2[cp][0], c1 = COMB2[cp][1];
            if ((((ra >> c0) & 1) & ((rb >> c1) & 1)) ^ (((ra >> c1) & 1) & ((rb >> c0) & 1))) mask |= (uint16_t)(1u << cp);
        }
        det2_pair_lut[ra | (rb << 6)] = mask;
    }
    memset(exp2to3_lo, 0, sizeof(exp2to3_lo)); memset(exp2to3_hi, 0, sizeof(exp2to3_hi));
    for (int col = 0; col < 6; col++) {
        int map_cp[15];
        for (int cp = 0; cp < 15; cp++) {
            int a = COMB2[cp][0], b = COMB2[cp][1];
            if (col == a || col == b) { map_cp[cp] = -1; continue; }
            int x[3] = {col, a, b};
            if (x[0] > x[1]) { int t = x[0]; x[0] = x[1]; x[1] = t; }
            if (x[1] > x[2]) { int t = x[1]; x[1] = x[2]; x[2] = t; }
            if (x[0] > x[1]) { int t = x[0]; x[0] = x[1]; x[1] = t; }
            map_cp[cp] = IDX3[x[0]][x[1]][x[2]];
        }
        for (int m = 0; m < 256; m++) { uint32_t out = 0; for (int b = 0; b < 8; b++) if (((m >> b) & 1) && map_cp[b] >= 0) out ^= (1u << map_cp[b]); exp2to3_lo[col][m] = out; }
        for (int m = 0; m < 128; m++) { uint32_t out = 0; for (int b = 0; b < 7; b++) if (((m >> b) & 1) && map_cp[8 + b] >= 0) out ^= (1u << map_cp[8 + b]); exp2to3_hi[col][m] = out; }
    }
    memset(exp3to4_lo, 0, sizeof(exp3to4_lo)); memset(exp3to4_hi, 0, sizeof(exp3to4_hi));
    for (int col = 0; col < 6; col++) {
        int map_ct[20];
        for (int ct = 0; ct < 20; ct++) {
            int a = COMB3[ct][0], b = COMB3[ct][1], c = COMB3[ct][2];
            if (col == a || col == b || col == c) { map_ct[ct] = -1; continue; }
            int x[4] = {col, a, b, c};
            for (int i = 0; i < 4; i++) for (int j = i + 1; j < 4; j++) if (x[i] > x[j]) { int t = x[i]; x[i] = x[j]; x[j] = t; }
            map_ct[ct] = IDX4[x[0]][x[1]][x[2]][x[3]];
        }
        for (int m = 0; m < 1024; m++) { uint16_t out = 0; for (int b = 0; b < 10; b++) if (((m >> b) & 1) && map_ct[b] >= 0) out ^= (uint16_t)(1u << map_ct[b]); exp3to4_lo[col][m] = out; }
        for (int m = 0; m < 1024; m++) { uint16_t out = 0; for (int b = 0; b < 10; b++) if (((m >> b) & 1) && map_ct[10 + b] >= 0) out ^= (uint16_t)(1u << map_ct[10 + b]); exp3to4_hi[col][m] = out; }
    }
    memset(exp4to5_lo, 0, sizeof(exp4to5_lo)); memset(exp4to5_hi, 0, sizeof(exp4to5_hi));
    for (int col = 0; col < 6; col++) {
        int map_cq[15];
        for (int cq = 0; cq < 15; cq++) {
            int used = (1 << col) | (1 << COMB4[cq][0]) | (1 << COMB4[cq][1]) | (1 << COMB4[cq][2]) | (1 << COMB4[cq][3]);
            if (__builtin_popcount(used) != 5) { map_cq[cq] = -1; continue; }
            map_cq[cq] = __builtin_ctz((~used) & 63);
        }
        for (int m = 0; m < 256; m++) { uint8_t out = 0; for (int b = 0; b < 8; b++) if (((m >> b) & 1) && map_cq[b] >= 0) out ^= (uint8_t)(1u << map_cq[b]); exp4to5_lo[col][m] = out; }
        for (int m = 0; m < 128; m++) { uint8_t out = 0; for (int b = 0; b < 7; b++) if (((m >> b) & 1) && map_cq[8 + b] >= 0) out ^= (uint8_t)(1u << map_cq[8 + b]); exp4to5_hi[col][m] = out; }
    }
}

typedef struct { uint16_t m2[15]; uint32_t m3[20]; uint16_t m4[15]; uint8_t m5[6]; uint8_t det6; } Minors6;

static inline void compute_minors6(const uint8_t r[6], Minors6 *out) {
    for (int rp = 0; rp < 15; rp++) out->m2[rp] = det2_pair_lut[r[COMB2[rp][0]] | (r[COMB2[rp][1]] << 6)];
    for (int rt = 0; rt < 20; rt++) {
        uint8_t row = r[C3_FIRST[rt]]; uint16_t sub = out->m2[C3_REST[rt]]; uint32_t acc = 0, lo = sub & 255u, hi = sub >> 8;
        while (row) { int c = __builtin_ctz(row); row &= (uint8_t)(row - 1); acc ^= exp2to3_lo[c][lo] ^ exp2to3_hi[c][hi]; }
        out->m3[rt] = acc;
    }
    for (int rq = 0; rq < 15; rq++) {
        uint8_t row = r[C4_FIRST[rq]]; uint32_t sub = out->m3[C4_REST[rq]]; uint16_t acc = 0; uint32_t lo = sub & 1023u, hi = sub >> 10;
        while (row) { int c = __builtin_ctz(row); row &= (uint8_t)(row - 1); acc ^= exp3to4_lo[c][lo] ^ exp3to4_hi[c][hi]; }
        out->m4[rq] = acc;
    }
    for (int r5 = 0; r5 < 6; r5++) {
        uint8_t row = r[C5_FIRST[r5]]; uint16_t sub = out->m4[C5_REST[r5]]; uint8_t acc = 0; uint32_t lo = sub & 255u, hi = sub >> 8;
        while (row) { int c = __builtin_ctz(row); row &= (uint8_t)(row - 1); acc ^= exp4to5_lo[c][lo] ^ exp4to5_hi[c][hi]; }
        out->m5[r5] = acc;
    }
    out->det6 = (uint8_t)(__builtin_parity(r[0] & out->m5[0]));
}

static inline void xor_minors6(Minors6 *dst, const Minors6 *src) {
    for (int i = 0; i < 15; i++) dst->m2[i] ^= src->m2[i];
    for (int i = 0; i < 20; i++) dst->m3[i] ^= src->m3[i];
    for (int i = 0; i < 15; i++) dst->m4[i] ^= src->m4[i];
    for (int i = 0; i < 6; i++)  dst->m5[i] ^= src->m5[i];
    dst->det6 ^= src->det6;
}

static inline int count_viol(const Minors6 *s, int *v2, int *v3, int *v4, int *v5, int *v6) {
    int c2 = 0, c3 = 0, c4 = 0, c5 = 0;
    for (int i = 0; i < 15; i++) c2 += __builtin_popcount(s->m2[i]);
    for (int i = 0; i < 20; i++) c3 += __builtin_popcount(s->m3[i]);
    for (int i = 0; i < 15; i++) c4 += __builtin_popcount(s->m4[i]);
    for (int i = 0; i < 6; i++)  c5 += __builtin_popcount(s->m5[i]);
    int c6 = (s->det6 ^ 1);
    *v2 = c2; *v3 = c3; *v4 = c4; *v5 = c5; *v6 = c6;
    return c2 + c3 + c4 + c5 + c6;
}

static uint64_t rng_s = 20261216ULL;
static inline uint64_t xorshift64(void) { uint64_t x = rng_s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; rng_s = x; return x; }

static uint16_t MON_PTS[15];
static void init_monomials(void) {
    for (int m = 0; m < 15; m++) {
        uint16_t pts = 0;
        for (int b = 0; b < 16; b++) if ((b & m) == m) pts |= (uint16_t)(1u << b);
        MON_PTS[m] = pts;
    }
}

static const uint64_t SEED_A16[16] = {
    0x000000000ULL, 0xa1f124081ULL, 0x402000008ULL, 0xe87124091ULL,
    0x458000400ULL, 0xe1e124281ULL, 0x24a000408ULL, 0x896124291ULL,
    0x904120000ULL, 0x313004081ULL, 0xd06120008ULL, 0x78b004091ULL,
    0xd5c120400ULL, 0x712004281ULL, 0xb4e120408ULL, 0x19a004291ULL,
};

typedef struct { int r, c, mon; } Param;

static void run_warm(int max_deg, double T0, int restarts, int steps) {
    Param params[512];
    int nparams = 0;
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++)
            for (int mon = 1; mon <= 14; mon++)
                if (__builtin_popcount(mon) <= max_deg) {
                    params[nparams].r = r; params[nparams].c = c; params[nparams].mon = mon; nparams++;
                }

    int best_viol = 9999;
    int best_v[5] = {0};

    for (int rep = 0; rep < restarts; rep++) {
        rng_s = 1234567ULL + (uint64_t)rep * 1000003ULL + (uint64_t)max_deg * 997ULL;
        uint8_t A[16][6];
        for (int b = 0; b < 16; b++)
            for (int r = 0; r < 6; r++) A[b][r] = (uint8_t)((SEED_A16[b] >> (6 * r)) & 63);

        /* Small random kick (2..6 random param flips) on rep > 0 to escape the viol=2 basin */
        int kicks = (rep == 0) ? 0 : (2 + (rep % 6));
        for (int k = 0; k < kicks; k++) {
            int p = (int)(xorshift64() % (uint64_t)nparams);
            uint16_t pts = MON_PTS[params[p].mon];
            for (int b = 0; b < 16; b++) if ((pts >> b) & 1) A[b][params[p].r] ^= (uint8_t)(1u << params[p].c);
        }

        Minors6 M[16], S; memset(&S, 0, sizeof(S));
        for (int b = 0; b < 16; b++) { compute_minors6(A[b], &M[b]); xor_minors6(&S, &M[b]); }

        int v2, v3, v4, v5, v6;
        int cur_viol = count_viol(&S, &v2, &v3, &v4, &v5, &v6);
        int cur_E = cur_viol + 60 * v6;

        double T1 = 0.03;
        for (int step = 0; step < steps; step++) {
            double T = T0 * pow(T1 / T0, (double)step / (double)steps);
            int p1 = (int)(xorshift64() % (uint64_t)nparams);
            int p2 = ((xorshift64() & 3) == 0) ? (int)(xorshift64() % (uint64_t)nparams) : -1;
            if (p2 == p1) p2 = -1;

            uint16_t affected = MON_PTS[params[p1].mon];
            for (int b = 0; b < 16; b++) if ((MON_PTS[params[p1].mon] >> b) & 1) A[b][params[p1].r] ^= (uint8_t)(1u << params[p1].c);
            if (p2 >= 0) {
                affected |= MON_PTS[params[p2].mon];
                for (int b = 0; b < 16; b++) if ((MON_PTS[params[p2].mon] >> b) & 1) A[b][params[p2].r] ^= (uint8_t)(1u << params[p2].c);
            }

            Minors6 newM[16], newS = S;
            uint16_t tmp = affected;
            while (tmp) {
                int b = __builtin_ctz(tmp); tmp &= (uint16_t)(tmp - 1);
                compute_minors6(A[b], &newM[b]);
                xor_minors6(&newS, &M[b]); xor_minors6(&newS, &newM[b]);
            }

            int nv2, nv3, nv4, nv5, nv6;
            int nv = count_viol(&newS, &nv2, &nv3, &nv4, &nv5, &nv6);
            int nE = nv + 60 * nv6, dE = nE - cur_E;

            if (dE <= 0 || ((double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0) < exp(-(double)dE / T))) {
                S = newS; cur_viol = nv; cur_E = nE;
                tmp = affected;
                while (tmp) { int b = __builtin_ctz(tmp); tmp &= (uint16_t)(tmp - 1); M[b] = newM[b]; }
                if (nv6 == 0 && nv < best_viol) {
                    best_viol = nv; best_v[0]=nv2; best_v[1]=nv3; best_v[2]=nv4; best_v[3]=nv5;
                    if (nv == 0) {
                        printf("!!! EXACT m=6 t=16 SOLUTION FOUND (deg<=%d, rep=%d, step=%d) !!!\n", max_deg, rep, step);
                        for (int b = 0; b < 16; b++) {
                            uint64_t h = 0; for (int r = 0; r < 6; r++) h |= ((uint64_t)A[b][r] << (6 * r));
                            printf("  A[%2d] = 0x%09llx\n", b, (unsigned long long)h);
                        }
                        fflush(stdout);
                        exit(0);
                    }
                }
            } else {
                if (p2 >= 0) for (int b = 0; b < 16; b++) if ((MON_PTS[params[p2].mon] >> b) & 1) A[b][params[p2].r] ^= (uint8_t)(1u << params[p2].c);
                for (int b = 0; b < 16; b++) if ((MON_PTS[params[p1].mon] >> b) & 1) A[b][params[p1].r] ^= (uint8_t)(1u << params[p1].c);
            }
        }
    }
    printf("Warm-start deg<=%d (T0=%.1f): Best(det6=1) viol=%d/886 (k2=%d, k3=%d, k4=%d, k5=%d)\n",
           max_deg, T0, best_viol, best_v[0], best_v[1], best_v[2], best_v[3]);
    fflush(stdout);
}

int main(void) {
    init_tables();
    init_monomials();
    run_warm(2, 1.5, 24, 200000);
    run_warm(3, 1.5, 24, 200000);
    run_warm(2, 3.5, 16, 200000);
    run_warm(3, 3.5, 16, 200000);
    return 0;
}
