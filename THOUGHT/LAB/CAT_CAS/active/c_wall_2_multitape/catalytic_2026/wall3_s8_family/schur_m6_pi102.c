#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

/*
 * Schur-Complement Parameterization Solver for m = 6, r = 4 (k = 3, t = 16 -> 1.5874^m!!):
 *   A(0, b1, b2, b3) = [ 0,   U0 ]
 *                      [ V0,  C0 + Q(V1 * U1) ]
 *   A(1, b1, b2, b3) = [ I_3, U1 ]
 *                      [ V1,  C1 + V1 * U1 ]
 * Only 117 bits! Exact degree <= 2 in (b0, b1, b2, b3), so all k=0,1 minors are auto-0!
 * Tests both pi = (1, 2, 0) [3-cycle derangement] and pi = (1, 0, 2) [transposition].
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

/* 117-bit Schur-complement parameterization for m = 6:
 *   0..8:   u0  (3x3)
 *   9..17:  u1c (3x3)
 *  18..26:  u1l (3x3)
 *  27..35:  v0  (3x3)
 *  36..44:  v1c (3x3)
 *  45..53:  v1l (3x3)
 *  54..80:  c0  (3x3 x 3 lin)
 *  81..116: c1  (3x3 x 4 aff)
 */
static void eval_schur_m6(const uint8_t p[117], const int pi[3], uint8_t A[16][6]) {
    /* Quadratic part of V1 * U1: term k has var pi[k] in V1 and var k in U1 */
    /* For pi=(1,2,0): k=0 -> b2*b1, k=1 -> b3*b2, k=2 -> b1*b3 (all distinct quadratic pairs!) */
    for (int b = 0; b < 16; b++) {
        int b0 = b & 1, bv[3] = {(b >> 1) & 1, (b >> 2) & 1, (b >> 3) & 1};
        memset(A[b], 0, 6);
        if (b0 == 0) {
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    if (p[0 + 3*i + j] & bv[i]) A[b][i] |= (uint8_t)(1 << (3 + j));
                    if (p[27 + 3*i + j] & bv[pi[j]]) A[b][3 + i] |= (uint8_t)(1 << j);
                    int w = (p[54 + 3*(3*i+j) + 0] & bv[0]) ^
                            (p[54 + 3*(3*i+j) + 1] & bv[1]) ^
                            (p[54 + 3*(3*i+j) + 2] & bv[2]);
                    for (int k = 0; k < 3; k++) {
                        if (pi[k] != k) {
                            w ^= (p[45 + 3*i + k] & p[18 + 3*k + j] & bv[pi[k]] & bv[k]);
                        }
                    }
                    if (w) A[b][3 + i] |= (uint8_t)(1 << (3 + j));
                }
        } else {
            A[b][0] |= 1; A[b][1] |= 2; A[b][2] |= 4;
            uint8_t u1[3][3], v1[3][3];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    u1[i][j] = (uint8_t)(p[9 + 3*i + j] ^ (p[18 + 3*i + j] & bv[i]));
                    v1[i][j] = (uint8_t)(p[36 + 3*i + j] ^ (p[45 + 3*i + j] & bv[pi[j]]));
                    if (u1[i][j]) A[b][i] |= (uint8_t)(1 << (3 + j));
                    if (v1[i][j]) A[b][3 + i] |= (uint8_t)(1 << j);
                }
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    int vu = (v1[i][0] & u1[0][j]) ^ (v1[i][1] & u1[1][j]) ^ (v1[i][2] & u1[2][j]);
                    int c1 = p[81 + 4*(3*i+j) + 0] ^
                             (p[81 + 4*(3*i+j) + 1] & bv[0]) ^
                             (p[81 + 4*(3*i+j) + 2] & bv[1]) ^
                             (p[81 + 4*(3*i+j) + 3] & bv[2]);
                    if (vu ^ c1) A[b][3 + i] |= (uint8_t)(1 << (3 + j));
                }
        }
    }
}

static void run_schur_m6(const char *name, const int pi[3], int restarts, int steps) {
    int best_viol = 9999;
    int best_v[5] = {0}; Minors6 best_S; memset(&best_S, 0, sizeof(best_S)); uint8_t best_A[16][6]; memset(best_A, 0, sizeof(best_A));

    for (int rep = 0; rep < restarts; rep++) {
        rng_s = 77889900ULL + (uint64_t)rep * 1000003ULL;
        uint8_t p[117], A[16][6];
        for (int i = 0; i < 117; i++) p[i] = (uint8_t)(xorshift64() & 1);
        eval_schur_m6(p, pi, A);

        Minors6 S; memset(&S, 0, sizeof(S));
        int d0 = 0, d1 = 0, u1 = 0, v1 = 0;
        for (int b = 0; b < 16; b++) {
            Minors6 m; compute_minors6(A[b], &m); xor_minors6(&S, &m);
            if ((b & 1) == 0) d0 ^= m.det6;
            else { d1 ^= m.det6; u1 ^= (int)((m.m3[0] >> 19) & 1u); v1 ^= (int)(m.m3[19] & 1u); }
        }
        int v2, v3, v4, v5, v6;
        int cur_viol = count_viol(&S, &v2, &v3, &v4, &v5, &v6);
        int cur_E = cur_viol + 50 * (d0 ^ 1) + 50 * d1 + 50 * (u1 ^ 1) + 50 * (v1 ^ 1);

        double T0 = 5.0, T1 = 0.04;
        for (int step = 0; step < steps; step++) {
            double T = T0 * pow(T1 / T0, (double)step / (double)steps);
            int i1 = (int)(xorshift64() % 117ULL);
            int i2 = ((xorshift64() & 3) == 0) ? (int)(xorshift64() % 117ULL) : -1;
            if (i2 == i1) i2 = -1;
            p[i1] ^= 1; if (i2 >= 0) p[i2] ^= 1;

            eval_schur_m6(p, pi, A);
            Minors6 nS; memset(&nS, 0, sizeof(nS));
            int nd0 = 0, nd1 = 0, nu1 = 0, nv1 = 0;
            for (int b = 0; b < 16; b++) {
                Minors6 m; compute_minors6(A[b], &m); xor_minors6(&nS, &m);
                if ((b & 1) == 0) nd0 ^= m.det6;
                else { nd1 ^= m.det6; nu1 ^= (int)((m.m3[0] >> 19) & 1u); nv1 ^= (int)(m.m3[19] & 1u); }
            }
            int nv2, nv3, nv4, nv5, nv6;
            int nv = count_viol(&nS, &nv2, &nv3, &nv4, &nv5, &nv6);
            int nE = nv + 50 * (nd0 ^ 1) + 50 * nd1 + 50 * (nu1 ^ 1) + 50 * (nv1 ^ 1);
            int dE = nE - cur_E;

            if (dE <= 0 || ((double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0) < exp(-(double)dE / T))) {
                S = nS; d0 = nd0; d1 = nd1; u1 = nu1; v1 = nv1; cur_viol = nv; cur_E = nE;
                if (d0 == 1 && d1 == 0 && u1 == 1 && v1 == 1 && nv < best_viol) {
                    best_viol = nv; best_v[0]=nv2; best_v[1]=nv3; best_v[2]=nv4; best_v[3]=nv5; best_S = nS; memcpy(best_A, A, sizeof(A));
                    if (nv == 0) {
                        printf("!!! EXACT m=6 t=16 SCHUR-COMPLEMENT SOLUTION FOUND (%s, rep=%d, step=%d) !!!\n", name, rep, step);
                        for (int b = 0; b < 16; b++) {
                            uint64_t h = 0; for (int r = 0; r < 6; r++) h |= ((uint64_t)A[b][r] << (6 * r));
                            printf("  A[%2d] = 0x%09llx\n", b, (unsigned long long)h);
                        }
                        fflush(stdout);
                        exit(0);
                    }
                }
            } else {
                p[i1] ^= 1; if (i2 >= 0) p[i2] ^= 1;
            }
        }
    }
    printf("Schur m=6 %-14s (117 bits): Best(d0=1,d1=0,u1=1,v1=1) viol=%d/886 (k2=%d, k3=%d, k4=%d, k5=%d)\n",
           name, best_viol, best_v[0], best_v[1], best_v[2], best_v[3]);
    if (best_viol <= 10) {
        for (int r5 = 0; r5 < 6; r5++)
            for (int c5 = 0; c5 < 6; c5++)
                if ((best_S.m5[r5] >> c5) & 1) printf("  k=5 skip_row=%d skip_col=%d\n", r5, c5);
        printf("  Best A16 (hex):\n");
        for (int b = 0; b < 16; b++) {
            uint64_t h = 0; for (int r = 0; r < 6; r++) h |= ((uint64_t)best_A[b][r] << (6 * r));
            printf("    0x%09llxULL,%s", (unsigned long long)h, (b%4==3)?"\n":" ");
        }
    }
    fflush(stdout);
}

int main(void) {
    init_tables();
    int pi2[3] = {1, 0, 2};
    
    run_schur_m6("pi=(1,0,2)", pi2, 40, 200000);
    return 0;
}
