#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

/*
 * Fast C99 Z_7(3+3) Strike Solver for m = 6:
 *   - t = 22 = 7 + 7 + 7 + 1 (3 Z_7-orbits + 1 fixed matrix F in BR 3x3): 22^(1/6) = 1.6736 < 1.6818!
 *   - t = 16 = 7 + 7 + 1 + 1 (2 Z_7-orbits + 2 fixed matrices in BR 3x3): 16^(1/6) = 1.5874 < 1.6818!
 *   - t = 20 = 7 + 7 + 1*6? Better: 4 Z_5-orbits (already tested) or Z_7(3+3) with br2=0/free.
 * Also bans block-diagonal traps by checking all 924 minors with heavy det6=1 penalty
 * and allowing both single-bit and joint (2-generator) bit flips!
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

typedef struct { uint8_t m1[6]; uint16_t m2[15]; uint32_t m3[20]; uint16_t m4[15]; uint8_t m5[6]; uint8_t det6; } Minors6;

static inline void compute_minors6(const uint8_t r[6], Minors6 *out) {
    for (int i = 0; i < 6; i++) out->m1[i] = r[i];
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
    for (int i = 0; i < 6; i++)  dst->m1[i] ^= src->m1[i];
    for (int i = 0; i < 15; i++) dst->m2[i] ^= src->m2[i];
    for (int i = 0; i < 20; i++) dst->m3[i] ^= src->m3[i];
    for (int i = 0; i < 15; i++) dst->m4[i] ^= src->m4[i];
    for (int i = 0; i < 6; i++)  dst->m5[i] ^= src->m5[i];
    dst->det6 ^= src->det6;
}

static inline int count_viol(const Minors6 *s, int *v1, int *v2, int *v3, int *v4, int *v5, int *v6) {
    int c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0;
    for (int i = 0; i < 6; i++)  c1 += __builtin_popcount(s->m1[i]);
    for (int i = 0; i < 15; i++) c2 += __builtin_popcount(s->m2[i]);
    for (int i = 0; i < 20; i++) c3 += __builtin_popcount(s->m3[i]);
    for (int i = 0; i < 15; i++) c4 += __builtin_popcount(s->m4[i]);
    for (int i = 0; i < 6; i++)  c5 += __builtin_popcount(s->m5[i]);
    int c6 = (s->det6 ^ 1);
    *v1 = c1; *v2 = c2; *v3 = c3; *v4 = c4; *v5 = c5; *v6 = c6;
    return c1 + c2 + c3 + c4 + c5 + c6;
}

static void mat_mul6(const uint8_t A[6], const uint8_t B[6], uint8_t C[6]) {
    uint8_t out[6] = {0};
    for (int i = 0; i < 6; i++) {
        uint8_t row = A[i], acc = 0;
        while (row) { int k = __builtin_ctz(row); row &= (uint8_t)(row - 1); acc ^= B[k]; }
        out[i] = acc;
    }
    memcpy(C, out, 6);
}
static void mat_pow6(const uint8_t A[6], int e, uint8_t R[6]) {
    uint8_t res[6] = {1, 2, 4, 8, 16, 32}, base[6];
    memcpy(base, A, 6);
    while (e > 0) { if (e & 1) mat_mul6(res, base, res); mat_mul6(base, base, base); e >>= 1; }
    memcpy(R, res, 6);
}

static uint8_t P7[7][6], Q7[7][6];
static void compute_z7_orbit(const uint8_t gen[6], Minors6 *orb) {
    memset(orb, 0, sizeof(*orb));
    for (int g = 0; g < 7; g++) {
        uint8_t tmp[6], cur[6];
        mat_mul6(P7[g], gen, tmp);
        mat_mul6(tmp, Q7[g], cur);
        Minors6 m;
        compute_minors6(cur, &m);
        xor_minors6(orb, &m);
    }
}

static uint64_t rng_s = 0x123456789abcdef0ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; rng_s = x; return x;
}

static int run_z7_combo(const char *name, int n_orb, int n_fix, int q_pow, int zero_br2, int restarts, int steps) {
    uint8_t C7_3[6] = {2, 4, 3, 8, 16, 32};
    for (int i = 0; i < 7; i++) {
        mat_pow6(C7_3, i, P7[i]);
        mat_pow6(C7_3, (q_pow * i) % 7, Q7[i]);
    }
    int best_viol = 9999;
    int best_v[6] = {0};

    for (int rep = 0; rep < restarts; rep++) {
        rng_s = 33221100ULL + (uint64_t)rep * 1000003ULL + (uint64_t)q_pow * 97ULL + (uint64_t)n_orb * 13ULL;
        uint8_t orb_g[4][6], fix_g[4][6];
        Minors6 om[4], fm[4], S;
        memset(&S, 0, sizeof(S));
        for (int o = 0; o < n_orb; o++) {
            for (int r = 0; r < 6; r++) {
                orb_g[o][r] = (uint8_t)(xorshift64() & 63);
                if (zero_br2 && r >= 4) orb_g[o][r] &= 15;
            }
            compute_z7_orbit(orb_g[o], &om[o]);
            xor_minors6(&S, &om[o]);
        }
        for (int f = 0; f < n_fix; f++) {
            memset(fix_g[f], 0, 6);
            /* Fixed matrices under (C7+I3, C7^q+I3) are supported in rows 3..5, cols 3..5 */
            for (int r = 3; r < 6; r++) fix_g[f][r] = (uint8_t)((xorshift64() & 7) << 3);
            compute_minors6(fix_g[f], &fm[f]);
            xor_minors6(&S, &fm[f]);
        }

        int v1, v2, v3, v4, v5, v6;
        int cur_viol = count_viol(&S, &v1, &v2, &v3, &v4, &v5, &v6);
        int cur_E = cur_viol + 60 * v6;

        double T0 = 6.0, T1 = 0.05;
        for (int step = 0; step < steps; step++) {
            double frac = (double)step / (double)steps;
            double T = T0 * pow(T1 / T0, frac);

            /* Pick move: orbit generator bit flip, joint 2-orbit bit flip, or fixed matrix bit flip */
            int total_choices = n_orb * 2 + n_fix;
            int ch = (int)(xorshift64() % (uint64_t)total_choices);
            Minors6 newS = S;

            if (ch < n_orb) {
                int o = ch;
                int r = (int)(xorshift64() % 6ULL), c = (int)(xorshift64() % 6ULL);
                if (zero_br2 && r >= 4 && c >= 4) continue;
                orb_g[o][r] ^= (uint8_t)(1u << c);
                Minors6 nom; compute_z7_orbit(orb_g[o], &nom);
                xor_minors6(&newS, &om[o]); xor_minors6(&newS, &nom);
                int nv1, nv2, nv3, nv4, nv5, nv6;
                int nv = count_viol(&newS, &nv1, &nv2, &nv3, &nv4, &nv5, &nv6);
                int nE = nv + 60 * nv6, dE = nE - cur_E;
                if (dE <= 0 || ((double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0) < exp(-(double)dE / T))) {
                    om[o] = nom; S = newS; cur_viol = nv; cur_E = nE;
                    if (nv6 == 0 && nv < best_viol) {
                        best_viol = nv; best_v[0]=nv1; best_v[1]=nv2; best_v[2]=nv3; best_v[3]=nv4; best_v[4]=nv5;
                        if (nv == 0) goto solved;
                    }
                } else orb_g[o][r] ^= (uint8_t)(1u << c);
            } else if (ch < 2 * n_orb) {
                int o1 = ch - n_orb;
                int o2 = (o1 + 1) % n_orb;
                int r = (int)(xorshift64() % 6ULL), c = (int)(xorshift64() % 6ULL);
                if (zero_br2 && r >= 4 && c >= 4) continue;
                orb_g[o1][r] ^= (uint8_t)(1u << c); orb_g[o2][r] ^= (uint8_t)(1u << c);
                Minors6 nom1, nom2; compute_z7_orbit(orb_g[o1], &nom1); compute_z7_orbit(orb_g[o2], &nom2);
                xor_minors6(&newS, &om[o1]); xor_minors6(&newS, &nom1);
                xor_minors6(&newS, &om[o2]); xor_minors6(&newS, &nom2);
                int nv1, nv2, nv3, nv4, nv5, nv6;
                int nv = count_viol(&newS, &nv1, &nv2, &nv3, &nv4, &nv5, &nv6);
                int nE = nv + 60 * nv6, dE = nE - cur_E;
                if (dE <= 0 || ((double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0) < exp(-(double)dE / T))) {
                    om[o1] = nom1; om[o2] = nom2; S = newS; cur_viol = nv; cur_E = nE;
                    if (nv6 == 0 && nv < best_viol) {
                        best_viol = nv; best_v[0]=nv1; best_v[1]=nv2; best_v[2]=nv3; best_v[3]=nv4; best_v[4]=nv5;
                        if (nv == 0) goto solved;
                    }
                } else { orb_g[o1][r] ^= (uint8_t)(1u << c); orb_g[o2][r] ^= (uint8_t)(1u << c); }
            } else {
                int f = ch - 2 * n_orb;
                int r = 3 + (int)(xorshift64() % 3ULL), c = 3 + (int)(xorshift64() % 3ULL);
                fix_g[f][r] ^= (uint8_t)(1u << c);
                Minors6 nfm; compute_minors6(fix_g[f], &nfm);
                xor_minors6(&newS, &fm[f]); xor_minors6(&newS, &nfm);
                int nv1, nv2, nv3, nv4, nv5, nv6;
                int nv = count_viol(&newS, &nv1, &nv2, &nv3, &nv4, &nv5, &nv6);
                int nE = nv + 60 * nv6, dE = nE - cur_E;
                if (dE <= 0 || ((double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0) < exp(-(double)dE / T))) {
                    fm[f] = nfm; S = newS; cur_viol = nv; cur_E = nE;
                    if (nv6 == 0 && nv < best_viol) {
                        best_viol = nv; best_v[0]=nv1; best_v[1]=nv2; best_v[2]=nv3; best_v[3]=nv4; best_v[4]=nv5;
                        if (nv == 0) goto solved;
                    }
                } else fix_g[f][r] ^= (uint8_t)(1u << c);
            }
            continue;
        solved:
            printf("!!! EXACT m=6 t=%d SOLUTION FOUND (%s, q=%d, rep=%d, step=%d) !!!\n",
                   n_orb * 7 + n_fix, name, q_pow, rep, step);
            for (int o = 0; o < n_orb; o++) {
                uint64_t h = 0; for (int r = 0; r < 6; r++) h |= ((uint64_t)orb_g[o][r] << (6 * r));
                printf("  OrbGen[%d] = 0x%09llx\n", o, (unsigned long long)h);
            }
            for (int f = 0; f < n_fix; f++) {
                uint64_t h = 0; for (int r = 0; r < 6; r++) h |= ((uint64_t)fix_g[f][r] << (6 * r));
                printf("  FixMat[%d] = 0x%09llx\n", f, (unsigned long long)h);
            }
            fflush(stdout);
            return 1;
        }
    }
    printf("%-24s (t=%2d, q=%d, br2=%d): Best(det6=1) viol=%3d/923 (k1=%d,k2=%d,k3=%d,k4=%d,k5=%d)\n",
           name, n_orb * 7 + n_fix, q_pow, zero_br2, best_viol, best_v[0], best_v[1], best_v[2], best_v[3], best_v[4]);
    fflush(stdout);
    return 0;
}

int main(void) {
    init_tables();
    int qs[4] = {1, 2, 3, 6};
    for (int i = 0; i < 4; i++) {
        if (run_z7_combo("Z7_3orb+1fix", 3, 1, qs[i], 0, 12, 180000)) return 0;
        if (run_z7_combo("Z7_3orb+1fix", 3, 1, qs[i], 1, 12, 180000)) return 0;
    }
    for (int i = 0; i < 4; i++) {
        if (run_z7_combo("Z7_2orb+2fix", 2, 2, qs[i], 1, 12, 180000)) return 0;
    }
    return 0;
}
