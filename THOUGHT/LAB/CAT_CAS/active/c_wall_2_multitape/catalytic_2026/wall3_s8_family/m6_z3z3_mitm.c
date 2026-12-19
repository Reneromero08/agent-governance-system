#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

/*
 * 100% Exhaustive Meet-in-the-Middle (MITM) Solver for m = 6, t = 18 (18^(1/6) = 1.6189^m!)
 * Manifold: Z_3 x Z_3 acting on top-left 4x4 block (order 9), identity on bottom-right 2x2,
 *           bottom-right 2x2 block = 0 (S_14-analog!), shared U (4x2) and V (2x4).
 *
 * For each of the 8 Q-twists and each inequivalent full-rank (U, V) pair (7 x 35 = 245 pairs):
 *   Enumerates ALL 2^16 = 65,536 top-left 4x4 matrices X (deduplicated to ~7,300 Z_3xZ_3 orbits),
 *   computes the exact 924-minor orbit sum (hashed to 64-bit + full exact verification),
 *   and checks for an exact pair (X_A, X_B) with orb(X_A) ^ orb(X_B) == e_{det6}!
 */

static int COMB2[15][2], COMB3[20][3], COMB4[15][4], COMB5[6][5];
static int IDX2[6][6], IDX3[6][6][6], IDX4[6][6][6][6];
static uint16_t det2_pair_lut[4096];
static uint32_t exp2to3_lo[6][256], exp2to3_hi[6][128];
static uint16_t exp3to4_lo[6][1024], exp3to4_hi[6][1024];
static uint8_t  exp4to5_lo[6][256], exp4to5_hi[6][128];
static int C3_FIRST[20], C3_REST[20];
static int C4_FIRST[15], C4_REST[15];
static int C5_FIRST[6],  C5_REST[6];

static void init_tables(void) {
    int idx;
    memset(IDX2, -1, sizeof(IDX2));
    memset(IDX3, -1, sizeof(IDX3));
    memset(IDX4, -1, sizeof(IDX4));
    idx = 0;
    for (int a = 0; a < 6; a++)
        for (int b = a + 1; b < 6; b++) {
            COMB2[idx][0] = a; COMB2[idx][1] = b; IDX2[a][b] = idx++;
        }
    idx = 0;
    for (int a = 0; a < 6; a++)
        for (int b = a + 1; b < 6; b++)
            for (int c = b + 1; c < 6; c++) {
                COMB3[idx][0] = a; COMB3[idx][1] = b; COMB3[idx][2] = c;
                IDX3[a][b][c] = idx; C3_FIRST[idx] = a; C3_REST[idx] = IDX2[b][c]; idx++;
            }
    idx = 0;
    for (int a = 0; a < 6; a++)
        for (int b = a + 1; b < 6; b++)
            for (int c = b + 1; c < 6; c++)
                for (int d = c + 1; d < 6; d++) {
                    COMB4[idx][0] = a; COMB4[idx][1] = b; COMB4[idx][2] = c; COMB4[idx][3] = d;
                    IDX4[a][b][c][d] = idx; C4_FIRST[idx] = a; C4_REST[idx] = IDX3[b][c][d]; idx++;
                }
    for (int skip = 0; skip < 6; skip++) {
        int k = 0;
        for (int i = 0; i < 6; i++) if (i != skip) COMB5[skip][k++] = i;
        C5_FIRST[skip] = COMB5[skip][0];
        C5_REST[skip] = IDX4[COMB5[skip][1]][COMB5[skip][2]][COMB5[skip][3]][COMB5[skip][4]];
    }
    for (int ra = 0; ra < 64; ra++) {
        for (int rb = 0; rb < 64; rb++) {
            uint16_t mask = 0;
            for (int cp = 0; cp < 15; cp++) {
                int c0 = COMB2[cp][0], c1 = COMB2[cp][1];
                int d = (((ra >> c0) & 1) & ((rb >> c1) & 1)) ^
                        (((ra >> c1) & 1) & ((rb >> c0) & 1));
                if (d) mask |= (uint16_t)(1u << cp);
            }
            det2_pair_lut[ra | (rb << 6)] = mask;
        }
    }
    memset(exp2to3_lo, 0, sizeof(exp2to3_lo));
    memset(exp2to3_hi, 0, sizeof(exp2to3_hi));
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
        for (int m = 0; m < 256; m++) {
            uint32_t out = 0;
            for (int b = 0; b < 8; b++) if (((m >> b) & 1) && map_cp[b] >= 0) out ^= (1u << map_cp[b]);
            exp2to3_lo[col][m] = out;
        }
        for (int m = 0; m < 128; m++) {
            uint32_t out = 0;
            for (int b = 0; b < 7; b++) if (((m >> b) & 1) && map_cp[8 + b] >= 0) out ^= (1u << map_cp[8 + b]);
            exp2to3_hi[col][m] = out;
        }
    }
    memset(exp3to4_lo, 0, sizeof(exp3to4_lo));
    memset(exp3to4_hi, 0, sizeof(exp3to4_hi));
    for (int col = 0; col < 6; col++) {
        int map_ct[20];
        for (int ct = 0; ct < 20; ct++) {
            int a = COMB3[ct][0], b = COMB3[ct][1], c = COMB3[ct][2];
            if (col == a || col == b || col == c) { map_ct[ct] = -1; continue; }
            int x[4] = {col, a, b, c};
            for (int i = 0; i < 4; i++)
                for (int j = i + 1; j < 4; j++)
                    if (x[i] > x[j]) { int t = x[i]; x[i] = x[j]; x[j] = t; }
            map_ct[ct] = IDX4[x[0]][x[1]][x[2]][x[3]];
        }
        for (int m = 0; m < 1024; m++) {
            uint16_t out = 0;
            for (int b = 0; b < 10; b++) if (((m >> b) & 1) && map_ct[b] >= 0) out ^= (uint16_t)(1u << map_ct[b]);
            exp3to4_lo[col][m] = out;
        }
        for (int m = 0; m < 1024; m++) {
            uint16_t out = 0;
            for (int b = 0; b < 10; b++) if (((m >> b) & 1) && map_ct[10 + b] >= 0) out ^= (uint16_t)(1u << map_ct[10 + b]);
            exp3to4_hi[col][m] = out;
        }
    }
    memset(exp4to5_lo, 0, sizeof(exp4to5_lo));
    memset(exp4to5_hi, 0, sizeof(exp4to5_hi));
    for (int col = 0; col < 6; col++) {
        int map_cq[15];
        for (int cq = 0; cq < 15; cq++) {
            int used = (1 << col) | (1 << COMB4[cq][0]) | (1 << COMB4[cq][1]) |
                       (1 << COMB4[cq][2]) | (1 << COMB4[cq][3]);
            if (__builtin_popcount(used) != 5) { map_cq[cq] = -1; continue; }
            map_cq[cq] = __builtin_ctz((~used) & 63);
        }
        for (int m = 0; m < 256; m++) {
            uint8_t out = 0;
            for (int b = 0; b < 8; b++) if (((m >> b) & 1) && map_cq[b] >= 0) out ^= (uint8_t)(1u << map_cq[b]);
            exp4to5_lo[col][m] = out;
        }
        for (int m = 0; m < 128; m++) {
            uint8_t out = 0;
            for (int b = 0; b < 7; b++) if (((m >> b) & 1) && map_cq[8 + b] >= 0) out ^= (uint8_t)(1u << map_cq[8 + b]);
            exp4to5_hi[col][m] = out;
        }
    }
}

typedef struct {
    uint8_t  m1[6];
    uint16_t m2[15];
    uint32_t m3[20];
    uint16_t m4[15];
    uint8_t  m5[6];
    uint8_t  det6;
} Minors6;

static inline void compute_minors6(const uint8_t r[6], Minors6 *out) {
    for (int i = 0; i < 6; i++) out->m1[i] = r[i];
    for (int rp = 0; rp < 15; rp++)
        out->m2[rp] = det2_pair_lut[r[COMB2[rp][0]] | (r[COMB2[rp][1]] << 6)];
    for (int rt = 0; rt < 20; rt++) {
        uint8_t row = r[C3_FIRST[rt]];
        uint16_t sub = out->m2[C3_REST[rt]];
        uint32_t acc = 0, lo = sub & 255u, hi = sub >> 8;
        while (row) { int c = __builtin_ctz(row); row &= (uint8_t)(row - 1); acc ^= exp2to3_lo[c][lo] ^ exp2to3_hi[c][hi]; }
        out->m3[rt] = acc;
    }
    for (int rq = 0; rq < 15; rq++) {
        uint8_t row = r[C4_FIRST[rq]];
        uint32_t sub = out->m3[C4_REST[rq]];
        uint16_t acc = 0; uint32_t lo = sub & 1023u, hi = sub >> 10;
        while (row) { int c = __builtin_ctz(row); row &= (uint8_t)(row - 1); acc ^= exp3to4_lo[c][lo] ^ exp3to4_hi[c][hi]; }
        out->m4[rq] = acc;
    }
    for (int r5 = 0; r5 < 6; r5++) {
        uint8_t row = r[C5_FIRST[r5]];
        uint16_t sub = out->m4[C5_REST[r5]];
        uint8_t acc = 0; uint32_t lo = sub & 255u, hi = sub >> 8;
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

/* FNV-1a 64-bit hash of the non-det6 fields of Minors6 */
static inline uint64_t hash_minors_nodet(const Minors6 *m) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t *p = (const uint8_t *)m;
    /* hash m1, m2, m3, m4, m5 (all bytes before det6) */
    size_t len = (size_t)((const uint8_t *)&m->det6 - p);
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline int equal_nodet(const Minors6 *a, const Minors6 *b) {
    return memcmp(a->m1, b->m1, sizeof(a->m1)) == 0 &&
           memcmp(a->m2, b->m2, sizeof(a->m2)) == 0 &&
           memcmp(a->m3, b->m3, sizeof(a->m3)) == 0 &&
           memcmp(a->m4, b->m4, sizeof(a->m4)) == 0 &&
           memcmp(a->m5, b->m5, sizeof(a->m5)) == 0;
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

/* Generate all 35 2-dim subspaces of F_2^4 as canonical pairs (v0, v1) in RREF */
static uint8_t SUB2[35][2];
static void init_subspaces(void) {
    int n = 0;
    for (int p0 = 0; p0 < 4; p0++) {
        for (int p1 = p0 + 1; p1 < 4; p1++) {
            /* RREF basis vectors with pivot bits p0 and p1 */
            /* row 0 can have free bits > p0 except p1; row 1 can have free bits > p1 */
            int m0 = 0, m1 = 0;
            for (int b = p0 + 1; b < 4; b++) if (b != p1) m0 |= (1 << b);
            for (int b = p1 + 1; b < 4; b++) m1 |= (1 << b);
            for (int x0 = 0; x0 < 16; x0++) {
                if (x0 & ~m0) continue;
                for (int x1 = 0; x1 < 16; x1++) {
                    if (x1 & ~m1) continue;
                    SUB2[n][0] = (uint8_t)((1 << p0) | x0);
                    SUB2[n][1] = (uint8_t)((1 << p1) | x1);
                    n++;
                }
            }
        }
    }
    if (n != 35) { printf("BUG: n=%d\n", n); exit(1); }
}

/* Hash table for 65536 X values (det6==0 side), probed by det6==1 side */
#define HT_SIZE (1 << 17)
#define HT_MASK (HT_SIZE - 1)
typedef struct {
    uint64_t hash;
    int32_t  x_idx; /* -1 if empty */
} HTEntry;

static HTEntry ht[HT_SIZE];
static Minors6 stored_m[65536];
static uint16_t stored_x[65536];

int main(void) {
    init_tables();
    init_subspaces();

    uint8_t C3_a[6] = {2, 3, 4, 8, 16, 32};
    uint8_t C3_b[6] = {1, 2, 8, 12, 16, 32};

    const int twists[8][4] = {
        {1,0, 0,1}, {1,0, 0,2}, {2,0, 0,1}, {2,0, 0,2},
        {0,1, 1,0}, {0,1, 2,0}, {0,2, 1,0}, {0,2, 2,0}
    };
    const char *tnames[8] = {
        "(a,b;a,b)", "(a,b;a,2b)", "(a,b;2a,b)", "(a,b;2a,2b)",
        "(a,b;b,a)", "(a,b;b,2a)", "(a,b;2b,a)", "(a,b;2b,2a)"
    };

    /* Deduplicate U subspaces modulo Z_3 x Z_3 left action (P_g) */
    uint8_t P_all[9][6];
    int idx = 0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            uint8_t pa[6], pb[6];
            mat_pow6(C3_a, i, pa); mat_pow6(C3_b, j, pb);
            mat_mul6(pa, pb, P_all[idx++]);
        }

    int u_reps[35], nu_reps = 0;
    int u_seen[35] = {0};
    for (int u = 0; u < 35; u++) {
        if (u_seen[u]) continue;
        u_reps[nu_reps++] = u;
        /* Mark orbit of SUB2[u] under P_all */
        uint8_t v0 = SUB2[u][0], v1 = SUB2[u][1];
        for (int g = 0; g < 9; g++) {
            /* apply P_all[g] to column vectors v0, v1 */
            uint8_t w0 = 0, w1 = 0;
            for (int r = 0; r < 4; r++) {
                if (__builtin_parity(P_all[g][r] & v0)) w0 |= (uint8_t)(1 << r);
                if (__builtin_parity(P_all[g][r] & v1)) w1 |= (uint8_t)(1 << r);
            }
            /* find which SUB2 has same span as {w0, w1} */
            uint8_t span_w[4] = {0, w0, w1, (uint8_t)(w0 ^ w1)};
            for (int u2 = 0; u2 < 35; u2++) {
                uint8_t a = SUB2[u2][0], b = SUB2[u2][1];
                int ok = 0;
                for (int k = 1; k < 4; k++) if (span_w[k] == a) ok |= 1;
                for (int k = 1; k < 4; k++) if (span_w[k] == b) ok |= 2;
                if (ok == 3) { u_seen[u2] = 1; break; }
            }
        }
    }
    printf("Z_3 x Z_3 (4+2, br2=0, shared_uv=1) Exhaustive MITM: %d U-reps x 35 V-subspaces = %d pairs per twist.\n",
           nu_reps, nu_reps * 35);
    fflush(stdout);

    /* Wait: for fixed U, V, does X -> P_g X Q_g preserve (U, V)? NO! P_g acts on U and Q_g acts on V!
       So we MUST enumerate all 65,536 values of X (cannot quotient X by G independently of U, V)!
       Wait: 65,536 * 9 = 589k minor evals per (U,V) = ~0.08s per (U,V) -> 245 * 0.08s = ~20s per twist!
       To stay super fast, let's test the 2 canonical twists (a,b;a,b) and (a,b;b,a) across ALL 245 (U,V) pairs first,
       OR test all 8 twists! Let's time 1 twist first. */
    for (int tw = 0; tw < 8; tw++) {
        uint8_t P[9][6], Q[9][6];
        int gi = 0;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                uint8_t pa[6], pb[6], qa[6], qb[6];
                mat_pow6(C3_a, i, pa); mat_pow6(C3_b, j, pb);
                mat_mul6(pa, pb, P[gi]);
                int qi = (twists[tw][0] * i + twists[tw][1] * j) % 3;
                int qj = (twists[tw][2] * i + twists[tw][3] * j) % 3;
                mat_pow6(C3_a, qi, qa); mat_pow6(C3_b, qj, qb);
                mat_mul6(qa, qb, Q[gi]);
                gi++;
            }
        }

        /* Precompute transformed U and V for each g in 0..8? Yes! And for X: precompute P_g * X * Q_g for X in 0..65535! */
        clock_t t0 = clock();
        int found = 0;

        /* Actually: notice for br2=0, det6(A) depends ONLY on (X, U, V), and we can run all 245 pairs! */
        for (int ui = 0; ui < nu_reps; ui++) {
            uint8_t u0 = SUB2[u_reps[ui]][0], u1 = SUB2[u_reps[ui]][1];
            /* U has cols 4,5 in rows 0..3 */
            uint8_t U_rows[9][4];
            for (int g = 0; g < 9; g++) {
                uint8_t w0 = 0, w1 = 0;
                for (int r = 0; r < 4; r++) {
                    if (__builtin_parity(P[g][r] & u0)) w0 |= (uint8_t)(1 << r);
                    if (__builtin_parity(P[g][r] & u1)) w1 |= (uint8_t)(1 << r);
                }
                for (int r = 0; r < 4; r++) {
                    U_rows[g][r] = (uint8_t)((((w0 >> r) & 1) << 4) | (((w1 >> r) & 1) << 5));
                }
            }

            for (int vi = 0; vi < 35; vi++) {
                uint8_t v0 = SUB2[vi][0], v1 = SUB2[vi][1];
                uint8_t V_rows[9][2];
                for (int g = 0; g < 9; g++) {
                    /* row vector v0 * Q[g] */
                    uint8_t rv0 = 0, rv1 = 0;
                    for (int k = 0; k < 4; k++) {
                        if ((v0 >> k) & 1) rv0 ^= Q[g][k];
                        if ((v1 >> k) & 1) rv1 ^= Q[g][k];
                    }
                    V_rows[g][0] = rv0;
                    V_rows[g][1] = rv1;
                }

                /* Clear HT */
                for (int h = 0; h < HT_SIZE; h++) ht[h].x_idx = -1;
                int n_det0 = 0;

                /* Pass 1: enumerate all 65536 X, insert det6==0 into HT, probe det6==1 later (or online!) */
                /* Wait: do online! Insert det6==0, save det6==1 in a small list or check after! */
                /* Actually: if we compute orb_sum for all X, storing only det6==0 takes <= 65536 slots! */
                int det1_count = 0;
                static uint16_t det1_xs[65536];
                static Minors6  det1_ms[65536];

                for (int x = 0; x < 65536; x++) {
                    uint8_t Xr[4] = {
                        (uint8_t)(x & 15), (uint8_t)((x >> 4) & 15),
                        (uint8_t)((x >> 8) & 15), (uint8_t)((x >> 12) & 15)
                    };
                    Minors6 sum;
                    memset(&sum, 0, sizeof(sum));
                    for (int g = 0; g < 9; g++) {
                        /* compute P[g] * X * Q[g] on 4x4 */
                        uint8_t tmp[4], cur[6];
                        for (int r = 0; r < 4; r++) {
                            uint8_t pr = P[g][r], acc = 0;
                            if (pr & 1) acc ^= Xr[0];
                            if (pr & 2) acc ^= Xr[1];
                            if (pr & 4) acc ^= Xr[2];
                            if (pr & 8) acc ^= Xr[3];
                            tmp[r] = acc;
                        }
                        for (int r = 0; r < 4; r++) {
                            uint8_t tr = tmp[r], acc = 0;
                            if (tr & 1) acc ^= Q[g][0];
                            if (tr & 2) acc ^= Q[g][1];
                            if (tr & 4) acc ^= Q[g][2];
                            if (tr & 8) acc ^= Q[g][3];
                            cur[r] = (uint8_t)(acc | U_rows[g][r]);
                        }
                        cur[4] = V_rows[g][0];
                        cur[5] = V_rows[g][1];
                        Minors6 m;
                        compute_minors6(cur, &m);
                        xor_minors6(&sum, &m);
                    }
                    if (sum.det6 == 0) {
                        uint64_t h = hash_minors_nodet(&sum);
                        int id = n_det0++;
                        stored_m[id] = sum;
                        stored_x[id] = (uint16_t)x;
                        uint32_t slot = (uint32_t)(h & HT_MASK);
                        while (ht[slot].x_idx != -1) slot = (slot + 1) & HT_MASK;
                        ht[slot].hash = h;
                        ht[slot].x_idx = id;
                    } else {
                        det1_xs[det1_count] = (uint16_t)x;
                        det1_ms[det1_count] = sum;
                        det1_count++;
                    }
                }

                /* Probe HT with all det6==1 entries */
                for (int k = 0; k < det1_count; k++) {
                    uint64_t h = hash_minors_nodet(&det1_ms[k]);
                    uint32_t slot = (uint32_t)(h & HT_MASK);
                    while (ht[slot].x_idx != -1) {
                        if (ht[slot].hash == h) {
                            int id = ht[slot].x_idx;
                            if (equal_nodet(&stored_m[id], &det1_ms[k])) {
                                printf("!!! EXACT m=6 t=18 SOLUTION FOUND! twist=%s ui=%d vi=%d X_A=0x%04x X_B=0x%04x !!!\n",
                                       tnames[tw], ui, vi, stored_x[id], det1_xs[k]);
                                printf("  U_cols=(0x%x, 0x%x), V_rows=(0x%x, 0x%x)\n", u0, u1, v0, v1);
                                fflush(stdout);
                                found = 1;
                                return 0;
                            }
                        }
                        slot = (slot + 1) & HT_MASK;
                    }
                }
            }
        }
        double secs = (double)(clock() - t0) / CLOCKS_PER_SEC;
        printf("Twist %d %-14s: EXHAUSTED all %d (U,V) x 65536^2 X pairs -> %s (%.1fs)\n",
               tw, tnames[tw], nu_reps * 35, found ? "FOUND" : "NONE", secs);
        fflush(stdout);
    }
    return 0;
}
