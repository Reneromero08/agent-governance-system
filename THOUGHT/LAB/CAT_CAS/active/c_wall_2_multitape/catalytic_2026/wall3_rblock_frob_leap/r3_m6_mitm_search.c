/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (r-Block Frobenius-Schur Breakthrough)
 * CORE_TARGET: Direct C99 MITM and low-weight search over M_3(F_4) F_4*-orbits at k=2 (m=6, targeting t <= 18 or 16)
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* F_4 = {0, 1, 2=w, 3=w^2}, addition is XOR */
static const uint8_t F4_MUL[4][4] = {
    {0, 0, 0, 0},
    {0, 1, 2, 3},
    {0, 2, 3, 1},
    {0, 3, 1, 2}
};
static const uint8_t F4_SQ[4] = {0, 1, 3, 2};
static const uint8_t F4_POW[3] = {1, 2, 3};


static int minor_I[20], minor_J[20];

static void init_minors3(void) {
    int idx = 0;
    for (int sz = 0; sz <= 3; sz++) {
        for (int rm = 0; rm < 8; rm++) {
            if (__builtin_popcount((unsigned)rm) != sz) continue;
            for (int cm = 0; cm < 8; cm++) {
                if (__builtin_popcount((unsigned)cm) != sz) continue;
                minor_I[idx] = rm;
                minor_J[idx] = cm;
                idx++;
            }
        }
    }
}

static uint8_t det_f4_sub(const uint8_t M[3][3], int rm, int cm) {
    int r[3], c[3], n = 0;
    for (int i = 0; i < 3; i++) if ((rm >> i) & 1) r[n++] = i;
    int nc = 0;
    for (int i = 0; i < 3; i++) if ((cm >> i) & 1) c[nc++] = i;
    if (n == 0) return 1;
    if (n == 1) return M[r[0]][c[0]];
    if (n == 2) {
        return (uint8_t)(F4_MUL[M[r[0]][c[0]]][M[r[1]][c[1]]] ^
                         F4_MUL[M[r[0]][c[1]]][M[r[1]][c[0]]]);
    }
    uint8_t a00 = M[0][0], a01 = M[0][1], a02 = M[0][2];
    uint8_t a10 = M[1][0], a11 = M[1][1], a12 = M[1][2];
    uint8_t a20 = M[2][0], a21 = M[2][1], a22 = M[2][2];
    uint8_t t0 = F4_MUL[a00][F4_MUL[a11][a22] ^ F4_MUL[a12][a21]];
    uint8_t t1 = F4_MUL[a01][F4_MUL[a10][a22] ^ F4_MUL[a12][a20]];
    uint8_t t2 = F4_MUL[a02][F4_MUL[a10][a21] ^ F4_MUL[a11][a20]];
    return (uint8_t)(t0 ^ t1 ^ t2);
}

static uint64_t rng_st = 0x20261217deadbeefULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_st = x;
    return x;
}

typedef struct {
    uint64_t w[5]; /* up to 320 bits (enough for 2 * 160 F_2 coords) */
} Vec320;

static int v320_pop(const Vec320 *v) {
    return __builtin_popcountll(v->w[0]) + __builtin_popcountll(v->w[1]) +
           __builtin_popcountll(v->w[2]) + __builtin_popcountll(v->w[3]) +
           __builtin_popcountll(v->w[4]);
}

typedef struct {
    uint32_t code; /* 18-bit code of representative M in M_3(F_4) */
    uint8_t size;  /* 1 or 3 */
    Vec320 vec;
} OrbitItem;

static OrbitItem *orb3_list = NULL;
static int n_orb3 = 0;
static OrbitItem orb1_list[128];
static int n_orb1 = 0;

static void decode_m3f4(uint32_t code, uint8_t M[3][3]) {
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            M[r][c] = (uint8_t)((code >> (2 * (3 * r + c))) & 3u);
        }
    }
}

static uint32_t encode_m3f4(const uint8_t M[3][3]) {
    uint32_t code = 0;
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            code |= ((uint32_t)M[r][c]) << (2 * (3 * r + c));
        }
    }
    return code;
}

static void run_orbit_search(const int a[3], const int b[3], const char *label) {
    int w[20];
    for (int i = 0; i < 20; i++) {
        int val = 0;
        for (int u = 0; u < 3; u++) {
            if ((minor_I[i] >> u) & 1) val += a[u];
            if ((minor_J[i] >> u) & 1) val += b[u];
        }
        w[i] = val % 3;
    }

    /* Zero-sum pairs (m0, m1) with w[m0] + 2*w[m1] == 0 mod 3.
       Note: (m0, m1) and (m1, m0) are Frobenius conjugates:
       if m0 == m1, value is in F_2 (1 bit); if m0 < m1, value is in F_4 (2 bits)! */
    int zs_m0[200], zs_m1[200], zs_bits[200], n_zs = 0, total_bits = 0;
    int target_bit = -1;
    for (int m0 = 0; m0 < 20; m0++) {
        for (int m1 = m0; m1 < 20; m1++) {
            if ((w[m0] + 2 * w[m1]) % 3 == 0) {
                zs_m0[n_zs] = m0;
                zs_m1[n_zs] = m1;
                zs_bits[n_zs] = total_bits;
                if (m0 == 19 && m1 == 19) target_bit = total_bits;
                total_bits += (m0 == m1) ? 1 : 2;
                n_zs++;
            }
        }
    }
    if (total_bits > 320 || target_bit < 0) {
        printf("%s: total_bits=%d target_bit=%d (skipping)\n", label, total_bits, target_bit);
        return;
    }

    static uint8_t seen[262144];
    memset(seen, 0, sizeof(seen));
    n_orb3 = 0;
    n_orb1 = 0;

    for (uint32_t code = 0; code < 262144; code++) {
        if (seen[code]) continue;
        uint8_t M[3][3];
        decode_m3f4(code, M);
        uint32_t members[3];
        int sz = 0;
        for (int e = 0; e < 3; e++) {
            uint8_t Me[3][3];
            for (int r = 0; r < 3; r++) {
                uint8_t ar = F4_POW[(a[r] * e) % 3];
                for (int c = 0; c < 3; c++) {
                    uint8_t bc = F4_POW[(b[c] * e) % 3];
                    Me[r][c] = F4_MUL[ar][F4_MUL[M[r][c]][bc]];
                }
            }
            uint32_t ec = encode_m3f4(Me);
            int dup = 0;
            for (int j = 0; j < sz; j++) if (members[j] == ec) dup = 1;
            if (!dup) {
                members[sz++] = ec;
                seen[ec] = 1;
            }
        }
        /* Compute orbit vector: since L(z) M R(z) multiplies minor m by z^{w[m]},
           summing over z in F_4* multiplies any zero-sum pair by 3 == 1 mod 2!
           So for size-3 orbit, the sum over the 3 members equals the single-matrix value at zero-sum pairs!
           For size-1 orbit, the single matrix ALSO gives the single-matrix value at zero-sum pairs! */
        uint8_t mv[20];
        for (int i = 0; i < 20; i++) mv[i] = det_f4_sub(M, minor_I[i], minor_J[i]);
        Vec320 v;
        memset(&v, 0, sizeof(v));
        for (int z = 0; z < n_zs; z++) {
            int m0 = zs_m0[z], m1 = zs_m1[z];
            uint8_t prod = F4_MUL[mv[m0]][F4_SQ[mv[m1]]];
            int bp = zs_bits[z];
            if (m0 == m1) {
                /* prod in {0, 1} */
                if (prod & 1u) v.w[bp >> 6] |= (1ULL << (bp & 63));
            } else {
                if (prod & 1u) v.w[bp >> 6] |= (1ULL << (bp & 63));
                if (prod & 2u) v.w[(bp + 1) >> 6] |= (1ULL << ((bp + 1) & 63));
            }
        }
        if (sz == 1) {
            if (n_orb1 < 128) {
                orb1_list[n_orb1].code = code;
                orb1_list[n_orb1].size = 1;
                orb1_list[n_orb1].vec = v;
                n_orb1++;
            }
        } else {
            orb3_list[n_orb3].code = code;
            orb3_list[n_orb3].size = 3;
            orb3_list[n_orb3].vec = v;
            n_orb3++;
        }
    }

    Vec320 target;
    memset(&target, 0, sizeof(target));
    target.w[target_bit >> 6] |= (1ULL << (target_bit & 63));

    printf("[%s] total_bits=%d, n_orb3=%d, n_orb1=%d\n", label, total_bits, n_orb3, n_orb1);

    /* Fast SA search for K3 orbits of size 3 + K1 orbits of size 1, targeting t = 3*K3 + K1 in {16, 18}! */
    int configs[4][2] = { {6, 0}, {5, 1}, {5, 3}, {4, 4} };
    for (int ci = 0; ci < 4; ci++) {
        int k3 = configs[ci][0];
        int k1 = configs[ci][1];
        if (k1 > n_orb1) continue;
        int t_tot = 3 * k3 + k1;
        int best_dist = 999;
        int best_sel3[8], best_sel1[8];

        int n_restarts = 16;
        int n_steps = 80000;
        for (int rs = 0; rs < n_restarts; rs++) {
            int sel3[8], sel1[8];
            Vec320 cur = target;
            for (int i = 0; i < k3; i++) {
                int cand, dup;
                do {
                    cand = (int)(xorshift64() % (uint64_t)n_orb3);
                    dup = 0;
                    for (int j = 0; j < i; j++) if (sel3[j] == cand) dup = 1;
                } while (dup);
                sel3[i] = cand;
                for (int wj = 0; wj < 5; wj++) cur.w[wj] ^= orb3_list[sel3[i]].vec.w[wj];
            }
            for (int i = 0; i < k1; i++) {
                int cand, dup;
                do {
                    cand = (int)(xorshift64() % (uint64_t)n_orb1);
                    dup = 0;
                    for (int j = 0; j < i; j++) if (sel1[j] == cand) dup = 1;
                } while (dup);
                sel1[i] = cand;
                for (int wj = 0; wj < 5; wj++) cur.w[wj] ^= orb1_list[sel1[i]].vec.w[wj];
            }
            int d = v320_pop(&cur);
            if (d < best_dist) {
                best_dist = d;
                memcpy(best_sel3, sel3, sizeof(sel3));
                memcpy(best_sel1, sel1, sizeof(sel1));
            }
            for (int st = 0; st < n_steps && best_dist > 0; st++) {
                int do1 = (k1 > 0) && ((xorshift64() & 7u) == 0);
                if (!do1) {
                    int pos = (int)(xorshift64() % (uint64_t)k3);
                    int old_id = sel3[pos];
                    int new_id = (int)(xorshift64() % (uint64_t)n_orb3);
                    int dup = 0;
                    for (int j = 0; j < k3; j++) if (sel3[j] == new_id) dup = 1;
                    if (dup) continue;
                    Vec320 nxt;
                    for (int wj = 0; wj < 5; wj++) {
                        nxt.w[wj] = cur.w[wj] ^ orb3_list[old_id].vec.w[wj] ^ orb3_list[new_id].vec.w[wj];
                    }
                    int nd = v320_pop(&nxt);
                    int accept = (nd <= d);
                    if (!accept && nd <= d + 2 && (xorshift64() % 100u) < (uint64_t)(12 - (10 * st) / n_steps)) {
                        accept = 1;
                    }
                    if (accept) {
                        sel3[pos] = new_id;
                        cur = nxt;
                        d = nd;
                        if (d < best_dist) {
                            best_dist = d;
                            memcpy(best_sel3, sel3, sizeof(sel3));
                            memcpy(best_sel1, sel1, sizeof(sel1));
                        }
                    }
                } else {
                    int pos = (int)(xorshift64() % (uint64_t)k1);
                    int old_id = sel1[pos];
                    int new_id = (int)(xorshift64() % (uint64_t)n_orb1);
                    int dup = 0;
                    for (int j = 0; j < k1; j++) if (sel1[j] == new_id) dup = 1;
                    if (dup) continue;
                    Vec320 nxt;
                    for (int wj = 0; wj < 5; wj++) {
                        nxt.w[wj] = cur.w[wj] ^ orb1_list[old_id].vec.w[wj] ^ orb1_list[new_id].vec.w[wj];
                    }
                    int nd = v320_pop(&nxt);
                    if (nd <= d) {
                        sel1[pos] = new_id;
                        cur = nxt;
                        d = nd;
                        if (d < best_dist) {
                            best_dist = d;
                            memcpy(best_sel3, sel3, sizeof(sel3));
                            memcpy(best_sel1, sel1, sizeof(sel1));
                        }
                    }
                }
            }
            if (best_dist == 0) break;
        }
        printf("  config (k3=%d, k1=%d => t=%d): best_dist=%d/%d%s\n",
               k3, k1, t_tot, best_dist, total_bits, (best_dist == 0) ? " *** EXACT HIT! ***" : "");
        if (best_dist == 0) {
            printf("    orb3 codes:");
            for (int i = 0; i < k3; i++) printf(" 0x%05x", orb3_list[best_sel3[i]].code);
            printf("\n    orb1 codes:");
            for (int i = 0; i < k1; i++) printf(" 0x%05x", orb1_list[best_sel1[i]].code);
            printf("\n");
        }
        fflush(stdout);
    }
}

int main(void) {
    init_minors3();
    orb3_list = (OrbitItem *)malloc(sizeof(OrbitItem) * 90000);
    if (!orb3_list) return 1;

    int a1[3] = {1, 1, 0}, b1[3] = {1, 1, 0};
    int a2[3] = {1, 1, 0}, b2[3] = {1, 2, 0};
    int a3[3] = {1, 1, 1}, b3[3] = {1, 1, 1};
    int a4[3] = {1, 0, 0}, b4[3] = {1, 0, 0};

    run_orbit_search(a1, b1, "a=(1,1,0) b=(1,1,0)");
    run_orbit_search(a2, b2, "a=(1,1,0) b=(1,2,0)");
    run_orbit_search(a3, b3, "a=(1,1,1) b=(1,1,1)");
    run_orbit_search(a4, b4, "a=(1,0,0) b=(1,0,0)");

    free(orb3_list);
    return 0;
}
