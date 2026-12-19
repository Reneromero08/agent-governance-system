/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Breaking the br3=0 / Constant-Border Trap)
 * CORE_TARGET: Non-symmetric m=5, t=12 exact incremental-minor SA / Tabu / L(D) solver
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 * Compiles strictly with: gcc -std=c99 -O3 -Wall -Wextra -Werror attack3_m5_nonsym_sa_ld.c -o attack3_m5_nonsym_sa_ld -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define M_DIM 5
#define T_SIZE 12
#define N_MINORS 252

static const uint32_t S14_HEX[14] = {
    0x0110133U, 0x022700aU, 0x041b360U, 0x033797eU, 0x063c7eeU, 0x072ca5dU, 0x050b694U,
    0x0111df0U, 0x02274adU, 0x041a321U, 0x033611aU, 0x063d308U, 0x072c278U, 0x050ba16U
};

static uint8_t det2_lut[16];
static uint8_t det3_lut[512];
static uint8_t det4_lut[65536];
static uint8_t pop16_lut[65536];

static uint8_t comb_r[N_MINORS][5];
static uint8_t comb_c[N_MINORS][5];
static uint8_t comb_k[N_MINORS];

/* Precomputed 5-choose-k index tables */
static const uint8_t C5_1[5][1] = {{0},{1},{2},{3},{4}};
static const uint8_t C5_2[10][2] = {
    {0,1},{0,2},{0,3},{0,4},{1,2},{1,3},{1,4},{2,3},{2,4},{3,4}
};
static const uint8_t C5_3[10][3] = {
    {0,1,2},{0,1,3},{0,1,4},{0,2,3},{0,2,4},{0,3,4},{1,2,3},{1,2,4},{1,3,4},{2,3,4}
};
static const uint8_t C5_4[5][4] = {
    {0,1,2,3},{0,1,2,4},{0,1,3,4},{0,2,3,4},{1,2,3,4}
};

/* Row-extraction LUT: for each 5-bit row and each of the 10 2-col or 3-col or 5 4-col combos */
static uint8_t ext2[32][10];
static uint8_t ext3[32][10];
static uint8_t ext4[32][5];

static inline int pop64(uint64_t x) {
    return pop16_lut[x & 0xffffU]
         + pop16_lut[(x >> 16) & 0xffffU]
         + pop16_lut[(x >> 32) & 0xffffU]
         + pop16_lut[(x >> 48) & 0xffffU];
}

static uint8_t det_small_f2(uint8_t rows[5], int n) {
    uint8_t m[5];
    for (int i = 0; i < n; i++) m[i] = rows[i];
    for (int col = 0; col < n; col++) {
        uint8_t bit = (uint8_t)(1U << col);
        int piv = -1;
        for (int r = col; r < n; r++) {
            if (m[r] & bit) { piv = r; break; }
        }
        if (piv < 0) return 0;
        if (piv != col) { uint8_t t = m[col]; m[col] = m[piv]; m[piv] = t; }
        uint8_t pv = m[col];
        for (int r = col + 1; r < n; r++) {
            if (m[r] & bit) m[r] ^= pv;
        }
    }
    return 1;
}

static int rank5_f2(uint32_t x) {
    uint8_t m[5];
    for (int r = 0; r < 5; r++) m[r] = (uint8_t)((x >> (5 * r)) & 31U);
    int rk = 0;
    for (int col = 0; col < 5; col++) {
        uint8_t bit = (uint8_t)(1U << col);
        int piv = -1;
        for (int r = rk; r < 5; r++) {
            if (m[r] & bit) { piv = r; break; }
        }
        if (piv >= 0) {
            if (piv != rk) { uint8_t t = m[rk]; m[rk] = m[piv]; m[piv] = t; }
            uint8_t pv = m[rk];
            for (int r = rk + 1; r < 5; r++) {
                if (m[r] & bit) m[r] ^= pv;
            }
            rk++;
        }
    }
    return rk;
}

static void init_luts(void) {
    for (uint32_t i = 0; i < 65536U; i++) {
        uint32_t v = i;
        uint8_t c = 0;
        while (v) { v &= v - 1; c++; }
        pop16_lut[i] = c;
    }
    for (uint32_t m = 0; m < 16U; m++) {
        uint8_t rows[5] = {(uint8_t)(m & 3U), (uint8_t)((m >> 2) & 3U), 0, 0, 0};
        det2_lut[m] = det_small_f2(rows, 2);
    }
    for (uint32_t m = 0; m < 512U; m++) {
        uint8_t rows[5] = {
            (uint8_t)(m & 7U), (uint8_t)((m >> 3) & 7U), (uint8_t)((m >> 6) & 7U), 0, 0
        };
        det3_lut[m] = det_small_f2(rows, 3);
    }
    for (uint32_t m = 0; m < 65536U; m++) {
        uint8_t rows[5] = {
            (uint8_t)(m & 15U), (uint8_t)((m >> 4) & 15U),
            (uint8_t)((m >> 8) & 15U), (uint8_t)((m >> 12) & 15U), 0
        };
        det4_lut[m] = det_small_f2(rows, 4);
    }
    for (int row = 0; row < 32; row++) {
        for (int ci = 0; ci < 10; ci++) {
            uint8_t v2 = (uint8_t)(((row >> C5_2[ci][0]) & 1) | (((row >> C5_2[ci][1]) & 1) << 1));
            ext2[row][ci] = v2;
            uint8_t v3 = (uint8_t)(((row >> C5_3[ci][0]) & 1)
                                 | (((row >> C5_3[ci][1]) & 1) << 1)
                                 | (((row >> C5_3[ci][2]) & 1) << 2));
            ext3[row][ci] = v3;
        }
        for (int ci = 0; ci < 5; ci++) {
            uint8_t v4 = (uint8_t)(((row >> C5_4[ci][0]) & 1)
                                 | (((row >> C5_4[ci][1]) & 1) << 1)
                                 | (((row >> C5_4[ci][2]) & 1) << 2)
                                 | (((row >> C5_4[ci][3]) & 1) << 3));
            ext4[row][ci] = v4;
        }
    }

    int idx = 0;
    /* k = 0: bit 0 */
    comb_k[idx++] = 0;
    /* k = 1: bits 1..25 */
    for (int ri = 0; ri < 5; ri++)
        for (int ci = 0; ci < 5; ci++) {
            comb_k[idx] = 1; comb_r[idx][0] = C5_1[ri][0]; comb_c[idx][0] = C5_1[ci][0]; idx++;
        }
    /* k = 2: bits 26..125 */
    for (int ri = 0; ri < 10; ri++)
        for (int ci = 0; ci < 10; ci++) {
            comb_k[idx] = 2;
            comb_r[idx][0] = C5_2[ri][0]; comb_r[idx][1] = C5_2[ri][1];
            comb_c[idx][0] = C5_2[ci][0]; comb_c[idx][1] = C5_2[ci][1];
            idx++;
        }
    /* k = 3: bits 126..225 */
    for (int ri = 0; ri < 10; ri++)
        for (int ci = 0; ci < 10; ci++) {
            comb_k[idx] = 3;
            for (int t = 0; t < 3; t++) { comb_r[idx][t] = C5_3[ri][t]; comb_c[idx][t] = C5_3[ci][t]; }
            idx++;
        }
    /* k = 4: bits 226..250 */
    for (int ri = 0; ri < 5; ri++)
        for (int ci = 0; ci < 5; ci++) {
            comb_k[idx] = 4;
            for (int t = 0; t < 4; t++) { comb_r[idx][t] = C5_4[ri][t]; comb_c[idx][t] = C5_4[ci][t]; }
            idx++;
        }
    /* k = 5: bit 251 */
    comb_k[idx++] = 5;
}

/* Compute all 252 minor bits of a 5x5 F_2 matrix into sig[4] */
static void compute_sig(uint32_t x, uint64_t sig[4]) {
    uint8_t r[5];
    r[0] = (uint8_t)(x & 31U);
    r[1] = (uint8_t)((x >> 5) & 31U);
    r[2] = (uint8_t)((x >> 10) & 31U);
    r[3] = (uint8_t)((x >> 15) & 31U);
    r[4] = (uint8_t)((x >> 20) & 31U);

    uint64_t w0 = 1ULL; /* bit 0 = k=0 minor = 1 */
    /* k = 1: bits 1..25 directly equal x << 1 */
    w0 |= ((uint64_t)x << 1);

    uint64_t w1 = 0, w2 = 0, w3 = 0;
    int bit = 26;

    /* k = 2: 100 minors (bits 26..125) */
    for (int ri = 0; ri < 10; ri++) {
        uint8_t a = r[C5_2[ri][0]];
        uint8_t b = r[C5_2[ri][1]];
        const uint8_t *ea = ext2[a];
        const uint8_t *eb = ext2[b];
        for (int ci = 0; ci < 10; ci++) {
            uint8_t d = det2_lut[ea[ci] | (eb[ci] << 2)];
            if (d) {
                if (bit < 64) w0 |= (1ULL << bit);
                else w1 |= (1ULL << (bit - 64));
            }
            bit++;
        }
    }

    /* k = 3: 100 minors (bits 126..225) */
    for (int ri = 0; ri < 10; ri++) {
        const uint8_t *ea = ext3[r[C5_3[ri][0]]];
        const uint8_t *eb = ext3[r[C5_3[ri][1]]];
        const uint8_t *ec = ext3[r[C5_3[ri][2]]];
        for (int ci = 0; ci < 10; ci++) {
            uint32_t m = (uint32_t)ea[ci] | ((uint32_t)eb[ci] << 3) | ((uint32_t)ec[ci] << 6);
            if (det3_lut[m]) {
                if (bit < 128) w1 |= (1ULL << (bit - 64));
                else if (bit < 192) w2 |= (1ULL << (bit - 128));
                else w3 |= (1ULL << (bit - 192));
            }
            bit++;
        }
    }

    /* k = 4: 25 minors (bits 226..250) */
    uint8_t d4_row0[5] = {0, 0, 0, 0, 0};
    for (int ri = 0; ri < 5; ri++) {
        const uint8_t *ea = ext4[r[C5_4[ri][0]]];
        const uint8_t *eb = ext4[r[C5_4[ri][1]]];
        const uint8_t *ec = ext4[r[C5_4[ri][2]]];
        const uint8_t *ed = ext4[r[C5_4[ri][3]]];
        for (int ci = 0; ci < 5; ci++) {
            uint32_t m = (uint32_t)ea[ci]
                       | ((uint32_t)eb[ci] << 4)
                       | ((uint32_t)ec[ci] << 8)
                       | ((uint32_t)ed[ci] << 12);
            uint8_t d = det4_lut[m];
            if (ri == 4) d4_row0[ci] = d; /* rows {1,2,3,4} */
            if (d) w3 |= (1ULL << (bit - 192));
            bit++;
        }
    }

    /* k = 5: bit 251 (cofactor expansion along row 0; C5_4[ci] omits col 4-ci) */
    /* Wait: C5_4[0]={0,1,2,3} omits col 4; C5_4[1]={0,1,2,4} omits col 3;
       C5_4[2]={0,1,3,4} omits col 2; C5_4[3]={0,2,3,4} omits col 1; C5_4[4]={1,2,3,4} omits col 0 */
    uint8_t d5 = (uint8_t)((((r[0] >> 4) & 1) & d4_row0[0])
                         ^ (((r[0] >> 3) & 1) & d4_row0[1])
                         ^ (((r[0] >> 2) & 1) & d4_row0[2])
                         ^ (((r[0] >> 1) & 1) & d4_row0[3])
                         ^ (((r[0] >> 0) & 1) & d4_row0[4]));
    if (d5) w3 |= (1ULL << (251 - 192));

    sig[0] = w0;
    sig[1] = w1;
    sig[2] = w2;
    sig[3] = w3;
}

static inline uint8_t det5_fast(uint32_t x) {
    uint8_t r0 = (uint8_t)(x & 31U);
    if (!r0) return 0;
    const uint8_t *ea = ext4[(x >> 5) & 31U];
    const uint8_t *eb = ext4[(x >> 10) & 31U];
    const uint8_t *ec = ext4[(x >> 15) & 31U];
    const uint8_t *ed = ext4[(x >> 20) & 31U];
    uint8_t d5 = 0;
    for (int ci = 0; ci < 5; ci++) {
        if ((r0 >> (4 - ci)) & 1) {
            uint32_t m = (uint32_t)ea[ci] | ((uint32_t)eb[ci] << 4)
                       | ((uint32_t)ec[ci] << 8) | ((uint32_t)ed[ci] << 12);
            d5 ^= det4_lut[m];
        }
    }
    return d5;
}

/* Exhaustive 2^25 verification if a 0/252 witness is ever found */
static int verify_exhaustive_m5(const uint32_t S[T_SIZE]) {
    for (int i = 0; i < T_SIZE; i++)
        for (int j = i + 1; j < T_SIZE; j++)
            if (S[i] == S[j]) return -1;
    uint64_t bad = 0;
    for (uint32_t B = 0; B < (1U << 25); B++) {
        uint8_t s = 0;
        for (int i = 0; i < T_SIZE; i++) s ^= det5_fast(S[i] ^ B);
        if (s != 1) { bad++; if (bad > 10) break; }
    }
    return (int)bad;
}

/* Fast xorshift64* PRNG */
static uint64_t rng_state = 0x20261217deadbeefULL;
static inline uint64_t xrand64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 2685821657736338717ULL;
}
static inline uint32_t xrand25(void) {
    return (uint32_t)(xrand64() & 0x1ffffffU);
}
static inline double xrand01(void) {
    return (double)(xrand64() >> 11) * (1.0 / 9007199254740992.0);
}

static inline int is_dup(const uint32_t S[T_SIZE], int skip, uint32_t cand) {
    for (int i = 0; i < T_SIZE; i++) {
        if (i != skip && S[i] == cand) return 1;
    }
    return 0;
}

static inline int viol_count(const uint64_t V[4]) {
    return pop64(V[0]) + pop64(V[1]) + pop64(V[2]) + pop64(V[3]);
}

/* Target vector: bit 251 = 1, all other 251 bits = 0 */
static const uint64_t TARGET_V[4] = {0ULL, 0ULL, 0ULL, 1ULL << (251 - 192)};

typedef struct {
    int best_viol;
    uint32_t best_S[T_SIZE];
    uint64_t evals;
    int witnesses;
} RunStats;

/* Run SA + Tabu + L(D) perturbation from an initial 12-matrix set */
static void run_sa_restart(const uint32_t init_S[T_SIZE], int steps, double T_start, double T_end,
                           int use_ld_moves, RunStats *st) {
    uint32_t S[T_SIZE];
    uint64_t sigs[T_SIZE][4];
    uint64_t V[4] = {TARGET_V[0], TARGET_V[1], TARGET_V[2], TARGET_V[3]};
    for (int i = 0; i < T_SIZE; i++) {
        S[i] = init_S[i];
        compute_sig(S[i], sigs[i]);
        for (int w = 0; w < 4; w++) V[w] ^= sigs[i][w];
    }
    int cur = viol_count(V);
    if (cur < st->best_viol) {
        st->best_viol = cur;
        memcpy(st->best_S, S, sizeof(S));
    }

    int local_best = cur;
    int stag = 0;
    double ratio = pow(T_end / T_start, 1.0 / (double)steps);
    double temp = T_start;

    for (int step = 0; step < steps; step++) {
        int idx = (int)(xrand64() % T_SIZE);
        uint32_t old_m = S[idx];
        uint32_t cand = old_m;
        uint64_t r = xrand64();
        int mv = (int)(r % 100);

        if (mv < 55) {
            /* Single-entry bit flip */
            int b = (int)((r >> 8) % 25);
            cand = old_m ^ (1U << b);
        } else if (mv < 75) {
            /* Two-entry bit flip */
            int b1 = (int)((r >> 8) % 25);
            int b2 = (int)((r >> 16) % 25);
            cand = old_m ^ (1U << b1) ^ (1U << b2);
        } else if (mv < 88) {
            /* Row or column XOR flip (rank-1 perturbation) */
            if ((r >> 8) & 1) {
                int row = (int)((r >> 9) % 5);
                uint32_t pat = (uint32_t)(((r >> 14) % 31) + 1);
                cand = old_m ^ (pat << (5 * row));
            } else {
                int col = (int)((r >> 9) % 5);
                uint32_t pat = (uint32_t)(((r >> 14) % 31) + 1);
                uint32_t mask = 0;
                for (int rr = 0; rr < 5; rr++) if ((pat >> rr) & 1) mask |= (1U << (5 * rr + col));
                cand = old_m ^ mask;
            }
        } else if (use_ld_moves && mv < 97) {
            /* L(D) move: perturb by a rank >= 3 matrix or replace with rank-3-diff partner of another S[j] */
            int j = (int)((r >> 8) % T_SIZE);
            uint32_t diff = xrand25();
            if (rank5_f2(diff) >= 3) {
                cand = S[j] ^ diff;
            } else {
                cand = old_m ^ (1U << ((r >> 16) % 25));
            }
        } else {
            /* Full random matrix swap */
            cand = xrand25();
        }

        if (cand == old_m || is_dup(S, idx, cand)) {
            temp *= ratio;
            continue;
        }

        uint64_t nsig[4];
        compute_sig(cand, nsig);
        st->evals++;

        uint64_t nV[4];
        for (int w = 0; w < 4; w++) nV[w] = V[w] ^ sigs[idx][w] ^ nsig[w];
        int nv = viol_count(nV);
        int delta = nv - cur;

        if (delta <= 0 || xrand01() < exp(-(double)delta / temp)) {
            S[idx] = cand;
            memcpy(sigs[idx], nsig, sizeof(nsig));
            memcpy(V, nV, sizeof(nV));
            cur = nv;
            if (cur < local_best) {
                local_best = cur;
                stag = 0;
            }
            if (cur < st->best_viol) {
                st->best_viol = cur;
                memcpy(st->best_S, S, sizeof(S));
                if (cur == 0) {
                    st->witnesses++;
                    printf("\n*** [ATTACK 3 EXACT 0/252 m=5, t=12 WITNESS FOUND!!] ***\n");
                    for (int i = 0; i < T_SIZE; i++) {
                        printf("  0x%07x%s", S[i], (i % 4 == 3) ? "\n" : "");
                    }
                    int bad = verify_exhaustive_m5(S);
                    printf("  EXHAUSTIVE 2^25 CHECK: bad=%d\n", bad);
                    fflush(stdout);
                    return;
                }
            }
        } else {
            stag++;
        }

        /* Steepest-descent polish on promising basins (cur <= 22) */
        if (cur <= 22 && stag == 2500) {
            int improved = 1;
            while (improved) {
                improved = 0;
                int best_d = 0, best_i = -1;
                uint32_t best_c = 0;
                uint64_t best_nsig[4] = {0, 0, 0, 0};
                for (int i = 0; i < T_SIZE; i++) {
                    for (int b = 0; b < 25; b++) {
                        uint32_t c2 = S[i] ^ (1U << b);
                        if (is_dup(S, i, c2)) continue;
                        uint64_t ts[4];
                        compute_sig(c2, ts);
                        st->evals++;
                        uint64_t tV[4];
                        for (int w = 0; w < 4; w++) tV[w] = V[w] ^ sigs[i][w] ^ ts[w];
                        int tv = viol_count(tV);
                        if (tv - cur < best_d) {
                            best_d = tv - cur;
                            best_i = i;
                            best_c = c2;
                            memcpy(best_nsig, ts, sizeof(ts));
                        }
                    }
                }
                if (best_i >= 0) {
                    for (int w = 0; w < 4; w++) V[w] ^= sigs[best_i][w] ^ best_nsig[w];
                    S[best_i] = best_c;
                    memcpy(sigs[best_i], best_nsig, sizeof(best_nsig));
                    cur += best_d;
                    improved = 1;
                    if (cur < st->best_viol) {
                        st->best_viol = cur;
                        memcpy(st->best_S, S, sizeof(S));
                        if (cur == 0) {
                            st->witnesses++;
                            printf("\n*** [ATTACK 3 EXACT 0/252 m=5, t=12 WITNESS FOUND!!] ***\n");
                            for (int i = 0; i < T_SIZE; i++)
                                printf("  0x%07x%s", S[i], (i % 4 == 3) ? "\n" : "");
                            int bad = verify_exhaustive_m5(S);
                            printf("  EXHAUSTIVE 2^25 CHECK: bad=%d\n", bad);
                            fflush(stdout);
                            return;
                        }
                    }
                }
            }
            stag = 0;
        }
        temp *= ratio;
    }
}

int main(void) {
    init_luts();
    /* Self-check S14_HEX gives 0/252 violations */
    uint64_t chk[4] = {TARGET_V[0], TARGET_V[1], TARGET_V[2], TARGET_V[3]};
    for (int i = 0; i < 14; i++) {
        uint64_t s[4];
        compute_sig(S14_HEX[i], s);
        for (int w = 0; w < 4; w++) chk[w] ^= s[w];
    }
    int v14 = viol_count(chk);
    printf("=== Attack 3: Non-Symmetric m=5, t=12 Exact Incremental-Minor SA / L(D) Search ===\n");
    printf("[Self-Check] S14_HEX 252-minor violations: %d (expected 0)\n", v14);
    if (v14 != 0) {
        fprintf(stderr, "FATAL: S14_HEX self-check failed!\n");
        return 1;
    }

    /* Regime A: All C(14,2) = 91 subsets of S14 minus 2 matrices */
    clock_t t0 = clock();
    RunStats stA;
    stA.best_viol = 999; stA.evals = 0; stA.witnesses = 0;
    int sub_idx = 0;
    for (int a = 0; a < 14; a++) {
        for (int b = a + 1; b < 14; b++) {
            uint32_t init_S[T_SIZE];
            int p = 0;
            for (int k = 0; k < 14; k++) if (k != a && k != b) init_S[p++] = S14_HEX[k];
            run_sa_restart(init_S, 120000, 3.5, 0.08, 1, &stA);
            sub_idx++;
            if (stA.witnesses > 0) break;
        }
        if (stA.witnesses > 0) break;
    }
    double dtA = (double)(clock() - t0) / CLOCKS_PER_SEC;
    printf("[Regime A: S14-minus-2 (91 subsets)] evals=%llu min_viol=%d/252 exact=%d | %.2fs\n",
           (unsigned long long)stA.evals, stA.best_viol, stA.witnesses, dtA);
    fflush(stdout);

    /* Regime B: Rank-3-diff paired initializations (80 restarts) */
    clock_t t1 = clock();
    RunStats stB;
    stB.best_viol = 999; stB.evals = 0; stB.witnesses = 0;
    for (int r = 0; r < 80; r++) {
        uint32_t init_S[T_SIZE];
        int cnt = 0;
        while (cnt < T_SIZE) {
            uint32_t cand = xrand25();
            int ok = 1;
            for (int j = 0; j < cnt; j++) {
                if (rank5_f2(cand ^ init_S[j]) < 3) { ok = 0; break; }
            }
            if (ok) init_S[cnt++] = cand;
        }
        run_sa_restart(init_S, 160000, 4.0, 0.08, 1, &stB);
        if (stB.witnesses > 0) break;
    }
    double dtB = (double)(clock() - t1) / CLOCKS_PER_SEC;
    printf("[Regime B: Rank-3-diff L(D) (80 restarts)] evals=%llu min_viol=%d/252 exact=%d | %.2fs\n",
           (unsigned long long)stB.evals, stB.best_viol, stB.witnesses, dtB);
    fflush(stdout);

    /* Regime C: General unconstrained random initializations (80 restarts) */
    clock_t t2 = clock();
    RunStats stC;
    stC.best_viol = 999; stC.evals = 0; stC.witnesses = 0;
    for (int r = 0; r < 80; r++) {
        uint32_t init_S[T_SIZE];
        int cnt = 0;
        while (cnt < T_SIZE) {
            uint32_t cand = xrand25();
            int dup = 0;
            for (int j = 0; j < cnt; j++) if (init_S[j] == cand) { dup = 1; break; }
            if (!dup) init_S[cnt++] = cand;
        }
        run_sa_restart(init_S, 160000, 4.5, 0.08, 0, &stC);
        if (stC.witnesses > 0) break;
    }
    double dtC = (double)(clock() - t2) / CLOCKS_PER_SEC;
    printf("[Regime C: General Random (80 restarts)] evals=%llu min_viol=%d/252 exact=%d | %.2fs\n",
           (unsigned long long)stC.evals, stC.best_viol, stC.witnesses, dtC);

    int global_min = stA.best_viol;
    if (stB.best_viol < global_min) global_min = stB.best_viol;
    if (stC.best_viol < global_min) global_min = stC.best_viol;
    printf("=== Attack 3 Complete: total_evals=%llu global_min_viol=%d/252 ===\n",
           (unsigned long long)(stA.evals + stB.evals + stC.evals), global_min);
    return 0;
}
