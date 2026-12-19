#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

typedef struct {
    uint64_t m2; /* 36 bits */
    uint32_t m3; /* 16 bits */
    uint8_t  m4; /*  1 bit  */
} Plucker4;

static Plucker4 plucker[65536];

static uint8_t det2(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return (uint8_t)((a & d) ^ (b & c));
}

static uint8_t det3(uint16_t mat, int r0, int r1, int r2, int c0, int c1, int c2) {
    uint8_t m[3][3];
    int rs[3] = {r0, r1, r2};
    int cs[3] = {c0, c1, c2};
    for (int i = 0; i < 3; i++) {
        uint8_t row = (uint8_t)((mat >> (4 * rs[i])) & 0xF);
        for (int j = 0; j < 3; j++) m[i][j] = (row >> cs[j]) & 1;
    }
    return (uint8_t)(
        (m[0][0] & det2(m[1][1], m[1][2], m[2][1], m[2][2])) ^
        (m[0][1] & det2(m[1][0], m[1][2], m[2][0], m[2][2])) ^
        (m[0][2] & det2(m[1][0], m[1][1], m[2][0], m[2][1]))
    );
}

static uint8_t det4(uint16_t mat) {
    uint8_t r[4];
    for (int i = 0; i < 4; i++) r[i] = (uint8_t)((mat >> (4 * i)) & 0xF);
    for (int col = 0; col < 4; col++) {
        uint8_t bit = (uint8_t)(1u << col);
        int piv = -1;
        for (int i = col; i < 4; i++) if (r[i] & bit) { piv = i; break; }
        if (piv == -1) return 0;
        if (piv != col) { uint8_t tmp = r[col]; r[col] = r[piv]; r[piv] = tmp; }
        for (int i = col + 1; i < 4; i++) if (r[i] & bit) r[i] ^= r[col];
    }
    return 1;
}

static void init_plucker(void) {
    for (uint32_t x = 0; x < 65536; x++) {
        uint16_t mat = (uint16_t)x;
        uint64_t m2 = 0;
        int idx = 0;
        for (int r0 = 0; r0 < 4; r0++) {
            uint8_t row0 = (uint8_t)((mat >> (4 * r0)) & 0xF);
            for (int r1 = r0 + 1; r1 < 4; r1++) {
                uint8_t row1 = (uint8_t)((mat >> (4 * r1)) & 0xF);
                for (int c0 = 0; c0 < 4; c0++) {
                    for (int c1 = c0 + 1; c1 < 4; c1++) {
                        if (det2((row0 >> c0) & 1, (row0 >> c1) & 1,
                                 (row1 >> c0) & 1, (row1 >> c1) & 1))
                            m2 |= (1ULL << idx);
                        idx++;
                    }
                }
            }
        }
        uint32_t m3 = 0;
        int idx3 = 0;
        for (int rskip = 0; rskip < 4; rskip++) {
            int rs[3], ri = 0;
            for (int r = 0; r < 4; r++) if (r != rskip) rs[ri++] = r;
            for (int cskip = 0; cskip < 4; cskip++) {
                int cs[3], ci = 0;
                for (int c = 0; c < 4; c++) if (c != cskip) cs[ci++] = c;
                if (det3(mat, rs[0], rs[1], rs[2], cs[0], cs[1], cs[2]))
                    m3 |= (1u << idx3);
                idx3++;
            }
        }
        plucker[x].m2 = m2;
        plucker[x].m3 = m3;
        plucker[x].m4 = det4(mat);
    }
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return rng_state = x;
}

static inline int weighted_err(uint16_t e1, uint64_t e2, uint32_t e3, uint8_t e4) {
    /* Strongly weight e4 (det=1) and e3 (3x3 minors) so we don't fall into det=0 null-sums! */
    return __builtin_popcount(e1) + __builtin_popcountll(e2) + 2 * __builtin_popcount(e3) + 12 * (int)e4;
}

static int verify_full(const uint16_t *A, int t) {
    for (int i = 0; i < t; i++)
        for (int j = i + 1; j < t; j++)
            if (A[i] == A[j]) return 0;
    for (uint32_t b = 0; b < 65536; b++) {
        uint16_t B = (uint16_t)b;
        uint8_t s = 0;
        for (int i = 0; i < t; i++) s ^= plucker[A[i] ^ B].m4;
        if (s != 1) return 0;
    }
    return 1;
}

static int search_size(int t, int max_restarts, int steps_per_restart) {
    uint16_t A[16];
    int global_best = 9999;

    for (int restart = 0; restart < max_restarts; restart++) {
        uint16_t e1 = 0;
        uint64_t e2 = 0;
        uint32_t e3 = 0;
        uint8_t  e4 = 1;

        A[0] = 0;
        /* Ensure odd number of det=1 matrices initially */
        for (int i = 1; i < t; i++) {
            A[i] = (uint16_t)(xorshift64() & 0xFFFF);
            if (i == t - 1 && (e4 ^ plucker[A[i]].m4) != 0) {
                /* Flip to a matrix with opposite det */
                while ((e4 ^ plucker[A[i]].m4) != 0) A[i] = (uint16_t)(xorshift64() & 0xFFFF);
            }
            e1 ^= A[i];
            e2 ^= plucker[A[i]].m2;
            e3 ^= plucker[A[i]].m3;
            e4 ^= plucker[A[i]].m4;
        }

        int cur = weighted_err(e1, e2, e3, e4);
        int best_r = cur;

        for (int step = 0; step < steps_per_restart; step++) {
            if (cur == 0) {
                int distinct = 1;
                for (int i = 0; i < t && distinct; i++)
                    for (int j = i + 1; j < t; j++)
                        if (A[i] == A[j]) { distinct = 0; break; }
                if (distinct) {
                    printf("FOUND m=4, t=%d SOLUTION (restart %d, step %d)!\n", t, restart, step);
                    for (int i = 0; i < t; i++) printf("  A[%d] = 0x%04x\n", i, A[i]);
                    printf("  Direct verification over all 65536 B: %s\n",
                           verify_full(A, t) ? "PASS" : "FAIL");
                    fflush(stdout);
                    return 1;
                }
            }

            double temp = 3.0 * (1.0 - (double)step / (double)steps_per_restart) + 0.15;
            int idx = 1 + (int)(xorshift64() % (uint64_t)(t - 1));
            uint16_t oldA = A[idx];
            uint16_t b1 = e1 ^ oldA;
            uint64_t b2 = e2 ^ plucker[oldA].m2;
            uint32_t b3 = e3 ^ plucker[oldA].m3;
            uint8_t  b4 = e4 ^ plucker[oldA].m4;

            uint16_t best_cand = oldA;
            int best_sc = 9999;

            /* If cur is small, do an occasional exact scan over all 65536 matrices! */
            if (cur <= 10 && (step & 15) == 0) {
                for (uint32_t x = 1; x < 65536; x++) {
                    uint16_t cand = (uint16_t)x;
                    if (cand == oldA) continue;
                    int sc = weighted_err(b1 ^ cand, b2 ^ plucker[cand].m2,
                                          b3 ^ plucker[cand].m3, b4 ^ plucker[cand].m4);
                    if (sc < best_sc) {
                        int dup = 0;
                        for (int j = 0; j < t; j++) if (j != idx && A[j] == cand) { dup = 1; break; }
                        if (!dup) { best_sc = sc; best_cand = cand; if (sc == 0) break; }
                    }
                }
            } else {
                for (int k = 0; k < 64; k++) {
                    uint16_t cand;
                    if (k < 16) {
                        cand = oldA ^ (uint16_t)(1u << k);
                    } else if (k < 32) {
                        int row = (k - 16) / 4;
                        uint16_t rval = (uint16_t)(xorshift64() & 0xF);
                        cand = (uint16_t)((oldA & ~(0xFu << (4 * row))) | (rval << (4 * row)));
                    } else if (k < 48) {
                        /* Rank-1 update */
                        uint8_t u = (uint8_t)(1 + (xorshift64() % 15));
                        uint8_t v = (uint8_t)(1 + (xorshift64() % 15));
                        uint16_t r1 = 0;
                        for (int r = 0; r < 4; r++) if ((u >> r) & 1) r1 |= (uint16_t)(v << (4 * r));
                        cand = oldA ^ r1;
                    } else {
                        cand = (uint16_t)(xorshift64() & 0xFFFF);
                    }
                    if (cand == oldA) continue;
                    int sc = weighted_err(b1 ^ cand, b2 ^ plucker[cand].m2,
                                          b3 ^ plucker[cand].m3, b4 ^ plucker[cand].m4);
                    if (sc < best_sc || (sc == best_sc && (xorshift64() & 1))) {
                        int dup = 0;
                        for (int j = 0; j < t; j++) if (j != idx && A[j] == cand) { dup = 1; break; }
                        if (!dup) { best_sc = sc; best_cand = cand; }
                    }
                }
            }

            int delta = best_sc - cur;
            if (delta <= 0 || ((double)(xorshift64() & 0xFFFFFF) / (double)0x1000000) < exp(-(double)delta / temp)) {
                A[idx] = best_cand;
                e1 = b1 ^ best_cand;
                e2 = b2 ^ plucker[best_cand].m2;
                e3 = b3 ^ plucker[best_cand].m3;
                e4 = b4 ^ plucker[best_cand].m4;
                cur = best_sc;
                if (cur < best_r) best_r = cur;
            }
        }
        if (best_r < global_best) global_best = best_r;
    }
    printf("m=4, t=%d: no solution in %d restarts x %d steps (best weighted error = %d)\n",
           t, max_restarts, steps_per_restart, global_best);
    fflush(stdout);
    return 0;
}

int main(void) {
    init_plucker();
    search_size(12, 30, 12000);
    search_size(10, 60, 15000);
    search_size(8,  60, 15000);
    return 0;
}
