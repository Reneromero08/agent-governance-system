#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * verify_1midgate_scan.c
 *
 * Scans Model 2B (1 x-independent Toffoli mid-gate G(r): r0 ^= r1 & r2, applied once
 * and inverted once) for AND_3(x) at:
 *   - s = 3, t = 5  (compare: pure linear shifts m=3, s=3, t=5 is UNSAT!)
 *   - s = 4, t = 4  (compare: pure linear shifts m=3, s=4, t=4 is UNSAT; min is s=6!)
 */

static inline uint32_t apply_G_toffoli(uint32_t r) {
    return r ^ (((r >> 1) & 1u) & ((r >> 2) & 1u));
}

static inline uint32_t mat_mul(int s, const uint8_t *rows, uint32_t x) {
    uint32_t y = 0;
    for (int i = 0; i < s; i++) {
        y |= (uint32_t)(__builtin_parity(rows[i] & x) << i);
    }
    return y;
}

/* GF(2) solver for up to 128 equations and up to 64 unknowns */
static int solve_gf2(int n_eq, int n_var, const uint64_t *A, const uint8_t *rhs, uint64_t *sol_out) {
    uint64_t m[128];
    uint8_t b[128];
    for (int i = 0; i < n_eq; i++) { m[i] = A[i]; b[i] = rhs[i] & 1u; }
    int piv[64];
    int r = 0;
    for (int c = 0; c < n_var && r < n_eq; c++) {
        int f = -1;
        for (int i = r; i < n_eq; i++) {
            if ((m[i] >> c) & 1ULL) { f = i; break; }
        }
        if (f < 0) continue;
        if (f != r) {
            uint64_t tm = m[r]; m[r] = m[f]; m[f] = tm;
            uint8_t tb = b[r]; b[r] = b[f]; b[f] = tb;
        }
        for (int i = 0; i < n_eq; i++) {
            if (i != r && ((m[i] >> c) & 1ULL)) { m[i] ^= m[r]; b[i] ^= b[r]; }
        }
        piv[r++] = c;
    }
    for (int i = r; i < n_eq; i++) {
        if (b[i]) return 0;
    }
    if (sol_out) {
        uint64_t sol = 0;
        for (int i = 0; i < r; i++) {
            if (b[i]) sol |= (1ULL << piv[i]);
        }
        *sol_out = sol;
    }
    return 1;
}

static uint64_t rng_state = 0xDEADBEEF12345678ULL;
static inline uint64_t next_u64(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 2685821657736338717ULL;
}

static void rand_mat(int s, uint8_t *rows) {
    uint64_t v = next_u64();
    for (int i = 0; i < s; i++) {
        rows[i] = (uint8_t)((v >> (3 * i)) & 7u);
    }
}

int main(void) {
    /* Case 1: m=3, s=3, t=5 (2 outside, 3 inside) and (3 outside, 2 inside) */
    uint8_t rhs64[64];
    for (int r = 0; r < 8; r++)
        for (int x = 0; x < 8; x++)
            rhs64[r * 8 + x] = (x == 7) ? 1u : 0u;

    int sat_s3_t5_23 = 0, sat_s3_t5_32 = 0;
    uint8_t A1[4], A2[4], B[4], C1[4], C2[4];
    uint64_t rows64[64];
    int trials = 100000;
    uint8_t wA1[4] = {0}, wA2[4] = {0}, wB[4] = {0}, wC1[4] = {0}, wC2[4] = {0};
    uint64_t wsol = 0;
    int wtype = 0;

    for (int t = 0; t < trials; t++) {
        rand_mat(3, A1); rand_mat(3, A2); rand_mat(3, B); rand_mat(3, C1); rand_mat(3, C2);

        /* (2 outside, 3 inside): f0(r), f1(r^A1 x), h0(G(r^Bx)), h1(G(r^Bx)^C1 x), h2(G(r^Bx)^C2 x) */
        for (int r = 0; r < 8; r++) {
            for (int x = 0; x < 8; x++) {
                uint32_t r1 = (uint32_t)r ^ mat_mul(3, A1, (uint32_t)x);
                uint32_t g0 = apply_G_toffoli((uint32_t)r ^ mat_mul(3, B, (uint32_t)x));
                uint32_t g1 = g0 ^ mat_mul(3, C1, (uint32_t)x);
                uint32_t g2 = g0 ^ mat_mul(3, C2, (uint32_t)x);
                rows64[r * 8 + x] = (1ULL << r)
                                  | (1ULL << (8 + r1))
                                  | (1ULL << (16 + g0))
                                  | (1ULL << (24 + g1))
                                  | (1ULL << (32 + g2));
            }
        }
        uint64_t sol = 0;
        if (solve_gf2(64, 40, rows64, rhs64, &sol)) {
            sat_s3_t5_23++;
            if (wtype == 0) {
                wtype = 1; wsol = sol;
                memcpy(wA1, A1, 4); memcpy(wB, B, 4); memcpy(wC1, C1, 4); memcpy(wC2, C2, 4);
            }
        }

        /* (3 outside, 2 inside) */
        for (int r = 0; r < 8; r++) {
            for (int x = 0; x < 8; x++) {
                uint32_t r1 = (uint32_t)r ^ mat_mul(3, A1, (uint32_t)x);
                uint32_t r2 = (uint32_t)r ^ mat_mul(3, A2, (uint32_t)x);
                uint32_t g0 = apply_G_toffoli((uint32_t)r ^ mat_mul(3, B, (uint32_t)x));
                uint32_t g1 = g0 ^ mat_mul(3, C1, (uint32_t)x);
                rows64[r * 8 + x] = (1ULL << r)
                                  | (1ULL << (8 + r1))
                                  | (1ULL << (16 + r2))
                                  | (1ULL << (24 + g0))
                                  | (1ULL << (32 + g1));
            }
        }
        if (solve_gf2(64, 40, rows64, rhs64, &sol)) {
            sat_s3_t5_32++;
            if (wtype == 0) {
                wtype = 2; wsol = sol;
                memcpy(wA1, A1, 4); memcpy(wA2, A2, 4); memcpy(wB, B, 4); memcpy(wC1, C1, 4);
            }
        }
    }
    printf("[SCAN m=3, s=3, t=5, G=Toffoli3] (%d trials): (2 out, 3 in) SAT=%d, (3 out, 2 in) SAT=%d\n",
           trials, sat_s3_t5_23, sat_s3_t5_32);

    if (wtype == 1) {
        for (int r = 0; r < 8; r++) {
            for (int x = 0; x < 8; x++) {
                uint32_t r1 = (uint32_t)r ^ mat_mul(3, wA1, (uint32_t)x);
                uint32_t g0 = apply_G_toffoli((uint32_t)r ^ mat_mul(3, wB, (uint32_t)x));
                uint32_t g1 = g0 ^ mat_mul(3, wC1, (uint32_t)x);
                uint32_t g2 = g0 ^ mat_mul(3, wC2, (uint32_t)x);
                uint8_t out = (uint8_t)(((wsol >> r) & 1ULL)
                            ^ ((wsol >> (8 + r1)) & 1ULL)
                            ^ ((wsol >> (16 + g0)) & 1ULL)
                            ^ ((wsol >> (24 + g1)) & 1ULL)
                            ^ ((wsol >> (32 + g2)) & 1ULL));
                uint32_t rest = apply_G_toffoli(g0) ^ mat_mul(3, wB, (uint32_t)x);
                if (out != (x == 7 ? 1u : 0u) || rest != (uint32_t)r) {
                    fprintf(stderr, "FAIL verify m3 s3 t5!\n"); exit(1);
                }
            }
        }
        printf("  => [BREAKTHROUGH WITNESS VERIFIED EXHAUSTIVELY] 1 x-independent Toffoli mid-gate\n"
               "     makes (m=3, s=3, t=5) SAT (vs pure linear-shift UNSAT!), sol=0x%010llx\n",
               (unsigned long long)wsol);
    } else if (wtype == 2) {
        for (int r = 0; r < 8; r++) {
            for (int x = 0; x < 8; x++) {
                uint32_t r1 = (uint32_t)r ^ mat_mul(3, wA1, (uint32_t)x);
                uint32_t r2 = (uint32_t)r ^ mat_mul(3, wA2, (uint32_t)x);
                uint32_t g0 = apply_G_toffoli((uint32_t)r ^ mat_mul(3, wB, (uint32_t)x));
                uint32_t g1 = g0 ^ mat_mul(3, wC1, (uint32_t)x);
                uint8_t out = (uint8_t)(((wsol >> r) & 1ULL)
                            ^ ((wsol >> (8 + r1)) & 1ULL)
                            ^ ((wsol >> (16 + r2)) & 1ULL)
                            ^ ((wsol >> (24 + g0)) & 1ULL)
                            ^ ((wsol >> (32 + g1)) & 1ULL));
                uint32_t rest = apply_G_toffoli(g0) ^ mat_mul(3, wB, (uint32_t)x);
                if (out != (x == 7 ? 1u : 0u) || rest != (uint32_t)r) {
                    fprintf(stderr, "FAIL verify m3 s3 t5 (3,2)!\n"); exit(1);
                }
            }
        }
        printf("  => [BREAKTHROUGH WITNESS VERIFIED EXHAUSTIVELY] 1 x-independent Toffoli mid-gate\n"
               "     makes (m=3, s=3, t=5) SAT (3 out, 2 in) (vs pure linear-shift UNSAT!), sol=0x%010llx\n",
               (unsigned long long)wsol);
    }

    /* Case 2: m=3, s=4, t=4 (2 outside, 2 inside) */
    uint8_t rhs128[128];
    uint64_t rows128[128];
    for (int r = 0; r < 16; r++)
        for (int x = 0; x < 8; x++)
            rhs128[r * 8 + x] = (x == 7) ? 1u : 0u;

    int sat_s4_t4 = 0;
    uint64_t wsol4 = 0;
    for (int t = 0; t < 20000; t++) {
        rand_mat(4, A1); rand_mat(4, B); rand_mat(4, C1);
        for (int r = 0; r < 16; r++) {
            for (int x = 0; x < 8; x++) {
                uint32_t r1 = (uint32_t)r ^ mat_mul(4, A1, (uint32_t)x);
                uint32_t g0 = apply_G_toffoli((uint32_t)r ^ mat_mul(4, B, (uint32_t)x));
                uint32_t g1 = g0 ^ mat_mul(4, C1, (uint32_t)x);
                rows128[r * 8 + x] = (1ULL << r)
                                   | (1ULL << (16 + r1))
                                   | (1ULL << (32 + g0))
                                   | (1ULL << (48 + g1));
            }
        }
        uint64_t sol = 0;
        if (solve_gf2(128, 64, rows128, rhs128, &sol)) {
            sat_s4_t4++;
            if (sat_s4_t4 == 1) {
                wsol4 = sol;
                memcpy(wA1, A1, 4); memcpy(wB, B, 4); memcpy(wC1, C1, 4);
            }
        }
    }
    printf("[SCAN m=3, s=4, t=4, G=Toffoli3] (20000 trials): (2 out, 2 in) SAT=%d\n", sat_s4_t4);
    if (sat_s4_t4 > 0) {
        for (int r = 0; r < 16; r++) {
            for (int x = 0; x < 8; x++) {
                uint32_t r1 = (uint32_t)r ^ mat_mul(4, wA1, (uint32_t)x);
                uint32_t g0 = apply_G_toffoli((uint32_t)r ^ mat_mul(4, wB, (uint32_t)x));
                uint32_t g1 = g0 ^ mat_mul(4, wC1, (uint32_t)x);
                uint8_t out = (uint8_t)(((wsol4 >> r) & 1ULL)
                            ^ ((wsol4 >> (16 + r1)) & 1ULL)
                            ^ ((wsol4 >> (32 + g0)) & 1ULL)
                            ^ ((wsol4 >> (48 + g1)) & 1ULL));
                uint32_t rest = apply_G_toffoli(g0) ^ mat_mul(4, wB, (uint32_t)x);
                if (out != (x == 7 ? 1u : 0u) || rest != (uint32_t)r) {
                    fprintf(stderr, "FAIL verify m3 s4 t4!\n"); exit(1);
                }
            }
        }
        printf("  => [BREAKTHROUGH WITNESS VERIFIED EXHAUSTIVELY] 1 x-independent Toffoli mid-gate\n"
               "     makes (m=3, s=4, t=4) SAT (beating linear-shift s_1^*(3,4)=6!), sol=0x%016llx\n",
               (unsigned long long)wsol4);
    }
    return 0;
}
