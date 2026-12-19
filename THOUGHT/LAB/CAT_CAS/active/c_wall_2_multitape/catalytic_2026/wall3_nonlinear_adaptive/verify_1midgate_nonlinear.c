#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * verify_1midgate_nonlinear.c
 *
 * Tests Model 2B: 1 x-independent reversible nonlinear mid-gate G: F_2^s -> F_2^s
 * (specifically the 3-bit Toffoli gate G(r0,r1,r2) = (r0 ^ (r1 & r2), r1, r2))
 * sandwiched between linear shifts and unrestricted Boolean readouts for AND_3(x) at s = 3!
 *
 * Compare against pure linear shifts at m=3, s=3:
 *   t = 4: UNSAT (exact min width is s_1^*(3, 4) = 6)
 *   t = 5: UNSAT (proved in prior strike)
 *   t = 6: SAT
 *
 * Here we test:
 *   f0(r) ^ f1(r ^ A1*x) ^ h0(G(r ^ B*x)) ^ h1(G(r ^ B*x) ^ C*x) = AND_3(x)
 * (t = 4 readouts, 1 x-independent Toffoli mid-gate G + its inverse G^-1 = G)
 * and also t = 4 with 3 inside / 1 outside:
 *   f0(r) ^ h0(G(r ^ B*x)) ^ h1(G(r ^ B*x) ^ C1*x) ^ h2(G(r ^ B*x) ^ C2*x) = AND_3(x).
 */

static inline uint32_t apply_G_toffoli3(uint32_t r) {
    uint32_t r1 = (r >> 1) & 1u;
    uint32_t r2 = (r >> 2) & 1u;
    return r ^ (r1 & r2);
}

static inline uint32_t mat3_mul(uint32_t mat, uint32_t x) {
    /* 3x3 matrix packed in 9 bits: row i = (mat >> (3*i)) & 7 */
    uint32_t y = 0;
    for (int i = 0; i < 3; i++) {
        uint32_t row = (mat >> (3 * i)) & 7u;
        y |= (uint32_t)(__builtin_parity(row & x) << i);
    }
    return y;
}

/* Solve 64 equations in 32 unknowns (4 functions on F_2^3) over GF(2) */
static int solve_32(const uint64_t rows_lo[64], const uint8_t rhs[64], uint32_t *sol_out) {
    uint64_t m[64];
    for (int i = 0; i < 64; i++) {
        m[i] = rows_lo[i] | ((uint64_t)(rhs[i] & 1u) << 32);
    }
    int piv[32];
    int r = 0;
    for (int c = 0; c < 32 && r < 64; c++) {
        int f = -1;
        for (int i = r; i < 64; i++) {
            if ((m[i] >> c) & 1ULL) { f = i; break; }
        }
        if (f < 0) continue;
        if (f != r) { uint64_t tmp = m[r]; m[r] = m[f]; m[f] = tmp; }
        for (int i = 0; i < 64; i++) {
            if (i != r && ((m[i] >> c) & 1ULL)) m[i] ^= m[r];
        }
        piv[r++] = c;
    }
    for (int i = r; i < 64; i++) {
        if ((m[i] >> 32) & 1ULL) return 0;
    }
    if (sol_out) {
        uint32_t sol = 0;
        for (int i = 0; i < r; i++) {
            if ((m[i] >> 32) & 1ULL) sol |= (1u << piv[i]);
        }
        *sol_out = sol;
    }
    return 1;
}

int main(void) {
    printf("=== Architecture 2B: 1 x-Independent Nonlinear Mid-Gate G(r) at m=3, s=3, t=4 ===\n");
    uint8_t rhs[64];
    for (int r = 0; r < 8; r++) {
        for (int x = 0; x < 8; x++) {
            rhs[r * 8 + x] = (x == 7) ? 1u : 0u;
        }
    }

    /*
     * Search random + structured 3x3 matrices (A1, B, C) for Split (2 outside, 2 inside)
     * and (1 outside, 3 inside) with G = 3-bit Toffoli.
     */
    uint64_t rng = 0xCAFEBABE12345678ULL;
    int trials = 200000;
    int sat_2_2 = 0, sat_1_3 = 0;
    uint32_t w_A1 = 0, w_B = 0, w_C = 0, w_sol = 0;

    for (int t = 0; t < trials; t++) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint32_t A1 = (uint32_t)((rng * 2685821657736338717ULL) >> 55) & 511u;
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint32_t B  = (uint32_t)((rng * 2685821657736338717ULL) >> 55) & 511u;
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint32_t C  = (uint32_t)((rng * 2685821657736338717ULL) >> 55) & 511u;

        /* Split (2 outside, 2 inside): f0(r) ^ f1(r^A1*x) ^ h0(G(r^B*x)) ^ h1(G(r^B*x)^C*x) */
        uint64_t rows[64];
        for (int r = 0; r < 8; r++) {
            for (int x = 0; x < 8; x++) {
                uint32_t r1 = (uint32_t)r ^ mat3_mul(A1, (uint32_t)x);
                uint32_t g0 = apply_G_toffoli3((uint32_t)r ^ mat3_mul(B, (uint32_t)x));
                uint32_t g1 = g0 ^ mat3_mul(C, (uint32_t)x);
                rows[r * 8 + x] = (1ULL << r)
                                | (1ULL << (8 + r1))
                                | (1ULL << (16 + g0))
                                | (1ULL << (24 + g1));
            }
        }
        uint32_t sol = 0;
        if (solve_32(rows, rhs, &sol)) {
            sat_2_2++;
            if (sat_2_2 == 1) { w_A1 = A1; w_B = B; w_C = C; w_sol = sol; }
        }

        /* Split (1 outside, 3 inside): f0(r) ^ h0(G(r^B*x)) ^ h1(G(r^B*x)^A1*x) ^ h2(G(r^B*x)^C*x) */
        for (int r = 0; r < 8; r++) {
            for (int x = 0; x < 8; x++) {
                uint32_t g0 = apply_G_toffoli3((uint32_t)r ^ mat3_mul(B, (uint32_t)x));
                uint32_t g1 = g0 ^ mat3_mul(A1, (uint32_t)x);
                uint32_t g2 = g0 ^ mat3_mul(C, (uint32_t)x);
                rows[r * 8 + x] = (1ULL << r)
                                | (1ULL << (8 + g0))
                                | (1ULL << (16 + g1))
                                | (1ULL << (24 + g2));
            }
        }
        if (solve_32(rows, rhs, &sol)) {
            sat_1_3++;
            if (sat_1_3 == 1 && sat_2_2 == 0) { w_A1 = A1; w_B = B; w_C = C; w_sol = sol; }
        }
    }

    printf("[PROBE m=3, s=3, t=4, G=Toffoli3] %d random (A1,B,C) triples tested:\n", trials);
    printf("  Split (2 out, 2 in): SAT = %d\n", sat_2_2);
    printf("  Split (1 out, 3 in): SAT = %d\n", sat_1_3);
    if (sat_2_2 > 0) {
        /* Exhaustively verify the witness! */
        for (uint32_t r = 0; r < 8; r++) {
            for (uint32_t x = 0; x < 8; x++) {
                uint32_t r1 = r ^ mat3_mul(w_A1, x);
                uint32_t g0 = apply_G_toffoli3(r ^ mat3_mul(w_B, x));
                uint32_t g1 = g0 ^ mat3_mul(w_C, x);
                uint32_t out = ((w_sol >> r) & 1u)
                             ^ ((w_sol >> (8 + r1)) & 1u)
                             ^ ((w_sol >> (16 + g0)) & 1u)
                             ^ ((w_sol >> (24 + g1)) & 1u);
                uint32_t restored = apply_G_toffoli3(g0) ^ mat3_mul(w_B, x);
                if (out != (x == 7 ? 1u : 0u) || restored != r) {
                    fprintf(stderr, "FAIL witness verify!\n");
                    exit(1);
                }
            }
        }
        printf("  [WITNESS VERIFIED EXHAUSTIVELY] A1=0x%03x B=0x%03x C=0x%03x f_mask=0x%08x\n",
               w_A1, w_B, w_C, w_sol);
    }
    return 0;
}
