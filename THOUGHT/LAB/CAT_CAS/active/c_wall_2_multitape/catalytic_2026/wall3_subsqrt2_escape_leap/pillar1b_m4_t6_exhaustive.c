/*
 * pillar1b_m4_t6_exhaustive.c
 *
 * Exhaustive GL_m(F_2) x GL_m(F_2) canonicalized proof for t=6 witnesses
 * at m=3 (positive control) and m=4 (settling t*(4; F_2) = 8 vs 6).
 *
 * Reduction (zero-gap, 100% exhaustive):
 * 1. Any t=6 witness S subset M_m(F_2) has |S|=6 (even) and sum_{A in S} det(A) = 1,
 *    so S contains at least one singular matrix A0 and at least one invertible matrix.
 * 2. Translating S -> S + A0 gives 0 in S1; S1 still has an invertible matrix M1.
 * 3. Left-multiplying S1 -> M1^{-1} S1 gives 0, I_m in S2.
 * 4. Conjugating S2 -> P S2 P^{-1} (P in GL_m(F_2)) preserves {0, I_m} and puts
 *    X2 into a unique conjugacy-class representative of M_m(F_2) \ {0, I_m}.
 *    (We enumerate ALL conjugacy classes directly via GL_m(F_2) orbit BFS and
 *    verify sum of orbit sizes == 2^{m^2} - 2.)
 * 5. The degree-1 (entry-sum) constraint forces X5 = I_m + X2 + X3 + X4.
 * 6. For fixed (I_m, X2, X3), the C(m,2)^2 degree-2 (2x2 minor) constraints are
 *    EXACTLY linear in X4 over F_2:
 *      B_2(I_m + X2 + X3, X4) = B_2(I_m, X2) + B_2(I_m + X2, X3)
 *    for every 2x2 submatrix (R, C).
 * 7. Every solution X4 of this linear system is checked against distinctness,
 *    sum det_m = 1, and all higher minor constraints (3x3 minors at m=4).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------------- m = 3 helpers (9-bit matrices) ---------------- */

static uint8_t det3_lut[512];

static uint8_t compute_det3(uint16_t a) {
    uint8_t m[3][3];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            m[r][c] = (uint8_t)((a >> (3 * r + c)) & 1u);
        }
    }
    uint8_t d = 0;
    d ^= (uint8_t)(m[0][0] & ((m[1][1] & m[2][2]) ^ (m[1][2] & m[2][1])));
    d ^= (uint8_t)(m[0][1] & ((m[1][0] & m[2][2]) ^ (m[1][2] & m[2][0])));
    d ^= (uint8_t)(m[0][2] & ((m[1][0] & m[2][1]) ^ (m[1][1] & m[2][0])));
    return d;
}

static uint16_t mul3(uint16_t a, uint16_t b) {
    uint16_t res = 0;
    for (int r = 0; r < 3; r++) {
        uint8_t row = (uint8_t)((a >> (3 * r)) & 7u);
        for (int c = 0; c < 3; c++) {
            uint8_t acc = 0;
            for (int k = 0; k < 3; k++) {
                acc ^= (uint8_t)(((row >> k) & 1u) & ((b >> (3 * k + c)) & 1u));
            }
            if (acc) res |= (uint16_t)(1u << (3 * r + c));
        }
    }
    return res;
}

static uint16_t inv3(uint16_t a) {
    /* Brute-force small lookup for 3x3 invertibles */
    for (uint16_t b = 1; b < 512; b++) {
        if (mul3(a, b) == 0x111u) return b;
    }
    return 0;
}

/* ---------------- m = 4 helpers (16-bit matrices) ---------------- */

static uint8_t det4_lut[65536];

static uint8_t compute_det4(uint16_t a) {
    uint8_t rows[4];
    for (int r = 0; r < 4; r++) {
        rows[r] = (uint8_t)((a >> (4 * r)) & 0xFu);
    }
    for (int col = 0; col < 4; col++) {
        int piv = -1;
        for (int r = col; r < 4; r++) {
            if ((rows[r] >> col) & 1u) {
                piv = r;
                break;
            }
        }
        if (piv < 0) return 0;
        if (piv != col) {
            uint8_t tmp = rows[col];
            rows[col] = rows[piv];
            rows[piv] = tmp;
        }
        for (int r = col + 1; r < 4; r++) {
            if ((rows[r] >> col) & 1u) {
                rows[r] ^= rows[col];
            }
        }
    }
    return 1;
}

static uint16_t mul4(uint16_t a, uint16_t b) {
    uint16_t res = 0;
    uint8_t b_rows[4];
    for (int k = 0; k < 4; k++) {
        b_rows[k] = (uint8_t)((b >> (4 * k)) & 0xFu);
    }
    for (int r = 0; r < 4; r++) {
        uint8_t a_row = (uint8_t)((a >> (4 * r)) & 0xFu);
        uint8_t out_row = 0;
        if (a_row & 1u) out_row ^= b_rows[0];
        if (a_row & 2u) out_row ^= b_rows[1];
        if (a_row & 4u) out_row ^= b_rows[2];
        if (a_row & 8u) out_row ^= b_rows[3];
        res |= (uint16_t)((uint16_t)out_row << (4 * r));
    }
    return res;
}

/* Extract 3x3 submatrix of 4x4 matrix excluding row er and col ec */
static inline uint16_t sub3_of_4(uint16_t a, int er, int ec) {
    uint16_t out = 0;
    int rr = 0;
    for (int r = 0; r < 4; r++) {
        if (r == er) continue;
        int cc = 0;
        for (int c = 0; c < 4; c++) {
            if (c == ec) continue;
            if ((a >> (4 * r + c)) & 1u) {
                out |= (uint16_t)(1u << (3 * rr + cc));
            }
            cc++;
        }
        rr++;
    }
    return out;
}

/* Bilinear form B_2(U, V) for 2x2 submatrix at bit positions p00,p01,p10,p11 */
static inline uint32_t b2_bits(uint16_t u, uint16_t v, int p00, int p01, int p10, int p11) {
    uint32_t u00 = (u >> p00) & 1u;
    uint32_t u01 = (u >> p01) & 1u;
    uint32_t u10 = (u >> p10) & 1u;
    uint32_t u11 = (u >> p11) & 1u;
    uint32_t v00 = (v >> p00) & 1u;
    uint32_t v01 = (v >> p01) & 1u;
    uint32_t v10 = (v >> p10) & 1u;
    uint32_t v11 = (v >> p11) & 1u;
    return (u00 & v11) ^ (u11 & v00) ^ (u01 & v10) ^ (u10 & v01);
}

/* ---------------- Positive Control: m = 3, t = 6 ---------------- */

static void run_m3_control(void) {
    const uint16_t I3 = 0x111u; /* bits 0, 4, 8 */
    /* Generators of GL_3(F_2): E01 (add row 1 to row 0), cyclic shift (0->1->2->0) */
    uint16_t gens[3];
    uint16_t inv_gens[3];
    /* Elementary matrix I + E_{0,1}: row0=011(3), row1=010(2), row2=100(4) */
    gens[0] = (uint16_t)(3u | (2u << 3) | (4u << 6));
    inv_gens[0] = inv3(gens[0]);
    /* Permutation (0,1,2): row0=010(2), row1=100(4), row2=001(1) */
    gens[1] = (uint16_t)(2u | (4u << 3) | (1u << 6));
    inv_gens[1] = inv3(gens[1]);
    /* Transposition (0,1): row0=010(2), row1=001(1), row2=100(4) */
    gens[2] = (uint16_t)(2u | (1u << 3) | (4u << 6));
    inv_gens[2] = inv3(gens[2]);

    uint8_t visited[512];
    memset(visited, 0, sizeof(visited));
    visited[0] = 1;
    visited[I3] = 1;

    uint16_t reps[64];
    int n_reps = 0;
    int total_orbit_sum = 0;
    uint16_t queue[512];

    for (uint16_t x = 1; x < 512; x++) {
        if (visited[x]) continue;
        reps[n_reps++] = x;
        int qh = 0, qt = 0;
        visited[x] = 1;
        queue[qt++] = x;
        while (qh < qt) {
            uint16_t cur = queue[qh++];
            for (int g = 0; g < 3; g++) {
                uint16_t nxt = mul3(mul3(gens[g], cur), inv_gens[g]);
                if (!visited[nxt]) {
                    visited[nxt] = 1;
                    queue[qt++] = nxt;
                }
            }
        }
        total_orbit_sum += qt;
    }

    /* Precompute 9 (2x2) submatrix bit positions for m=3 */
    int p00[9], p01[9], p10[9], p11[9];
    int n_eq = 0;
    for (int r0 = 0; r0 < 3; r0++) {
        for (int r1 = r0 + 1; r1 < 3; r1++) {
            for (int c0 = 0; c0 < 3; c0++) {
                for (int c1 = c0 + 1; c1 < 3; c1++) {
                    p00[n_eq] = 3 * r0 + c0;
                    p01[n_eq] = 3 * r0 + c1;
                    p10[n_eq] = 3 * r1 + c0;
                    p11[n_eq] = 3 * r1 + c1;
                    n_eq++;
                }
            }
        }
    }

    uint64_t pairs_checked = 0;
    uint64_t deg2_solutions = 0;
    uint64_t witnesses_found = 0;
    uint16_t sample_w[6] = {0};

    for (int ri = 0; ri < n_reps; ri++) {
        uint16_t x2 = reps[ri];
        uint16_t c12 = (uint16_t)(I3 ^ x2);
        uint32_t b12[9];
        for (int e = 0; e < 9; e++) {
            b12[e] = b2_bits(I3, x2, p00[e], p01[e], p10[e], p11[e]);
        }
        for (uint16_t x3 = 1; x3 < 512; x3++) {
            if (x3 == I3 || x3 == x2 || x3 == c12) continue;
            pairs_checked++;
            uint16_t m_mat = (uint16_t)(c12 ^ x3);

            uint32_t basis[9];
            memset(basis, 0, sizeof(basis));
            int inconsistent = 0;
            for (int e = 0; e < 9; e++) {
                uint32_t row = 0;
                if ((m_mat >> p00[e]) & 1u) row ^= (1u << p11[e]);
                if ((m_mat >> p11[e]) & 1u) row ^= (1u << p00[e]);
                if ((m_mat >> p01[e]) & 1u) row ^= (1u << p10[e]);
                if ((m_mat >> p10[e]) & 1u) row ^= (1u << p01[e]);
                uint32_t rhs = b12[e] ^ b2_bits(c12, x3, p00[e], p01[e], p10[e], p11[e]);
                uint32_t eq = row | (rhs << 9);
                for (int col = 8; col >= 0; col--) {
                    if ((eq >> col) & 1u) {
                        if (basis[col]) {
                            eq ^= basis[col];
                        } else {
                            basis[col] = eq;
                            eq = 0;
                            break;
                        }
                    }
                }
                if (eq) {
                    inconsistent = 1;
                    break;
                }
            }
            if (inconsistent) continue;

            /* Back-substitute to reduced row echelon form */
            for (int col = 0; col < 9; col++) {
                if (!basis[col]) continue;
                for (int hi = col + 1; hi < 9; hi++) {
                    if ((basis[hi] >> col) & 1u) {
                        basis[hi] ^= basis[col];
                    }
                }
            }
            uint16_t x0 = 0;
            uint16_t ns[9];
            int n_free = 0;
            for (int col = 0; col < 9; col++) {
                if (basis[col]) {
                    if ((basis[col] >> 9) & 1u) x0 |= (uint16_t)(1u << col);
                } else {
                    uint16_t v = (uint16_t)(1u << col);
                    for (int piv = 0; piv < 9; piv++) {
                        if (basis[piv] && ((basis[piv] >> col) & 1u)) {
                            v |= (uint16_t)(1u << piv);
                        }
                    }
                    ns[n_free++] = v;
                }
            }

            uint32_t n_sol = 1u << n_free;
            for (uint32_t mask = 0; mask < n_sol; mask++) {
                uint16_t x4 = x0;
                for (int f = 0; f < n_free; f++) {
                    if ((mask >> f) & 1u) x4 ^= ns[f];
                }
                uint16_t x5 = (uint16_t)(m_mat ^ x4);
                if (x4 == 0 || x4 == I3 || x4 == x2 || x4 == x3) continue;
                if (x5 == 0 || x5 == I3 || x5 == x2 || x5 == x3 || x5 == x4) continue;
                deg2_solutions++;
                uint8_t dsum = (uint8_t)(det3_lut[I3] ^ det3_lut[x2] ^ det3_lut[x3] ^ det3_lut[x4] ^ det3_lut[x5]);
                if (dsum == 1) {
                    if (witnesses_found == 0) {
                        sample_w[0] = 0; sample_w[1] = I3; sample_w[2] = x2;
                        sample_w[3] = x3; sample_w[4] = x4; sample_w[5] = x5;
                    }
                    witnesses_found++;
                }
            }
        }
    }

    printf("M3_CONTROL_REPS=%d ORBIT_SUM=%d EXPECTED=%d\n", n_reps, total_orbit_sum, 512 - 2);
    printf("M3_CONTROL_PAIRS=%llu DEG2_DISTINCT_SOLS=%llu WITNESSES=%llu\n",
           (unsigned long long)pairs_checked,
           (unsigned long long)deg2_solutions,
           (unsigned long long)witnesses_found);
    if (witnesses_found > 0) {
        int full_pass = 1;
        for (uint16_t x = 0; x < 512; x++) {
            uint8_t s = 0;
            for (int i = 0; i < 6; i++) s ^= det3_lut[sample_w[i] ^ x];
            if (s != 1) { full_pass = 0; break; }
        }
        printf("M3_SAMPLE_WITNESS=0x%03x,0x%03x,0x%03x,0x%03x,0x%03x,0x%03x FULL_512_VERIFY=%d\n",
               sample_w[0], sample_w[1], sample_w[2], sample_w[3], sample_w[4], sample_w[5], full_pass);
    }
}

/* ---------------- Exhaustive Attack: m = 4, t = 6 ---------------- */

static void run_m4_exhaustive(void) {
    const uint16_t I4 = 0x8421u; /* bits 0, 5, 10, 15 */

    /* Generators of GL_4(F_2):
     * g0: I + E_{0,1} (self-inverse over F_2)
     * g1: 4-cycle permutation (0->1->2->3->0), inverse is (3->2->1->0->3)
     * g2: transposition (0,1) (self-inverse)
     */
    uint16_t gens[3];
    uint16_t inv_gens[3];
    /* g0: row0=0011(3), row1=0010(2), row2=0100(4), row3=1000(8) */
    gens[0] = (uint16_t)(3u | (2u << 4) | (4u << 8) | (8u << 12));
    inv_gens[0] = gens[0];
    /* g1: row0=0010(2), row1=0100(4), row2=1000(8), row3=0001(1) */
    gens[1] = (uint16_t)(2u | (4u << 4) | (8u << 8) | (1u << 12));
    /* inv(g1): row0=1000(8), row1=0001(1), row2=0010(2), row3=0100(4) */
    inv_gens[1] = (uint16_t)(8u | (1u << 4) | (2u << 8) | (4u << 12));
    /* g2: row0=0010(2), row1=0001(1), row2=0100(4), row3=1000(8) */
    gens[2] = (uint16_t)(2u | (1u << 4) | (4u << 8) | (8u << 12));
    inv_gens[2] = gens[2];

    /* Verify generator inverses */
    for (int g = 0; g < 3; g++) {
        if (mul4(gens[g], inv_gens[g]) != I4) {
            fprintf(stderr, "FATAL: bad GL_4 generator inverse %d\n", g);
            exit(1);
        }
    }

    /* Enumerate ALL GL_4(F_2) conjugacy classes in M_4(F_2) \ {0, I_4} via BFS */
    uint8_t *visited = (uint8_t *)calloc(65536, 1);
    uint16_t *queue = (uint16_t *)malloc(65536 * sizeof(uint16_t));
    if (!visited || !queue) {
        fprintf(stderr, "OOM\n");
        exit(1);
    }
    visited[0] = 1;
    visited[I4] = 1;

    uint16_t reps[128];
    int orbit_sizes[128];
    int n_reps = 0;
    int total_orbit_sum = 0;

    for (uint32_t x = 1; x < 65536; x++) {
        if (visited[x]) continue;
        reps[n_reps] = (uint16_t)x;
        int qh = 0, qt = 0;
        visited[x] = 1;
        queue[qt++] = (uint16_t)x;
        while (qh < qt) {
            uint16_t cur = queue[qh++];
            for (int g = 0; g < 3; g++) {
                uint16_t nxt = mul4(mul4(gens[g], cur), inv_gens[g]);
                if (!visited[nxt]) {
                    visited[nxt] = 1;
                    queue[qt++] = nxt;
                }
            }
        }
        orbit_sizes[n_reps] = qt;
        total_orbit_sum += qt;
        n_reps++;
    }
    free(visited);
    free(queue);

    printf("M4_CONJ_CLASSES=%d ORBIT_SUM=%d EXPECTED=%d\n", n_reps, total_orbit_sum, 65536 - 2);

    /* Also exhaustively verify t=4 at m=4: S = {0, I4, X2, I4+X2} across all 32 classes */
    int t4_witnesses = 0;
    for (int ri = 0; ri < n_reps; ri++) {
        uint16_t x2 = reps[ri];
        uint16_t x3 = (uint16_t)(I4 ^ x2);
        if ((det4_lut[I4] ^ det4_lut[x2] ^ det4_lut[x3]) == 1u) {
            int ok2 = 1;
            for (int r0 = 0; r0 < 4 && ok2; r0++)
                for (int r1 = r0 + 1; r1 < 4 && ok2; r1++)
                    for (int c0 = 0; c0 < 4 && ok2; c0++)
                        for (int c1 = c0 + 1; c1 < 4; c1++)
                            if (b2_bits(I4, x2, 4*r0+c0, 4*r0+c1, 4*r1+c0, 4*r1+c1) != 0) { ok2 = 0; break; }
            if (ok2) t4_witnesses++;
        }
    }
    printf("M4_T4_EXHAUSTIVE_WITNESSES=%d\n", t4_witnesses);

    /* Precompute all 36 (2x2) submatrix bit positions */
    int p00[36], p01[36], p10[36], p11[36];
    int n_eq = 0;
    for (int r0 = 0; r0 < 4; r0++) {
        for (int r1 = r0 + 1; r1 < 4; r1++) {
            for (int c0 = 0; c0 < 4; c0++) {
                for (int c1 = c0 + 1; c1 < 4; c1++) {
                    p00[n_eq] = 4 * r0 + c0;
                    p01[n_eq] = 4 * r0 + c1;
                    p10[n_eq] = 4 * r1 + c0;
                    p11[n_eq] = 4 * r1 + c1;
                    n_eq++;
                }
            }
        }
    }

    uint64_t pairs_checked = 0;
    uint64_t deg2_consistent = 0;
    uint64_t deg2_distinct_sols = 0;
    uint64_t deg4_pass = 0;
    uint64_t deg3_and_deg4_pass = 0;
    int max_null_dim = 0;

    clock_t t0 = clock();

    for (int ri = 0; ri < n_reps; ri++) {
        uint16_t x2 = reps[ri];
        uint16_t c12 = (uint16_t)(I4 ^ x2);
        uint32_t b12[36];
        for (int e = 0; e < 36; e++) {
            b12[e] = b2_bits(I4, x2, p00[e], p01[e], p10[e], p11[e]);
        }

        uint64_t rep_deg2_sols = 0;
        uint64_t rep_deg4_pass = 0;

        for (uint32_t x3_u = 1; x3_u < 65536; x3_u++) {
            uint16_t x3 = (uint16_t)x3_u;
            if (x3 == I4 || x3 == x2 || x3 == c12) continue;
            pairs_checked++;
            uint16_t m_mat = (uint16_t)(c12 ^ x3);

            uint32_t basis[16];
            memset(basis, 0, sizeof(basis));
            int inconsistent = 0;

            for (int e = 0; e < 36; e++) {
                uint32_t row = 0;
                if ((m_mat >> p00[e]) & 1u) row ^= (1u << p11[e]);
                if ((m_mat >> p11[e]) & 1u) row ^= (1u << p00[e]);
                if ((m_mat >> p01[e]) & 1u) row ^= (1u << p10[e]);
                if ((m_mat >> p10[e]) & 1u) row ^= (1u << p01[e]);
                uint32_t rhs = b12[e] ^ b2_bits(c12, x3, p00[e], p01[e], p10[e], p11[e]);
                uint32_t eq = row | (rhs << 16);

                while (eq & 0xFFFFu) {
                    int col = 31 - __builtin_clz(eq & 0xFFFFu);
                    if (basis[col]) {
                        eq ^= basis[col];
                    } else {
                        basis[col] = eq;
                        eq = 0;
                        break;
                    }
                }
                if (eq) {
                    inconsistent = 1;
                    break;
                }
            }
            if (inconsistent) continue;
            deg2_consistent++;

            /* Reduce to RREF */
            for (int col = 0; col < 16; col++) {
                if (!basis[col]) continue;
                for (int hi = col + 1; hi < 16; hi++) {
                    if ((basis[hi] >> col) & 1u) {
                        basis[hi] ^= basis[col];
                    }
                }
            }

            uint16_t x0 = 0;
            uint16_t ns[16];
            int n_free = 0;
            for (int col = 0; col < 16; col++) {
                if (basis[col]) {
                    if ((basis[col] >> 16) & 1u) x0 |= (uint16_t)(1u << col);
                } else {
                    uint16_t v = (uint16_t)(1u << col);
                    for (int piv = 0; piv < 16; piv++) {
                        if (basis[piv] && ((basis[piv] >> col) & 1u)) {
                            v |= (uint16_t)(1u << piv);
                        }
                    }
                    ns[n_free++] = v;
                }
            }
            if (n_free > max_null_dim) max_null_dim = n_free;

            uint32_t n_sol = 1u << n_free;
            uint8_t d123 = (uint8_t)(det4_lut[I4] ^ det4_lut[x2] ^ det4_lut[x3]);

            for (uint32_t mask = 0; mask < n_sol; mask++) {
                uint16_t x4 = x0;
                for (int f = 0; f < n_free; f++) {
                    if ((mask >> f) & 1u) x4 ^= ns[f];
                }
                uint16_t x5 = (uint16_t)(m_mat ^ x4);
                if (x4 == 0 || x4 == I4 || x4 == x2 || x4 == x3) continue;
                if (x5 == 0 || x5 == I4 || x5 == x2 || x5 == x3 || x5 == x4) continue;
                deg2_distinct_sols++;
                rep_deg2_sols++;

                if ((d123 ^ det4_lut[x4] ^ det4_lut[x5]) == 1u) {
                    deg4_pass++;
                    rep_deg4_pass++;
                    /* Check all 16 (3x3) minor sums == 0 */
                    int ok3 = 1;
                    for (int er = 0; er < 4 && ok3; er++) {
                        for (int ec = 0; ec < 4; ec++) {
                            uint8_t s3 = 0;
                            s3 ^= det3_lut[sub3_of_4(I4, er, ec)];
                            s3 ^= det3_lut[sub3_of_4(x2, er, ec)];
                            s3 ^= det3_lut[sub3_of_4(x3, er, ec)];
                            s3 ^= det3_lut[sub3_of_4(x4, er, ec)];
                            s3 ^= det3_lut[sub3_of_4(x5, er, ec)];
                            if (s3 != 0) {
                                ok3 = 0;
                                break;
                            }
                        }
                    }
                    if (ok3) {
                        deg3_and_deg4_pass++;
                        printf("M4_T6_WITNESS_FOUND=0x0000,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x\n",
                               I4, x2, x3, x4, x5);
                    }
                }
            }
        }
        printf("CLASS %2d rep=0x%04x orbit=%5d deg2_sols=%8llu deg4_pass=%6llu\n",
               ri, x2, orbit_sizes[ri],
               (unsigned long long)rep_deg2_sols,
               (unsigned long long)rep_deg4_pass);
    }

    double elapsed = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    printf("M4_EXHAUSTIVE_DONE elapsed=%.3fs pairs=%llu deg2_consistent=%llu deg2_distinct_sols=%llu deg4_pass=%llu witnesses=%llu max_null_dim=%d\n",
           elapsed,
           (unsigned long long)pairs_checked,
           (unsigned long long)deg2_consistent,
           (unsigned long long)deg2_distinct_sols,
           (unsigned long long)deg4_pass,
           (unsigned long long)deg3_and_deg4_pass,
           max_null_dim);
}

int main(void) {
    for (uint32_t a = 0; a < 512; a++) det3_lut[a] = compute_det3((uint16_t)a);
    for (uint32_t a = 0; a < 65536; a++) det4_lut[a] = compute_det4((uint16_t)a);

    run_m3_control();
    run_m4_exhaustive();
    return 0;
}
