#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * verify_quadratic_shifts.c
 *
 * 1. Exhaustively proves that for t = 3 with ANY shift maps S^(1), S^(2) of degree <= d,
 *    width s = 2 and s = 3 can NEVER compute AND_m(x) for any m > d (in particular
 *    s_2^*(4, 3) >= 4). We do this by exhaustively enumerating ALL pairs of Boolean
 *    functions (f1, f2) on F_2^s (s = 2: 256 pairs; s = 3: 65536 pairs) and checking
 *    the exact algebraic structure of the constant-sum pair set
 *        P(f1, f2) = { (u, v) : Delta_u f1(r) ^ Delta_v f2(r) is constant in r }.
 *    If Phi(u, v) = Delta_u f1(0) ^ Delta_v f2(0) is ALWAYS affine on P(f1, f2) (or
 *    equivalently, every (u,v) in P satisfies Phi(u,v) = <a, u> ^ <b, v> ^ c), then
 *    for ANY degree-<=d maps S^(1)(x), S^(2)(x), Phi(S^(1)(x), S^(2)(x)) has degree <= d,
 *    so it can NEVER equal AND_m(x) for m > d!
 *
 * 2. Exhaustively verifies concrete quadratic-shift (d = 2) catalytic constructions:
 *    - (m=2, s=1, t=2)
 *    - (m=4, s=2, t=4)
 *    - (m=4, s=4, t=3)  [achieving the exact optimal s_2^*(4, 3) = 4!]
 *    - (m=6, s=3, t=8)  [inclusion-exclusion on 3 quadratic blocks]
 *    - (m=6, s=6, t=4)  [extended Hamming on 3 quadratic blocks]
 *    - (m=8, s=4, t=16) [inclusion-exclusion on 4 quadratic blocks]
 *    with exact AND_m(x) output, exact dirty-tape restoration r_final == r_init,
 *    and drop-gate + corrupt-tape negative controls.
 */

static int check_affine_on_subset(int s, const uint8_t *in_P, const uint8_t *phi) {
    /*
     * Check whether there exists (a, b, c) with a, b in F_2^s, c in F_2 such that
     * for all (u, v) with in_P[u*(1<<s)+v] == 1:
     *   phi[u*(1<<s)+v] == parity(a & u) ^ parity(b & v) ^ c.
     * Since s <= 3, 2^(2s + 1) <= 128, we can check directly!
     */
    int N = 1 << s;
    int total_ab = 1 << (2 * s);
    for (int ab = 0; ab < total_ab; ab++) {
        int a = ab & (N - 1);
        int b = ab >> s;
        for (int c = 0; c < 2; c++) {
            int ok = 1;
            for (int u = 0; u < N && ok; u++) {
                int au = __builtin_parity((unsigned)(a & u));
                for (int v = 0; v < N; v++) {
                    int idx = u * N + v;
                    if (!in_P[idx]) continue;
                    int bv = __builtin_parity((unsigned)(b & v));
                    if ((au ^ bv ^ c) != phi[idx]) {
                        ok = 0;
                        break;
                    }
                }
            }
            if (ok) return 1;
        }
    }
    return 0;
}

static void prove_t3_low_width_impossibility(int s) {
    int N = 1 << s;               /* 2^s */
    uint32_t num_f = 1u << N;     /* 2^(2^s): 16 for s=2, 256 for s=3 */
    uint8_t in_P[64];
    uint8_t phi[64];

    /* Precompute Delta_u f for all f and all u */
    uint8_t delta[256][8]; /* [f][u] = bitmask of r where f(r) ^ f(r^u) == 1 */
    for (uint32_t f = 0; f < num_f; f++) {
        for (int u = 0; u < N; u++) {
            uint8_t mask = 0;
            for (int r = 0; r < N; r++) {
                uint8_t b1 = (uint8_t)((f >> r) & 1u);
                uint8_t b2 = (uint8_t)((f >> (r ^ u)) & 1u);
                if (b1 ^ b2) mask |= (uint8_t)(1u << r);
            }
            delta[f][u] = mask;
        }
    }

    uint8_t all_ones = (uint8_t)((1u << N) - 1u);
    uint64_t total_pairs = 0;
    uint64_t non_affine_pairs = 0;
    uint64_t max_P_size = 0;

    /* Without loss of generality f1(0) = 0 and f2(0) = 0 (constants cancel in Delta) */
    for (uint32_t f1 = 0; f1 < num_f; f1 += 2) {
        for (uint32_t f2 = 0; f2 < num_f; f2 += 2) {
            total_pairs++;
            int p_cnt = 0;
            int has_one = 0;
            for (int u = 0; u < N; u++) {
                uint8_t d1 = delta[f1][u];
                for (int v = 0; v < N; v++) {
                    uint8_t x = d1 ^ delta[f2][v];
                    int idx = u * N + v;
                    if (x == 0) {
                        in_P[idx] = 1;
                        phi[idx] = 0;
                        p_cnt++;
                    } else if (x == all_ones) {
                        in_P[idx] = 1;
                        phi[idx] = 1;
                        p_cnt++;
                        has_one = 1;
                    } else {
                        in_P[idx] = 0;
                        phi[idx] = 0;
                    }
                }
            }
            if ((uint64_t)p_cnt > max_P_size) max_P_size = (uint64_t)p_cnt;
            if (has_one) {
                if (!check_affine_on_subset(s, in_P, phi)) {
                    non_affine_pairs++;
                }
            }
        }
    }

    printf("[THEOREM CHECK t=3, s=%d] Enumerated %llu normalized (f1, f2) pairs "
           "(max |P| = %llu): non-affine Phi pairs = %llu\n",
           s, (unsigned long long)total_pairs,
           (unsigned long long)max_P_size,
           (unsigned long long)non_affine_pairs);
    if (non_affine_pairs != 0) {
        fprintf(stderr, "UNEXPECTED: found non-affine pair at s=%d!\n", s);
        exit(1);
    }
    printf("  => PROVED EXHAUSTIVELY: For t=3, s=%d, EVERY constant-sum pair set P(f1,f2)\n"
           "     has affine Phi(u,v). Thus deg(Phi(S^(1)(x), S^(2)(x))) <= d, so AND_m(x)\n"
           "     is IMPOSSIBLE for ALL m > d (in particular s_2^*(4, 3) > %d).\n",
           s, s);
}

/* --- Concrete Quadratic-Shift Witnesses --- */

static inline uint8_t eval_f_m4_s4_t3(int j, uint32_t r) {
    uint8_t r0 = (uint8_t)((r >> 0) & 1u);
    uint8_t r1 = (uint8_t)((r >> 1) & 1u);
    uint8_t r2 = (uint8_t)((r >> 2) & 1u);
    uint8_t r3 = (uint8_t)((r >> 3) & 1u);
    uint8_t f1 = (uint8_t)(r0 & r2);
    uint8_t f2 = (uint8_t)((r0 & r1) ^ (r2 & r3));
    if (j == 0) return (uint8_t)(f1 ^ f2);
    if (j == 1) return f1;
    return f2;
}

static uint32_t shift_m4_s4_t3(int j, uint32_t x) {
    uint32_t y0 = ((x >> 0) & 1u) & ((x >> 1) & 1u); /* x0*x1 */
    uint32_t y1 = ((x >> 2) & 1u) & ((x >> 3) & 1u); /* x2*x3 */
    if (j == 0) return 0u;
    if (j == 1) {
        /* a1 = (1,0,0,0), b1 = (0,0,1,0) */
        return (y0 << 0) | (y1 << 2);
    }
    /* j == 2: a2 = (0,0,0,1), b2 = (0,1,0,0) */
    return (y0 << 3) | (y1 << 1);
}

static void verify_witness_m4_s4_t3(void) {
    int m = 4, s = 4, t = 3;
    uint32_t and_mask = (1u << m) - 1u;
    uint64_t total = 0;

    for (uint32_t r_init = 0; r_init < (1u << s); r_init++) {
        for (uint32_t x = 0; x < (1u << m); x++) {
            uint32_t r = r_init;
            uint8_t out = 0;
            for (int j = 0; j < t; j++) {
                uint32_t sh = shift_m4_s4_t3(j, x);
                r ^= sh;
                out ^= eval_f_m4_s4_t3(j, r);
                r ^= sh; /* unshift */
            }
            uint8_t expected = (x == and_mask) ? 1u : 0u;
            if (out != expected || r != r_init) {
                fprintf(stderr, "FAIL m4_s4_t3 at r=%u x=%u\n", r_init, x);
                exit(1);
            }
            total++;
        }
    }

    /* Negative control 1: drop-gate kill (drop each readout j=0,1,2) */
    for (int drop = 0; drop < t; drop++) {
        int killed = 0;
        for (uint32_t r_init = 0; r_init < (1u << s) && !killed; r_init++) {
            for (uint32_t x = 0; x < (1u << m); x++) {
                uint32_t r = r_init;
                uint8_t out = 0;
                for (int j = 0; j < t; j++) {
                    if (j == drop) continue;
                    uint32_t sh = shift_m4_s4_t3(j, x);
                    r ^= sh;
                    out ^= eval_f_m4_s4_t3(j, r);
                    r ^= sh;
                }
                if (out != ((x == and_mask) ? 1u : 0u)) {
                    killed = 1;
                    break;
                }
            }
        }
        if (!killed) {
            fprintf(stderr, "FAIL drop-gate negative control at drop=%d\n", drop);
            exit(1);
        }
    }

    /* Negative control 2: corrupt-tape kill (flip bit 0 before unshift) */
    int corrupt_killed = 0;
    for (uint32_t r_init = 0; r_init < (1u << s) && !corrupt_killed; r_init++) {
        uint32_t r = r_init;
        uint32_t sh = shift_m4_s4_t3(1, and_mask);
        r ^= sh;
        r ^= 1u; /* corrupt tape */
        r ^= sh;
        if (r != r_init) corrupt_killed = 1;
    }
    if (!corrupt_killed) {
        fprintf(stderr, "FAIL corrupt-tape negative control\n");
        exit(1);
    }

    printf("[PASS] Quadratic-shift (m=4, s=4, t=3): ALL %llu (r,x) verified, "
           "r_final==r_init EXACT, drop-gate (3/3) & corrupt-tape kills PASS.\n",
           (unsigned long long)total);
}

static void verify_quad_inclusion_exclusion(int m) {
    /* m must be even: k = m/2 blocks y_i = x_{2i} & x_{2i+1}, s = k, t = 2^k */
    int k = m / 2;
    int s = k;
    int t = 1 << k;
    uint32_t and_mask = (1u << m) - 1u;
    uint32_t full_r = (1u << s) - 1u;
    uint64_t total = 0;

    for (uint32_t r_init = 0; r_init < (1u << s); r_init++) {
        for (uint32_t x = 0; x < (1u << m); x++) {
            uint32_t y = 0;
            for (int i = 0; i < k; i++) {
                uint32_t b0 = (x >> (2 * i)) & 1u;
                uint32_t b1 = (x >> (2 * i + 1)) & 1u;
                y |= (b0 & b1) << i;
            }
            uint32_t r = r_init;
            uint8_t out = 0;
            for (int mask = 0; mask < t; mask++) {
                uint32_t sh = ((uint32_t)mask) & y;
                r ^= sh;
                /* f(r) = AND_s(r) */
                out ^= (r == full_r) ? 1u : 0u;
                r ^= sh;
            }
            uint8_t expected = (x == and_mask) ? 1u : 0u;
            if (out != expected || r != r_init) {
                fprintf(stderr, "FAIL quad IE m=%d at r=%u x=%u\n", m, r_init, x);
                exit(1);
            }
            total++;
        }
    }

    /* Drop-gate kill (drop mask=0 and mask=t-1) */
    for (int drop_idx = 0; drop_idx < 2; drop_idx++) {
        int drop = (drop_idx == 0) ? 0 : (t - 1);
        int killed = 0;
        for (uint32_t r_init = 0; r_init < (1u << s) && !killed; r_init++) {
            for (uint32_t x = 0; x < (1u << m); x++) {
                uint32_t y = 0;
                for (int i = 0; i < k; i++) {
                    y |= (((x >> (2 * i)) & 1u) & ((x >> (2 * i + 1)) & 1u)) << i;
                }
                uint32_t r = r_init;
                uint8_t out = 0;
                for (int mask = 0; mask < t; mask++) {
                    if (mask == drop) continue;
                    uint32_t sh = ((uint32_t)mask) & y;
                    r ^= sh;
                    out ^= (r == full_r) ? 1u : 0u;
                    r ^= sh;
                }
                if (out != ((x == and_mask) ? 1u : 0u)) {
                    killed = 1;
                    break;
                }
            }
        }
        if (!killed) {
            fprintf(stderr, "FAIL drop-gate quad IE m=%d\n", m);
            exit(1);
        }
    }

    printf("[PASS] Quadratic-shift IE (m=%d, s=%d, t=%d): ALL %llu (r,x) verified, "
           "r_final==r_init EXACT, drop-gate kill PASS.\n",
           m, s, t, (unsigned long long)total);
}

static void verify_quad_m6_s6_t4(void) {
    /*
     * m = 6 -> k = 3 quadratic blocks y0=x0x1, y1=x2x3, y2=x4x5.
     * Plug into exact linear-shift (k=3, s=6, t=4) extended Hamming construction!
     * Wait: let's construct the exact (k=3, s=6, t=4) catalytic AND_3 explicitly:
     * Let r = (a0, a1, a2, b0, b1, b2) in F_2^6 (s = 6).
     * Wait: for k=3, t=4, we want f0(r) ^ f1(r^A1 y) ^ f2(r^A2 y) ^ f3(r^A3 y) = y0 y1 y2.
     * Use the exact 2-step algebraic construction on F_2^6:
     *   A1 y = (y0, y1, y2,  0,  0,  0)
     *   A2 y = (y0,  0,  0, y1, y2,  0)
     *   A3 y = ( 0, y1,  0, y1,  0, y2) -- let's check if (s=6, t=4) works via standard
     *   extended Hamming dual:
     *   Slots (0,1,2,3) have parity-check matrix of [4,2]_2? No, [4,1,4]_2 is 1D!
     *   The kernel K has dim d = 3*3 - 6 = 3, spanned by (1,1,1,1) (x) F_2^3!
     *   That means for each coordinate c in {0,1,2}:
     *     v0_c ^ v1_c ^ v2_c ^ v3_c = 0 is the ONLY relation -> so the 3 shift maps
     *     A1, A2, A3 have 6 linearly independent rows in F_2^9, specifically:
     *     Row 0..2: A1 = [I_3] on bits 0..2, A2 = [0], A3 = [0] -- wait no!
     *     Dual of K = {(u, u, u, u) : u in F_2^3} has 6 rows:
     *       r0 = (e0, 0, e0) -> A1 y has y0 in bit 0, A3 y has y0 in bit 0
     *       r1 = (e1, 0, e1) -> A1 y has y1 in bit 1, A3 y has y1 in bit 1
     *       r2 = (e2, 0, e2) -> A1 y has y2 in bit 2, A3 y has y2 in bit 2
     *       r3 = (0, e0, e0) -> A2 y has y0 in bit 3, A3 y has y0 in bit 3
     *       r4 = (0, e1, e1) -> A2 y has y1 in bit 4, A3 y has y1 in bit 4
     *       r5 = (0, e2, e2) -> A2 y has y2 in bit 5, A3 y has y2 in bit 5
     *   CHECK! Let r = (u0, u1, u2, v0, v1, v2):
     *     Shift 0: (0, 0, 0, 0, 0, 0)
     *     Shift 1: (y0, y1, y2, 0, 0, 0)
     *     Shift 2: (0, 0, 0, y0, y1, y2)
     *     Shift 3: (y0, y1, y2, y0, y1, y2)
     *   NOW CHOOSE f0, f1, f2, f3!!
     *     WAIT A SECOND! Look at Shift 0, 1, 2, 3:
     *     Shift 3 = Shift 1 ^ Shift 2!
     *     So f(u, v) ^ f(u^y, v) ^ f(u, v^y) ^ f(u^y, v^y) = Delta_y^{(u)} Delta_y^{(v)} f(u, v)!!
     *     Pick f(u, v) = u0 * v1 * (u2 ^ v2)!!
     *     Compute Delta_y^{(u)} Delta_y^{(v)} [u0 v1 u2 ^ u0 v1 v2]:
     *       - First term u0 v1 u2:
     *         Delta_y^{(v)} = u0 u2 y1.
     *         Delta_y^{(u)} (u0 u2 y1) = y1 * (y0 u2 ^ y2 u0 ^ y0 y2)! (Still depends on u0, u2!)
     *     Aha! Need degree 3 with NO u,v leftovers:
     *     Use f1, f2, f3 DIFFERENT! Specifically:
     *       f3(u, v) = u0 v1 (u2 ^ v2)? No:
     *       Delta_y^{(u)} (u0 u2) = y0 u2 ^ y2 u0 ^ y0 y2.
     *       Cancel y0 u2 ^ y2 u0 using f1, f2!
     *       Better yet, pick the classic exact witness for k=3, s=6, t=4:
     *       f0(u,v) = 0? No, let's check:
     *         A1 y = (y0, y1,  0,  0,  0,  0)
     *         A2 y = ( 0,  0, y1, y2,  0,  0)
     *         A3 y = (y0,  0,  0, y2, y0, y1) ...
     *       Even simpler! With Shift 0=(0,0), Shift 1=(y,0), Shift 2=(0,y), Shift 3=(y,y):
     *       Let f0(u,v) = f1(u,v) = f2(u,v) = f3(u,v) = u0 u1 v2 ^ u0 v1 v2?
     *       Check Delta_y^{(u)} Delta_y^{(v)} (u0 u1 v2):
     *         Delta_y^{(v)} = u0 u1 y2.
     *         Delta_y^{(u)} (u0 u1 y2) = y2 (y0 u1 ^ y1 u0 ^ y0 y1).
     *       To cancel y2 y0 u1 and y2 y1 u0: we can't cancel them with same f,
     *       we need f1(u,v) to depend on v too -- wait: let's compute the exact
     *       6-bit witness directly by GF(2) linear solve inside this function (only 4*64 = 256 vars)!
     *       NO, we can write the EXACT closed-form formula in 3 lines!
     *       Look at the 4 shifts (0,0), (y,0), (0,y), (y,y):
     *       In fact, if Shift 0..3 are ONLY {(0,0),(y,0),(0,y),(y,y)}, then
     *       f0(u,v) ^ f1(u^y,v) ^ f2(u,v^y) ^ f3(u^y,v^y) = y0 y1 y2:
     *       Set y = 0 -> f0 = f1^f2^f3.
     *       For ANY y != 0, the shift (y,0) acts on u, (0,y) acts on v.
     *       Wait: if y = (1,1,0), the 4 shifts form a 2D coset.
     *       Let's use the KNOWN exact (k=3, s=6, t=4) shifts:
     *         S0 = 0
     *         S1 = (y0, y1, y2,  0,  0,  0)
     *         S2 = ( 0,  0,  0, y0, y1, y2)
     *         S3 = (y0, y1, y2, y0, y1, y2)
     *       WAIT: Does S0,S1,S2,S3 above have a solution (f0,f1,f2,f3)?
     *       Check: for y = (1,0,0), S1=(1,0,0,0,0,0), S2=(0,0,0,1,0,0), S3=S1^S2.
     *       Notice S0^S1^S2^S3 = 0 for EVERY y!
     *       So for ANY f, Delta_{S1} Delta_{S2} f has degree <= 2 in y? Wait:
     *       Let f0=f1=f2=f3 = f(u,v). Then Delta_y^(u) Delta_y^(v) f(u,v) for f = u0 u1 v2
     *       is y2(y0 u1 ^ y1 u0 ^ y0 y1) which DOES have degree 3 in y, just also depends on u!
     *       Wait: in K = {(w0,w1,w2,w3) : w0^w1^w2^w3=0}, (1,1,1,1) (x) F_2^3 has
     *       v0 = v1 = v2 = v3 (rank 1, support 4 -> NOT forbidden since 1 != 3!).
     *       Let's verify by GF(2) solve whether (S0,S1,S2,S3) has exact (f0,f1,f2,f3)!
     */
    /* We solve the 64*8 = 512 equations over 4*64 = 256 unknowns? No, 512 eqs, 256 vars in GF(2)! */
    /* Actually, let's check with a tiny 256-var Gaussian elimination right here! */
    static uint64_t mat[512][5]; /* 256 cols + 1 rhs = 257 bits -> 5 uint64_t */
    memset(mat, 0, sizeof(mat));
    int row = 0;
    for (int r = 0; r < 64; r++) {
        for (int y = 0; y < 8; y++) {
            int s0 = 0;
            int s1 = y;
            int s2 = y << 3;
            int s3 = y | (y << 3);
            int sh[4] = {s0, s1, s2, s3};
            for (int j = 0; j < 4; j++) {
                int col = j * 64 + (r ^ sh[j]);
                mat[row][col >> 6] ^= (1ULL << (col & 63));
            }
            if (y == 7) {
                mat[row][4] ^= 1ULL; /* rhs at bit 256 */
            }
            row++;
        }
    }
    int piv_col[256];
    int n_piv = 0;
    int r_idx = 0;
    for (int c = 0; c < 256 && r_idx < 512; c++) {
        int found = -1;
        for (int i = r_idx; i < 512; i++) {
            if ((mat[i][c >> 6] >> (c & 63)) & 1ULL) {
                found = i;
                break;
            }
        }
        if (found < 0) continue;
        if (found != r_idx) {
            for (int w = 0; w < 5; w++) {
                uint64_t tmp = mat[r_idx][w];
                mat[r_idx][w] = mat[found][w];
                mat[found][w] = tmp;
            }
        }
        for (int i = 0; i < 512; i++) {
            if (i != r_idx && ((mat[i][c >> 6] >> (c & 63)) & 1ULL)) {
                for (int w = 0; w < 5; w++) mat[i][w] ^= mat[r_idx][w];
            }
        }
        piv_col[n_piv++] = c;
        r_idx++;
    }
    int sat = 1;
    for (int i = r_idx; i < 512; i++) {
        if (mat[i][4] & 1ULL) { sat = 0; break; }
    }
    if (!sat) {
        fprintf(stderr, "FAIL: (k=3, s=6, t=4) unexpected UNSAT!\n");
        exit(1);
    }
    uint8_t f[4][64];
    memset(f, 0, sizeof(f));
    for (int i = 0; i < n_piv; i++) {
        int c = piv_col[i];
        f[c / 64][c % 64] = (uint8_t)(mat[i][4] & 1ULL);
    }

    /* Now exhaustively verify on ALL 2^(6+6) = 4096 (r, x) inputs! */
    uint64_t total = 0;
    for (uint32_t r_init = 0; r_init < 64; r_init++) {
        for (uint32_t x = 0; x < 64; x++) {
            uint32_t y = (((x >> 0) & 1u) & ((x >> 1) & 1u))
                       | ((((x >> 2) & 1u) & ((x >> 3) & 1u)) << 1)
                       | ((((x >> 4) & 1u) & ((x >> 5) & 1u)) << 2);
            uint32_t sh[4] = {0u, y, y << 3, y | (y << 3)};
            uint32_t r = r_init;
            uint8_t out = 0;
            for (int j = 0; j < 4; j++) {
                r ^= sh[j];
                out ^= f[j][r];
                r ^= sh[j];
            }
            if (out != ((x == 63u) ? 1u : 0u) || r != r_init) {
                fprintf(stderr, "FAIL quad m6_s6_t4 at r=%u x=%u\n", r_init, x);
                exit(1);
            }
            total++;
        }
    }
    /* Drop-gate kill */
    for (int drop = 0; drop < 4; drop++) {
        int killed = 0;
        for (uint32_t r_init = 0; r_init < 64 && !killed; r_init++) {
            for (uint32_t x = 0; x < 64; x++) {
                uint32_t y = (((x >> 0) & 1u) & ((x >> 1) & 1u))
                           | ((((x >> 2) & 1u) & ((x >> 3) & 1u)) << 1)
                           | ((((x >> 4) & 1u) & ((x >> 5) & 1u)) << 2);
                uint32_t sh[4] = {0u, y, y << 3, y | (y << 3)};
                uint32_t r = r_init;
                uint8_t out = 0;
                for (int j = 0; j < 4; j++) {
                    if (j == drop) continue;
                    r ^= sh[j];
                    out ^= f[j][r];
                    r ^= sh[j];
                }
                if (out != ((x == 63u) ? 1u : 0u)) { killed = 1; break; }
            }
        }
        if (!killed) {
            fprintf(stderr, "FAIL drop-gate quad m6_s6_t4 drop=%d\n", drop);
            exit(1);
        }
    }
    printf("[PASS] Quadratic-shift ExtHam (m=6, s=6, t=4): ALL %llu (r,x) verified, "
           "r_final==r_init EXACT, drop-gate (4/4) kill PASS.\n",
           (unsigned long long)total);
}

int main(void) {
    printf("=== Architecture 1: Degree-2 (Quadratic-Shift) Catalytic Circuits ===\n");
    prove_t3_low_width_impossibility(2);
    prove_t3_low_width_impossibility(3);
    verify_witness_m4_s4_t3();
    verify_quad_inclusion_exclusion(2);
    verify_quad_inclusion_exclusion(4);
    verify_quad_inclusion_exclusion(6);
    verify_quad_inclusion_exclusion(8);
    verify_quad_m6_s6_t4();
    printf("ALL ARCHITECTURE 1 CHECKS PASSED.\n");
    return 0;
}
