#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

/*
 * Exact exhaustive solver for m = 4, t = 6:
 * Checks whether there exist 6 matrices A_0, ..., A_5 in F_2^{4x4}
 * such that sum_{i=0}^5 det(A_i + B) = 1 (mod 2) for all B in F_2^{4x4}.
 *
 * Uses exact symmetry reduction:
 *   1. Affine shift: WLOG A_0 = 0.
 *   2. GL_4(F_2) x GL_4(F_2): WLOG A_1 is one of the 4 canonical rank matrices
 *      diag(1,0,0,0), diag(1,1,0,0), diag(1,1,1,0), diag(1,1,1,1).
 *   3. Stabilizer of A_1 in GL_4 x GL_4: WLOG A_2 is a canonical orbit representative.
 *   4. k=1 minors => A_5 = A_1 ^ A_2 ^ A_3 ^ A_4 = D ^ A_4 (D = A_1 ^ A_2 ^ A_3).
 *   5. k=2 minors => 36 linear equations L(D) * A_4 = rhs over F_2.
 */

typedef struct {
    uint64_t m2; /* 36 bits: all 2x2 minors */
    uint32_t m3; /* 16 bits: all 3x3 minors */
    uint8_t  m4; /*  1 bit : 4x4 det */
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
        for (int j = 0; j < 3; j++) {
            m[i][j] = (row >> cs[j]) & 1;
        }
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
        for (int i = col; i < 4; i++) {
            if (r[i] & bit) { piv = i; break; }
        }
        if (piv == -1) return 0;
        if (piv != col) { uint8_t tmp = r[col]; r[col] = r[piv]; r[piv] = tmp; }
        for (int i = col + 1; i < 4; i++) {
            if (r[i] & bit) r[i] ^= r[col];
        }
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
                        uint8_t d = det2((row0 >> c0) & 1, (row0 >> c1) & 1,
                                         (row1 >> c0) & 1, (row1 >> c1) & 1);
                        if (d) m2 |= (1ULL << idx);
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
                if (det3(mat, rs[0], rs[1], rs[2], cs[0], cs[1], cs[2])) {
                    m3 |= (1u << idx3);
                }
                idx3++;
            }
        }
        plucker[x].m2 = m2;
        plucker[x].m3 = m3;
        plucker[x].m4 = det4(mat);
    }
}

/* Linear solver data for L(D) * X = rhs (36 equations, 16 variables) */
typedef struct {
    uint8_t rank;
    uint8_t null_dim;
    uint8_t piv_col[16];     /* pivot variable index for each reduced eq 0..rank-1 */
    uint64_t inv_row[16];    /* 36-bit mask: which rhs bits XOR to give pivot var value */
    uint64_t check_row[36];  /* 36-bit masks: 36 - rank consistency checks */
    uint8_t num_checks;
    uint16_t null_basis[16]; /* nullspace basis vectors in F_2^{16} */
} LinearSolver;

static LinearSolver solvers[65536];

static inline uint8_t parity64(uint64_t x) {
    return (uint8_t)(__builtin_parityll(x));
}

static void init_solvers(void) {
    for (uint32_t d = 0; d < 65536; d++) {
        uint16_t D = (uint16_t)d;
        /* Build 36 rows of 16-bit coefficients + 36-bit identity augmentation */
        uint16_t A[36];
        uint64_t Aug[36];
        int idx = 0;
        for (int r0 = 0; r0 < 4; r0++) {
            for (int r1 = r0 + 1; r1 < 4; r1++) {
                for (int c0 = 0; c0 < 4; c0++) {
                    for (int c1 = c0 + 1; c1 < 4; c1++) {
                        uint8_t d00 = (uint8_t)((D >> (4 * r0 + c0)) & 1);
                        uint8_t d01 = (uint8_t)((D >> (4 * r0 + c1)) & 1);
                        uint8_t d10 = (uint8_t)((D >> (4 * r1 + c0)) & 1);
                        uint8_t d11 = (uint8_t)((D >> (4 * r1 + c1)) & 1);
                        uint16_t mask = 0;
                        if (d11) mask |= (uint16_t)(1u << (4 * r0 + c0));
                        if (d00) mask |= (uint16_t)(1u << (4 * r1 + c1));
                        if (d10) mask |= (uint16_t)(1u << (4 * r0 + c1));
                        if (d01) mask |= (uint16_t)(1u << (4 * r1 + c0));
                        A[idx] = mask;
                        Aug[idx] = 1ULL << idx;
                        idx++;
                    }
                }
            }
        }
        /* Gaussian elimination (RREF) */
        int row = 0;
        uint8_t is_piv[16];
        memset(is_piv, 0, sizeof(is_piv));
        LinearSolver *S = &solvers[d];
        for (int col = 0; col < 16 && row < 36; col++) {
            uint16_t bit = (uint16_t)(1u << col);
            int piv = -1;
            for (int r = row; r < 36; r++) {
                if (A[r] & bit) { piv = r; break; }
            }
            if (piv == -1) continue;
            if (piv != row) {
                uint16_t ta = A[row]; A[row] = A[piv]; A[piv] = ta;
                uint64_t tg = Aug[row]; Aug[row] = Aug[piv]; Aug[piv] = tg;
            }
            for (int r = 0; r < 36; r++) {
                if (r != row && (A[r] & bit)) {
                    A[r] ^= A[row];
                    Aug[r] ^= Aug[row];
                }
            }
            S->piv_col[row] = (uint8_t)col;
            is_piv[col] = 1;
            row++;
        }
        S->rank = (uint8_t)row;
        for (int r = 0; r < row; r++) {
            S->inv_row[r] = Aug[r];
        }
        S->num_checks = (uint8_t)(36 - row);
        for (int r = row; r < 36; r++) {
            S->check_row[r - row] = Aug[r];
        }
        /* Nullspace basis */
        uint8_t nd = 0;
        for (int col = 0; col < 16; col++) {
            if (!is_piv[col]) {
                uint16_t vec = (uint16_t)(1u << col);
                for (int r = 0; r < row; r++) {
                    if ((A[r] >> col) & 1) {
                        vec |= (uint16_t)(1u << S->piv_col[r]);
                    }
                }
                S->null_basis[nd++] = vec;
            }
        }
        S->null_dim = nd;
    }
}

/* Matrix multiplication over F_2 (4x4) */
static uint16_t mul4(uint16_t A, uint16_t B) {
    uint16_t C = 0;
    for (int i = 0; i < 4; i++) {
        uint8_t rowA = (uint8_t)((A >> (4 * i)) & 0xF);
        uint8_t rowC = 0;
        for (int k = 0; k < 4; k++) {
            if ((rowA >> k) & 1) {
                rowC ^= (uint8_t)((B >> (4 * k)) & 0xF);
            }
        }
        C |= (uint16_t)(rowC << (4 * i));
    }
    return C;
}

static uint16_t transpose4(uint16_t A) {
    uint16_t T = 0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            if ((A >> (4 * i + j)) & 1) {
                T |= (uint16_t)(1u << (4 * j + i));
            }
        }
    }
    return T;
}

/* Generate GL_4(F_2) */
static uint16_t gl4[20160];
static int gl4_count = 0;

static void init_gl4(void) {
    gl4_count = 0;
    for (uint32_t x = 0; x < 65536; x++) {
        if (plucker[x].m4) {
            gl4[gl4_count++] = (uint16_t)x;
        }
    }
}

/* Compute orbits of A_2 under Stab_{GL4 x GL4}(A_1) (plus transpose since A_1 is symmetric) */
static int compute_a2_orbits(uint16_t A1, uint16_t *reps) {
    /*
     * To find Stab(A_1) cleanly and fast without enumerating 20160^2 pairs:
     * For A_1 = diag(1,...,1,0,...,0) of rank r:
     * P * A_1 * Q = A_1  <=>  P * A_1 = A_1 * Q^{-1}.
     * In fact, we can generate a small set of generators of Stab(A_1) and run BFS!
     * Let's verify generators for block form A_1 = [[I_r, 0], [0, 0]]:
     * P = [[P11, P12], [0, P22]], Q = [[P11^{-1}, 0], [Q21, Q22]]!
     * Check: [[P11, P12],[0, P22]] * [[I_r, 0],[0,0]] * [[P11^{-1}, 0],[Q21, Q22]]
     *      = [[P11, 0],[0, 0]] * [[P11^{-1}, 0],[Q21, Q22]] = [[I_r, 0],[0, 0]]!
     * Every element of Stab(A_1) has this EXACT form!
     * Generators:
     *   (a) P11 in GL_r, Q11 = P11^{-1} (generated by row swaps & row adds in 0..r-1, paired with inverse col ops)
     *   (b) P22 in GL_{4-r} (row swaps & row adds in r..3, Q = I)
     *   (c) Q22 in GL_{4-r} (col swaps & col adds in r..3, P = I)
     *   (d) P12 arbitrary (add row j >= r to row i < r, Q = I)
     *   (e) Q21 arbitrary (add col j >= r to col i < r, P = I)
     *   (f) Transpose A_2 -> A_2^T (since A_1^T = A_1).
     */
    int r = 0;
    for (int i = 0; i < 4; i++) if ((A1 >> (4 * i + i)) & 1) r++;

    uint16_t genP[64], genQ[64];
    int ngen = 0;
    uint16_t I4 = 0x8421;

    /* (a) P11 elementary matrices + inverse Q11 */
    for (int i = 0; i < r; i++) {
        for (int j = 0; j < r; j++) {
            if (i == j) continue;
            uint16_t E = I4 ^ (uint16_t)(1u << (4 * i + j));
            /* Over F_2, E^{-1} = E */
            genP[ngen] = E; genQ[ngen] = E; ngen++;
        }
    }
    /* (b) P22 elementary matrices */
    for (int i = r; i < 4; i++) {
        for (int j = r; j < 4; j++) {
            if (i == j) continue;
            uint16_t E = I4 ^ (uint16_t)(1u << (4 * i + j));
            genP[ngen] = E; genQ[ngen] = I4; ngen++;
        }
    }
    /* (c) Q22 elementary matrices */
    for (int i = r; i < 4; i++) {
        for (int j = r; j < 4; j++) {
            if (i == j) continue;
            uint16_t E = I4 ^ (uint16_t)(1u << (4 * i + j));
            genP[ngen] = I4; genQ[ngen] = E; ngen++;
        }
    }
    /* (d) P12 elementary matrices: add row j>=r to row i<r */
    for (int i = 0; i < r; i++) {
        for (int j = r; j < 4; j++) {
            uint16_t E = I4 ^ (uint16_t)(1u << (4 * i + j));
            genP[ngen] = E; genQ[ngen] = I4; ngen++;
        }
    }
    /* (e) Q21 elementary matrices: add col j>=r to col i<r (right mult by E with 1 at (j, i)) */
    for (int i = 0; i < r; i++) {
        for (int j = r; j < 4; j++) {
            uint16_t E = I4 ^ (uint16_t)(1u << (4 * j + i));
            genP[ngen] = I4; genQ[ngen] = E; ngen++;
        }
    }

    /* Verify all generators actually stabilize A1 */
    for (int g = 0; g < ngen; g++) {
        if (mul4(mul4(genP[g], A1), genQ[g]) != A1) {
            fprintf(stderr, "Generator bug for r=%d g=%d!\n", r, g);
            exit(1);
        }
    }

    static uint8_t vis[65536];
    static uint16_t queue[65536];
    memset(vis, 0, sizeof(vis));
    vis[0] = 1;
    vis[A1] = 1;

    int nreps = 0;
    for (uint32_t x = 1; x < 65536; x++) {
        if (vis[x]) continue;
        reps[nreps++] = (uint16_t)x;
        int head = 0, tail = 0;
        vis[x] = 1;
        queue[tail++] = (uint16_t)x;
        while (head < tail) {
            uint16_t cur = queue[head++];
            uint16_t tr = transpose4(cur);
            if (!vis[tr]) { vis[tr] = 1; queue[tail++] = tr; }
            for (int g = 0; g < ngen; g++) {
                uint16_t nxt = mul4(mul4(genP[g], cur), genQ[g]);
                if (!vis[nxt]) { vis[nxt] = 1; queue[tail++] = nxt; }
            }
        }
    }
    return nreps;
}

int main(void) {
    init_plucker();
    init_solvers();
    init_gl4();
    printf("Initialized Plucker (65536) and LinearSolvers. |GL4| = %d\n", gl4_count);

    /* Sanity check: verify solver null_dim distribution */
    int nd_cnt[17] = {0};
    for (int d = 0; d < 65536; d++) nd_cnt[solvers[d].null_dim]++;
    printf("Nullspace dim distribution of L(D):");
    for (int i = 0; i <= 16; i++) if (nd_cnt[i]) printf(" dim%d:%d", i, nd_cnt[i]);
    printf("\n");

    uint16_t A1_cands[4] = { 0x0001, 0x0021, 0x0421, 0x8421 };
    uint16_t reps[65536];
    long long total_checked = 0;
    long long total_m2_hits = 0;
    long long total_solutions = 0;

    for (int rk = 0; rk < 4; rk++) {
        uint16_t A1 = A1_cands[rk];
        int nreps = compute_a2_orbits(A1, reps);
        printf("Rank %d (A1=0x%04x): %d orbits for A2\n", rk + 1, A1, nreps);
        fflush(stdout);

        Plucker4 p1 = plucker[A1];
        for (int oi = 0; oi < nreps; oi++) {
            uint16_t A2 = reps[oi];
            Plucker4 p12;
            p12.m2 = p1.m2 ^ plucker[A2].m2;
            p12.m3 = p1.m3 ^ plucker[A2].m3;
            p12.m4 = p1.m4 ^ plucker[A2].m4;
            uint16_t C = A1 ^ A2;

            for (uint32_t a3 = 1; a3 < 65536; a3++) {
                if (a3 == A1 || a3 == A2) continue;
                uint16_t A3 = (uint16_t)a3;
                uint16_t D = C ^ A3;
                LinearSolver *S = &solvers[D];
                uint64_t rhs = p12.m2 ^ plucker[A3].m2 ^ plucker[D].m2;

                total_checked++;
                /* Consistency checks */
                int ok = 1;
                for (int c = 0; c < S->num_checks; c++) {
                    if (parity64(S->check_row[c] & rhs)) { ok = 0; break; }
                }
                if (!ok) continue;

                /* Particular solution */
                uint16_t x0 = 0;
                for (int r = 0; r < S->rank; r++) {
                    if (parity64(S->inv_row[r] & rhs)) {
                        x0 |= (uint16_t)(1u << S->piv_col[r]);
                    }
                }
                /* Iterate over nullspace */
                uint32_t nsol = 1u << S->null_dim;
                uint32_t m3_base = p12.m3 ^ plucker[A3].m3;
                uint8_t m4_base = p12.m4 ^ plucker[A3].m4;
                for (uint32_t mask = 0; mask < nsol; mask++) {
                    uint16_t A4 = x0;
                    for (int b = 0; b < S->null_dim; b++) {
                        if ((mask >> b) & 1) A4 ^= S->null_basis[b];
                    }
                    uint16_t A5 = D ^ A4;
                    if (A4 >= A5) continue; /* deduplicate pair */
                    if (A4 == 0 || A4 == A1 || A4 == A2 || A4 == A3) continue;
                    if (A5 == 0 || A5 == A1 || A5 == A2 || A5 == A3) continue;
                    total_m2_hits++;

                    if ((m3_base ^ plucker[A4].m3 ^ plucker[A5].m3) == 0 &&
                        (m4_base ^ plucker[A4].m4 ^ plucker[A5].m4) == 1) {
                        total_solutions++;
                        printf("SOLUTION FOUND! A0=0 A1=%04x A2=%04x A3=%04x A4=%04x A5=%04x\n",
                               A1, A2, A3, A4, A5);
                    }
                }
            }
        }
    }

    printf("\nEXHAUSTIVE m=4, t=6 RESULT:\n");
    printf("  Total (A1, A2_orbit, A3) triples checked: %lld\n", total_checked);
    printf("  Total k=2 minor matches (distinct A4<A5): %lld\n", total_m2_hits);
    printf("  Total full solutions found:               %lld\n", total_solutions);
    return 0;
}
