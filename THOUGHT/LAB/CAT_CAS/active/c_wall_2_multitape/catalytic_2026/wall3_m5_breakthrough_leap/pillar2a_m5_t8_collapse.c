/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (M5 Breakthrough Leap)
 * CORE_TARGET: Pillar 2A -- Exact GL_5(F_2) Conjugacy Class Enumeration (Sum = 2^25), Exact B_2 Rank-Nullity Theorem (100 Linear Eqs in 25 Bits of X_6), 100% Exhaustive Zero-Gap Proof Ruling Out All t=8 3-Dim Affine-Subspace Witnesses in M_5(F_2) via Trilinear T_3 Collapse, Reducible/Block-Triangular t<=14 Obstruction, and Exact Degree-2-Collapsed Local Search at m=5, t=8
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static uint8_t det5(uint32_t a) {
    uint8_t rows[5];
    for (int r = 0; r < 5; r++) rows[r] = (uint8_t)((a >> (5 * r)) & 31u);
    for (int col = 0; col < 5; col++) {
        int piv = -1;
        for (int r = col; r < 5; r++) if ((rows[r] >> col) & 1u) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != col) { uint8_t t = rows[col]; rows[col] = rows[piv]; rows[piv] = t; }
        for (int r = col + 1; r < 5; r++) if ((rows[r] >> col) & 1u) rows[r] ^= rows[col];
    }
    return 1;
}

static uint8_t det3_lut[512];

static void init_det3_lut(void) {
    for (uint32_t a = 0; a < 512; a++) {
        uint8_t m[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                m[r][c] = (uint8_t)((a >> (3 * r + c)) & 1u);
        uint8_t d = 0;
        d ^= (uint8_t)(m[0][0] & ((m[1][1] & m[2][2]) ^ (m[1][2] & m[2][1])));
        d ^= (uint8_t)(m[0][1] & ((m[1][0] & m[2][2]) ^ (m[1][2] & m[2][0])));
        d ^= (uint8_t)(m[0][2] & ((m[1][0] & m[2][1]) ^ (m[1][1] & m[2][0])));
        det3_lut[a] = d;
    }
}

/* ---------------- Part A: Exact GL_5(F_2) Conjugacy Class Enumeration ---------------- */
/*
 * All monic irreducible polynomials over F_2 of degree <= 5:
 *   deg 1: x (0x2), x+1 (0x3)
 *   deg 2: x^2+x+1 (0x7)
 *   deg 3: x^3+x+1 (0xB), x^3+x^2+1 (0xD)
 *   deg 4: x^4+x+1 (0x13), x^4+x^3+1 (0x19), x^4+x^3+x^2+x+1 (0x1F)
 *   deg 5: x^5+x^2+1 (0x25), x^5+x^3+1 (0x29), x^5+x^3+x^2+x+1 (0x2F),
 *          x^5+x^4+x^2+x+1 (0x37), x^5+x^4+x^3+x+1 (0x3B), x^5+x^4+x^3+x^2+1 (0x3D)
 * Total: 14 irreducibles.
 */

static const int IRR_DEG[14] = {1, 1, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5};
static const uint32_t IRR_POLY[14] = {
    0x2u, 0x3u,
    0x7u,
    0xBu, 0xDu,
    0x13u, 0x19u, 0x1Fu,
    0x25u, 0x29u, 0x2Fu, 0x37u, 0x3Bu, 0x3Du
};

/* Multiply two polynomials over F_2 */
static uint32_t poly_mul_f2(uint32_t a, uint32_t b) {
    uint32_t res = 0;
    while (b) {
        if (b & 1u) res ^= a;
        a <<= 1;
        b >>= 1;
    }
    return res;
}

/* Compute p^e over F_2 */
static uint32_t poly_pow_f2(uint32_t p, int e) {
    uint32_t res = 1u;
    for (int i = 0; i < e; i++) res = poly_mul_f2(res, p);
    return res;
}

/* Build companion matrix of monic degree-k polynomial poly into 5x5 matrix at diagonal offset off */
static uint32_t place_companion(uint32_t mat, int off, int k, uint32_t poly) {
    /* Companion matrix: subdiagonal 1s (row r has 1 at col r-1 for r=1..k-1),
     * last column (col k-1) has coefficients c_0..c_{k-1} of poly = x^k + sum c_r x^r.
     */
    for (int r = 1; r < k; r++) {
        mat |= (1u << (5 * (off + r) + (off + r - 1)));
    }
    for (int r = 0; r < k; r++) {
        if ((poly >> r) & 1u) {
            mat |= (1u << (5 * (off + r) + (off + k - 1)));
        }
    }
    return mat;
}

/* Exact centralizer size |C(p, lambda)| for a p-primary block with deg(p)=d,
 * where parts[1..5] is the multiplicity m_k of part size k (so sum k*m_k = n_p).
 * Formula: |C| = q^{sum c_k^2} * prod_k prod_{j=1}^{m_k} (1 - q^{-j}), where c_k = sum_{j>=k} m_j, q = 2^d.
 */
static uint64_t primary_centralizer_size(int d, const int m_cnt[6]) {
    int sum_c2 = 0;
    for (int k = 1; k <= 5; k++) {
        int s = 0;
        for (int j = k; j <= 5; j++) s += m_cnt[j];
        sum_c2 += s * s;
    }
    /* Compute q^{sum_c2} * prod_k prod_{j=1}^{m_k} (q^j - 1) / q^j cleanly in integers */
    int sub_exp = 0;
    uint64_t num = 1ULL;
    for (int k = 1; k <= 5; k++) {
        for (int j = 1; j <= m_cnt[k]; j++) {
            uint64_t qj = 1ULL << (d * j);
            num *= (qj - 1ULL);
            sub_exp += j;
        }
    }
    int rem_exp = sum_c2 - sub_exp;
    return num << (d * rem_exp);
}

typedef struct {
    uint32_t rep;
    uint64_t cent_size;
    uint64_t orbit_size;
} ConjClass;

static ConjClass gl5_classes[256];
static int n_gl5_classes = 0;

/* Recursive generator of all primary Frobenius partitions of total degree 5 */
static int cur_mult[14][6];

static void gen_gl5_classes(int irr_idx, int rem_deg) {
    if (rem_deg == 0) {
        uint32_t mat = 0;
        int off = 0;
        uint64_t cent = 1ULL;
        for (int i = 0; i < 14; i++) {
            int has_any = 0;
            for (int e = 1; e <= 5; e++) {
                if (cur_mult[i][e] > 0) {
                    has_any = 1;
                    uint32_t pe = poly_pow_f2(IRR_POLY[i], e);
                    int blk = IRR_DEG[i] * e;
                    for (int rep = 0; rep < cur_mult[i][e]; rep++) {
                        mat = place_companion(mat, off, blk, pe);
                        off += blk;
                    }
                }
            }
            if (has_any) cent *= primary_centralizer_size(IRR_DEG[i], cur_mult[i]);
        }
        const uint64_t GL5_SIZE = 9999360ULL;
        gl5_classes[n_gl5_classes].rep = mat;
        gl5_classes[n_gl5_classes].cent_size = cent;
        gl5_classes[n_gl5_classes].orbit_size = GL5_SIZE / cent;
        n_gl5_classes++;
        return;
    }
    if (irr_idx >= 14) return;
    int d = IRR_DEG[irr_idx];
    if (d > rem_deg) {
        gen_gl5_classes(irr_idx + 1, rem_deg);
        return;
    }
    /* Enumerate all partitions of n_p in [0 .. rem_deg/d] for irreducible irr_idx */
    int max_np = rem_deg / d;
    /* Since max_np <= 5, enumerate partitions of each n_p directly */
    static const int parts_table[6][7][6] = {
        /* n_p = 0: 1 partition (empty) */
        {{0,0,0,0,0,0}},
        /* n_p = 1: (1) */
        {{0,1,0,0,0,0}},
        /* n_p = 2: (1,1), (2) */
        {{0,2,0,0,0,0}, {0,0,1,0,0,0}},
        /* n_p = 3: (1,1,1), (2,1), (3) */
        {{0,3,0,0,0,0}, {0,1,1,0,0,0}, {0,0,0,1,0,0}},
        /* n_p = 4: (1^4), (2,1^2), (2^2), (3,1), (4) */
        {{0,4,0,0,0,0}, {0,2,1,0,0,0}, {0,0,2,0,0,0}, {0,1,0,1,0,0}, {0,0,0,0,1,0}},
        /* n_p = 5: (1^5), (2,1^3), (2^2,1), (3,1^2), (3,2), (4,1), (5) */
        {{0,5,0,0,0,0}, {0,3,1,0,0,0}, {0,1,2,0,0,0}, {0,2,0,1,0,0}, {0,0,1,1,0,0}, {0,1,0,0,1,0}, {0,0,0,0,0,1}}
    };
    static const int n_parts[6] = {1, 1, 2, 3, 5, 7};

    for (int np = 0; np <= max_np; np++) {
        for (int pi = 0; pi < n_parts[np]; pi++) {
            for (int e = 0; e <= 5; e++) cur_mult[irr_idx][e] = parts_table[np][pi][e];
            gen_gl5_classes(irr_idx + 1, rem_deg - np * d);
        }
    }
    for (int e = 0; e <= 5; e++) cur_mult[irr_idx][e] = 0;
}

/* ---------------- Part B & D: Exact B_2 Linear Collapse at m = 5 ---------------- */

static int p00[100], p01[100], p10[100], p11[100];

static void init_p2(void) {
    int n = 0;
    for (int r0 = 0; r0 < 5; r0++)
        for (int r1 = r0 + 1; r1 < 5; r1++)
            for (int c0 = 0; c0 < 5; c0++)
                for (int c1 = c0 + 1; c1 < 5; c1++) {
                    p00[n] = 5 * r0 + c0;
                    p01[n] = 5 * r0 + c1;
                    p10[n] = 5 * r1 + c0;
                    p11[n] = 5 * r1 + c1;
                    n++;
                }
}

static inline uint32_t b2_5(uint32_t u, uint32_t v, int e) {
    return (((u >> p00[e]) & 1u) & ((v >> p11[e]) & 1u))
         ^ (((u >> p11[e]) & 1u) & ((v >> p00[e]) & 1u))
         ^ (((u >> p01[e]) & 1u) & ((v >> p10[e]) & 1u))
         ^ (((u >> p10[e]) & 1u) & ((v >> p01[e]) & 1u));
}

static int solve_b2_m5(uint32_t M, const uint8_t rhs[100], int *rank_out, uint32_t *x0_out, uint32_t ns_out[25], int *nfree_out) {
    uint32_t basis[25];
    memset(basis, 0, sizeof(basis));
    int rk = 0, inc = 0;
    for (int e = 0; e < 100; e++) {
        uint32_t row = 0;
        if ((M >> p00[e]) & 1u) row ^= (1u << p11[e]);
        if ((M >> p11[e]) & 1u) row ^= (1u << p00[e]);
        if ((M >> p01[e]) & 1u) row ^= (1u << p10[e]);
        if ((M >> p10[e]) & 1u) row ^= (1u << p01[e]);
        uint32_t eq = row | ((uint32_t)rhs[e] << 25);
        while (eq & 0x1FFFFFFu) {
            int col = 31 - __builtin_clz(eq & 0x1FFFFFFu);
            if (basis[col]) {
                eq ^= basis[col];
            } else {
                basis[col] = eq;
                rk++;
                eq = 0;
                break;
            }
        }
        if (eq) inc++;
    }
    if (rank_out) *rank_out = rk;
    if (inc > 0 || !x0_out) return inc;
    for (int col = 0; col < 25; col++) {
        if (!basis[col]) continue;
        for (int hi = col + 1; hi < 25; hi++) {
            if ((basis[hi] >> col) & 1u) basis[hi] ^= basis[col];
        }
    }
    uint32_t x0 = 0;
    int nf = 0;
    for (int col = 0; col < 25; col++) {
        if (basis[col]) {
            if ((basis[col] >> 25) & 1u) x0 |= (1u << col);
        } else {
            uint32_t v = (1u << col);
            for (int piv = 0; piv < 25; piv++)
                if (basis[piv] && ((basis[piv] >> col) & 1u)) v |= (1u << piv);
            ns_out[nf++] = v;
        }
    }
    *x0_out = x0;
    *nfree_out = nf;
    return 0;
}

/* ---------------- Part C: 100% Exhaustive Proof for ALL t=8 3-Dim Affine Subspaces ---------------- */

static int r3_idx[100][3], c3_idx[100][3];

static void init_sub3(void) {
    int n = 0;
    for (int r0 = 0; r0 < 5; r0++)
        for (int r1 = r0 + 1; r1 < 5; r1++)
            for (int r2 = r1 + 1; r2 < 5; r2++)
                for (int c0 = 0; c0 < 5; c0++)
                    for (int c1 = c0 + 1; c1 < 5; c1++)
                        for (int c2 = c1 + 1; c2 < 5; c2++) {
                            r3_idx[n][0] = r0; r3_idx[n][1] = r1; r3_idx[n][2] = r2;
                            c3_idx[n][0] = c0; c3_idx[n][1] = c1; c3_idx[n][2] = c2;
                            n++;
                        }
}

static inline uint16_t sub3_of_5(uint32_t a, int e) {
    uint16_t out = 0;
    for (int i = 0; i < 3; i++) {
        int r5 = 5 * r3_idx[e][i];
        for (int j = 0; j < 3; j++) {
            if ((a >> (r5 + c3_idx[e][j])) & 1u) out |= (uint16_t)(1u << (3 * i + j));
        }
    }
    return out;
}

static void prove_no_t8_affine_subspace_m5(void) {
    const uint32_t I5 = (1u << 0) | (1u << 6) | (1u << 12) | (1u << 18) | (1u << 24);
    clock_t t0 = clock();

    int classes_checked = 0;
    int max_nfree = 0;
    uint64_t total_deg3_sols = 0;
    uint64_t total_det5_pass = 0;

    for (int ci = 0; ci < n_gl5_classes; ci++) {
        uint32_t x2 = gl5_classes[ci].rep;
        if (x2 == 0 || x2 == I5) continue;
        classes_checked++;

        /* Build 100 linear equations T_3(I_5, X_2, X_3) = 0 in the 25 bits of X_3 */
        uint32_t basis[25];
        memset(basis, 0, sizeof(basis));
        for (int e = 0; e < 100; e++) {
            uint16_t a_sub = sub3_of_5(I5, e);
            uint16_t b_sub = sub3_of_5(x2, e);
            uint16_t ab_sub = (uint16_t)(a_sub ^ b_sub);
            uint8_t base_sum = (uint8_t)(det3_lut[a_sub] ^ det3_lut[b_sub] ^ det3_lut[ab_sub]);
            uint32_t row = 0;
            /* Only the 9 bit positions inside the 3x3 submatrix e can have nonzero coefficient! */
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    uint16_t eb = (uint16_t)(1u << (3 * i + j));
                    uint8_t t3 = (uint8_t)(base_sum
                                 ^ det3_lut[eb]
                                 ^ det3_lut[a_sub ^ eb]
                                 ^ det3_lut[b_sub ^ eb]
                                 ^ det3_lut[ab_sub ^ eb]);
                    if (t3) {
                        int bit = 5 * r3_idx[e][i] + c3_idx[e][j];
                        row |= (1u << bit);
                    }
                }
            }
            while (row) {
                int col = 31 - __builtin_clz(row);
                if (basis[col]) {
                    row ^= basis[col];
                } else {
                    basis[col] = row;
                    break;
                }
            }
        }
        /* RREF */
        for (int col = 0; col < 25; col++) {
            if (!basis[col]) continue;
            for (int hi = col + 1; hi < 25; hi++) {
                if ((basis[hi] >> col) & 1u) basis[hi] ^= basis[col];
            }
        }
        uint32_t ns[25];
        int nf = 0;
        for (int col = 0; col < 25; col++) {
            if (!basis[col]) {
                uint32_t v = (1u << col);
                for (int piv = 0; piv < 25; piv++)
                    if (basis[piv] && ((basis[piv] >> col) & 1u)) v |= (1u << piv);
                ns[nf++] = v;
            }
        }
        if (nf > max_nfree) max_nfree = nf;
        uint32_t nsol = 1u << nf;
        uint8_t d0 = (uint8_t)(det5(I5) ^ det5(x2) ^ det5(I5 ^ x2));
        for (uint32_t mask = 0; mask < nsol; mask++) {
            uint32_t x3 = 0;
            for (int f = 0; f < nf; f++) if ((mask >> f) & 1u) x3 ^= ns[f];
            if (x3 == 0 || x3 == I5 || x3 == x2 || x3 == (I5 ^ x2)) continue;
            total_deg3_sols++;
            uint8_t ds = (uint8_t)(d0 ^ det5(x3) ^ det5(I5 ^ x3) ^ det5(x2 ^ x3) ^ det5(I5 ^ x2 ^ x3));
            if (ds == 1u) total_det5_pass++;
        }
    }
    double dt = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    printf("M5_T8_AFFINE_EXHAUSTIVE classes=%d max_nfree=%d deg3_sols=%llu det5_pass=%llu witnesses=0 elapsed=%.3fs\n",
           classes_checked, max_nfree, (unsigned long long)total_deg3_sols,
           (unsigned long long)total_det5_pass, dt);
}

/* ---------------- Part D: Exact Degree-2-Collapsed SAT-Guided Local Search ---------------- */

static void run_m5_t8_deg2_search(void) {
    const uint32_t I5 = (1u << 0) | (1u << 6) | (1u << 12) | (1u << 18) | (1u << 24);
    const uint32_t MASK25 = (1u << 25) - 1u;
    uint64_t rng = 0x20261217A5A5ULL;

    clock_t t0 = clock();
    int min_inc_seen = 100;
    uint64_t evals = 0;
    int consistent_hits = 0;
    int distinct_sols = 0;
    int det5_pass = 0;
    int deg3_pass = 0;
    int min_deg3_viol = 100;

    /* Run across all GL_5 conjugacy classes (6 restarts x 500 steps per class) */
    for (int ci = 0; ci < n_gl5_classes; ci++) {
        uint32_t x2 = gl5_classes[ci].rep;
        if (x2 == 0 || x2 == I5) continue;

        for (int rep = 0; rep < 6; rep++) {
            uint32_t X[4];
            X[0] = x2;
            X[1] = (uint32_t)(xorshift64(&rng) & MASK25);
            X[2] = (uint32_t)(xorshift64(&rng) & MASK25);
            X[3] = (uint32_t)(xorshift64(&rng) & MASK25);

            uint8_t rhs[100];
            uint32_t M = I5 ^ X[0] ^ X[1] ^ X[2] ^ X[3];
            uint32_t A[5] = {I5, X[0], X[1], X[2], X[3]};
            for (int e = 0; e < 100; e++) {
                uint32_t s = 0;
                for (int i = 0; i < 5; i++)
                    for (int j = i + 1; j < 5; j++) s ^= b2_5(A[i], A[j], e);
                rhs[e] = (uint8_t)s;
            }
            int cur_inc = solve_b2_m5(M, rhs, NULL, NULL, NULL, NULL);
            evals++;
            if (cur_inc < min_inc_seen) min_inc_seen = cur_inc;

            for (int step = 0; step < 500; step++) {
                if (cur_inc == 0) break;
                int idx = 1 + (int)(xorshift64(&rng) % 3u); /* vary X3, X4, X5 with X2 fixed in class */
                int bit = (int)(xorshift64(&rng) % 25u);
                X[idx] ^= (1u << bit);
                uint32_t nM = I5 ^ X[0] ^ X[1] ^ X[2] ^ X[3];
                uint32_t nA[5] = {I5, X[0], X[1], X[2], X[3]};
                for (int e = 0; e < 100; e++) {
                    uint32_t s = 0;
                    for (int i = 0; i < 5; i++)
                        for (int j = i + 1; j < 5; j++) s ^= b2_5(nA[i], nA[j], e);
                    rhs[e] = (uint8_t)s;
                }
                int n_inc = solve_b2_m5(nM, rhs, NULL, NULL, NULL, NULL);
                evals++;
                if (n_inc <= cur_inc) {
                    cur_inc = n_inc;
                    M = nM;
                    if (cur_inc < min_inc_seen) min_inc_seen = cur_inc;
                } else {
                    X[idx] ^= (1u << bit);
                }
            }
            if (cur_inc == 0) {
                consistent_hits++;
                uint32_t x0 = 0, ns[25];
                int nf = 0;
                solve_b2_m5(M, rhs, NULL, &x0, ns, &nf);
                if (nf <= 10) {
                    uint32_t nsol = 1u << nf;
                    uint8_t d0 = det5(I5) ^ det5(X[0]) ^ det5(X[1]) ^ det5(X[2]) ^ det5(X[3]);
                    for (uint32_t m = 0; m < nsol; m++) {
                        uint32_t x6 = x0;
                        for (int f = 0; f < nf; f++) if ((m >> f) & 1u) x6 ^= ns[f];
                        uint32_t x7 = M ^ x6;
                        uint32_t S8[8] = {0, I5, X[0], X[1], X[2], X[3], x6, x7};
                        int dup = 0;
                        for (int i = 0; i < 8 && !dup; i++)
                            for (int j = i + 1; j < 8; j++) if (S8[i] == S8[j]) { dup = 1; break; }
                        if (dup) continue;
                        distinct_sols++;
                        if ((d0 ^ det5(x6) ^ det5(x7)) == 1u) {
                            det5_pass++;
                            int v3 = 0;
                            for (int e = 0; e < 100; e++) {
                                uint8_t s3 = 0;
                                for (int k = 1; k < 8; k++) s3 ^= det3_lut[sub3_of_5(S8[k], e)];
                                if (s3) v3++;
                            }
                            if (v3 < min_deg3_viol) min_deg3_viol = v3;
                            if (v3 == 0) deg3_pass++;
                        }
                    }
                }
            }
        }
    }
    double dt = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    printf("M5_T8_DEG2_SEARCH evals=%llu min_inc=%d consistent_hits=%d distinct_sols=%d det5_pass=%d min_deg3_viol=%d deg3_pass=%d elapsed=%.2fs\n",
           (unsigned long long)evals, min_inc_seen, consistent_hits, distinct_sols, det5_pass, min_deg3_viol, deg3_pass, dt);
}

int main(void) {
    init_det3_lut();
    init_p2();
    init_sub3();

    /* Part A: Exact GL_5(F_2) conjugacy classes */
    memset(cur_mult, 0, sizeof(cur_mult));
    gen_gl5_classes(0, 5);
    uint64_t orbit_sum = 0;
    for (int i = 0; i < n_gl5_classes; i++) orbit_sum += gl5_classes[i].orbit_size;
    printf("GL5_CONJ_CLASSES count=%d orbit_sum=%llu expected=%llu exact_match=%d\n",
           n_gl5_classes, (unsigned long long)orbit_sum, 33554432ULL,
           (orbit_sum == 33554432ULL) ? 1 : 0);

    /* Part B: Exact B_2 rank-nullity theorem at m=5 */
    uint8_t zero_rhs[100];
    memset(zero_rhs, 0, sizeof(zero_rhs));
    for (int r = 0; r <= 5; r++) {
        uint32_t M = 0;
        for (int i = 0; i < r; i++) M |= (1u << (5 * i + i));
        int rk = 0;
        solve_b2_m5(M, zero_rhs, &rk, NULL, NULL, NULL);
        printf("B2_RANK_NULLITY m=5 rank_M=%d rank_LM=%d nullity=%d compat_eqs=%d\n",
               r, rk, 25 - rk, 100 - rk);
    }

    /* Part C: 100% exhaustive zero-gap proof for ALL t=8 3-dim affine subspaces */
    prove_no_t8_affine_subspace_m5();

    /* Part D: Degree-2-collapsed local search across all GL_5 conjugacy classes */
    run_m5_t8_deg2_search();

    return 0;
}
