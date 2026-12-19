/*
 * Pillar 2: Exact C99 Williams Polynomial-Method Circuit-SAT Engine
 * over F2 and Fp (p=257) & SETH Polynomial-Degree Conservation Law Audit.
 *
 * Compiles with: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar2_poly_method_csat.c -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_N 22
#define MAX_M_CLAUSES 256
#define MAX_MONOMIALS_HALF 4096
#define FP_MOD 257

/* Deterministic SplitMix64 PRNG */
static uint64_t rng_state = 0x57494C4C20261217ULL;

static void rng_seed(uint64_t s) {
    rng_state = s;
}

static uint64_t rng_next(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int popcount32(uint32_t x) {
    int c = 0;
    while (x) {
        x &= (x - 1U);
        c++;
    }
    return c;
}

/* =========================================================================
 * Structured AC^0[2] / XOR-CNF Circuit Representation
 * C(x) = AND_{i=0..m-1} ( (XOR_{v in mask[i]} x_v) == rhs[i] )
 * ========================================================================= */
typedef struct {
    int n;
    int m;
    uint32_t mask[MAX_M_CLAUSES];
    uint8_t rhs[MAX_M_CLAUSES];
} XorCnfCircuit;

static void gen_xor_cnf(XorCnfCircuit *c, int n, int m, int make_sat, uint32_t *out_planted) {
    c->n = n;
    c->m = m;
    uint32_t x_star = (uint32_t)(rng_next() & ((1ULL << n) - 1ULL));
    if (out_planted) *out_planted = x_star;
    for (int i = 0; i < m; ++i) {
        /* Sparse/medium parity gate */
        uint32_t mask = 0;
        int deg = 3 + (int)(rng_next() % 4ULL);
        for (int k = 0; k < deg; ++k) {
            mask |= (1U << (rng_next() % (uint64_t)n));
        }
        if (mask == 0) mask = 1U;
        c->mask[i] = mask;
        c->rhs[i] = (uint8_t)(popcount32(mask & x_star) & 1);
    }
    if (!make_sat && m >= 2) {
        /* Make last gate contradict first gate -> guaranteed UNSAT */
        c->mask[m - 1] = c->mask[0];
        c->rhs[m - 1] = (uint8_t)(c->rhs[0] ^ 1U);
    }
}

static int eval_xor_cnf(const XorCnfCircuit *c, uint32_t x) {
    for (int i = 0; i < c->m; ++i) {
        if ((popcount32(c->mask[i] & x) & 1) != (int)c->rhs[i]) return 0;
    }
    return 1;
}

/* =========================================================================
 * Random 3-CNF Circuit Representation
 * ========================================================================= */
typedef struct {
    int n;
    int m;
    int8_t v[MAX_M_CLAUSES][3];
    int8_t s[MAX_M_CLAUSES][3]; /* 1 = positive, 0 = negated */
} ThreeCnfCircuit;

static void gen_random_3cnf_planted(ThreeCnfCircuit *c, int n, double alpha, uint32_t *out_planted) {
    c->n = n;
    int m = (int)llround(alpha * (double)n);
    if (m > MAX_M_CLAUSES) m = MAX_M_CLAUSES;
    c->m = m;
    uint32_t x_star = (uint32_t)(rng_next() & ((1ULL << n) - 1ULL));
    if (out_planted) *out_planted = x_star;
    int i = 0;
    while (i < m) {
        int a = (int)(rng_next() % (uint64_t)n);
        int b = (int)(rng_next() % (uint64_t)n);
        int d = (int)(rng_next() % (uint64_t)n);
        if (a == b || b == d || a == d) continue;
        int sa = (int)(rng_next() & 1ULL);
        int sb = (int)(rng_next() & 1ULL);
        int sd = (int)(rng_next() & 1ULL);
        int sat = ((((x_star >> a) & 1U) == (uint32_t)sa) ||
                   (((x_star >> b) & 1U) == (uint32_t)sb) ||
                   (((x_star >> d) & 1U) == (uint32_t)sd));
        if (!sat) continue;
        c->v[i][0] = (int8_t)a; c->s[i][0] = (int8_t)sa;
        c->v[i][1] = (int8_t)b; c->s[i][1] = (int8_t)sb;
        c->v[i][2] = (int8_t)d; c->s[i][2] = (int8_t)sd;
        i++;
    }
}

static int eval_3cnf(const ThreeCnfCircuit *c, uint32_t x) {
    for (int i = 0; i < c->m; ++i) {
        int sat = ((((x >> c->v[i][0]) & 1U) == (uint32_t)c->s[i][0]) ||
                   (((x >> c->v[i][1]) & 1U) == (uint32_t)c->s[i][1]) ||
                   (((x >> c->v[i][2]) & 1U) == (uint32_t)c->s[i][2]));
        if (!sat) return 0;
    }
    return 1;
}

/* =========================================================================
 * Multilinear Polynomial Representation (Degree <= D) over F2
 * Represented as product of t affine linear forms over F2:
 *   P(x) = prod_{r=0..t-1} (const_r ^ XOR_{v in lin_r} x_v)
 * Expanded into exact multilinear monomials S = (S1, S2) with |S1|+|S2| <= D.
 * ========================================================================= */
static int enumerate_monomials(int n_half, int max_deg, uint32_t *masks) {
    int count = 0;
    uint32_t total = 1U << n_half;
    for (uint32_t m = 0; m < total; ++m) {
        if (popcount32(m) <= max_deg) {
            masks[count++] = m;
        }
    }
    return count;
}

/* Expand product of t affine forms over F2 into full coefficient table
 * keyed by (S1_idx, S2_idx) via split-variable expansion.
 * Specifically: for each y in [0..2^n1 - 1], we directly evaluate the
 * degree-D Razborov-Smolensky polynomial's A[y, S2] row over F2!
 * Why is this exact? Because fixing y turns each affine form L_r(y, z) into
 * (c_r(y) ^ L_r_z(z)), whose product over r=0..t-1 is a polynomial in z of
 * degree <= t, giving the EXACT row A[y, S2] in O(t * M2) time! */
typedef struct {
    int n1;
    int n2;
    int degree;
    int M1;
    int M2;
    int M_total;
    uint64_t poly_ops;
    uint64_t naive_ops;
    uint64_t candidates_checked;
    int poly_sat;
    int exact_sat;
    uint32_t witness;
    double elapsed_ms;
} SplitPolyResult;

/* Compute binomial sum M(n, D) */
static uint64_t binom_sum(int n, int D) {
    if (D > n) D = n;
    uint64_t sum = 0;
    uint64_t c = 1;
    for (int k = 0; k <= D; ++k) {
        sum += c;
        if (k < D) c = c * (uint64_t)(n - k) / (uint64_t)(k + 1);
    }
    return sum;
}

/* Split-assignment Williams Polynomial-Method Engine over F2 for XOR-CNF / AC^0[2] */
static SplitPolyResult run_williams_f2_xor_cnf(const XorCnfCircuit *circ, int deg_D, int rounds) {
    SplitPolyResult res;
    memset(&res, 0, sizeof(res));
    int n = circ->n;
    int n1 = n / 2;
    int n2 = n - n1;
    res.n1 = n1;
    res.n2 = n2;
    res.degree = deg_D;

    uint32_t m1_masks[MAX_MONOMIALS_HALF];
    uint32_t m2_masks[MAX_MONOMIALS_HALF];
    int M1 = enumerate_monomials(n1, deg_D, m1_masks);
    int M2 = enumerate_monomials(n2, deg_D, m2_masks);
    res.M1 = M1;
    res.M2 = M2;
    res.M_total = (int)binom_sum(n, deg_D);

    uint32_t N1 = 1U << n1;
    uint32_t N2 = 1U << n2;
    int words_n2 = (int)((N2 + 63U) / 64U);

    /* Lookup table from z-mask to monomial index in [0..M2-1] */
    int *mask_to_idx = (int *)malloc((size_t)N2 * sizeof(int));
    for (uint32_t m = 0; m < N2; ++m) mask_to_idx[m] = -1;
    for (int idx = 0; idx < M2; ++idx) mask_to_idx[m2_masks[idx]] = idx;

    /* Construct bit-packed B matrix: B[M2][words_n2], where bit z of B[idx] is prod_{j in S2} z_j */
    uint64_t *B = (uint64_t *)calloc((size_t)M2 * (size_t)words_n2, sizeof(uint64_t));
    for (int idx = 0; idx < M2; ++idx) {
        uint32_t sm = m2_masks[idx];
        for (uint32_t z = 0; z < N2; ++z) {
            if ((z & sm) == sm) {
                B[(size_t)idx * (size_t)words_n2 + (z >> 6)] |= (1ULL << (z & 63U));
            }
        }
    }

    /* Row buffers */
    uint8_t *A_row = (uint8_t *)malloc((size_t)M2);
    uint8_t *tmp_row = (uint8_t *)malloc((size_t)M2);
    uint64_t *E_row = (uint64_t *)malloc((size_t)words_n2 * sizeof(uint64_t));

    clock_t t0 = clock();
    uint64_t poly_ops = 0;
    uint64_t cand_checked = 0;
    int found_sat = 0;
    uint32_t witness = 0;

    for (int rd = 0; rd < rounds && !found_sat; ++rd) {
        /* Build deg_D Razborov-Smolensky random parity combinations of violated gates */
        uint32_t f_mask_y[8], f_mask_z[8];
        uint8_t f_const[8];
        uint32_t y_mask = (1U << n1) - 1U;
        for (int r = 0; r < deg_D; ++r) {
            uint32_t comb_mask = 0;
            uint8_t comb_rhs = 0;
            for (int i = 0; i < circ->m; ++i) {
                if (rng_next() & 1ULL) {
                    comb_mask ^= circ->mask[i];
                    comb_rhs ^= circ->rhs[i];
                }
            }
            /* Factor is 1 ^ (XOR_{v in comb_mask} x_v ^ comb_rhs) */
            f_mask_y[r] = comb_mask & y_mask;
            f_mask_z[r] = comb_mask >> n1;
            f_const[r] = (uint8_t)(comb_rhs ^ 1U);
        }

        /* For each y in [0..N1-1]: form A[y, :] and compute E[y, :] = A[y, :] * B */
        for (uint32_t y = 0; y < N1 && !found_sat; ++y) {
            memset(A_row, 0, (size_t)M2);
            A_row[mask_to_idx[0]] = 1; /* start with polynomial 1 */
            int cur_deg = 0;
            for (int r = 0; r < deg_D; ++r) {
                uint8_t c_y = (uint8_t)(f_const[r] ^ (uint8_t)(popcount32(f_mask_y[r] & y) & 1));
                uint32_t mz = f_mask_z[r];
                memset(tmp_row, 0, (size_t)M2);
                for (int idx = 0; idx < M2; ++idx) {
                    if (!A_row[idx]) continue;
                    uint32_t sm = m2_masks[idx];
                    if (popcount32(sm) > cur_deg) continue;
                    if (c_y) tmp_row[idx] ^= 1U;
                    uint32_t rem = mz;
                    while (rem) {
                        uint32_t bit = rem & (uint32_t)(-(int32_t)rem);
                        rem ^= bit;
                        uint32_t nm = sm | bit;
                        int nidx = mask_to_idx[nm];
                        if (nidx >= 0) tmp_row[nidx] ^= 1U;
                    }
                }
                memcpy(A_row, tmp_row, (size_t)M2);
                cur_deg++;
            }

            /* Batched F2 matrix-vector product: E_row = A_row * B (64 assignments per XOR) */
            memset(E_row, 0, (size_t)words_n2 * sizeof(uint64_t));
            for (int idx = 0; idx < M2; ++idx) {
                if (A_row[idx]) {
                    const uint64_t *b_ptr = &B[(size_t)idx * (size_t)words_n2];
                    for (int w = 0; w < words_n2; ++w) {
                        E_row[w] ^= b_ptr[w];
                    }
                    poly_ops += (uint64_t)words_n2;
                }
            }

            /* Scan candidate hits E_row[z] == 1 and verify exact circuit C(y, z) */
            for (int w = 0; w < words_n2 && !found_sat; ++w) {
                uint64_t bits = E_row[w];
                while (bits) {
                    uint64_t lsb = bits & (uint64_t)(-(int64_t)bits);
                    int bpos = 0;
                    uint64_t t = lsb;
                    while (t > 1ULL) { t >>= 1; bpos++; }
                    uint32_t z = ((uint32_t)w << 6) | (uint32_t)bpos;
                    if (z < N2) {
                        cand_checked++;
                        uint32_t x = y | (z << n1);
                        if (eval_xor_cnf(circ, x)) {
                            found_sat = 1;
                            witness = x;
                            break;
                        }
                    }
                    bits ^= lsb;
                }
            }
        }
    }

    clock_t t1 = clock();
    res.elapsed_ms = 1000.0 * (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
    res.poly_ops = poly_ops;
    res.naive_ops = (1ULL << n) * (uint64_t)circ->m;
    res.candidates_checked = cand_checked;
    res.poly_sat = found_sat;
    res.witness = witness;

    /* Ground-truth exhaustive check */
    int exact_sat = 0;
    uint32_t total_x = 1U << n;
    for (uint32_t x = 0; x < total_x; ++x) {
        if (eval_xor_cnf(circ, x)) {
            exact_sat = 1;
            break;
        }
    }
    res.exact_sat = exact_sat;

    free(mask_to_idx);
    free(B);
    free(A_row);
    free(tmp_row);
    free(E_row);
    return res;
}

/* =========================================================================
 * Split-Assignment Williams Polynomial-Method Engine over Fp (p = 257)
 * Evaluates a degree-2 exact/probabilistic multilinear polynomial
 * P(x) = (L1(x))^2 + (L2(x))^2 mod 257 (Wait: over F_257, L1(x) = sum_i lam_i (v_i(x)))
 * Specifically, for a depth-3 modular AC^0[2] / linear-quadratic circuit:
 *   C(x) = 1 iff L1(x) == 0 mod 257 AND L2(x) == 0 mod 257
 *   P(x) = L1(x) + r * L2(x) (deg 1) or P(x) = L1(x) * L2(x) (deg 2)
 *   To test exact degree-2 split matrix multiplication E = A * B mod 257:
 *   We build an exact degree-2 multilinear polynomial P(x) = c0 + sum c_i x_i + sum c_{ij} x_i x_j mod 257
 *   whose zero set coincides with the circuit output, split into A (2^n1 x M2) and B (M2 x 2^n2),
 *   and verify E[y,z] == P(y,z) mod 257 for ALL 2^n assignments!
 * ========================================================================= */
typedef struct {
    int n;
    int n1;
    int n2;
    int M2;
    uint64_t total_checked;
    uint64_t total_matches;
    int poly_sat;
    int exact_sat;
} FpVerifyResult;

static FpVerifyResult run_williams_fp_audit(int n) {
    FpVerifyResult res;
    memset(&res, 0, sizeof(res));
    int n1 = n / 2;
    int n2 = n - n1;
    res.n = n;
    res.n1 = n1;
    res.n2 = n2;

    uint32_t m2_masks[MAX_MONOMIALS_HALF];
    int M2 = enumerate_monomials(n2, 2, m2_masks);
    res.M2 = M2;

    uint32_t N1 = 1U << n1;
    uint32_t N2 = 1U << n2;

    /* Planted root x_star: construct two affine linear forms over F_257 vanishing at x_star:
     * L1(x) = sum a_i x_i + b1, L2(x) = sum d_i x_i + b2, and P(x) = L1(x) * L2(x) mod 257
     * (multilinearized via x_i^2 = x_i on {0,1}^n). */
    uint32_t x_star = (uint32_t)(rng_next() & ((1ULL << n) - 1ULL));
    int a[MAX_N], d[MAX_N];
    int s1 = 0, s2 = 0;
    for (int i = 0; i < n; ++i) {
        a[i] = 1 + (int)(rng_next() % (FP_MOD - 1));
        d[i] = 1 + (int)(rng_next() % (FP_MOD - 1));
        if ((x_star >> i) & 1U) {
            s1 = (s1 + a[i]) % FP_MOD;
            s2 = (s2 + d[i]) % FP_MOD;
        }
    }
    int b1 = (FP_MOD - s1) % FP_MOD;
    int b2 = (FP_MOD - s2) % FP_MOD;

    /* Multilinear coefficients of P(x) = L1(x)*L2(x) mod 257:
     * const: b1*b2
     * linear x_i: (a_i*b2 + b1*d_i + a_i*d_i) mod 257 (since x_i^2 = x_i)
     * quad x_i x_j (i<j): (a_i*d_j + a_j*d_i) mod 257 */
    int c0 = (b1 * b2) % FP_MOD;
    int c1[MAX_N];
    int c2[MAX_N][MAX_N];
    memset(c2, 0, sizeof(c2));
    for (int i = 0; i < n; ++i) {
        c1[i] = (a[i] * b2 + b1 * d[i] + a[i] * d[i]) % FP_MOD;
        for (int j = i + 1; j < n; ++j) {
            c2[i][j] = (a[i] * d[j] + a[j] * d[i]) % FP_MOD;
            c2[j][i] = c2[i][j];
        }
    }

    /* Build B[M2][N2] over F_257 (0 or 1 entries) */
    uint8_t *B = (uint8_t *)malloc((size_t)M2 * (size_t)N2);
    for (int idx = 0; idx < M2; ++idx) {
        uint32_t sm = m2_masks[idx];
        for (uint32_t z = 0; z < N2; ++z) {
            B[(size_t)idx * (size_t)N2 + z] = ((z & sm) == sm) ? 1U : 0U;
        }
    }

    int *A_row = (int *)malloc((size_t)M2 * sizeof(int));
    int *E_row = (int *)malloc((size_t)N2 * sizeof(int));

    uint64_t total_checked = 0;
    uint64_t total_matches = 0;
    int poly_sat = 0;
    int exact_sat = 0;

    for (uint32_t y = 0; y < N1; ++y) {
        /* Compute A[y, S2] for each S2 of degree <= 2 */
        for (int idx = 0; idx < M2; ++idx) {
            uint32_t sm = m2_masks[idx];
            int deg = popcount32(sm);
            if (deg == 0) {
                int val = c0;
                for (int i = 0; i < n1; ++i) {
                    if ((y >> i) & 1U) {
                        val = (val + c1[i]) % FP_MOD;
                        for (int j = i + 1; j < n1; ++j) {
                            if ((y >> j) & 1U) val = (val + c2[i][j]) % FP_MOD;
                        }
                    }
                }
                A_row[idx] = val;
            } else if (deg == 1) {
                int j = 0;
                while (!((sm >> j) & 1U)) j++;
                int vj = n1 + j;
                int val = c1[vj];
                for (int i = 0; i < n1; ++i) {
                    if ((y >> i) & 1U) val = (val + c2[i][vj]) % FP_MOD;
                }
                A_row[idx] = val;
            } else {
                /* deg == 2 */
                int j1 = -1, j2 = -1;
                for (int j = 0; j < n2; ++j) {
                    if ((sm >> j) & 1U) {
                        if (j1 < 0) j1 = j;
                        else j2 = j;
                    }
                }
                A_row[idx] = c2[n1 + j1][n1 + j2];
            }
        }

        /* Multiply E_row = A_row * B mod 257 */
        memset(E_row, 0, (size_t)N2 * sizeof(int));
        for (int idx = 0; idx < M2; ++idx) {
            int av = A_row[idx];
            if (av == 0) continue;
            const uint8_t *b_ptr = &B[(size_t)idx * (size_t)N2];
            for (uint32_t z = 0; z < N2; ++z) {
                if (b_ptr[z]) {
                    E_row[z] += av;
                }
            }
        }

        /* Verify every single (y, z) against direct L1(x)*L2(x) mod 257 */
        for (uint32_t z = 0; z < N2; ++z) {
            int ev = E_row[z] % FP_MOD;
            uint32_t x = y | (z << n1);
            int l1 = b1, l2 = b2;
            for (int i = 0; i < n; ++i) {
                if ((x >> i) & 1U) {
                    l1 += a[i];
                    l2 += d[i];
                }
            }
            int direct = ((l1 % FP_MOD) * (l2 % FP_MOD)) % FP_MOD;
            total_checked++;
            if (ev == direct) total_matches++;
            if (ev == 0) poly_sat = 1;
            if (direct == 0) exact_sat = 1;
        }
    }

    res.total_checked = total_checked;
    res.total_matches = total_matches;
    res.poly_sat = poly_sat;
    res.exact_sat = exact_sat;

    free(B);
    free(A_row);
    free(E_row);
    return res;
}

/* =========================================================================
 * SETH Polynomial-Degree Conservation Law (n = 16..256)
 * Exact log2(sum_{k=0..D} C(n, k)) via lgamma + log-sum-exp.
 * ========================================================================= */
static double binary_entropy(double p) {
    if (p <= 0.0 || p >= 1.0) return 0.0;
    return -p * log2(p) - (1.0 - p) * log2(1.0 - p);
}

static double inv_binary_entropy_half(void) {
    double lo = 0.0, hi = 0.5;
    for (int it = 0; it < 100; ++it) {
        double mid = 0.5 * (lo + hi);
        if (binary_entropy(mid) < 0.5) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

static double log2_binom(int n, int k) {
    if (k < 0 || k > n) return -1e300;
    return (lgamma((double)n + 1.0) - lgamma((double)k + 1.0) - lgamma((double)(n - k) + 1.0)) / log(2.0);
}

static double log2_binom_sum(int n, int D) {
    if (D > n) D = n;
    double max_v = -1e300;
    for (int k = 0; k <= D; ++k) {
        double v = log2_binom(n, k);
        if (v > max_v) max_v = v;
    }
    double acc = 0.0;
    for (int k = 0; k <= D; ++k) {
        acc += pow(2.0, log2_binom(n, k) - max_v);
    }
    return max_v + log2(acc);
}

int main(void) {
    rng_seed(0x504F4C5920261217ULL);

    printf("{\n");
    printf("  \"pillar\": \"pillar2_poly_method_csat\",\n");

    /* 1. Structured XOR-CNF / AC^0[2] Split-Assignment F2 Engine (n = 12..22) */
    int ns[] = {12, 14, 16, 18, 20, 22};
    int n_cnt = (int)(sizeof(ns) / sizeof(ns[0]));
    int total_sat_checks = 0;
    int total_sat_matches = 0;

    printf("  \"f2_structured_xor_cnf\": [\n");
    for (int idx = 0; idx < n_cnt; ++idx) {
        int n = ns[idx];
        int deg_D = 3;
        int m_gates = n + 4;
        /* Run 1 SAT + 1 UNSAT instance per n */
        XorCnfCircuit c_sat, c_unsat;
        gen_xor_cnf(&c_sat, n, m_gates, 1, NULL);
        gen_xor_cnf(&c_unsat, n, m_gates, 0, NULL);

        SplitPolyResult r_sat = run_williams_f2_xor_cnf(&c_sat, deg_D, 1);
        SplitPolyResult r_unsat = run_williams_f2_xor_cnf(&c_unsat, deg_D, 1);

        total_sat_checks += 2;
        if (r_sat.poly_sat == r_sat.exact_sat) total_sat_matches++;
        if (r_unsat.poly_sat == r_unsat.exact_sat) total_sat_matches++;

        double rank_ratio = (double)r_sat.M2 / (double)(1U << r_sat.n2);
        double op_speedup = (r_sat.poly_ops > 0) ? ((double)r_sat.naive_ops / (double)r_sat.poly_ops) : 0.0;

        printf("    {\"n\": %d, \"n1\": %d, \"n2\": %d, \"degree\": %d, \"M2\": %d, \"two_pow_n2\": %u, "
               "\"monomial_rank_ratio\": %.6f, \"poly_word_ops\": %llu, \"naive_gate_ops\": %llu, "
               "\"op_speedup_x\": %.2f, \"sat_match\": %d, \"unsat_match\": %d, \"elapsed_ms\": %.2f}%s\n",
               n, r_sat.n1, r_sat.n2, deg_D, r_sat.M2, (1U << r_sat.n2),
               rank_ratio,
               (unsigned long long)r_sat.poly_ops,
               (unsigned long long)r_sat.naive_ops,
               op_speedup,
               (r_sat.poly_sat == r_sat.exact_sat) ? 1 : 0,
               (r_unsat.poly_sat == r_unsat.exact_sat) ? 1 : 0,
               r_sat.elapsed_ms,
               (idx + 1 < n_cnt) ? "," : "");
    }
    printf("  ],\n");

    /* 2. Exact Fp (p = 257) Split-Assignment Matrix Evaluation Audit (n = 12..18) */
    int fp_ns[] = {12, 14, 16, 18};
    int fp_cnt = (int)(sizeof(fp_ns) / sizeof(fp_ns[0]));
    printf("  \"fp_split_matrix_audit\": [\n");
    for (int idx = 0; idx < fp_cnt; ++idx) {
        FpVerifyResult fr = run_williams_fp_audit(fp_ns[idx]);
        total_sat_checks++;
        if (fr.total_matches == fr.total_checked && fr.poly_sat == fr.exact_sat) total_sat_matches++;
        printf("    {\"n\": %d, \"p\": %d, \"degree\": 2, \"M2\": %d, \"two_pow_n2\": %u, "
               "\"assignments_verified\": %llu, \"exact_eval_matches\": %llu, \"sat_match\": %d}%s\n",
               fr.n, FP_MOD, fr.M2, (1U << fr.n2),
               (unsigned long long)fr.total_checked,
               (unsigned long long)fr.total_matches,
               (fr.poly_sat == fr.exact_sat) ? 1 : 0,
               (idx + 1 < fp_cnt) ? "," : "");
    }
    printf("  ],\n");

    /* 3. Random 3-CNF (alpha = 4.26) Degree-Explosion Comparison (n = 12..18) */
    int cnf_ns[] = {12, 14, 16, 18};
    int cnf_cnt = (int)(sizeof(cnf_ns) / sizeof(cnf_ns[0]));
    printf("  \"random_3cnf_degree_explosion\": [\n");
    for (int idx = 0; idx < cnf_cnt; ++idx) {
        int n = cnf_ns[idx];
        ThreeCnfCircuit c;
        uint32_t x_star = 0;
        gen_random_3cnf_planted(&c, n, 4.26, &x_star);

        /* Measure exact number of satisfying assignments and degree-3 (t=1) RS false-positive load */
        uint32_t total_x = 1U << n;
        uint32_t exact_sols = 0;
        uint32_t rs_t1_hits = 0;
        /* Fixed random subset of clauses for t=1 Razborov-Smolensky polynomial (degree = 3) */
        uint8_t in_subset[MAX_M_CLAUSES];
        for (int i = 0; i < c.m; ++i) in_subset[i] = (uint8_t)(rng_next() & 1ULL);
        for (uint32_t x = 0; x < total_x; ++x) {
            if (eval_3cnf(&c, x)) exact_sols++;
            int parity = 0;
            for (int i = 0; i < c.m; ++i) {
                if (!in_subset[i]) continue;
                int sat = ((((x >> c.v[i][0]) & 1U) == (uint32_t)c.s[i][0]) ||
                           (((x >> c.v[i][1]) & 1U) == (uint32_t)c.s[i][1]) ||
                           (((x >> c.v[i][2]) & 1U) == (uint32_t)c.s[i][2]));
                if (!sat) parity ^= 1;
            }
            if (parity == 0) rs_t1_hits++;
        }
        /* For t=2 (degree 6) and t=3 (degree 9), compute M(n, 3t) vs 2^(n/2) */
        double log2_m_t1 = log2_binom_sum(n, 3);
        double log2_m_t2 = log2_binom_sum(n, 6);
        double log2_m_t3 = log2_binom_sum(n, 9);
        double half_n = 0.5 * (double)n;

        printf("    {\"n\": %d, \"m\": %d, \"exact_solutions\": %u, \"rs_t1_deg3_hits\": %u, "
               "\"rs_t1_fp_fraction\": %.6f, \"log2_M_deg3\": %.4f, \"log2_M_deg6\": %.4f, "
               "\"log2_M_deg9\": %.4f, \"half_n_budget\": %.1f, \"deg6_exceeds_half_n\": %d}%s\n",
               n, c.m, exact_sols, rs_t1_hits,
               (double)rs_t1_hits / (double)total_x,
               log2_m_t1, log2_m_t2, log2_m_t3, half_n,
               (log2_m_t2 > half_n) ? 1 : 0,
               (idx + 1 < cnf_cnt) ? "," : "");
    }
    printf("  ],\n");

    /* 4. SETH Polynomial-Degree Conservation Law (n = 16..256) */
    double p_star = inv_binary_entropy_half();
    int law_ns[] = {16, 32, 64, 128, 256};
    int law_cnt = (int)(sizeof(law_ns) / sizeof(law_ns[0]));
    printf("  \"seth_degree_conservation_law\": {\n");
    printf("    \"h_inv_half_exact\": %.12f,\n", p_star);
    printf("    \"max_3cnf_t_over_n\": %.12f,\n", p_star / 3.0);
    printf("    \"scaling_table\": [\n");
    for (int idx = 0; idx < law_cnt; ++idx) {
        int n = law_ns[idx];
        double half_n = 0.5 * (double)n;
        int d_star = 0;
        for (int d = 0; d <= n / 2; ++d) {
            if (log2_binom_sum(n, d) <= half_n) d_star = d;
            else break;
        }
        int t_star_3cnf = d_star / 3;
        double log2_m_at_dstar = log2_binom_sum(n, d_star);
        double log2_m_at_dstar1 = log2_binom_sum(n, d_star + 1);
        /* Residual false-positive exponent for 3-CNF at max allowed t_star: 1 - t_star/n */
        double residual_fp_exp = 1.0 - (double)t_star_3cnf / (double)n;
        printf("      {\"n\": %d, \"D_star\": %d, \"D_star_over_n\": %.6f, "
               "\"log2_M_at_D_star_over_n\": %.6f, \"log2_M_at_D_star_plus1_over_n\": %.6f, "
               "\"max_3cnf_t_star\": %d, \"residual_3cnf_fp_exponent\": %.6f}%s\n",
               n, d_star, (double)d_star / (double)n,
               log2_m_at_dstar / (double)n,
               log2_m_at_dstar1 / (double)n,
               t_star_3cnf, residual_fp_exp,
               (idx + 1 < law_cnt) ? "," : "");
    }
    printf("    ]\n");
    printf("  },\n");

    printf("  \"exactness_audit\": {\n");
    printf("    \"total_checks\": %d,\n", total_sat_checks);
    printf("    \"total_matches\": %d,\n", total_sat_matches);
    printf("    \"exactness_rate\": %.6f\n", (double)total_sat_matches / (double)total_sat_checks);
    printf("  }\n");
    printf("}\n");

    return (total_sat_matches == total_sat_checks) ? 0 : 1;
}
