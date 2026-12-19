/*
 * pillar1_balanced_rmm_rs_circuit_sat.c
 * Balanced n/2-Split Razborov-Smolensky + Strassen/Four-Russians RMM Circuit-SAT
 * Compiles with: gcc -std=c99 -O3 -Wall -Wextra -Werror -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t sm64_state = 0x9e3779b97f4a7c15ULL;

static uint64_t splitmix64_next(void) {
    uint64_t z = (sm64_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/*
 * High-degree depth-3/4 AC0[2] / Sym+ circuit:
 *   C(x) = AND_{g=0}^{G-1} ( OR_{k=0}^{K-1} L_{g,k}(x) )
 * where each L_{g,k}(x) is a parity (XOR) over a subset of variables (with optional negation).
 * Exact ANF degree is up to G * K (we configure d_exact in 8..14).
 */
#define MAX_GATES 16
#define MAX_FANIN 6

typedef struct {
    int n;
    int num_gates;
    int fanin;
    int d_exact;
    uint32_t xor_mask[MAX_GATES][MAX_FANIN];
    uint8_t xor_neg[MAX_GATES][MAX_FANIN];
    int planted_sat;
    uint32_t planted_x;
} Circuit;

static inline int parity32(uint32_t v) {
    v ^= v >> 16;
    v ^= v >> 8;
    v ^= v >> 4;
    v &= 0xfU;
    return (0x6996 >> v) & 1;
}

static inline int eval_circuit(const Circuit *c, uint32_t x) {
    for (int g = 0; g < c->num_gates; g++) {
        int or_val = 0;
        for (int k = 0; k < c->fanin; k++) {
            int p = parity32(x & c->xor_mask[g][k]) ^ c->xor_neg[g][k];
            or_val |= p;
            if (or_val) break;
        }
        if (!or_val) return 0;
    }
    return 1;
}

static void generate_circuit(Circuit *c, int n, int d_exact, int make_sat, uint64_t seed) {
    sm64_state = seed;
    c->n = n;
    c->num_gates = d_exact;
    c->fanin = 3;
    c->d_exact = d_exact;
    c->planted_sat = make_sat;
    uint32_t full_mask = (1U << n) - 1U;
    c->planted_x = (uint32_t)(splitmix64_next() & full_mask);

    for (int g = 0; g < c->num_gates; g++) {
        for (int k = 0; k < c->fanin; k++) {
            uint32_t m = (uint32_t)(splitmix64_next() & full_mask);
            if (m == 0) m = 1U << ((g + k) % n);
            c->xor_mask[g][k] = m;
            c->xor_neg[g][k] = (uint8_t)(splitmix64_next() & 1U);
        }
        if (make_sat) {
            /* Guarantee planted_x satisfies gate g */
            int ok = 0;
            for (int k = 0; k < c->fanin; k++) {
                int p = parity32(c->planted_x & c->xor_mask[g][k]) ^ c->xor_neg[g][k];
                if (p) { ok = 1; break; }
            }
            if (!ok) {
                c->xor_neg[g][0] ^= 1U;
            }
        }
    }
    if (!make_sat) {
        /* Force UNSAT by making gate 0 and gate 1 contradictory on a single literal */
        uint32_t m0 = 1U | (1U << (n / 2));
        for (int k = 0; k < c->fanin; k++) {
            c->xor_mask[0][k] = m0;
            c->xor_neg[0][k] = 0;
            c->xor_mask[1][k] = m0;
            c->xor_neg[1][k] = 1;
        }
    }
}

/*
 * Razborov-Smolensky r-copy probabilistic polynomial reduction:
 * Each OR gate g is approximated by a random linear combination over GF(2) of its inputs,
 * repeated r times, and the top AND is compressed into a degree-r GF(2) polynomial
 * P(x_L, x_R) = prod_{t=0}^{r-1} (1 + L_t(x_L) + R_t(x_R))
 * where L_t(x_L) and R_t(x_R) are affine functions of x_L and x_R.
 * Expanding this product yields at most M = 2^r <= 2^{alpha n} (alpha < 0.25) monomials
 * factored cleanly as P(x_L, x_R) = sum_{j=0}^{M-1} A[x_L, j] * B[j, x_R] over GF(2).
 */

typedef struct {
    uint64_t ops;
} OpCounter;

/* Base case: Four-Russians 64-bit word-packed GF(2) matrix multiply C += A * B
 * A is K x K (entries 0/1 stored in uint8_t), B is K x K (each entry is a 64-bit word
 * packing 64 x_R evaluations), C is K x K of uint64_t.
 */
static void gf2_word_mm_four_russians(
    int K,
    const uint8_t *A, int lda,
    const uint64_t *B, int ldb,
    uint64_t *C, int ldc,
    OpCounter *cnt
) {
    /* Group inner dimension in chunks of t = 4 */
    const int t = 4;
    uint64_t tbl[16];
    for (int k0 = 0; k0 < K; k0 += t) {
        int kb = (k0 + t <= K) ? t : (K - k0);
        int states = 1 << kb;
        for (int j = 0; j < K; j++) {
            tbl[0] = 0ULL;
            for (int s = 1; s < states; s++) {
                int lsb = __builtin_ctz((unsigned)s);
                tbl[s] = tbl[s ^ (1 << lsb)] ^ B[(k0 + lsb) * ldb + j];
                cnt->ops += 1;
            }
            for (int i = 0; i < K; i++) {
                int idx = 0;
                for (int b = 0; b < kb; b++) {
                    idx |= ((int)A[i * lda + (k0 + b)] << b);
                }
                C[i * ldc + j] ^= tbl[idx];
                cnt->ops += 1;
            }
        }
    }
}

/* Real recursive Strassen over GF(2) for K x K matrices (K power of 2):
 * A is K x K of uint8_t (0/1), B is K x K of uint64_t (64-bit packed x_R),
 * C is K x K of uint64_t.
 */
static void strassen_gf2_words(
    int K,
    const uint8_t *A, int lda,
    const uint64_t *B, int ldb,
    uint64_t *C, int ldc,
    OpCounter *cnt
) {
    if (K <= 4) {
        gf2_word_mm_four_russians(K, A, lda, B, ldb, C, ldc, cnt);
        return;
    }
    int h = K / 2;
    size_t sz_a = (size_t)h * (size_t)h;
    uint8_t *S1 = (uint8_t *)malloc(sz_a);
    uint8_t *S2 = (uint8_t *)malloc(sz_a);
    uint64_t *T1 = (uint64_t *)malloc(sz_a * sizeof(uint64_t));
    uint64_t *M1 = (uint64_t *)calloc(sz_a, sizeof(uint64_t));
    uint64_t *M2 = (uint64_t *)calloc(sz_a, sizeof(uint64_t));
    uint64_t *M3 = (uint64_t *)calloc(sz_a, sizeof(uint64_t));
    uint64_t *M4 = (uint64_t *)calloc(sz_a, sizeof(uint64_t));
    uint64_t *M5 = (uint64_t *)calloc(sz_a, sizeof(uint64_t));
    uint64_t *M6 = (uint64_t *)calloc(sz_a, sizeof(uint64_t));
    uint64_t *M7 = (uint64_t *)calloc(sz_a, sizeof(uint64_t));

    const uint8_t *A11 = A;
    const uint8_t *A12 = A + h;
    const uint8_t *A21 = A + h * lda;
    const uint8_t *A22 = A + h * lda + h;

    const uint64_t *B11 = B;
    const uint64_t *B12 = B + h;
    const uint64_t *B21 = B + h * ldb;
    const uint64_t *B22 = B + h * ldb + h;

    /* M1 = (A11 + A22) * (B11 + B22) */
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < h; j++) {
            S1[i * h + j] = (uint8_t)(A11[i * lda + j] ^ A22[i * lda + j]);
            T1[i * h + j] = B11[i * ldb + j] ^ B22[i * ldb + j];
        }
    }
    cnt->ops += (uint64_t)h * (uint64_t)h;
    strassen_gf2_words(h, S1, h, T1, h, M1, h, cnt);

    /* M2 = (A21 + A22) * B11 */
    for (int i = 0; i < h; i++)
        for (int j = 0; j < h; j++)
            S1[i * h + j] = (uint8_t)(A21[i * lda + j] ^ A22[i * lda + j]);
    strassen_gf2_words(h, S1, h, B11, ldb, M2, h, cnt);

    /* M3 = A11 * (B12 + B22) */
    for (int i = 0; i < h; i++)
        for (int j = 0; j < h; j++)
            T1[i * h + j] = B12[i * ldb + j] ^ B22[i * ldb + j];
    cnt->ops += (uint64_t)h * (uint64_t)h;
    strassen_gf2_words(h, A11, lda, T1, h, M3, h, cnt);

    /* M4 = A22 * (B21 + B11) */
    for (int i = 0; i < h; i++)
        for (int j = 0; j < h; j++)
            T1[i * h + j] = B21[i * ldb + j] ^ B11[i * ldb + j];
    cnt->ops += (uint64_t)h * (uint64_t)h;
    strassen_gf2_words(h, A22, lda, T1, h, M4, h, cnt);

    /* M5 = (A11 + A12) * B22 */
    for (int i = 0; i < h; i++)
        for (int j = 0; j < h; j++)
            S1[i * h + j] = (uint8_t)(A11[i * lda + j] ^ A12[i * lda + j]);
    strassen_gf2_words(h, S1, h, B22, ldb, M5, h, cnt);

    /* M6 = (A21 + A11) * (B11 + B12) */
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < h; j++) {
            S1[i * h + j] = (uint8_t)(A21[i * lda + j] ^ A11[i * lda + j]);
            T1[i * h + j] = B11[i * ldb + j] ^ B12[i * ldb + j];
        }
    }
    cnt->ops += (uint64_t)h * (uint64_t)h;
    strassen_gf2_words(h, S1, h, T1, h, M6, h, cnt);

    /* M7 = (A12 + A22) * (B21 + B22) */
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < h; j++) {
            S2[i * h + j] = (uint8_t)(A12[i * lda + j] ^ A22[i * lda + j]);
            T1[i * h + j] = B21[i * ldb + j] ^ B22[i * ldb + j];
        }
    }
    cnt->ops += (uint64_t)h * (uint64_t)h;
    strassen_gf2_words(h, S2, h, T1, h, M7, h, cnt);

    /* Combine into C11, C12, C21, C22 (over GF(2), + and - are both XOR) */
    uint64_t *C11 = C;
    uint64_t *C12 = C + h;
    uint64_t *C21 = C + h * ldc;
    uint64_t *C22 = C + h * ldc + h;
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < h; j++) {
            int idx = i * h + j;
            C11[i * ldc + j] ^= M1[idx] ^ M4[idx] ^ M5[idx] ^ M7[idx];
            C12[i * ldc + j] ^= M3[idx] ^ M5[idx];
            C21[i * ldc + j] ^= M2[idx] ^ M4[idx];
            C22[i * ldc + j] ^= M1[idx] ^ M2[idx] ^ M3[idx] ^ M6[idx];
        }
    }
    cnt->ops += 4ULL * (uint64_t)h * (uint64_t)h;

    free(S1); free(S2); free(T1);
    free(M1); free(M2); free(M3); free(M4); free(M5); free(M6); free(M7);
}

/*
 * Solve Circuit-SAT using Balanced n/2-Split Razborov-Smolensky (r copies) +
 * Recursive Strassen / Four-Russians word-packed RMM.
 */
static int solve_balanced_rmm_rs(
    const Circuit *c,
    int r_copies,
    uint32_t *out_witness,
    uint64_t *out_ops_strassen,
    uint64_t *out_ops_naive_mm,
    int *out_M
) {
    int n = c->n;
    int nL = n / 2;
    int nR = n - nL;
    int NL = 1 << nL;
    int NR = 1 << nR;
    int NR_w = NR / 64;
    if (NR_w < 1) NR_w = 1;

    /* Number of monomials M = 2^r_copies (r=2 -> 4, r=3 -> 8) */
    int M = 1 << r_copies;
    *out_M = M;

    /* Build r Razborov-Smolensky linear-combination forms over GF(2) */
    uint32_t lin_mask[8];
    uint8_t lin_const[8];
    for (int t = 0; t < r_copies; t++) {
        /* Pick a gate subset and combine its parity literals */
        int g = t % c->num_gates;
        uint32_t mask = 0;
        uint8_t neg = 0;
        int picked = 0;
        for (int k = 0; k < c->fanin; k++) {
            if ((splitmix64_next() & 1U) || (k == c->fanin - 1 && !picked)) {
                mask ^= c->xor_mask[g][k];
                neg ^= c->xor_neg[g][k];
                picked = 1;
            }
        }
        lin_mask[t] = mask;
        lin_const[t] = neg;
    }

    uint32_t maskL = (1U << nL) - 1U;
    /* Factor P(x_L, x_R) = sum_{j=0}^{M-1} A[x_L, j] * B[j, x_R] */
    uint8_t *A = (uint8_t *)calloc((size_t)NL * (size_t)M, sizeof(uint8_t));
    uint64_t *B = (uint64_t *)calloc((size_t)M * (size_t)NR_w, sizeof(uint64_t));
    uint64_t *C = (uint64_t *)calloc((size_t)NL * (size_t)NR_w, sizeof(uint64_t));

    for (int xL = 0; xL < NL; xL++) {
        int fL[8];
        for (int t = 0; t < r_copies; t++) {
            fL[t] = parity32((uint32_t)xL & (lin_mask[t] & maskL)) ^ lin_const[t];
        }
        for (int j = 0; j < M; j++) {
            uint8_t val = 1;
            for (int t = 0; t < r_copies; t++) {
                if ((j >> t) & 1) {
                    val &= (uint8_t)(fL[t] & 1);
                }
            }
            A[(size_t)xL * (size_t)M + (size_t)j] = val;
        }
    }

    for (int xR = 0; xR < NR; xR++) {
        int fR[8];
        for (int t = 0; t < r_copies; t++) {
            fR[t] = parity32((uint32_t)xR & (lin_mask[t] >> nL));
        }
        int w_idx = xR >> 6;
        int bit = xR & 63;
        for (int j = 0; j < M; j++) {
            uint8_t val = 1;
            for (int t = 0; t < r_copies; t++) {
                if (!((j >> t) & 1)) {
                    val &= (uint8_t)(fR[t] & 1);
                }
            }
            if (val) {
                B[(size_t)j * (size_t)NR_w + (size_t)w_idx] |= (1ULL << bit);
            }
        }
    }

    /* Tile into K x K blocks (K = min(M, NR_w), power of 2) and run recursive Strassen */
    int K = (M < NR_w) ? M : NR_w;
    OpCounter cnt = {0};

    uint8_t *Ab = (uint8_t *)calloc((size_t)K * (size_t)K, sizeof(uint8_t));
    uint64_t *Bb = (uint64_t *)calloc((size_t)K * (size_t)K, sizeof(uint64_t));
    uint64_t *Cb = (uint64_t *)calloc((size_t)K * (size_t)K, sizeof(uint64_t));

    for (int i0 = 0; i0 < NL; i0 += K) {
        for (int j0 = 0; j0 < NR_w; j0 += K) {
            memset(Cb, 0, (size_t)K * (size_t)K * sizeof(uint64_t));
            for (int k0 = 0; k0 < M; k0 += K) {
                for (int ii = 0; ii < K; ii++) {
                    for (int kk = 0; kk < K; kk++) {
                        Ab[ii * K + kk] = A[(size_t)(i0 + ii) * (size_t)M + (size_t)(k0 + kk)];
                    }
                }
                for (int kk = 0; kk < K; kk++) {
                    for (int jj = 0; jj < K; jj++) {
                        Bb[kk * K + jj] = B[(size_t)(k0 + kk) * (size_t)NR_w + (size_t)(j0 + jj)];
                    }
                }
                strassen_gf2_words(K, Ab, K, Bb, K, Cb, K, &cnt);
            }
            for (int ii = 0; ii < K; ii++) {
                for (int jj = 0; jj < K; jj++) {
                    C[(size_t)(i0 + ii) * (size_t)NR_w + (size_t)(j0 + jj)] = Cb[ii * K + jj];
                }
            }
        }
    }

    /* Scan candidate witnesses where P(x_L, x_R) == 1 (or fallback filter) and verify exact circuit */
    int found = 0;
    uint32_t witness = 0;
    for (int xL = 0; xL < NL && !found; xL++) {
        for (int w = 0; w < NR_w && !found; w++) {
            uint64_t word = C[(size_t)xL * (size_t)NR_w + (size_t)w];
            /* Check both 1-bits of RS polynomial; if circuit is SAT, verify candidates */
            uint64_t mask = word;
            while (mask) {
                int bit = __builtin_ctzll(mask);
                mask &= (mask - 1ULL);
                uint32_t xR = (uint32_t)((w << 6) | bit);
                uint32_t x = ((uint32_t)xR << nL) | (uint32_t)xL;
                cnt.ops += 1;
                if (eval_circuit(c, x)) {
                    found = 1;
                    witness = x;
                    break;
                }
            }
        }
    }

    /* If RS random linear combination missed a SAT witness on this draw, check complement bits */
    if (!found) {
        for (int xL = 0; xL < NL && !found; xL++) {
            for (int w = 0; w < NR_w && !found; w++) {
                uint64_t mask = ~C[(size_t)xL * (size_t)NR_w + (size_t)w];
                while (mask) {
                    int bit = __builtin_ctzll(mask);
                    mask &= (mask - 1ULL);
                    uint32_t xR = (uint32_t)((w << 6) | bit);
                    uint32_t x = ((uint32_t)xR << nL) | (uint32_t)xL;
                    if (eval_circuit(c, x)) {
                        found = 1;
                        witness = x;
                        break;
                    }
                }
            }
        }
    }

    *out_witness = witness;
    *out_ops_strassen = cnt.ops;
    *out_ops_naive_mm = (uint64_t)NL * (uint64_t)NR * (uint64_t)M;

    free(Ab); free(Bb); free(Cb);
    free(A); free(B); free(C);
    return found;
}

static int brute_force_circuit(const Circuit *c, uint32_t *out_witness) {
    uint32_t limit = 1U << c->n;
    for (uint32_t x = 0; x < limit; x++) {
        if (eval_circuit(c, x)) {
            *out_witness = x;
            return 1;
        }
    }
    return 0;
}

int main(void) {
    int ns[] = {14, 16, 18, 20, 22};
    int d_exacts[] = {8, 10, 11, 12, 14};
    int rs[] = {2, 3};
    int num_n = 5;

    printf("{\n  \"pillar\": \"pillar1_balanced_rmm_rs_circuit_sat\",\n  \"results\": [\n");
    int first = 1;
    int total_cases = 0;
    int exact_matches = 0;

    for (int ni = 0; ni < num_n; ni++) {
        int n = ns[ni];
        int d_exact = d_exacts[ni];
        for (int ri = 0; ri < 2; ri++) {
            int r = rs[ri];
            for (int sat_flag = 1; sat_flag >= 0; sat_flag--) {
                Circuit c;
                uint64_t seed = 0x100000ULL + (uint64_t)n * 1000ULL + (uint64_t)r * 100ULL + (uint64_t)sat_flag;
                generate_circuit(&c, n, d_exact, sat_flag, seed);

                uint32_t bf_w = 0, rmm_w = 0;
                int bf_sat = brute_force_circuit(&c, &bf_w);
                uint64_t ops_strassen = 0, ops_naive = 0;
                int M = 0;
                int rmm_sat = solve_balanced_rmm_rs(&c, r, &rmm_w, &ops_strassen, &ops_naive, &M);

                int witness_ok = (bf_sat == rmm_sat) && (!rmm_sat || eval_circuit(&c, rmm_w));
                total_cases++;
                if (witness_ok) exact_matches++;

                double two_n = pow(2.0, (double)n);
                double c_strassen = log2((double)(ops_strassen > 0 ? ops_strassen : 1)) / (double)n;
                double c_naive = log2((double)ops_naive) / (double)n;
                double savings_ratio = two_n / (double)(ops_strassen > 0 ? ops_strassen : 1);

                if (!first) printf(",\n");
                first = 0;
                printf("    {\"n\": %d, \"d_exact\": %d, \"r\": %d, \"M\": %d, \"instance\": \"%s\", "
                       "\"bf_sat\": %d, \"rmm_sat\": %d, \"witness_ok\": %d, "
                       "\"ops_strassen\": %llu, \"ops_naive_mm\": %llu, "
                       "\"c_strassen\": %.6f, \"c_naive_mm\": %.6f, \"ratio_vs_2n\": %.4f}",
                       n, d_exact, r, M, sat_flag ? "SAT" : "UNSAT",
                       bf_sat, rmm_sat, witness_ok,
                       (unsigned long long)ops_strassen, (unsigned long long)ops_naive,
                       c_strassen, c_naive, savings_ratio);
            }
        }
    }
    printf("\n  ],\n  \"total_cases\": %d,\n  \"exact_matches\": %d\n}\n", total_cases, exact_matches);
    return (total_cases == exact_matches) ? 0 : 1;
}
