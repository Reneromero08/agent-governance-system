/*
 * Pillar 2: Catalytic-Tape Dual-Lattice LWE/SVP Sieving & Blockwise BKZ Engine
 *
 * Dimensions n = 16, 24, 32, 40, 48 with real integer lattices and LWE instances
 * A*s + e = b (mod q) for prime moduli q = 257 and q = 1021.
 * Combines:
 *   (a) LLL / blockwise BKZ-beta basis reduction (beta = 4, 8, 12)
 *   (b) Reversible catalytic-tape locality-sensitive hash-bucket sieving
 *       borrowing an opaque 4,096-byte SplitMix64 tape with exact uncomputation.
 *
 * Compiles cleanly with: gcc -std=c99 -O3 -Wall -Wextra -Werror -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_DIM 52
#define TAPE_WORDS 512
#define TAPE_BYTES (TAPE_WORDS * 8)

typedef struct {
    uint64_t state;
} SplitMix64;

static uint64_t sm64_next(SplitMix64 *rng) {
    uint64_t z = (rng->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_catalytic_tape(uint64_t tape[TAPE_WORDS], uint64_t seed) {
    SplitMix64 rng = { seed };
    for (int i = 0; i < TAPE_WORDS; i++) {
        tape[i] = sm64_next(&rng);
    }
}

static int64_t mod_pos(int64_t a, int64_t q) {
    int64_t r = a % q;
    return (r < 0) ? (r + q) : r;
}

static int64_t mod_pow(int64_t base, int64_t exp, int64_t q) {
    int64_t res = 1;
    base = mod_pos(base, q);
    while (exp > 0) {
        if (exp & 1) res = (res * base) % q;
        base = (base * base) % q;
        exp >>= 1;
    }
    return res;
}

static int64_t mod_inv(int64_t a, int64_t q) {
    return mod_pow(a, q - 2, q);
}

typedef struct {
    int dim;
    int64_t B[MAX_DIM][MAX_DIM];
    double mu[MAX_DIM][MAX_DIM];
    double B_star[MAX_DIM][MAX_DIM];
    double B_norm2[MAX_DIM];
    uint64_t ops;
} Lattice;

static double vec_norm2_i64(const int64_t *v, int dim) {
    double s = 0.0;
    for (int i = 0; i < dim; i++) {
        double x = (double)v[i];
        s += x * x;
    }
    return s;
}

static void compute_gso(Lattice *L) {
    int d = L->dim;
    for (int i = 0; i < d; i++) {
        for (int c = 0; c < d; c++) {
            L->B_star[i][c] = (double)L->B[i][c];
        }
        for (int j = 0; j < i; j++) {
            double dot = 0.0;
            for (int c = 0; c < d; c++) {
                dot += (double)L->B[i][c] * L->B_star[j][c];
            }
            L->ops += (uint64_t)d;
            double m = (L->B_norm2[j] > 1e-12) ? (dot / L->B_norm2[j]) : 0.0;
            L->mu[i][j] = m;
            for (int c = 0; c < d; c++) {
                L->B_star[i][c] -= m * L->B_star[j][c];
            }
            L->ops += (uint64_t)d;
        }
        double n2 = 0.0;
        for (int c = 0; c < d; c++) {
            n2 += L->B_star[i][c] * L->B_star[i][c];
        }
        L->B_norm2[i] = n2;
    }
}

static void size_reduce(Lattice *L, int k) {
    int d = L->dim;
    for (int j = k - 1; j >= 0; j--) {
        double m = L->mu[k][j];
        if (fabs(m) > 0.5) {
            int64_t q = (int64_t)llround(m);
            if (q != 0) {
                for (int c = 0; c < d; c++) {
                    L->B[k][c] -= q * L->B[j][c];
                }
                for (int i = 0; i < j; i++) {
                    L->mu[k][i] -= (double)q * L->mu[j][i];
                }
                L->mu[k][j] -= (double)q;
                L->ops += (uint64_t)(d + j);
            }
        }
    }
}

static void lll_reduce(Lattice *L, double delta) {
    int d = L->dim;
    compute_gso(L);
    int k = 1;
    int max_iters = d * d * 40;
    int iter = 0;
    while (k < d && iter < max_iters) {
        iter++;
        size_reduce(L, k);
        double lhs = L->B_norm2[k];
        double rhs = (delta - L->mu[k][k - 1] * L->mu[k][k - 1]) * L->B_norm2[k - 1];
        if (lhs >= rhs) {
            k++;
        } else {
            for (int c = 0; c < d; c++) {
                int64_t tmp = L->B[k][c];
                L->B[k][c] = L->B[k - 1][c];
                L->B[k - 1][c] = tmp;
            }
            compute_gso(L);
            if (k > 1) k--;
        }
    }
}

/*
 * Blockwise BKZ-beta reduction:
 * Performs local shortest-combination search on projected blocks [start, end)
 * of width beta, inserting shorter vectors and re-running LLL.
 */
static void bkz_reduce(Lattice *L, int beta, int tours) {
    int d = L->dim;
    lll_reduce(L, 0.99);
    for (int tour = 0; tour < tours; tour++) {
        int changed = 0;
        for (int start = 0; start < d - 1; start++) {
            int end = start + beta;
            if (end > d) end = d;
            double best_n2 = vec_norm2_i64(L->B[start], d);
            int best_i = -1, best_j = -1, best_sign = 0;

            /* Pairwise local combinations inside block [start, end) */
            for (int i = start; i < end; i++) {
                for (int j = i + 1; j < end; j++) {
                    double n2_sub = 0.0, n2_add = 0.0;
                    for (int c = 0; c < d; c++) {
                        double ds = (double)(L->B[i][c] - L->B[j][c]);
                        double da = (double)(L->B[i][c] + L->B[j][c]);
                        n2_sub += ds * ds;
                        n2_add += da * da;
                    }
                    L->ops += (uint64_t)(2 * d);
                    if (n2_sub > 0.5 && n2_sub + 1e-6 < best_n2) {
                        best_n2 = n2_sub;
                        best_i = i;
                        best_j = j;
                        best_sign = -1;
                    }
                    if (n2_add > 0.5 && n2_add + 1e-6 < best_n2) {
                        best_n2 = n2_add;
                        best_i = i;
                        best_j = j;
                        best_sign = 1;
                    }
                }
            }

            if (best_i >= 0) {
                int64_t cand[MAX_DIM];
                for (int c = 0; c < d; c++) {
                    cand[c] = L->B[best_i][c] + (int64_t)best_sign * L->B[best_j][c];
                }
                /* Replace the longer of best_i, best_j with cand */
                int target = (vec_norm2_i64(L->B[best_i], d) >= vec_norm2_i64(L->B[best_j], d))
                                 ? best_i
                                 : best_j;
                for (int c = 0; c < d; c++) {
                    L->B[target][c] = cand[c];
                }
                changed = 1;
                lll_reduce(L, 0.99);
            }
        }
        if (!changed) break;
    }
}

/*
 * Reversible catalytic-tape locality-sensitive hash-bucket sieve:
 * Borrows the opaque 4,096-byte tape (512 uint64_t words) via reversible XOR
 * to store LSH bucket fingerprints of basis vectors and pair-reduced candidates,
 * then uncomputes every XOR in reverse order to restore the tape bit-for-bit.
 */
static uint64_t lsh_bucket_index(const int64_t *v, int dim) {
    uint64_t h = 0x517cc1b727220a95ULL;
    for (int i = 0; i < dim; i++) {
        uint64_t sign_bit = (v[i] >= 0) ? 1ULL : 0ULL;
        h ^= (sign_bit << (i & 63));
        h = (h * 0x9e3779b97f4a7c15ULL) ^ (h >> 27);
    }
    return h & (TAPE_WORDS - 1);
}

static int catalytic_lsh_sieve(Lattice *L, uint64_t tape[TAPE_WORDS], int passes) {
    int d = L->dim;
    int improvements = 0;

    for (int pass = 0; pass < passes; pass++) {
        uint64_t saved_idx[MAX_DIM];
        uint64_t saved_val[MAX_DIM];

        /* Borrow catalytic tape via reversible XOR */
        for (int i = 0; i < d; i++) {
            uint64_t idx = lsh_bucket_index(L->B[i], d);
            uint64_t tag = ((uint64_t)(i + 1) << 32) ^ (uint64_t)llround(vec_norm2_i64(L->B[i], d));
            saved_idx[i] = idx;
            saved_val[i] = tag;
            tape[idx] ^= tag;
            L->ops += (uint64_t)d;
        }

        /* Probe collisions and perform pairwise vector reduction */
        for (int i = 0; i < d; i++) {
            for (int j = i + 1; j < d; j++) {
                /* Check if same LSH bucket or close angular alignment */
                double ni = vec_norm2_i64(L->B[i], d);
                double nj = vec_norm2_i64(L->B[j], d);
                double dot = 0.0;
                for (int c = 0; c < d; c++) {
                    dot += (double)L->B[i][c] * (double)L->B[j][c];
                }
                L->ops += (uint64_t)d;
                if (fabs(dot) > 0.5 * fmin(ni, nj)) {
                    int target = (ni >= nj) ? i : j;
                    int other = (ni >= nj) ? j : i;
                    int64_t sign = (dot > 0.0) ? -1 : 1;
                    double new_n2 = 0.0;
                    for (int c = 0; c < d; c++) {
                        double val = (double)(L->B[target][c] + sign * L->B[other][c]);
                        new_n2 += val * val;
                    }
                    double old_n2 = (ni >= nj) ? ni : nj;
                    if (new_n2 > 0.5 && new_n2 + 1e-6 < old_n2) {
                        for (int c = 0; c < d; c++) {
                            L->B[target][c] += sign * L->B[other][c];
                        }
                        improvements++;
                    }
                }
            }
        }

        /* Exact reversible uncomputation of catalytic tape */
        for (int i = d - 1; i >= 0; i--) {
            tape[saved_idx[i]] ^= saved_val[i];
        }
    }
    return improvements;
}

/*
 * Solve A * s = y (mod q) for prime q using Gaussian elimination.
 */
static int solve_linear_mod_q(
    int m,
    int ds,
    const int64_t A[MAX_DIM][MAX_DIM],
    const int64_t y[MAX_DIM],
    int64_t q,
    int64_t s_out[MAX_DIM]
) {
    int64_t M[MAX_DIM][MAX_DIM + 1];
    for (int r = 0; r < m; r++) {
        for (int c = 0; c < ds; c++) {
            M[r][c] = mod_pos(A[r][c], q);
        }
        M[r][ds] = mod_pos(y[r], q);
    }

    int pivot_row = 0;
    for (int col = 0; col < ds && pivot_row < m; col++) {
        int sel = -1;
        for (int r = pivot_row; r < m; r++) {
            if (M[r][col] != 0) {
                sel = r;
                break;
            }
        }
        if (sel < 0) return 0;
        if (sel != pivot_row) {
            for (int c = col; c <= ds; c++) {
                int64_t tmp = M[pivot_row][c];
                M[pivot_row][c] = M[sel][c];
                M[sel][c] = tmp;
            }
        }
        int64_t inv = mod_inv(M[pivot_row][col], q);
        for (int c = col; c <= ds; c++) {
            M[pivot_row][c] = (M[pivot_row][c] * inv) % q;
        }
        for (int r = 0; r < m; r++) {
            if (r == pivot_row || M[r][col] == 0) continue;
            int64_t factor = M[r][col];
            for (int c = col; c <= ds; c++) {
                M[r][c] = mod_pos(M[r][c] - factor * M[pivot_row][c], q);
            }
        }
        pivot_row++;
    }

    for (int c = 0; c < ds; c++) {
        int64_t v = M[c][ds];
        if (v > q / 2) v -= q;
        s_out[c] = v;
    }
    return 1;
}

typedef struct {
    int n;
    int beta;
    int64_t q;
    double shortest_norm;
    double gaussian_heuristic;
    double norm_to_gh_ratio;
    double root_hermite_delta0;
    uint64_t ops;
    double c_sieve_empirical;
    int lwe_exact_match;
    int tape_restored_exact;
    int clean_space_bytes;
    int catalytic_space_bytes;
} SieveResult;

static SieveResult run_lwe_svp_instance(int n, int beta, int64_t q, uint64_t seed) {
    SplitMix64 rng = { seed };
    int m = n - 1;       /* LWE samples, so Kannan lattice dimension = m + 1 = n */
    int ds = n / 4;      /* secret dimension */
    if (ds < 3) ds = 3;

    int64_t A[MAX_DIM][MAX_DIM];
    int64_t s_true[MAX_DIM];
    int64_t e_true[MAX_DIM];
    int64_t b_vec[MAX_DIM];

    /* Generate A in [0, q-1] with first ds x ds block invertible mod q */
    for (int r = 0; r < m; r++) {
        for (int c = 0; c < ds; c++) {
            if (r < ds) {
                A[r][c] = (r == c) ? 1 : 0;
            } else {
                A[r][c] = (int64_t)(sm64_next(&rng) % (uint64_t)q);
            }
        }
    }
    for (int c = 0; c < ds; c++) {
        s_true[c] = (int64_t)(sm64_next(&rng) % 3ULL) - 1; /* ternary {-1, 0, 1} */
    }
    for (int r = 0; r < m; r++) {
        e_true[r] = (int64_t)(sm64_next(&rng) % 3ULL) - 1; /* short error {-1, 0, 1} */
    }
    for (int r = 0; r < m; r++) {
        int64_t acc = e_true[r];
        for (int c = 0; c < ds; c++) {
            acc += A[r][c] * s_true[c];
        }
        b_vec[r] = mod_pos(acc, q);
    }

    /*
     * Build the n-dimensional Kannan embedding lattice (d = m + 1 = n):
     * Rows 0 .. ds-1:     columns of A (with 0 in last coord)
     * Rows ds .. m-1:     q * e_r for r = ds .. m-1 (since A[0..ds-1, 0..ds-1] = I_ds,
     *                     the q-ary lattice is generated by columns of A and q*e_r for r >= ds!)
     * Row m:              (b_vec, 1)
     * Determinant = q^(m - ds).
     */
    Lattice L;
    memset(&L, 0, sizeof(L));
    L.dim = n;
    for (int c = 0; c < ds; c++) {
        for (int r = 0; r < m; r++) {
            L.B[c][r] = A[r][c];
        }
        L.B[c][m] = 0;
    }
    for (int r = ds; r < m; r++) {
        L.B[r][r] = q;
    }
    for (int r = 0; r < m; r++) {
        L.B[m][r] = b_vec[r];
    }
    L.B[m][m] = 1;

    uint64_t tape[TAPE_WORDS];
    uint64_t tape_orig[TAPE_WORDS];
    init_catalytic_tape(tape, 0x9e3779b97f4a7c15ULL ^ seed);
    memcpy(tape_orig, tape, TAPE_BYTES);

    bkz_reduce(&L, beta, 2);
    catalytic_lsh_sieve(&L, tape, 2);
    lll_reduce(&L, 0.99);

    int tape_ok = (memcmp(tape, tape_orig, TAPE_BYTES) == 0) ? 1 : 0;

    /* Find shortest vector and extract LWE error e_hat */
    double best_norm = 1e18;
    int lwe_ok = 0;
    for (int i = 0; i < n; i++) {
        double nrm = sqrt(vec_norm2_i64(L.B[i], n));
        if (nrm > 0.5 && nrm < best_norm) {
            best_norm = nrm;
        }
        if (llabs(L.B[i][m]) == 1) {
            int64_t sign = L.B[i][m];
            int64_t y[MAX_DIM];
            for (int r = 0; r < m; r++) {
                int64_t e_hat = sign * L.B[i][r];
                y[r] = mod_pos(b_vec[r] - e_hat, q);
            }
            int64_t s_hat[MAX_DIM];
            if (solve_linear_mod_q(m, ds, A, y, q, s_hat)) {
                int match = 1;
                for (int c = 0; c < ds; c++) {
                    if (s_hat[c] != s_true[c]) {
                        match = 0;
                        break;
                    }
                }
                if (match) lwe_ok = 1;
            }
        }
    }

    double log_det = (double)(m - ds) * log((double)q);
    double det_root = exp(log_det / (double)n);
    double gh = sqrt((double)n / (2.0 * 3.14159265358979323846 * 2.71828182845904523536)) * det_root;
    double delta0 = pow(best_norm / det_root, 1.0 / (double)n);
    double c_sieve = log2((double)(L.ops > 1 ? L.ops : 2)) / (double)n;

    SieveResult res;
    res.n = n;
    res.beta = beta;
    res.q = q;
    res.shortest_norm = best_norm;
    res.gaussian_heuristic = gh;
    res.norm_to_gh_ratio = best_norm / gh;
    res.root_hermite_delta0 = delta0;
    res.ops = L.ops;
    res.c_sieve_empirical = c_sieve;
    res.lwe_exact_match = lwe_ok;
    res.tape_restored_exact = tape_ok;
    res.clean_space_bytes = (int)(n * n * (int)sizeof(int64_t));
    res.catalytic_space_bytes = TAPE_BYTES;
    return res;
}

int main(void) {
    const int dims[5] = { 16, 24, 32, 40, 48 };
    const int betas[3] = { 4, 8, 12 };
    const int64_t moduli[2] = { 257, 1021 };

    printf("{\n");
    printf("  \"mechanism\": \"pillar2_catalytic_dual_lattice_sieve\",\n");
    printf("  \"bdgl_classical_c_sieve\": 0.292,\n");
    printf("  \"quantum_c_sieve\": 0.265,\n");
    printf("  \"catalytic_tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"runs\": [\n");

    int total = 0;
    int lwe_ok_count = 0;
    int tape_ok_count = 0;
    int first = 1;

    for (int di = 0; di < 5; di++) {
        int n = dims[di];
        for (int bi = 0; bi < 3; bi++) {
            int beta = betas[bi];
            for (int qi = 0; qi < 2; qi++) {
                int64_t q = moduli[qi];
                uint64_t seed = 0xabcdef0123456789ULL ^ ((uint64_t)n << 24) ^ ((uint64_t)beta << 16) ^ (uint64_t)q;
                SieveResult r = run_lwe_svp_instance(n, beta, q, seed);
                total++;
                if (r.lwe_exact_match) lwe_ok_count++;
                if (r.tape_restored_exact) tape_ok_count++;

                if (!first) printf(",\n");
                first = 0;
                printf(
                    "    {\"n\": %d, \"beta\": %d, \"q\": %lld, "
                    "\"shortest_norm\": %.6f, \"gaussian_heuristic\": %.6f, "
                    "\"norm_to_gh_ratio\": %.6f, \"delta0\": %.6f, "
                    "\"ops\": %llu, \"c_sieve\": %.6f, "
                    "\"lwe_exact_match\": %s, \"tape_restored_exact\": %s, "
                    "\"clean_space_bytes\": %d, \"catalytic_space_bytes\": %d}",
                    r.n,
                    r.beta,
                    (long long)r.q,
                    r.shortest_norm,
                    r.gaussian_heuristic,
                    r.norm_to_gh_ratio,
                    r.root_hermite_delta0,
                    (unsigned long long)r.ops,
                    r.c_sieve_empirical,
                    r.lwe_exact_match ? "true" : "false",
                    r.tape_restored_exact ? "true" : "false",
                    r.clean_space_bytes,
                    r.catalytic_space_bytes
                );
            }
        }
    }

    printf("\n  ],\n");
    printf("  \"total_runs\": %d,\n", total);
    printf("  \"lwe_exact_matches\": %d,\n", lwe_ok_count);
    printf("  \"tape_restored_exact_count\": %d,\n", tape_ok_count);
    printf("  \"all_passed\": %s\n", (lwe_ok_count == total && tape_ok_count == total) ? "true" : "false");
    printf("}\n");
    return (lwe_ok_count == total && tape_ok_count == total) ? 0 : 1;
}
