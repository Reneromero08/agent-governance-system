#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 256
#define FP_MOD 2147483647ULL
#define NUM_SIZES 5

static const int SIZES[NUM_SIZES] = {16, 32, 64, 128, 256};

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t fp_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= FP_MOD) ? (s - FP_MOD) : s;
}

static uint64_t fp_sub(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + FP_MOD - b);
}

static uint64_t fp_mul(uint64_t a, uint64_t b) {
    return (a * b) % FP_MOD;
}

static uint64_t fp_pow(uint64_t base, uint64_t exp) {
    uint64_t res = 1ULL;
    base %= FP_MOD;
    while (exp > 0) {
        if (exp & 1ULL) res = fp_mul(res, base);
        base = fp_mul(base, base);
        exp >>= 1;
    }
    return res;
}

static uint64_t fp_inv(uint64_t a) {
    return fp_pow(a, FP_MOD - 2ULL);
}

static int ceil_log2_int(int x) {
    int b = 0, v = 1;
    while (v < x) {
        v <<= 1;
        b++;
    }
    return b;
}

/* Compute exact nilpotency index of a strictly upper-triangular DAG matrix A over F_p
   by testing the smallest k such that A^k == 0 (via columns A^k e_j).
   For efficiency, propagate A^k * (random probing vector) AND also exact max path length in DAG. */
static int compute_exact_dag_nilpotency_index(const uint8_t A[MAX_N][MAX_N], int n) {
    /* Since A is strictly acyclic (topologically ordered i < j), the exact nilpotency index
       is (longest directed path length in edges) + 1. Compute via exact DP. */
    int dp[MAX_N];
    int i, j;
    int max_len = 0;
    for (i = 0; i < n; i++) dp[i] = 0;
    for (i = 0; i < n; i++) {
        for (j = i + 1; j < n; j++) {
            if (A[i][j]) {
                if (dp[i] + 1 > dp[j]) {
                    dp[j] = dp[i] + 1;
                }
            }
        }
    }
    for (i = 0; i < n; i++) {
        if (dp[i] > max_len) max_len = dp[i];
    }
    return max_len + 1;
}

/* Compute exact rank of n x n matrix H over F_p using Gaussian elimination */
static int fp_matrix_rank(uint64_t H[MAX_N][MAX_N], int n) {
    static uint64_t M[MAX_N][MAX_N];
    int i, j, col, row = 0;
    for (i = 0; i < n; i++) {
        memcpy(M[i], H[i], (size_t)n * sizeof(uint64_t));
    }
    for (col = 0; col < n && row < n; col++) {
        int piv = -1;
        for (i = row; i < n; i++) {
            if (M[i][col] != 0ULL) {
                piv = i;
                break;
            }
        }
        if (piv == -1) continue;
        if (piv != row) {
            for (j = col; j < n; j++) {
                uint64_t tmp = M[row][j];
                M[row][j] = M[piv][j];
                M[piv][j] = tmp;
            }
        }
        uint64_t inv = fp_inv(M[row][col]);
        for (i = row + 1; i < n; i++) {
            if (M[i][col] != 0ULL) {
                uint64_t factor = fp_mul(M[i][col], inv);
                M[i][col] = 0ULL;
                for (j = col + 1; j < n; j++) {
                    if (M[row][j] != 0ULL) {
                        M[i][j] = fp_sub(M[i][j], fp_mul(factor, M[row][j]));
                    }
                }
            }
        }
        row++;
    }
    return row;
}

/* Build scalar Krylov sequence s_k = u^T B^k v for k = 0..2n-1 and compute:
   1. Exact Hankel matrix rank rank(H_n) where H_n[i][j] = s_{i+j}
   2. Exact Krylov subspace dimension dim(span{v, Bv, ..., B^{n-1}v}) */
static void analyze_algebraic_compression(const uint8_t A[MAX_N][MAX_N], int n,
                                          int use_endpoint_uv, uint64_t seed,
                                          int *out_hankel_rank, int *out_krylov_dim,
                                          int *out_minpoly_deg) {
    static uint64_t B[MAX_N][MAX_N];
    static uint64_t H[MAX_N][MAX_N];
    static uint64_t Kmat[MAX_N][MAX_N];
    uint64_t u[MAX_N], v[MAX_N], next[MAX_N];
    uint64_t seq[2 * MAX_N];
    uint64_t st = seed;
    int i, j, k;

    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            if (A[i][j]) {
                B[i][j] = use_endpoint_uv ? 1ULL : ((splitmix64(&st) % (FP_MOD - 1ULL)) + 1ULL);
            } else {
                B[i][j] = 0ULL;
            }
        }
    }

    if (use_endpoint_uv) {
        for (i = 0; i < n; i++) {
            u[i] = (i == 0) ? 1ULL : 0ULL;
            v[i] = (i == n - 1) ? 1ULL : 0ULL;
        }
    } else {
        for (i = 0; i < n; i++) {
            u[i] = (splitmix64(&st) % (FP_MOD - 1ULL)) + 1ULL;
            v[i] = (splitmix64(&st) % (FP_MOD - 1ULL)) + 1ULL;
        }
    }

    for (k = 0; k < 2 * n; k++) {
        if (k < n) {
            /* Store B^k v as row k of Kmat (rank of rows = Krylov subspace dim) */
            memcpy(Kmat[k], v, (size_t)n * sizeof(uint64_t));
        }
        uint64_t dot = 0ULL;
        for (i = 0; i < n; i++) {
            dot = fp_add(dot, fp_mul(u[i], v[i]));
        }
        seq[k] = dot;
        for (i = 0; i < n; i++) {
            uint64_t acc = 0ULL;
            for (j = 0; j < n; j++) {
                if (B[i][j] && v[j]) {
                    acc = fp_add(acc, fp_mul(B[i][j], v[j]));
                }
            }
            next[i] = acc;
        }
        memcpy(v, next, (size_t)n * sizeof(uint64_t));
    }

    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            H[i][j] = seq[i + j];
        }
    }

    *out_hankel_rank = fp_matrix_rank(H, n);
    *out_krylov_dim = fp_matrix_rank(Kmat, n);
    /* For a nilpotent Jordan block or full-rank Hankel matrix, minpoly degree >= hankel_rank */
    *out_minpoly_deg = (*out_hankel_rank > *out_krylov_dim) ? *out_hankel_rank : *out_krylov_dim;
}

static void build_jordan_dag(uint8_t A[MAX_N][MAX_N], int n) {
    int i;
    memset(A, 0, MAX_N * MAX_N);
    for (i = 0; i < n - 1; i++) {
        A[i][i + 1] = 1;
    }
}

static void build_exp_path_dag(uint8_t A[MAX_N][MAX_N], int n, int is_yes) {
    int i;
    int limit = is_yes ? (n - 1) : (n - 2);
    memset(A, 0, MAX_N * MAX_N);
    for (i = 0; i < limit; i++) {
        A[i][i + 1] = 1;
    }
    for (i = 0; i + 2 < limit; i += 4) {
        A[i][i + 2] = 1;
    }
}

static void build_layered_expander_dag(uint8_t A[MAX_N][MAX_N], int n) {
    int layers = 4;
    if (n >= 64) layers = 8;
    if (n >= 256) layers = 16;
    int width = n / layers;
    int l, j;
    memset(A, 0, MAX_N * MAX_N);
    for (l = 0; l < layers - 1; l++) {
        int base0 = l * width;
        int base1 = (l + 1) * width;
        for (j = 0; j < width; j++) {
            int u = base0 + j;
            A[u][base1 + ((j * 3 + l + 1) % width)] = 1;
            A[u][base1 + ((j * 5 + 2 * l + 3) % width)] = 1;
            A[u][base1 + ((j * 7 + l + 5) % width)] = 1;
        }
    }
}

static double compute_ols_alpha(const double *xs, const double *ys, int count) {
    double mx = 0.0, my = 0.0, num = 0.0, den = 0.0;
    int i;
    for (i = 0; i < count; i++) {
        mx += xs[i];
        my += ys[i];
    }
    mx /= (double)count;
    my /= (double)count;
    for (i = 0; i < count; i++) {
        double dx = xs[i] - mx;
        num += dx * (ys[i] - my);
        den += dx * dx;
    }
    return (den > 0.0) ? (num / den) : 0.0;
}

int main(void) {
    static uint8_t A[MAX_N][MAX_N];
    int si;
    double xs_loglogn[NUM_SIZES];
    double xs_logn[NUM_SIZES];
    double ys_bm_jordan[NUM_SIZES];
    double ys_rec_jordan[NUM_SIZES];
    int jordan_all_full_rank = 1;

    printf("PILLAR2_BARRIER_BEGIN\n");
    for (si = 0; si < NUM_SIZES; si++) {
        int n = SIZES[si];
        int logn = ceil_log2_int(n);
        int bp_sz = ceil_log2_int(2 * n);
        int savitch_bits = logn * (3 * logn + 2 * bp_sz + 1);
        double log2sq = (double)logn * (double)logn;

        int nil_idx, h_rank, k_dim, mp_deg;
        int bm_bits, rec_bits;

        /* 1. Pure nilpotent Jordan block J_n */
        build_jordan_dag(A, n);
        nil_idx = compute_exact_dag_nilpotency_index(A, n);
        analyze_algebraic_compression(A, n, 1, 0x1111222233334444ULL + (uint64_t)n,
                                      &h_rank, &k_dim, &mp_deg);
        if (nil_idx != n || h_rank != n || k_dim != n) {
            jordan_all_full_rank = 0;
        }
        bm_bits = 2 * h_rank * bp_sz;
        rec_bits = ceil_log2_int(nil_idx) * (3 * logn + 2 * bp_sz + 1);
        printf("BARRIER family=jordan_block_dag n=%d nil_idx=%d hankel_rank=%d "
               "krylov_dim=%d minpoly_deg=%d s_bm_bits=%d s_rec_bits=%d "
               "savitch_bits=%d log2sq=%.1f ratio_rec_savitch=%.4f\n",
               n, nil_idx, h_rank, k_dim, mp_deg, bm_bits, rec_bits,
               savitch_bits, log2sq, (double)rec_bits / (double)savitch_bits);

        xs_loglogn[si] = log((double)logn);
        xs_logn[si] = log((double)n);
        ys_bm_jordan[si] = log((double)bm_bits);
        ys_rec_jordan[si] = log((double)rec_bits);

        /* 2. exp_path_dag_yes (Theta(n)-depth with shortcuts) */
        build_exp_path_dag(A, n, 1);
        nil_idx = compute_exact_dag_nilpotency_index(A, n);
        analyze_algebraic_compression(A, n, 0, 0x2222333344445555ULL + (uint64_t)n,
                                      &h_rank, &k_dim, &mp_deg);
        bm_bits = 2 * h_rank * bp_sz;
        rec_bits = ceil_log2_int(nil_idx) * (3 * logn + 2 * bp_sz + 1);
        printf("BARRIER family=exp_path_dag_yes n=%d nil_idx=%d hankel_rank=%d "
               "krylov_dim=%d minpoly_deg=%d s_bm_bits=%d s_rec_bits=%d "
               "savitch_bits=%d log2sq=%.1f ratio_rec_savitch=%.4f\n",
               n, nil_idx, h_rank, k_dim, mp_deg, bm_bits, rec_bits,
               savitch_bits, log2sq, (double)rec_bits / (double)savitch_bits);

        /* 3. exp_path_dag_no */
        build_exp_path_dag(A, n, 0);
        nil_idx = compute_exact_dag_nilpotency_index(A, n);
        analyze_algebraic_compression(A, n, 0, 0x3333444455556666ULL + (uint64_t)n,
                                      &h_rank, &k_dim, &mp_deg);
        bm_bits = 2 * h_rank * bp_sz;
        rec_bits = ceil_log2_int(nil_idx) * (3 * logn + 2 * bp_sz + 1);
        printf("BARRIER family=exp_path_dag_no n=%d nil_idx=%d hankel_rank=%d "
               "krylov_dim=%d minpoly_deg=%d s_bm_bits=%d s_rec_bits=%d "
               "savitch_bits=%d log2sq=%.1f ratio_rec_savitch=%.4f\n",
               n, nil_idx, h_rank, k_dim, mp_deg, bm_bits, rec_bits,
               savitch_bits, log2sq, (double)rec_bits / (double)savitch_bits);

        /* 4. layered_expander_yes (contrast: shallow depth L << n) */
        build_layered_expander_dag(A, n);
        nil_idx = compute_exact_dag_nilpotency_index(A, n);
        analyze_algebraic_compression(A, n, 0, 0x4444555566667777ULL + (uint64_t)n,
                                      &h_rank, &k_dim, &mp_deg);
        bm_bits = 2 * h_rank * bp_sz;
        rec_bits = ceil_log2_int(nil_idx) * (3 * logn + 2 * bp_sz + 1);
        printf("BARRIER family=layered_expander_yes n=%d nil_idx=%d hankel_rank=%d "
               "krylov_dim=%d minpoly_deg=%d s_bm_bits=%d s_rec_bits=%d "
               "savitch_bits=%d log2sq=%.1f ratio_rec_savitch=%.4f\n",
               n, nil_idx, h_rank, k_dim, mp_deg, bm_bits, rec_bits,
               savitch_bits, log2sq, (double)rec_bits / (double)savitch_bits);
    }
    printf("PILLAR2_BARRIER_END\n");

    double ols_rec_alpha_logn = compute_ols_alpha(xs_loglogn, ys_rec_jordan, NUM_SIZES);
    double sec_rec_alpha_128_256 = (ys_rec_jordan[4] - ys_rec_jordan[3]) / (xs_loglogn[4] - xs_loglogn[3]);
    double ols_bm_exp_n = compute_ols_alpha(xs_logn, ys_bm_jordan, NUM_SIZES);
    double sec_bm_exp_128_256 = (ys_bm_jordan[4] - ys_bm_jordan[3]) / (xs_logn[4] - xs_logn[3]);

    printf("PILLAR2_SUMMARY jordan_all_full_rank=%d "
           "ols_rec_alpha_logn=%.6f sec_rec_alpha_128_256=%.6f "
           "ols_bm_exp_n=%.6f sec_bm_exp_128_256=%.6f\n",
           jordan_all_full_rank,
           ols_rec_alpha_logn, sec_rec_alpha_128_256,
           ols_bm_exp_n, sec_bm_exp_128_256);

    return jordan_all_full_rank ? 0 : 1;
}
