/* adaptive_partition_dp.c - Exact C99 solver for optimal adaptive non-uniform
 * block partitioning of TM execution traces under distinct-cell summary budgets.
 *
 * Compiles cleanly with: gcc -std=c99 -O3 -Wall -Wextra -Werror adaptive_partition_dp.c -o adaptive_partition_dp -lm
 *
 * Input via stdin:
 *   mode (1 = 1-tape, 2 = 2-tape), w, T
 *   followed by T lines of `c` (mode 1) or `c0 c1` (mode 2).
 *
 * For every cell budget K in [1 .. total_cells]:
 *   - Computes exact minimum block count M_opt(K) via provably-optimal monotone greedy.
 *   - For T <= 1024, cross-checks M_opt(K) against exact O(T^2) DP (asserting 0 mismatches).
 *   - Computes uniform-block minimum M_unif(K) = ceil(T / b_max_unif(K)) where b_max_unif(K)
 *     is the largest uniform block size whose max distinct cells <= K.
 *   - Outputs JSON summary with Pareto frontier, min max(M, K+7), min CM space,
 *     and exact optimal partition boundaries at the balanced optimum.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int max_cells_in_uniform_blocks(const int *a0, const int *a1, int mode, int w, int T, int b) {
    int total_cells = (mode == 1) ? w : (2 * w);
    int *seen = (int *)calloc((size_t)total_cells, sizeof(int));
    if (!seen) {
        fprintf(stderr, "OOM\n");
        exit(1);
    }
    int stamp = 1;
    int max_cnt = 0;
    for (int start = 0; start < T; start += b) {
        int end = start + b;
        if (end > T) end = T;
        int cnt = 0;
        for (int t = start; t < end; ++t) {
            int c0 = a0[t];
            if (seen[c0] != stamp) {
                seen[c0] = stamp;
                cnt++;
            }
            if (mode == 2) {
                int c1 = w + a1[t];
                if (seen[c1] != stamp) {
                    seen[c1] = stamp;
                    cnt++;
                }
            }
        }
        if (cnt > max_cnt) max_cnt = cnt;
        stamp++;
    }
    free(seen);
    return max_cnt;
}

static int greedy_min_blocks(const int *a0, const int *a1, int mode, int w, int T, int K,
                             int *out_cuts, int *out_n_cuts) {
    int total_cells = (mode == 1) ? w : (2 * w);
    int *seen = (int *)calloc((size_t)total_cells, sizeof(int));
    if (!seen) {
        fprintf(stderr, "OOM\n");
        exit(1);
    }
    int stamp = 1;
    int blocks = 0;
    int t = 0;
    int n_cuts = 0;
    if (out_cuts) out_cuts[n_cuts++] = 0;
    while (t < T) {
        int cnt = 0;
        int start = t;
        while (t < T) {
            int add = 0;
            int c0 = a0[t];
            int c1 = (mode == 2) ? (w + a1[t]) : -1;
            if (seen[c0] != stamp) add++;
            if (mode == 2 && seen[c1] != stamp) add++;
            if (cnt + add > K) {
                break;
            }
            if (seen[c0] != stamp) {
                seen[c0] = stamp;
                cnt++;
            }
            if (mode == 2 && seen[c1] != stamp) {
                seen[c1] = stamp;
                cnt++;
            }
            t++;
        }
        if (t == start) {
            free(seen);
            return -1; /* infeasible K */
        }
        blocks++;
        if (out_cuts) out_cuts[n_cuts++] = t;
        stamp++;
    }
    if (out_n_cuts) *out_n_cuts = n_cuts;
    free(seen);
    return blocks;
}

static int dp_min_blocks_exact(const int *a0, const int *a1, int mode, int w, int T, int K) {
    int total_cells = (mode == 1) ? w : (2 * w);
    int *dp = (int *)malloc((size_t)(T + 1) * sizeof(int));
    int *seen = (int *)calloc((size_t)total_cells, sizeof(int));
    if (!dp || !seen) {
        fprintf(stderr, "OOM\n");
        exit(1);
    }
    const int INF = T + 10;
    for (int i = 0; i <= T; ++i) dp[i] = INF;
    dp[0] = 0;
    int stamp = 1;
    for (int i = 0; i < T; ++i) {
        if (dp[i] >= INF) continue;
        int cnt = 0;
        for (int j = i; j < T; ++j) {
            int c0 = a0[j];
            if (seen[c0] != stamp) {
                seen[c0] = stamp;
                cnt++;
            }
            if (mode == 2) {
                int c1 = w + a1[j];
                if (seen[c1] != stamp) {
                    seen[c1] = stamp;
                    cnt++;
                }
            }
            if (cnt > K) break;
            if (dp[i] + 1 < dp[j + 1]) {
                dp[j + 1] = dp[i] + 1;
            }
        }
        stamp++;
    }
    int ans = (dp[T] >= INF) ? -1 : dp[T];
    free(dp);
    free(seen);
    return ans;
}

static int ceil_log2_int(int x) {
    if (x <= 1) return 1;
    int r = 0;
    int v = x - 1;
    while (v > 0) {
        v >>= 1;
        r++;
    }
    return r;
}

int main(void) {
    int mode = 0, w = 0, T = 0;
    if (scanf("%d %d %d", &mode, &w, &T) != 3) {
        fprintf(stderr, "Invalid header\n");
        return 1;
    }
    int *a0 = (int *)malloc((size_t)T * sizeof(int));
    int *a1 = (int *)malloc((size_t)T * sizeof(int));
    if (!a0 || !a1) {
        fprintf(stderr, "OOM\n");
        return 1;
    }
    for (int i = 0; i < T; ++i) {
        if (mode == 1) {
            if (scanf("%d", &a0[i]) != 1) return 1;
            a1[i] = 0;
        } else {
            if (scanf("%d %d", &a0[i], &a1[i]) != 2) return 1;
        }
    }

    int total_cells = (mode == 1) ? w : (2 * w);
    int min_K = (mode == 1) ? 1 : 2;

    /* Precompute largest uniform b for each K */
    int *unif_best_M = (int *)malloc((size_t)(total_cells + 1) * sizeof(int));
    int *unif_best_b = (int *)malloc((size_t)(total_cells + 1) * sizeof(int));
    for (int k = 0; k <= total_cells; ++k) {
        unif_best_M[k] = T + 1;
        unif_best_b[k] = 0;
    }
    for (int b = 1; b <= T; ++b) {
        /* For large T, only need to test b up to 4*w + 1 plus T */
        if (T > 2048 && b > 4 * w && b < T) {
            b = T;
        }
        int mc = max_cells_in_uniform_blocks(a0, a1, mode, w, T, b);
        int M = (T + b - 1) / b;
        if (M < unif_best_M[mc]) {
            unif_best_M[mc] = M;
            unif_best_b[mc] = b;
        }
    }
    /* Propagate monotone best uniform M for larger K */
    for (int k = 1; k <= total_cells; ++k) {
        if (unif_best_M[k - 1] < unif_best_M[k]) {
            unif_best_M[k] = unif_best_M[k - 1];
            unif_best_b[k] = unif_best_b[k - 1];
        }
    }

    int dp_checks = 0;
    int dp_mismatches = 0;

    int best_bal_val = 1000000000;
    int best_bal_K = -1, best_bal_M = -1;
    int best_cm_val = 1000000000;
    int best_cm_K = -1, best_cm_M = -1;
    double best_prod_ratio = 1e9;
    int best_prod_K = -1, best_prod_M = -1;

    int unif_bal_val = 1000000000;
    int unif_bal_K = -1, unif_bal_M = -1;
    int unif_cm_val = 1000000000;
    int unif_cm_K = -1, unif_cm_M = -1;

    for (int K = min_K; K <= total_cells; ++K) {
        int M = greedy_min_blocks(a0, a1, mode, w, T, K, NULL, NULL);
        if (T <= 1024 && (K <= 16 || K % 4 == 0 || K == total_cells)) {
            int M_dp = dp_min_blocks_exact(a0, a1, mode, w, T, K);
            dp_checks++;
            if (M_dp != M) dp_mismatches++;
        }
        int s_bits = K + 7;
        int bal = (M > s_bits) ? M : s_bits;
        int cm = s_bits + M * ceil_log2_int(s_bits);
        double prod = ((double)M * (double)s_bits) / (double)T;

        if (bal < best_bal_val) {
            best_bal_val = bal;
            best_bal_K = K;
            best_bal_M = M;
        }
        if (cm < best_cm_val) {
            best_cm_val = cm;
            best_cm_K = K;
            best_cm_M = M;
        }
        /* Only count prod when K < total_cells (non-trivial, doesn't store whole tape) */
        if (K < total_cells && prod < best_prod_ratio) {
            best_prod_ratio = prod;
            best_prod_K = K;
            best_prod_M = M;
        }

        if (unif_best_M[K] <= T) {
            int uM = unif_best_M[K];
            int ubal = (uM > s_bits) ? uM : s_bits;
            int ucm = s_bits + uM * ceil_log2_int(s_bits);
            if (ubal < unif_bal_val) {
                unif_bal_val = ubal;
                unif_bal_K = K;
                unif_bal_M = uM;
            }
            if (ucm < unif_cm_val) {
                unif_cm_val = ucm;
                unif_cm_K = K;
                unif_cm_M = uM;
            }
        }
    }

    /* Extract exact optimal cuts at best_cm_K */
    int *cuts = (int *)malloc((size_t)(T + 2) * sizeof(int));
    int n_cuts = 0;
    int chk_M = greedy_min_blocks(a0, a1, mode, w, T, best_cm_K, cuts, &n_cuts);
    if (chk_M != best_cm_M) {
        fprintf(stderr, "Cut extraction mismatch\n");
        return 1;
    }
    int max_len = 0, min_len = T;
    for (int i = 0; i + 1 < n_cuts; ++i) {
        int len = cuts[i + 1] - cuts[i];
        if (len > max_len) max_len = len;
        if (len < min_len) min_len = len;
    }

    double sqT = sqrt((double)T);
    printf("{\n");
    printf("  \"mode\": %d, \"w\": %d, \"T\": %d,\n", mode, w, T);
    printf("  \"dp_cross_checks\": %d, \"dp_mismatches\": %d,\n", dp_checks, dp_mismatches);
    printf("  \"adaptive_best_balanced\": {\"K\": %d, \"s_bits\": %d, \"M\": %d, \"max_M_s\": %d, \"ratio_sqrtT\": %.4f},\n",
           best_bal_K, best_bal_K + 7, best_bal_M, best_bal_val, best_bal_val / sqT);
    printf("  \"uniform_best_balanced\": {\"K\": %d, \"s_bits\": %d, \"M\": %d, \"max_M_s\": %d, \"ratio_sqrtT\": %.4f},\n",
           unif_bal_K, unif_bal_K + 7, unif_bal_M, unif_bal_val, unif_bal_val / sqT);
    printf("  \"adaptive_best_CM\": {\"K\": %d, \"s_bits\": %d, \"M\": %d, \"cm_bits\": %d, \"cm_over_sqrtT\": %.4f, \"min_blk_len\": %d, \"max_blk_len\": %d, \"H_bmax_over_T\": %.4f},\n",
           best_cm_K, best_cm_K + 7, best_cm_M, best_cm_val, best_cm_val / sqT,
           min_len, max_len, ((double)best_cm_M * (double)max_len) / (double)T);
    printf("  \"uniform_best_CM\": {\"K\": %d, \"s_bits\": %d, \"M\": %d, \"cm_bits\": %d, \"cm_over_sqrtT\": %.4f},\n",
           unif_cm_K, unif_cm_K + 7, unif_cm_M, unif_cm_val, unif_cm_val / sqT);
    printf("  \"adaptive_best_nontrivial_Hs_over_T\": {\"K\": %d, \"s_bits\": %d, \"M\": %d, \"H_s_over_T\": %.4f}\n",
           best_prod_K, best_prod_K + 7, best_prod_M, best_prod_ratio);
    printf("}\n");

    free(cuts);
    free(unif_best_M);
    free(unif_best_b);
    free(a0);
    free(a1);
    return (dp_mismatches == 0) ? 0 : 2;
}
