/*
 * Stage N10 Track T1 — Deep Probe of:
 *   1. Theta(m^4) Non-Triangular Matrix-Powering Frontier:
 *      - r=5, wt=(1,1,2,2)   at t=7 (N=15,16,17) & t=8 (N=19,20,21)
 *      - r=5, wt=(1,2,2,2)   at t=6,7,8
 *      - r=6, wt=(1,1,2,2,2) at t=5,6 (N=10..18)
 *      - r=6, wt=(1,2,2,2,2) at t=5,6 (N=10..18)
 *      - r=5, wt=(1,1,1,2)   at t=8 (N=19,20 with C_eff <= 4000!)
 *   2. Wait: ALSO check if wt=(1,1,2,2,2) at r=6, t=6 hits N=23 or r=6, t=5 hits N=17!
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp -Wall -o probe_m4_f2_bin probe_m4_frontier2.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "fast_gf_linalg.h"

static const uint64_t PRIMES[3] = {1000000007ULL, 1000000009ULL, 1000000021ULL};
typedef struct { int e[6]; } mon_t;

static int gen_mons_rec(int m, const int *wt, int idx, int cur_wt, int exact_wt,
                        int cur[6], mon_t *out, int cap) {
    if (idx == m) {
        if (cur_wt == exact_wt) {
            if (out && cap > 0) for (int j = 0; j < 6; j++) out[0].e[j] = (j < m ? cur[j] : 0);
            return 1;
        }
        return 0;
    }
    int lim = (exact_wt - cur_wt) / wt[idx];
    int total = 0;
    for (int e = 0; e <= lim; e++) {
        cur[idx] = e;
        total += gen_mons_rec(m, wt, idx + 1, cur_wt + e * wt[idx], exact_wt,
                              cur, out ? (out + total) : NULL, cap - total);
    }
    return total;
}

static mon_t *gen_wt_mons(int m, const int *wt, int exact_wt, int *out_n) {
    int cur[6] = {0};
    int n = gen_mons_rec(m, wt, 0, 0, exact_wt, cur, NULL, 0);
    mon_t *arr = (mon_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(mon_t));
    gen_mons_rec(m, wt, 0, 0, exact_wt, cur, arr, n);
    *out_n = n;
    return arr;
}

static uint64_t *build_eval_mat(int t, int m, int R_tot, uint64_t **states,
                                const mon_t *mons, int n_mon, uint64_t p) {
    int C = t * n_mon;
    uint64_t *A = (uint64_t *)malloc((size_t)R_tot * C * sizeof(uint64_t));
    int max_e[6] = {0};
    for (int i = 0; i < n_mon; i++)
        for (int j = 0; j < m; j++)
            if (mons[i].e[j] > max_e[j]) max_e[j] = mons[i].e[j];

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < R_tot; r++) {
        uint64_t pw[6][32];
        for (int k = 0; k < t; k++) {
            const uint64_t *st = states[k] + (size_t)r * m;
            for (int j = 0; j < m; j++) {
                pw[j][0] = 1;
                for (int e = 1; e <= max_e[j]; e++) pw[j][e] = mod_mul(pw[j][e - 1], st[j], p);
            }
            uint64_t *arow = A + (size_t)r * C + k * n_mon;
            for (int mi = 0; mi < n_mon; mi++) {
                uint64_t val = 1;
                for (int j = 0; j < m; j++) {
                    int e = mons[mi].e[j];
                    if (e > 0) val = mod_mul(val, pw[j][e], p);
                }
                arow[mi] = val;
            }
        }
    }
    return A;
}

/* Support INDEPENDENT parity sgn_v[j] for each weight-2 register j = n_w1 .. m-1! */
static void test_m4_general(int r, int t, const int *wt, int N, const int *sgn_v_list) {
    int m = r - 1;
    int n_w1 = 0;
    while (n_w1 < m && wt[n_w1] == 1) n_w1++;

    int n_out = 0;
    mon_t *out_mons = gen_wt_mons(m, wt, N, &n_out);
    int n_half = (t + 1) / 2;
    int C_full = t * n_out;
    int C_eff = n_half * n_out;
    if (C_eff > 3800) {
        printf("[M4G r=%d t=%d N=%d] SKIP C_eff=%d\n", r, t, N, C_eff);
        free(out_mons);
        return;
    }
    int R_fit = C_eff + 24;
    int R_tot = R_fit + 16;

    printf("[M4G r=%d t=%d wt=(", r, t);
    for (int j = 0; j < m; j++) printf("%d%s", wt[j], j + 1 < m ? "," : "");
    printf(") N=%2d sgns=(", N);
    for (int j = n_w1; j < m; j++) printf("%+d%s", sgn_v_list[j - n_w1], j + 1 < m ? "," : "");
    printf(")] S(N)=%4d C_eff=%4d", n_out, C_eff);
    fflush(stdout);

    int hits_p[3] = {0, 0, 0};
    int rks_p[3] = {0, 0, 0};

    for (int pi = 0; pi < 3; pi++) {
        uint64_t p = PRIMES[pi];
        uint64_t inv2 = mod_inv(2, p);
        rng64_t rng = { 0x11223344AABBCCDDULL ^ (uint64_t)(r * 10000 + t * 1000 + N * 37 + pi * 99991) };

        uint64_t s_k[14][6];
        memset(s_k, 0, sizeof(s_k));
        for (int j = 0; j < n_w1; j++) {
            for (int k = 0; k < t / 2; k++) {
                uint64_t v = (j == 0) ? (uint64_t)(2 * k + 1) : (1 + rng64_next(&rng) % 50);
                s_k[k][j] = v;
                s_k[t - 1 - k][j] = p - v;
            }
            if (t & 1) s_k[t / 2][j] = 0;
        }

        int n_q = 0;
        mon_t *q_mons = gen_wt_mons(n_w1, wt, 2, &n_q);
        int n_c = t * n_q;
        int R_w = n_c + 30;
        uint64_t *Mw = (uint64_t *)malloc((size_t)R_w * n_c * sizeof(uint64_t));
        for (int ri = 0; ri < R_w; ri++) {
            uint64_t u0[6], xv = rng64_mod(&rng, p);
            for (int j = 0; j < n_w1; j++) u0[j] = rng64_mod(&rng, p);
            for (int k = 0; k < t; k++) {
                uint64_t uk[6];
                for (int j = 0; j < n_w1; j++) uk[j] = mod_add(u0[j], mod_mul(s_k[k][j], xv, p), p);
                for (int mi = 0; mi < n_q; mi++) {
                    uint64_t mv = 1;
                    for (int j = 0; j < n_w1; j++)
                        for (int e = 0; e < q_mons[mi].e[j]; e++) mv = mod_mul(mv, uk[j], p);
                    Mw[(size_t)ri * n_c + k * n_q + mi] = mv;
                }
            }
        }
        uint64_t *nb = NULL; int nul = 0;
        gf_nullspace(Mw, n_c + 12, n_c, p, &nb, &nul);
        free(Mw);

        uint64_t *c_reg[6] = {NULL};
        int ok_c = (nul > 0);
        for (int j = n_w1; j < m && ok_c; j++) {
            int sv = sgn_v_list[j - n_w1];
            int sgn_a = -sv;
            uint64_t *tmp = (uint64_t *)calloc((size_t)n_c, sizeof(uint64_t));
            for (int ni = 0; ni < nul; ni++) {
                uint64_t wcf = 1 + (rng64_next(&rng) % 500);
                for (int ci = 0; ci < n_c; ci++) tmp[ci] = mod_add(tmp[ci], mod_mul(wcf, nb[(size_t)ni * n_c + ci], p), p);
            }
            c_reg[j] = (uint64_t *)calloc((size_t)n_c, sizeof(uint64_t));
            int nz = 0;
            for (int k = 0; k < t; k++) {
                for (int mi = 0; mi < n_q; mi++) {
                    uint64_t v1 = tmp[k * n_q + mi];
                    uint64_t v2 = tmp[(t - 1 - k) * n_q + mi];
                    c_reg[j][k * n_q + mi] = (sgn_a == 1) ? mod_add(v1, v2, p) : mod_sub(v1, v2, p);
                    if (c_reg[j][k * n_q + mi] != 0) nz = 1;
                }
            }
            if (!nz) ok_c = 0;
            free(tmp);
        }
        free(nb);

        if (ok_c) {
            uint64_t *Y0 = (uint64_t *)malloc((size_t)R_tot * m * sizeof(uint64_t));
            uint64_t *x_o = (uint64_t *)malloc((size_t)R_tot * sizeof(uint64_t));
            for (int ri = 0; ri < R_tot; ri++) {
                x_o[ri] = rng64_mod(&rng, p);
                for (int j = 0; j < m; j++) Y0[(size_t)ri * m + j] = rng64_mod(&rng, p);
            }
            uint64_t *states[14];
            for (int k = 0; k < t; k++) states[k] = (uint64_t *)malloc((size_t)R_tot * m * sizeof(uint64_t));

            int restore_ok = 1;
            #pragma omp parallel for schedule(static) reduction(&&:restore_ok)
            for (int ri = 0; ri < R_tot; ri++) {
                uint64_t cur[6], sym[6];
                for (int j = 0; j < m; j++) cur[j] = Y0[(size_t)ri * m + j];
                for (int k = 0; k < t; k++) {
                    for (int j = 0; j < n_w1; j++) {
                        cur[j] = mod_add(Y0[(size_t)ri * m + j], mod_mul(s_k[k][j], x_o[ri], p), p);
                        sym[j] = cur[j];
                    }
                    for (int j = n_w1; j < m; j++) {
                        uint64_t dv = 0;
                        for (int mi = 0; mi < n_q; mi++) {
                            uint64_t cf = c_reg[j][k * n_q + mi];
                            if (!cf) continue;
                            uint64_t mv = 1;
                            for (int l = 0; l < n_w1; l++)
                                for (int e = 0; e < q_mons[mi].e[l]; e++) mv = mod_mul(mv, sym[l], p);
                            dv = mod_add(dv, mod_mul(cf, mv, p), p);
                        }
                        sym[j] = mod_add(cur[j], mod_mul(dv, inv2, p), p);
                        cur[j] = mod_add(cur[j], dv, p);
                    }
                    for (int j = 0; j < m; j++) states[k][(size_t)ri * m + j] = sym[j];
                }
                for (int j = n_w1; j < m; j++) if (cur[j] != Y0[(size_t)ri * m + j]) restore_ok = 0;
            }
            if (!restore_ok) { fprintf(stderr, "M4G restore error!\n"); exit(1); }

            int sgn_N = (N & 1) ? -1 : 1;
            uint64_t *A_full = build_eval_mat(t, m, R_tot, states, out_mons, n_out, p);
            uint64_t *A_eval = (uint64_t *)malloc((size_t)R_tot * C_eff * sizeof(uint64_t));
            #pragma omp parallel for schedule(static)
            for (int ri = 0; ri < R_tot; ri++) {
                for (int k = 0; k < n_half; k++) {
                    int kr = t - 1 - k;
                    for (int mi = 0; mi < n_out; mi++) {
                        int pair_sgn = sgn_N;
                        for (int j = n_w1; j < m; j++) {
                            if ((out_mons[mi].e[j] & 1) && sgn_v_list[j - n_w1] == -1) pair_sgn = -pair_sgn;
                        }
                        uint64_t v1 = A_full[(size_t)ri * C_full + k * n_out + mi];
                        if (kr == k) {
                            A_eval[(size_t)ri * C_eff + k * n_out + mi] = (pair_sgn == 1) ? v1 : 0;
                        } else {
                            uint64_t v2 = A_full[(size_t)ri * C_full + kr * n_out + mi];
                            A_eval[(size_t)ri * C_eff + k * n_out + mi] =
                                (pair_sgn == 1) ? mod_add(v1, v2, p) : mod_sub(v1, v2, p);
                        }
                    }
                }
            }
            free(A_full);
            unsigned char hmask[32];
            int rk = gf_eval_hits(A_eval, R_fit, R_tot, C_eff, x_o, N, p, hmask);
            rks_p[pi] = rk;
            if (hmask[N]) hits_p[pi] = 1;
            free(A_eval);
            for (int k = 0; k < t; k++) free(states[k]);
            free(Y0); free(x_o);
        }
        for (int j = n_w1; j < m; j++) free(c_reg[j]);
        free(q_mons);
    }
    double eps = log((double)t) / log((double)N);
    printf(" -> rk=[%d,%d,%d] HIT=[%d,%d,%d] (eps=%.6f)%s\n",
           rks_p[0], rks_p[1], rks_p[2], hits_p[0], hits_p[1], hits_p[2], eps,
           (hits_p[0] && hits_p[1] && hits_p[2]) ? "  *** 3-PRIME HIT!! ***" : "");
    free(out_mons);
}

int main(void) {
    omp_set_num_threads(8);
    double t0 = omp_get_wtime();
    printf("=== Deep Theta(m^4) Non-Triangular Matrix-Powering Frontier (Mixed Parities, 3 Primes) ===\n\n");

    /* 1. r=5, wt=(1,1,2,2) with BOTH same (+1,+1) AND MIXED (+1,-1) parities!! */
    printf("--- r=5, wt=(1,1,2,2) [m^4 + 5 m^2 scalars] ---\n");
    { int wt[] = {1, 1, 2, 2};
      int sp[] = {+1, +1}, sm[] = {-1, -1}, sx[] = {+1, -1};
      test_m4_general(5, 5, wt, 10, sx);
      test_m4_general(5, 5, wt, 11, sx);
      test_m4_general(5, 6, wt, 13, sx);
      test_m4_general(5, 6, wt, 14, sx);
      test_m4_general(5, 6, wt, 14, sm);
      test_m4_general(5, 6, wt, 15, sx);
      test_m4_general(5, 7, wt, 16, sx);
      test_m4_general(5, 7, wt, 17, sx);
      test_m4_general(5, 7, wt, 17, sm);
      test_m4_general(5, 7, wt, 17, sp);
      test_m4_general(5, 7, wt, 18, sx);
      test_m4_general(5, 8, wt, 20, sx);
      test_m4_general(5, 8, wt, 21, sx);
      test_m4_general(5, 8, wt, 21, sp);
    }

    /* 2. r=5, wt=(1,2,2,2) [3/2 m^4 + 9/2 m^2 scalars] */
    printf("\n--- r=5, wt=(1,2,2,2) [3/2 m^4 + 9/2 m^2 scalars] ---\n");
    { int wt[] = {1, 2, 2, 2};
      int sx[] = {+1, -1, +1}, sp[] = {+1, +1, +1};
      test_m4_general(5, 6, wt, 13, sx);
      test_m4_general(5, 6, wt, 14, sx);
      test_m4_general(5, 7, wt, 17, sx);
      test_m4_general(5, 8, wt, 20, sx);
      test_m4_general(5, 8, wt, 21, sx);
      test_m4_general(5, 8, wt, 21, sp);
    }

    /* 3. r=6, wt=(1,1,2,2,2) [3/2 m^4 + 11/2 m^2 scalars] */
    printf("\n--- r=6, wt=(1,1,2,2,2) [3/2 m^4 + 11/2 m^2 scalars] ---\n");
    { int wt[] = {1, 1, 2, 2, 2};
      int sx[] = {+1, -1, +1};
      test_m4_general(6, 5, wt, 11, sx);
      test_m4_general(6, 5, wt, 12, sx);
      test_m4_general(6, 5, wt, 13, sx);
      test_m4_general(6, 6, wt, 15, sx);
      test_m4_general(6, 6, wt, 16, sx);
      test_m4_general(6, 6, wt, 17, sx);
      test_m4_general(6, 6, wt, 18, sx);
    }

    /* 4. r=6, wt=(1,2,2,2,2) [2 m^4 + 5 m^2 scalars] */
    printf("\n--- r=6, wt=(1,2,2,2,2) [2 m^4 + 5 m^2 scalars] ---\n");
    { int wt[] = {1, 2, 2, 2, 2};
      int sx[] = {+1, -1, +1, -1};
      test_m4_general(6, 6, wt, 15, sx);
      test_m4_general(6, 6, wt, 16, sx);
      test_m4_general(6, 6, wt, 17, sx);
    }

    printf("\nTotal time: %.2fs\n", omp_get_wtime() - t0);
    return 0;
}
