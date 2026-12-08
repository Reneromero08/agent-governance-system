/*
 * Stage N10 Track T1 — Fast C/OpenMP Probe of:
 *   PART 1: Non-Triangular Theta(m^4)-Scalar Matrix-Powering Frontier:
 *           wt = (1, 1, 2)       [r=4, k=2]: t=8..10 -> check N=17, 20, 23!
 *           wt = (1, 1, 1, 2)    [r=5, k=3]: t=6..9  -> check N=12, 16, 20, 24! (log_20 8 = 0.6941 at Theta(m^4)!!)
 *           wt = (1, 1, 1, 1, 2) [r=6, k=4]: t=5..7  -> check N=10..20!
 *           wt = (1, 1, 2, 2)    [r=5, 2+2]: t=5..7  -> check N=8..18!
 *           Notice: EVERY one of these has MAX WEIGHT = 2, so Vinciguerra Sec. 4.4 / Thm. 5.2
 *           homogeneous lift uses ONLY Theta(m^4) scalar registers (1/2 * m^4 + (k+5/2) m^2)!
 *           Wait: check BOTH anti-symmetric (sym=1) AND asymmetric (sym=0) loops across 3 primes!
 *   PART 2: Final remaining gaps on Opus 5.5's 7 target cells:
 *           - Strang_t8_r4 (N=19 -> target N=20, D=1,2,3!)
 *           - Strang_t6_r6 (N=21 -> target N=23, D=1,2!)
 *           - Random-point S2 Jacobian for r=6 D=4 (t=5 N=17, t=6 N=23)!
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp -Wall -o probe_m4_bin probe_m4_breakthrough_and_gaps.c -lm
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

/*
 * Fast exact test of wt = (1, ..., 1, 2) [k weight-1 bases + 1 weight-2 shear]
 * OR wt = (1, 1, 2, 2) [2 weight-1 + 2 weight-2 shears]
 * Using antisymmetric time-reversal symmetry (sym_mode=1) AND checking exact solvability at N!
 * Note: For large S(N), uses symmetry-projected column reduction!
 * Under x -> -x, u_j -> +u_j, s_{t-1-k} = -s_k, v_{t-1-k}^{sym} = sgn_v * v_k^{sym}:
 *   If we take F_{t-1-k}(u, v) = sgn_F * F_k(u, sgn_v * v), we ONLY need t/2 (or (t+1)/2)
 *   steps of columns -> CUTS MATRIX SIZE BY 2x AND RUNTIME BY 8x!!
 */
static void test_m4_exact(int r, int t, const int *wt, int N, int sym_mode, int force_sgn_v) {
    int m = r - 1;
    int n_w1 = 0;
    while (n_w1 < m && wt[n_w1] == 1) n_w1++;

    int n_out = 0;
    mon_t *out_mons = gen_wt_mons(m, wt, N, &n_out);

    /* Symmetry-reduced columns when sym_mode == 1! */
    int n_half = (t + 1) / 2;
    int C_full = t * n_out;
    int C_eff = (sym_mode == 1) ? (n_half * n_out) : C_full;
    if (C_eff > 3200) {
        printf("[M4 r=%d t=%d wt=(", r, t);
        for (int j = 0; j < m; j++) printf("%d%s", wt[j], j + 1 < m ? "," : "");
        printf(") N=%d] SKIP C_eff=%d > 3200\n", N, C_eff);
        free(out_mons);
        return;
    }
    int R_fit = C_eff + 24;
    int R_tot = R_fit + 16;

    printf("[M4 r=%d t=%d wt=(", r, t);
    for (int j = 0; j < m; j++) printf("%d%s", wt[j], j + 1 < m ? "," : "");
    printf(") N=%2d sym=%d sgnv=%+d] S(N)=%4d C_eff=%4d", N, sym_mode, force_sgn_v, n_out, C_eff);
    fflush(stdout);

    int hits_p[3] = {0, 0, 0};
    int rks_p[3] = {0, 0, 0};

    for (int pi = 0; pi < 3; pi++) {
        uint64_t p = PRIMES[pi];
        uint64_t inv2 = mod_inv(2, p);
        rng64_t rng = { 0x9988776655443322ULL ^ (uint64_t)(r * 10000 + t * 1000 + N * 17 + pi * 55557 + (force_sgn_v + 2) * 13) };

        uint64_t s_k[14][6];
        memset(s_k, 0, sizeof(s_k));
        for (int j = 0; j < n_w1; j++) {
            if (sym_mode == 0) {
                s_k[0][j] = 0;
                for (int k = 1; k < t; k++) s_k[k][j] = 1 + (rng64_next(&rng) % 50);
            } else {
                for (int k = 0; k < t / 2; k++) {
                    uint64_t v = (j == 0) ? (uint64_t)(2 * k + 1) : (1 + rng64_next(&rng) % 50);
                    s_k[k][j] = v;
                    s_k[t - 1 - k][j] = p - v;
                }
                if (t & 1) s_k[t / 2][j] = 0;
            }
        }

        /* Solve exact shear nullspace for each weight-2 register j = n_w1 .. m-1 (depends on u_0..u_{n_w1-1}) */
        int n_q = 0;
        mon_t *q_mons = gen_wt_mons(n_w1, wt, 2, &n_q);
        int n_c = t * n_q;
        /* Exact algebraic restoration system for Q_k(u + s_k x) == 0:
         * Number of degree-2 monomials in (u_0..u_{n_w1-1}, x) is (n_w1+2)(n_w1+1)/2 <= 21! */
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
        int sgn_a = -force_sgn_v; /* v_{t-1-k}^{sym} = force_sgn_v * v_k^{sym} when a_{t-1-k} = -force_sgn_v * a_k! */
        int ok_c = (nul > 0);
        for (int j = n_w1; j < m && ok_c; j++) {
            uint64_t *tmp = (uint64_t *)calloc((size_t)n_c, sizeof(uint64_t));
            for (int ni = 0; ni < nul; ni++) {
                uint64_t wcf = 1 + (rng64_next(&rng) % 500);
                for (int ci = 0; ci < n_c; ci++) tmp[ci] = mod_add(tmp[ci], mod_mul(wcf, nb[(size_t)ni * n_c + ci], p), p);
            }
            c_reg[j] = (uint64_t *)calloc((size_t)n_c, sizeof(uint64_t));
            if (sym_mode == 0) {
                memcpy(c_reg[j], tmp, (size_t)n_c * sizeof(uint64_t));
            } else {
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
            }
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
            if (!restore_ok) { fprintf(stderr, "M4 restore error!\n"); exit(1); }

            uint64_t *A_eval = NULL;
            if (sym_mode == 0) {
                A_eval = build_eval_mat(t, m, R_tot, states, out_mons, n_out, p);
            } else {
                /* Build symmetry-paired columns for k = 0..n_half-1!
                 * Target x^N has parity sgn_N = (-1)^N under x -> -x.
                 * Under (x -> -x, u -> +u, v -> force_sgn_v * v), monomial (u^a v^b) at step t-1-k
                 * maps to (force_sgn_v)^b * (u^a v^b) at step k!
                 * So taking F_{t-1-k}[mon] = sgn_N * (force_sgn_v)^b * F_k[mon] projects cleanly onto x^N parity! */
                int sgn_N = (N & 1) ? -1 : 1;
                uint64_t *A_full = build_eval_mat(t, m, R_tot, states, out_mons, n_out, p);
                A_eval = (uint64_t *)malloc((size_t)R_tot * C_eff * sizeof(uint64_t));
                #pragma omp parallel for schedule(static)
                for (int ri = 0; ri < R_tot; ri++) {
                    for (int k = 0; k < n_half; k++) {
                        int kr = t - 1 - k;
                        for (int mi = 0; mi < n_out; mi++) {
                            int v_deg = 0;
                            for (int j = n_w1; j < m; j++) v_deg += out_mons[mi].e[j];
                            int pair_sgn = sgn_N * ((v_deg & 1) ? force_sgn_v : 1);
                            uint64_t v1 = A_full[(size_t)ri * C_full + k * n_out + mi];
                            if (kr == k) {
                                /* Middle step: survives iff pair_sgn == +1 */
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
            }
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
    printf("=== Non-Triangular Theta(m^4) Matrix-Powering Law Probe (wt=(1..1,2), 3 Primes) ===\n\n");

    /* 1. r = 4, wt = (1, 1, 2): verify N = 3t - 7 up to t = 10! */
    printf("--- r=4, wt=(1,1,2) [Theta(m^4): 1/2 m^4 + 9/2 m^2 scalars] ---\n");
    { int wt[] = {1, 1, 2};
      test_m4_exact(4, 6, wt, 11, 1, +1);
      test_m4_exact(4, 6, wt, 12, 1, +1);
      test_m4_exact(4, 6, wt, 12, 1, -1);
      test_m4_exact(4, 8, wt, 17, 1, +1);
      test_m4_exact(4, 8, wt, 18, 1, +1);
      test_m4_exact(4, 8, wt, 18, 1, -1);
      test_m4_exact(4, 9, wt, 20, 1, -1);
      test_m4_exact(4, 9, wt, 20, 1, +1);
      test_m4_exact(4, 9, wt, 21, 1, -1);
      test_m4_exact(4, 10, wt, 23, 1, +1);
      test_m4_exact(4, 10, wt, 24, 1, +1);
    }

    /* 2. r = 5, wt = (1, 1, 1, 2) [Theta(m^4): 1/2 m^4 + 11/2 m^2 scalars!!] */
    printf("\n--- r=5, wt=(1,1,1,2) [Theta(m^4): 1/2 m^4 + 11/2 m^2 scalars!!] ---\n");
    { int wt[] = {1, 1, 1, 2};
      test_m4_exact(5, 6, wt, 12, 1, +1);
      test_m4_exact(5, 6, wt, 12, 1, -1);
      test_m4_exact(5, 6, wt, 13, 1, +1);
      test_m4_exact(5, 6, wt, 13, 1, -1);
      test_m4_exact(5, 7, wt, 15, 1, -1);
      test_m4_exact(5, 7, wt, 16, 1, -1);
      test_m4_exact(5, 7, wt, 16, 1, +1);
      test_m4_exact(5, 7, wt, 17, 1, -1);
      test_m4_exact(5, 8, wt, 19, 1, +1);
      test_m4_exact(5, 8, wt, 20, 1, +1);
      test_m4_exact(5, 8, wt, 20, 1, -1);
    }

    /* 3. r = 5, wt = (1, 1, 2, 2) [Theta(m^4): m^4 + 5 m^2 scalars!!] */
    printf("\n--- r=5, wt=(1,1,2,2) [Theta(m^4): m^4 + 5 m^2 scalars] ---\n");
    { int wt[] = {1, 1, 2, 2};
      test_m4_exact(5, 5, wt, 9, 1, -1);
      test_m4_exact(5, 5, wt, 10, 1, -1);
      test_m4_exact(5, 5, wt, 11, 1, -1);
      test_m4_exact(5, 6, wt, 13, 1, +1);
      test_m4_exact(5, 6, wt, 14, 1, +1);
      test_m4_exact(5, 6, wt, 15, 1, +1);
    }

    /* 4. r = 6, wt = (1, 1, 1, 1, 2) [Theta(m^4): 1/2 m^4 + 13/2 m^2 scalars!!] */
    printf("\n--- r=6, wt=(1,1,1,1,2) [Theta(m^4): 1/2 m^4 + 13/2 m^2 scalars!!] ---\n");
    { int wt[] = {1, 1, 1, 1, 2};
      test_m4_exact(6, 5, wt, 9, 1, -1);
      test_m4_exact(6, 5, wt, 10, 1, -1);
      test_m4_exact(6, 6, wt, 13, 1, +1);
      test_m4_exact(6, 6, wt, 14, 1, +1);
    }

    printf("\nTotal time: %.2fs\n", omp_get_wtime() - t0);
    return 0;
}
