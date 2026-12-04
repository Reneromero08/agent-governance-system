/*
 * Stage N10 Track T1 — Blazing-Fast C/OpenMP 3-Prime Multi-Axis, Equal-Weight SL_2-Mixed,
 * Nonlinear-Coupled, & Non-Commuting Nilpotent Closed-Loop Discovery Engine.
 *
 * Strictly inside Vinciguerra Def. 2.2 passive register programs RP^{pass}_K(r, t).
 * Tests across 3 distinct primes: 1000000007, 1000000009, 1000000021.
 * Strictly capped to <= 8 OpenMP threads (OMP_NUM_THREADS=8).
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp -Wall -o probe_n10_topologies_bin probe_n10_topologies.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "fast_gf_linalg.h"

static const uint64_t PRIMES[3] = {1000000007ULL, 1000000009ULL, 1000000021ULL};

/* Monomial generator for m <= 5 variables with weights wt[0..m-1] */
typedef struct {
    int e[5];
} mon_t;

static int gen_mons_rec(int m, const int *wt, int idx, int cur_wt, int exact_wt, int max_wt,
                        int cur[5], mon_t *out, int cap) {
    if (idx == m) {
        if ((exact_wt >= 0 && cur_wt == exact_wt) || (exact_wt < 0 && cur_wt <= max_wt)) {
            if (out && cap > 0) {
                for (int j = 0; j < 5; j++) out[0].e[j] = (j < m ? cur[j] : 0);
            }
            return 1;
        }
        return 0;
    }
    int lim = ((exact_wt >= 0 ? exact_wt : max_wt) - cur_wt) / wt[idx];
    int total = 0;
    for (int e = 0; e <= lim; e++) {
        cur[idx] = e;
        int got = gen_mons_rec(m, wt, idx + 1, cur_wt + e * wt[idx], exact_wt, max_wt,
                               cur, out ? (out + total) : NULL, cap - total);
        total += got;
    }
    return total;
}

static mon_t *gen_weighted_mons(int m, const int *wt, int exact_wt, int max_wt, int *out_n) {
    int cur[5] = {0};
    int n = gen_mons_rec(m, wt, 0, 0, exact_wt, max_wt, cur, NULL, 0);
    mon_t *arr = (mon_t *)malloc((size_t)n * sizeof(mon_t));
    gen_mons_rec(m, wt, 0, 0, exact_wt, max_wt, cur, arr, n);
    *out_n = n;
    return arr;
}

/* Build evaluation matrix A (R_tot x (t * n_mon)) from states[t][R_tot * m] */
static uint64_t *build_eval_mat(int t, int m, int R_tot, uint64_t **states,
                                const mon_t *mons, int n_mon, uint64_t p) {
    int C = t * n_mon;
    uint64_t *A = (uint64_t *)malloc((size_t)R_tot * C * sizeof(uint64_t));
    int max_e[5] = {0};
    for (int i = 0; i < n_mon; i++) {
        for (int j = 0; j < m; j++) {
            if (mons[i].e[j] > max_e[j]) max_e[j] = mons[i].e[j];
        }
    }
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < R_tot; r++) {
        uint64_t pw[5][32];
        for (int k = 0; k < t; k++) {
            const uint64_t *st = states[k] + (size_t)r * m;
            for (int j = 0; j < m; j++) {
                pw[j][0] = 1;
                for (int e = 1; e <= max_e[j]; e++) {
                    pw[j][e] = mod_mul(pw[j][e - 1], st[j], p);
                }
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

/* ============================================================================
 * FAMILY M1: Multi-Axis 2D-Base (u1, u2, ...) Weighted-Homogeneous Coupled Loops
 *   u1, u2 traverse an arbitrary closed t-gon in K^2 (each edge moves ONE axis,
 *   OR arbitrary SL_2-rotated 1-access shift (alpha_k, beta_k) with sum=0!).
 *   Higher registers w_j (weight d_j) receive FULL weighted-homogeneous polynomial
 *   shears P_{k,j}(u1, u2, w_2..w_{j-1}) solved from EXACT restoration nullspace!
 * ============================================================================ */
static void test_family_m1(int r, int t, const int *wt, int target_N, int n_trials,
                           int axis_mode, const char *tag) {
    /* axis_mode: 0 = alternating/axis-aligned polygon, 1 = general SL_2 rotated shifts (alpha_k, beta_k) */
    int m = r - 1;
    int n_out_mon = 0;
    mon_t *out_mons = gen_weighted_mons(m, wt, target_N, -1, &n_out_mon);
    int C_out = t * n_out_mon;
    int R_fit = C_out + 24;
    int R_tot = R_fit + 16;

    printf("[M1 %s r=%d t=%d wt=(", tag, r, t);
    for (int j = 0; j < m; j++) printf("%d%s", wt[j], j + 1 < m ? "," : "");
    printf(") N=%d] S(N)=%d C=%d", target_N, n_out_mon, C_out);
    fflush(stdout);

    int hits_per_prime[3] = {0, 0, 0};
    int ranks_per_prime[3] = {0, 0, 0};
    int max_hit_overall = 0;

    for (int pi = 0; pi < 3; pi++) {
        uint64_t p = PRIMES[pi];
        rng64_t rng = { 0x123456789ABCDEF0ULL ^ (uint64_t)(r * 10000 + t * 1000 + target_N * 10 + pi * 99991 + axis_mode * 777) };

        /* Generate shear monomial lists for each register j with wt[j] >= 2 (depends only on regs < j) */
        mon_t *sh_mons[5] = {NULL};
        int n_sh[5] = {0};
        for (int j = 0; j < m; j++) {
            if (wt[j] >= 2 && j > 0) {
                sh_mons[j] = gen_weighted_mons(j, wt, wt[j], -1, &n_sh[j]);
            }
        }

        int best_rank = 0;
        for (int tr = 0; tr < n_trials; tr++) {
            /* Construct closed walk for all weight-1 registers (indices j with wt[j] == 1) */
            int n_w1 = 0;
            while (n_w1 < m && wt[n_w1] == 1) n_w1++;

            uint64_t shift_s[12][5]; /* cumulative shift s_{k, j} of reg j before step k */
            memset(shift_s, 0, sizeof(shift_s));
            if (axis_mode == 0 && n_w1 == 2) {
                /* Each step shifts ONLY u1 OR u2 (pure axis-aligned 1-access steps!) */
                uint64_t cur0 = 0, cur1 = 0;
                for (int k = 0; k < t; k++) {
                    shift_s[k][0] = cur0;
                    shift_s[k][1] = cur1;
                    if (k == t - 2) {
                        /* Close reg 0 */
                        cur0 = 0;
                    } else if (k == t - 1) {
                        /* Close reg 1 */
                        cur1 = 0;
                    } else {
                        int ax = k & 1;
                        uint64_t step_v = 1 + (rng64_next(&rng) % 25);
                        if (ax == 0) cur0 = mod_add(cur0, step_v, p);
                        else cur1 = mod_add(cur1, step_v, p);
                    }
                }
            } else {
                /* General SL_{n_w1}-rotated 1-access shift vector per step (each step is 1 input access after SL mix!) */
                for (int j = 0; j < n_w1; j++) {
                    shift_s[0][j] = 0;
                    for (int k = 1; k < t; k++) {
                        shift_s[k][j] = 1 + (rng64_next(&rng) % 50);
                    }
                }
            }

            /* Iteratively solve exact restoration nullspace for registers j = n_w1 .. m-1 */
            /* Store shear coeffs c_reg[j][k * n_sh[j] + mi] */
            uint64_t *c_reg[5] = {NULL};
            int ok_loop = 1;
            int R_w = 240;
            uint64_t *Y_w = (uint64_t *)malloc((size_t)R_w * m * sizeof(uint64_t));
            uint64_t *x_w = (uint64_t *)malloc((size_t)R_w * sizeof(uint64_t));
            for (int ri = 0; ri < R_w; ri++) {
                x_w[ri] = rng64_mod(&rng, p);
                for (int j = 0; j < m; j++) Y_w[(size_t)ri * m + j] = rng64_mod(&rng, p);
            }

            /* Maintain trajectories traj_w[k][ri * m + j] for already-solved regs 0..j-1 */
            uint64_t *traj_w[12];
            for (int k = 0; k < t; k++) {
                traj_w[k] = (uint64_t *)malloc((size_t)R_w * m * sizeof(uint64_t));
                for (int ri = 0; ri < R_w; ri++) {
                    for (int j = 0; j < n_w1; j++) {
                        traj_w[k][(size_t)ri * m + j] = mod_add(Y_w[(size_t)ri * m + j], mod_mul(shift_s[k][j], x_w[ri], p), p);
                    }
                    for (int j = n_w1; j < m; j++) traj_w[k][(size_t)ri * m + j] = Y_w[(size_t)ri * m + j];
                }
            }

            for (int j = n_w1; j < m; j++) {
                int n_c = t * n_sh[j];
                if (n_c + 20 > R_w) {
                    /* Grow R_w? All our n_c <= 200 here */
                    ok_loop = 0;
                    break;
                }
                int R_wf = n_c + 12;
                uint64_t *Mw = (uint64_t *)malloc((size_t)R_w * n_c * sizeof(uint64_t));
                for (int ri = 0; ri < R_w; ri++) {
                    uint64_t pw[5][16];
                    for (int k = 0; k < t; k++) {
                        const uint64_t *st = traj_w[k] + (size_t)ri * m;
                        for (int l = 0; l < j; l++) {
                            pw[l][0] = 1;
                            for (int e = 1; e <= wt[j]; e++) pw[l][e] = mod_mul(pw[l][e - 1], st[l], p);
                        }
                        for (int mi = 0; mi < n_sh[j]; mi++) {
                            uint64_t val = 1;
                            for (int l = 0; l < j; l++) {
                                int e = sh_mons[j][mi].e[l];
                                if (e > 0) val = mod_mul(val, pw[l][e], p);
                            }
                            Mw[(size_t)ri * n_c + k * n_sh[j] + mi] = val;
                        }
                    }
                }
                uint64_t *null_B = NULL;
                int nullity = 0;
                gf_nullspace(Mw, R_wf, n_c, p, &null_B, &nullity);
                if (nullity == 0) {
                    free(Mw);
                    ok_loop = 0;
                    break;
                }
                c_reg[j] = (uint64_t *)calloc((size_t)n_c, sizeof(uint64_t));
                for (int ni = 0; ni < nullity; ni++) {
                    uint64_t wcf = 1 + (rng64_next(&rng) % 500);
                    for (int ci = 0; ci < n_c; ci++) {
                        c_reg[j][ci] = mod_add(c_reg[j][ci], mod_mul(wcf, null_B[(size_t)ni * n_c + ci], p), p);
                    }
                }
                /* Verify restoration on holdout rows R_wf .. R_w-1 AND update traj_w for reg j */
                for (int ri = 0; ri < R_w; ri++) {
                    uint64_t cur_v = Y_w[(size_t)ri * m + j];
                    for (int k = 0; k < t; k++) {
                        traj_w[k][(size_t)ri * m + j] = cur_v;
                        uint64_t dv = 0;
                        for (int mi = 0; mi < n_sh[j]; mi++) {
                            dv = mod_add(dv, mod_mul(c_reg[j][k * n_sh[j] + mi],
                                                     Mw[(size_t)ri * n_c + k * n_sh[j] + mi], p), p);
                        }
                        cur_v = mod_add(cur_v, dv, p);
                    }
                    if (cur_v != Y_w[(size_t)ri * m + j]) {
                        ok_loop = 0;
                    }
                }
                free(null_B);
                free(Mw);
                if (!ok_loop) break;
            }

            if (ok_loop) {
                /* Execute exact loop on R_tot output points! */
                uint64_t *Y0 = (uint64_t *)malloc((size_t)R_tot * m * sizeof(uint64_t));
                uint64_t *x_o = (uint64_t *)malloc((size_t)R_tot * sizeof(uint64_t));
                for (int ri = 0; ri < R_tot; ri++) {
                    x_o[ri] = rng64_mod(&rng, p);
                    for (int j = 0; j < m; j++) Y0[(size_t)ri * m + j] = rng64_mod(&rng, p);
                }
                uint64_t *states[12];
                for (int k = 0; k < t; k++) states[k] = (uint64_t *)malloc((size_t)R_tot * m * sizeof(uint64_t));

                int restore_ok = 1;
                #pragma omp parallel for schedule(static) reduction(&&:restore_ok)
                for (int ri = 0; ri < R_tot; ri++) {
                    uint64_t st[5];
                    for (int j = 0; j < m; j++) st[j] = Y0[(size_t)ri * m + j];
                    for (int k = 0; k < t; k++) {
                        for (int j = 0; j < n_w1; j++) {
                            st[j] = mod_add(Y0[(size_t)ri * m + j], mod_mul(shift_s[k][j], x_o[ri], p), p);
                        }
                        for (int j = 0; j < m; j++) states[k][(size_t)ri * m + j] = st[j];
                        /* Apply shears in REVERSE register order j = m-1 down to n_w1 so reg j reads OLD st[<j]! */
                        uint64_t pw[5][16];
                        for (int l = 0; l < m; l++) {
                            pw[l][0] = 1;
                            for (int e = 1; e <= 8; e++) pw[l][e] = mod_mul(pw[l][e - 1], st[l], p);
                        }
                        for (int j = m - 1; j >= n_w1; j--) {
                            uint64_t dv = 0;
                            for (int mi = 0; mi < n_sh[j]; mi++) {
                                uint64_t cf = c_reg[j][k * n_sh[j] + mi];
                                if (!cf) continue;
                                uint64_t mv = 1;
                                for (int l = 0; l < j; l++) {
                                    int e = sh_mons[j][mi].e[l];
                                    if (e > 0) mv = mod_mul(mv, pw[l][e], p);
                                }
                                dv = mod_add(dv, mod_mul(cf, mv, p), p);
                            }
                            st[j] = mod_add(st[j], dv, p);
                        }
                    }
                    for (int j = n_w1; j < m; j++) {
                        if (st[j] != Y0[(size_t)ri * m + j]) restore_ok = 0;
                    }
                }
                if (!restore_ok) {
                    fprintf(stderr, "INTERNAL ERROR: M1 restore failed!\n");
                    exit(1);
                }
                uint64_t *A = build_eval_mat(t, m, R_tot, states, out_mons, n_out_mon, p);
                unsigned char hits_mask[32];
                int rank = gf_eval_hits(A, R_fit, R_tot, C_out, x_o, target_N, p, hits_mask);
                if (rank > best_rank) best_rank = rank;
                for (int n = 1; n <= target_N; n++) {
                    if (hits_mask[n] && n > max_hit_overall) max_hit_overall = n;
                }
                if (hits_mask[target_N]) hits_per_prime[pi]++;
                free(A);
                for (int k = 0; k < t; k++) free(states[k]);
                free(Y0);
                free(x_o);
            }

            for (int j = 0; j < m; j++) free(c_reg[j]);
            for (int k = 0; k < t; k++) free(traj_w[k]);
            free(Y_w);
            free(x_w);
        }
        ranks_per_prime[pi] = best_rank;
        for (int j = 0; j < m; j++) free(sh_mons[j]);
    }
    printf(" -> ranks=[%d,%d,%d] hits(N=%d)=[%d,%d,%d]/%d max_hit=%d%s\n",
           ranks_per_prime[0], ranks_per_prime[1], ranks_per_prime[2],
           target_N, hits_per_prime[0], hits_per_prime[1], hits_per_prime[2], n_trials,
           max_hit_overall, (hits_per_prime[0] && hits_per_prime[1] && hits_per_prime[2]) ? "  *** 3-PRIME HIT!! ***" : "");
    free(out_mons);
}

/* ============================================================================
 * FAMILY M2: Weight-Preserving NON-TRIANGULAR SL_2-Mixed Equal-Weight Loops
 *   wt = (1, 2, 2) [r=4] or (1, 2, 2, 3) / (1, 2, 2, 4) [r=5]!
 *   Between steps k and k+1, (v1, v2) are mixed by NON-TRIANGULAR M_k in SL_2(F_p)
 *   with M_{t-1}...M_0 = I_2, while receiving a_k u^2, b_k u^2 (solved from EXACT
 *   restoration nullspace!), and optional reg 3 receives coupled P_k(u, v1, v2)!
 * ============================================================================ */
static void sl2_mul(const uint64_t A[4], const uint64_t B[4], uint64_t C[4], uint64_t p) {
    C[0] = mod_add(mod_mul(A[0], B[0], p), mod_mul(A[1], B[2], p), p);
    C[1] = mod_add(mod_mul(A[0], B[1], p), mod_mul(A[1], B[3], p), p);
    C[2] = mod_add(mod_mul(A[2], B[0], p), mod_mul(A[3], B[2], p), p);
    C[3] = mod_add(mod_mul(A[2], B[1], p), mod_mul(A[3], B[3], p), p);
}

static void sl2_inv(const uint64_t A[4], uint64_t Inv[4], uint64_t p) {
    Inv[0] = A[3];
    Inv[1] = A[1] ? p - A[1] : 0;
    Inv[2] = A[2] ? p - A[2] : 0;
    Inv[3] = A[0];
}

static void random_sl2(uint64_t M[4], rng64_t *rng, uint64_t p) {
    M[0] = 1; M[1] = 0; M[2] = 0; M[3] = 1;
    for (int s = 0; s < 6; s++) {
        uint64_t c = rng64_mod(rng, p);
        if (s & 1) {
            /* upper transvection */
            M[0] = mod_add(M[0], mod_mul(c, M[2], p), p);
            M[1] = mod_add(M[1], mod_mul(c, M[3], p), p);
        } else {
            M[2] = mod_add(M[2], mod_mul(c, M[0], p), p);
            M[3] = mod_add(M[3], mod_mul(c, M[1], p), p);
        }
    }
}

static void test_family_m2_sl2(int r, int t, const int *wt, int target_N, int n_trials) {
    /* wt must start with (1, 2, 2, ...). Mixing acts on indices (1, 2) via SL_2! */
    int m = r - 1;
    int n_out_mon = 0;
    mon_t *out_mons = gen_weighted_mons(m, wt, target_N, -1, &n_out_mon);
    int C_out = t * n_out_mon;
    int R_fit = C_out + 24;
    int R_tot = R_fit + 16;

    printf("[M2 SL2-Mix r=%d t=%d wt=(", r, t);
    for (int j = 0; j < m; j++) printf("%d%s", wt[j], j + 1 < m ? "," : "");
    printf(") N=%d] S(N)=%d C=%d", target_N, n_out_mon, C_out);
    fflush(stdout);

    int hits_p[3] = {0, 0, 0};
    int ranks_p[3] = {0, 0, 0};
    int max_hit_all = 0;

    for (int pi = 0; pi < 3; pi++) {
        uint64_t p = PRIMES[pi];
        rng64_t rng = { 0xCAFEBABE12345678ULL ^ (uint64_t)(r * 7777 + t * 555 + target_N * 33 + pi * 12345) };

        /* Optional shear monomials for reg 3 (if m == 4, wt[3] in {3, 4}) */
        mon_t *sh3 = NULL;
        int n_sh3 = 0;
        if (m == 4) sh3 = gen_weighted_mons(3, wt, wt[3], -1, &n_sh3);

        int best_rank = 0;
        for (int tr = 0; tr < n_trials; tr++) {
            /* Build M_0..M_{t-1} in SL_2 with M_{t-1}...M_0 = I_2 */
            uint64_t Ms[12][4];
            uint64_t prod[4] = {1, 0, 0, 1};
            for (int k = 0; k < t - 1; k++) {
                random_sl2(Ms[k], &rng, p);
                uint64_t nxt[4];
                sl2_mul(Ms[k], prod, nxt, p);
                memcpy(prod, nxt, 4 * sizeof(uint64_t));
            }
            sl2_inv(prod, Ms[t - 1], p);

            /* Suffix products Suf[k] = M_{t-1}...M_{k} (acting on shear added BEFORE M_k!) */
            uint64_t Suf[12][4];
            memcpy(Suf[t - 1], Ms[t - 1], 4 * sizeof(uint64_t));
            for (int k = t - 2; k >= 0; k--) {
                sl2_mul(Suf[k + 1], Ms[k], Suf[k], p);
            }

            /* Shifts s_k = k (or random distinct) */
            uint64_t s_k[12];
            for (int k = 0; k < t; k++) s_k[k] = (tr == 0) ? (uint64_t)k : (k == 0 ? 0 : (1 + rng64_next(&rng) % 50));

            /* Restoration of (v1, v2): sum_{k=0}^{t-1} Suf[k] * [a_k, b_k]^T * (u + s_k x)^2 == 0!
             * That is 6 linear equations (2 components x 3 powers u^2, ux, x^2) in 2*t unknowns! */
            int n_ab = 2 * t;
            uint64_t M_ab[6 * 24];
            memset(M_ab, 0, sizeof(M_ab));
            for (int k = 0; k < t; k++) {
                uint64_t s1 = s_k[k];
                uint64_t s2 = mod_mul(s1, s1, p);
                uint64_t sc[3] = {1, mod_mul(2, s1, p), s2};
                for (int deg = 0; deg < 3; deg++) {
                    /* row 2*deg + 0 (v1), row 2*deg + 1 (v2) */
                    M_ab[(2 * deg + 0) * n_ab + 2 * k + 0] = mod_mul(Suf[k][0], sc[deg], p);
                    M_ab[(2 * deg + 0) * n_ab + 2 * k + 1] = mod_mul(Suf[k][1], sc[deg], p);
                    M_ab[(2 * deg + 1) * n_ab + 2 * k + 0] = mod_mul(Suf[k][2], sc[deg], p);
                    M_ab[(2 * deg + 1) * n_ab + 2 * k + 1] = mod_mul(Suf[k][3], sc[deg], p);
                }
            }
            uint64_t *ab_null = NULL;
            int ab_nullity = 0;
            gf_nullspace(M_ab, 6, n_ab, p, &ab_null, &ab_nullity);
            if (ab_nullity == 0) continue;

            uint64_t ab[24] = {0};
            for (int ni = 0; ni < ab_nullity; ni++) {
                uint64_t wcf = 1 + (rng64_next(&rng) % 500);
                for (int ci = 0; ci < n_ab; ci++) {
                    ab[ci] = mod_add(ab[ci], mod_mul(wcf, ab_null[(size_t)ni * n_ab + ci], p), p);
                }
            }
            free(ab_null);

            /* If m == 4, also solve restoration nullspace for reg 3 reading (u, v1, v2) */
            uint64_t *c3 = NULL;
            int ok_m = 1;
            if (m == 4) {
                int n_c3 = t * n_sh3;
                int R_w = n_c3 + 24;
                int R_wf = n_c3 + 10;
                uint64_t *M3 = (uint64_t *)malloc((size_t)R_w * n_c3 * sizeof(uint64_t));
                for (int ri = 0; ri < R_w; ri++) {
                    uint64_t u0 = rng64_mod(&rng, p), v1 = rng64_mod(&rng, p), v2 = rng64_mod(&rng, p), xv = rng64_mod(&rng, p);
                    for (int k = 0; k < t; k++) {
                        uint64_t uk = mod_add(u0, mod_mul(s_k[k], xv, p), p);
                        uint64_t pw[3][8];
                        uint64_t vals[3] = {uk, v1, v2};
                        for (int l = 0; l < 3; l++) {
                            pw[l][0] = 1;
                            for (int e = 1; e <= wt[3]; e++) pw[l][e] = mod_mul(pw[l][e - 1], vals[l], p);
                        }
                        for (int mi = 0; mi < n_sh3; mi++) {
                            uint64_t mv = 1;
                            for (int l = 0; l < 3; l++) {
                                if (sh3[mi].e[l] > 0) mv = mod_mul(mv, pw[l][sh3[mi].e[l]], p);
                            }
                            M3[(size_t)ri * n_c3 + k * n_sh3 + mi] = mv;
                        }
                        /* Update (v1, v2): add a_k u_k^2, b_k u_k^2 then multiply by M_k */
                        uint64_t u2 = mod_mul(uk, uk, p);
                        uint64_t tv1 = mod_add(v1, mod_mul(ab[2 * k + 0], u2, p), p);
                        uint64_t tv2 = mod_add(v2, mod_mul(ab[2 * k + 1], u2, p), p);
                        v1 = mod_add(mod_mul(Ms[k][0], tv1, p), mod_mul(Ms[k][1], tv2, p), p);
                        v2 = mod_add(mod_mul(Ms[k][2], tv1, p), mod_mul(Ms[k][3], tv2, p), p);
                    }
                }
                uint64_t *n3 = NULL;
                int null3 = 0;
                gf_nullspace(M3, R_wf, n_c3, p, &n3, &null3);
                if (null3 == 0) {
                    ok_m = 0;
                } else {
                    c3 = (uint64_t *)calloc((size_t)n_c3, sizeof(uint64_t));
                    for (int ni = 0; ni < null3; ni++) {
                        uint64_t wcf = 1 + (rng64_next(&rng) % 500);
                        for (int ci = 0; ci < n_c3; ci++) {
                            c3[ci] = mod_add(c3[ci], mod_mul(wcf, n3[(size_t)ni * n_c3 + ci], p), p);
                        }
                    }
                    free(n3);
                }
                free(M3);
            }
            if (!ok_m) continue;

            /* Execute on R_tot output points! */
            uint64_t *Y0 = (uint64_t *)malloc((size_t)R_tot * m * sizeof(uint64_t));
            uint64_t *x_o = (uint64_t *)malloc((size_t)R_tot * sizeof(uint64_t));
            for (int ri = 0; ri < R_tot; ri++) {
                x_o[ri] = rng64_mod(&rng, p);
                for (int j = 0; j < m; j++) Y0[(size_t)ri * m + j] = rng64_mod(&rng, p);
            }
            uint64_t *states[12];
            for (int k = 0; k < t; k++) states[k] = (uint64_t *)malloc((size_t)R_tot * m * sizeof(uint64_t));

            int restore_ok = 1;
            #pragma omp parallel for schedule(static) reduction(&&:restore_ok)
            for (int ri = 0; ri < R_tot; ri++) {
                uint64_t u0 = Y0[(size_t)ri * m + 0];
                uint64_t v1 = Y0[(size_t)ri * m + 1];
                uint64_t v2 = Y0[(size_t)ri * m + 2];
                uint64_t w3 = (m == 4) ? Y0[(size_t)ri * m + 3] : 0;
                uint64_t xv = x_o[ri];
                for (int k = 0; k < t; k++) {
                    uint64_t uk = mod_add(u0, mod_mul(s_k[k], xv, p), p);
                    states[k][(size_t)ri * m + 0] = uk;
                    states[k][(size_t)ri * m + 1] = v1;
                    states[k][(size_t)ri * m + 2] = v2;
                    if (m == 4) {
                        states[k][(size_t)ri * m + 3] = w3;
                        uint64_t pw[3][8];
                        uint64_t vals[3] = {uk, v1, v2};
                        for (int l = 0; l < 3; l++) {
                            pw[l][0] = 1;
                            for (int e = 1; e <= wt[3]; e++) pw[l][e] = mod_mul(pw[l][e - 1], vals[l], p);
                        }
                        uint64_t dw = 0;
                        for (int mi = 0; mi < n_sh3; mi++) {
                            uint64_t cf = c3[k * n_sh3 + mi];
                            if (!cf) continue;
                            uint64_t mv = 1;
                            for (int l = 0; l < 3; l++) {
                                if (sh3[mi].e[l] > 0) mv = mod_mul(mv, pw[l][sh3[mi].e[l]], p);
                            }
                            dw = mod_add(dw, mod_mul(cf, mv, p), p);
                        }
                        w3 = mod_add(w3, dw, p);
                    }
                    uint64_t u2 = mod_mul(uk, uk, p);
                    uint64_t tv1 = mod_add(v1, mod_mul(ab[2 * k + 0], u2, p), p);
                    uint64_t tv2 = mod_add(v2, mod_mul(ab[2 * k + 1], u2, p), p);
                    v1 = mod_add(mod_mul(Ms[k][0], tv1, p), mod_mul(Ms[k][1], tv2, p), p);
                    v2 = mod_add(mod_mul(Ms[k][2], tv1, p), mod_mul(Ms[k][3], tv2, p), p);
                }
                if (v1 != Y0[(size_t)ri * m + 1] || v2 != Y0[(size_t)ri * m + 2] ||
                    (m == 4 && w3 != Y0[(size_t)ri * m + 3])) {
                    restore_ok = 0;
                }
            }
            if (!restore_ok) {
                fprintf(stderr, "INTERNAL ERROR: M2 restore failed!\n");
                exit(1);
            }
            uint64_t *A = build_eval_mat(t, m, R_tot, states, out_mons, n_out_mon, p);
            unsigned char hits_mask[32];
            int rank = gf_eval_hits(A, R_fit, R_tot, C_out, x_o, target_N, p, hits_mask);
            if (rank > best_rank) best_rank = rank;
            for (int n = 1; n <= target_N; n++) {
                if (hits_mask[n] && n > max_hit_all) max_hit_all = n;
            }
            if (hits_mask[target_N]) hits_p[pi]++;
            free(A);
            for (int k = 0; k < t; k++) free(states[k]);
            free(Y0);
            free(x_o);
            free(c3);
        }
        ranks_p[pi] = best_rank;
        free(sh3);
    }
    printf(" -> ranks=[%d,%d,%d] hits(N=%d)=[%d,%d,%d]/%d max_hit=%d%s\n",
           ranks_p[0], ranks_p[1], ranks_p[2],
           target_N, hits_p[0], hits_p[1], hits_p[2], n_trials,
           max_hit_all, (hits_p[0] && hits_p[1] && hits_p[2]) ? "  *** 3-PRIME HIT!! ***" : "");
    free(out_mons);
}

int main(void) {
    omp_set_num_threads(8);
    double t0 = omp_get_wtime();
    printf("=== Stage N10 Track T1: 3-Prime Multi-Axis & SL2-Mixed Tame Discovery Sweep (threads<=8) ===\n\n");

    /* FAMILY M1: Multi-Axis 2D/3D base loops (ALL high-slack positive-diff weight tuples!) */
    printf("--- FAMILY M1: Multi-Axis (u1, u2, ...) Weighted-Homogeneous Coupled Loops ---\n");
    { int wt[] = {1, 1, 2};       test_family_m1(4, 6, wt, 14, 3, 0, "Axis2D"); }
    { int wt[] = {1, 1, 2};       test_family_m1(4, 6, wt, 14, 3, 1, "SL2Rot"); }
    { int wt[] = {1, 1, 3};       test_family_m1(4, 6, wt, 14, 3, 0, "Axis2D"); }
    { int wt[] = {1, 1, 3};       test_family_m1(4, 6, wt, 14, 3, 1, "SL2Rot"); }
    { int wt[] = {1, 1, 2};       test_family_m1(4, 7, wt, 17, 2, 0, "Axis2D"); }
    { int wt[] = {1, 1, 2};       test_family_m1(4, 7, wt, 17, 2, 1, "SL2Rot"); }
    { int wt[] = {1, 1, 3};       test_family_m1(4, 7, wt, 17, 2, 1, "SL2Rot"); }
    { int wt[] = {1, 1, 2};       test_family_m1(4, 8, wt, 20, 2, 1, "SL2Rot"); }
    { int wt[] = {1, 1, 3};       test_family_m1(4, 8, wt, 20, 2, 1, "SL2Rot"); }

    /* r = 5, t = 5 (TARGET N = 13!!) */
    { int wt[] = {1, 1, 1, 2};    test_family_m1(5, 5, wt, 13, 2, 1, "SL3Rot"); }
    { int wt[] = {1, 1, 2, 2};    test_family_m1(5, 5, wt, 13, 3, 1, "SL2Rot"); }
    { int wt[] = {1, 1, 2, 3};    test_family_m1(5, 5, wt, 13, 3, 0, "Axis2D"); }
    { int wt[] = {1, 1, 2, 3};    test_family_m1(5, 5, wt, 13, 3, 1, "SL2Rot"); }
    { int wt[] = {1, 1, 2, 4};    test_family_m1(5, 5, wt, 13, 2, 1, "SL2Rot"); }

    /* r = 5, t = 6 (TARGET N = 18!!) */
    { int wt[] = {1, 1, 2, 3};    test_family_m1(5, 6, wt, 18, 2, 1, "SL2Rot"); }
    { int wt[] = {1, 1, 2, 4};    test_family_m1(5, 6, wt, 18, 2, 1, "SL2Rot"); }

    /* r = 6, t = 5 (TARGET N = 17!!) */
    { int wt[] = {1, 1, 2, 3, 4}; test_family_m1(6, 5, wt, 17, 1, 1, "SL2Rot"); }

    /* FAMILY M2: Non-Triangular SL_2-Mixed Equal-Weight Loops! */
    printf("\n--- FAMILY M2: Non-Triangular SL_2-Mixed Equal-Weight Loops ---\n");
    { int wt[] = {1, 2, 2};       test_family_m2_sl2(4, 6, wt, 14, 4); }
    { int wt[] = {1, 2, 2};       test_family_m2_sl2(4, 6, wt, 13, 2); }
    { int wt[] = {1, 2, 2};       test_family_m2_sl2(4, 7, wt, 17, 3); }
    { int wt[] = {1, 2, 2};       test_family_m2_sl2(4, 8, wt, 20, 2); }
    { int wt[] = {1, 2, 2, 3};    test_family_m2_sl2(5, 5, wt, 13, 3); }
    { int wt[] = {1, 2, 2, 3};    test_family_m2_sl2(5, 6, wt, 18, 2); }
    { int wt[] = {1, 2, 2, 4};    test_family_m2_sl2(5, 6, wt, 18, 2); }

    printf("\nTotal C/OpenMP sweep time: %.2fs\n", omp_get_wtime() - t0);
    return 0;
}
