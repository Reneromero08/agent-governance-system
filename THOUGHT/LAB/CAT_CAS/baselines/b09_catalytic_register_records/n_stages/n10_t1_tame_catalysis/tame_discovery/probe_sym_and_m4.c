/*
 * Stage N10 Track T1 — Symmetric-Gauge Nonlinear Coupled (v^2/v^3), Symmetric Multi-Axis
 * (1,1,2)/(1,1,2,3)/(1,2,2), & Complete Theta(m^4) Non-Triangular Matrix-Lift Frontier Probe.
 *
 * Strictly inside Vinciguerra Def. 2.2 passive register programs RP^{pass}_K(r, t).
 * Runs across 3 distinct primes: 1000000007, 1000000009, 1000000021.
 * Strictly capped to <= 8 OpenMP threads (OMP_NUM_THREADS=8).
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp -Wall -o probe_sym_and_m4_bin probe_sym_and_m4.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "fast_gf_linalg.h"

static const uint64_t PRIMES[3] = {1000000007ULL, 1000000009ULL, 1000000021ULL};

typedef struct {
    int e[5];
} mon_t;

static int gen_mons_rec(int m, const int *wt, int idx, int cur_wt, int exact_wt,
                        int cur[5], mon_t *out, int cap) {
    if (idx == m) {
        if (cur_wt == exact_wt) {
            if (out && cap > 0) {
                for (int j = 0; j < 5; j++) out[0].e[j] = (j < m ? cur[j] : 0);
            }
            return 1;
        }
        return 0;
    }
    int lim = (exact_wt - cur_wt) / wt[idx];
    int total = 0;
    for (int e = 0; e <= lim; e++) {
        cur[idx] = e;
        int got = gen_mons_rec(m, wt, idx + 1, cur_wt + e * wt[idx], exact_wt,
                               cur, out ? (out + total) : NULL, cap - total);
        total += got;
    }
    return total;
}

static mon_t *gen_wt_mons(int m, const int *wt, int exact_wt, int *out_n) {
    int cur[5] = {0};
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
    int max_e[5] = {0};
    for (int i = 0; i < n_mon; i++)
        for (int j = 0; j < m; j++)
            if (mons[i].e[j] > max_e[j]) max_e[j] = mons[i].e[j];

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < R_tot; r++) {
        uint64_t pw[5][32];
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

/* ============================================================================
 * POCKET 1: Exact Time-Reversal-Symmetric Nonlinear Coupled (u, v, w) Loops (INCLUDING v^2, v^3!)
 *   Uses symmetric-gauge states:
 *     u_k = u + (k - (t-1)/2) * x   (shifted by 2 so integer: u_k = u + (2k - (t-1)) * x)
 *     v_{k+1} = v_k + a_k u_k^{d1},  with a_{t-1-k} = sgn_a * a_k (exact Pascal or symmetric nullspace!)
 *     v_k^{sym} = v_k + (a_k / 2) u_k^{d1}  -> transforms under (x -> -x, v -> sgn_v * v) as
 *                                              v_{t-1-k}^{sym} = sgn_v * v_k^{sym} where sgn_v = -sgn_a!
 *     w_{k+1} = w_k + sum_{a+d1*b=d2} c_{k,(a,b)} * u_k^a * (v_k^{sym})^b
 *     Time-reversal symmetry on w: c_{t-1-k, (a,b)} = sgn_w * (sgn_v^b) * c_{k, (a,b)}!
 *     Tests BOTH sgn_a in {+1, -1} and sgn_w in {+1, -1}!
 * ============================================================================ */
static void test_sym_coupled_r4(int t, int d1, int d2, int target_N) {
    int wt[3] = {1, d1, d2};
    int n_out = 0;
    mon_t *out_mons = gen_wt_mons(3, wt, target_N, &n_out);
    int C_out = t * n_out;
    int R_fit = C_out + 24;
    int R_tot = R_fit + 16;

    /* w shear monomials (a, b) with a + d1*b = d2 */
    int n_wm = d2 / d1 + 1;
    int wm_a[10], wm_b[10];
    for (int b = 0; b < n_wm; b++) { wm_a[b] = d2 - d1 * b; wm_b[b] = b; }

    printf("[P1 SymCoupled r=4 t=%d d=(%d,%d) N=%d] S(N)=%d C=%d", t, d1, d2, target_N, n_out, C_out);
    fflush(stdout);

    int hits_p[3] = {0, 0, 0};
    int best_rks[3] = {0, 0, 0};

    for (int pi = 0; pi < 3; pi++) {
        uint64_t p = PRIMES[pi];
        uint64_t inv2 = mod_inv(2, p);
        rng64_t rng = { 0x55AA112233445566ULL ^ (uint64_t)(t * 10000 + d1 * 100 + d2 * 10 + target_N + pi * 99991) };

        /* Shifts s_k = 2*k - (t-1) mod p (centered at 0: s_{t-1-k} = -s_k!) */
        uint64_t s_k[12];
        for (int k = 0; k < t; k++) {
            int64_t sv = 2 * k - (t - 1);
            s_k[k] = (uint64_t)((sv % (int64_t)p + (int64_t)p) % (int64_t)p);
        }

        /* Find nullspace of sum a_k * s_k^j = 0 (j = 0..d1) */
        uint64_t V[10 * 12];
        for (int j = 0; j <= d1; j++) {
            for (int k = 0; k < t; k++) {
                V[j * t + k] = mod_pow(s_k[k], (uint64_t)j, p);
            }
        }
        uint64_t *a_null = NULL;
        int a_nul = 0;
        gf_nullspace(V, d1 + 1, t, p, &a_null, &a_nul);
        if (a_nul == 0) { free(a_null); continue; }

        int best_rk = 0;
        for (int sgn_a = -1; sgn_a <= 1; sgn_a += 2) {
            /* Project random combo in a_null onto a_{t-1-k} = sgn_a * a_k */
            uint64_t a_vec[12] = {0};
            int ok_a = 0;
            for (int attempt = 0; attempt < 5 && !ok_a; attempt++) {
                uint64_t tmp[12] = {0};
                for (int ni = 0; ni < a_nul; ni++) {
                    uint64_t wcf = 1 + (rng64_next(&rng) % 500);
                    for (int k = 0; k < t; k++) tmp[k] = mod_add(tmp[k], mod_mul(wcf, a_null[ni * t + k], p), p);
                }
                for (int k = 0; k < t; k++) {
                    uint64_t rev = tmp[t - 1 - k];
                    a_vec[k] = (sgn_a == 1) ? mod_add(tmp[k], rev, p) : mod_sub(tmp[k], rev, p);
                    if (a_vec[k] != 0) ok_a = 1;
                }
            }
            if (!ok_a) continue;
            /* Check v restoration: sum a_vec[k] * s_k^j == 0 for j = 0..d1 */
            int sgn_v = -sgn_a; /* v_{t-1-k}^{sym} = sgn_v * v_k^{sym} under (x -> -x, v -> sgn_v * v) */

            /* Build w-restoration matrix M_w (R_w x n_c) in symmetric-v basis! */
            int n_c = t * n_wm;
            int R_w = n_c + 30;
            int R_wf = n_c + 12;
            uint64_t *Mw = (uint64_t *)malloc((size_t)R_w * n_c * sizeof(uint64_t));
            for (int ri = 0; ri < R_w; ri++) {
                uint64_t u0 = rng64_mod(&rng, p), v0 = rng64_mod(&rng, p), xv = rng64_mod(&rng, p);
                uint64_t v_cur = v0;
                for (int k = 0; k < t; k++) {
                    uint64_t uk = mod_add(u0, mod_mul(s_k[k], xv, p), p);
                    uint64_t u_d1 = mod_pow(uk, (uint64_t)d1, p);
                    uint64_t v_sym = mod_add(v_cur, mod_mul(mod_mul(a_vec[k], inv2, p), u_d1, p), p);
                    for (int wi = 0; wi < n_wm; wi++) {
                        uint64_t val = mod_mul(mod_pow(uk, (uint64_t)wm_a[wi], p),
                                               mod_pow(v_sym, (uint64_t)wm_b[wi], p), p);
                        Mw[(size_t)ri * n_c + k * n_wm + wi] = val;
                    }
                    v_cur = mod_add(v_cur, mod_mul(a_vec[k], u_d1, p), p);
                }
            }
            uint64_t *c_null = NULL;
            int c_nul = 0;
            gf_nullspace(Mw, R_wf, n_c, p, &c_null, &c_nul);
            free(Mw);
            if (c_nul == 0) { free(c_null); continue; }

            /* Test BOTH sgn_w in {+1, -1} (symmetrized c_vec!) */
            for (int sgn_w = -1; sgn_w <= 1; sgn_w += 2) {
                uint64_t *c_vec = (uint64_t *)calloc((size_t)n_c, sizeof(uint64_t));
                uint64_t *tmp = (uint64_t *)calloc((size_t)n_c, sizeof(uint64_t));
                for (int ni = 0; ni < c_nul; ni++) {
                    uint64_t wcf = 1 + (rng64_next(&rng) % 500);
                    for (int ci = 0; ci < n_c; ci++) tmp[ci] = mod_add(tmp[ci], mod_mul(wcf, c_null[(size_t)ni * n_c + ci], p), p);
                }
                int ok_c = 0;
                for (int k = 0; k < t; k++) {
                    for (int wi = 0; wi < n_wm; wi++) {
                        int b = wm_b[wi];
                        int sgn_eff = sgn_w * ((b & 1) ? sgn_v : 1);
                        uint64_t cur_v = tmp[k * n_wm + wi];
                        uint64_t rev_v = tmp[(t - 1 - k) * n_wm + wi];
                        c_vec[k * n_wm + wi] = (sgn_eff == 1) ? mod_add(cur_v, rev_v, p) : mod_sub(cur_v, rev_v, p);
                        if (c_vec[k * n_wm + wi] != 0) ok_c = 1;
                    }
                }
                free(tmp);
                if (!ok_c) { free(c_vec); continue; }

                /* Run exact loop on R_tot output points (and verify restoration!) */
                uint64_t *Y0 = (uint64_t *)malloc((size_t)R_tot * 3 * sizeof(uint64_t));
                uint64_t *x_o = (uint64_t *)malloc((size_t)R_tot * sizeof(uint64_t));
                for (int ri = 0; ri < R_tot; ri++) {
                    x_o[ri] = rng64_mod(&rng, p);
                    for (int j = 0; j < 3; j++) Y0[(size_t)ri * 3 + j] = rng64_mod(&rng, p);
                }
                uint64_t *states[12];
                for (int k = 0; k < t; k++) states[k] = (uint64_t *)malloc((size_t)R_tot * 3 * sizeof(uint64_t));

                int restore_ok = 1;
                #pragma omp parallel for schedule(static) reduction(&&:restore_ok)
                for (int ri = 0; ri < R_tot; ri++) {
                    uint64_t u0 = Y0[(size_t)ri * 3 + 0];
                    uint64_t vc = Y0[(size_t)ri * 3 + 1];
                    uint64_t wc = Y0[(size_t)ri * 3 + 2];
                    uint64_t xv = x_o[ri];
                    for (int k = 0; k < t; k++) {
                        uint64_t uk = mod_add(u0, mod_mul(s_k[k], xv, p), p);
                        uint64_t u_d1 = mod_pow(uk, (uint64_t)d1, p);
                        uint64_t v_sym = mod_add(vc, mod_mul(mod_mul(a_vec[k], inv2, p), u_d1, p), p);
                        /* Remember: in literal Def. 2.2, v_sym is achieved by half-shear v <- v + (a_k/2) u^d1,
                         * then w <- w + P(u, v), O <- O + F_k(u, v, w), then v <- v + (a_k/2) u^d1! */
                        uint64_t dw = 0;
                        for (int wi = 0; wi < n_wm; wi++) {
                            uint64_t cf = c_vec[k * n_wm + wi];
                            if (!cf) continue;
                            uint64_t mv = mod_mul(mod_pow(uk, (uint64_t)wm_a[wi], p),
                                                  mod_pow(v_sym, (uint64_t)wm_b[wi], p), p);
                            dw = mod_add(dw, mod_mul(cf, mv, p), p);
                        }
                        uint64_t w_sym = mod_add(wc, mod_mul(dw, inv2, p), p);
                        states[k][(size_t)ri * 3 + 0] = uk;
                        states[k][(size_t)ri * 3 + 1] = v_sym;
                        states[k][(size_t)ri * 3 + 2] = w_sym;
                        vc = mod_add(vc, mod_mul(a_vec[k], u_d1, p), p);
                        wc = mod_add(wc, dw, p);
                    }
                    if (vc != Y0[(size_t)ri * 3 + 1] || wc != Y0[(size_t)ri * 3 + 2]) restore_ok = 0;
                }
                if (restore_ok) {
                    uint64_t *A = build_eval_mat(t, 3, R_tot, states, out_mons, n_out, p);
                    unsigned char hmask[32];
                    int rk = gf_eval_hits(A, R_fit, R_tot, C_out, x_o, target_N, p, hmask);
                    if (rk > best_rk) best_rk = rk;
                    if (hmask[target_N]) hits_p[pi]++;
                    free(A);
                }
                for (int k = 0; k < t; k++) free(states[k]);
                free(Y0); free(x_o); free(c_vec);
            }
            free(c_null);
        }
        best_rks[pi] = best_rk;
        free(a_null);
    }
    printf(" -> ranks=[%d,%d,%d] hits=[%d,%d,%d]%s\n",
           best_rks[0], best_rks[1], best_rks[2], hits_p[0], hits_p[1], hits_p[2],
           (hits_p[0] && hits_p[1] && hits_p[2]) ? "  *** 3-PRIME HIT!! ***" : "");
    free(out_mons);
}

/* ============================================================================
 * POCKET 2 & 3: Symmetric Multi-Axis (u1, u2, v, ...) & Complete Theta(m^4) Matrix-Lift Frontier!
 *   Tests wt = (1, 1, 2) [r=4] across t = 4..9 and ALL N = 5..16,
 *   AND wt = (1, 1, 1, 2) [r=5] across t = 4..6 and ALL N = 7..14,
 *   AND wt = (1, 1, 2, 3) [r=5, t=5, N=13] WITH EXACT TIME-REVERSAL SYMMETRY!
 * ============================================================================ */
static void test_sym_multiaxis(int r, int t, const int *wt, int N_lo, int N_hi,
                               int sym_mode, const char *tag) {
    /* sym_mode: 0 = asymmetric SL-rotated, 1 = time-reversal symmetric (s_{t-1-k} = -s_k),
     *           2 = mirror symmetric (s0_{t-1-k} = -s0_k, s1_{t-1-k} = +s1_k)! */
    int m = r - 1;
    int n_w1 = 0;
    while (n_w1 < m && wt[n_w1] == 1) n_w1++;

    printf("[P2/3 %s r=%d t=%d wt=(", tag, r, t);
    for (int j = 0; j < m; j++) printf("%d%s", wt[j], j + 1 < m ? "," : "");
    printf(") sym=%d N=%d..%d]", sym_mode, N_lo, N_hi);
    fflush(stdout);

    int max_hit_p[3] = {0, 0, 0};

    for (int pi = 0; pi < 3; pi++) {
        uint64_t p = PRIMES[pi];
        uint64_t inv2 = mod_inv(2, p);
        rng64_t rng = { 0x7777AAAA11110000ULL ^ (uint64_t)(r * 10000 + t * 1000 + sym_mode * 100 + pi * 77777) };

        /* Build shifts s_k[k][0..n_w1-1] */
        uint64_t s_k[12][5];
        memset(s_k, 0, sizeof(s_k));
        for (int j = 0; j < n_w1; j++) {
            if (sym_mode == 0) {
                s_k[0][j] = 0;
                for (int k = 1; k < t; k++) s_k[k][j] = 1 + (rng64_next(&rng) % 40);
            } else if (sym_mode == 1) {
                /* Antisymmetric: s_{t-1-k} = -s_k */
                for (int k = 0; k < t / 2; k++) {
                    uint64_t v = (j == 0) ? (uint64_t)(2 * k + 1) : (1 + rng64_next(&rng) % 40);
                    s_k[k][j] = v;
                    s_k[t - 1 - k][j] = p - v;
                }
                if (t & 1) s_k[t / 2][j] = 0;
            } else {
                /* Mirror: j=0 antisymmetric, j>=1 symmetric! */
                if (j == 0) {
                    for (int k = 0; k < t / 2; k++) {
                        uint64_t v = (uint64_t)(2 * k + 1);
                        s_k[k][j] = v; s_k[t - 1 - k][j] = p - v;
                    }
                    if (t & 1) s_k[t / 2][j] = 0;
                } else {
                    for (int k = 0; k <= t / 2; k++) {
                        uint64_t v = 1 + (rng64_next(&rng) % 40);
                        s_k[k][j] = v; s_k[t - 1 - k][j] = v;
                    }
                }
            }
        }

        /* Solve exact shear nullspaces for regs j = n_w1 .. m-1 (symmetrized when sym_mode >= 1!) */
        mon_t *sh_mons[5] = {NULL};
        int n_sh[5] = {0};
        uint64_t *c_reg[5] = {NULL};
        int reg_sgn[5] = {1, 1, 1, 1, 1};
        if (sym_mode == 1) {
            for (int j = 0; j < n_w1; j++) reg_sgn[j] = 1; /* under x->-x, u_j -> +u_j, s_k*x -> -s_k*(-x) = +s_k*x! */
        } else if (sym_mode == 2) {
            reg_sgn[0] = 1;
            for (int j = 1; j < n_w1; j++) reg_sgn[j] = -1; /* under x->-x, u_j -> -u_j, s_k*(-x) = -(s_k*x)! */
        }

        int R_w = 260;
        uint64_t *Y_w = (uint64_t *)malloc((size_t)R_w * m * sizeof(uint64_t));
        uint64_t *x_w = (uint64_t *)malloc((size_t)R_w * sizeof(uint64_t));
        for (int ri = 0; ri < R_w; ri++) {
            x_w[ri] = rng64_mod(&rng, p);
            for (int j = 0; j < m; j++) Y_w[(size_t)ri * m + j] = rng64_mod(&rng, p);
        }
        uint64_t *traj_w[12];
        for (int k = 0; k < t; k++) {
            traj_w[k] = (uint64_t *)malloc((size_t)R_w * m * sizeof(uint64_t));
            for (int ri = 0; ri < R_w; ri++) {
                for (int j = 0; j < n_w1; j++)
                    traj_w[k][(size_t)ri * m + j] = mod_add(Y_w[(size_t)ri * m + j], mod_mul(s_k[k][j], x_w[ri], p), p);
                for (int j = n_w1; j < m; j++) traj_w[k][(size_t)ri * m + j] = Y_w[(size_t)ri * m + j];
            }
        }

        int ok_loop = 1;
        for (int j = n_w1; j < m; j++) {
            sh_mons[j] = gen_wt_mons(j, wt, wt[j], &n_sh[j]);
            int n_c = t * n_sh[j];
            if (n_c + 20 > R_w) { ok_loop = 0; break; }
            int R_wf = n_c + 12;
            uint64_t *Mw = (uint64_t *)malloc((size_t)R_w * n_c * sizeof(uint64_t));
            for (int ri = 0; ri < R_w; ri++) {
                for (int k = 0; k < t; k++) {
                    const uint64_t *st = traj_w[k] + (size_t)ri * m;
                    for (int mi = 0; mi < n_sh[j]; mi++) {
                        uint64_t mv = 1;
                        for (int l = 0; l < j; l++)
                            if (sh_mons[j][mi].e[l] > 0) mv = mod_mul(mv, mod_pow(st[l], (uint64_t)sh_mons[j][mi].e[l], p), p);
                        Mw[(size_t)ri * n_c + k * n_sh[j] + mi] = mv;
                    }
                }
            }
            uint64_t *nb = NULL; int nul = 0;
            gf_nullspace(Mw, R_wf, n_c, p, &nb, &nul);
            if (nul == 0) { free(Mw); free(nb); ok_loop = 0; break; }
            uint64_t *tmp = (uint64_t *)calloc((size_t)n_c, sizeof(uint64_t));
            for (int ni = 0; ni < nul; ni++) {
                uint64_t wcf = 1 + (rng64_next(&rng) % 500);
                for (int ci = 0; ci < n_c; ci++) tmp[ci] = mod_add(tmp[ci], mod_mul(wcf, nb[(size_t)ni * n_c + ci], p), p);
            }
            free(nb);
            c_reg[j] = (uint64_t *)calloc((size_t)n_c, sizeof(uint64_t));
            if (sym_mode == 0) {
                memcpy(c_reg[j], tmp, (size_t)n_c * sizeof(uint64_t));
            } else {
                /* Symmetrize with sgn_j = (-1 if t even else +1) so symmetric-gauge v_sym has exact parity! */
                int sgn_j = (t % 2 == 0) ? -1 : 1;
                reg_sgn[j] = -sgn_j;
                int nz = 0;
                for (int k = 0; k < t; k++) {
                    for (int mi = 0; mi < n_sh[j]; mi++) {
                        int m_par = 1;
                        for (int l = 0; l < j; l++) if ((sh_mons[j][mi].e[l] & 1) && reg_sgn[l] == -1) m_par = -m_par;
                        int eff = sgn_j * m_par;
                        uint64_t v1 = tmp[k * n_sh[j] + mi];
                        uint64_t v2 = tmp[(t - 1 - k) * n_sh[j] + mi];
                        c_reg[j][k * n_sh[j] + mi] = (eff == 1) ? mod_add(v1, v2, p) : mod_sub(v1, v2, p);
                        if (c_reg[j][k * n_sh[j] + mi] != 0) nz = 1;
                    }
                }
                if (!nz) memcpy(c_reg[j], tmp, (size_t)n_c * sizeof(uint64_t));
            }
            free(tmp);

            /* Update traj_w[k] with symmetric-gauge v_sym for reg j AND verify restoration! */
            for (int ri = 0; ri < R_w; ri++) {
                uint64_t cur_v = Y_w[(size_t)ri * m + j];
                for (int k = 0; k < t; k++) {
                    uint64_t dv = 0;
                    for (int mi = 0; mi < n_sh[j]; mi++)
                        dv = mod_add(dv, mod_mul(c_reg[j][k * n_sh[j] + mi], Mw[(size_t)ri * n_c + k * n_sh[j] + mi], p), p);
                    traj_w[k][(size_t)ri * m + j] = mod_add(cur_v, mod_mul(dv, inv2, p), p);
                    cur_v = mod_add(cur_v, dv, p);
                }
                if (cur_v != Y_w[(size_t)ri * m + j]) ok_loop = 0;
            }
            free(Mw);
            if (!ok_loop) break;
        }

        if (ok_loop) {
            /* Scan N = N_lo .. N_hi! */
            for (int N = N_lo; N <= N_hi; N++) {
                int n_out = 0;
                mon_t *out_mons = gen_wt_mons(m, wt, N, &n_out);
                int C_out = t * n_out;
                if (C_out > 2200) { free(out_mons); continue; }
                int R_fit = C_out + 24;
                int R_tot = R_fit + 16;

                uint64_t *Y0 = (uint64_t *)malloc((size_t)R_tot * m * sizeof(uint64_t));
                uint64_t *x_o = (uint64_t *)malloc((size_t)R_tot * sizeof(uint64_t));
                for (int ri = 0; ri < R_tot; ri++) {
                    x_o[ri] = rng64_mod(&rng, p);
                    for (int j = 0; j < m; j++) Y0[(size_t)ri * m + j] = rng64_mod(&rng, p);
                }
                uint64_t *states[12];
                for (int k = 0; k < t; k++) states[k] = (uint64_t *)malloc((size_t)R_tot * m * sizeof(uint64_t));

                #pragma omp parallel for schedule(static)
                for (int ri = 0; ri < R_tot; ri++) {
                    uint64_t cur[5], sym[5];
                    for (int j = 0; j < m; j++) cur[j] = Y0[(size_t)ri * m + j];
                    for (int k = 0; k < t; k++) {
                        for (int j = 0; j < n_w1; j++) {
                            cur[j] = mod_add(Y0[(size_t)ri * m + j], mod_mul(s_k[k][j], x_o[ri], p), p);
                            sym[j] = cur[j];
                        }
                        for (int j = n_w1; j < m; j++) {
                            uint64_t dv = 0;
                            for (int mi = 0; mi < n_sh[j]; mi++) {
                                uint64_t cf = c_reg[j][k * n_sh[j] + mi];
                                if (!cf) continue;
                                uint64_t mv = 1;
                                for (int l = 0; l < j; l++)
                                    if (sh_mons[j][mi].e[l] > 0) mv = mod_mul(mv, mod_pow(sym[l], (uint64_t)sh_mons[j][mi].e[l], p), p);
                                dv = mod_add(dv, mod_mul(cf, mv, p), p);
                            }
                            sym[j] = mod_add(cur[j], mod_mul(dv, inv2, p), p);
                            cur[j] = mod_add(cur[j], dv, p);
                        }
                        for (int j = 0; j < m; j++) states[k][(size_t)ri * m + j] = sym[j];
                    }
                }
                uint64_t *A = build_eval_mat(t, m, R_tot, states, out_mons, n_out, p);
                unsigned char hmask[32];
                gf_eval_hits(A, R_fit, R_tot, C_out, x_o, N, p, hmask);
                if (hmask[N] && N > max_hit_p[pi]) max_hit_p[pi] = N;
                free(A);
                for (int k = 0; k < t; k++) free(states[k]);
                free(Y0); free(x_o); free(out_mons);
            }
        }
        for (int j = 0; j < m; j++) { free(sh_mons[j]); free(c_reg[j]); }
        for (int k = 0; k < t; k++) free(traj_w[k]);
        free(Y_w); free(x_w);
    }
    double eps = (max_hit_p[0] > 1) ? log((double)t) / log((double)max_hit_p[0]) : 9.99;
    printf(" -> max_hit=[%d,%d,%d] (eps=%.6f)\n", max_hit_p[0], max_hit_p[1], max_hit_p[2], eps);
}

int main(void) {
    omp_set_num_threads(8);
    double t0 = omp_get_wtime();
    printf("=== Stage N10 Track T1: Symmetric-Gauge Coupled & Multi-Axis + Theta(m^4) Frontier ===\n\n");

    printf("--- POCKET 1: Symmetric-Gauge Nonlinear Coupled (v^2, v^3) Shears at r=4 ---\n");
    /* Sanity check: prog4reg_t7_x15 (d=2,4, N=15) and prog4reg_t8_x19 (d=3,6, N=19)! */
    test_sym_coupled_r4(7, 2, 4, 15);
    test_sym_coupled_r4(8, 3, 6, 19);
    /* Opus targets: (4,6,14), (4,7,17), (4,8,20)! */
    test_sym_coupled_r4(6, 2, 4, 14);
    test_sym_coupled_r4(6, 2, 5, 14);
    test_sym_coupled_r4(6, 3, 6, 14);
    test_sym_coupled_r4(7, 2, 4, 17);
    test_sym_coupled_r4(7, 2, 5, 17);
    test_sym_coupled_r4(7, 3, 6, 17);
    test_sym_coupled_r4(8, 2, 4, 20);
    test_sym_coupled_r4(8, 2, 6, 20);
    test_sym_coupled_r4(8, 3, 6, 20);

    printf("\n--- POCKET 2: Symmetric Multi-Axis Loops on Opus Targets (r=4, r=5) ---\n");
    { int wt[] = {1, 1, 2};    test_sym_multiaxis(4, 6, wt, 11, 14, 1, "SymAnti"); }
    { int wt[] = {1, 1, 2};    test_sym_multiaxis(4, 6, wt, 11, 14, 2, "SymMirr"); }
    { int wt[] = {1, 1, 3};    test_sym_multiaxis(4, 6, wt, 11, 14, 1, "SymAnti"); }
    { int wt[] = {1, 1, 3};    test_sym_multiaxis(4, 6, wt, 11, 14, 2, "SymMirr"); }
    { int wt[] = {1, 1, 2, 3}; test_sym_multiaxis(5, 5, wt, 10, 13, 1, "SymAnti"); }
    { int wt[] = {1, 1, 2, 3}; test_sym_multiaxis(5, 5, wt, 10, 13, 2, "SymMirr"); }
    { int wt[] = {1, 1, 2, 2}; test_sym_multiaxis(5, 5, wt, 10, 13, 1, "SymAnti"); }
    { int wt[] = {1, 1, 2, 3}; test_sym_multiaxis(5, 6, wt, 15, 18, 1, "SymAnti"); }

    printf("\n--- POCKET 3: Complete Theta(m^4) Matrix-Powering Frontier: wt=(1,1,2) & wt=(1,1,1,2) ---\n");
    { int wt[] = {1, 1, 2};
      for (int t = 4; t <= 9; t++) {
          test_sym_multiaxis(4, t, wt, 2 * t - 3, 2 * t + 1, 1, "M4_r4_anti");
          test_sym_multiaxis(4, t, wt, 2 * t - 3, 2 * t + 1, 2, "M4_r4_mirr");
      }
    }
    { int wt[] = {1, 1, 1, 2};
      for (int t = 4; t <= 6; t++) {
          test_sym_multiaxis(5, t, wt, 2 * t - 2, 2 * t + 2, 1, "M4_r5_anti");
      }
    }

    printf("\nTotal time: %.2fs\n", omp_get_wtime() - t0);
    return 0;
}
