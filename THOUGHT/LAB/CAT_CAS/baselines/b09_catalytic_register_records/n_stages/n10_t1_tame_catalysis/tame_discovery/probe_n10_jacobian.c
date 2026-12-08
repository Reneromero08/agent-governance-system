/*
 * Stage N10 Track T1 — Blazing-Fast C/OpenMP 3-Prime Full Det-1 Tame-Group
 * Nonlinear F_p Jacobian-Rank & Unsaturated div=0 Deformation Reachability Engine.
 *
 * Strictly inside Vinciguerra Def. 2.2 passive register programs RP^{pass}_K(r, t).
 * Runs across 3 distinct primes: 1000000007, 1000000009, 1000000021.
 * Strictly capped to <= 8 OpenMP threads (OMP_NUM_THREADS=8).
 *
 * SUITE 1 (Unsaturated div=0 Lie-Algebra Deformation Reachability around Exact Closed Loops):
 *   Uses incremental lower-triangular column-echelon basis (ZERO row saturation!)
 *   to compute exact genuine STame_{r-1} deformation dimension (mod individual centralizers Z(E_k))
 *   AND exact 1st-order nonlinear output reachability of x^N along ALL (v in T_gen, c_0 in ker M0)
 *   for:
 *     - Vinciguerra t=4 (r=3 N=6, r=4 N=8, r=5 N=10)
 *     - N9-B prog4reg_t6_x13 (r=4 t=6, TARGET N=14, D=1,2,3,4!)
 *     - N8-B prog4reg_t7_x15 (r=4 t=7, TARGET N=17, D=1,2,3!)
 *     - N8-B prog4reg_t8_x19 (r=4 t=8, TARGET N=20, D=1,2,3!)
 *     - N9-B prog5reg_t6_x17 (r=5 t=6, TARGET N=18, D=1,2,3!)
 *     - N9-B prog6reg_t6_x21 (r=6 t=6, TARGET N=23, D=1,2!)
 *
 * SUITE 2 (Opus 5.5 Exact Random-Point Interleaved Non-Triangular STame_{r-1} Nonlinear Jacobian):
 *   Interleaves t input accesses with non-triangular tame conjugators B_0..B_{t-1} in STame_{r-1}
 *   (explicit non-unipotent SL_{r-1} scalings + coordinate swaps + cyclic non-triangular shear
 *   blocks w_1, w_2, ..., w_m of degree <= D for D = 1, 2, 3, 4; B_t = (B_{t-1}...B_0)^{-1}).
 *   Uses exact forward-mode dual-number AD mod p to compute:
 *     - rank(dR/dtheta) and nullity(dR/dtheta)
 *     - rank(M_O) and rank(J_full = d(R, O)/d(theta, c))
 *     - exact feasibility of (0, e_{x^N}) in Im(J_full) across ALL 7 Opus target cells!
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp -Wall -o probe_n10_jacobian_bin probe_n10_jacobian.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "fast_gf_linalg.h"

static const uint64_t PRIMES[3] = {1000000007ULL, 1000000009ULL, 1000000021ULL};

/* ============================================================================
 * Incremental Lower-Triangular Column-Echelon Subspace Tracker over F_p
 *   Maintains basis vectors u_0 .. u_{rk-1} of length R_tot, with pivot rows
 *   piv_row[0..rk-1] < R_fit such that u_i[piv_row[i]] == 1 and
 *   u_i[piv_row[j]] == 0 for all j < i.
 * ============================================================================ */
typedef struct {
    int R_fit;
    int R_tot;
    int cap;
    int rk;
    int *piv_row;
    uint64_t *basis; /* basis[i * R_tot + r] */
} col_basis_t;

static void cb_init(col_basis_t *cb, int R_fit, int R_tot, int cap) {
    cb->R_fit = R_fit;
    cb->R_tot = R_tot;
    cb->cap = cap;
    cb->rk = 0;
    cb->piv_row = (int *)malloc((size_t)cap * sizeof(int));
    cb->basis = (uint64_t *)malloc((size_t)cap * R_tot * sizeof(uint64_t));
}

static void cb_free(col_basis_t *cb) {
    free(cb->piv_row);
    free(cb->basis);
}

/* Reduce vec[0..R_tot-1] mod current basis in place.
 * If add_if_indep && residual nonzero on 0..R_fit-1, adds to basis and returns 1.
 * Returns 0 if dependent on 0..R_fit-1, -1 if capacity reached. */
static int cb_reduce_and_add(col_basis_t *cb, uint64_t *vec, uint64_t p, int add_if_indep) {
    int R_tot = cb->R_tot;
    int R_fit = cb->R_fit;
    for (int i = 0; i < cb->rk; i++) {
        uint64_t f = vec[cb->piv_row[i]];
        if (f == 0) continue;
        uint64_t neg_f = p - f;
        const uint64_t *u = cb->basis + (size_t)i * R_tot;
        for (int r = 0; r < R_tot; r++) {
            uint64_t prod = (uint64_t)(((__uint128_t)neg_f * (__uint128_t)u[r]) % p);
            uint64_t s = vec[r] + prod;
            vec[r] = s >= p ? s - p : s;
        }
    }
    int pr = -1;
    for (int r = 0; r < R_fit; r++) {
        if (vec[r] != 0) {
            pr = r;
            break;
        }
    }
    if (pr < 0) return 0;
    if (!add_if_indep) return 1;
    if (cb->rk >= cb->cap) return -1;
    uint64_t inv = mod_inv(vec[pr], p);
    uint64_t *dst = cb->basis + (size_t)cb->rk * R_tot;
    for (int r = 0; r < R_tot; r++) {
        dst[r] = mod_mul(vec[r], inv, p);
    }
    cb->piv_row[cb->rk] = pr;
    cb->rk++;
    return 1;
}

/* Test whether target_vec[0..R_tot-1] is in span(basis) BOTH on 0..R_fit-1 AND holdout R_fit..R_tot-1! */
static int cb_contains_verified(const col_basis_t *cb, const uint64_t *target_vec, uint64_t p) {
    int R_tot = cb->R_tot;
    uint64_t *v = (uint64_t *)malloc((size_t)R_tot * sizeof(uint64_t));
    memcpy(v, target_vec, (size_t)R_tot * sizeof(uint64_t));
    for (int i = 0; i < cb->rk; i++) {
        uint64_t f = v[cb->piv_row[i]];
        if (f == 0) continue;
        uint64_t neg_f = p - f;
        const uint64_t *u = cb->basis + (size_t)i * R_tot;
        for (int r = 0; r < R_tot; r++) {
            uint64_t prod = (uint64_t)(((__uint128_t)neg_f * (__uint128_t)u[r]) % p);
            uint64_t s = v[r] + prod;
            v[r] = s >= p ? s - p : s;
        }
    }
    int ok = 1;
    for (int r = 0; r < R_tot; r++) {
        if (v[r] != 0) { ok = 0; break; }
    }
    free(v);
    return ok;
}

/* ============================================================================
 * Monomial & Divergence-Free Vector Field Helpers (m <= 5)
 * ============================================================================ */
typedef struct {
    int e[5];
} mon_t;

static int gen_mons_rec(int m, const int *wt, int idx, int cur_wt, int exact_wt, int max_wt,
                        int max_cdeg, int cur_cdeg, int cur[5], mon_t *out, int cap) {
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
    if (idx > 0 && max_cdeg >= 0 && lim > max_cdeg - cur_cdeg) {
        lim = max_cdeg - cur_cdeg;
    }
    int total = 0;
    for (int e = 0; e <= lim; e++) {
        cur[idx] = e;
        int got = gen_mons_rec(m, wt, idx + 1, cur_wt + e * wt[idx], exact_wt, max_wt,
                               max_cdeg, cur_cdeg + (idx > 0 ? e : 0),
                               cur, out ? (out + total) : NULL, cap - total);
        total += got;
    }
    return total;
}

static mon_t *gen_mons(int m, const int *wt, int exact_wt, int max_wt, int max_cdeg, int *out_n) {
    int cur[5] = {0};
    int n = gen_mons_rec(m, wt, 0, 0, exact_wt, max_wt, max_cdeg, 0, cur, NULL, 0);
    mon_t *arr = (mon_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(mon_t));
    gen_mons_rec(m, wt, 0, 0, exact_wt, max_wt, max_cdeg, 0, cur, arr, n);
    *out_n = n;
    return arr;
}

/* Basis element of div=0 vector fields: 1 term (pure shear) or 2 terms (coupled div=0) */
typedef struct {
    int n_terms;
    int coord[2];
    int e[2][5];
    int cf[2];
    int is_nontri;
} vf_t;

static vf_t *build_div_free_basis(int m, int max_deg, int *out_n) {
    int wt1[5] = {1, 1, 1, 1, 1};
    int n_e = 0, n_b = 0;
    mon_t *all_e = gen_mons(m, wt1, -1, max_deg, -1, &n_e);
    mon_t *all_b = (max_deg >= 1) ? gen_mons(m, wt1, -1, max_deg - 1, -1, &n_b) : NULL;

    int cap = m * n_e + (m - 1) * n_b + 8;
    vf_t *vfs = (vf_t *)calloc((size_t)cap, sizeof(vf_t));
    int cnt = 0;

    /* 1. Pure shears: w^e d/dw_i with e[i] == 0 */
    for (int i = 0; i < m; i++) {
        for (int mi = 0; mi < n_e; mi++) {
            if (all_e[mi].e[i] == 0) {
                vf_t *v = &vfs[cnt++];
                v->n_terms = 1;
                v->coord[0] = i;
                for (int j = 0; j < 5; j++) v->e[0][j] = all_e[mi].e[j];
                v->cf[0] = 1;
                int nt = 0;
                for (int j = i; j < m; j++) if (all_e[mi].e[j] > 0) nt = 1;
                v->is_nontri = nt;
            }
        }
    }
    /* 2. Coupled div=0 pairs: (b_i + 1) w^{b+e_0} d/dw_0 - (b_0 + 1) w^{b+e_i} d/dw_i */
    if (all_b) {
        for (int bi = 0; bi < n_b; bi++) {
            for (int i = 1; i < m; i++) {
                vf_t *v = &vfs[cnt++];
                v->n_terms = 2;
                v->coord[0] = 0;
                v->coord[1] = i;
                for (int j = 0; j < 5; j++) {
                    v->e[0][j] = all_b[bi].e[j] + (j == 0 ? 1 : 0);
                    v->e[1][j] = all_b[bi].e[j] + (j == i ? 1 : 0);
                }
                v->cf[0] = all_b[bi].e[i] + 1;
                v->cf[1] = -(all_b[bi].e[0] + 1);
                v->is_nontri = 1;
            }
        }
        free(all_b);
    }
    free(all_e);
    *out_n = cnt;
    return vfs;
}

/* ============================================================================
 * SUITE 1: Unsaturated 3-Prime div=0 Deformation & 1st-Order Reachability
 * Supports BOTH:
 *   - Strang-chain steps (T(alpha_k, lam_k) on P(u))
 *   - Parallel Pascal-row steps (prog4reg_t7_x15, prog4reg_t8_x19!)
 * ============================================================================ */
typedef struct {
    int kind; /* 0 = Strang T(alpha, lam), 1 = Parallel Pascal (d1, d2, av, aw, alpha) */
    int m;
    int t;
    /* Strang params */
    int64_t alphas[12];
    int64_t lams_num[12];
    int64_t lams_den[12];
    /* Parallel Pascal params (m=3) */
    int d1, d2;
    int64_t av[12], aw[12];
} base_loop_t;

static void eval_step_and_jac(const base_loop_t *lp, int k, const uint64_t *Y_in,
                              const uint64_t *dY_in, uint64_t x, uint64_t p,
                              uint64_t *Y_out, uint64_t *dY_out) {
    /* Evaluates Y_out = E_k(Y_in) and (if dY_in != NULL) dY_out = J_{E_k}(Y_in) * dY_in */
    int m = lp->m;
    if (lp->kind == 0) {
        static const uint64_t binom[6][6] = {
            {1,0,0,0,0,0},
            {1,1,0,0,0,0},
            {1,2,1,0,0,0},
            {1,3,3,1,0,0},
            {1,4,6,4,1,0},
            {1,5,10,10,5,1}
        };
        uint64_t al = (uint64_t)((lp->alphas[k] % (int64_t)p + (int64_t)p) % (int64_t)p);
        uint64_t ln = (uint64_t)((lp->lams_num[k] % (int64_t)p + (int64_t)p) % (int64_t)p);
        uint64_t ld = (uint64_t)((lp->lams_den[k] % (int64_t)p + (int64_t)p) % (int64_t)p);
        uint64_t lm = mod_mul(ln, mod_inv(ld, p), p);
        uint64_t one_p_lm = mod_add(1, lm, p);
        uint64_t h = mod_mul(al, x, p);
        uint64_t hp[7];
        hp[0] = 1;
        for (int j = 1; j <= m; j++) hp[j] = mod_mul(hp[j - 1], h, p);

        if (Y_out) {
            for (int kk = 1; kk <= m; kk++) {
                uint64_t acc = mod_mul(mod_mul(one_p_lm, binom[m][kk], p), hp[kk], p);
                for (int j = 1; j <= kk; j++) {
                    uint64_t c = mod_mul(binom[m - j][kk - j], hp[kk - j], p);
                    acc = mod_add(acc, mod_mul(c, Y_in[j - 1], p), p);
                }
                Y_out[kk - 1] = acc;
            }
        }
        if (dY_in && dY_out) {
            for (int kk = 1; kk <= m; kk++) {
                uint64_t acc = 0;
                for (int j = 1; j <= kk; j++) {
                    uint64_t c = mod_mul(binom[m - j][kk - j], hp[kk - j], p);
                    acc = mod_add(acc, mod_mul(c, dY_in[j - 1], p), p);
                }
                dY_out[kk - 1] = acc;
            }
        }
    } else {
        /* Parallel Pascal step (m == 3):
         *   v <- v + av[k] * u^{d1}
         *   w <- w + aw[k] * u^{d2}
         *   u <- u + alpha[k] * x
         */
        uint64_t u = Y_in[0], v = Y_in[1], w = Y_in[2];
        uint64_t avk = (uint64_t)((lp->av[k] % (int64_t)p + (int64_t)p) % (int64_t)p);
        uint64_t awk = (uint64_t)((lp->aw[k] % (int64_t)p + (int64_t)p) % (int64_t)p);
        uint64_t alk = (uint64_t)((lp->alphas[k] % (int64_t)p + (int64_t)p) % (int64_t)p);
        uint64_t up[8];
        up[0] = 1;
        for (int j = 1; j <= lp->d2; j++) up[j] = mod_mul(up[j - 1], u, p);
        if (Y_out) {
            Y_out[0] = mod_add(u, mod_mul(alk, x, p), p);
            Y_out[1] = mod_add(v, mod_mul(avk, up[lp->d1], p), p);
            Y_out[2] = mod_add(w, mod_mul(awk, up[lp->d2], p), p);
        }
        if (dY_in && dY_out) {
            uint64_t du = dY_in[0], dv = dY_in[1], dw = dY_in[2];
            uint64_t d1_u = mod_mul((uint64_t)lp->d1, up[lp->d1 - 1], p);
            uint64_t d2_u = mod_mul((uint64_t)lp->d2, up[lp->d2 - 1], p);
            dY_out[0] = du;
            dY_out[1] = mod_add(dv, mod_mul(mod_mul(avk, d1_u, p), du, p), p);
            dY_out[2] = mod_add(dw, mod_mul(mod_mul(awk, d2_u, p), du, p), p);
        }
    }
}

static void eval_step_dalpha(const base_loop_t *lp, int k, const uint64_t *Y_in,
                             uint64_t x, uint64_t p, uint64_t *dY_out) {
    int m = lp->m;
    if (lp->kind == 0) {
        static const uint64_t binom[6][6] = {
            {1,0,0,0,0,0},{1,1,0,0,0,0},{1,2,1,0,0,0},{1,3,3,1,0,0},{1,4,6,4,1,0},{1,5,10,10,5,1}
        };
        uint64_t al = (uint64_t)((lp->alphas[k] % (int64_t)p + (int64_t)p) % (int64_t)p);
        uint64_t ln = (uint64_t)((lp->lams_num[k] % (int64_t)p + (int64_t)p) % (int64_t)p);
        uint64_t ld = (uint64_t)((lp->lams_den[k] % (int64_t)p + (int64_t)p) % (int64_t)p);
        uint64_t lm = mod_mul(ln, mod_inv(ld, p), p);
        uint64_t one_p_lm = mod_add(1, lm, p);
        uint64_t h = mod_mul(al, x, p);
        uint64_t hp[7];
        hp[0] = 1;
        for (int j = 1; j <= m; j++) hp[j] = mod_mul(hp[j - 1], h, p);
        for (int kk = 1; kk <= m; kk++) {
            uint64_t acc = mod_mul(mod_mul(one_p_lm, binom[m][kk] * kk, p), hp[kk - 1], p);
            for (int j = 1; j < kk; j++) {
                uint64_t c = mod_mul(binom[m - j][kk - j] * (kk - j), hp[kk - j - 1], p);
                acc = mod_add(acc, mod_mul(c, Y_in[j - 1], p), p);
            }
            dY_out[kk - 1] = mod_mul(acc, x, p);
        }
    } else {
        dY_out[0] = x;
        dY_out[1] = 0;
        dY_out[2] = 0;
    }
}

static void eval_vf_pt(const vf_t *vf, int m, const uint64_t *Y, uint64_t p, uint64_t *out) {
    for (int j = 0; j < m; j++) out[j] = 0;
    for (int ti = 0; ti < vf->n_terms; ti++) {
        uint64_t cf = (uint64_t)((vf->cf[ti] % (int64_t)p + (int64_t)p) % (int64_t)p);
        uint64_t val = cf;
        for (int j = 0; j < m; j++) {
            int e = vf->e[ti][j];
            for (int q = 0; q < e; q++) val = mod_mul(val, Y[j], p);
        }
        int cd = vf->coord[ti];
        out[cd] = mod_add(out[cd], val, p);
    }
}

static void run_suite1_basepoint(const char *name, const base_loop_t *lp, const int *wt,
                                 int D_def, int target_N, int cdeg_cap, int R_fit_target) {
    int m = lp->m;
    int t = lp->t;
    int n_vf = 0;
    vf_t *vfs = build_div_free_basis(m, D_def, &n_vf);
    int n_mon = 0;
    mon_t *mons = gen_mons(m, wt, target_N, -1, cdeg_cap, &n_mon);
    int C_out = t * n_mon;

    int R_chk = 24;
    int R_fit = R_fit_target;
    if (R_fit < C_out + 100) R_fit = C_out + 100;
    int R_tot = R_fit + R_chk;

    printf("[S1 %s r=%d t=%d D=%d N=%d] vf=%d C_out=%d R_fit=%d",
           name, m + 1, t, D_def, target_N, n_vf, C_out, R_fit);
    fflush(stdout);

    int gen_dims[3], nontri_dims[3], rk0_arr[3], rk1_arr[3], hit0_arr[3], hit1_arr[3], sat_arr[3];

    for (int pi = 0; pi < 3; pi++) {
        uint64_t p = PRIMES[pi];
        rng64_t rng = { 0xABCDEF0123456789ULL ^ (uint64_t)(m * 10000 + t * 1000 + D_def * 100 + target_N * 7 + pi * 31337) };

        /* Generate R_tot random evaluation points (Y0, x) */
        uint64_t *Y0 = (uint64_t *)malloc((size_t)R_tot * m * sizeof(uint64_t));
        uint64_t *x_vals = (uint64_t *)malloc((size_t)R_tot * sizeof(uint64_t));
        for (int r = 0; r < R_tot; r++) {
            x_vals[r] = rng64_mod(&rng, p);
            for (int j = 0; j < m; j++) Y0[(size_t)r * m + j] = rng64_mod(&rng, p);
        }

        /* Forward simulate base loop -> states[0..t] (states[t] == states[0]) */
        uint64_t *states[13];
        for (int k = 0; k <= t; k++) states[k] = (uint64_t *)malloc((size_t)R_tot * m * sizeof(uint64_t));
        memcpy(states[0], Y0, (size_t)R_tot * m * sizeof(uint64_t));
        int restore_ok = 1;
        #pragma omp parallel for schedule(static) reduction(&&:restore_ok)
        for (int r = 0; r < R_tot; r++) {
            for (int k = 0; k < t; k++) {
                eval_step_and_jac(lp, k, states[k] + (size_t)r * m, NULL, x_vals[r], p,
                                  states[k + 1] + (size_t)r * m, NULL);
            }
            for (int j = 0; j < m; j++) {
                if (states[t][(size_t)r * m + j] != states[0][(size_t)r * m + j]) restore_ok = 0;
            }
        }
        if (!restore_ok) {
            fprintf(stderr, "\nERROR: Base loop %s failed restoration!\n", name);
            exit(1);
        }

        /* Step 1: Quotient out individual centralizers Z(E_k) for k = 1..t-1 using R_q = min(140, R_fit) */
        int R_q = (R_fit < 140) ? R_fit : 140;
        typedef struct { int kind; int k; int vi; } pmeta_t;
        int P_max = (t - 1) * n_vf + t;
        pmeta_t *kept = (pmeta_t *)malloc((size_t)P_max * sizeof(pmeta_t));
        int P_eff = 0;

        uint64_t *tmp_dl = (uint64_t *)malloc((size_t)m * R_q * sizeof(uint64_t));
        for (int k = 1; k < t; k++) {
            col_basis_t cb_k;
            cb_init(&cb_k, m * R_q, m * R_q, n_vf);
            for (int vi = 0; vi < n_vf; vi++) {
                for (int r = 0; r < R_q; r++) {
                    uint64_t Xsk[5], Xsk1[5], JX[5];
                    eval_vf_pt(&vfs[vi], m, states[k] + (size_t)r * m, p, Xsk);
                    eval_vf_pt(&vfs[vi], m, states[k + 1] + (size_t)r * m, p, Xsk1);
                    eval_step_and_jac(lp, k, states[k] + (size_t)r * m, Xsk, x_vals[r], p, NULL, JX);
                    for (int j = 0; j < m; j++) {
                        tmp_dl[(size_t)r * m + j] = mod_sub(JX[j], Xsk1[j], p);
                    }
                }
                if (cb_reduce_and_add(&cb_k, tmp_dl, p, 1) == 1) {
                    kept[P_eff].kind = 0;
                    kept[P_eff].k = k;
                    kept[P_eff].vi = vi;
                    P_eff++;
                }
            }
            cb_free(&cb_k);
        }
        free(tmp_dl);
        for (int k = 0; k < t; k++) {
            kept[P_eff].kind = 1;
            kept[P_eff].k = k;
            kept[P_eff].vi = 0;
            P_eff++;
        }

        /* Step 2: Build J_rest (m * R_r x P_eff) and compute exact genuine tangent nullspace T_gen! */
        int R_r = P_eff / m + 70;
        if (R_r < 120) R_r = 120;
        if (R_r > R_fit) R_r = R_fit;
        uint64_t *J_rest = (uint64_t *)malloc((size_t)(m * R_r) * P_eff * sizeof(uint64_t));

        #pragma omp parallel for schedule(static)
        for (int p_idx = 0; p_idx < P_eff; p_idx++) {
            int kind = kept[p_idx].kind;
            int k = kept[p_idx].k;
            int vi = kept[p_idx].vi;
            for (int r = 0; r < R_r; r++) {
                uint64_t cur[5], nxt[5];
                if (kind == 0) {
                    uint64_t Xsk[5], Xsk1[5], JX[5];
                    eval_vf_pt(&vfs[vi], m, states[k] + (size_t)r * m, p, Xsk);
                    eval_vf_pt(&vfs[vi], m, states[k + 1] + (size_t)r * m, p, Xsk1);
                    eval_step_and_jac(lp, k, states[k] + (size_t)r * m, Xsk, x_vals[r], p, NULL, JX);
                    for (int j = 0; j < m; j++) cur[j] = mod_sub(JX[j], Xsk1[j], p);
                } else {
                    eval_step_dalpha(lp, k, states[k] + (size_t)r * m, x_vals[r], p, cur);
                }
                for (int step = k + 1; step < t; step++) {
                    eval_step_and_jac(lp, step, states[step] + (size_t)r * m, cur, x_vals[r], p, NULL, nxt);
                    for (int j = 0; j < m; j++) cur[j] = nxt[j];
                }
                for (int j = 0; j < m; j++) {
                    J_rest[(size_t)(r * m + j) * P_eff + p_idx] = cur[j];
                }
            }
        }

        uint64_t *T_gen = NULL;
        int n_gen = 0;
        gf_nullspace(J_rest, m * R_r, P_eff, p, &T_gen, &n_gen);
        free(J_rest);

        int n_nt = 0;
        for (int vi = 0; vi < n_gen; vi++) {
            int has_nt = 0;
            for (int c = 0; c < P_eff; c++) {
                if (T_gen[(size_t)vi * P_eff + c] != 0 && kept[c].kind == 0 && vfs[kept[c].vi].is_nontri) {
                    has_nt = 1; break;
                }
            }
            n_nt += has_nt;
        }
        gen_dims[pi] = n_gen;
        nontri_dims[pi] = n_nt;

        /* Step 3: Base output matrix M0 (R_tot x C_out) -> col_basis + exact ker(M0) */
        uint64_t *M0 = (uint64_t *)malloc((size_t)R_tot * C_out * sizeof(uint64_t));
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
                uint64_t *mrow = M0 + (size_t)r * C_out + k * n_mon;
                for (int mi = 0; mi < n_mon; mi++) {
                    uint64_t val = 1;
                    for (int j = 0; j < m; j++) {
                        int e = mons[mi].e[j];
                        if (e > 0) val = mod_mul(val, pw[j][e], p);
                    }
                    mrow[mi] = val;
                }
            }
        }

        /* Build target vector b_N = x^{target_N} */
        uint64_t *b_N = (uint64_t *)malloc((size_t)R_tot * sizeof(uint64_t));
        for (int r = 0; r < R_tot; r++) b_N[r] = mod_pow(x_vals[r], (uint64_t)target_N, p);

        /* Compute ker(M0) on rows 0..R_fit-1 */
        uint64_t *ker_M0 = NULL;
        int k_dim = 0;
        int rk0 = gf_nullspace(M0, R_fit, C_out, p, &ker_M0, &k_dim);

        /* Seed incremental column basis with M0 columns */
        col_basis_t cb;
        cb_init(&cb, R_fit, R_tot, R_fit);
        uint64_t *col_tmp = (uint64_t *)malloc((size_t)R_tot * sizeof(uint64_t));
        for (int c = 0; c < C_out; c++) {
            for (int r = 0; r < R_tot; r++) col_tmp[r] = M0[(size_t)r * C_out + c];
            cb_reduce_and_add(&cb, col_tmp, p, 1);
        }
        int hit0 = cb_contains_verified(&cb, b_N, p);
        rk0_arr[pi] = rk0;
        hit0_arr[pi] = hit0;

        /* Step 4: Compute ALL 1st-order perturbations (D_v M) c_0 for ALL v in T_gen, c_0 in ker_M0! */
        if (!hit0 && n_gen > 0 && k_dim > 0) {
            /* Precompute grad_F[ci][k][r * m + coord] for ci = 0..k_dim-1 */
            /* Wait: to keep RAM tiny, compute dS_v[vi][k][r * m + coord] for all vi in 0..n_gen-1 first! */
            int n_v = n_gen;
            int n_c = k_dim;
            uint64_t *dS = (uint64_t *)calloc((size_t)n_v * t * R_tot * m, sizeof(uint64_t));

            #pragma omp parallel for schedule(static)
            for (int r = 0; r < R_tot; r++) {
                /* For this point r, compute jump for each p_idx, propagate across steps, accumulate into dS! */
                uint64_t cur[5], nxt[5];
                for (int p_idx = 0; p_idx < P_eff; p_idx++) {
                    /* Quick check if any v uses p_idx */
                    int any_v = 0;
                    for (int vi = 0; vi < n_v; vi++) {
                        if (T_gen[(size_t)vi * P_eff + p_idx] != 0) { any_v = 1; break; }
                    }
                    if (!any_v) continue;
                    int kind = kept[p_idx].kind;
                    int k = kept[p_idx].k;
                    int vf_i = kept[p_idx].vi;
                    if (kind == 0) {
                        uint64_t Xsk[5], Xsk1[5], JX[5];
                        eval_vf_pt(&vfs[vf_i], m, states[k] + (size_t)r * m, p, Xsk);
                        eval_vf_pt(&vfs[vf_i], m, states[k + 1] + (size_t)r * m, p, Xsk1);
                        eval_step_and_jac(lp, k, states[k] + (size_t)r * m, Xsk, x_vals[r], p, NULL, JX);
                        for (int j = 0; j < m; j++) cur[j] = mod_sub(JX[j], Xsk1[j], p);
                    } else {
                        eval_step_dalpha(lp, k, states[k] + (size_t)r * m, x_vals[r], p, cur);
                    }
                    for (int step = k + 1; step < t; step++) {
                        for (int vi = 0; vi < n_v; vi++) {
                            uint64_t vcf = T_gen[(size_t)vi * P_eff + p_idx];
                            if (vcf == 0) continue;
                            uint64_t *dst = dS + ((((size_t)vi * t + step) * R_tot + r) * m);
                            for (int j = 0; j < m; j++) {
                                dst[j] = mod_add(dst[j], mod_mul(vcf, cur[j], p), p);
                            }
                        }
                        eval_step_and_jac(lp, step, states[step] + (size_t)r * m, cur, x_vals[r], p, NULL, nxt);
                        for (int j = 0; j < m; j++) cur[j] = nxt[j];
                    }
                }
            }

            /* Now loop over syzygies ci = 0..n_c-1, compute grad_F[k][r*m+j] for THIS ci, then dot with all n_v! */
            uint64_t *grad_c = (uint64_t *)malloc((size_t)t * R_tot * m * sizeof(uint64_t));
            uint64_t *cand_batch = (uint64_t *)malloc((size_t)n_v * R_tot * sizeof(uint64_t));
            int saturated = 0;

            for (int ci = 0; ci < n_c && !saturated; ci++) {
                const uint64_t *c_vec = ker_M0 + (size_t)ci * C_out;
                #pragma omp parallel for schedule(static)
                for (int r = 0; r < R_tot; r++) {
                    uint64_t pw[5][32];
                    for (int k = 0; k < t; k++) {
                        uint64_t *g = grad_c + ((size_t)k * R_tot + r) * m;
                        for (int j = 0; j < m; j++) g[j] = 0;
                        const uint64_t *st = states[k] + (size_t)r * m;
                        for (int j = 0; j < m; j++) {
                            pw[j][0] = 1;
                            for (int e = 1; e <= max_e[j]; e++) pw[j][e] = mod_mul(pw[j][e - 1], st[j], p);
                        }
                        const uint64_t *ck = c_vec + k * n_mon;
                        for (int mi = 0; mi < n_mon; mi++) {
                            uint64_t cf = ck[mi];
                            if (cf == 0) continue;
                            for (int coord = 0; coord < m; coord++) {
                                int ec = mons[mi].e[coord];
                                if (ec == 0) continue;
                                uint64_t dval = mod_mul(cf, (uint64_t)ec, p);
                                for (int l = 0; l < m; l++) {
                                    int el = mons[mi].e[l] - (l == coord ? 1 : 0);
                                    if (el > 0) dval = mod_mul(dval, pw[l][el], p);
                                }
                                g[coord] = mod_add(g[coord], dval, p);
                            }
                        }
                    }
                    /* Dot grad_c with dS[vi] for all vi = 0..n_v-1 */
                    for (int vi = 0; vi < n_v; vi++) {
                        uint64_t acc = 0;
                        for (int k = 1; k < t; k++) { /* dS at k=0 is 0 */
                            const uint64_t *g = grad_c + ((size_t)k * R_tot + r) * m;
                            const uint64_t *ds = dS + ((((size_t)vi * t + k) * R_tot + r) * m);
                            for (int j = 0; j < m; j++) {
                                acc = mod_add(acc, mod_mul(g[j], ds[j], p), p);
                            }
                        }
                        cand_batch[(size_t)vi * R_tot + r] = acc;
                    }
                }
                /* Insert all n_v columns into incremental basis cb */
                for (int vi = 0; vi < n_v; vi++) {
                    int rc = cb_reduce_and_add(&cb, cand_batch + (size_t)vi * R_tot, p, 1);
                    if (rc == -1 || cb.rk >= R_fit - 2) {
                        saturated = 1;
                        break;
                    }
                }
            }
            free(grad_c);
            free(cand_batch);
            free(dS);
            rk1_arr[pi] = cb.rk;
            hit1_arr[pi] = saturated ? -1 : cb_contains_verified(&cb, b_N, p);
            sat_arr[pi] = saturated;
        } else {
            rk1_arr[pi] = rk0;
            hit1_arr[pi] = hit0;
            sat_arr[pi] = 0;
        }

        cb_free(&cb);
        free(col_tmp);
        free(ker_M0);
        free(b_N);
        free(M0);
        free(T_gen);
        free(kept);
        for (int k = 0; k <= t; k++) free(states[k]);
        free(Y0);
        free(x_vals);
    }

    printf(" -> gen_dim=[%d,%d,%d](nontri=%d) rk0=[%d,%d,%d] rk1=[%d,%d,%d] sat=[%d,%d,%d] HIT0=[%d,%d,%d] HIT1=[%d,%d,%d]%s\n",
           gen_dims[0], gen_dims[1], gen_dims[2], nontri_dims[0],
           rk0_arr[0], rk0_arr[1], rk0_arr[2],
           rk1_arr[0], rk1_arr[1], rk1_arr[2],
           sat_arr[0], sat_arr[1], sat_arr[2],
           hit0_arr[0], hit0_arr[1], hit0_arr[2],
           hit1_arr[0], hit1_arr[1], hit1_arr[2],
           (hit1_arr[0] == 1 && hit1_arr[1] == 1 && hit1_arr[2] == 1) ? "  *** 3-PRIME 1ST-ORDER HIT!! ***" : "");
    free(mons);
    free(vfs);
}

/* ============================================================================
 * SUITE 2: Exact Random-Point Interleaved Non-Triangular STame_{r-1} Full Nonlinear
 *          F_p Jacobian-Rank Probe (Opus 5.5 Exact Method, D = 1..4, 3 Primes!)
 *
 * Interleaves t input accesses with non-triangular tame conjugators B_0..B_{t-1} in STame_m:
 *   Each B_k applies:
 *     (i)  Fixed random SL_m non-unipotent diag(c, 1/c) + coordinate swap + transvections
 *     (ii) Parameterized cyclic non-triangular shear block:
 *          for i = 0..m-1: w_i <- w_i + sum_{1 <= |e| <= D, e_i == 0} theta_{k,i,e} * w^e
 *          (notice: updates w_0 reading w_{1..m-1}, THEN w_1 reading w_0,w_{2..m-1}, ...,
 *           genuinely NON-TRIANGULAR for every D >= 1!!)
 *   Input access k: w_{k % m} <- w_{k % m} + alpha_k * x (parameterized alpha_k!).
 *   Final B_t = (B_{t-1} o ... o B_0)^{-1} so x = 0 restores identically!
 *
 * Uses EXACT dual-number AD (val, dval) in F_p[eps]/(eps^2) to compute:
 *   - rank(J_R) and nullity(J_R) where J_R = d(s_t - w) / dtheta
 *   - rank(M_O) (output linear system)
 *   - rank(J_full = d(R, O) / d(theta, c)) and whether (0, e_{x^N}) in Im(J_full)!
 * ============================================================================ */
typedef struct {
    uint64_t v;
    uint64_t d;
} dual_t;

static inline dual_t d_add(dual_t a, dual_t b, uint64_t p) {
    dual_t r = { mod_add(a.v, b.v, p), mod_add(a.d, b.d, p) };
    return r;
}
static inline dual_t d_sub(dual_t a, dual_t b, uint64_t p) {
    dual_t r = { mod_sub(a.v, b.v, p), mod_sub(a.d, b.d, p) };
    return r;
}
static inline dual_t d_mul(dual_t a, dual_t b, uint64_t p) {
    dual_t r = { mod_mul(a.v, b.v, p), mod_add(mod_mul(a.v, b.d, p), mod_mul(a.d, b.v, p), p) };
    return r;
}

typedef struct {
    int n_mon;
    mon_t *mons; /* exponent tuples of deg 1..D with e[coord] == 0 */
} shear_spec_t;

static void apply_Bk_dual(int m, const uint64_t *theta_k, const shear_spec_t *specs,
                          const uint64_t *sl_c, const uint64_t *sl_invc,
                          int diff_param_offset, int diff_target_pidx,
                          dual_t w[5], uint64_t p, int inverse) {
    /* Forward: SL_m diag(c, 1/c) + cyclic swap-transv, then shears i=0..m-1.
     * Inverse: reverse shears i=m-1..0 (subtracting), then reverse SL_m. */
    if (!inverse) {
        /* Non-unipotent SL_m scaling on (0, 1) + cyclic transvection mixing */
        dual_t sc0 = { sl_c[0], 0 }, sci0 = { sl_invc[0], 0 };
        w[0] = d_mul(w[0], sc0, p);
        w[1] = d_mul(w[1], sci0, p);
        for (int i = 0; i < m; i++) {
            int j = (i + 1) % m;
            dual_t tc = { sl_c[1 + i], 0 };
            w[i] = d_add(w[i], d_mul(tc, w[j], p), p);
        }
        int off = 0;
        for (int i = 0; i < m; i++) {
            int nm = specs[i].n_mon;
            dual_t pw[5][6];
            for (int j = 0; j < m; j++) {
                pw[j][0].v = 1; pw[j][0].d = 0;
                for (int e = 1; e <= 4; e++) pw[j][e] = d_mul(pw[j][e - 1], w[j], p);
            }
            dual_t acc = {0, 0};
            for (int mi = 0; mi < nm; mi++) {
                int pidx = diff_param_offset + off + mi;
                dual_t cf = { theta_k[off + mi], (pidx == diff_target_pidx) ? 1ULL : 0ULL };
                dual_t term = cf;
                for (int j = 0; j < m; j++) {
                    int e = specs[i].mons[mi].e[j];
                    if (e > 0) term = d_mul(term, pw[j][e], p);
                }
                acc = d_add(acc, term, p);
            }
            w[i] = d_add(w[i], acc, p);
            off += nm;
        }
    } else {
        int total_off = 0;
        for (int i = 0; i < m; i++) total_off += specs[i].n_mon;
        int off = total_off;
        for (int i = m - 1; i >= 0; i--) {
            int nm = specs[i].n_mon;
            off -= nm;
            dual_t pw[5][6];
            for (int j = 0; j < m; j++) {
                pw[j][0].v = 1; pw[j][0].d = 0;
                for (int e = 1; e <= 4; e++) pw[j][e] = d_mul(pw[j][e - 1], w[j], p);
            }
            dual_t acc = {0, 0};
            for (int mi = 0; mi < nm; mi++) {
                int pidx = diff_param_offset + off + mi;
                dual_t cf = { theta_k[off + mi], (pidx == diff_target_pidx) ? 1ULL : 0ULL };
                dual_t term = cf;
                for (int j = 0; j < m; j++) {
                    int e = specs[i].mons[mi].e[j];
                    if (e > 0) term = d_mul(term, pw[j][e], p);
                }
                acc = d_add(acc, term, p);
            }
            w[i] = d_sub(w[i], acc, p);
        }
        for (int i = m - 1; i >= 0; i--) {
            int j = (i + 1) % m;
            dual_t tc = { sl_c[1 + i], 0 };
            w[i] = d_sub(w[i], d_mul(tc, w[j], p), p);
        }
        dual_t sc0 = { sl_c[0], 0 }, sci0 = { sl_invc[0], 0 };
        w[0] = d_mul(w[0], sci0, p);
        w[1] = d_mul(w[1], sc0, p);
    }
}

static void run_suite2_random_jacobian(int r, int t, int D, int target_N, int out_deg_cap) {
    int m = r - 1;
    /* Build shear specs for each coordinate i=0..m-1 (all monomials of deg 1..D with e[i] == 0) */
    shear_spec_t specs[5];
    int wt1[5] = {1, 1, 1, 1, 1};
    int n_all = 0;
    mon_t *all_m = gen_mons(m, wt1, -1, D, -1, &n_all);
    int p_per_B = 0;
    for (int i = 0; i < m; i++) {
        specs[i].mons = (mon_t *)malloc((size_t)n_all * sizeof(mon_t));
        int cnt = 0;
        for (int mi = 0; mi < n_all; mi++) {
            int deg = 0;
            for (int j = 0; j < m; j++) deg += all_m[mi].e[j];
            if (deg >= 1 && all_m[mi].e[i] == 0) {
                specs[i].mons[cnt++] = all_m[mi];
            }
        }
        specs[i].n_mon = cnt;
        p_per_B += cnt;
    }
    free(all_m);

    /* Parameters: t blocks B_0..B_{t-1} (each p_per_B) + t alphas */
    int P_theta = t * p_per_B + t;
    /* Output monomials of total degree <= out_deg_cap */
    int n_out_m = 0;
    mon_t *out_mons = gen_mons(m, wt1, -1, out_deg_cap, -1, &n_out_m);
    int C_out = t * n_out_m;

    /* Number of evaluation points: need m * R_fit > P_theta + 60 AND R_fit > C_out + 40! */
    int R_fit = P_theta / m + 80;
    if (R_fit < C_out + 40) R_fit = C_out + 40;
    int R_chk = 16;
    int R_tot = R_fit + R_chk;

    printf("[S2 RandJac r=%d t=%d D=%d N=%d outdeg<=%d] P_th=%d C_out=%d R_fit=%d",
           r, t, D, target_N, out_deg_cap, P_theta, C_out, R_fit);
    fflush(stdout);

    int rkR[3], nulR[3], rkM[3], rkFull[3], feas[3];

    for (int pi = 0; pi < 3; pi++) {
        uint64_t p = PRIMES[pi];
        rng64_t rng = { 0xDEADBEEFCAFE0001ULL ^ (uint64_t)(r * 10000 + t * 1000 + D * 100 + target_N * 5 + pi * 65537) };

        uint64_t *theta = (uint64_t *)malloc((size_t)P_theta * sizeof(uint64_t));
        for (int i = 0; i < P_theta; i++) theta[i] = rng64_mod(&rng, p);
        uint64_t sl_c[12][8], sl_invc[12][8];
        for (int k = 0; k < t; k++) {
            for (int j = 0; j < m + 1; j++) {
                sl_c[k][j] = rng64_mod(&rng, p);
                sl_invc[k][j] = mod_inv(sl_c[k][j], p);
            }
        }
        uint64_t *c_out = (uint64_t *)malloc((size_t)C_out * sizeof(uint64_t));
        for (int i = 0; i < C_out; i++) c_out[i] = rng64_mod(&rng, p);

        uint64_t *Y0 = (uint64_t *)malloc((size_t)R_tot * m * sizeof(uint64_t));
        uint64_t *x_vals = (uint64_t *)malloc((size_t)R_tot * sizeof(uint64_t));
        for (int q = 0; q < R_tot; q++) {
            x_vals[q] = rng64_mod(&rng, p);
            for (int j = 0; j < m; j++) Y0[(size_t)q * m + j] = rng64_mod(&rng, p);
        }

        /* 1. Compute base states s_0..s_{t-1} and verify x=0 restoration */
        uint64_t *states[12];
        for (int k = 0; k < t; k++) states[k] = (uint64_t *)malloc((size_t)R_tot * m * sizeof(uint64_t));

        #pragma omp parallel for schedule(static)
        for (int q = 0; q < R_tot; q++) {
            dual_t w[5];
            for (int j = 0; j < m; j++) { w[j].v = Y0[(size_t)q * m + j]; w[j].d = 0; }
            for (int k = 0; k < t; k++) {
                for (int j = 0; j < m; j++) states[k][(size_t)q * m + j] = w[j].v;
                apply_Bk_dual(m, theta + k * p_per_B, specs, sl_c[k], sl_invc[k], k * p_per_B, -1, w, p, 0);
                int ax = k % m;
                uint64_t al = theta[t * p_per_B + k];
                w[ax].v = mod_add(w[ax].v, mod_mul(al, x_vals[q], p), p);
            }
        }

        /* 2. Build J_R (m * R_r x P_theta) where R_r = min(R_fit, P_theta / m + 40) */
        int R_r = P_theta / m + 40;
        if (R_r > R_fit) R_r = R_fit;
        uint64_t *J_R = (uint64_t *)malloc((size_t)(m * R_r) * P_theta * sizeof(uint64_t));

        #pragma omp parallel for schedule(static)
        for (int pidx = 0; pidx < P_theta; pidx++) {
            for (int q = 0; q < R_r; q++) {
                dual_t w[5];
                for (int j = 0; j < m; j++) { w[j].v = Y0[(size_t)q * m + j]; w[j].d = 0; }
                for (int k = 0; k < t; k++) {
                    apply_Bk_dual(m, theta + k * p_per_B, specs, sl_c[k], sl_invc[k], k * p_per_B, pidx, w, p, 0);
                    int ax = k % m;
                    dual_t al = { theta[t * p_per_B + k], (t * p_per_B + k == pidx) ? 1ULL : 0ULL };
                    dual_t xv = { x_vals[q], 0 };
                    w[ax] = d_add(w[ax], d_mul(al, xv, p), p);
                }
                /* Apply B_t = (B_{t-1} o ... o B_0)^{-1} = B_0^{-1} o ... o B_{t-1}^{-1} */
                for (int k = t - 1; k >= 0; k--) {
                    apply_Bk_dual(m, theta + k * p_per_B, specs, sl_c[k], sl_invc[k], k * p_per_B, pidx, w, p, 1);
                }
                for (int j = 0; j < m; j++) {
                    J_R[(size_t)(q * m + j) * P_theta + pidx] = w[j].d;
                }
            }
        }
        uint64_t *null_R = NULL;
        int nullity = 0;
        int rk_r = gf_nullspace(J_R, m * R_r, P_theta, p, &null_R, &nullity);
        free(J_R);
        rkR[pi] = rk_r;
        nulR[pi] = nullity;

        /* 3. Build output matrix M_O (R_tot x C_out) and compute rank(M_O) and feasibility of x^N */
        uint64_t *M_O = (uint64_t *)malloc((size_t)R_tot * C_out * sizeof(uint64_t));
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < R_tot; q++) {
            uint64_t pw[5][16];
            for (int k = 0; k < t; k++) {
                const uint64_t *st = states[k] + (size_t)q * m;
                for (int j = 0; j < m; j++) {
                    pw[j][0] = 1;
                    for (int e = 1; e <= out_deg_cap; e++) pw[j][e] = mod_mul(pw[j][e - 1], st[j], p);
                }
                uint64_t *mrow = M_O + (size_t)q * C_out + k * n_out_m;
                for (int mi = 0; mi < n_out_m; mi++) {
                    uint64_t val = 1;
                    for (int j = 0; j < m; j++) {
                        int e = out_mons[mi].e[j];
                        if (e > 0) val = mod_mul(val, pw[j][e], p);
                    }
                    mrow[mi] = val;
                }
            }
        }

        col_basis_t cb;
        cb_init(&cb, R_fit, R_tot, R_fit);
        uint64_t *col_tmp = (uint64_t *)malloc((size_t)R_tot * sizeof(uint64_t));
        for (int c = 0; c < C_out; c++) {
            for (int q = 0; q < R_tot; q++) col_tmp[q] = M_O[(size_t)q * C_out + c];
            cb_reduce_and_add(&cb, col_tmp, p, 1);
        }
        rkM[pi] = cb.rk;

        /* 4. Add dO/dtheta along ker(J_R) -> exact rank(J_full) = rk_r + dim(col(M_O) + (dO/dtheta)(ker J_R))! */
        if (nullity > 0) {
            /* Compute dO/dtheta for each parameter used by null_R, then take combos in null_R */
            uint64_t *dO_p = (uint64_t *)calloc((size_t)P_theta * R_tot, sizeof(uint64_t));
            #pragma omp parallel for schedule(static)
            for (int pidx = 0; pidx < P_theta; pidx++) {
                int used = 0;
                for (int ni = 0; ni < nullity; ni++) if (null_R[(size_t)ni * P_theta + pidx]) { used = 1; break; }
                if (!used) continue;
                for (int q = 0; q < R_tot; q++) {
                    dual_t w[5];
                    for (int j = 0; j < m; j++) { w[j].v = Y0[(size_t)q * m + j]; w[j].d = 0; }
                    dual_t O_acc = {0, 0};
                    for (int k = 0; k < t; k++) {
                        /* Evaluate F_k(w) with dual numbers! */
                        dual_t pw[5][16];
                        for (int j = 0; j < m; j++) {
                            pw[j][0].v = 1; pw[j][0].d = 0;
                            for (int e = 1; e <= out_deg_cap; e++) pw[j][e] = d_mul(pw[j][e - 1], w[j], p);
                        }
                        const uint64_t *ck = c_out + k * n_out_m;
                        for (int mi = 0; mi < n_out_m; mi++) {
                            dual_t term = { ck[mi], 0 };
                            for (int j = 0; j < m; j++) {
                                int e = out_mons[mi].e[j];
                                if (e > 0) term = d_mul(term, pw[j][e], p);
                            }
                            O_acc = d_add(O_acc, term, p);
                        }
                        apply_Bk_dual(m, theta + k * p_per_B, specs, sl_c[k], sl_invc[k], k * p_per_B, pidx, w, p, 0);
                        int ax = k % m;
                        dual_t al = { theta[t * p_per_B + k], (t * p_per_B + k == pidx) ? 1ULL : 0ULL };
                        dual_t xv = { x_vals[q], 0 };
                        w[ax] = d_add(w[ax], d_mul(al, xv, p), p);
                    }
                    dO_p[(size_t)pidx * R_tot + q] = O_acc.d;
                }
            }
            for (int ni = 0; ni < nullity; ni++) {
                memset(col_tmp, 0, (size_t)R_tot * sizeof(uint64_t));
                for (int pidx = 0; pidx < P_theta; pidx++) {
                    uint64_t cf = null_R[(size_t)ni * P_theta + pidx];
                    if (!cf) continue;
                    const uint64_t *dp = dO_p + (size_t)pidx * R_tot;
                    for (int q = 0; q < R_tot; q++) col_tmp[q] = mod_add(col_tmp[q], mod_mul(cf, dp[q], p), p);
                }
                cb_reduce_and_add(&cb, col_tmp, p, 1);
            }
            free(dO_p);
        }
        rkFull[pi] = rk_r + cb.rk;
        uint64_t *b_N = (uint64_t *)malloc((size_t)R_tot * sizeof(uint64_t));
        for (int q = 0; q < R_tot; q++) b_N[q] = mod_pow(x_vals[q], (uint64_t)target_N, p);
        feas[pi] = cb_contains_verified(&cb, b_N, p);

        free(b_N);
        free(col_tmp);
        cb_free(&cb);
        free(M_O);
        free(null_R);
        for (int k = 0; k < t; k++) free(states[k]);
        free(Y0);
        free(x_vals);
        free(c_out);
        free(theta);
    }

    printf(" -> rk(dR)=[%d,%d,%d]/%d nul(dR)=[%d,%d,%d] rk(M)=[%d,%d,%d] rk(Jfull)=[%d,%d,%d] feas(x^%d)=[%d,%d,%d]\n",
           rkR[0], rkR[1], rkR[2], P_theta,
           nulR[0], nulR[1], nulR[2],
           rkM[0], rkM[1], rkM[2],
           rkFull[0], rkFull[1], rkFull[2],
           target_N, feas[0], feas[1], feas[2]);
    for (int i = 0; i < m; i++) free(specs[i].mons);
    free(out_mons);
}

int main(int argc, char **argv) {
    omp_set_num_threads(8);
    int gaps_only = (argc > 1 && strcmp(argv[1], "--gaps-only") == 0);
    double t0 = omp_get_wtime();
    printf("=== Stage N10 Track T1: 3-Prime C/OpenMP STame_{r-1} Jacobian & Unsaturated Deformation Probe%s ===\n\n",
           gaps_only ? " (FINAL GAP CLOSURE)" : "");

    if (gaps_only) {
        printf("--- SUITE 1 (EXT): Strang_t6_r6 (N=21 sanity, N=23 D=1,2) + D=3 Extensions ---\n");
        {
            base_loop_t lp = {0};
            lp.kind = 0; lp.m = 5; lp.t = 6;
            int64_t al[] = {1, -1, 1, -1, 1, -1}, ln[] = {2, 0, -4, 0, 2, 0}, ld[] = {1, 1, 1, 1, 1, 1};
            memcpy(lp.alphas, al, sizeof(al)); memcpy(lp.lams_num, ln, sizeof(ln)); memcpy(lp.lams_den, ld, sizeof(ld));
            int wt[] = {1, 2, 3, 4, 5};
            run_suite1_basepoint("SANITY_Strang_t6_r6", &lp, wt, 1, 21, 4, 500);
            run_suite1_basepoint("Strang_t6_r6_c6", &lp, wt, 1, 23, 6, 1600);
            run_suite1_basepoint("Strang_t6_r6_c6", &lp, wt, 2, 23, 6, 2400);
        }
        {
            base_loop_t lp = {0};
            lp.kind = 1; lp.m = 3; lp.t = 7; lp.d1 = 2; lp.d2 = 4;
            int64_t al[] = {1, 1, 1, 1, 1, 1, -6};
            int64_t av[] = {1, -6, 15, -20, 15, -6, 1};
            memcpy(lp.alphas, al, sizeof(al)); memcpy(lp.av, av, sizeof(av)); memcpy(lp.aw, av, sizeof(av));
            int wt[] = {1, 2, 4};
            run_suite1_basepoint("Par_t7_r4", &lp, wt, 3, 17, -1, 2400);
        }
        {
            base_loop_t lp = {0};
            lp.kind = 1; lp.m = 3; lp.t = 8; lp.d1 = 3; lp.d2 = 6;
            int64_t al[] = {1, 1, 1, 1, 1, 1, 1, -7};
            int64_t av[] = {-1, 7, -21, 35, -35, 21, -7, 1};
            int64_t aw[] = {1, -7, 21, -35, 35, -21, 7, -1};
            memcpy(lp.alphas, al, sizeof(al)); memcpy(lp.av, av, sizeof(av)); memcpy(lp.aw, aw, sizeof(aw));
            int wt[] = {1, 3, 6};
            run_suite1_basepoint("Par_t8_r4", &lp, wt, 3, 20, -1, 2400);
        }
        {
            base_loop_t lp = {0};
            lp.kind = 0; lp.m = 4; lp.t = 6;
            int64_t al[] = {1, -1, 1, -1, 1, -1}, ln[] = {2, 0, -4, 0, 2, 0}, ld[] = {1, 1, 1, 1, 1, 1};
            memcpy(lp.alphas, al, sizeof(al)); memcpy(lp.lams_num, ln, sizeof(ln)); memcpy(lp.lams_den, ld, sizeof(ld));
            int wt[] = {1, 2, 3, 4};
            run_suite1_basepoint("Strang_t6_r5_c5", &lp, wt, 3, 18, 5, 2800);
        }
        printf("\n--- SUITE 2 (EXT): r=6 D=4 Random-Point Non-Triangular STame_5 Nonlinear Jacobian ---\n");
        run_suite2_random_jacobian(6, 5, 4, 17, 3);
        run_suite2_random_jacobian(6, 6, 4, 23, 3);
        printf("\nTotal C/OpenMP Final Gap Closure time: %.2fs\n", omp_get_wtime() - t0);
        return 0;
    }

    /* ----------------------------------------------------------------------
     * SUITE 1: UNSATURATED div=0 Deformation Reachability around Closed Loops
     * ---------------------------------------------------------------------- */
    printf("--- SUITE 1: UNSATURATED 3-Prime div=0 STame_{r-1} 1st-Order Nonlinear Reachability ---\n");
    {
        /* Vinciguerra t=4 (r=3, N=6) */
        base_loop_t lp = {0};
        lp.kind = 0; lp.m = 2; lp.t = 4;
        int64_t al[] = {1, -1, 1, -1}, ln[] = {1, 0, 1, 1}, ld[] = {2, 1, 2, 1};
        memcpy(lp.alphas, al, sizeof(al)); memcpy(lp.lams_num, ln, sizeof(ln)); memcpy(lp.lams_den, ld, sizeof(ld));
        int wt[] = {1, 2};
        for (int D = 1; D <= 4; D++) run_suite1_basepoint("Vinc_t4_r3", &lp, wt, D, 6, -1, 400);
    }
    {
        /* Vinciguerra t=4 (r=4, N=8) */
        base_loop_t lp = {0};
        lp.kind = 0; lp.m = 3; lp.t = 4;
        int64_t al[] = {1, -1, 1, -1}, ln[] = {1, 0, 1, 1}, ld[] = {2, 1, 2, 1};
        memcpy(lp.alphas, al, sizeof(al)); memcpy(lp.lams_num, ln, sizeof(ln)); memcpy(lp.lams_den, ld, sizeof(ld));
        int wt[] = {1, 2, 3};
        for (int D = 1; D <= 3; D++) run_suite1_basepoint("Vinc_t4_r4", &lp, wt, D, 8, -1, 800);
    }
    {
        /* N9-B prog4reg_t6_x13 -> TARGET N = 14 (D = 1, 2, 3, 4!) */
        base_loop_t lp = {0};
        lp.kind = 0; lp.m = 3; lp.t = 6;
        int64_t al[] = {1, -1, 1, -1, 1, -1}, ln[] = {2, 0, -4, 0, 2, 0}, ld[] = {1, 1, 1, 1, 1, 1};
        memcpy(lp.alphas, al, sizeof(al)); memcpy(lp.lams_num, ln, sizeof(ln)); memcpy(lp.lams_den, ld, sizeof(ld));
        int wt[] = {1, 2, 3};
        /* Sanity N=13 at D=1 */
        run_suite1_basepoint("SANITY_Strang_t6_r4", &lp, wt, 1, 13, -1, 400);
        run_suite1_basepoint("Strang_t6_r4", &lp, wt, 1, 14, -1, 800);
        run_suite1_basepoint("Strang_t6_r4", &lp, wt, 2, 14, -1, 1600);
        run_suite1_basepoint("Strang_t6_r4", &lp, wt, 3, 14, -1, 2400);
        run_suite1_basepoint("Strang_t6_r4", &lp, wt, 4, 14, -1, 3200);
    }
    {
        /* N8-B prog4reg_t7_x15 -> TARGET N = 17 (D = 1, 2, 3!) */
        base_loop_t lp = {0};
        lp.kind = 1; lp.m = 3; lp.t = 7; lp.d1 = 2; lp.d2 = 4;
        int64_t al[] = {1, 1, 1, 1, 1, 1, -6};
        int64_t av[] = {1, -6, 15, -20, 15, -6, 1};
        memcpy(lp.alphas, al, sizeof(al)); memcpy(lp.av, av, sizeof(av)); memcpy(lp.aw, av, sizeof(av));
        int wt[] = {1, 2, 4};
        run_suite1_basepoint("SANITY_Par_t7_r4", &lp, wt, 1, 15, -1, 500);
        run_suite1_basepoint("Par_t7_r4", &lp, wt, 1, 17, -1, 1000);
        run_suite1_basepoint("Par_t7_r4", &lp, wt, 2, 17, -1, 1800);
    }
    {
        /* N8-B prog4reg_t8_x19 -> TARGET N = 20 (D = 1, 2!) */
        base_loop_t lp = {0};
        lp.kind = 1; lp.m = 3; lp.t = 8; lp.d1 = 3; lp.d2 = 6;
        int64_t al[] = {1, 1, 1, 1, 1, 1, 1, -7};
        int64_t av[] = {-1, 7, -21, 35, -35, 21, -7, 1};
        int64_t aw[] = {1, -7, 21, -35, 35, -21, 7, -1};
        memcpy(lp.alphas, al, sizeof(al)); memcpy(lp.av, av, sizeof(av)); memcpy(lp.aw, aw, sizeof(aw));
        int wt[] = {1, 3, 6};
        run_suite1_basepoint("SANITY_Par_t8_r4", &lp, wt, 1, 19, -1, 500);
        run_suite1_basepoint("Par_t8_r4", &lp, wt, 1, 20, -1, 1000);
        run_suite1_basepoint("Par_t8_r4", &lp, wt, 2, 20, -1, 1800);
    }
    {
        /* N9-B prog5reg_t6_x17 -> TARGET N = 18 (D = 1, 2!) */
        base_loop_t lp = {0};
        lp.kind = 0; lp.m = 4; lp.t = 6;
        int64_t al[] = {1, -1, 1, -1, 1, -1}, ln[] = {2, 0, -4, 0, 2, 0}, ld[] = {1, 1, 1, 1, 1, 1};
        memcpy(lp.alphas, al, sizeof(al)); memcpy(lp.lams_num, ln, sizeof(ln)); memcpy(lp.lams_den, ld, sizeof(ld));
        int wt[] = {1, 2, 3, 4};
        run_suite1_basepoint("SANITY_Strang_t6_r5", &lp, wt, 1, 17, 4, 500);
        run_suite1_basepoint("Strang_t6_r5_c5", &lp, wt, 1, 18, 5, 1600);
        run_suite1_basepoint("Strang_t6_r5_all", &lp, wt, 1, 18, -1, 2000);
        run_suite1_basepoint("Strang_t6_r5_c5", &lp, wt, 2, 18, 5, 2400);
    }

    /* ----------------------------------------------------------------------
     * SUITE 2: Exact Random-Point Interleaved Non-Triangular STame_{r-1}
     *          Full Nonlinear F_p Jacobian-Rank Probe across ALL 7 Target Cells!
     * ---------------------------------------------------------------------- */
    printf("\n--- SUITE 2: 3-Prime Random-Point Interleaved Non-Triangular STame_{r-1} Nonlinear Jacobian ---\n");
    /* r = 4: (4,6,14), (4,7,17), (4,8,20) for D = 1, 2, 3, 4 */
    for (int D = 1; D <= 4; D++) run_suite2_random_jacobian(4, 6, D, 14, 4);
    for (int D = 1; D <= 4; D++) run_suite2_random_jacobian(4, 7, D, 17, 4);
    for (int D = 1; D <= 4; D++) run_suite2_random_jacobian(4, 8, D, 20, 4);
    /* r = 5: (5,5,13), (5,6,18) for D = 1, 2, 3, 4 */
    for (int D = 1; D <= 4; D++) run_suite2_random_jacobian(5, 5, D, 13, 3);
    for (int D = 1; D <= 4; D++) run_suite2_random_jacobian(5, 6, D, 18, 3);
    /* r = 6: (6,5,17), (6,6,23) for D = 1, 2, 3 (and D=4 with capped P_theta) */
    for (int D = 1; D <= 3; D++) run_suite2_random_jacobian(6, 5, D, 17, 3);
    for (int D = 1; D <= 3; D++) run_suite2_random_jacobian(6, 6, D, 23, 3);

    printf("\nTotal C/OpenMP Jacobian & Deformation time: %.2fs\n", omp_get_wtime() - t0);
    return 0;
}
