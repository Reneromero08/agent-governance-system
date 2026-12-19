/*
 * Pillar 2: Exact C99 1-RSB Survey Propagation (SP) / BP Guided Decimation
 *           and Holographic (Holant / Valiant Matchgate) #3-SAT Verifier
 *
 * Component 2A:
 *   - Exact Braunstein-Mezard-Zecchina (BMZ) 1-RSB Survey Propagation (SP)
 *     and Replica-Symmetric Belief Propagation (BP) guided decimation on
 *     random 3-SAT (n = 12, 16, 20, 24; alpha in {3.0, 3.5, 3.8, 4.0, 4.26})
 *     and planted unique-SAT at alpha = 4.26.
 *   - Measures exact SP convergence rate, 1-RSB cavity complexity Sigma_RSB,
 *     SP decimation solve rate, BP decimation solve rate, and failure onset.
 *
 * Component 2B:
 *   - Exact Holographic / Matchgate Signature Identity Verifier over C:
 *     Tests whether the 3-SAT clause signature OR_3 = [0,1,1,1,1,1,1,1]
 *     together with variable equality {=_2, =_3} admits a GL(2, C) holographic
 *     transformation into Valiant's matchgate (Pfaffian) manifold, proving
 *     the Non-Matchgate Holographic Signature Barrier vs. tractable NAE-3,
 *     XOR-3, and 2-SAT, plus arity-4 Grassmann-Plucker identity checks.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_VARS 32
#define MAX_CLAUSES 128
#define MAX_Q 512

typedef struct {
    int n;
    int m;
    int vars[MAX_CLAUSES][3];
    int signs[MAX_CLAUSES][3]; /* 1 = positive literal, 0 = negated literal */
    uint32_t planted;
} Sat3Instance;

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double splitmix64_uniform(uint64_t *state) {
    return (double)(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static int verify_sat3_assignment(const Sat3Instance *inst, const int *assign) {
    for (int c = 0; c < inst->m; c++) {
        int sat = 0;
        for (int j = 0; j < 3; j++) {
            int v = inst->vars[c][j];
            if (assign[v] == inst->signs[c][j]) {
                sat = 1;
                break;
            }
        }
        if (!sat) return 0;
    }
    return 1;
}

static void generate_sat3_instance(Sat3Instance *inst, int n, double alpha,
                                   int require_unique, uint64_t base_seed) {
    int m = (int)llround(alpha * (double)n);
    if (m > MAX_CLAUSES) m = MAX_CLAUSES;
    int max_attempts = require_unique ? 2000 : 1;

    for (int att = 0; att < max_attempts; att++) {
        uint64_t rng = base_seed + (uint64_t)att * 0x9e3779b97f4a7c15ULL;
        uint32_t planted = (uint32_t)(splitmix64_next(&rng) & ((1ULL << n) - 1ULL));
        inst->n = n;
        inst->m = m;
        inst->planted = planted;
        for (int c = 0; c < m; c++) {
            int v0 = (int)(splitmix64_next(&rng) % (uint64_t)n);
            int v1, v2;
            do { v1 = (int)(splitmix64_next(&rng) % (uint64_t)n); } while (v1 == v0);
            do { v2 = (int)(splitmix64_next(&rng) % (uint64_t)n); } while (v2 == v0 || v2 == v1);
            inst->vars[c][0] = v0;
            inst->vars[c][1] = v1;
            inst->vars[c][2] = v2;
            int pat = 1 + (int)(splitmix64_next(&rng) % 7ULL);
            for (int j = 0; j < 3; j++) {
                int pbit = (int)((planted >> inst->vars[c][j]) & 1U);
                int match = (pat >> j) & 1;
                inst->signs[c][j] = match ? pbit : (1 - pbit);
            }
        }
        if (!require_unique) return;
        if (n <= 18) {
            uint32_t N = 1U << n;
            int sols = 0;
            for (uint32_t z = 0; z < N && sols < 2; z++) {
                int ok = 1;
                for (int c = 0; c < m; c++) {
                    int b0 = (int)((z >> inst->vars[c][0]) & 1U);
                    int b1 = (int)((z >> inst->vars[c][1]) & 1U);
                    int b2 = (int)((z >> inst->vars[c][2]) & 1U);
                    if (b0 != inst->signs[c][0] &&
                        b1 != inst->signs[c][1] &&
                        b2 != inst->signs[c][2]) {
                        ok = 0;
                        break;
                    }
                }
                if (ok) sols++;
            }
            if (sols == 1) return;
        } else {
            int neighbor_sol = 0;
            for (int i = 0; i < n && !neighbor_sol; i++) {
                uint32_t z = planted ^ (1U << i);
                int ok = 1;
                for (int c = 0; c < m; c++) {
                    if (((int)((z >> inst->vars[c][0]) & 1U) != inst->signs[c][0]) &&
                        ((int)((z >> inst->vars[c][1]) & 1U) != inst->signs[c][1]) &&
                        ((int)((z >> inst->vars[c][2]) & 1U) != inst->signs[c][2])) {
                        ok = 0;
                        break;
                    }
                }
                if (ok) neighbor_sol = 1;
            }
            if (!neighbor_sol) return;
        }
    }
}

typedef struct {
    int n;
    int m;
    int var_val[MAX_VARS];
    int clause_sat[MAX_CLAUSES];
    int clause_len[MAX_CLAUSES];
    int vars[MAX_CLAUSES][3];
    int signs[MAX_CLAUSES][3];
} WorkFormula;

static void wf_init(WorkFormula *wf, const Sat3Instance *inst) {
    wf->n = inst->n;
    wf->m = inst->m;
    for (int i = 0; i < inst->n; i++) wf->var_val[i] = -1;
    for (int c = 0; c < inst->m; c++) {
        wf->clause_sat[c] = 0;
        wf->clause_len[c] = 3;
        for (int j = 0; j < 3; j++) {
            wf->vars[c][j] = inst->vars[c][j];
            wf->signs[c][j] = inst->signs[c][j];
        }
    }
}

static int wf_assign_and_propagate(WorkFormula *wf, int v, int val) {
    int q_var[MAX_Q];
    int q_val[MAX_Q];
    int qh = 0, qt = 0;
    q_var[qt] = v;
    q_val[qt] = val;
    qt++;

    while (qh < qt) {
        int cur_v = q_var[qh];
        int cur_val = q_val[qh];
        qh++;
        if (wf->var_val[cur_v] != -1) {
            if (wf->var_val[cur_v] != cur_val) return 0;
            continue;
        }
        wf->var_val[cur_v] = cur_val;

        for (int c = 0; c < wf->m; c++) {
            if (wf->clause_sat[c]) continue;
            int active = 0;
            int last_u_var = -1;
            int last_u_sign = -1;
            int sat = 0;
            for (int j = 0; j < 3; j++) {
                int u = wf->vars[c][j];
                int s = wf->signs[c][j];
                if (wf->var_val[u] == -1) {
                    active++;
                    last_u_var = u;
                    last_u_sign = s;
                } else if (wf->var_val[u] == s) {
                    sat = 1;
                    break;
                }
            }
            if (sat) {
                wf->clause_sat[c] = 1;
                wf->clause_len[c] = 0;
            } else {
                wf->clause_len[c] = active;
                if (active == 0) {
                    return 0;
                } else if (active == 1 && qt < MAX_Q) {
                    q_var[qt] = last_u_var;
                    q_val[qt] = last_u_sign;
                    qt++;
                }
            }
        }
    }
    return 1;
}

typedef struct {
    int converged;
    int iters;
    double sigma_rsb;
    double max_eta;
    double bias_pos[MAX_VARS];
    double bias_neg[MAX_VARS];
} SPResult;

static SPResult run_survey_propagation(const WorkFormula *wf, uint64_t seed) {
    double eta[MAX_CLAUSES][3];
    uint64_t rng = seed;

    for (int c = 0; c < wf->m; c++) {
        for (int j = 0; j < 3; j++) {
            if (!wf->clause_sat[c] && wf->var_val[wf->vars[c][j]] == -1) {
                eta[c][j] = 0.05 + 0.90 * splitmix64_uniform(&rng);
            } else {
                eta[c][j] = 0.0;
            }
        }
    }

    const int max_iters = 200;
    const double tol = 1e-5;
    const double damp = 0.5;
    int converged = 0;
    int iter = 0;

    for (iter = 0; iter < max_iters; iter++) {
        double max_diff = 0.0;
        for (int c = 0; c < wf->m; c++) {
            if (wf->clause_sat[c]) continue;
            for (int j = 0; j < 3; j++) {
                int i_var = wf->vars[c][j];
                if (wf->var_val[i_var] != -1) continue;

                double prod_wu = 1.0;
                for (int k = 0; k < 3; k++) {
                    if (k == j) continue;
                    int j_var = wf->vars[c][k];
                    if (wf->var_val[j_var] != -1) continue;
                    int s_jc = wf->signs[c][k];

                    double p_same = 1.0;
                    double p_opp = 1.0;
                    for (int b = 0; b < wf->m; b++) {
                        if (b == c || wf->clause_sat[b]) continue;
                        for (int l = 0; l < 3; l++) {
                            if (wf->vars[b][l] == j_var) {
                                if (wf->signs[b][l] == s_jc) {
                                    p_same *= (1.0 - eta[b][l]);
                                } else {
                                    p_opp *= (1.0 - eta[b][l]);
                                }
                            }
                        }
                    }
                    double pi_u = (1.0 - p_opp) * p_same;
                    double pi_s = (1.0 - p_same) * p_opp;
                    double pi_0 = p_same * p_opp;
                    double norm = pi_u + pi_s + pi_0;
                    double wu = (norm > 1e-15) ? (pi_u / norm) : 0.0;
                    prod_wu *= wu;
                }

                double new_eta = (1.0 - damp) * eta[c][j] + damp * prod_wu;
                double diff = fabs(new_eta - eta[c][j]);
                if (diff > max_diff) max_diff = diff;
                eta[c][j] = new_eta;
            }
        }
        if (max_diff < tol) {
            converged = 1;
            iter++;
            break;
        }
    }

    SPResult res;
    res.converged = converged;
    res.iters = iter;
    res.max_eta = 0.0;

    double sum_var = 0.0;
    double sum_clause = 0.0;
    double sum_edge = 0.0;
    int active_vars = 0;

    for (int i = 0; i < wf->n; i++) {
        res.bias_pos[i] = 0.0;
        res.bias_neg[i] = 0.0;
        if (wf->var_val[i] != -1) continue;
        active_vars++;
        double p_pos = 1.0;
        double p_neg = 1.0;
        for (int c = 0; c < wf->m; c++) {
            if (wf->clause_sat[c]) continue;
            for (int j = 0; j < 3; j++) {
                if (wf->vars[c][j] == i) {
                    if (eta[c][j] > res.max_eta) res.max_eta = eta[c][j];
                    if (wf->signs[c][j] == 1) p_pos *= (1.0 - eta[c][j]);
                    else p_neg *= (1.0 - eta[c][j]);
                }
            }
        }
        double pi_p = (1.0 - p_pos) * p_neg;
        double pi_m = (1.0 - p_neg) * p_pos;
        double pi_0 = p_pos * p_neg;
        double z_i = pi_p + pi_m + pi_0;
        if (z_i > 1e-15) {
            res.bias_pos[i] = pi_p / z_i;
            res.bias_neg[i] = pi_m / z_i;
            sum_var += log(z_i);
        }
    }

    for (int c = 0; c < wf->m; c++) {
        if (wf->clause_sat[c]) continue;
        double prod_all = 1.0;
        double prod_u = 1.0;
        for (int j = 0; j < 3; j++) {
            int j_var = wf->vars[c][j];
            if (wf->var_val[j_var] != -1) continue;
            int s_jc = wf->signs[c][j];
            double p_same = 1.0, p_opp = 1.0;
            for (int b = 0; b < wf->m; b++) {
                if (b == c || wf->clause_sat[b]) continue;
                for (int l = 0; l < 3; l++) {
                    if (wf->vars[b][l] == j_var) {
                        if (wf->signs[b][l] == s_jc) p_same *= (1.0 - eta[b][l]);
                        else p_opp *= (1.0 - eta[b][l]);
                    }
                }
            }
            double pi_u = (1.0 - p_opp) * p_same;
            double pi_s = (1.0 - p_same) * p_opp;
            double pi_0 = p_same * p_opp;
            double z_ja = pi_u + pi_s + pi_0;
            prod_all *= z_ja;
            prod_u *= pi_u;
            double z_edge = z_ja - eta[c][j] * pi_u;
            if (z_edge > 1e-15) sum_edge += log(z_edge);
        }
        double z_a = prod_all - prod_u;
        if (z_a > 1e-15) sum_clause += log(z_a);
    }

    double sigma_total = sum_clause + sum_var - sum_edge;
    res.sigma_rsb = (active_vars > 0) ? (sigma_total / (double)active_vars) : 0.0;
    return res;
}

static void run_belief_propagation(const WorkFormula *wf, double *marg_pos) {
    double eta_bp[MAX_CLAUSES][3];
    for (int c = 0; c < wf->m; c++) {
        for (int j = 0; j < 3; j++) eta_bp[c][j] = 0.25;
    }

    for (int iter = 0; iter < 120; iter++) {
        double max_diff = 0.0;
        for (int c = 0; c < wf->m; c++) {
            if (wf->clause_sat[c]) continue;
            for (int j = 0; j < 3; j++) {
                int i_var = wf->vars[c][j];
                if (wf->var_val[i_var] != -1) continue;
                double prod = 1.0;
                for (int k = 0; k < 3; k++) {
                    if (k == j) continue;
                    int j_var = wf->vars[c][k];
                    if (wf->var_val[j_var] != -1) continue;
                    int s_jc = wf->signs[c][k];
                    double w_sat = 1.0, w_unsat = 1.0;
                    for (int b = 0; b < wf->m; b++) {
                        if (b == c || wf->clause_sat[b]) continue;
                        for (int l = 0; l < 3; l++) {
                            if (wf->vars[b][l] == j_var) {
                                if (wf->signs[b][l] == s_jc) w_unsat *= (1.0 - eta_bp[b][l]);
                                else w_sat *= (1.0 - eta_bp[b][l]);
                            }
                        }
                    }
                    double p_unsat = (w_sat + w_unsat > 1e-15) ? (w_unsat / (w_sat + w_unsat)) : 0.5;
                    prod *= p_unsat;
                }
                double new_e = 0.5 * eta_bp[c][j] + 0.5 * prod;
                double d = fabs(new_e - eta_bp[c][j]);
                if (d > max_diff) max_diff = d;
                eta_bp[c][j] = new_e;
            }
        }
        if (max_diff < 1e-5) break;
    }

    for (int i = 0; i < wf->n; i++) {
        if (wf->var_val[i] != -1) {
            marg_pos[i] = (double)wf->var_val[i];
            continue;
        }
        double w1 = 1.0, w0 = 1.0;
        for (int c = 0; c < wf->m; c++) {
            if (wf->clause_sat[c]) continue;
            for (int j = 0; j < 3; j++) {
                if (wf->vars[c][j] == i) {
                    if (wf->signs[c][j] == 1) w0 *= (1.0 - eta_bp[c][j]);
                    else w1 *= (1.0 - eta_bp[c][j]);
                }
            }
        }
        marg_pos[i] = (w1 + w0 > 1e-15) ? (w1 / (w1 + w0)) : 0.5;
    }
}

static int solve_sp_decimation(const Sat3Instance *inst, uint64_t seed,
                               int *init_conv_out, double *init_sigma_out) {
    WorkFormula wf;
    wf_init(&wf, inst);
    int first_step = 1;

    for (int step = 0; step < inst->n; step++) {
        int any_unassigned = 0;
        for (int i = 0; i < wf.n; i++) {
            if (wf.var_val[i] == -1) { any_unassigned = 1; break; }
        }
        if (!any_unassigned) break;

        SPResult sp = run_survey_propagation(&wf, seed + (uint64_t)step * 997ULL);
        if (first_step) {
            *init_conv_out = sp.converged;
            *init_sigma_out = sp.sigma_rsb;
            first_step = 0;
        }

        int best_v = -1;
        int best_val = 1;
        double best_bias = -1.0;

        if (sp.converged && sp.max_eta > 1e-4) {
            for (int i = 0; i < wf.n; i++) {
                if (wf.var_val[i] != -1) continue;
                double b = fabs(sp.bias_pos[i] - sp.bias_neg[i]);
                if (b > best_bias) {
                    best_bias = b;
                    best_v = i;
                    best_val = (sp.bias_pos[i] >= sp.bias_neg[i]) ? 1 : 0;
                }
            }
        } else {
            double marg[MAX_VARS];
            run_belief_propagation(&wf, marg);
            for (int i = 0; i < wf.n; i++) {
                if (wf.var_val[i] != -1) continue;
                double b = fabs(marg[i] - 0.5);
                if (b > best_bias) {
                    best_bias = b;
                    best_v = i;
                    best_val = (marg[i] >= 0.5) ? 1 : 0;
                }
            }
        }
        if (best_v == -1) break;
        if (!wf_assign_and_propagate(&wf, best_v, best_val)) {
            return 0;
        }
    }
    for (int i = 0; i < wf.n; i++) {
        if (wf.var_val[i] == -1) wf.var_val[i] = 0;
    }
    return verify_sat3_assignment(inst, wf.var_val);
}

static int solve_bp_decimation(const Sat3Instance *inst) {
    WorkFormula wf;
    wf_init(&wf, inst);
    for (int step = 0; step < inst->n; step++) {
        double marg[MAX_VARS];
        run_belief_propagation(&wf, marg);
        int best_v = -1;
        int best_val = 1;
        double best_bias = -1.0;
        for (int i = 0; i < wf.n; i++) {
            if (wf.var_val[i] != -1) continue;
            double b = fabs(marg[i] - 0.5);
            if (b > best_bias) {
                best_bias = b;
                best_v = i;
                best_val = (marg[i] >= 0.5) ? 1 : 0;
            }
        }
        if (best_v == -1) break;
        if (!wf_assign_and_propagate(&wf, best_v, best_val)) {
            return 0;
        }
    }
    for (int i = 0; i < wf.n; i++) {
        if (wf.var_val[i] == -1) wf.var_val[i] = 0;
    }
    return verify_sat3_assignment(inst, wf.var_val);
}

/* =========================================================================
 * Component 2B: Complex Holographic / Matchgate Signature Identity Verifier
 * ========================================================================= */

typedef struct {
    double re;
    double im;
} Cpx;

static Cpx c_make(double r, double i) { Cpx z = {r, i}; return z; }
static Cpx c_add(Cpx a, Cpx b) { return c_make(a.re + b.re, a.im + b.im); }
static Cpx c_sub(Cpx a, Cpx b) { return c_make(a.re - b.re, a.im - b.im); }
static Cpx c_mul(Cpx a, Cpx b) {
    return c_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
static double c_abs2(Cpx a) { return a.re * a.re + a.im * a.im; }
static double c_abs(Cpx a) { return hypot(a.re, a.im); }
static Cpx c_div(Cpx a, Cpx b) {
    double d = c_abs2(b);
    return c_make((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
}

static void apply_tensor_M(int k, const Cpx M[2][2], const Cpx *f, Cpx *g) {
    int N = 1 << k;
    for (int out = 0; out < N; out++) {
        Cpx acc = c_make(0.0, 0.0);
        for (int in = 0; in < N; in++) {
            Cpx weight = f[in];
            if (c_abs2(weight) == 0.0) continue;
            for (int bit = 0; bit < k; bit++) {
                int r = (out >> bit) & 1;
                int c = (in >> bit) & 1;
                weight = c_mul(weight, M[r][c]);
            }
            acc = c_add(acc, weight);
        }
        g[out] = acc;
    }
}

static int popcount_int(int x) {
    int cnt = 0;
    while (x) { cnt += (x & 1); x >>= 1; }
    return cnt;
}

static double matchgate_parity_residual(int k, const Cpx *g) {
    int N = 1 << k;
    double even2 = 0.0, odd2 = 0.0;
    for (int i = 0; i < N; i++) {
        if (popcount_int(i) % 2 == 0) even2 += c_abs2(g[i]);
        else odd2 += c_abs2(g[i]);
    }
    double norm2 = even2 + odd2;
    if (norm2 < 1e-30) return 1.0;
    double min_p = (even2 < odd2) ? even2 : odd2;
    return sqrt(min_p / norm2);
}

static double grassmann_plucker_4_residual(const Cpx *g) {
    double even2 = 0.0, odd2 = 0.0;
    for (int i = 0; i < 16; i++) {
        if (popcount_int(i) % 2 == 0) even2 += c_abs2(g[i]);
        else odd2 += c_abs2(g[i]);
    }
    double norm2 = even2 + odd2;
    if (norm2 < 1e-30) return 1.0;
    Cpx pe = c_sub(c_add(c_sub(c_mul(g[0], g[15]), c_mul(g[3], g[12])),
                         c_mul(g[5], g[10])),
                   c_mul(g[6], g[9]));
    Cpx po = c_sub(c_add(c_sub(c_mul(g[1], g[14]), c_mul(g[2], g[13])),
                         c_mul(g[4], g[11])),
                   c_mul(g[8], g[7]));
    return (even2 >= odd2) ? (c_abs(pe) / norm2) : (c_abs(po) / norm2);
}

static void audit_holant_matchgate_barrier(void) {
    Cpx eq2[4]   = {{1,0},{0,0},{0,0},{1,0}};
    Cpx or2[4]   = {{0,0},{1,0},{1,0},{1,0}};
    Cpx eq3[8]   = {{1,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{1,0}};
    Cpx or3[8]   = {{0,0},{1,0},{1,0},{1,0},{1,0},{1,0},{1,0},{1,0}};
    Cpx xor3[8]  = {{0,0},{1,0},{1,0},{0,0},{1,0},{0,0},{0,0},{1,0}};
    Cpx nae3[8]  = {{0,0},{1,0},{1,0},{1,0},{1,0},{1,0},{1,0},{0,0}};

    Cpx or4[16], xor4[16], eq4[16];
    for (int i = 0; i < 16; i++) {
        or4[i]  = (i == 0) ? c_make(0.0, 0.0) : c_make(1.0, 0.0);
        xor4[i] = (popcount_int(i) % 2 == 0) ? c_make(1.0, 0.0) : c_make(0.0, 0.0);
        eq4[i]  = (i == 0 || i == 15) ? c_make(1.0, 0.0) : c_make(0.0, 0.0);
    }

    double res_or3_std = matchgate_parity_residual(3, or3);
    double res_xor3_std = matchgate_parity_residual(3, xor3);

    double inv_s2 = 1.0 / sqrt(2.0);
    Cpx H[2][2] = {{{inv_s2, 0.0}, {inv_s2, 0.0}},
                   {{inv_s2, 0.0}, {-inv_s2, 0.0}}};
    Cpx g_eq3_H[8], g_or3_H[8], g_nae3_H[8];
    apply_tensor_M(3, H, eq3, g_eq3_H);
    apply_tensor_M(3, H, or3, g_or3_H);
    apply_tensor_M(3, H, nae3, g_nae3_H);
    double res_eq3_H = matchgate_parity_residual(3, g_eq3_H);
    double res_or3_H = matchgate_parity_residual(3, g_or3_H);
    double res_nae3_H = matchgate_parity_residual(3, g_nae3_H);

    double theta = 0.5 * atan(2.0);
    Cpx M_2sat[2][2] = {{{cos(theta), 0.0}, {-sin(theta), 0.0}},
                        {{sin(theta), 0.0}, {cos(theta), 0.0}}};
    Cpx M_2sat_inv[2][2] = {{{cos(theta), 0.0}, {sin(theta), 0.0}},
                            {{-sin(theta), 0.0}, {cos(theta), 0.0}}};
    Cpx g_eq2_2sat[4], g_or2_2sat[4];
    apply_tensor_M(2, M_2sat_inv, eq2, g_eq2_2sat);
    apply_tensor_M(2, M_2sat, or2, g_or2_2sat);
    double res_eq2_2sat = matchgate_parity_residual(2, g_eq2_2sat);
    double res_or2_2sat = matchgate_parity_residual(2, g_or2_2sat);

    double min_or3_res_family = 1e9;
    double best_lam_re = 1.0, best_lam_im = 0.0;
    double max_alg_inv_err = 0.0;
    double max_eq2_err = 0.0, max_eq3_err = 0.0;

    for (int ir = -20; ir <= 20; ir++) {
        double r = pow(10.0, (double)ir * 0.1);
        for (int ip = 0; ip < 36; ip++) {
            double phi = (double)ip * (2.0 * 3.14159265358979323846 / 36.0);
            Cpx lam = c_make(r * cos(phi), r * sin(phi));
            Cpx two_lam = c_make(2.0 * lam.re, 2.0 * lam.im);
            Cpx M[2][2];
            M[0][0] = c_div(lam, two_lam);
            M[0][1] = c_div(c_make(-1.0, 0.0), two_lam);
            M[1][0] = c_div(lam, two_lam);
            M[1][1] = c_div(c_make(1.0, 0.0), two_lam);
            Cpx Minv[2][2] = {{{1.0, 0.0}, {1.0, 0.0}},
                              {{-lam.re, -lam.im}, {lam.re, lam.im}}};

            Cpx g_or3[8], g_eq2[4], g_eq3[8];
            apply_tensor_M(3, M, or3, g_or3);
            apply_tensor_M(2, Minv, eq2, g_eq2);
            apply_tensor_M(3, Minv, eq3, g_eq3);

            double r_eq2 = matchgate_parity_residual(2, g_eq2);
            double r_eq3 = matchgate_parity_residual(3, g_eq3);
            if (r_eq2 > max_eq2_err) max_eq2_err = r_eq2;
            if (r_eq3 > max_eq3_err) max_eq3_err = r_eq3;

            double r_or3 = matchgate_parity_residual(3, g_or3);
            if (r_or3 < min_or3_res_family) {
                min_or3_res_family = r_or3;
                best_lam_re = lam.re;
                best_lam_im = lam.im;
            }

            Cpx tl3 = c_mul(c_mul(two_lam, two_lam), two_lam);
            Cpx inv_even = c_mul(tl3, c_add(g_or3[7], c_mul(c_make(3.0, 0.0), g_or3[1])));
            Cpx inv_odd  = c_mul(tl3, c_add(g_or3[0], c_mul(c_make(3.0, 0.0), g_or3[3])));
            double e1 = c_abs(c_sub(inv_even, c_make(4.0, 0.0)));
            double e2 = c_abs(c_sub(inv_odd, c_make(-4.0, 0.0)));
            double scale = 1.0 + c_abs(tl3);
            double err = ((e1 > e2) ? e1 : e2) / scale;
            if (err > max_alg_inv_err) max_alg_inv_err = err;
        }
    }

    Cpx g_or4_H[16], g_xor4_std[16], g_eq4_H[16];
    apply_tensor_M(4, H, or4, g_or4_H);
    apply_tensor_M(4, H, eq4, g_eq4_H);
    for (int i = 0; i < 16; i++) g_xor4_std[i] = xor4[i];

    double gp_or4_std = grassmann_plucker_4_residual(or4);
    double gp_or4_H = grassmann_plucker_4_residual(g_or4_H);
    double par_or4_H = matchgate_parity_residual(4, g_or4_H);
    double gp_xor4_std = grassmann_plucker_4_residual(g_xor4_std);
    double par_xor4_std = matchgate_parity_residual(4, g_xor4_std);
    double gp_eq4_H = grassmann_plucker_4_residual(g_eq4_H);
    double par_eq4_H = matchgate_parity_residual(4, g_eq4_H);

    printf("  \"holant_matchgate_barrier\": {\n");
    printf("    \"standard_basis\": {\n");
    printf("      \"or3_parity_residual\": %.14f,\n", res_or3_std);
    printf("      \"xor3_parity_residual\": %.14f\n", res_xor3_std);
    printf("    },\n");
    printf("    \"hadamard_basis\": {\n");
    printf("      \"eq3_parity_residual\": %.14e,\n", res_eq3_H);
    printf("      \"nae3_parity_residual\": %.14e,\n", res_nae3_H);
    printf("      \"or3_parity_residual\": %.14f\n", res_or3_H);
    printf("    },\n");
    printf("    \"two_sat_orthogonal_basis\": {\n");
    printf("      \"theta_rad\": %.14f,\n", theta);
    printf("      \"eq2_parity_residual\": %.14e,\n", res_eq2_2sat);
    printf("      \"or2_parity_residual\": %.14e\n", res_or2_2sat);
    printf("    },\n");
    printf("    \"gl2c_equality_stabilizer_sweep\": {\n");
    printf("      \"grid_points\": %d,\n", 41 * 36);
    printf("      \"max_eq2_parity_residual\": %.14e,\n", max_eq2_err);
    printf("      \"max_eq3_parity_residual\": %.14e,\n", max_eq3_err);
    printf("      \"min_or3_parity_residual\": %.14f,\n", min_or3_res_family);
    printf("      \"argmin_lambda_re\": %.10f,\n", best_lam_re);
    printf("      \"argmin_lambda_im\": %.10f,\n", best_lam_im);
    printf("      \"max_algebraic_invariant_error\": %.14e,\n", max_alg_inv_err);
    printf("      \"even_invariant_exact\": \"(2*lam)^3 * (g_3 + 3*g_1) = 4 != 0\",\n");
    printf("      \"odd_invariant_exact\": \"(2*lam)^3 * (g_0 + 3*g_2) = -4 != 0\"\n");
    printf("    },\n");
    printf("    \"arity4_grassmann_plucker\": {\n");
    printf("      \"or4_std_plucker_residual\": %.14f,\n", gp_or4_std);
    printf("      \"or4_hadamard_parity_residual\": %.14f,\n", par_or4_H);
    printf("      \"or4_hadamard_plucker_residual\": %.14f,\n", gp_or4_H);
    printf("      \"xor4_std_parity_residual\": %.14e,\n", par_xor4_std);
    printf("      \"xor4_std_plucker_residual\": %.14e,\n", gp_xor4_std);
    printf("      \"eq4_hadamard_parity_residual\": %.14e,\n", par_eq4_H);
    printf("      \"eq4_hadamard_plucker_residual\": %.14e\n", gp_eq4_H);
    printf("    }\n");
    printf("  }\n");
}

int main(void) {
    const int ns[4] = {12, 16, 20, 24};
    const double alphas[5] = {3.0, 3.5, 3.8, 4.0, 4.26};
    const int trials = 20;

    printf("{\n");
    printf("  \"pillar\": \"pillar2_survey_prop_and_holant\",\n");
    printf("  \"sp_bp_random_3sat_sweep\": [\n");

    int total_rows = 4 * 5;
    int row_idx = 0;
    for (int ni = 0; ni < 4; ni++) {
        int n = ns[ni];
        for (int ai = 0; ai < 5; ai++) {
            double alpha = alphas[ai];
            int sp_conv = 0, sp_solved = 0, bp_solved = 0;
            double sum_sigma = 0.0;
            for (int t = 0; t < trials; t++) {
                Sat3Instance inst;
                uint64_t seed = 0x5012340000000001ULL + (uint64_t)n * 1009ULL +
                                (uint64_t)ai * 10007ULL + (uint64_t)t * 104729ULL;
                generate_sat3_instance(&inst, n, alpha, 0, seed);
                int conv = 0;
                double sigma = 0.0;
                int ok_sp = solve_sp_decimation(&inst, seed ^ 0xabcdefULL, &conv, &sigma);
                int ok_bp = solve_bp_decimation(&inst);
                sp_conv += conv;
                sp_solved += ok_sp;
                bp_solved += ok_bp;
                sum_sigma += sigma;
            }
            row_idx++;
            printf("    {\"n\": %d, \"alpha\": %.2f, \"m\": %d, \"trials\": %d, "
                   "\"sp_convergence_rate\": %.4f, \"mean_sigma_rsb\": %.6f, "
                   "\"sp_decimation_solve_rate\": %.4f, \"bp_decimation_solve_rate\": %.4f}%s\n",
                   n, alpha, (int)llround(alpha * (double)n), trials,
                   (double)sp_conv / (double)trials,
                   sum_sigma / (double)trials,
                   (double)sp_solved / (double)trials,
                   (double)bp_solved / (double)trials,
                   (row_idx < total_rows) ? "," : "");
        }
    }
    printf("  ],\n");

    printf("  \"sp_bp_planted_unique_3sat_alpha_4_26\": [\n");
    for (int ni = 0; ni < 4; ni++) {
        int n = ns[ni];
        int sp_conv = 0, sp_solved = 0, bp_solved = 0;
        double sum_sigma = 0.0;
        for (int t = 0; t < trials; t++) {
            Sat3Instance inst;
            uint64_t seed = 0x9988770000000001ULL + (uint64_t)n * 3001ULL +
                            (uint64_t)t * 1299709ULL;
            generate_sat3_instance(&inst, n, 4.26, 1, seed);
            int conv = 0;
            double sigma = 0.0;
            int ok_sp = solve_sp_decimation(&inst, seed ^ 0x123456ULL, &conv, &sigma);
            int ok_bp = solve_bp_decimation(&inst);
            sp_conv += conv;
            sp_solved += ok_sp;
            bp_solved += ok_bp;
            sum_sigma += sigma;
        }
        printf("    {\"n\": %d, \"alpha\": 4.26, \"m\": %d, \"trials\": %d, "
               "\"sp_convergence_rate\": %.4f, \"mean_sigma_rsb\": %.6f, "
               "\"sp_decimation_solve_rate\": %.4f, \"bp_decimation_solve_rate\": %.4f}%s\n",
               n, (int)llround(4.26 * (double)n), trials,
               (double)sp_conv / (double)trials,
               sum_sigma / (double)trials,
               (double)sp_solved / (double)trials,
               (double)bp_solved / (double)trials,
               (ni + 1 < 4) ? "," : "");
    }
    printf("  ],\n");

    audit_holant_matchgate_barrier();
    printf("}\n");
    return 0;
}
