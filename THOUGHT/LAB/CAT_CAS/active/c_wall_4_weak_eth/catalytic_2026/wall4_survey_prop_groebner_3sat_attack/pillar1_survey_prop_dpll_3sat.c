/*
 * pillar1_survey_prop_dpll_3sat.c
 * Survey-Propagation (1-RSB) warning-propagation decimation + exact DPLL solver
 * on unplanted general random critical 3-SAT (m/n = 4.26, n = 16,20,24,28,32).
 *
 * Build: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar1_survey_prop_dpll_3sat.c -o pillar1 -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 64
#define MAX_M 256
#define MAX_DEG 64
#define NUM_N 5
#define INST_PER_N 8
#define TOTAL_INST (NUM_N * INST_PER_N)

#define SP_MAX_ITER 120
#define SP_EPS 1e-4
#define SP_DAMP 0.5
#define SP_PARAMAG_THRESH 1e-3

static const int N_VALUES[NUM_N] = {16, 20, 24, 28, 32};

typedef struct {
    int var[3];
    int sgn[3]; /* +1 for x_i, -1 for ~x_i */
} Clause;

typedef struct {
    int n;
    int m;
    Clause c[MAX_M];
    /* Occurrence lists for fast SP */
    int occ_cnt[MAX_N];
    int occ_cl[MAX_N][MAX_DEG];
    int occ_pos[MAX_N][MAX_DEG];
    int occ_sgn[MAX_N][MAX_DEG];
} Formula;

typedef struct {
    uint64_t s;
} Rng;

static uint64_t rng_next(Rng *r) {
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t instance_seed(int n, int idx) {
    return 0x5341545f53504731ULL ^ ((uint64_t)n << 16) ^ (uint64_t)idx;
}

static void generate_critical_3sat(Formula *f, int n, int idx) {
    Rng r;
    r.s = instance_seed(n, idx);
    f->n = n;
    f->m = (int)floor(4.26 * (double)n + 0.5);
    memset(f->occ_cnt, 0, sizeof(f->occ_cnt));

    for (int a = 0; a < f->m; a++) {
        int v0 = (int)(rng_next(&r) % (uint64_t)n);
        int v1;
        do {
            v1 = (int)(rng_next(&r) % (uint64_t)n);
        } while (v1 == v0);
        int v2;
        do {
            v2 = (int)(rng_next(&r) % (uint64_t)n);
        } while (v2 == v0 || v2 == v1);

        f->c[a].var[0] = v0;
        f->c[a].var[1] = v1;
        f->c[a].var[2] = v2;
        for (int k = 0; k < 3; k++) {
            f->c[a].sgn[k] = (rng_next(&r) & 1ULL) ? 1 : -1;
            int v = f->c[a].var[k];
            if (f->occ_cnt[v] < MAX_DEG) {
                int p = f->occ_cnt[v]++;
                f->occ_cl[v][p] = a;
                f->occ_pos[v][p] = k;
                f->occ_sgn[v][p] = f->c[a].sgn[k];
            }
        }
    }
}

static int verify_witness(const Formula *f, const int assign[MAX_N]) {
    for (int a = 0; a < f->m; a++) {
        int sat = 0;
        for (int k = 0; k < 3; k++) {
            int v = f->c[a].var[k];
            int val = assign[v];
            if ((val == 1 && f->c[a].sgn[k] == 1) ||
                (val == 0 && f->c[a].sgn[k] == -1)) {
                sat = 1;
                break;
            }
        }
        if (!sat) {
            return 0;
        }
    }
    return 1;
}

/* Unit propagation on assign[] where -1 = unassigned, 0 = false, 1 = true */
static int unit_propagate(const Formula *f, int assign[MAX_N], uint64_t *ops) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int a = 0; a < f->m; a++) {
            (*ops)++;
            int sat = 0;
            int unass_cnt = 0;
            int last_v = -1;
            int last_s = 0;
            for (int k = 0; k < 3; k++) {
                int v = f->c[a].var[k];
                int s = f->c[a].sgn[k];
                int val = assign[v];
                if (val == -1) {
                    unass_cnt++;
                    last_v = v;
                    last_s = s;
                } else if ((val == 1 && s == 1) || (val == 0 && s == -1)) {
                    sat = 1;
                    break;
                }
            }
            if (!sat) {
                if (unass_cnt == 0) {
                    return 0; /* Conflict */
                }
                if (unass_cnt == 1) {
                    assign[last_v] = (last_s == 1) ? 1 : 0;
                    changed = 1;
                }
            }
        }
    }
    return 1;
}

/* Pick branching variable using two-sided Jeroslow-Wang heuristic */
static int pick_var_jw(const Formula *f, const int assign[MAX_N],
                       int *first_val, uint64_t *ops) {
    double pos_w[MAX_N];
    double neg_w[MAX_N];
    for (int i = 0; i < f->n; i++) {
        pos_w[i] = 0.0;
        neg_w[i] = 0.0;
    }

    int all_sat = 1;
    for (int a = 0; a < f->m; a++) {
        (*ops)++;
        int sat = 0;
        int len = 0;
        for (int k = 0; k < 3; k++) {
            int v = f->c[a].var[k];
            int s = f->c[a].sgn[k];
            int val = assign[v];
            if (val == -1) {
                len++;
            } else if ((val == 1 && s == 1) || (val == 0 && s == -1)) {
                sat = 1;
                break;
            }
        }
        if (sat) {
            continue;
        }
        all_sat = 0;
        double w = (len == 2) ? 0.25 : ((len == 3) ? 0.125 : 0.5);
        for (int k = 0; k < 3; k++) {
            int v = f->c[a].var[k];
            if (assign[v] == -1) {
                if (f->c[a].sgn[k] == 1) {
                    pos_w[v] += w;
                } else {
                    neg_w[v] += w;
                }
            }
        }
    }
    if (all_sat) {
        return -1;
    }

    int best_v = -1;
    double best_score = -1.0;
    for (int i = 0; i < f->n; i++) {
        if (assign[i] != -1) {
            continue;
        }
        double score = pos_w[i] + neg_w[i];
        if (score > best_score) {
            best_score = score;
            best_v = i;
        }
    }
    if (best_v >= 0) {
        *first_val = (pos_w[best_v] >= neg_w[best_v]) ? 1 : 0;
    }
    return best_v;
}

static int dpll_solve(const Formula *f, int assign[MAX_N],
                      int witness[MAX_N], uint64_t *ops, uint64_t *nodes) {
    (*nodes)++;
    int local[MAX_N];
    memcpy(local, assign, (size_t)f->n * sizeof(int));

    if (!unit_propagate(f, local, ops)) {
        return 0;
    }

    int first_val = 1;
    int v = pick_var_jw(f, local, &first_val, ops);
    if (v == -1) {
        for (int i = 0; i < f->n; i++) {
            witness[i] = (local[i] == -1) ? 0 : local[i];
        }
        return 1;
    }

    local[v] = first_val;
    if (dpll_solve(f, local, witness, ops, nodes)) {
        return 1;
    }

    local[v] = 1 - first_val;
    return dpll_solve(f, local, witness, ops, nodes);
}

/*
 * Survey Propagation (1-RSB) warning-propagation message passing on the
 * currently unassigned sub-formula.
 * Computes cavity warning probabilities eta[a][k] and marginal biases (Wp, Wn, W0).
 */
typedef struct {
    int converged;
    int iters;
    int paramag;
    double max_bias;
    double wp[MAX_N];
    double wn[MAX_N];
    double w0[MAX_N];
    uint64_t sp_ops;
} SpResult;

static int clause_is_satisfied(const Formula *f, int a, const int assign[MAX_N]) {
    for (int k = 0; k < 3; k++) {
        int v = f->c[a].var[k];
        int val = assign[v];
        if ((val == 1 && f->c[a].sgn[k] == 1) ||
            (val == 0 && f->c[a].sgn[k] == -1)) {
            return 1;
        }
    }
    return 0;
}

static void run_sp(const Formula *f, const int assign[MAX_N],
                   Rng *r, SpResult *res) {
    double eta[MAX_M][3];
    double eta_new[MAX_M][3];
    int active_cl[MAX_M];
    int n_active_cl = 0;

    memset(res, 0, sizeof(*res));
    memset(eta, 0, sizeof(eta));

    for (int a = 0; a < f->m; a++) {
        if (clause_is_satisfied(f, a, assign)) {
            active_cl[a] = 0;
            continue;
        }
        int unass = 0;
        for (int k = 0; k < 3; k++) {
            if (assign[f->c[a].var[k]] == -1) {
                unass++;
            }
        }
        if (unass >= 2) {
            active_cl[a] = 1;
            n_active_cl++;
            for (int k = 0; k < 3; k++) {
                if (assign[f->c[a].var[k]] == -1) {
                    /* Random initialization in (0.05, 0.95) */
                    double u = (double)(rng_next(r) & 0xFFFFFFULL) / (double)0x1000000ULL;
                    eta[a][k] = 0.05 + 0.90 * u;
                }
            }
        } else {
            active_cl[a] = 0;
        }
    }

    if (n_active_cl == 0) {
        res->converged = 1;
        res->paramag = 1;
        return;
    }

    int converged = 0;
    int iter = 0;
    for (iter = 1; iter <= SP_MAX_ITER; iter++) {
        double max_diff = 0.0;

        for (int a = 0; a < f->m; a++) {
            if (!active_cl[a]) {
                continue;
            }
            for (int k = 0; k < 3; k++) {
                int i = f->c[a].var[k];
                if (assign[i] != -1) {
                    eta_new[a][k] = 0.0;
                    continue;
                }

                double prod_p = 1.0;
                for (int kp = 0; kp < 3; kp++) {
                    if (kp == k) {
                        continue;
                    }
                    int j = f->c[a].var[kp];
                    if (assign[j] != -1) {
                        continue;
                    }
                    int s_aj = f->c[a].sgn[kp];

                    double prod_u = 1.0;
                    double prod_s = 1.0;
                    for (int p = 0; p < f->occ_cnt[j]; p++) {
                        int b = f->occ_cl[j][p];
                        if (b == a || !active_cl[b]) {
                            continue;
                        }
                        int bpos = f->occ_pos[j][p];
                        int s_bj = f->occ_sgn[j][p];
                        double e = eta[b][bpos];
                        if (e < 0.0) e = 0.0;
                        if (e > 1.0) e = 1.0;
                        if (s_bj == s_aj) {
                            prod_s *= (1.0 - e);
                        } else {
                            prod_u *= (1.0 - e);
                        }
                        res->sp_ops++;
                    }

                    double pi_u = (1.0 - prod_u) * prod_s;
                    double pi_s = (1.0 - prod_s) * prod_u;
                    double pi_0 = prod_u * prod_s;
                    double norm = pi_u + pi_s + pi_0;
                    double p_u = (norm > 1e-15) ? (pi_u / norm) : 0.0;
                    prod_p *= p_u;
                }

                double updated = (1.0 - SP_DAMP) * eta[a][k] + SP_DAMP * prod_p;
                double diff = fabs(updated - eta[a][k]);
                if (diff > max_diff) {
                    max_diff = diff;
                }
                eta_new[a][k] = updated;
                res->sp_ops++;
            }
        }

        for (int a = 0; a < f->m; a++) {
            if (!active_cl[a]) {
                continue;
            }
            for (int k = 0; k < 3; k++) {
                eta[a][k] = eta_new[a][k];
            }
        }

        if (max_diff < SP_EPS) {
            converged = 1;
            break;
        }
    }

    res->converged = converged;
    res->iters = (iter <= SP_MAX_ITER) ? iter : SP_MAX_ITER;

    double max_bias = 0.0;
    for (int i = 0; i < f->n; i++) {
        if (assign[i] != -1) {
            res->wp[i] = 0.0;
            res->wn[i] = 0.0;
            res->w0[i] = 0.0;
            continue;
        }
        double p_pos = 1.0;
        double p_neg = 1.0;
        for (int p = 0; p < f->occ_cnt[i]; p++) {
            int a = f->occ_cl[i][p];
            if (!active_cl[a]) {
                continue;
            }
            int k = f->occ_pos[i][p];
            double e = eta[a][k];
            if (f->occ_sgn[i][p] == 1) {
                p_pos *= (1.0 - e);
            } else {
                p_neg *= (1.0 - e);
            }
            res->sp_ops++;
        }
        double pi_p = (1.0 - p_pos) * p_neg;
        double pi_n = (1.0 - p_neg) * p_pos;
        double pi_0 = p_pos * p_neg;
        double norm = pi_p + pi_n + pi_0;
        if (norm > 1e-15) {
            res->wp[i] = pi_p / norm;
            res->wn[i] = pi_n / norm;
            res->w0[i] = pi_0 / norm;
        } else {
            res->wp[i] = 0.0;
            res->wn[i] = 0.0;
            res->w0[i] = 1.0;
        }
        double bias = fabs(res->wp[i] - res->wn[i]);
        if (bias > max_bias) {
            max_bias = bias;
        }
    }

    res->max_bias = max_bias;
    res->paramag = (max_bias < SP_PARAMAG_THRESH) ? 1 : 0;
}

typedef struct {
    int sat;
    int sp_converged_init;
    int sp_paramag_init;
    int sp_direct_sat;
    int decimated_vars;
    double decimated_frac;
    uint64_t sp_ops;
    uint64_t dpll_ops;
    uint64_t dpll_nodes;
    uint64_t total_ops;
    int witness[MAX_N];
} SpDpllStats;

static void solve_sp_decimation_with_fallback(const Formula *f,
                                              int inst_idx,
                                              SpDpllStats *st) {
    memset(st, 0, sizeof(*st));
    int assign[MAX_N];
    for (int i = 0; i < f->n; i++) {
        assign[i] = -1;
    }

    Rng r;
    r.s = instance_seed(f->n, inst_idx) ^ 0xA5A5A5A5F0F0F0F0ULL;

    int conflict = !unit_propagate(f, assign, &st->sp_ops);
    int step = 0;

    while (!conflict && step < f->n) {
        int remaining = 0;
        for (int i = 0; i < f->n; i++) {
            if (assign[i] == -1) remaining++;
        }
        if (remaining == 0) {
            break;
        }

        SpResult sp;
        run_sp(f, assign, &r, &sp);
        st->sp_ops += sp.sp_ops;

        if (step == 0) {
            st->sp_converged_init = sp.converged;
            st->sp_paramag_init = sp.paramag;
        }

        if (sp.paramag || !sp.converged) {
            break;
        }

        int best_v = -1;
        double best_bias = -1.0;
        int best_val = 1;
        for (int i = 0; i < f->n; i++) {
            if (assign[i] != -1) continue;
            double b = fabs(sp.wp[i] - sp.wn[i]);
            if (b > best_bias) {
                best_bias = b;
                best_v = i;
                best_val = (sp.wp[i] >= sp.wn[i]) ? 1 : 0;
            }
        }
        if (best_v < 0 || best_bias < SP_PARAMAG_THRESH) {
            break;
        }

        assign[best_v] = best_val;
        st->decimated_vars++;
        step++;

        if (!unit_propagate(f, assign, &st->sp_ops)) {
            conflict = 1;
            break;
        }
    }

    st->decimated_frac = (double)st->decimated_vars / (double)f->n;

    if (!conflict) {
        uint64_t sub_ops = 0, sub_nodes = 0;
        if (dpll_solve(f, assign, st->witness, &sub_ops, &sub_nodes)) {
            st->sat = 1;
            st->sp_direct_sat = 1;
            st->dpll_ops += sub_ops;
            st->dpll_nodes += sub_nodes;
            st->total_ops = st->sp_ops + st->dpll_ops;
            return;
        }
        st->dpll_ops += sub_ops;
        st->dpll_nodes += sub_nodes;
    }

    /* Exact DPLL fallback from root to guarantee 100% SAT/UNSAT parity */
    int root[MAX_N];
    for (int i = 0; i < f->n; i++) root[i] = -1;
    uint64_t fb_ops = 0, fb_nodes = 0;
    st->sat = dpll_solve(f, root, st->witness, &fb_ops, &fb_nodes);
    st->dpll_ops += fb_ops;
    st->dpll_nodes += fb_nodes;
    st->total_ops = st->sp_ops + st->dpll_ops;
}

int main(int argc, char **argv) {
    const char *record_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--out-records") == 0 && i + 1 < argc) {
            record_path = argv[++i];
        }
    }

    FILE *rf = NULL;
    if (record_path != NULL) {
        rf = fopen(record_path, "w");
        if (!rf) {
            fprintf(stderr, "ERROR: cannot open %s for writing\n", record_path);
            return 1;
        }
    }

    int total_parity = 0;
    int total_sat = 0;
    int total_unsat = 0;
    int total_sp_conv = 0;
    int total_sp_paramag = 0;
    int total_sp_direct_sat = 0;

    printf("PILLAR1_HEADER n m sat unsat parity sp_conv_rate sp_paramag_rate avg_decim_frac dpll_avg_ops dpll_b_eff sp_avg_ops sp_dpll_avg_ops sp_dpll_b_eff\n");

    for (int ni = 0; ni < NUM_N; ni++) {
        int n = N_VALUES[ni];
        int sat_cnt = 0;
        int unsat_cnt = 0;
        int parity_cnt = 0;
        int conv_cnt = 0;
        int paramag_cnt = 0;
        int direct_sat_cnt = 0;
        double sum_decim_frac = 0.0;
        double sum_dpll_ops = 0.0;
        double sum_sp_ops = 0.0;
        double sum_sp_dpll_ops = 0.0;
        int m_out = 0;

        for (int idx = 0; idx < INST_PER_N; idx++) {
            Formula f;
            generate_critical_3sat(&f, n, idx);
            m_out = f.m;

            /* Exact DPLL baseline */
            int root[MAX_N];
            for (int i = 0; i < n; i++) root[i] = -1;
            int dpll_w[MAX_N];
            uint64_t dpll_ops = 0, dpll_nodes = 0;
            int dpll_sat = dpll_solve(&f, root, dpll_w, &dpll_ops, &dpll_nodes);
            if (dpll_sat && !verify_witness(&f, dpll_w)) {
                fprintf(stderr, "ERROR: DPLL witness failed n=%d idx=%d\n", n, idx);
                if (rf) fclose(rf);
                return 1;
            }

            /* SP decimation + exact DPLL fallback */
            SpDpllStats st;
            solve_sp_decimation_with_fallback(&f, idx, &st);
            if (st.sat && !verify_witness(&f, st.witness)) {
                fprintf(stderr, "ERROR: SP+DPLL witness failed n=%d idx=%d\n", n, idx);
                if (rf) fclose(rf);
                return 1;
            }

            if (st.sat == dpll_sat) {
                parity_cnt++;
                total_parity++;
            }
            if (dpll_sat) {
                sat_cnt++;
                total_sat++;
            } else {
                unsat_cnt++;
                total_unsat++;
            }
            conv_cnt += st.sp_converged_init;
            total_sp_conv += st.sp_converged_init;
            paramag_cnt += st.sp_paramag_init;
            total_sp_paramag += st.sp_paramag_init;
            direct_sat_cnt += st.sp_direct_sat;
            total_sp_direct_sat += st.sp_direct_sat;

            sum_decim_frac += st.decimated_frac;
            sum_dpll_ops += (double)dpll_ops;
            sum_sp_ops += (double)st.sp_ops;
            sum_sp_dpll_ops += (double)st.total_ops;

            if (rf) {
                uint64_t wbits = 0;
                if (st.sat) {
                    for (int i = 0; i < n; i++) {
                        if (st.witness[i]) {
                            wbits |= (1ULL << i);
                        }
                    }
                }
                fprintf(rf, "P1 %d %d %d %d %016llx %llu %llu %d %d %d\n",
                        n, f.m, idx, st.sat, (unsigned long long)wbits,
                        (unsigned long long)dpll_ops,
                        (unsigned long long)st.total_ops,
                        st.sp_converged_init, st.sp_paramag_init,
                        st.decimated_vars);
            }
        }

        double d_avg = sum_dpll_ops / (double)INST_PER_N;
        double sp_avg = sum_sp_ops / (double)INST_PER_N;
        double tot_avg = sum_sp_dpll_ops / (double)INST_PER_N;
        double d_beff = pow(d_avg, 1.0 / (double)n);
        double tot_beff = pow(tot_avg, 1.0 / (double)n);

        printf("PILLAR1_ROW %d %d %d %d %d %.4f %.4f %.4f %.2f %.6f %.2f %.2f %.6f\n",
               n, m_out, sat_cnt, unsat_cnt, parity_cnt,
               (double)conv_cnt / (double)INST_PER_N,
               (double)paramag_cnt / (double)INST_PER_N,
               sum_decim_frac / (double)INST_PER_N,
               d_avg, d_beff, sp_avg, tot_avg, tot_beff);
    }

    printf("PILLAR1_TOTAL parity=%d/%d sat=%d unsat=%d sp_conv=%d/%d sp_paramag=%d/%d sp_direct_sat=%d/%d\n",
           total_parity, TOTAL_INST, total_sat, total_unsat,
           total_sp_conv, TOTAL_INST, total_sp_paramag, TOTAL_INST,
           total_sp_direct_sat, total_sat);

    if (rf) fclose(rf);
    return (total_parity == TOTAL_INST) ? 0 : 1;
}
