/*
 * pillar2_sp_f2_groebner_hybrid_3sat.c
 * Survey-Propagation (1-RSB) decimation + F_2 algebraic linearization /
 * degree-2 Macaulay/Groebner reduction over F_2 + exact DPLL fallback
 * on the same 40 unplanted critical random 3-SAT instances (m/n = 4.26).
 *
 * Build: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar2_sp_f2_groebner_hybrid_3sat.c -o pillar2 -lm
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

/* Max columns for n_act <= 32: 1 + 32 + 32*31/2 = 529 -> 9 uint64_t words */
#define MAC_MAX_COLS 544
#define MAC_WORDS 9
#define MAC_MAX_ROWS 320

static const int N_VALUES[NUM_N] = {16, 20, 24, 28, 32};

typedef struct {
    int var[3];
    int sgn[3]; /* +1 for x_i, -1 for ~x_i */
} Clause;

typedef struct {
    int n;
    int m;
    Clause c[MAX_M];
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
        if (!sat) return 0;
    }
    return 1;
}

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
                if (unass_cnt == 0) return 0;
                if (unass_cnt == 1) {
                    assign[last_v] = (last_s == 1) ? 1 : 0;
                    changed = 1;
                }
            }
        }
    }
    return 1;
}

static int pick_var_jw(const Formula *f, const int assign[MAX_N],
                       int *first_val, uint64_t *ops) {
    double pos_w[MAX_N], neg_w[MAX_N];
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
        if (sat) continue;
        all_sat = 0;
        double w = (len == 2) ? 0.25 : ((len == 3) ? 0.125 : 0.5);
        for (int k = 0; k < 3; k++) {
            int v = f->c[a].var[k];
            if (assign[v] == -1) {
                if (f->c[a].sgn[k] == 1) pos_w[v] += w;
                else neg_w[v] += w;
            }
        }
    }
    if (all_sat) return -1;

    int best_v = -1;
    double best_score = -1.0;
    for (int i = 0; i < f->n; i++) {
        if (assign[i] != -1) continue;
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
    if (!unit_propagate(f, local, ops)) return 0;

    int first_val = 1;
    int v = pick_var_jw(f, local, &first_val, ops);
    if (v == -1) {
        for (int i = 0; i < f->n; i++) {
            witness[i] = (local[i] == -1) ? 0 : local[i];
        }
        return 1;
    }
    local[v] = first_val;
    if (dpll_solve(f, local, witness, ops, nodes)) return 1;
    local[v] = 1 - first_val;
    return dpll_solve(f, local, witness, ops, nodes);
}

typedef struct {
    int converged;
    int paramag;
    double wp[MAX_N];
    double wn[MAX_N];
    double w0[MAX_N];
    uint64_t sp_ops;
} SpResult;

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
            if (assign[f->c[a].var[k]] == -1) unass++;
        }
        if (unass >= 2) {
            active_cl[a] = 1;
            n_active_cl++;
            for (int k = 0; k < 3; k++) {
                if (assign[f->c[a].var[k]] == -1) {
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
    for (int iter = 1; iter <= SP_MAX_ITER; iter++) {
        double max_diff = 0.0;
        for (int a = 0; a < f->m; a++) {
            if (!active_cl[a]) continue;
            for (int k = 0; k < 3; k++) {
                int i = f->c[a].var[k];
                if (assign[i] != -1) {
                    eta_new[a][k] = 0.0;
                    continue;
                }
                double prod_p = 1.0;
                for (int kp = 0; kp < 3; kp++) {
                    if (kp == k) continue;
                    int j = f->c[a].var[kp];
                    if (assign[j] != -1) continue;
                    int s_aj = f->c[a].sgn[kp];
                    double prod_u = 1.0, prod_s = 1.0;
                    for (int p = 0; p < f->occ_cnt[j]; p++) {
                        int b = f->occ_cl[j][p];
                        if (b == a || !active_cl[b]) continue;
                        double e = eta[b][f->occ_pos[j][p]];
                        if (e < 0.0) e = 0.0;
                        if (e > 1.0) e = 1.0;
                        if (f->occ_sgn[j][p] == s_aj) prod_s *= (1.0 - e);
                        else prod_u *= (1.0 - e);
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
                if (diff > max_diff) max_diff = diff;
                eta_new[a][k] = updated;
                res->sp_ops++;
            }
        }
        for (int a = 0; a < f->m; a++) {
            if (!active_cl[a]) continue;
            for (int k = 0; k < 3; k++) eta[a][k] = eta_new[a][k];
        }
        if (max_diff < SP_EPS) {
            converged = 1;
            break;
        }
    }
    res->converged = converged;

    double max_bias = 0.0;
    for (int i = 0; i < f->n; i++) {
        if (assign[i] != -1) continue;
        double p_pos = 1.0, p_neg = 1.0;
        for (int p = 0; p < f->occ_cnt[i]; p++) {
            int a = f->occ_cl[i][p];
            if (!active_cl[a]) continue;
            double e = eta[a][f->occ_pos[i][p]];
            if (f->occ_sgn[i][p] == 1) p_pos *= (1.0 - e);
            else p_neg *= (1.0 - e);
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
            res->w0[i] = 1.0;
        }
        double b = fabs(res->wp[i] - res->wn[i]);
        if (b > max_bias) max_bias = b;
    }
    res->paramag = (max_bias < SP_PARAMAG_THRESH) ? 1 : 0;
}

static inline void mac_xor_bit(uint64_t row[MAC_WORDS], int col) {
    row[col >> 6] ^= (1ULL << (col & 63));
}

static inline int mac_get_bit(const uint64_t row[MAC_WORDS], int col) {
    return (int)((row[col >> 6] >> (col & 63)) & 1ULL);
}

static inline int pair_col(int n_act, int i, int j) {
    if (i > j) { int t = i; i = j; j = t; }
    /* offset: 1 + n_act + sum_{r=0}^{i-1} (n_act - 1 - r) + (j - i - 1) */
    int off = i * n_act - (i * (i + 1)) / 2 + (j - i - 1);
    return 1 + n_act + off;
}

typedef struct {
    int f2_lin_rank;
    int mac_deg2_rows;
    int mac_deg2_rank;
    int mac_deduced_lin;
    int mac_units_deduced;
    int mac_contradiction;
    int res_vars;
    int res_clauses;
    double res_density;
    uint64_t f2_gauss_ops;
    uint64_t mac_ops;
} F2GroebnerReport;

/*
 * Extract pure F_2-linear (2-XOR and 3-XOR) constraints and degree-2 Macaulay
 * polynomials over F_2 from the active sub-formula, perform Gaussian elimination
 * over F_2 (RREF with highest-degree monomial columns eliminated first so any
 * degree-2 cancellations surface as pure linear equations in cols 0..n_act).
 */
static int run_f2_groebner_reduction(const Formula *f, int assign[MAX_N],
                                     F2GroebnerReport *rep) {
    memset(rep, 0, sizeof(*rep));

    int var_to_act[MAX_N];
    int act_to_var[MAX_N];
    int n_act = 0;
    for (int i = 0; i < f->n; i++) {
        if (assign[i] == -1) {
            var_to_act[i] = n_act;
            act_to_var[n_act] = i;
            n_act++;
        } else {
            var_to_act[i] = -1;
        }
    }

    if (n_act == 0) {
        return 1;
    }

    /* Collect active binary clauses (v0, s0, v1, s1) and 3-clauses */
    typedef struct { int v[3]; int s[3]; int len; } ActCl;
    ActCl acl[MAX_M];
    int n_acl = 0;

    for (int a = 0; a < f->m; a++) {
        if (clause_is_satisfied(f, a, assign)) continue;
        ActCl t;
        t.len = 0;
        for (int k = 0; k < 3; k++) {
            int v = f->c[a].var[k];
            if (assign[v] == -1) {
                t.v[t.len] = var_to_act[v];
                t.s[t.len] = f->c[a].sgn[k];
                t.len++;
            }
        }
        /* Canonicalize order by local var index */
        for (int p = 0; p < t.len; p++) {
            for (int q = p + 1; q < t.len; q++) {
                if (t.v[p] > t.v[q]) {
                    int tv = t.v[p]; t.v[p] = t.v[q]; t.v[q] = tv;
                    int ts = t.s[p]; t.s[p] = t.s[q]; t.s[q] = ts;
                }
            }
        }
        if (t.len == 0) {
            rep->mac_contradiction = 1;
            return 0;
        }
        acl[n_acl++] = t;
    }

    /* 1. Extract pure F_2 linear rows: 2-XOR pairs and 3-XOR quadruples */
    uint64_t lin_rows[MAX_M]; /* fits n_act <= 32 + const bit 0 */
    int n_lin = 0;

    for (int i = 0; i < n_acl; i++) {
        if (acl[i].len == 2) {
            for (int j = i + 1; j < n_acl; j++) {
                if (acl[j].len == 2 &&
                    acl[i].v[0] == acl[j].v[0] &&
                    acl[i].v[1] == acl[j].v[1]) {
                    /* Exact complementary sign pair -> x_a + x_b = c (mod 2) */
                    if (acl[i].s[0] == -acl[j].s[0] &&
                        acl[i].s[1] == -acl[j].s[1]) {
                        uint64_t row = 0;
                        row |= (1ULL << (1 + acl[i].v[0]));
                        row |= (1ULL << (1 + acl[i].v[1]));
                        /* (x_a v x_b) & (~x_a v ~x_b) => x_a + x_b = 1 */
                        int rhs = (acl[i].s[0] == acl[i].s[1]) ? 1 : 0;
                        if (rhs) row |= 1ULL;
                        if (n_lin < MAX_M) lin_rows[n_lin++] = row;
                    }
                }
            }
        } else if (acl[i].len == 3) {
            /* Check for exact 4-clause parity block on the same 3 vars */
            int match_even = 0, match_odd = 0;
            uint8_t seen_mask = 0;
            for (int j = 0; j < n_acl; j++) {
                if (acl[j].len == 3 &&
                    acl[j].v[0] == acl[i].v[0] &&
                    acl[j].v[1] == acl[i].v[1] &&
                    acl[j].v[2] == acl[i].v[2]) {
                    int negs = (acl[j].s[0] < 0) + (acl[j].s[1] < 0) + (acl[j].s[2] < 0);
                    int code = ((acl[j].s[0] < 0) ? 1 : 0) |
                               ((acl[j].s[1] < 0) ? 2 : 0) |
                               ((acl[j].s[2] < 0) ? 4 : 0);
                    if (!(seen_mask & (1U << code))) {
                        seen_mask |= (uint8_t)(1U << code);
                        if ((negs & 1) == 0) match_even++;
                        else match_odd++;
                    }
                }
            }
            if ((match_even == 4 || match_odd == 4) &&
                acl[i].v[0] < acl[i].v[1]) {
                uint64_t row = 0;
                row |= (1ULL << (1 + acl[i].v[0]));
                row |= (1ULL << (1 + acl[i].v[1]));
                row |= (1ULL << (1 + acl[i].v[2]));
                /* Avoid duplicating: only record if first occurrence of triple */
                int first = 1;
                for (int j = 0; j < i; j++) {
                    if (acl[j].len == 3 &&
                        acl[j].v[0] == acl[i].v[0] &&
                        acl[j].v[1] == acl[i].v[1] &&
                        acl[j].v[2] == acl[i].v[2]) {
                        first = 0;
                        break;
                    }
                }
                if (first && n_lin < MAX_M) {
                    /* All even-negation clauses present => cannot have 0,2 negs => x+y+z = 1 */
                    int rhs = (match_even == 4) ? 1 : 0;
                    if (rhs) row |= 1ULL;
                    lin_rows[n_lin++] = row;
                }
            }
        }
    }

    /* Gaussian elimination over F_2 on pure linear rows */
    int lin_rank = 0;
    for (int col = 1; col <= n_act && lin_rank < n_lin; col++) {
        int piv = -1;
        for (int r = lin_rank; r < n_lin; r++) {
            if ((lin_rows[r] >> col) & 1ULL) {
                piv = r;
                break;
            }
        }
        if (piv == -1) continue;
        uint64_t tmp = lin_rows[lin_rank];
        lin_rows[lin_rank] = lin_rows[piv];
        lin_rows[piv] = tmp;
        for (int r = 0; r < n_lin; r++) {
            if (r != lin_rank && ((lin_rows[r] >> col) & 1ULL)) {
                lin_rows[r] ^= lin_rows[lin_rank];
                rep->f2_gauss_ops++;
            }
        }
        lin_rank++;
    }
    rep->f2_lin_rank = lin_rank;

    /* 2. Build Degree-2 Macaulay / Groebner matrix over F_2 */
    static uint64_t mac[MAC_MAX_ROWS][MAC_WORDS];
    int n_cols = 1 + n_act + (n_act * (n_act - 1)) / 2;
    int n_words = (n_cols + 63) / 64;
    if (n_words > MAC_WORDS) n_words = MAC_WORDS;
    int n_mac = 0;

    /* Add pure linear rows first */
    for (int r = 0; r < lin_rank && n_mac < MAC_MAX_ROWS; r++) {
        memset(mac[n_mac], 0, sizeof(mac[n_mac]));
        for (int col = 0; col <= n_act; col++) {
            if ((lin_rows[r] >> col) & 1ULL) mac_xor_bit(mac[n_mac], col);
        }
        n_mac++;
    }

    /* Add degree-2 polynomial for every active binary clause: (1 - l0)(1 - l1) = 0 mod 2 */
    for (int i = 0; i < n_acl && n_mac < MAC_MAX_ROWS; i++) {
        if (acl[i].len == 2) {
            int a = acl[i].v[0], b = acl[i].v[1];
            /* If s=+1, (1-l) = 1 + x. If s=-1, (1-l) = x. */
            int c0 = (acl[i].s[0] == 1) ? 1 : 0;
            int c1 = (acl[i].s[1] == 1) ? 1 : 0;
            memset(mac[n_mac], 0, sizeof(mac[n_mac]));
            if (c0 & c1) mac_xor_bit(mac[n_mac], 0);
            if (c1) mac_xor_bit(mac[n_mac], 1 + a);
            if (c0) mac_xor_bit(mac[n_mac], 1 + b);
            mac_xor_bit(mac[n_mac], pair_col(n_act, a, b));
            n_mac++;
            rep->mac_deg2_rows++;
        }
    }

    /* Eliminate from highest column down to col 1 (degrevlex-style reduction) */
    int mac_rank = 0;
    for (int col = n_cols - 1; col >= 1 && mac_rank < n_mac; col--) {
        int piv = -1;
        for (int r = mac_rank; r < n_mac; r++) {
            if (mac_get_bit(mac[r], col)) {
                piv = r;
                break;
            }
        }
        if (piv == -1) continue;
        if (piv != mac_rank) {
            for (int w = 0; w < n_words; w++) {
                uint64_t t = mac[mac_rank][w];
                mac[mac_rank][w] = mac[piv][w];
                mac[piv][w] = t;
            }
        }
        for (int r = 0; r < n_mac; r++) {
            if (r != mac_rank && mac_get_bit(mac[r], col)) {
                for (int w = 0; w < n_words; w++) {
                    mac[r][w] ^= mac[mac_rank][w];
                }
                rep->mac_ops += (uint64_t)n_words;
            }
        }
        mac_rank++;
    }
    rep->mac_deg2_rank = mac_rank;

    /* Inspect reduced rows for contradiction (1 = 0) and deduced linear/unit eqs */
    int deduced_lin = 0;
    for (int r = 0; r < n_mac; r++) {
        int nz_quad = 0;
        for (int col = 1 + n_act; col < n_cols; col++) {
            if (mac_get_bit(mac[r], col)) {
                nz_quad = 1;
                break;
            }
        }
        if (nz_quad) continue;

        int lin_cnt = 0;
        int last_lin = -1;
        for (int col = 1; col <= n_act; col++) {
            if (mac_get_bit(mac[r], col)) {
                lin_cnt++;
                last_lin = col - 1;
            }
        }
        int cbit = mac_get_bit(mac[r], 0);
        if (lin_cnt == 0 && cbit == 1) {
            rep->mac_contradiction = 1;
            return 0;
        }
        if (lin_cnt >= 1) {
            deduced_lin++;
            if (lin_cnt == 1) {
                int gv = act_to_var[last_lin];
                if (assign[gv] == -1) {
                    assign[gv] = cbit;
                    rep->mac_units_deduced++;
                } else if (assign[gv] != cbit) {
                    rep->mac_contradiction = 1;
                    return 0;
                }
            }
        }
    }
    rep->mac_deduced_lin = deduced_lin;

    if (rep->mac_units_deduced > 0) {
        if (!unit_propagate(f, assign, &rep->f2_gauss_ops)) {
            rep->mac_contradiction = 1;
            return 0;
        }
    }

    /* Count residual unassigned variables and residual nonlinear clauses */
    int rvars = 0, rcls = 0;
    for (int i = 0; i < f->n; i++) {
        if (assign[i] == -1) rvars++;
    }
    for (int a = 0; a < f->m; a++) {
        if (!clause_is_satisfied(f, a, assign)) rcls++;
    }
    rep->res_vars = rvars;
    rep->res_clauses = rcls;
    rep->res_density = (rvars > 0) ? ((double)rcls / (double)rvars) : 0.0;
    return 1;
}

typedef struct {
    int sat;
    int mac_cert_unsat;
    int f2_lin_rank;
    int mac_deg2_rows;
    int mac_deg2_rank;
    int mac_deduced_lin;
    int mac_units_deduced;
    double res_density;
    uint64_t sp_ops;
    uint64_t f2_ops;
    uint64_t dpll_ops;
    uint64_t total_ops;
    int witness[MAX_N];
} HybridStats;

static void solve_sp_f2_groebner_hybrid(const Formula *f, int inst_idx,
                                        HybridStats *st) {
    memset(st, 0, sizeof(*st));
    int assign[MAX_N];
    for (int i = 0; i < f->n; i++) assign[i] = -1;

    Rng r;
    r.s = instance_seed(f->n, inst_idx) ^ 0xA5A5A5A5F0F0F0F0ULL;

    int conflict = !unit_propagate(f, assign, &st->sp_ops);
    int step = 0;
    while (!conflict && step < f->n) {
        int rem = 0;
        for (int i = 0; i < f->n; i++) if (assign[i] == -1) rem++;
        if (rem == 0) break;

        SpResult sp;
        run_sp(f, assign, &r, &sp);
        st->sp_ops += sp.sp_ops;
        if (sp.paramag || !sp.converged) break;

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
        if (best_v < 0 || best_bias < SP_PARAMAG_THRESH) break;
        assign[best_v] = best_val;
        step++;
        if (!unit_propagate(f, assign, &st->sp_ops)) {
            conflict = 1;
            break;
        }
    }

    F2GroebnerReport rep;
    memset(&rep, 0, sizeof(rep));
    if (!conflict) {
        int ok = run_f2_groebner_reduction(f, assign, &rep);
        st->f2_ops += rep.f2_gauss_ops + rep.mac_ops;
        st->f2_lin_rank = rep.f2_lin_rank;
        st->mac_deg2_rows = rep.mac_deg2_rows;
        st->mac_deg2_rank = rep.mac_deg2_rank;
        st->mac_deduced_lin = rep.mac_deduced_lin;
        st->mac_units_deduced = rep.mac_units_deduced;
        st->res_density = rep.res_density;
        if (!ok) {
            conflict = 1;
        }
    }

    if (!conflict) {
        uint64_t sub_ops = 0, sub_nodes = 0;
        if (dpll_solve(f, assign, st->witness, &sub_ops, &sub_nodes)) {
            st->sat = 1;
            st->dpll_ops += sub_ops;
            st->total_ops = st->sp_ops + st->f2_ops + st->dpll_ops;
            return;
        }
        st->dpll_ops += sub_ops;
    }

    /* Root F_2 + Macaulay reduction + exact DPLL fallback */
    int root[MAX_N];
    for (int i = 0; i < f->n; i++) root[i] = -1;
    F2GroebnerReport root_rep;
    int root_ok = unit_propagate(f, root, &st->f2_ops);
    if (root_ok) {
        root_ok = run_f2_groebner_reduction(f, root, &root_rep);
        st->f2_ops += root_rep.f2_gauss_ops + root_rep.mac_ops;
        /* Record root metrics if SP branch conflicted early */
        if (st->res_density == 0.0) {
            st->f2_lin_rank = root_rep.f2_lin_rank;
            st->mac_deg2_rows = root_rep.mac_deg2_rows;
            st->mac_deg2_rank = root_rep.mac_deg2_rank;
            st->mac_deduced_lin = root_rep.mac_deduced_lin;
            st->mac_units_deduced = root_rep.mac_units_deduced;
            st->res_density = root_rep.res_density;
        }
    }
    if (!root_ok) {
        st->sat = 0;
        st->mac_cert_unsat = 1;
        st->total_ops = st->sp_ops + st->f2_ops + st->dpll_ops;
        return;
    }

    uint64_t fb_ops = 0, fb_nodes = 0;
    st->sat = dpll_solve(f, root, st->witness, &fb_ops, &fb_nodes);
    st->dpll_ops += fb_ops;
    st->total_ops = st->sp_ops + st->f2_ops + st->dpll_ops;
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
    int total_mac_unsat = 0;

    printf("PILLAR2_HEADER n m parity avg_f2_rank avg_mac_rows avg_mac_rank avg_mac_lin avg_res_density f2_avg_ops hybrid_avg_ops hybrid_b_eff\n");

    for (int ni = 0; ni < NUM_N; ni++) {
        int n = N_VALUES[ni];
        int parity_cnt = 0;
        double sum_f2_rank = 0.0;
        double sum_mac_rows = 0.0;
        double sum_mac_rank = 0.0;
        double sum_mac_lin = 0.0;
        double sum_res_dens = 0.0;
        double sum_f2_ops = 0.0;
        double sum_tot_ops = 0.0;
        int m_out = 0;

        for (int idx = 0; idx < INST_PER_N; idx++) {
            Formula f;
            generate_critical_3sat(&f, n, idx);
            m_out = f.m;

            int root[MAX_N];
            for (int i = 0; i < n; i++) root[i] = -1;
            int dpll_w[MAX_N];
            uint64_t dpll_ops = 0, dpll_nodes = 0;
            int dpll_sat = dpll_solve(&f, root, dpll_w, &dpll_ops, &dpll_nodes);

            HybridStats st;
            solve_sp_f2_groebner_hybrid(&f, idx, &st);
            if (st.sat && !verify_witness(&f, st.witness)) {
                fprintf(stderr, "ERROR: Hybrid witness failed n=%d idx=%d\n", n, idx);
                if (rf) fclose(rf);
                return 1;
            }

            if (st.sat == dpll_sat) {
                parity_cnt++;
                total_parity++;
            }
            total_mac_unsat += st.mac_cert_unsat;

            sum_f2_rank += (double)st.f2_lin_rank;
            sum_mac_rows += (double)st.mac_deg2_rows;
            sum_mac_rank += (double)st.mac_deg2_rank;
            sum_mac_lin += (double)st.mac_deduced_lin;
            sum_res_dens += st.res_density;
            sum_f2_ops += (double)st.f2_ops;
            sum_tot_ops += (double)st.total_ops;

            if (rf) {
                uint64_t wbits = 0;
                if (st.sat) {
                    for (int i = 0; i < n; i++) {
                        if (st.witness[i]) wbits |= (1ULL << i);
                    }
                }
                fprintf(rf, "P2 %d %d %d %d %016llx %llu %d %d %d\n",
                        n, f.m, idx, st.sat, (unsigned long long)wbits,
                        (unsigned long long)st.total_ops,
                        st.f2_lin_rank, st.mac_deg2_rows, st.mac_deg2_rank);
            }
        }

        double tot_avg = sum_tot_ops / (double)INST_PER_N;
        double beff = pow(tot_avg, 1.0 / (double)n);

        printf("PILLAR2_ROW %d %d %d %.4f %.4f %.4f %.4f %.4f %.2f %.2f %.6f\n",
               n, m_out, parity_cnt,
               sum_f2_rank / (double)INST_PER_N,
               sum_mac_rows / (double)INST_PER_N,
               sum_mac_rank / (double)INST_PER_N,
               sum_mac_lin / (double)INST_PER_N,
               sum_res_dens / (double)INST_PER_N,
               sum_f2_ops / (double)INST_PER_N,
               tot_avg, beff);
    }

    printf("PILLAR2_TOTAL parity=%d/%d mac_cert_unsat=%d\n",
           total_parity, TOTAL_INST, total_mac_unsat);

    if (rf) fclose(rf);
    return (total_parity == TOTAL_INST) ? 0 : 1;
}
