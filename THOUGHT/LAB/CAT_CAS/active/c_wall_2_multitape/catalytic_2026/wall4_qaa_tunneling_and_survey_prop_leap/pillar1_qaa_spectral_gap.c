/*
 * Pillar 1: Exact C99 Quantum Adiabatic Algorithm (QAA) Spectral-Gap Engine
 *
 * Implements an exact matrix-free Lanczos + two-pass Modified Gram-Schmidt
 * reorthogonalization + implicit-shift tridiagonal QR eigensolver for:
 *   H(s) = (1 - s) * sum_{i=0}^{n-1} (I - X_i)/2 + s * H_SAT,  s in [0, 1]
 * across n = 8..14 (up to 2^14 = 16,384 computational basis states).
 *
 * Benchmarks:
 *   (a) Structured Horn / 2-SAT (polynomial gap scaling)
 *   (b) Planted Unique-SAT Critical 3-SAT (alpha = 4.26, n = 8..14)
 *   (c) Planted Unique-SAT XOR-3-SAT (n = 8..14)
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 14
#define MAX_STATES (1 << MAX_N)
#define MAX_CLAUSES 128
#define MAX_LANCZOS 200

typedef struct {
    int k;          /* arity: 1, 2, or 3 */
    int vars[3];
    int signs[3];   /* 1 = positive literal, 0 = negated literal (for SAT) */
    int rhs;        /* for XOR-3-SAT: x0 ^ x1 ^ x2 == rhs */
    int is_xor;     /* 0 = OR clause, 1 = XOR constraint */
} Clause;

typedef struct {
    int n;
    int m;
    uint32_t planted;
    Clause clauses[MAX_CLAUSES];
} Instance;

/* Deterministic SplitMix64 PRNG */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double splitmix64_uniform(uint64_t *state) {
    return (double)(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static int eval_clause_violated(const Clause *c, uint32_t z) {
    if (c->is_xor) {
        int parity = 0;
        for (int j = 0; j < c->k; j++) {
            parity ^= (int)((z >> c->vars[j]) & 1U);
        }
        return (parity != c->rhs) ? 1 : 0;
    } else {
        for (int j = 0; j < c->k; j++) {
            int bit = (int)((z >> c->vars[j]) & 1U);
            if (bit == c->signs[j]) {
                return 0; /* clause satisfied */
            }
        }
        return 1; /* clause violated */
    }
}

static int count_solutions_and_build_diag(const Instance *inst, double *diag_sat) {
    uint32_t N = 1U << inst->n;
    int sols = 0;
    for (uint32_t z = 0; z < N; z++) {
        int viol = 0;
        for (int c = 0; c < inst->m; c++) {
            viol += eval_clause_violated(&inst->clauses[c], z);
        }
        if (diag_sat != NULL) {
            diag_sat[z] = (double)viol;
        }
        if (viol == 0) {
            sols++;
        }
    }
    return sols;
}

/* (a) Structured Horn / 2-SAT: unit (x_0) and chain (x_i -> x_{i+1}) */
static void build_horn_2sat(Instance *inst, int n) {
    inst->n = n;
    inst->m = n;
    inst->planted = (1U << n) - 1U;
    /* Unit clause x_0 */
    inst->clauses[0].k = 1;
    inst->clauses[0].vars[0] = 0;
    inst->clauses[0].signs[0] = 1;
    inst->clauses[0].rhs = 0;
    inst->clauses[0].is_xor = 0;
    /* Implications (~x_i v x_{i+1}) */
    for (int i = 0; i < n - 1; i++) {
        Clause *cl = &inst->clauses[i + 1];
        cl->k = 2;
        cl->vars[0] = i;
        cl->signs[0] = 0;
        cl->vars[1] = i + 1;
        cl->signs[1] = 1;
        cl->rhs = 0;
        cl->is_xor = 0;
    }
}

/* (b) Planted Unique-SAT Critical 3-SAT at alpha = 4.26 */
static int build_planted_unique_3sat(Instance *inst, int n, uint64_t base_seed) {
    int m = (int)llround(4.26 * (double)n);
    if (m > MAX_CLAUSES) m = MAX_CLAUSES;
    for (uint64_t attempt = 0; attempt < 20000; attempt++) {
        uint64_t rng = base_seed + attempt * 0x9e3779b97f4a7c15ULL;
        uint32_t planted = (uint32_t)(splitmix64_next(&rng) & ((1U << n) - 1U));
        inst->n = n;
        inst->m = m;
        inst->planted = planted;
        for (int c = 0; c < m; c++) {
            int v0 = (int)(splitmix64_next(&rng) % (uint64_t)n);
            int v1, v2;
            do { v1 = (int)(splitmix64_next(&rng) % (uint64_t)n); } while (v1 == v0);
            do { v2 = (int)(splitmix64_next(&rng) % (uint64_t)n); } while (v2 == v0 || v2 == v1);
            Clause *cl = &inst->clauses[c];
            cl->k = 3;
            cl->vars[0] = v0;
            cl->vars[1] = v1;
            cl->vars[2] = v2;
            cl->rhs = 0;
            cl->is_xor = 0;
            /* Pick uniformly from the 7 sign patterns satisfied by planted */
            int pat = 1 + (int)(splitmix64_next(&rng) % 7ULL); /* 1..7 */
            for (int j = 0; j < 3; j++) {
                int pbit = (int)((planted >> cl->vars[j]) & 1U);
                int match = (pat >> j) & 1;
                cl->signs[j] = match ? pbit : (1 - pbit);
            }
        }
        int sols = count_solutions_and_build_diag(inst, NULL);
        if (sols == 1) {
            return 1;
        }
    }
    return 0;
}

/* (c) Planted Unique-SAT XOR-3-SAT (full-rank m = n constraints) */
static int build_planted_unique_xor3sat(Instance *inst, int n, uint64_t base_seed) {
    int m = n;
    for (uint64_t attempt = 0; attempt < 20000; attempt++) {
        uint64_t rng = base_seed + attempt * 0x517cc1b727220a95ULL;
        uint32_t planted = (uint32_t)(splitmix64_next(&rng) & ((1U << n) - 1U));
        inst->n = n;
        inst->m = m;
        inst->planted = planted;
        for (int c = 0; c < m; c++) {
            int v0 = (int)(splitmix64_next(&rng) % (uint64_t)n);
            int v1, v2;
            do { v1 = (int)(splitmix64_next(&rng) % (uint64_t)n); } while (v1 == v0);
            do { v2 = (int)(splitmix64_next(&rng) % (uint64_t)n); } while (v2 == v0 || v2 == v1);
            Clause *cl = &inst->clauses[c];
            cl->k = 3;
            cl->vars[0] = v0;
            cl->vars[1] = v1;
            cl->vars[2] = v2;
            cl->is_xor = 1;
            cl->signs[0] = cl->signs[1] = cl->signs[2] = 0;
            int rhs = ((int)((planted >> v0) & 1U)) ^
                      ((int)((planted >> v1) & 1U)) ^
                      ((int)((planted >> v2) & 1U));
            cl->rhs = rhs;
        }
        int sols = count_solutions_and_build_diag(inst, NULL);
        if (sols == 1) {
            return 1;
        }
    }
    return 0;
}

/* Matrix-free Hamiltonian action: y = H(s) * x */
static void apply_H(int n, double s, const double *diag_sat,
                    const double *x, double *y) {
    uint32_t N = 1U << n;
    double c_x = 0.5 * (1.0 - s);
    double diag_x = 0.5 * (double)n * (1.0 - s);
    for (uint32_t z = 0; z < N; z++) {
        double acc = (diag_x + s * diag_sat[z]) * x[z];
        for (int i = 0; i < n; i++) {
            acc -= c_x * x[z ^ (1U << i)];
        }
        y[z] = acc;
    }
}

/* Implicit-shift symmetric tridiagonal QR (EISPACK tql1-style)
 * Computes all eigenvalues of symmetric tridiagonal (d[0..m-1], e[0..m-2])
 * and also tracks the last row of the orthogonal eigenvector matrix z_last[0..m-1]
 * so Lanczos residuals |beta_m * z_last[k]| can be checked directly.
 */
static void tridiag_qr_eig(int m, double *d, double *e_in, double *z_last) {
    double e[MAX_LANCZOS + 1];
    for (int i = 0; i < m - 1; i++) e[i] = e_in[i];
    e[m - 1] = 0.0;
    for (int i = 0; i < m; i++) z_last[i] = (i == m - 1) ? 1.0 : 0.0;

    for (int l = 0; l < m; l++) {
        int iter = 0;
        for (;;) {
            int k;
            for (k = l; k < m - 1; k++) {
                double dd = fabs(d[k]) + fabs(d[k + 1]);
                if (fabs(e[k]) <= 1e-15 * dd) break;
            }
            if (k == l) break;
            if (++iter > 100) break;

            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[k] - d[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
            double s = 1.0;
            double c = 1.0;
            double p = 0.0;
            for (int i = k - 1; i >= l; i--) {
                double f = s * e[i];
                double b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    d[i + 1] -= p;
                    e[k] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                /* Update last row of Q */
                double zl = z_last[i + 1];
                z_last[i + 1] = s * z_last[i] + c * zl;
                z_last[i] = c * z_last[i] - s * zl;
            }
            if (r == 0.0 && k > l) continue;
            d[l] -= p;
            e[l] = g;
            e[k] = 0.0;
        }
    }

    /* Sort eigenvalues ascending (and permute z_last accordingly) */
    for (int i = 0; i < m - 1; i++) {
        int min_idx = i;
        for (int j = i + 1; j < m; j++) {
            if (d[j] < d[min_idx]) min_idx = j;
        }
        if (min_idx != i) {
            double td = d[i]; d[i] = d[min_idx]; d[min_idx] = td;
            double tz = z_last[i]; z_last[i] = z_last[min_idx]; z_last[min_idx] = tz;
        }
    }
}

/* Static Lanczos basis storage (up to MAX_LANCZOS * MAX_STATES doubles ~ 25 MB) */
static double g_V[MAX_LANCZOS][MAX_STATES];
static double g_w[MAX_STATES];

typedef struct {
    double e0;
    double e1;
    double gap;
    int iters;
    double max_res;
} EigResult;

static EigResult lanczos_lowest_two(int n, double s, const double *diag_sat,
                                    uint64_t init_seed) {
    uint32_t N = 1U << n;
    int m_max = (int)N < MAX_LANCZOS ? (int)N : MAX_LANCZOS;

    /* Initial vector: |+>^n + deterministic perturbation to overlap all sectors */
    uint64_t rng = init_seed;
    double norm2 = 0.0;
    for (uint32_t z = 0; z < N; z++) {
        double val = 1.0 + 0.15 * (splitmix64_uniform(&rng) - 0.5);
        g_V[0][z] = val;
        norm2 += val * val;
    }
    double inv_norm = 1.0 / sqrt(norm2);
    for (uint32_t z = 0; z < N; z++) g_V[0][z] *= inv_norm;

    double alpha[MAX_LANCZOS];
    double beta[MAX_LANCZOS];
    double d_tmp[MAX_LANCZOS];
    double e_tmp[MAX_LANCZOS];
    double z_last[MAX_LANCZOS];

    EigResult res;
    res.e0 = 0.0;
    res.e1 = 0.0;
    res.gap = 0.0;
    res.iters = 0;
    res.max_res = 1.0;

    int k = 0;
    for (k = 0; k < m_max; k++) {
        apply_H(n, s, diag_sat, g_V[k], g_w);

        double a = 0.0;
        for (uint32_t z = 0; z < N; z++) a += g_V[k][z] * g_w[z];
        alpha[k] = a;

        for (uint32_t z = 0; z < N; z++) {
            g_w[z] -= a * g_V[k][z];
            if (k > 0) g_w[z] -= beta[k - 1] * g_V[k - 1][z];
        }

        /* Two-pass Modified Gram-Schmidt full reorthogonalization */
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j <= k; j++) {
                double dot = 0.0;
                for (uint32_t z = 0; z < N; z++) dot += g_V[j][z] * g_w[z];
                for (uint32_t z = 0; z < N; z++) g_w[z] -= dot * g_V[j][z];
            }
        }

        double b2 = 0.0;
        for (uint32_t z = 0; z < N; z++) b2 += g_w[z] * g_w[z];
        double b = sqrt(b2);
        beta[k] = b;

        int m_cur = k + 1;
        /* Check convergence periodically or on invariant subspace */
        int check_now = (b < 1e-13) || (m_cur == m_max) ||
                        (m_cur >= 24 && (m_cur % 8 == 0));
        if (check_now && m_cur >= 2) {
            for (int i = 0; i < m_cur; i++) d_tmp[i] = alpha[i];
            for (int i = 0; i < m_cur - 1; i++) e_tmp[i] = beta[i];
            tridiag_qr_eig(m_cur, d_tmp, e_tmp, z_last);
            double r0 = fabs(b * z_last[0]);
            double r1 = fabs(b * z_last[1]);
            double mr = (r0 > r1) ? r0 : r1;
            res.e0 = d_tmp[0];
            res.e1 = d_tmp[1];
            res.gap = d_tmp[1] - d_tmp[0];
            res.iters = m_cur;
            res.max_res = mr;
            if (b < 1e-13 || mr < 1e-11) {
                break;
            }
        }

        if (k + 1 < m_max) {
            if (b < 1e-13) {
                /* Random orthogonal restart vector if invariant subspace hit early */
                double rn2 = 0.0;
                for (uint32_t z = 0; z < N; z++) {
                    g_V[k + 1][z] = splitmix64_uniform(&rng) - 0.5;
                }
                for (int pass = 0; pass < 2; pass++) {
                    for (int j = 0; j <= k; j++) {
                        double dot = 0.0;
                        for (uint32_t z = 0; z < N; z++) dot += g_V[j][z] * g_V[k + 1][z];
                        for (uint32_t z = 0; z < N; z++) g_V[k + 1][z] -= dot * g_V[j][z];
                    }
                }
                for (uint32_t z = 0; z < N; z++) rn2 += g_V[k + 1][z] * g_V[k + 1][z];
                double rinv = 1.0 / sqrt(rn2);
                for (uint32_t z = 0; z < N; z++) g_V[k + 1][z] *= rinv;
                beta[k] = 0.0;
            } else {
                double inv_b = 1.0 / b;
                for (uint32_t z = 0; z < N; z++) g_V[k + 1][z] = g_w[z] * inv_b;
            }
        }
    }
    return res;
}

typedef struct {
    double s_star;
    double delta_min;
    double t_linear;
    double t_local;
    double inv_delta;
    double max_res;
} SweepResult;

static double eval_gap_at_s(int n, double s, const double *diag_sat, double *max_res_out) {
    EigResult er = lanczos_lowest_two(n, s, diag_sat, 0x123456789abcdef0ULL);
    if (max_res_out != NULL && er.max_res > *max_res_out) {
        *max_res_out = er.max_res;
    }
    return (er.gap > 1e-15) ? er.gap : 1e-15;
}

static SweepResult analyze_instance_gap(const Instance *inst) {
    static double diag_sat[MAX_STATES];
    count_solutions_and_build_diag(inst, diag_sat);

    /* Coarse grid scan: 41 points in [0, 1] */
    const int n_grid = 25;
    double s_grid[25];
    double g_grid[25];
    double max_res = 0.0;
    int best_idx = 0;
    double best_gap = 1e9;

    for (int i = 0; i < n_grid; i++) {
        double s = (double)i / (double)(n_grid - 1);
        s_grid[i] = s;
        g_grid[i] = eval_gap_at_s(inst->n, s, diag_sat, &max_res);
        if (g_grid[i] < best_gap) {
            best_gap = g_grid[i];
            best_idx = i;
        }
    }

    /* Golden-section refinement around best_idx to locate s* and delta_min */
    double lo = (best_idx > 0) ? s_grid[best_idx - 1] : 0.0;
    double hi = (best_idx < n_grid - 1) ? s_grid[best_idx + 1] : 1.0;
    const double phi = 0.6180339887498949;
    double c = hi - phi * (hi - lo);
    double d = lo + phi * (hi - lo);
    double fc = eval_gap_at_s(inst->n, c, diag_sat, &max_res);
    double fd = eval_gap_at_s(inst->n, d, diag_sat, &max_res);

    for (int it = 0; it < 16; it++) {
        if (fc < fd) {
            hi = d;
            d = c;
            fd = fc;
            c = hi - phi * (hi - lo);
            fc = eval_gap_at_s(inst->n, c, diag_sat, &max_res);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + phi * (hi - lo);
            fd = eval_gap_at_s(inst->n, d, diag_sat, &max_res);
        }
    }
    double s_star = 0.5 * (lo + hi);
    double delta_min = eval_gap_at_s(inst->n, s_star, diag_sat, &max_res);
    if (fc < delta_min) { delta_min = fc; s_star = c; }
    if (fd < delta_min) { delta_min = fd; s_star = d; }

    /* Compute Roland-Cerf local schedule integral T_local = int_0^1 Delta(s)^(-2) ds
     * Combine coarse grid with refined window around s_star (width +/- 0.06).
     */
    double pts_s[128];
    double pts_g[128];
    int n_pts = 0;
    for (int i = 0; i < n_grid; i++) {
        pts_s[n_pts] = s_grid[i];
        pts_g[n_pts] = g_grid[i];
        n_pts++;
    }
    /* Add dense non-uniform cluster around s_star */
    double offsets[17] = {
        -0.05, -0.03, -0.02, -0.012, -0.007, -0.004, -0.002, -0.0008,
        0.0,
        0.0008, 0.002, 0.004, 0.007, 0.012, 0.02, 0.03, 0.05
    };
    for (int i = 0; i < 17; i++) {
        double s = s_star + offsets[i];
        if (s > 0.0 && s < 1.0) {
            pts_s[n_pts] = s;
            pts_g[n_pts] = (i == 8) ? delta_min
                                    : eval_gap_at_s(inst->n, s, diag_sat, &max_res);
            n_pts++;
        }
    }
    /* Sort points by s */
    for (int i = 0; i < n_pts - 1; i++) {
        for (int j = i + 1; j < n_pts; j++) {
            if (pts_s[j] < pts_s[i]) {
                double ts = pts_s[i]; pts_s[i] = pts_s[j]; pts_s[j] = ts;
                double tg = pts_g[i]; pts_g[i] = pts_g[j]; pts_g[j] = tg;
            }
        }
    }
    double t_local = 0.0;
    for (int i = 0; i < n_pts - 1; i++) {
        double ds = pts_s[i + 1] - pts_s[i];
        if (ds > 1e-12) {
            double f0 = 1.0 / (pts_g[i] * pts_g[i]);
            double f1 = 1.0 / (pts_g[i + 1] * pts_g[i + 1]);
            t_local += 0.5 * (f0 + f1) * ds;
        }
    }

    SweepResult out;
    out.s_star = s_star;
    out.delta_min = delta_min;
    out.t_linear = 1.0 / (delta_min * delta_min);
    out.t_local = t_local;
    out.inv_delta = 1.0 / delta_min;
    out.max_res = max_res;
    return out;
}

static void fit_exp_base(const int *ns, const double *vals, int count,
                         double *base_out, double *r2_out) {
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = 0; i < count; i++) {
        double x = (double)ns[i];
        double y = log(vals[i]);
        sx += x; sy += y; sxx += x * x; sxy += x * y;
    }
    double denom = (double)count * sxx - sx * sx;
    double slope = ((double)count * sxy - sx * sy) / denom;
    double intercept = (sy - slope * sx) / (double)count;
    double mean_y = sy / (double)count;
    double ss_tot = 0.0, ss_res = 0.0;
    for (int i = 0; i < count; i++) {
        double x = (double)ns[i];
        double y = log(vals[i]);
        double yhat = intercept + slope * x;
        ss_tot += (y - mean_y) * (y - mean_y);
        ss_res += (y - yhat) * (y - yhat);
    }
    *base_out = exp(slope);
    *r2_out = (ss_tot > 1e-15) ? (1.0 - ss_res / ss_tot) : 1.0;
}

static void print_instance_json(const Instance *inst) {
    printf("{\"n\": %d, \"m\": %d, \"planted\": %u, \"clauses\": [",
           inst->n, inst->m, inst->planted);
    for (int c = 0; c < inst->m; c++) {
        const Clause *cl = &inst->clauses[c];
        if (c > 0) printf(", ");
        printf("{\"k\": %d, \"is_xor\": %d, \"rhs\": %d, \"vars\": [",
               cl->k, cl->is_xor, cl->rhs);
        for (int j = 0; j < cl->k; j++) {
            if (j > 0) printf(", ");
            printf("%d", cl->vars[j]);
        }
        printf("], \"signs\": [");
        for (int j = 0; j < cl->k; j++) {
            if (j > 0) printf(", ");
            printf("%d", cl->signs[j]);
        }
        printf("]}");
    }
    printf("]}");
}

int main(void) {
    const int n_min = 8;
    const int n_max = 14;
    const int n_count = n_max - n_min + 1;

    int ns[7];
    double horn_inv_delta[7], horn_t_local[7];
    double sat3_inv_delta[7], sat3_t_local[7];
    double xor3_inv_delta[7], xor3_t_local[7];

    printf("{\n");
    printf("  \"pillar\": \"pillar1_qaa_spectral_gap\",\n");
    printf("  \"n_range\": [%d, %d],\n", n_min, n_max);

    /* (a) Horn / 2-SAT */
    printf("  \"horn_2sat\": [\n");
    for (int idx = 0; idx < n_count; idx++) {
        int n = n_min + idx;
        ns[idx] = n;
        Instance inst;
        build_horn_2sat(&inst, n);
        SweepResult sr = analyze_instance_gap(&inst);
        horn_inv_delta[idx] = sr.inv_delta;
        horn_t_local[idx] = sr.t_local;
        printf("    {\"n\": %d, \"m\": %d, \"states\": %u, \"s_star\": %.6f, "
               "\"delta_min\": %.10f, \"inv_delta\": %.6f, \"t_linear\": %.6f, "
               "\"t_local\": %.6f, \"max_lanczos_residual\": %.3e}%s\n",
               n, inst.m, 1U << n, sr.s_star, sr.delta_min, sr.inv_delta,
               sr.t_linear, sr.t_local, sr.max_res,
               (idx + 1 < n_count) ? "," : "");
    }
    printf("  ],\n");

    /* (b) Planted Unique-SAT Critical 3-SAT (alpha = 4.26) */
    printf("  \"planted_3sat_alpha_4_26\": [\n");
    Instance n8_3sat_saved;
    for (int idx = 0; idx < n_count; idx++) {
        int n = n_min + idx;
        int n_trials = (n <= 11) ? 4 : ((n <= 13) ? 3 : 2);
        double sum_dmin = 0.0, sum_sstar = 0.0, sum_tlin = 0.0, sum_tloc = 0.0;
        double geom_inv_d = 0.0, geom_tloc = 0.0;
        double worst_dmin = 1e9, max_res = 0.0;
        for (int t = 0; t < n_trials; t++) {
            Instance inst;
            uint64_t seed = 0x35a7000000000001ULL + (uint64_t)n * 10007ULL + (uint64_t)t * 104729ULL;
            build_planted_unique_3sat(&inst, n, seed);
            if (n == 8 && t == 0) n8_3sat_saved = inst;
            SweepResult sr = analyze_instance_gap(&inst);
            sum_dmin += sr.delta_min;
            sum_sstar += sr.s_star;
            sum_tlin += sr.t_linear;
            sum_tloc += sr.t_local;
            geom_inv_d += log(sr.inv_delta);
            geom_tloc += log(sr.t_local);
            if (sr.delta_min < worst_dmin) worst_dmin = sr.delta_min;
            if (sr.max_res > max_res) max_res = sr.max_res;
        }
        double mean_inv_d = exp(geom_inv_d / (double)n_trials);
        double mean_tloc = exp(geom_tloc / (double)n_trials);
        sat3_inv_delta[idx] = mean_inv_d;
        sat3_t_local[idx] = mean_tloc;
        printf("    {\"n\": %d, \"m\": %d, \"states\": %u, \"trials\": %d, "
               "\"mean_s_star\": %.6f, \"mean_delta_min\": %.10f, \"min_delta_min\": %.10f, "
               "\"geom_inv_delta\": %.6f, \"mean_t_linear\": %.6f, "
               "\"geom_t_local\": %.6f, \"mean_t_local\": %.6f, "
               "\"grover_1_414_n\": %.4f, \"montanaro_1_103_n\": %.4f, "
               "\"max_lanczos_residual\": %.3e}%s\n",
               n, (int)llround(4.26 * (double)n), 1U << n, n_trials,
               sum_sstar / (double)n_trials,
               sum_dmin / (double)n_trials, worst_dmin,
               mean_inv_d, sum_tlin / (double)n_trials,
               mean_tloc, sum_tloc / (double)n_trials,
               pow(sqrt(2.0), (double)n), pow(1.103, (double)n),
               max_res, (idx + 1 < n_count) ? "," : "");
    }
    printf("  ],\n");

    /* (c) Planted Unique-SAT XOR-3-SAT */
    printf("  \"planted_xor3sat\": [\n");
    Instance n8_xor_saved;
    for (int idx = 0; idx < n_count; idx++) {
        int n = n_min + idx;
        int n_trials = (n <= 11) ? 4 : ((n <= 13) ? 3 : 2);
        double sum_dmin = 0.0, sum_sstar = 0.0, sum_tlin = 0.0, sum_tloc = 0.0;
        double geom_inv_d = 0.0, geom_tloc = 0.0;
        double worst_dmin = 1e9, max_res = 0.0;
        for (int t = 0; t < n_trials; t++) {
            Instance inst;
            uint64_t seed = 0x70f3000000000001ULL + (uint64_t)n * 20011ULL + (uint64_t)t * 1299709ULL;
            build_planted_unique_xor3sat(&inst, n, seed);
            if (n == 8 && t == 0) n8_xor_saved = inst;
            SweepResult sr = analyze_instance_gap(&inst);
            sum_dmin += sr.delta_min;
            sum_sstar += sr.s_star;
            sum_tlin += sr.t_linear;
            sum_tloc += sr.t_local;
            geom_inv_d += log(sr.inv_delta);
            geom_tloc += log(sr.t_local);
            if (sr.delta_min < worst_dmin) worst_dmin = sr.delta_min;
            if (sr.max_res > max_res) max_res = sr.max_res;
        }
        double mean_inv_d = exp(geom_inv_d / (double)n_trials);
        double mean_tloc = exp(geom_tloc / (double)n_trials);
        xor3_inv_delta[idx] = mean_inv_d;
        xor3_t_local[idx] = mean_tloc;
        printf("    {\"n\": %d, \"m\": %d, \"states\": %u, \"trials\": %d, "
               "\"mean_s_star\": %.6f, \"mean_delta_min\": %.10f, \"min_delta_min\": %.10f, "
               "\"geom_inv_delta\": %.6f, \"mean_t_linear\": %.6f, "
               "\"geom_t_local\": %.6f, \"mean_t_local\": %.6f, "
               "\"grover_1_414_n\": %.4f, \"montanaro_1_103_n\": %.4f, "
               "\"max_lanczos_residual\": %.3e}%s\n",
               n, n, 1U << n, n_trials,
               sum_sstar / (double)n_trials,
               sum_dmin / (double)n_trials, worst_dmin,
               mean_inv_d, sum_tlin / (double)n_trials,
               mean_tloc, sum_tloc / (double)n_trials,
               pow(sqrt(2.0), (double)n), pow(1.103, (double)n),
               max_res, (idx + 1 < n_count) ? "," : "");
    }
    printf("  ],\n");

    /* Exponential scaling fits */
    double b_horn_inv, r2_horn_inv, b_horn_loc, r2_horn_loc;
    double b_3sat_inv, r2_3sat_inv, b_3sat_loc, r2_3sat_loc;
    double b_xor_inv, r2_xor_inv, b_xor_loc, r2_xor_loc;
    fit_exp_base(ns, horn_inv_delta, n_count, &b_horn_inv, &r2_horn_inv);
    fit_exp_base(ns, horn_t_local, n_count, &b_horn_loc, &r2_horn_loc);
    fit_exp_base(ns, sat3_inv_delta, n_count, &b_3sat_inv, &r2_3sat_inv);
    fit_exp_base(ns, sat3_t_local, n_count, &b_3sat_loc, &r2_3sat_loc);
    fit_exp_base(ns, xor3_inv_delta, n_count, &b_xor_inv, &r2_xor_inv);
    fit_exp_base(ns, xor3_t_local, n_count, &b_xor_loc, &r2_xor_loc);

    printf("  \"scaling_fits\": {\n");
    printf("    \"horn_2sat\": {\"inv_delta_exp_base\": %.6f, \"inv_delta_r2\": %.6f, "
           "\"t_local_exp_base\": %.6f, \"t_local_r2\": %.6f},\n",
           b_horn_inv, r2_horn_inv, b_horn_loc, r2_horn_loc);
    printf("    \"planted_3sat_alpha_4_26\": {\"inv_delta_exp_base\": %.6f, \"inv_delta_r2\": %.6f, "
           "\"t_local_exp_base\": %.6f, \"t_local_r2\": %.6f},\n",
           b_3sat_inv, r2_3sat_inv, b_3sat_loc, r2_3sat_loc);
    printf("    \"planted_xor3sat\": {\"inv_delta_exp_base\": %.6f, \"inv_delta_r2\": %.6f, "
           "\"t_local_exp_base\": %.6f, \"t_local_r2\": %.6f},\n",
           b_xor_inv, r2_xor_inv, b_xor_loc, r2_xor_loc);
    printf("    \"reference_bases\": {\"grover\": 1.414214, \"montanaro\": 1.103000}\n");
    printf("  },\n");

    /* Exact n=8 cross-check payload for independent Python eigensolver */
    static double diag_n8[256];
    double s_checks[5] = {0.0, 0.25, 0.5, 0.75, 1.0};
    printf("  \"n8_crosscheck\": {\n");
    printf("    \"planted_3sat_instance\": ");
    print_instance_json(&n8_3sat_saved);
    printf(",\n");
    count_solutions_and_build_diag(&n8_3sat_saved, diag_n8);
    printf("    \"planted_3sat_spectrum\": [");
    for (int i = 0; i < 5; i++) {
        EigResult er = lanczos_lowest_two(8, s_checks[i], diag_n8, 0x123456789abcdef0ULL);
        if (i > 0) printf(", ");
        printf("{\"s\": %.2f, \"e0\": %.14f, \"e1\": %.14f, \"gap\": %.14f}",
               s_checks[i], er.e0, er.e1, er.gap);
    }
    printf("],\n");

    printf("    \"planted_xor3sat_instance\": ");
    print_instance_json(&n8_xor_saved);
    printf(",\n");
    count_solutions_and_build_diag(&n8_xor_saved, diag_n8);
    printf("    \"planted_xor3sat_spectrum\": [");
    for (int i = 0; i < 5; i++) {
        EigResult er = lanczos_lowest_two(8, s_checks[i], diag_n8, 0x123456789abcdef0ULL);
        if (i > 0) printf(", ");
        printf("{\"s\": %.2f, \"e0\": %.14f, \"e1\": %.14f, \"gap\": %.14f}",
               s_checks[i], er.e0, er.e1, er.gap);
    }
    printf("]\n");
    printf("  }\n");
    printf("}\n");
    return 0;
}
