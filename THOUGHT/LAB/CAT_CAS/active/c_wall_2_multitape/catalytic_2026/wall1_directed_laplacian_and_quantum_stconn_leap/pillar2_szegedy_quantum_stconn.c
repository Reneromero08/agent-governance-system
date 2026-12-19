/*
 * pillar2_szegedy_quantum_stconn.c
 *
 * Exact C99 Quantum Directed STCONN Engine:
 *   1. Bit-exact Szegedy Quantum Walk Statevector Simulator (Standard Absorbing & Stationary-Dual
 *      on the aperiodic lazy Markov chain P_lazy = 0.5*I + 0.5*P)
 *   2. Exact Szegedy Spectral Phase Gap (via Discriminant Singular Values)
 *   3. Belovs St-Connectivity Span-Program Witness Complexity (Symmetrized vs Directed Stationary)
 *
 * Compiles with: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar2_szegedy_quantum_stconn.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define MAX_N 16
#define MAX_DIM (MAX_N * MAX_N)

typedef enum {
    FAM_EULERIAN_EXPANDER = 0,
    FAM_NEAR_EULERIAN_SC = 1,
    FAM_LAYERED_DAG_BACKEDGE = 2,
    FAM_HARD_STCONN_RESET = 3,
    FAM_COUNT = 4
} GraphFamily;

static const char *family_name(GraphFamily fam) {
    switch (fam) {
        case FAM_EULERIAN_EXPANDER:    return "eulerian_expander";
        case FAM_NEAR_EULERIAN_SC:     return "near_eulerian_sc";
        case FAM_LAYERED_DAG_BACKEDGE: return "layered_dag_backedge";
        case FAM_HARD_STCONN_RESET:    return "hard_stconn_reset";
        default:                       return "unknown";
    }
}

static void build_graph(GraphFamily fam, int n, int adj[MAX_N][MAX_N], double P[MAX_N][MAX_N]) {
    int u, v;
    for (u = 0; u < n; u++) {
        for (v = 0; v < n; v++) {
            adj[u][v] = 0;
            P[u][v] = 0.0;
        }
    }
    if (fam == FAM_EULERIAN_EXPANDER) {
        int g[4] = {1, 3, n / 2, (n / 2 + 2) % n};
        for (u = 0; u < n; u++) {
            for (int k = 0; k < 4; k++) {
                adj[u][(u + g[k]) % n] = 1;
            }
        }
    } else if (fam == FAM_NEAR_EULERIAN_SC) {
        for (u = 0; u < n; u++) {
            adj[u][(u + 1) % n] = 1;
            adj[u][(u + n - 1) % n] = 1;
            if ((u % 2) == 0) adj[u][(u + 2) % n] = 1;
            if ((u % 4) == 0) adj[u][(u + 3) % n] = 1;
        }
    } else if (fam == FAM_LAYERED_DAG_BACKEDGE) {
        for (u = 0; u < n - 1; u++) {
            adj[u][u + 1] = 1;
            if (u + 2 < n) adj[u][u + 2] = 1;
            if ((u % 2) == 0 && (u + 3 < n)) adj[u][u + 3] = 1;
        }
        adj[n - 1][0] = 1;
    } else if (fam == FAM_HARD_STCONN_RESET) {
        adj[0][1] = 1;
        for (u = 1; u < n - 1; u++) {
            adj[u][u + 1] = 1;
            adj[u][0] = 1;
        }
        adj[n - 1][0] = 1;
    }
    for (u = 0; u < n; u++) {
        int deg = 0;
        for (v = 0; v < n; v++) deg += adj[u][v];
        for (v = 0; v < n; v++) {
            if (adj[u][v]) P[u][v] = 1.0 / (double)deg;
        }
    }
}

/* Exact Gaussian elimination in long double for A * x = b (m x m). */
static int ld_solve(int m, const long double A_in[MAX_N][MAX_N],
                    const long double b_in[MAX_N], long double x_out[MAX_N]) {
    long double A[MAX_N][MAX_N];
    long double b[MAX_N];
    int i, j, k;
    for (i = 0; i < m; i++) {
        b[i] = b_in[i];
        for (j = 0; j < m; j++) A[i][j] = A_in[i][j];
    }
    for (k = 0; k < m; k++) {
        int piv = k;
        long double maxv = fabsl(A[k][k]);
        for (i = k + 1; i < m; i++) {
            long double v = fabsl(A[i][k]);
            if (v > maxv) {
                maxv = v;
                piv = i;
            }
        }
        if (maxv < 1e-30L) return -1;
        if (piv != k) {
            for (j = k; j < m; j++) {
                long double tmp = A[k][j];
                A[k][j] = A[piv][j];
                A[piv][j] = tmp;
            }
            long double tmp = b[k];
            b[k] = b[piv];
            b[piv] = tmp;
        }
        long double diag = A[k][k];
        for (i = k + 1; i < m; i++) {
            long double fac = A[i][k] / diag;
            A[i][k] = 0.0L;
            for (j = k + 1; j < m; j++) A[i][j] -= fac * A[k][j];
            b[i] -= fac * b[k];
        }
    }
    for (i = m - 1; i >= 0; i--) {
        long double s = b[i];
        for (k = i + 1; k < m; k++) s -= A[i][k] * x_out[k];
        x_out[i] = s / A[i][i];
    }
    return 0;
}

/* Compute exact stationary distribution pi of row-stochastic P. */
static void compute_stationary(int n, const double P[MAX_N][MAX_N], double pi[MAX_N]) {
    long double A[MAX_N][MAX_N];
    long double b[MAX_N];
    long double x[MAX_N];
    int i, j;
    for (i = 0; i < n; i++) {
        b[i] = 0.0L;
        for (j = 0; j < n; j++) {
            A[i][j] = (long double)P[j][i] - ((i == j) ? 1.0L : 0.0L);
        }
    }
    for (j = 0; j < n; j++) A[n - 1][j] = 1.0L;
    b[n - 1] = 1.0L;
    ld_solve(n, A, b, x);
    for (i = 0; i < n; i++) pi[i] = (double)x[i];
}

/* Compute exact max singular value of m x m matrix M via Jacobi on M^T M in long double. */
static long double ld_max_sigma(int m, const long double M[MAX_N][MAX_N]) {
    long double G[MAX_N][MAX_N];
    int i, j, k, iter;
    for (i = 0; i < m; i++) {
        for (j = i; j < m; j++) {
            long double s = 0.0L;
            for (k = 0; k < m; k++) s += M[k][i] * M[k][j];
            G[i][j] = s;
            G[j][i] = s;
        }
    }
    int max_iters = 60 * m * m;
    for (iter = 0; iter < max_iters; iter++) {
        int p = 0, q = 1;
        long double max_off = 0.0L;
        for (i = 0; i < m; i++) {
            for (j = i + 1; j < m; j++) {
                long double v = fabsl(G[i][j]);
                if (v > max_off) {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off < 1e-26L) break;
        long double app = G[p][p], aqq = G[q][q], apq = G[p][q];
        long double tau = (aqq - app) / (2.0L * apq);
        long double t = (tau >= 0.0L)
            ? (1.0L / (tau + sqrtl(1.0L + tau * tau)))
            : (-1.0L / (-tau + sqrtl(1.0L + tau * tau)));
        long double c = 1.0L / sqrtl(1.0L + t * t);
        long double s = t * c;
        for (i = 0; i < m; i++) {
            if (i != p && i != q) {
                long double gip = G[i][p], giq = G[i][q];
                G[i][p] = c * gip - s * giq;
                G[p][i] = G[i][p];
                G[i][q] = s * gip + c * giq;
                G[q][i] = G[i][q];
            }
        }
        G[p][p] = c * c * app - 2.0L * s * c * apq + s * s * aqq;
        G[q][q] = s * s * app + 2.0L * s * c * apq + c * c * aqq;
        G[p][q] = 0.0L;
        G[q][p] = 0.0L;
    }
    long double max_ev = 0.0L;
    for (i = 0; i < m; i++) {
        if (G[i][i] > max_ev) max_ev = G[i][i];
    }
    return sqrtl(max_ev);
}

/* Effective resistance R_eff(0, n-1) on an undirected weighted graph with conductances C[u][v] = C[v][u]. */
static double compute_effective_resistance(int n, const double C[MAX_N][MAX_N]) {
    int m = n - 1;
    long double L[MAX_N][MAX_N];
    long double b[MAX_N];
    long double phi[MAX_N];
    int i, j;
    for (i = 0; i < m; i++) {
        long double deg = 0.0L;
        for (j = 0; j < n; j++) {
            if (j != i) deg += (long double)C[i][j];
        }
        for (j = 0; j < m; j++) {
            L[i][j] = (i == j) ? deg : -(long double)C[i][j];
        }
        b[i] = (i == 0) ? 1.0L : 0.0L;
    }
    ld_solve(m, L, b, phi);
    return (double)phi[0];
}

/* Apply reflection R_A = 2 Pi_A - I where Pi_A projects onto |phi_u> = sum_v sqrt(P'[u][v]) |u, v>. */
static void apply_RA(int n, const double sqrtP[MAX_N][MAX_N],
                     double re[MAX_DIM], double im[MAX_DIM]) {
    for (int u = 0; u < n; u++) {
        double dot_re = 0.0, dot_im = 0.0;
        for (int v = 0; v < n; v++) {
            int idx = u * n + v;
            dot_re += sqrtP[u][v] * re[idx];
            dot_im += sqrtP[u][v] * im[idx];
        }
        for (int v = 0; v < n; v++) {
            int idx = u * n + v;
            re[idx] = 2.0 * dot_re * sqrtP[u][v] - re[idx];
            im[idx] = 2.0 * dot_im * sqrtP[u][v] - im[idx];
        }
    }
}

/* Apply swap operator S |u, v> = |v, u>. */
static void apply_swap(int n, double re[MAX_DIM], double im[MAX_DIM]) {
    for (int u = 0; u < n; u++) {
        for (int v = u + 1; v < n; v++) {
            int i1 = u * n + v;
            int i2 = v * n + u;
            double tr = re[i1]; re[i1] = re[i2]; re[i2] = tr;
            double ti = im[i1]; im[i1] = im[i2]; im[i2] = ti;
        }
    }
}

/* Apply dual reflection R_B^* = 2 Pi_B^* - I where |psi^*_v> = sum_u sqrt(P_star[v][u]) |u, v>. */
static void apply_RB_star(int n, const double sqrtPstar[MAX_N][MAX_N],
                          double re[MAX_DIM], double im[MAX_DIM]) {
    for (int v = 0; v < n; v++) {
        double dot_re = 0.0, dot_im = 0.0;
        for (int u = 0; u < n; u++) {
            int idx = u * n + v;
            dot_re += sqrtPstar[v][u] * re[idx];
            dot_im += sqrtPstar[v][u] * im[idx];
        }
        for (int u = 0; u < n; u++) {
            int idx = u * n + v;
            re[idx] = 2.0 * dot_re * sqrtPstar[v][u] - re[idx];
            im[idx] = 2.0 * dot_im * sqrtPstar[v][u] - im[idx];
        }
    }
}

int main(void) {
    const int ns[] = {8, 10, 12, 14, 16};
    const int num_ns = (int)(sizeof(ns) / sizeof(ns[0]));

    printf("{\n");
    printf("  \"pillar\": \"pillar2_szegedy_quantum_stconn\",\n");
    printf("  \"results\": [\n");

    int first_entry = 1;
    for (int ni = 0; ni < num_ns; ni++) {
        int n = ns[ni];
        int dim = n * n;
        int m = n - 1;
        int T = 4 * n * n;

        for (int fi = 0; fi < FAM_COUNT; fi++) {
            GraphFamily fam = (GraphFamily)fi;
            int adj[MAX_N][MAX_N];
            double P[MAX_N][MAX_N];
            double P_lazy[MAX_N][MAX_N];
            double P_abs[MAX_N][MAX_N];
            double pi[MAX_N];
            double P_star[MAX_N][MAX_N];
            double sqrtP_abs[MAX_N][MAX_N];
            double sqrtP_star[MAX_N][MAX_N];

            build_graph(fam, n, adj, P);
            compute_stationary(n, P, pi);

            /* Lazy walk P_lazy = 0.5*I + 0.5*P (same stationary pi, aperiodic, no trivial fixed edges) */
            for (int u = 0; u < n; u++) {
                for (int v = 0; v < n; v++) {
                    P_lazy[u][v] = 0.5 * ((u == v) ? 1.0 : 0.0) + 0.5 * P[u][v];
                }
            }
            for (int u = 0; u < n; u++) {
                for (int v = 0; v < n; v++) {
                    P_abs[u][v] = (u == n - 1) ? ((v == n - 1) ? 1.0 : 0.0) : P_lazy[u][v];
                    P_star[v][u] = (pi[v] > 0.0) ? (pi[u] * P_lazy[u][v] / pi[v]) : 0.0;
                    sqrtP_abs[u][v] = sqrt(P_abs[u][v]);
                    sqrtP_star[v][u] = sqrt(P_star[v][u]);
                }
            }

            /* 1. Exact classical expected hitting time T_C for P_lazy from (I - P_lazy_sub) tau = 1 */
            long double Lsub[MAX_N][MAX_N], rhs1[MAX_N], tau[MAX_N];
            for (int i = 0; i < m; i++) {
                rhs1[i] = 1.0L;
                for (int j = 0; j < m; j++) {
                    Lsub[i][j] = ((i == j) ? 1.0L : 0.0L) - (long double)P_lazy[i][j];
                }
            }
            ld_solve(m, Lsub, rhs1, tau);
            double c_expected_hit_time = (double)tau[0];

            /* Classical absorbing walk probability at step T */
            double dist[MAX_N], dist_next[MAX_N];
            for (int u = 0; u < n; u++) dist[u] = (u == 0) ? 1.0 : 0.0;
            for (int step = 0; step < T; step++) {
                for (int v = 0; v < n; v++) dist_next[v] = 0.0;
                for (int u = 0; u < n; u++) {
                    for (int v = 0; v < n; v++) {
                        dist_next[v] += dist[u] * P_abs[u][v];
                    }
                }
                for (int v = 0; v < n; v++) dist[v] = dist_next[v];
            }
            double c_hit_prob_at_T = dist[n - 1];

            /* 2. Standard Bipartite Absorbing Szegedy Walk: W_std = S R_A S R_A */
            double std_re[MAX_DIM], std_im[MAX_DIM];
            for (int i = 0; i < dim; i++) { std_re[i] = 0.0; std_im[i] = 0.0; }
            for (int v = 0; v < n; v++) std_re[0 * n + v] = sqrtP_abs[0][v];

            double std_peak_hit = 0.0, std_sum_hit = 0.0;
            for (int step = 1; step <= T; step++) {
                apply_RA(n, sqrtP_abs, std_re, std_im);
                apply_swap(n, std_re, std_im);
                apply_RA(n, sqrtP_abs, std_re, std_im);
                apply_swap(n, std_re, std_im);

                double phit = 0.0;
                for (int v = 0; v < n; v++) {
                    int idx = (n - 1) * n + v;
                    phit += std_re[idx] * std_re[idx] + std_im[idx] * std_im[idx];
                }
                if (phit > std_peak_hit) std_peak_hit = phit;
                std_sum_hit += phit;
            }
            double std_avg_hit = std_sum_hit / (double)T;

            /* 3. Stationary-Dual Absorbing Szegedy Walk: W_dual = R_B^* R_A */
            double dual_re[MAX_DIM], dual_im[MAX_DIM];
            double snap20_re[MAX_DIM], snap20_im[MAX_DIM];
            for (int i = 0; i < dim; i++) {
                dual_re[i] = 0.0;
                dual_im[i] = 0.0;
                snap20_re[i] = 0.0;
                snap20_im[i] = 0.0;
            }
            for (int v = 0; v < n; v++) dual_re[0 * n + v] = sqrtP_abs[0][v];

            double dual_peak_hit = 0.0, dual_sum_hit = 0.0;
            double max_norm_drift = 0.0;
            int dual_first_hit_005 = -1;

            for (int step = 1; step <= T; step++) {
                apply_RA(n, sqrtP_abs, dual_re, dual_im);
                apply_RB_star(n, sqrtP_star, dual_re, dual_im);

                double norm2 = 0.0, phit = 0.0;
                for (int i = 0; i < dim; i++) {
                    norm2 += dual_re[i] * dual_re[i] + dual_im[i] * dual_im[i];
                }
                double drift = fabs(sqrt(norm2) - 1.0);
                if (drift > max_norm_drift) max_norm_drift = drift;

                for (int v = 0; v < n; v++) {
                    int idx = (n - 1) * n + v;
                    phit += dual_re[idx] * dual_re[idx] + dual_im[idx] * dual_im[idx];
                }
                if (phit > dual_peak_hit) dual_peak_hit = phit;
                dual_sum_hit += phit;
                if (dual_first_hit_005 < 0 && phit >= 0.05) {
                    dual_first_hit_005 = step;
                }
                if (n == 8 && step == 20) {
                    for (int i = 0; i < dim; i++) {
                        snap20_re[i] = dual_re[i];
                        snap20_im[i] = dual_im[i];
                    }
                }
            }
            double dual_avg_hit = dual_sum_hit / (double)T;

            /* 4. Exact Szegedy Spectral Phase Gap from Discriminant D_sub[u][v] = sqrt(P_abs[u][v] * P_star[v][u]) */
            long double D_sub[MAX_N][MAX_N];
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < m; j++) {
                    D_sub[i][j] = sqrtl((long double)P_abs[i][j] * (long double)P_star[j][i]);
                }
            }
            long double sigma_max_D = ld_max_sigma(m, D_sub);
            if (sigma_max_D > 1.0L) sigma_max_D = 1.0L;
            long double delta_szegedy_ld = acosl(sigma_max_D);
            double delta_szegedy = (double)delta_szegedy_ld;
            double q_spectral_hit_time = (delta_szegedy > 1e-15) ? (1.0 / delta_szegedy) : 1e15;

            /* 5. Belovs Span-Program Witness Complexity:
             *    (a) Undirected-symmetrized conductance (unit weight on A | A^T)
             *    (b) Directed stationary conductance c_dir(u, v) = 0.5 * (pi[u]*P[u][v] + pi[v]*P[v][u])
             */
            double C_sym[MAX_N][MAX_N], C_dir[MAX_N][MAX_N];
            int undirected_edges = 0;
            for (int u = 0; u < n; u++) {
                for (int v = 0; v < n; v++) {
                    C_sym[u][v] = (u != v && (adj[u][v] || adj[v][u])) ? 1.0 : 0.0;
                    if (u < v && C_sym[u][v] > 0.0) undirected_edges++;
                    C_dir[u][v] = (u != v) ? 0.5 * (pi[u] * P[u][v] + pi[v] * P[v][u]) : 0.0;
                }
            }
            double r_eff_sym = compute_effective_resistance(n, C_sym);
            double w_belovs_sym = sqrt((double)undirected_edges * r_eff_sym);
            double r_eff_dir = compute_effective_resistance(n, C_dir);
            double w_belovs_dir = sqrt(r_eff_dir);

            if (!first_entry) printf(",\n");
            first_entry = 0;
            printf("    {\n");
            printf("      \"n\": %d,\n", n);
            printf("      \"family\": \"%s\",\n", family_name(fam));
            printf("      \"T_steps\": %d,\n", T);
            printf("      \"pi_sink\": %.12e,\n", pi[n - 1]);
            printf("      \"c_expected_hit_time\": %.12e,\n", c_expected_hit_time);
            printf("      \"c_hit_prob_at_T\": %.12e,\n", c_hit_prob_at_T);
            printf("      \"std_szegedy_peak_hit\": %.12e,\n", std_peak_hit);
            printf("      \"std_szegedy_avg_hit\": %.12e,\n", std_avg_hit);
            printf("      \"dual_szegedy_peak_hit\": %.12e,\n", dual_peak_hit);
            printf("      \"dual_szegedy_avg_hit\": %.12e,\n", dual_avg_hit);
            printf("      \"dual_first_hit_005_step\": %d,\n", dual_first_hit_005);
            printf("      \"max_unitarity_drift\": %.6e,\n", max_norm_drift);
            printf("      \"discriminant_sigma_max\": %.15f,\n", (double)sigma_max_D);
            printf("      \"delta_szegedy\": %.12e,\n", delta_szegedy);
            printf("      \"q_spectral_hit_time\": %.12e,\n", q_spectral_hit_time);
            printf("      \"classical_to_quantum_ratio\": %.6f,\n", c_expected_hit_time / q_spectral_hit_time);
            printf("      \"belovs_r_eff_sym\": %.12e,\n", r_eff_sym);
            printf("      \"belovs_witness_sym\": %.12e,\n", w_belovs_sym);
            printf("      \"belovs_r_eff_dir\": %.12e,\n", r_eff_dir);
            printf("      \"belovs_witness_dir\": %.12e", w_belovs_dir);

            if (n == 8) {
                printf(",\n      \"dual_state_t20_re\": [");
                for (int i = 0; i < dim; i++) {
                    printf("%s%.15e", (i > 0) ? ", " : "", snap20_re[i]);
                }
                printf("],\n      \"dual_state_t20_im\": [");
                for (int i = 0; i < dim; i++) {
                    printf("%s%.15e", (i > 0) ? ", " : "", snap20_im[i]);
                }
                printf("]\n");
            } else {
                printf("\n");
            }
            printf("    }");
        }
    }
    printf("\n  ]\n");
    printf("}\n");
    return 0;
}
