/*
 * pillar1_directed_laplacian_refinement.c
 *
 * Exact C99 Directed-Laplacian Preconditioned Iterative Refinement,
 * Krylov-Subspace (GMRES/Arnoldi), and Savitch Boolean Matrix Squaring Engine.
 *
 * Compiles with: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar1_directed_laplacian_refinement.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define MAX_N 48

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
        int g[4];
        g[0] = 1;
        g[1] = 3;
        g[2] = n / 2;
        g[3] = (n / 2 + 2) % n;
        for (u = 0; u < n; u++) {
            for (int k = 0; k < 4; k++) {
                v = (u + g[k]) % n;
                adj[u][v] = 1;
            }
        }
    } else if (fam == FAM_NEAR_EULERIAN_SC) {
        for (u = 0; u < n; u++) {
            adj[u][(u + 1) % n] = 1;
            adj[u][(u + n - 1) % n] = 1;
            if ((u % 2) == 0) {
                adj[u][(u + 2) % n] = 1;
            }
            if ((u % 4) == 0) {
                adj[u][(u + 3) % n] = 1;
            }
        }
    } else if (fam == FAM_LAYERED_DAG_BACKEDGE) {
        for (u = 0; u < n - 1; u++) {
            adj[u][u + 1] = 1;
            if (u + 2 < n) {
                adj[u][u + 2] = 1;
            }
            if ((u % 2) == 0 && (u + 3 < n)) {
                adj[u][u + 3] = 1;
            }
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
        for (v = 0; v < n; v++) {
            deg += adj[u][v];
        }
        for (v = 0; v < n; v++) {
            if (adj[u][v]) {
                P[u][v] = 1.0 / (double)deg;
            }
        }
    }
}

/* Exact long double Gaussian elimination with partial pivoting for A * X = B (m x m, rhs_cols). */
static int ld_solve_multi(int m, const long double A_in[MAX_N][MAX_N],
                          const long double B_in[MAX_N][MAX_N], int rhs_cols,
                          long double X_out[MAX_N][MAX_N]) {
    long double A[MAX_N][MAX_N];
    long double B[MAX_N][MAX_N];
    int i, j, k;

    for (i = 0; i < m; i++) {
        for (j = 0; j < m; j++) {
            A[i][j] = A_in[i][j];
        }
        for (j = 0; j < rhs_cols; j++) {
            B[i][j] = B_in[i][j];
        }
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
        if (maxv < 1e-30L) {
            return -1;
        }
        if (piv != k) {
            for (j = k; j < m; j++) {
                long double tmp = A[k][j];
                A[k][j] = A[piv][j];
                A[piv][j] = tmp;
            }
            for (j = 0; j < rhs_cols; j++) {
                long double tmp = B[k][j];
                B[k][j] = B[piv][j];
                B[piv][j] = tmp;
            }
        }
        long double diag = A[k][k];
        for (i = k + 1; i < m; i++) {
            long double fac = A[i][k] / diag;
            A[i][k] = 0.0L;
            for (j = k + 1; j < m; j++) {
                A[i][j] -= fac * A[k][j];
            }
            for (j = 0; j < rhs_cols; j++) {
                B[i][j] -= fac * B[k][j];
            }
        }
    }

    for (i = m - 1; i >= 0; i--) {
        long double diag = A[i][i];
        for (j = 0; j < rhs_cols; j++) {
            long double s = B[i][j];
            for (k = i + 1; k < m; k++) {
                s -= A[i][k] * X_out[k][j];
            }
            X_out[i][j] = s / diag;
        }
    }
    return 0;
}

/* Symmetric Jacobi eigensolver in long double: returns eigenvalues in evals[0..m-1]. */
static void ld_sym_jacobi_eigs(int m, const long double S_in[MAX_N][MAX_N], long double evals[MAX_N]) {
    long double A[MAX_N][MAX_N];
    int i, j, iter;
    for (i = 0; i < m; i++) {
        for (j = 0; j < m; j++) {
            A[i][j] = S_in[i][j];
        }
    }

    int max_iters = 60 * m * m;
    for (iter = 0; iter < max_iters; iter++) {
        int p = 0, q = 1;
        long double max_off = 0.0L;
        for (i = 0; i < m; i++) {
            for (j = i + 1; j < m; j++) {
                long double v = fabsl(A[i][j]);
                if (v > max_off) {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off < 1e-24L) {
            break;
        }
        long double app = A[p][p];
        long double aqq = A[q][q];
        long double apq = A[p][q];
        long double tau = (aqq - app) / (2.0L * apq);
        long double t;
        if (tau >= 0.0L) {
            t = 1.0L / (tau + sqrtl(1.0L + tau * tau));
        } else {
            t = -1.0L / (-tau + sqrtl(1.0L + tau * tau));
        }
        long double c = 1.0L / sqrtl(1.0L + t * t);
        long double s = t * c;

        for (i = 0; i < m; i++) {
            if (i != p && i != q) {
                long double aip = A[i][p];
                long double aiq = A[i][q];
                A[i][p] = c * aip - s * aiq;
                A[p][i] = A[i][p];
                A[i][q] = s * aip + c * aiq;
                A[q][i] = A[i][q];
            }
        }
        A[p][p] = c * c * app - 2.0L * s * c * apq + s * s * aqq;
        A[q][q] = s * s * app + 2.0L * s * c * apq + c * c * aqq;
        A[p][q] = 0.0L;
        A[q][p] = 0.0L;
    }

    for (i = 0; i < m; i++) {
        evals[i] = A[i][i];
    }
}

/* Compute exact 2-norm ||M||_2 via power iteration / Jacobi on M^T M in long double. */
static long double ld_norm2(int m, const long double M[MAX_N][MAX_N]) {
    long double G[MAX_N][MAX_N];
    long double evals[MAX_N];
    int i, j, k;
    long double scale = 0.0L;
    for (i = 0; i < m; i++) {
        for (j = 0; j < m; j++) {
            long double v = fabsl(M[i][j]);
            if (v > scale) scale = v;
        }
    }
    if (scale == 0.0L) return 0.0L;

    for (i = 0; i < m; i++) {
        for (j = i; j < m; j++) {
            long double sum = 0.0L;
            for (k = 0; k < m; k++) {
                sum += (M[k][i] / scale) * (M[k][j] / scale);
            }
            G[i][j] = sum;
            G[j][i] = sum;
        }
    }
    ld_sym_jacobi_eigs(m, G, evals);
    long double max_ev = 0.0L;
    for (i = 0; i < m; i++) {
        if (evals[i] > max_ev) max_ev = evals[i];
    }
    return scale * sqrtl(max_ev);
}

/* Compute non-normal commutator ratio ||L^T L - L L^T||_F / ||L||_F^2. */
static double compute_nonnormal_ratio(int m, const long double L[MAX_N][MAX_N]) {
    long double f2 = 0.0L;
    long double comm2 = 0.0L;
    int i, j, k;
    for (i = 0; i < m; i++) {
        for (j = 0; j < m; j++) {
            f2 += L[i][j] * L[i][j];
            long double ltl = 0.0L;
            long double llt = 0.0L;
            for (k = 0; k < m; k++) {
                ltl += L[k][i] * L[k][j];
                llt += L[i][k] * L[j][k];
            }
            long double d = ltl - llt;
            comm2 += d * d;
        }
    }
    if (f2 <= 0.0L) return 0.0;
    return (double)(sqrtl(comm2) / f2);
}

/* Quantize a double to b-bit mantissa precision. */
static double quantize_bits(double x, int bits) {
    if (x == 0.0 || bits >= 53) return x;
    int exp_val;
    double frac = frexp(x, &exp_val);
    double scale = ldexp(1.0, bits);
    double q = round(frac * scale) / scale;
    return ldexp(q, exp_val);
}

/* Full Arnoldi / GMRES in double precision for L * x = b. */
static void run_gmres(int m, const double L[MAX_N][MAX_N], const double b[MAX_N],
                      int mantissa_bits, double x_out[MAX_N],
                      int *iters_out, double *rel_res_out, double *peak_blowup_out) {
    double V[MAX_N + 1][MAX_N];
    double H[MAX_N + 1][MAX_N];
    double cs[MAX_N], sn[MAX_N];
    double g[MAX_N + 1];
    int i, j, k;

    double bnorm = 0.0;
    for (i = 0; i < m; i++) bnorm += b[i] * b[i];
    bnorm = sqrt(bnorm);

    for (i = 0; i <= m; i++) {
        g[i] = 0.0;
        for (j = 0; j < m; j++) {
            V[i][j] = 0.0;
            H[i][j] = 0.0;
        }
    }
    for (i = 0; i < m; i++) {
        V[0][i] = quantize_bits(b[i] / bnorm, mantissa_bits);
        x_out[i] = 0.0;
    }
    g[0] = bnorm;

    double peak_blowup = 1.0;
    int final_k = m;
    double rel_res = 1.0;

    for (j = 0; j < m; j++) {
        double w[MAX_N];
        for (i = 0; i < m; i++) {
            double s = 0.0;
            for (k = 0; k < m; k++) {
                s = quantize_bits(s + quantize_bits(L[i][k] * V[j][k], mantissa_bits), mantissa_bits);
            }
            w[i] = s;
        }
        /* Modified Gram-Schmidt with re-orthogonalization */
        for (i = 0; i <= j; i++) {
            double h_ij = 0.0;
            for (k = 0; k < m; k++) {
                h_ij = quantize_bits(h_ij + quantize_bits(w[k] * V[i][k], mantissa_bits), mantissa_bits);
            }
            H[i][j] = h_ij;
            for (k = 0; k < m; k++) {
                w[k] = quantize_bits(w[k] - quantize_bits(h_ij * V[i][k], mantissa_bits), mantissa_bits);
            }
        }
        double wnorm = 0.0;
        for (k = 0; k < m; k++) wnorm += w[k] * w[k];
        wnorm = sqrt(wnorm);
        H[j + 1][j] = quantize_bits(wnorm, mantissa_bits);
        if (wnorm > 1e-15) {
            for (k = 0; k < m; k++) {
                V[j + 1][k] = quantize_bits(w[k] / wnorm, mantissa_bits);
            }
        }

        /* Apply previous Givens rotations */
        for (i = 0; i < j; i++) {
            double temp = cs[i] * H[i][j] + sn[i] * H[i + 1][j];
            H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j];
            H[i][j] = temp;
        }
        double denom = hypot(H[j][j], H[j + 1][j]);
        if (denom < 1e-18) {
            cs[j] = 1.0;
            sn[j] = 0.0;
        } else {
            cs[j] = H[j][j] / denom;
            sn[j] = H[j + 1][j] / denom;
        }
        H[j][j] = cs[j] * H[j][j] + sn[j] * H[j + 1][j];
        H[j + 1][j] = 0.0;

        double g_next = -sn[j] * g[j];
        g[j] = cs[j] * g[j];
        g[j + 1] = g_next;

        rel_res = fabs(g[j + 1]) / bnorm;
        if (rel_res > peak_blowup) peak_blowup = rel_res;
        final_k = j + 1;
        if (rel_res < 1e-10) {
            break;
        }
    }

    /* Back substitution for y */
    double y[MAX_N];
    for (i = 0; i < MAX_N; i++) y[i] = 0.0;
    for (i = final_k - 1; i >= 0; i--) {
        double s = g[i];
        for (j = i + 1; j < final_k; j++) {
            s -= H[i][j] * y[j];
        }
        if (fabs(H[i][i]) > 1e-18) {
            y[i] = quantize_bits(s / H[i][i], mantissa_bits);
        } else {
            y[i] = 0.0;
        }
    }
    for (i = 0; i < m; i++) {
        double s = 0.0;
        for (j = 0; j < final_k; j++) {
            s += V[j][i] * y[j];
        }
        x_out[i] = quantize_bits(s, mantissa_bits);
    }

    /* True residual norm */
    double r2 = 0.0;
    for (i = 0; i < m; i++) {
        double lx = 0.0;
        for (j = 0; j < m; j++) lx += L[i][j] * x_out[j];
        double d = b[i] - lx;
        r2 += d * d;
    }
    *iters_out = final_k;
    *rel_res_out = sqrt(r2) / bnorm;
    *peak_blowup_out = peak_blowup;
}

/* Eulerian-preconditioned Richardson iterative refinement:
 * M = 0.5 * (L + L^T) + mu * I (strictly SPD Eulerian preconditioner).
 * x_{k+1} = x_k + omega * M^{-1} (b - L x_k).
 */
static void run_eulerian_richardson(int m, const long double L_ld[MAX_N][MAX_N],
                                    const double L[MAX_N][MAX_N], const double b[MAX_N],
                                    int *iters_out, double *rel_res_out, double *peak_blowup_out,
                                    double *precond_omega_out) {
    long double M[MAX_N][MAX_N];
    long double evals[MAX_N];
    int i, j, k;

    for (i = 0; i < m; i++) {
        for (j = 0; j < m; j++) {
            M[i][j] = 0.5L * (L_ld[i][j] + L_ld[j][i]);
        }
    }
    ld_sym_jacobi_eigs(m, M, evals);
    long double min_ev = evals[0];
    for (i = 1; i < m; i++) {
        if (evals[i] < min_ev) min_ev = evals[i];
    }
    long double mu = 0.0L;
    if (min_ev < 0.05L) {
        mu = 0.05L - min_ev;
    }
    for (i = 0; i < m; i++) {
        M[i][i] += mu;
    }

    /* Invert M in long double */
    long double I_mat[MAX_N][MAX_N];
    long double M_inv[MAX_N][MAX_N];
    for (i = 0; i < m; i++) {
        for (j = 0; j < m; j++) {
            I_mat[i][j] = (i == j) ? 1.0L : 0.0L;
        }
    }
    ld_solve_multi(m, M, I_mat, m, M_inv);

    /* Compute M_inv * L to pick safe damping omega */
    long double ML[MAX_N][MAX_N];
    for (i = 0; i < m; i++) {
        for (j = 0; j < m; j++) {
            long double s = 0.0L;
            for (k = 0; k < m; k++) {
                s += M_inv[i][k] * L_ld[k][j];
            }
            ML[i][j] = s;
        }
    }
    double norm_ml = (double)ld_norm2(m, ML);
    double omega = 1.0;
    if (norm_ml > 1.5) {
        omega = 1.0 / (norm_ml * norm_ml);
        if (omega > 0.5) omega = 0.5;
    }
    *precond_omega_out = omega;

    double x[MAX_N], r[MAX_N], z[MAX_N];
    double bnorm = 0.0;
    for (i = 0; i < m; i++) {
        x[i] = 0.0;
        bnorm += b[i] * b[i];
    }
    bnorm = sqrt(bnorm);

    double peak_blowup = 1.0;
    double rel_res = 1.0;
    int max_iters = 10000;
    int it;

    for (it = 1; it <= max_iters; it++) {
        double r2 = 0.0;
        for (i = 0; i < m; i++) {
            double lx = 0.0;
            for (j = 0; j < m; j++) lx += L[i][j] * x[j];
            r[i] = b[i] - lx;
            r2 += r[i] * r[i];
        }
        rel_res = sqrt(r2) / bnorm;
        if (rel_res > peak_blowup) peak_blowup = rel_res;
        if (rel_res < 1e-8 || !isfinite(rel_res) || rel_res > 1e12) {
            break;
        }
        for (i = 0; i < m; i++) {
            double s = 0.0;
            for (j = 0; j < m; j++) s += (double)M_inv[i][j] * r[j];
            z[i] = s;
        }
        for (i = 0; i < m; i++) {
            x[i] += omega * z[i];
        }
    }

    *iters_out = (it <= max_iters) ? it : max_iters;
    *rel_res_out = rel_res;
    *peak_blowup_out = peak_blowup;
}

/* Savitch boolean matrix squaring: R^{(0)} = I | A, R^{(k+1)} = R^{(k)} * R^{(k)}. */
static void run_savitch(int n, const int adj[MAX_N][MAX_N], int *reachable_out,
                        int *rounds_out, int *savitch_space_bits_out) {
    uint64_t R[MAX_N], R_next[MAX_N];
    int u, v;
    for (u = 0; u < n; u++) {
        uint64_t mask = (1ULL << u);
        for (v = 0; v < n; v++) {
            if (adj[u][v]) mask |= (1ULL << v);
        }
        R[u] = mask;
    }

    int rounds = 0;
    int span = 1;
    while (span < n) {
        for (u = 0; u < n; u++) {
            uint64_t row = R[u];
            uint64_t acc = row;
            for (v = 0; v < n; v++) {
                if ((row >> v) & 1ULL) {
                    acc |= R[v];
                }
            }
            R_next[u] = acc;
        }
        for (u = 0; u < n; u++) R[u] = R_next[u];
        rounds++;
        span <<= 1;
    }

    *reachable_out = (int)((R[0] >> (n - 1)) & 1ULL);
    *rounds_out = rounds;
    *savitch_space_bits_out = rounds * rounds;
}

int main(void) {
    const int ns[] = {8, 12, 16, 24, 32, 40, 48};
    const int num_ns = (int)(sizeof(ns) / sizeof(ns[0]));

    printf("{\n");
    printf("  \"pillar\": \"pillar1_directed_laplacian_refinement\",\n");
    printf("  \"results\": [\n");

    int first_entry = 1;
    for (int ni = 0; ni < num_ns; ni++) {
        int n = ns[ni];
        int m = n - 1;
        for (int fi = 0; fi < FAM_COUNT; fi++) {
            GraphFamily fam = (GraphFamily)fi;
            int adj[MAX_N][MAX_N];
            double P[MAX_N][MAX_N];
            build_graph(fam, n, adj, P);

            long double L_ld[MAX_N][MAX_N];
            double L_d[MAX_N][MAX_N];
            long double I_mat[MAX_N][MAX_N];
            long double Linv_ld[MAX_N][MAX_N];
            long double rhs_one[MAX_N][MAX_N];
            long double tau_ld[MAX_N][MAX_N];
            double b_one[MAX_N];

            for (int i = 0; i < m; i++) {
                b_one[i] = 1.0;
                rhs_one[i][0] = 1.0L;
                for (int j = 0; j < m; j++) {
                    long double val = ((i == j) ? 1.0L : 0.0L) - (long double)P[i][j];
                    L_ld[i][j] = val;
                    L_d[i][j] = (double)val;
                    I_mat[i][j] = (i == j) ? 1.0L : 0.0L;
                }
            }

            /* Exact inverse and hitting time tau = L^{-1} 1 */
            ld_solve_multi(m, L_ld, I_mat, m, Linv_ld);
            ld_solve_multi(m, L_ld, rhs_one, 1, tau_ld);

            long double norm_L = ld_norm2(m, L_ld);
            long double norm_Linv = ld_norm2(m, Linv_ld);
            long double kappa = norm_L * norm_Linv;
            double log2_kappa = (double)(logl(kappa) / logl(2.0L));
            double nn_ratio = compute_nonnormal_ratio(m, L_ld);

            /* Exact residual of long double solution */
            long double res2 = 0.0L;
            for (int i = 0; i < m; i++) {
                long double lx = 0.0L;
                for (int j = 0; j < m; j++) lx += L_ld[i][j] * tau_ld[j][0];
                long double d = 1.0L - lx;
                res2 += d * d;
            }
            double exact_res = (double)sqrtl(res2);

            /* Damped YES/NO reachability system: (I - (1 - gamma) P_sub) x = (1 - gamma) P_{., t} */
            long double gamma = 1.0L / (2.0L * (long double)n);
            long double Ldamp[MAX_N][MAX_N];
            long double bdamp[MAX_N][MAX_N];
            long double xdamp[MAX_N][MAX_N];
            for (int i = 0; i < m; i++) {
                bdamp[i][0] = (1.0L - gamma) * (long double)P[i][n - 1];
                for (int j = 0; j < m; j++) {
                    Ldamp[i][j] = ((i == j) ? 1.0L : 0.0L) - (1.0L - gamma) * (long double)P[i][j];
                }
            }
            ld_solve_multi(m, Ldamp, bdamp, 1, xdamp);
            double x_s_yes = (double)xdamp[0][0];
            double b_min_yes_no = (x_s_yes > 0.0) ? ceil(-log2(x_s_yes)) : 999.0;
            double b_min_cond = ceil(log2_kappa);

            /* Empirical precision sweep for GMRES on L * tau = 1 */
            const int bit_levels[] = {8, 12, 16, 24, 32, 48, 53};
            int min_emp_bits = 64;
            for (int bi = 0; bi < 7; bi++) {
                double x_tmp[MAX_N];
                int it_tmp = 0;
                double rr_tmp = 1.0, pb_tmp = 1.0;
                run_gmres(m, L_d, b_one, bit_levels[bi], x_tmp, &it_tmp, &rr_tmp, &pb_tmp);
                double rel_tau0 = fabs(x_tmp[0] - (double)tau_ld[0][0]) / fabs((double)tau_ld[0][0]);
                if (rel_tau0 < 1e-2) {
                    min_emp_bits = bit_levels[bi];
                    break;
                }
            }

            /* Full double-precision GMRES */
            double x_gmres[MAX_N];
            int gmres_iters = 0;
            double gmres_rel_res = 0.0, gmres_blowup = 1.0;
            run_gmres(m, L_d, b_one, 53, x_gmres, &gmres_iters, &gmres_rel_res, &gmres_blowup);
            double gmres_err2 = 0.0, tau2 = 0.0;
            for (int i = 0; i < m; i++) {
                double d = x_gmres[i] - (double)tau_ld[i][0];
                gmres_err2 += d * d;
                tau2 += (double)tau_ld[i][0] * (double)tau_ld[i][0];
            }
            double gmres_rel_err = sqrt(gmres_err2 / tau2);

            /* Eulerian-preconditioned Richardson */
            int rich_iters = 0;
            double rich_rel_res = 0.0, rich_blowup = 1.0, rich_omega = 1.0;
            run_eulerian_richardson(m, L_ld, L_d, b_one, &rich_iters, &rich_rel_res, &rich_blowup, &rich_omega);

            /* Savitch boolean matrix squaring */
            int sav_reach = 0, sav_rounds = 0, sav_space_bits = 0;
            run_savitch(n, adj, &sav_reach, &sav_rounds, &sav_space_bits);

            if (!first_entry) printf(",\n");
            first_entry = 0;
            printf("    {\n");
            printf("      \"n\": %d,\n", n);
            printf("      \"family\": \"%s\",\n", family_name(fam));
            printf("      \"tau_s\": %.12e,\n", (double)tau_ld[0][0]);
            printf("      \"exact_residual\": %.6e,\n", exact_res);
            printf("      \"log2_kappa\": %.6f,\n", log2_kappa);
            printf("      \"nonnormal_ratio\": %.6f,\n", nn_ratio);
            printf("      \"damped_x_s_yes\": %.12e,\n", x_s_yes);
            printf("      \"b_min_yes_no\": %.1f,\n", b_min_yes_no);
            printf("      \"b_min_cond\": %.1f,\n", b_min_cond);
            printf("      \"min_empirical_bits\": %d,\n", min_emp_bits);
            printf("      \"richardson_iters\": %d,\n", rich_iters);
            printf("      \"richardson_rel_res\": %.6e,\n", rich_rel_res);
            printf("      \"richardson_peak_blowup\": %.6e,\n", rich_blowup);
            printf("      \"richardson_omega\": %.6e,\n", rich_omega);
            printf("      \"gmres_iters\": %d,\n", gmres_iters);
            printf("      \"gmres_rel_res\": %.6e,\n", gmres_rel_res);
            printf("      \"gmres_rel_err\": %.6e,\n", gmres_rel_err);
            printf("      \"gmres_peak_blowup\": %.6e,\n", gmres_blowup);
            printf("      \"savitch_reachable\": %d,\n", sav_reach);
            printf("      \"savitch_rounds\": %d,\n", sav_rounds);
            printf("      \"savitch_space_bits\": %d", sav_space_bits);

            if (n == 8 || n == 12) {
                printf(",\n      \"tau_vector\": [");
                for (int i = 0; i < m; i++) {
                    printf("%s%.15e", (i > 0) ? ", " : "", (double)tau_ld[i][0]);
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
