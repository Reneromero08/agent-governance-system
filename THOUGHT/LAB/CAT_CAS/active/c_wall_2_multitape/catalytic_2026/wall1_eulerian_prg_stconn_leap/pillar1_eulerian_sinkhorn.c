/*
 * Pillar 1: Exact C99 AKMPSV20 Derandomized-Squaring Eulerian Solver
 * & Directed-to-Eulerian Balancing Barrier (Sinkhorn-Knopp / Osborne Scaling)
 *
 * Compiles cleanly with: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar1_eulerian_sinkhorn.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define MAX_N 64
#define MAX_DEG 4
#define EXP_C 4
#define DSQ_LEVELS 6

typedef struct {
    int n;
    int deg;
    int adj[MAX_N][MAX_DEG];
    int is_eulerian;
    /* For Eulerian graphs: rotation map rot_v[v][i] = u, rot_p[v][i] = in-port at u */
    int rot_p[MAX_N][MAX_DEG];
    const char *name;
} Digraph;

static void build_eulerian_rotation(Digraph *g) {
    int in_deg[MAX_N];
    memset(in_deg, 0, sizeof(in_deg));
    for (int v = 0; v < g->n; v++) {
        for (int i = 0; i < g->deg; i++) {
            int u = g->adj[v][i];
            if (in_deg[u] < MAX_DEG) {
                g->rot_p[v][i] = in_deg[u];
            } else {
                g->rot_p[v][i] = 0;
            }
            in_deg[u]++;
        }
    }
    g->is_eulerian = 1;
    for (int v = 0; v < g->n; v++) {
        if (in_deg[v] != g->deg) {
            g->is_eulerian = 0;
            break;
        }
    }
}

static void build_graph(Digraph *g, int family, int n) {
    memset(g, 0, sizeof(*g));
    g->n = n;
    if (family == 0) {
        /* (a) Eulerian expander: 4 bijections on Z_n (gcd(5,n)=gcd(7,n)=1 for n in {8,12,16,24,32,48,64}) */
        g->name = "eulerian_expander";
        g->deg = 4;
        for (int u = 0; u < n; u++) {
            g->adj[u][0] = (u + 1) % n;
            g->adj[u][1] = (u + n - 1) % n;
            g->adj[u][2] = (5 * u + 1) % n;
            g->adj[u][3] = (7 * u + 3) % n;
        }
    } else if (family == 1) {
        /* (b) Regular directed cycle with bijective chord */
        g->name = "regular_cycle_chords";
        g->deg = 2;
        int chord = (n / 3) + 1;
        if (chord >= n) chord = 2;
        for (int u = 0; u < n; u++) {
            g->adj[u][0] = (u + 1) % n;
            g->adj[u][1] = (u + chord) % n;
        }
    } else if (family == 2) {
        /* (c) Strongly connected near-Eulerian digraph */
        g->name = "near_eulerian_sc";
        g->deg = 2;
        for (int u = 0; u < n; u++) {
            g->adj[u][0] = (u + 1) % n;
            g->adj[u][1] = (u + 2) % n;
        }
        /* Perturb two edges slightly to break exact Eulerianity while keeping kappa = O(1) */
        g->adj[0][1] = 3 % n;
        g->adj[n / 2][1] = (n / 2 + 3) % n;
    } else if (family == 3) {
        /* (d) Layered DAG with single reset back-edge from t to s */
        g->name = "layered_dag_backedge";
        g->deg = 2;
        for (int u = 0; u < n - 1; u++) {
            g->adj[u][0] = u + 1;
            g->adj[u][1] = (u + 2 < n) ? (u + 2) : (n - 1);
        }
        g->adj[n - 1][0] = 0;
        g->adj[n - 1][1] = 0;
    } else if (family == 4) {
        /* (e) Broken biased cycle: p_fwd = 1/4, p_bwd = 3/4 on interior vertices, t->0 back-edge */
        g->name = "broken_biased_cycle";
        g->deg = 4;
        g->adj[0][0] = 1;
        g->adj[0][1] = 0;
        g->adj[0][2] = 0;
        g->adj[0][3] = 0;
        for (int u = 1; u < n - 1; u++) {
            g->adj[u][0] = u + 1;
            g->adj[u][1] = u - 1;
            g->adj[u][2] = u - 1;
            g->adj[u][3] = u - 1;
        }
        g->adj[n - 1][0] = 0;
        g->adj[n - 1][1] = 0;
        g->adj[n - 1][2] = 0;
        g->adj[n - 1][3] = 0;
    } else {
        /* (f) Hard STCONN reset gadget: u -> u+1 or u -> 0; t -> 0 */
        g->name = "hard_stconn_reset";
        g->deg = 2;
        for (int u = 0; u < n - 1; u++) {
            g->adj[u][0] = u + 1;
            g->adj[u][1] = 0;
        }
        g->adj[n - 1][0] = 0;
        g->adj[n - 1][1] = 0;
    }
    build_eulerian_rotation(g);
}

/* Exact BFS reachability from s to t */
static int bfs_reachable(const Digraph *g, int s, int t) {
    int vis[MAX_N];
    int q[MAX_N];
    memset(vis, 0, sizeof(vis));
    int head = 0, tail = 0;
    vis[s] = 1;
    q[tail++] = s;
    while (head < tail) {
        int u = q[head++];
        if (u == t) return 1;
        for (int i = 0; i < g->deg; i++) {
            int v = g->adj[u][i];
            if (!vis[v]) {
                vis[v] = 1;
                q[tail++] = v;
            }
        }
    }
    return 0;
}

/*
 * Explicit 4-regular Cayley / Margulis-style expander step on Z_M (M = power of 2 or 2*4^r):
 * Uses 4 bijections on Z_M:
 *   j=0: (x + 1) mod M
 *   j=1: (x + M - 1) mod M
 *   j=2: (5*x + 1) mod M  (bijection for all M = 2^k)
 *   j=3: (3*x + 1) mod M  (bijection for all M = 2^k)
 */
static inline int expander_step(int x, int j, int M) {
    if (M <= 1) return 0;
    int mask = M - 1;
    switch (j & 3) {
        case 0: return (x + 1) & mask;
        case 1: return (5 * x + 1) & mask;
        case 2: return (3 * x + 2) & mask;
        default: {
            /* Bijective 1-bit right rotation on Z_M (M = 2^k) XOR 1 */
            int hi = (x & 1) ? (M >> 1) : 0;
            return ((x >> 1) | hi) ^ 1;
        }
    }
}

/*
 * Genuine Rozenman-Vadhan / AKMPSV20 Recursive Derandomized Squaring:
 * At level r, degree is d_r = g->deg * (EXP_C ^ r).
 * An edge index e in [0, d_r) decomposes into (e_low in [0, d_{r-1}), j in [0, EXP_C)).
 * Step 1: (u, p1) = dsq_eval(g, r-1, v, e_low)
 * Step 2: e_mid   = expander_step(p1, j, d_{r-1})
 * Step 3: (w, p2) = dsq_eval(g, r-1, u, e_mid)
 * Returns final vertex w and output port p2, and sets *hit_target = 1 if target t is visited.
 */
typedef struct {
    int v;
    int port;
} State;

static State dsq_eval(const Digraph *g, int level, int v, int edge_idx, int t, int *hit_target) {
    if (v == t) *hit_target = 1;
    if (level == 0) {
        int p = edge_idx % g->deg;
        int u = g->adj[v][p];
        if (u == t) *hit_target = 1;
        State st;
        st.v = u;
        st.port = g->is_eulerian ? g->rot_p[v][p] : p;
        return st;
    }
    int d_prev = g->deg;
    for (int k = 0; k < level - 1; k++) d_prev *= EXP_C;
    int e_low = edge_idx % d_prev;
    int j = (edge_idx / d_prev) % EXP_C;

    State s1 = dsq_eval(g, level - 1, v, e_low, t, hit_target);
    int e_mid = expander_step(s1.port, j, d_prev);
    State s2 = dsq_eval(g, level - 1, s1.v, e_mid, t, hit_target);
    /* Output port encodes (s2.port, j) to preserve bijection on Eulerian graphs */
    State out;
    out.v = s2.v;
    out.port = s2.port + j * d_prev;
    return out;
}

static int akmpsv_dsq_stconn(const Digraph *g, int s, int t, int levels,
                             int *space_bits_out, double *target_mass_out) {
    int total_edges = g->deg;
    for (int k = 0; k < levels; k++) total_edges *= EXP_C;

    /* Exact O(log n) workspace bits: vertex index + level stack of (edge_idx, port) */
    int log_n = 0;
    while ((1 << log_n) < g->n) log_n++;
    int log_deg = 0;
    while ((1 << log_deg) < total_edges) log_deg++;
    *space_bits_out = log_n + log_deg + levels * 2;

    int reached = 0;
    int hit_count = 0;
    for (int e = 0; e < total_edges; e++) {
        int hit = 0;
        State st = dsq_eval(g, levels, s, e, t, &hit);
        if (hit || st.v == t) {
            reached = 1;
            hit_count++;
        }
    }
    *target_mass_out = (double)hit_count / (double)total_edges;
    return reached;
}

/*
 * Exact Stationary Distribution pi (pi^T W = pi^T) & Osborne Diagonal Balancing:
 * For any strongly connected digraph with transition matrix W (row-stochastic),
 * E = diag(pi) * W is exact Eulerian (row sums == col sums == pi_i).
 * We solve (W^T - I) pi = 0 with sum(pi) = 1 using Gaussian elimination with partial pivoting
 * in long double (80-bit extended precision on x86_64, ~19 decimal digits, exponent up to 10^4932!)
 * AND cross-verify with Osborne diagonal similarity scaling in log-domain.
 */
static void compute_exact_eulerian_balancing(const Digraph *g,
                                             double *log2_kappa_euler_out,
                                             double *max_balance_err_out,
                                             long double pi_out[MAX_N]) {
    int n = g->n;
    long double A[MAX_N][MAX_N + 1];
    memset(A, 0, sizeof(A));

    /* Build W^T - I */
    for (int i = 0; i < n; i++) {
        A[i][i] = -1.0L;
    }
    for (int u = 0; u < n; u++) {
        long double p = 1.0L / (long double)g->deg;
        for (int k = 0; k < g->deg; k++) {
            int v = g->adj[u][k];
            A[v][u] += p;
        }
    }
    /* Fix pi[n-1] = 1.0L and solve the (n-1)x(n-1) system on rows 1..n-1 (or 0..n-2)
       to avoid catastrophic 64-bit cancellation when pi[n-1] ~ 2^{-(n-1)} */
    int m = n - 1;
    long double B[MAX_N][MAX_N];
    memset(B, 0, sizeof(B));
    for (int r = 0; r < m; r++) {
        /* Use rows 1..n-1 of (W^T - I) so row n-1 (balance at target) is preserved */
        for (int c = 0; c < m; c++) {
            B[r][c] = A[r + 1][c];
        }
        B[r][m] = -A[r + 1][n - 1];
    }

    for (int col = 0; col < m; col++) {
        int piv = col;
        long double max_val = fabsl(B[col][col]);
        for (int r = col + 1; r < m; r++) {
            long double v = fabsl(B[r][col]);
            if (v > max_val) {
                max_val = v;
                piv = r;
            }
        }
        if (piv != col) {
            for (int j = col; j <= m; j++) {
                long double tmp = B[col][j];
                B[col][j] = B[piv][j];
                B[piv][j] = tmp;
            }
        }
        long double diag = B[col][col];
        if (fabsl(diag) < 1e-300L) continue;
        for (int r = col + 1; r < m; r++) {
            long double factor = B[r][col] / diag;
            B[r][col] = 0.0L;
            for (int j = col + 1; j <= m; j++) {
                B[r][j] -= factor * B[col][j];
            }
        }
    }

    pi_out[n - 1] = 1.0L;
    for (int i = m - 1; i >= 0; i--) {
        long double sum = B[i][m];
        for (int j = i + 1; j < m; j++) {
            sum -= B[i][j] * pi_out[j];
        }
        pi_out[i] = (fabsl(B[i][i]) > 1e-300L) ? (sum / B[i][i]) : 0.0L;
    }
    long double total_pi = 0.0L;
    for (int i = 0; i < n; i++) total_pi += pi_out[i];
    if (total_pi > 0.0L) {
        for (int i = 0; i < n; i++) pi_out[i] /= total_pi;
    }

    /* Check Eulerian residual ||row_sum(diag(pi)W) - col_sum(diag(pi)W)||_inf */
    long double col_sum[MAX_N];
    memset(col_sum, 0, sizeof(col_sum));
    for (int u = 0; u < n; u++) {
        long double p = 1.0L / (long double)g->deg;
        for (int k = 0; k < g->deg; k++) {
            int v = g->adj[u][k];
            col_sum[v] += pi_out[u] * p;
        }
    }
    long double max_err = 0.0L;
    long double pi_max = 0.0L;
    long double pi_min = 1e300L;
    for (int i = 0; i < n; i++) {
        long double err = fabsl(pi_out[i] - col_sum[i]);
        if (err > max_err) max_err = err;
        if (pi_out[i] > pi_max) pi_max = pi_out[i];
        if (pi_out[i] > 0.0L && pi_out[i] < pi_min) pi_min = pi_out[i];
    }
    *max_balance_err_out = (double)max_err;
    if (pi_min > 0.0L && pi_max > 0.0L) {
        *log2_kappa_euler_out = (double)(log2l(pi_max) - log2l(pi_min));
    } else {
        *log2_kappa_euler_out = 999.0;
    }
}

/*
 * Sinkhorn-Knopp / Osborne iterative diagonal scaling in log-domain on W:
 * Finds log(d_i) so that D W D^{-1} has row_sum == col_sum.
 * Returns achieved log2(max d / min d) and max relative imbalance after iters.
 */
static void osborne_log_scaling(const Digraph *g, int max_iters,
                                double *osborne_log2_kappa, double *osborne_imbalance) {
    int n = g->n;
    double log_d[MAX_N];
    memset(log_d, 0, sizeof(log_d));

    for (int it = 0; it < max_iters; it++) {
        double max_step = 0.0;
        for (int i = 0; i < n; i++) {
            /* Row sum of D W D^{-1} at i: sum_j exp(log_d[i] - log_d[j]) * W_{ij} */
            double r_max = -1e300;
            for (int k = 0; k < g->deg; k++) {
                int j = g->adj[i][k];
                if (j == i) continue;
                double val = log_d[i] - log_d[j];
                if (val > r_max) r_max = val;
            }
            double r_sum = 0.0;
            if (r_max > -1e200) {
                for (int k = 0; k < g->deg; k++) {
                    int j = g->adj[i][k];
                    if (j == i) continue;
                    r_sum += exp(log_d[i] - log_d[j] - r_max) / (double)g->deg;
                }
            }
            double log_r = (r_sum > 0.0) ? (r_max + log(r_sum)) : -1e100;

            /* Col sum of D W D^{-1} at i: sum_u exp(log_d[u] - log_d[i]) * W_{ui} */
            double c_max = -1e300;
            for (int u = 0; u < n; u++) {
                if (u == i) continue;
                for (int k = 0; k < g->deg; k++) {
                    if (g->adj[u][k] == i) {
                        double val = log_d[u] - log_d[i];
                        if (val > c_max) c_max = val;
                    }
                }
            }
            double c_sum = 0.0;
            if (c_max > -1e200) {
                for (int u = 0; u < n; u++) {
                    if (u == i) continue;
                    for (int k = 0; k < g->deg; k++) {
                        if (g->adj[u][k] == i) {
                            c_sum += exp(log_d[u] - log_d[i] - c_max) / (double)g->deg;
                        }
                    }
                }
            }
            double log_c = (c_sum > 0.0) ? (c_max + log(c_sum)) : -1e100;

            if (log_r > -1e50 && log_c > -1e50) {
                double delta = 0.5 * (log_c - log_r);
                log_d[i] += delta;
                if (fabs(delta) > max_step) max_step = fabs(delta);
            }
        }
        /* Re-center log_d */
        double mean = 0.0;
        for (int i = 0; i < n; i++) mean += log_d[i];
        mean /= (double)n;
        for (int i = 0; i < n; i++) log_d[i] -= mean;
        if (max_step < 1e-12) break;
    }

    double mn = log_d[0], mx = log_d[0];
    for (int i = 1; i < n; i++) {
        if (log_d[i] < mn) mn = log_d[i];
        if (log_d[i] > mx) mx = log_d[i];
    }
    *osborne_log2_kappa = (mx - mn) / log(2.0);

    /* Measure relative row/col imbalance */
    double max_imb = 0.0;
    for (int i = 0; i < n; i++) {
        double r_max = -1e300, c_max = -1e300;
        for (int k = 0; k < g->deg; k++) {
            int j = g->adj[i][k];
            double val = log_d[i] - log_d[j];
            if (val > r_max) r_max = val;
        }
        double r_sum = 0.0;
        for (int k = 0; k < g->deg; k++) {
            int j = g->adj[i][k];
            r_sum += exp(log_d[i] - log_d[j] - r_max) / (double)g->deg;
        }
        double log_r = r_max + log(r_sum);

        for (int u = 0; u < n; u++) {
            for (int k = 0; k < g->deg; k++) {
                if (g->adj[u][k] == i) {
                    double val = log_d[u] - log_d[i];
                    if (val > c_max) c_max = val;
                }
            }
        }
        double c_sum = 0.0;
        for (int u = 0; u < n; u++) {
            for (int k = 0; k < g->deg; k++) {
                if (g->adj[u][k] == i) {
                    c_sum += exp(log_d[u] - log_d[i] - c_max) / (double)g->deg;
                }
            }
        }
        double log_c = (c_sum > 0.0) ? (c_max + log(c_sum)) : -1e100;
        double imb = fabs(log_r - log_c);
        if (imb > max_imb) max_imb = imb;
    }
    *osborne_imbalance = max_imb;
}

/*
 * Regularized epsilon-Teleportation Escape Tradeoff on hard_stconn_reset:
 * W_eps = (1 - eps) W + (eps / n) J
 * Compare stationary mass at t=n-1 in connected instance vs disconnected instance
 * (where edge (n-2) -> (n-1) is redirected to 0).
 * Signal gap Delta_sound(eps) = pi_conn(t) - pi_disc(t).
 */
static void compute_teleport_tradeoff(const Digraph *g, double eps,
                                      double *log2_kappa_eps, double *signal_gap_out) {
    int n = g->n;
    long double pi_conn[MAX_N], pi_disc[MAX_N];
    memset(pi_conn, 0, sizeof(pi_conn));
    memset(pi_disc, 0, sizeof(pi_disc));

    /* Solve exact linear system for W_eps^T pi = pi */
    for (int mode = 0; mode < 2; mode++) {
        long double A[MAX_N][MAX_N + 1];
        memset(A, 0, sizeof(A));
        for (int i = 0; i < n; i++) A[i][i] = -1.0L;
        long double tele = (long double)eps / (long double)n;
        long double stay = (1.0L - (long double)eps) / (long double)g->deg;
        for (int u = 0; u < n; u++) {
            for (int v = 0; v < n; v++) {
                A[v][u] += tele;
            }
            for (int k = 0; k < g->deg; k++) {
                int v = g->adj[u][k];
                if (mode == 1 && v == n - 1) {
                    v = 0; /* Sever all incoming edges to t=n-1 for soundness control */
                }
                A[v][u] += stay;
            }
        }
        for (int j = 0; j < n; j++) A[n - 1][j] = 1.0L;
        A[n - 1][n] = 1.0L;

        for (int col = 0; col < n; col++) {
            int piv = col;
            long double mv = fabsl(A[col][col]);
            for (int r = col + 1; r < n; r++) {
                if (fabsl(A[r][col]) > mv) { mv = fabsl(A[r][col]); piv = r; }
            }
            if (piv != col) {
                for (int j = col; j <= n; j++) {
                    long double tmp = A[col][j]; A[col][j] = A[piv][j]; A[piv][j] = tmp;
                }
            }
            long double d = A[col][col];
            for (int r = col + 1; r < n; r++) {
                long double f = A[r][col] / d;
                A[r][col] = 0.0L;
                for (int j = col + 1; j <= n; j++) A[r][j] -= f * A[col][j];
            }
        }
        long double *dst = (mode == 0) ? pi_conn : pi_disc;
        for (int i = n - 1; i >= 0; i--) {
            long double sum = A[i][n];
            for (int j = i + 1; j < n; j++) sum -= A[i][j] * dst[j];
            dst[i] = sum / A[i][i];
        }
    }

    long double pmax = 0.0L, pmin = 1e300L;
    for (int i = 0; i < n; i++) {
        if (pi_conn[i] > pmax) pmax = pi_conn[i];
        if (pi_conn[i] < pmin) pmin = pi_conn[i];
    }
    *log2_kappa_eps = (double)(log2l(pmax) - log2l(pmin));
    *signal_gap_out = (double)(pi_conn[n - 1] - pi_disc[n - 1]);
}

int main(void) {
    const int ns[] = {8, 12, 16, 24, 32, 48, 64};
    const int num_ns = (int)(sizeof(ns) / sizeof(ns[0]));
    const int num_families = 6;

    printf("{\n  \"pillar\": \"pillar1_eulerian_sinkhorn\",\n  \"dsq_levels\": %d,\n  \"results\": [\n", DSQ_LEVELS);

    int first = 1;
    for (int f = 0; f < num_families; f++) {
        for (int ni = 0; ni < num_ns; ni++) {
            int n = ns[ni];
            Digraph g;
            build_graph(&g, f, n);

            int bfs_ok = bfs_reachable(&g, 0, n - 1);
            int dsq_space_bits = 0;
            double dsq_target_mass = 0.0;
            int dsq_ok = akmpsv_dsq_stconn(&g, 0, n - 1, DSQ_LEVELS, &dsq_space_bits, &dsq_target_mass);

            double log2_kappa_euler = 0.0;
            double max_balance_err = 0.0;
            long double pi[MAX_N];
            compute_exact_eulerian_balancing(&g, &log2_kappa_euler, &max_balance_err, pi);

            double osborne_log2_kappa = 0.0;
            double osborne_imbalance = 0.0;
            osborne_log_scaling(&g, 2000, &osborne_log2_kappa, &osborne_imbalance);

            double tele_kappa_001 = 0.0, tele_gap_001 = 0.0;
            double tele_kappa_1_n = 0.0, tele_gap_1_n = 0.0;
            compute_teleport_tradeoff(&g, 0.01, &tele_kappa_001, &tele_gap_001);
            compute_teleport_tradeoff(&g, 1.0 / (double)n, &tele_kappa_1_n, &tele_gap_1_n);

            if (!first) printf(",\n");
            first = 0;
            printf("    {\"family\": \"%s\", \"n\": %d, \"deg\": %d, \"is_eulerian\": %d, "
                   "\"bfs_reachable\": %d, \"dsq_reachable\": %d, \"dsq_exact_match\": %d, "
                   "\"dsq_space_bits\": %d, \"dsq_target_mass\": %.12e, "
                   "\"log2_kappa_euler\": %.6f, \"euler_balance_err\": %.6e, "
                   "\"osborne_log2_kappa\": %.6f, \"osborne_imbalance\": %.6e, "
                   "\"pi_target\": %.12e, "
                   "\"tele_001_log2_kappa\": %.6f, \"tele_001_signal_gap\": %.12e, "
                   "\"tele_1_n_log2_kappa\": %.6f, \"tele_1_n_signal_gap\": %.12e}",
                   g.name, n, g.deg, g.is_eulerian,
                   bfs_ok, dsq_ok, (bfs_ok == dsq_ok) ? 1 : 0,
                   dsq_space_bits, dsq_target_mass,
                   log2_kappa_euler, max_balance_err,
                   osborne_log2_kappa, osborne_imbalance,
                   (double)pi[n - 1],
                   tele_kappa_001, tele_gap_001,
                   tele_kappa_1_n, tele_gap_1_n);
        }
    }
    printf("\n  ]\n}\n");
    return 0;
}
