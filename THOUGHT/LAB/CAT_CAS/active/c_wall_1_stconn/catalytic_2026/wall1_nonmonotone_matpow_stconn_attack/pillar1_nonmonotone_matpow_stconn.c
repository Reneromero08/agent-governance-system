#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 256
#define FP_MOD 2147483647ULL /* Mersenne prime 2^31 - 1 */
#define NUM_SIZES 5
#define NUM_FAMILIES 4
#define NUM_INSTANCES 40

typedef struct {
    int n;
    int s;
    int t;
    int family; /* 0=exp_path_dag, 1=layered_expander, 2=sparse_er_threshold, 3=long_path_distractors */
    int is_yes;
    int m;
    uint8_t adj[MAX_N][MAX_N];
    uint64_t graph_hash;
} Graph;

static const char *FAMILY_NAMES[NUM_FAMILIES] = {
    "exp_path_dag",
    "layered_expander",
    "sparse_er_threshold",
    "long_path_distractors"
};

static const int SIZES[NUM_SIZES] = {16, 32, 64, 128, 256};

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t fp_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= FP_MOD) ? (s - FP_MOD) : s;
}

static uint64_t fp_sub(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + FP_MOD - b);
}

static uint64_t fp_mul(uint64_t a, uint64_t b) {
    return (a * b) % FP_MOD;
}

static uint64_t fp_pow(uint64_t base, uint64_t exp) {
    uint64_t res = 1ULL;
    base %= FP_MOD;
    while (exp > 0) {
        if (exp & 1ULL) {
            res = fp_mul(res, base);
        }
        base = fp_mul(base, base);
        exp >>= 1;
    }
    return res;
}

static uint64_t fp_inv(uint64_t a) {
    return fp_pow(a, FP_MOD - 2ULL);
}

static uint64_t fnv1a_graph(const Graph *g) {
    uint64_t h = 14695981039346656037ULL;
    int i, j;
    for (i = 0; i < g->n; i++) {
        for (j = 0; j < g->n; j++) {
            h ^= (uint64_t)g->adj[i][j];
            h *= 1099511628211ULL;
        }
    }
    h ^= (uint64_t)g->n;
    h *= 1099511628211ULL;
    h ^= (uint64_t)g->s;
    h *= 1099511628211ULL;
    h ^= (uint64_t)g->t;
    h *= 1099511628211ULL;
    return h;
}

static int bfs_reach(const Graph *g) {
    uint8_t vis[MAX_N];
    int q[MAX_N];
    int head = 0, tail = 0;
    int u, v;
    memset(vis, 0, sizeof(vis));
    vis[g->s] = 1;
    q[tail++] = g->s;
    while (head < tail) {
        u = q[head++];
        if (u == g->t) {
            return 1;
        }
        for (v = 0; v < g->n; v++) {
            if (g->adj[u][v] && !vis[v]) {
                vis[v] = 1;
                q[tail++] = v;
            }
        }
    }
    return 0;
}

static void add_edge(Graph *g, int u, int v) {
    if (u >= 0 && u < g->n && v >= 0 && v < g->n && u != v) {
        if (!g->adj[u][v]) {
            g->adj[u][v] = 1;
            g->m++;
        }
    }
}

static void build_graph(Graph *g, int n, int family, int is_yes) {
    uint64_t seed;
    int i, j;
    memset(g, 0, sizeof(*g));
    g->n = n;
    g->family = family;
    g->is_yes = is_yes;
    g->s = 0;
    g->t = n - 1;
    seed = 0x51A7C0FFEE000001ULL
         ^ ((uint64_t)n << 16)
         ^ ((uint64_t)family << 8)
         ^ ((uint64_t)is_yes);

    if (family == 0) {
        /* exp_path_dag: Theta(n)-depth acyclic condensation DAG */
        if (is_yes) {
            for (i = 0; i < n - 1; i++) {
                add_edge(g, i, i + 1);
            }
            /* Add short dead-end forward edges staying strictly acyclic */
            for (i = 0; i + 2 < n - 1; i += 4) {
                add_edge(g, i, i + 2);
            }
        } else {
            /* Keep a Theta(n)-length chain 0 -> 1 -> ... -> n-2, isolate t = n-1 */
            for (i = 0; i < n - 2; i++) {
                add_edge(g, i, i + 1);
            }
            for (i = 0; i + 2 < n - 2; i += 4) {
                add_edge(g, i, i + 2);
            }
            /* t = n-1 is unreachable from s = 0 */
        }
    } else if (family == 1) {
        /* layered_expander: L layers, deterministic 3-regular expander steps */
        int layers = 4;
        if (n >= 64) layers = 8;
        if (n >= 256) layers = 16;
        int width = n / layers;
        int l;
        for (l = 0; l < layers - 1; l++) {
            int base0 = l * width;
            int base1 = (l + 1) * width;
            for (j = 0; j < width; j++) {
                int u = base0 + j;
                int v0 = base1 + ((j * 3 + l + 1) % width);
                int v1 = base1 + ((j * 5 + 2 * l + 3) % width);
                int v2 = base1 + ((j * 7 + l + 5) % width);
                if (!is_yes && l == layers - 2) {
                    if (v0 == g->t) v0 = base1 + ((v0 - base1 + 1) % width);
                    if (v1 == g->t) v1 = base1 + ((v1 - base1 + 1) % width);
                    if (v2 == g->t) v2 = base1 + ((v2 - base1 + 1) % width);
                }
                add_edge(g, u, v0);
                add_edge(g, u, v1);
                add_edge(g, u, v2);
            }
        }
        if (is_yes && !bfs_reach(g)) {
            for (l = 0; l < layers - 1; l++) {
                int u = l * width;
                int v = (l + 1) * width + ((l == layers - 2) ? (width - 1) : 0);
                add_edge(g, u, v);
            }
        }
        if (!is_yes) {
            for (i = 0; i < n; i++) {
                if (g->adj[i][g->t]) {
                    g->adj[i][g->t] = 0;
                    g->m--;
                }
            }
        }
    } else if (family == 2) {
        /* sparse_er_threshold: p = 1.6 / n */
        double thresh = 1.6 / (double)n;
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                if (i == j) continue;
                double r = (double)(splitmix64(&seed) & 0xFFFFFFFFULL) / 4294967296.0;
                if (r < thresh) {
                    add_edge(g, i, j);
                }
            }
        }
        if (is_yes) {
            /* Guarantee a directed path through a shuffled subset */
            int step = (n >= 64) ? (n / 8) : 2;
            int cur = g->s;
            for (i = step; i < n - 1; i += step) {
                add_edge(g, cur, i);
                cur = i;
            }
            add_edge(g, cur, g->t);
        } else {
            /* Remove all edges leaving the reachable set of s to any node that could reach t,
               or cleanly sever incoming edges to t while ensuring t is unreachable. */
            uint8_t vis[MAX_N];
            int q[MAX_N], head = 0, tail = 0;
            memset(vis, 0, sizeof(vis));
            vis[g->s] = 1;
            q[tail++] = g->s;
            while (head < tail) {
                int u = q[head++];
                for (j = 0; j < n; j++) {
                    if (g->adj[u][j] && j != g->t && !vis[j]) {
                        vis[j] = 1;
                        q[tail++] = j;
                    }
                }
            }
            for (i = 0; i < n; i++) {
                if (vis[i] && g->adj[i][g->t]) {
                    g->adj[i][g->t] = 0;
                    g->m--;
                }
            }
            /* Also ensure no direct edge enters t from any reachable node */
            if (bfs_reach(g)) {
                for (i = 0; i < n; i++) {
                    if (g->adj[i][g->t]) {
                        g->adj[i][g->t] = 0;
                        g->m--;
                    }
                }
            }
        }
    } else {
        /* long_path_distractors: long chain + short cycles / dead-end distractors */
        int spine = (3 * n) / 4;
        for (i = 0; i < spine - 1; i++) {
            add_edge(g, i, i + 1);
        }
        /* Distractor cycles hanging off the spine */
        for (i = spine; i < n - 2; i += 2) {
            int anchor = ((i - spine) * 3) % (spine - 1);
            add_edge(g, anchor, i);
            add_edge(g, i, i + 1);
            add_edge(g, i + 1, i);
        }
        if (is_yes) {
            add_edge(g, spine - 1, g->t);
        } else {
            /* Put a cycle back into spine instead of connecting to t */
            add_edge(g, spine - 1, spine / 2);
        }
    }

    g->graph_hash = fnv1a_graph(g);
}

static int ceil_log2_int(int x) {
    int b = 0;
    int v = 1;
    while (v < x) {
        v <<= 1;
        b++;
    }
    return b;
}

/* Fill weighted adjacency matrix B over F_p using independent nonzero weights */
static void build_weighted_matrix(const Graph *g, uint64_t B[MAX_N][MAX_N], uint64_t trial_seed) {
    uint64_t st = trial_seed ^ g->graph_hash;
    int i, j;
    for (i = 0; i < g->n; i++) {
        for (j = 0; j < g->n; j++) {
            if (g->adj[i][j]) {
                uint64_t r = (splitmix64(&st) % (FP_MOD - 1ULL)) + 1ULL;
                B[i][j] = r;
            } else {
                B[i][j] = 0ULL;
            }
        }
    }
}

/* Compute e_s^T (I + B)^{n-1} e_t mod p via exact matrix-vector powering */
static uint64_t eval_matpow_entry(const Graph *g, uint64_t B[MAX_N][MAX_N]) {
    uint64_t vec[MAX_N], next[MAX_N];
    int n = g->n;
    int k, i, j;
    for (i = 0; i < n; i++) vec[i] = 0ULL;
    vec[g->t] = 1ULL;
    for (k = 0; k < n - 1; k++) {
        for (i = 0; i < n; i++) {
            uint64_t acc = vec[i]; /* identity term */
            for (j = 0; j < n; j++) {
                if (B[i][j] && vec[j]) {
                    acc = fp_add(acc, fp_mul(B[i][j], vec[j]));
                }
            }
            next[i] = acc;
        }
        memcpy(vec, next, (size_t)n * sizeof(uint64_t));
    }
    return vec[g->s];
}

/* Direct recursive Savitch matrix-powering check (used on small n=16 to verify equivalence) */
static uint64_t eval_matpow_rec(const Graph *g, uint64_t B[MAX_N][MAX_N],
                                int u, int v, int depth, int *max_depth, int cur_depth) {
    if (cur_depth > *max_depth) *max_depth = cur_depth;
    if (depth == 0) {
        uint64_t val = B[u][v];
        if (u == v) val = fp_add(val, 1ULL);
        return val;
    }
    /* Compute M^{2^depth}[u][v] = sum_w M^{2^{depth-1}}[u][w] * M^{2^{depth-1}}[w][v] */
    uint64_t acc = 0ULL;
    int w;
    for (w = 0; w < g->n; w++) {
        uint64_t left = eval_matpow_rec(g, B, u, w, depth - 1, max_depth, cur_depth + 1);
        if (left != 0ULL) {
            uint64_t right = eval_matpow_rec(g, B, w, v, depth - 1, max_depth, cur_depth + 1);
            acc = fp_add(acc, fp_mul(left, right));
        }
    }
    return acc;
}

/* Exact Berlekamp-Massey minimal polynomial degree over F_p for scalar sequence s[0..2n-1] */
static int berlekamp_massey_deg(const uint64_t *s, int len) {
    uint64_t C[2 * MAX_N + 4];
    uint64_t B[2 * MAX_N + 4];
    uint64_t T[2 * MAX_N + 4];
    int L = 0, m = 1;
    uint64_t b = 1ULL;
    int n, i;
    memset(C, 0, sizeof(C));
    memset(B, 0, sizeof(B));
    C[0] = 1ULL;
    B[0] = 1ULL;
    for (n = 0; n < len; n++) {
        uint64_t d = s[n];
        for (i = 1; i <= L; i++) {
            d = fp_add(d, fp_mul(C[i], s[n - i]));
        }
        if (d == 0ULL) {
            m++;
        } else {
            uint64_t coef = fp_mul(d, fp_inv(b));
            memcpy(T, C, sizeof(T));
            for (i = 0; i + m < len; i++) {
                if (B[i] != 0ULL) {
                    C[i + m] = fp_sub(C[i + m], fp_mul(coef, B[i]));
                }
            }
            if (2 * L <= n) {
                L = n + 1 - L;
                memcpy(B, T, sizeof(B));
                b = d;
                m = 1;
            } else {
                m++;
            }
        }
    }
    return L;
}

/* Compute scalar Krylov sequence s_k = u^T B^k v for k = 0..2n-1 */
static int compute_krylov_minpoly_deg(const Graph *g, uint64_t B[MAX_N][MAX_N], uint64_t seed) {
    int n = g->n;
    int len = 2 * n;
    uint64_t u[MAX_N], v[MAX_N], next[MAX_N];
    uint64_t seq[2 * MAX_N];
    uint64_t st = seed ^ 0xA1B2C3D4E5F60718ULL;
    int i, j, k;
    for (i = 0; i < n; i++) {
        u[i] = (splitmix64(&st) % (FP_MOD - 1ULL)) + 1ULL;
        v[i] = (splitmix64(&st) % (FP_MOD - 1ULL)) + 1ULL;
    }
    for (k = 0; k < len; k++) {
        uint64_t dot = 0ULL;
        for (i = 0; i < n; i++) {
            dot = fp_add(dot, fp_mul(u[i], v[i]));
        }
        seq[k] = dot;
        for (i = 0; i < n; i++) {
            uint64_t acc = 0ULL;
            for (j = 0; j < n; j++) {
                if (B[i][j] && v[j]) {
                    acc = fp_add(acc, fp_mul(B[i][j], v[j]));
                }
            }
            next[i] = acc;
        }
        memcpy(v, next, (size_t)n * sizeof(uint64_t));
    }
    return berlekamp_massey_deg(seq, len);
}

static double compute_ols_alpha(const double *xs, const double *ys, int count) {
    double mx = 0.0, my = 0.0, num = 0.0, den = 0.0;
    int i;
    for (i = 0; i < count; i++) {
        mx += xs[i];
        my += ys[i];
    }
    mx /= (double)count;
    my /= (double)count;
    for (i = 0; i < count; i++) {
        double dx = xs[i] - mx;
        num += dx * (ys[i] - my);
        den += dx * dx;
    }
    return (den > 0.0) ? (num / den) : 0.0;
}

int main(void) {
    static Graph g;
    static uint64_t B[MAX_N][MAX_N];
    int si, fi, yi;
    int exact_matches = 0;
    int total = 0;
    int rec_verified_n16 = 0;

    double xs[NUM_SIZES];
    double ys_sz[NUM_SIZES];
    double ys_fixed[NUM_SIZES];
    double ys_bm[NUM_SIZES];
    double max_sz_by_size[NUM_SIZES];
    double max_fixed_by_size[NUM_SIZES];
    double max_bm_by_size[NUM_SIZES];

    memset(max_sz_by_size, 0, sizeof(max_sz_by_size));
    memset(max_fixed_by_size, 0, sizeof(max_fixed_by_size));
    memset(max_bm_by_size, 0, sizeof(max_bm_by_size));

    printf("PILLAR1_INSTANCES_BEGIN\n");
    for (si = 0; si < NUM_SIZES; si++) {
        int n = SIZES[si];
        int logn = ceil_log2_int(n);
        int bp_sz = ceil_log2_int(2 * n); /* Minimal Schwartz-Zippel field bit width */
        int bp_fixed = 31;                /* Mersenne prime 2^31 - 1 bit width */
        /* Frame bits: u, v, w (3*logn) + acc, left (2*bp) + phase (1) */
        int frame_bits_sz = 3 * logn + 2 * bp_sz + 1;
        int frame_bits_fixed = 3 * logn + 2 * bp_fixed + 1;
        int s_clean_sz = logn * frame_bits_sz;
        int s_clean_fixed = logn * frame_bits_fixed;
        double log2sq = (double)logn * (double)logn;

        xs[si] = log((double)logn);

        for (fi = 0; fi < NUM_FAMILIES; fi++) {
            for (yi = 1; yi >= 0; yi--) {
                build_graph(&g, n, fi, yi);
                int bfs_ans = bfs_reach(&g);
                build_weighted_matrix(&g, B, 0xCAFEBABE12345678ULL + (uint64_t)total * 997ULL);
                uint64_t val = eval_matpow_entry(&g, B);
                int alg_ans = (val != 0ULL) ? 1 : 0;
                int minpoly_deg = compute_krylov_minpoly_deg(&g, B, 0xD00DFEED87654321ULL + (uint64_t)total * 131ULL);
                int s_clean_bm = 2 * minpoly_deg * bp_sz;

                /* On small n=16 sparse exp_path_dag, verify direct recursive Savitch matches iterative */
                int rec_ok = -1;
                if (n == 16 && fi == 0) {
                    /* Depth 1..2 smoke verification of recursive kernel on sub-power B^4 */
                    int md = 0;
                    uint64_t rval = eval_matpow_rec(&g, B, g.s, g.t, 2, &md, 0);
                    /* Compare against exact iterative (I+B)^4 */
                    uint64_t v_chk[MAX_N], nx_chk[MAX_N];
                    int ii, jj, kk;
                    for (ii = 0; ii < n; ii++) v_chk[ii] = 0ULL;
                    v_chk[g.t] = 1ULL;
                    for (kk = 0; kk < 4; kk++) {
                        for (ii = 0; ii < n; ii++) {
                            uint64_t a = v_chk[ii];
                            for (jj = 0; jj < n; jj++) {
                                if (B[ii][jj] && v_chk[jj]) {
                                    a = fp_add(a, fp_mul(B[ii][jj], v_chk[jj]));
                                }
                            }
                            nx_chk[ii] = a;
                        }
                        memcpy(v_chk, nx_chk, (size_t)n * sizeof(uint64_t));
                    }
                    rec_ok = (rval == v_chk[g.s]) ? 1 : 0;
                    if (rec_ok) rec_verified_n16++;
                }

                if (alg_ans == bfs_ans && bfs_ans == yi) {
                    exact_matches++;
                }
                if ((double)s_clean_sz > max_sz_by_size[si]) max_sz_by_size[si] = (double)s_clean_sz;
                if ((double)s_clean_fixed > max_fixed_by_size[si]) max_fixed_by_size[si] = (double)s_clean_fixed;
                if ((double)s_clean_bm > max_bm_by_size[si]) max_bm_by_size[si] = (double)s_clean_bm;

                printf("INST n=%d family=%s label=%d m=%d bfs=%d alg=%d parity=%d "
                       "minpoly_deg=%d s_clean_sz=%d s_clean_fixed=%d s_clean_bm=%d "
                       "ratio_sz_log2sq=%.4f hash=%016llx rec_n16_ok=%d\n",
                       n, FAMILY_NAMES[fi], yi, g.m, bfs_ans, alg_ans,
                       (alg_ans == bfs_ans) ? 1 : 0,
                       minpoly_deg, s_clean_sz, s_clean_fixed, s_clean_bm,
                       (double)s_clean_sz / log2sq,
                       (unsigned long long)g.graph_hash,
                       rec_ok);
                total++;
            }
        }
        ys_sz[si] = log(max_sz_by_size[si]);
        ys_fixed[si] = log(max_fixed_by_size[si]);
        ys_bm[si] = log(max_bm_by_size[si]);
    }
    printf("PILLAR1_INSTANCES_END\n");

    double ols_alpha_sz = compute_ols_alpha(xs, ys_sz, NUM_SIZES);
    double ols_alpha_fixed = compute_ols_alpha(xs, ys_fixed, NUM_SIZES);
    double ols_alpha_bm = compute_ols_alpha(xs, ys_bm, NUM_SIZES);

    double secant_alpha_sz = (ys_sz[4] - ys_sz[3]) / (xs[4] - xs[3]);
    double secant_alpha_fixed = (ys_fixed[4] - ys_fixed[3]) / (xs[4] - xs[3]);
    double secant_alpha_bm = (ys_bm[4] - ys_bm[3]) / (xs[4] - xs[3]);

    printf("PILLAR1_SUMMARY total=%d exact_matches=%d rec_verified_n16=%d "
           "ols_alpha_sz=%.6f secant_alpha_sz_128_256=%.6f "
           "ols_alpha_fixed=%.6f secant_alpha_fixed_128_256=%.6f "
           "ols_alpha_bm=%.6f secant_alpha_bm_128_256=%.6f\n",
           total, exact_matches, rec_verified_n16,
           ols_alpha_sz, secant_alpha_sz,
           ols_alpha_fixed, secant_alpha_fixed,
           ols_alpha_bm, secant_alpha_bm);

    return (exact_matches == total && rec_verified_n16 == 2) ? 0 : 1;
}
