/*
 * pillar2_scc_eulerian_condensation_stconn.c
 *
 * Mechanism 2: Strongly-Connected-Component (SCC) Condensation +
 * SCC-Local Eulerian Balancing + Acyclic Condensation-DAG Reachability.
 *
 * Decomposes each general directed graph G into SCCs via Tarjan's algorithm:
 *   - Inside each nontrivial SCC (guaranteed strongly connected), Sinkhorn
 *     Eulerian balancing converges with finite precision b_scc_bal.
 *   - Across the acyclic condensation DAG D, pure-clean-space reachability
 *     (zero catalytic tape) still requires Savitch recursion over D of depth
 *     ceil(log2(|V_scc| - 1)), exposing why SCC condensation does NOT break
 *     alpha < 2.0 on general directed graphs (long_path_distractors,
 *     exp_path_dag, layered_expander NO cuts).
 *
 * Pure ISO C99: compiles with gcc -std=c99 -O3 -Wall -Wextra -Werror -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_N 256
#define MAX_WORDS (MAX_N / 64)
#define MAX_SCC_BAL_ITERS 128

typedef struct {
    int n;
    int s;
    int t;
    uint64_t adj[MAX_N][MAX_WORDS];
    int in_deg[MAX_N];
    int out_deg[MAX_N];
    int edge_count;
} Graph;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void graph_init(Graph *g, int n) {
    memset(g, 0, sizeof(*g));
    g->n = n;
    g->s = 0;
    g->t = n - 1;
}

static void graph_add_edge(Graph *g, int u, int v) {
    if (u < 0 || u >= g->n || v < 0 || v >= g->n || u == v) {
        return;
    }
    uint64_t mask = 1ULL << (v & 63);
    int word = v >> 6;
    if ((g->adj[u][word] & mask) == 0ULL) {
        g->adj[u][word] |= mask;
        g->out_deg[u]++;
        g->in_deg[v]++;
        g->edge_count++;
    }
}

static int graph_has_edge(const Graph *g, int u, int v) {
    return (g->adj[u][v >> 6] >> (v & 63)) & 1ULL ? 1 : 0;
}

static int bfs_reachable(const Graph *g, int s, int t) {
    int visited[MAX_N];
    int queue[MAX_N];
    int head = 0, tail = 0;
    memset(visited, 0, sizeof(visited));
    visited[s] = 1;
    queue[tail++] = s;
    while (head < tail) {
        int u = queue[head++];
        if (u == t) {
            return 1;
        }
        for (int v = 0; v < g->n; v++) {
            if (!visited[v] && graph_has_edge(g, u, v)) {
                visited[v] = 1;
                queue[tail++] = v;
            }
        }
    }
    return 0;
}

static void graph_fingerprint(const Graph *g, uint64_t *out_hash) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int u = 0; u < g->n; u++) {
        for (int w = 0; w < MAX_WORDS; w++) {
            uint64_t x = g->adj[u][w];
            for (int b = 0; b < 8; b++) {
                h ^= (x >> (b * 8)) & 0xffULL;
                h *= 0x100000001b3ULL;
            }
        }
    }
    *out_hash = h;
}

static void build_long_path_distractors(Graph *g, int n, int is_yes, uint64_t seed) {
    graph_init(g, n);
    int mid = n / 2;
    uint64_t rng = seed ^ 0x1111222233334444ULL ^ (uint64_t)n;
    for (int i = 0; i < n - 1; i++) {
        if (!is_yes && i == mid - 1) {
            continue;
        }
        graph_add_edge(g, i, i + 1);
    }
    for (int i = 1; i < n - 1; i++) {
        int back_span = 1 + (int)(splitmix64(&rng) % 3ULL);
        int back_v = i - back_span;
        if (back_v >= 0) {
            if (is_yes || !((i >= mid && back_v < mid) || (i < mid && back_v >= mid))) {
                graph_add_edge(g, i, back_v);
            }
        }
        if ((splitmix64(&rng) & 3ULL) == 0ULL && i + 2 < n - 1) {
            if (is_yes || !(i < mid && i + 2 >= mid)) {
                if ((i % 4) == 0) {
                    graph_add_edge(g, i, i + 2);
                }
            }
        }
    }
    for (int i = 3; i < n; i += 4) {
        int target = i - 3;
        if (target >= 0 && (is_yes || !(target < mid && i >= mid))) {
            graph_add_edge(g, i, target);
        }
    }
}

static void build_layered_expander(Graph *g, int n, int is_yes, uint64_t seed) {
    graph_init(g, n);
    int layers = 4, width = 4;
    if (n == 16) { layers = 4; width = 4; }
    else if (n == 32) { layers = 8; width = 4; }
    else if (n == 64) { layers = 8; width = 8; }
    else if (n == 128) { layers = 16; width = 8; }
    else { layers = 16; width = 16; }

    int cut_layer = layers / 2;
    uint64_t rng = seed ^ 0x5555666677778888ULL ^ (uint64_t)n;

    for (int l = 0; l < layers - 1; l++) {
        if (!is_yes && l == cut_layer - 1) {
            continue;
        }
        int base_u = l * width;
        int base_v = (l + 1) * width;
        int shift1 = 1 + (int)(splitmix64(&rng) % (uint64_t)(width > 1 ? width - 1 : 1));
        int shift2 = (int)(splitmix64(&rng) % (uint64_t)width);
        for (int j = 0; j < width; j++) {
            graph_add_edge(g, base_u + j, base_v + j);
            graph_add_edge(g, base_u + j, base_v + ((j + shift1) % width));
            graph_add_edge(g, base_u + j, base_v + ((3 * j + shift2) % width));
        }
    }
    for (int l = 0; l < layers; l++) {
        int base = l * width;
        for (int j = 0; j < width; j += 2) {
            int next_j = (j + 1) % width;
            graph_add_edge(g, base + j, base + next_j);
        }
    }
}

static void build_exp_path_dag(Graph *g, int n, int is_yes, uint64_t seed) {
    graph_init(g, n);
    int mid = n / 2;
    uint64_t rng = seed ^ 0x9999aaaabbbbccccULL ^ (uint64_t)n;
    for (int i = 0; i < n - 1; i++) {
        if (!is_yes && i < mid && i + 1 >= mid) {
            continue;
        }
        graph_add_edge(g, i, i + 1);
    }
    for (int b = 0; b + 3 < n; b += 4) {
        int b_end = b + 3;
        if (!is_yes && b < mid && b_end >= mid) {
            continue;
        }
        if (is_yes || !(b < mid && b + 2 >= mid)) {
            graph_add_edge(g, b, b + 2);
        }
        if (is_yes || !(b + 1 < mid && b + 3 >= mid)) {
            graph_add_edge(g, b + 1, b + 3);
        }
        if (b + 4 < n && (is_yes || !(b_end < mid && b + 4 >= mid))) {
            if ((splitmix64(&rng) & 1ULL) == 0ULL) {
                graph_add_edge(g, b + 2, b + 4);
            }
        }
    }
    if (is_yes && n >= 2) {
        graph_add_edge(g, n - 2, n - 1);
    }
}

static void build_sparse_er_threshold(Graph *g, int n, int is_yes, uint64_t seed) {
    double p = 1.6 * log((double)n) / (double)n;
    if (p > 0.35) {
        p = 0.35;
    }
    uint64_t threshold = (uint64_t)(p * 1000000.0);
    for (int attempt = 0; attempt < 64; attempt++) {
        graph_init(g, n);
        uint64_t rng = seed ^ 0xddddeeeeffff0001ULL ^ ((uint64_t)n << 16) ^ (uint64_t)attempt;
        for (int u = 0; u < n; u++) {
            for (int v = 0; v < n; v++) {
                if (u == v) continue;
                if ((splitmix64(&rng) % 1000000ULL) < threshold) {
                    graph_add_edge(g, u, v);
                }
            }
        }
        int reach = bfs_reachable(g, g->s, g->t);
        if (is_yes && reach == 1) return;
        if (!is_yes && reach == 0) return;
    }
    if (is_yes) {
        for (int i = 0; i < n - 1; i++) graph_add_edge(g, i, i + 1);
    } else {
        int vis[MAX_N], q[MAX_N], head = 0, tail = 0;
        memset(vis, 0, sizeof(vis));
        vis[g->s] = 1;
        q[tail++] = g->s;
        while (head < tail) {
            int u = q[head++];
            for (int v = 0; v < n; v++) {
                if (!vis[v] && graph_has_edge(g, u, v)) {
                    if (v == g->t) {
                        g->adj[u][v >> 6] &= ~(1ULL << (v & 63));
                        g->out_deg[u]--;
                        g->in_deg[v]--;
                        g->edge_count--;
                    } else {
                        vis[v] = 1;
                        q[tail++] = v;
                    }
                }
            }
        }
    }
}

static void build_instance(Graph *g, int fam_idx, int n, int is_yes) {
    uint64_t base_seed = 0x20261218C0A11E01ULL;
    if (fam_idx == 0) build_long_path_distractors(g, n, is_yes, base_seed + 100ULL);
    else if (fam_idx == 1) build_layered_expander(g, n, is_yes, base_seed + 200ULL);
    else if (fam_idx == 2) build_exp_path_dag(g, n, is_yes, base_seed + 300ULL);
    else build_sparse_er_threshold(g, n, is_yes, base_seed + 400ULL);
}

/* Tarjan's SCC algorithm */
typedef struct {
    int index_counter;
    int indices[MAX_N];
    int lowlink[MAX_N];
    int on_stack[MAX_N];
    int stack[MAX_N];
    int sp;
    int scc_id[MAX_N];
    int scc_size[MAX_N];
    int num_sccs;
} Tarjan;

static void tarjan_dfs(const Graph *g, Tarjan *tj, int v) {
    tj->indices[v] = tj->index_counter;
    tj->lowlink[v] = tj->index_counter;
    tj->index_counter++;
    tj->stack[tj->sp++] = v;
    tj->on_stack[v] = 1;

    for (int w = 0; w < g->n; w++) {
        if (!graph_has_edge(g, v, w)) continue;
        if (tj->indices[w] == -1) {
            tarjan_dfs(g, tj, w);
            if (tj->lowlink[w] < tj->lowlink[v]) {
                tj->lowlink[v] = tj->lowlink[w];
            }
        } else if (tj->on_stack[w]) {
            if (tj->indices[w] < tj->lowlink[v]) {
                tj->lowlink[v] = tj->indices[w];
            }
        }
    }

    if (tj->lowlink[v] == tj->indices[v]) {
        int id = tj->num_sccs++;
        tj->scc_size[id] = 0;
        while (1) {
            int w = tj->stack[--tj->sp];
            tj->on_stack[w] = 0;
            tj->scc_id[w] = id;
            tj->scc_size[id]++;
            if (w == v) break;
        }
    }
}

static void compute_sccs(const Graph *g, Tarjan *tj) {
    memset(tj, 0, sizeof(*tj));
    for (int i = 0; i < g->n; i++) {
        tj->indices[i] = -1;
        tj->scc_id[i] = -1;
    }
    for (int i = 0; i < g->n; i++) {
        if (tj->indices[i] == -1) {
            tarjan_dfs(g, tj, i);
        }
    }
}

static double logsumexp_pair(double a, double b) {
    if (a < b) {
        double tmp = a;
        a = b;
        b = tmp;
    }
    if (b <= -1e29) return a;
    return a + log1p(exp(b - a));
}

/* Check finite Sinkhorn balancing inside each nontrivial SCC */
static void balance_nontrivial_sccs(const Graph *g, const Tarjan *tj,
                                    int *nontrivial_count, int *all_converged,
                                    double *max_log2_cond, double *max_imb_out) {
    *nontrivial_count = 0;
    *all_converged = 1;
    *max_log2_cond = 0.0;
    *max_imb_out = 0.0;
    double tol = 1e-4;

    for (int cid = 0; cid < tj->num_sccs; cid++) {
        if (tj->scc_size[cid] <= 1) continue;
        (*nontrivial_count)++;
        int nodes[MAX_N];
        int m = 0;
        for (int u = 0; u < g->n; u++) {
            if (tj->scc_id[u] == cid) nodes[m++] = u;
        }
        double log_d[MAX_N];
        for (int i = 0; i < m; i++) log_d[i] = 0.0;

        int conv = 0;
        double worst_imb = 1.0;
        double cond = 0.0;
        for (int it = 0; it < MAX_SCC_BAL_ITERS; it++) {
            double log_out[MAX_N], log_in[MAX_N];
            for (int i = 0; i < m; i++) {
                log_out[i] = -1e30;
                log_in[i] = -1e30;
            }
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < m; j++) {
                    if (graph_has_edge(g, nodes[i], nodes[j])) {
                        double lw = log_d[i] - log_d[j];
                        log_out[i] = logsumexp_pair(log_out[i], lw);
                        log_in[j] = logsumexp_pair(log_in[j], lw);
                    }
                }
            }
            worst_imb = 0.0;
            for (int i = 0; i < m; i++) {
                double diff = log_in[i] - log_out[i];
                double imb = fabs(expm1(fabs(diff) > 50.0 ? 50.0 : fabs(diff)));
                if (imb > worst_imb) worst_imb = imb;
                log_d[i] += 0.5 * diff;
            }
            double min_ld = log_d[0], max_ld = log_d[0];
            for (int i = 1; i < m; i++) {
                if (log_d[i] < min_ld) min_ld = log_d[i];
                if (log_d[i] > max_ld) max_ld = log_d[i];
            }
            double center = 0.5 * (min_ld + max_ld);
            for (int i = 0; i < m; i++) log_d[i] -= center;
            cond = (max_ld - min_ld) / log(2.0);
            if (worst_imb <= tol) {
                conv = 1;
                break;
            }
        }
        if (!conv) *all_converged = 0;
        if (cond > *max_log2_cond) *max_log2_cond = cond;
        if (worst_imb > *max_imb_out) *max_imb_out = worst_imb;
    }
}

static int ceil_log2(int x) {
    if (x <= 1) return 0;
    int r = 0, p = 1;
    while (p < x) {
        p <<= 1;
        r++;
    }
    return r;
}

int main(void) {
    static const int ns[5] = {16, 32, 64, 128, 256};
    static const char *fams[4] = {
        "long_path_distractors",
        "layered_expander",
        "exp_path_dag",
        "sparse_er_threshold"
    };
    Graph g;
    Graph dag;
    Tarjan tj;

    for (int ni = 0; ni < 5; ni++) {
        int n = ns[ni];
        double log2_n = log2((double)n);
        double log2_n_sq = log2_n * log2_n;
        int b_n = ceil_log2(n);

        for (int fi = 0; fi < 4; fi++) {
            for (int yi = 0; yi < 2; yi++) {
                int is_yes = (yi == 0) ? 1 : 0;
                build_instance(&g, fi, n, is_yes);
                int bfs_ans = bfs_reachable(&g, g.s, g.t);
                uint64_t fp = 0;
                graph_fingerprint(&g, &fp);

                clock_t t0 = clock();
                compute_sccs(&g, &tj);
                int num_sccs = tj.num_sccs;
                int max_scc = 0, trivial_sccs = 0;
                for (int c = 0; c < num_sccs; c++) {
                    if (tj.scc_size[c] > max_scc) max_scc = tj.scc_size[c];
                    if (tj.scc_size[c] == 1) trivial_sccs++;
                }

                /* Build condensation DAG */
                graph_init(&dag, num_sccs);
                for (int u = 0; u < g.n; u++) {
                    int cu = tj.scc_id[u];
                    for (int v = 0; v < g.n; v++) {
                        if (graph_has_edge(&g, u, v)) {
                            int cv = tj.scc_id[v];
                            if (cu != cv) {
                                graph_add_edge(&dag, cu, cv);
                            }
                        }
                    }
                }
                int cs = tj.scc_id[g.s];
                int ct = tj.scc_id[g.t];
                int mech_ans = bfs_reachable(&dag, cs, ct);

                /* Compute longest path in condensation DAG via DP (Tarjan outputs reverse topo order) */
                int dp[MAX_N];
                int dag_depth = 0;
                for (int c = 0; c < num_sccs; c++) dp[c] = 0;
                for (int c = num_sccs - 1; c >= 0; c--) {
                    for (int d = 0; d < num_sccs; d++) {
                        if (graph_has_edge(&dag, c, d)) {
                            if (dp[c] + 1 > dp[d]) {
                                dp[d] = dp[c] + 1;
                            }
                        }
                    }
                }
                for (int c = 0; c < num_sccs; c++) {
                    if (dp[c] > dag_depth) dag_depth = dp[c];
                }

                int nontrivial_sccs = 0, scc_bal_all_conv = 1;
                double scc_max_log2_cond = 0.0, scc_max_imb = 0.0;
                balance_nontrivial_sccs(&g, &tj, &nontrivial_sccs, &scc_bal_all_conv,
                                        &scc_max_log2_cond, &scc_max_imb);
                clock_t t1 = clock();
                double t_us = 1e6 * (double)(t1 - t0) / (double)CLOCKS_PER_SEC;

                /* Clean-space accounting:
                 * - Inside the largest SCC: Reingold-style balanced walk space is O(log |C_max|).
                 * - Across the condensation DAG D: pure-clean-space reachability without
                 *   catalytic tape requires Savitch recursion over D of depth ceil(log2(dag_depth))
                 *   (minimum 1 if cs != ct), with vertex IDs of b_scc = ceil(log2(num_sccs)) bits.
                 *   S_clean_cond_bits = scc_local_bits + dag_savitch_depth * (3 * b_scc + 1)
                 */
                int scc_local_bits = (max_scc > 1) ? (2 * ceil_log2(max_scc)) : 0;
                int b_scc = ceil_log2(num_sccs);
                int dag_sav_depth = (dag_depth > 0) ? ceil_log2(dag_depth) : 0;
                if (dag_sav_depth == 0 && cs != ct) dag_sav_depth = 1;
                int dag_sav_bits = dag_sav_depth * (3 * b_scc + 1);
                /* Baseline: also note full-graph Savitch bits for comparison */
                int s_clean_cond_bits = (dag_sav_bits > 0 ? dag_sav_bits : b_n) + scc_local_bits;
                double ratio = (double)s_clean_cond_bits / log2_n_sq;

                printf("{\"pillar\":2,\"n\":%d,\"family\":\"%s\",\"label\":\"%s\","
                       "\"edges\":%d,\"bfs_ans\":%d,\"mech_ans\":%d,\"match\":%d,"
                       "\"num_sccs\":%d,\"max_scc_size\":%d,\"trivial_sccs\":%d,"
                       "\"nontrivial_sccs\":%d,\"dag_edges\":%d,\"dag_depth\":%d,"
                       "\"scc_bal_all_conv\":%d,\"scc_max_log2_cond\":%.6f,"
                       "\"scc_max_imb\":%.6e,"
                       "\"log2_n\":%.6f,\"scc_local_bits\":%d,\"dag_sav_depth\":%d,"
                       "\"dag_sav_bits\":%d,\"s_clean_cond_bits\":%d,"
                       "\"s_clean_over_log2_sq\":%.6f,\"t_us\":%.3f,"
                       "\"graph_fp\":\"%016llx\"}\n",
                       n, fams[fi], is_yes ? "YES" : "NO",
                       g.edge_count, bfs_ans, mech_ans, (bfs_ans == mech_ans) ? 1 : 0,
                       num_sccs, max_scc, trivial_sccs,
                       nontrivial_sccs, dag.edge_count, dag_depth,
                       scc_bal_all_conv, scc_max_log2_cond, scc_max_imb,
                       log2_n, scc_local_bits, dag_sav_depth,
                       dag_sav_bits, s_clean_cond_bits,
                       ratio, t_us, (unsigned long long)fp);
            }
        }
    }
    return 0;
}
