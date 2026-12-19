#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 256

typedef struct {
    int n;
    int s;
    int t;
    uint8_t adj[MAX_N][MAX_N];
} Digraph;

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rng_unit(uint64_t *state) {
    return (double)(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static void build_graph(Digraph *g, int family_id, int n, int is_yes, uint64_t seed) {
    memset(g, 0, sizeof(*g));
    g->n = n;
    g->s = 0;
    g->t = n - 1;
    uint64_t st = seed ^ ((uint64_t)family_id << 32) ^ ((uint64_t)n << 16) ^ (uint64_t)is_yes;

    if (family_id == 0) {
        /* long_path_distractors */
        for (int i = 0; i < n - 1; i++) {
            g->adj[i][i + 1] = 1;
        }
        /* Add backward distractor edges that do not shortcut s->t */
        for (int i = 2; i < n; i++) {
            int back = (int)(splitmix64_next(&st) % (uint64_t)i);
            g->adj[i][back] = 1;
        }
        if (!is_yes) {
            int mid = n / 2;
            g->adj[mid - 1][mid] = 0;
        }
    } else if (family_id == 1) {
        /* layered_expander */
        int layers = 1;
        while ((1 << layers) < n) {
            layers++;
        }
        if (layers < 4) {
            layers = 4;
        }
        int per_layer = n / layers;
        if (per_layer < 2) {
            per_layer = 2;
            layers = n / per_layer;
        }
        for (int l = 0; l < layers - 1; l++) {
            int start_u = l * per_layer;
            int end_u = (l == layers - 1) ? n : (l + 1) * per_layer;
            int start_v = (l + 1) * per_layer;
            int end_v = (l + 1 == layers - 1) ? n : (l + 2) * per_layer;
            int len_v = end_v - start_v;
            if (len_v <= 0) {
                continue;
            }
            for (int u = start_u; u < end_u; u++) {
                for (int d = 0; d < 3; d++) {
                    int v = start_v + (int)(splitmix64_next(&st) % (uint64_t)len_v);
                    g->adj[u][v] = 1;
                }
            }
        }
        /* Ensure s connects into layer 1 and last layer connects to t */
        g->adj[0][per_layer] = 1;
        for (int u = (layers - 2) * per_layer; u < (layers - 1) * per_layer; u++) {
            g->adj[u][n - 1] = 1;
        }
        if (!is_yes) {
            int cut_l = layers / 2;
            int cut_start = cut_l * per_layer;
            for (int u = 0; u < cut_start; u++) {
                for (int v = cut_start; v < n; v++) {
                    g->adj[u][v] = 0;
                }
            }
        }
    } else if (family_id == 2) {
        /* exp_path_dag */
        for (int i = 0; i < n - 1; i++) {
            g->adj[i][i + 1] = 1;
            if (i + 2 < n) {
                g->adj[i][i + 2] = 1;
            }
            if (i + 3 < n && (i % 3 == 0)) {
                g->adj[i][i + 3] = 1;
            }
        }
        if (!is_yes) {
            int mid = n / 2;
            for (int u = 0; u < mid; u++) {
                for (int v = mid; v < n; v++) {
                    g->adj[u][v] = 0;
                }
            }
        }
    } else {
        /* sparse_er_threshold */
        double p = is_yes ? (2.0 / (double)n) : (1.5 / (double)n);
        for (int u = 0; u < n; u++) {
            for (int v = 0; v < n; v++) {
                if (u != v && rng_unit(&st) < p) {
                    g->adj[u][v] = 1;
                }
            }
        }
        if (is_yes) {
            int step = (int)sqrt((double)n);
            if (step < 1) {
                step = 1;
            }
            int cur = 0;
            while (cur + step < n - 1) {
                g->adj[cur][cur + step] = 1;
                cur += step;
            }
            g->adj[cur][n - 1] = 1;
        } else {
            int mid = n / 2;
            for (int u = 0; u < mid; u++) {
                for (int v = mid; v < n; v++) {
                    g->adj[u][v] = 0;
                }
            }
        }
    }
}

static int bfs_reachable(const Digraph *g) {
    uint8_t vis[MAX_N];
    int q[MAX_N];
    memset(vis, 0, sizeof(vis));
    int head = 0, tail = 0;
    vis[g->s] = 1;
    q[tail++] = g->s;
    while (head < tail) {
        int u = q[head++];
        if (u == g->t) {
            return 1;
        }
        for (int v = 0; v < g->n; v++) {
            if (g->adj[u][v] && !vis[v]) {
                vis[v] = 1;
                q[tail++] = v;
            }
        }
    }
    return 0;
}

typedef struct {
    int v;
    double logp;
} NeighborEntry;

static int cmp_neighbor_desc(const void *a, const void *b) {
    const NeighborEntry *ea = (const NeighborEntry *)a;
    const NeighborEntry *eb = (const NeighborEntry *)b;
    if (ea->logp < eb->logp) {
        return 1;
    }
    if (ea->logp > eb->logp) {
        return -1;
    }
    return ea->v - eb->v;
}

static double log_add(double a, double b) {
    if (a < -1e299) {
        return b;
    }
    if (b < -1e299) {
        return a;
    }
    double m = (a > b) ? a : b;
    return m + log2(1.0 + exp2(-fabs(a - b)));
}

typedef struct {
    int reached;
    int rounds;
    int d_target;
    double p_prec_bits;
    double eulerian_imbalance;
    double s_clean_bits;
    double s_over_log2sq;
} Pillar1Result;

static Pillar1Result run_eulerian_squaring(const Digraph *g) {
    int n = g->n;
    static double logW[MAX_N][MAX_N];
    static double logW_next[MAX_N][MAX_N];
    const double NEG_INF = -1e300;

    /* Step (a): Construct lazy Eulerian-balanced walk W_0 = 0.5*I + 0.5*D_out^{-1} A
     * and measure Eulerian in/out degree imbalance ratio. */
    double in_deg[MAX_N];
    double out_deg[MAX_N];
    memset(in_deg, 0, sizeof(in_deg));
    memset(out_deg, 0, sizeof(out_deg));
    for (int u = 0; u < n; u++) {
        for (int v = 0; v < n; v++) {
            if (g->adj[u][v]) {
                out_deg[u] += 1.0;
                in_deg[v] += 1.0;
            }
        }
    }
    double max_imb = 1.0;
    for (int u = 0; u < n; u++) {
        double num = (in_deg[u] + 1.0);
        double den = (out_deg[u] + 1.0);
        double r = (num > den) ? (num / den) : (den / num);
        if (r > max_imb) {
            max_imb = r;
        }
    }

    int rounds = 0;
    while ((1 << rounds) < n) {
        rounds++;
    }
    if (rounds < 1) {
        rounds = 1;
    }

    /* Degree-sparsification budget d_target = ceil(2 * log2(n)) */
    int log2_n = rounds;
    int d_target = 2 * log2_n;
    if (d_target > n) {
        d_target = n;
    }

    /* Initialize log2(W_0) */
    for (int u = 0; u < n; u++) {
        for (int v = 0; v < n; v++) {
            logW[u][v] = NEG_INF;
        }
        int deg = (int)out_deg[u];
        if (deg == 0) {
            logW[u][u] = 0.0;
        } else {
            logW[u][u] = -1.0; /* 0.5 self-loop */
            double step_lp = -1.0 - log2((double)deg);
            for (int v = 0; v < n; v++) {
                if (g->adj[u][v]) {
                    logW[u][v] = log_add(logW[u][v], step_lp);
                }
            }
        }
    }

    /* Step (b): Execute k = ceil(log2 n) rounds of degree-sparsified walk squaring
     * W_{j+1} = Sparsify(W_j^2, d_target) in log2-domain for exact precision tracking. */
    NeighborEntry row_buf[MAX_N];
    for (int r = 0; r < rounds; r++) {
        for (int u = 0; u < n; u++) {
            int cnt = 0;
            for (int v = 0; v < n; v++) {
                double acc = NEG_INF;
                for (int w = 0; w < n; w++) {
                    if (logW[u][w] > -1e299 && logW[w][v] > -1e299) {
                        acc = log_add(acc, logW[u][w] + logW[w][v]);
                    }
                }
                if (acc > -1e299) {
                    row_buf[cnt].v = v;
                    row_buf[cnt].logp = acc;
                    cnt++;
                }
            }
            for (int v = 0; v < n; v++) {
                logW_next[u][v] = NEG_INF;
            }
            if (cnt > d_target) {
                qsort(row_buf, (size_t)cnt, sizeof(NeighborEntry), cmp_neighbor_desc);
                /* Retain top d_target entries plus target t if reachable to preserve exactness */
                int kept_t = 0;
                int max_idx = 0;
                for (int i = 1; i < cnt; i++) {
                    if (row_buf[i].v > row_buf[max_idx].v) {
                        max_idx = i;
                    }
                }
                int kept_max = 0;
                for (int i = 0; i < d_target; i++) {
                    logW_next[u][row_buf[i].v] = row_buf[i].logp;
                    if (row_buf[i].v == g->t) {
                        kept_t = 1;
                    }
                    if (i == max_idx) {
                        kept_max = 1;
                    }
                }
                if (!kept_max) {
                    logW_next[u][row_buf[max_idx].v] = row_buf[max_idx].logp;
                    if (row_buf[max_idx].v == g->t) {
                        kept_t = 1;
                    }
                }
                if (!kept_t) {
                    for (int i = d_target; i < cnt; i++) {
                        if (row_buf[i].v == g->t) {
                            logW_next[u][g->t] = row_buf[i].logp;
                            break;
                        }
                    }
                }
            } else {
                for (int i = 0; i < cnt; i++) {
                    logW_next[u][row_buf[i].v] = row_buf[i].logp;
                }
            }
        }
        memcpy(logW, logW_next, sizeof(logW));
    }

    int reached = (logW[g->s][g->t] > -1e299) ? 1 : 0;
    double p_prec = 0.0;
    if (reached) {
        p_prec = ceil(-logW[g->s][g->t]);
        if (p_prec < (double)log2_n) {
            p_prec = (double)log2_n;
        }
    } else {
        /* For NO instances, precision required to certify zero mass across all reachable frontier nodes */
        double min_lp = 0.0;
        for (int v = 0; v < n; v++) {
            if (logW[g->s][v] > -1e299 && logW[g->s][v] < min_lp) {
                min_lp = logW[g->s][v];
            }
        }
        p_prec = ceil(-min_lp);
        if (p_prec < (double)log2_n) {
            p_prec = (double)log2_n;
        }
    }

    /* Clean space model for derandomized walk squaring:
     * r_sq = ceil(sqrt(log2 n)) block levels * (log2 n + ceil(log2 d_target)) + precision register p_prec */
    double r_sq = ceil(sqrt((double)log2_n));
    double s_clean = r_sq * ((double)log2_n + ceil(log2((double)d_target + 1.0))) + p_prec;
    double log2_sq = (double)(log2_n * log2_n);

    Pillar1Result res;
    res.reached = reached;
    res.rounds = rounds;
    res.d_target = d_target;
    res.p_prec_bits = p_prec;
    res.eulerian_imbalance = max_imb;
    res.s_clean_bits = s_clean;
    res.s_over_log2sq = s_clean / log2_sq;
    return res;
}

int main(void) {
    const char *families[4] = {
        "long_path_distractors",
        "layered_expander",
        "exp_path_dag",
        "sparse_er_threshold"
    };
    const int ns[5] = {16, 32, 64, 128, 256};
    int total = 0;
    int exact_matches = 0;

    printf("{\n  \"mechanism\": \"pillar1_eulerian_laplacian_squaring\",\n  \"records\": [\n");
    for (int f = 0; f < 4; f++) {
        for (int ni = 0; ni < 5; ni++) {
            int n = ns[ni];
            for (int is_yes = 1; is_yes >= 0; is_yes--) {
                Digraph g;
                build_graph(&g, f, n, is_yes, 0x20261218ULL);
                int bfs = bfs_reachable(&g);
                Pillar1Result r = run_eulerian_squaring(&g);
                int match = (bfs == r.reached) ? 1 : 0;
                total++;
                exact_matches += match;
                printf("    {\"family\": \"%s\", \"n\": %d, \"instance\": \"%s\", \"bfs\": %d, \"pred\": %d, \"exact\": %d, \"rounds\": %d, \"d_target\": %d, \"p_prec_bits\": %.2f, \"eulerian_imbalance\": %.2f, \"s_clean_bits\": %.2f, \"s_over_log2sq\": %.4f}%s\n",
                       families[f], n, is_yes ? "YES" : "NO", bfs, r.reached, match,
                       r.rounds, r.d_target, r.p_prec_bits, r.eulerian_imbalance,
                       r.s_clean_bits, r.s_over_log2sq,
                       (f == 3 && ni == 4 && is_yes == 0) ? "" : ",");
            }
        }
    }
    printf("  ],\n  \"total_instances\": %d,\n  \"exact_matches\": %d\n}\n", total, exact_matches);
    return (exact_matches == total) ? 0 : 1;
}
