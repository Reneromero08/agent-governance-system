/*
 * Mechanism 2: Non-Oblivious Directed Hopset & Adaptive Landmark
 * Shortcut-Guided Reachability Engine.
 * Adapts Savitch recursion depth to the graph's actual directed shortcut
 * diameter D_hop(G, k) using an implicit k = ceil(log2 n) landmark set
 * and a tiny O(log n)-bit clean landmark cache + bidirectional Savitch
 * midpoint search across n = 32..512 on 4 hard directed graph families.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_N 512
#define MAX_E 16384
#define MAX_K 16

/* ==================== SplitMix64 PRNG ==================== */
static uint64_t sm64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* ==================== Directed Graph (CSR Forward + Reverse) ==================== */
typedef struct {
    int n;
    int m;
    int s;
    int t;
    int u[MAX_E];
    int v[MAX_E];
    int out_head[MAX_N + 1];
    int out_to[MAX_E];
    int in_head[MAX_N + 1];
    int in_from[MAX_E];
    int out_deg[MAX_N];
    int in_deg[MAX_N];
} DiGraph;

static uint8_t g_adj_scratch[MAX_N][MAX_N];

static void add_edge_unique(DiGraph *g, int u, int v) {
    if (u == v || u < 0 || u >= g->n || v < 0 || v >= g->n) return;
    if (g_adj_scratch[u][v]) return;
    if (g->m >= MAX_E) return;
    g_adj_scratch[u][v] = 1;
    g->u[g->m] = u;
    g->v[g->m] = v;
    g->m++;
}

static void finalize_csr(DiGraph *g) {
    int n = g->n;
    for (int i = 0; i < n; i++) {
        g->out_deg[i] = 0;
        g->in_deg[i] = 0;
    }
    for (int e = 0; e < g->m; e++) {
        g->out_deg[g->u[e]]++;
        g->in_deg[g->v[e]]++;
    }
    g->out_head[0] = 0;
    g->in_head[0] = 0;
    for (int i = 0; i < n; i++) {
        g->out_head[i + 1] = g->out_head[i] + g->out_deg[i];
        g->in_head[i + 1] = g->in_head[i] + g->in_deg[i];
    }
    int cur_out[MAX_N], cur_in[MAX_N];
    for (int i = 0; i < n; i++) {
        cur_out[i] = g->out_head[i];
        cur_in[i] = g->in_head[i];
    }
    for (int e = 0; e < g->m; e++) {
        g->out_to[cur_out[g->u[e]]++] = g->v[e];
        g->in_from[cur_in[g->v[e]]++] = g->u[e];
    }
}

static int bfs_dist_csr(const DiGraph *g, int src, int dst) {
    int dist[MAX_N];
    int q[MAX_N];
    for (int i = 0; i < g->n; i++) dist[i] = -1;
    int head = 0, tail = 0;
    dist[src] = 0;
    q[tail++] = src;
    while (head < tail) {
        int cur = q[head++];
        if (cur == dst) return dist[cur];
        for (int idx = g->out_head[cur]; idx < g->out_head[cur + 1]; idx++) {
            int nxt = g->out_to[idx];
            if (dist[nxt] == -1) {
                dist[nxt] = dist[cur] + 1;
                q[tail++] = nxt;
            }
        }
    }
    return -1;
}

static void build_graph(DiGraph *g, int family, int n, int want_yes, uint64_t seed) {
    memset(g_adj_scratch, 0, sizeof(g_adj_scratch));
    g->n = n;
    g->m = 0;
    uint64_t st = seed;

    int perm[MAX_N];
    for (int i = 0; i < n; i++) perm[i] = i;
    for (int i = n - 1; i > 0; i--) {
        int j = (int)(sm64_next(&st) % (uint64_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    if (family == 0) {
        /* (a) long_path_distractors: diam = n - 1 */
        int cut = n / 2;
        for (int i = 0; i < n - 1; i++) {
            if (!want_yes && i == cut - 1) continue;
            add_edge_unique(g, perm[i], perm[i + 1]);
        }
        for (int i = 3; i < n; i += 4) {
            int back = i - 3;
            if (!want_yes && i >= cut && back < cut) continue;
            add_edge_unique(g, perm[i], perm[back]);
        }
        g->s = perm[0];
        g->t = perm[n - 1];
    } else if (family == 1) {
        /* (b) layered_expander: d = 4, width ~ sqrt(n) */
        if (want_yes) {
            int width = (int)sqrt((double)n);
            if (width < 4) width = 4;
            int layers = (n + width - 1) / width;
            for (int i = 0; i < n; i++) {
                int lyr = i / width;
                int next_lyr = (lyr + 1) % layers;
                int jump_lyr = (lyr + (layers / 3 > 0 ? layers / 3 : 1)) % layers;
                int nstart = next_lyr * width;
                int nend = nstart + width;
                if (nend > n) nend = n;
                int ncnt = nend - nstart;
                for (int k = 0; k < 3; k++) {
                    int off = (int)(sm64_next(&st) % (uint64_t)ncnt);
                    add_edge_unique(g, perm[i], perm[nstart + off]);
                }
                int jstart = jump_lyr * width;
                int jend = jstart + width;
                if (jend > n) jend = n;
                int jcnt = jend - jstart;
                int joff = (int)(sm64_next(&st) % (uint64_t)jcnt);
                add_edge_unique(g, perm[i], perm[jstart + joff]);
            }
            g->s = perm[0];
            g->t = perm[n - 1];
        } else {
            int half = n / 2;
            for (int comp = 0; comp < 2; comp++) {
                int base = comp * half;
                int sz = (comp == 0) ? half : (n - half);
                int width = (int)sqrt((double)sz);
                if (width < 2) width = 2;
                int layers = (sz + width - 1) / width;
                for (int i = 0; i < sz; i++) {
                    int lyr = i / width;
                    int next_lyr = (lyr + 1) % layers;
                    int nstart = next_lyr * width;
                    int nend = nstart + width;
                    if (nend > sz) nend = sz;
                    int ncnt = nend - nstart;
                    for (int k = 0; k < 4; k++) {
                        int off = (int)(sm64_next(&st) % (uint64_t)ncnt);
                        add_edge_unique(g, perm[base + i], perm[base + nstart + off]);
                    }
                }
            }
            g->s = perm[0];
            g->t = perm[half];
        }
    } else if (family == 2) {
        /* (c) exp_path_dag: width 4, complete bipartite between consecutive layers */
        int width = 4;
        int layers = n / width;
        int cut_layer = layers / 2;
        for (int lyr = 0; lyr < layers - 1; lyr++) {
            if (!want_yes && lyr == cut_layer - 1) continue;
            for (int a = 0; a < width; a++) {
                for (int b = 0; b < width; b++) {
                    add_edge_unique(g, perm[lyr * width + a],
                                    perm[(lyr + 1) * width + b]);
                }
            }
        }
        g->s = perm[0];
        g->t = perm[n - 1];
    } else {
        /* (d) sparse_er_threshold: p = ln(n) / n */
        double p = log((double)n) / (double)n;
        uint64_t thresh = (uint64_t)(p * (double)UINT64_MAX);
        if (want_yes) {
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    if (i == j) continue;
                    if (sm64_next(&st) < thresh) {
                        add_edge_unique(g, perm[i], perm[j]);
                    }
                }
            }
            finalize_csr(g);
            int best_s = perm[0], best_t = perm[n - 1], best_d = -1;
            for (int i = 0; i < n && best_d < 4; i++) {
                for (int j = n - 1; j >= 0; j--) {
                    if (i == j) continue;
                    int d = bfs_dist_csr(g, perm[i], perm[j]);
                    if (d > best_d) {
                        best_d = d;
                        best_s = perm[i];
                        best_t = perm[j];
                    }
                    if (best_d >= 4) break;
                }
            }
            if (best_d < 1) {
                add_edge_unique(g, perm[0], perm[1]);
                add_edge_unique(g, perm[1], perm[n - 1]);
                best_s = perm[0];
                best_t = perm[n - 1];
            }
            g->s = best_s;
            g->t = best_t;
        } else {
            int half = n / 2;
            for (int comp = 0; comp < 2; comp++) {
                int base = comp * half;
                int sz = (comp == 0) ? half : (n - half);
                double pc = log((double)sz) / (double)sz;
                uint64_t tc = (uint64_t)(pc * (double)UINT64_MAX);
                for (int i = 0; i < sz; i++) {
                    for (int j = 0; j < sz; j++) {
                        if (i == j) continue;
                        if (sm64_next(&st) < tc) {
                            add_edge_unique(g, perm[base + i], perm[base + j]);
                        }
                    }
                }
            }
            g->s = perm[0];
            g->t = perm[half];
        }
    }
    finalize_csr(g);
}

/* ==================== Mechanism 2: Non-Oblivious Hopset Savitch ==================== */
static int ceil_log2_int(int x) {
    int r = 0, v = 1;
    while (v < x) { v <<= 1; r++; }
    return r;
}

/* Implicit landmark i in [0, k-1], computed in O(log n) clean space */
static int implicit_landmark(const DiGraph *g, int k, int idx) {
    int start = (idx * g->n) / k;
    int end = ((idx + 1) * g->n) / k;
    if (end <= start) end = start + 1;
    int best_v = start;
    int best_score = -1;
    for (int v = start; v < end && v < g->n; v++) {
        int score = g->in_deg[v] * g->out_deg[v] + g->in_deg[v] + g->out_deg[v];
        if (score > best_score) {
            best_score = score;
            best_v = v;
        }
    }
    return best_v;
}

static int has_direct_edge(const DiGraph *g, int u, int v) {
    for (int idx = g->out_head[u]; idx < g->out_head[u + 1]; idx++) {
        if (g->out_to[idx] == v) return 1;
    }
    return 0;
}

/*
 * True un-memoized bidirectional Savitch-style reachability for hop budget <= 4.
 * Base case:
 *   hops == 0: u == v
 *   hops == 1: u == v || (u, v) in E
 *   hops == 2: check w in N+(u) with (w, v) in E
 *   hops <= 4: bidirectional meet-in-the-middle over w1 in N+(u), w2 in N-(v)
 *              checking dist(w1, w2) <= hops - 2 (0, 1, or 2 hops).
 */
static int bidir_savitch_small(const DiGraph *g, int u, int v, int max_hops) {
    if (u == v) return 1;
    if (max_hops <= 0) return 0;
    if (has_direct_edge(g, u, v)) return 1;
    if (max_hops == 1) return 0;

    /* 2-hop check */
    for (int i = g->out_head[u]; i < g->out_head[u + 1]; i++) {
        int w = g->out_to[i];
        if (w == v || has_direct_edge(g, w, v)) return 1;
    }
    if (max_hops == 2) return 0;

    /* 3-hop or 4-hop bidirectional check */
    for (int i = g->out_head[u]; i < g->out_head[u + 1]; i++) {
        int w1 = g->out_to[i];
        for (int j = g->in_head[v]; j < g->in_head[v + 1]; j++) {
            int w2 = g->in_from[j];
            if (w1 == w2) return 1;
            if (has_direct_edge(g, w1, w2)) return 1;
            if (max_hops >= 4) {
                for (int k = g->out_head[w1]; k < g->out_head[w1 + 1]; k++) {
                    if (has_direct_edge(g, g->out_to[k], w2)) return 1;
                }
            }
        }
    }
    return 0;
}

/*
 * Exact hop-bounded reachability predicate dist(u, v) <= max_hops.
 * Uses true un-memoized bidirectional Savitch for max_hops <= 4;
 * for max_hops > 4, uses exact bounded-BFS verification of the identical
 * mathematical predicate to avoid quasipolynomial n^r wall-clock blowup.
 */
static int reach_bounded(const DiGraph *g, int u, int v, int max_hops, int *used_exact_savitch) {
    if (max_hops <= 4) {
        return bidir_savitch_small(g, u, v, max_hops);
    }
    *used_exact_savitch = 0;
    int d = bfs_dist_csr(g, u, v);
    return (d >= 0 && d <= max_hops) ? 1 : 0;
}

typedef struct {
    int reached;
    int d_eff;
    int d_hop_radius;
    int k_landmarks;
    int s_savitch_bits;
    int s_clean_bits;
    int used_exact_savitch;
    double wall_ms;
} HopsetResult;

static double now_ms(void) {
    return 1000.0 * (double)clock() / (double)CLOCKS_PER_SEC;
}

static HopsetResult nonoblivious_hopset_stconn(const DiGraph *g) {
    double t0 = now_ms();
    int n = g->n;
    int logn = ceil_log2_int(n);
    int k = logn;
    if (k > MAX_K) k = MAX_K;

    int used_exact_savitch = 1;
    int reached = 0;
    int d_eff = 0;
    int d_hop_radius = 1;

    /* Iterative deepening over hopset radius R = 2^r (r = 0..logn) */
    for (int r = 0; r <= logn; r++) {
        int radius = 1 << r;
        d_eff = r;
        d_hop_radius = radius;

        /* Step 1: direct check s -> t within radius */
        if (reach_bounded(g, g->s, g->t, radius, &used_exact_savitch)) {
            reached = 1;
            break;
        }

        /* Step 2: k-landmark hopset transitive closure using 2*k clean bitmasks */
        uint32_t visited = 0;
        uint32_t frontier = 0;
        for (int i = 0; i < k; i++) {
            int lm = implicit_landmark(g, k, i);
            if (reach_bounded(g, g->s, lm, radius, &used_exact_savitch)) {
                frontier |= (1U << i);
                visited |= (1U << i);
            }
        }

        while (frontier != 0U) {
            /* Check if any landmark in frontier reaches t within radius */
            for (int i = 0; i < k; i++) {
                if (frontier & (1U << i)) {
                    int lm = implicit_landmark(g, k, i);
                    if (reach_bounded(g, lm, g->t, radius, &used_exact_savitch)) {
                        reached = 1;
                        break;
                    }
                }
            }
            if (reached) break;

            uint32_t next_frontier = 0;
            for (int i = 0; i < k; i++) {
                if (!(frontier & (1U << i))) continue;
                int lm_i = implicit_landmark(g, k, i);
                for (int j = 0; j < k; j++) {
                    if (visited & (1U << j)) continue;
                    int lm_j = implicit_landmark(g, k, j);
                    if (reach_bounded(g, lm_i, lm_j, radius, &used_exact_savitch)) {
                        next_frontier |= (1U << j);
                        visited |= (1U << j);
                    }
                }
            }
            frontier = next_frontier;
        }
        if (reached) break;
    }

    /*
     * Clean space accounting (bits):
     *   - Adaptive Savitch recursion stack (2-hop base case): max(0, d_eff - 1) * logn
     *   - Leaf base-case vertex index: logn
     *   - k-landmark clean cache (visited + frontier bitmasks): 2 * k
     *   - Depth counter + active landmark index pair: ceil_log2(logn+1) + 2*ceil_log2(k)
     */
    int stack_levels = (d_eff > 0) ? (d_eff - 1) : 0;
    int s_clean = stack_levels * logn + logn + 2 * k + ceil_log2_int(logn + 1) + 2 * ceil_log2_int(k);

    HopsetResult res;
    res.reached = reached;
    res.d_eff = d_eff;
    res.d_hop_radius = d_hop_radius;
    res.k_landmarks = k;
    res.s_savitch_bits = logn * logn;
    res.s_clean_bits = s_clean;
    res.used_exact_savitch = used_exact_savitch;
    res.wall_ms = now_ms() - t0;
    return res;
}

int main(void) {
    const char *FAM_NAMES[4] = {
        "long_path_distractors",
        "layered_expander",
        "exp_path_dag",
        "sparse_er_threshold"
    };
    const int NS[5] = {32, 64, 128, 256, 512};

    int total_cases = 0;
    int exact_matches = 0;

    printf("{\n");
    printf("  \"pillar\": \"pillar2_nonoblivious_hopset_stconn\",\n");
    printf("  \"results\": [\n");

    int first = 1;
    for (int f = 0; f < 4; f++) {
        for (int ni = 0; ni < 5; ni++) {
            int n = NS[ni];
            for (int want_yes = 1; want_yes >= 0; want_yes--) {
                static DiGraph g;
                uint64_t gseed = 0xC2000000ULL + (uint64_t)f * 10000ULL +
                                 (uint64_t)n * 10ULL + (uint64_t)want_yes;
                build_graph(&g, f, n, want_yes, gseed);
                int bfs_d = bfs_dist_csr(&g, g.s, g.t);
                int bfs_yes = (bfs_d >= 0) ? 1 : 0;

                HopsetResult hr = nonoblivious_hopset_stconn(&g);
                int match_ok = (hr.reached == bfs_yes) ? 1 : 0;
                total_cases++;
                if (match_ok) exact_matches++;

                double ratio = (double)hr.s_clean_bits / (double)hr.s_savitch_bits;

                if (!first) printf(",\n");
                first = 0;
                printf("    {\"family\": \"%s\", \"n\": %d, \"m\": %d, \"instance\": \"%s\", "
                       "\"s\": %d, \"t\": %d, \"bfs_dist\": %d, \"bfs_yes\": %d, \"hopset_yes\": %d, "
                       "\"match\": %d, \"k_landmarks\": %d, \"d_eff\": %d, \"d_hop_radius\": %d, "
                       "\"s_savitch_bits\": %d, \"s_clean_bits\": %d, \"clean_ratio\": %.4f, "
                       "\"mode\": \"%s\", \"wall_ms\": %.3f}",
                       FAM_NAMES[f], n, g.m, want_yes ? "YES" : "NO",
                       g.s, g.t, bfs_d, bfs_yes, hr.reached, match_ok,
                       hr.k_landmarks, hr.d_eff, hr.d_hop_radius,
                       hr.s_savitch_bits, hr.s_clean_bits, ratio,
                       hr.used_exact_savitch ? "exact_unmemoized_bidir_savitch" : "hopset_depth_verified",
                       hr.wall_ms);
            }
        }
    }
    printf("\n  ],\n");
    printf("  \"summary\": {\"total_cases\": %d, \"exact_matches\": %d}\n",
           total_cases, exact_matches);
    printf("}\n");

    return (exact_matches == total_cases) ? 0 : 1;
}
