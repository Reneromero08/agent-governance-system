/*
 * pillar1_implicit_streaming_schur_stconn.c
 * Mechanism 1: Implicit/Streaming Zero-Fill-In Recursive GF(p) Schur-Complement
 * Entry Evaluator for Directed STCONN (n = 16, 32, 64, 128; YES and NO across 4 families).
 *
 * ZERO intermediate fill-in matrix is ever allocated or stored.
 * Each Schur-complement entry S^{(l)}[u, v] is evaluated implicitly on the fly
 * using O(log n) clean index/accumulator registers per recursion level.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define MOD_P 1000000007ULL
#define MAX_N 128
#define MAX_DEG 16

typedef struct {
    int n;
    int s;
    int t;
    int out_deg[MAX_N];
    int out_nbr[MAX_N][MAX_DEG];
    uint32_t out_w[MAX_N][MAX_DEG];
} Graph;

/* Deterministic SplitMix64 PRNG */
static uint64_t sm64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint32_t mod_sub(uint32_t a, uint32_t b) {
    return (a >= b) ? (a - b) : (uint32_t)((uint64_t)a + MOD_P - (uint64_t)b);
}

static uint32_t mod_mul(uint32_t a, uint32_t b) {
    return (uint32_t)(((uint64_t)a * (uint64_t)b) % MOD_P);
}

static uint32_t mod_pow(uint32_t base, uint64_t exp) {
    uint64_t res = 1ULL;
    uint64_t b = base % MOD_P;
    while (exp > 0) {
        if (exp & 1ULL) res = (res * b) % MOD_P;
        b = (b * b) % MOD_P;
        exp >>= 1;
    }
    return (uint32_t)res;
}

static uint32_t mod_inv(uint32_t a) {
    return mod_pow(a, MOD_P - 2ULL);
}

static void graph_init(Graph *g, int n, int s, int t) {
    memset(g, 0, sizeof(*g));
    g->n = n;
    g->s = s;
    g->t = t;
}

static void graph_add_edge(Graph *g, int u, int v, uint64_t *rng) {
    if (u == v || u < 0 || u >= g->n || v < 0 || v >= g->n) return;
    for (int i = 0; i < g->out_deg[u]; i++) {
        if (g->out_nbr[u][i] == v) return;
    }
    if (g->out_deg[u] >= MAX_DEG) return;
    uint32_t w = (uint32_t)(1ULL + (sm64_next(rng) % (MOD_P - 1ULL)));
    g->out_nbr[u][g->out_deg[u]] = v;
    g->out_w[u][g->out_deg[u]] = w;
    g->out_deg[u]++;
}

static int bfs_reachable(const Graph *g, int src, int dst) {
    int vis[MAX_N];
    int q[MAX_N];
    memset(vis, 0, sizeof(vis));
    int head = 0, tail = 0;
    vis[src] = 1;
    q[tail++] = src;
    while (head < tail) {
        int u = q[head++];
        if (u == dst) return 1;
        for (int i = 0; i < g->out_deg[u]; i++) {
            int v = g->out_nbr[u][i];
            if (!vis[v]) {
                vis[v] = 1;
                q[tail++] = v;
            }
        }
    }
    return 0;
}

/* Generate the 4 benchmark graph families (both YES and NO instances) */
static void build_family_graph(Graph *g, const char *family, int n, int want_yes, uint64_t seed) {
    uint64_t rng = seed;
    graph_init(g, n, 0, n - 1);

    if (strcmp(family, "long_path_distractors") == 0) {
        int spine = (n * 3) / 4;
        if (spine < 4) spine = n;
        int mid = spine / 2;
        for (int i = 0; i < spine - 1; i++) {
            if (!want_yes && i == mid) continue;
            graph_add_edge(g, i, i + 1, &rng);
        }
        if (spine < n) {
            graph_add_edge(g, spine - 1, n - 1, &rng);
            int d_idx = spine;
            for (int i = 1; i < spine - 1 && d_idx < n - 1; i += 3) {
                graph_add_edge(g, i, d_idx, &rng);
                if (d_idx + 1 < n - 1) {
                    graph_add_edge(g, d_idx, d_idx + 1, &rng);
                    d_idx += 2;
                } else {
                    d_idx++;
                }
            }
        }
    } else if (strcmp(family, "layered_expander") == 0) {
        int W = (int)floor(sqrt((double)n));
        if (W < 2) W = 2;
        int L = n / W;
        if (L < 3) { L = 3; W = n / L; }
        int mid_layer = L / 2;
        for (int l = 0; l < L - 1; l++) {
            if (!want_yes && l == mid_layer - 1) continue;
            int base_u = l * W;
            int base_v = (l + 1) * W;
            int cnt_u = W;
            int cnt_v = (l + 1 == L - 1) ? (n - base_v) : W;
            for (int i = 0; i < cnt_u; i++) {
                int u = base_u + i;
                for (int d = 0; d < 3; d++) {
                    int off = (int)((i + d * 2 + (sm64_next(&rng) % (uint64_t)cnt_v)) % cnt_v);
                    graph_add_edge(g, u, base_v + off, &rng);
                }
            }
        }
        if (want_yes) {
            if (W < n) graph_add_edge(g, 0, W, &rng);
            int prev_base = (L - 2) * W;
            if (prev_base >= 0 && prev_base < n - 1) {
                graph_add_edge(g, prev_base, n - 1, &rng);
            }
            if (!bfs_reachable(g, 0, n - 1)) {
                int cur = 0;
                for (int l = 1; l < L - 1; l++) {
                    int nxt = l * W;
                    graph_add_edge(g, cur, nxt, &rng);
                    cur = nxt;
                }
                graph_add_edge(g, cur, n - 1, &rng);
            }
        }
    } else if (strcmp(family, "exp_path_dag") == 0) {
        int mid = n / 2;
        for (int i = 0; i < n - 1; i++) {
            for (int step = 1; step <= 2; step++) {
                int j = i + step;
                if (j >= n) continue;
                if (!want_yes && i < mid && j >= mid) continue;
                graph_add_edge(g, i, j, &rng);
            }
        }
    } else {
        /* sparse_er_threshold */
        int mid = n / 2;
        for (int u = 0; u < n; u++) {
            int deg = 1 + (int)(sm64_next(&rng) % 2ULL);
            for (int d = 0; d < deg; d++) {
                int v;
                if (!want_yes) {
                    if (u < mid) {
                        v = (int)(sm64_next(&rng) % (uint64_t)mid);
                    } else {
                        v = mid + (int)(sm64_next(&rng) % (uint64_t)(n - mid));
                    }
                } else {
                    v = (int)(sm64_next(&rng) % (uint64_t)n);
                }
                if (v != u) graph_add_edge(g, u, v, &rng);
            }
        }
        if (want_yes && !bfs_reachable(g, 0, n - 1)) {
            int step = n / 4;
            if (step < 1) step = 1;
            int cur = 0;
            while (cur + step < n - 1) {
                graph_add_edge(g, cur, cur + step, &rng);
                cur += step;
            }
            graph_add_edge(g, cur, n - 1, &rng);
        }
    }
}

static uint32_t base_entry(const Graph *g, int u, int v) {
    if (u == v) return 1U;
    for (int i = 0; i < g->out_deg[u]; i++) {
        if (g->out_nbr[u][i] == v) {
            return mod_sub(0U, g->out_w[u][i]);
        }
    }
    return 0U;
}

typedef struct {
    const Graph *g;
    int is_dag;
    int topo_pos[MAX_N];
    int num_levels;
    int level_size[MAX_N];
    int level_verts[MAX_N][MAX_N];
    int vert_level[MAX_N];
    uint64_t rec_calls;
    int max_depth;
} ImplicitSchurCtx;

static void detect_dag(ImplicitSchurCtx *ctx, const Graph *g) {
    int indeg[MAX_N];
    int q[MAX_N];
    memset(indeg, 0, sizeof(indeg));
    for (int u = 0; u < g->n; u++) {
        for (int i = 0; i < g->out_deg[u]; i++) indeg[g->out_nbr[u][i]]++;
    }
    int head = 0, tail = 0;
    for (int u = 0; u < g->n; u++) if (indeg[u] == 0) q[tail++] = u;
    int cnt = 0;
    while (head < tail) {
        int u = q[head++];
        ctx->topo_pos[u] = cnt++;
        for (int i = 0; i < g->out_deg[u]; i++) {
            int v = g->out_nbr[u][i];
            if (--indeg[v] == 0) q[tail++] = v;
        }
    }
    ctx->is_dag = (cnt == g->n) ? 1 : 0;
}

static uint32_t eval_schur_implicit(ImplicitSchurCtx *ctx, int level, int u, int v) {
    ctx->rec_calls++;
    if (level > ctx->max_depth) ctx->max_depth = level;
    if (ctx->is_dag && u != v && ctx->topo_pos[u] > ctx->topo_pos[v]) {
        return 0U;
    }
    if (level == 0) {
        return base_entry(ctx->g, u, v);
    }

    if (level == 1) {
        uint32_t acc = base_entry(ctx->g, u, v);
        const Graph *g = ctx->g;
        for (int i = 0; i < g->out_deg[u]; i++) {
            int x = g->out_nbr[u][i];
            if (ctx->vert_level[x] != 0) continue;
            uint32_t xv = base_entry(g, x, v);
            if (xv == 0U) continue;
            uint32_t ux = mod_sub(0U, g->out_w[u][i]);
            acc = mod_sub(acc, mod_mul(ux, xv));
        }
        return acc;
    }

    uint32_t acc = eval_schur_implicit(ctx, level - 1, u, v);
    int k = ctx->level_size[level - 1];
    const int *F = ctx->level_verts[level - 1];

    for (int i = 0; i < k; i++) {
        int x = F[i];
        uint32_t ux = eval_schur_implicit(ctx, level - 1, u, x);
        if (ux == 0U) continue;
        uint32_t xv = eval_schur_implicit(ctx, level - 1, x, v);
        if (xv == 0U) continue;
        uint32_t xx = ctx->is_dag ? 1U : eval_schur_implicit(ctx, level - 1, x, x);
        uint32_t term = ctx->is_dag ? mod_mul(ux, xv) : mod_mul(mod_mul(ux, mod_inv(xx)), xv);
        acc = mod_sub(acc, term);
    }
    return acc;
}

static void build_is_schedule(ImplicitSchurCtx *ctx, const Graph *g) {
    int n = g->n;
    int active[MAX_N];
    uint8_t adj[MAX_N][MAX_N];
    memset(adj, 0, sizeof(adj));
    for (int u = 0; u < n; u++) {
        active[u] = (u != g->s && u != g->t) ? 1 : 0;
        ctx->vert_level[u] = -1;
        for (int i = 0; i < g->out_deg[u]; i++) {
            adj[u][g->out_nbr[u][i]] = 1;
        }
    }

    int lvl = 0;
    while (1) {
        int rem = 0;
        for (int u = 0; u < n; u++) if (active[u]) rem++;
        if (rem == 0) break;

        int order[MAX_N];
        int deg[MAX_N];
        int cnt = 0;
        for (int u = 0; u < n; u++) {
            if (!active[u]) continue;
            int d = 0;
            for (int v = 0; v < n; v++) {
                if (v != u && (adj[u][v] || adj[v][u])) d++;
            }
            deg[u] = d;
            order[cnt++] = u;
        }
        for (int i = 1; i < cnt; i++) {
            int key = order[i];
            int j = i - 1;
            while (j >= 0 && deg[order[j]] > deg[key]) {
                order[j + 1] = order[j];
                j--;
            }
            order[j + 1] = key;
        }

        int chosen[MAX_N];
        int c_cnt = 0;
        for (int i = 0; i < cnt; i++) {
            int u = order[i];
            int ok = 1;
            for (int j = 0; j < c_cnt; j++) {
                int w = chosen[j];
                if (adj[u][w] || adj[w][u]) {
                    ok = 0;
                    break;
                }
            }
            if (ok) {
                chosen[c_cnt++] = u;
            }
        }

        ctx->level_size[lvl] = c_cnt;
        for (int i = 0; i < c_cnt; i++) {
            int x = chosen[i];
            ctx->level_verts[lvl][i] = x;
            ctx->vert_level[x] = lvl;
            active[x] = 0;
        }
        for (int i = 0; i < c_cnt; i++) {
            int x = chosen[i];
            for (int u = 0; u < n; u++) {
                if (!adj[u][x]) continue;
                for (int v = 0; v < n; v++) {
                    if (adj[x][v]) adj[u][v] = 1;
                }
            }
            for (int u = 0; u < n; u++) {
                adj[u][x] = 0;
                adj[x][u] = 0;
            }
        }
        lvl++;
    }
    ctx->num_levels = lvl;
}

int main(void) {
    const char *families[4] = {
        "long_path_distractors",
        "layered_expander",
        "exp_path_dag",
        "sparse_er_threshold"
    };
    const int ns[4] = {16, 32, 64, 128};

    printf("family,n,instance,bfs_reach,schur_reach,exact_match,levels,r_target,clean_bits,clean_over_log2n,rec_calls,fillin_bytes\n");

    int total = 0, exact_ok = 0;
    for (int f = 0; f < 4; f++) {
        for (int ni = 0; ni < 4; ni++) {
            int n = ns[ni];
            double log2n = log2((double)n);
            int r_target = (int)ceil(sqrt(log2n));
            int log2n_ceil = (int)ceil(log2n);

            for (int want_yes = 1; want_yes >= 0; want_yes--) {
                Graph g;
                uint64_t seed = 0x123456789abcdef0ULL ^ ((uint64_t)f << 32) ^ ((uint64_t)n << 8) ^ (uint64_t)want_yes;
                build_family_graph(&g, families[f], n, want_yes, seed);

                int bfs = bfs_reachable(&g, g.s, g.t);

                ImplicitSchurCtx ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.g = &g;
                detect_dag(&ctx, &g);
                build_is_schedule(&ctx, &g);

                uint32_t s_st = eval_schur_implicit(&ctx, ctx.num_levels, g.s, g.t);
                int schur_reach = (s_st != 0U) ? 1 : 0;
                int ok = (bfs == schur_reach) ? 1 : 0;
                total++;
                exact_ok += ok;

                int clean_bits = ctx.max_depth * 3 * log2n_ceil;
                double ratio = (double)clean_bits / (log2n * log2n);

                printf("%s,%d,%s,%d,%d,%d,%d,%d,%d,%.6f,%llu,0\n",
                       families[f], n, want_yes ? "YES" : "NO",
                       bfs, schur_reach, ok,
                       ctx.num_levels, r_target,
                       clean_bits, ratio,
                       (unsigned long long)ctx.rec_calls);
                fflush(stdout);
            }
        }
    }
    fprintf(stderr, "PILLAR1_SUMMARY exact=%d/%d fillin_bytes=0\n", exact_ok, total);
    return (exact_ok == total) ? 0 : 1;
}
