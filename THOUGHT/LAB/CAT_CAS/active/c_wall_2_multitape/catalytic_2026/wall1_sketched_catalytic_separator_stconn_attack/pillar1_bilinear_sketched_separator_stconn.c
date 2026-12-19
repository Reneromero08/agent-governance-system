#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GF_P 1000000007ULL
#define MAX_N 256
#define MAX_EDGES 4096

typedef struct {
    int n;
    int s;
    int t;
    int num_edges;
    int u[MAX_EDGES];
    int v[MAX_EDGES];
    uint64_t w[MAX_EDGES];
    int sep_size;
    int num_layers;
    int layer_of[MAX_N];
    int pos_in_layer[MAX_N];
    int layer_size[MAX_N];
    int is_layered;
} Graph;

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t gf_add(uint64_t a, uint64_t b) {
    uint64_t c = a + b;
    return (c >= GF_P) ? (c - GF_P) : c;
}

static uint64_t gf_mul(uint64_t a, uint64_t b) {
    return (a * b) % GF_P;
}

static uint64_t gf_pow(uint64_t base, uint64_t exp) {
    uint64_t res = 1;
    base %= GF_P;
    while (exp > 0) {
        if (exp & 1ULL) res = gf_mul(res, base);
        base = gf_mul(base, base);
        exp >>= 1;
    }
    return res;
}

static uint64_t gf_inv(uint64_t a) {
    return gf_pow(a, GF_P - 2);
}

static void add_edge(Graph *g, int u, int v, uint64_t *rng) {
    if (g->num_edges >= MAX_EDGES || u < 0 || u >= g->n || v < 0 || v >= g->n) return;
    for (int i = 0; i < g->num_edges; i++) {
        if (g->u[i] == u && g->v[i] == v) return;
    }
    g->u[g->num_edges] = u;
    g->v[g->num_edges] = v;
    g->w[g->num_edges] = (splitmix64_next(rng) % (GF_P - 1)) + 1;
    g->num_edges++;
}

static int bfs_reachable(const Graph *g) {
    uint8_t vis[MAX_N];
    int q[MAX_N];
    memset(vis, 0, sizeof(vis));
    int head = 0, tail = 0;
    vis[g->s] = 1;
    q[tail++] = g->s;
    while (head < tail) {
        int cur = q[head++];
        if (cur == g->t) return 1;
        for (int e = 0; e < g->num_edges; e++) {
            if (g->u[e] == cur && !vis[g->v[e]]) {
                vis[g->v[e]] = 1;
                q[tail++] = g->v[e];
            }
        }
    }
    return 0;
}

static void build_graph(Graph *g, const char *family, int n, int is_yes, uint64_t seed) {
    memset(g, 0, sizeof(*g));
    g->n = n;
    g->s = 0;
    g->t = n - 1;
    uint64_t rng = seed;

    if (strcmp(family, "long_path_distractors") == 0) {
        g->is_layered = 1;
        int main_len = n / 2;
        if (main_len < 4) main_len = 4;
        g->num_layers = main_len;
        g->sep_size = 2;
        for (int i = 0; i < main_len; i++) {
            g->layer_of[i] = i;
            g->pos_in_layer[i] = 0;
            g->layer_size[i] = 1;
        }
        g->t = main_len - 1;
        int cut = main_len / 2;
        for (int i = 0; i < main_len - 1; i++) {
            if (!is_yes && i == cut) continue;
            add_edge(g, i, i + 1, &rng);
        }
        for (int i = main_len; i < n; i++) {
            int l = (i - main_len) % (main_len - 1);
            g->layer_of[i] = l + 1;
            g->pos_in_layer[i] = g->layer_size[l + 1]++;
            add_edge(g, l, i, &rng);
            if (i + 1 < n && (i - main_len) % 3 == 0 && l + 2 < main_len) {
                g->layer_of[i + 1] = l + 2;
                add_edge(g, i, i + 1, &rng);
            }
        }
    } else if (strcmp(family, "exp_path_dag") == 0) {
        g->is_layered = 1;
        int layers = n / 2;
        g->num_layers = layers;
        g->sep_size = 2;
        for (int i = 0; i < n; i++) {
            int l = i / 2;
            if (l >= layers) l = layers - 1;
            g->layer_of[i] = l;
            g->pos_in_layer[i] = g->layer_size[l]++;
        }
        int cut = layers / 2;
        for (int l = 0; l < layers - 1; l++) {
            if (!is_yes && l == cut) continue;
            int u0 = 2 * l, u1 = 2 * l + 1;
            int v0 = 2 * (l + 1), v1 = 2 * (l + 1) + 1;
            if (v0 < n) {
                add_edge(g, u0, v0, &rng);
                if (u1 < n) add_edge(g, u1, v0, &rng);
            }
            if (v1 < n) {
                add_edge(g, u0, v1, &rng);
                if (u1 < n) add_edge(g, u1, v1, &rng);
            }
        }
        g->t = n - 1;
    } else if (strcmp(family, "layered_expander") == 0) {
        g->is_layered = 1;
        int w = (int)ceil(sqrt((double)n));
        if (w < 4) w = 4;
        int layers = (n + w - 1) / w;
        g->num_layers = layers;
        g->sep_size = w;
        for (int i = 0; i < n; i++) {
            int l = i / w;
            g->layer_of[i] = l;
            g->pos_in_layer[i] = g->layer_size[l]++;
        }
        for (int l = 0; l < layers - 1; l++) {
            int base_u = l * w;
            int base_v = (l + 1) * w;
            int sz_u = g->layer_size[l];
            int sz_v = g->layer_size[l + 1];
            for (int i = 0; i < sz_u; i++) {
                int u = base_u + i;
                int half_u = (i < sz_u / 2) ? 0 : 1;
                for (int d = 0; d < 3; d++) {
                    int j = (int)((i + d * 3 + (splitmix64_next(&rng) % (uint64_t)sz_v)) % (uint64_t)sz_v);
                    int half_v = (j < sz_v / 2) ? 0 : 1;
                    if (!is_yes && half_u != half_v) continue;
                    add_edge(g, u, base_v + j, &rng);
                }
            }
        }
        g->t = n - 1;
        if (is_yes && !bfs_reachable(g)) {
            for (int l = 0; l < layers - 1; l++) {
                int u = l * w;
                int v = (l + 1) * w;
                if (v < n) add_edge(g, u, v, &rng);
            }
            add_edge(g, (layers - 2) * w, g->t, &rng);
        }
    } else {
        /* sparse_er_threshold */
        g->is_layered = 0;
        g->num_layers = 1;
        g->sep_size = n;
        int target_edges = (int)(2.2 * n);
        for (int i = 0; i < target_edges; i++) {
            int u = (int)(splitmix64_next(&rng) % (uint64_t)n);
            int v = (int)(splitmix64_next(&rng) % (uint64_t)n);
            if (u == v) continue;
            if (!is_yes && ((u < n / 2) != (v < n / 2))) continue;
            add_edge(g, u, v, &rng);
        }
        if (is_yes && !bfs_reachable(g)) {
            int hops = (int)ceil(log2((double)n));
            if (hops < 3) hops = 3;
            int cur = g->s;
            for (int h = 1; h < hops; h++) {
                int nxt = (h * (n - 2)) / hops + 1;
                if (nxt == cur) nxt = (cur + 1) % (n - 1);
                add_edge(g, cur, nxt, &rng);
                cur = nxt;
            }
            add_edge(g, cur, g->t, &rng);
        }
    }
}

/* Compute exact GF(p) rank of the middle separator transfer matrix S_B */
static int compute_separator_rank(const Graph *g) {
    if (!g->is_layered) {
        /* For non-layered sparse ER, measure rank of adjacency matrix W over GF(p) */
        int m = g->n;
        uint64_t *mat = (uint64_t *)calloc((size_t)m * (size_t)m, sizeof(uint64_t));
        if (!mat) return 0;
        for (int e = 0; e < g->num_edges; e++) {
            mat[g->u[e] * m + g->v[e]] = gf_add(mat[g->u[e] * m + g->v[e]], g->w[e]);
        }
        int rank = 0;
        for (int col = 0; col < m && rank < m; col++) {
            int piv = -1;
            for (int row = rank; row < m; row++) {
                if (mat[row * m + col] != 0) {
                    piv = row;
                    break;
                }
            }
            if (piv == -1) continue;
            if (piv != rank) {
                for (int c = col; c < m; c++) {
                    uint64_t tmp = mat[rank * m + c];
                    mat[rank * m + c] = mat[piv * m + c];
                    mat[piv * m + c] = tmp;
                }
            }
            uint64_t inv = gf_inv(mat[rank * m + col]);
            for (int row = rank + 1; row < m; row++) {
                uint64_t f = gf_mul(mat[row * m + col], inv);
                if (f == 0) continue;
                for (int c = col; c < m; c++) {
                    uint64_t sub = gf_mul(f, mat[rank * m + c]);
                    mat[row * m + c] = (mat[row * m + c] >= sub) ? (mat[row * m + c] - sub) : (mat[row * m + c] + GF_P - sub);
                }
            }
            rank++;
        }
        free(mat);
        return rank;
    }

    int mid = g->num_layers / 2;
    if (mid <= 0) mid = 1;
    if (mid >= g->num_layers) mid = g->num_layers - 1;
    int rsz = g->layer_size[mid - 1];
    int csz = g->layer_size[mid];
    if (rsz <= 0 || csz <= 0) return 0;

    uint64_t *mat = (uint64_t *)calloc((size_t)rsz * (size_t)csz, sizeof(uint64_t));
    if (!mat) return 0;
    for (int e = 0; e < g->num_edges; e++) {
        if (g->layer_of[g->u[e]] == mid - 1 && g->layer_of[g->v[e]] == mid) {
            int r = g->pos_in_layer[g->u[e]];
            int c = g->pos_in_layer[g->v[e]];
            mat[r * csz + c] = gf_add(mat[r * csz + c], g->w[e]);
        }
    }
    int rank = 0;
    for (int col = 0; col < csz && rank < rsz; col++) {
        int piv = -1;
        for (int row = rank; row < rsz; row++) {
            if (mat[row * csz + col] != 0) {
                piv = row;
                break;
            }
        }
        if (piv == -1) continue;
        if (piv != rank) {
            for (int c = col; c < csz; c++) {
                uint64_t tmp = mat[rank * csz + c];
                mat[rank * csz + c] = mat[piv * csz + c];
                mat[piv * csz + c] = tmp;
            }
        }
        uint64_t inv = gf_inv(mat[rank * csz + col]);
        for (int row = rank + 1; row < rsz; row++) {
            uint64_t f = gf_mul(mat[row * csz + col], inv);
            if (f == 0) continue;
            for (int c = col; c < csz; c++) {
                uint64_t sub = gf_mul(f, mat[rank * csz + c]);
                mat[row * csz + c] = (mat[row * csz + c] >= sub) ? (mat[row * csz + c] - sub) : (mat[row * csz + c] + GF_P - sub);
            }
        }
        rank++;
    }
    free(mat);
    return rank;
}

/* Streaming oblivious GF(p) sketch entry U[i, j] or V[i, j] generated on-the-fly */
static uint64_t sketch_entry(uint64_t seed, int idx, int r) {
    uint64_t s = seed ^ ((uint64_t)(idx + 1) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(r + 1) * 0xbf58476d1ce4e5b9ULL);
    return (splitmix64_next(&s) % (GF_P - 1)) + 1;
}

/*
 * Mechanism 1: Oblivious GF(p) Bilinear-Sketched Separator Compression Engine.
 * Maintains only a rank-k sketch vector z in GF(p)^k (never materializing |B| x |B|).
 * When |B| <= k, uses exact coordinate identity (0 error).
 * When |B| > k, projects boundary vectors through streaming rank-k U * V^T.
 */
static int run_bilinear_sketched_stconn(const Graph *g, int k, uint64_t sketch_seed, size_t *clean_bits_out) {
    /* Clean space: two sketch vectors z_cur[k], z_nxt[k] in GF(p)^k + O(log n) counters */
    uint64_t z_cur[64];
    uint64_t z_nxt[64];
    if (k > 64) k = 64;
    memset(z_cur, 0, sizeof(z_cur));
    memset(z_nxt, 0, sizeof(z_nxt));

    /* Bits: 2 * k * 30 bits for GF(p) sketch registers + 4 * ceil(log2 n) bits for loop indices */
    int logn = (int)ceil(log2((double)g->n));
    *clean_bits_out = (size_t)(2 * k * 30 + 4 * logn);

    if (g->is_layered) {
        int s_layer = g->layer_of[g->s];
        int t_layer = g->layer_of[g->t];
        int s_pos = g->pos_in_layer[g->s];
        int t_pos = g->pos_in_layer[g->t];

        /* Initialize z_cur = V^T * e_{s_pos} */
        if (g->layer_size[s_layer] <= k) {
            z_cur[s_pos] = 1;
        } else {
            for (int r = 0; r < k; r++) {
                z_cur[r] = sketch_entry(sketch_seed ^ 0x1111ULL, s_pos, r);
            }
        }

        for (int l = s_layer; l < t_layer; l++) {
            memset(z_nxt, 0, sizeof(z_nxt));
            int sz_l = g->layer_size[l];
            int sz_nxt = g->layer_size[l + 1];
            uint64_t u_seed = sketch_seed ^ ((uint64_t)l * 0x10001ULL) ^ 0x2222ULL;
            uint64_t v_seed = sketch_seed ^ ((uint64_t)(l + 1) * 0x10001ULL) ^ 0x1111ULL;

            for (int e = 0; e < g->num_edges; e++) {
                if (g->layer_of[g->u[e]] == l && g->layer_of[g->v[e]] == l + 1) {
                    int pu = g->pos_in_layer[g->u[e]];
                    int pv = g->pos_in_layer[g->v[e]];
                    /* Reconstruct val_u = (U * z_cur)[pu] on the fly */
                    uint64_t val_u = 0;
                    if (sz_l <= k) {
                        val_u = z_cur[pu];
                    } else {
                        for (int r = 0; r < k; r++) {
                            val_u = gf_add(val_u, gf_mul(sketch_entry(u_seed, pu, r), z_cur[r]));
                        }
                    }
                    uint64_t contrib = gf_mul(val_u, g->w[e]);
                    if (contrib == 0) continue;

                    /* Project contrib into z_nxt = V^T * v_nxt on the fly */
                    if (sz_nxt <= k) {
                        z_nxt[pv] = gf_add(z_nxt[pv], contrib);
                    } else {
                        for (int r = 0; r < k; r++) {
                            z_nxt[r] = gf_add(z_nxt[r], gf_mul(sketch_entry(v_seed, pv, r), contrib));
                        }
                    }
                }
            }
            memcpy(z_cur, z_nxt, sizeof(z_cur));
        }

        /* Read out target coordinate */
        if (g->layer_size[t_layer] <= k) {
            return (z_cur[t_pos] != 0) ? 1 : 0;
        } else {
            uint64_t u_seed = sketch_seed ^ ((uint64_t)t_layer * 0x10001ULL) ^ 0x2222ULL;
            uint64_t val_t = 0;
            for (int r = 0; r < k; r++) {
                val_t = gf_add(val_t, gf_mul(sketch_entry(u_seed, t_pos, r), z_cur[r]));
            }
            return (val_t != 0) ? 1 : 0;
        }
    } else {
        /* Non-layered sparse ER: streaming rank-k sketch over R = ceil(log2 n) + 4 rounds */
        int rounds = logn + 4;
        uint64_t u_seed = sketch_seed ^ 0x3333ULL;
        uint64_t v_seed = sketch_seed ^ 0x4444ULL;
        for (int r = 0; r < k; r++) {
            z_cur[r] = sketch_entry(v_seed, g->s, r);
        }
        uint64_t acc_t = 0;
        for (int step = 0; step < rounds; step++) {
            memset(z_nxt, 0, sizeof(z_nxt));
            for (int e = 0; e < g->num_edges; e++) {
                uint64_t val_u = 0;
                for (int r = 0; r < k; r++) {
                    val_u = gf_add(val_u, gf_mul(sketch_entry(u_seed, g->u[e], r), z_cur[r]));
                }
                uint64_t contrib = gf_mul(val_u, g->w[e]);
                if (g->v[e] == g->t) acc_t = gf_add(acc_t, contrib);
                for (int r = 0; r < k; r++) {
                    z_nxt[r] = gf_add(z_nxt[r], gf_mul(sketch_entry(v_seed, g->v[e], r), contrib));
                }
            }
            memcpy(z_cur, z_nxt, sizeof(z_cur));
        }
        return (acc_t != 0) ? 1 : 0;
    }
}

int main(void) {
    const char *families[4] = {
        "long_path_distractors",
        "layered_expander",
        "exp_path_dag",
        "sparse_er_threshold"
    };
    const int sizes[5] = {16, 32, 64, 128, 256};
    const int c_mults[3] = {1, 2, 4};

    printf("family,n,is_yes,sep_size,sep_rank,c_mult,k,bfs,sketch,fp,fn,clean_bits,log2_sq,ratio_s_log2_sq,time_us\n");

    for (int f = 0; f < 4; f++) {
        for (int si = 0; si < 5; si++) {
            int n = sizes[si];
            int logn = (int)ceil(log2((double)n));
            double log2_sq = (double)logn * (double)logn;
            for (int is_yes = 0; is_yes <= 1; is_yes++) {
                Graph g;
                uint64_t seed = 0x12345678ULL + (uint64_t)f * 10007ULL + (uint64_t)n * 313ULL + (uint64_t)is_yes * 7919ULL;
                build_graph(&g, families[f], n, is_yes, seed);
                int bfs = bfs_reachable(&g);
                int sep_rank = compute_separator_rank(&g);

                for (int ci = 0; ci < 3; ci++) {
                    int c = c_mults[ci];
                    int k = c * logn;
                    size_t clean_bits = 0;
                    struct timespec ts0, ts1;
                    clock_gettime(CLOCK_MONOTONIC, &ts0);
                    int pred = run_bilinear_sketched_stconn(&g, k, seed ^ 0xabcdef01ULL, &clean_bits);
                    clock_gettime(CLOCK_MONOTONIC, &ts1);
                    double time_us = (double)(ts1.tv_sec - ts0.tv_sec) * 1e6 + (double)(ts1.tv_nsec - ts0.tv_nsec) / 1e3;
                    int fp = (bfs == 0 && pred == 1) ? 1 : 0;
                    int fn = (bfs == 1 && pred == 0) ? 1 : 0;
                    double ratio = (double)clean_bits / log2_sq;
                    printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%zu,%.2f,%.6f,%.2f\n",
                           families[f], n, is_yes, g.sep_size, sep_rank, c, k,
                           bfs, pred, fp, fn, clean_bits, log2_sq, ratio, time_us);
                }
            }
        }
    }
    return 0;
}
