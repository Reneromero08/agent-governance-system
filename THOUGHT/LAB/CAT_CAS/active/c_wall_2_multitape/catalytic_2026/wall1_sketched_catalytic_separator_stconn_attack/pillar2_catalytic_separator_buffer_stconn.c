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
#define TAPE_BYTES 4096
#define TAPE_WORDS (TAPE_BYTES / 8)

typedef struct {
    int n;
    int s;
    int t;
    int num_edges;
    int u[MAX_EDGES];
    int v[MAX_EDGES];
    uint64_t w[MAX_EDGES];
    int adj_head[MAX_N];
    int adj_next[MAX_EDGES];
    int sep_size;
    int num_layers;
    int layer_of[MAX_N];
    int pos_in_layer[MAX_N];
    int layer_size[MAX_N];
    int layer_edge_start[MAX_N];
    int layer_edge_end[MAX_N];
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

static uint64_t gf_sub(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + GF_P - b);
}

static uint64_t gf_mul(uint64_t a, uint64_t b) {
    return (a * b) % GF_P;
}

/* Reversible GF(p) modular addition on opaque 64-bit catalytic tape word */
static void tape_add_mod(uint64_t *slot, uint64_t delta) {
    uint64_t q = (*slot) / GF_P;
    uint64_t r = (*slot) % GF_P;
    uint64_t r2 = gf_add(r, delta);
    *slot = q * GF_P + r2;
}

/* Exact uncomputation: reversible GF(p) modular subtraction */
static void tape_sub_mod(uint64_t *slot, uint64_t delta) {
    uint64_t q = (*slot) / GF_P;
    uint64_t r = (*slot) % GF_P;
    uint64_t r2 = gf_sub(r, delta);
    *slot = q * GF_P + r2;
}

static void tape_apply_signed(uint64_t *slot, uint64_t delta, int sign) {
    if (delta == 0) return;
    if (sign > 0) tape_add_mod(slot, delta);
    else tape_sub_mod(slot, delta);
}

static void add_edge(Graph *g, int u, int v, uint64_t *rng) {
    if (g->num_edges >= MAX_EDGES || u < 0 || u >= g->n || v < 0 || v >= g->n) return;
    for (int i = 0; i < g->num_edges; i++) {
        if (g->u[i] == u && g->v[i] == v) return;
    }
    int idx = g->num_edges++;
    g->u[idx] = u;
    g->v[idx] = v;
    g->w[idx] = (splitmix64_next(rng) % (GF_P - 1)) + 1;
    g->adj_next[idx] = g->adj_head[u];
    g->adj_head[u] = idx;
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
        for (int e = g->adj_head[cur]; e != -1; e = g->adj_next[e]) {
            int nxt = g->v[e];
            if (!vis[nxt]) {
                vis[nxt] = 1;
                q[tail++] = nxt;
            }
        }
    }
    return 0;
}

static void build_graph(Graph *g, const char *family, int n, int is_yes, uint64_t seed) {
    memset(g, 0, sizeof(*g));
    for (int i = 0; i < MAX_N; i++) g->adj_head[i] = -1;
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

/*
 * BCKLS Catalytic Layered Separator-Buffer Transfer:
 * Adds sign * T(l0 -> l1) * in_vec into out_vec (mod GF_P),
 * using tape[scratch_off ..] as opaque catalytic memory and restoring it bit-exactly.
 * If in_vec == NULL, input is the basis vector e_{s_pos}.
 * If out_vec == NULL, output is accumulated into clean scalar *out_scalar at coordinate t_pos.
 */
static void cat_layered_transfer(
    const Graph *g,
    int l0, int l1,
    const uint64_t *in_vec, int s_pos,
    uint64_t *out_vec, int t_pos, uint64_t *out_scalar,
    uint64_t *tape, size_t scratch_off, size_t *max_tape_words,
    int sign, int depth, int *max_depth
) {
    if (depth > *max_depth) *max_depth = depth;
    if (l1 == l0 + 1) {
        for (int e = 0; e < g->num_edges; e++) {
            if (g->layer_of[g->u[e]] == l0 && g->layer_of[g->v[e]] == l1) {
                int pu = g->pos_in_layer[g->u[e]];
                int pv = g->pos_in_layer[g->v[e]];
                uint64_t val_u = (in_vec != NULL) ? (in_vec[pu] % GF_P) : ((pu == s_pos) ? 1ULL : 0ULL);
                if (val_u == 0) continue;
                uint64_t contrib = gf_mul(val_u, g->w[e]);
                if (out_vec != NULL) {
                    tape_apply_signed(&out_vec[pv], contrib, sign);
                } else if (pv == t_pos) {
                    *out_scalar = (sign > 0) ? gf_add(*out_scalar, contrib) : gf_sub(*out_scalar, contrib);
                }
            }
        }
        return;
    }

    int mid = (l0 + l1) / 2;
    size_t mid_sz = (size_t)g->layer_size[mid];
    uint64_t *tmp = tape + scratch_off;
    size_t next_off = scratch_off + mid_sz;
    if (next_off > *max_tape_words) *max_tape_words = next_off;

    /* 1. out -= sign * T(mid->l1) * tmp */
    cat_layered_transfer(g, mid, l1, tmp, -1, out_vec, t_pos, out_scalar, tape, next_off, max_tape_words, -sign, depth + 1, max_depth);
    /* 2. tmp += T(l0->mid) * in */
    cat_layered_transfer(g, l0, mid, in_vec, s_pos, tmp, -1, NULL, tape, next_off, max_tape_words, +1, depth + 1, max_depth);
    /* 3. out += sign * T(mid->l1) * tmp */
    cat_layered_transfer(g, mid, l1, tmp, -1, out_vec, t_pos, out_scalar, tape, next_off, max_tape_words, +sign, depth + 1, max_depth);
    /* 4. tmp -= T(l0->mid) * in (exact uncomputation) */
    cat_layered_transfer(g, l0, mid, in_vec, s_pos, tmp, -1, NULL, tape, next_off, max_tape_words, -1, depth + 1, max_depth);
}

/* Base case: apply (I + W)^base_steps on-the-fly with O(log n) clean space */
static void apply_M_base_rec(
    const Graph *g, int steps_left, int u, uint64_t cur_val,
    uint64_t *out_vec, int t_node, uint64_t *out_scalar, int sign
) {
    if (steps_left == 0) {
        if (out_vec != NULL) {
            tape_apply_signed(&out_vec[u], cur_val, sign);
        } else if (u == t_node) {
            *out_scalar = (sign > 0) ? gf_add(*out_scalar, cur_val) : gf_sub(*out_scalar, cur_val);
        }
        return;
    }
    /* Self-loop I */
    apply_M_base_rec(g, steps_left - 1, u, cur_val, out_vec, t_node, out_scalar, sign);
    /* Outgoing edges W */
    for (int e = g->adj_head[u]; e != -1; e = g->adj_next[e]) {
        apply_M_base_rec(g, steps_left - 1, g->v[e], gf_mul(cur_val, g->w[e]), out_vec, t_node, out_scalar, sign);
    }
}

/*
 * BCKLS Catalytic Power Transfer for general graphs:
 * Adds sign * (I + W)^(base_steps * 2^level) * in_vec into out_vec,
 * using `level` scratch buffers of size n inside the 4,096-byte catalytic tape.
 */
static void cat_general_transfer(
    const Graph *g, int level, int base_steps,
    const uint64_t *in_vec, int s_node,
    uint64_t *out_vec, int t_node, uint64_t *out_scalar,
    uint64_t *tape, size_t scratch_off, size_t *max_tape_words,
    int sign, int depth, int *max_depth
) {
    if (depth > *max_depth) *max_depth = depth;
    if (level == 0) {
        if (in_vec != NULL) {
            for (int u = 0; u < g->n; u++) {
                uint64_t val = in_vec[u] % GF_P;
                if (val != 0) {
                    apply_M_base_rec(g, base_steps, u, val, out_vec, t_node, out_scalar, sign);
                }
            }
        } else {
            apply_M_base_rec(g, base_steps, s_node, 1ULL, out_vec, t_node, out_scalar, sign);
        }
        return;
    }

    uint64_t *tmp = tape + scratch_off;
    size_t next_off = scratch_off + (size_t)g->n;
    if (next_off > *max_tape_words) *max_tape_words = next_off;

    cat_general_transfer(g, level - 1, base_steps, tmp, -1, out_vec, t_node, out_scalar, tape, next_off, max_tape_words, -sign, depth + 1, max_depth);
    cat_general_transfer(g, level - 1, base_steps, in_vec, s_node, tmp, -1, NULL, tape, next_off, max_tape_words, +1, depth + 1, max_depth);
    cat_general_transfer(g, level - 1, base_steps, tmp, -1, out_vec, t_node, out_scalar, tape, next_off, max_tape_words, +sign, depth + 1, max_depth);
    cat_general_transfer(g, level - 1, base_steps, in_vec, s_node, tmp, -1, NULL, tape, next_off, max_tape_words, -1, depth + 1, max_depth);
}

static int run_catalytic_stconn(
    const Graph *g, uint64_t *tape,
    size_t *clean_bits_out, size_t *cat_bytes_out
) {
    uint64_t out_scalar = 0;
    size_t max_tape_words = 0;
    int max_depth = 0;
    int logn = (int)ceil(log2((double)g->n));

    if (g->is_layered) {
        int s_layer = g->layer_of[g->s];
        int t_layer = g->layer_of[g->t];
        int s_pos = g->pos_in_layer[g->s];
        int t_pos = g->pos_in_layer[g->t];
        if (s_layer == t_layer) {
            out_scalar = (s_pos == t_pos) ? 1ULL : 0ULL;
        } else {
            cat_layered_transfer(
                g, s_layer, t_layer,
                NULL, s_pos,
                NULL, t_pos, &out_scalar,
                tape, 0, &max_tape_words,
                +1, 1, &max_depth
            );
        }
        /* Clean space: recursion stack (max_depth frames * 3 * ceil(log2 n) bits) + 30-bit scalar */
        *clean_bits_out = (size_t)(max_depth * 3 * logn + 30);
    } else {
        /* General graph: level = 2 (2 buffers of size n <= 4096 bytes), base_steps = 3 -> 12 hops */
        int level = 2;
        int base_steps = 3;
        cat_general_transfer(
            g, level, base_steps,
            NULL, g->s,
            NULL, g->t, &out_scalar,
            tape, 0, &max_tape_words,
            +1, 1, &max_depth
        );
        /* Clean space: (max_depth + base_steps) frames * 3 * ceil(log2 n) bits + 30-bit scalar */
        *clean_bits_out = (size_t)((max_depth + base_steps) * 3 * logn + 30);
    }

    *cat_bytes_out = max_tape_words * sizeof(uint64_t);
    return (out_scalar != 0) ? 1 : 0;
}

int main(void) {
    const char *families[4] = {
        "long_path_distractors",
        "layered_expander",
        "exp_path_dag",
        "sparse_er_threshold"
    };
    const int sizes[5] = {16, 32, 64, 128, 256};

    uint64_t tape[TAPE_WORDS];
    uint64_t tape_orig[TAPE_WORDS];
    uint64_t tape_rng = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < TAPE_WORDS; i++) {
        uint64_t w = splitmix64_next(&tape_rng);
        /* Ensure quotient < UINT64_MAX / GF_P (true with prob 1 - 1e-10) */
        if (w >= (UINT64_MAX / GF_P) * GF_P) w -= GF_P;
        tape[i] = w;
        tape_orig[i] = w;
    }

    printf("family,n,is_yes,sep_size,bfs,cat_pred,exact_match,tape_restored,clean_bits,log2_sq,ratio_s_log2_sq,cat_bytes,time_us\n");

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

                size_t clean_bits = 0;
                size_t cat_bytes = 0;
                struct timespec ts0, ts1;
                clock_gettime(CLOCK_MONOTONIC, &ts0);
                int pred = run_catalytic_stconn(&g, tape, &clean_bits, &cat_bytes);
                clock_gettime(CLOCK_MONOTONIC, &ts1);

                double time_us = (double)(ts1.tv_sec - ts0.tv_sec) * 1e6 + (double)(ts1.tv_nsec - ts0.tv_nsec) / 1e3;
                int restored = (memcmp(tape, tape_orig, TAPE_BYTES) == 0) ? 1 : 0;
                int exact = (bfs == pred) ? 1 : 0;
                double ratio = (double)clean_bits / log2_sq;

                printf("%s,%d,%d,%d,%d,%d,%d,%d,%zu,%.2f,%.6f,%zu,%.2f\n",
                       families[f], n, is_yes, g.sep_size, bfs, pred, exact, restored,
                       clean_bits, log2_sq, ratio, cat_bytes, time_us);
            }
        }
    }
    return 0;
}
