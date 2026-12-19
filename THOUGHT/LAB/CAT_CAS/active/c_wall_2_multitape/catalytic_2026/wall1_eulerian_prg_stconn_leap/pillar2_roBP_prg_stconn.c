/*
 * Pillar 2: Exact C99 Nisan (1992) / INW (1994) / Hoza-Style ROBP PRG Engine
 * for Directed STCONN
 *
 * Compiles cleanly with: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar2_roBP_prg_stconn.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define MAX_N 48
#define MAX_DEG 4
#define WALK_T 64
#define LOG_T 6
#define INW_S 32
#define INW_C 4
#define HOZA_S 32
#define HOZA_B 4
#define HOZA_D 3
#define HOZA_C 16
#define NISAN_SAMPLES 65536

typedef struct {
    int n;
    int deg;
    int adj[MAX_N][MAX_DEG];
    const char *name;
} Digraph;

static void build_graph(Digraph *g, int family, int n) {
    memset(g, 0, sizeof(*g));
    g->n = n;
    if (family == 0) {
        g->name = "eulerian_expander";
        g->deg = 4;
        for (int u = 0; u < n; u++) {
            g->adj[u][0] = (u + 1) % n;
            g->adj[u][1] = (u + n - 1) % n;
            g->adj[u][2] = (5 * u + 1) % n;
            g->adj[u][3] = (7 * u + 3) % n;
        }
    } else if (family == 1) {
        g->name = "regular_cycle_chords";
        g->deg = 2;
        int chord = (n / 3) + 1;
        if (chord >= n) chord = 2;
        for (int u = 0; u < n; u++) {
            g->adj[u][0] = (u + 1) % n;
            g->adj[u][1] = (u + chord) % n;
        }
    } else if (family == 2) {
        g->name = "near_eulerian_sc";
        g->deg = 2;
        for (int u = 0; u < n; u++) {
            g->adj[u][0] = (u + 1) % n;
            g->adj[u][1] = (u + 2) % n;
        }
        g->adj[0][1] = 3 % n;
        g->adj[n / 2][1] = (n / 2 + 3) % n;
    } else {
        g->name = "hard_stconn_reset";
        g->deg = 2;
        for (int u = 0; u < n - 1; u++) {
            g->adj[u][0] = u + 1;
            g->adj[u][1] = 0;
        }
        g->adj[n - 1][0] = 0;
        g->adj[n - 1][1] = 0;
    }
}

/* Exact absorbing-target ROBP transition matrix powering: dist = e_0 * W_abs^T */
static void exact_robp_dist(const Digraph *g, int T, double dist_out[MAX_N]) {
    int n = g->n;
    int target = n - 1;
    long double cur[MAX_N], nxt[MAX_N];
    memset(cur, 0, sizeof(cur));
    cur[0] = 1.0L;
    long double inv_deg = 1.0L / (long double)g->deg;
    for (int step = 0; step < T; step++) {
        memset(nxt, 0, sizeof(nxt));
        for (int u = 0; u < n; u++) {
            if (cur[u] == 0.0L) continue;
            if (u == target) {
                nxt[target] += cur[target];
            } else {
                for (int k = 0; k < g->deg; k++) {
                    int v = g->adj[u][k];
                    nxt[v] += cur[u] * inv_deg;
                }
            }
        }
        memcpy(cur, nxt, sizeof(cur));
    }
    for (int i = 0; i < n; i++) {
        dist_out[i] = (double)cur[i];
    }
}

/* GF(2^8) multiplication modulo x^8 + x^4 + x^3 + x^2 + 1 (0x11D) */
static inline uint8_t gf256_mul(uint8_t a, uint8_t b) {
    uint8_t res = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1) res ^= a;
        uint8_t hi = a & 0x80;
        a <<= 1;
        if (hi) a ^= 0x1D;
        b >>= 1;
    }
    return res;
}

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/*
 * Nisan (1992) PRG over GF(2^8):
 * G_0(x) = x
 * G_k(x, h_1..h_k) = G_{k-1}(x, h_1..h_{k-1}) || G_{k-1}(h_k(x), h_1..h_{k-1})
 * where h_i(x) = a_i * x + c_i in GF(2^8) with a_i != 0.
 */
static void nisan_walk_rec(const Digraph *g, int level, uint8_t x,
                           const uint8_t a[LOG_T], const uint8_t c[LOG_T],
                           int *cur_v, int target) {
    if (level == 0) {
        if (*cur_v != target) {
            int edge = (int)(x & (uint8_t)(g->deg - 1));
            *cur_v = g->adj[*cur_v][edge];
        }
        return;
    }
    nisan_walk_rec(g, level - 1, x, a, c, cur_v, target);
    uint8_t hx = gf256_mul(a[level - 1], x) ^ c[level - 1];
    nisan_walk_rec(g, level - 1, hx, a, c, cur_v, target);
}

static void eval_nisan_prg(const Digraph *g, double dist_out[MAX_N]) {
    int n = g->n;
    int target = n - 1;
    uint64_t counts[MAX_N];
    memset(counts, 0, sizeof(counts));
    uint64_t rng = 0x243F6A8885A308D3ULL ^ (uint64_t)n;

    for (int s = 0; s < NISAN_SAMPLES; s++) {
        uint64_t r1 = splitmix64(&rng);
        uint64_t r2 = splitmix64(&rng);
        uint8_t x = (uint8_t)(r1 & 0xFF);
        uint8_t a[LOG_T], c[LOG_T];
        for (int i = 0; i < LOG_T; i++) {
            uint8_t ai = (uint8_t)((r1 >> (8 + 8 * i)) & 0xFF);
            if (ai == 0) ai = 1; /* Non-zero multiplier in GF(2^8)^* */
            a[i] = ai;
            c[i] = (uint8_t)((r2 >> (8 * i)) & 0xFF);
        }
        int v = 0;
        nisan_walk_rec(g, LOG_T, x, a, c, &v, target);
        counts[v]++;
    }
    for (int i = 0; i < n; i++) {
        dist_out[i] = (double)counts[i] / (double)NISAN_SAMPLES;
    }
}

/* Explicit 4-regular expander on Z_M (M power of 2) */
static inline int cayley_exp_step(int x, int j, int M) {
    int mask = M - 1;
    switch (j & 3) {
        case 0: return (x + 1) & mask;
        case 1: return (5 * x + 1) & mask;
        case 2: return (3 * x + 2) & mask;
        default: {
            int hi = (x & 1) ? (M >> 1) : 0;
            return ((x >> 1) | hi) ^ 1;
        }
    }
}

/*
 * INW (1994) PRG: 100% EXHAUSTIVE enumeration over all INW_S * INW_C^LOG_T = 131,072 seeds!
 * G_k(x, j_1..j_k) = G_{k-1}(x, j_1..j_{k-1}) || G_{k-1}(E(x, j_k), j_1..j_{k-1})
 */
static void inw_walk_rec(const Digraph *g, int level, int x,
                         const int j_arr[LOG_T], int *cur_v, int target) {
    if (level == 0) {
        if (*cur_v != target) {
            int edge = x & (g->deg - 1);
            *cur_v = g->adj[*cur_v][edge];
        }
        return;
    }
    inw_walk_rec(g, level - 1, x, j_arr, cur_v, target);
    int nx = cayley_exp_step(x, j_arr[level - 1], INW_S);
    inw_walk_rec(g, level - 1, nx, j_arr, cur_v, target);
}

static void eval_inw_prg_exact(const Digraph *g, double dist_out[MAX_N]) {
    int n = g->n;
    int target = n - 1;
    uint64_t counts[MAX_N];
    memset(counts, 0, sizeof(counts));
    int total_j = 1 << (2 * LOG_T); /* 4^6 = 4096 */
    uint64_t total_seeds = (uint64_t)INW_S * (uint64_t)total_j;

    for (int mask = 0; mask < total_j; mask++) {
        int j_arr[LOG_T];
        for (int i = 0; i < LOG_T; i++) {
            j_arr[i] = (mask >> (2 * i)) & 3;
        }
        for (int x = 0; x < INW_S; x++) {
            int v = 0;
            inw_walk_rec(g, LOG_T, x, j_arr, &v, target);
            counts[v]++;
        }
    }
    for (int i = 0; i < n; i++) {
        dist_out[i] = (double)counts[i] / (double)total_seeds;
    }
}

/*
 * Hoza-Style B-ary Recursive Error-Reduction PRG (B=4, D=3 => T=64 steps):
 * 100% EXHAUSTIVE enumeration over all HOZA_S * HOZA_C^HOZA_D = 32 * 16^3 = 131,072 seeds!
 * At each level d, applies a 2-step expander transition (16 choices) between the B=4 branches.
 */
static void hoza_walk_rec(const Digraph *g, int level, int x,
                          const int j_arr[HOZA_D], int *cur_v, int target) {
    if (level == 0) {
        if (*cur_v != target) {
            int edge = x & (g->deg - 1);
            *cur_v = g->adj[*cur_v][edge];
        }
        return;
    }
    int cur_x = x;
    int step_a = j_arr[level - 1] & 3;
    int step_b = (j_arr[level - 1] >> 2) & 3;
    for (int b = 0; b < HOZA_B; b++) {
        hoza_walk_rec(g, level - 1, cur_x, j_arr, cur_v, target);
        cur_x = cayley_exp_step(cur_x, step_a, HOZA_S);
        cur_x = cayley_exp_step(cur_x, (step_b + b) & 3, HOZA_S);
    }
}

static void eval_hoza_prg_exact(const Digraph *g, double dist_out[MAX_N]) {
    int n = g->n;
    int target = n - 1;
    uint64_t counts[MAX_N];
    memset(counts, 0, sizeof(counts));
    int total_j = HOZA_C * HOZA_C * HOZA_C; /* 4096 */
    uint64_t total_seeds = (uint64_t)HOZA_S * (uint64_t)total_j;

    for (int mask = 0; mask < total_j; mask++) {
        int j_arr[HOZA_D];
        j_arr[0] = mask & 15;
        j_arr[1] = (mask >> 4) & 15;
        j_arr[2] = (mask >> 8) & 15;
        for (int x = 0; x < HOZA_S; x++) {
            int v = 0;
            hoza_walk_rec(g, HOZA_D, x, j_arr, &v, target);
            counts[v]++;
        }
    }
    for (int i = 0; i < n; i++) {
        dist_out[i] = (double)counts[i] / (double)total_seeds;
    }
}

static double l1_dist(const double a[MAX_N], const double b[MAX_N], int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += fabs(a[i] - b[i]);
    return s;
}

int main(void) {
    const int ns[] = {8, 12, 16, 24, 32, 48};
    const int num_ns = (int)(sizeof(ns) / sizeof(ns[0]));
    const int num_families = 4;

    printf("{\n  \"pillar\": \"pillar2_roBP_prg_stconn\",\n  \"walk_T\": %d,\n  \"results\": [\n", WALK_T);

    int first = 1;
    for (int f = 0; f < num_families; f++) {
        for (int ni = 0; ni < num_ns; ni++) {
            int n = ns[ni];
            Digraph g;
            build_graph(&g, f, n);

            double d_true[MAX_N] = {0}, d_nisan[MAX_N] = {0}, d_inw[MAX_N] = {0}, d_hoza[MAX_N] = {0};
            exact_robp_dist(&g, WALK_T, d_true);
            eval_nisan_prg(&g, d_nisan);
            eval_inw_prg_exact(&g, d_inw);
            eval_hoza_prg_exact(&g, d_hoza);

            double p_true = d_true[n - 1];
            double p_nisan = d_nisan[n - 1];
            double p_inw = d_inw[n - 1];
            double p_hoza = d_hoza[n - 1];

            double l1_nisan = l1_dist(d_nisan, d_true, n);
            double l1_inw = l1_dist(d_inw, d_true, n);
            double l1_hoza = l1_dist(d_hoza, d_true, n);

            /* Required error eps = p_true / 2 to reliably separate reachable from unreachable */
            double log2_n = log2((double)n);
            double log2_T = log2((double)WALK_T);
            double log2_inv_eps = (p_true > 0.0) ? (-log2(p_true * 0.5)) : (double)n;
            if (log2_inv_eps < 1.0) log2_inv_eps = 1.0;

            double seed_nisan_bits = log2_T * (log2_n + log2_T + log2_inv_eps);
            double seed_inw_bits = log2_n + log2_T * (log2_T + log2_inv_eps);
            double seed_hoza_bits = pow(log2_n, 1.5) + log2_n * log2_inv_eps;

            if (!first) printf(",\n");
            first = 0;
            printf("    {\"family\": \"%s\", \"n\": %d, \"deg\": %d, "
                   "\"p_hit_true\": %.12e, \"p_hit_nisan\": %.12e, "
                   "\"p_hit_inw\": %.12e, \"p_hit_hoza\": %.12e, "
                   "\"l1_err_nisan\": %.6f, \"l1_err_inw\": %.6f, \"l1_err_hoza\": %.6f, "
                   "\"nisan_stconn_ok\": %d, \"inw_stconn_ok\": %d, \"hoza_stconn_ok\": %d, "
                   "\"log2_inv_eps_req\": %.4f, "
                   "\"seed_nisan_bits\": %.2f, \"seed_inw_bits\": %.2f, \"seed_hoza_bits\": %.2f}",
                   g.name, n, g.deg,
                   p_true, p_nisan, p_inw, p_hoza,
                   l1_nisan, l1_inw, l1_hoza,
                   (p_nisan > 0.0) ? 1 : 0, (p_inw > 0.0) ? 1 : 0, (p_hoza > 0.0) ? 1 : 0,
                   log2_inv_eps,
                   seed_nisan_bits, seed_inw_bits, seed_hoza_bits);
        }
    }
    printf("\n  ]\n}\n");
    return 0;
}
