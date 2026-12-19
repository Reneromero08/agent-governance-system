#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 256
#define MOD_P 1000000007ULL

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
        for (int i = 0; i < n - 1; i++) {
            g->adj[i][i + 1] = 1;
        }
        for (int i = 2; i < n; i++) {
            int back = (int)(splitmix64_next(&st) % (uint64_t)i);
            g->adj[i][back] = 1;
        }
        if (!is_yes) {
            int mid = n / 2;
            g->adj[mid - 1][mid] = 0;
        }
    } else if (family_id == 1) {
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

static uint64_t mod_pow(uint64_t a, uint64_t e) {
    uint64_t res = 1;
    a %= MOD_P;
    while (e > 0) {
        if (e & 1ULL) {
            res = (res * a) % MOD_P;
        }
        a = (a * a) % MOD_P;
        e >>= 1;
    }
    return res;
}

static uint64_t mod_inv(uint64_t a) {
    return mod_pow(a, MOD_P - 2);
}

static uint64_t mod_sub(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + MOD_P - b);
}

typedef struct {
    int reached;
    int r_levels;
    double s_level_bits;
    double s_clean_bits;
    double s_over_log2sq;
    double avg_fill_in_density;
} Pillar2Result;

/* Compute recursive block-elimination Schur complement over GF(p) for L = I - x*A.
 * Returns 1 if (L^{-1})_{s,t} != 0 mod p, else 0. */
static int schur_single_eval(const Digraph *g, uint64_t x_val, int r_levels,
                             double *out_fill_density, double *out_max_row_nnz) {
    int n = g->n;
    static uint64_t M[MAX_N][MAX_N];
    static uint64_t M_next[MAX_N][MAX_N];
    static uint64_t A11[MAX_N][MAX_N];
    static uint64_t A12[MAX_N][MAX_N];
    static uint64_t A21[MAX_N][MAX_N];

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            uint64_t val = (i == j) ? 1ULL : 0ULL;
            if (g->adj[i][j]) {
                val = mod_sub(val, x_val);
            }
            M[i][j] = val;
        }
    }

    int cur_m = n;
    double fill_sum = 0.0;
    int fill_cnt = 0;
    double max_row_nnz = 1.0;

    for (int lvl = 0; lvl < r_levels && cur_m > 2; lvl++) {
        /* Keep s (index 0), t (index cur_m - 1), and a strided subset of interior vertices. */
        int rem_levels = r_levels - lvl;
        int target_m;
        if (rem_levels <= 1) {
            target_m = 2;
        } else {
            double ratio = pow((double)cur_m / 2.0, 1.0 / (double)rem_levels);
            target_m = (int)floor((double)cur_m / ratio);
            if (target_m < 2) {
                target_m = 2;
            }
            if (target_m >= cur_m) {
                target_m = cur_m - 1;
            }
        }

        int keep_idx[MAX_N];
        int elim_idx[MAX_N];
        int k_cnt = 0;
        int e_cnt = 0;
        uint8_t is_keep[MAX_N];
        memset(is_keep, 0, sizeof(is_keep));
        is_keep[0] = 1;
        is_keep[cur_m - 1] = 1;
        int interior_keep = target_m - 2;
        if (interior_keep > 0) {
            int interior_total = cur_m - 2;
            for (int j = 0; j < interior_keep; j++) {
                int idx = 1 + (int)(((int64_t)j * interior_total) / interior_keep);
                if (idx >= cur_m - 1) {
                    idx = cur_m - 2;
                }
                while (is_keep[idx] && idx < cur_m - 1) {
                    idx++;
                }
                if (idx < cur_m - 1) {
                    is_keep[idx] = 1;
                }
            }
        }
        for (int i = 0; i < cur_m; i++) {
            if (is_keep[i]) {
                keep_idx[k_cnt++] = i;
            } else {
                elim_idx[e_cnt++] = i;
            }
        }

        /* Extract A11 = M[elim, elim], A12 = M[elim, keep], A21 = M[keep, elim] */
        for (int i = 0; i < e_cnt; i++) {
            for (int j = 0; j < e_cnt; j++) {
                A11[i][j] = M[elim_idx[i]][elim_idx[j]];
            }
            for (int j = 0; j < k_cnt; j++) {
                A12[i][j] = M[elim_idx[i]][keep_idx[j]];
            }
        }
        for (int i = 0; i < k_cnt; i++) {
            for (int j = 0; j < e_cnt; j++) {
                A21[i][j] = M[keep_idx[i]][elim_idx[j]];
            }
        }

        /* Solve A11 * X = A12 via Gaussian elimination over GF(p) */
        for (int col = 0; col < e_cnt; col++) {
            int piv = col;
            while (piv < e_cnt && A11[piv][col] == 0) {
                piv++;
            }
            if (piv == e_cnt) {
                return -1; /* Singular block for this x_val */
            }
            if (piv != col) {
                for (int j = col; j < e_cnt; j++) {
                    uint64_t tmp = A11[col][j];
                    A11[col][j] = A11[piv][j];
                    A11[piv][j] = tmp;
                }
                for (int j = 0; j < k_cnt; j++) {
                    uint64_t tmp = A12[col][j];
                    A12[col][j] = A12[piv][j];
                    A12[piv][j] = tmp;
                }
            }
            uint64_t inv_p = mod_inv(A11[col][col]);
            for (int j = col; j < e_cnt; j++) {
                A11[col][j] = (A11[col][j] * inv_p) % MOD_P;
            }
            for (int j = 0; j < k_cnt; j++) {
                A12[col][j] = (A12[col][j] * inv_p) % MOD_P;
            }
            for (int row = 0; row < e_cnt; row++) {
                if (row == col || A11[row][col] == 0) {
                    continue;
                }
                uint64_t f = A11[row][col];
                for (int j = col; j < e_cnt; j++) {
                    A11[row][j] = mod_sub(A11[row][j], (f * A11[col][j]) % MOD_P);
                }
                for (int j = 0; j < k_cnt; j++) {
                    A12[row][j] = mod_sub(A12[row][j], (f * A12[col][j]) % MOD_P);
                }
            }
        }

        /* S = M[keep, keep] - A21 * A12 */
        int nnz_total = 0;
        for (int i = 0; i < k_cnt; i++) {
            int row_nnz = 0;
            for (int j = 0; j < k_cnt; j++) {
                uint64_t acc = 0;
                for (int u = 0; u < e_cnt; u++) {
                    if (A21[i][u] && A12[u][j]) {
                        acc = (acc + (A21[i][u] * A12[u][j]) % MOD_P) % MOD_P;
                    }
                }
                uint64_t val = mod_sub(M[keep_idx[i]][keep_idx[j]], acc);
                M_next[i][j] = val;
                if (val != 0) {
                    nnz_total++;
                    row_nnz++;
                }
            }
            if ((double)row_nnz > max_row_nnz) {
                max_row_nnz = (double)row_nnz;
            }
        }

        if (k_cnt > 2) {
            fill_sum += (double)nnz_total / (double)(k_cnt * k_cnt);
            fill_cnt++;
        }

        cur_m = k_cnt;
        for (int i = 0; i < cur_m; i++) {
            for (int j = 0; j < cur_m; j++) {
                M[i][j] = M_next[i][j];
            }
        }
    }

    *out_fill_density = (fill_cnt > 0) ? (fill_sum / (double)fill_cnt) : 1.0;
    *out_max_row_nnz = max_row_nnz;

    /* Final 2x2 Schur complement on {s, t}: (M^{-1})_{0,1} = -M[0][1] / det(M) */
    uint64_t det = mod_sub((M[0][0] * M[1][1]) % MOD_P, (M[0][1] * M[1][0]) % MOD_P);
    if (det == 0) {
        return -1;
    }
    return (M[0][1] != 0) ? 1 : 0;
}

static Pillar2Result run_schur_stconn(const Digraph *g) {
    int n = g->n;
    int log2_n = 0;
    while ((1 << log2_n) < n) {
        log2_n++;
    }
    int r_levels = (int)ceil(sqrt((double)log2_n));
    if (r_levels < 1) {
        r_levels = 1;
    }

    double fill1 = 0.0, nnz1 = 1.0;
    double fill2 = 0.0, nnz2 = 1.0;
    int r1 = schur_single_eval(g, 131542391ULL, r_levels, &fill1, &nnz1);
    int r2 = schur_single_eval(g, 265443576ULL, r_levels, &fill2, &nnz2);
    int reached = (r1 == 1 || r2 == 1) ? 1 : 0;

    /* Per-level clean space:
     * Vertex index (log2 n) + block offset (log2(n)/r) + sparse fill-in degree pointer (log2(max_row_nnz + 1)) */
    double s_level = (double)log2_n + ceil((double)log2_n / (double)r_levels) + ceil(log2(nnz1 + 1.0));
    double s_clean = (double)r_levels * s_level;
    double log2_sq = (double)(log2_n * log2_n);

    Pillar2Result res;
    res.reached = reached;
    res.r_levels = r_levels;
    res.s_level_bits = s_level;
    res.s_clean_bits = s_clean;
    res.s_over_log2sq = s_clean / log2_sq;
    res.avg_fill_in_density = fill1;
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

    printf("{\n  \"mechanism\": \"pillar2_schur_complement_stconn\",\n  \"records\": [\n");
    for (int f = 0; f < 4; f++) {
        for (int ni = 0; ni < 5; ni++) {
            int n = ns[ni];
            for (int is_yes = 1; is_yes >= 0; is_yes--) {
                Digraph g;
                build_graph(&g, f, n, is_yes, 0x20261218ULL);
                int bfs = bfs_reachable(&g);
                Pillar2Result r = run_schur_stconn(&g);
                int match = (bfs == r.reached) ? 1 : 0;
                total++;
                exact_matches += match;
                printf("    {\"family\": \"%s\", \"n\": %d, \"instance\": \"%s\", \"bfs\": %d, \"pred\": %d, \"exact\": %d, \"r_levels\": %d, \"s_level_bits\": %.2f, \"s_clean_bits\": %.2f, \"s_over_log2sq\": %.4f, \"fill_in_density\": %.4f}%s\n",
                       families[f], n, is_yes ? "YES" : "NO", bfs, r.reached, match,
                       r.r_levels, r.s_level_bits, r.s_clean_bits,
                       r.s_over_log2sq, r.avg_fill_in_density,
                       (f == 3 && ni == 4 && is_yes == 0) ? "" : ",");
            }
        }
    }
    printf("  ],\n  \"total_instances\": %d,\n  \"exact_matches\": %d\n}\n", total, exact_matches);
    return (exact_matches == total) ? 0 : 1;
}
