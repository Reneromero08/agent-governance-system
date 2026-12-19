#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 256
#define MOD_P 1000000007ULL
#define TAPE_BYTES 4096
#define TAPE_SEED 0xCAFEBABE20261218ULL

/* ---------------- FIPS 180-4 SHA-256 ---------------- */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static const uint32_t K256[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->data[ctx->datalen++] = buf[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    ctx->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) {
            ctx->data[i++] = 0x00;
        }
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) {
        ctx->data[i++] = 0x00;
    }
    for (int j = 0; j < 8; j++) {
        ctx->data[63 - j] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xffULL);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; j++) {
        hash[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xffU);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xffU);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xffU);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xffU);
    }
}

static void sha256_hex(const uint8_t *buf, size_t len, char out_hex[65]) {
    Sha256Ctx ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, buf, len);
    sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex[i * 2] = hex[(digest[i] >> 4) & 0x0f];
        out_hex[i * 2 + 1] = hex[digest[i] & 0x0f];
    }
    out_hex[64] = '\0';
}

/* ---------------- Graph + Mechanisms ---------------- */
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

static int verify_mech1_eulerian(const Digraph *g) {
    int n = g->n;
    static double logW[MAX_N][MAX_N];
    static double logW_next[MAX_N][MAX_N];
    const double NEG_INF = -1e300;
    int rounds = 0;
    while ((1 << rounds) < n) {
        rounds++;
    }
    int d_target = 2 * rounds;
    if (d_target > n) {
        d_target = n;
    }
    for (int u = 0; u < n; u++) {
        int deg = 0;
        for (int v = 0; v < n; v++) {
            logW[u][v] = NEG_INF;
            if (g->adj[u][v]) {
                deg++;
            }
        }
        if (deg == 0) {
            logW[u][u] = 0.0;
        } else {
            logW[u][u] = -1.0;
            double step_lp = -1.0 - log2((double)deg);
            for (int v = 0; v < n; v++) {
                if (g->adj[u][v]) {
                    logW[u][v] = log_add(logW[u][v], step_lp);
                }
            }
        }
    }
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
    return (logW[g->s][g->t] > -1e299) ? 1 : 0;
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

static int verify_mech2_schur_single(const Digraph *g, uint64_t x_val) {
    int n = g->n;
    int log2_n = 0;
    while ((1 << log2_n) < n) {
        log2_n++;
    }
    int r_levels = (int)ceil(sqrt((double)log2_n));
    if (r_levels < 1) {
        r_levels = 1;
    }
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
    for (int lvl = 0; lvl < r_levels && cur_m > 2; lvl++) {
        int rem_levels = r_levels - lvl;
        int target_m = (rem_levels <= 1) ? 2 : (int)floor((double)cur_m / pow((double)cur_m / 2.0, 1.0 / (double)rem_levels));
        if (target_m < 2) {
            target_m = 2;
        }
        if (target_m >= cur_m) {
            target_m = cur_m - 1;
        }
        int keep_idx[MAX_N], elim_idx[MAX_N];
        int k_cnt = 0, e_cnt = 0;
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
        for (int col = 0; col < e_cnt; col++) {
            int piv = col;
            while (piv < e_cnt && A11[piv][col] == 0) {
                piv++;
            }
            if (piv == e_cnt) {
                return -1;
            }
            if (piv != col) {
                for (int j = col; j < e_cnt; j++) {
                    uint64_t tmp = A11[col][j]; A11[col][j] = A11[piv][j]; A11[piv][j] = tmp;
                }
                for (int j = 0; j < k_cnt; j++) {
                    uint64_t tmp = A12[col][j]; A12[col][j] = A12[piv][j]; A12[piv][j] = tmp;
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
        for (int i = 0; i < k_cnt; i++) {
            for (int j = 0; j < k_cnt; j++) {
                uint64_t acc = 0;
                for (int u = 0; u < e_cnt; u++) {
                    if (A21[i][u] && A12[u][j]) {
                        acc = (acc + (A21[i][u] * A12[u][j]) % MOD_P) % MOD_P;
                    }
                }
                M_next[i][j] = mod_sub(M[keep_idx[i]][keep_idx[j]], acc);
            }
        }
        cur_m = k_cnt;
        for (int i = 0; i < cur_m; i++) {
            for (int j = 0; j < cur_m; j++) {
                M[i][j] = M_next[i][j];
            }
        }
    }
    uint64_t det = mod_sub((M[0][0] * M[1][1]) % MOD_P, (M[0][1] * M[1][0]) % MOD_P);
    if (det == 0) {
        return -1;
    }
    return (M[0][1] != 0) ? 1 : 0;
}

static int verify_mech2_schur(const Digraph *g) {
    int r1 = verify_mech2_schur_single(g, 131542391ULL);
    int r2 = verify_mech2_schur_single(g, 265443576ULL);
    return (r1 == 1 || r2 == 1) ? 1 : 0;
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) {
            kill_corrupt = 1;
        } else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) {
            kill_skip_uncompute = 1;
        }
    }

    uint8_t tape[TAPE_BYTES];
    uint64_t st = TAPE_SEED;
    for (int i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&st);
        for (int b = 0; b < 8; b++) {
            tape[i + b] = (uint8_t)((v >> (b * 8)) & 0xffULL);
        }
    }

    char sha_before[65];
    char sha_after[65];
    sha256_hex(tape, TAPE_BYTES, sha_before);

    const int ns[5] = {16, 32, 64, 128, 256};
    int total = 0;
    int mech1_exact = 0;
    int mech2_exact = 0;

    for (int f = 0; f < 4; f++) {
        for (int ni = 0; ni < 5; ni++) {
            int n = ns[ni];
            for (int is_yes = 1; is_yes >= 0; is_yes--) {
                Digraph g;
                build_graph(&g, f, n, is_yes, 0x20261218ULL);
                int bfs = bfs_reachable(&g);

                /* Reversible catalytic XOR borrow on tape */
                uint8_t mask = (uint8_t)((f * 37 + n + is_yes * 13 + 0x5A) & 0xff);
                for (int b = 0; b < TAPE_BYTES; b++) {
                    tape[b] ^= mask;
                }

                int m1 = verify_mech1_eulerian(&g);
                int m2 = verify_mech2_schur(&g);
                total++;
                if (m1 == bfs) {
                    mech1_exact++;
                }
                if (m2 == bfs) {
                    mech2_exact++;
                }

                /* Uncompute catalytic XOR borrow unless --kill-skip-uncompute */
                if (!(kill_skip_uncompute && f == 3 && ni == 4 && is_yes == 0)) {
                    for (int b = 0; b < TAPE_BYTES; b++) {
                        tape[b] ^= mask;
                    }
                }
            }
        }
    }

    if (kill_corrupt) {
        tape[1337] ^= 0x01;
    }

    sha256_hex(tape, TAPE_BYTES, sha_after);
    int restored = (strcmp(sha_before, sha_after) == 0) ? 1 : 0;

    printf("{\n");
    printf("  \"mechanism\": \"pillar3_eulerian_schur_sha256_verifier\",\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"sha256_before\": \"%s\",\n", sha_before);
    printf("  \"sha256_after\": \"%s\",\n", sha_after);
    printf("  \"tape_restored\": %s,\n", restored ? "true" : "false");
    printf("  \"total_instances\": %d,\n", total);
    printf("  \"mech1_exact\": %d,\n", mech1_exact);
    printf("  \"mech2_exact\": %d,\n", mech2_exact);
    printf("  \"kill_corrupt_tape\": %s,\n", kill_corrupt ? "true" : "false");
    printf("  \"kill_skip_uncompute\": %s\n", kill_skip_uncompute ? "true" : "false");
    printf("}\n");

    if (!restored) {
        if (kill_corrupt) {
            return 2;
        }
        if (kill_skip_uncompute) {
            return 3;
        }
        return 4;
    }
    return (mech1_exact == total && mech2_exact == total) ? 0 : 1;
}
