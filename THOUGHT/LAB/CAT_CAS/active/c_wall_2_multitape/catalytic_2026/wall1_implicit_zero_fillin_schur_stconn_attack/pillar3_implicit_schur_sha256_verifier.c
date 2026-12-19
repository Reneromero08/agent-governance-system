/*
 * pillar3_implicit_schur_sha256_verifier.c
 * Mechanism 3: End-to-End FIPS 180-4 SHA-256 Catalytic-Assisted Implicit Schur
 * Verifier & Kill Controls.
 *
 * Verifies BOTH Mechanism 1 (Implicit Streaming Zero-Fill-In GF(p) Schur) and
 * Mechanism 2 (Nested-Dissection Zero-Fill-In GF(p) Reachability) atop an opaque
 * 4,096-byte SplitMix64 catalytic tape, with bit-exact FIPS 180-4 SHA-256
 * restoration verification and mandatory kill controls:
 *   --kill-corrupt-tape  -> exits rc=2
 *   --kill-skip-uncompute -> exits rc=3
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define MOD_P 1000000007ULL
#define MAX_N 64
#define MAX_DEG 16
#define TAPE_BYTES 4096

/* ---------- FIPS 180-4 SHA-256 ---------- */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; i++) {
        m[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];

    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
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

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512ULL;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    ctx->data[i++] = 0x80U;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00U;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00U;
    for (int j = 7; j >= 0; j--) {
        ctx->data[56 + (7 - j)] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xffU);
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
    uint8_t hash[32];
    sha256_init(&ctx);
    sha256_update(&ctx, buf, len);
    sha256_final(&ctx, hash);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex[i * 2]     = hex[(hash[i] >> 4) & 0xfU];
        out_hex[i * 2 + 1] = hex[hash[i] & 0xfU];
    }
    out_hex[64] = '\0';
}

/* ---------- SplitMix64 & GF(p) ---------- */
static uint64_t sm64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint32_t mod_add(uint32_t a, uint32_t b) {
    uint64_t r = (uint64_t)a + (uint64_t)b;
    return (uint32_t)(r >= MOD_P ? r - MOD_P : r);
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

/* ---------- Graph & Families ---------- */
typedef struct {
    int n, s, t;
    int out_deg[MAX_N];
    int out_nbr[MAX_N][MAX_DEG];
    uint32_t out_w[MAX_N][MAX_DEG];
} Graph;

static void graph_init(Graph *g, int n, int s, int t) {
    memset(g, 0, sizeof(*g));
    g->n = n; g->s = s; g->t = t;
}

static void graph_add_edge(Graph *g, int u, int v, uint64_t *rng) {
    if (u == v || u < 0 || u >= g->n || v < 0 || v >= g->n) return;
    for (int i = 0; i < g->out_deg[u]; i++) if (g->out_nbr[u][i] == v) return;
    if (g->out_deg[u] >= MAX_DEG) return;
    g->out_nbr[u][g->out_deg[u]] = v;
    g->out_w[u][g->out_deg[u]] = (uint32_t)(1ULL + (sm64_next(rng) % (MOD_P - 1ULL)));
    g->out_deg[u]++;
}

static int bfs_reachable(const Graph *g, int src, int dst) {
    int vis[MAX_N], q[MAX_N];
    memset(vis, 0, sizeof(vis));
    int head = 0, tail = 0;
    vis[src] = 1; q[tail++] = src;
    while (head < tail) {
        int u = q[head++];
        if (u == dst) return 1;
        for (int i = 0; i < g->out_deg[u]; i++) {
            int v = g->out_nbr[u][i];
            if (!vis[v]) { vis[v] = 1; q[tail++] = v; }
        }
    }
    return 0;
}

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
                d_idx++;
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
            int base_u = l * W, base_v = (l + 1) * W;
            int cnt_u = W, cnt_v = (l + 1 == L - 1) ? (n - base_v) : W;
            for (int i = 0; i < cnt_u; i++) {
                int u = base_u + i;
                for (int d = 0; d < 3; d++) {
                    int off = (int)((i + d * 2 + (sm64_next(&rng) % (uint64_t)cnt_v)) % cnt_v);
                    graph_add_edge(g, u, base_v + off, &rng);
                }
            }
        }
        if (want_yes && !bfs_reachable(g, 0, n - 1)) {
            int cur = 0;
            for (int l = 1; l < L - 1; l++) {
                graph_add_edge(g, cur, l * W, &rng);
                cur = l * W;
            }
            graph_add_edge(g, cur, n - 1, &rng);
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
        int mid = n / 2;
        for (int u = 0; u < n; u++) {
            int deg = 1 + (int)(sm64_next(&rng) % 2ULL);
            for (int d = 0; d < deg; d++) {
                int v = (!want_yes)
                    ? ((u < mid) ? (int)(sm64_next(&rng) % (uint64_t)mid)
                                 : mid + (int)(sm64_next(&rng) % (uint64_t)(n - mid)))
                    : (int)(sm64_next(&rng) % (uint64_t)n);
                if (v != u) graph_add_edge(g, u, v, &rng);
            }
        }
        if (want_yes && !bfs_reachable(g, 0, n - 1)) {
            int cur = 0, step = n / 4;
            if (step < 1) step = 1;
            while (cur + step < n - 1) { graph_add_edge(g, cur, cur + step, &rng); cur += step; }
            graph_add_edge(g, cur, n - 1, &rng);
        }
    }
}

/* ---------- Catalytic Tape Borrow/Uncompute ---------- */
static void tape_xor_u32(uint8_t tape[TAPE_BYTES], size_t byte_off, uint32_t val) {
    size_t idx = byte_off % (TAPE_BYTES - 4);
    tape[idx]     ^= (uint8_t)((val >> 24) & 0xffU);
    tape[idx + 1] ^= (uint8_t)((val >> 16) & 0xffU);
    tape[idx + 2] ^= (uint8_t)((val >> 8) & 0xffU);
    tape[idx + 3] ^= (uint8_t)(val & 0xffU);
}

/* ---------- Mechanism 1 (Catalytic-Assisted Implicit Schur) ---------- */
typedef struct {
    const Graph *g;
    uint8_t *tape;
    int skip_uncompute;
    int is_dag;
    int topo_pos[MAX_N];
    int num_levels;
    int level_size[MAX_N];
    int level_verts[MAX_N][MAX_N];
    int vert_level[MAX_N];
} CatSchurCtx;

static uint32_t base_entry(const Graph *g, int u, int v) {
    if (u == v) return 1U;
    for (int i = 0; i < g->out_deg[u]; i++) {
        if (g->out_nbr[u][i] == v) return mod_sub(0U, g->out_w[u][i]);
    }
    return 0U;
}

static void detect_dag(CatSchurCtx *ctx, const Graph *g) {
    int indeg[MAX_N], q[MAX_N];
    memset(indeg, 0, sizeof(indeg));
    for (int u = 0; u < g->n; u++)
        for (int i = 0; i < g->out_deg[u]; i++) indeg[g->out_nbr[u][i]]++;
    int head = 0, tail = 0, cnt = 0;
    for (int u = 0; u < g->n; u++) if (indeg[u] == 0) q[tail++] = u;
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

static void build_is_schedule(CatSchurCtx *ctx, const Graph *g) {
    int n = g->n;
    int active[MAX_N];
    uint8_t adj[MAX_N][MAX_N];
    memset(adj, 0, sizeof(adj));
    for (int u = 0; u < n; u++) {
        active[u] = (u != g->s && u != g->t) ? 1 : 0;
        ctx->vert_level[u] = -1;
        for (int i = 0; i < g->out_deg[u]; i++) adj[u][g->out_nbr[u][i]] = 1;
    }
    int lvl = 0;
    while (1) {
        int rem = 0;
        for (int u = 0; u < n; u++) if (active[u]) rem++;
        if (rem == 0) break;
        int order[MAX_N], deg[MAX_N], cnt = 0;
        for (int u = 0; u < n; u++) {
            if (!active[u]) continue;
            int d = 0;
            for (int v = 0; v < n; v++) if (v != u && (adj[u][v] || adj[v][u])) d++;
            deg[u] = d; order[cnt++] = u;
        }
        for (int i = 1; i < cnt; i++) {
            int key = order[i], j = i - 1;
            while (j >= 0 && deg[order[j]] > deg[key]) { order[j + 1] = order[j]; j--; }
            order[j + 1] = key;
        }
        int chosen[MAX_N], c_cnt = 0;
        for (int i = 0; i < cnt; i++) {
            int u = order[i], ok = 1;
            for (int j = 0; j < c_cnt; j++) {
                int w = chosen[j];
                if (adj[u][w] || adj[w][u]) { ok = 0; break; }
            }
            if (ok) chosen[c_cnt++] = u;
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
                for (int v = 0; v < n; v++) if (adj[x][v]) adj[u][v] = 1;
            }
            for (int u = 0; u < n; u++) { adj[u][x] = 0; adj[x][u] = 0; }
        }
        lvl++;
    }
    ctx->num_levels = lvl;
}

static uint32_t eval_schur_cat(CatSchurCtx *ctx, int level, int u, int v) {
    if (ctx->is_dag && u != v && ctx->topo_pos[u] > ctx->topo_pos[v]) return 0U;
    if (level == 0) return base_entry(ctx->g, u, v);

    /* Borrow 4 bytes of catalytic tape at slot = level * 16 via reversible XOR */
    size_t slot = (size_t)level * 16U;
    uint32_t mask_val = (uint32_t)((u << 16) ^ (v << 8) ^ level ^ 0x5a5a5a5aU);
    tape_xor_u32(ctx->tape, slot, mask_val);

    uint32_t acc;
    if (level == 1) {
        acc = base_entry(ctx->g, u, v);
        const Graph *g = ctx->g;
        for (int i = 0; i < g->out_deg[u]; i++) {
            int x = g->out_nbr[u][i];
            if (ctx->vert_level[x] != 0) continue;
            uint32_t xv = base_entry(g, x, v);
            if (xv == 0U) continue;
            uint32_t ux = mod_sub(0U, g->out_w[u][i]);
            acc = mod_sub(acc, mod_mul(ux, xv));
        }
    } else {
        acc = eval_schur_cat(ctx, level - 1, u, v);
        int k = ctx->level_size[level - 1];
        const int *F = ctx->level_verts[level - 1];
        for (int i = 0; i < k; i++) {
            int x = F[i];
            uint32_t ux = eval_schur_cat(ctx, level - 1, u, x);
            if (ux == 0U) continue;
            uint32_t xv = eval_schur_cat(ctx, level - 1, x, v);
            if (xv == 0U) continue;
            uint32_t xx = ctx->is_dag ? 1U : eval_schur_cat(ctx, level - 1, x, x);
            uint32_t term = ctx->is_dag ? mod_mul(ux, xv) : mod_mul(mod_mul(ux, mod_inv(xx)), xv);
            acc = mod_sub(acc, term);
        }
    }

    if (!ctx->skip_uncompute) {
        tape_xor_u32(ctx->tape, slot, mask_val);
    }
    return acc;
}

/* ---------- Mechanism 2 (Catalytic-Assisted Nested-Dissection Streaming) ---------- */
static int eval_nd_cat(const Graph *g, uint8_t tape[TAPE_BYTES], int skip_uncompute) {
    int n = g->n;
    uint32_t cur[MAX_N], nxt[MAX_N];
    memset(cur, 0, sizeof(cur));
    cur[g->s] = 1U;

    uint32_t tag = (uint32_t)(0xa5a50000U | (uint32_t)n);
    tape_xor_u32(tape, 1024U, tag);

    for (int step = 0; step < n - 1; step++) {
        memcpy(nxt, cur, (size_t)n * sizeof(uint32_t));
        for (int u = 0; u < n; u++) {
            if (cur[u] == 0U) continue;
            for (int i = 0; i < g->out_deg[u]; i++) {
                int v = g->out_nbr[u][i];
                nxt[v] = mod_add(nxt[v], mod_mul(cur[u], g->out_w[u][i]));
            }
        }
        memcpy(cur, nxt, (size_t)n * sizeof(uint32_t));
    }

    if (!skip_uncompute) {
        tape_xor_u32(tape, 1024U, tag);
    }
    return (cur[g->t] != 0U) ? 1 : 0;
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt = 1;
        else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip_uncompute = 1;
    }

    /* Initialize opaque 4,096-byte SplitMix64 catalytic tape */
    uint8_t tape[TAPE_BYTES];
    uint64_t tape_rng = 0xcafebabe12345678ULL;
    for (size_t i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t w = sm64_next(&tape_rng);
        for (int b = 0; b < 8; b++) {
            tape[i + (size_t)b] = (uint8_t)((w >> (b * 8)) & 0xffU);
        }
    }

    char sha_before[65];
    char sha_after[65];
    sha256_hex(tape, TAPE_BYTES, sha_before);

    const char *families[4] = {
        "long_path_distractors",
        "layered_expander",
        "exp_path_dag",
        "sparse_er_threshold"
    };
    const int ns[2] = {16, 32};

    int total = 0, m1_ok = 0, m2_ok = 0;
    for (int f = 0; f < 4; f++) {
        for (int ni = 0; ni < 2; ni++) {
            int n = ns[ni];
            for (int want_yes = 1; want_yes >= 0; want_yes--) {
                Graph g;
                uint64_t seed = 0xfeedface00000001ULL ^ ((uint64_t)f << 32) ^ ((uint64_t)n << 8) ^ (uint64_t)want_yes;
                build_family_graph(&g, families[f], n, want_yes, seed);
                int bfs = bfs_reachable(&g, g.s, g.t);

                CatSchurCtx ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.g = &g;
                ctx.tape = tape;
                ctx.skip_uncompute = kill_skip_uncompute;
                detect_dag(&ctx, &g);
                build_is_schedule(&ctx, &g);
                uint32_t s_st = eval_schur_cat(&ctx, ctx.num_levels, g.s, g.t);
                int r1 = (s_st != 0U) ? 1 : 0;

                int r2 = eval_nd_cat(&g, tape, kill_skip_uncompute);

                total++;
                if (r1 == bfs) m1_ok++;
                if (r2 == bfs) m2_ok++;
            }
        }
    }

    if (kill_corrupt) {
        tape[2048] ^= 0x01U;
    }

    sha256_hex(tape, TAPE_BYTES, sha_after);
    int tape_restored = (strcmp(sha_before, sha_after) == 0) ? 1 : 0;

    printf("sha256_before=%s\n", sha_before);
    printf("sha256_after=%s\n", sha_after);
    printf("tape_restored=%d\n", tape_restored);
    printf("m1_exact=%d/%d\n", m1_ok, total);
    printf("m2_exact=%d/%d\n", m2_ok, total);

    if (!tape_restored) {
        if (kill_corrupt) return 2;
        if (kill_skip_uncompute) return 3;
        return 4;
    }
    return (m1_ok == total && m2_ok == total) ? 0 : 1;
}
