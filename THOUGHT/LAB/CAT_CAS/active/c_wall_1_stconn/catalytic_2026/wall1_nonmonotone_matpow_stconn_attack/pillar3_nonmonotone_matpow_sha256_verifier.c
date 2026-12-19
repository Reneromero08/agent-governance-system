#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 256
#define FP_MOD 2147483647ULL
#define NUM_SIZES 5
#define NUM_FAMILIES 4
#define NUM_INSTANCES 40
#define TAPE_BYTES 4096

/* ---------------- FIPS 180-4 SHA-256 ---------------- */
typedef struct {
    uint8_t data[64];
    uint32_t datalen;
    uint64_t bitlen;
    uint32_t state[8];
} SHA256_CTX;

static const uint32_t K256[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(SHA256_CTX *ctx, const uint8_t data[]) {
    uint32_t a, b, c, d, e, f, g, h, i, j, t1, t2, m[64];
    for (i = 0, j = 0; i < 16; ++i, j += 4) {
        m[i] = ((uint32_t)data[j] << 24) | ((uint32_t)data[j + 1] << 16)
             | ((uint32_t)data[j + 2] << 8) | ((uint32_t)data[j + 3]);
    }
    for (; i < 64; ++i) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    a = ctx->state[0]; b = ctx->state[1]; c = ctx->state[2]; d = ctx->state[3];
    e = ctx->state[4]; f = ctx->state[5]; g = ctx->state[6]; h = ctx->state[7];
    for (i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        t1 = h + S1 + ch + K256[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(SHA256_CTX *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(SHA256_CTX *ctx, const uint8_t data[], size_t len) {
    size_t i;
    for (i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(SHA256_CTX *ctx, uint8_t hash[32]) {
    uint32_t i = ctx->datalen;
    if (ctx->datalen < 56) {
        ctx->data[i++] = 0x80;
        while (i < 56) ctx->data[i++] = 0x00;
    } else {
        ctx->data[i++] = 0x80;
        while (i < 64) ctx->data[i++] = 0x00;
        sha256_transform(ctx, ctx->data);
        memset(ctx->data, 0, 56);
    }
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    ctx->data[63] = (uint8_t)(ctx->bitlen);
    ctx->data[62] = (uint8_t)(ctx->bitlen >> 8);
    ctx->data[61] = (uint8_t)(ctx->bitlen >> 16);
    ctx->data[60] = (uint8_t)(ctx->bitlen >> 24);
    ctx->data[59] = (uint8_t)(ctx->bitlen >> 32);
    ctx->data[58] = (uint8_t)(ctx->bitlen >> 40);
    ctx->data[57] = (uint8_t)(ctx->bitlen >> 48);
    ctx->data[56] = (uint8_t)(ctx->bitlen >> 56);
    sha256_transform(ctx, ctx->data);
    for (i = 0; i < 4; ++i) {
        hash[i]      = (uint8_t)((ctx->state[0] >> (24 - i * 8)) & 0xffu);
        hash[i + 4]  = (uint8_t)((ctx->state[1] >> (24 - i * 8)) & 0xffu);
        hash[i + 8]  = (uint8_t)((ctx->state[2] >> (24 - i * 8)) & 0xffu);
        hash[i + 12] = (uint8_t)((ctx->state[3] >> (24 - i * 8)) & 0xffu);
        hash[i + 16] = (uint8_t)((ctx->state[4] >> (24 - i * 8)) & 0xffu);
        hash[i + 20] = (uint8_t)((ctx->state[5] >> (24 - i * 8)) & 0xffu);
        hash[i + 24] = (uint8_t)((ctx->state[6] >> (24 - i * 8)) & 0xffu);
        hash[i + 28] = (uint8_t)((ctx->state[7] >> (24 - i * 8)) & 0xffu);
    }
}

static void sha256_hex(const uint8_t hash[32], char out[65]) {
    static const char hex[] = "0123456789abcdef";
    int i;
    for (i = 0; i < 32; i++) {
        out[2 * i] = hex[(hash[i] >> 4) & 0x0f];
        out[2 * i + 1] = hex[hash[i] & 0x0f];
    }
    out[64] = '\0';
}

/* ---------------- Graph + Algebraic Solver ---------------- */
typedef struct {
    int n, s, t, family, is_yes, m;
    uint8_t adj[MAX_N][MAX_N];
    uint64_t graph_hash;
} Graph;

static const int SIZES[NUM_SIZES] = {16, 32, 64, 128, 256};

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t fp_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= FP_MOD) ? (s - FP_MOD) : s;
}

static uint64_t fp_mul(uint64_t a, uint64_t b) {
    return (a * b) % FP_MOD;
}

static uint64_t fnv1a_graph(const Graph *g) {
    uint64_t h = 14695981039346656037ULL;
    int i, j;
    for (i = 0; i < g->n; i++) {
        for (j = 0; j < g->n; j++) {
            h ^= (uint64_t)g->adj[i][j];
            h *= 1099511628211ULL;
        }
    }
    h ^= (uint64_t)g->n; h *= 1099511628211ULL;
    h ^= (uint64_t)g->s; h *= 1099511628211ULL;
    h ^= (uint64_t)g->t; h *= 1099511628211ULL;
    return h;
}

static void add_edge(Graph *g, int u, int v) {
    if (u >= 0 && u < g->n && v >= 0 && v < g->n && u != v && !g->adj[u][v]) {
        g->adj[u][v] = 1;
        g->m++;
    }
}

static int bfs_reach(const Graph *g) {
    uint8_t vis[MAX_N];
    int q[MAX_N], head = 0, tail = 0, v;
    memset(vis, 0, sizeof(vis));
    vis[g->s] = 1;
    q[tail++] = g->s;
    while (head < tail) {
        int u = q[head++];
        if (u == g->t) return 1;
        for (v = 0; v < g->n; v++) {
            if (g->adj[u][v] && !vis[v]) {
                vis[v] = 1;
                q[tail++] = v;
            }
        }
    }
    return 0;
}

static void build_graph(Graph *g, int n, int family, int is_yes) {
    uint64_t seed;
    int i, j;
    memset(g, 0, sizeof(*g));
    g->n = n; g->family = family; g->is_yes = is_yes; g->s = 0; g->t = n - 1;
    seed = 0x51A7C0FFEE000001ULL ^ ((uint64_t)n << 16) ^ ((uint64_t)family << 8) ^ (uint64_t)is_yes;

    if (family == 0) {
        int lim = is_yes ? (n - 1) : (n - 2);
        for (i = 0; i < lim; i++) add_edge(g, i, i + 1);
        for (i = 0; i + 2 < lim; i += 4) add_edge(g, i, i + 2);
    } else if (family == 1) {
        int layers = 4;
        if (n >= 64) layers = 8;
        if (n >= 256) layers = 16;
        int width = n / layers, l;
        for (l = 0; l < layers - 1; l++) {
            int base0 = l * width, base1 = (l + 1) * width;
            for (j = 0; j < width; j++) {
                int u = base0 + j;
                int v0 = base1 + ((j * 3 + l + 1) % width);
                int v1 = base1 + ((j * 5 + 2 * l + 3) % width);
                int v2 = base1 + ((j * 7 + l + 5) % width);
                if (!is_yes && l == layers - 2) {
                    if (v0 == g->t) v0 = base1 + ((v0 - base1 + 1) % width);
                    if (v1 == g->t) v1 = base1 + ((v1 - base1 + 1) % width);
                    if (v2 == g->t) v2 = base1 + ((v2 - base1 + 1) % width);
                }
                add_edge(g, u, v0); add_edge(g, u, v1); add_edge(g, u, v2);
            }
        }
        if (is_yes && !bfs_reach(g)) {
            for (l = 0; l < layers - 1; l++) {
                add_edge(g, l * width, (l + 1) * width + ((l == layers - 2) ? (width - 1) : 0));
            }
        }
        if (!is_yes) {
            for (i = 0; i < n; i++) {
                if (g->adj[i][g->t]) { g->adj[i][g->t] = 0; g->m--; }
            }
        }
    } else if (family == 2) {
        double thresh = 1.6 / (double)n;
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                if (i == j) continue;
                double r = (double)(splitmix64(&seed) & 0xFFFFFFFFULL) / 4294967296.0;
                if (r < thresh) add_edge(g, i, j);
            }
        }
        if (is_yes) {
            int step = (n >= 64) ? (n / 8) : 2, cur = g->s;
            for (i = step; i < n - 1; i += step) { add_edge(g, cur, i); cur = i; }
            add_edge(g, cur, g->t);
        } else {
            uint8_t vis[MAX_N];
            int q[MAX_N], head = 0, tail = 0;
            memset(vis, 0, sizeof(vis));
            vis[g->s] = 1; q[tail++] = g->s;
            while (head < tail) {
                int u = q[head++];
                for (j = 0; j < n; j++) {
                    if (g->adj[u][j] && j != g->t && !vis[j]) { vis[j] = 1; q[tail++] = j; }
                }
            }
            for (i = 0; i < n; i++) {
                if (vis[i] && g->adj[i][g->t]) { g->adj[i][g->t] = 0; g->m--; }
            }
            if (bfs_reach(g)) {
                for (i = 0; i < n; i++) {
                    if (g->adj[i][g->t]) { g->adj[i][g->t] = 0; g->m--; }
                }
            }
        }
    } else {
        int spine = (3 * n) / 4;
        for (i = 0; i < spine - 1; i++) add_edge(g, i, i + 1);
        for (i = spine; i < n - 2; i += 2) {
            int anchor = ((i - spine) * 3) % (spine - 1);
            add_edge(g, anchor, i);
            add_edge(g, i, i + 1);
            add_edge(g, i + 1, i);
        }
        if (is_yes) add_edge(g, spine - 1, g->t);
        else add_edge(g, spine - 1, spine / 2);
    }
    g->graph_hash = fnv1a_graph(g);
}

static int eval_alg_reach(const Graph *g, uint64_t trial_seed) {
    static uint64_t B[MAX_N][MAX_N];
    uint64_t vec[MAX_N], next[MAX_N];
    uint64_t st = trial_seed ^ g->graph_hash;
    int i, j, k;
    for (i = 0; i < g->n; i++) {
        for (j = 0; j < g->n; j++) {
            B[i][j] = g->adj[i][j] ? ((splitmix64(&st) % (FP_MOD - 1ULL)) + 1ULL) : 0ULL;
        }
        vec[i] = 0ULL;
    }
    vec[g->t] = 1ULL;
    for (k = 0; k < g->n - 1; k++) {
        for (i = 0; i < g->n; i++) {
            uint64_t acc = vec[i];
            for (j = 0; j < g->n; j++) {
                if (B[i][j] && vec[j]) acc = fp_add(acc, fp_mul(B[i][j], vec[j]));
            }
            next[i] = acc;
        }
        memcpy(vec, next, (size_t)g->n * sizeof(uint64_t));
    }
    return (vec[g->s] != 0ULL) ? 1 : 0;
}

int main(int argc, char **argv) {
    int kill_reach = 0;
    int kill_tape = 0;
    int i, si, fi, yi, total = 0, matches = 0;
    uint8_t tape[TAPE_BYTES];
    uint8_t hash_before[32], hash_after[32], hash_tx[32];
    char hex_before[65], hex_after[65], hex_tx[65];
    uint64_t tape_seed = 0xDEADBEEFCAFEBABEULL;
    SHA256_CTX ctx_before, ctx_after, ctx_tx;
    static Graph g;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-reach") == 0) kill_reach = 1;
        else if (strcmp(argv[i], "--kill-tape") == 0) kill_tape = 1;
    }

    for (i = 0; i < TAPE_BYTES; i++) {
        tape[i] = (uint8_t)(splitmix64(&tape_seed) & 0xffu);
    }

    sha256_init(&ctx_before);
    sha256_update(&ctx_before, tape, TAPE_BYTES);
    sha256_final(&ctx_before, hash_before);
    sha256_hex(hash_before, hex_before);

    sha256_init(&ctx_tx);
    for (si = 0; si < NUM_SIZES; si++) {
        for (fi = 0; fi < NUM_FAMILIES; fi++) {
            for (yi = 1; yi >= 0; yi--) {
                build_graph(&g, SIZES[si], fi, yi);
                int bfs_ans = bfs_reach(&g);
                int alg_ans = eval_alg_reach(&g, 0xCAFEBABE12345678ULL + (uint64_t)total * 997ULL);
                if (kill_reach && total == 0) {
                    alg_ans ^= 1;
                }
                if (alg_ans == bfs_ans) matches++;
                char line[128];
                int nbytes = snprintf(line, sizeof(line), "%d:%d:%d:%d:%016llx\n",
                                      SIZES[si], fi, yi, alg_ans,
                                      (unsigned long long)g.graph_hash);
                sha256_update(&ctx_tx, (const uint8_t *)line, (size_t)nbytes);
                total++;
            }
        }
    }
    sha256_final(&ctx_tx, hash_tx);
    sha256_hex(hash_tx, hex_tx);

    if (kill_tape) {
        tape[17] ^= 0x01u;
    }

    sha256_init(&ctx_after);
    sha256_update(&ctx_after, tape, TAPE_BYTES);
    sha256_final(&ctx_after, hash_after);
    sha256_hex(hash_after, hex_after);

    if (matches != total) {
        printf("KILL_REACH_TRIGGERED total=%d matches=%d\n", total, matches);
        return 2;
    }
    if (memcmp(hash_before, hash_after, 32) != 0) {
        printf("KILL_TAPE_TRIGGERED sha256_before=%s sha256_after=%s\n", hex_before, hex_after);
        return 3;
    }

    printf("PILLAR3_VERIFIED total=%d matches=%d tape_zero_mutation=1 "
           "sha256_transcript=%s sha256_tape_before=%s sha256_tape_after=%s\n",
           total, matches, hex_tx, hex_before, hex_after);
    return 0;
}
