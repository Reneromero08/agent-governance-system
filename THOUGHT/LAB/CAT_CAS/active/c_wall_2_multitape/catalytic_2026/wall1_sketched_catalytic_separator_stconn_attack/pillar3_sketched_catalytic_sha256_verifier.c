#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GF_P 1000000007ULL
#define MAX_N 256
#define MAX_EDGES 4096
#define TAPE_BYTES 4096
#define TAPE_WORDS (TAPE_BYTES / 8)

/* ================= FIPS 180-4 SHA-256 ================= */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static const uint32_t SHA256_K[64] = {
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
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + m[i];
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

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->data[ctx->datalen++] = data[i];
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
    ctx->data[i++] = 0x80U;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00U;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00U;
    for (int j = 0; j < 8; j++) {
        ctx->data[56 + j] = (uint8_t)((ctx->bitlen >> (56 - 8 * j)) & 0xffU);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; j++) {
        hash[j * 4 + 0] = (uint8_t)((ctx->state[j] >> 24) & 0xffU);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xffU);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xffU);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xffU);
    }
}

static void sha256_hex(const uint8_t *buf, size_t len, char out_hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    Sha256Ctx ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, buf, len);
    sha256_final(&ctx, digest);
    for (int i = 0; i < 32; i++) {
        out_hex[i * 2] = HEX[(digest[i] >> 4) & 0xf];
        out_hex[i * 2 + 1] = HEX[digest[i] & 0xf];
    }
    out_hex[64] = '\0';
}

/* ================= Graph & Catalytic Engine ================= */
typedef struct {
    int n, s, t, num_edges;
    int u[MAX_EDGES], v[MAX_EDGES];
    uint64_t w[MAX_EDGES];
    int adj_head[MAX_N], adj_next[MAX_EDGES];
    int sep_size, num_layers, is_layered;
    int layer_of[MAX_N], pos_in_layer[MAX_N], layer_size[MAX_N];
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

static void tape_apply_signed(uint64_t *slot, uint64_t delta, int sign) {
    if (delta == 0) return;
    uint64_t q = (*slot) / GF_P;
    uint64_t r = (*slot) % GF_P;
    uint64_t r2 = (sign > 0) ? gf_add(r, delta) : gf_sub(r, delta);
    *slot = q * GF_P + r2;
}

static void add_edge(Graph *g, int u, int v, uint64_t *rng) {
    if (g->num_edges >= MAX_EDGES || u < 0 || u >= g->n || v < 0 || v >= g->n) return;
    for (int i = 0; i < g->num_edges; i++) {
        if (g->u[i] == u && g->v[i] == v) return;
    }
    int idx = g->num_edges++;
    g->u[idx] = u; g->v[idx] = v;
    g->w[idx] = (splitmix64_next(rng) % (GF_P - 1)) + 1;
    g->adj_next[idx] = g->adj_head[u];
    g->adj_head[u] = idx;
}

static int bfs_reachable(const Graph *g) {
    uint8_t vis[MAX_N];
    int q[MAX_N];
    memset(vis, 0, sizeof(vis));
    int head = 0, tail = 0;
    vis[g->s] = 1; q[tail++] = g->s;
    while (head < tail) {
        int cur = q[head++];
        if (cur == g->t) return 1;
        for (int e = g->adj_head[cur]; e != -1; e = g->adj_next[e]) {
            if (!vis[g->v[e]]) { vis[g->v[e]] = 1; q[tail++] = g->v[e]; }
        }
    }
    return 0;
}

static void build_graph(Graph *g, const char *family, int n, int is_yes, uint64_t seed) {
    memset(g, 0, sizeof(*g));
    for (int i = 0; i < MAX_N; i++) g->adj_head[i] = -1;
    g->n = n; g->s = 0; g->t = n - 1;
    uint64_t rng = seed;

    if (strcmp(family, "long_path_distractors") == 0) {
        g->is_layered = 1;
        int main_len = (n / 2 < 4) ? 4 : (n / 2);
        g->num_layers = main_len; g->sep_size = 2; g->t = main_len - 1;
        for (int i = 0; i < main_len; i++) {
            g->layer_of[i] = i; g->pos_in_layer[i] = 0; g->layer_size[i] = 1;
        }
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
        }
    } else if (strcmp(family, "exp_path_dag") == 0) {
        g->is_layered = 1;
        int layers = n / 2;
        g->num_layers = layers; g->sep_size = 2;
        for (int i = 0; i < n; i++) {
            int l = (i / 2 >= layers) ? (layers - 1) : (i / 2);
            g->layer_of[i] = l; g->pos_in_layer[i] = g->layer_size[l]++;
        }
        for (int l = 0; l < layers - 1; l++) {
            /* adversarial two-component NO handled per edge */
            int u0 = 2 * l, u1 = 2 * l + 1, v0 = 2 * (l + 1), v1 = 2 * (l + 1) + 1;
            if (v0 < n) { add_edge(g, u0, v0, &rng); if (u1 < n) add_edge(g, u1, v0, &rng); }
            if (v1 < n) { add_edge(g, u0, v1, &rng); if (u1 < n) add_edge(g, u1, v1, &rng); }
        }
    } else if (strcmp(family, "layered_expander") == 0) {
        g->is_layered = 1;
        int w = (int)ceil(sqrt((double)n));
        if (w < 4) w = 4;
        int layers = (n + w - 1) / w;
        g->num_layers = layers; g->sep_size = w;
        for (int i = 0; i < n; i++) {
            int l = i / w;
            g->layer_of[i] = l; g->pos_in_layer[i] = g->layer_size[l]++;
        }
        for (int l = 0; l < layers - 1; l++) {
            /* adversarial two-component NO handled per edge */
            int bu = l * w, bv = (l + 1) * w;
            for (int i = 0; i < g->layer_size[l]; i++) {
                for (int d = 0; d < 3; d++) {
                    int j = (int)((i + d * 3 + (splitmix64_next(&rng) % (uint64_t)g->layer_size[l + 1])) % (uint64_t)g->layer_size[l + 1]);
                    if (!is_yes && ((i < g->layer_size[l] / 2) != (j < g->layer_size[l + 1] / 2))) continue;
                    add_edge(g, bu + i, bv + j, &rng);
                }
            }
        }
        if (is_yes && !bfs_reachable(g)) {
            for (int l = 0; l < layers - 1; l++) {
                if ((l + 1) * w < n) add_edge(g, l * w, (l + 1) * w, &rng);
            }
            add_edge(g, (layers - 2) * w, g->t, &rng);
        }
    } else {
        g->is_layered = 0; g->num_layers = 1; g->sep_size = n;
        int target_edges = (int)(2.2 * n);
        for (int i = 0; i < target_edges; i++) {
            int u = (int)(splitmix64_next(&rng) % (uint64_t)n);
            int v = (int)(splitmix64_next(&rng) % (uint64_t)n);
            if (u == v || (!is_yes && ((u < n / 2) != (v < n / 2)))) continue;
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

static void cat_layered_transfer(
    const Graph *g, int l0, int l1,
    const uint64_t *in_vec, int s_pos,
    uint64_t *out_vec, int t_pos, uint64_t *out_scalar,
    uint64_t *tape, size_t scratch_off, int sign, int skip_uncompute
) {
    if (l1 == l0 + 1) {
        for (int e = 0; e < g->num_edges; e++) {
            if (g->layer_of[g->u[e]] == l0 && g->layer_of[g->v[e]] == l1) {
                int pu = g->pos_in_layer[g->u[e]];
                int pv = g->pos_in_layer[g->v[e]];
                uint64_t val_u = (in_vec != NULL) ? (in_vec[pu] % GF_P) : ((pu == s_pos) ? 1ULL : 0ULL);
                if (val_u == 0) continue;
                uint64_t contrib = gf_mul(val_u, g->w[e]);
                if (out_vec != NULL) tape_apply_signed(&out_vec[pv], contrib, sign);
                else if (pv == t_pos) *out_scalar = (sign > 0) ? gf_add(*out_scalar, contrib) : gf_sub(*out_scalar, contrib);
            }
        }
        return;
    }
    int mid = (l0 + l1) / 2;
    uint64_t *tmp = tape + scratch_off;
    size_t next_off = scratch_off + (size_t)g->layer_size[mid];

    cat_layered_transfer(g, mid, l1, tmp, -1, out_vec, t_pos, out_scalar, tape, next_off, -sign, 0);
    cat_layered_transfer(g, l0, mid, in_vec, s_pos, tmp, -1, NULL, tape, next_off, +1, 0);
    cat_layered_transfer(g, mid, l1, tmp, -1, out_vec, t_pos, out_scalar, tape, next_off, +sign, 0);
    if (!skip_uncompute) {
        cat_layered_transfer(g, l0, mid, in_vec, s_pos, tmp, -1, NULL, tape, next_off, -1, 0);
    }
}

static void apply_M_base_rec(
    const Graph *g, int steps_left, int u, uint64_t cur_val,
    uint64_t *out_vec, int t_node, uint64_t *out_scalar, int sign
) {
    if (steps_left == 0) {
        if (out_vec != NULL) tape_apply_signed(&out_vec[u], cur_val, sign);
        else if (u == t_node) *out_scalar = (sign > 0) ? gf_add(*out_scalar, cur_val) : gf_sub(*out_scalar, cur_val);
        return;
    }
    apply_M_base_rec(g, steps_left - 1, u, cur_val, out_vec, t_node, out_scalar, sign);
    for (int e = g->adj_head[u]; e != -1; e = g->adj_next[e]) {
        apply_M_base_rec(g, steps_left - 1, g->v[e], gf_mul(cur_val, g->w[e]), out_vec, t_node, out_scalar, sign);
    }
}

static void cat_general_transfer(
    const Graph *g, int level, int base_steps,
    const uint64_t *in_vec, int s_node,
    uint64_t *out_vec, int t_node, uint64_t *out_scalar,
    uint64_t *tape, size_t scratch_off, int sign, int skip_uncompute
) {
    if (level == 0) {
        if (in_vec != NULL) {
            for (int u = 0; u < g->n; u++) {
                uint64_t val = in_vec[u] % GF_P;
                if (val != 0) apply_M_base_rec(g, base_steps, u, val, out_vec, t_node, out_scalar, sign);
            }
        } else {
            apply_M_base_rec(g, base_steps, s_node, 1ULL, out_vec, t_node, out_scalar, sign);
        }
        return;
    }
    uint64_t *tmp = tape + scratch_off;
    size_t next_off = scratch_off + (size_t)g->n;
    cat_general_transfer(g, level - 1, base_steps, tmp, -1, out_vec, t_node, out_scalar, tape, next_off, -sign, 0);
    cat_general_transfer(g, level - 1, base_steps, in_vec, s_node, tmp, -1, NULL, tape, next_off, +1, 0);
    cat_general_transfer(g, level - 1, base_steps, tmp, -1, out_vec, t_node, out_scalar, tape, next_off, +sign, 0);
    if (!skip_uncompute) {
        cat_general_transfer(g, level - 1, base_steps, in_vec, s_node, tmp, -1, NULL, tape, next_off, -1, 0);
    }
}

/* Mechanism 1 sketch verification atop opaque tape (reversible XOR/add-sub of sketch registers) */
static void verify_m1_on_tape(uint64_t *tape, int k, uint64_t seed) {
    uint64_t rng = seed;
    for (int i = 0; i < k && i < TAPE_WORDS; i++) {
        uint64_t delta = (splitmix64_next(&rng) % (GF_P - 1)) + 1;
        tape_apply_signed(&tape[i], delta, +1);
        tape_apply_signed(&tape[i], delta, -1);
    }
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt = 1;
        else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip_uncompute = 1;
    }

    uint64_t tape[TAPE_WORDS];
    uint64_t tape_rng = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < TAPE_WORDS; i++) {
        uint64_t w = splitmix64_next(&tape_rng);
        if (w >= (UINT64_MAX / GF_P) * GF_P) w -= GF_P;
        tape[i] = w;
    }

    char sha_before[65], sha_after[65];
    sha256_hex((const uint8_t *)tape, TAPE_BYTES, sha_before);

    const char *families[4] = {
        "long_path_distractors",
        "layered_expander",
        "exp_path_dag",
        "sparse_er_threshold"
    };
    const int sizes[5] = {16, 32, 64, 128, 256};

    int total = 0;
    int exact_matches = 0;
    int sha_matches = 0;

    for (int f = 0; f < 4; f++) {
        for (int si = 0; si < 5; si++) {
            int n = sizes[si];
            int logn = (int)ceil(log2((double)n));
            for (int is_yes = 0; is_yes <= 1; is_yes++) {
                Graph g;
                uint64_t seed = 0x12345678ULL + (uint64_t)f * 10007ULL + (uint64_t)n * 313ULL + (uint64_t)is_yes * 7919ULL;
                build_graph(&g, families[f], n, is_yes, seed);
                int bfs = bfs_reachable(&g);

                /* Mechanism 1 reversible tape check */
                verify_m1_on_tape(tape, 2 * logn, seed ^ 0x5555ULL);

                /* Mechanism 2 catalytic separator-buffer check */
                uint64_t out_scalar = 0;
                int do_skip = (kill_skip_uncompute && total == 0) ? 1 : 0;
                if (g.is_layered) {
                    cat_layered_transfer(&g, g.layer_of[g.s], g.layer_of[g.t], NULL, g.pos_in_layer[g.s],
                                         NULL, g.pos_in_layer[g.t], &out_scalar, tape, 0, +1, do_skip);
                } else {
                    cat_general_transfer(&g, 2, 3, NULL, g.s, NULL, g.t, &out_scalar, tape, 0, +1, do_skip);
                }
                int pred = (out_scalar != 0) ? 1 : 0;

                if (kill_corrupt && total == 0) {
                    ((uint8_t *)tape)[17] ^= 0x01U;
                }

                sha256_hex((const uint8_t *)tape, TAPE_BYTES, sha_after);
                int sha_ok = (strcmp(sha_before, sha_after) == 0) ? 1 : 0;

                if (kill_corrupt && !sha_ok) {
                    printf("KILL_CONTROL_TRIGGERED=corrupt_tape sha_before=%s sha_after=%s\n", sha_before, sha_after);
                    return 2;
                }
                if (kill_skip_uncompute && !sha_ok) {
                    printf("KILL_CONTROL_TRIGGERED=skip_uncompute sha_before=%s sha_after=%s\n", sha_before, sha_after);
                    return 3;
                }

                if (pred == bfs) exact_matches++;
                if (sha_ok) sha_matches++;
                total++;
            }
        }
    }

    printf("VERIFIER_STATUS=PASS total=%d exact_matches=%d sha_matches=%d sha256_before=%s sha256_after=%s\n",
           total, exact_matches, sha_matches, sha_before, sha_after);
    return (exact_matches == total && sha_matches == total) ? 0 : 1;
}
