/*
 * Mechanism 1: Catalytic-Tape Directed Reachability (CL-Style Reversible
 * Matrix Powering & Compression) over GF(2^8) and Z_256 atop an opaque
 * 4,096-byte SplitMix64 catalytic tape with bit-exact FIPS 180-4 SHA-256
 * tape restoration verification.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TAPE_BYTES 4096
#define MAX_N 256
#define MAX_E 4096

/* ==================== SplitMix64 PRNG ==================== */
static uint64_t sm64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_catalytic_tape(uint8_t tape[TAPE_BYTES], uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = sm64_next(&st);
        for (int b = 0; b < 8; b++) {
            tape[i + b] = (uint8_t)((v >> (8 * b)) & 0xFFU);
        }
    }
}

/* ==================== FIPS 180-4 SHA-256 ==================== */
typedef struct {
    uint32_t h[8];
    uint64_t total_len;
    uint8_t buf[64];
    size_t buf_len;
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

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_compress(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[4 * i] << 24) |
               ((uint32_t)block[4 * i + 1] << 16) |
               ((uint32_t)block[4 * i + 2] << 8) |
               ((uint32_t)block[4 * i + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->h[0], b = ctx->h[1], c = ctx->h[2], d = ctx->h[3];
    uint32_t e = ctx->h[4], f = ctx->h[5], g = ctx->h[6], h = ctx->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->h[0] += a; ctx->h[1] += b; ctx->h[2] += c; ctx->h[3] += d;
    ctx->h[4] += e; ctx->h[5] += f; ctx->h[6] += g; ctx->h[7] += h;
}

static void sha256_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    Sha256Ctx ctx;
    ctx.h[0] = 0x6a09e667U; ctx.h[1] = 0xbb67ae85U;
    ctx.h[2] = 0x3c6ef372U; ctx.h[3] = 0xa54ff53aU;
    ctx.h[4] = 0x510e527fU; ctx.h[5] = 0x9b05688cU;
    ctx.h[6] = 0x1f83d9abU; ctx.h[7] = 0x5be0cd19U;
    ctx.total_len = (uint64_t)len;
    ctx.buf_len = 0;

    size_t pos = 0;
    while (pos + 64 <= len) {
        sha256_compress(&ctx, data + pos);
        pos += 64;
    }
    size_t rem = len - pos;
    if (rem > 0) {
        memcpy(ctx.buf, data + pos, rem);
    }
    ctx.buf[rem++] = 0x80U;
    if (rem > 56) {
        memset(ctx.buf + rem, 0, 64 - rem);
        sha256_compress(&ctx, ctx.buf);
        rem = 0;
    }
    memset(ctx.buf + rem, 0, 56 - rem);
    uint64_t bit_len = ctx.total_len * 8ULL;
    for (int i = 0; i < 8; i++) {
        ctx.buf[56 + i] = (uint8_t)((bit_len >> (56 - 8 * i)) & 0xFFU);
    }
    sha256_compress(&ctx, ctx.buf);

    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            out_hex[8 * i + j] = HEX[(ctx.h[i] >> (28 - 4 * j)) & 0xFU];
        }
    }
    out_hex[64] = '\0';
}

/* ==================== GF(2^8) Arithmetic (poly 0x11B) ==================== */
static uint8_t GF_MUL[256][256];

static void init_gf256(void) {
    for (int a = 0; a < 256; a++) {
        for (int b = 0; b < 256; b++) {
            uint8_t p = 0;
            uint8_t aa = (uint8_t)a;
            uint8_t bb = (uint8_t)b;
            for (int bit = 0; bit < 8; bit++) {
                if (bb & 1U) p ^= aa;
                uint8_t hi = (uint8_t)(aa & 0x80U);
                aa = (uint8_t)(aa << 1);
                if (hi) aa ^= 0x1BU;
                bb >>= 1;
            }
            GF_MUL[a][b] = p;
        }
    }
}

/* ==================== Directed Graph Structure ==================== */
typedef struct {
    int n;
    int m;
    int s;
    int t;
    int u[MAX_E];
    int v[MAX_E];
    uint8_t diag_w[MAX_N];
    uint8_t edge_w[MAX_E];
} DiGraph;

static void add_edge_unique(DiGraph *g, uint8_t adj[MAX_N][MAX_N], int u, int v) {
    if (u == v || u < 0 || u >= g->n || v < 0 || v >= g->n) return;
    if (adj[u][v]) return;
    if (g->m >= MAX_E) return;
    adj[u][v] = 1;
    g->u[g->m] = u;
    g->v[g->m] = v;
    g->m++;
}

static int bfs_dist(const DiGraph *g, int src, int dst) {
    int dist[MAX_N];
    int q[MAX_N];
    for (int i = 0; i < g->n; i++) dist[i] = -1;
    int head = 0, tail = 0;
    dist[src] = 0;
    q[tail++] = src;
    while (head < tail) {
        int cur = q[head++];
        if (cur == dst) return dist[cur];
        for (int e = 0; e < g->m; e++) {
            if (g->u[e] == cur && dist[g->v[e]] == -1) {
                dist[g->v[e]] = dist[cur] + 1;
                q[tail++] = g->v[e];
            }
        }
    }
    return -1;
}

static void build_graph(DiGraph *g, int family, int n, int want_yes, uint64_t seed) {
    uint8_t adj[MAX_N][MAX_N];
    memset(adj, 0, sizeof(adj));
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
            add_edge_unique(g, adj, perm[i], perm[i + 1]);
        }
        /* Add backward distractor cycles without shortening s->t */
        for (int i = 3; i < n; i += 4) {
            int back = i - 3;
            if (!want_yes && i >= cut && back < cut) continue;
            add_edge_unique(g, adj, perm[i], perm[back]);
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
                    add_edge_unique(g, adj, perm[i], perm[nstart + off]);
                }
                int jstart = jump_lyr * width;
                int jend = jstart + width;
                if (jend > n) jend = n;
                int jcnt = jend - jstart;
                int joff = (int)(sm64_next(&st) % (uint64_t)jcnt);
                add_edge_unique(g, adj, perm[i], perm[jstart + joff]);
            }
            g->s = perm[0];
            g->t = perm[n - 1];
        } else {
            /* Two disjoint layered d=4 expanders */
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
                        add_edge_unique(g, adj, perm[base + i], perm[base + nstart + off]);
                    }
                }
            }
            g->s = perm[0];
            g->t = perm[half];
        }
    } else if (family == 2) {
        /* (c) exp_path_dag: layered DAG width 4, complete bipartite between layers */
        int width = 4;
        int layers = n / width;
        int cut_layer = layers / 2;
        for (int lyr = 0; lyr < layers - 1; lyr++) {
            if (!want_yes && lyr == cut_layer - 1) continue;
            for (int a = 0; a < width; a++) {
                for (int b = 0; b < width; b++) {
                    add_edge_unique(g, adj, perm[lyr * width + a],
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
                        add_edge_unique(g, adj, perm[i], perm[j]);
                    }
                }
            }
            /* Ensure a guaranteed nontrivial reachable pair */
            int best_s = perm[0], best_t = perm[n - 1], best_d = -1;
            for (int i = 0; i < n && best_d < 4; i++) {
                for (int j = n - 1; j >= 0; j--) {
                    if (i == j) continue;
                    int d = bfs_dist(g, perm[i], perm[j]);
                    if (d > best_d) {
                        best_d = d;
                        best_s = perm[i];
                        best_t = perm[j];
                    }
                    if (best_d >= 4) break;
                }
            }
            if (best_d < 1) {
                add_edge_unique(g, adj, perm[0], perm[1]);
                add_edge_unique(g, adj, perm[1], perm[n - 1]);
                best_s = perm[0];
                best_t = perm[n - 1];
            }
            g->s = best_s;
            g->t = best_t;
        } else {
            /* Two disjoint ER components near connectivity threshold */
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
                            add_edge_unique(g, adj, perm[base + i], perm[base + j]);
                        }
                    }
                }
            }
            g->s = perm[0];
            g->t = perm[half];
        }
    }
}

static void assign_weights(DiGraph *g, uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < g->n; i++) {
        g->diag_w[i] = (uint8_t)(1U + (sm64_next(&st) % 255U));
    }
    for (int e = 0; e < g->m; e++) {
        g->edge_w[e] = (uint8_t)(1U + (sm64_next(&st) % 255U));
    }
}

/* ==================== Catalytic CL Engine over GF(2^8) ==================== */
/*
 * Iterative phase-compressed reversible matrix-vector squaring on catalytic tape.
 * Computes R[dst] ^= M^(2^depth) * R[src] while restoring all scratch registers
 * bit-for-bit. Clean state consists solely of:
 *   - phase_stack: 2 * depth bits (2 bits per level)
 *   - cur_depth: ceil(log2(depth + 1)) bits
 *   - active (dst, src) reconstructed from phase_stack: 2 * ceil(log2(depth + 2)) bits
 *   - leaf loop index u / edge index: 2 * ceil(log2(n)) bits
 *   - scalar y0: 8 bits
 */
static uint64_t g_matvec_ops = 0;

static void base_matvec_gf256(uint8_t *tape, int n, const DiGraph *g,
                              int dst_reg, int src_reg) {
    uint8_t *dst = tape + dst_reg * n;
    const uint8_t *src = tape + src_reg * n;
    for (int i = 0; i < n; i++) {
        dst[i] ^= GF_MUL[g->diag_w[i]][src[i]];
    }
    for (int e = 0; e < g->m; e++) {
        dst[g->v[e]] ^= GF_MUL[g->edge_w[e]][src[g->u[e]]];
    }
    g_matvec_ops++;
}

static void cl_addmul_iterative_gf256(uint8_t *tape, int n, const DiGraph *g,
                                      int root_dst, int root_src, int max_depth) {
    uint32_t phase_stack = 0; /* 2 bits per level: bits [2*(lvl-1) .. 2*(lvl-1)+1] */
    int lvl = max_depth;

    while (1) {
        /* Reconstruct active (dst, src, tmp) from phase_stack in O(log log n) clean bits */
        int cur_dst = root_dst;
        int cur_src = root_src;
        for (int k = max_depth; k > lvl; k--) {
            uint32_t ph = (phase_stack >> (2 * (k - 1))) & 3U;
            int tmp = k + 1; /* deterministic catalytic register slot */
            if (ph == 0 || ph == 2) {
                cur_dst = tmp;
            } else {
                cur_src = tmp;
            }
        }

        if (lvl == 0) {
            base_matvec_gf256(tape, n, g, cur_dst, cur_src);
            /* Backtrack */
            while (lvl < max_depth) {
                lvl++;
                uint32_t shift = (uint32_t)(2 * (lvl - 1));
                uint32_t ph = (phase_stack >> shift) & 3U;
                if (ph < 3U) {
                    phase_stack = (phase_stack & ~(3U << shift)) | ((ph + 1U) << shift);
                    lvl--;
                    break;
                } else {
                    phase_stack &= ~(3U << shift);
                }
            }
            if (lvl == max_depth) {
                break;
            }
        } else {
            /* Descend to phase 0 of current level */
            uint32_t shift = (uint32_t)(2 * (lvl - 1));
            phase_stack &= ~(3U << shift);
            lvl--;
        }
    }
}

static int cl_stconn_gf256(uint8_t tape[TAPE_BYTES], DiGraph *g,
                           int max_depth, uint64_t weight_seed, int max_trials,
                           int *trials_used, uint64_t *ops_out) {
    int reached = 0;
    uint64_t ops_start = g_matvec_ops;
    *trials_used = 0;

    for (int tr = 0; tr < max_trials; tr++) {
        (*trials_used)++;
        assign_weights(g, weight_seed + (uint64_t)tr * 0x100000001b3ULL);

        /* Top-level reversible commutator on R[0] (src) and R[1] (dst) */
        uint8_t y0 = tape[1 * g->n + g->t];

        tape[0 * g->n + g->s] ^= 1U;
        cl_addmul_iterative_gf256(tape, g->n, g, 1, 0, max_depth);
        tape[0 * g->n + g->s] ^= 1U;
        cl_addmul_iterative_gf256(tape, g->n, g, 1, 0, max_depth);

        uint8_t val = (uint8_t)(tape[1 * g->n + g->t] ^ y0);

        /* Exact reversible uncomputation back to original tape */
        cl_addmul_iterative_gf256(tape, g->n, g, 1, 0, max_depth);
        tape[0 * g->n + g->s] ^= 1U;
        cl_addmul_iterative_gf256(tape, g->n, g, 1, 0, max_depth);
        tape[0 * g->n + g->s] ^= 1U;

        if (val != 0U) {
            reached = 1;
            break;
        }
    }
    *ops_out = g_matvec_ops - ops_start;
    return reached;
}

static int ceil_log2_int(int x) {
    int r = 0;
    int v = 1;
    while (v < x) {
        v <<= 1;
        r++;
    }
    return r;
}

static double now_ms(void) {
    return 1000.0 * (double)clock() / (double)CLOCKS_PER_SEC;
}

int main(void) {
    init_gf256();
    const uint64_t TAPE_SEED = 0x51a7c0de20261218ULL;
    uint8_t tape[TAPE_BYTES];
    fill_catalytic_tape(tape, TAPE_SEED);

    char sha_init[65];
    sha256_hex(tape, TAPE_BYTES, sha_init);

    const char *FAM_NAMES[4] = {
        "long_path_distractors",
        "layered_expander",
        "exp_path_dag",
        "sparse_er_threshold"
    };
    const int NS[5] = {16, 32, 64, 128, 256};

    int total_cases = 0;
    int exact_matches = 0;
    int sha_matches = 0;

    printf("{\n");
    printf("  \"pillar\": \"pillar1_catalytic_cl_stconn\",\n");
    printf("  \"field\": \"GF(2^8)\",\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"tape_seed\": \"0x%016llx\",\n", (unsigned long long)TAPE_SEED);
    printf("  \"sha256_initial\": \"%s\",\n", sha_init);
    printf("  \"results\": [\n");

    int first = 1;
    for (int f = 0; f < 4; f++) {
        for (int ni = 0; ni < 5; ni++) {
            int n = NS[ni];
            int d = ceil_log2_int(n);
            int s_savitch = d * d;
            /* Clean bits: phase_stack(2*d) + depth(ceil_log2(d+1)) + active_regs(2*ceil_log2(d+2)) + leaf_uv(2*d) + scalar_y0(8) */
            int s_clean_algo = 2 * d + ceil_log2_int(d + 1) + 2 * ceil_log2_int(d + 2) + 2 * d;
            int s_clean_total = s_clean_algo + 8;
            int s_cat_bytes = (d + 2) * n;

            for (int want_yes = 1; want_yes >= 0; want_yes--) {
                DiGraph g;
                uint64_t gseed = 0xC1000000ULL + (uint64_t)f * 10000ULL +
                                 (uint64_t)n * 10ULL + (uint64_t)want_yes;
                build_graph(&g, f, n, want_yes, gseed);
                int bfs_d = bfs_dist(&g, g.s, g.t);
                int bfs_yes = (bfs_d >= 0) ? 1 : 0;

                double t0 = now_ms();
                int trials = 0;
                uint64_t ops = 0;
                int cl_yes = cl_stconn_gf256(tape, &g, d, gseed ^ 0xA5A5A5A5ULL,
                                             2, &trials, &ops);
                double elapsed_ms = now_ms() - t0;

                char sha_after[65];
                sha256_hex(tape, TAPE_BYTES, sha_after);
                int sha_ok = (strcmp(sha_init, sha_after) == 0) ? 1 : 0;
                int match_ok = (cl_yes == bfs_yes) ? 1 : 0;

                total_cases++;
                if (match_ok) exact_matches++;
                if (sha_ok) sha_matches++;

                double ratio_total = (double)s_clean_total / (double)s_savitch;
                double ratio_algo = (double)s_clean_algo / (double)s_savitch;
                double time_blowup = (double)ops / (double)(d > 0 ? d : 1);

                if (!first) printf(",\n");
                first = 0;
                printf("    {\"family\": \"%s\", \"n\": %d, \"m\": %d, \"instance\": \"%s\", "
                       "\"s\": %d, \"t\": %d, \"bfs_dist\": %d, \"bfs_yes\": %d, \"cl_yes\": %d, "
                       "\"match\": %d, \"depth\": %d, \"s_savitch_bits\": %d, "
                       "\"s_clean_algo_bits\": %d, \"s_clean_total_bits\": %d, "
                       "\"clean_ratio_algo\": %.4f, \"clean_ratio_total\": %.4f, "
                       "\"s_cat_bytes\": %d, \"matvec_ops\": %llu, \"time_blowup_factor\": %.1f, "
                       "\"trials\": %d, \"wall_ms\": %.3f, \"sha256_ok\": %d}",
                       FAM_NAMES[f], n, g.m, want_yes ? "YES" : "NO",
                       g.s, g.t, bfs_d, bfs_yes, cl_yes, match_ok, d, s_savitch,
                       s_clean_algo, s_clean_total, ratio_algo, ratio_total,
                       s_cat_bytes, (unsigned long long)ops, time_blowup,
                       trials, elapsed_ms, sha_ok);
            }
        }
    }
    printf("\n  ],\n");
    printf("  \"summary\": {\"total_cases\": %d, \"exact_matches\": %d, \"sha256_matches\": %d}\n",
           total_cases, exact_matches, sha_matches);
    printf("}\n");

    return (exact_matches == total_cases && sha_matches == total_cases) ? 0 : 1;
}
