/*
 * v18_native_scale_bench.c - Real-Memory-Scale 64-Bit Native Linux C Benchmark for V18 Live Catalyst.
 *
 * Loads a real trained 2.14 MB UCI handwritten-digits quantized MLP (64 -> 1024 -> 1024 -> 10,
 * W2 = 2.00 MB = 262,144 uint64_t live weight registers, 360 held-out real test images) with
 * ZERO backup copy during STCONN execution, and benchmarks deterministic CRT-Cook-Pyne (B2)
 * borrowing up to 2.00 MB of live unzeroed neural weights against ALL equal-clean-RAM baselines:
 *   1. Hyper-optimized k-Block Savitch (uses full S_clean = 1 KB / 4 KB / 8 KB)
 *   2. Exact S_clean-bounded Cached DFS (forward edge order)
 *   3. Exact S_clean-bounded Cached DFS (reverse edge order)
 *   4. Restarting Monte Carlo Random Walks (O(log n) clean RAM)
 *   5. Unconstrained Oracle BFS (REFERENCE ONLY - flagged EXCEEDS_CLEAN_CAP)
 *
 * Also executes live integer MLP inference on all 360 held-out handwritten digits BEFORE,
 * AFTER normal catalytic run (0 SHA-256 diff, 0 logit drift), and AFTER omit-uncompute kill
 * (SHA-256 mismatch + live accuracy collapse from ~97% to ~10%).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const uint32_t PM44_C[8] = { 17U, 19U, 29U, 57U, 105U, 149U, 165U, 219U };

/* Self-contained FIPS 180-4 SHA-256 */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  data[64];
    uint32_t datalen;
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

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }

static void sha256_transform(Sha256Ctx *ctx, const uint8_t blk[64]) {
    uint32_t m[64];
    for (uint32_t i = 0U; i < 16U; i++) {
        m[i] = ((uint32_t)blk[4U * i] << 24) | ((uint32_t)blk[4U * i + 1U] << 16) |
               ((uint32_t)blk[4U * i + 2U] << 8) | (uint32_t)blk[4U * i + 3U];
    }
    for (uint32_t i = 16U; i < 64U; i++) {
        uint32_t s0 = rotr32(m[i - 15U], 7U) ^ rotr32(m[i - 15U], 18U) ^ (m[i - 15U] >> 3);
        uint32_t s1 = rotr32(m[i - 2U], 17U) ^ rotr32(m[i - 2U], 19U) ^ (m[i - 2U] >> 10);
        m[i] = m[i - 16U] + s0 + m[i - 7U] + s1;
    }
    uint32_t a=ctx->state[0], b=ctx->state[1], c=ctx->state[2], d=ctx->state[3];
    uint32_t e=ctx->state[4], f=ctx->state[5], g=ctx->state[6], h=ctx->state[7];
    for (uint32_t i = 0U; i < 64U; i++) {
        uint32_t S1 = rotr32(e, 6U) ^ rotr32(e, 11U) ^ rotr32(e, 25U);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr32(a, 2U) ^ rotr32(a, 13U) ^ rotr32(a, 22U);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_bytes(const uint8_t *buf, size_t len, uint8_t out[32]) {
    Sha256Ctx ctx;
    ctx.datalen = 0U; ctx.bitlen = 0ULL;
    ctx.state[0] = 0x6a09e667U; ctx.state[1] = 0xbb67ae85U;
    ctx.state[2] = 0x3c6ef372U; ctx.state[3] = 0xa54ff53aU;
    ctx.state[4] = 0x510e527fU; ctx.state[5] = 0x9b05688cU;
    ctx.state[6] = 0x1f83d9abU; ctx.state[7] = 0x5be0cd19U;
    for (size_t i = 0; i < len; i++) {
        ctx.data[ctx.datalen++] = buf[i];
        if (ctx.datalen == 64U) {
            sha256_transform(&ctx, ctx.data);
            ctx.bitlen += 512ULL;
            ctx.datalen = 0U;
        }
    }
    uint32_t i = ctx.datalen;
    ctx.bitlen += (uint64_t)ctx.datalen * 8ULL;
    ctx.data[i++] = 0x80U;
    if (i > 56U) {
        while (i < 64U) ctx.data[i++] = 0U;
        sha256_transform(&ctx, ctx.data);
        i = 0U;
    }
    while (i < 56U) ctx.data[i++] = 0U;
    for (int j = 7; j >= 0; j--) ctx.data[56U + (uint32_t)(7 - j)] = (uint8_t)((ctx.bitlen >> (j * 8)) & 0xFFU);
    sha256_transform(&ctx, ctx.data);
    for (uint32_t k = 0U; k < 8U; k++) {
        out[4U * k]     = (uint8_t)((ctx.state[k] >> 24) & 0xFFU);
        out[4U * k + 1U] = (uint8_t)((ctx.state[k] >> 16) & 0xFFU);
        out[4U * k + 2U] = (uint8_t)((ctx.state[k] >> 8) & 0xFFU);
        out[4U * k + 3U] = (uint8_t)(ctx.state[k] & 0xFFU);
    }
}

static void sha_to_hex(const uint8_t s[32], char hex[65]) {
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { hex[2 * i] = hx[s[i] >> 4]; hex[2 * i + 1] = hx[s[i] & 0xF]; }
    hex[64] = '\0';
}

/* Pseudo-Mersenne 44-bit catalytic primitives (zero 64-bit division!) */
static inline uint64_t pm44_mod(uint64_t val, uint32_t c) {
    const uint64_t mask = (1ULL << 44) - 1ULL;
    const uint64_t q = (1ULL << 44) - (uint64_t)c;
    uint64_t t = (val & mask) + (val >> 44) * (uint64_t)c;
    if (t >= q) t -= q;
    if (t >= q) t -= q;
    return t;
}
static inline uint64_t pm44_limit(uint32_t c) { return ((1ULL << 44) - (uint64_t)c) * (1ULL << 20); }
static inline uint32_t pm44_unique_bad_shift(uint64_t tau, uint32_t c, uint64_t q_max, uint32_t n_reg) {
    uint64_t limit = pm44_limit(c);
    if (tau >= limit) return 0U;
    uint64_t gap = limit - tau, s = gap >> 44;
    if (s > (uint64_t)n_reg) return n_reg + 1U;
    uint64_t prod = s * q_max;
    while (prod < gap) { s++; prod += q_max; if (s > (uint64_t)n_reg) return n_reg + 1U; }
    if (s <= (uint64_t)n_reg && (tau + prod) >= limit) return (uint32_t)s;
    return n_reg + 1U;
}
static uint32_t find_valid_shift(const uint64_t *mem, uint32_t n_reg, uint32_t c, uint64_t q_max) {
    uint32_t lo = 0U, hi = n_reg + 1U;
    while (hi - lo > 1U) {
        uint32_t mid = lo + ((hi - lo) >> 1), cnt_l = 0U;
        for (uint32_t i = 0U; i < n_reg; i++) {
            uint32_t sb = pm44_unique_bad_shift(mem[i], c, q_max, n_reg);
            if (sb >= lo && sb < mid) cnt_l++;
        }
        if (cnt_l < (mid - lo)) hi = mid; else lo = mid;
    }
    return lo;
}
static inline void valid_add_mod(uint64_t *slot, uint64_t delta, uint32_t c) {
    const uint64_t q = (1ULL << 44) - (uint64_t)c;
    uint64_t v = *slot, rem = pm44_mod(v, c), nr = rem + delta;
    if (nr >= q) nr -= q;
    *slot = v - rem + nr;
}
static inline void valid_sub_mod(uint64_t *slot, uint64_t delta, uint32_t c) {
    const uint64_t q = (1ULL << 44) - (uint64_t)c;
    uint64_t v = *slot, rem = pm44_mod(v, c);
    uint64_t nr = (rem >= delta) ? (rem - delta) : (rem + q - delta);
    *slot = v - rem + nr;
}
static uint32_t required_primes(uint32_t D, uint32_t max_outdeg) {
    uint64_t delta = (uint64_t)max_outdeg + 1ULL, u_prev = 1ULL, u_curr = delta;
    uint32_t shift_bits = 0U;
    for (uint32_t k = 2U; k <= D; k++) {
        while (u_curr >= (1ULL << 48)) { u_curr = (u_curr >> 1) + 1ULL; u_prev = (u_prev >> 1) + 1ULL; shift_bits++; }
        uint64_t u_next = u_prev + delta * u_curr;
        u_prev = u_curr; u_curr = u_next;
    }
    uint32_t top_bits = 0U; uint64_t tmp = u_curr;
    while (tmp > 0ULL) { top_bits++; tmp >>= 1; }
    uint32_t r = 1U;
    while (r < 8U && (r * 43U) < (shift_bits + top_bits + 1U)) r++;
    return r;
}

typedef struct {
    uint32_t h1, h2, ntest;
    int16_t *W1, *W2, *W3;
    int32_t *b1, *b2, *b3;
    uint8_t *Xtest, *ytest;
} LiveMLP;

static int load_mlp(const char *path, LiveMLP *m) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, fp) != 4 || hdr[0] != 0x38314D56U) { fclose(fp); return 0; }
    m->h1 = hdr[1]; m->h2 = hdr[2]; m->ntest = hdr[3];
    m->W1 = (int16_t *)malloc((size_t)64U * m->h1 * sizeof(int16_t));
    m->b1 = (int32_t *)malloc((size_t)m->h1 * sizeof(int32_t));
    m->W2 = (int16_t *)malloc((size_t)m->h1 * m->h2 * sizeof(int16_t));
    m->b2 = (int32_t *)malloc((size_t)m->h2 * sizeof(int32_t));
    m->W3 = (int16_t *)malloc((size_t)m->h2 * 10U * sizeof(int16_t));
    m->b3 = (int32_t *)malloc(10U * sizeof(int32_t));
    m->Xtest = (uint8_t *)malloc((size_t)m->ntest * 64U);
    m->ytest = (uint8_t *)malloc((size_t)m->ntest);
    size_t ok = 1;
    ok &= (fread(m->W1, sizeof(int16_t), (size_t)64U * m->h1, fp) == (size_t)64U * m->h1);
    ok &= (fread(m->b1, sizeof(int32_t), m->h1, fp) == m->h1);
    ok &= (fread(m->W2, sizeof(int16_t), (size_t)m->h1 * m->h2, fp) == (size_t)m->h1 * m->h2);
    ok &= (fread(m->b2, sizeof(int32_t), m->h2, fp) == m->h2);
    ok &= (fread(m->W3, sizeof(int16_t), (size_t)m->h2 * 10U, fp) == (size_t)m->h2 * 10U);
    ok &= (fread(m->b3, sizeof(int32_t), 10U, fp) == 10U);
    ok &= (fread(m->Xtest, 1, (size_t)m->ntest * 64U, fp) == (size_t)m->ntest * 64U);
    ok &= (fread(m->ytest, 1, m->ntest, fp) == m->ntest);
    fclose(fp);
    return (int)ok;
}

static void hash_mlp_weights(const LiveMLP *m, uint8_t out_sha[32]) {
    uint8_t sub[96];
    sha256_bytes((const uint8_t *)m->W1, (size_t)64U * m->h1 * 2U, sub);
    sha256_bytes((const uint8_t *)m->W2, (size_t)m->h1 * m->h2 * 2U, sub + 32U);
    sha256_bytes((const uint8_t *)m->W3, (size_t)m->h2 * 10U * 2U, sub + 64U);
    sha256_bytes(sub, 96U, out_sha);
}

static uint32_t eval_mlp(const LiveMLP *m, int32_t *logits_out, uint8_t logits_sha[32]) {
    int32_t *h1 = (int32_t *)malloc(m->h1 * sizeof(int32_t));
    int32_t *h2 = (int32_t *)malloc(m->h2 * sizeof(int32_t));
    uint32_t correct = 0U;
    for (uint32_t s = 0U; s < m->ntest; s++) {
        const uint8_t *x = m->Xtest + (size_t)s * 64U;
        for (uint32_t j = 0U; j < m->h1; j++) {
            int64_t acc = (int64_t)m->b1[j];
            for (uint32_t i = 0U; i < 64U; i++) acc += (int64_t)(int32_t)x[i] * (int64_t)(int32_t)m->W1[i * m->h1 + j];
            int64_t v = acc >> 6;
            if (v < 0) v = 0;
            if (v > 1000000LL) v = 1000000LL;
            h1[j] = (int32_t)v;
        }
        for (uint32_t k = 0U; k < m->h2; k++) {
            int64_t acc = (int64_t)m->b2[k];
            for (uint32_t j = 0U; j < m->h1; j++) acc += (int64_t)h1[j] * (int64_t)(int32_t)m->W2[(size_t)j * m->h2 + k];
            int64_t v = acc >> 10;
            if (v < 0) v = 0;
            if (v > 1000000LL) v = 1000000LL;
            h2[k] = (int32_t)v;
        }
        int32_t best_v = -2147483647 - 1; uint32_t best_c = 0U;
        for (uint32_t c = 0U; c < 10U; c++) {
            int64_t acc = (int64_t)m->b3[c];
            for (uint32_t k = 0U; k < m->h2; k++) acc += (int64_t)h2[k] * (int64_t)(int32_t)m->W3[k * 10U + c];
            int64_t sft = acc >> 10;
            if (sft > 1000000000LL) sft = 1000000000LL;
            if (sft < -1000000000LL) sft = -1000000000LL;
            int32_t lv = (int32_t)sft;
            logits_out[s * 10U + c] = lv;
            if (lv > best_v) { best_v = lv; best_c = c; }
        }
        if (best_c == (uint32_t)m->ytest[s]) correct++;
    }
    sha256_bytes((const uint8_t *)logits_out, (size_t)m->ntest * 10U * 4U, logits_sha);
    free(h1); free(h2);
    return correct;
}

typedef struct { uint32_t n, m, s, t, D; uint32_t *row_ptr, *col_idx; } Graph;

static Graph build_scale_graph(uint32_t n, uint32_t D, int reachable, uint64_t seed) {
    Graph g; g.n = n; g.D = D;
    uint32_t *out0 = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *out1 = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *has1 = (uint32_t *)calloc(n, sizeof(uint32_t));
    uint32_t *perm = (uint32_t *)malloc(n * sizeof(uint32_t));
    for (uint32_t i = 0; i < n; i++) { out0[i] = UINT32_MAX; out1[i] = UINT32_MAX; perm[i] = i; }
    uint64_t st = seed;
    #define RN() (st = st * 6364136223846793005ULL + 1442695040888963407ULL)
    for (uint32_t i = n - 1U; i > 0U; i--) {
        uint32_t j = (uint32_t)((RN() >> 16) % (i + 1U));
        uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    uint32_t true_len = D - 2U;
    uint32_t dec_base = 1U + true_len;
    uint32_t avail = n - 1U - dec_base;
    uint32_t L_dec = D - 2U;
    uint32_t W_dec = avail / L_dec;
    out0[0] = 1U; out1[0] = dec_base; has1[0] = 1U;
    for (uint32_t k = 0; k < true_len; k++) {
        uint32_t u = 1U + k;
        out0[u] = dec_base + (k % (L_dec - 2U)) * W_dec + (uint32_t)((RN() >> 32) % W_dec);
        if (k + 1U < true_len) { out1[u] = u + 1U; has1[u] = 1U; }
        else if (reachable) { out1[u] = n - 1U; has1[u] = 1U; }
        else { out1[u] = dec_base + (uint32_t)((RN() >> 32) % W_dec); has1[u] = 1U; }
    }
    for (uint32_t l = 0; l < L_dec; l++) {
        for (uint32_t w = 0; w < W_dec; w++) {
            uint32_t u = dec_base + l * W_dec + w;
            uint32_t nl = (l + 1U < L_dec) ? (l + 1U) : 0U;
            uint32_t w1 = (w + 1U + (uint32_t)((RN() >> 32) % (W_dec - 1U))) % W_dec;
            uint32_t w2 = (w1 + 1U + (uint32_t)((RN() >> 32) % (W_dec - 2U))) % W_dec;
            out0[u] = dec_base + nl * W_dec + w1;
            out1[u] = dec_base + nl * W_dec + w2;
            has1[u] = 1U;
        }
    }
    for (uint32_t lu = 0; lu < n; lu++) {
        if (has1[lu] && ((RN() >> 63) & 1ULL)) { uint32_t tmp = out0[lu]; out0[lu] = out1[lu]; out1[lu] = tmp; }
    }
    g.s = perm[0]; g.t = perm[n - 1U];
    uint32_t *deg = (uint32_t *)calloc(n, sizeof(uint32_t));
    uint32_t m = 0U;
    for (uint32_t lu = 0; lu < n; lu++) {
        if (out0[lu] != UINT32_MAX) { deg[perm[lu]]++; m++; }
        if (has1[lu] && out1[lu] != UINT32_MAX) { deg[perm[lu]]++; m++; }
    }
    g.m = m;
    g.row_ptr = (uint32_t *)malloc((n + 1U) * sizeof(uint32_t));
    g.col_idx = (uint32_t *)malloc(m * sizeof(uint32_t));
    g.row_ptr[0] = 0U;
    for (uint32_t u = 0; u < n; u++) g.row_ptr[u + 1U] = g.row_ptr[u] + deg[u];
    for (uint32_t lu = 0; lu < n; lu++) {
        uint32_t pu = perm[lu], pos = g.row_ptr[pu];
        if (out0[lu] != UINT32_MAX) g.col_idx[pos++] = perm[out0[lu]];
        if (has1[lu] && out1[lu] != UINT32_MAX) g.col_idx[pos++] = perm[out1[lu]];
    }
    free(out0); free(out1); free(has1); free(perm); free(deg);
    #undef RN
    return g;
}

static int oracle_bfs(const Graph *g, uint64_t *ops_out) {
    uint32_t *dist = (uint32_t *)malloc(g->n * sizeof(uint32_t));
    uint32_t *q = (uint32_t *)malloc(g->n * sizeof(uint32_t));
    for (uint32_t i = 0; i < g->n; i++) dist[i] = UINT32_MAX;
    uint32_t hd = 0, tl = 0; dist[g->s] = 0; q[tl++] = g->s;
    uint64_t ops = 0ULL;
    while (hd < tl) {
        uint32_t u = q[hd++];
        if (u == g->t) { free(dist); free(q); *ops_out = ops; return 1; }
        if (dist[u] >= g->D) continue;
        for (uint32_t e = g->row_ptr[u]; e < g->row_ptr[u + 1U]; e++) {
            ops++; uint32_t v = g->col_idx[e];
            if (dist[v] == UINT32_MAX) { dist[v] = dist[u] + 1U; q[tl++] = v; }
        }
    }
    free(dist); free(q); *ops_out = ops; return 0;
}

static int crt_cook_pyne(const Graph *g, uint64_t *live_mem, uint32_t num_primes, int omit_uncomp, uint64_t *ops_out) {
    uint32_t n = g->n, n_reg = 2U * n;
    uint64_t q_max = (1ULL << 44) - (uint64_t)PM44_C[0];
    uint64_t ops = 0ULL; int reachable = 0;
    for (uint32_t pi = 0U; pi < num_primes; pi++) {
        uint32_t c = PM44_C[pi];
        uint32_t s_star = find_valid_shift(live_mem, n_reg, c, q_max);
        uint64_t beta = (uint64_t)s_star * q_max;
        for (uint32_t i = 0U; i < n_reg; i++) live_mem[i] += beta;
        uint64_t val[2] = {0ULL, 0ULL};
        uint32_t final_sigma = g->D & 1U;
        for (uint32_t b = 0U; b < 2U; b++) {
            if (b) valid_add_mod(&live_mem[g->s], 1ULL, c);
            uint32_t sigma = 0U;
            for (uint32_t step = 0U; step < g->D; step++) {
                uint32_t nxt = 1U - sigma;
                uint64_t *src = live_mem + (size_t)sigma * n;
                uint64_t *dst = live_mem + (size_t)nxt * n;
                for (uint32_t u = 0U; u < n; u++) {
                    uint64_t uval = pm44_mod(src[u], c);
                    valid_add_mod(&dst[u], uval, c); ops++;
                    for (uint32_t e = g->row_ptr[u]; e < g->row_ptr[u + 1U]; e++) {
                        valid_add_mod(&dst[g->col_idx[e]], uval, c); ops++;
                    }
                }
                sigma = nxt;
            }
            val[b] = pm44_mod(live_mem[(size_t)final_sigma * n + g->t], c);
            if (!(omit_uncomp && b == 1U && pi + 1U == num_primes)) {
                for (uint32_t step = 0U; step < g->D; step++) {
                    uint32_t nxt = sigma; sigma = 1U - sigma;
                    uint64_t *src = live_mem + (size_t)sigma * n;
                    uint64_t *dst = live_mem + (size_t)nxt * n;
                    for (uint32_t u = n; u-- > 0U; ) {
                        uint64_t uval = pm44_mod(src[u], c);
                        for (uint32_t e = g->row_ptr[u + 1U]; e-- > g->row_ptr[u]; ) {
                            valid_sub_mod(&dst[g->col_idx[e]], uval, c); ops++;
                        }
                        valid_sub_mod(&dst[u], uval, c); ops++;
                    }
                }
                if (b) valid_sub_mod(&live_mem[g->s], 1ULL, c);
            }
        }
        if (val[1] != val[0]) reachable = 1;
        if (!(omit_uncomp && pi + 1U == num_primes)) {
            for (uint32_t i = 0U; i < n_reg; i++) live_mem[i] -= beta;
        }
    }
    *ops_out = ops;
    return reachable;
}

static void bsav_base(
    const Graph *g, uint32_t B, uint32_t d,
    uint32_t src_blk, const uint64_t *src_bits, uint32_t single_s,
    uint32_t dst_blk, uint64_t *dst_bits, uint32_t single_t,
    int *found_t, uint64_t cap, uint64_t *ops, int *capped
) {
    uint32_t u_lo = (single_s != UINT32_MAX) ? single_s : (src_blk * B);
    uint32_t u_hi = (single_s != UINT32_MAX) ? (single_s + 1U) : (u_lo + B);
    if (u_hi > g->n) u_hi = g->n;
    uint32_t v_lo = (single_t != UINT32_MAX) ? single_t : (dst_blk * B);
    uint32_t v_hi = (single_t != UINT32_MAX) ? (single_t + 1U) : (v_lo + B);
    if (v_hi > g->n) v_hi = g->n;
    for (uint32_t u = u_lo; u < u_hi; u++) {
        if (*ops >= cap) { *capped = 1; return; }
        if (single_s == UINT32_MAX) {
            uint32_t idx = u - u_lo;
            if (!((src_bits[idx >> 6] >> (idx & 63U)) & 1ULL)) continue;
        }
        if (d == 1U) {
            if (u >= v_lo && u < v_hi) {
                if (single_t != UINT32_MAX) { *found_t = 1; return; }
                uint32_t vi = u - v_lo; dst_bits[vi >> 6] |= (1ULL << (vi & 63U));
            }
            for (uint32_t e = g->row_ptr[u]; e < g->row_ptr[u + 1U]; e++) {
                (*ops)++;
                uint32_t v = g->col_idx[e];
                if (v >= v_lo && v < v_hi) {
                    if (single_t != UINT32_MAX) { *found_t = 1; return; }
                    uint32_t vi = v - v_lo; dst_bits[vi >> 6] |= (1ULL << (vi & 63U));
                }
            }
        } else {
            if (u >= v_lo && u < v_hi) {
                if (single_t != UINT32_MAX) { *found_t = 1; return; }
                uint32_t vi = u - v_lo; dst_bits[vi >> 6] |= (1ULL << (vi & 63U));
            }
            for (uint32_t e1 = g->row_ptr[u]; e1 < g->row_ptr[u + 1U]; e1++) {
                (*ops)++;
                uint32_t w = g->col_idx[e1];
                if (w >= v_lo && w < v_hi) {
                    if (single_t != UINT32_MAX) { *found_t = 1; return; }
                    uint32_t vi = w - v_lo; dst_bits[vi >> 6] |= (1ULL << (vi & 63U));
                }
                for (uint32_t e2 = g->row_ptr[w]; e2 < g->row_ptr[w + 1U]; e2++) {
                    (*ops)++;
                    uint32_t v = g->col_idx[e2];
                    if (v >= v_lo && v < v_hi) {
                        if (single_t != UINT32_MAX) { *found_t = 1; return; }
                        uint32_t vi = v - v_lo; dst_bits[vi >> 6] |= (1ULL << (vi & 63U));
                    }
                }
            }
        }
    }
}

static void bsav_rec(
    const Graph *g, uint32_t B, uint32_t K, uint32_t d,
    uint32_t src_blk, const uint64_t *src_bits, uint32_t single_s,
    uint32_t dst_blk, uint64_t *dst_bits, uint32_t single_t,
    int *found_t, uint64_t *pool, uint32_t words, uint64_t cap, uint64_t *ops, int *capped
) {
    if (*found_t || *capped) return;
    if (d <= 2U) {
        bsav_base(g, B, d, src_blk, src_bits, single_s, dst_blk, dst_bits, single_t, found_t, cap, ops, capped);
        return;
    }
    uint32_t d1 = d >> 1, d2 = d - d1;
    uint64_t *mid = pool, *next_pool = pool + words;
    for (uint32_t mb = 0U; mb < K; mb++) {
        memset(mid, 0, words * sizeof(uint64_t));
        int dummy = 0;
        bsav_rec(g, B, K, d1, src_blk, src_bits, single_s, mb, mid, UINT32_MAX, &dummy, next_pool, words, cap, ops, capped);
        if (*capped) return;
        uint64_t any = 0ULL;
        for (uint32_t w = 0; w < words; w++) any |= mid[w];
        if (!any) continue;
        bsav_rec(g, B, K, d2, mb, mid, UINT32_MAX, dst_blk, dst_bits, single_t, found_t, next_pool, words, cap, ops, capped);
        if (*found_t || *capped) return;
    }
}

static int run_opt_block_savitch(const Graph *g, uint32_t clean_bytes, uint64_t cap, uint64_t *ops_out, int *capped_out, uint32_t *K_out) {
    uint32_t slots = 0U, tmp = g->D;
    while (tmp > 2U) { slots++; tmp = (tmp + 1U) >> 1; }
    if (slots == 0U) slots = 1U;
    uint32_t bitset_bytes = (clean_bytes > 32U) ? (clean_bytes - 32U) : 32U;
    uint32_t words = (bitset_bytes / slots) / 8U;
    if (words < 1U) words = 1U;
    uint32_t B = words * 64U, K = (g->n + B - 1U) / B;
    uint64_t *pool = (uint64_t *)calloc((size_t)slots * words, sizeof(uint64_t));
    int found_t = 0, capped = 0; uint64_t ops = 0ULL;
    bsav_rec(g, B, K, g->D, 0U, NULL, g->s, 0U, NULL, g->t, &found_t, pool, words, cap, &ops, &capped);
    free(pool);
    *ops_out = ops; *capped_out = capped; *K_out = K;
    return found_t;
}

static int cached_dfs_dir(const Graph *g, uint32_t clean_bytes, int rev, uint64_t cap, uint64_t *ops_out, int *capped_out) {
    uint32_t stk_bytes = (g->D + 2U) * 8U;
    uint32_t cache_slots = (clean_bytes > stk_bytes + 16U) ? ((clean_bytes - stk_bytes) / 4U) : 4U;
    uint32_t *cache = (uint32_t *)calloc(cache_slots, sizeof(uint32_t));
    uint32_t *stk_u = (uint32_t *)malloc((g->D + 2U) * sizeof(uint32_t));
    uint32_t *stk_i = (uint32_t *)malloc((g->D + 2U) * sizeof(uint32_t));
    uint32_t sp = 1U; uint64_t ops = 0ULL; *capped_out = 0;
    stk_u[0] = g->s; stk_i[0] = 0U;
    while (sp > 0U) {
        if (ops >= cap) { *capped_out = 1; break; }
        uint32_t u = stk_u[sp - 1U], idx = stk_i[sp - 1U];
        uint32_t deg = g->row_ptr[u + 1U] - g->row_ptr[u];
        uint32_t rem = g->D - (sp - 1U);
        if (idx < deg) {
            stk_i[sp - 1U] = idx + 1U; ops++;
            uint32_t e = rev ? (g->row_ptr[u + 1U] - 1U - idx) : (g->row_ptr[u] + idx);
            uint32_t v = g->col_idx[e];
            if (v == g->t) { free(cache); free(stk_u); free(stk_i); *ops_out = ops; return 1; }
            if (rem > 1U) {
                uint32_t v_rem = rem - 1U, h = (v * 2654435761U) % cache_slots, ent = cache[h];
                if ((ent >> 8) == v && (ent & 0xFFU) > v_rem) continue;
                stk_u[sp] = v; stk_i[sp] = 0U; sp++;
            }
        } else {
            uint32_t h = (u * 2654435761U) % cache_slots;
            cache[h] = (u << 8) | ((rem + 1U) & 0xFFU);
            sp--;
        }
    }
    free(cache); free(stk_u); free(stk_i); *ops_out = ops; return 0;
}

static int random_walk_mc(const Graph *g, uint64_t seed, uint64_t step_budget, uint64_t *ops_out) {
    uint64_t st = seed ^ 0xA5A5A5A55A5A5A5AULL;
    uint64_t ops = 0ULL;
    while (ops < step_budget) {
        uint32_t u = g->s;
        for (uint32_t d = 0U; d < g->D && ops < step_budget; d++) {
            uint32_t e0 = g->row_ptr[u], deg = g->row_ptr[u + 1U] - e0;
            if (deg == 0U) break;
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            uint32_t v = g->col_idx[e0 + (uint32_t)((st >> 32) % deg)];
            ops++;
            if (v == g->t) { *ops_out = ops; return 1; }
            u = v;
        }
    }
    *ops_out = ops;
    return 0;
}

static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <mlp_2mb.bin>\n", argv[0]); return 2; }
    LiveMLP mlp;
    if (!load_mlp(argv[1], &mlp)) { fprintf(stderr, "failed to load %s\n", argv[1]); return 2; }

    int32_t *logits0 = (int32_t *)malloc((size_t)mlp.ntest * 10U * sizeof(int32_t));
    int32_t *logits1 = (int32_t *)malloc((size_t)mlp.ntest * 10U * sizeof(int32_t));
    uint8_t wsha0[32], wsha1[32], lsha0[32], lsha1[32];
    char hex0[65], hex1[65];

    hash_mlp_weights(&mlp, wsha0);
    uint32_t acc0 = eval_mlp(&mlp, logits0, lsha0);
    sha_to_hex(wsha0, hex0);

    uint32_t tiers[3][4] = {
        /* n,       D, S_clean, cap_ops_M */
        {  16384U, 24U, 1024U, 300U }, /* 1 KB clean RAM (visited=2 KB), borrows 256 KB of live W2 */
        {  65536U, 24U, 4096U, 300U }, /* 4 KB clean RAM (visited=8 KB), borrows 1.00 MB of live W2 */
        { 131072U, 28U, 8192U, 300U }  /* 8 KB clean RAM (visited=16 KB), borrows 2.00 MB (100% of W2!) */
    };

    printf("{\"mlp\":{\"h1\":%u,\"h2\":%u,\"ntest\":%u,\"w2_bytes\":%zu,\"total_weight_bytes\":%zu,\"correct_before\":%u,\"weights_sha_before\":\"%s\"},\"tiers\":[",
           mlp.h1, mlp.h2, mlp.ntest, (size_t)mlp.h1 * mlp.h2 * 2U,
           ((size_t)64U * mlp.h1 + (size_t)mlp.h1 * mlp.h2 + (size_t)mlp.h2 * 10U) * 2U,
           acc0, hex0);

    int first_row = 1;
    for (int ti = 0; ti < 3; ti++) {
        uint32_t n = tiers[ti][0], D = tiers[ti][1], S = tiers[ti][2];
        uint64_t cap = (uint64_t)tiers[ti][3] * 1000000ULL;
        uint32_t np = required_primes(D, 2U);
        for (int reach = 1; reach >= 0; reach--) {
            Graph g = build_scale_graph(n, D, reach, 985000ULL + (uint64_t)ti * 10ULL + (uint64_t)reach);
            uint64_t ops_bfs = 0, ops_cat = 0, ops_bsav = 0, ops_dfsf = 0, ops_dfsr = 0, ops_rw = 0;
            int cap_bsav = 0, cap_dfsf = 0, cap_dfsr = 0;
            uint32_t K = 0;

            double t0 = now_ms(); int a_bfs = oracle_bfs(&g, &ops_bfs); double ms_bfs = now_ms() - t0;
            t0 = now_ms(); int a_cat = crt_cook_pyne(&g, (uint64_t *)(void *)mlp.W2, np, 0, &ops_cat); double ms_cat = now_ms() - t0;

            hash_mlp_weights(&mlp, wsha1);
            int w_restored = (memcmp(wsha0, wsha1, 32) == 0);
            uint32_t acc_after = eval_mlp(&mlp, logits1, lsha1);
            int l_exact = (memcmp(lsha0, lsha1, 32) == 0);

            t0 = now_ms(); int a_bsav = run_opt_block_savitch(&g, S, cap, &ops_bsav, &cap_bsav, &K); double ms_bsav = now_ms() - t0;
            t0 = now_ms(); int a_dfsf = cached_dfs_dir(&g, S, 0, cap, &ops_dfsf, &cap_dfsf); double ms_dfsf = now_ms() - t0;
            t0 = now_ms(); int a_dfsr = cached_dfs_dir(&g, S, 1, cap, &ops_dfsr, &cap_dfsr); double ms_dfsr = now_ms() - t0;
            t0 = now_ms(); int a_rw   = random_walk_mc(&g, 7777ULL + ti, 5000000ULL, &ops_rw); double ms_rw = now_ms() - t0;

            if (!first_row) printf(",");
            first_row = 0;
            printf("{\"n\":%u,\"D\":%u,\"S_clean\":%u,\"visited_bitset_bytes\":%u,\"borrowed_w2_bytes\":%u,\"num_primes\":%u,\"truth\":%d,"
                   "\"oracle_bfs\":{\"ans\":%d,\"ops\":%llu,\"ms\":%.3f,\"exceeds_clean_cap\":true},"
                   "\"crt_cook_pyne\":{\"ans\":%d,\"ops\":%llu,\"ms\":%.3f,\"weights_restored\":%s,\"mlp_correct_after\":%u,\"mlp_logits_exact\":%s},"
                   "\"opt_block_savitch\":{\"ans\":%d,\"ops\":%llu,\"ms\":%.3f,\"capped\":%s,\"K\":%u},"
                   "\"cached_dfs_fwd\":{\"ans\":%d,\"ops\":%llu,\"ms\":%.3f,\"capped\":%s},"
                   "\"cached_dfs_rev\":{\"ans\":%d,\"ops\":%llu,\"ms\":%.3f,\"capped\":%s},"
                   "\"random_walk\":{\"ans\":%d,\"ops\":%llu,\"ms\":%.3f}}",
                   n, D, S, n / 8U, 2U * n * 8U, np, a_bfs,
                   a_bfs, (unsigned long long)ops_bfs, ms_bfs,
                   a_cat, (unsigned long long)ops_cat, ms_cat, w_restored ? "true" : "false", acc_after, l_exact ? "true" : "false",
                   a_bsav, (unsigned long long)ops_bsav, ms_bsav, cap_bsav ? "true" : "false", K,
                   a_dfsf, (unsigned long long)ops_dfsf, ms_dfsf, cap_dfsf ? "true" : "false",
                   a_dfsr, (unsigned long long)ops_dfsr, ms_dfsr, cap_dfsr ? "true" : "false",
                   a_rw, (unsigned long long)ops_rw, ms_rw);
            free(g.row_ptr); free(g.col_idx);
        }
    }

    /* Final causal omit-uncompute kill on the full 2.00 MB live W2 tensor (n=131072, D=28) */
    Graph gkill = build_scale_graph(131072U, 28U, 1, 985999ULL);
    uint64_t ops_kill = 0ULL;
    (void)crt_cook_pyne(&gkill, (uint64_t *)(void *)mlp.W2, 2U, 1, &ops_kill);
    hash_mlp_weights(&mlp, wsha1);
    sha_to_hex(wsha1, hex1);
    int kill_w_restored = (memcmp(wsha0, wsha1, 32) == 0);
    uint32_t acc_kill = eval_mlp(&mlp, logits1, lsha1);
    uint32_t max_drift = 0U;
    for (uint32_t i = 0U; i < mlp.ntest * 10U; i++) {
        int32_t df = logits1[i] - logits0[i];
        uint32_t ad = (df < 0) ? (uint32_t)(-df) : (uint32_t)df;
        if (ad > max_drift) max_drift = ad;
    }
    printf("],\"omit_uncompute_kill\":{\"n\":131072,\"borrowed_w2_bytes\":2097152,\"weights_restored\":%s,\"weights_sha_after\":\"%s\",\"mlp_correct_before\":%u,\"mlp_correct_after_kill\":%u,\"max_logit_drift\":%u}}\n",
           kill_w_restored ? "true" : "false", hex1, acc0, acc_kill, max_drift);

    free(gkill.row_ptr); free(gkill.col_idx);
    free(logits0); free(logits1);
    free(mlp.W1); free(mlp.b1); free(mlp.W2); free(mlp.b2); free(mlp.W3); free(mlp.b3);
    free(mlp.Xtest); free(mlp.ytest);
    return 0;
}
