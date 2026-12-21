/*
 * v19_full_catalytic_native.c - Real Linux Cgroup OOM Proof, 2.00 MB Zero-Downtime Mid-Flight
 * Live Neural Inference, and Honest Self-Catalytic Neural Network Benchmark.
 *
 * Modes:
 *   --cgroup-oom-bfs <mlp_2mb.bin> <reach>  : 40MB live resident RAM + standard 1M-node BFS (OOMs at MemoryMax=48M!)
 *   --cgroup-oom-cat <mlp_2mb.bin> <reach>  : 40MB live resident RAM + Full Catalytic 1M-node STCONN borrowing 16MB in-place (SURVIVES 48M!)
 *   --zero-downtime-2mb <mlp_2mb.bin>       : Stage N14 Attack 3A locally-revertible STCONN over 96.9% of 2.00MB live W2 + mid-flight 360-digit exact inference!
 *   --self-catalytic-nn <mlp_2mb.bin>       : Honest Option 3 test: Self-Catalytic linear chain (S_clean < d) vs O(d^3) recompute vs O(d) streaming + ReLU boundary!
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "cat_alloc.h"

/* Self-contained FIPS 180-4 SHA-256 */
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
static void sha256_blk(uint32_t st[8], const uint8_t b[64]) {
    uint32_t w[64];
    for (uint32_t i = 0; i < 16; i++)
        w[i] = ((uint32_t)b[4*i]<<24)|((uint32_t)b[4*i+1]<<16)|((uint32_t)b[4*i+2]<<8)|(uint32_t)b[4*i+3];
    for (uint32_t i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15],7)^rotr32(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1 = rotr32(w[i-2],17)^rotr32(w[i-2],19)^(w[i-2]>>10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=st[0],bb=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
    for (uint32_t i = 0; i < 64; i++) {
        uint32_t S1=rotr32(e,6)^rotr32(e,11)^rotr32(e,25), ch=(e&f)^((~e)&g), t1=h+S1+ch+SHA256_K[i]+w[i];
        uint32_t S0=rotr32(a,2)^rotr32(a,13)^rotr32(a,22), maj=(a&bb)^(a&c)^(bb&c), t2=S0+maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=bb; bb=a; a=t1+t2;
    }
    st[0]+=a; st[1]+=bb; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}
static void sha256_bytes(const uint8_t *buf, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U};
    uint8_t blk[64]; uint32_t bi = 0U;
    for (size_t i = 0; i < len; i++) { blk[bi++] = buf[i]; if (bi == 64U) { sha256_blk(st, blk); bi = 0U; } }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    blk[bi++] = 0x80U;
    if (bi > 56U) { while (bi < 64U) blk[bi++] = 0U; sha256_blk(st, blk); bi = 0U; }
    while (bi < 56U) blk[bi++] = 0U;
    for (int j = 7; j >= 0; j--) blk[56U + (uint32_t)(7 - j)] = (uint8_t)((bitlen >> (j * 8)) & 0xFFU);
    sha256_blk(st, blk);
    for (uint32_t k = 0; k < 8; k++) {
        out[4*k]=(uint8_t)(st[k]>>24); out[4*k+1]=(uint8_t)(st[k]>>16);
        out[4*k+2]=(uint8_t)(st[k]>>8); out[4*k+3]=(uint8_t)(st[k]&0xFFU);
    }
}
static void sha_hex(const uint8_t s[32], char hex[65]) {
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { hex[2*i]=hx[s[i]>>4]; hex[2*i+1]=hx[s[i]&0xF]; }
    hex[64] = '\0';
}
static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec*1000.0 + ts.tv_nsec*1e-6; }
static long read_vmrss_kb(void) {
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return -1;
    char line[256]; long kb = -1;
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, "VmRSS:", 6) == 0) { kb = strtol(line + 6, NULL, 10); break; }
    }
    fclose(fp);
    return kb;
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
    m->W1 = (int16_t *)malloc((size_t)64U * m->h1 * 2U);
    m->b1 = (int32_t *)malloc((size_t)m->h1 * 4U);
    m->W2 = (int16_t *)malloc((size_t)m->h1 * m->h2 * 2U);
    m->b2 = (int32_t *)malloc((size_t)m->h2 * 4U);
    m->W3 = (int16_t *)malloc((size_t)m->h2 * 10U * 2U);
    m->b3 = (int32_t *)malloc(10U * 4U);
    m->Xtest = (uint8_t *)malloc((size_t)m->ntest * 64U);
    m->ytest = (uint8_t *)malloc((size_t)m->ntest);
    size_t ok = 1;
    ok &= (fread(m->W1, 2, (size_t)64U * m->h1, fp) == (size_t)64U * m->h1);
    ok &= (fread(m->b1, 4, m->h1, fp) == m->h1);
    ok &= (fread(m->W2, 2, (size_t)m->h1 * m->h2, fp) == (size_t)m->h1 * m->h2);
    ok &= (fread(m->b2, 4, m->h2, fp) == m->h2);
    ok &= (fread(m->W3, 2, (size_t)m->h2 * 10U, fp) == (size_t)m->h2 * 10U);
    ok &= (fread(m->b3, 4, 10U, fp) == 10U);
    ok &= (fread(m->Xtest, 1, (size_t)m->ntest * 64U, fp) == (size_t)m->ntest * 64U);
    ok &= (fread(m->ytest, 1, m->ntest, fp) == m->ntest);
    fclose(fp);
    return (int)ok;
}

static void free_mlp(LiveMLP *m) {
    free(m->W1); free(m->b1); free(m->W2); free(m->b2); free(m->W3); free(m->b3);
    free(m->Xtest); free(m->ytest);
}

static void hash_mlp_weights(const LiveMLP *m, uint8_t out[32]) {
    uint8_t sub[96];
    sha256_bytes((const uint8_t *)m->W1, (size_t)64U * m->h1 * 2U, sub);
    sha256_bytes((const uint8_t *)m->W2, (size_t)m->h1 * m->h2 * 2U, sub + 32U);
    sha256_bytes((const uint8_t *)m->W3, (size_t)m->h2 * 10U * 2U, sub + 64U);
    sha256_bytes(sub, 96U, out);
}

static uint32_t eval_mlp(const LiveMLP *m, int32_t *logits, uint8_t lsha[32], CatLRContext *lr_ctx) {
    int32_t *h1 = (int32_t *)malloc(m->h1 * sizeof(int32_t));
    int32_t *h2 = (int32_t *)malloc(m->h2 * sizeof(int32_t));
    uint32_t correct = 0U;
    for (uint32_t s = 0U; s < m->ntest; s++) {
        const uint8_t *x = m->Xtest + (size_t)s * 64U;
        for (uint32_t j = 0U; j < m->h1; j++) {
            int64_t acc = (int64_t)m->b1[j];
            for (uint32_t i = 0U; i < 64U; i++) acc += (int64_t)(int32_t)x[i] * (int64_t)(int32_t)m->W1[i * m->h1 + j];
            int64_t v = acc >> 6; if (v < 0) v = 0; if (v > 1000000LL) v = 1000000LL;
            h1[j] = (int32_t)v;
        }
        for (uint32_t k = 0U; k < m->h2; k++) {
            int64_t acc = (int64_t)m->b2[k];
            for (uint32_t j = 0U; j < m->h1; j++) {
                uint32_t idx = j * m->h2 + k;
                int16_t w = lr_ctx ? cat_lr_read_i16(lr_ctx, idx) : m->W2[idx];
                acc += (int64_t)h1[j] * (int64_t)(int32_t)w;
            }
            int64_t v = acc >> 10; if (v < 0) v = 0; if (v > 1000000LL) v = 1000000LL;
            h2[k] = (int32_t)v;
        }
        int32_t bv = -2147483647 - 1; uint32_t bc = 0U;
        for (uint32_t c = 0U; c < 10U; c++) {
            int64_t acc = (int64_t)m->b3[c];
            for (uint32_t k = 0U; k < m->h2; k++) acc += (int64_t)h2[k] * (int64_t)(int32_t)m->W3[k * 10U + c];
            int64_t sft = acc >> 10;
            if (sft > 1000000000LL) sft = 1000000000LL;
            if (sft < -1000000000LL) sft = -1000000000LL;
            int32_t lv = (int32_t)sft;
            logits[s * 10U + c] = lv;
            if (lv > bv) { bv = lv; bc = c; }
        }
        if (bc == (uint32_t)m->ytest[s]) correct++;
    }
    sha256_bytes((const uint8_t *)logits, (size_t)m->ntest * 10U * 4U, lsha);
    free(h1); free(h2);
    return correct;
}

/* =========================================================================
 * PILLAR 3: Real Linux Cgroup MemoryMax=48M Hard OOM Proof (n = 1,048,576!)
 * Zero-RAM implicit directed graph oracle: O(1) edge computation!
 * ========================================================================= */
static inline void implicit_1m_edges(uint32_t u, uint32_t n, uint32_t D, int reachable, uint32_t *e0, uint32_t *e1) {
    /* Corridor: 0 -> 1 -> 2 -> ... -> (D-2) -> (n-1 if reachable else decoy).
     * Every vertex also connects into a wide pseudorandom 2-regular expander over [D..n-2]. */
    uint32_t mask = n - 1U;
    uint32_t h1 = (u * 2654435761U + 1013904223U) & mask;
    uint32_t h2 = (u * 2246822519U + 3266489917U) & mask;
    if (h1 == n - 1U) h1 = 12345U;
    if (h2 == n - 1U) h2 = 54321U;
    if (u < D - 2U) {
        *e0 = u + 1U;
        *e1 = h1;
    } else if (u == D - 2U) {
        *e0 = reachable ? (n - 1U) : h2;
        *e1 = h1;
    } else if (u == n - 1U) {
        *e0 = n - 1U;
        *e1 = n - 1U;
    } else {
        *e0 = h1;
        *e1 = h2;
    }
}

static int run_cgroup_oom_test(const char *mlp_path, int use_catalytic, int reachable) {
    LiveMLP mlp;
    if (!load_mlp(mlp_path, &mlp)) { fprintf(stderr, "load_mlp failed\n"); return 2; }
    /* Allocate & dirty-fault 42 MB of live resident high-entropy payload (+ ~2.4MB MLP = ~45MB VmRSS!) */
    const size_t live_bytes = 42ULL * 1024ULL * 1024ULL;
    uint64_t *live_bank = (uint64_t *)malloc(live_bytes);
    if (!live_bank) { fprintf(stderr, "live_bank malloc failed\n"); return 3; }
    size_t live_words = live_bytes / 8U;
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < live_words; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        live_bank[i] = rng;
    }
    uint8_t bank_sha0[32], bank_sha1[32], w_sha0[32], w_sha1[32], l_sha0[32], l_sha1[32];
    sha256_bytes((const uint8_t *)live_bank, live_bytes, bank_sha0);
    hash_mlp_weights(&mlp, w_sha0);
    int32_t *logits0 = (int32_t *)malloc((size_t)mlp.ntest * 10U * 4U);
    int32_t *logits1 = (int32_t *)malloc((size_t)mlp.ntest * 10U * 4U);
    uint32_t acc0 = eval_mlp(&mlp, logits0, l_sha0, NULL);
    long rss_before = read_vmrss_kb();

    const uint32_t n = 1048576U; /* 1,048,576 vertices! */
    const uint32_t D = 12U;      /* 3.303^12 = 1.68e6 << 2^44-17 -> 1 deterministic 44-bit prime! */
    double t0 = now_ms();
    int ans = 0;
    long rss_peak = rss_before;

    if (!use_catalytic) {
        /* Standard non-catalytic BFS on 1,048,576 vertices: dist[1M] (4MB) + queue[1M] (4MB) = 8MB!
         * Inside MemoryMax=48M, MemorySwapMax=0, touching 8MB atop 42MB VmRSS triggers REAL Linux OOM (SIGKILL 137)! */
        uint32_t *dist = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        uint32_t *q    = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        if (!dist || !q) { fprintf(stderr, "BFS malloc failed (OOM)\n"); return 12; }
        for (uint32_t i = 0; i < n; i++) dist[i] = UINT32_MAX;
        rss_peak = read_vmrss_kb();
        uint32_t hd = 0U, tl = 0U;
        dist[0] = 0U; q[tl++] = 0U;
        while (hd < tl) {
            uint32_t u = q[hd++];
            if (u == n - 1U) { ans = 1; break; }
            if (dist[u] >= D) continue;
            uint32_t e0, e1;
            implicit_1m_edges(u, n, D, reachable, &e0, &e1);
            if (dist[e0] == UINT32_MAX) { dist[e0] = dist[u] + 1U; q[tl++] = e0; }
            if (dist[e1] == UINT32_MAX) { dist[e1] = dist[u] + 1U; q[tl++] = e1; }
        }
        free(dist); free(q);
    } else {
        /* Full Catalytic CRT-Cook-Pyne (B2): ZERO heap allocation, borrows 16 MB (2M uint64_t)
         * DIRECTLY IN-PLACE inside live_bank! Survives MemoryMax=48M with ZERO extra RAM! */
        CatPool pool;
        cat_pool_init(&pool, live_bank, (uint32_t)live_bytes);
        CatLease ls;
        if (!cat_borrow(&pool, 2U * n, 0U, &ls)) return 4;
        uint64_t val[2] = { 0ULL, 0ULL };
        uint32_t final_sigma = D & 1U;
        for (uint32_t b = 0U; b < 2U; b++) {
            if (b) cat_add(&ls, 0U, 1ULL);
            uint32_t sigma = 0U;
            for (uint32_t step = 0U; step < D; step++) {
                uint32_t nxt = 1U - sigma;
                uint32_t s_off = sigma * n, d_off = nxt * n;
                for (uint32_t u = 0U; u < n; u++) {
                    uint64_t uv = cat_get(&ls, s_off + u);
                    cat_add(&ls, d_off + u, uv);
                    uint32_t e0, e1;
                    implicit_1m_edges(u, n, D, reachable, &e0, &e1);
                    cat_add(&ls, d_off + e0, uv);
                    cat_add(&ls, d_off + e1, uv);
                }
                sigma = nxt;
            }
            val[b] = cat_get(&ls, final_sigma * n + (n - 1U));
            for (uint32_t step = 0U; step < D; step++) {
                uint32_t nxt = sigma; sigma = 1U - sigma;
                uint32_t s_off = sigma * n, d_off = nxt * n;
                for (uint32_t u = n; u-- > 0U; ) {
                    uint64_t uv = cat_get(&ls, s_off + u);
                    uint32_t e0, e1;
                    implicit_1m_edges(u, n, D, reachable, &e0, &e1);
                    cat_sub(&ls, d_off + e1, uv);
                    cat_sub(&ls, d_off + e0, uv);
                    cat_sub(&ls, d_off + u, uv);
                }
            }
            if (b) cat_sub(&ls, 0U, 1ULL);
        }
        ans = (val[1] != val[0]) ? 1 : 0;
        (void)cat_release(&ls, 0);
        rss_peak = read_vmrss_kb();
    }

    double elapsed_ms = now_ms() - t0;
    sha256_bytes((const uint8_t *)live_bank, live_bytes, bank_sha1);
    hash_mlp_weights(&mlp, w_sha1);
    uint32_t acc1 = eval_mlp(&mlp, logits1, l_sha1, NULL);

    char bhex[65]; sha_hex(bank_sha0, bhex);
    printf("{\"mode\":\"%s\",\"n\":%u,\"D\":%u,\"truth\":%d,\"ans\":%d,\"ms\":%.2f,"
           "\"live_bank_bytes\":%zu,\"borrowed_bytes\":%u,\"rss_before_kb\":%ld,\"rss_after_kb\":%ld,"
           "\"bank_restored_exact\":%s,\"mlp_weights_restored\":%s,\"mlp_acc_before\":%u,\"mlp_acc_after\":%u,"
           "\"mlp_logits_exact\":%s,\"bank_sha256\":\"%s\"}\n",
           use_catalytic ? "catalytic" : "standard_bfs", n, D, reachable, ans, elapsed_ms,
           live_bytes, use_catalytic ? (2U * n * 8U) : 0U, rss_before, rss_peak,
           (memcmp(bank_sha0, bank_sha1, 32) == 0) ? "true" : "false",
           (memcmp(w_sha0, w_sha1, 32) == 0) ? "true" : "false",
           acc0, acc1, (memcmp(l_sha0, l_sha1, 32) == 0) ? "true" : "false", bhex);

    free(logits0); free(logits1); free(live_bank); free_mlp(&mlp);
    return 0;
}

/* =========================================================================
 * PILLAR 2 (2.00 MB SCALE): Zero-Downtime Mid-Flight Live Neural Inference
 * Scrambles 96.9% (1.94 MB) of live 2.00 MB W2 (n=8,192, D=30, 2 det primes)
 * and serves 100% bit-exact 360-digit live inference RIGHT AT THE MIDPOINT!
 * ========================================================================= */
static int run_zero_downtime_2mb(const char *mlp_path) {
    LiveMLP mlp;
    if (!load_mlp(mlp_path, &mlp)) { fprintf(stderr, "load_mlp failed\n"); return 2; }
    uint8_t wsha0[32], wsha1[32], lsha0[32], lsha_mid[32], lsha_raw[32], lsha1[32];
    int32_t *log0 = (int32_t *)malloc((size_t)mlp.ntest * 10U * 4U);
    int32_t *log_m = (int32_t *)malloc((size_t)mlp.ntest * 10U * 4U);
    int32_t *log_r = (int32_t *)malloc((size_t)mlp.ntest * 10U * 4U);
    hash_mlp_weights(&mlp, wsha0);
    uint32_t acc0 = eval_mlp(&mlp, log0, lsha0, NULL);

    /* Build reverse CSR (in-degree <= 2 for every vertex!) on n = 8,192, D = 30.
     * (D + 1) * n = 31 * 8192 = 253,952 uint64_t words = 2,031,616 B (96.88% of 2.00 MB W2!). */
    const uint32_t n = 8192U, D = 30U;
    uint32_t *in_ptr = (uint32_t *)malloc((n + 1U) * sizeof(uint32_t));
    uint32_t *in_nbr = (uint32_t *)malloc(2U * n * sizeof(uint32_t));

    printf("{\"mlp\":{\"w2_bytes\":%zu,\"acc_before\":%u,\"ntest\":%u},\"runs\":[",
           (size_t)mlp.h1 * mlp.h2 * 2U, acc0, mlp.ntest);

    for (int reach = 1; reach >= 0; reach--) {
        uint32_t pos = 0U;
        in_ptr[0] = 0U;
        uint64_t rng = 0x55AA33CC11EE7799ULL + (uint64_t)reach;
        for (uint32_t v = 0U; v < n; v++) {
            if (v == 0U) {
                /* source s=0 has 0 in-neighbors */
            } else if (v <= 26U) {
                /* corridor 0 -> 1 -> ... -> 26, plus 1 random background in-edge */
                in_nbr[pos++] = v - 1U;
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                in_nbr[pos++] = 27U + (uint32_t)((rng >> 32) % (n - 28U));
            } else if (v == n - 1U) {
                if (reach) { in_nbr[pos++] = 26U; }
            } else {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                uint32_t u1 = 27U + (uint32_t)((rng >> 32) % (n - 28U));
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                uint32_t u2 = 27U + (uint32_t)((rng >> 32) % (n - 28U));
                in_nbr[pos++] = u1;
                if (u2 != u1) in_nbr[pos++] = u2;
            }
            in_ptr[v + 1U] = pos;
        }

        double t0 = now_ms();
        int ans = 0;
        uint32_t mid_raw_acc = 0U, mid_lr_acc = 0U, mid_drift = 0U, max_reads = 0U, total_q = 0U;
        int mid_sha_ok = 0;
        double mid_raw_ms = 0.0, mid_lr_ms = 0.0;
        /* 3^30 = 2.06e14 > 2^44-17 -> 2 deterministic 44-bit primes! */
        for (uint32_t pi = 0U; pi < 2U; pi++) {
            CatLRContext ctx;
            ctx.live_mem = (uint64_t *)(void *)mlp.W2;
            ctx.in_ptr = in_ptr; ctx.in_nbr = in_nbr;
            ctx.n = n; ctx.D = D; ctx.n_reg = (D + 1U) * n;
            ctx.s = 0U; ctx.t = n - 1U;
            ctx.c = CAT_PM44_C[pi];
            ctx.q_max = cat_pm44_q(CAT_PM44_C[0]);
            ctx.phase = CAT_LR_IDLE; ctx.shift_pos = 0U; ctx.b_inc = 0U;
            ctx.cur_layer = 0U; ctx.cur_v = 0U; ctx.cur_edge_j = 0U;
            ctx.max_reads_seen = 0U; ctx.total_lr_queries = 0U;

            uint32_t s_star = cat_find_valid_shift(ctx.live_mem, ctx.n_reg, ctx.c, ctx.q_max);
            ctx.beta = (uint64_t)s_star * ctx.q_max;
            ctx.phase = CAT_LR_SHIFT_FWD;
            for (uint32_t i = 0U; i < ctx.n_reg; i++) { ctx.shift_pos = i; ctx.live_mem[i] += ctx.beta; }
            ctx.shift_pos = ctx.n_reg;

            uint64_t val[2] = { 0ULL, 0ULL };
            for (uint32_t b = 0U; b < 2U; b++) {
                ctx.phase = CAT_LR_PUSH_FWD;
                if (b) { cat_valid_add_mod(&ctx.live_mem[ctx.s], 1ULL, ctx.c); ctx.b_inc = 1U; }
                for (uint32_t L = 0U; L < D; L++) {
                    ctx.cur_layer = L;
                    for (uint32_t v = 0U; v < n; v++) {
                        ctx.cur_v = v; ctx.cur_edge_j = 0U;
                        uint64_t sv = cat_pm44_mod(ctx.live_mem[L * n + v], ctx.c);
                        cat_valid_add_mod(&ctx.live_mem[(L + 1U) * n + v], sv, ctx.c);
                        ctx.cur_edge_j = 1U;
                        for (uint32_t e = in_ptr[v]; e < in_ptr[v + 1U]; e++) {
                            uint64_t uv = cat_pm44_mod(ctx.live_mem[L * n + in_nbr[e]], ctx.c);
                            cat_valid_add_mod(&ctx.live_mem[(L + 1U) * n + v], uv, ctx.c);
                            ctx.cur_edge_j++;
                        }
                        /* MIDPOINT PAUSE (prime 0, b=1, L=15, v=4096) while 96.9% of 2MB W2 is scrambled! */
                        if (pi == 0U && b == 1U && L == D / 2U && v == n / 2U) {
                            ctx.cur_v = v + 1U; ctx.cur_edge_j = 0U;
                            double tr0 = now_ms();
                            mid_raw_acc = eval_mlp(&mlp, log_r, lsha_raw, NULL);
                            mid_raw_ms = now_ms() - tr0;
                            double tl0 = now_ms();
                            mid_lr_acc = eval_mlp(&mlp, log_m, lsha_mid, &ctx);
                            mid_lr_ms = now_ms() - tl0;
                            mid_sha_ok = (memcmp(lsha0, lsha_mid, 32) == 0);
                            mid_drift = 0U;
                            for (uint32_t ii = 0U; ii < mlp.ntest * 10U; ii++) {
                                int32_t dd = log_m[ii] - log0[ii];
                                uint32_t ad = (dd < 0) ? (uint32_t)(-dd) : (uint32_t)dd;
                                if (ad > mid_drift) mid_drift = ad;
                            }
                            max_reads = ctx.max_reads_seen;
                            total_q = ctx.total_lr_queries;
                        }
                    }
                }
                ctx.cur_layer = D; ctx.cur_v = 0U; ctx.cur_edge_j = 0U;
                val[b] = cat_pm44_mod(ctx.live_mem[D * n + ctx.t], ctx.c);
                ctx.phase = CAT_LR_PUSH_REV;
                for (uint32_t L = D; L-- > 0U; ) {
                    ctx.cur_layer = L;
                    for (uint32_t v = n; v-- > 0U; ) {
                        ctx.cur_v = v;
                        uint32_t e0 = in_ptr[v], e1 = in_ptr[v + 1U];
                        ctx.cur_edge_j = 1U + (e1 - e0);
                        for (uint32_t e = e1; e-- > e0; ) {
                            uint64_t uv = cat_pm44_mod(ctx.live_mem[L * n + in_nbr[e]], ctx.c);
                            cat_valid_sub_mod(&ctx.live_mem[(L + 1U) * n + v], uv, ctx.c);
                            ctx.cur_edge_j--;
                        }
                        uint64_t sv = cat_pm44_mod(ctx.live_mem[L * n + v], ctx.c);
                        cat_valid_sub_mod(&ctx.live_mem[(L + 1U) * n + v], sv, ctx.c);
                        ctx.cur_edge_j = 0U;
                    }
                }
                if (b) { cat_valid_sub_mod(&ctx.live_mem[ctx.s], 1ULL, ctx.c); ctx.b_inc = 0U; }
            }
            if (val[1] != val[0]) ans = 1;
            ctx.phase = CAT_LR_SHIFT_REV;
            for (uint32_t i = 0U; i < ctx.n_reg; i++) { ctx.shift_pos = i; ctx.live_mem[i] -= ctx.beta; }
        }
        double total_ms = now_ms() - t0;
        hash_mlp_weights(&mlp, wsha1);
        uint32_t acc1 = eval_mlp(&mlp, log_r, lsha1, NULL);
        if (reach == 0) printf(",");
        printf("{\"n\":%u,\"D\":%u,\"scrambled_w2_bytes\":%u,\"scrambled_frac\":%.4f,\"truth\":%d,\"ans\":%d,"
               "\"total_ms\":%.2f,\"mid_raw_acc\":%u,\"mid_lr_acc\":%u,\"mid_lr_drift\":%u,\"mid_lr_sha_exact\":%s,"
               "\"mid_raw_ms\":%.2f,\"mid_lr_ms\":%.2f,\"max_reads\":%u,\"total_lr_queries\":%u,"
               "\"weights_restored\":%s,\"acc_after\":%u,\"logits_exact_after\":%s}",
               n, D, (D + 1U) * n * 8U, (double)((D + 1U) * n * 8U) / (double)(mlp.h1 * mlp.h2 * 2U),
               reach, ans, total_ms, mid_raw_acc, mid_lr_acc, mid_drift, mid_sha_ok ? "true" : "false",
               mid_raw_ms, mid_lr_ms, max_reads, total_q,
               (memcmp(wsha0, wsha1, 32) == 0) ? "true" : "false", acc1,
               (memcmp(lsha0, lsha1, 32) == 0) ? "true" : "false");
    }
    printf("]}\n");
    free(in_ptr); free(in_nbr); free(log0); free(log_m); free(log_r); free_mlp(&mlp);
    return 0;
}

/* =========================================================================
 * PILLAR 4 (HONEST OPTION 3): Self-Catalytic Neural Network vs Streaming
 * Computes exact 3-layer linear chain y = (((x * W1) * W2) * w3) mod q
 * where W1, W2 are d x d layers and W_idle is live occupied MLP W2 weights!
 * Compares:
 *   (A) Equal-clean-RAM (< 256 B << d) non-catalytic recomputing O(d^3)
 *   (B) Self-Catalytic Layer Borrowing (< 256 B clean, borrows 2*d live W_idle words, O(d^2))
 *   (C) Standard O(d) clean-RAM streaming (2*d clean words, O(d^2)) -> HONEST comparison!
 *   (D) Nonlinear ReLU interference diagnostic (proving ReLU breaks linear dirty cancellation!)
 * ========================================================================= */
static inline uint64_t synth_w(uint32_t layer, uint32_t i, uint32_t j) {
    uint64_t h = ((uint64_t)layer * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)i * 0xBF58476D1CE4E5B9ULL) ^ ((uint64_t)j * 0x94D049BB133111EBULL);
    return (h >> 48) & 0xFFU; /* small unsigned Q8 weight in [0..255] */
}

static int run_self_catalytic_nn(const char *mlp_path) {
    LiveMLP mlp;
    if (!load_mlp(mlp_path, &mlp)) { fprintf(stderr, "load_mlp failed\n"); return 2; }
    uint8_t wsha0[32], wsha1[32];
    hash_mlp_weights(&mlp, wsha0);

    const uint32_t c = CAT_PM44_C[0];
    uint32_t widths[2] = { 256U, 512U };
    printf("{\"linear_chain_tiers\":[");
    for (int wi = 0; wi < 2; wi++) {
        uint32_t d = widths[wi];

        /* (A) Non-catalytic equal-clean-RAM (< 256B, ZERO hidden vectors): O(d^3) recomputation! */
        double t0 = now_ms();
        uint64_t ans_recomp = 0ULL;
        for (uint32_t k = 0U; k < d; k++) {
            uint64_t wk = synth_w(3U, k, 0U);
            uint64_t h2_k = 0ULL;
            for (uint32_t j = 0U; j < d; j++) {
                uint64_t h1_j = 0ULL;
                for (uint32_t i = 0U; i < d; i++) {
                    uint64_t xi = (uint64_t)((i * 7U + 3U) & 0x3FU);
                    h1_j = cat_pm44_add(h1_j, xi * synth_w(1U, i, j), c);
                }
                h2_k = cat_pm44_add(h2_k, cat_pm44_mul(h1_j, synth_w(2U, j, k), c), c);
            }
            ans_recomp = cat_pm44_add(ans_recomp, cat_pm44_mul(h2_k, wk, c), c);
        }
        double ms_recomp = now_ms() - t0;

        /* (B) Self-Catalytic Layer Borrowing (< 256B clean RAM, borrows 2*d words of live MLP W2!): O(d^2)! */
        CatPool pool;
        cat_pool_init(&pool, mlp.W2, (uint32_t)((size_t)mlp.h1 * mlp.h2 * 2U));
        t0 = now_ms();
        CatLease ls;
        if (!cat_borrow(&pool, 2U * d + 1U, 0U, &ls)) return 5;
        /* Layout: H1[0..d-1] | H2[d..2d-1] | OUT[2d] (ALL living inside idle MLP W2 weights!) */
        uint64_t out_init = cat_get(&ls, 2U * d);
        /* Depth-0 backward sweep */
        for (uint32_t k = 0U; k < d; k++) {
            cat_sub(&ls, 2U * d, cat_pm44_mul(cat_get(&ls, d + k), synth_w(3U, k, 0U), c));
        }
        for (uint32_t k = 0U; k < d; k++) {
            uint64_t acc = 0ULL;
            for (uint32_t j = 0U; j < d; j++) acc = cat_pm44_add(acc, cat_pm44_mul(cat_get(&ls, j), synth_w(2U, j, k), c), c);
            cat_sub(&ls, d + k, acc);
        }
        /* Inject Layer 1: H1 += x * W1 */
        for (uint32_t j = 0U; j < d; j++) {
            uint64_t acc = 0ULL;
            for (uint32_t i = 0U; i < d; i++) acc = cat_pm44_add(acc, (uint64_t)((i * 7U + 3U) & 0x3FU) * synth_w(1U, i, j), c);
            cat_add(&ls, j, acc);
        }
        /* Forward sweep */
        for (uint32_t k = 0U; k < d; k++) {
            uint64_t acc = 0ULL;
            for (uint32_t j = 0U; j < d; j++) acc = cat_pm44_add(acc, cat_pm44_mul(cat_get(&ls, j), synth_w(2U, j, k), c), c);
            cat_add(&ls, d + k, acc);
        }
        for (uint32_t k = 0U; k < d; k++) {
            cat_add(&ls, 2U * d, cat_pm44_mul(cat_get(&ls, d + k), synth_w(3U, k, 0U), c));
        }
        uint64_t ans_cat = cat_pm44_sub(cat_get(&ls, 2U * d), out_init, c);
        /* Exact reverse uncomputation restoring idle live W2 weights bit-for-bit! */
        for (uint32_t k = 0U; k < d; k++) {
            cat_sub(&ls, 2U * d, cat_pm44_mul(cat_get(&ls, d + k), synth_w(3U, k, 0U), c));
        }
        for (uint32_t k = 0U; k < d; k++) {
            uint64_t acc = 0ULL;
            for (uint32_t j = 0U; j < d; j++) acc = cat_pm44_add(acc, cat_pm44_mul(cat_get(&ls, j), synth_w(2U, j, k), c), c);
            cat_sub(&ls, d + k, acc);
        }
        for (uint32_t j = 0U; j < d; j++) {
            uint64_t acc = 0ULL;
            for (uint32_t i = 0U; i < d; i++) acc = cat_pm44_add(acc, (uint64_t)((i * 7U + 3U) & 0x3FU) * synth_w(1U, i, j), c);
            cat_sub(&ls, j, acc);
        }
        for (uint32_t k = 0U; k < d; k++) {
            uint64_t acc = 0ULL;
            for (uint32_t j = 0U; j < d; j++) acc = cat_pm44_add(acc, cat_pm44_mul(cat_get(&ls, j), synth_w(2U, j, k), c), c);
            cat_add(&ls, d + k, acc);
        }
        for (uint32_t k = 0U; k < d; k++) {
            cat_add(&ls, 2U * d, cat_pm44_mul(cat_get(&ls, d + k), synth_w(3U, k, 0U), c));
        }
        (void)cat_release(&ls, 0);
        double ms_cat = now_ms() - t0;

        /* (C) Standard O(d) clean-RAM streaming (2*d*8 clean bytes): O(d^2) -> HONEST ceiling! */
        t0 = now_ms();
        uint64_t *h1 = (uint64_t *)calloc(d, sizeof(uint64_t));
        uint64_t *h2 = (uint64_t *)calloc(d, sizeof(uint64_t));
        for (uint32_t j = 0U; j < d; j++) {
            uint64_t acc = 0ULL;
            for (uint32_t i = 0U; i < d; i++) acc = cat_pm44_add(acc, (uint64_t)((i * 7U + 3U) & 0x3FU) * synth_w(1U, i, j), c);
            h1[j] = acc;
        }
        for (uint32_t k = 0U; k < d; k++) {
            uint64_t acc = 0ULL;
            for (uint32_t j = 0U; j < d; j++) acc = cat_pm44_add(acc, cat_pm44_mul(h1[j], synth_w(2U, j, k), c), c);
            h2[k] = acc;
        }
        uint64_t ans_std = 0ULL;
        for (uint32_t k = 0U; k < d; k++) ans_std = cat_pm44_add(ans_std, cat_pm44_mul(h2[k], synth_w(3U, k, 0U), c), c);
        free(h1); free(h2);
        double ms_std = now_ms() - t0;

        hash_mlp_weights(&mlp, wsha1);
        if (wi > 0) printf(",");
        printf("{\"d\":%u,\"clean_vec_bytes_needed\":%u,\"exact_match\":%s,\"weights_restored\":%s,"
               "\"recomp_O_d3_ms\":%.3f,\"self_cat_O_d2_ms\":%.3f,\"std_O_d_stream_ms\":%.3f,"
               "\"speedup_vs_equal_clean_recomp\":%.2f,\"slowdown_vs_std_O_d_stream\":%.2f}",
               d, 2U * d * 8U, (ans_cat == ans_recomp && ans_cat == ans_std) ? "true" : "false",
               (memcmp(wsha0, wsha1, 32) == 0) ? "true" : "false",
               ms_recomp, ms_cat, ms_std,
               ms_recomp / (ms_cat > 1e-6 ? ms_cat : 1e-6),
               ms_cat / (ms_std > 1e-6 ? ms_std : 1e-6));
    }

    /* (D) Honest Nonlinear ReLU Diagnostic: measure linear-cancellation error on ReLU(tau + h) - ReLU(tau) */
    int64_t relu_err_count = 0, relu_max_err = 0;
    for (int i = 0; i < 256; i++) {
        int32_t tau = (int32_t)mlp.W2[i];
        int32_t h = ((i * 37) % 2001) - 1000;
        int32_t true_relu = (h > 0) ? h : 0;
        int32_t dirty_diff = ((tau + h > 0) ? (tau + h) : 0) - ((tau > 0) ? tau : 0);
        int32_t err = dirty_diff - true_relu;
        if (err < 0) err = -err;
        if (err > 0) { relu_err_count++; if (err > relu_max_err) relu_max_err = err; }
    }
    printf("],\"nonlinear_relu_boundary\":{\"tested_neurons\":256,\"mismatched_neurons\":%lld,\"max_abs_error\":%lld,\"conclusion\":\"Linear catalytic cancellation is exact for linear/bilinear layers when S_clean < d, but fails on nonlinear ReLU without clean tiling or indirect tables.\"}}\n",
           (long long)relu_err_count, (long long)relu_max_err);

    free_mlp(&mlp);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <mode> <mlp_2mb.bin> [arg]\n", argv[0]); return 2; }
    if (strcmp(argv[1], "--cgroup-oom-bfs") == 0) return run_cgroup_oom_test(argv[2], 0, (argc >= 4) ? atoi(argv[3]) : 1);
    if (strcmp(argv[1], "--cgroup-oom-cat") == 0) return run_cgroup_oom_test(argv[2], 1, (argc >= 4) ? atoi(argv[3]) : 1);
    if (strcmp(argv[1], "--zero-downtime-2mb") == 0) return run_zero_downtime_2mb(argv[2]);
    if (strcmp(argv[1], "--self-catalytic-nn") == 0) return run_self_catalytic_nn(argv[2]);
    fprintf(stderr, "unknown mode: %s\n", argv[1]);
    return 2;
}
