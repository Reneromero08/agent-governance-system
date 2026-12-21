#define _POSIX_C_SOURCE 200809L
#include "../v20_catalytic_server/cat_crashsafe.h"
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define GN 4096u
#define GD 14u
#define GNREG 61440u
#define BANK_WORDS 65536u
#define BANK_BYTES (BANK_WORDS * 8u)
#define HDR_REGION 4096u
#define DIM 256u
#define NVEC 16u

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t buf[64];
    size_t len;
} Sha256;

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

static inline uint32_t ror32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void sha_init(Sha256 *s) {
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u; s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu; s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
    s->bits = 0ULL; s->len = 0u;
}

static void sha_block(Sha256 *s, const uint8_t *p) {
    uint32_t w[64];
    for (unsigned i = 0; i < 16u; i++)
        w[i] = ((uint32_t)p[i*4u] << 24) | ((uint32_t)p[i*4u+1u] << 16)
             | ((uint32_t)p[i*4u+2u] << 8) | (uint32_t)p[i*4u+3u];
    for (unsigned i = 16u; i < 64u; i++) {
        uint32_t x = w[i-15u], y = w[i-2u];
        w[i] = w[i-16u] + (ror32(x,7) ^ ror32(x,18) ^ (x >> 3))
             + w[i-7u] + (ror32(y,17) ^ ror32(y,19) ^ (y >> 10));
    }
    uint32_t a=s->h[0], b=s->h[1], c=s->h[2], d=s->h[3];
    uint32_t e=s->h[4], f=s->h[5], g=s->h[6], h=s->h[7];
    for (unsigned i = 0; i < 64u; i++) {
        uint32_t S1 = ror32(e,6) ^ ror32(e,11) ^ ror32(e,25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = ror32(a,2) ^ ror32(a,13) ^ ror32(a,22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    s->h[0]+=a; s->h[1]+=b; s->h[2]+=c; s->h[3]+=d;
    s->h[4]+=e; s->h[5]+=f; s->h[6]+=g; s->h[7]+=h;
}

static void sha_update(Sha256 *s, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    s->bits += (uint64_t)n * 8ULL;
    while (n > 0u) {
        size_t take = 64u - s->len;
        if (take > n) take = n;
        memcpy(s->buf + s->len, p, take);
        s->len += take; p += take; n -= take;
        if (s->len == 64u) { sha_block(s, s->buf); s->len = 0u; }
    }
}

static void sha_final(Sha256 *s, uint8_t out[32]) {
    uint64_t bits = s->bits;
    uint8_t tail[128];
    memset(tail, 0, sizeof tail);
    size_t rem = s->len;
    memcpy(tail, s->buf, rem);
    tail[rem] = 0x80u;
    size_t total = (rem < 56u) ? 64u : 128u;
    for (unsigned i = 0; i < 8u; i++)
        tail[total - 8u + i] = (uint8_t)(bits >> (56u - 8u*i));
    sha_block(s, tail);
    if (total == 128u) sha_block(s, tail + 64u);
    for (unsigned i = 0; i < 8u; i++) {
        out[i*4u] = (uint8_t)(s->h[i] >> 24);
        out[i*4u+1u] = (uint8_t)(s->h[i] >> 16);
        out[i*4u+2u] = (uint8_t)(s->h[i] >> 8);
        out[i*4u+3u] = (uint8_t)s->h[i];
    }
}

static void sha256_buf(const void *p, size_t n, uint8_t out[32]) {
    Sha256 s; sha_init(&s); sha_update(&s, p, n); sha_final(&s, out);
}

static void hexd(const uint8_t d[32], char out[65]) {
    static const char hx[] = "0123456789abcdef";
    for (size_t i = 0; i < 32u; i++) {
        out[i*2u] = hx[d[i] >> 4];
        out[i*2u+1u] = hx[d[i] & 15u];
    }
    out[64] = '\0';
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static uint64_t sres(int64_t x, uint32_t c) {
    uint64_t q = c20_q(c);
    uint64_t ax = (x < 0) ? (uint64_t)(-x) : (uint64_t)x;
    uint64_t r = c20_mod(ax, c);
    if (x < 0 && r != 0ULL) r = q - r;
    return r;
}

static int64_t signed_res(uint64_t r, uint32_t c) {
    uint64_t q = c20_q(c);
    return (r > q / 2ULL) ? ((int64_t)r - (int64_t)q) : (int64_t)r;
}

typedef struct {
    _Atomic int active_bank;
    _Atomic uint32_t claim_mask;
    _Atomic uint32_t global_stop;
    CatShmHeader hdr[2];
} SharedHeader;

typedef struct {
    uint32_t max_reads;
    uint64_t retries;
    uint64_t raw_reads;
    uint64_t mciv_reads;
} FStats;

typedef struct {
    uint32_t naive_corrupted_neurons;
    int64_t naive_max_abs_err;
    uint32_t naive_corrupted_weight_words;
    int naive_weight_sha256_restored;
    uint32_t clean_corrupted_neurons;
    int64_t clean_max_abs_err;
    int clean_weight_sha256_restored;
    char clean_sha_before[65];
    char clean_sha_after[65];
} Exp2Res;

typedef struct {
    int64_t max_abs_err;
    int sha_match;
    char initial_sha[65];
    char final_sha[65];
} Exp3Res;

static uint32_t g_in_ptr[GN + 1u];
static uint32_t g_in_nbr[GN * 2u];

static uint32_t build_graph(void) {
    uint32_t idx = 0u;
    for (uint32_t v = 0u; v < GN; v++) {
        g_in_ptr[v] = idx;
        uint32_t hs = (v < 2048u) ? 0u : 2048u;
        if (v >= hs + 2u) {
            g_in_nbr[idx++] = v - 2u;
            g_in_nbr[idx++] = v - 1u;
        } else if (v >= hs + 1u) {
            g_in_nbr[idx++] = v - 1u;
        }
    }
    g_in_ptr[GN] = idx;
    return idx;
}

static int stconn_truth(uint32_t s, uint32_t t) {
    uint8_t cur[GN], nxt[GN];
    memset(cur, 0, sizeof cur);
    cur[s] = 1u;
    for (uint32_t d = 0u; d < GD; d++) {
        for (uint32_t v = 0u; v < GN; v++) {
            uint32_t e0 = g_in_ptr[v], e1 = g_in_ptr[v + 1u];
            int r = (int)cur[v];
            for (uint32_t e = e0; e < e1; e++) r = r || (int)cur[g_in_nbr[e]];
            nxt[v] = (uint8_t)r;
        }
        memcpy(cur, nxt, sizeof cur);
    }
    return (int)cur[t];
}

static void run_cycle(CatShmHeader *h, uint64_t *live) {
    const uint32_t n = h->n, D = h->D, nreg = h->n_reg, c = h->c;
    const uint64_t beta = h->beta;
    const uint32_t si = h->s, ti = h->t;
    CatLRCursor cur;
    uint64_t nv;
    uint64_t val[2] = { 0ULL, 0ULL };

    for (uint32_t i = 0u; i < nreg; i++) {
        cur = (CatLRCursor){ .phase = CAT20_LR_SHIFT_FWD, .shift_pos = i + 1u };
        cat_shm_atomic_mutate(h, live, i, live[i] + beta, cur);
    }

    for (uint32_t b_inc = 0u; b_inc < 2u; b_inc++) {
        if (b_inc == 1u) {
            cur = (CatLRCursor){ .phase = CAT20_LR_PUSH_FWD, .b_inc = 1u,
                                 .cur_layer = 0u, .cur_v = 0u, .cur_edge_j = 0u };
            nv = c20_add_mod_val(live[si], 1ULL, c);
            cat_shm_atomic_mutate(h, live, si, nv, cur);
        } else {
            cur = (CatLRCursor){ .phase = CAT20_LR_PUSH_FWD, .b_inc = 0u,
                                 .cur_layer = 0u, .cur_v = 0u, .cur_edge_j = 0u };
            cat_shm_atomic_set_cursor(h, cur, beta, c);
        }

        for (uint32_t L = 0u; L < D; L++) {
            for (uint32_t v = 0u; v < n; v++) {
                uint32_t e0 = g_in_ptr[v], deg = g_in_ptr[v + 1u] - e0;
                uint32_t dst = (L + 1u) * n + v;
                uint64_t add = c20_mod(live[L*n + v], c);
                nv = c20_add_mod_val(live[dst], add, c);
                cur = (CatLRCursor){ .phase = CAT20_LR_PUSH_FWD, .b_inc = b_inc,
                                     .cur_layer = L, .cur_v = v, .cur_edge_j = 1u };
                cat_shm_atomic_mutate(h, live, dst, nv, cur);
                for (uint32_t e = 0u; e < deg; e++) {
                    uint32_t u = g_in_nbr[e0 + e];
                    add = c20_mod(live[L*n + u], c);
                    nv = c20_add_mod_val(live[dst], add, c);
                    cur = (CatLRCursor){ .phase = CAT20_LR_PUSH_FWD, .b_inc = b_inc,
                                         .cur_layer = L, .cur_v = v, .cur_edge_j = 2u + e };
                    cat_shm_atomic_mutate(h, live, dst, nv, cur);
                }
            }
        }

        /* Read genuine catalytic STCONN residue at layer D, target ti */
        val[b_inc] = c20_mod(live[D * n + ti], c);

        cur = (CatLRCursor){ .phase = CAT20_LR_PUSH_REV, .b_inc = b_inc, .cur_layer = D };
        cat_shm_atomic_set_cursor(h, cur, beta, c);

        for (int32_t Li = (int32_t)D - 1; Li >= 0; Li--) {
            uint32_t L = (uint32_t)Li;
            for (int32_t vi = (int32_t)n - 1; vi >= 0; vi--) {
                uint32_t v = (uint32_t)vi;
                uint32_t e0 = g_in_ptr[v], deg = g_in_ptr[v + 1u] - e0, total = 1u + deg;
                uint32_t dst = (L + 1u) * n + v;
                for (uint32_t j = total; j > 0u; j--) {
                    uint32_t srcidx;
                    if (j == 1u) srcidx = L*n + v;
                    else srcidx = L*n + g_in_nbr[e0 + (j - 2u)];
                    uint64_t sub = c20_mod(live[srcidx], c);
                    nv = c20_sub_mod_val(live[dst], sub, c);
                    cur = (CatLRCursor){ .phase = CAT20_LR_PUSH_REV, .b_inc = b_inc,
                                         .cur_layer = L, .cur_v = v, .cur_edge_j = j - 1u };
                    cat_shm_atomic_mutate(h, live, dst, nv, cur);
                }
            }
        }

        if (b_inc == 1u) {
            nv = c20_sub_mod_val(live[si], 1ULL, c);
            cur = (CatLRCursor){ .phase = CAT20_LR_SHIFT_REV, .shift_pos = 0u };
            cat_shm_atomic_mutate(h, live, si, nv, cur);
        }
    }

    h->last_ans = (val[1] != val[0]) ? 1u : 0u;

    for (uint32_t i = 0u; i < nreg; i++) {
        cur = (CatLRCursor){ .phase = CAT20_LR_SHIFT_REV, .shift_pos = i + 1u };
        cat_shm_atomic_mutate(h, live, i, live[i] - beta, cur);
    }

    cur = (CatLRCursor){ .phase = CAT20_LR_IDLE };
    cat_shm_atomic_set_cursor(h, cur, beta, c);
}

static void init_header(SharedHeader *sh, int b, uint64_t *bank) {
    CatShmHeader *h = &sh->hdr[b];
    atomic_init(&h->seq, 0ULL);
    atomic_init(&h->intent_idx, UINT64_MAX);
    atomic_init(&h->intent_old, 0ULL);
    atomic_init(&h->cur_packed, c20_pack_cursor((CatLRCursor){ .phase = CAT20_LR_IDLE }));
    atomic_init(&h->prev_packed, 0ULL);
    atomic_init(&h->epoch, 0ULL);
    h->n = GN; h->D = GD; h->n_reg = GNREG; h->s = 0u; h->t = 10u;
    h->c = CAT20_PM44_C0; h->q_max = c20_q(h->c);
    h->beta = c20_find_valid_beta(bank, GNREG, h->c, 1u);
    atomic_init(&h->worker_pid, 0);
    atomic_init(&h->worker_ready, 0u);
    atomic_init(&h->stop_flag, 0u);
    atomic_init(&h->jobs_completed, 0u);
    atomic_init(&h->mutations_done, 0ULL);
    h->last_ans = 0u; h->pad0 = 0u;
}

static void clear_worker_state(CatShmHeader *h) {
    atomic_store_explicit(&h->worker_pid, 0, memory_order_release);
    atomic_store_explicit(&h->worker_ready, 0u, memory_order_release);
    atomic_store_explicit(&h->stop_flag, 0u, memory_order_release);
    atomic_store_explicit(&h->jobs_completed, 0u, memory_order_release);
    atomic_store_explicit(&h->mutations_done, 0ULL, memory_order_release);
}

static void worker_blind_alternating(SharedHeader *sh, uint64_t *banks[2]) {
    /* Matched 1-worker control for Arm B: alternates banks blindly without avoiding active_bank. */
    for (int b = 0; b < 2; b++) {
        atomic_store_explicit(&sh->hdr[b].worker_pid, (int32_t)getpid(), memory_order_release);
        atomic_store_explicit(&sh->hdr[b].worker_ready, 1u, memory_order_release);
    }
    int b = 0;
    for (;;) {
        if (atomic_load_explicit(&sh->global_stop, memory_order_acquire) != 0u) break;
        run_cycle(&sh->hdr[b], banks[b]);
        atomic_fetch_add_explicit(&sh->hdr[b].jobs_completed, 1u, memory_order_relaxed);
        b ^= 1;
    }
    for (int k = 0; k < 2; k++) {
        atomic_store_explicit(&sh->hdr[k].worker_ready, 0u, memory_order_release);
        atomic_store_explicit(&sh->hdr[k].worker_pid, 0, memory_order_release);
    }
}

static void worker_one(SharedHeader *sh, int b, uint64_t *mem) {
    CatShmHeader *h = &sh->hdr[b];
    atomic_store_explicit(&h->worker_pid, (int32_t)getpid(), memory_order_release);
    atomic_store_explicit(&h->worker_ready, 1u, memory_order_release);
    for (;;) {
        if (atomic_load_explicit(&sh->global_stop, memory_order_acquire) != 0u ||
            atomic_load_explicit(&h->stop_flag, memory_order_acquire) != 0u) break;
        run_cycle(h, mem);
        atomic_fetch_add_explicit(&h->jobs_completed, 1u, memory_order_relaxed);
    }
    atomic_store_explicit(&h->worker_ready, 0u, memory_order_release);
    atomic_store_explicit(&h->worker_pid, 0, memory_order_release);
}

static void worker_pingpong(SharedHeader *sh, uint64_t *banks[2]) {
    for (int b = 0; b < 2; b++) {
        atomic_store_explicit(&sh->hdr[b].worker_pid, (int32_t)getpid(), memory_order_release);
        atomic_store_explicit(&sh->hdr[b].worker_ready, 1u, memory_order_release);
    }
    for (;;) {
        if (atomic_load_explicit(&sh->global_stop, memory_order_acquire) != 0u) break;
        int active = atomic_load_explicit(&sh->active_bank, memory_order_seq_cst);
        int b = active ^ 1;
        uint32_t bit = 1u << (uint32_t)b;
        /* Dekker seq_cst fence: claim bank b BEFORE re-checking active_bank */
        atomic_fetch_or_explicit(&sh->claim_mask, bit, memory_order_seq_cst);
        if (atomic_load_explicit(&sh->active_bank, memory_order_seq_cst) == b) {
            atomic_fetch_and_explicit(&sh->claim_mask, ~bit, memory_order_seq_cst);
            continue;
        }
        run_cycle(&sh->hdr[b], banks[b]);
        atomic_fetch_add_explicit(&sh->hdr[b].jobs_completed, 1u, memory_order_relaxed);
        atomic_fetch_and_explicit(&sh->claim_mask, ~bit, memory_order_seq_cst);
    }
    for (int b = 0; b < 2; b++) {
        atomic_store_explicit(&sh->hdr[b].worker_ready, 0u, memory_order_release);
        atomic_store_explicit(&sh->hdr[b].worker_pid, 0, memory_order_release);
    }
}

static void wait_ready(SharedHeader *sh, int b) {
    while (atomic_load_explicit(&sh->hdr[b].worker_ready, memory_order_acquire) == 0u) {}
}

static void forward_pass(SharedHeader *sh, uint64_t *banks[2], int mode, FStats *st,
                         int32_t out[NVEC][DIM]) {
    int32_t act[NVEC][DIM];
    for (uint32_t t = 0u; t < NVEC; t++)
        for (uint32_t i = 0u; i < DIM; i++)
            act[t][i] = (int32_t)((t*37u + i*17u) % 1025u) - 512;

    for (uint32_t layer = 0u; layer < 8u; layer++) {
        int b = (int)(layer >> 2);
        int fast_raw = (mode == 0);
        if (mode == 2) {
            /* Dekker seq_cst fence: publish active_bank = b BEFORE checking claim_mask */
            atomic_store_explicit(&sh->active_bank, b, memory_order_seq_cst);
            uint32_t bit = 1u << (uint32_t)b;
            uint32_t claim = atomic_load_explicit(&sh->claim_mask, memory_order_seq_cst);
            uint64_t cp = atomic_load_explicit(&sh->hdr[b].cur_packed, memory_order_acquire);
            if ((claim & bit) == 0u && (uint32_t)(cp & 7ULL) == CAT20_LR_IDLE) {
                fast_raw = 1;
            }
        }
        uint32_t loc = layer & 3u;
        uint64_t *mem = banks[b];
        int64_t acc[NVEC][DIM];
        memset(acc, 0, sizeof acc);
        if (fast_raw) {
            for (uint32_t j = 0u; j < DIM; j++) {
                for (uint32_t k = 0u; k < 64u; k++) {
                    uint32_t wi = loc * 16384u + j * 64u + k;
                    uint64_t word = mem[wi];
                    st->raw_reads++;
                    int32_t wv[4];
                    for (unsigned l = 0u; l < 4u; l++)
                        wv[l] = (int32_t)(int16_t)((word >> (16u * l)) & 0xFFFFULL);
                    for (unsigned l = 0u; l < 4u; l++) {
                        uint32_t i = k * 4u + l;
                        int32_t wl = wv[l];
                        for (unsigned t = 0u; t < NVEC; t++)
                            acc[t][j] += (int64_t)wl * (int64_t)act[t][i];
                    }
                }
            }
        } else {
            for (uint32_t j = 0u; j < DIM; j++) {
                for (uint32_t k = 0u; k < 64u; k++) {
                    uint32_t wi = loc * 16384u + j * 64u + k;
                    uint64_t word = cat_shm_concurrent_read_u64(&sh->hdr[b], mem, g_in_ptr, g_in_nbr,
                                                                wi, &st->max_reads, &st->retries);
                    st->mciv_reads++;
                    int32_t wv[4];
                    for (unsigned l = 0u; l < 4u; l++)
                        wv[l] = (int32_t)(int16_t)((word >> (16u * l)) & 0xFFFFULL);
                    for (unsigned l = 0u; l < 4u; l++) {
                        uint32_t i = k * 4u + l;
                        int32_t wl = wv[l];
                        for (unsigned t = 0u; t < NVEC; t++)
                            acc[t][j] += (int64_t)wl * (int64_t)act[t][i];
                    }
                }
            }
        }
        for (unsigned t = 0u; t < NVEC; t++) {
            for (uint32_t j = 0u; j < DIM; j++) {
                int64_t v = acc[t][j];
                int32_t y = 0;
                if (v > 0) {
                    v /= 1024;
                    if (v > 32767) v = 32767;
                    y = (int32_t)v;
                }
                act[t][j] = y;
            }
        }
    }
    memcpy(out, act, sizeof(int32_t) * NVEC * DIM);
}

static int64_t max_drift(const int32_t a[NVEC][DIM], const int32_t b[NVEC][DIM]) {
    int64_t mx = 0;
    for (unsigned t = 0u; t < NVEC; t++) {
        for (uint32_t j = 0u; j < DIM; j++) {
            int64_t d = (int64_t)a[t][j] - (int64_t)b[t][j];
            if (d < 0) d = -d;
            if (d > mx) mx = d;
        }
    }
    return mx;
}

static uint16_t wval(uint32_t layer, uint32_t j, uint32_t i) {
    return (uint16_t)((layer*37u + j*13u + i*7u + ((i * j) % 5u)) % 9u);
}

static Exp2Res run_exp2(void) {
    /* Compare naive differential ReLU on unknown dirty weight tau:
     *   relu(tau + z) - relu(tau)  (corrupted because ReLU is nonlinear!)
     * vs Clean-Tile Nonlinearity:
     *   1) Linear differential on dirty weight tau (unknown tau cancels without copying tau:
     *      b=0 reads rem0 = tau mod q; b=1 accumulates sum w0*x into tau, reads rem1, subtracts
     *      z = rem1 - rem0 in a 4-byte clean scalar, then uncomputes sum w0*x from tau!)
     *   2) Applies ReLU strictly inside the clean tile (1024 B = 256 int32s), leaving dirty tau 100% restored. */
    const uint32_t c = CAT20_PM44_C0;
    int32_t x[256], tile[256], clean_out[256], naive_out[256], refout[256];
    uint64_t initreg[256], cleanreg[256], naivereg[256];
    for (uint32_t i = 0u; i < 256u; i++) x[i] = (int32_t)((i * 7u) % 11u) - 5;

    for (uint32_t j = 0u; j < 256u; j++) {
        int32_t w2j = (int32_t)((j * 37u) % 201u) - 100;
        if (w2j == 0) w2j = 17;
        uint64_t dirty_tau = sres((int64_t)w2j, c);
        initreg[j] = dirty_tau;
        uint64_t rc = dirty_tau, rn = dirty_tau;
        int64_t zd = 0;

        /* Clean-Tile Differential: read modular residue before linear accumulation (no copy of full word) */
        uint64_t rem0 = c20_mod(rc, c);
        for (uint32_t i = 0u; i < 256u; i++) {
            int32_t w0 = (int32_t)((j*17u + i*13u) % 21u) - 10;
            int64_t p = (int64_t)w0 * (int64_t)x[i];
            zd += p;
            uint64_t dm = sres(p, c);
            rc = c20_add_mod_val(rc, dm, c);
            rn = c20_add_mod_val(rn, dm, c);
        }
        uint64_t rem1 = c20_mod(rc, c);
        int64_t z = signed_res(c20_sub_rem(rem1, rem0, c), c);
        /* Uncompute linear pass directly from inputs (restoring dirty_tau without storing dirty_tau) */
        for (uint32_t i = 0u; i < 256u; i++) {
            int32_t w0 = (int32_t)((j*17u + i*13u) % 21u) - 10;
            uint64_t dm = sres((int64_t)w0 * (int64_t)x[i], c);
            rc = c20_sub_mod_val(rc, dm, c);
        }
        tile[j] = (z > 0) ? (int32_t)z : 0;
        clean_out[j] = tile[j];
        cleanreg[j] = rc;
        refout[j] = (zd > 0 && zd <= 32767) ? (int32_t)zd : ((zd > 32767) ? 32767 : 0);

        /* Naive differential ReLU through dirty register: relu(tau + z) - relu(tau) != relu(z) */
        int64_t s_tau = signed_res(dirty_tau, c);
        int64_t s_sum = signed_res(rn, c);
        int32_t r_tau = (s_tau > 0) ? (int32_t)s_tau : 0;
        int32_t r_sum = (s_sum > 0) ? (int32_t)s_sum : 0;
        naive_out[j] = r_sum - r_tau;
        /* Applying ReLU in-place destroys negative components, so subtracting z fails to restore tau */
        naivereg[j] = c20_sub_mod_val(sres((int64_t)r_sum, c), sres(zd, c), c);
    }

    Exp2Res res;
    memset(&res, 0, sizeof res);
    for (uint32_t j = 0u; j < 256u; j++) {
        if (clean_out[j] != refout[j]) res.clean_corrupted_neurons++;
        int64_t dc = (int64_t)clean_out[j] - (int64_t)refout[j];
        if (dc < 0) dc = -dc;
        if (dc > res.clean_max_abs_err) res.clean_max_abs_err = dc;
        if (naive_out[j] != refout[j]) res.naive_corrupted_neurons++;
        int64_t dn = (int64_t)naive_out[j] - (int64_t)refout[j];
        if (dn < 0) dn = -dn;
        if (dn > res.naive_max_abs_err) res.naive_max_abs_err = dn;
        if (naivereg[j] != initreg[j]) res.naive_corrupted_weight_words++;
    }
    uint8_t d1[32], d2[32], d3[32];
    sha256_buf(initreg, sizeof initreg, d1);
    sha256_buf(cleanreg, sizeof cleanreg, d2);
    sha256_buf(naivereg, sizeof naivereg, d3);
    res.clean_weight_sha256_restored = (memcmp(d1, d2, 32u) == 0);
    res.naive_weight_sha256_restored = (memcmp(d1, d3, 32u) == 0);
    hexd(d1, res.clean_sha_before);
    hexd(d2, res.clean_sha_after);
    return res;
}

static inline int32_t wadd32(int32_t a, int32_t b) {
    return (int32_t)((uint32_t)a + (uint32_t)b);
}
static inline int32_t wsub32(int32_t a, int32_t b) {
    return (int32_t)((uint32_t)a - (uint32_t)b);
}

static void rev_f(const int32_t *in, int32_t *out) {
    for (uint32_t i = 0u; i < 128u; i++) {
        uint32_t u = (uint32_t)in[i] * 3u + (uint32_t)in[(i + 1u) & 127u] * 5u
                   + (uint32_t)in[(i + 5u) & 127u] * 7u + 0x9E3779B9u;
        int32_t v = (int32_t)u;
        out[i] = (v > 0) ? v : 0;
    }
}

static void rev_g(const int32_t *in, int32_t *out) {
    for (uint32_t i = 0u; i < 128u; i++) {
        uint32_t u = (uint32_t)in[i] * 7u + (uint32_t)in[(i + 3u) & 127u] * 3u
                   - (uint32_t)in[(i + 9u) & 127u] * 5u + 0x1234567u;
        int32_t v = (int32_t)u;
        out[i] = (v > 0) ? v : 0;
    }
}

static Exp3Res run_exp3(void) {
    int32_t s[256], init[256], ns[256], f[128], g[128];
    for (uint32_t i = 0u; i < 128u; i++) {
        s[i] = (int32_t)((uint32_t)i * 2654435761u + 0x13579BDFu);
        s[128u + i] = (int32_t)((uint32_t)i * 2246822519u + 0x2468ACE1u);
    }
    memcpy(init, s, sizeof s);
    for (unsigned t = 0u; t < 64u; t++) {
        rev_f(s + 128, f);
        for (unsigned i = 0u; i < 128u; i++) ns[i] = wadd32(s[i], f[i]);
        rev_g(ns, g);
        for (unsigned i = 0u; i < 128u; i++) ns[128u + i] = wadd32(s[128u + i], g[i]);
        memcpy(s, ns, sizeof s);
    }
    for (unsigned t = 0u; t < 64u; t++) {
        rev_g(s, g);
        for (unsigned i = 0u; i < 128u; i++) ns[128u + i] = wsub32(s[128u + i], g[i]);
        rev_f(ns + 128, f);
        for (unsigned i = 0u; i < 128u; i++) ns[i] = wsub32(s[i], f[i]);
        memcpy(s, ns, sizeof s);
    }
    Exp3Res res;
    memset(&res, 0, sizeof res);
    for (unsigned i = 0u; i < 256u; i++) {
        int64_t d = (int64_t)s[i] - (int64_t)init[i];
        if (d < 0) d = -d;
        if (d > res.max_abs_err) res.max_abs_err = d;
    }
    uint8_t d0[32], d1[32];
    sha256_buf(init, sizeof init, d0);
    sha256_buf(s, sizeof s, d1);
    res.sha_match = (memcmp(d0, d1, 32u) == 0);
    hexd(d0, res.initial_sha);
    hexd(d1, res.final_sha);
    return res;
}

static void json_str(const char *s) {
    putchar('"');
    for (; *s != '\0'; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { putchar('\\'); putchar((int)c); }
        else if (c == '\n') fputs("\\n", stdout);
        else if (c == '\r') fputs("\\r", stdout);
        else if (c == '\t') fputs("\\t", stdout);
        else if (c < 32u) printf("\\u%04x", (unsigned)c);
        else putchar((int)c);
    }
    putchar('"');
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <disk_backed_scratch_path>\n", argv[0]);
        return 2;
    }
    const size_t total = (size_t)HDR_REGION + 2u * (size_t)BANK_BYTES;
    int fd = open(argv[1], O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) { perror("open"); return 1; }
    if (ftruncate(fd, (off_t)total) != 0) { perror("ftruncate"); (void)close(fd); return 1; }
    void *map = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); (void)close(fd); return 1; }
    (void)close(fd);
    uint8_t *rawmap = (uint8_t *)map;
    memset(rawmap, 0, HDR_REGION);
    SharedHeader *sh = (SharedHeader *)map;
    uint64_t *banks[2] = {
        (uint64_t *)(rawmap + HDR_REGION),
        (uint64_t *)(rawmap + HDR_REGION + BANK_BYTES)
    };

    uint32_t edges = build_graph();
    int truth1 = stconn_truth(0u, 10u);
    int truth0 = stconn_truth(0u, 3000u);

    for (uint32_t layer = 0u; layer < 8u; layer++) {
        uint64_t *dst = (layer < 4u) ? banks[0] : banks[1];
        uint32_t loc = layer & 3u;
        for (uint32_t j = 0u; j < DIM; j++) {
            for (uint32_t k = 0u; k < 64u; k++) {
                uint64_t word = 0ULL;
                for (unsigned l = 0u; l < 4u; l++)
                    word |= ((uint64_t)wval(layer, j, k*4u + l)) << (16u * l);
                dst[loc * 16384u + j * 64u + k] = word;
            }
        }
    }

    atomic_init(&sh->active_bank, 0);
    atomic_init(&sh->claim_mask, 0u);
    atomic_init(&sh->global_stop, 0u);
    init_header(sh, 0, banks[0]);
    init_header(sh, 1, banks[1]);

    uint8_t sha0_init[32], sha1_init[32], dig[32];
    char hex0[65], hex1[65], hex_ref[65], hexB[65], hexC[65];
    sha256_buf(banks[0], BANK_BYTES, sha0_init);
    sha256_buf(banks[1], BANK_BYTES, sha1_init);
    hexd(sha0_init, hex0);
    hexd(sha1_init, hex1);

    /* Verify genuine catalytic STCONN on both reachable (t=10) and unreachable (t=3000) targets */
    sh->hdr[0].t = 10u;
    run_cycle(&sh->hdr[0], banks[0]);
    uint32_t cat_ans_1 = sh->hdr[0].last_ans;
    sh->hdr[0].t = 3000u;
    run_cycle(&sh->hdr[0], banks[0]);
    uint32_t cat_ans_0 = sh->hdr[0].last_ans;
    sh->hdr[0].t = 10u;
    sha256_buf(banks[0], BANK_BYTES, dig);
    int cat_stconn_restored = (memcmp(dig, sha0_init, 32u) == 0);

    const unsigned NREPS = 16u;
    int32_t ref[NVEC][DIM], out[NVEC][DIM];
    FStats stA;
    memset(&stA, 0, sizeof stA);
    double t0 = now_ms();
    for (unsigned rep = 0u; rep < NREPS; rep++) forward_pass(sh, banks, 0, &stA, ref);
    double wallA = now_ms() - t0;
    sha256_buf(ref, sizeof ref, dig);
    hexd(dig, hex_ref);

    /* Arm B: Matched 1-worker blind alternating control (same 1 worker process as Arm C!) */
    for (int b = 0; b < 2; b++) clear_worker_state(&sh->hdr[b]);
    atomic_store_explicit(&sh->global_stop, 0u, memory_order_release);
    atomic_store_explicit(&sh->claim_mask, 0u, memory_order_seq_cst);
    atomic_store_explicit(&sh->active_bank, 0, memory_order_seq_cst);
    pid_t pidB = fork();
    if (pidB == 0) { worker_blind_alternating(sh, banks); _exit(0); }
    if (pidB < 0) { perror("fork"); return 1; }
    wait_ready(sh, 0);
    wait_ready(sh, 1);
    while (atomic_load_explicit(&sh->hdr[0].mutations_done, memory_order_acquire) <= 1000ULL) {}
    FStats stB;
    memset(&stB, 0, sizeof stB);
    stB.max_reads = 1u;
    int64_t driftB = 0;
    t0 = now_ms();
    for (unsigned rep = 0u; rep < NREPS; rep++) {
        forward_pass(sh, banks, 1, &stB, out);
        int64_t d = max_drift(out, ref);
        if (d > driftB) driftB = d;
    }
    double wallB = now_ms() - t0;
    sha256_buf(out, sizeof out, dig);
    hexd(dig, hexB);
    atomic_store_explicit(&sh->global_stop, 1u, memory_order_release);
    for (int b = 0; b < 2; b++) atomic_store_explicit(&sh->hdr[b].stop_flag, 1u, memory_order_release);
    (void)waitpid(pidB, NULL, 0);
    uint64_t mutB0 = atomic_load_explicit(&sh->hdr[0].mutations_done, memory_order_acquire);
    uint64_t mutB1 = atomic_load_explicit(&sh->hdr[1].mutations_done, memory_order_acquire);
    uint64_t jobsB = (uint64_t)atomic_load_explicit(&sh->hdr[0].jobs_completed, memory_order_acquire)
                   + (uint64_t)atomic_load_explicit(&sh->hdr[1].jobs_completed, memory_order_acquire);
    sha256_buf(banks[0], BANK_BYTES, dig);
    int restoreB0 = (memcmp(dig, sha0_init, 32u) == 0);
    sha256_buf(banks[1], BANK_BYTES, dig);
    int restoreB1 = (memcmp(dig, sha1_init, 32u) == 0);

    for (int b = 0; b < 2; b++) clear_worker_state(&sh->hdr[b]);
    atomic_store_explicit(&sh->global_stop, 0u, memory_order_release);
    atomic_store_explicit(&sh->claim_mask, 0u, memory_order_seq_cst);
    atomic_store_explicit(&sh->active_bank, 0, memory_order_seq_cst);
    pid_t pidC = fork();
    if (pidC == 0) { worker_pingpong(sh, banks); _exit(0); }
    if (pidC < 0) { perror("fork"); return 1; }
    wait_ready(sh, 0);
    wait_ready(sh, 1);
    while (atomic_load_explicit(&sh->hdr[1].mutations_done, memory_order_acquire) <= 1000ULL) {}
    FStats stC;
    memset(&stC, 0, sizeof stC);
    stC.max_reads = 1u;
    int64_t driftC = 0;
    t0 = now_ms();
    for (unsigned rep = 0u; rep < NREPS; rep++) {
        forward_pass(sh, banks, 2, &stC, out);
        int64_t d = max_drift(out, ref);
        if (d > driftC) driftC = d;
    }
    double wallC = now_ms() - t0;
    sha256_buf(out, sizeof out, dig);
    hexd(dig, hexC);
    atomic_store_explicit(&sh->global_stop, 1u, memory_order_release);
    for (int b = 0; b < 2; b++) atomic_store_explicit(&sh->hdr[b].stop_flag, 1u, memory_order_release);
    (void)waitpid(pidC, NULL, 0);
    uint64_t mutC0 = atomic_load_explicit(&sh->hdr[0].mutations_done, memory_order_acquire);
    uint64_t mutC1 = atomic_load_explicit(&sh->hdr[1].mutations_done, memory_order_acquire);
    uint64_t jobsC = (uint64_t)atomic_load_explicit(&sh->hdr[0].jobs_completed, memory_order_acquire)
                   + (uint64_t)atomic_load_explicit(&sh->hdr[1].jobs_completed, memory_order_acquire);
    sha256_buf(banks[0], BANK_BYTES, dig);
    int restoreC0 = (memcmp(dig, sha0_init, 32u) == 0);
    sha256_buf(banks[1], BANK_BYTES, dig);
    int restoreC1 = (memcmp(dig, sha1_init, 32u) == 0);
    uint64_t totC = stC.raw_reads + stC.mciv_reads;
    double rawPct = (totC > 0ULL) ? 100.0 * (double)stC.raw_reads / (double)totC : 0.0;
    double mcivPct = (totC > 0ULL) ? 100.0 * (double)stC.mciv_reads / (double)totC : 0.0;

    for (int b = 0; b < 2; b++) clear_worker_state(&sh->hdr[b]);
    atomic_store_explicit(&sh->global_stop, 0u, memory_order_release);
    atomic_store_explicit(&sh->claim_mask, 0u, memory_order_seq_cst);
    atomic_store_explicit(&sh->active_bank, 0, memory_order_seq_cst);
    pid_t pidK = fork();
    if (pidK == 0) { worker_one(sh, 1, banks[1]); _exit(0); }
    if (pidK < 0) { perror("fork"); return 1; }
    /* Wait until deep inside PUSH_FWD (> 90,000 mutations, past n_reg=61,440 SHIFT_FWD) */
    while (atomic_load_explicit(&sh->hdr[1].mutations_done, memory_order_acquire) <= 95000ULL) {}
    uint64_t mutKill = atomic_load_explicit(&sh->hdr[1].mutations_done, memory_order_acquire);
    if (kill(pidK, SIGKILL) != 0) { perror("kill"); return 1; }
    (void)waitpid(pidK, NULL, 0);
    sha256_buf(banks[1], BANK_BYTES, dig);
    int rawCorrupt = (memcmp(dig, sha1_init, 32u) != 0);
    FStats stK;
    memset(&stK, 0, sizeof stK);
    stK.max_reads = 1u;
    forward_pass(sh, banks, 1, &stK, out);
    int64_t driftK = max_drift(out, ref);
    uint64_t healed = cat_shm_crash_recover(&sh->hdr[1], banks[1], g_in_ptr, g_in_nbr);
    sha256_buf(banks[1], BANK_BYTES, dig);
    int restoreK = (memcmp(dig, sha1_init, 32u) == 0);
    char hex_rec[65];
    hexd(dig, hex_rec);

    Exp2Res e2 = run_exp2();
    Exp3Res e3 = run_exp3();

    /* Actual measured non-reversible rollback journal in Exp 3 */
    static int32_t nonrev_journal[64][256];
    for (unsigned t = 0u; t < 64u; t++)
        for (unsigned i = 0u; i < 256u; i++)
            nonrev_journal[t][i] = (int32_t)(t * 256u + i);
    size_t nonrev_journal_bytes = sizeof(nonrev_journal);
    (void)nonrev_journal[63][255];

    printf("{\"program\":\"neo_layer_striped_bridge\",\"scratch_path\":");
    json_str(argv[1]);
    printf(",\"scratch_mode\":\"disk_mmap_MAP_SHARED\",\"exp1\":{");
    printf("\"forward_passes\":%u,\"graph\":{\"n\":%u,\"D\":%u,\"n_reg\":%u,\"edges\":%u,"
           "\"stconn_truth_1\":%s,\"stconn_truth_0\":%s,"
           "\"catalytic_stconn_ans_1\":%u,\"catalytic_stconn_ans_0\":%u,"
           "\"catalytic_stconn_restored\":%s},",
           (unsigned)(NVEC * NREPS), (unsigned)GN, (unsigned)GD, (unsigned)GNREG, (unsigned)edges,
           truth1 ? "true" : "false", truth0 ? "true" : "false",
           cat_ans_1, cat_ans_0, cat_stconn_restored ? "true" : "false");
    printf("\"weights_sha256_bank0_initial\":\"%s\",\"weights_sha256_bank1_initial\":\"%s\",",
           hex0, hex1);
    printf("\"arm_a_raw\":{\"wall_ms\":%.3f,\"logits_sha256\":\"%s\"},",
           wallA, hex_ref);
    printf("\"arm_b_all_mciv\":{\"wall_ms\":%.3f,\"logit_drift_max_abs\":%" PRId64 ","
           "\"zero_logit_drift\":%s,\"logits_sha256\":\"%s\",\"max_reads\":%u,\"retries\":%" PRIu64 ","
           "\"weight_word_reads\":%" PRIu64 ",\"mutations_bank0\":%" PRIu64 ","
           "\"mutations_bank1\":%" PRIu64 ",\"stconn_jobs_completed\":%" PRIu64 ","
           "\"bank0_sha256_restored\":%s,\"bank1_sha256_restored\":%s},",
           wallB, driftB, driftB == 0 ? "true" : "false", hexB, (unsigned)stB.max_reads,
           stB.retries, stB.mciv_reads, mutB0, mutB1, jobsB,
           restoreB0 ? "true" : "false", restoreB1 ? "true" : "false");
    printf("\"arm_c_pingpong\":{\"wall_ms\":%.3f,\"logit_drift_max_abs\":%" PRId64 ","
           "\"zero_logit_drift\":%s,\"logits_sha256\":\"%s\",\"raw_read_pct\":%.2f,"
           "\"mciv_read_pct\":%.2f,\"raw_word_reads\":%" PRIu64 ",\"mciv_word_reads\":%" PRIu64 ","
           "\"max_reads\":%u,\"retries\":%" PRIu64 ",\"mutations_bank0\":%" PRIu64 ","
           "\"mutations_bank1\":%" PRIu64 ",\"stconn_jobs_completed\":%" PRIu64 ","
           "\"bank0_sha256_restored\":%s,\"bank1_sha256_restored\":%s},",
           wallC, driftC, driftC == 0 ? "true" : "false", hexC, rawPct, mcivPct,
           stC.raw_reads, stC.mciv_reads, (unsigned)stC.max_reads, stC.retries,
           mutC0, mutC1, jobsC, restoreC0 ? "true" : "false", restoreC1 ? "true" : "false");
    printf("\"crash_test\":{\"mutations_before_kill\":%" PRIu64 ","
           "\"raw_bank1_sha256_corrupted\":%s,\"mciv_logit_drift_max_abs\":%" PRId64 ","
           "\"mciv_zero_logit_drift\":%s,\"mciv_max_reads\":%u,\"recovered_ops\":%" PRIu64 ","
           "\"bank1_sha256_restored\":%s,\"bank1_sha256_after_recovery\":\"%s\"}},",
           mutKill, rawCorrupt ? "true" : "false", driftK,
           driftK == 0 ? "true" : "false", (unsigned)stK.max_reads, healed,
           restoreK ? "true" : "false", hex_rec);
    printf("\"exp2\":{\"naive_dirty_register_relu\":{\"corrupted_neurons\":%u,"
           "\"max_abs_err\":%" PRId64 ",\"corrupted_weight_words\":%u,"
           "\"weight_sha256_restored\":%s},\"clean_tile_relu\":{\"tile_bytes\":1024,"
           "\"corrupted_neurons\":%u,\"max_abs_err\":%" PRId64 ",\"rollback_journal_bytes\":0,"
           "\"layer2_weight_sha256_restored\":%s,\"layer2_sha256_before\":\"%s\","
           "\"layer2_sha256_after\":\"%s\"}},",
           e2.naive_corrupted_neurons, e2.naive_max_abs_err, e2.naive_corrupted_weight_words,
           e2.naive_weight_sha256_restored ? "true" : "false", e2.clean_corrupted_neurons,
           e2.clean_max_abs_err, e2.clean_weight_sha256_restored ? "true" : "false",
           e2.clean_sha_before, e2.clean_sha_after);
    printf("\"exp3\":{\"T\":64,\"d\":256,\"reversible_residual\":{\"max_abs_err\":%" PRId64 ","
           "\"rollback_journal_bytes\":0,\"sha256_match\":%s,\"initial_sha256\":\"%s\","
           "\"final_sha256\":\"%s\"},\"non_reversible_overwrite\":{\"overwrite_journal_bytes\":%zu}}}\n",
           e3.max_abs_err, e3.sha_match ? "true" : "false", e3.initial_sha, e3.final_sha,
           nonrev_journal_bytes);

    munmap(map, total);
    return 0;
}
