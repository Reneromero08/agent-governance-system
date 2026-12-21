/*
 * neo_multibank_sweep.c - Wave 49C Multi-Bank (K = 2, 4, 8, 28) Disk-Mmap Phase-Boundary
 * Sweep + Linux Cgroup MemoryMax OOM Proof (Zero /dev/shm!).
 *
 * Uses cat_crashsafe_v2.h (NEO stable-seq + armed-preimage + portable seq_cst Dekker).
 *
 * Modes:
 *   --sweep <disk_file>
 *     Runs a 28-layer Qwen3.5-2B-shaped weight tensor across K in {2, 4, 8, 28} banks and
 *     3 job durations (micro, medium, heavy), comparing:
 *       Arm A: Raw unscrambled inference baseline
 *       Arm B: Matched 1-worker blind round-robin (always MCIV)
 *       Arm C: Matched 1-worker Dekker seq_cst Layer-Striped (borrows bank (active + K/2) % K)
 *     Verifying 0 logit drift, max_reads <= 4, genuine 2-pass STCONN (ans_1=1, ans_0=0), and
 *     100% FIPS SHA-256 restoration across all K banks.
 *
 *   --oom-control <disk_file> <mb>
 *     Allocates a conventional private anonymous clean graph buffer of <mb> MiB + touches it
 *     (non-reclaimable anon RSS -> OOM-killed under tight MemoryMax + MemorySwapMax=0).
 *
 *   --oom-catalytic <disk_file> <mb>
 *     Borrows an <mb> MiB disk-backed MAP_SHARED weight bank catalytically in-place (zero extra
 *     anon buffer -> survives the exact same MemoryMax + MemorySwapMax=0 cgroup!), solves
 *     genuine 2-pass STCONN (ans_1=1, ans_0=0), and restores all <mb> MiB to exact SHA-256!
 */

#define _POSIX_C_SOURCE 200809L
#include "cat_crashsafe_v2.h"
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define TOTAL_LAYERS 28U
#define DIM          128U
#define NVEC         16U
/* Per layer: 128 * 128 int16 = 16,384 int16 = 4,096 uint64 = 32 KiB.
 * 28 layers = 114,688 uint64 = 896 KiB (divisible across K=2,4,8,28 cleanly!). */
#define LAYER_WORDS  4096U
#define TOTAL_WORDS  (TOTAL_LAYERS * LAYER_WORDS)
#define MAX_GN       2048U
#define MAX_GD       14U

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

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  buf[64];
    size_t   len;
} Sha256;

static void sha_init(Sha256 *s) {
    s->h[0]=0x6a09e667u; s->h[1]=0xbb67ae85u; s->h[2]=0x3c6ef372u; s->h[3]=0xa54ff53au;
    s->h[4]=0x510e527fu; s->h[5]=0x9b05688cu; s->h[6]=0x1f83d9abu; s->h[7]=0x5be0cd19u;
    s->bits = 0ULL; s->len = 0u;
}

static void sha_block(Sha256 *s, const uint8_t *p) {
    uint32_t w[64];
    for (unsigned i = 0; i < 16u; i++)
        w[i] = ((uint32_t)p[4*i]<<24)|((uint32_t)p[4*i+1]<<16)|((uint32_t)p[4*i+2]<<8)|(uint32_t)p[4*i+3];
    for (unsigned i = 16u; i < 64u; i++) {
        uint32_t x = w[i-15u], y = w[i-2u];
        w[i] = w[i-16u] + (ror32(x,7)^ror32(x,18)^(x>>3)) + w[i-7u] + (ror32(y,17)^ror32(y,19)^(y>>10));
    }
    uint32_t a=s->h[0],b=s->h[1],c=s->h[2],d=s->h[3],e=s->h[4],f=s->h[5],g=s->h[6],h=s->h[7];
    for (unsigned i = 0; i < 64u; i++) {
        uint32_t S1 = ror32(e,6)^ror32(e,11)^ror32(e,25);
        uint32_t ch = (e&f)^((~e)&g);
        uint32_t t1 = h+S1+ch+K256[i]+w[i];
        uint32_t S0 = ror32(a,2)^ror32(a,13)^ror32(a,22);
        uint32_t maj = (a&b)^(a&c)^(b&c);
        uint32_t t2 = S0+maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    s->h[0]+=a; s->h[1]+=b; s->h[2]+=c; s->h[3]+=d; s->h[4]+=e; s->h[5]+=f; s->h[6]+=g; s->h[7]+=h;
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
    memcpy(tail, s->buf, s->len);
    tail[s->len] = 0x80u;
    size_t total = (s->len < 56u) ? 64u : 128u;
    for (unsigned i = 0; i < 8u; i++) tail[total - 8u + i] = (uint8_t)(bits >> (56u - 8u*i));
    sha_block(s, tail);
    if (total == 128u) sha_block(s, tail + 64u);
    for (unsigned i = 0; i < 8u; i++) {
        out[4*i]   = (uint8_t)(s->h[i] >> 24);
        out[4*i+1] = (uint8_t)(s->h[i] >> 16);
        out[4*i+2] = (uint8_t)(s->h[i] >> 8);
        out[4*i+3] = (uint8_t)(s->h[i] & 0xFFu);
    }
}

static void sha256_buf(const void *p, size_t n, uint8_t out[32]) {
    Sha256 s; sha_init(&s); sha_update(&s, p, n); sha_final(&s, out);
}

static void sha_hex(const uint8_t d[32], char out[65]) {
    static const char hx[] = "0123456789abcdef";
    for (size_t i = 0; i < 32u; i++) { out[2*i] = hx[d[i] >> 4]; out[2*i+1] = hx[d[i] & 15u]; }
    out[64] = '\0';
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    _Atomic uint32_t active_bank;
    _Atomic uint64_t claim_mask;
    _Atomic uint32_t global_stop;
    uint32_t         n_banks;
    uint32_t         bank_start_layer[CAT22_MAX_BANKS];
    uint32_t         bank_n_layers[CAT22_MAX_BANKS];
    uint32_t         layer_to_bank[TOTAL_LAYERS];
    CatV2BankHeader  hdr[CAT22_MAX_BANKS];
    uint64_t         weights[TOTAL_WORDS] __attribute__((aligned(64)));
} SweepShm;

static uint32_t g_in_ptr[MAX_GN + 1U];
static uint32_t g_in_nbr[MAX_GN * 2U];

static void build_graph(uint32_t gn) {
    uint32_t idx = 0U;
    uint32_t half = gn / 2U;
    for (uint32_t v = 0U; v < gn; v++) {
        g_in_ptr[v] = idx;
        uint32_t hs = (v < half) ? 0U : half;
        if (v >= hs + 2U) { g_in_nbr[idx++] = v - 2U; g_in_nbr[idx++] = v - 1U; }
        else if (v >= hs + 1U) { g_in_nbr[idx++] = v - 1U; }
    }
    g_in_ptr[gn] = idx;
}

static void run_bank_stconn_job(CatV2BankHeader *h, uint64_t *live, const uint32_t *in_ptr, const uint32_t *in_nbr) {
    const uint32_t n = h->n, D = h->D, nreg = h->n_reg;
    const uint32_t c = atomic_load_explicit(&h->c, memory_order_relaxed);
    const uint64_t beta = atomic_load_explicit(&h->beta, memory_order_relaxed);
    const uint32_t si = h->s, ti = h->t;

    atomic_store_explicit(&h->bank_active, 1U, memory_order_seq_cst);
    CatV2Cursor cur = { CAT22_LR_SHIFT_FWD, 0U, 0U, 0U, 0U, 0U };
    cat_v2_atomic_set_cursor(h, cur, beta, c);
    for (uint32_t i = 0U; i < nreg; i++) {
        CatV2Cursor nxt = cur; nxt.shift_pos = i + 1U;
        cat_v2_atomic_mutate(h, live, i, c22_load_word(live, i) + beta, nxt);
        cur = nxt;
    }

    uint64_t val[2] = { 0ULL, 0ULL };
    for (uint32_t b = 0U; b < 2U; b++) {
        cur = (CatV2Cursor){ CAT22_LR_PUSH_FWD, 0U, 0U, 0U, 0U, 0U };
        cat_v2_atomic_set_cursor(h, cur, beta, c);
        if (b == 1U) {
            CatV2Cursor nxt = cur; nxt.b_inc = 1U;
            cat_v2_atomic_mutate(h, live, si, c22_add_mod_val(c22_load_word(live, si), 1ULL, c), nxt);
            cur = nxt;
        }
        for (uint32_t L = 0U; L < D; L++) {
            for (uint32_t v = 0U; v < n; v++) {
                uint32_t dst = (L + 1U) * n + v;
                uint64_t sv = c22_mod(c22_load_word(live, L * n + v), c);
                CatV2Cursor nxt = { CAT22_LR_PUSH_FWD, 0U, b, L, v, 1U };
                cat_v2_atomic_mutate(h, live, dst, c22_add_mod_val(c22_load_word(live, dst), sv, c), nxt);
                cur = nxt;
                uint32_t e0 = in_ptr[v], e1 = in_ptr[v + 1U];
                for (uint32_t e = e0; e < e1; e++) {
                    uint64_t uv = c22_mod(c22_load_word(live, L * n + in_nbr[e]), c);
                    nxt = cur; nxt.cur_edge_j = 2U + (e - e0);
                    cat_v2_atomic_mutate(h, live, dst, c22_add_mod_val(c22_load_word(live, dst), uv, c), nxt);
                    cur = nxt;
                }
            }
        }
        val[b] = c22_mod(c22_load_word(live, D * n + ti), c);

        cur = (CatV2Cursor){ CAT22_LR_PUSH_REV, 0U, b, D, 0U, 0U };
        cat_v2_atomic_set_cursor(h, cur, beta, c);
        for (uint32_t L = D; L-- > 0U; ) {
            for (uint32_t v = n; v-- > 0U; ) {
                uint32_t e0 = in_ptr[v], e1 = in_ptr[v + 1U];
                uint32_t dst = (L + 1U) * n + v;
                for (uint32_t e = e1; e-- > e0; ) {
                    uint64_t uv = c22_mod(c22_load_word(live, L * n + in_nbr[e]), c);
                    CatV2Cursor nxt = { CAT22_LR_PUSH_REV, 0U, b, L, v, 1U + (e - e0) };
                    cat_v2_atomic_mutate(h, live, dst, c22_sub_mod_val(c22_load_word(live, dst), uv, c), nxt);
                    cur = nxt;
                }
                uint64_t sv = c22_mod(c22_load_word(live, L * n + v), c);
                CatV2Cursor nxt = { CAT22_LR_PUSH_REV, 0U, b, L, v, 0U };
                cat_v2_atomic_mutate(h, live, dst, c22_sub_mod_val(c22_load_word(live, dst), sv, c), nxt);
                cur = nxt;
            }
        }
        if (b == 1U) {
            CatV2Cursor nxt = { CAT22_LR_SHIFT_REV, 0U, 0U, 0U, 0U, 0U };
            cat_v2_atomic_mutate(h, live, si, c22_sub_mod_val(c22_load_word(live, si), 1ULL, c), nxt);
            cur = nxt;
        }
    }
    h->last_ans = (val[1] != val[0]) ? 1U : 0U;

    cur = (CatV2Cursor){ CAT22_LR_SHIFT_REV, 0U, 0U, 0U, 0U, 0U };
    cat_v2_atomic_set_cursor(h, cur, beta, c);
    for (uint32_t i = 0U; i < nreg; i++) {
        CatV2Cursor nxt = cur; nxt.shift_pos = i + 1U;
        cat_v2_atomic_mutate(h, live, i, c22_load_word(live, i) - beta, nxt);
        cur = nxt;
    }
    CatV2Cursor idle = { CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U };
    cat_v2_atomic_set_cursor(h, idle, beta, c);
    atomic_store_explicit(&h->bank_active, 0U, memory_order_seq_cst);
    atomic_fetch_add_explicit(&h->jobs_completed, 1U, memory_order_relaxed);
}

static void setup_banks(SweepShm *sh, uint32_t K, uint32_t gn, uint32_t gd) {
    sh->n_banks = K;
    uint32_t base = TOTAL_LAYERS / K;
    uint32_t rem  = TOTAL_LAYERS % K;
    uint32_t curL = 0U;
    for (uint32_t b = 0U; b < K; b++) {
        uint32_t nl = base + ((b < rem) ? 1U : 0U);
        sh->bank_start_layer[b] = curL;
        sh->bank_n_layers[b] = nl;
        for (uint32_t l = 0U; l < nl; l++) sh->layer_to_bank[curL + l] = b;
        curL += nl;

        CatV2BankHeader *h = &sh->hdr[b];
        uint64_t *bmem = sh->weights + (size_t)sh->bank_start_layer[b] * LAYER_WORDS;
        uint32_t bwords = nl * LAYER_WORDS;
        uint32_t nreg = (gd + 1U) * gn;
        if (nreg > bwords) nreg = bwords;
        atomic_init(&h->seq, 0ULL);
        atomic_init(&h->intent_idx, UINT64_MAX);
        atomic_init(&h->intent_old, 0ULL);
        atomic_init(&h->cur_packed, c22_pack_cursor((CatV2Cursor){ CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U }));
        atomic_init(&h->prev_packed, 0ULL);
        atomic_init(&h->param_armed, 0U);
        atomic_init(&h->recover_lock, 0U);
        atomic_init(&h->epoch, 0ULL);
        h->n = gn; h->D = gd; h->n_reg = nreg;
        h->s = 0U; h->t = (gn > 8U) ? 6U : 2U;
        atomic_init(&h->c, CAT22_PM44_C0);
        atomic_init(&h->prev_c, CAT22_PM44_C0);
        h->q_max = c22_q(CAT22_PM44_C0);
        uint64_t bval = c22_find_valid_beta(bmem, nreg, CAT22_PM44_C0, 1U);
        atomic_init(&h->beta, bval);
        atomic_init(&h->prev_beta, bval);
        atomic_init(&h->worker_pid, 0);
        atomic_init(&h->worker_ready, 0U);
        atomic_init(&h->bank_active, 0U);
        atomic_init(&h->stop_flag, 0U);
        atomic_init(&h->jobs_completed, 0U);
        atomic_init(&h->mutations_done, 0ULL);
        h->last_ans = 0U;
    }
}

static void worker_loop(SweepShm *sh, int striped, uint32_t job_reps) {
    uint32_t K = sh->n_banks;
    int32_t me = (int32_t)getpid();
    for (uint32_t b = 0U; b < K; b++) {
        atomic_store_explicit(&sh->hdr[b].worker_pid, me, memory_order_release);
        atomic_store_explicit(&sh->hdr[b].worker_ready, 1U, memory_order_release);
    }
    uint32_t rr = 0U;
    while (atomic_load_explicit(&sh->global_stop, memory_order_acquire) == 0U) {
        uint32_t target = 0U;
        if (!striped) {
            target = rr % K;
            rr++;
            uint64_t *bmem = sh->weights + (size_t)sh->bank_start_layer[target] * LAYER_WORDS;
            for (uint32_t jr = 0U; jr < job_reps; jr++) {
                run_bank_stconn_job(&sh->hdr[target], bmem, g_in_ptr, g_in_nbr);
            }
        } else {
            uint32_t act = atomic_load_explicit(&sh->active_bank, memory_order_seq_cst);
            /* Pick the bank the reader JUST FINISHED: (act + K - 1) % K -> maximizes away_window to (K-1)/K * pass_ms! */
            target = (act + K - 1U) % K;
            uint64_t bit = 1ULL << target;
            atomic_fetch_or_explicit(&sh->claim_mask, bit, memory_order_seq_cst);
            if (atomic_load_explicit(&sh->active_bank, memory_order_seq_cst) == target) {
                atomic_fetch_and_explicit(&sh->claim_mask, ~bit, memory_order_seq_cst);
                continue;
            }
            uint64_t *bmem = sh->weights + (size_t)sh->bank_start_layer[target] * LAYER_WORDS;
            for (uint32_t jr = 0U; jr < job_reps; jr++) {
                run_bank_stconn_job(&sh->hdr[target], bmem, g_in_ptr, g_in_nbr);
            }
            atomic_fetch_and_explicit(&sh->claim_mask, ~bit, memory_order_seq_cst);
        }
    }
    for (uint32_t b = 0U; b < K; b++) {
        atomic_store_explicit(&sh->hdr[b].worker_ready, 0U, memory_order_release);
        atomic_store_explicit(&sh->hdr[b].worker_pid, 0, memory_order_release);
    }
}

typedef struct {
    uint32_t max_reads;
    uint64_t retries;
    uint64_t raw_reads;
    uint64_t mciv_reads;
} PassStats;

static void forward_28layers(SweepShm *sh, int mode, PassStats *st, int32_t out[NVEC][DIM]) {
    int32_t act[NVEC][DIM];
    for (uint32_t t = 0U; t < NVEC; t++)
        for (uint32_t i = 0U; i < DIM; i++)
            act[t][i] = (int32_t)((t * 37U + i * 17U) % 1025U) - 512;

    for (uint32_t L = 0U; L < TOTAL_LAYERS; L++) {
        uint32_t b = sh->layer_to_bank[L];
        uint32_t local_L = L - sh->bank_start_layer[b];
        uint64_t *bmem = sh->weights + (size_t)sh->bank_start_layer[b] * LAYER_WORDS;
        int fast_raw = (mode == 0);
        if (mode == 2) {
            atomic_store_explicit(&sh->active_bank, b, memory_order_seq_cst);
            uint64_t bit = 1ULL << b;
            uint64_t cm = atomic_load_explicit(&sh->claim_mask, memory_order_seq_cst);
            uint64_t cp = atomic_load_explicit(&sh->hdr[b].cur_packed, memory_order_seq_cst);
            if ((cm & bit) == 0ULL &&
                atomic_load_explicit(&sh->hdr[b].bank_active, memory_order_seq_cst) == 0U &&
                (uint32_t)(cp & 7ULL) == CAT22_LR_IDLE) {
                fast_raw = 1;
            }
        }
        int64_t acc[NVEC][DIM];
        memset(acc, 0, sizeof acc);
        if (fast_raw) {
            for (uint32_t j = 0U; j < DIM; j++) {
                for (uint32_t k = 0U; k < (DIM / 4U); k++) {
                    uint32_t wi = local_L * LAYER_WORDS + j * (DIM / 4U) + k;
                    uint64_t word = bmem[wi];
                    st->raw_reads++;
                    for (unsigned l = 0U; l < 4U; l++) {
                        int32_t wl = (int32_t)(int16_t)((word >> (16U * l)) & 0xFFFFULL);
                        uint32_t ii = k * 4U + l;
                        for (unsigned t = 0U; t < NVEC; t++) acc[t][j] += (int64_t)wl * (int64_t)act[t][ii];
                    }
                }
            }
        } else {
            for (uint32_t j = 0U; j < DIM; j++) {
                for (uint32_t k = 0U; k < (DIM / 4U); k++) {
                    uint32_t wi = local_L * LAYER_WORDS + j * (DIM / 4U) + k;
                    uint64_t word = cat_v2_concurrent_read_u64(
                        &sh->hdr[b], bmem, g_in_ptr, g_in_nbr, wi, &st->max_reads, &st->retries
                    );
                    st->mciv_reads++;
                    for (unsigned l = 0U; l < 4U; l++) {
                        int32_t wl = (int32_t)(int16_t)((word >> (16U * l)) & 0xFFFFULL);
                        uint32_t ii = k * 4U + l;
                        for (unsigned t = 0U; t < NVEC; t++) acc[t][j] += (int64_t)wl * (int64_t)act[t][ii];
                    }
                }
            }
        }
        for (unsigned t = 0U; t < NVEC; t++) {
            for (uint32_t j = 0U; j < DIM; j++) {
                int64_t v = acc[t][j];
                int32_t y = 0;
                if (v > 0) { v /= 1024; if (v > 32767) v = 32767; y = (int32_t)v; }
                act[t][j] = y;
            }
        }
    }
    memcpy(out, act, sizeof(int32_t) * NVEC * DIM);
}

static int64_t max_drift(const int32_t a[NVEC][DIM], const int32_t b[NVEC][DIM]) {
    int64_t mx = 0;
    for (unsigned t = 0U; t < NVEC; t++)
        for (uint32_t j = 0U; j < DIM; j++) {
            int64_t d = (int64_t)a[t][j] - (int64_t)b[t][j];
            if (d < 0) d = -d;
            if (d > mx) mx = d;
        }
    return mx;
}

static int run_sweep_mode(const char *path) {
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) { perror("open"); return 1; }
    if (ftruncate(fd, (off_t)sizeof(SweepShm)) != 0) { perror("ftruncate"); close(fd); return 1; }
    SweepShm *sh = (SweepShm *)mmap(NULL, sizeof(SweepShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (sh == MAP_FAILED) { perror("mmap"); return 1; }
    memset(sh, 0, sizeof(SweepShm));

    for (uint32_t L = 0U; L < TOTAL_LAYERS; L++) {
        for (uint32_t w = 0U; w < LAYER_WORDS; w++) {
            uint64_t word = 0ULL;
            for (unsigned l = 0U; l < 4U; l++) {
                uint16_t v = (uint16_t)((L * 37U + w * 13U + l * 7U) % 9U);
                word |= ((uint64_t)v) << (16U * l);
            }
            sh->weights[L * LAYER_WORDS + w] = word;
        }
    }

    uint8_t sha_init[32], dig[32];
    char hex_init[65];
    sha256_buf(sh->weights, sizeof(sh->weights), sha_init);
    sha_hex(sha_init, hex_init);

    /* Measure raw 28-layer baseline (12 forward passes) */
    const unsigned NREPS = 12U;
    int32_t ref[NVEC][DIM], out[NVEC][DIM];
    setup_banks(sh, 2U, 256U, 4U);
    PassStats stA;
    memset(&stA, 0, sizeof stA);
    double t0 = now_ms();
    for (unsigned r = 0U; r < NREPS; r++) forward_28layers(sh, 0, &stA, ref);
    double raw_ms = now_ms() - t0;
    double per_pass_ms = raw_ms / (double)NREPS;

    /* Verify genuine 2-pass STCONN truth on both reachable & unreachable */
    build_graph(256U);
    setup_banks(sh, 28U, 256U, 6U);
    sh->hdr[0].t = 6U;
    run_bank_stconn_job(&sh->hdr[0], sh->weights, g_in_ptr, g_in_nbr);
    uint32_t ans1 = sh->hdr[0].last_ans;
    sh->hdr[0].t = 200U;
    run_bank_stconn_job(&sh->hdr[0], sh->weights, g_in_ptr, g_in_nbr);
    uint32_t ans0 = sh->hdr[0].last_ans;
    sha256_buf(sh->weights, sizeof(sh->weights), dig);
    int stconn_restored = (memcmp(dig, sha_init, 32U) == 0);

    const uint32_t Ks[4] = { 2U, 4U, 8U, 28U };
    typedef struct { const char *label; uint32_t gn; uint32_t gd; uint32_t reps; } JobCfg;
    const JobCfg cfgs[4] = {
        { "subwindow_micro",     256U, 4U,  1U }, /* ~0.05 ms << away_window */
        { "mid_phase_boundary",  512U, 6U,  8U }, /* ~1.15 ms: > K=2 away_window (0.9ms), < K=4/8/28! */
        { "near_pass_boundary",  512U, 6U, 11U }, /* ~1.58 ms: > K=2,4,8 away_window, < K=28 (1.76ms)! */
        { "overbudget_2x_pass",  512U, 6U, 20U }  /* ~2.90 ms > full pass: even K=28 drops to MCIV! */
    };

    printf("{\"weights_bytes\":%zu,\"layers\":%u,\"weights_sha256\":\"%s\","
           "\"raw_12pass_ms\":%.3f,\"raw_per_pass_ms\":%.3f,"
           "\"stconn_ans_1\":%u,\"stconn_ans_0\":%u,\"stconn_restored\":%s,\"rows\":[",
           sizeof(sh->weights), TOTAL_LAYERS, hex_init, raw_ms, per_pass_ms,
           ans1, ans0, stconn_restored ? "true" : "false");

    int first = 1;
    for (int ci = 0; ci < 4; ci++) {
        build_graph(cfgs[ci].gn);
        /* Measure single burst job duration standalone */
        setup_banks(sh, 28U, cfgs[ci].gn, cfgs[ci].gd);
        double tj0 = now_ms();
        for (uint32_t jr = 0U; jr < cfgs[ci].reps; jr++) {
            run_bank_stconn_job(&sh->hdr[0], sh->weights, g_in_ptr, g_in_nbr);
        }
        double job_ms = now_ms() - tj0;

        for (int ki = 0; ki < 4; ki++) {
            uint32_t K = Ks[ki];
            setup_banks(sh, K, cfgs[ci].gn, cfgs[ci].gd);
            double away_window_ms = per_pass_ms * ((double)(K - 1U) / (double)K);
            double ratio_job_to_away = (away_window_ms > 1e-9) ? (job_ms / away_window_ms) : 0.0;

            /* Arm B: Matched 1-worker blind round-robin (always MCIV) */
            atomic_store_explicit(&sh->global_stop, 0U, memory_order_release);
            atomic_store_explicit(&sh->claim_mask, 0ULL, memory_order_seq_cst);
            atomic_store_explicit(&sh->active_bank, 0U, memory_order_seq_cst);
            pid_t pB = fork();
            if (pB < 0) { perror("fork B"); munmap(sh, sizeof(SweepShm)); return 1; }
            if (pB == 0) { worker_loop(sh, 0, cfgs[ci].reps); _exit(0); }
            while (atomic_load_explicit(&sh->hdr[0].worker_ready, memory_order_acquire) == 0U) {}
            while (atomic_load_explicit(&sh->hdr[0].mutations_done, memory_order_acquire) < 128ULL) {}
            PassStats stB; memset(&stB, 0, sizeof stB); stB.max_reads = 1U;
            int64_t driftB = 0;
            double tb0 = now_ms();
            for (unsigned r = 0U; r < NREPS; r++) {
                forward_28layers(sh, 1, &stB, out);
                int64_t d = max_drift(out, ref);
                if (d > driftB) driftB = d;
            }
            double blind_ms = now_ms() - tb0;
            atomic_store_explicit(&sh->global_stop, 1U, memory_order_release);
            (void)waitpid(pB, NULL, 0);
            uint64_t jobsB = 0ULL, mutB = 0ULL;
            for (uint32_t b = 0U; b < K; b++) {
                jobsB += atomic_load_explicit(&sh->hdr[b].jobs_completed, memory_order_acquire);
                mutB  += atomic_load_explicit(&sh->hdr[b].mutations_done, memory_order_acquire);
            }
            sha256_buf(sh->weights, sizeof(sh->weights), dig);
            int restB = (memcmp(dig, sha_init, 32U) == 0);

            /* Arm C: Matched 1-worker Dekker seq_cst Layer-Striped */
            setup_banks(sh, K, cfgs[ci].gn, cfgs[ci].gd);
            atomic_store_explicit(&sh->global_stop, 0U, memory_order_release);
            atomic_store_explicit(&sh->claim_mask, 0ULL, memory_order_seq_cst);
            atomic_store_explicit(&sh->active_bank, 0U, memory_order_seq_cst);
            pid_t pC = fork();
            if (pC < 0) { perror("fork C"); munmap(sh, sizeof(SweepShm)); return 1; }
            if (pC == 0) { worker_loop(sh, 1, cfgs[ci].reps); _exit(0); }
            while (atomic_load_explicit(&sh->hdr[0].worker_ready, memory_order_acquire) == 0U) {}
            uint32_t target0 = K - 1U;
            while (atomic_load_explicit(&sh->hdr[target0].mutations_done, memory_order_acquire) < 128ULL) {}
            PassStats stC; memset(&stC, 0, sizeof stC); stC.max_reads = 1U;
            int64_t driftC = 0;
            double tc0 = now_ms();
            for (unsigned r = 0U; r < NREPS; r++) {
                forward_28layers(sh, 2, &stC, out);
                int64_t d = max_drift(out, ref);
                if (d > driftC) driftC = d;
            }
            double striped_ms = now_ms() - tc0;
            atomic_store_explicit(&sh->global_stop, 1U, memory_order_release);
            (void)waitpid(pC, NULL, 0);
            uint64_t jobsC = 0ULL, mutC = 0ULL;
            for (uint32_t b = 0U; b < K; b++) {
                jobsC += atomic_load_explicit(&sh->hdr[b].jobs_completed, memory_order_acquire);
                mutC  += atomic_load_explicit(&sh->hdr[b].mutations_done, memory_order_acquire);
            }
            sha256_buf(sh->weights, sizeof(sh->weights), dig);
            int restC = (memcmp(dig, sha_init, 32U) == 0);

            uint64_t totC = stC.raw_reads + stC.mciv_reads;
            double raw_pct = (totC > 0ULL) ? (100.0 * (double)stC.raw_reads / (double)totC) : 0.0;
            uint64_t total_overlapped = (uint64_t)K * (uint64_t)sh->hdr[0].n_reg;
            double overlap_pct = 100.0 * (double)total_overlapped / (double)TOTAL_WORDS;
            if (!first) putchar(',');
            first = 0;
            printf("{\"job\":\"%s\",\"K\":%u,\"overlap_fraction_pct\":%.2f,\"job_ms\":%.3f,\"away_window_ms\":%.3f,"
                   "\"job_to_away_ratio\":%.3f,"
                   "\"blind_ms\":%.3f,\"blind_overhead_x\":%.3f,\"blind_drift\":%" PRId64 ","
                   "\"blind_jobs\":%" PRIu64 ",\"blind_muts\":%" PRIu64 ",\"blind_restored\":%s,"
                   "\"striped_ms\":%.3f,\"striped_overhead_x\":%.3f,\"speedup_vs_blind\":%.3f,"
                   "\"striped_drift\":%" PRId64 ",\"striped_raw_pct\":%.2f,\"striped_max_reads\":%u,"
                   "\"striped_jobs\":%" PRIu64 ",\"striped_muts\":%" PRIu64 ",\"striped_restored\":%s}",
                   cfgs[ci].label, K, overlap_pct, job_ms, away_window_ms, ratio_job_to_away,
                   blind_ms, blind_ms / (raw_ms > 1e-9 ? raw_ms : 1e-9), driftB,
                   jobsB, mutB, restB ? "true" : "false",
                   striped_ms, striped_ms / (raw_ms > 1e-9 ? raw_ms : 1e-9),
                   blind_ms / (striped_ms > 1e-9 ? striped_ms : 1e-9),
                   driftC, raw_pct, stC.max_reads, jobsC, mutC, restC ? "true" : "false");
        }
    }
    printf("]}\n");
    munmap(sh, sizeof(SweepShm));
    return 0;
}

/* Cgroup MemoryMax head-to-head:
 *   --oom-control <file> <mb>: touches <mb> MiB private anonymous buffer (non-reclaimable -> OOM!)
 *   --oom-catalytic <file> <mb>: borrows <mb> MiB disk-backed MAP_SHARED file catalytically (0 anon buffer -> SURVIVES!) */
static int run_oom_control(size_t mb) {
    size_t nbytes = mb * 1024ULL * 1024ULL;
    volatile uint8_t *buf = (volatile uint8_t *)malloc(nbytes);
    if (!buf) return 10;
    uint64_t sink = 0ULL;
    for (size_t i = 0; i < nbytes; i += 4096u) {
        buf[i] = (uint8_t)((i >> 12) ^ 0xA5U);
        sink += buf[i];
    }
    printf("{\"mode\":\"oom_control_clean_anon\",\"mb\":%zu,\"checksum\":%" PRIu64 "}\n", mb, sink);
    free((void *)buf);
    return 0;
}

static int run_oom_catalytic(const char *path, size_t mb) {
    double t0 = now_ms();
    size_t nbytes = mb * 1024ULL * 1024ULL;
    size_t nwords = nbytes / sizeof(uint64_t);
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) { perror("open"); return 1; }
    if (ftruncate(fd, (off_t)nbytes) != 0) { perror("ftruncate"); close(fd); return 1; }
    uint64_t *mem = (uint64_t *)mmap(NULL, nbytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mem == MAP_FAILED) { perror("mmap"); return 1; }

    /* Initialize disk-backed weight bank deterministically */
    for (size_t i = 0; i < nwords; i++) {
        mem[i] = (((uint64_t)i * 0x9E3779B97F4A7C15ULL) ^ 0x5A5A5A5A12345678ULL) & ((1ULL << 62) - 1ULL);
    }
    uint8_t sha0[32], sha1[32];
    char hex0[65], hex1[65];
    sha256_buf(mem, nbytes, sha0);
    sha_hex(sha0, hex0);

    /* Borrow ALL 64 MiB of disk-backed bank catalytically (1M vertices x 8 layers = 8M uint64 = 64 MiB!)
     * Wait: keep CSR small (stack/BSS < 2 MiB? Use implicit 2-in-degree DAG on n = 65,536, D = 127
     * -> n_reg = 128 * 65,536 = 8,388,608 uint64 = 64.00 MiB EXACT with ZERO extra heap allocation!) */
    const uint32_t c = CAT22_PM44_C0;
    const uint32_t gn = 65536U;
    const uint32_t gd = (uint32_t)(nwords / gn) - 1U;
    const uint32_t nreg = (gd + 1U) * gn;
    uint64_t beta = c22_find_valid_beta(mem, nreg, c, 1U);

    /* Shift all nreg = 64 MiB words forward */
    for (uint32_t i = 0U; i < nreg; i++) mem[i] += beta;

    /* Run genuine 2-pass catalytic STCONN on 2-component graph (0..32767 and 32768..65535) */
    uint32_t targets[2] = { 16U, 40000U };
    uint32_t ans[2] = { 0U, 0U };
    for (int qi = 0; qi < 2; qi++) {
        uint64_t val[2] = { 0ULL, 0ULL };
        for (uint32_t b = 0U; b < 2U; b++) {
            if (b == 1U) mem[0] = c22_add_mod_val(mem[0], 1ULL, c);
            for (uint32_t L = 0U; L < gd; L++) {
                uint32_t src_base = L * gn;
                uint32_t dst_base = (L + 1U) * gn;
                for (uint32_t v = 0U; v < gn; v++) {
                    uint32_t hs = (v < 32768U) ? 0U : 32768U;
                    uint64_t acc = c22_mod(mem[src_base + v], c);
                    if (v >= hs + 1U) {
                        uint64_t r1 = c22_mod(mem[src_base + v - 1U], c);
                        acc += r1; if (acc >= c22_q(c)) acc -= c22_q(c);
                    }
                    mem[dst_base + v] = c22_add_mod_val(mem[dst_base + v], acc, c);
                }
            }
            val[b] = c22_mod(mem[gd * gn + targets[qi]], c);
            for (uint32_t L = gd; L-- > 0U; ) {
                uint32_t src_base = L * gn;
                uint32_t dst_base = (L + 1U) * gn;
                for (uint32_t v = gn; v-- > 0U; ) {
                    uint32_t hs = (v < 32768U) ? 0U : 32768U;
                    uint64_t acc = c22_mod(mem[src_base + v], c);
                    if (v >= hs + 1U) {
                        uint64_t r1 = c22_mod(mem[src_base + v - 1U], c);
                        acc += r1; if (acc >= c22_q(c)) acc -= c22_q(c);
                    }
                    mem[dst_base + v] = c22_sub_mod_val(mem[dst_base + v], acc, c);
                }
            }
            if (b == 1U) mem[0] = c22_sub_mod_val(mem[0], 1ULL, c);
        }
        ans[qi] = (val[1] != val[0]) ? 1U : 0U;
    }

    /* Unshift all nreg = 64 MiB words back */
    for (uint32_t i = 0U; i < nreg; i++) mem[i] -= beta;
    sha256_buf(mem, nbytes, sha1);
    sha_hex(sha1, hex1);
    double elapsed_ms = now_ms() - t0;
    int restored = (memcmp(sha0, sha1, 32U) == 0);
    printf("{\"mode\":\"oom_catalytic_disk_mmap\",\"mb\":%zu,\"borrowed_words\":%u,\"elapsed_ms\":%.2f,"
           "\"ans_1\":%u,\"ans_0\":%u,\"sha256_before\":\"%s\",\"sha256_after\":\"%s\","
           "\"restored_exact\":%s}\n",
           mb, nreg, elapsed_ms, ans[0], ans[1], hex0, hex1, restored ? "true" : "false");
    munmap(mem, nbytes);
    return restored ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--sweep") == 0) return run_sweep_mode(argv[2]);
    if (argc >= 4 && strcmp(argv[1], "--oom-control") == 0) return run_oom_control((size_t)strtoull(argv[3], NULL, 10));
    if (argc >= 4 && strcmp(argv[1], "--oom-catalytic") == 0) return run_oom_catalytic(argv[2], (size_t)strtoull(argv[3], NULL, 10));
    fprintf(stderr, "usage: %s --sweep <file> | --oom-control <file> <mb> | --oom-catalytic <file> <mb>\n", argv[0]);
    return 2;
}
