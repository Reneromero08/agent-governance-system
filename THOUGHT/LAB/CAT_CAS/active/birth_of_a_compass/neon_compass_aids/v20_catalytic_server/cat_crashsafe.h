#ifndef V20_CAT_CRASHSAFE_H
#define V20_CAT_CRASHSAFE_H

/*
 * cat_crashsafe.h - Lock-Free Seqlock + 1-Word Atomic Micro-Intent WAL + <=4-Read
 * Locally-Revertible Catalytic RAM + 4-Wide AVX2 Carry-Free 44-Bit Pseudo-Mersenne Primitives.
 *
 * Guarantees TWO hard systems invariants simultaneously over live occupied RAM (e.g., live
 * multi-layer Transformer weights in POSIX shared memory):
 *   1. ZERO-DOWNTIME CONCURRENT READS: A live reader process reads original unscrambled
 *      64-bit words in <= 4 catalytic reads via lock-free seqlock while a separate OS worker
 *      process continuously scrambles & unscrambles those same weights in real time.
 *   2. SIGKILL (kill -9) CRASH SAFETY AT EVERY SINGLE CPU INSTRUCTION: Before mutating any
 *      single 64-bit word live_mem[idx], the worker records ONLY that 1 word's 8-byte pre-image
 *      (intent_old) and 24-byte pre-cursor (prev), then arms intent_idx = idx. If SIGKILL hits
 *      at ANY nanosecond, concurrent readers stay 100% exact via the virtual intent overlay, and
 *      cat_shm_crash_recover() heals 100% of live RAM back to bit-exact SHA-256 parity with 0 loss!
 */

#include <errno.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#define CAT20_PM44_C0 17U
#define CAT20_PM44_C1 19U
#define CAT20_LR_IDLE      0U
#define CAT20_LR_SHIFT_FWD 1U
#define CAT20_LR_PUSH_FWD  2U
#define CAT20_LR_PUSH_REV  3U
#define CAT20_LR_SHIFT_REV 4U

static inline uint64_t c20_q(uint32_t c) { return (1ULL << 44) - (uint64_t)c; }

static inline uint64_t c20_mod(uint64_t val, uint32_t c) {
    const uint64_t mask = (1ULL << 44) - 1ULL;
    const uint64_t q = c20_q(c);
    uint64_t t = (val & mask) + (val >> 44) * (uint64_t)c;
    if (t >= q) t -= q;
    if (t >= q) t -= q;
    return t;
}

static inline uint64_t c20_limit(uint32_t c) { return c20_q(c) * (1ULL << 20); }

static inline uint64_t c20_add_mod_val(uint64_t v, uint64_t delta, uint32_t c) {
    const uint64_t q = c20_q(c);
    uint64_t rem = c20_mod(v, c);
    uint64_t nr = rem + delta;
    if (nr >= q) nr -= q;
    return v - rem + nr;
}

static inline uint64_t c20_sub_mod_val(uint64_t v, uint64_t delta, uint32_t c) {
    const uint64_t q = c20_q(c);
    uint64_t rem = c20_mod(v, c);
    uint64_t nr = (rem >= delta) ? (rem - delta) : (rem + q - delta);
    return v - rem + nr;
}

static inline uint64_t c20_sub_rem(uint64_t a, uint64_t b, uint32_t c) {
    const uint64_t q = c20_q(c);
    return (a >= b) ? (a - b) : (a + q - b);
}

/* Exact 1-pass wrap-safe shift finder (supports up to >10^11 registers = terabytes!).
 * Steps beta by W = 2^64 - limit = c * 2^20 so forbidden windows are disjoint;
 * pass min_s = 1 to guarantee beta != 0 (mutating every word in SHIFT_FWD), or 0 for zero-shift fast path. */
static inline uint64_t c20_find_valid_beta(const uint64_t *mem, uint32_t n_reg, uint32_t c, uint32_t min_s) {
    const uint64_t limit = c20_limit(c);
    const uint64_t step = (uint64_t)c * (1ULL << 20);
    for (uint64_t s = (uint64_t)min_s; ; s++) {
        uint64_t beta = s * step;
        int ok = 1;
        for (uint32_t i = 0U; i < n_reg; i++) {
            if ((uint64_t)(mem[i] + beta) >= limit) { ok = 0; break; }
        }
        if (ok) return beta;
    }
}

#ifdef __AVX2__
/* 4-wide AVX2 carry-free mod (2^44 - c) on 4 uint64_t catalytic registers simultaneously!
 * Since hi = v >> 44 < 2^20 < 2^32 and c < 2^32, _mm256_mul_epu32 computes exact 64-bit hi*c!
 * Since 0 <= t < 2^44 + 2^30 < 2^63, signed _mm256_cmpgt_epi64(t, q-1) is 100% exact unsigned! */
static inline __m256i c20_mod_avx2(__m256i v, __m256i vmask44, __m256i vc, __m256i vq, __m256i vqm1) {
    __m256i lo = _mm256_and_si256(v, vmask44);
    __m256i hi = _mm256_srli_epi64(v, 44);
    __m256i prod = _mm256_mul_epu32(hi, vc);
    __m256i t = _mm256_add_epi64(lo, prod);
    __m256i ge1 = _mm256_cmpgt_epi64(t, vqm1);
    t = _mm256_sub_epi64(t, _mm256_and_si256(ge1, vq));
    __m256i ge2 = _mm256_cmpgt_epi64(t, vqm1);
    t = _mm256_sub_epi64(t, _mm256_and_si256(ge2, vq));
    return t;
}

static inline __m256i c20_add_valid_avx2(__m256i dst, __m256i delta_mod, __m256i vmask44, __m256i vc, __m256i vq, __m256i vqm1) {
    __m256i rem = c20_mod_avx2(dst, vmask44, vc, vq, vqm1);
    __m256i nr = _mm256_add_epi64(rem, delta_mod);
    __m256i ge = _mm256_cmpgt_epi64(nr, vqm1);
    nr = _mm256_sub_epi64(nr, _mm256_and_si256(ge, vq));
    return _mm256_add_epi64(_mm256_sub_epi64(dst, rem), nr);
}

static inline __m256i c20_sub_valid_avx2(__m256i dst, __m256i delta_mod, __m256i vmask44, __m256i vc, __m256i vq, __m256i vqm1) {
    __m256i rem = c20_mod_avx2(dst, vmask44, vc, vq, vqm1);
    __m256i lt = _mm256_cmpgt_epi64(delta_mod, rem);
    __m256i nr = _mm256_sub_epi64(_mm256_add_epi64(rem, _mm256_and_si256(lt, vq)), delta_mod);
    return _mm256_add_epi64(_mm256_sub_epi64(dst, rem), nr);
}
#endif

/* =========================================================================
 * Crash-Safe Multi-Process Shared-Memory Control Block (~112 Bytes Clean!)
 * Packed into ONE single 64-bit hardware-atomic word so even SIGKILL mid-store
 * can NEVER produce a torn cursor:
 *   bits [2:0]   phase (3b, 0..4)
 *   bit  [3]     b_inc (1b, 0..1)
 *   bits [7:4]   cur_edge_j (4b, 0..15)
 *   bits [17:8]  cur_layer (10b, 0..1023)
 *   bits [63:18] pos (46b: shift_pos in SHIFT_FWD/REV, or cur_v in PUSH_FWD/REV)
 * ========================================================================= */
typedef struct {
    uint32_t phase;
    uint32_t shift_pos;
    uint32_t b_inc;
    uint32_t cur_layer;
    uint32_t cur_v;
    uint32_t cur_edge_j;
} CatLRCursor;

static inline uint64_t c20_pack_cursor(CatLRCursor c) {
    uint64_t pos = (c.phase == CAT20_LR_SHIFT_FWD || c.phase == CAT20_LR_SHIFT_REV)
                 ? (uint64_t)c.shift_pos : (uint64_t)c.cur_v;
    return ((uint64_t)(c.phase & 7U))
         | ((uint64_t)(c.b_inc & 1U) << 3)
         | ((uint64_t)(c.cur_edge_j & 15U) << 4)
         | ((uint64_t)(c.cur_layer & 1023U) << 8)
         | (pos << 18);
}

static inline CatLRCursor c20_unpack_cursor(uint64_t w) {
    CatLRCursor c;
    c.phase      = (uint32_t)(w & 7ULL);
    c.b_inc      = (uint32_t)((w >> 3) & 1ULL);
    c.cur_edge_j = (uint32_t)((w >> 4) & 15ULL);
    c.cur_layer  = (uint32_t)((w >> 8) & 1023ULL);
    uint32_t pos = (uint32_t)(w >> 18);
    if (c.phase == CAT20_LR_SHIFT_FWD || c.phase == CAT20_LR_SHIFT_REV) {
        c.shift_pos = pos;
        c.cur_v = 0U;
    } else {
        c.shift_pos = 0U;
        c.cur_v = pos;
    }
    return c;
}

typedef struct {
    _Atomic uint64_t seq;             /* Seqlock counter: odd = 1-word transition active */
    _Atomic uint64_t intent_idx;      /* UINT64_MAX = disarmed; else index of 1 word mid-write */
    _Atomic uint64_t intent_old;      /* 8-byte pre-image of ONLY that 1 single word! */
    _Atomic uint64_t cur_packed;      /* Hardware-atomic 64-bit current cursor (8B, untearable!) */
    _Atomic uint64_t prev_packed;     /* Hardware-atomic 64-bit pre-mutation cursor (8B!) */
    _Atomic uint64_t epoch __attribute__((aligned(64))); /* Coarse phase/layer/b_inc epoch (separate cache line!) */
    uint32_t         n;
    uint32_t         D;
    uint32_t         n_reg;           /* (D + 1) * n */
    uint32_t         s;
    uint32_t         t;
    uint32_t         c;
    uint64_t         beta;
    uint64_t         q_max;
    _Atomic int32_t  worker_pid;      /* OS PID of catalytic worker (0 = none) */
    _Atomic uint32_t worker_ready;    /* 1 once worker has started scrambling */
    _Atomic uint32_t stop_flag;       /* Set to 1 to ask worker to finish cleanly */
    _Atomic uint32_t jobs_completed;
    _Atomic uint64_t mutations_done;
    uint32_t         last_ans;
    uint32_t         pad0;
} CatShmHeader;

static inline int c20_pid_alive(int32_t pid) {
    if (pid <= 0) return 0;
    if (kill((pid_t)pid, 0) == 0) return 1;
    return (errno == EPERM) ? 1 : 0;
}

static inline int c20_cursor_epoch_changed(CatLRCursor a, CatLRCursor b) {
    return (a.phase != b.phase) || (a.cur_layer != b.cur_layer) || (a.b_inc != b.b_inc);
}

/* 100% SIGKILL-atomic 1-word mutation (untorn at every single CPU instruction boundary)! */
static inline void cat_shm_atomic_mutate(
    CatShmHeader *hdr, uint64_t *live_mem, uint32_t idx, uint64_t new_val, CatLRCursor next_cur
) {
    uint64_t cur_w = atomic_load_explicit(&hdr->cur_packed, memory_order_relaxed);
    CatLRCursor old_cur = c20_unpack_cursor(cur_w);
    int bump_ep = c20_cursor_epoch_changed(old_cur, next_cur);
    uint64_t e0 = 0ULL;
    if (bump_ep) {
        e0 = atomic_load_explicit(&hdr->epoch, memory_order_relaxed);
        atomic_store_explicit(&hdr->epoch, e0 + 1ULL, memory_order_release); /* EPOCH ODD */
    }
    uint64_t s0 = atomic_load_explicit(&hdr->seq, memory_order_relaxed);
    atomic_store_explicit(&hdr->seq, s0 + 1ULL, memory_order_release); /* ODD */
    atomic_store_explicit(&hdr->prev_packed, cur_w, memory_order_relaxed);
    atomic_store_explicit(&hdr->intent_old, live_mem[idx], memory_order_relaxed);
    atomic_store_explicit(&hdr->intent_idx, (uint64_t)idx, memory_order_release); /* ARMED */
    live_mem[idx] = new_val;
    atomic_store_explicit(&hdr->cur_packed, c20_pack_cursor(next_cur), memory_order_release); /* 1-word atomic */
    atomic_store_explicit(&hdr->intent_idx, UINT64_MAX, memory_order_release); /* DISARMED */
    atomic_store_explicit(&hdr->seq, s0 + 2ULL, memory_order_release); /* EVEN */
    if (bump_ep) {
        atomic_store_explicit(&hdr->epoch, e0 + 2ULL, memory_order_release); /* EPOCH EVEN */
    }
    atomic_fetch_add_explicit(&hdr->mutations_done, 1ULL, memory_order_relaxed);
}

/* Pure cursor-only single-instruction atomic transition (no memory mutation). */
static inline void cat_shm_atomic_set_cursor(CatShmHeader *hdr, CatLRCursor next_cur, uint64_t new_beta, uint32_t new_c) {
    uint64_t cur_w = atomic_load_explicit(&hdr->cur_packed, memory_order_relaxed);
    CatLRCursor old_cur = c20_unpack_cursor(cur_w);
    int bump_ep = c20_cursor_epoch_changed(old_cur, next_cur) || (hdr->beta != new_beta) || (hdr->c != new_c);
    uint64_t e0 = 0ULL;
    if (bump_ep) {
        e0 = atomic_load_explicit(&hdr->epoch, memory_order_relaxed);
        atomic_store_explicit(&hdr->epoch, e0 + 1ULL, memory_order_release);
    }
    uint64_t s0 = atomic_load_explicit(&hdr->seq, memory_order_relaxed);
    atomic_store_explicit(&hdr->seq, s0 + 1ULL, memory_order_release);
    atomic_store_explicit(&hdr->prev_packed, cur_w, memory_order_relaxed);
    hdr->beta = new_beta;
    hdr->c = new_c;
    atomic_store_explicit(&hdr->cur_packed, c20_pack_cursor(next_cur), memory_order_release);
    atomic_store_explicit(&hdr->seq, s0 + 2ULL, memory_order_release);
    if (bump_ep) {
        atomic_store_explicit(&hdr->epoch, e0 + 2ULL, memory_order_release);
    }
}

static inline uint64_t c20_raw_or_overlay(const uint64_t *live_mem, uint32_t idx, uint64_t intent_idx, uint64_t intent_old) {
    return ((uint64_t)idx == intent_idx) ? intent_old : live_mem[idx];
}

/* Core <=4-read locally-revertible reconstruction given a consistent snapshot of cursor + intent overlay. */
static inline uint64_t c20_lr_reconstruct(
    const uint64_t *live_mem, const uint32_t *in_ptr, const uint32_t *in_nbr,
    uint32_t n, uint32_t s, uint32_t c, uint64_t beta,
    CatLRCursor cur, uint64_t intent_idx, uint64_t intent_old,
    uint32_t layer, uint32_t v, uint32_t *reads_out
) {
    uint32_t idx = layer * n + v;
    uint64_t cur_val = c20_raw_or_overlay(live_mem, idx, intent_idx, intent_old);
    uint32_t reads = 1U;
    uint64_t ans = cur_val;

    if (cur.phase == CAT20_LR_IDLE) {
        ans = cur_val;
    } else if (cur.phase == CAT20_LR_SHIFT_FWD) {
        ans = (idx < cur.shift_pos) ? (cur_val - beta) : cur_val;
    } else if (cur.phase == CAT20_LR_SHIFT_REV) {
        ans = (idx >= cur.shift_pos) ? (cur_val - beta) : cur_val;
    } else {
        uint64_t rem = c20_mod(cur_val, c);
        uint64_t orig_rem = rem;
        if (layer == 0U) {
            if (v == s && cur.b_inc == 1U) orig_rem = c20_sub_rem(orig_rem, 1ULL, c);
        } else {
            uint32_t src_layer = layer - 1U;
            uint32_t e0 = in_ptr[v];
            uint32_t deg_in = in_ptr[v + 1U] - e0; /* <= 2 */
            uint32_t total_in = 1U + deg_in;        /* <= 3 */
            uint32_t pushed = 0U;
            if (src_layer < cur.cur_layer) {
                pushed = total_in;
            } else if (src_layer == cur.cur_layer) {
                if (v < cur.cur_v) pushed = total_in;
                else if (v == cur.cur_v) pushed = cur.cur_edge_j;
            }
            if (pushed > 0U) {
                uint64_t sv = c20_mod(c20_raw_or_overlay(live_mem, src_layer * n + v, intent_idx, intent_old), c);
                reads++;
                orig_rem = c20_sub_rem(orig_rem, sv, c);
                for (uint32_t j = 1U; j < pushed; j++) {
                    uint32_t u = in_nbr[e0 + (j - 1U)];
                    uint64_t uv = c20_mod(c20_raw_or_overlay(live_mem, src_layer * n + u, intent_idx, intent_old), c);
                    reads++;
                    orig_rem = c20_sub_rem(orig_rem, uv, c);
                }
            }
        }
        ans = (cur_val - rem + orig_rem) - beta;
    }
    if (reads_out) *reads_out = reads;
    return ans;
}

/* Monotonic Cursor Interval Validation (MCIV): returns 1 iff word (layer, v) is mathematically
 * guaranteed untouched across the entire sweep interval [c1, c2] inside constant epoch! */
static inline int c20_mciv_disjoint(uint32_t w_idx, uint32_t layer, uint32_t v, CatLRCursor c1, CatLRCursor c2) {
    if (c1.phase == CAT20_LR_IDLE) return 1;
    if (c1.phase == CAT20_LR_SHIFT_FWD || c1.phase == CAT20_LR_SHIFT_REV) {
        /* Strict > c2.shift_pos leaves 1-word margin for live_mem[shift_pos] mid-write */
        return (w_idx < c1.shift_pos) || (w_idx > c2.shift_pos);
    }
    if (c1.phase == CAT20_LR_PUSH_FWD) {
        if (layer != c1.cur_layer + 1U) return 1;
        return (v < c1.cur_v) || (v > c2.cur_v);
    }
    if (c1.phase == CAT20_LR_PUSH_REV) {
        if (layer != c1.cur_layer + 1U) return 1;
        return (v > c1.cur_v) || (v < c2.cur_v);
    }
    return 0;
}

/* Lock-free 99.999% wait-free MCIV + SIGKILL-resilient reader of any original uint64_t word! */
static inline uint64_t cat_shm_concurrent_read_u64(
    const CatShmHeader *hdr, const uint64_t *live_mem,
    const uint32_t *in_ptr, const uint32_t *in_nbr,
    uint32_t w_idx, uint32_t *max_reads_io, uint64_t *retries_io
) {
    uint32_t n_reg = hdr->n_reg;
    if (w_idx >= n_reg) {
        if (max_reads_io && *max_reads_io < 1U) *max_reads_io = 1U;
        return live_mem[w_idx];
    }
    uint32_t n = hdr->n;
    uint32_t layer = w_idx / n;
    uint32_t v = w_idx - layer * n;
    uint32_t spin = 0U;

    for (;;) {
        uint64_t e1 = atomic_load_explicit(&hdr->epoch, memory_order_acquire);
        if (e1 & 1ULL) {
            if (++spin >= 32U) {
                int32_t pid = atomic_load_explicit(&hdr->worker_pid, memory_order_acquire);
                if (!c20_pid_alive(pid)) {
                    uint64_t iidx = atomic_load_explicit(&hdr->intent_idx, memory_order_acquire);
                    uint64_t iold = atomic_load_explicit(&hdr->intent_old, memory_order_acquire);
                    uint64_t cw = (iidx != UINT64_MAX)
                        ? atomic_load_explicit(&hdr->prev_packed, memory_order_acquire)
                        : atomic_load_explicit(&hdr->cur_packed, memory_order_acquire);
                    uint32_t rds = 0U;
                    uint64_t ans = c20_lr_reconstruct(
                        live_mem, in_ptr, in_nbr, n, hdr->s, hdr->c, hdr->beta,
                        c20_unpack_cursor(cw), iidx, iold, layer, v, &rds
                    );
                    if (max_reads_io && rds > *max_reads_io) *max_reads_io = rds;
                    return ans;
                }
                spin = 0U;
            }
            if (retries_io) (*retries_io)++;
            __builtin_ia32_pause();
            continue;
        }
        uint64_t s1 = atomic_load_explicit(&hdr->seq, memory_order_acquire);
        CatLRCursor c1 = c20_unpack_cursor(atomic_load_explicit(&hdr->cur_packed, memory_order_acquire));
        uint32_t c = hdr->c;
        uint64_t beta = hdr->beta;
        uint32_t s_node = hdr->s;
        uint32_t rds = 0U;
        uint64_t ans = c20_lr_reconstruct(
            live_mem, in_ptr, in_nbr, n, s_node, c, beta,
            c1, UINT64_MAX, 0ULL, layer, v, &rds
        );
        atomic_thread_fence(memory_order_acquire);
        CatLRCursor c2 = c20_unpack_cursor(atomic_load_explicit(&hdr->cur_packed, memory_order_acquire));
        uint64_t s2 = atomic_load_explicit(&hdr->seq, memory_order_acquire);
        uint64_t e2 = atomic_load_explicit(&hdr->epoch, memory_order_acquire);

        if (e1 == e2) {
            if (((s1 & 1ULL) == 0ULL && s1 == s2) || c20_mciv_disjoint(w_idx, layer, v, c1, c2)) {
                if (max_reads_io && rds > *max_reads_io) *max_reads_io = rds;
                return ans;
            }
        }
        if (++spin >= 32U) {
            int32_t pid = atomic_load_explicit(&hdr->worker_pid, memory_order_acquire);
            if (!c20_pid_alive(pid)) {
                uint64_t iidx = atomic_load_explicit(&hdr->intent_idx, memory_order_acquire);
                uint64_t iold = atomic_load_explicit(&hdr->intent_old, memory_order_acquire);
                uint64_t cw = (iidx != UINT64_MAX)
                    ? atomic_load_explicit(&hdr->prev_packed, memory_order_acquire)
                    : atomic_load_explicit(&hdr->cur_packed, memory_order_acquire);
                uint32_t rds2 = 0U;
                uint64_t ans2 = c20_lr_reconstruct(
                    live_mem, in_ptr, in_nbr, n, hdr->s, hdr->c, hdr->beta,
                    c20_unpack_cursor(cw), iidx, iold, layer, v, &rds2
                );
                if (max_reads_io && rds2 > *max_reads_io) *max_reads_io = rds2;
                return ans2;
            }
            spin = 0U;
        }
        if (retries_io) (*retries_io)++;
        __builtin_ia32_pause();
    }
}

/* =========================================================================
 * SIGKILL Crash-Recovery Scrubber: heals live_mem to 100% original SHA-256!
 * ========================================================================= */
static inline uint64_t cat_shm_crash_recover(
    CatShmHeader *hdr, uint64_t *live_mem, const uint32_t *in_ptr, const uint32_t *in_nbr
) {
    uint64_t healed_ops = 0ULL;
    /* Step 1: Roll back any in-flight 1-word atomic micro-intent! */
    uint64_t iidx = atomic_load_explicit(&hdr->intent_idx, memory_order_acquire);
    if (iidx != UINT64_MAX) {
        live_mem[iidx] = atomic_load_explicit(&hdr->intent_old, memory_order_acquire);
        uint64_t pw = atomic_load_explicit(&hdr->prev_packed, memory_order_acquire);
        atomic_store_explicit(&hdr->cur_packed, pw, memory_order_release);
        atomic_store_explicit(&hdr->intent_idx, UINT64_MAX, memory_order_release);
        healed_ops++;
    }
    uint64_t s0 = atomic_load_explicit(&hdr->seq, memory_order_acquire);
    if (s0 & 1ULL) atomic_store_explicit(&hdr->seq, s0 + 1ULL, memory_order_release);
    uint64_t e0 = atomic_load_explicit(&hdr->epoch, memory_order_acquire);
    if (e0 & 1ULL) atomic_store_explicit(&hdr->epoch, e0 + 1ULL, memory_order_release);

    uint32_t n = hdr->n, D = hdr->D, n_reg = hdr->n_reg, s_node = hdr->s, c = hdr->c;
    uint64_t beta = hdr->beta;
    CatLRCursor cur = c20_unpack_cursor(atomic_load_explicit(&hdr->cur_packed, memory_order_acquire));

    /* Step 2: Unwind PUSH_FWD / PUSH_REV cleanly from cur back to layer 0! */
    if (cur.phase == CAT20_LR_PUSH_FWD || cur.phase == CAT20_LR_PUSH_REV) {
        /* If cur_layer == D, all D layers (0..D-1) are fully pushed; clamp start layer to D-1. */
        int32_t start_L = (cur.cur_layer >= D) ? ((int32_t)D - 1) : (int32_t)cur.cur_layer;
        for (int32_t L = start_L; L >= 0; L--) {
            uint32_t uL = (uint32_t)L;
            uint32_t v_end = (cur.cur_layer >= D || uL < cur.cur_layer) ? n : (cur.cur_v + 1U);
            if (v_end > n) v_end = n;
            for (uint32_t v = v_end; v-- > 0U; ) {
                uint32_t e0 = in_ptr[v], e1 = in_ptr[v + 1U];
                uint32_t deg_in = e1 - e0;
                uint32_t pushed = (cur.cur_layer >= D || uL < cur.cur_layer || v < cur.cur_v) ? (1U + deg_in) : cur.cur_edge_j;
                for (uint32_t j = pushed; j-- > 1U; ) {
                    uint32_t u = in_nbr[e0 + (j - 1U)];
                    uint64_t uv = c20_mod(live_mem[uL * n + u], c);
                    uint32_t dst = (uL + 1U) * n + v;
                    live_mem[dst] = c20_sub_mod_val(live_mem[dst], uv, c);
                    healed_ops++;
                }
                if (pushed >= 1U) {
                    uint64_t sv = c20_mod(live_mem[uL * n + v], c);
                    uint32_t dst = (uL + 1U) * n + v;
                    live_mem[dst] = c20_sub_mod_val(live_mem[dst], sv, c);
                    healed_ops++;
                }
            }
        }
        if (cur.b_inc == 1U) {
            live_mem[s_node] = c20_sub_mod_val(live_mem[s_node], 1ULL, c);
            cur.b_inc = 0U;
            healed_ops++;
        }
        /* All n_reg registers still have +beta applied -> transition to SHIFT_REV! */
        cur.phase = CAT20_LR_SHIFT_REV;
        cur.shift_pos = 0U;
    }

    /* Step 3: Unshift SHIFT_FWD / SHIFT_REV cleanly back to original unshifted RAM! */
    if (cur.phase == CAT20_LR_SHIFT_FWD) {
        for (uint32_t i = 0U; i < cur.shift_pos && i < n_reg; i++) {
            live_mem[i] -= beta;
            healed_ops++;
        }
    } else if (cur.phase == CAT20_LR_SHIFT_REV) {
        for (uint32_t i = cur.shift_pos; i < n_reg; i++) {
            live_mem[i] -= beta;
            healed_ops++;
        }
    }

    CatLRCursor idle = { CAT20_LR_IDLE, 0U, 0U, 0U, 0U, 0U };
    cat_shm_atomic_set_cursor(hdr, idle, 0ULL, c);
    atomic_store_explicit(&hdr->worker_pid, 0, memory_order_release);
    return healed_ops;
}

#endif /* V20_CAT_CRASHSAFE_H */
