#ifndef NEO_CAT_CRASHSAFE_V2_H
#define NEO_CAT_CRASHSAFE_V2_H

/*
 * cat_crashsafe_v2.h - Hardened Multi-Bank Crash-Safe Catalytic Header (Wave 49A).
 *
 * Incorporates all concurrency and crash-safety fixes from V20/V21 auditing,
 * NEO-20261221225749, and the Wave 49 Go DeepSeek Flash adversarial review:
 *   1. Stable-sequence confirmed-death check (NEO Fix #1): dead-worker reads require
 *      !pid_alive(pid) (fail-closed: only ESRCH is dead) AND two identical seq_cst
 *      snapshots of (epoch, seq, cur_packed, intent_idx, param_armed).
 *   2. Armed-word & parameter-update preimage priority (NEO Fix #2 + Reviewer 1 Fix):
 *      - On confirmed death, armed intent_idx != UINT64_MAX selects (prev_packed, intent_old).
 *      - On confirmed death mid-set_cursor, armed param_armed != 0 selects
 *        (prev_packed, prev_beta, prev_c), closing the beta/c vs cur_packed crash window.
 *      - On live wait-free MCIV, +/-1 vertex margin + intent_idx guard closes v1's Step-6
 *        torn-read bug when cur_v advances inside atomic_mutate.
 *   3. ISO C11 race-free atomic payload & parameter accessors + portable seq_cst clean-bank
 *      validation (revalidating bank_active, epoch, seq, and cur_packed across seq_cst fence
 *      paired with writer seq_cst fence before live_mem mutation).
 *   4. Exclusive fail-closed crash recovery: refuses recovery if worker_pid is alive,
 *      acquires atomic CAS recover_lock, and holds epoch/seq ODD while repairing memory.
 *
 * Zero POSIX shm_open dependency: operates over any disk-backed MAP_SHARED mapping.
 */

#include <errno.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#define CAT22_PM44_C0      17U
#define CAT22_PM44_C1      19U
#define CAT22_LR_IDLE       0U
#define CAT22_LR_SHIFT_FWD  1U
#define CAT22_LR_PUSH_FWD   2U
#define CAT22_LR_PUSH_REV   3U
#define CAT22_LR_SHIFT_REV  4U
#define CAT22_MAX_BANKS    64U
#define CAT22_RECOVER_BUSY UINT64_MAX

static inline uint64_t c22_q(uint32_t c) { return (1ULL << 44) - (uint64_t)c; }

static inline uint64_t c22_mod(uint64_t val, uint32_t c) {
    const uint64_t mask = (1ULL << 44) - 1ULL;
    const uint64_t q = c22_q(c);
    uint64_t t = (val & mask) + (val >> 44) * (uint64_t)c;
    if (t >= q) t -= q;
    if (t >= q) t -= q;
    return t;
}

static inline uint64_t c22_limit(uint32_t c) { return c22_q(c) * (1ULL << 20); }

static inline uint64_t c22_add_mod_val(uint64_t v, uint64_t delta, uint32_t c) {
    const uint64_t q = c22_q(c);
    uint64_t rem = c22_mod(v, c);
    uint64_t nr = rem + delta;
    if (nr >= q) nr -= q;
    return v - rem + nr;
}

static inline uint64_t c22_sub_mod_val(uint64_t v, uint64_t delta, uint32_t c) {
    const uint64_t q = c22_q(c);
    uint64_t rem = c22_mod(v, c);
    uint64_t nr = (rem >= delta) ? (rem - delta) : (rem + q - delta);
    return v - rem + nr;
}

static inline uint64_t c22_sub_rem(uint64_t a, uint64_t b, uint32_t c) {
    const uint64_t q = c22_q(c);
    return (a >= b) ? (a - b) : (a + q - b);
}

static inline uint64_t c22_load_word(const uint64_t *mem, uint32_t idx) {
    return atomic_load_explicit((const _Atomic uint64_t *)&mem[idx], memory_order_relaxed);
}

static inline void c22_store_word(uint64_t *mem, uint32_t idx, uint64_t val) {
    atomic_store_explicit((_Atomic uint64_t *)&mem[idx], val, memory_order_relaxed);
}

static inline uint64_t c22_find_valid_beta(const uint64_t *mem, uint32_t n_reg, uint32_t c, uint32_t min_s) {
    const uint64_t limit = c22_limit(c);
    const uint64_t step = (uint64_t)c * (1ULL << 20);
    for (uint64_t s = (uint64_t)min_s; ; s++) {
        uint64_t beta = s * step;
        int ok = 1;
        for (uint32_t i = 0U; i < n_reg; i++) {
            if ((uint64_t)(c22_load_word(mem, i) + beta) >= limit) { ok = 0; break; }
        }
        if (ok) return beta;
    }
}

typedef struct {
    uint32_t phase;
    uint32_t shift_pos;
    uint32_t b_inc;
    uint32_t cur_layer;
    uint32_t cur_v;
    uint32_t cur_edge_j;
} CatV2Cursor;

/* Preconditions: cur_edge_j <= 15 (deg_in <= 14), cur_layer <= 1023, pos <= UINT32_MAX. */
static inline uint64_t c22_pack_cursor(CatV2Cursor c) {
    uint64_t pos = (c.phase == CAT22_LR_SHIFT_FWD || c.phase == CAT22_LR_SHIFT_REV)
                 ? (uint64_t)c.shift_pos : (uint64_t)c.cur_v;
    return ((uint64_t)(c.phase & 7U))
         | ((uint64_t)(c.b_inc & 1U) << 3)
         | ((uint64_t)(c.cur_edge_j & 15U) << 4)
         | ((uint64_t)(c.cur_layer & 1023U) << 8)
         | (pos << 18);
}

static inline CatV2Cursor c22_unpack_cursor(uint64_t w) {
    CatV2Cursor c;
    c.phase      = (uint32_t)(w & 7ULL);
    c.b_inc      = (uint32_t)((w >> 3) & 1ULL);
    c.cur_edge_j = (uint32_t)((w >> 4) & 15ULL);
    c.cur_layer  = (uint32_t)((w >> 8) & 1023ULL);
    uint32_t pos = (uint32_t)(w >> 18);
    if (c.phase == CAT22_LR_SHIFT_FWD || c.phase == CAT22_LR_SHIFT_REV) {
        c.shift_pos = pos;
        c.cur_v = 0U;
    } else {
        c.shift_pos = 0U;
        c.cur_v = pos;
    }
    return c;
}

typedef struct {
    _Atomic uint64_t seq;
    _Atomic uint64_t intent_idx;
    _Atomic uint64_t intent_old;
    _Atomic uint64_t cur_packed;
    _Atomic uint64_t prev_packed;
    _Atomic uint32_t param_armed;
    _Atomic uint32_t recover_lock;
    _Atomic uint64_t beta;
    _Atomic uint64_t prev_beta;
    _Atomic uint32_t c;
    _Atomic uint32_t prev_c;
    _Atomic uint64_t epoch __attribute__((aligned(64)));
    uint32_t         n;
    uint32_t         D;
    uint32_t         n_reg;
    uint32_t         s;
    uint32_t         t;
    uint64_t         q_max;
    _Atomic int32_t  worker_pid;
    _Atomic uint32_t worker_ready;
    _Atomic uint32_t bank_active;
    _Atomic uint32_t stop_flag;
    _Atomic uint32_t jobs_completed;
    uint32_t         last_ans;
    _Atomic uint64_t mutations_done;
} CatV2BankHeader;

static inline void c22_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    atomic_signal_fence(memory_order_seq_cst);
#endif
}

/* Fail-closed PID liveness check: only pid <= 0 or errno == ESRCH is treated as dead. */
static inline int c22_pid_alive(int32_t pid) {
    if (pid <= 0) return 0;
    if (kill((pid_t)pid, 0) == 0) return 1;
    return (errno == ESRCH) ? 0 : 1;
}

static inline int c22_cursor_epoch_changed(CatV2Cursor a, CatV2Cursor b) {
    return (a.phase != b.phase) || (a.cur_layer != b.cur_layer) || (a.b_inc != b.b_inc);
}

static inline void cat_v2_atomic_mutate(
    CatV2BankHeader *hdr, uint64_t *live_mem, uint32_t idx, uint64_t new_val, CatV2Cursor next_cur
) {
    uint64_t cur_w = atomic_load_explicit(&hdr->cur_packed, memory_order_relaxed);
    CatV2Cursor old_cur = c22_unpack_cursor(cur_w);
    int bump_ep = c22_cursor_epoch_changed(old_cur, next_cur);
    uint64_t e0 = 0ULL;
    if (bump_ep) {
        e0 = atomic_load_explicit(&hdr->epoch, memory_order_relaxed);
        atomic_store_explicit(&hdr->epoch, e0 + 1ULL, memory_order_seq_cst);
    }
    uint64_t s0 = atomic_load_explicit(&hdr->seq, memory_order_relaxed);
    atomic_store_explicit(&hdr->seq, s0 + 1ULL, memory_order_seq_cst);
    atomic_store_explicit(&hdr->prev_packed, cur_w, memory_order_relaxed);
    atomic_store_explicit(&hdr->intent_old, c22_load_word(live_mem, idx), memory_order_relaxed);
    atomic_store_explicit(&hdr->intent_idx, (uint64_t)idx, memory_order_seq_cst);
    /* seq_cst barrier prevents payload store from hoisting before seq/epoch/intent stores on ARM64 */
    atomic_thread_fence(memory_order_seq_cst);
    c22_store_word(live_mem, idx, new_val);
    atomic_thread_fence(memory_order_seq_cst);
    atomic_store_explicit(&hdr->cur_packed, c22_pack_cursor(next_cur), memory_order_seq_cst);
    atomic_store_explicit(&hdr->intent_idx, UINT64_MAX, memory_order_seq_cst);
    atomic_store_explicit(&hdr->seq, s0 + 2ULL, memory_order_seq_cst);
    if (bump_ep) {
        atomic_store_explicit(&hdr->epoch, e0 + 2ULL, memory_order_seq_cst);
    }
    atomic_fetch_add_explicit(&hdr->mutations_done, 1ULL, memory_order_relaxed);
}

static inline void cat_v2_atomic_set_cursor(
    CatV2BankHeader *hdr, CatV2Cursor next_cur, uint64_t new_beta, uint32_t new_c
) {
    uint64_t cur_w = atomic_load_explicit(&hdr->cur_packed, memory_order_relaxed);
    uint64_t old_beta = atomic_load_explicit(&hdr->beta, memory_order_relaxed);
    uint32_t old_c = atomic_load_explicit(&hdr->c, memory_order_relaxed);
    CatV2Cursor old_cur = c22_unpack_cursor(cur_w);
    int param_chg = (old_beta != new_beta) || (old_c != new_c);
    int bump_ep = c22_cursor_epoch_changed(old_cur, next_cur) || param_chg;
    uint64_t e0 = 0ULL;
    if (bump_ep) {
        e0 = atomic_load_explicit(&hdr->epoch, memory_order_relaxed);
        atomic_store_explicit(&hdr->epoch, e0 + 1ULL, memory_order_seq_cst);
    }
    uint64_t s0 = atomic_load_explicit(&hdr->seq, memory_order_relaxed);
    atomic_store_explicit(&hdr->seq, s0 + 1ULL, memory_order_seq_cst);
    atomic_store_explicit(&hdr->prev_packed, cur_w, memory_order_relaxed);
    atomic_store_explicit(&hdr->prev_beta, old_beta, memory_order_relaxed);
    atomic_store_explicit(&hdr->prev_c, old_c, memory_order_relaxed);
    if (param_chg) {
        atomic_store_explicit(&hdr->param_armed, 1U, memory_order_seq_cst);
        atomic_store_explicit(&hdr->beta, new_beta, memory_order_relaxed);
        atomic_store_explicit(&hdr->c, new_c, memory_order_relaxed);
    }
    atomic_thread_fence(memory_order_seq_cst);
    atomic_store_explicit(&hdr->cur_packed, c22_pack_cursor(next_cur), memory_order_seq_cst);
    if (param_chg) {
        atomic_store_explicit(&hdr->param_armed, 0U, memory_order_seq_cst);
    }
    atomic_store_explicit(&hdr->seq, s0 + 2ULL, memory_order_seq_cst);
    if (bump_ep) {
        atomic_store_explicit(&hdr->epoch, e0 + 2ULL, memory_order_seq_cst);
    }
}

static inline uint64_t c22_raw_or_overlay(const uint64_t *live_mem, uint32_t idx, uint64_t iidx, uint64_t iold) {
    return ((uint64_t)idx == iidx) ? iold : c22_load_word(live_mem, idx);
}

static inline uint64_t c22_lr_reconstruct(
    const uint64_t *live_mem, const uint32_t *in_ptr, const uint32_t *in_nbr,
    uint32_t n, uint32_t s, uint32_t c, uint64_t beta,
    CatV2Cursor cur, uint64_t iidx, uint64_t iold,
    uint32_t layer, uint32_t v, uint32_t *reads_out
) {
    uint32_t idx = layer * n + v;
    uint64_t cur_val = c22_raw_or_overlay(live_mem, idx, iidx, iold);
    uint32_t reads = 1U;
    uint64_t ans = cur_val;

    if (cur.phase == CAT22_LR_IDLE) {
        ans = cur_val;
    } else if (cur.phase == CAT22_LR_SHIFT_FWD) {
        ans = (idx < cur.shift_pos) ? (cur_val - beta) : cur_val;
    } else if (cur.phase == CAT22_LR_SHIFT_REV) {
        ans = (idx >= cur.shift_pos) ? (cur_val - beta) : cur_val;
    } else {
        uint64_t rem = c22_mod(cur_val, c);
        uint64_t orig_rem = rem;
        if (layer == 0U) {
            if (v == s && cur.b_inc == 1U) orig_rem = c22_sub_rem(orig_rem, 1ULL, c);
        } else {
            uint32_t src_layer = layer - 1U;
            uint32_t e0 = in_ptr[v];
            uint32_t total_in = 1U + (in_ptr[v + 1U] - e0);
            uint32_t pushed = 0U;
            if (src_layer < cur.cur_layer) {
                pushed = total_in;
            } else if (src_layer == cur.cur_layer) {
                if (v < cur.cur_v) pushed = total_in;
                else if (v == cur.cur_v) pushed = cur.cur_edge_j;
            }
            if (pushed > 0U) {
                uint64_t sv = c22_mod(c22_raw_or_overlay(live_mem, src_layer * n + v, iidx, iold), c);
                reads++;
                orig_rem = c22_sub_rem(orig_rem, sv, c);
                for (uint32_t j = 1U; j < pushed; j++) {
                    uint32_t u = in_nbr[e0 + (j - 1U)];
                    uint64_t uv = c22_mod(c22_raw_or_overlay(live_mem, src_layer * n + u, iidx, iold), c);
                    reads++;
                    orig_rem = c22_sub_rem(orig_rem, uv, c);
                }
            }
        }
        ans = (cur_val - rem + orig_rem) - beta;
    }
    if (reads_out) *reads_out = reads;
    return ans;
}

static inline int c22_mciv_disjoint(uint32_t w_idx, uint32_t layer, uint32_t v, CatV2Cursor c1, CatV2Cursor c2) {
    if (c1.phase == CAT22_LR_IDLE) return 1;
    if (c1.phase == CAT22_LR_SHIFT_FWD || c1.phase == CAT22_LR_SHIFT_REV) {
        return (w_idx < c1.shift_pos) || (w_idx > c2.shift_pos);
    }
    if (c1.phase == CAT22_LR_PUSH_FWD) {
        if (layer != c1.cur_layer + 1U) return 1;
        return (v < c1.cur_v) || (v > c2.cur_v + 1U);
    }
    if (c1.phase == CAT22_LR_PUSH_REV) {
        if (layer != c1.cur_layer + 1U) return 1;
        return (v > c1.cur_v) || (v + 1U < c2.cur_v);
    }
    return 0;
}

/* Confirmed-dead-worker stable snapshot helper (NEO Fix #1 + #2 + set_cursor param_armed fix). */
static inline int c22_try_dead_worker_read(
    const CatV2BankHeader *hdr, const uint64_t *live_mem,
    const uint32_t *in_ptr, const uint32_t *in_nbr,
    uint32_t n, uint32_t layer, uint32_t v,
    uint64_t *out_val, uint32_t *reads_out
) {
    if (atomic_load_explicit(&hdr->recover_lock, memory_order_seq_cst) != 0U) return 0;
    int32_t pid1 = atomic_load_explicit(&hdr->worker_pid, memory_order_seq_cst);
    if (c22_pid_alive(pid1)) return 0;

    uint64_t e1 = atomic_load_explicit(&hdr->epoch, memory_order_seq_cst);
    uint64_t s1 = atomic_load_explicit(&hdr->seq, memory_order_seq_cst);
    uint64_t iidx1 = atomic_load_explicit(&hdr->intent_idx, memory_order_seq_cst);
    uint64_t iold1 = atomic_load_explicit(&hdr->intent_old, memory_order_seq_cst);
    uint32_t parm1 = atomic_load_explicit(&hdr->param_armed, memory_order_seq_cst);
    uint64_t cur1 = atomic_load_explicit(&hdr->cur_packed, memory_order_seq_cst);
    uint64_t prev1 = atomic_load_explicit(&hdr->prev_packed, memory_order_seq_cst);
    uint64_t beta1 = parm1 ? atomic_load_explicit(&hdr->prev_beta, memory_order_seq_cst)
                           : atomic_load_explicit(&hdr->beta, memory_order_seq_cst);
    uint32_t c1 = parm1 ? atomic_load_explicit(&hdr->prev_c, memory_order_seq_cst)
                        : atomic_load_explicit(&hdr->c, memory_order_seq_cst);

    /* Confirm PID still dead & sequence/control words strictly unchanged */
    int32_t pid2 = atomic_load_explicit(&hdr->worker_pid, memory_order_seq_cst);
    if (pid2 != pid1 || c22_pid_alive(pid2)) return 0;
    if (atomic_load_explicit(&hdr->recover_lock, memory_order_seq_cst) != 0U) return 0;
    uint64_t e2 = atomic_load_explicit(&hdr->epoch, memory_order_seq_cst);
    uint64_t s2 = atomic_load_explicit(&hdr->seq, memory_order_seq_cst);
    uint64_t iidx2 = atomic_load_explicit(&hdr->intent_idx, memory_order_seq_cst);
    uint32_t parm2 = atomic_load_explicit(&hdr->param_armed, memory_order_seq_cst);
    uint64_t cur2 = atomic_load_explicit(&hdr->cur_packed, memory_order_seq_cst);
    if (e1 != e2 || s1 != s2 || iidx1 != iidx2 || parm1 != parm2 || cur1 != cur2) return 0;

    uint64_t chosen_cur = (iidx1 != UINT64_MAX || parm1 != 0U) ? prev1 : cur1;
    uint32_t rds = 0U;
    uint64_t ans = c22_lr_reconstruct(
        live_mem, in_ptr, in_nbr, n, hdr->s, c1, beta1,
        c22_unpack_cursor(chosen_cur), iidx1, iold1, layer, v, &rds
    );
    if (atomic_load_explicit(&hdr->recover_lock, memory_order_seq_cst) != 0U ||
        atomic_load_explicit(&hdr->seq, memory_order_seq_cst) != s1 ||
        atomic_load_explicit(&hdr->epoch, memory_order_seq_cst) != e1 ||
        atomic_load_explicit(&hdr->intent_idx, memory_order_seq_cst) != iidx1 ||
        atomic_load_explicit(&hdr->param_armed, memory_order_seq_cst) != parm1 ||
        atomic_load_explicit(&hdr->cur_packed, memory_order_seq_cst) != cur1) {
        return 0;
    }
    *out_val = ans;
    if (reads_out) *reads_out = rds;
    return 1;
}

static inline uint64_t cat_v2_concurrent_read_u64(
    const CatV2BankHeader *hdr, const uint64_t *live_mem,
    const uint32_t *in_ptr, const uint32_t *in_nbr,
    uint32_t w_idx, uint32_t *max_reads_io, uint64_t *retries_io
) {
    uint32_t n_reg = hdr->n_reg;
    if (w_idx >= n_reg) {
        if (max_reads_io && *max_reads_io < 1U) *max_reads_io = 1U;
        return c22_load_word(live_mem, w_idx);
    }

    /* Portable C11 seq_cst clean-bank fast path (revalidates bank_active, epoch, seq, cur_packed) */
    uint64_t fe1 = atomic_load_explicit(&hdr->epoch, memory_order_seq_cst);
    uint64_t fs1 = atomic_load_explicit(&hdr->seq, memory_order_seq_cst);
    if ((fe1 & 1ULL) == 0ULL && (fs1 & 1ULL) == 0ULL &&
        atomic_load_explicit(&hdr->bank_active, memory_order_seq_cst) == 0U) {
        uint64_t fcp = atomic_load_explicit(&hdr->cur_packed, memory_order_seq_cst);
        if ((uint32_t)(fcp & 7ULL) == CAT22_LR_IDLE) {
            uint64_t val = c22_load_word(live_mem, w_idx);
            atomic_thread_fence(memory_order_seq_cst);
            if (atomic_load_explicit(&hdr->bank_active, memory_order_seq_cst) == 0U &&
                atomic_load_explicit(&hdr->cur_packed, memory_order_seq_cst) == fcp &&
                atomic_load_explicit(&hdr->seq, memory_order_seq_cst) == fs1 &&
                atomic_load_explicit(&hdr->epoch, memory_order_seq_cst) == fe1) {
                if (max_reads_io && *max_reads_io < 1U) *max_reads_io = 1U;
                return val;
            }
        }
    }

    uint32_t n = hdr->n;
    uint32_t layer = w_idx / n;
    uint32_t v = w_idx - layer * n;
    uint32_t spin = 0U;

    for (;;) {
        uint64_t e1 = atomic_load_explicit(&hdr->epoch, memory_order_seq_cst);
        if (e1 & 1ULL) {
            if (++spin >= 32U) {
                uint64_t ans_d = 0ULL;
                uint32_t rds_d = 0U;
                if (c22_try_dead_worker_read(hdr, live_mem, in_ptr, in_nbr, n, layer, v, &ans_d, &rds_d)) {
                    if (max_reads_io && rds_d > *max_reads_io) *max_reads_io = rds_d;
                    return ans_d;
                }
                spin = 0U;
            }
            if (retries_io) (*retries_io)++;
            c22_cpu_relax();
            continue;
        }
        uint64_t s1 = atomic_load_explicit(&hdr->seq, memory_order_seq_cst);
        uint64_t iidx1 = atomic_load_explicit(&hdr->intent_idx, memory_order_seq_cst);
        uint32_t parm1 = atomic_load_explicit(&hdr->param_armed, memory_order_seq_cst);
        CatV2Cursor c1 = c22_unpack_cursor(atomic_load_explicit(&hdr->cur_packed, memory_order_seq_cst));
        uint32_t c = atomic_load_explicit(&hdr->c, memory_order_relaxed);
        uint64_t beta = atomic_load_explicit(&hdr->beta, memory_order_relaxed);
        uint32_t s_node = hdr->s;
        uint32_t rds = 0U;
        uint64_t ans = c22_lr_reconstruct(
            live_mem, in_ptr, in_nbr, n, s_node, c, beta,
            c1, UINT64_MAX, 0ULL, layer, v, &rds
        );
        atomic_thread_fence(memory_order_seq_cst);
        CatV2Cursor c2 = c22_unpack_cursor(atomic_load_explicit(&hdr->cur_packed, memory_order_seq_cst));
        uint64_t iidx2 = atomic_load_explicit(&hdr->intent_idx, memory_order_seq_cst);
        uint32_t parm2 = atomic_load_explicit(&hdr->param_armed, memory_order_seq_cst);
        uint64_t s2 = atomic_load_explicit(&hdr->seq, memory_order_seq_cst);
        uint64_t e2 = atomic_load_explicit(&hdr->epoch, memory_order_seq_cst);

        if (e1 == e2 && parm1 == 0U && parm2 == 0U) {
            int clean_seq = ((s1 & 1ULL) == 0ULL && s1 == s2);
            int safe_mciv = (iidx1 != (uint64_t)w_idx && iidx2 != (uint64_t)w_idx &&
                             c22_mciv_disjoint(w_idx, layer, v, c1, c2));
            if (clean_seq || safe_mciv) {
                if (max_reads_io && rds > *max_reads_io) *max_reads_io = rds;
                return ans;
            }
        }
        if (++spin >= 32U) {
            uint64_t ans_d = 0ULL;
            uint32_t rds_d = 0U;
            if (c22_try_dead_worker_read(hdr, live_mem, in_ptr, in_nbr, n, layer, v, &ans_d, &rds_d)) {
                if (max_reads_io && rds_d > *max_reads_io) *max_reads_io = rds_d;
                return ans_d;
            }
            spin = 0U;
        }
        if (retries_io) (*retries_io)++;
        c22_cpu_relax();
    }
}

/* Exclusive fail-closed crash recovery:
 * Returns CAT22_RECOVER_BUSY (UINT64_MAX) if worker_pid is still alive or another recoverer
 * holds recover_lock; otherwise heals live_mem to exact original SHA-256 and resets header. */
static inline uint64_t cat_v2_crash_recover(
    CatV2BankHeader *hdr, uint64_t *live_mem, const uint32_t *in_ptr, const uint32_t *in_nbr
) {
    if (c22_pid_alive(atomic_load_explicit(&hdr->worker_pid, memory_order_seq_cst))) {
        return CAT22_RECOVER_BUSY;
    }
    uint32_t expected = 0U;
    if (!atomic_compare_exchange_strong_explicit(
            &hdr->recover_lock, &expected, 1U, memory_order_seq_cst, memory_order_seq_cst)) {
        return CAT22_RECOVER_BUSY;
    }
    if (c22_pid_alive(atomic_load_explicit(&hdr->worker_pid, memory_order_seq_cst))) {
        atomic_store_explicit(&hdr->recover_lock, 0U, memory_order_seq_cst);
        return CAT22_RECOVER_BUSY;
    }

    /* Hold epoch and seq ODD during repair so concurrent readers cannot accept mixed state */
    uint64_t e0 = atomic_load_explicit(&hdr->epoch, memory_order_seq_cst);
    if ((e0 & 1ULL) == 0ULL) { e0++; atomic_store_explicit(&hdr->epoch, e0, memory_order_seq_cst); }
    uint64_t s0 = atomic_load_explicit(&hdr->seq, memory_order_seq_cst);
    if ((s0 & 1ULL) == 0ULL) { s0++; atomic_store_explicit(&hdr->seq, s0, memory_order_seq_cst); }

    uint64_t healed_ops = 0ULL;
    uint32_t parm = atomic_load_explicit(&hdr->param_armed, memory_order_seq_cst);
    if (parm != 0U) {
        uint64_t pb = atomic_load_explicit(&hdr->prev_beta, memory_order_seq_cst);
        uint32_t pc = atomic_load_explicit(&hdr->prev_c, memory_order_seq_cst);
        uint64_t pw = atomic_load_explicit(&hdr->prev_packed, memory_order_seq_cst);
        atomic_store_explicit(&hdr->beta, pb, memory_order_seq_cst);
        atomic_store_explicit(&hdr->c, pc, memory_order_seq_cst);
        atomic_store_explicit(&hdr->cur_packed, pw, memory_order_seq_cst);
        atomic_store_explicit(&hdr->param_armed, 0U, memory_order_seq_cst);
        healed_ops++;
    }
    uint64_t iidx = atomic_load_explicit(&hdr->intent_idx, memory_order_seq_cst);
    if (iidx != UINT64_MAX) {
        c22_store_word(live_mem, (uint32_t)iidx, atomic_load_explicit(&hdr->intent_old, memory_order_seq_cst));
        uint64_t pw = atomic_load_explicit(&hdr->prev_packed, memory_order_seq_cst);
        atomic_store_explicit(&hdr->cur_packed, pw, memory_order_seq_cst);
        atomic_store_explicit(&hdr->intent_idx, UINT64_MAX, memory_order_seq_cst);
        healed_ops++;
    }

    uint32_t n = hdr->n, D = hdr->D, n_reg = hdr->n_reg, s_node = hdr->s;
    uint32_t c = atomic_load_explicit(&hdr->c, memory_order_seq_cst);
    uint64_t beta = atomic_load_explicit(&hdr->beta, memory_order_seq_cst);
    CatV2Cursor cur = c22_unpack_cursor(atomic_load_explicit(&hdr->cur_packed, memory_order_seq_cst));

    if (cur.phase == CAT22_LR_PUSH_FWD || cur.phase == CAT22_LR_PUSH_REV) {
        int32_t start_L = (cur.cur_layer >= D) ? ((int32_t)D - 1) : (int32_t)cur.cur_layer;
        for (int32_t L = start_L; L >= 0; L--) {
            uint32_t uL = (uint32_t)L;
            uint32_t v_end = (cur.cur_layer >= D || uL < cur.cur_layer) ? n : (cur.cur_v + 1U);
            if (v_end > n) v_end = n;
            for (uint32_t v = v_end; v-- > 0U; ) {
                uint32_t e0p = in_ptr[v], e1p = in_ptr[v + 1U];
                uint32_t deg_in = e1p - e0p;
                uint32_t pushed = (cur.cur_layer >= D || uL < cur.cur_layer || v < cur.cur_v)
                                ? (1U + deg_in) : cur.cur_edge_j;
                for (uint32_t j = pushed; j-- > 1U; ) {
                    uint32_t u = in_nbr[e0p + (j - 1U)];
                    uint64_t uv = c22_mod(c22_load_word(live_mem, uL * n + u), c);
                    uint32_t dst = (uL + 1U) * n + v;
                    c22_store_word(live_mem, dst, c22_sub_mod_val(c22_load_word(live_mem, dst), uv, c));
                    healed_ops++;
                }
                if (pushed >= 1U) {
                    uint64_t sv = c22_mod(c22_load_word(live_mem, uL * n + v), c);
                    uint32_t dst = (uL + 1U) * n + v;
                    c22_store_word(live_mem, dst, c22_sub_mod_val(c22_load_word(live_mem, dst), sv, c));
                    healed_ops++;
                }
            }
        }
        if (cur.b_inc == 1U) {
            c22_store_word(live_mem, s_node, c22_sub_mod_val(c22_load_word(live_mem, s_node), 1ULL, c));
            cur.b_inc = 0U;
            healed_ops++;
        }
        cur.phase = CAT22_LR_SHIFT_REV;
        cur.shift_pos = 0U;
    }
    if (cur.phase == CAT22_LR_SHIFT_FWD) {
        for (uint32_t i = 0U; i < cur.shift_pos && i < n_reg; i++) {
            c22_store_word(live_mem, i, c22_load_word(live_mem, i) - beta);
            healed_ops++;
        }
    } else if (cur.phase == CAT22_LR_SHIFT_REV) {
        for (uint32_t i = cur.shift_pos; i < n_reg; i++) {
            c22_store_word(live_mem, i, c22_load_word(live_mem, i) - beta);
            healed_ops++;
        }
    }

    CatV2Cursor idle = { CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U };
    atomic_store_explicit(&hdr->beta, 0ULL, memory_order_seq_cst);
    atomic_store_explicit(&hdr->c, c, memory_order_seq_cst);
    atomic_store_explicit(&hdr->cur_packed, c22_pack_cursor(idle), memory_order_seq_cst);
    atomic_store_explicit(&hdr->bank_active, 0U, memory_order_seq_cst);
    atomic_store_explicit(&hdr->worker_pid, 0, memory_order_seq_cst);
    atomic_store_explicit(&hdr->seq, s0 + 1ULL, memory_order_seq_cst);
    atomic_store_explicit(&hdr->epoch, e0 + 1ULL, memory_order_seq_cst);
    atomic_store_explicit(&hdr->recover_lock, 0U, memory_order_seq_cst);
    return healed_ops;
}

#endif /* NEO_CAT_CRASHSAFE_V2_H */
