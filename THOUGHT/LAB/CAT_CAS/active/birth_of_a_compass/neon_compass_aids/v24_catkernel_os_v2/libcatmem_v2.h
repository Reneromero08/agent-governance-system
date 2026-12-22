#ifndef V24_LIBCATMEM_V2_H
#define V24_LIBCATMEM_V2_H

/*
 * libcatmem_v2.h - Grand Unification V24 Unified Crash-Safe Phenom-Portable Catalytic OS Kernel.
 *
 * Unites ALL verified catalytic foundations into ONE pure C11 header (zero AVX/AVX2/BMI2,
 * zero /dev/shm, zero CUDA SDK dependency):
 *   1. Hardened Multi-Bank Crash-Safe MCIV (`../neo_catalytic_bridge/cat_crashsafe_v2.h`, Wave 49A):
 *      - Stable-sequence confirmed-death snapshots (NEO Fix #1)
 *      - Armed intent_idx AND mid-set_cursor param_armed (prev_beta, prev_c) preimage rollback
 *      - ISO C11 atomic payload/parameter accessors + portable seq_cst clean-bank validation
 *      - Exclusive fail-closed crash recovery (recover_lock CAS + ESRCH-only dead-PID check)
 *   2. Portable V23 Catalytic Kernel (`../v23_catkernel_libcatmem/libcatmem.h`):
 *      - Simultaneous 3-Tenant Orthogonal CRT Stacking (q0=16381, q1=16369, q2=120)
 *      - 3-Level Recursive Nested Catalytic Borrowing (`CatKernelPool`)
 *      - 11-Opcode Reversible Catalytic Bytecode VM (`cat_vm_exec`)
 *      - Clean-Tile ReLU + Zero-Log Fixed-Point RevNet
 *   3. OS-Level Disk-Backed MAP_SHARED Multi-Bank Real Weight Slab (`CatOsSlab`):
 *      - Zero POSIX shm_open / /dev/shm (operates over regular disk-backed files in scratch)
 *      - Read-only GGUF/raw-checkpoint attachment (`cat_os_load_readonly_slice`) so original
 *        model checkpoints (e.g. NEO Qwen3.5-2B BF16 GGUF) stay 100% read-only
 *      - Concurrent crash-safe BF16 matvec row reader (`cat_os_read_bf16_row`) + multi-bank
 *        borrower (`cat_os_borrow_bank_job`) with deterministic fault-injection hooks for
 *        all 6 active crash phases (SHIFT_FWD, PUSH_FWD, PUSH_REV, SHIFT_REV, armed intent_idx,
 *        and armed param_armed mid-set_cursor)!
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <fcntl.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../neo_catalytic_bridge/cat_crashsafe_v2.h"
#include "../v23_catkernel_libcatmem/libcatmem.h"

#define CAT24_MAX_BANKS       32U
#define CAT24_FAULT_NONE       0U
#define CAT24_FAULT_SHIFT_FWD  1U
#define CAT24_FAULT_PUSH_FWD   2U
#define CAT24_FAULT_PUSH_REV   3U
#define CAT24_FAULT_SHIFT_REV  4U
#define CAT24_FAULT_INTENT     5U
#define CAT24_FAULT_PARAM      6U

typedef struct {
    uint64_t        magic;
    uint32_t        n_banks;
    uint32_t        bank_words;
    uint32_t        graph_n;
    uint32_t        graph_D;
    uint32_t        pad[2];
    CatV2BankHeader banks[CAT24_MAX_BANKS];
} CatOsSuperblock;

typedef struct {
    int              fd;
    size_t           map_bytes;
    void            *map_base;
    CatOsSuperblock *sb;
    uint64_t        *payload_base;
} CatOsSlab;

static inline size_t c24_align4096(size_t x) {
    return (x + 4095U) & ~(size_t)4095U;
}

static inline uint64_t *cat_os_bank_ptr(CatOsSlab *slab, uint32_t bank_id) {
    return slab->payload_base + (size_t)bank_id * (size_t)slab->sb->bank_words;
}

static inline const uint64_t *cat_os_bank_cptr(const CatOsSlab *slab, uint32_t bank_id) {
    return slab->payload_base + (size_t)bank_id * (size_t)slab->sb->bank_words;
}

/* Create and map a pure disk-backed MAP_SHARED multi-bank slab (ZERO /dev/shm!). */
static inline int cat_os_create_disk_slab(
    CatOsSlab *slab, const char *disk_path, uint32_t n_banks, uint32_t bank_words,
    uint32_t graph_n, uint32_t graph_D, uint32_t s_node, uint32_t t_node
) {
    memset(slab, 0, sizeof(*slab));
    slab->fd = -1;
    if (n_banks == 0U || n_banks > CAT24_MAX_BANKS) return -1;
    if ((size_t)graph_n * (size_t)(graph_D + 1U) > (size_t)bank_words) return -2;

    size_t hdr_bytes = c24_align4096(sizeof(CatOsSuperblock));
    size_t pay_bytes = (size_t)n_banks * (size_t)bank_words * sizeof(uint64_t);
    size_t total = c24_align4096(hdr_bytes + pay_bytes);

    int fd = open(disk_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) return -3;
    if (ftruncate(fd, (off_t)total) != 0) {
        close(fd);
        return -4;
    }
    void *base = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return -5;
    }

    memset(base, 0, hdr_bytes);
    slab->fd = fd;
    slab->map_bytes = total;
    slab->map_base = base;
    slab->sb = (CatOsSuperblock *)base;
    slab->payload_base = (uint64_t *)((uint8_t *)base + hdr_bytes);

    slab->sb->magic = 0x43415432344F5356ULL; /* "CAT24OSV" */
    slab->sb->n_banks = n_banks;
    slab->sb->bank_words = bank_words;
    slab->sb->graph_n = graph_n;
    slab->sb->graph_D = graph_D;

    uint32_t n_reg = graph_n * (graph_D + 1U);
    CatV2Cursor idle = { CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U };
    for (uint32_t b = 0U; b < n_banks; b++) {
        CatV2BankHeader *h = &slab->sb->banks[b];
        atomic_store_explicit(&h->seq, 0ULL, memory_order_relaxed);
        atomic_store_explicit(&h->intent_idx, UINT64_MAX, memory_order_relaxed);
        atomic_store_explicit(&h->intent_old, 0ULL, memory_order_relaxed);
        atomic_store_explicit(&h->cur_packed, c22_pack_cursor(idle), memory_order_relaxed);
        atomic_store_explicit(&h->prev_packed, c22_pack_cursor(idle), memory_order_relaxed);
        atomic_store_explicit(&h->param_armed, 0U, memory_order_relaxed);
        atomic_store_explicit(&h->recover_lock, 0U, memory_order_relaxed);
        atomic_store_explicit(&h->beta, 0ULL, memory_order_relaxed);
        atomic_store_explicit(&h->prev_beta, 0ULL, memory_order_relaxed);
        atomic_store_explicit(&h->c, CAT22_PM44_C0, memory_order_relaxed);
        atomic_store_explicit(&h->prev_c, CAT22_PM44_C0, memory_order_relaxed);
        atomic_store_explicit(&h->epoch, 0ULL, memory_order_relaxed);
        h->n = graph_n;
        h->D = graph_D;
        h->n_reg = n_reg;
        h->s = s_node;
        h->t = t_node;
        h->q_max = c22_q(CAT22_PM44_C0);
        atomic_store_explicit(&h->worker_pid, 0, memory_order_relaxed);
        atomic_store_explicit(&h->worker_ready, 0U, memory_order_relaxed);
        atomic_store_explicit(&h->bank_active, 0U, memory_order_relaxed);
        atomic_store_explicit(&h->stop_flag, 0U, memory_order_relaxed);
        atomic_store_explicit(&h->jobs_completed, 0U, memory_order_relaxed);
        h->last_ans = 0U;
        atomic_store_explicit(&h->mutations_done, 0ULL, memory_order_relaxed);
    }
    atomic_thread_fence(memory_order_seq_cst);
    return 0;
}

/* Read-only checkpoint loader: copies a slice from an O_RDONLY weight file (raw or GGUF)
 * into the disk-backed MAP_SHARED slab without ever opening the original file for write! */
static inline int cat_os_load_readonly_slice(
    CatOsSlab *slab, const char *ckpt_path, uint64_t byte_offset, size_t n_bytes, int *is_gguf_out
) {
    size_t max_bytes = (size_t)slab->sb->n_banks * (size_t)slab->sb->bank_words * sizeof(uint64_t);
    if (n_bytes > max_bytes) return -1;
    int fd = open(ckpt_path, O_RDONLY);
    if (fd < 0) return -2;
    uint8_t magic4[4] = {0, 0, 0, 0};
    ssize_t mh = pread(fd, magic4, 4, 0);
    if (is_gguf_out) {
        *is_gguf_out = (mh == 4 && magic4[0] == 'G' && magic4[1] == 'G' &&
                        magic4[2] == 'U' && magic4[3] == 'F') ? 1 : 0;
    }
    uint8_t *dst = (uint8_t *)slab->payload_base;
    size_t done = 0U;
    while (done < n_bytes) {
        ssize_t r = pread(fd, dst + done, n_bytes - done, (off_t)(byte_offset + done));
        if (r <= 0) { close(fd); return -3; }
        done += (size_t)r;
    }
    close(fd);
    atomic_thread_fence(memory_order_seq_cst);
    return 0;
}

static inline void cat_os_close_slab(CatOsSlab *slab) {
    if (slab->map_base && slab->map_bytes > 0U) {
        munmap(slab->map_base, slab->map_bytes);
    }
    if (slab->fd >= 0) close(slab->fd);
    memset(slab, 0, sizeof(*slab));
    slab->fd = -1;
}

/* Exact BF16 -> FP32 bit conversion (zero AVX, pure portable IEEE-754 uint32 bit shift). */
static inline float c24_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Concurrent crash-safe BF16 dot-product row reader over a live borrowed bank!
 * Each uint64_t word packs 4 BF16 weights -> processes 4*n_u64_words weights per row.
 * When bypass_protect == 0, uses Neon Wave 49A cat_v2_concurrent_read_u64 (0 drift!).
 * When bypass_protect != 0, reads raw live_mem directly (negative control for attribution!). */
static inline double cat_os_read_bf16_row(
    const CatOsSlab *slab, uint32_t bank_id,
    const uint32_t *in_ptr, const uint32_t *in_nbr,
    uint32_t word_offset, uint32_t n_u64_words, const float *x_f32,
    int bypass_protect, uint32_t *max_reads_io, uint64_t *retries_io
) {
    const CatV2BankHeader *hdr = &slab->sb->banks[bank_id];
    const uint64_t *mem = cat_os_bank_cptr(slab, bank_id);
    double acc = 0.0;
    for (uint32_t i = 0U; i < n_u64_words; i++) {
        uint32_t widx = word_offset + i;
        uint64_t w = bypass_protect
                   ? c22_load_word(mem, widx)
                   : cat_v2_concurrent_read_u64(hdr, mem, in_ptr, in_nbr, widx, max_reads_io, retries_io);
        float w0 = c24_bf16_to_f32((uint16_t)(w & 0xFFFFULL));
        float w1 = c24_bf16_to_f32((uint16_t)((w >> 16) & 0xFFFFULL));
        float w2 = c24_bf16_to_f32((uint16_t)((w >> 32) & 0xFFFFULL));
        float w3 = c24_bf16_to_f32((uint16_t)((w >> 48) & 0xFFFFULL));
        uint32_t base = i * 4U;
        acc += (double)w0 * (double)x_f32[base + 0U];
        acc += (double)w1 * (double)x_f32[base + 1U];
        acc += (double)w2 * (double)x_f32[base + 2U];
        acc += (double)w3 * (double)x_f32[base + 3U];
    }
    return acc;
}

/* Execute one full crash-safe catalytic STCONN job over bank_id using hardened cat_crashsafe_v2.h!
 * If fault_mode != CAT24_FAULT_NONE, intentionally halts/kills the worker inside that exact
 * active window (after signalling worker_ready = 2) so the parent can verify live dead-worker
 * reads, bypass failure, and exclusive cat_v2_crash_recover healing! */
static inline int cat_os_borrow_bank_job(
    CatOsSlab *slab, uint32_t bank_id,
    const uint32_t *in_ptr, const uint32_t *in_nbr,
    uint32_t prime_c, uint32_t fault_mode, uint32_t *ans_out
) {
    CatV2BankHeader *hdr = &slab->sb->banks[bank_id];
    uint64_t *mem = cat_os_bank_ptr(slab, bank_id);
    uint32_t n = hdr->n, D = hdr->D, n_reg = hdr->n_reg, s_node = hdr->s, t_node = hdr->t;

    uint64_t beta = c22_find_valid_beta(mem, n_reg, prime_c, 1U);
    uint64_t orig_t_rem = c22_mod(c22_load_word(mem, D * n + t_node) + beta, prime_c);

    atomic_store_explicit(&hdr->worker_pid, (int32_t)getpid(), memory_order_seq_cst);
    atomic_store_explicit(&hdr->bank_active, 1U, memory_order_seq_cst);
    atomic_thread_fence(memory_order_seq_cst);

    /* Phase 1: SHIFT_FWD (add beta to every register in bank) */
    CatV2Cursor cur = { CAT22_LR_SHIFT_FWD, 0U, 0U, 0U, 0U, 0U };
    cat_v2_atomic_set_cursor(hdr, cur, beta, prime_c);

    if (fault_mode == CAT24_FAULT_PARAM) {
        /* Arm a real mid-set_cursor (param_armed=1) crash window with mismatched beta/c! */
        uint64_t e0 = atomic_load_explicit(&hdr->epoch, memory_order_relaxed);
        uint64_t s0 = atomic_load_explicit(&hdr->seq, memory_order_relaxed);
        atomic_store_explicit(&hdr->epoch, e0 + 1ULL, memory_order_seq_cst);
        atomic_store_explicit(&hdr->seq, s0 + 1ULL, memory_order_seq_cst);
        atomic_store_explicit(&hdr->prev_packed, c22_pack_cursor(cur), memory_order_relaxed);
        atomic_store_explicit(&hdr->prev_beta, beta, memory_order_relaxed);
        atomic_store_explicit(&hdr->prev_c, prime_c, memory_order_relaxed);
        atomic_store_explicit(&hdr->param_armed, 1U, memory_order_seq_cst);
        atomic_store_explicit(&hdr->beta, beta + 0x123456780000ULL, memory_order_relaxed);
        atomic_store_explicit(&hdr->c, CAT22_PM44_C1, memory_order_relaxed);
        atomic_thread_fence(memory_order_seq_cst);
        atomic_store_explicit(&hdr->worker_ready, 2U, memory_order_seq_cst);
        for (;;) pause();
    }

    for (uint32_t i = 0U; i < n_reg; i++) {
        CatV2Cursor nxt = { CAT22_LR_SHIFT_FWD, i + 1U, 0U, 0U, 0U, 0U };
        uint64_t nv = c22_load_word(mem, i) + beta;
        cat_v2_atomic_mutate(hdr, mem, i, nv, nxt);
        if (fault_mode == CAT24_FAULT_SHIFT_FWD && i == n_reg / 2U) {
            atomic_store_explicit(&hdr->worker_ready, 2U, memory_order_seq_cst);
            for (;;) pause();
        }
    }

    /* Inject +1 at source vertex s_node on layer 0 */
    cur.phase = CAT22_LR_PUSH_FWD; cur.shift_pos = 0U; cur.b_inc = 0U;
    cur.cur_layer = 0U; cur.cur_v = 0U; cur.cur_edge_j = 0U;
    cat_v2_atomic_set_cursor(hdr, cur, beta, prime_c);
    {
        CatV2Cursor nxt = cur; nxt.b_inc = 1U;
        uint64_t nv = c22_add_mod_val(c22_load_word(mem, s_node), 1ULL, prime_c);
        cat_v2_atomic_mutate(hdr, mem, s_node, nv, nxt);
        cur = nxt;
    }

    /* Phase 2: PUSH_FWD across D layers */
    for (uint32_t L = 0U; L < D; L++) {
        for (uint32_t v = 0U; v < n; v++) {
            uint32_t e0 = in_ptr[v], e1 = in_ptr[v + 1U];
            uint32_t total_in = 1U + (e1 - e0);
            /* Pre-set cursor to (L, v, 0) cleanly */
            CatV2Cursor cv = { CAT22_LR_PUSH_FWD, 0U, 1U, L, v, 0U };
            cat_v2_atomic_set_cursor(hdr, cv, beta, prime_c);
            uint32_t dst = (L + 1U) * n + v;

            /* Edge 0: self-loop (L, v) -> (L+1, v) */
            uint64_t sv = c22_mod(c22_load_word(mem, L * n + v), prime_c);
            CatV2Cursor nxt = { CAT22_LR_PUSH_FWD, 0U, 1U, L, v, 1U };
            if (total_in == 1U) {
                if (v + 1U < n) { nxt.cur_v = v + 1U; nxt.cur_edge_j = 0U; }
                else { nxt.cur_layer = L + 1U; nxt.cur_v = 0U; nxt.cur_edge_j = 0U; }
            }
            if (fault_mode == CAT24_FAULT_INTENT && L == D / 2U && v == n / 2U) {
                /* Arm real intent_idx mid-mutation crash window! */
                uint64_t old_w = c22_load_word(mem, dst);
                uint64_t s0 = atomic_load_explicit(&hdr->seq, memory_order_relaxed);
                atomic_store_explicit(&hdr->seq, s0 + 1ULL, memory_order_seq_cst);
                atomic_store_explicit(&hdr->prev_packed, c22_pack_cursor(cv), memory_order_relaxed);
                atomic_store_explicit(&hdr->intent_old, old_w, memory_order_relaxed);
                atomic_store_explicit(&hdr->intent_idx, (uint64_t)dst, memory_order_seq_cst);
                atomic_thread_fence(memory_order_seq_cst);
                c22_store_word(mem, dst, c22_add_mod_val(old_w, sv, prime_c));
                atomic_thread_fence(memory_order_seq_cst);
                atomic_store_explicit(&hdr->worker_ready, 2U, memory_order_seq_cst);
                for (;;) pause();
            }
            cat_v2_atomic_mutate(hdr, mem, dst, c22_add_mod_val(c22_load_word(mem, dst), sv, prime_c), nxt);

            for (uint32_t j = 1U; j < total_in; j++) {
                uint32_t u = in_nbr[e0 + (j - 1U)];
                uint64_t uv = c22_mod(c22_load_word(mem, L * n + u), prime_c);
                CatV2Cursor nxt2 = { CAT22_LR_PUSH_FWD, 0U, 1U, L, v, j + 1U };
                if (j + 1U == total_in) {
                    if (v + 1U < n) { nxt2.cur_v = v + 1U; nxt2.cur_edge_j = 0U; }
                    else { nxt2.cur_layer = L + 1U; nxt2.cur_v = 0U; nxt2.cur_edge_j = 0U; }
                }
                cat_v2_atomic_mutate(hdr, mem, dst, c22_add_mod_val(c22_load_word(mem, dst), uv, prime_c), nxt2);
            }
            if (fault_mode == CAT24_FAULT_PUSH_FWD && L == D / 2U && v == n / 2U) {
                atomic_store_explicit(&hdr->worker_ready, 2U, memory_order_seq_cst);
                for (;;) pause();
            }
        }
    }

    uint64_t final_t_rem = c22_mod(c22_load_word(mem, D * n + t_node), prime_c);
    uint32_t ans = (final_t_rem != orig_t_rem) ? 1U : 0U;
    hdr->last_ans = ans;
    if (ans_out) *ans_out = ans;

    /* Phase 3: PUSH_REV across D-1 .. 0 */
    for (int32_t L = (int32_t)D - 1; L >= 0; L--) {
        uint32_t uL = (uint32_t)L;
        for (uint32_t v = n; v-- > 0U; ) {
            uint32_t e0 = in_ptr[v], e1 = in_ptr[v + 1U];
            uint32_t total_in = 1U + (e1 - e0);
            uint32_t dst = (uL + 1U) * n + v;
            CatV2Cursor cv = { CAT22_LR_PUSH_REV, 0U, 1U, uL, v, total_in };
            cat_v2_atomic_set_cursor(hdr, cv, beta, prime_c);
            for (uint32_t j = total_in; j-- > 1U; ) {
                uint32_t u = in_nbr[e0 + (j - 1U)];
                uint64_t uv = c22_mod(c22_load_word(mem, uL * n + u), prime_c);
                CatV2Cursor nxt = { CAT22_LR_PUSH_REV, 0U, 1U, uL, v, j };
                cat_v2_atomic_mutate(hdr, mem, dst, c22_sub_mod_val(c22_load_word(mem, dst), uv, prime_c), nxt);
            }
            uint64_t sv = c22_mod(c22_load_word(mem, uL * n + v), prime_c);
            CatV2Cursor nxt0 = { CAT22_LR_PUSH_REV, 0U, 1U, uL, v, 0U };
            cat_v2_atomic_mutate(hdr, mem, dst, c22_sub_mod_val(c22_load_word(mem, dst), sv, prime_c), nxt0);
            if (fault_mode == CAT24_FAULT_PUSH_REV && uL == D / 2U && v == n / 2U) {
                atomic_store_explicit(&hdr->worker_ready, 2U, memory_order_seq_cst);
                for (;;) pause();
            }
        }
    }
    /* Un-inject source +1 */
    {
        CatV2Cursor nxt = { CAT22_LR_PUSH_REV, 0U, 0U, 0U, 0U, 0U };
        uint64_t nv = c22_sub_mod_val(c22_load_word(mem, s_node), 1ULL, prime_c);
        cat_v2_atomic_mutate(hdr, mem, s_node, nv, nxt);
    }

    /* Phase 4: SHIFT_REV (subtract beta from every register) */
    CatV2Cursor sr = { CAT22_LR_SHIFT_REV, 0U, 0U, 0U, 0U, 0U };
    cat_v2_atomic_set_cursor(hdr, sr, beta, prime_c);
    for (uint32_t i = 0U; i < n_reg; i++) {
        CatV2Cursor nxt = { CAT22_LR_SHIFT_REV, i + 1U, 0U, 0U, 0U, 0U };
        uint64_t nv = c22_load_word(mem, i) - beta;
        cat_v2_atomic_mutate(hdr, mem, i, nv, nxt);
        if (fault_mode == CAT24_FAULT_SHIFT_REV && i == n_reg / 2U) {
            atomic_store_explicit(&hdr->worker_ready, 2U, memory_order_seq_cst);
            for (;;) pause();
        }
    }

    CatV2Cursor idle = { CAT22_LR_IDLE, 0U, 0U, 0U, 0U, 0U };
    cat_v2_atomic_set_cursor(hdr, idle, 0ULL, prime_c);
    atomic_store_explicit(&hdr->bank_active, 0U, memory_order_seq_cst);
    atomic_fetch_add_explicit(&hdr->jobs_completed, 1U, memory_order_relaxed);
    return 0;
}

static inline uint64_t cat_os_recover_bank(
    CatOsSlab *slab, uint32_t bank_id, const uint32_t *in_ptr, const uint32_t *in_nbr
) {
    return cat_v2_crash_recover(&slab->sb->banks[bank_id], cat_os_bank_ptr(slab, bank_id), in_ptr, in_nbr);
}

#endif /* V24_LIBCATMEM_V2_H */
