#ifndef V19_CAT_ALLOC_H
#define V19_CAT_ALLOC_H

/*
 * cat_alloc.h - Reusable Full-Catalytic Memory Allocator & Zero-Downtime Locally-Revertible Engine.
 *
 * Pure freestanding C11 header (zero libc dependencies, zero floats, zero 64-bit division,
 * zero libgcc helpers, zero bytes of zero-initialized scratchpad). Compiles identically in
 * 32-bit freestanding x86 QEMU/KVM AND 64-bit native Linux C.
 *
 * Core primitives:
 *   1. CatPool / CatLease: wraps ANY arbitrary unzeroed live occupied RAM buffer (neural
 *      network weights, live system buffers) into carry-free 44-bit pseudo-Mersenne modular
 *      registers (q_i = 2^44 - c_i) via Lean-proved deterministic binary-search strided-shift
 *      validation (Stage N13/N14), keeping upper quotients untouched and restoring every bit
 *      identically on cat_release().
 *   2. CatLRContext: Stage N14 Attack 3A Locally-Revertible layered STCONN engine over <=3
 *      in-degree graphs. At ANY pause phase (idle, shift_fwd, push_fwd, push_rev, shift_rev),
 *      cat_lr_read_u64() / cat_lr_read_i16() recovers the exact original live RAM word in
 *      <= 4 catalytic reads with ZERO rollback or unwinding!
 */

#include <stddef.h>
#include <stdint.h>

#define CAT_MAX_PRIMES 8U

static const uint32_t CAT_PM44_C[CAT_MAX_PRIMES] = {
    17U, 19U, 29U, 57U, 105U, 149U, 165U, 219U
};

static inline uint64_t cat_pm44_q(uint32_t c) {
    return (1ULL << 44) - (uint64_t)c;
}

static inline uint64_t cat_pm44_mod(uint64_t val, uint32_t c) {
    const uint64_t mask = (1ULL << 44) - 1ULL;
    const uint64_t q = cat_pm44_q(c);
    uint64_t t = (val & mask) + (val >> 44) * (uint64_t)c;
    if (t >= q) t -= q;
    if (t >= q) t -= q;
    return t;
}

static inline uint64_t cat_pm44_limit(uint32_t c) {
    /* Exact floor(2^64 / (2^44 - c)) == 2^20 for all c < 2^24. */
    return cat_pm44_q(c) * (1ULL << 20);
}

static inline uint32_t cat_pm44_unique_bad_shift(uint64_t tau, uint32_t c, uint64_t q_max, uint32_t n_reg) {
    uint64_t limit = cat_pm44_limit(c);
    if (tau >= limit) return 0U;
    uint64_t gap = limit - tau;
    uint64_t s = gap >> 44;
    if (s > (uint64_t)n_reg) return n_reg + 1U;
    uint64_t prod = s * q_max;
    while (prod < gap) {
        s++;
        prod += q_max;
        if (s > (uint64_t)n_reg) return n_reg + 1U;
    }
    if (s <= (uint64_t)n_reg) {
        uint64_t shifted = tau + prod;
        if (shifted >= limit) return (uint32_t)s;
    }
    return n_reg + 1U;
}

static inline uint32_t cat_find_valid_shift(const uint64_t *mem, uint32_t n_reg, uint32_t c, uint64_t q_max) {
    uint32_t lo = 0U, hi = n_reg + 1U;
    while (hi - lo > 1U) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t cnt_l = 0U;
        for (uint32_t i = 0U; i < n_reg; i++) {
            uint32_t sb = cat_pm44_unique_bad_shift(mem[i], c, q_max, n_reg);
            if (sb >= lo && sb < mid) cnt_l++;
        }
        if (cnt_l < (mid - lo)) hi = mid;
        else lo = mid;
    }
    return lo;
}

static inline void cat_valid_add_mod(uint64_t *slot, uint64_t delta, uint32_t c) {
    const uint64_t q = cat_pm44_q(c);
    uint64_t v = *slot;
    uint64_t rem = cat_pm44_mod(v, c);
    uint64_t nr = rem + delta;
    if (nr >= q) nr -= q;
    *slot = v - rem + nr;
}

static inline void cat_valid_sub_mod(uint64_t *slot, uint64_t delta, uint32_t c) {
    const uint64_t q = cat_pm44_q(c);
    uint64_t v = *slot;
    uint64_t rem = cat_pm44_mod(v, c);
    uint64_t nr = (rem >= delta) ? (rem - delta) : (rem + q - delta);
    *slot = v - rem + nr;
}

/* Exact (a * b) mod q for 44-bit a, b < 2^44 with ZERO 128-bit division and ZERO libgcc!
 * Splits a = a_hi * 2^22 + a_lo, b = b_hi * 2^22 + b_lo (each half < 2^22):
 *   a * b = (a_hi * b_hi) * 2^44 + (a_hi * b_lo + a_lo * b_hi) * 2^22 + a_lo * b_lo
 * Since 2^44 == c (mod q), every intermediate stays strictly < 2^64! */
static inline uint64_t cat_pm44_mul(uint64_t a, uint64_t b, uint32_t c) {
    const uint64_t hmask = (1ULL << 22) - 1ULL;
    uint64_t al = a & hmask, ah = a >> 22;
    uint64_t bl = b & hmask, bh = b >> 22;
    uint64_t p_hh = ah * bh;               /* < 2^44 */
    uint64_t p_mid = ah * bl + al * bh;    /* < 2^45 */
    uint64_t p_ll = al * bl;               /* < 2^44 */
    /* Reduce p_hh * 2^44 == p_hh * c (mod q) */
    uint64_t term_hh = cat_pm44_mod(p_hh * (uint64_t)c, c);
    /* Split p_mid = mh * 2^22 + ml -> p_mid * 2^22 = mh * 2^44 + ml * 2^22 */
    uint64_t mh = p_mid >> 22;             /* < 2^23 */
    uint64_t ml = p_mid & hmask;           /* < 2^22 */
    uint64_t term_mh = cat_pm44_mod(mh * (uint64_t)c, c);
    uint64_t term_ml = ml << 22;           /* < 2^44 */
    uint64_t sum = term_hh + term_mh + term_ml + p_ll; /* < 4 * 2^44 < 2^46 << 2^64 */
    return cat_pm44_mod(sum, c);
}

static inline uint64_t cat_pm44_add(uint64_t a, uint64_t b, uint32_t c) {
    const uint64_t q = cat_pm44_q(c);
    uint64_t s = a + b;
    return (s >= q) ? (s - q) : s;
}

static inline uint64_t cat_pm44_sub(uint64_t a, uint64_t b, uint32_t c) {
    const uint64_t q = cat_pm44_q(c);
    return (a >= b) ? (a - b) : (a + q - b);
}

/* =========================================================================
 * Reusable Catalytic Memory Allocator (CatPool / CatLease)
 * ========================================================================= */
typedef struct {
    uint64_t *base;
    uint32_t  cap_regs;
    uint32_t  active_leases;
    uint32_t  cursor;
    uint32_t  total_borrows;
    uint32_t  total_releases;
} CatPool;

typedef struct {
    CatPool  *pool;
    uint64_t *regs;
    uint64_t  beta;
    uint64_t  q_max;
    uint32_t  offset;
    uint32_t  n_regs;
    uint32_t  c;
    uint32_t  s_star;
} CatLease;

static inline void cat_pool_init(CatPool *pool, void *live_buf, uint32_t byte_len) {
    pool->base = (uint64_t *)live_buf;
    pool->cap_regs = byte_len >> 3;
    pool->active_leases = 0U;
    pool->cursor = 0U;
    pool->total_borrows = 0U;
    pool->total_releases = 0U;
}

/* LIFO stack-style catalytic borrow: validates n_regs via strided shift and shifts +beta. */
static inline int cat_borrow(CatPool *pool, uint32_t n_regs, uint32_t prime_idx, CatLease *out) {
    if (!pool || !out || n_regs == 0U || prime_idx >= CAT_MAX_PRIMES) return 0;
    if (n_regs > pool->cap_regs - pool->cursor) return 0;
    uint32_t c = CAT_PM44_C[prime_idx];
    uint64_t q_max = cat_pm44_q(CAT_PM44_C[0]);
    uint64_t *slice = pool->base + pool->cursor;
    uint32_t s_star = cat_find_valid_shift(slice, n_regs, c, q_max);
    uint64_t beta = (uint64_t)s_star * q_max;
    for (uint32_t i = 0U; i < n_regs; i++) slice[i] += beta;

    out->pool = pool;
    out->regs = slice;
    out->beta = beta;
    out->q_max = q_max;
    out->offset = pool->cursor;
    out->n_regs = n_regs;
    out->c = c;
    out->s_star = s_star;

    pool->cursor += n_regs;
    pool->active_leases++;
    pool->total_borrows++;
    return 1;
}

static inline int cat_release(CatLease *lease, int omit_unshift) {
    if (!lease || !lease->pool || lease->pool->active_leases == 0U) return 0;
    if (lease->offset + lease->n_regs != lease->pool->cursor) return 0;
    if (!omit_unshift) {
        for (uint32_t i = 0U; i < lease->n_regs; i++) lease->regs[i] -= lease->beta;
    }
    lease->pool->cursor = lease->offset;
    lease->pool->active_leases--;
    lease->pool->total_releases++;
    return 1;
}

static inline uint64_t cat_get(const CatLease *l, uint32_t idx) {
    return cat_pm44_mod(l->regs[idx], l->c);
}

static inline void cat_add(const CatLease *l, uint32_t idx, uint64_t delta) {
    cat_valid_add_mod(&l->regs[idx], delta, l->c);
}

static inline void cat_sub(const CatLease *l, uint32_t idx, uint64_t delta) {
    cat_valid_sub_mod(&l->regs[idx], delta, l->c);
}

/* =========================================================================
 * Stage N14 Attack 3A: Zero-Downtime Locally-Revertible Catalytic STCONN
 *
 * Operates on (D + 1) * n consecutive uint64_t words inside live RAM over any
 * directed graph with max in-degree <= 2 (so total in-degree with self-loop <= 3).
 * At ANY pause phase, cat_lr_read_u64() recovers the exact original live RAM word
 * in <= 4 catalytic reads with ZERO unwinding!
 * ========================================================================= */
#define CAT_LR_IDLE      0U
#define CAT_LR_SHIFT_FWD 1U
#define CAT_LR_PUSH_FWD  2U
#define CAT_LR_PUSH_REV  3U
#define CAT_LR_SHIFT_REV 4U

typedef struct {
    uint64_t       *live_mem;     /* Live RAM buffer (e.g. g_live_mlp_w2) */
    const uint32_t *in_ptr;       /* Reverse CSR pointers (n + 1 entries), deg_in(v) <= 2 */
    const uint32_t *in_nbr;       /* Reverse CSR in-neighbors (m entries) */
    uint32_t        n;
    uint32_t        D;
    uint32_t        n_reg;        /* (D + 1) * n */
    uint32_t        s;
    uint32_t        t;
    uint32_t        c;
    uint64_t        q_max;
    uint64_t        beta;
    uint32_t        phase;
    uint32_t        shift_pos;    /* Progress cursor in [0..n_reg] during shift_fwd/shift_rev */
    uint32_t        b_inc;        /* 1 if (layer=0, v=s) currently has +1 added */
    uint32_t        cur_layer;    /* Source layer currently being pushed (0..D-1) */
    uint32_t        cur_v;        /* Target vertex in cur_layer + 1 currently being updated */
    uint32_t        cur_edge_j;   /* Number of in-edges already pushed to (cur_layer+1, cur_v): 0..1+deg_in */
    uint32_t        max_reads_seen;
    uint32_t        total_lr_queries;
} CatLRContext;

static inline uint64_t cat_lr_read_u64(CatLRContext *ctx, uint32_t layer, uint32_t v, uint32_t *reads_out) {
    uint32_t idx = layer * ctx->n + v;
    uint64_t cur_val = ctx->live_mem[idx];
    uint32_t reads = 1U;
    uint64_t ans = cur_val;

    if (ctx->phase == CAT_LR_IDLE) {
        ans = cur_val;
    } else if (ctx->phase == CAT_LR_SHIFT_FWD) {
        ans = (idx < ctx->shift_pos) ? (cur_val - ctx->beta) : cur_val;
    } else if (ctx->phase == CAT_LR_SHIFT_REV) {
        ans = (idx >= ctx->shift_pos) ? (cur_val - ctx->beta) : cur_val;
    } else {
        /* push_fwd or push_rev: all n_reg registers have +beta applied. */
        uint64_t rem = cat_pm44_mod(cur_val, ctx->c);
        uint64_t orig_rem = rem;
        if (layer == 0U) {
            if (v == ctx->s && ctx->b_inc == 1U) {
                orig_rem = cat_pm44_sub(orig_rem, 1ULL, ctx->c);
            }
        } else {
            uint32_t src_layer = layer - 1U;
            uint32_t e0 = ctx->in_ptr[v];
            uint32_t deg_in = ctx->in_ptr[v + 1U] - e0; /* <= 2 */
            uint32_t total_in = 1U + deg_in;             /* self-loop + deg_in <= 3 */
            uint32_t pushed = 0U;
            if (src_layer < ctx->cur_layer) {
                pushed = total_in;
            } else if (src_layer == ctx->cur_layer) {
                if (v < ctx->cur_v) pushed = total_in;
                else if (v == ctx->cur_v) pushed = ctx->cur_edge_j;
            }
            if (pushed > 0U) {
                /* Edge 0 is the self-loop (src_layer, v) -> (layer, v). */
                uint64_t uval = cat_pm44_mod(ctx->live_mem[src_layer * ctx->n + v], ctx->c);
                reads++;
                orig_rem = cat_pm44_sub(orig_rem, uval, ctx->c);
                for (uint32_t j = 1U; j < pushed; j++) {
                    uint32_t u = ctx->in_nbr[e0 + (j - 1U)];
                    uint64_t nval = cat_pm44_mod(ctx->live_mem[src_layer * ctx->n + u], ctx->c);
                    reads++;
                    orig_rem = cat_pm44_sub(orig_rem, nval, ctx->c);
                }
            }
        }
        uint64_t shifted_orig = cur_val - rem + orig_rem;
        ans = shifted_orig - ctx->beta;
    }

    if (reads > ctx->max_reads_seen) ctx->max_reads_seen = reads;
    ctx->total_lr_queries++;
    if (reads_out) *reads_out = reads;
    return ans;
}

/* Read any original int16_t weight at flat index flat_idx from live_mem (<= 4 catalytic reads!). */
static inline int16_t cat_lr_read_i16(CatLRContext *ctx, uint32_t flat_idx) {
    uint32_t w_idx = flat_idx >> 2;
    uint32_t lane = flat_idx & 3U;
    uint64_t word = 0ULL;
    if (w_idx >= ctx->n_reg) {
        word = ctx->live_mem[w_idx];
        ctx->total_lr_queries++;
        if (ctx->max_reads_seen < 1U) ctx->max_reads_seen = 1U;
    } else {
        uint32_t layer = w_idx / ctx->n;
        uint32_t v = w_idx - layer * ctx->n;
        word = cat_lr_read_u64(ctx, layer, v, (uint32_t *)0);
    }
    return (int16_t)((word >> (lane * 16U)) & 0xFFFFU);
}

#endif /* V19_CAT_ALLOC_H */
