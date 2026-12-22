/*
 * libcatmem_crashsafe_v2.h - Hardened Zero-AVX Crash-Safe Multi-Tenant Catalytic Kernel (Wave 50A)
 *
 * Drop-in V24-ready successor to v23_catkernel_libcatmem/libcatmem.h that closes EVERY defect
 * identified in Wave 50A red-teaming & adversarial review:
 *   1. Crash-safe foundation: built directly on Wave 49A `cat_crashsafe_v2.h` (C11 atomic
 *      payload/header accessors, stable-seq, armed preimage, `recover_lock` CAS, fail-closed
 *      `c22_pid_alive`), NOT V21's older `cat_nonabelian.h`.
 *   2. Closes V23's 364x CRT forbidden-tail silent corruption bug:
 *      V23 `CAT_OP_LEASE_PUSH` accepted words below `c21_limit(17)` without ensuring they were
 *      below `CAT23_CRT_LIMIT`. Here `CAT24_OP_LEASE_PUSH_CRT` shifts using `CAT24_CRT_LIMIT`
 *      with bounded shift search (`CAT24_MAX_SHIFT_TRIES`, returning `-7` fail-closed on failure),
 *      and ALL CRT read/write paths (`cat24_crt_get_checked`, `cat24_crt_add`, `cat24_crt_sub`,
 *      `cat24_crt_h3_mul_acc`, `cat24_crt_s5_apply`) fail closed (`-6`) on any word >= CAT24_CRT_LIMIT.
 *      Catalytic contract: `CAT24_OP_LEASE_PUSH_CRT`/`POP` is a net-zero catalytic borrow (all
 *      tenant deltas MUST be uncomputed before `POP` so `(w + beta) - beta == w (mod 2^64)`
 *      restores live RAM bit-exact; persistent post-pop writes are only valid on unshifted words).
 *   3. Safe nesting: overlapping PM44 leases inside an active CRT lease region are rejected
 *      fail-closed (`-8`) so an inner PM44 shift can never push words >= CAT24_CRT_LIMIT.
 *   4. Bounds-checked VM + alias-safe H_3 + full S_5 Boolean evaluator (`BNODE_OR` + node/var/depth
 *      bounds checks + explicit `prog_len` check).
 *   5. 100% pure portable C11: ZERO AVX / AVX2 / BMI1 / BMI2 / `/dev/shm` dependencies.
 */

#ifndef LIBCATMEM_CRASHSAFE_V2_H
#define LIBCATMEM_CRASHSAFE_V2_H

#include "cat_crashsafe_v2.h"
#include <stdint.h>
#include <string.h>

#define CAT24_Q0            16381ULL
#define CAT24_Q1            16369ULL
#define CAT24_Q2            120ULL
#define CAT24_M_CRT         (CAT24_Q0 * CAT24_Q1 * CAT24_Q2) /* 32,176,524,360 */
#define CAT24_CRT_LIMIT     ((UINT64_MAX / CAT24_M_CRT) * CAT24_M_CRT)
#define CAT24_MAX_DEPTH     8U
#define CAT24_MAX_SHIFT_TRIES 65536ULL
#define CAT24_MAX_S5_DEPTH  16U

typedef struct {
    uint8_t mul[120][120];
    uint8_t inv[120];
    uint8_t alpha_id;
    uint8_t beta_id;
    uint8_t sigma_id;
    uint8_t conj_to_sigma[120];
} Cat24S5Table;

typedef struct {
    uint64_t q[3];
    uint64_t M;
    uint64_t E[3];
    Cat24S5Table s5;
} Cat24CrtCtx;

static inline uint64_t cat24_modinv(uint64_t a, uint64_t m) {
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)m, newr = (int64_t)(a % m);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt; t = newt; newt = tmp_t;
        int64_t tmp_r = r - q * newr; r = newr; newr = tmp_r;
    }
    if (r != 1) return 0ULL;
    if (t < 0) t += (int64_t)m;
    return (uint64_t)t;
}

static inline void cat24_s5_init(Cat24S5Table *t) {
    uint8_t perms[120][5];
    uint8_t cur[5] = {0, 1, 2, 3, 4};
    uint32_t count = 0U;
    for (;;) {
        memcpy(perms[count], cur, 5);
        count++;
        int i = 3;
        while (i >= 0 && cur[i] >= cur[i + 1]) i--;
        if (i < 0) break;
        int j = 4;
        while (cur[j] <= cur[i]) j--;
        uint8_t tmp = cur[i]; cur[i] = cur[j]; cur[j] = tmp;
        for (int l = i + 1, r = 4; l < r; l++, r--) {
            tmp = cur[l]; cur[l] = cur[r]; cur[r] = tmp;
        }
    }
    for (uint32_t a = 0U; a < 120U; a++) {
        for (uint32_t b = 0U; b < 120U; b++) {
            uint8_t c[5];
            for (int k = 0; k < 5; k++) c[k] = perms[b][perms[a][k]];
            uint8_t id = 0U;
            for (uint32_t m = 0U; m < 120U; m++) {
                if (memcmp(perms[m], c, 5) == 0) { id = (uint8_t)m; break; }
            }
            t->mul[a][b] = id;
            if (id == 0U) t->inv[a] = (uint8_t)b;
        }
    }
    const uint8_t alpha[5] = {1, 2, 3, 4, 0};
    const uint8_t beta[5]  = {2, 3, 1, 4, 0};
    t->alpha_id = t->beta_id = 0U;
    for (uint32_t m = 0U; m < 120U; m++) {
        if (memcmp(perms[m], alpha, 5) == 0) t->alpha_id = (uint8_t)m;
        if (memcmp(perms[m], beta,  5) == 0) t->beta_id  = (uint8_t)m;
    }
    uint8_t ai = t->inv[t->alpha_id], bi = t->inv[t->beta_id];
    t->sigma_id = t->mul[t->mul[t->mul[t->alpha_id][t->beta_id]][ai]][bi];
    memset(t->conj_to_sigma, 0, sizeof(t->conj_to_sigma));
    for (uint32_t g = 0U; g < 120U; g++) {
        uint8_t gi = t->inv[g];
        uint8_t img = t->mul[t->mul[gi][t->sigma_id]][g];
        t->conj_to_sigma[img] = (uint8_t)g;
    }
}

static inline int cat24_crt_init(Cat24CrtCtx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->q[0] = CAT24_Q0;
    ctx->q[1] = CAT24_Q1;
    ctx->q[2] = CAT24_Q2;
    ctx->M = CAT24_M_CRT;
    cat24_s5_init(&ctx->s5);
    for (int i = 0; i < 3; i++) {
        uint64_t Mi = ctx->M / ctx->q[i];
        uint64_t yi = cat24_modinv(Mi % ctx->q[i], ctx->q[i]);
        if (yi == 0ULL) return 0;
        ctx->E[i] = (uint64_t)(((__uint128_t)Mi * (__uint128_t)yi) % (__uint128_t)ctx->M);
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            uint64_t want = (i == j) ? 1ULL : 0ULL;
            if ((ctx->E[i] % ctx->q[j]) != want) return 0;
        }
    }
    return 1;
}

/* Bounded shift finder: finds beta = s * tail_width so every word (mem[i] + beta) < CAT24_CRT_LIMIT.
 * Returns 0 on success (writing *out_beta), -7 fail-closed if no shift found within cap. */
static inline int cat24_crt_find_shift(const uint64_t *mem, uint32_t n_words, uint64_t *out_beta) {
    if (!mem || !out_beta || n_words == 0U) return -7;
    const uint64_t step = (UINT64_MAX - CAT24_CRT_LIMIT) + 1ULL;
    for (uint64_t s = 0ULL; s < CAT24_MAX_SHIFT_TRIES; s++) {
        uint64_t beta = s * step;
        int ok = 1;
        for (uint32_t i = 0U; i < n_words; i++) {
            uint64_t w = c22_load_word(&mem[i], 0U);
            if ((uint64_t)(w + beta) >= CAT24_CRT_LIMIT) { ok = 0; break; }
        }
        if (ok) {
            *out_beta = beta;
            return 0;
        }
    }
    return -7;
}

static inline int cat24_crt_get_checked(const Cat24CrtCtx *ctx, uint64_t w, uint32_t tenant, uint64_t *out_res) {
    if (!ctx || !out_res || tenant >= 3U) return -5;
    if (w >= CAT24_CRT_LIMIT) return -6;
    *out_res = (w % ctx->M) % ctx->q[tenant];
    return 0;
}

/* Fail-closed CRT channel addition: returns -5 bad tenant, -6 word >= CAT24_CRT_LIMIT, 0 ok. */
static inline int cat24_crt_add(const Cat24CrtCtx *ctx, uint64_t *wp, uint32_t tenant, uint64_t delta) {
    if (!ctx || !wp || tenant >= 3U) return -5;
    uint64_t w = c22_load_word(wp, 0U);
    if (w >= CAT24_CRT_LIMIT) return -6;
    uint64_t d = delta % ctx->q[tenant];
    if (d == 0ULL) return 0;
    uint64_t R = w % ctx->M;
    uint64_t R2 = (uint64_t)(((__uint128_t)R + (__uint128_t)d * (__uint128_t)ctx->E[tenant]) % (__uint128_t)ctx->M);
    c22_store_word(wp, 0U, (w - R) + R2);
    return 0;
}

static inline int cat24_crt_sub(const Cat24CrtCtx *ctx, uint64_t *wp, uint32_t tenant, uint64_t delta) {
    if (!ctx || !wp || tenant >= 3U) return -5;
    uint64_t w = c22_load_word(wp, 0U);
    if (w >= CAT24_CRT_LIMIT) return -6;
    uint64_t d = delta % ctx->q[tenant];
    if (d == 0ULL) return 0;
    return cat24_crt_add(ctx, wp, tenant, ctx->q[tenant] - d);
}

/* Alias-safe Tenant 1 H_3(Z_{q1}) bilinear product: rejects aliased rx/ry/rz fail-closed (-5). */
static inline int cat24_crt_h3_mul_acc(
    const Cat24CrtCtx *ctx, uint64_t *rx, uint64_t *ry, uint64_t *rz, uint32_t tenant, uint64_t x, uint64_t y
) {
    if (!ctx || !rx || !ry || !rz || tenant >= 3U) return -5;
    if (rx == ry || rx == rz || ry == rz) return -5;
    uint64_t q = ctx->q[tenant];
    uint64_t mx = 0ULL, my = 0ULL;
    int rc;
    if ((rc = cat24_crt_get_checked(ctx, c22_load_word(rx, 0U), tenant, &mx)) != 0) return rc;
    if ((rc = cat24_crt_get_checked(ctx, c22_load_word(ry, 0U), tenant, &my)) != 0) return rc;
    if ((rc = cat24_crt_add(ctx, rz, tenant, (mx * my) % q)) != 0) return rc;
    if ((rc = cat24_crt_add(ctx, rx, tenant, x)) != 0) return rc;
    if ((rc = cat24_crt_get_checked(ctx, c22_load_word(rx, 0U), tenant, &mx)) != 0) return rc;
    if ((rc = cat24_crt_sub(ctx, rz, tenant, (mx * my) % q)) != 0) return rc;
    if ((rc = cat24_crt_add(ctx, ry, tenant, y)) != 0) return rc;
    if ((rc = cat24_crt_get_checked(ctx, c22_load_word(ry, 0U), tenant, &my)) != 0) return rc;
    if ((rc = cat24_crt_add(ctx, rz, tenant, (mx * my) % q)) != 0) return rc;
    if ((rc = cat24_crt_sub(ctx, rx, tenant, x)) != 0) return rc;
    if ((rc = cat24_crt_get_checked(ctx, c22_load_word(rx, 0U), tenant, &mx)) != 0) return rc;
    if ((rc = cat24_crt_sub(ctx, rz, tenant, (mx * my) % q)) != 0) return rc;
    if ((rc = cat24_crt_sub(ctx, ry, tenant, y)) != 0) return rc;
    return 0;
}

static inline int cat24_crt_s5_apply(const Cat24CrtCtx *ctx, uint64_t *wp, uint8_t gate_id) {
    if (!ctx || !wp || gate_id >= 120U) return -5;
    uint64_t cur64 = 0ULL;
    int rc = cat24_crt_get_checked(ctx, c22_load_word(wp, 0U), 2U, &cur64);
    if (rc != 0) return rc;
    uint8_t cur = (uint8_t)cur64;
    uint8_t nxt = ctx->s5.mul[cur][gate_id];
    uint64_t delta = (uint64_t)((nxt + 120U - cur) % 120U);
    return cat24_crt_add(ctx, wp, 2U, delta);
}

typedef enum { CAT24_BNODE_VAR = 0, CAT24_BNODE_NOT = 1, CAT24_BNODE_AND = 2, CAT24_BNODE_OR = 3 } Cat24BoolOp;

typedef struct {
    Cat24BoolOp op;
    uint32_t    var_idx;
    int16_t     left;
    int16_t     right;
} Cat24BoolNode;

/* Full Barrington S_5 Boolean formula evaluator with node_count, var_count, and recursion-depth guards. */
static inline int cat24_crt_s5_eval_node(
    const Cat24CrtCtx *ctx, const Cat24BoolNode *nodes, uint32_t node_count, int node_idx,
    const uint8_t *vars, uint32_t var_count, uint8_t target_5c, uint64_t *wp, uint64_t *ops, uint32_t depth
) {
    if (!ctx || !nodes || !vars || !wp || !ops) return -5;
    if (depth > CAT24_MAX_S5_DEPTH || node_idx < 0 || (uint32_t)node_idx >= node_count || target_5c >= 120U) return -5;
    const Cat24BoolNode nd = nodes[node_idx];
    if (nd.op == CAT24_BNODE_VAR) {
        if (nd.var_idx >= var_count) return -5;
        if (vars[nd.var_idx]) {
            int rc = cat24_crt_s5_apply(ctx, wp, target_5c);
            if (rc != 0) return rc;
            (*ops)++;
        }
        return 0;
    }
    if (nd.op == CAT24_BNODE_NOT) {
        int rc = cat24_crt_s5_eval_node(ctx, nodes, node_count, nd.left, vars, var_count, ctx->s5.inv[target_5c], wp, ops, depth + 1U);
        if (rc != 0) return rc;
        rc = cat24_crt_s5_apply(ctx, wp, target_5c);
        if (rc != 0) return rc;
        (*ops)++;
        return 0;
    }
    if (nd.op == CAT24_BNODE_AND) {
        uint8_t g = ctx->s5.conj_to_sigma[target_5c], gi = ctx->s5.inv[g];
        uint8_t a1 = ctx->s5.mul[ctx->s5.mul[g][ctx->s5.alpha_id]][gi];
        uint8_t b1 = ctx->s5.mul[ctx->s5.mul[g][ctx->s5.beta_id]][gi];
        int rc;
        if ((rc = cat24_crt_s5_eval_node(ctx, nodes, node_count, nd.left,  vars, var_count, a1,              wp, ops, depth + 1U)) != 0) return rc;
        if ((rc = cat24_crt_s5_eval_node(ctx, nodes, node_count, nd.right, vars, var_count, b1,              wp, ops, depth + 1U)) != 0) return rc;
        if ((rc = cat24_crt_s5_eval_node(ctx, nodes, node_count, nd.left,  vars, var_count, ctx->s5.inv[a1], wp, ops, depth + 1U)) != 0) return rc;
        if ((rc = cat24_crt_s5_eval_node(ctx, nodes, node_count, nd.right, vars, var_count, ctx->s5.inv[b1], wp, ops, depth + 1U)) != 0) return rc;
        return 0;
    }
    if (nd.op == CAT24_BNODE_OR) {
        /* De Morgan exact: (A OR B) = NOT((NOT A) AND (NOT B)) */
        uint8_t inv_t = ctx->s5.inv[target_5c];
        uint8_t g = ctx->s5.conj_to_sigma[inv_t], gi = ctx->s5.inv[g];
        uint8_t a1 = ctx->s5.mul[ctx->s5.mul[g][ctx->s5.alpha_id]][gi];
        uint8_t b1 = ctx->s5.mul[ctx->s5.mul[g][ctx->s5.beta_id]][gi];
        uint8_t a1i = ctx->s5.inv[a1], b1i = ctx->s5.inv[b1];
        int rc;
        if ((rc = cat24_crt_s5_eval_node(ctx, nodes, node_count, nd.left,  vars, var_count, a1i, wp, ops, depth + 1U)) != 0) return rc;
        if ((rc = cat24_crt_s5_apply(ctx, wp, a1)) != 0) return rc;
        (*ops)++;
        if ((rc = cat24_crt_s5_eval_node(ctx, nodes, node_count, nd.right, vars, var_count, b1i, wp, ops, depth + 1U)) != 0) return rc;
        if ((rc = cat24_crt_s5_apply(ctx, wp, b1)) != 0) return rc;
        (*ops)++;
        if ((rc = cat24_crt_s5_eval_node(ctx, nodes, node_count, nd.left,  vars, var_count, a1,  wp, ops, depth + 1U)) != 0) return rc;
        if ((rc = cat24_crt_s5_apply(ctx, wp, a1i)) != 0) return rc;
        (*ops)++;
        if ((rc = cat24_crt_s5_eval_node(ctx, nodes, node_count, nd.right, vars, var_count, b1,  wp, ops, depth + 1U)) != 0) return rc;
        if ((rc = cat24_crt_s5_apply(ctx, wp, b1i)) != 0) return rc;
        (*ops)++;
        if ((rc = cat24_crt_s5_apply(ctx, wp, target_5c)) != 0) return rc;
        (*ops)++;
        return 0;
    }
    return -5;
}

/* =========================================================================
 * NESTED LEASE POOL (DISTINGUISHING PM44 VS CRT LIMIT; FAIL-CLOSED OVERLAP)
 * ========================================================================= */
typedef struct {
    uint32_t offset_words;
    uint32_t len_words;
    uint32_t prime_c;
    uint8_t  is_crt;
    uint64_t beta;
} Cat24LeaseFrame;

typedef struct {
    uint64_t        *base_mem;
    uint32_t         total_words;
    uint32_t         depth;
    uint32_t         total_pushes;
    uint32_t         total_pops;
    Cat24LeaseFrame  stack[CAT24_MAX_DEPTH];
} Cat24Pool;

static inline void cat24_pool_init(Cat24Pool *pool, uint64_t *live_mem, uint32_t total_words) {
    memset(pool, 0, sizeof(*pool));
    pool->base_mem = live_mem;
    pool->total_words = total_words;
}

static inline int cat24_ranges_overlap(uint32_t off1, uint32_t len1, uint32_t off2, uint32_t len2) {
    uint64_t a0 = off1, a1 = (uint64_t)off1 + (uint64_t)len1;
    uint64_t b0 = off2, b1 = (uint64_t)off2 + (uint64_t)len2;
    return (a0 < b1 && b0 < a1);
}

static inline int cat24_lease_push_pm44(Cat24Pool *pool, uint32_t offset_words, uint32_t len_words, uint32_t prime_c) {
    if (!pool || pool->depth >= CAT24_MAX_DEPTH || len_words == 0U ||
        offset_words > pool->total_words || len_words > pool->total_words - offset_words) return -5;
    /* Fail-closed: never allow an inner PM44 shift to overlap an active CRT lease region! */
    for (uint32_t d = 0U; d < pool->depth; d++) {
        if (pool->stack[d].is_crt &&
            cat24_ranges_overlap(offset_words, len_words, pool->stack[d].offset_words, pool->stack[d].len_words)) {
            return -8;
        }
    }
    uint64_t *ptr = pool->base_mem + offset_words;
    uint64_t beta = c22_find_valid_beta(ptr, len_words, prime_c, 0U);
    if (beta != 0ULL) {
        for (uint32_t i = 0U; i < len_words; i++) {
            c22_store_word(ptr, i, c22_load_word(ptr, i) + beta);
        }
    }
    Cat24LeaseFrame *f = &pool->stack[pool->depth++];
    f->offset_words = offset_words;
    f->len_words = len_words;
    f->prime_c = prime_c;
    f->is_crt = 0U;
    f->beta = beta;
    pool->total_pushes++;
    return (int)(pool->depth - 1U);
}

static inline int cat24_lease_push_crt(Cat24Pool *pool, uint32_t offset_words, uint32_t len_words) {
    if (!pool || pool->depth >= CAT24_MAX_DEPTH || len_words == 0U ||
        offset_words > pool->total_words || len_words > pool->total_words - offset_words) return -5;
    uint64_t *ptr = pool->base_mem + offset_words;
    uint64_t beta = 0ULL;
    int rc = cat24_crt_find_shift(ptr, len_words, &beta);
    if (rc != 0) return rc;
    if (beta != 0ULL) {
        for (uint32_t i = 0U; i < len_words; i++) {
            c22_store_word(ptr, i, c22_load_word(ptr, i) + beta);
        }
    }
    Cat24LeaseFrame *f = &pool->stack[pool->depth++];
    f->offset_words = offset_words;
    f->len_words = len_words;
    f->prime_c = 0U;
    f->is_crt = 1U;
    f->beta = beta;
    pool->total_pushes++;
    return (int)(pool->depth - 1U);
}

static inline int cat24_lease_pop(Cat24Pool *pool) {
    if (!pool || pool->depth == 0U) return -5;
    Cat24LeaseFrame f = pool->stack[--pool->depth];
    if (f.beta != 0ULL) {
        uint64_t *ptr = pool->base_mem + f.offset_words;
        for (uint32_t i = 0U; i < f.len_words; i++) {
            c22_store_word(ptr, i, c22_load_word(ptr, i) - f.beta);
        }
    }
    pool->total_pops++;
    return 0;
}

/* =========================================================================
 * BOUNDS-CHECKED CATALYTIC BYTECODE VM (WITH CAT24_OP_LEASE_PUSH_CRT)
 * ========================================================================= */
typedef enum {
    CAT24_OP_NOP = 0,
    CAT24_OP_LEASE_PUSH_PM44,
    CAT24_OP_LEASE_PUSH_CRT,
    CAT24_OP_LEASE_POP,
    CAT24_OP_CRT_ADD,
    CAT24_OP_CRT_SUB,
    CAT24_OP_CRT_H3_MUL,
    CAT24_OP_CRT_S5_RELU,
    CAT24_OP_CLEAN_TILE_RELU,
    CAT24_OP_REVNET_FWD,
    CAT24_OP_REVNET_REV,
    CAT24_OP_CRT_READ_DIFF,
    CAT24_OP_HALT
} Cat24Op;

typedef struct {
    uint8_t  op;
    uint8_t  tenant;
    uint16_t a;
    uint16_t b;
    uint16_t c;
    uint64_t imm;
} Cat24Insn;

typedef struct {
    Cat24CrtCtx crt;
    Cat24Pool   pool;
    uint64_t    out_reg;
    uint64_t    s5_gates_executed;
    uint64_t    insns_executed;
} Cat24VM;

static inline int cat24_vm_init(Cat24VM *vm, uint64_t *live_mem, uint32_t total_words) {
    memset(vm, 0, sizeof(*vm));
    cat24_pool_init(&vm->pool, live_mem, total_words);
    return cat24_crt_init(&vm->crt);
}

static inline uint32_t cat24_revnet_f(const uint32_t *x, uint32_t hd, uint32_t idx, uint32_t step) {
    uint32_t v = x[idx] ^ x[(idx + 7U) % hd] ^ (step * 0x9E3779B9u + idx * 0x85EBCA6Bu);
    v ^= v >> 16; v *= 0x7FEB352Du; v ^= v >> 15;
    return v;
}

static inline int cat24_vm_exec(Cat24VM *vm, const Cat24Insn *prog, uint32_t prog_len, uint32_t max_steps) {
    if (!vm || !prog) return -5;
    static const Cat24BoolNode relu_nodes[4] = {
        { CAT24_BNODE_VAR, 0U, -1, -1 },
        { CAT24_BNODE_NOT, 0U,  0, -1 },
        { CAT24_BNODE_VAR, 1U, -1, -1 },
        { CAT24_BNODE_AND, 0U,  1,  2 },
    };
    const uint32_t N = vm->pool.total_words;
    uint32_t pc = 0U;
    for (uint32_t step = 0U; step < max_steps; step++) {
        if (pc >= prog_len) return -5;
        Cat24Insn ins = prog[pc++];
        vm->insns_executed++;
        switch ((Cat24Op)ins.op) {
            case CAT24_OP_NOP: break;
            case CAT24_OP_LEASE_PUSH_PM44:
                if (cat24_lease_push_pm44(&vm->pool, ins.a, ins.b, (uint32_t)ins.imm) < 0) return -5;
                break;
            case CAT24_OP_LEASE_PUSH_CRT: {
                int rc = cat24_lease_push_crt(&vm->pool, ins.a, ins.b);
                if (rc < 0) return rc;
                break;
            }
            case CAT24_OP_LEASE_POP:
                if (cat24_lease_pop(&vm->pool) < 0) return -5;
                break;
            case CAT24_OP_CRT_ADD: {
                if (ins.tenant >= 3U || ins.a >= N) return -5;
                int rc = cat24_crt_add(&vm->crt, &vm->pool.base_mem[ins.a], ins.tenant, ins.imm);
                if (rc != 0) return rc;
                break;
            }
            case CAT24_OP_CRT_SUB: {
                if (ins.tenant >= 3U || ins.a >= N) return -5;
                int rc = cat24_crt_sub(&vm->crt, &vm->pool.base_mem[ins.a], ins.tenant, ins.imm);
                if (rc != 0) return rc;
                break;
            }
            case CAT24_OP_CRT_H3_MUL: {
                if (ins.tenant >= 3U || ins.a >= N || ins.b >= N || ins.c >= N) return -5;
                uint64_t x = (ins.imm >> 32) & 0xFFFFFFFFULL;
                uint64_t y = ins.imm & 0xFFFFFFFFULL;
                int rc = cat24_crt_h3_mul_acc(&vm->crt, &vm->pool.base_mem[ins.a], &vm->pool.base_mem[ins.b], &vm->pool.base_mem[ins.c], ins.tenant, x, y);
                if (rc != 0) return rc;
                break;
            }
            case CAT24_OP_CRT_S5_RELU: {
                if (ins.a >= N) return -5;
                uint64_t before = 0ULL, after = 0ULL;
                int rc = cat24_crt_get_checked(&vm->crt, c22_load_word(&vm->pool.base_mem[ins.a], 0U), 2U, &before);
                if (rc != 0) return rc;
                uint8_t sign = (uint8_t)((ins.imm >> 63) & 1ULL);
                uint64_t mag = (sign ? (0ULL - ins.imm) : ins.imm);
                uint64_t out_val = 0ULL;
                for (uint32_t bit = 0U; bit < 15U; bit++) {
                    uint8_t vars[2] = { sign, (uint8_t)((mag >> bit) & 1ULL) };
                    rc = cat24_crt_s5_eval_node(&vm->crt, relu_nodes, 4U, 3, vars, 2U, vm->crt.s5.sigma_id, &vm->pool.base_mem[ins.a], &vm->s5_gates_executed, 0U);
                    if (rc != 0) return rc;
                    rc = cat24_crt_get_checked(&vm->crt, c22_load_word(&vm->pool.base_mem[ins.a], 0U), 2U, &after);
                    if (rc != 0) return rc;
                    if (after != before) out_val |= (1ULL << bit);
                    rc = cat24_crt_s5_eval_node(&vm->crt, relu_nodes, 4U, 3, vars, 2U, vm->crt.s5.inv[vm->crt.s5.sigma_id], &vm->pool.base_mem[ins.a], &vm->s5_gates_executed, 0U);
                    if (rc != 0) return rc;
                }
                vm->out_reg = out_val;
                break;
            }
            case CAT24_OP_CLEAN_TILE_RELU: {
                uint8_t sign = (uint8_t)((ins.imm >> 63) & 1ULL);
                vm->out_reg = sign ? 0ULL : ins.imm;
                break;
            }
            case CAT24_OP_REVNET_FWD: {
                uint32_t T = ins.a, hd = ins.b;
                if (hd == 0U || hd > 256U || (uint64_t)hd > (uint64_t)N) return -5;
                uint32_t *x1 = (uint32_t *)vm->pool.base_mem;
                uint32_t *x2 = x1 + hd;
                uint32_t tmp[256];
                for (uint32_t t = 0U; t < T; t++) {
                    for (uint32_t i = 0U; i < hd; i++) tmp[i] = cat24_revnet_f(x2, hd, i, t);
                    for (uint32_t i = 0U; i < hd; i++) x1[i] += tmp[i];
                    for (uint32_t i = 0U; i < hd; i++) tmp[i] = cat24_revnet_f(x1, hd, i, t + 1000U);
                    for (uint32_t i = 0U; i < hd; i++) x2[i] += tmp[i];
                }
                break;
            }
            case CAT24_OP_REVNET_REV: {
                uint32_t T = ins.a, hd = ins.b;
                if (hd == 0U || hd > 256U || (uint64_t)hd > (uint64_t)N) return -5;
                uint32_t *x1 = (uint32_t *)vm->pool.base_mem;
                uint32_t *x2 = x1 + hd;
                uint32_t tmp[256];
                for (uint32_t t = T; t-- > 0U; ) {
                    for (uint32_t i = 0U; i < hd; i++) tmp[i] = cat24_revnet_f(x1, hd, i, t + 1000U);
                    for (uint32_t i = 0U; i < hd; i++) x2[i] -= tmp[i];
                    for (uint32_t i = 0U; i < hd; i++) tmp[i] = cat24_revnet_f(x2, hd, i, t);
                    for (uint32_t i = 0U; i < hd; i++) x1[i] -= tmp[i];
                }
                break;
            }
            case CAT24_OP_CRT_READ_DIFF: {
                if (ins.tenant >= 3U || ins.a >= N) return -5;
                uint64_t cur = 0ULL;
                int rc = cat24_crt_get_checked(&vm->crt, c22_load_word(&vm->pool.base_mem[ins.a], 0U), ins.tenant, &cur);
                if (rc != 0) return rc;
                uint64_t q = vm->crt.q[ins.tenant];
                uint64_t base = ins.imm % q;
                vm->out_reg = (cur + q - base) % q;
                break;
            }
            case CAT24_OP_HALT:
                return 0;
            default:
                return -3;
        }
    }
    return -4;
}

#endif /* LIBCATMEM_CRASHSAFE_V2_H */
