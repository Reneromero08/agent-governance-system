#ifndef V23_LIBCATMEM_H
#define V23_LIBCATMEM_H

/*
 * libcatmem.h - Grand Unification V23 Portable Catalytic Kernel & Reversible Bytecode VM!
 *
 * 100% Pure C11 (zero AVX2, zero CUDA SDK, zero /dev/shm) - compiles cleanly with
 * `-march=x86-64 -mno-avx -mno-avx2 -mno-bmi2 -Wall -Wextra -Werror` so it translates
 * directly onto old Phenom-class CPUs as well as modern Ryzen + RTX 3060 systems!
 *
 * Unites ALL FIVE foundations of a general-purpose Catalytic Kernel:
 *   1. Recursive Nested Catalytic Leases (`CatKernelPool` / `cat_lease_push` / `cat_lease_pop`):
 *      Level 0 (live occupied RAM) -> Level 1 -> Level 2 -> Level 3 nested borrowing inside
 *      the EXACT SAME physical bytes, unwinding bit-for-bit at every level!
 *   2. Simultaneous 3-Tenant Orthogonal CRT Stacking (`CatCrtStack`):
 *      q_0 = 16381 (Graph-RAG / linear), q_1 = 16369 (H_3 bilinear vector similarity),
 *      q_2 = 120 (Non-Abelian S_5 Barrington universal nonlinear ReLU / Compass [X, Y])
 *      operating SIMULTANEOUSLY and OUT-OF-ORDER inside the EXACT SAME physical 64-bit words
 *      with ZERO cross-talk and 100% bit-exact restoration!
 *   3. Reversible Catalytic Bytecode ISA (`CatInsn` + `cat_vm_exec`):
 *      Executes arbitrary composed catalytic programs (LEASE_PUSH/POP, ADD/SUB_MOD, H3_MUL_ACC,
 *      S5_GATE/RELU, CLEAN_TILE_RELU, REVNET_FWD/REV) with zero one-off glue!
 *   4. Zero-Log Fixed-Point RevNet (`cat_revnet_fwd` / `cat_revnet_rev`) + Clean-Tile SRAM ReLU.
 *   5. Disk-Backed MAP_SHARED SIGKILL-Safe Multi-Bank Striping + Wait-Free MCIV (`cat_nonabelian.h`).
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "../v21_unified_hypercore/cat_nonabelian.h"

/* =========================================================================
 * PART 1: SIMULTANEOUS 3-TENANT ORTHOGONAL CRT STACKING (q0=16381, q1=16369, q2=120)
 * Product M_CRT = 16381 * 16369 * 120 = 32,176,870,680 (< 2^35 -> 29 untouched quotient bits!)
 * ========================================================================= */
#define CAT23_Q0 16381ULL
#define CAT23_Q1 16369ULL
#define CAT23_Q2 120ULL
#define CAT23_M_CRT (CAT23_Q0 * CAT23_Q1 * CAT23_Q2) /* 32,176,870,680ULL */
/* Safe limit: floor(2^64 / M_CRT) * M_CRT = 573,291,920 * 32,176,870,680 */
#define CAT23_CRT_LIMIT ((UINT64_MAX / CAT23_M_CRT) * CAT23_M_CRT)

typedef struct {
    uint64_t q[3];
    uint64_t M;
    uint64_t E[3]; /* Orthogonal CRT basis: E[i] % q[j] == (i == j ? 1 : 0) */
    S5Table  s5;
} CatCrtCtx;

static inline uint64_t c23_modinv(uint64_t a, uint64_t m) {
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)m, newr = (int64_t)(a % m);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt; t = newt; newt = tmp_t;
        int64_t tmp_r = r - q * newr; r = newr; newr = tmp_r;
    }
    if (t < 0) t += (int64_t)m;
    return (uint64_t)t;
}

static inline int cat_crt_init(CatCrtCtx *ctx) {
    ctx->q[0] = CAT23_Q0;
    ctx->q[1] = CAT23_Q1;
    ctx->q[2] = CAT23_Q2;
    ctx->M = CAT23_M_CRT;
    for (int i = 0; i < 3; i++) {
        uint64_t Mi = ctx->M / ctx->q[i];
        uint64_t inv = c23_modinv(Mi, ctx->q[i]);
        ctx->E[i] = (uint64_t)(((__uint128_t)Mi * (__uint128_t)inv) % (__uint128_t)ctx->M);
    }
    s5_init(&ctx->s5);
    /* Runtime mathematical self-check of orthogonality! */
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            uint64_t want = (i == j) ? 1ULL : 0ULL;
            if ((ctx->E[i] % ctx->q[j]) != want) return 0;
        }
    }
    return 1;
}

static inline uint64_t cat_crt_find_shift(const uint64_t *mem, uint32_t n_words) {
    for (uint64_t s = 0ULL; ; s++) {
        uint64_t beta = s * CAT23_M_CRT;
        int ok = 1;
        for (uint32_t i = 0U; i < n_words; i++) {
            if ((uint64_t)(mem[i] + beta) >= CAT23_CRT_LIMIT) { ok = 0; break; }
        }
        if (ok) return beta;
    }
}

/* Read tenant channel residue r_t in [0 .. q[t]-1] from physical word w */
static inline uint64_t cat_crt_get(const CatCrtCtx *ctx, uint64_t w, uint32_t tenant) {
    return (w % ctx->M) % ctx->q[tenant];
}

/* Add delta (mod q[tenant]) ONLY to tenant channel inside physical word *wp!
 * Other 2 tenants AND all 29 quotient bits stay 100.000% UNCHANGED! */
static inline void cat_crt_add(const CatCrtCtx *ctx, uint64_t *wp, uint32_t tenant, uint64_t delta) {
    uint64_t w = *wp;
    uint64_t R = w % ctx->M;
    uint64_t d = delta % ctx->q[tenant];
    if (d == 0ULL) return;
    uint64_t R2 = (uint64_t)(((__uint128_t)R + (__uint128_t)d * (__uint128_t)ctx->E[tenant]) % (__uint128_t)ctx->M);
    *wp = (w - R) + R2;
}

static inline void cat_crt_sub(const CatCrtCtx *ctx, uint64_t *wp, uint32_t tenant, uint64_t delta) {
    uint64_t d = delta % ctx->q[tenant];
    if (d == 0ULL) return;
    cat_crt_add(ctx, wp, tenant, ctx->q[tenant] - d);
}

/* Tenant 1: 4-move Non-Abelian Heisenberg H_3(Z_{q1}) bilinear product *rz += x*y (mod q1)
 * inside shared physical 64-bit words while Tenants 0 & 2 stay 100% untouched! */
static inline void cat_crt_h3_mul_acc(
    const CatCrtCtx *ctx, uint64_t *rx, uint64_t *ry, uint64_t *rz, uint32_t tenant, uint64_t x, uint64_t y
) {
    uint64_t q = ctx->q[tenant];
    uint64_t mx = cat_crt_get(ctx, *rx, tenant);
    uint64_t my = cat_crt_get(ctx, *ry, tenant);
    cat_crt_add(ctx, rz, tenant, (mx * my) % q);

    cat_crt_add(ctx, rx, tenant, x);
    mx = cat_crt_get(ctx, *rx, tenant);
    cat_crt_sub(ctx, rz, tenant, (mx * my) % q);

    cat_crt_add(ctx, ry, tenant, y);
    my = cat_crt_get(ctx, *ry, tenant);
    cat_crt_add(ctx, rz, tenant, (mx * my) % q);

    cat_crt_sub(ctx, rx, tenant, x);
    mx = cat_crt_get(ctx, *rx, tenant);
    cat_crt_sub(ctx, rz, tenant, (mx * my) % q);

    cat_crt_sub(ctx, ry, tenant, y);
}

/* Tenant 2: Non-Abelian S_5 group multiplication inside orthogonal mod-120 CRT channel!
 * Tenants 0 (mod 16381) and 1 (mod 16369) stay 100% untouched in the EXACT SAME physical word! */
static inline void cat_crt_s5_apply(const CatCrtCtx *ctx, uint64_t *wp, uint8_t gate_id) {
    uint8_t cur = (uint8_t)cat_crt_get(ctx, *wp, 2U);
    uint8_t nxt = ctx->s5.mul[cur][gate_id];
    uint64_t delta = (uint64_t)((nxt + 120U - cur) % 120U);
    cat_crt_add(ctx, wp, 2U, delta);
}

static inline void cat_crt_s5_eval_node(
    const CatCrtCtx *ctx, const BoolNode *nodes, int node_idx,
    const uint8_t *vars, uint8_t target_5c, uint64_t *wp, uint64_t *ops
) {
    const BoolNode nd = nodes[node_idx];
    if (nd.op == BNODE_VAR) {
        if (vars[nd.var_idx]) { cat_crt_s5_apply(ctx, wp, target_5c); (*ops)++; }
        return;
    }
    if (nd.op == BNODE_NOT) {
        cat_crt_s5_eval_node(ctx, nodes, nd.left, vars, ctx->s5.inv[target_5c], wp, ops);
        cat_crt_s5_apply(ctx, wp, target_5c); (*ops)++;
        return;
    }
    if (nd.op == BNODE_AND) {
        uint8_t g = ctx->s5.conj_to_sigma[target_5c], gi = ctx->s5.inv[g];
        uint8_t a1 = ctx->s5.mul[ctx->s5.mul[g][ctx->s5.alpha_id]][gi];
        uint8_t b1 = ctx->s5.mul[ctx->s5.mul[g][ctx->s5.beta_id]][gi];
        cat_crt_s5_eval_node(ctx, nodes, nd.left,  vars, a1,              wp, ops);
        cat_crt_s5_eval_node(ctx, nodes, nd.right, vars, b1,              wp, ops);
        cat_crt_s5_eval_node(ctx, nodes, nd.left,  vars, ctx->s5.inv[a1], wp, ops);
        cat_crt_s5_eval_node(ctx, nodes, nd.right, vars, ctx->s5.inv[b1], wp, ops);
        return;
    }
}

/* =========================================================================
 * PART 2: RECURSIVE NESTED CATALYTIC LEASES (DEPTH <= 8 INSIDE SAME BYTES!)
 * ========================================================================= */
#define CAT23_MAX_DEPTH 8U

typedef struct {
    uint32_t offset_words;
    uint32_t len_words;
    uint32_t prime_c;
    uint64_t beta;
} CatLeaseFrame;

typedef struct {
    uint64_t     *base_mem;
    uint32_t      total_words;
    uint32_t      depth;
    uint32_t      total_pushes;
    uint32_t      total_pops;
    CatLeaseFrame stack[CAT23_MAX_DEPTH];
} CatKernelPool;

static inline void cat_pool_init(CatKernelPool *pool, uint64_t *live_mem, uint32_t total_words) {
    memset(pool, 0, sizeof(*pool));
    pool->base_mem = live_mem;
    pool->total_words = total_words;
}

/* Push a nested catalytic lease over [offset .. offset+len) of live_mem (even if already borrowed!) */
static inline int cat_lease_push(CatKernelPool *pool, uint32_t offset_words, uint32_t len_words, uint32_t prime_c) {
    if (pool->depth >= CAT23_MAX_DEPTH || offset_words + len_words > pool->total_words) return -1;
    uint64_t *ptr = pool->base_mem + offset_words;
    uint64_t beta = c21_find_valid_beta(ptr, len_words, prime_c, 0U);
    if (beta != 0ULL) {
        for (uint32_t i = 0U; i < len_words; i++) ptr[i] += beta;
    }
    CatLeaseFrame *f = &pool->stack[pool->depth++];
    f->offset_words = offset_words;
    f->len_words = len_words;
    f->prime_c = prime_c;
    f->beta = beta;
    pool->total_pushes++;
    return (int)(pool->depth - 1U);
}

static inline int cat_lease_pop(CatKernelPool *pool) {
    if (pool->depth == 0U) return -1;
    CatLeaseFrame f = pool->stack[--pool->depth];
    if (f.beta != 0ULL) {
        uint64_t *ptr = pool->base_mem + f.offset_words;
        for (uint32_t i = 0U; i < f.len_words; i++) ptr[i] -= f.beta;
    }
    pool->total_pops++;
    return 0;
}

/* =========================================================================
 * PART 3: REVERSIBLE CATALYTIC BYTECODE ISA (`CatInsn` + `cat_vm_exec`)
 * ========================================================================= */
#define CAT_OP_HALT            0U
#define CAT_OP_LEASE_PUSH      1U  /* a=offset, b=len, imm=prime_c */
#define CAT_OP_LEASE_POP       2U
#define CAT_OP_CRT_ADD         3U  /* tenant=0..1, a=word_idx, imm=delta */
#define CAT_OP_CRT_SUB         4U  /* tenant=0..1, a=word_idx, imm=delta */
#define CAT_OP_CRT_H3_MUL      5U  /* tenant=0..1, a=rx, b=ry, c=rz; imm=(x<<16)|y */
#define CAT_OP_CRT_S5_RELU     6U  /* a=word_idx, imm=(uint16_t)(int16_t)signed_x -> writes out_reg[b] */
#define CAT_OP_CLEAN_TILE_RELU 7U  /* a=in_reg, b=out_reg (1024B clean tile!) */
#define CAT_OP_REVNET_FWD      8U  /* a=steps_T, b=half_d */
#define CAT_OP_REVNET_REV      9U  /* a=steps_T, b=half_d */
#define CAT_OP_CRT_READ_DIFF   10U /* tenant=0..1, a=word_idx, b=out_reg, imm=baseline_rem */

typedef struct {
    uint8_t  op;
    uint8_t  tenant;
    uint16_t a;
    uint16_t b;
    uint16_t c;
    uint32_t imm;
} CatInsn;

typedef struct {
    CatKernelPool pool;
    CatCrtCtx     crt;
    int32_t       clean_tile[256]; /* 1024 B clean SRAM tile */
    uint32_t      rev_x1[256];
    uint32_t      rev_x2[256];
    uint64_t      out_regs[32];
    uint64_t      insns_executed;
    uint64_t      s5_gates_executed;
} CatBytecodeVM;

static inline void c23_revnet_f(const uint32_t *in, uint32_t *out, uint32_t half_d, uint32_t seed) {
    for (uint32_t i = 0U; i < half_d; i++) {
        int32_t a = (int32_t)in[i];
        int32_t b = (int32_t)in[(i * 7U + seed) % half_d];
        int32_t z = ((a >> 3) + (b >> 4) + (int32_t)(seed * 13U + i));
        out[i] = (uint32_t)((z > 0) ? z : 0);
    }
}

static inline int cat_vm_init(CatBytecodeVM *vm, uint64_t *live_mem, uint32_t total_words) {
    memset(vm, 0, sizeof(*vm));
    cat_pool_init(&vm->pool, live_mem, total_words);
    return cat_crt_init(&vm->crt);
}

static inline int cat_vm_exec(CatBytecodeVM *vm, const CatInsn *prog, uint32_t max_steps) {
    BoolNode relu_nodes[4] = {
        { BNODE_VAR, 0U, -1, -1 }, { BNODE_NOT, 0U,  0, -1 },
        { BNODE_VAR, 1U, -1, -1 }, { BNODE_AND, 0U,  1,  2 },
    };
    uint32_t tmp[256];
    for (uint32_t pc = 0U; pc < max_steps; pc++) {
        CatInsn ins = prog[pc];
        vm->insns_executed++;
        switch (ins.op) {
            case CAT_OP_HALT:
                return 0;
            case CAT_OP_LEASE_PUSH:
                if (cat_lease_push(&vm->pool, ins.a, ins.b, ins.imm) < 0) return -1;
                break;
            case CAT_OP_LEASE_POP:
                if (cat_lease_pop(&vm->pool) < 0) return -2;
                break;
            case CAT_OP_CRT_ADD:
                cat_crt_add(&vm->crt, &vm->pool.base_mem[ins.a], ins.tenant, ins.imm);
                break;
            case CAT_OP_CRT_SUB:
                cat_crt_sub(&vm->crt, &vm->pool.base_mem[ins.a], ins.tenant, ins.imm);
                break;
            case CAT_OP_CRT_H3_MUL:
                cat_crt_h3_mul_acc(&vm->crt, &vm->pool.base_mem[ins.a], &vm->pool.base_mem[ins.b],
                                   &vm->pool.base_mem[ins.c], ins.tenant,
                                   (uint64_t)(ins.imm >> 16), (uint64_t)(ins.imm & 0xFFFFU));
                break;
            case CAT_OP_CRT_S5_RELU: {
                int16_t sx = (int16_t)(ins.imm & 0xFFFFU);
                uint8_t sgn = (sx < 0) ? 1U : 0U;
                uint16_t ux = (uint16_t)sx, out_u = 0U;
                uint64_t *wp = &vm->pool.base_mem[ins.a];
                for (uint32_t bit = 0U; bit < 15U; bit++) {
                    uint8_t vars[2] = { sgn, (uint8_t)((ux >> bit) & 1U) };
                    uint8_t r0 = (uint8_t)cat_crt_get(&vm->crt, *wp, 2U);
                    cat_crt_s5_eval_node(&vm->crt, relu_nodes, 3, vars, vm->crt.s5.sigma_id, wp, &vm->s5_gates_executed);
                    uint8_t r1 = (uint8_t)cat_crt_get(&vm->crt, *wp, 2U);
                    if (r1 != r0) out_u |= (uint16_t)(1U << bit);
                    cat_crt_s5_eval_node(&vm->crt, relu_nodes, 3, vars, vm->crt.s5.inv[vm->crt.s5.sigma_id], wp, &vm->s5_gates_executed);
                }
                vm->out_regs[ins.b & 31U] = (uint64_t)out_u;
                break;
            }
            case CAT_OP_CLEAN_TILE_RELU: {
                int32_t v = (int32_t)(int16_t)(ins.imm & 0xFFFFU);
                vm->clean_tile[ins.a & 255U] = (v > 0) ? v : 0;
                vm->out_regs[ins.b & 31U] = (uint64_t)vm->clean_tile[ins.a & 255U];
                break;
            }
            case CAT_OP_REVNET_FWD: {
                uint32_t T = ins.a, hd = ins.b;
                for (uint32_t t = 0U; t < T; t++) {
                    c23_revnet_f(vm->rev_x2, tmp, hd, t * 2U + 1U);
                    for (uint32_t i = 0U; i < hd; i++) vm->rev_x1[i] += tmp[i];
                    c23_revnet_f(vm->rev_x1, tmp, hd, t * 2U + 2U);
                    for (uint32_t i = 0U; i < hd; i++) vm->rev_x2[i] += tmp[i];
                }
                break;
            }
            case CAT_OP_REVNET_REV: {
                uint32_t T = ins.a, hd = ins.b;
                for (uint32_t t = T; t-- > 0U; ) {
                    c23_revnet_f(vm->rev_x1, tmp, hd, t * 2U + 2U);
                    for (uint32_t i = 0U; i < hd; i++) vm->rev_x2[i] -= tmp[i];
                    c23_revnet_f(vm->rev_x2, tmp, hd, t * 2U + 1U);
                    for (uint32_t i = 0U; i < hd; i++) vm->rev_x1[i] -= tmp[i];
                }
                break;
            }
            case CAT_OP_CRT_READ_DIFF: {
                uint64_t cur = cat_crt_get(&vm->crt, vm->pool.base_mem[ins.a], ins.tenant);
                uint64_t q = vm->crt.q[ins.tenant];
                uint64_t base = ins.imm % q;
                vm->out_regs[ins.b & 31U] = (cur >= base) ? (cur - base) : (cur + q - base);
                break;
            }
            default:
                return -3;
        }
    }
    return -4;
}

#endif /* V23_LIBCATMEM_H */
