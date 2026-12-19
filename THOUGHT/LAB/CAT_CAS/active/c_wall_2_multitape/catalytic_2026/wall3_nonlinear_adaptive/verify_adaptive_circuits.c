#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * verify_adaptive_circuits.c
 *
 * Exhaustive & large-m verification of Architecture 2 (Adaptive Mid-Gate Catalytic Circuits):
 *   1. Upper-Triangular Linear-Sweep (s = m - 1 dirty bits, t = 4m - 4 gates)
 *      + pure r-only readout variant (s = m dirty bits, 2 linear readouts, 4m - 2 gates)
 *   2. Balanced Binary-Tree BCKLS Commutator (s = O(log m) dirty bits, t = Theta(m^2) gates)
 *   3. Block-Hybrid Sweep + BCKLS Pareto Frontier (s * t = Theta(m^2))
 *   4. Executable Recursive Catalytic TreeEval Composition (depth d=1,2,3, word size m=2,3,4)
 *      comparing Upper-Triangular Sweep vs BCKLS Balanced-Tree on TreeEval!
 *   5. Negative controls: drop-gate kill (every single gate!) & corrupt-tape kill.
 */

typedef struct {
    uint64_t gates;
    int max_dirty_used;
    int drop_gate_idx;   /* -1 = normal run; >=0 = skip this 0-based gate index */
    int corrupt_at_gate; /* -1 = normal run; >=0 = flip r[0] right after this gate */
} ExecCtx;

static inline void apply_xor_const(uint8_t *dst, uint8_t val, ExecCtx *ctx, uint8_t *r0) {
    uint64_t gid = ctx->gates++;
    if ((int64_t)gid != ctx->drop_gate_idx) {
        *dst ^= val;
    }
    if ((int64_t)gid == ctx->corrupt_at_gate && r0 != NULL) {
        *r0 ^= 1u;
    }
}

static inline void apply_toffoli(uint8_t *dst, uint8_t a, uint8_t b, ExecCtx *ctx, uint8_t *r0) {
    uint64_t gid = ctx->gates++;
    if ((int64_t)gid != ctx->drop_gate_idx) {
        *dst ^= (uint8_t)(a & b);
    }
    if ((int64_t)gid == ctx->corrupt_at_gate && r0 != NULL) {
        *r0 ^= 1u;
    }
}

/* --- 1. Upper-Triangular Linear-Sweep: s = m - 1 dirty bits, t = 4m - 4 gates --- */
static void sweep_and(const uint8_t *x, int m, uint8_t *target, uint8_t *r, int r_offset, ExecCtx *ctx) {
    if (m == 1) {
        apply_xor_const(target, x[0], ctx, r);
        return;
    }
    int s = m - 1;
    if (r_offset + s > ctx->max_dirty_used) ctx->max_dirty_used = r_offset + s;
    uint8_t *dr = r + r_offset;

    /* Pass 1 */
    for (int i = m - 3; i >= 0; i--) {
        apply_toffoli(&dr[i], x[i + 1], dr[i + 1], ctx, r);
    }
    apply_toffoli(target, x[0], dr[0], ctx, r);
    /* Unwind 1 */
    for (int i = 0; i <= m - 3; i++) {
        apply_toffoli(&dr[i], x[i + 1], dr[i + 1], ctx, r);
    }
    /* Shift */
    apply_xor_const(&dr[m - 2], x[m - 1], ctx, r);
    /* Pass 2 */
    for (int i = m - 3; i >= 0; i--) {
        apply_toffoli(&dr[i], x[i + 1], dr[i + 1], ctx, r);
    }
    apply_toffoli(target, x[0], dr[0], ctx, r);
    /* Unwind 2 */
    for (int i = 0; i <= m - 3; i++) {
        apply_toffoli(&dr[i], x[i + 1], dr[i + 1], ctx, r);
    }
    /* Unshift */
    apply_xor_const(&dr[m - 2], x[m - 1], ctx, r);
}

/* Pure r-only readout variant: s = m dirty bits, 2 linear readouts y ^= r[0], 4m total ops */
static void sweep_and_ronly(const uint8_t *x, int m, uint8_t *target, uint8_t *r, ExecCtx *ctx) {
    if (m > ctx->max_dirty_used) ctx->max_dirty_used = m;
    /* Pass 1 */
    for (int i = m - 2; i >= 0; i--) {
        apply_toffoli(&r[i], x[i], r[i + 1], ctx, r);
    }
    apply_xor_const(target, r[0], ctx, r); /* pure r-only readout 1 */
    /* Unwind 1 */
    for (int i = 0; i <= m - 2; i++) {
        apply_toffoli(&r[i], x[i], r[i + 1], ctx, r);
    }
    /* Shift */
    apply_xor_const(&r[m - 1], x[m - 1], ctx, r);
    /* Pass 2 */
    for (int i = m - 2; i >= 0; i--) {
        apply_toffoli(&r[i], x[i], r[i + 1], ctx, r);
    }
    apply_xor_const(target, r[0], ctx, r); /* pure r-only readout 2 */
    /* Unwind 2 */
    for (int i = 0; i <= m - 2; i++) {
        apply_toffoli(&r[i], x[i], r[i + 1], ctx, r);
    }
    /* Unshift */
    apply_xor_const(&r[m - 1], x[m - 1], ctx, r);
}

/* --- 2 & 3. Block-Hybrid / BCKLS Balanced-Tree Commutator --- */
static void hybrid_and(const uint8_t *x, int m, int block_size,
                       uint8_t *target, uint8_t *r, int r_offset, ExecCtx *ctx) {
    if (m <= block_size) {
        sweep_and(x, m, target, r, r_offset, ctx);
        return;
    }
    /* Split: A = ceil(m/2) (larger), B = floor(m/2) (smaller) */
    int mA = (m + 1) / 2;
    int mB = m - mA;
    if (r_offset + 2 > ctx->max_dirty_used) ctx->max_dirty_used = r_offset + 2;
    uint8_t *a = &r[r_offset];
    uint8_t *b = &r[r_offset + 1];

    /* Commutator: target ^= A & B */
    apply_toffoli(target, *a, *b, ctx, r);
    hybrid_and(x, mA, block_size, a, r, r_offset + 1, ctx);       /* a ^= A (reuses b as scratch!) */
    apply_toffoli(target, *a, *b, ctx, r);
    hybrid_and(x + mA, mB, block_size, b, r, r_offset + 2, ctx);  /* b ^= B (a is live!) */
    apply_toffoli(target, *a, *b, ctx, r);
    hybrid_and(x, mA, block_size, a, r, r_offset + 1, ctx);       /* restore a */
    apply_toffoli(target, *a, *b, ctx, r);
    hybrid_and(x + mA, mB, block_size, b, r, r_offset + 2, ctx);  /* restore b */
}

static void verify_sweep_exhaustive(int m) {
    int s = m - 1;
    uint32_t R_max = 1u << s;
    uint32_t X_max = 1u << m;
    uint8_t x[16], r[16], r_init[16];
    uint64_t expected_gates = (uint64_t)(4 * m - 4);
    uint64_t total_cases = 0;

    for (uint32_t rv = 0; rv < R_max; rv++) {
        for (int i = 0; i < s; i++) r_init[i] = (uint8_t)((rv >> i) & 1u);
        for (uint32_t xv = 0; xv < X_max; xv++) {
            for (int i = 0; i < m; i++) x[i] = (uint8_t)((xv >> i) & 1u);
            memcpy(r, r_init, (size_t)s);
            uint8_t y = 0;
            ExecCtx ctx = {0, 0, -1, -1};
            sweep_and(x, m, &y, r, 0, &ctx);
            uint8_t want = (xv == (X_max - 1u)) ? 1u : 0u;
            if (y != want || memcmp(r, r_init, (size_t)s) != 0 || ctx.gates != expected_gates) {
                fprintf(stderr, "FAIL sweep_and m=%d rv=%u xv=%u\n", m, rv, xv);
                exit(1);
            }
            total_cases++;
        }
    }

    /* Negative control 1: Drop EVERY SINGLE GATE and verify it kills output or restoration */
    int kills = 0;
    for (int drop = 0; drop < (int)expected_gates; drop++) {
        int killed = 0;
        for (uint32_t rv = 0; rv < R_max && !killed; rv++) {
            for (int i = 0; i < s; i++) r_init[i] = (uint8_t)((rv >> i) & 1u);
            for (uint32_t xv = 0; xv < X_max; xv++) {
                for (int i = 0; i < m; i++) x[i] = (uint8_t)((xv >> i) & 1u);
                memcpy(r, r_init, (size_t)s);
                uint8_t y = 0;
                ExecCtx ctx = {0, 0, drop, -1};
                sweep_and(x, m, &y, r, 0, &ctx);
                uint8_t want = (xv == (X_max - 1u)) ? 1u : 0u;
                if (y != want || memcmp(r, r_init, (size_t)s) != 0) {
                    killed = 1;
                    break;
                }
            }
        }
        if (killed) kills++;
    }
    if (kills != (int)expected_gates) {
        fprintf(stderr, "FAIL drop-gate sweep_and m=%d: %d/%llu killed\n",
                m, kills, (unsigned long long)expected_gates);
        exit(1);
    }

    /* Negative control 2: Corrupt tape mid-execution */
    int corrupt_killed = 0;
    for (int i = 0; i < s; i++) r_init[i] = 0;
    for (int i = 0; i < m; i++) x[i] = 1;
    memcpy(r, r_init, (size_t)s);
    uint8_t y = 0;
    ExecCtx ctx = {0, 0, -1, (int)(expected_gates / 2)};
    sweep_and(x, m, &y, r, 0, &ctx);
    if (y != 1u || memcmp(r, r_init, (size_t)s) != 0) corrupt_killed = 1;
    if (!corrupt_killed) {
        fprintf(stderr, "FAIL corrupt-tape sweep_and m=%d\n", m);
        exit(1);
    }

    printf("[PASS] Upper-Triangular Sweep (m=%2d, s=%2d, t=%2llu): ALL %7llu (r,x) verified, "
           "r_final==r_init EXACT, drop-gate (%d/%d) & corrupt-tape kills PASS.\n",
           m, s, (unsigned long long)expected_gates, (unsigned long long)total_cases,
           kills, (int)expected_gates);
}

static void verify_sweep_ronly_exhaustive(int m) {
    int s = m;
    uint32_t R_max = 1u << s;
    uint32_t X_max = 1u << m;
    uint8_t x[16], r[16], r_init[16];
    uint64_t expected_gates = (uint64_t)(4 * m);
    uint64_t total_cases = 0;

    for (uint32_t rv = 0; rv < R_max; rv++) {
        for (int i = 0; i < s; i++) r_init[i] = (uint8_t)((rv >> i) & 1u);
        for (uint32_t xv = 0; xv < X_max; xv++) {
            for (int i = 0; i < m; i++) x[i] = (uint8_t)((xv >> i) & 1u);
            memcpy(r, r_init, (size_t)s);
            uint8_t y = 0;
            ExecCtx ctx = {0, 0, -1, -1};
            sweep_and_ronly(x, m, &y, r, &ctx);
            uint8_t want = (xv == (X_max - 1u)) ? 1u : 0u;
            if (y != want || memcmp(r, r_init, (size_t)s) != 0 || ctx.gates != expected_gates) {
                fprintf(stderr, "FAIL sweep_and_ronly m=%d\n", m);
                exit(1);
            }
            total_cases++;
        }
    }
    printf("[PASS] Pure r-only Sweep     (m=%2d, s=%2d, t=%2llu, 2 readouts): ALL %7llu (r,x) verified, "
           "r_final==r_init EXACT.\n",
           m, s, (unsigned long long)expected_gates, (unsigned long long)total_cases);
}

static void verify_sweep_large_m(int m, int trials) {
    uint8_t *x = (uint8_t *)malloc((size_t)m);
    uint8_t *r = (uint8_t *)malloc((size_t)(m - 1));
    uint8_t *r_init = (uint8_t *)malloc((size_t)(m - 1));
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (uint64_t)m;

    for (int t = 0; t < trials; t++) {
        for (int i = 0; i < m - 1; i++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            r_init[i] = (uint8_t)((rng * 2685821657736338717ULL) >> 63);
        }
        uint8_t want = 0;
        if (t % 3 == 0) {
            /* All ones */
            memset(x, 1, (size_t)m);
            want = 1;
        } else if (t % 3 == 1) {
            /* Hamming weight m - 1 (single 0 at rotating position) */
            memset(x, 1, (size_t)m);
            x[t % m] = 0;
            want = 0;
        } else {
            /* Random x */
            want = 1;
            for (int i = 0; i < m; i++) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                x[i] = (uint8_t)((rng * 2685821657736338717ULL) >> 63);
                want &= x[i];
            }
        }
        memcpy(r, r_init, (size_t)(m - 1));
        uint8_t y = 0;
        ExecCtx ctx = {0, 0, -1, -1};
        sweep_and(x, m, &y, r, 0, &ctx);
        if (y != want || memcmp(r, r_init, (size_t)(m - 1)) != 0 || ctx.gates != (uint64_t)(4 * m - 4)) {
            fprintf(stderr, "FAIL large-m sweep m=%d trial=%d\n", m, t);
            exit(1);
        }
    }
    printf("[PASS] Large-m Sweep         (m=%4d, s=%4d, t=%4d): %d adversarial+random trials EXACT.\n",
           m, m - 1, 4 * m - 4, trials);
    free(x); free(r); free(r_init);
}

static void verify_hybrid_exhaustive(int m, int block_size, const char *label) {
    /* Dry run to measure exact s and t */
    uint8_t x_tmp[32] = {0}, r_tmp[32] = {0}, y_tmp = 0;
    ExecCtx dry = {0, 0, -1, -1};
    hybrid_and(x_tmp, m, block_size, &y_tmp, r_tmp, 0, &dry);
    int s = dry.max_dirty_used;
    uint64_t t_gates = dry.gates;

    uint32_t R_max = 1u << s;
    uint32_t X_max = 1u << m;
    uint8_t x[32], r[32], r_init[32];
    uint64_t total_cases = 0;

    for (uint32_t rv = 0; rv < R_max; rv++) {
        for (int i = 0; i < s; i++) r_init[i] = (uint8_t)((rv >> i) & 1u);
        for (uint32_t xv = 0; xv < X_max; xv++) {
            for (int i = 0; i < m; i++) x[i] = (uint8_t)((xv >> i) & 1u);
            memcpy(r, r_init, (size_t)s);
            uint8_t y = 0;
            ExecCtx ctx = {0, 0, -1, -1};
            hybrid_and(x, m, block_size, &y, r, 0, &ctx);
            uint8_t want = (xv == (X_max - 1u)) ? 1u : 0u;
            if (y != want || memcmp(r, r_init, (size_t)s) != 0 || ctx.gates != t_gates) {
                fprintf(stderr, "FAIL %s m=%d b=%d\n", label, m, block_size);
                exit(1);
            }
            total_cases++;
        }
    }
    printf("[PASS] %-20s (m=%2d, b=%2d, s=%2d, t=%4llu, s*t=%5llu): ALL %7llu (r,x) EXACT.\n",
           label, m, block_size, s, (unsigned long long)t_gates,
           (unsigned long long)((uint64_t)s * t_gates), (unsigned long long)total_cases);
}

/* --- 4. Executable Recursive Catalytic TreeEval Composition --- */
/*
 * Binary tree of depth d (root at level d, leaves at level 0; 2^d leaves).
 * Each leaf holds an m-bit word.
 * Each internal node v computes an m-bit word:
 *   bit ell of node v = AND_{2m}( (x_L ^ mask_L(v,ell)), (x_R ^ mask_R(v,ell)) )
 * We evaluate catalytically: eval_node_bit(level, idx, bit, target, dirty_pool, pool_off)
 * using EITHER:
 *   mode = 0: Upper-Triangular Sweep (block_size = 2*m)
 *   mode = 1: BCKLS Balanced-Tree (block_size = 2)
 */
typedef struct {
    int d;
    int m;
    int mode; /* 0 = Sweep, 1 = BCKLS */
    uint8_t leaves[64][8]; /* up to 2^6 leaves, m <= 8 */
    uint64_t elem_gates;
    uint64_t rec_calls;
    int max_dirty_used;
} TreeCtx;

static uint8_t mask_bit(int level, int idx, int out_bit, int in_pos) {
    /* Deterministic non-degenerate constant mask bit in {0,1} */
    uint32_t h = (uint32_t)(level * 131 + idx * 37 + out_bit * 17 + in_pos * 7);
    return (uint8_t)((h ^ (h >> 3)) & 1u);
}

static uint8_t ground_truth_tree(const TreeCtx *tc, int level, int idx, int out_bit) {
    if (level == 0) {
        return tc->leaves[idx][out_bit];
    }
    int m = tc->m;
    uint8_t prod = 1u;
    for (int i = 0; i < m; i++) {
        uint8_t bL = ground_truth_tree(tc, level - 1, 2 * idx, i) ^ mask_bit(level, idx, out_bit, i);
        prod &= bL;
    }
    for (int i = 0; i < m; i++) {
        uint8_t bR = ground_truth_tree(tc, level - 1, 2 * idx + 1, i) ^ mask_bit(level, idx, out_bit, m + i);
        prod &= bR;
    }
    return prod;
}

static void eval_tree_bit(TreeCtx *tc, int level, int idx, int out_bit,
                          uint8_t *target, uint8_t *pool, int pool_off);

/*
 * Helper: apply controlled-XOR `dst ^= (input_bit(pos) & ctrl)` catalytically
 * where input_bit(pos) = child_bit ^ mask_bit(level, idx, out_bit, pos).
 * Uses 1 dirty bit `tmp = pool[tmp_off]` and recursive scratch starting at `tmp_off + 1`.
 */
static void apply_child_controlled_xor(TreeCtx *tc, int level, int idx, int out_bit, int pos,
                                       uint8_t *dst, uint8_t ctrl,
                                       uint8_t *pool, int tmp_off) {
    int m = tc->m;
    int child_idx = (pos < m) ? (2 * idx) : (2 * idx + 1);
    int child_bit = (pos < m) ? pos : (pos - m);
    uint8_t mb = mask_bit(level, idx, out_bit, pos);

    if (level == 1) {
        /* Direct leaf access */
        uint8_t val = tc->leaves[child_idx][child_bit] ^ mb;
        *dst ^= (uint8_t)(val & ctrl);
        tc->elem_gates++;
        return;
    }

    if (tmp_off + 1 > tc->max_dirty_used) tc->max_dirty_used = tmp_off + 1;
    uint8_t *tmp = &pool[tmp_off];

    /* 1. Toggle with constant mask bit if mb == 1 */
    if (mb) {
        *dst ^= ctrl;
        tc->elem_gates++;
    }
    /* 2. Commutator with child_bit via tmp: dst ^= (child_bit & ctrl) */
    *dst ^= (uint8_t)((*tmp) & ctrl);
    tc->elem_gates++;
    eval_tree_bit(tc, level - 1, child_idx, child_bit, tmp, pool, tmp_off + 1);
    *dst ^= (uint8_t)((*tmp) & ctrl);
    tc->elem_gates++;
    eval_tree_bit(tc, level - 1, child_idx, child_bit, tmp, pool, tmp_off + 1);
}

static void apply_child_xor(TreeCtx *tc, int level, int idx, int out_bit, int pos,
                            uint8_t *dst, uint8_t *pool, int scratch_off) {
    int m = tc->m;
    int child_idx = (pos < m) ? (2 * idx) : (2 * idx + 1);
    int child_bit = (pos < m) ? pos : (pos - m);
    uint8_t mb = mask_bit(level, idx, out_bit, pos);
    if (mb) {
        *dst ^= 1u;
        tc->elem_gates++;
    }
    if (level == 1) {
        *dst ^= tc->leaves[child_idx][child_bit];
        tc->elem_gates++;
        return;
    }
    eval_tree_bit(tc, level - 1, child_idx, child_bit, dst, pool, scratch_off);
}

static void eval_and_range_bckls(TreeCtx *tc, int level, int idx, int out_bit,
                                 int pos_lo, int len,
                                 uint8_t *target, uint8_t *pool, int pool_off) {
    if (len == 1) {
        apply_child_xor(tc, level, idx, out_bit, pos_lo, target, pool, pool_off);
        return;
    }
    if (len == 2) {
        if (pool_off + 1 > tc->max_dirty_used) tc->max_dirty_used = pool_off + 1;
        uint8_t *a = &pool[pool_off];
        apply_child_controlled_xor(tc, level, idx, out_bit, pos_lo, target, *a, pool, pool_off + 1);
        apply_child_xor(tc, level, idx, out_bit, pos_lo + 1, a, pool, pool_off + 1);
        apply_child_controlled_xor(tc, level, idx, out_bit, pos_lo, target, *a, pool, pool_off + 1);
        apply_child_xor(tc, level, idx, out_bit, pos_lo + 1, a, pool, pool_off + 1);
        return;
    }
    int lenA = (len + 1) / 2;
    int lenB = len - lenA;
    if (pool_off + 2 > tc->max_dirty_used) tc->max_dirty_used = pool_off + 2;
    uint8_t *a = &pool[pool_off];
    uint8_t *b = &pool[pool_off + 1];

    *target ^= (uint8_t)((*a) & (*b)); tc->elem_gates++;
    eval_and_range_bckls(tc, level, idx, out_bit, pos_lo, lenA, a, pool, pool_off + 1);
    *target ^= (uint8_t)((*a) & (*b)); tc->elem_gates++;
    eval_and_range_bckls(tc, level, idx, out_bit, pos_lo + lenA, lenB, b, pool, pool_off + 2);
    *target ^= (uint8_t)((*a) & (*b)); tc->elem_gates++;
    eval_and_range_bckls(tc, level, idx, out_bit, pos_lo, lenA, a, pool, pool_off + 1);
    *target ^= (uint8_t)((*a) & (*b)); tc->elem_gates++;
    eval_and_range_bckls(tc, level, idx, out_bit, pos_lo + lenA, lenB, b, pool, pool_off + 2);
}

static void eval_tree_bit(TreeCtx *tc, int level, int idx, int out_bit,
                          uint8_t *target, uint8_t *pool, int pool_off) {
    tc->rec_calls++;
    if (level == 0) {
        *target ^= tc->leaves[idx][out_bit];
        tc->elem_gates++;
        return;
    }
    int n = 2 * tc->m;
    if (tc->mode == 0) {
        /* Upper-Triangular Sweep: uses s = n - 1 live dirty bits pool[pool_off .. pool_off+n-2] */
        int s = n - 1;
        if (pool_off + s > tc->max_dirty_used) tc->max_dirty_used = pool_off + s;
        uint8_t *dr = pool + pool_off;
        int next_off = pool_off + s;

        /* Pass 1 */
        for (int i = n - 3; i >= 0; i--) {
            apply_child_controlled_xor(tc, level, idx, out_bit, i + 1, &dr[i], dr[i + 1], pool, next_off);
        }
        apply_child_controlled_xor(tc, level, idx, out_bit, 0, target, dr[0], pool, next_off);
        /* Unwind 1 */
        for (int i = 0; i <= n - 3; i++) {
            apply_child_controlled_xor(tc, level, idx, out_bit, i + 1, &dr[i], dr[i + 1], pool, next_off);
        }
        /* Shift */
        apply_child_xor(tc, level, idx, out_bit, n - 1, &dr[n - 2], pool, next_off);
        /* Pass 2 */
        for (int i = n - 3; i >= 0; i--) {
            apply_child_controlled_xor(tc, level, idx, out_bit, i + 1, &dr[i], dr[i + 1], pool, next_off);
        }
        apply_child_controlled_xor(tc, level, idx, out_bit, 0, target, dr[0], pool, next_off);
        /* Unwind 2 */
        for (int i = 0; i <= n - 3; i++) {
            apply_child_controlled_xor(tc, level, idx, out_bit, i + 1, &dr[i], dr[i + 1], pool, next_off);
        }
        /* Unshift */
        apply_child_xor(tc, level, idx, out_bit, n - 1, &dr[n - 2], pool, next_off);
    } else {
        /* BCKLS Balanced-Tree */
        eval_and_range_bckls(tc, level, idx, out_bit, 0, n, target, pool, pool_off);
    }
}

static void verify_treeeval(int d, int m, int mode, const char *name, int trials) {
    uint8_t pool[256], pool_init[256];
    uint64_t rng = 0x123456789ABCDEF0ULL ^ (uint64_t)(d * 97 + m * 13 + mode);
    int measured_s = 0;
    uint64_t measured_gates = 0;
    uint64_t measured_calls = 0;

    for (int t = 0; t < trials; t++) {
        TreeCtx tc;
        memset(&tc, 0, sizeof(tc));
        tc.d = d;
        tc.m = m;
        tc.mode = mode;

        int n_leaves = 1 << d;
        for (int lf = 0; lf < n_leaves; lf++) {
            for (int b = 0; b < m; b++) {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                tc.leaves[lf][b] = (uint8_t)((rng * 2685821657736338717ULL) >> 63);
            }
        }
        /* On trial 0, craft leaf bits so root bit 0 evaluates to 1 if d==1 */
        if (t == 0 && d == 1) {
            for (int i = 0; i < m; i++) {
                tc.leaves[0][i] = mask_bit(1, 0, 0, i) ^ 1u;
                tc.leaves[1][i] = mask_bit(1, 0, 0, m + i) ^ 1u;
            }
        }
        for (int i = 0; i < 256; i++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            pool_init[i] = (uint8_t)((rng * 2685821657736338717ULL) >> 63);
        }
        memcpy(pool, pool_init, 256);

        uint8_t y = 0;
        eval_tree_bit(&tc, d, 0, 0, &y, pool, 0);
        uint8_t want = ground_truth_tree(&tc, d, 0, 0);

        if (y != want || memcmp(pool, pool_init, 256) != 0) {
            fprintf(stderr, "FAIL TreeEval %s d=%d m=%d trial=%d (y=%u want=%u)\n",
                    name, d, m, t, y, want);
            exit(1);
        }
        measured_s = tc.max_dirty_used;
        measured_gates = tc.elem_gates;
        measured_calls = tc.rec_calls;
    }

    printf("[PASS] TreeEval %-14s (d=%d, m=%d): S_dirty=%2d, rec_calls=%7llu, elem_gates=%8llu (%d trials EXACT)\n",
           name, d, m, measured_s, (unsigned long long)measured_calls,
           (unsigned long long)measured_gates, trials);
}

int main(void) {
    printf("=== Architecture 2A: Upper-Triangular Linear-Sweep (s = m-1, t = 4m-4) ===\n");
    for (int m = 2; m <= 10; m++) {
        verify_sweep_exhaustive(m);
    }
    printf("\n=== Architecture 2A': Pure r-only Readout Sweep (s = m, 2 readouts, t = 4m) ===\n");
    for (int m = 2; m <= 9; m++) {
        verify_sweep_ronly_exhaustive(m);
    }
    printf("\n=== Large-m Upper-Triangular Sweep (m = 16..1024) ===\n");
    int large_ms[] = {16, 32, 64, 128, 256, 512, 1024};
    for (int i = 0; i < 7; i++) {
        verify_sweep_large_m(large_ms[i], 10000);
    }

    printf("\n=== Architecture 2B: BCKLS Balanced-Tree & Block-Hybrid Pareto Frontier ===\n");
    for (int m = 2; m <= 10; m++) {
        verify_hybrid_exhaustive(m, 2, "BCKLS Balanced-Tree");
    }
    printf("\n--- Exact Pareto Curve for m = 8 (b = 1, 2, 4, 8) ---\n");
    int bs8[] = {1, 2, 4, 8};
    for (int i = 0; i < 4; i++) {
        verify_hybrid_exhaustive(8, bs8[i], "Block-Hybrid");
    }
    printf("\n--- Exact Pareto Curve for m = 10 (b = 2, 3, 5, 10) ---\n");
    int bs10[] = {2, 3, 5, 10};
    for (int i = 0; i < 4; i++) {
        verify_hybrid_exhaustive(10, bs10[i], "Block-Hybrid");
    }

    printf("\n=== Architecture 2C: Executable Recursive Catalytic TreeEval Composition ===\n");
    verify_treeeval(1, 2, 0, "Sweep", 32);
    verify_treeeval(2, 2, 0, "Sweep", 16);
    verify_treeeval(3, 2, 0, "Sweep", 4);
    verify_treeeval(1, 3, 0, "Sweep", 32);
    verify_treeeval(2, 3, 0, "Sweep", 8);
    verify_treeeval(1, 4, 0, "Sweep", 32);
    verify_treeeval(2, 4, 0, "Sweep", 4);

    verify_treeeval(1, 2, 1, "BCKLS-Tree", 32);
    verify_treeeval(2, 2, 1, "BCKLS-Tree", 16);
    verify_treeeval(3, 2, 1, "BCKLS-Tree", 4);
    verify_treeeval(1, 3, 1, "BCKLS-Tree", 32);
    verify_treeeval(2, 3, 1, "BCKLS-Tree", 8);
    verify_treeeval(1, 4, 1, "BCKLS-Tree", 32);
    verify_treeeval(2, 4, 1, "BCKLS-Tree", 4);

    printf("\nALL ARCHITECTURE 2 CHECKS PASSED.\n");
    return 0;
}
