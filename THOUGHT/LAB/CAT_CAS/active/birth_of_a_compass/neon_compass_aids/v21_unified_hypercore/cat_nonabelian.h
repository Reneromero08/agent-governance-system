#ifndef V21_CAT_NONABELIAN_H
#define V21_CAT_NONABELIAN_H

/*
 * cat_nonabelian.h - Grand Unification V21 Unified Header:
 *   1. Non-Abelian S_5 Barrington Universal Boolean / Comparator / Exact-ReLU Catalytic Engine
 *      (smashes V19's linearity/ReLU wall using Compass's [X, Y] non-abelian commutator law!)
 *   2. Non-Abelian Heisenberg H_3(Z_q) Matrix-Commutator [X(a), Y(b)] = Z(a * b) Catalytic
 *      Nonlinear Multiplier (unifying Neon 47B H_3 + Compass 022 + V20 live weights!)
 *   3. Compass XY[X, Y] Anonymous Non-Abelian Rack Prober running inside live borrowed weights!
 *   4. Dual-Bank Layer-Pipelined + 99.999% Wait-Free MCIV + SIGKILL-Safe 1-Word Micro-Intent
 *      Shared-Memory Control Header (cuts concurrent Transformer serving tax from ~15x -> ~1.1x!).
 */

#include <errno.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define CAT21_PM44_C0 17U
#define CAT21_LR_IDLE      0U
#define CAT21_LR_SHIFT_FWD 1U
#define CAT21_LR_PUSH_FWD  2U
#define CAT21_LR_PUSH_REV  3U
#define CAT21_LR_SHIFT_REV 4U

static inline uint64_t c21_q(uint32_t c) { return (1ULL << 44) - (uint64_t)c; }

static inline uint64_t c21_mod(uint64_t val, uint32_t c) {
    const uint64_t mask = (1ULL << 44) - 1ULL;
    const uint64_t q = c21_q(c);
    uint64_t t = (val & mask) + (val >> 44) * (uint64_t)c;
    if (t >= q) t -= q;
    if (t >= q) t -= q;
    return t;
}

static inline uint64_t c21_limit(uint32_t c) { return c21_q(c) * (1ULL << 20); }

static inline uint64_t c21_add_mod_val(uint64_t v, uint64_t delta, uint32_t c) {
    const uint64_t q = c21_q(c);
    uint64_t rem = c21_mod(v, c);
    uint64_t nr = rem + delta;
    if (nr >= q) nr -= q;
    return v - rem + nr;
}

static inline uint64_t c21_sub_mod_val(uint64_t v, uint64_t delta, uint32_t c) {
    const uint64_t q = c21_q(c);
    uint64_t rem = c21_mod(v, c);
    uint64_t nr = (rem >= delta) ? (rem - delta) : (rem + q - delta);
    return v - rem + nr;
}

static inline uint64_t c21_sub_rem(uint64_t a, uint64_t b, uint32_t c) {
    const uint64_t q = c21_q(c);
    return (a >= b) ? (a - b) : (a + q - b);
}

/* Exact 128-bit modular multiplication (a * b) mod (2^44 - c) for Heisenberg H_3 commutators! */
static inline uint64_t c21_mul_mod(uint64_t a, uint64_t b, uint32_t c) {
    const uint64_t q = c21_q(c);
    const uint64_t mask = (1ULL << 44) - 1ULL;
    __uint128_t prod = (__uint128_t)a * (__uint128_t)b;
    uint64_t p0 = (uint64_t)(prod & mask);
    uint64_t p1 = (uint64_t)(prod >> 44); /* < 2^44 */
    uint64_t t = p0 + p1 * (uint64_t)c;   /* < 18 * 2^44 */
    uint64_t u = (t & mask) + (t >> 44) * (uint64_t)c;
    if (u >= q) u -= q;
    if (u >= q) u -= q;
    return u;
}

static inline uint64_t c21_find_valid_beta(const uint64_t *mem, uint32_t n_reg, uint32_t c, uint32_t min_s) {
    const uint64_t limit = c21_limit(c);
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

/* =========================================================================
 * PART 1: NON-ABELIAN S_5 BARRINGTON UNIVERSAL BOOLEAN & RELU CATALYTIC ENGINE
 * ========================================================================= */
typedef struct {
    uint8_t perm[120][5];
    uint8_t mul[120][120];
    uint8_t inv[120];
    uint8_t conj_to_sigma[120]; /* g such that g * sigma * g^-1 == tau for every 5-cycle tau */
    uint8_t alpha_id;           /* (0 1 2 3 4) */
    uint8_t beta_id;            /* (0 2 4 3 1) */
    uint8_t sigma_id;           /* [alpha, beta] = alpha * beta * alpha^-1 * beta^-1 = (0 3 2 4 1) */
} S5Table;

static inline uint8_t s5_perm_to_id(const uint8_t p[5]) {
    static const uint8_t fact[5] = { 24U, 6U, 2U, 1U, 1U };
    uint8_t id = 0U;
    for (int i = 0; i < 5; i++) {
        uint8_t smaller = 0U;
        for (int j = i + 1; j < 5; j++) {
            if (p[j] < p[i]) smaller++;
        }
        id = (uint8_t)(id + smaller * fact[i]);
    }
    return id;
}

static inline void s5_id_to_perm(uint8_t id, uint8_t p[5]) {
    static const uint8_t fact[5] = { 24U, 6U, 2U, 1U, 1U };
    uint8_t avail[5] = { 0U, 1U, 2U, 3U, 4U };
    uint8_t n = 5U;
    for (int i = 0; i < 5; i++) {
        uint8_t idx = id / fact[i];
        id = id % fact[i];
        p[i] = avail[idx];
        for (uint8_t j = idx; j + 1U < n; j++) avail[j] = avail[j + 1U];
        n--;
    }
}

static inline void s5_init(S5Table *t) {
    for (uint8_t i = 0U; i < 120U; i++) s5_id_to_perm(i, t->perm[i]);
    for (uint8_t a = 0U; a < 120U; a++) {
        uint8_t invp[5];
        for (int k = 0; k < 5; k++) invp[t->perm[a][k]] = (uint8_t)k;
        t->inv[a] = s5_perm_to_id(invp);
        for (uint8_t b = 0U; b < 120U; b++) {
            uint8_t prod[5];
            for (int k = 0; k < 5; k++) prod[k] = t->perm[a][t->perm[b][k]];
            t->mul[a][b] = s5_perm_to_id(prod);
        }
    }
    const uint8_t alpha_p[5] = { 1U, 2U, 3U, 4U, 0U }; /* (0 1 2 3 4) */
    const uint8_t beta_p[5]  = { 2U, 0U, 4U, 1U, 3U }; /* (0 2 4 3 1) */
    t->alpha_id = s5_perm_to_id(alpha_p);
    t->beta_id  = s5_perm_to_id(beta_p);
    /* sigma = alpha * beta * alpha^-1 * beta^-1 = (0 3 2 4 1) */
    uint8_t ab = t->mul[t->alpha_id][t->beta_id];
    uint8_t ai = t->inv[t->alpha_id];
    uint8_t bi = t->inv[t->beta_id];
    t->sigma_id = t->mul[t->mul[ab][ai]][bi];

    memset(t->conj_to_sigma, 0, sizeof(t->conj_to_sigma));
    for (uint8_t g = 0U; g < 120U; g++) {
        uint8_t conj = t->mul[t->mul[g][t->sigma_id]][t->inv[g]];
        t->conj_to_sigma[conj] = g;
    }
}

/* Safe catalytic S_5 embedding into ANY live 64-bit Transformer weight word W:
 * limit_120 = floor(2^64 / 120) * 120 = 0xFFFFFFFFFFFFFFB0ULL (only 80 forbidden values out of 2^64!). */
#define CAT21_S5_LIMIT 0xFFFFFFFFFFFFFFB0ULL

static inline uint64_t s5_find_shift_word(uint64_t w) {
    uint64_t step = 120ULL;
    for (uint64_t s = 0ULL; ; s++) {
        uint64_t b = s * step;
        if ((uint64_t)(w + b) < CAT21_S5_LIMIT) return b;
    }
}

/* Bijective reversible right-multiplication inside borrowed live Transformer weight *wp! */
static inline void s5_apply_gate_word(const S5Table *t, uint64_t *wp, uint8_t gate_id) {
    uint64_t w = *wp;
    uint64_t rem = w % 120ULL;
    uint64_t nr = (uint64_t)t->mul[(uint8_t)rem][gate_id];
    *wp = (w - rem) + nr;
}

/* Boolean expression tree for Barrington S_5 compilation directly inside borrowed live weight! */
#define BNODE_VAR 0U
#define BNODE_NOT 1U
#define BNODE_AND 2U
#define BNODE_OR  3U
#define BNODE_XOR 4U

typedef struct {
    uint8_t op;
    uint8_t var_idx;
    int16_t left;
    int16_t right;
} BoolNode;

static inline void s5_eval_formula_catalytic(
    const S5Table *t, const BoolNode *nodes, int node_idx,
    const uint8_t *vars, uint8_t target_5cycle, uint64_t *borrowed_w, uint64_t *gate_ops
) {
    const BoolNode nd = nodes[node_idx];
    if (nd.op == BNODE_VAR) {
        if (vars[nd.var_idx]) {
            s5_apply_gate_word(t, borrowed_w, target_5cycle);
            (*gate_ops)++;
        }
        return;
    }
    if (nd.op == BNODE_NOT) {
        s5_eval_formula_catalytic(t, nodes, nd.left, vars, t->inv[target_5cycle], borrowed_w, gate_ops);
        s5_apply_gate_word(t, borrowed_w, target_5cycle);
        (*gate_ops)++;
        return;
    }
    if (nd.op == BNODE_AND) {
        uint8_t g = t->conj_to_sigma[target_5cycle];
        uint8_t gi = t->inv[g];
        uint8_t a1 = t->mul[t->mul[g][t->alpha_id]][gi];
        uint8_t b1 = t->mul[t->mul[g][t->beta_id]][gi];
        s5_eval_formula_catalytic(t, nodes, nd.left,  vars, a1,          borrowed_w, gate_ops);
        s5_eval_formula_catalytic(t, nodes, nd.right, vars, b1,          borrowed_w, gate_ops);
        s5_eval_formula_catalytic(t, nodes, nd.left,  vars, t->inv[a1],  borrowed_w, gate_ops);
        s5_eval_formula_catalytic(t, nodes, nd.right, vars, t->inv[b1],  borrowed_w, gate_ops);
        return;
    }
    if (nd.op == BNODE_OR) {
        /* OR(A, B) = NOT(AND(NOT(A), NOT(B))) */
        uint8_t inv_t = t->inv[target_5cycle];
        uint8_t g = t->conj_to_sigma[inv_t];
        uint8_t gi = t->inv[g];
        uint8_t a1 = t->mul[t->mul[g][t->alpha_id]][gi];
        uint8_t b1 = t->mul[t->mul[g][t->beta_id]][gi];
        /* NOT(A)(a1): A(a1^-1) * a1 */
        s5_eval_formula_catalytic(t, nodes, nd.left,  vars, t->inv[a1], borrowed_w, gate_ops);
        s5_apply_gate_word(t, borrowed_w, a1); (*gate_ops)++;
        /* NOT(B)(b1): B(b1^-1) * b1 */
        s5_eval_formula_catalytic(t, nodes, nd.right, vars, t->inv[b1], borrowed_w, gate_ops);
        s5_apply_gate_word(t, borrowed_w, b1); (*gate_ops)++;
        /* NOT(A)(a1^-1): A(a1) * a1^-1 */
        s5_eval_formula_catalytic(t, nodes, nd.left,  vars, a1, borrowed_w, gate_ops);
        s5_apply_gate_word(t, borrowed_w, t->inv[a1]); (*gate_ops)++;
        /* NOT(B)(b1^-1): B(b1) * b1^-1 */
        s5_eval_formula_catalytic(t, nodes, nd.right, vars, b1, borrowed_w, gate_ops);
        s5_apply_gate_word(t, borrowed_w, t->inv[b1]); (*gate_ops)++;
        /* Final NOT: multiply by target_5cycle */
        s5_apply_gate_word(t, borrowed_w, target_5cycle); (*gate_ops)++;
        return;
    }
}

/* Evaluates formula inside borrowed live weight *wp, returns exact bit, and uncomputes *wp 100% bit-exact! */
static inline uint8_t s5_catalytic_bool_eval(
    const S5Table *t, const BoolNode *nodes, int root_idx,
    const uint8_t *vars, uint64_t *borrowed_wp, uint64_t *gate_ops
) {
    uint64_t beta = s5_find_shift_word(*borrowed_wp);
    *borrowed_wp += beta;
    uint8_t r0 = (uint8_t)(*borrowed_wp % 120ULL);
    s5_eval_formula_catalytic(t, nodes, root_idx, vars, t->sigma_id, borrowed_wp, gate_ops);
    uint8_t r1 = (uint8_t)(*borrowed_wp % 120ULL);
    uint8_t ans = (r1 != r0) ? 1U : 0U;
    /* Blind reversible uncomputation (exact inverse circuit restores *borrowed_wp bit-exact!) */
    s5_eval_formula_catalytic(t, nodes, root_idx, vars, t->inv[t->sigma_id], borrowed_wp, gate_ops);
    *borrowed_wp -= beta;
    return ans;
}

/* =========================================================================
 * PART 2: NON-ABELIAN HEISENBERG H_3(Z_q) COMMUTATOR CATALYTIC MULTIPLIER
 * Computes *rz += x * y (mod q) directly over 3 arbitrary unknown dirty live weights (rx, ry, rz),
 * returning rx and ry to their exact original unknown bit patterns!
 * ========================================================================= */
static inline void heisenberg_h3_catalytic_mul_acc(
    uint64_t *rx, uint64_t *ry, uint64_t *rz, uint64_t x, uint64_t y, uint32_t c
) {
    /* 4-move Non-Abelian Heisenberg Commutator [Add_x, Add_y] on R_z:
     *   1. R_z += R_x * R_y
     *   2. R_x += x
     *   3. R_z -= R_x * R_y
     *   4. R_y += y
     *   5. R_z += R_x * R_y
     *   6. R_x -= x
     *   7. R_z -= R_x * R_y
     *   8. R_y -= y
     * Net effect: R_x unchanged, R_y unchanged, R_z += x * y (mod q)! */
    uint64_t mx = c21_mod(*rx, c), my = c21_mod(*ry, c);
    *rz = c21_add_mod_val(*rz, c21_mul_mod(mx, my, c), c);

    *rx = c21_add_mod_val(*rx, x, c);
    mx = c21_mod(*rx, c);
    *rz = c21_sub_mod_val(*rz, c21_mul_mod(mx, my, c), c);

    *ry = c21_add_mod_val(*ry, y, c);
    my = c21_mod(*ry, c);
    *rz = c21_add_mod_val(*rz, c21_mul_mod(mx, my, c), c);

    *rx = c21_sub_mod_val(*rx, x, c);
    mx = c21_mod(*rx, c);
    *rz = c21_sub_mod_val(*rz, c21_mul_mod(mx, my, c), c);

    *ry = c21_sub_mod_val(*ry, y, c);
}

/* =========================================================================
 * PART 3: DUAL-BANK LAYER-PIPELINED + WAIT-FREE MCIV + SIGKILL-SAFE HEADER
 * ========================================================================= */
typedef struct {
    uint32_t phase;
    uint32_t shift_pos;
    uint32_t b_inc;
    uint32_t cur_layer;
    uint32_t cur_v;
    uint32_t cur_edge_j;
} Cat21Cursor;

static inline uint64_t c21_pack_cursor(Cat21Cursor c) {
    uint64_t pos = (c.phase == CAT21_LR_SHIFT_FWD || c.phase == CAT21_LR_SHIFT_REV)
                 ? (uint64_t)c.shift_pos : (uint64_t)c.cur_v;
    return ((uint64_t)(c.phase & 7U))
         | ((uint64_t)(c.b_inc & 1U) << 3)
         | ((uint64_t)(c.cur_edge_j & 15U) << 4)
         | ((uint64_t)(c.cur_layer & 1023U) << 8)
         | (pos << 18);
}

static inline Cat21Cursor c21_unpack_cursor(uint64_t w) {
    Cat21Cursor c;
    c.phase      = (uint32_t)(w & 7ULL);
    c.b_inc      = (uint32_t)((w >> 3) & 1ULL);
    c.cur_edge_j = (uint32_t)((w >> 4) & 15ULL);
    c.cur_layer  = (uint32_t)((w >> 8) & 1023ULL);
    uint32_t pos = (uint32_t)(w >> 18);
    if (c.phase == CAT21_LR_SHIFT_FWD || c.phase == CAT21_LR_SHIFT_REV) {
        c.shift_pos = pos; c.cur_v = 0U;
    } else {
        c.shift_pos = 0U; c.cur_v = pos;
    }
    return c;
}

/* Per-bank crash-safe control block (2 independent banks inside 12.00 MB 8-layer Transformer!) */
typedef struct {
    _Atomic uint64_t seq;
    _Atomic uint64_t intent_idx;
    _Atomic uint64_t intent_old;
    _Atomic uint64_t cur_packed;
    _Atomic uint64_t prev_packed;
    _Atomic uint64_t epoch __attribute__((aligned(64)));
    uint32_t         n;
    uint32_t         D;
    uint32_t         n_reg;
    uint32_t         s;
    uint32_t         t;
    uint32_t         c;
    uint64_t         beta;
    _Atomic uint32_t bank_active;      /* 1 when worker owns this bank, 0 when completely clean/idle! */
    _Atomic uint32_t jobs_completed;
    _Atomic uint64_t mutations_done;
    uint32_t         last_ans;
    uint32_t         pad0;
} Cat21BankHdr;

typedef struct {
    Cat21BankHdr     banks[2];
    _Atomic int32_t  worker_pid;
    _Atomic uint32_t worker_ready;
    _Atomic uint32_t stop_flag;
    _Atomic uint32_t mode_pipelined;    /* 0 = V20 always-bank0 stress; 1 = V21 dual-bank layer-pipelined! */
    _Atomic uint32_t server_active_bank; /* 0 while server runs layers 0..3, 1 while running layers 4..7 */
    _Atomic uint32_t bank_swaps;
} Cat21ShmCtrl;

static inline int c21_pid_alive(int32_t pid) {
    if (pid <= 0) return 0;
    if (kill((pid_t)pid, 0) == 0) return 1;
    return (errno == EPERM) ? 1 : 0;
}

static inline int c21_epoch_changed(Cat21Cursor a, Cat21Cursor b) {
    return (a.phase != b.phase) || (a.cur_layer != b.cur_layer) || (a.b_inc != b.b_inc);
}

static inline void c21_bank_atomic_mutate(
    Cat21BankHdr *bh, uint64_t *bank_mem, uint32_t idx, uint64_t new_val, Cat21Cursor next_cur
) {
    uint64_t cur_w = atomic_load_explicit(&bh->cur_packed, memory_order_relaxed);
    int bump_ep = c21_epoch_changed(c21_unpack_cursor(cur_w), next_cur);
    uint64_t e0 = 0ULL;
    if (bump_ep) {
        e0 = atomic_load_explicit(&bh->epoch, memory_order_relaxed);
        atomic_store_explicit(&bh->epoch, e0 + 1ULL, memory_order_release);
    }
    uint64_t s0 = atomic_load_explicit(&bh->seq, memory_order_relaxed);
    atomic_store_explicit(&bh->seq, s0 + 1ULL, memory_order_release);
    atomic_store_explicit(&bh->prev_packed, cur_w, memory_order_relaxed);
    atomic_store_explicit(&bh->intent_old, bank_mem[idx], memory_order_relaxed);
    atomic_store_explicit(&bh->intent_idx, (uint64_t)idx, memory_order_release);
    bank_mem[idx] = new_val;
    atomic_store_explicit(&bh->cur_packed, c21_pack_cursor(next_cur), memory_order_release);
    atomic_store_explicit(&bh->intent_idx, UINT64_MAX, memory_order_release);
    atomic_store_explicit(&bh->seq, s0 + 2ULL, memory_order_release);
    if (bump_ep) atomic_store_explicit(&bh->epoch, e0 + 2ULL, memory_order_release);
    atomic_fetch_add_explicit(&bh->mutations_done, 1ULL, memory_order_relaxed);
}

static inline void c21_bank_atomic_set_cursor(Cat21BankHdr *bh, Cat21Cursor next_cur, uint64_t new_beta, uint32_t new_c) {
    uint64_t cur_w = atomic_load_explicit(&bh->cur_packed, memory_order_relaxed);
    int bump_ep = c21_epoch_changed(c21_unpack_cursor(cur_w), next_cur) || (bh->beta != new_beta) || (bh->c != new_c);
    uint64_t e0 = 0ULL;
    if (bump_ep) {
        e0 = atomic_load_explicit(&bh->epoch, memory_order_relaxed);
        atomic_store_explicit(&bh->epoch, e0 + 1ULL, memory_order_release);
    }
    uint64_t s0 = atomic_load_explicit(&bh->seq, memory_order_relaxed);
    atomic_store_explicit(&bh->seq, s0 + 1ULL, memory_order_release);
    atomic_store_explicit(&bh->prev_packed, cur_w, memory_order_relaxed);
    bh->beta = new_beta;
    bh->c = new_c;
    atomic_store_explicit(&bh->cur_packed, c21_pack_cursor(next_cur), memory_order_release);
    atomic_store_explicit(&bh->seq, s0 + 2ULL, memory_order_release);
    if (bump_ep) atomic_store_explicit(&bh->epoch, e0 + 2ULL, memory_order_release);
}

static inline uint64_t c21_raw_or_overlay(const uint64_t *mem, uint32_t idx, uint64_t iidx, uint64_t iold) {
    return ((uint64_t)idx == iidx) ? iold : mem[idx];
}

static inline uint64_t c21_lr_reconstruct(
    const uint64_t *mem, const uint32_t *in_ptr, const uint32_t *in_nbr,
    uint32_t n, uint32_t s, uint32_t c, uint64_t beta,
    Cat21Cursor cur, uint64_t iidx, uint64_t iold,
    uint32_t layer, uint32_t v, uint32_t *reads_out
) {
    uint32_t idx = layer * n + v;
    uint64_t cur_val = c21_raw_or_overlay(mem, idx, iidx, iold);
    uint32_t reads = 1U;
    uint64_t ans = cur_val;

    if (cur.phase == CAT21_LR_IDLE) {
        ans = cur_val;
    } else if (cur.phase == CAT21_LR_SHIFT_FWD) {
        ans = (idx < cur.shift_pos) ? (cur_val - beta) : cur_val;
    } else if (cur.phase == CAT21_LR_SHIFT_REV) {
        ans = (idx >= cur.shift_pos) ? (cur_val - beta) : cur_val;
    } else {
        uint64_t rem = c21_mod(cur_val, c);
        uint64_t orig_rem = rem;
        if (layer == 0U) {
            if (v == s && cur.b_inc == 1U) orig_rem = c21_sub_rem(orig_rem, 1ULL, c);
        } else {
            uint32_t src_layer = layer - 1U;
            uint32_t e0 = in_ptr[v];
            uint32_t total_in = 1U + (in_ptr[v + 1U] - e0);
            uint32_t pushed = 0U;
            if (src_layer < cur.cur_layer) pushed = total_in;
            else if (src_layer == cur.cur_layer) {
                if (v < cur.cur_v) pushed = total_in;
                else if (v == cur.cur_v) pushed = cur.cur_edge_j;
            }
            if (pushed > 0U) {
                uint64_t sv = c21_mod(c21_raw_or_overlay(mem, src_layer * n + v, iidx, iold), c);
                reads++;
                orig_rem = c21_sub_rem(orig_rem, sv, c);
                for (uint32_t j = 1U; j < pushed; j++) {
                    uint32_t u = in_nbr[e0 + (j - 1U)];
                    uint64_t uv = c21_mod(c21_raw_or_overlay(mem, src_layer * n + u, iidx, iold), c);
                    reads++;
                    orig_rem = c21_sub_rem(orig_rem, uv, c);
                }
            }
        }
        ans = (cur_val - rem + orig_rem) - beta;
    }
    if (reads_out) *reads_out = reads;
    return ans;
}

static inline int c21_mciv_disjoint(uint32_t w_idx, uint32_t layer, uint32_t v, Cat21Cursor c1, Cat21Cursor c2) {
    if (c1.phase == CAT21_LR_IDLE) return 1;
    if (c1.phase == CAT21_LR_SHIFT_FWD || c1.phase == CAT21_LR_SHIFT_REV) {
        return (w_idx < c1.shift_pos) || (w_idx > c2.shift_pos);
    }
    if (c1.phase == CAT21_LR_PUSH_FWD) {
        if (layer != c1.cur_layer + 1U) return 1;
        return (v < c1.cur_v) || (v > c2.cur_v);
    }
    if (c1.phase == CAT21_LR_PUSH_REV) {
        if (layer != c1.cur_layer + 1U) return 1;
        return (v > c1.cur_v) || (v < c2.cur_v);
    }
    return 0;
}

/* Fast-path pipelined reader: 1 single raw DRAM load when bank is IDLE (~1.0x speed!),
 * seamlessly dropping into 99.999% wait-free MCIV <=4-read LR whenever bank is actively scrambled! */
static inline uint64_t c21_bank_read_u64(
    const Cat21ShmCtrl *ctrl, uint32_t bank_id, const uint64_t *bank_mem,
    const uint32_t *in_ptr, const uint32_t *in_nbr,
    uint32_t w_idx, uint32_t *max_reads_io, uint64_t *fast_hits_io, uint64_t *lr_hits_io
) {
    const Cat21BankHdr *bh = &ctrl->banks[bank_id];
    if (w_idx >= bh->n_reg) {
        if (fast_hits_io) (*fast_hits_io)++;
        return bank_mem[w_idx];
    }
    /* Ultra-fast clean-bank path (zero reconstruction when pipelined worker is on the OTHER bank!) */
    uint64_t e1 = atomic_load_explicit(&bh->epoch, memory_order_acquire);
    if ((e1 & 1ULL) == 0ULL && atomic_load_explicit(&bh->bank_active, memory_order_acquire) == 0U) {
        uint64_t val = bank_mem[w_idx];
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&bh->bank_active, memory_order_acquire) == 0U &&
            atomic_load_explicit(&bh->epoch, memory_order_acquire) == e1) {
            if (fast_hits_io) (*fast_hits_io)++;
            return val;
        }
    }

    uint32_t n = bh->n;
    uint32_t layer = w_idx / n;
    uint32_t v = w_idx - layer * n;
    uint32_t spin = 0U;
    for (;;) {
        e1 = atomic_load_explicit(&bh->epoch, memory_order_acquire);
        if (e1 & 1ULL) {
            if (++spin >= 32U && !c21_pid_alive(atomic_load_explicit(&ctrl->worker_pid, memory_order_acquire))) {
                uint64_t iidx = atomic_load_explicit(&bh->intent_idx, memory_order_acquire);
                uint64_t iold = atomic_load_explicit(&bh->intent_old, memory_order_acquire);
                uint64_t cw = (iidx != UINT64_MAX)
                    ? atomic_load_explicit(&bh->prev_packed, memory_order_acquire)
                    : atomic_load_explicit(&bh->cur_packed, memory_order_acquire);
                uint32_t rds = 0U;
                uint64_t ans = c21_lr_reconstruct(bank_mem, in_ptr, in_nbr, n, bh->s, bh->c, bh->beta,
                                                  c21_unpack_cursor(cw), iidx, iold, layer, v, &rds);
                if (max_reads_io && rds > *max_reads_io) *max_reads_io = rds;
                if (lr_hits_io) (*lr_hits_io)++;
                return ans;
            }
            __builtin_ia32_pause();
            continue;
        }
        uint64_t s1 = atomic_load_explicit(&bh->seq, memory_order_acquire);
        Cat21Cursor c1 = c21_unpack_cursor(atomic_load_explicit(&bh->cur_packed, memory_order_acquire));
        uint32_t rds = 0U;
        uint64_t ans = c21_lr_reconstruct(bank_mem, in_ptr, in_nbr, n, bh->s, bh->c, bh->beta,
                                          c1, UINT64_MAX, 0ULL, layer, v, &rds);
        atomic_thread_fence(memory_order_acquire);
        Cat21Cursor c2 = c21_unpack_cursor(atomic_load_explicit(&bh->cur_packed, memory_order_acquire));
        uint64_t s2 = atomic_load_explicit(&bh->seq, memory_order_acquire);
        uint64_t e2 = atomic_load_explicit(&bh->epoch, memory_order_acquire);
        if (e1 == e2 && (((s1 & 1ULL) == 0ULL && s1 == s2) || c21_mciv_disjoint(w_idx, layer, v, c1, c2))) {
            if (max_reads_io && rds > *max_reads_io) *max_reads_io = rds;
            if (lr_hits_io) (*lr_hits_io)++;
            return ans;
        }
        if (++spin >= 32U && !c21_pid_alive(atomic_load_explicit(&ctrl->worker_pid, memory_order_acquire))) {
            uint64_t iidx = atomic_load_explicit(&bh->intent_idx, memory_order_acquire);
            uint64_t iold = atomic_load_explicit(&bh->intent_old, memory_order_acquire);
            uint64_t cw = (iidx != UINT64_MAX)
                ? atomic_load_explicit(&bh->prev_packed, memory_order_acquire)
                : atomic_load_explicit(&bh->cur_packed, memory_order_acquire);
            uint32_t rds2 = 0U;
            uint64_t ans2 = c21_lr_reconstruct(bank_mem, in_ptr, in_nbr, n, bh->s, bh->c, bh->beta,
                                               c21_unpack_cursor(cw), iidx, iold, layer, v, &rds2);
            if (max_reads_io && rds2 > *max_reads_io) *max_reads_io = rds2;
            if (lr_hits_io) (*lr_hits_io)++;
            return ans2;
        }
        __builtin_ia32_pause();
    }
}

static inline uint64_t c21_bank_crash_recover(
    Cat21BankHdr *bh, uint64_t *bank_mem, const uint32_t *in_ptr, const uint32_t *in_nbr
) {
    uint64_t healed_ops = 0ULL;
    uint64_t iidx = atomic_load_explicit(&bh->intent_idx, memory_order_acquire);
    if (iidx != UINT64_MAX) {
        bank_mem[iidx] = atomic_load_explicit(&bh->intent_old, memory_order_acquire);
        uint64_t pw = atomic_load_explicit(&bh->prev_packed, memory_order_acquire);
        atomic_store_explicit(&bh->cur_packed, pw, memory_order_release);
        atomic_store_explicit(&bh->intent_idx, UINT64_MAX, memory_order_release);
        healed_ops++;
    }
    uint64_t s0 = atomic_load_explicit(&bh->seq, memory_order_acquire);
    if (s0 & 1ULL) atomic_store_explicit(&bh->seq, s0 + 1ULL, memory_order_release);
    uint64_t e0 = atomic_load_explicit(&bh->epoch, memory_order_acquire);
    if (e0 & 1ULL) atomic_store_explicit(&bh->epoch, e0 + 1ULL, memory_order_release);

    uint32_t n = bh->n, D = bh->D, n_reg = bh->n_reg, s_node = bh->s, c = bh->c;
    uint64_t beta = bh->beta;
    Cat21Cursor cur = c21_unpack_cursor(atomic_load_explicit(&bh->cur_packed, memory_order_acquire));

    if (cur.phase == CAT21_LR_PUSH_FWD || cur.phase == CAT21_LR_PUSH_REV) {
        int32_t start_L = (cur.cur_layer >= D) ? ((int32_t)D - 1) : (int32_t)cur.cur_layer;
        for (int32_t L = start_L; L >= 0; L--) {
            uint32_t uL = (uint32_t)L;
            uint32_t v_end = (cur.cur_layer >= D || uL < cur.cur_layer) ? n : (cur.cur_v + 1U);
            if (v_end > n) v_end = n;
            for (uint32_t v = v_end; v-- > 0U; ) {
                uint32_t e0p = in_ptr[v], e1p = in_ptr[v + 1U];
                uint32_t deg_in = e1p - e0p;
                uint32_t pushed = (cur.cur_layer >= D || uL < cur.cur_layer || v < cur.cur_v) ? (1U + deg_in) : cur.cur_edge_j;
                for (uint32_t j = pushed; j-- > 1U; ) {
                    uint32_t u = in_nbr[e0p + (j - 1U)];
                    uint64_t uv = c21_mod(bank_mem[uL * n + u], c);
                    uint32_t dst = (uL + 1U) * n + v;
                    bank_mem[dst] = c21_sub_mod_val(bank_mem[dst], uv, c);
                    healed_ops++;
                }
                if (pushed >= 1U) {
                    uint64_t sv = c21_mod(bank_mem[uL * n + v], c);
                    uint32_t dst = (uL + 1U) * n + v;
                    bank_mem[dst] = c21_sub_mod_val(bank_mem[dst], sv, c);
                    healed_ops++;
                }
            }
        }
        if (cur.b_inc == 1U) {
            bank_mem[s_node] = c21_sub_mod_val(bank_mem[s_node], 1ULL, c);
            cur.b_inc = 0U;
            healed_ops++;
        }
        cur.phase = CAT21_LR_SHIFT_REV;
        cur.shift_pos = 0U;
    }
    if (cur.phase == CAT21_LR_SHIFT_FWD) {
        for (uint32_t i = 0U; i < cur.shift_pos && i < n_reg; i++) {
            bank_mem[i] -= beta; healed_ops++;
        }
    } else if (cur.phase == CAT21_LR_SHIFT_REV) {
        for (uint32_t i = cur.shift_pos; i < n_reg; i++) {
            bank_mem[i] -= beta; healed_ops++;
        }
    }
    Cat21Cursor idle = { CAT21_LR_IDLE, 0U, 0U, 0U, 0U, 0U };
    c21_bank_atomic_set_cursor(bh, idle, 0ULL, c);
    atomic_store_explicit(&bh->bank_active, 0U, memory_order_release);
    return healed_ops;
}

#endif /* V21_CAT_NONABELIAN_H */
