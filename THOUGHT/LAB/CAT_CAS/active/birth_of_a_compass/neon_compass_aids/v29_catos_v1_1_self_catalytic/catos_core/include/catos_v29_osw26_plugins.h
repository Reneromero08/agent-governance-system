#ifndef CATOS_V29_OSW26_PLUGINS_H
#define CATOS_V29_OSW26_PLUGINS_H

/*
 * catos_v29_osw26_plugins.h - CatOS v1.1 OSW26 Catalytic CPU Plugins (Neon Wave 52A + 53A)
 *                             Adapted for Live 64-Bit BF16 Neural Weights via QPR!
 *
 * Pure portable C11 (zero AVX/AVX2/BMI1/BMI2, zero heap allocations inside catalytic core).
 *
 * Quotient-Preserving Residue (QPR) Embedding over F_P (P = 998244353 = 119 * 2^23 + 1):
 *   Any live 64-bit neural weight word W < QPR_LIMIT = (UINT64_MAX / P) * P decomposes uniquely
 *   as W = q * P + r with r in [0, P). Mutating r -> r' via W' = (W - r) + r' preserves the
 *   quotient q identically and restores W bit-for-bit when r' -> r!
 *   For IEEE-754 BF16 weights in [-1, 1], every 16-bit lane has top byte <= 0xBF, so 100% of
 *   live BF16 uint64 words satisfy W <= 0xBF80BF80BF80BF80ULL << QPR_LIMIT (0xFFFFFFFFFE42B0C1ULL).
 *
 * Plugins provided:
 *   1. Neon Wave 52A: Zero-Output-Tape 1-Bit Catalytic Element Distinctness (ED_n) on CW-07
 *      Pigeonhole adversary X_adv via 4-term bilinear NTT convolution over 3 live BF16 slices
 *      (O(n log n) ops vs Omega(n^2) direct logspace scan).
 *   2. Neon Wave 53A: 4-Term Bilinear Buffered Catalytic Strassen Matrix Multiplication
 *      over 3 live BF16 slices (D_C, T_A, T_B) restoring all 3 slices bit-for-bit exact!
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define OSW_MOD_P     998244353ULL
#define OSW_PRIM_G    3ULL
#define OSW_QPR_LIMIT ((UINT64_MAX / OSW_MOD_P) * OSW_MOD_P)
#define OSW_MAX_L     16U

static inline uint64_t osw_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= OSW_MOD_P) ? (s - OSW_MOD_P) : s;
}

static inline uint64_t osw_sub(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + OSW_MOD_P - b);
}

static inline uint64_t osw_mul(uint64_t a, uint64_t b) {
    return (a * b) % OSW_MOD_P;
}

static inline uint64_t osw_pow(uint64_t base, uint64_t exp) {
    uint64_t r = 1ULL;
    base %= OSW_MOD_P;
    while (exp > 0ULL) {
        if (exp & 1ULL) r = osw_mul(r, base);
        base = osw_mul(base, base);
        exp >>= 1;
    }
    return r;
}

/* Quotient-Preserving Residue helpers on live 64-bit BF16 words */
static inline int osw_qpr_check_slice(const uint64_t *buf, size_t n) {
    for (size_t i = 0U; i < n; i++) {
        if (buf[i] >= OSW_QPR_LIMIT) return 0;
    }
    return 1;
}

static inline uint64_t osw_qpr_get(const uint64_t *buf, size_t idx) {
    return buf[idx] % OSW_MOD_P;
}

static inline void osw_qpr_set(uint64_t *buf, size_t idx, uint64_t new_r) {
    uint64_t w = buf[idx];
    uint64_t old_r = w % OSW_MOD_P;
    buf[idx] = (w - old_r) + new_r;
}

/* =========================================================================
 * PLUGIN C (NEON WAVE 52A): IN-PLACE QPR NTT & ZERO-OUTPUT-TAPE 1-BIT ED_n
 * ========================================================================= */
static int osw_qpr_ntt_inplace(uint64_t *D, size_t n, int invert, uint64_t *ops) {
    if (n == 0U || (n & (n - 1U)) != 0U || n > (1U << 23)) return -1;
    for (size_t i = 1U, j = 0U; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            uint64_t ri = osw_qpr_get(D, i);
            uint64_t rj = osw_qpr_get(D, j);
            osw_qpr_set(D, i, rj);
            osw_qpr_set(D, j, ri);
            (*ops) += 2ULL;
        }
    }
    for (size_t len = 2U; len <= n; len <<= 1) {
        uint64_t wlen = osw_pow(OSW_PRIM_G, (OSW_MOD_P - 1ULL) / (uint64_t)len);
        if (invert) wlen = osw_pow(wlen, OSW_MOD_P - 2ULL);
        for (size_t i = 0U; i < n; i += len) {
            uint64_t w = 1ULL;
            size_t half = len >> 1;
            for (size_t j = 0U; j < half; j++) {
                uint64_t u = osw_qpr_get(D, i + j);
                uint64_t v = osw_mul(osw_qpr_get(D, i + j + half), w);
                osw_qpr_set(D, i + j, osw_add(u, v));
                osw_qpr_set(D, i + j + half, osw_sub(u, v));
                w = osw_mul(w, wlen);
                (*ops) += 4ULL;
            }
        }
    }
    if (invert) {
        uint64_t inv_n = osw_pow((uint64_t)n, OSW_MOD_P - 2ULL);
        for (size_t i = 0U; i < n; i++) {
            osw_qpr_set(D, i, osw_mul(osw_qpr_get(D, i), inv_n));
            (*ops) += 1ULL;
        }
    }
    return 0;
}

static void osw_qpr_add_hist(
    uint64_t *D, const uint32_t *vals, size_t n, size_t U, size_t M,
    int reverse_idx, int sign_pos, uint64_t *ops
) {
    osw_qpr_ntt_inplace(D, M, 1, ops);
    for (size_t i = 0U; i < n; i++) {
        size_t pos = reverse_idx ? (U - 1U - (size_t)vals[i]) : (size_t)vals[i];
        uint64_t r = osw_qpr_get(D, pos);
        osw_qpr_set(D, pos, sign_pos ? osw_add(r, 1ULL) : osw_sub(r, 1ULL));
        (*ops) += 1ULL;
    }
    osw_qpr_ntt_inplace(D, M, 0, ops);
}

static void osw_qpr_bilinear_conv(
    const uint32_t *vals, size_t n, size_t U, size_t M,
    uint64_t *D_A, uint64_t *D_B, uint64_t *D_C,
    int sign_out, uint64_t *ops
) {
    osw_qpr_ntt_inplace(D_C, M, 0, ops);
    osw_qpr_add_hist(D_A, vals, n, U, M, 0, 1, ops); /* D_A = u + a */
    osw_qpr_add_hist(D_B, vals, n, U, M, 1, 1, ops); /* D_B = v + b */
    for (size_t k = 0U; k < M; k++) {
        uint64_t pr = osw_mul(osw_qpr_get(D_A, k), osw_qpr_get(D_B, k));
        uint64_t rc = osw_qpr_get(D_C, k);
        osw_qpr_set(D_C, k, sign_out ? osw_add(rc, pr) : osw_sub(rc, pr));
        (*ops) += 2ULL;
    }
    osw_qpr_add_hist(D_A, vals, n, U, M, 0, 0, ops); /* D_A = u */
    for (size_t k = 0U; k < M; k++) {
        uint64_t pr = osw_mul(osw_qpr_get(D_A, k), osw_qpr_get(D_B, k));
        uint64_t rc = osw_qpr_get(D_C, k);
        osw_qpr_set(D_C, k, sign_out ? osw_sub(rc, pr) : osw_add(rc, pr));
        (*ops) += 2ULL;
    }
    osw_qpr_add_hist(D_B, vals, n, U, M, 1, 0, ops); /* D_B = v */
    for (size_t k = 0U; k < M; k++) {
        uint64_t pr = osw_mul(osw_qpr_get(D_A, k), osw_qpr_get(D_B, k));
        uint64_t rc = osw_qpr_get(D_C, k);
        osw_qpr_set(D_C, k, sign_out ? osw_add(rc, pr) : osw_sub(rc, pr));
        (*ops) += 2ULL;
    }
    osw_qpr_add_hist(D_A, vals, n, U, M, 0, 1, ops); /* D_A = u + a */
    for (size_t k = 0U; k < M; k++) {
        uint64_t pr = osw_mul(osw_qpr_get(D_A, k), osw_qpr_get(D_B, k));
        uint64_t rc = osw_qpr_get(D_C, k);
        osw_qpr_set(D_C, k, sign_out ? osw_sub(rc, pr) : osw_add(rc, pr));
        (*ops) += 2ULL;
    }
    osw_qpr_add_hist(D_A, vals, n, U, M, 0, 0, ops); /* D_A = u restored */
    osw_qpr_ntt_inplace(D_C, M, 1, ops);
}

static int osw_qpr_catalytic_ed_n(
    const uint32_t *vals, size_t n, size_t U, size_t M,
    uint64_t *D_A, uint64_t *D_B, uint64_t *D_C,
    int omit_uncompute, uint64_t *sum_sq_out, uint64_t *ops
) {
    if (n == 0U || n > 44682U || M < 2U * U || (M & (M - 1U)) != 0U) return -1;
    if (!osw_qpr_check_slice(D_A, M) || !osw_qpr_check_slice(D_B, M) || !osw_qpr_check_slice(D_C, M)) return -2;
    uint64_t saved_r = osw_qpr_get(D_C, U - 1U);
    osw_qpr_bilinear_conv(vals, n, U, M, D_A, D_B, D_C, 1, ops);
    uint64_t sum_sq = osw_sub(osw_qpr_get(D_C, U - 1U), saved_r);
    if (sum_sq_out) *sum_sq_out = sum_sq;
    if (!omit_uncompute) {
        osw_qpr_bilinear_conv(vals, n, U, M, D_A, D_B, D_C, 0, ops);
    }
    return (sum_sq == (uint64_t)n) ? 1 : 0;
}

static int osw_direct_logspace_ed_n(const uint32_t *vals, size_t n, uint64_t *ops) {
    for (size_t i = 0U; i < n; i++) {
        for (size_t j = i + 1U; j < n; j++) {
            (*ops) += 1ULL;
            if (vals[i] == vals[j]) return 0;
        }
    }
    return 1;
}

static void osw_build_cw07_adversary(uint32_t *vals, size_t n, size_t U, int plant_dup, uint64_t seed) {
    uint32_t mask = (uint32_t)(U - 1U);
    uint32_t off = (uint32_t)(seed & mask);
    for (size_t i = 0U; i < n; i++) {
        vals[i] = (uint32_t)((((uint64_t)i * 211ULL) + (uint64_t)off) & (uint64_t)mask);
    }
    if (plant_dup && n >= 2U) vals[n - 1U] = vals[n - 2U];
}

/* =========================================================================
 * PLUGIN D (NEON WAVE 53A): 4-TERM BILINEAR BUFFERED CATALYTIC STRASSEN ON LIVE BF16
 * ========================================================================= */
typedef struct {
    uint8_t n_terms;
    uint8_t r[2];
    uint8_t c[2];
    int8_t  s[2];
} OswStrassenRule;

static const OswStrassenRule OSW_RULE_A[7] = {
    { 2U, {0U, 1U}, {0U, 1U}, {+1, +1} },
    { 2U, {1U, 1U}, {0U, 1U}, {+1, +1} },
    { 1U, {0U, 0U}, {0U, 0U}, {+1,  0} },
    { 1U, {1U, 0U}, {1U, 0U}, {+1,  0} },
    { 2U, {0U, 0U}, {0U, 1U}, {+1, +1} },
    { 2U, {1U, 0U}, {0U, 0U}, {+1, -1} },
    { 2U, {0U, 1U}, {1U, 1U}, {+1, -1} }
};
static const OswStrassenRule OSW_RULE_B[7] = {
    { 2U, {0U, 1U}, {0U, 1U}, {+1, +1} },
    { 1U, {0U, 0U}, {0U, 0U}, {+1,  0} },
    { 2U, {0U, 1U}, {1U, 1U}, {+1, -1} },
    { 2U, {1U, 0U}, {0U, 0U}, {+1, -1} },
    { 1U, {1U, 0U}, {1U, 0U}, {+1,  0} },
    { 2U, {0U, 0U}, {0U, 1U}, {+1, +1} },
    { 2U, {1U, 1U}, {0U, 1U}, {+1, +1} }
};
static const OswStrassenRule OSW_RULE_C[7] = {
    { 2U, {0U, 1U}, {0U, 1U}, {+1, +1} },
    { 2U, {1U, 1U}, {0U, 1U}, {+1, -1} },
    { 2U, {0U, 1U}, {1U, 1U}, {+1, +1} },
    { 2U, {0U, 1U}, {0U, 0U}, {+1, +1} },
    { 2U, {0U, 0U}, {0U, 1U}, {-1, +1} },
    { 1U, {1U, 0U}, {1U, 0U}, {+1,  0} },
    { 1U, {0U, 0U}, {0U, 0U}, {+1,  0} }
};

static uint64_t osw_eval_leaf(
    const uint64_t *M, size_t n_full, const OswStrassenRule rules[7],
    const uint8_t path[OSW_MAX_L], uint32_t level, uint32_t L,
    size_t row_off, size_t col_off, size_t i, size_t j, uint64_t *add_ops
) {
    if (level == L) return M[(row_off + i) * n_full + (col_off + j)];
    size_t half = n_full >> (level + 1U);
    const OswStrassenRule *rl = &rules[path[level]];
    uint64_t v0 = osw_eval_leaf(
        M, n_full, rules, path, level + 1U, L,
        row_off + (size_t)rl->r[0] * half, col_off + (size_t)rl->c[0] * half, i, j, add_ops
    );
    uint64_t acc = (rl->s[0] > 0) ? v0 : osw_sub(0ULL, v0);
    if (rl->n_terms == 2U) {
        uint64_t v1 = osw_eval_leaf(
            M, n_full, rules, path, level + 1U, L,
            row_off + (size_t)rl->r[1] * half, col_off + (size_t)rl->c[1] * half, i, j, add_ops
        );
        acc = (rl->s[1] > 0) ? osw_add(acc, v1) : osw_sub(acc, v1);
        (*add_ops) += 1ULL;
    }
    return acc;
}

static void osw_qpr_scatter_dc(
    uint64_t *D_C, size_t n_full, const uint8_t path[OSW_MAX_L], uint32_t level, uint32_t L,
    size_t row_off, size_t col_off, size_t i, size_t j, int sign, uint64_t val, uint64_t *add_ops
) {
    if (level == L) {
        size_t idx = (row_off + i) * n_full + (col_off + j);
        uint64_t rc = osw_qpr_get(D_C, idx);
        osw_qpr_set(D_C, idx, (sign > 0) ? osw_add(rc, val) : osw_sub(rc, val));
        (*add_ops) += 1ULL;
        return;
    }
    size_t half = n_full >> (level + 1U);
    const OswStrassenRule *rl = &OSW_RULE_C[path[level]];
    for (uint8_t t = 0U; t < rl->n_terms; t++) {
        osw_qpr_scatter_dc(
            D_C, n_full, path, level + 1U, L,
            row_off + (size_t)rl->r[t] * half, col_off + (size_t)rl->c[t] * half,
            i, j, sign * (int)rl->s[t], val, add_ops
        );
    }
}

static void osw_qpr_add_leaf(
    const uint64_t *M, size_t n_full, const OswStrassenRule rules[7],
    const uint8_t path[OSW_MAX_L], uint32_t L, uint64_t *T, int sign_pos, uint64_t *add_ops
) {
    size_t m = n_full >> L;
    for (size_t i = 0U; i < m; i++) {
        for (size_t j = 0U; j < m; j++) {
            uint64_t v = osw_eval_leaf(M, n_full, rules, path, 0U, L, 0U, 0U, i, j, add_ops);
            size_t idx = i * m + j;
            uint64_t rt = osw_qpr_get(T, idx);
            osw_qpr_set(T, idx, sign_pos ? osw_add(rt, v) : osw_sub(rt, v));
            (*add_ops) += 1ULL;
        }
    }
}

static void osw_qpr_mul_bufs(
    const uint64_t *T_A, const uint64_t *T_B, uint64_t *D_C,
    size_t n_full, const uint8_t path[OSW_MAX_L], uint32_t L,
    int sign, uint64_t *mult_ops, uint64_t *add_ops
) {
    size_t m = n_full >> L;
    for (size_t i = 0U; i < m; i++) {
        for (size_t j = 0U; j < m; j++) {
            uint64_t acc = 0ULL;
            for (size_t k = 0U; k < m; k++) {
                acc = osw_add(acc, osw_mul(osw_qpr_get(T_A, i * m + k), osw_qpr_get(T_B, k * m + j)));
                (*mult_ops) += 1ULL;
                (*add_ops) += 1ULL;
            }
            osw_qpr_scatter_dc(D_C, n_full, path, 0U, L, 0U, 0U, i, j, sign, acc, add_ops);
        }
    }
}

static void osw_qpr_strassen_leaves(
    const uint64_t *A, const uint64_t *B, uint64_t *D_C, uint64_t *T_A, uint64_t *T_B,
    size_t n_full, uint32_t L, uint32_t depth, uint8_t path[OSW_MAX_L],
    int sign_out, uint64_t *mult_ops, uint64_t *add_ops
) {
    if (depth < L && depth < OSW_MAX_L) {
        for (uint8_t p = 0U; p < 7U; p++) {
            path[depth] = p;
            osw_qpr_strassen_leaves(A, B, D_C, T_A, T_B, n_full, L, depth + 1U, path, sign_out, mult_ops, add_ops);
        }
        return;
    }
    osw_qpr_add_leaf(A, n_full, OSW_RULE_A, path, L, T_A, 1, add_ops);
    osw_qpr_add_leaf(B, n_full, OSW_RULE_B, path, L, T_B, 1, add_ops);
    osw_qpr_mul_bufs(T_A, T_B, D_C, n_full, path, L, +sign_out, mult_ops, add_ops);

    osw_qpr_add_leaf(A, n_full, OSW_RULE_A, path, L, T_A, 0, add_ops);
    osw_qpr_mul_bufs(T_A, T_B, D_C, n_full, path, L, -sign_out, mult_ops, add_ops);

    osw_qpr_add_leaf(B, n_full, OSW_RULE_B, path, L, T_B, 0, add_ops);
    osw_qpr_mul_bufs(T_A, T_B, D_C, n_full, path, L, +sign_out, mult_ops, add_ops);

    osw_qpr_add_leaf(A, n_full, OSW_RULE_A, path, L, T_A, 1, add_ops);
    osw_qpr_mul_bufs(T_A, T_B, D_C, n_full, path, L, -sign_out, mult_ops, add_ops);

    osw_qpr_add_leaf(A, n_full, OSW_RULE_A, path, L, T_A, 0, add_ops);
}

static int osw_qpr_catalytic_strassen(
    const uint64_t *A, const uint64_t *B, uint64_t *D_C, uint64_t *T_A, uint64_t *T_B,
    uint64_t *out_wo, size_t n, uint32_t L, int omit_uncompute,
    uint64_t *fwd_mults, uint64_t *full_ops
) {
    if (n == 0U || (n & (n - 1U)) != 0U || L > OSW_MAX_L || ((size_t)1U << L) > n) return -1;
    size_t nn = n * n;
    size_t mm = (n >> L) * (n >> L);
    if (!osw_qpr_check_slice(D_C, nn) || !osw_qpr_check_slice(T_A, mm) || !osw_qpr_check_slice(T_B, mm)) return -2;
    uint8_t path[OSW_MAX_L];
    memset(path, 0, sizeof(path));
    for (size_t idx = 0U; idx < nn; idx++) {
        out_wo[idx] = osw_add(out_wo[idx], osw_sub(0ULL, osw_qpr_get(D_C, idx)));
    }
    uint64_t fm = 0ULL, fa = 0ULL, um = 0ULL, ua = 0ULL;
    osw_qpr_strassen_leaves(A, B, D_C, T_A, T_B, n, L, 0U, path, +1, &fm, &fa);
    for (size_t idx = 0U; idx < nn; idx++) {
        out_wo[idx] = osw_add(out_wo[idx], osw_qpr_get(D_C, idx));
    }
    if (!omit_uncompute) {
        osw_qpr_strassen_leaves(A, B, D_C, T_A, T_B, n, L, 0U, path, -1, &um, &ua);
    }
    if (fwd_mults) *fwd_mults = fm;
    if (full_ops) *full_ops = fm + fa + um + ua + 2ULL * (uint64_t)nn;
    return 0;
}

#endif /* CATOS_V29_OSW26_PLUGINS_H */
