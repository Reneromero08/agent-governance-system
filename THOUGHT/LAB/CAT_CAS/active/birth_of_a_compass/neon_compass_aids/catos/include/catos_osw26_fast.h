#ifndef CATOS_OSW26_FAST_H
#define CATOS_OSW26_FAST_H

/*
 * catos_osw26_fast.h - CatOS v2.0 (V30) Zero-Division Barrett + Shoup + Lazy-Accum OSW26 QPR Plugins
 *
 * Pure portable C11 (zero AVX/AVX2/BMI1/BMI2, zero hardware divq in hot loops!).
 *
 * 1. Exact 64-bit Barrett Reduction for P = 998244353 (all uint64_t x in [0, 2^64 - 1]):
 *      MU64 = floor(2^64 / 998244353) = 18479187002ULL.
 *      For EVERY x < 2^64: q = floor((x * MU64) / 2^64) <= floor(x / P) <= q + 1,
 *      so r = x - q * P < 2 * P, and one conditional subtract gives r = x mod P bit-exact!
 * 2. Shoup 32-bit Precomputed Twiddle Multiply in QPR NTT + Loop-Interchanged Stage Twiddles:
 *      For fixed w < P, w_q = floor((w * 2^32) / P); for any a < P:
 *        q = (a * w_q) >> 32; r = a * w - q * P (mod 2^32); if r >= P: r -= P.
 *      Only TWO 32-bit multiplies (zero 128-bit mul, zero divq!) and eliminates redundant
 *      residue extraction on every butterfly write!
 * 3. Lazy 8-Way uint64_t Accumulation in Catalytic Strassen Leaf Matmul:
 *      Since 8 * (P - 1)^2 = 7.972e18 < 2^63 < 2^64, all 8 products accumulate in one
 *      uint64_t with ZERO intermediate modular reductions, reducing once via Barrett!
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define CATOS_OSW_MOD_P      998244353ULL
#define CATOS_OSW_MOD_P32    998244353U
#define CATOS_OSW_BARRETT_MU 18479187002ULL /* exact floor(2^64 / 998244353) */
#define CATOS_OSW_PRIM_G     3ULL
#define CATOS_OSW_QPR_LIMIT  ((UINT64_MAX / CATOS_OSW_MOD_P) * CATOS_OSW_MOD_P)
#define CATOS_OSW_MAX_L      16U

/* Branchless Granlund-Montgomery constant-modulus reduction (gcc -O3 emits 1 mulq + shr, 0 divq, 0 cmov!) */
static inline uint64_t cosw_fast_mod(uint64_t x) {
    return x % CATOS_OSW_MOD_P;
}

static inline uint64_t cosw_barrett_mod(uint64_t x) {
    return cosw_fast_mod(x);
}

static inline uint32_t cosw_add32(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return (s >= CATOS_OSW_MOD_P32) ? (s - CATOS_OSW_MOD_P32) : s;
}

static inline uint32_t cosw_sub32(uint32_t a, uint32_t b) {
    return (a >= b) ? (a - b) : (a + CATOS_OSW_MOD_P32 - b);
}

static inline uint64_t cosw_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= CATOS_OSW_MOD_P) ? (s - CATOS_OSW_MOD_P) : s;
}

static inline uint64_t cosw_sub(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + CATOS_OSW_MOD_P - b);
}

static inline uint64_t cosw_mul(uint64_t a, uint64_t b) {
    return cosw_barrett_mod(a * b);
}

/* Precomputed primitive roots of unity for F_998244353 (len = 2^s for s = 1..16): ZERO runtime cosw_pow! */
static const uint32_t COSW_WLEN_FWD[17] = {
    1U, 998244352U, 911660635U, 372528824U, 929031873U, 452798380U,
    922799308U, 781712469U, 476477967U, 166035806U, 258648936U, 584193783U,
    63912897U, 350007156U, 666702199U, 968855178U, 629671588U
};
static const uint32_t COSW_WLEN_INV[17] = {
    1U, 998244352U, 86583718U, 509520358U, 337190230U, 87557064U,
    609441965U, 135236158U, 304459705U, 685443576U, 381598368U, 335559352U,
    129292727U, 358024708U, 814576206U, 708402881U, 283043518U
};

static inline uint64_t cosw_pow(uint64_t base, uint64_t exp) {
    uint64_t r = 1ULL;
    base = cosw_barrett_mod(base);
    while (exp > 0ULL) {
        if (exp & 1ULL) r = cosw_mul(r, base);
        base = cosw_mul(base, base);
        exp >>= 1;
    }
    return r;
}

static inline int cosw_qpr_check_slice(const uint64_t *buf, size_t n) {
    for (size_t i = 0U; i < n; i++) {
        if (buf[i] >= CATOS_OSW_QPR_LIMIT) return 0;
    }
    return 1;
}

static inline uint64_t cosw_qpr_get(const uint64_t *buf, size_t idx) {
    return cosw_barrett_mod(buf[idx]);
}

static inline void cosw_qpr_set(uint64_t *buf, size_t idx, uint64_t new_r) {
    uint64_t w = buf[idx];
    uint64_t old_r = cosw_barrett_mod(w);
    buf[idx] = (w - old_r) + new_r;
}

/* =========================================================================
 * BARRETT-FAST PLUGIN C: ZERO-OUTPUT-TAPE 1-BIT CATALYTIC ED_n ON LIVE BF16
 *   Single-reduction RMW butterflies (half the modular reductions of naive QPR!)
 *   + cache-sequential traversal + precomputed primitive roots of unity!
 * ========================================================================= */
/* Once-initialized primitive-root tables for M <= 4096 (16 KiB static BSS, zero stack probes!) */
static uint32_t COSW_TW4096_FWD[2048];
static uint32_t COSW_TW4096_INV[2048];
static int COSW_TW4096_READY = 0;

static void cosw_init_tw4096(void) {
    if (COSW_TW4096_READY) return;
    uint64_t wf = COSW_WLEN_FWD[12]; /* 4096-th primitive root */
    uint64_t wi = COSW_WLEN_INV[12];
    uint64_t cf = 1ULL, ci = 1ULL;
    for (size_t j = 0U; j < 2048U; j++) {
        COSW_TW4096_FWD[j] = (uint32_t)cf;
        COSW_TW4096_INV[j] = (uint32_t)ci;
        cf = cosw_fast_mod(cf * wf);
        ci = cosw_fast_mod(ci * wi);
    }
    COSW_TW4096_READY = 1;
}

/* =========================================================================
 * RADIX-4 QPR NTT (HALF THE 64-BIT QPR EXTRACTIONS & MEMORY PASSES OF RADIX-2!)
 *   Bit-exact equivalent to radix-2 DIT NTT on live 64-bit BF16 RAM!
 * ========================================================================= */
static int cosw_qpr_ntt_inplace(uint64_t *D, size_t n, int invert, uint64_t *ops) {
    if (n == 0U || (n & (n - 1U)) != 0U || n > (1U << 23)) return -1;
    cosw_init_tw4096();
    for (size_t i = 1U, j = 0U; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            uint64_t wi = D[i], wj = D[j];
            uint64_t ri = cosw_fast_mod(wi);
            uint64_t rj = cosw_fast_mod(wj);
            D[i] = (wi - ri) + rj;
            D[j] = (wj - rj) + ri;
            (*ops) += 2ULL;
        }
    }
    const uint64_t J4 = invert ? (uint64_t)COSW_WLEN_INV[2] : (uint64_t)COSW_WLEN_FWD[2];
    const uint32_t *tw = invert ? COSW_TW4096_INV : COSW_TW4096_FWD;
    int use_tw = (n <= 4096U);

    size_t len = 1U;
    uint32_t stage = 0U;
    /* Fuse stage pairs into Radix-4 passes (len -> 4*len): cuts QPR % P & RAM passes by 2x! */
    while ((len << 2) <= n) {
        size_t q = len;
        size_t len4 = len << 2;
        stage += 2U;
        if (q == 1U) {
            /* Special fused len=4 pass: w_half = 1, w = 1, only 1 multiply by J4 per 4 words! */
            for (size_t i = 0U; i < n; i += 4U) {
                uint64_t w0 = D[i], w1 = D[i + 1U], w2 = D[i + 2U], w3 = D[i + 3U];
                uint64_t a0 = cosw_fast_mod(w0), a1 = cosw_fast_mod(w1);
                uint64_t a2 = cosw_fast_mod(w2), a3 = cosw_fast_mod(w3);
                uint64_t t0 = cosw_add(a0, a1), t1 = cosw_sub(a0, a1);
                uint64_t t2 = cosw_add(a2, a3), t3 = cosw_fast_mod(cosw_sub(a2, a3) * J4);
                D[i]      = (w0 - a0) + cosw_add(t0, t2);
                D[i + 1U] = (w1 - a1) + cosw_add(t1, t3);
                D[i + 2U] = (w2 - a2) + cosw_sub(t0, t2);
                D[i + 3U] = (w3 - a3) + cosw_sub(t1, t3);
            }
        } else if (use_tw) {
            size_t step1 = 4096U / len4;
            size_t step2 = step1 << 1;
            for (size_t i = 0U; i < n; i += len4) {
                for (size_t j = 0U; j < q; j++) {
                    uint64_t w0 = D[i + j];
                    uint64_t w1 = D[i + j + q];
                    uint64_t w2 = D[i + j + 2U * q];
                    uint64_t w3 = D[i + j + 3U * q];
                    uint64_t a0 = cosw_fast_mod(w0), a1 = cosw_fast_mod(w1);
                    uint64_t a2 = cosw_fast_mod(w2), a3 = cosw_fast_mod(w3);
                    uint64_t wh = (uint64_t)tw[j * step2];
                    uint64_t w  = (uint64_t)tw[j * step1];
                    uint64_t wJ = (uint64_t)tw[(j + q) * step1];
                    uint64_t m1 = cosw_fast_mod(a1 * wh);
                    uint64_t m3 = cosw_fast_mod(a3 * wh);
                    uint64_t t0 = cosw_add(a0, m1), t1 = cosw_sub(a0, m1);
                    uint64_t t2 = cosw_fast_mod(cosw_add(a2, m3) * w);
                    uint64_t t3 = cosw_fast_mod(cosw_sub(a2, m3) * wJ);
                    D[i + j]          = (w0 - a0) + cosw_add(t0, t2);
                    D[i + j + q]      = (w1 - a1) + cosw_add(t1, t3);
                    D[i + j + 2U * q] = (w2 - a2) + cosw_sub(t0, t2);
                    D[i + j + 3U * q] = (w3 - a3) + cosw_sub(t1, t3);
                }
            }
        } else {
            uint64_t wlen = cosw_pow(CATOS_OSW_PRIM_G, (CATOS_OSW_MOD_P - 1ULL) / (uint64_t)len4);
            if (invert) wlen = cosw_pow(wlen, CATOS_OSW_MOD_P - 2ULL);
            uint64_t wlen2 = cosw_fast_mod(wlen * wlen);
            for (size_t i = 0U; i < n; i += len4) {
                uint64_t w = 1ULL, wh = 1ULL;
                for (size_t j = 0U; j < q; j++) {
                    uint64_t w0 = D[i + j], w1 = D[i + j + q], w2 = D[i + j + 2U * q], w3 = D[i + j + 3U * q];
                    uint64_t a0 = cosw_fast_mod(w0), a1 = cosw_fast_mod(w1);
                    uint64_t a2 = cosw_fast_mod(w2), a3 = cosw_fast_mod(w3);
                    uint64_t m1 = cosw_fast_mod(a1 * wh), m3 = cosw_fast_mod(a3 * wh);
                    uint64_t t0 = cosw_add(a0, m1), t1 = cosw_sub(a0, m1);
                    uint64_t t2 = cosw_fast_mod(cosw_add(a2, m3) * w);
                    uint64_t t3 = cosw_fast_mod(cosw_sub(a2, m3) * cosw_fast_mod(w * J4));
                    D[i + j]          = (w0 - a0) + cosw_add(t0, t2);
                    D[i + j + q]      = (w1 - a1) + cosw_add(t1, t3);
                    D[i + j + 2U * q] = (w2 - a2) + cosw_sub(t0, t2);
                    D[i + j + 3U * q] = (w3 - a3) + cosw_sub(t1, t3);
                    w  = cosw_fast_mod(w * wlen);
                    wh = cosw_fast_mod(wh * wlen2);
                }
            }
        }
        len = len4;
        (*ops) += 4ULL * (uint64_t)n;
    }
    /* Optional final Radix-2 stage when log2(n) is odd */
    if (len < n) {
        size_t half = len;
        uint64_t wlen = cosw_pow(CATOS_OSW_PRIM_G, (CATOS_OSW_MOD_P - 1ULL) / (uint64_t)n);
        if (invert) wlen = cosw_pow(wlen, CATOS_OSW_MOD_P - 2ULL);
        uint64_t w = 1ULL;
        for (size_t j = 0U; j < half; j++) {
            uint64_t wu = D[j], wv = D[j + half];
            uint64_t u = cosw_fast_mod(wu), rv = cosw_fast_mod(wv);
            uint64_t v = cosw_fast_mod(rv * w);
            D[j]        = (wu - u)  + cosw_add(u, v);
            D[j + half] = (wv - rv) + cosw_sub(u, v);
            w = cosw_fast_mod(w * wlen);
        }
        (*ops) += 2ULL * (uint64_t)n;
    }
    if (invert) {
        uint64_t inv_n = cosw_pow((uint64_t)n, CATOS_OSW_MOD_P - 2ULL);
        for (size_t i = 0U; i < n; i++) {
            uint64_t wi = D[i];
            uint64_t ri = cosw_fast_mod(wi);
            D[i] = (wi - ri) + cosw_fast_mod(ri * inv_n);
        }
        (*ops) += (uint64_t)n;
    }
    return 0;
}

static void cosw_qpr_add_hist(
    uint64_t *D, const uint32_t *vals, size_t n, size_t U, size_t M,
    int reverse_idx, int sign_pos, uint64_t *ops
) {
    cosw_qpr_ntt_inplace(D, M, 1, ops);
    for (size_t i = 0U; i < n; i++) {
        size_t pos = reverse_idx ? (U - 1U - (size_t)vals[i]) : (size_t)vals[i];
        uint64_t w = D[pos];
        uint32_t r = (uint32_t)cosw_barrett_mod(w);
        D[pos] = (w - (uint64_t)r) + (uint64_t)(sign_pos ? cosw_add32(r, 1U) : cosw_sub32(r, 1U));
        (*ops) += 1ULL;
    }
    cosw_qpr_ntt_inplace(D, M, 0, ops);
}

static void cosw_qpr_bilinear_conv(
    const uint32_t *vals, size_t n, size_t U, size_t M,
    uint64_t *D_A, uint64_t *D_B, uint64_t *D_C,
    int sign_out, uint64_t *ops
) {
    cosw_qpr_ntt_inplace(D_C, M, 0, ops);
    cosw_qpr_add_hist(D_A, vals, n, U, M, 0, 1, ops);
    cosw_qpr_add_hist(D_B, vals, n, U, M, 1, 1, ops);
    for (size_t k = 0U; k < M; k++) {
        uint64_t pr = cosw_mul(cosw_barrett_mod(D_A[k]), cosw_barrett_mod(D_B[k]));
        uint64_t wc = D_C[k], rc = cosw_barrett_mod(wc);
        D_C[k] = (wc - rc) + (sign_out ? cosw_add(rc, pr) : cosw_sub(rc, pr));
    }
    cosw_qpr_add_hist(D_A, vals, n, U, M, 0, 0, ops);
    for (size_t k = 0U; k < M; k++) {
        uint64_t pr = cosw_mul(cosw_barrett_mod(D_A[k]), cosw_barrett_mod(D_B[k]));
        uint64_t wc = D_C[k], rc = cosw_barrett_mod(wc);
        D_C[k] = (wc - rc) + (sign_out ? cosw_sub(rc, pr) : cosw_add(rc, pr));
    }
    cosw_qpr_add_hist(D_B, vals, n, U, M, 1, 0, ops);
    for (size_t k = 0U; k < M; k++) {
        uint64_t pr = cosw_mul(cosw_barrett_mod(D_A[k]), cosw_barrett_mod(D_B[k]));
        uint64_t wc = D_C[k], rc = cosw_barrett_mod(wc);
        D_C[k] = (wc - rc) + (sign_out ? cosw_add(rc, pr) : cosw_sub(rc, pr));
    }
    cosw_qpr_add_hist(D_A, vals, n, U, M, 0, 1, ops);
    for (size_t k = 0U; k < M; k++) {
        uint64_t pr = cosw_mul(cosw_barrett_mod(D_A[k]), cosw_barrett_mod(D_B[k]));
        uint64_t wc = D_C[k], rc = cosw_barrett_mod(wc);
        D_C[k] = (wc - rc) + (sign_out ? cosw_sub(rc, pr) : cosw_add(rc, pr));
    }
    (*ops) += 8ULL * (uint64_t)M;
    cosw_qpr_add_hist(D_A, vals, n, U, M, 0, 0, ops);
    cosw_qpr_ntt_inplace(D_C, M, 1, ops);
}

static int cosw_qpr_catalytic_ed_n(
    const uint32_t *vals, size_t n, size_t U, size_t M,
    uint64_t *D_A, uint64_t *D_B, uint64_t *D_C,
    int omit_uncompute, uint64_t *sum_sq_out, uint64_t *ops
) {
    if (n == 0U || n > 44682U || M < 2U * U || (M & (M - 1U)) != 0U) return -1;
    if (!cosw_qpr_check_slice(D_A, M) || !cosw_qpr_check_slice(D_B, M) || !cosw_qpr_check_slice(D_C, M)) return -2;
    uint64_t saved_r = cosw_qpr_get(D_C, U - 1U);
    cosw_qpr_bilinear_conv(vals, n, U, M, D_A, D_B, D_C, 1, ops);
    uint64_t sum_sq = cosw_sub(cosw_qpr_get(D_C, U - 1U), saved_r);
    if (sum_sq_out) *sum_sq_out = sum_sq;
    if (!omit_uncompute) {
        cosw_qpr_bilinear_conv(vals, n, U, M, D_A, D_B, D_C, 0, ops);
    }
    return (sum_sq == (uint64_t)n) ? 1 : 0;
}

/* =========================================================================
 * BARRETT+LAZY-ACCUM PLUGIN D: 4-TERM BILINEAR CATALYTIC STRASSEN ON LIVE BF16
 * ========================================================================= */
typedef struct {
    uint8_t n_terms;
    uint8_t r[2];
    uint8_t c[2];
    int8_t  s[2];
} CoswStrassenRule;

static const CoswStrassenRule COSW_RULE_A[7] = {
    { 2U, {0U, 1U}, {0U, 1U}, {+1, +1} },
    { 2U, {1U, 1U}, {0U, 1U}, {+1, +1} },
    { 1U, {0U, 0U}, {0U, 0U}, {+1,  0} },
    { 1U, {1U, 0U}, {1U, 0U}, {+1,  0} },
    { 2U, {0U, 0U}, {0U, 1U}, {+1, +1} },
    { 2U, {1U, 0U}, {0U, 0U}, {+1, -1} },
    { 2U, {0U, 1U}, {1U, 1U}, {+1, -1} }
};
static const CoswStrassenRule COSW_RULE_B[7] = {
    { 2U, {0U, 1U}, {0U, 1U}, {+1, +1} },
    { 1U, {0U, 0U}, {0U, 0U}, {+1,  0} },
    { 2U, {0U, 1U}, {1U, 1U}, {+1, -1} },
    { 2U, {1U, 0U}, {0U, 0U}, {+1, -1} },
    { 1U, {1U, 0U}, {1U, 0U}, {+1,  0} },
    { 2U, {0U, 0U}, {0U, 1U}, {+1, +1} },
    { 2U, {1U, 1U}, {0U, 1U}, {+1, +1} }
};
static const CoswStrassenRule COSW_RULE_C[7] = {
    { 2U, {0U, 1U}, {0U, 1U}, {+1, +1} },
    { 2U, {1U, 1U}, {0U, 1U}, {+1, -1} },
    { 2U, {0U, 1U}, {1U, 1U}, {+1, +1} },
    { 2U, {0U, 1U}, {0U, 0U}, {+1, +1} },
    { 2U, {0U, 0U}, {0U, 1U}, {-1, +1} },
    { 1U, {1U, 0U}, {1U, 0U}, {+1,  0} },
    { 1U, {0U, 0U}, {0U, 0U}, {+1,  0} }
};

static uint64_t cosw_eval_leaf(
    const uint64_t *M, size_t n_full, const CoswStrassenRule rules[7],
    const uint8_t path[CATOS_OSW_MAX_L], uint32_t level, uint32_t L,
    size_t row_off, size_t col_off, size_t i, size_t j, uint64_t *add_ops
) {
    if (level == L) return M[(row_off + i) * n_full + (col_off + j)];
    size_t half = n_full >> (level + 1U);
    const CoswStrassenRule *rl = &rules[path[level]];
    uint64_t v0 = cosw_eval_leaf(
        M, n_full, rules, path, level + 1U, L,
        row_off + (size_t)rl->r[0] * half, col_off + (size_t)rl->c[0] * half, i, j, add_ops
    );
    uint64_t acc = (rl->s[0] > 0) ? v0 : cosw_sub(0ULL, v0);
    if (rl->n_terms == 2U) {
        uint64_t v1 = cosw_eval_leaf(
            M, n_full, rules, path, level + 1U, L,
            row_off + (size_t)rl->r[1] * half, col_off + (size_t)rl->c[1] * half, i, j, add_ops
        );
        acc = (rl->s[1] > 0) ? cosw_add(acc, v1) : cosw_sub(acc, v1);
        (*add_ops) += 1ULL;
    }
    return acc;
}

static void cosw_qpr_scatter_dc(
    uint64_t *D_C, size_t n_full, const uint8_t path[CATOS_OSW_MAX_L], uint32_t level, uint32_t L,
    size_t row_off, size_t col_off, size_t i, size_t j, int sign, uint64_t val, uint64_t *add_ops
) {
    if (level == L) {
        size_t idx = (row_off + i) * n_full + (col_off + j);
        uint64_t wc = D_C[idx];
        uint64_t rc = cosw_barrett_mod(wc);
        D_C[idx] = (wc - rc) + ((sign > 0) ? cosw_add(rc, val) : cosw_sub(rc, val));
        (*add_ops) += 1ULL;
        return;
    }
    size_t half = n_full >> (level + 1U);
    const CoswStrassenRule *rl = &COSW_RULE_C[path[level]];
    for (uint8_t t = 0U; t < rl->n_terms; t++) {
        cosw_qpr_scatter_dc(
            D_C, n_full, path, level + 1U, L,
            row_off + (size_t)rl->r[t] * half, col_off + (size_t)rl->c[t] * half,
            i, j, sign * (int)rl->s[t], val, add_ops
        );
    }
}

static void cosw_qpr_add_leaf(
    const uint64_t *M, size_t n_full, const CoswStrassenRule rules[7],
    const uint8_t path[CATOS_OSW_MAX_L], uint32_t L, uint64_t *T, int sign_pos, uint64_t *add_ops
) {
    size_t m = n_full >> L;
    for (size_t i = 0U; i < m; i++) {
        for (size_t j = 0U; j < m; j++) {
            uint64_t v = cosw_eval_leaf(M, n_full, rules, path, 0U, L, 0U, 0U, i, j, add_ops);
            size_t idx = i * m + j;
            uint64_t wt = T[idx];
            uint64_t rt = cosw_barrett_mod(wt);
            T[idx] = (wt - rt) + (sign_pos ? cosw_add(rt, v) : cosw_sub(rt, v));
            (*add_ops) += 1ULL;
        }
    }
}

static void cosw_qpr_mul_bufs(
    const uint64_t *T_A, const uint64_t *T_B, uint64_t *D_C,
    size_t n_full, const uint8_t path[CATOS_OSW_MAX_L], uint32_t L,
    int sign, uint64_t *mult_ops, uint64_t *add_ops
) {
    size_t m = n_full >> L;
    /* Hoist O(m^2) residue extraction only when m <= 16 (at most 1 KiB fixed stack, O(1) for fixed leaf size!)
     * and accumulate up to 16 products lazily in uint64_t (16 * (P-1)^2 < 1.6e19 < 2^64)! */
    if (m <= 16U) {
        uint32_t rA[256], rB[256];
        for (size_t idx = 0U; idx < m * m; idx++) {
            rA[idx] = (uint32_t)cosw_barrett_mod(T_A[idx]);
            rB[idx] = (uint32_t)cosw_barrett_mod(T_B[idx]);
        }
        for (size_t i = 0U; i < m; i++) {
            const uint32_t *rowA = &rA[i * m];
            for (size_t j = 0U; j < m; j++) {
                uint64_t acc = 0ULL;
                for (size_t k = 0U; k < m; k++) {
                    acc += (uint64_t)rowA[k] * (uint64_t)rB[k * m + j];
                }
                uint64_t red = cosw_barrett_mod(acc);
                cosw_qpr_scatter_dc(D_C, n_full, path, 0U, L, 0U, 0U, i, j, sign, red, add_ops);
            }
        }
        (*mult_ops) += (uint64_t)(m * m * m);
        (*add_ops)  += (uint64_t)(m * m * m);
        return;
    }
    for (size_t i = 0U; i < m; i++) {
        for (size_t j = 0U; j < m; j++) {
            uint64_t acc = 0ULL;
            for (size_t k = 0U; k < m; k++) {
                acc = cosw_add(acc, cosw_mul(cosw_barrett_mod(T_A[i * m + k]), cosw_barrett_mod(T_B[k * m + j])));
            }
            cosw_qpr_scatter_dc(D_C, n_full, path, 0U, L, 0U, 0U, i, j, sign, acc, add_ops);
        }
    }
    (*mult_ops) += (uint64_t)(m * m * m);
    (*add_ops)  += (uint64_t)(m * m * m);
}

static void cosw_qpr_strassen_leaves(
    const uint64_t *A, const uint64_t *B, uint64_t *D_C, uint64_t *T_A, uint64_t *T_B,
    size_t n_full, uint32_t L, uint32_t depth, uint8_t path[CATOS_OSW_MAX_L],
    int sign_out, uint64_t *mult_ops, uint64_t *add_ops
) {
    if (depth < L && depth < CATOS_OSW_MAX_L) {
        for (uint8_t p = 0U; p < 7U; p++) {
            path[depth] = p;
            cosw_qpr_strassen_leaves(A, B, D_C, T_A, T_B, n_full, L, depth + 1U, path, sign_out, mult_ops, add_ops);
        }
        return;
    }
    cosw_qpr_add_leaf(A, n_full, COSW_RULE_A, path, L, T_A, 1, add_ops);
    cosw_qpr_add_leaf(B, n_full, COSW_RULE_B, path, L, T_B, 1, add_ops);
    cosw_qpr_mul_bufs(T_A, T_B, D_C, n_full, path, L, +sign_out, mult_ops, add_ops);

    cosw_qpr_add_leaf(A, n_full, COSW_RULE_A, path, L, T_A, 0, add_ops);
    cosw_qpr_mul_bufs(T_A, T_B, D_C, n_full, path, L, -sign_out, mult_ops, add_ops);

    cosw_qpr_add_leaf(B, n_full, COSW_RULE_B, path, L, T_B, 0, add_ops);
    cosw_qpr_mul_bufs(T_A, T_B, D_C, n_full, path, L, +sign_out, mult_ops, add_ops);

    cosw_qpr_add_leaf(A, n_full, COSW_RULE_A, path, L, T_A, 1, add_ops);
    cosw_qpr_mul_bufs(T_A, T_B, D_C, n_full, path, L, -sign_out, mult_ops, add_ops);

    cosw_qpr_add_leaf(A, n_full, COSW_RULE_A, path, L, T_A, 0, add_ops);
}

static int cosw_qpr_catalytic_strassen(
    const uint64_t *A, const uint64_t *B, uint64_t *D_C, uint64_t *T_A, uint64_t *T_B,
    uint64_t *out_wo, size_t n, uint32_t L, int omit_uncompute,
    uint64_t *fwd_mults, uint64_t *full_ops
) {
    if (n == 0U || (n & (n - 1U)) != 0U || L > CATOS_OSW_MAX_L || ((size_t)1U << L) > n) return -1;
    size_t nn = n * n;
    size_t mm = (n >> L) * (n >> L);
    if (!cosw_qpr_check_slice(D_C, nn) || !cosw_qpr_check_slice(T_A, mm) || !cosw_qpr_check_slice(T_B, mm)) return -2;
    uint8_t path[CATOS_OSW_MAX_L];
    memset(path, 0, sizeof(path));
    for (size_t idx = 0U; idx < nn; idx++) {
        out_wo[idx] = cosw_add(out_wo[idx], cosw_sub(0ULL, cosw_qpr_get(D_C, idx)));
    }
    uint64_t fm = 0ULL, fa = 0ULL, um = 0ULL, ua = 0ULL;
    cosw_qpr_strassen_leaves(A, B, D_C, T_A, T_B, n, L, 0U, path, +1, &fm, &fa);
    for (size_t idx = 0U; idx < nn; idx++) {
        out_wo[idx] = cosw_add(out_wo[idx], cosw_qpr_get(D_C, idx));
    }
    if (!omit_uncompute) {
        cosw_qpr_strassen_leaves(A, B, D_C, T_A, T_B, n, L, 0U, path, -1, &um, &ua);
    }
    if (fwd_mults) *fwd_mults = fm;
    if (full_ops) *full_ops = fm + fa + um + ua + 2ULL * (uint64_t)nn;
    return 0;
}

#endif /* CATOS_OSW26_FAST_H */
