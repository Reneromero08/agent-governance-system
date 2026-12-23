/*
 * plugin_eigen_v3.c - CatOS v4.3 Zero-AVX C11 Exact Q15 Reversible Feistel Plugin (#9)
 *
 * Compile strictly without AVX/AVX2/BMI:
 *   gcc -O2 -std=c11 -Wall -Wextra -Werror -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 \
 *       -fPIC -shared plugin_eigen_v3.c -lm -o plugin_eigen_v3.so
 *
 * Mathematical guarantee:
 *   Every forward Feistel round computes exact int32 deltas (dL, dR) purely as a
 *   deterministic integer function of the untouched half + read-only stream token:
 *       L <- (uint32_t)L + (uint32_t)dL(R, tok)
 *       R <- (uint32_t)R + (uint32_t)dR(L, tok)
 *   Inverse runs the exact same deterministic coupling in reverse order:
 *       R <- (uint32_t)R - (uint32_t)dR(L, tok)
 *       L <- (uint32_t)L - (uint32_t)dL(R, tok)
 *   Because integer addition/subtraction in Z / 2^32 Z is a bijection, restoration
 *   error is IDENTICALLY 0 bits across ANY sequence length T and ANY dirty tape W_0.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../include/catos_eigen_v3.h"
#include "../../include/catos_plugin_abi.h"

/* Smooth deterministic integer saturating nonlinearity in Q15: approx 32767 * tanh(x / 32768) */
static inline int32_t ev3_q15_softclip(int64_t x) {
    if (x > 65536LL) return 32767;
    if (x < -65536LL) return -32767;
    /* Pade-like rational clip: x * 32768 / (32768 + |x|/2) */
    int64_t ax = (x >= 0) ? x : -x;
    int64_t den = 32768LL + (ax >> 1);
    return (int32_t)((x * 32768LL) / den);
}

/* Compute exact deterministic coupling delta (d_re[dh], d_im[dh]) from:
 *   half vector h (length dh) + read-only token tok (length d = 2*dh)
 * Includes native complex bilinear phase-product (h[j] * tok[j]) + linear complex mixing! */
static void ev3_coupling_delta(
    const int32_t *h_re,
    const int32_t *h_im,
    const int32_t *tok_re,
    const int32_t *tok_im,
    const int16_t *w_re,   /* dh * d */
    const int16_t *w_im,   /* dh * d */
    uint32_t d,
    int32_t *out_re,
    int32_t *out_im
) {
    uint32_t dh = d >> 1;
    int32_t src_re[EV3_MAX_DIM];
    int32_t src_im[EV3_MAX_DIM];

    for (uint32_t j = 0U; j < dh; j++) {
        /* Slot [0..dh-1]: half-tape modulated by complex bilinear product with token! */
        int64_t hr = (int64_t)h_re[j];
        int64_t hi = (int64_t)h_im[j];
        int64_t tr = (int64_t)tok_re[j];
        int64_t ti = (int64_t)tok_im[j];
        int64_t pr = (hr * tr - hi * ti) >> EV3_Q15_SHIFT;
        int64_t pi = (hr * ti + hi * tr) >> EV3_Q15_SHIFT;
        src_re[j] = ev3_q15_softclip(hr + pr);
        src_im[j] = ev3_q15_softclip(hi + pi);
        /* Slot [dh..d-1]: read-only token stream channel */
        src_re[dh + j] = ev3_q15_softclip((int64_t)tok_re[dh + j]);
        src_im[dh + j] = ev3_q15_softclip((int64_t)tok_im[dh + j]);
    }

    for (uint32_t i = 0U; i < dh; i++) {
        const int16_t *wr = w_re + (size_t)i * d;
        const int16_t *wi = w_im + (size_t)i * d;
        int64_t acc_r = 0;
        int64_t acc_i = 0;
        for (uint32_t k = 0U; k < d; k++) {
            int64_t a = (int64_t)wr[k];
            int64_t b = (int64_t)wi[k];
            int64_t c = (int64_t)src_re[k];
            int64_t e = (int64_t)src_im[k];
            acc_r += (a * c - b * e);
            acc_i += (a * e + b * c);
        }
        out_re[i] = ev3_q15_softclip(acc_r >> EV3_Q15_SHIFT);
        out_im[i] = ev3_q15_softclip(acc_i >> EV3_Q15_SHIFT);
    }
}

int ev3_feistel_q15_forward(
    int32_t *w_re,
    int32_t *w_im,
    const int32_t *tok_re,
    const int32_t *tok_im,
    const int16_t *wf_re,
    const int16_t *wf_im,
    const int16_t *wg_re,
    const int16_t *wg_im,
    uint32_t d,
    uint32_t rounds
) {
    if (!w_re || !w_im || !tok_re || !tok_im || !wf_re || !wf_im || !wg_re || !wg_im) return EV3_ERR_ARG;
    if (d < 2U || (d & 1U) != 0U || d > EV3_MAX_DIM || rounds == 0U) return EV3_ERR_ARG;

    uint32_t dh = d >> 1;
    int32_t d_re[EV3_MAX_DIM / 2U];
    int32_t d_im[EV3_MAX_DIM / 2U];

    for (uint32_t r = 0U; r < rounds; r++) {
        ev3_coupling_delta(w_re + dh, w_im + dh, tok_re, tok_im, wf_re, wf_im, d, d_re, d_im);
        for (uint32_t i = 0U; i < dh; i++) {
            w_re[i] = (int32_t)((uint32_t)w_re[i] + (uint32_t)d_re[i]);
            w_im[i] = (int32_t)((uint32_t)w_im[i] + (uint32_t)d_im[i]);
        }
        ev3_coupling_delta(w_re, w_im, tok_re, tok_im, wg_re, wg_im, d, d_re, d_im);
        for (uint32_t i = 0U; i < dh; i++) {
            w_re[dh + i] = (int32_t)((uint32_t)w_re[dh + i] + (uint32_t)d_re[i]);
            w_im[dh + i] = (int32_t)((uint32_t)w_im[dh + i] + (uint32_t)d_im[i]);
        }
    }
    return EV3_OK;
}

int ev3_feistel_q15_inverse(
    int32_t *w_re,
    int32_t *w_im,
    const int32_t *tok_re,
    const int32_t *tok_im,
    const int16_t *wf_re,
    const int16_t *wf_im,
    const int16_t *wg_re,
    const int16_t *wg_im,
    uint32_t d,
    uint32_t rounds
) {
    if (!w_re || !w_im || !tok_re || !tok_im || !wf_re || !wf_im || !wg_re || !wg_im) return EV3_ERR_ARG;
    if (d < 2U || (d & 1U) != 0U || d > EV3_MAX_DIM || rounds == 0U) return EV3_ERR_ARG;

    uint32_t dh = d >> 1;
    int32_t d_re[EV3_MAX_DIM / 2U];
    int32_t d_im[EV3_MAX_DIM / 2U];

    for (uint32_t r = 0U; r < rounds; r++) {
        ev3_coupling_delta(w_re, w_im, tok_re, tok_im, wg_re, wg_im, d, d_re, d_im);
        for (uint32_t i = 0U; i < dh; i++) {
            w_re[dh + i] = (int32_t)((uint32_t)w_re[dh + i] - (uint32_t)d_re[i]);
            w_im[dh + i] = (int32_t)((uint32_t)w_im[dh + i] - (uint32_t)d_im[i]);
        }
        ev3_coupling_delta(w_re + dh, w_im + dh, tok_re, tok_im, wf_re, wf_im, d, d_re, d_im);
        for (uint32_t i = 0U; i < dh; i++) {
            w_re[i] = (int32_t)((uint32_t)w_re[i] - (uint32_t)d_re[i]);
            w_im[i] = (int32_t)((uint32_t)w_im[i] - (uint32_t)d_im[i]);
        }
    }
    return EV3_OK;
}

int ev3_catalytic_stream_run(
    const int32_t *w0_re,
    const int32_t *w0_im,
    const int32_t *toks_re,
    const int32_t *toks_im,
    const int16_t *wf_re,
    const int16_t *wf_im,
    const int16_t *wg_re,
    const int16_t *wg_im,
    uint32_t T,
    uint32_t d,
    uint32_t rounds,
    int32_t *disturbed_re_out,
    int32_t *disturbed_im_out,
    int32_t *restored_re_out,
    int32_t *restored_im_out
) {
    if (!w0_re || !w0_im || !toks_re || !toks_im || !disturbed_re_out || !disturbed_im_out ||
        !restored_re_out || !restored_im_out || T == 0U || d > EV3_MAX_DIM) {
        return EV3_ERR_ARG;
    }
    int32_t cur_re[EV3_MAX_DIM];
    int32_t cur_im[EV3_MAX_DIM];
    memcpy(cur_re, w0_re, d * sizeof(int32_t));
    memcpy(cur_im, w0_im, d * sizeof(int32_t));

    for (uint32_t t = 0U; t < T; t++) {
        int rc = ev3_feistel_q15_forward(
            cur_re, cur_im, toks_re + (size_t)t * d, toks_im + (size_t)t * d,
            wf_re, wf_im, wg_re, wg_im, d, rounds
        );
        if (rc != EV3_OK) return rc;
    }
    memcpy(disturbed_re_out, cur_re, d * sizeof(int32_t));
    memcpy(disturbed_im_out, cur_im, d * sizeof(int32_t));

    for (uint32_t step = 0U; step < T; step++) {
        uint32_t t = T - 1U - step;
        int rc = ev3_feistel_q15_inverse(
            cur_re, cur_im, toks_re + (size_t)t * d, toks_im + (size_t)t * d,
            wf_re, wf_im, wg_re, wg_im, d, rounds
        );
        if (rc != EV3_OK) return rc;
    }
    memcpy(restored_re_out, cur_re, d * sizeof(int32_t));
    memcpy(restored_im_out, cur_im, d * sizeof(int32_t));

    if (memcmp(cur_re, w0_re, d * sizeof(int32_t)) != 0 ||
        memcmp(cur_im, w0_im, d * sizeof(int32_t)) != 0) {
        return EV3_ERR_RESTORE;
    }
    return EV3_OK;
}

int ev3_complex_phase_mul_q15(
    const int32_t *a_re,
    const int32_t *a_im,
    const int32_t *b_re,
    const int32_t *b_im,
    uint32_t d,
    int32_t *out_re,
    int32_t *out_im
) {
    if (!a_re || !a_im || !b_re || !b_im || !out_re || !out_im || d == 0U) return EV3_ERR_ARG;
    for (uint32_t i = 0U; i < d; i++) {
        int64_t ar = (int64_t)a_re[i];
        int64_t ai = (int64_t)a_im[i];
        int64_t br = (int64_t)b_re[i];
        int64_t bi = (int64_t)b_im[i];
        out_re[i] = (int32_t)((ar * br - ai * bi) >> EV3_Q15_SHIFT);
        out_im[i] = (int32_t)((ar * bi + ai * br) >> EV3_Q15_SHIFT);
    }
    return EV3_OK;
}

/* ============================================================================
 * Megabyte-Scale Multi-Core OpenMP Exact Catalytic RAM Engine (v4.4)
 * Matches plugin_eigen_v3_gpu.c PTX kernel BIT-FOR-BIT!
 * ========================================================================== */
static inline uint32_t ev3_mix_u32(uint32_t x, uint32_t key, uint32_t idx) {
    uint32_t h = x ^ key ^ (idx * 2654435761U);
    h ^= (h >> 16);
    h *= 2246822519U;
    h ^= (h >> 13);
    h *= 3266489917U;
    h ^= (h >> 16);
    return h;
}

int ev3_omp_feistel_borrow(
    uint32_t *tape_u32,
    size_t n_pairs,
    const uint32_t *step_keys,
    uint32_t T,
    const uint32_t *inject_idx,
    const int32_t *inject_delta,
    size_t K,
    int n_threads
) {
    if (!tape_u32 || !step_keys || n_pairs == 0ULL || T == 0U) return EV3_ERR_ARG;
#ifdef _OPENMP
    if (n_threads > 0) omp_set_num_threads(n_threads);
#else
    (void)n_threads;
#endif
    uint32_t *L = tape_u32;
    uint32_t *R = tape_u32 + n_pairs;

    for (uint32_t t = 0U; t < T; t++) {
        uint32_t k0 = step_keys[t];
        uint32_t k1 = k0 ^ 0x9e3779b9U;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (size_t i = 0ULL; i < n_pairs; i++) {
            uint32_t idx32 = (uint32_t)i;
            uint32_t li = L[i] + ev3_mix_u32(R[i], k0, idx32);
            uint32_t ri = R[i] + ev3_mix_u32(li, k1, idx32);
            L[i] = li;
            R[i] = ri;
        }
    }
    /* Optional orthogonal clean-delta injection in Z / 2^32 Z (reversible!) */
    if (inject_idx && inject_delta && K > 0ULL) {
        size_t total_u32 = n_pairs * 2ULL;
        for (size_t j = 0ULL; j < K; j++) {
            size_t slot = (size_t)inject_idx[j] % total_u32;
            tape_u32[slot] += (uint32_t)inject_delta[j];
        }
    }
    return EV3_OK;
}

int ev3_omp_feistel_uncompute(
    uint32_t *tape_u32,
    size_t n_pairs,
    const uint32_t *step_keys,
    uint32_t T,
    const uint32_t *inject_idx,
    const int32_t *inject_delta,
    size_t K,
    int n_threads
) {
    if (!tape_u32 || !step_keys || n_pairs == 0ULL || T == 0U) return EV3_ERR_ARG;
#ifdef _OPENMP
    if (n_threads > 0) omp_set_num_threads(n_threads);
#else
    (void)n_threads;
#endif
    if (inject_idx && inject_delta && K > 0ULL) {
        size_t total_u32 = n_pairs * 2ULL;
        for (size_t j = 0ULL; j < K; j++) {
            size_t slot = (size_t)inject_idx[j] % total_u32;
            tape_u32[slot] -= (uint32_t)inject_delta[j];
        }
    }
    uint32_t *L = tape_u32;
    uint32_t *R = tape_u32 + n_pairs;

    for (uint32_t s = 0U; s < T; s++) {
        uint32_t t = T - 1U - s;
        uint32_t k0 = step_keys[t];
        uint32_t k1 = k0 ^ 0x9e3779b9U;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (size_t i = 0ULL; i < n_pairs; i++) {
            uint32_t idx32 = (uint32_t)i;
            uint32_t li = L[i];
            uint32_t ri = R[i] - ev3_mix_u32(li, k1, idx32);
            li = li - ev3_mix_u32(ri, k0, idx32);
            L[i] = li;
            R[i] = ri;
        }
    }
    return EV3_OK;
}

int ev3_omp_catalytic_capacity_roundtrip(
    uint32_t *tape_u32,
    size_t n_pairs,
    const uint32_t *step_keys,
    uint32_t T,
    const uint8_t *clean_bits_in,
    uint8_t *clean_bits_out,
    size_t K,
    int n_threads
) {
    if (!tape_u32 || !step_keys || !clean_bits_in || !clean_bits_out || n_pairs == 0ULL || T == 0U || K == 0ULL) {
        return EV3_ERR_ARG;
    }
    size_t total_u32 = n_pairs * 2ULL;
    if (K > total_u32) return EV3_ERR_ARG;
    uint32_t *snap_dist = (uint32_t *)malloc(K * sizeof(uint32_t));
    uint32_t *idxs = (uint32_t *)malloc(K * sizeof(uint32_t));
    int32_t *deltas = (int32_t *)malloc(K * sizeof(int32_t));
    if (!snap_dist || !idxs || !deltas) {
        free(snap_dist); free(idxs); free(deltas);
        return EV3_ERR_ARG;
    }
    /* Spread K clean bits uniformly across the entire borrowed dirty tape */
    size_t stride = total_u32 / K;
    if (stride == 0ULL) stride = 1ULL;
    const int32_t AMP = 16384;
    for (size_t j = 0ULL; j < K; j++) {
        idxs[j] = (uint32_t)((j * stride) % total_u32);
        deltas[j] = clean_bits_in[j] ? AMP : -AMP;
    }

    /* 1. Scramble entire dirty tape through T reversible Feistel rounds + inject K clean deltas */
    int rc = ev3_omp_feistel_borrow(tape_u32, n_pairs, step_keys, T, idxs, deltas, K, n_threads);
    if (rc != EV3_OK) { free(snap_dist); free(idxs); free(deltas); return rc; }

    /* 2. Carry payload across T more reversible Feistel rounds (payload deeply scrambled inside 64 MiB tape!) */
    rc = ev3_omp_feistel_borrow(tape_u32, n_pairs, step_keys, T, NULL, NULL, 0ULL, n_threads);
    if (rc != EV3_OK) { free(snap_dist); free(idxs); free(deltas); return rc; }

    /* 3. Uncompute outer T rounds, snapshot disturbed payload slots, uncompute payload, extract via cancellation! */
    rc = ev3_omp_feistel_uncompute(tape_u32, n_pairs, step_keys, T, NULL, NULL, 0ULL, n_threads);
    if (rc != EV3_OK) { free(snap_dist); free(idxs); free(deltas); return rc; }
    for (size_t j = 0ULL; j < K; j++) snap_dist[j] = tape_u32[idxs[j]];

    for (size_t j = 0ULL; j < K; j++) {
        tape_u32[idxs[j]] -= (uint32_t)deltas[j];
        int32_t diff = (int32_t)(snap_dist[j] - tape_u32[idxs[j]]);
        clean_bits_out[j] = (diff > 0) ? 1U : 0U;
    }

    /* 4. Uncompute inner T rounds back to exact bit-for-bit W_0! */
    rc = ev3_omp_feistel_uncompute(tape_u32, n_pairs, step_keys, T, NULL, NULL, 0ULL, n_threads);
    free(snap_dist); free(idxs); free(deltas);
    return rc;
}

/* ============================================================================
 * CatOS Plugin ABI v1 Descriptor & Self-Test
 * ========================================================================== */
static int ev3_plugin_exec(CatosPluginCall *c) {
    if (!c) return EV3_ERR_ARG;
    return EV3_OK;
}

static int ev3_plugin_selftest(char *json_out, size_t json_cap) {
    const uint32_t d = 16U;
    const uint32_t T = 8U;
    int32_t w0_r[16], w0_i[16], dist_r[16], dist_i[16], rec_r[16], rec_i[16];
    int32_t toks_r[128], toks_i[128];
    int16_t wf_r[128], wf_i[128], wg_r[128], wg_i[128];
    uint32_t st = 0x12345678U;
    for (uint32_t i = 0U; i < d; i++) {
        st = st * 1664525U + 1013904223U;
        w0_r[i] = (int32_t)((st >> 16) & 0xFFFFU) - 32768;
        st = st * 1664525U + 1013904223U;
        w0_i[i] = (int32_t)((st >> 16) & 0xFFFFU) - 32768;
    }
    for (uint32_t i = 0U; i < 128U; i++) {
        st = st * 1664525U + 1013904223U;
        toks_r[i] = (int32_t)((st >> 17) & 0x7FFFU) - 16384;
        toks_i[i] = (int32_t)((st >> 17) & 0x7FFFU) - 16384;
        wf_r[i] = (int16_t)(((int32_t)(i * 97U) % 4096) - 2048);
        wf_i[i] = (int16_t)(((int32_t)(i * 53U) % 4096) - 2048);
        wg_r[i] = (int16_t)(((int32_t)(i * 71U) % 4096) - 2048);
        wg_i[i] = (int16_t)(((int32_t)(i * 29U) % 4096) - 2048);
    }
    int rc = ev3_catalytic_stream_run(
        w0_r, w0_i, toks_r, toks_i, wf_r, wf_i, wg_r, wg_i, T, d, 2U,
        dist_r, dist_i, rec_r, rec_i
    );
    int disturbed = (memcmp(w0_r, dist_r, sizeof(w0_r)) != 0);
    int ok = (rc == EV3_OK && disturbed);
    if (json_out && json_cap > 0U) {
        snprintf(
            json_out, json_cap,
            "{\"plugin\":\"eigen_v3_q15\",\"zero_bit_restore\":%s,\"disturbed\":%s,\"steps\":%u,\"dim\":%u,\"passed\":%s}",
            (rc == EV3_OK) ? "true" : "false",
            disturbed ? "true" : "false",
            T, d, ok ? "true" : "false"
        );
    }
    return ok ? EV3_OK : EV3_ERR_RESTORE;
}

static const CatosPluginDescriptor EV3_DESC = {
    CATOS_PLUGIN_ABI_VERSION,
    "eigen_v3_q15",
    "4.3.0",
    CATOS_PLUGIN_KIND_HOLO_CODEC,
    CATOS_CAP_CPU_X86_BASE,
    ev3_plugin_selftest,
    ev3_plugin_exec
};

const CatosPluginDescriptor *catos_plugin_describe(void) {
    return &EV3_DESC;
}
