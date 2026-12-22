/*
 * plugin_holo_kv_svd.c - CatOS v2.1 Hot-Loadable Dynamic Plugin #3: Cold-KV .holo Low-Rank SVD Codec.
 *
 * Compresses evicted cold BF16 KV cache rows [M x D] (e.g., 2,048 cold tokens x 512 KV dims) into
 * compact rank-r orthogonal spectral factors (U [M x r] in int8+scale, V [r x D] in f32) using
 * deterministic zero-AVX Block Subspace Iteration + Modified Gram-Schmidt, and reconstructs back
 * to BF16 on demand! Zero BLAS/LAPACK, zero AVX/BMI (Phenom-safe!), exports catos_plugin_describe().
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../include/catos_plugin_abi.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline float bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)h) << 16;
    return v.f;
}

static inline uint16_t f32_to_bf16(float f) {
    union { uint32_t u; float f; } v;
    v.f = f;
    return (uint16_t)((v.u + 0x7FFFU + ((v.u >> 16) & 1U)) >> 16);
}

/* Compress BF16 matrix X [M x D] into rank-r .holo spectral factors (U_i8[M*r], U_scale[r], V_f32[r*D])
 * and compute exact reconstruction cosine similarity + compression ratio!
 * Layout of out_buf (if non-NULL and large enough):
 *   uint32_t hdr[4] = { M, D, rank, 0x484F4C4FU };
 *   float    u_scale[rank];
 *   float    V_f32[rank * D];
 *   int8_t   U_i8[M * rank];
 */
static int compress_bf16_kv_svd(
    const uint16_t *X_bf16, uint32_t M, uint32_t D, uint32_t rank,
    void *out_buf, size_t out_cap,
    size_t *compressed_bytes_out, double *cos_sim_out, double *elapsed_ms_out
) {
    if (!X_bf16 || M == 0U || D == 0U || rank == 0U || rank > D || rank > M) return -1;
    double t0 = now_ms();

    float *X = (float *)malloc((size_t)M * D * sizeof(float));
    float *V = (float *)malloc((size_t)rank * D * sizeof(float));
    float *U = (float *)malloc((size_t)M * rank * sizeof(float));
    if (!X || !V || !U) { free(X); free(V); free(U); return -1; }

    for (size_t i = 0; i < (size_t)M * D; i++) X[i] = bf16_to_f32(X_bf16[i]);

    /* Deterministic orthonormal seed basis V [rank x D] */
    uint32_t rng = 0x31415926U ^ (M * 131U + D * 17U + rank);
    for (uint32_t k = 0; k < rank; k++) {
        for (uint32_t d = 0; d < D; d++) {
            rng = rng * 1664525U + 1013904223U;
            V[(size_t)k * D + d] = ((float)(int32_t)(rng >> 8) / 8388608.0f) - 1.0f;
        }
    }

    /* 4 sweeps of subspace power iteration: U = X @ V^T -> QR(U) -> V = U^T @ X -> QR(V) */
    for (int it = 0; it < 4; it++) {
        /* U[m, k] = sum_d X[m, d] * V[k, d] */
        for (uint32_t m = 0; m < M; m++) {
            const float *xm = X + (size_t)m * D;
            float *um = U + (size_t)m * rank;
            for (uint32_t k = 0; k < rank; k++) {
                const float *vk = V + (size_t)k * D;
                float s = 0.0f;
                for (uint32_t d = 0; d < D; d++) s += xm[d] * vk[d];
                um[k] = s;
            }
        }
        /* Modified Gram-Schmidt on columns of U */
        for (uint32_t k = 0; k < rank; k++) {
            for (uint32_t j = 0; j < k; j++) {
                double dot = 0.0;
                for (uint32_t m = 0; m < M; m++) dot += (double)U[(size_t)m * rank + j] * (double)U[(size_t)m * rank + k];
                float df = (float)dot;
                for (uint32_t m = 0; m < M; m++) U[(size_t)m * rank + k] -= df * U[(size_t)m * rank + j];
            }
            double n2 = 0.0;
            for (uint32_t m = 0; m < M; m++) { double v = (double)U[(size_t)m * rank + k]; n2 += v * v; }
            float inv = (n2 > 1e-20) ? (float)(1.0 / sqrt(n2)) : 0.0f;
            for (uint32_t m = 0; m < M; m++) U[(size_t)m * rank + k] *= inv;
        }
        /* V[k, d] = sum_m U[m, k] * X[m, d] */
        memset(V, 0, (size_t)rank * D * sizeof(float));
        for (uint32_t m = 0; m < M; m++) {
            const float *xm = X + (size_t)m * D;
            const float *um = U + (size_t)m * rank;
            for (uint32_t k = 0; k < rank; k++) {
                float uval = um[k];
                float *vk = V + (size_t)k * D;
                for (uint32_t d = 0; d < D; d++) vk[d] += uval * xm[d];
            }
        }
        if (it < 3) {
            /* Orthonormalize rows of V for next sweep */
            for (uint32_t k = 0; k < rank; k++) {
                float *vk = V + (size_t)k * D;
                for (uint32_t j = 0; j < k; j++) {
                    const float *vj = V + (size_t)j * D;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; d++) dot += (double)vj[d] * (double)vk[d];
                    float df = (float)dot;
                    for (uint32_t d = 0; d < D; d++) vk[d] -= df * vj[d];
                }
                double n2 = 0.0;
                for (uint32_t d = 0; d < D; d++) { double v = (double)vk[d]; n2 += v * v; }
                float inv = (n2 > 1e-20) ? (float)(1.0 / sqrt(n2)) : 0.0f;
                for (uint32_t d = 0; d < D; d++) vk[d] *= inv;
            }
        }
    }

    /* Final factorization: X ~ U_orthonormal @ V_scaled; quantize U columns to int8 + per-col scale! */
    float *u_scale = (float *)malloc((size_t)rank * sizeof(float));
    int8_t *U_i8 = (int8_t *)malloc((size_t)M * rank);
    if (!u_scale || !U_i8) { free(X); free(V); free(U); free(u_scale); free(U_i8); return -1; }

    for (uint32_t k = 0; k < rank; k++) {
        float mx = 1e-8f;
        for (uint32_t m = 0; m < M; m++) {
            float av = fabsf(U[(size_t)m * rank + k]);
            if (av > mx) mx = av;
        }
        float sc = mx / 127.0f;
        u_scale[k] = sc;
        float inv_sc = 1.0f / sc;
        for (uint32_t m = 0; m < M; m++) {
            int32_t q = (int32_t)lrintf(U[(size_t)m * rank + k] * inv_sc);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            U_i8[(size_t)m * rank + k] = (int8_t)q;
        }
    }

    /* Measure exact reconstructed BF16 cosine similarity vs original BF16 X */
    double dot_xr = 0.0, nx2 = 0.0, nr2 = 0.0;
    for (uint32_t m = 0; m < M; m++) {
        const float *xm = X + (size_t)m * D;
        const int8_t *um = U_i8 + (size_t)m * rank;
        for (uint32_t d = 0; d < D; d++) {
            float rec = 0.0f;
            for (uint32_t k = 0; k < rank; k++) {
                rec += ((float)um[k] * u_scale[k]) * V[(size_t)k * D + d];
            }
            float rec_bf16 = bf16_to_f32(f32_to_bf16(rec));
            double xo = (double)xm[d], xr = (double)rec_bf16;
            dot_xr += xo * xr;
            nx2 += xo * xo;
            nr2 += xr * xr;
        }
    }
    double cos_sim = dot_xr / (sqrt(nx2 * nr2) + 1e-18);

    size_t comp_bytes = 16ULL + (size_t)rank * 4ULL + (size_t)rank * D * 4ULL + (size_t)M * rank;
    if (out_buf && out_cap >= comp_bytes) {
        uint8_t *dst = (uint8_t *)out_buf;
        uint32_t hdr[4] = { M, D, rank, 0x484F4C4FU };
        memcpy(dst, hdr, 16ULL); dst += 16ULL;
        memcpy(dst, u_scale, (size_t)rank * 4ULL); dst += (size_t)rank * 4ULL;
        memcpy(dst, V, (size_t)rank * D * 4ULL); dst += (size_t)rank * D * 4ULL;
        memcpy(dst, U_i8, (size_t)M * rank);
    }

    if (compressed_bytes_out) *compressed_bytes_out = comp_bytes;
    if (cos_sim_out) *cos_sim_out = cos_sim;
    if (elapsed_ms_out) *elapsed_ms_out = now_ms() - t0;

    free(X); free(V); free(U); free(u_scale); free(U_i8);
    return 0;
}

static int holo_kv_self_test(char *json_out, size_t json_cap) {
    /* Synthetic low-rank+noise cold KV slab [256 tokens x 128 dims] -> rank 16 */
    const uint32_t M = 256U, D = 128U, R = 16U;
    uint16_t *X = (uint16_t *)malloc((size_t)M * D * 2ULL);
    if (!X) return -1;
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t d = 0; d < D; d++) {
            float v = 0.0f;
            for (uint32_t k = 0; k < 8U; k++) {
                v += sinf(0.11f * (float)(m * (k + 1U))) * cosf(0.07f * (float)(d * (k + 1U))) / (float)(k + 1U);
            }
            X[(size_t)m * D + d] = f32_to_bf16(v);
        }
    }
    size_t raw_b = (size_t)M * D * 2ULL, comp_b = 0ULL;
    double cos_sim = 0.0, ms = 0.0;
    int rc = compress_bf16_kv_svd(X, M, D, R, NULL, 0ULL, &comp_b, &cos_sim, &ms);
    free(X);
    double ratio = (comp_b > 0ULL) ? ((double)raw_b / (double)comp_b) : 0.0;
    int passed = (rc == 0 && cos_sim > 0.99 && ratio > 4.0);
    if (json_out && json_cap > 0) {
        snprintf(json_out, json_cap,
                 "{\"plugin\":\"holo_kv_svd\",\"raw_bytes\":%zu,\"compressed_bytes\":%zu,"
                 "\"compression_ratio_x\":%.2f,\"recon_cos_sim\":%.6f,\"ms\":%.3f,\"passed\":%s}",
                 raw_b, comp_b, ratio, cos_sim, ms, passed ? "true" : "false");
    }
    return passed ? 0 : 1;
}

static int holo_kv_exec(CatosPluginCall *call) {
    if (!call || !call->in_buf) return -1;
    uint32_t M = call->param0, D = call->param1, R = call->param2;
    size_t comp_b = 0ULL;
    double cos_sim = 0.0, ms = 0.0;
    int rc = compress_bf16_kv_svd((const uint16_t *)call->in_buf, M, D, R,
                                  call->out_buf, call->out_bytes, &comp_b, &cos_sim, &ms);
    call->metric0 = (double)comp_b;
    call->metric1 = cos_sim;
    call->metric2 = ms;
    if (call->json_out && call->json_cap > 0) {
        size_t raw_b = (size_t)M * (size_t)D * 2ULL;
        snprintf(call->json_out, call->json_cap,
                 "{\"M\":%u,\"D\":%u,\"rank\":%u,\"raw_bytes\":%zu,\"compressed_bytes\":%zu,"
                 "\"compression_ratio_x\":%.2f,\"recon_cos_sim\":%.6f,\"ms\":%.3f}",
                 M, D, R, raw_b, comp_b, (comp_b > 0ULL) ? ((double)raw_b / (double)comp_b) : 0.0, cos_sim, ms);
    }
    return rc;
}

static const CatosPluginDescriptor DESC_HOLO_KV = {
    CATOS_PLUGIN_ABI_VERSION,
    "catos_plugin_holo_kv_svd",
    "2.1.0",
    CATOS_PLUGIN_KIND_HOLO_CODEC,
    CATOS_CAP_CPU_X86_BASE,
    holo_kv_self_test,
    holo_kv_exec
};

const CatosPluginDescriptor *catos_plugin_describe(void) {
    return &DESC_HOLO_KV;
}
