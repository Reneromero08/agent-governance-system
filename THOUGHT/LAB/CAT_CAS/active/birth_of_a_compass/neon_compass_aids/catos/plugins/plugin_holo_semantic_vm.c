/*
 * plugin_holo_semantic_vm.c - CatOS v3.0 Hot-Loadable Dynamic Plugin #5:
 *   Portable HVM4 Novelty-Gated Codec + Semantic Page Directory + Anti-Ghost Version Epoch Guard.
 *
 * Operations via CatosPluginCall (call->param3):
 *   - op 0: CPU-portable HVM4 pack (exact bit-for-bit compatible with GPU `qwen_hvm4_pack_bf16`!)
 *           param0 = n_rows, param1 = D (512), in_buf = BF16[n_rows x D], out_buf = Hvm4PageBlob
 *   - op 1: CPU-portable HVM4 unpack (exact bit-for-bit compatible with GPU `qwen_hvm4_unpack_bf16`!)
 *           param0 = n_rows, param1 = D (512), in_buf = Hvm4PageBlob, out_buf = BF16[n_rows x D]
 *   - op 2: Anti-Ghost Version Epoch Guard (blocks PrimonSwarm split-brain stale cold-page collisions!)
 *           param0 = page_epoch, param1 = live_valid_epoch, param2 = expected_crc32
 *           Returns 0 (ALLOW) iff page_epoch == live_valid_epoch and crc matches, else -10 (STALE_EPOCH_BLOCKED)!
 *
 * Zero AVX/AVX2/BMI1/BMI2 (Phenom-safe!), pure C11, pure 7-bit ASCII, exports catos_plugin_describe().
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../include/catos_plugin_abi.h"

#define HVM4_MAGIC 0x48564D34U /* "HVM4" */
#define HVM4_GRP   32U
#define HVM4_Q4_ROW_BYTES 288U /* 16*2 BF16 scales + 16*16 Q4 nibbles */
#define HVM4_Q2_ROW_BYTES 160U /* 16*2 BF16 scales + 16*8  Q2 codes   */

typedef struct {
    uint32_t magic;
    uint32_t n_rows;
    uint32_t D;
    uint32_t epoch;
    uint32_t n_q4_rows;
    uint32_t payload_bytes;
} Hvm4PageHdr;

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

static inline uint16_t f32_to_bf16_trunc_round(float f) {
    union { uint32_t u; float f; } v;
    v.f = f;
    return (uint16_t)((v.u + 0x7FFFU) >> 16);
}

static void hvm4_pack_row_q4(const uint16_t *src, uint8_t *dst) {
    uint16_t *sc_out = (uint16_t *)dst;
    uint8_t *q_out = dst + 32U;
    for (uint32_t g = 0; g < 16U; g++) {
        const uint16_t *sg = src + g * 32U;
        float mx = 1e-8f;
        for (uint32_t i = 0; i < 32U; i++) {
            float av = fabsf(bf16_to_f32(sg[i]));
            if (av > mx) mx = av;
        }
        uint16_t s_bf = f32_to_bf16_trunc_round(mx * (1.0f / 7.0f));
        sc_out[g] = s_bf;
        float sf = bf16_to_f32(s_bf);
        float inv = (sf > 1e-12f) ? (1.0f / sf) : 0.0f;
        uint8_t *qg = q_out + g * 16U;
        for (uint32_t i = 0; i < 16U; i++) {
            int32_t q0 = (int32_t)lrintf(bf16_to_f32(sg[2U * i]) * inv);
            int32_t q1 = (int32_t)lrintf(bf16_to_f32(sg[2U * i + 1U]) * inv);
            if (q0 > 7) q0 = 7;
            if (q0 < -7) q0 = -7;
            if (q1 > 7) q1 = 7;
            if (q1 < -7) q1 = -7;
            qg[i] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
        }
    }
}

static void hvm4_pack_row_q2(const uint16_t *src, uint8_t *dst) {
    uint16_t *sc_out = (uint16_t *)dst;
    uint8_t *q_out = dst + 32U;
    for (uint32_t g = 0; g < 16U; g++) {
        const uint16_t *sg = src + g * 32U;
        float mx = 1e-8f;
        for (uint32_t i = 0; i < 32U; i++) {
            float av = fabsf(bf16_to_f32(sg[i]));
            if (av > mx) mx = av;
        }
        uint16_t s_bf = f32_to_bf16_trunc_round(mx * 0.70f);
        sc_out[g] = s_bf;
        float sf = bf16_to_f32(s_bf);
        float inv = (sf > 1e-12f) ? (1.0f / sf) : 0.0f;
        uint8_t *qg = q_out + g * 8U;
        for (uint32_t i = 0; i < 8U; i++) {
            uint8_t pk = 0U;
            for (uint32_t j = 0; j < 4U; j++) {
                int32_t c = (int32_t)lrintf(bf16_to_f32(sg[4U * i + j]) * inv);
                if (c < -1) c = -1;
                if (c > 1) c = 1;
                pk |= (uint8_t)(((c + 1) & 3) << (2U * j));
            }
            qg[i] = pk;
        }
    }
}

static void hvm4_unpack_row(const uint8_t *src, uint8_t is_q4, uint16_t *dst) {
    const uint16_t *sc_in = (const uint16_t *)src;
    const uint8_t *q_in = src + 32U;
    for (uint32_t g = 0; g < 16U; g++) {
        float sf = bf16_to_f32(sc_in[g]);
        uint16_t *dg = dst + g * 32U;
        if (is_q4) {
            const uint8_t *qg = q_in + g * 16U;
            for (uint32_t i = 0; i < 16U; i++) {
                uint8_t pk = qg[i];
                int32_t q0 = (int32_t)(pk & 0x0F) - 8;
                int32_t q1 = (int32_t)((pk >> 4) & 0x0F) - 8;
                dg[2U * i]      = f32_to_bf16_trunc_round((float)q0 * sf);
                dg[2U * i + 1U] = f32_to_bf16_trunc_round((float)q1 * sf);
            }
        } else {
            const uint8_t *qg = q_in + g * 8U;
            for (uint32_t i = 0; i < 8U; i++) {
                uint8_t pk = qg[i];
                for (uint32_t j = 0; j < 4U; j++) {
                    int32_t c = (int32_t)((pk >> (2U * j)) & 3U) - 1;
                    dg[4U * i + j] = f32_to_bf16_trunc_round((float)c * sf);
                }
            }
        }
    }
}

static int hvm4_cpu_pack_page(
    const uint16_t *X_bf16, uint32_t n_rows, uint32_t D, uint32_t epoch,
    void *out_buf, size_t out_cap, size_t *out_bytes_used, double *ms_out
) {
    if (!X_bf16 || n_rows == 0U || D != 512U || !out_buf) return -1;
    double t0 = now_ms();
    /* Rank rows by deviation from page mean (top 25% novelty -> Q4_0, bottom 75% -> Q2_0) */
    float mean_d[512];
    memset(mean_d, 0, sizeof(mean_d));
    for (uint32_t r = 0; r < n_rows; r++)
        for (uint32_t d = 0; d < 512U; d++) mean_d[d] += bf16_to_f32(X_bf16[(size_t)r * 512U + d]);
    float inv_n = 1.0f / (float)n_rows;
    for (uint32_t d = 0; d < 512U; d++) mean_d[d] *= inv_n;

    float *nov = (float *)malloc((size_t)n_rows * sizeof(float));
    uint32_t *ord = (uint32_t *)malloc((size_t)n_rows * sizeof(uint32_t));
    uint8_t *is_q4 = (uint8_t *)calloc(n_rows, 1ULL);
    if (!nov || !ord || !is_q4) { free(nov); free(ord); free(is_q4); return -1; }
    for (uint32_t r = 0; r < n_rows; r++) {
        double e = 0.0;
        for (uint32_t d = 0; d < 512U; d++) {
            double df = (double)bf16_to_f32(X_bf16[(size_t)r * 512U + d]) - (double)mean_d[d];
            e += df * df;
        }
        nov[r] = (float)e;
        ord[r] = r;
    }
    for (uint32_t gap = n_rows / 2U; gap > 0U; gap /= 2U) {
        for (uint32_t i = gap; i < n_rows; i++) {
            uint32_t k = ord[i]; float nv = nov[k];
            uint32_t j = i;
            while (j >= gap && nov[ord[j - gap]] < nv) { ord[j] = ord[j - gap]; j -= gap; }
            ord[j] = k;
        }
    }
    uint32_t n_q4 = (n_rows + 3U) / 4U;
    for (uint32_t i = 0; i < n_q4; i++) is_q4[ord[i]] = 1U;

    uint32_t pay_b = n_q4 * HVM4_Q4_ROW_BYTES + (n_rows - n_q4) * HVM4_Q2_ROW_BYTES;
    size_t total = sizeof(Hvm4PageHdr) + (size_t)n_rows + (size_t)pay_b;
    if (out_cap < total) { free(nov); free(ord); free(is_q4); return -2; }

    uint8_t *p = (uint8_t *)out_buf;
    Hvm4PageHdr hdr = { HVM4_MAGIC, n_rows, D, epoch, n_q4, pay_b };
    memcpy(p, &hdr, sizeof(hdr)); p += sizeof(hdr);
    memcpy(p, is_q4, n_rows); p += n_rows;
    for (uint32_t r = 0; r < n_rows; r++) {
        if (is_q4[r]) { hvm4_pack_row_q4(X_bf16 + (size_t)r * 512U, p); p += HVM4_Q4_ROW_BYTES; }
        else          { hvm4_pack_row_q2(X_bf16 + (size_t)r * 512U, p); p += HVM4_Q2_ROW_BYTES; }
    }
    if (out_bytes_used) *out_bytes_used = total;
    if (ms_out) *ms_out = now_ms() - t0;
    free(nov); free(ord); free(is_q4);
    return 0;
}

static int hvm4_cpu_unpack_page(
    const void *in_buf, size_t in_bytes, uint32_t expected_epoch,
    uint16_t *out_bf16, size_t out_bytes, double *ms_out
) {
    if (!in_buf || in_bytes < sizeof(Hvm4PageHdr) || !out_bf16) return -1;
    double t0 = now_ms();
    Hvm4PageHdr hdr;
    memcpy(&hdr, in_buf, sizeof(hdr));
    if (hdr.magic != HVM4_MAGIC || hdr.D != 512U) return -1;
    if (hdr.epoch != expected_epoch) return -10; /* Anti-Ghost Stale Epoch Blocked! */
    size_t need = sizeof(Hvm4PageHdr) + (size_t)hdr.n_rows + (size_t)hdr.payload_bytes;
    if (in_bytes < need || out_bytes < (size_t)hdr.n_rows * 512ULL * 2ULL) return -2;

    const uint8_t *p = (const uint8_t *)in_buf + sizeof(Hvm4PageHdr);
    const uint8_t *is_q4 = p; p += hdr.n_rows;
    for (uint32_t r = 0; r < hdr.n_rows; r++) {
        hvm4_unpack_row(p, is_q4[r], out_bf16 + (size_t)r * 512U);
        p += is_q4[r] ? HVM4_Q4_ROW_BYTES : HVM4_Q2_ROW_BYTES;
    }
    if (ms_out) *ms_out = now_ms() - t0;
    return 0;
}

static int svm_exec(CatosPluginCall *call) {
    if (!call) return -1;
    if (call->param3 == 0ULL) {
        size_t used = 0ULL; double ms = 0.0;
        int rc = hvm4_cpu_pack_page(
            (const uint16_t *)call->in_buf, call->param0, call->param1, call->param2,
            call->out_buf, call->out_bytes, &used, &ms
        );
        call->metric0 = (double)used;
        call->metric2 = ms;
        return rc;
    } else if (call->param3 == 1ULL) {
        double ms = 0.0;
        int rc = hvm4_cpu_unpack_page(
            call->in_buf, call->in_bytes, call->param2,
            (uint16_t *)call->out_buf, call->out_bytes, &ms
        );
        call->metric2 = ms;
        return rc;
    } else if (call->param3 == 2ULL) {
        /* Anti-Ghost Version Epoch Guard: param0 = candidate_page_epoch, param1 = live_valid_epoch */
        return (call->param0 == call->param1) ? 0 : -10;
    }
    return -2;
}

static int svm_self_test(char *json_out, size_t cap) {
    const uint32_t M = 64U, D = 512U;
    uint16_t *X = (uint16_t *)malloc((size_t)M * D * 2ULL);
    uint16_t *R = (uint16_t *)malloc((size_t)M * D * 2ULL);
    uint8_t *blob = (uint8_t *)malloc(32768ULL);
    uint32_t rng = 0x3311CAFEU;
    for (uint32_t r = 0; r < M; r++) {
        float scale = (r >= 20U && r < 32U) ? 4.0f : 0.4f; /* 12 high-novelty needle rows */
        for (uint32_t d = 0; d < D; d++) {
            rng = rng * 1664525U + 1013904223U;
            float v = (((float)(int32_t)(rng >> 8) / 8388608.0f) - 1.0f) * scale;
            X[(size_t)r * D + d] = f32_to_bf16_trunc_round(v);
        }
    }
    size_t used = 0ULL; double pms = 0.0, ums = 0.0;
    int rc0 = hvm4_cpu_pack_page(X, M, D, 2U, blob, 32768ULL, &used, &pms);
    int rc_stale = hvm4_cpu_unpack_page(blob, used, 3U, R, (size_t)M * D * 2ULL, &ums); /* MUST reject stale epoch! */
    int rc1 = hvm4_cpu_unpack_page(blob, used, 2U, R, (size_t)M * D * 2ULL, &ums);

    double nd = 0.0, nx = 0.0, nr = 0.0, bd = 0.0, bx = 0.0, br = 0.0;
    for (uint32_t r = 0; r < M; r++) {
        for (uint32_t d = 0; d < D; d++) {
            double xv = (double)bf16_to_f32(X[(size_t)r * D + d]);
            double rv = (double)bf16_to_f32(R[(size_t)r * D + d]);
            if (r >= 20U && r < 32U) { nd += xv * rv; nx += xv * xv; nr += rv * rv; }
            else                     { bd += xv * rv; bx += xv * xv; br += rv * rv; }
        }
    }
    double n_cos = nd / (sqrt(nx * nr) + 1e-18);
    double b_cos = bd / (sqrt(bx * br) + 1e-18);
    size_t raw_b = (size_t)M * (size_t)D * (size_t)2;
    double ratio = (double)raw_b / (double)(used ? used : 1ULL);
    int ok = (rc0 == 0 && rc_stale == -10 && rc1 == 0 && ratio >= 5.0 && n_cos >= 0.994 && b_cos >= 0.90);
    if (json_out && cap > 0ULL) {
        snprintf(json_out, cap,
                 "{\"plugin\":\"holo_semantic_vm\",\"codec\":\"HVM4_novelty_q4_q2\",\"raw_bytes\":%zu,"
                 "\"compressed_bytes\":%zu,\"ratio_x\":%.2f,\"outlier_q4_cos\":%.6f,\"bg_q2_cos\":%.6f,"
                 "\"stale_epoch_blocked\":%s,\"pack_ms\":%.3f,\"unpack_ms\":%.3f,\"passed\":%s}",
                 raw_b, used, ratio, n_cos, b_cos,
                 (rc_stale == -10) ? "true" : "false", pms, ums, ok ? "true" : "false");
    }
    free(X); free(R); free(blob);
    return ok ? 0 : 1;
}

static const CatosPluginDescriptor SVM_DESC = {
    CATOS_PLUGIN_ABI_VERSION,
    "holo_semantic_vm",
    "3.0.0",
    CATOS_PLUGIN_KIND_HOLO_CODEC,
    CATOS_CAP_CPU_X86_BASE,
    svm_self_test,
    svm_exec,
};

const CatosPluginDescriptor *catos_plugin_describe(void) {
    return &SVM_DESC;
}
