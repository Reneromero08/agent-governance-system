/*
 * plugin_qpr_osw26.c - CatOS v2.1 Hot-Loadable Dynamic Plugin #2: Radix-4 QPR NTT ED_n + Lazy Strassen.
 *
 * Wraps ../include/catos_osw26_fast.h behind the stable CatOS v2.1 dynamic plugin ABI.
 * Zero AVX/AVX2/BMI1/BMI2 (Phenom-safe!), zero drift, exports catos_plugin_describe().
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../include/catos_plugin_abi.h"
#include "../include/catos_osw26_fast.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t fnv64_u64(const uint64_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n * 8ULL; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static int qpr_self_test(char *json_out, size_t json_cap) {
    const size_t M = 4096ULL, U = 2048ULL, N = 1024ULL;
    const size_t NW = 3ULL * M;
    uint64_t *tape = (uint64_t *)malloc(NW * sizeof(uint64_t));
    if (!tape) return -1;
    uint64_t x = 0xCAFEBABE12345678ULL;
    for (size_t i = 0; i < NW; i++) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        /* Ensure valid QPR range (W < COSW_QPR_MAX_W) */
        tape[i] = x & ((1ULL << 62) - 1ULL);
    }
    uint64_t h0 = fnv64_u64(tape, NW);

    /* 1. Radix-4 QPR 1-bit Element Distinctness (n=1024, U=2048, M=4096) */
    uint32_t arr_dist[1024], arr_dup[1024];
    for (uint32_t i = 0; i < 1024U; i++) {
        arr_dist[i] = (i * 2U) % (uint32_t)U;
        arr_dup[i] = arr_dist[i];
    }
    arr_dup[512] = arr_dup[7];
    uint64_t ssq_d = 0ULL, ssq_c = 0ULL, ops_d = 0ULL, ops_c = 0ULL;
    double te0 = now_ms();
    int r_dist = cosw_qpr_catalytic_ed_n(arr_dist, N, U, M, tape, tape + M, tape + 2ULL * M, 0, &ssq_d, &ops_d);
    double ed_ms = now_ms() - te0;
    int r_dup = cosw_qpr_catalytic_ed_n(arr_dup, N, U, M, tape, tape + M, tape + 2ULL * M, 0, &ssq_c, &ops_c);

    /* 2. Lazy-Accum QPR Catalytic Strassen (n=32, L=2) */
    const size_t SN = 32ULL, SNN = 1024ULL;
    uint64_t A[1024], B[1024], C_cat[1024], C_ref[1024];
    memset(C_cat, 0, sizeof(C_cat));
    memset(C_ref, 0, sizeof(C_ref));
    for (size_t i = 0; i < SNN; i++) {
        A[i] = (uint64_t)((i * 17ULL + 3ULL) % 251ULL);
        B[i] = (uint64_t)((i * 29ULL + 11ULL) % 251ULL);
    }
    for (size_t r = 0; r < SN; r++) {
        for (size_t c = 0; c < SN; c++) {
            uint64_t acc = 0ULL;
            for (size_t k = 0; k < SN; k++) acc = (acc + A[r * SN + k] * B[k * SN + c]) % CATOS_OSW_MOD_P;
            C_ref[r * SN + c] = acc;
        }
    }
    uint64_t fm = 0ULL, fops = 0ULL;
    double ts0 = now_ms();
    int r_st = cosw_qpr_catalytic_strassen(A, B, tape, tape + SNN, tape + SNN + 64ULL, C_cat, SN, 2U, 0, &fm, &fops);
    double st_ms = now_ms() - ts0;

    uint32_t exact = 0U;
    for (size_t i = 0; i < SNN; i++) if (C_cat[i] == C_ref[i]) exact++;
    uint64_t h1 = fnv64_u64(tape, NW);
    free(tape);

    int passed = (r_dist == 1 && r_dup == 0 && r_st == 0 && exact == 1024U && h0 == h1);
    if (json_out && json_cap > 0) {
        snprintf(json_out, json_cap,
                 "{\"plugin\":\"qpr_osw26\",\"ed_distinct_ok\":%s,\"ed_duplicate_ok\":%s,\"ed_radix4_ms\":%.3f,"
                 "\"strassen_exact\":%u,\"strassen_lazy_ms\":%.3f,\"tape_zero_drift\":%s,\"passed\":%s}",
                 (r_dist == 1) ? "true" : "false", (r_dup == 0) ? "true" : "false", ed_ms,
                 exact, st_ms, (h0 == h1) ? "true" : "false", passed ? "true" : "false");
    }
    return passed ? 0 : 1;
}

static int qpr_exec(CatosPluginCall *call) {
    if (!call) return -1;
    return qpr_self_test(call->json_out, call->json_cap);
}

static const CatosPluginDescriptor DESC_QPR = {
    CATOS_PLUGIN_ABI_VERSION,
    "catos_plugin_qpr_osw26",
    "2.1.0",
    CATOS_PLUGIN_KIND_CPU_CATALYTIC,
    CATOS_CAP_CPU_X86_BASE,
    qpr_self_test,
    qpr_exec
};

const CatosPluginDescriptor *catos_plugin_describe(void) {
    return &DESC_QPR;
}
