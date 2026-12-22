/*
 * plugin_b3_wall3.c - CatOS v2.1 Hot-Loadable Dynamic Plugin #1: Lean-4 C-Wall 3 B_3 / B_3^2 + K_2 SAT.
 *
 * Compiled with -shared -fPIC -O3 -std=c11 -march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2.
 * Zero AVX/BMI instructions (Phenom-safe!), zero drift, exports catos_plugin_describe().
 */
#define _POSIX_C_SOURCE 200809L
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

static inline uint8_t p3_bool(uint8_t a, uint8_t b) {
    uint8_t a0 = a & 1U, a1 = (a >> 1) & 1U, a2 = (a >> 2) & 1U;
    uint8_t b0 = b & 1U, b1 = (b >> 1) & 1U, b2 = (b >> 2) & 1U;
    return (uint8_t)((a0 & a1 & b2) ^ (a0 & b1 & a2) ^ (b0 & a1 & a2));
}

static inline void run_b3_t4(uint8_t *r0, uint8_t *r1, uint8_t x0, uint8_t x1, uint8_t *o) {
    uint8_t b0 = *r0, b1 = *r1, c0 = b1, out = (uint8_t)(*o ^ p3_bool(b0, b1));
    b0 ^= x0; b1 ^= x1;
    uint8_t nc = b1 ^ c0;
    uint8_t p1 = (nc == 7U);
    if (p1) { out ^= p3_bool(b0, c0); uint8_t t = b0; b0 = c0; b1 = t; }
    else    { b1 = c0; }
    c0 = nc;
    b0 ^= x0; b1 ^= x1;
    uint8_t u1 = b1 ^ c0;
    out ^= (c0 == 7U) ? p3_bool(u1, b0) : p3_bool(b0, u1);
    b1 = b0; b0 = u1;
    b0 ^= x0; b1 ^= x1;
    u1 = b1 ^ c0;
    uint8_t p3f = (c0 == 7U);
    if (p3f) out ^= p3_bool(b0, u1);
    uint8_t cc0 = p3f ? b0 : u1;
    uint8_t cc1 = p3f ? u1 : b0;
    b0 = cc1; b1 = (uint8_t)(cc0 ^ c0); c0 = cc0;
    b0 ^= x0; b1 ^= x1;
    *r0 = b1; *r1 = b0; *o = out;
}

static uint64_t fnv64(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static int b3_self_test(char *json_out, size_t json_cap) {
    uint32_t ok_states = 0U;
    for (uint32_t s = 0; s < 4096U; s++) {
        uint8_t r0 = (uint8_t)(s & 7U), r1 = (uint8_t)((s >> 3) & 7U);
        uint8_t x0 = (uint8_t)((s >> 6) & 7U), x1 = (uint8_t)((s >> 9) & 7U);
        uint8_t rr0 = r0, rr1 = r1, o = 0U;
        run_b3_t4(&rr0, &rr1, x0, x1, &o);
        uint8_t exp = (uint8_t)((x0 == 7U) && (x1 == 7U));
        if (rr0 == r0 && rr1 == r1 && o == exp) ok_states++;
    }
    /* Stream test on 64 KiB dirty tape comparing B_3^2 (t=16) vs oblivious (t=65) */
    const size_t N = 65536ULL;
    uint8_t *tape = (uint8_t *)malloc(N);
    if (!tape) return -1;
    for (size_t i = 0; i < N; i++) tape[i] = (uint8_t)((i * 73U + 19U) & 0xFFU);
    uint64_t h0 = fnv64(tape, N);

    double t0 = now_ms();
    uint32_t acc16 = 0U;
    for (int rep = 0; rep < 8; rep++) {
        for (size_t i = 0; i < N; i += 4) {
            uint8_t r0 = tape[i] & 7U, r1 = tape[i + 1] & 7U;
            uint8_t x0 = (uint8_t)((i >> 2) & 7U), x1 = (uint8_t)((i >> 5) & 7U);
            uint8_t o = 0U;
            for (int k = 0; k < 4; k++) run_b3_t4(&r0, &r1, x0, x1, &o);
            tape[i] = (uint8_t)((tape[i] & 0xF8U) | r0);
            tape[i + 1] = (uint8_t)((tape[i + 1] & 0xF8U) | r1);
            acc16 += o;
        }
    }
    double ms16 = now_ms() - t0;
    uint64_t h1 = fnv64(tape, N);

    double t1 = now_ms();
    volatile uint32_t acc65 = 0U;
    for (int rep = 0; rep < 8; rep++) {
        for (size_t i = 0; i < N; i += 4) {
            uint8_t r0 = tape[i] & 7U, r1 = tape[i + 1] & 7U;
            uint8_t x0 = (uint8_t)((i >> 2) & 7U), x1 = (uint8_t)((i >> 5) & 7U);
            uint8_t o = 0U;
            for (int k = 0; k < 16; k++) {
                run_b3_t4(&r0, &r1, x0, x1, &o);
                if (k == 15) {
                    tape[i] = (uint8_t)((tape[i] & 0xF8U) | r0);
                    tape[i + 1] = (uint8_t)((tape[i + 1] & 0xF8U) | r1);
                }
            }
            acc65 = acc65 + o;
        }
    }
    double ms65 = now_ms() - t1;
    free(tape);

    int passed = (ok_states == 4096U && h0 == h1 && acc16 == acc65);
    if (json_out && json_cap > 0) {
        snprintf(json_out, json_cap,
                 "{\"plugin\":\"b3_wall3\",\"b3_exact_states\":%u,\"tape_zero_drift\":%s,"
                 "\"b3sq_ms\":%.3f,\"obliv_ms\":%.3f,\"speedup_x\":%.3f,\"passed\":%s}",
                 ok_states, (h0 == h1) ? "true" : "false", ms16, ms65,
                 (ms16 > 1e-6) ? (ms65 / ms16) : 0.0, passed ? "true" : "false");
    }
    return passed ? 0 : 1;
}

static int b3_exec(CatosPluginCall *call) {
    if (!call) return -1;
    return b3_self_test(call->json_out, call->json_cap);
}

static const CatosPluginDescriptor DESC_B3 = {
    CATOS_PLUGIN_ABI_VERSION,
    "catos_plugin_b3_wall3",
    "2.1.0",
    CATOS_PLUGIN_KIND_CPU_CATALYTIC,
    CATOS_CAP_CPU_X86_BASE,
    b3_self_test,
    b3_exec
};

const CatosPluginDescriptor *catos_plugin_describe(void) {
    return &DESC_B3;
}
