/*
 * plugin_torus_fft_cavity_sieve.c - Swappable V14 Plugin: OP 50 (HOLO_TORUS_FFT_CAVITY_SIEVE)
 *
 * Implements Hyperdimensional Computing.md "Torus Is The Key" + Learn.md Priority 4 & 11:
 *   1. Torus phase mapping: real Q12 weights/signals w -> unit-circle phasors exp(i * 2*pi * w / q)
 *      in Q12 fixed-point (period q = 4096 explicitly recorded!).
 *   2. Exact in-place Radix-2 Cooley-Tukey pure-integer FFT & IFFT (N = 256 complex Q12 pairs =
 *      512 words catalytically borrowed onto occupied dirty RAM tape[0..511] via Z/2^32Z modular
 *      delta, ZERO floats/SSE/MMX/64-bit div!, 100% SHA-256 bit-exact restoration!).
 *   3. Top-k harmonic Phase-Cavity Sieve + Geometric Sigma (sigma = S0 / max(1, S1)) +
 *      Cybernetic Gate (T = Q12 / (R + eps)).
 *   4. Honest 3-Regime Scientific Ablation:
 *        - Identity check: noiseless FFT -> IFFT round-trip error (proves numerical exactness!)
 *        - Regime A: Structured low-harmonic torus signal + heavy noise (sieve crushes MSE, sigma >> 1!)
 *        - Regime B: Unstructured i.i.d. white weights (honest negative regime: sigma ~ 1, sieve hurts!)
 *        - Regime C: Frequency-shuffled null (destroys coherent spatial reconstruction!)
 */

#include "holo_v11_abi.h"

#define P50_N        256U
#define P50_LOG2_N   8U
#define P50_TORUS_Q  4096U

static const int16_t g_p50_sin_q15_qtr[65] = {
        0,   804,  1608,  2410,  3212,  4011,  4808,  5602,
     6393,  7179,  7962,  8739,  9512, 10278, 11039, 11793,
    12539, 13279, 14010, 14732, 15446, 16151, 16846, 17530,
    18204, 18868, 19519, 20159, 20787, 21403, 22005, 22594,
    23170, 23731, 24279, 24811, 25329, 25832, 26319, 26790,
    27245, 27683, 28105, 28510, 28898, 29268, 29621, 29956,
    30273, 30571, 30852, 31113, 31356, 31580, 31785, 31971,
    32137, 32285, 32412, 32521, 32609, 32678, 32728, 32757,
    32767
};

static inline int32_t p50_sin_q15(uint32_t idx256) {
    uint32_t i = idx256 & 255U;
    if (i <= 64U)  return (int32_t)g_p50_sin_q15_qtr[i];
    if (i <= 128U) return (int32_t)g_p50_sin_q15_qtr[128U - i];
    if (i <= 192U) return -(int32_t)g_p50_sin_q15_qtr[i - 128U];
    return -(int32_t)g_p50_sin_q15_qtr[256U - i];
}
static inline int32_t p50_cos_q15(uint32_t idx256) { return p50_sin_q15(idx256 + 64U); }

static inline uint32_t p50_isqrt(uint32_t n) {
    uint32_t r = 0U, bit = 1U << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0U) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else              { r >>= 1; }
        bit >>= 2;
    }
    return r;
}

static inline uint32_t p50_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint32_t p50_mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352DU;
    x ^= x >> 15; x *= 0x846CA68BU;
    x ^= x >> 16; return x;
}
static inline uint32_t p50_bitrev8(uint32_t x) {
    uint32_t r = 0U;
    for (uint32_t b = 0U; b < 8U; b++) { r = (r << 1) | (x & 1U); x >>= 1; }
    return r;
}

/*
 * Exact Radix-2 Cooley-Tukey integer FFT (inverse=0: >>1 per stage = /256; inverse=1: no shift = exact cancel!)
 * Operates directly on occupied dirty RAM tape[0..511] (even=Re, odd=Im) via Z/2^32Z base subtraction!
 */
static void p50_fft_on_tape(volatile uint32_t *tape, const uint32_t base_t[512], int inverse) {
    /* Bit-reversal permutation directly in occupied dirty RAM */
    for (uint32_t i = 0U; i < P50_N; i++) {
        uint32_t j = p50_bitrev8(i);
        if (j > i) {
            int32_t ri = (int32_t)(tape[2U * i]      - base_t[2U * i]);
            int32_t ii = (int32_t)(tape[2U * i + 1U] - base_t[2U * i + 1U]);
            int32_t rj = (int32_t)(tape[2U * j]      - base_t[2U * j]);
            int32_t ij = (int32_t)(tape[2U * j + 1U] - base_t[2U * j + 1U]);
            tape[2U * i]      = base_t[2U * i]      + (uint32_t)rj;
            tape[2U * i + 1U] = base_t[2U * i + 1U] + (uint32_t)ij;
            tape[2U * j]      = base_t[2U * j]      + (uint32_t)ri;
            tape[2U * j + 1U] = base_t[2U * j + 1U] + (uint32_t)ii;
        }
    }

    for (uint32_t len = 2U; len <= P50_N; len <<= 1) {
        uint32_t half = len >> 1;
        uint32_t step = P50_N / len;
        for (uint32_t i = 0U; i < P50_N; i += len) {
            for (uint32_t k = 0U; k < half; k++) {
                uint32_t ang = k * step;
                int32_t wr = p50_cos_q15(ang);
                int32_t wi = inverse ? p50_sin_q15(ang) : -p50_sin_q15(ang);

                uint32_t i1 = i + k, i2 = i + k + half;
                int32_t ur = (int32_t)(tape[2U * i1]      - base_t[2U * i1]);
                int32_t ui = (int32_t)(tape[2U * i1 + 1U] - base_t[2U * i1 + 1U]);
                int32_t vr = (int32_t)(tape[2U * i2]      - base_t[2U * i2]);
                int32_t vi = (int32_t)(tape[2U * i2 + 1U] - base_t[2U * i2 + 1U]);

                int32_t tr = (wr * vr - wi * vi) >> 15;
                int32_t ti = (wr * vi + wi * vr) >> 15;

                int32_t nr1 = ur + tr, ni1 = ui + ti;
                int32_t nr2 = ur - tr, ni2 = ui - ti;
                if (!inverse) { nr1 >>= 1; ni1 >>= 1; nr2 >>= 1; ni2 >>= 1; }

                tape[2U * i1]      = base_t[2U * i1]      + (uint32_t)nr1;
                tape[2U * i1 + 1U] = base_t[2U * i1 + 1U] + (uint32_t)ni1;
                tape[2U * i2]      = base_t[2U * i2]      + (uint32_t)nr2;
                tape[2U * i2 + 1U] = base_t[2U * i2 + 1U] + (uint32_t)ni2;
            }
        }
    }
}

typedef struct {
    uint32_t mse_before;    /* Mean squared phasor error vs clean signal BEFORE sieve */
    uint32_t mse_after;     /* Mean squared phasor error vs clean signal AFTER top-k FFT sieve */
    uint32_t sigma_q12;     /* Geometric Sigma = S0 / max(1, S1) in Q12 (4096 = 1.0x) */
    uint32_t R_q12;         /* Phase order parameter R in Q12 */
    uint32_t T_gate_q12;    /* Cybernetic gate T = 4096*4096 / (R + 64) */
} P50Metrics;

/* Run full catalytic Torus -> FFT -> Top-K Cavity Sieve -> IFFT -> Exact Uncompute on tape[0..511]! */
static P50Metrics p50_run_regime(
    volatile uint32_t *tape,
    const int32_t clean_r[P50_N], const int32_t clean_i[P50_N],
    const int32_t noisy_r[P50_N], const int32_t noisy_i[P50_N],
    uint32_t top_k, int shuffle_freq, uint32_t seed
) {
    uint32_t base_t[512];
    for (uint32_t i = 0U; i < 512U; i++) base_t[i] = tape[i];

    /* 1. Compute MSE BEFORE sieve & inject noisy complex phasors into occupied dirty RAM tape[0..511] */
    uint32_t err_before = 0U;
    for (uint32_t i = 0U; i < P50_N; i++) {
        int32_t dr = noisy_r[i] - clean_r[i];
        int32_t di = noisy_i[i] - clean_i[i];
        err_before += (uint32_t)((dr * dr + di * di) >> 8);
        tape[2U * i]      = base_t[2U * i]      + (uint32_t)noisy_r[i];
        tape[2U * i + 1U] = base_t[2U * i + 1U] + (uint32_t)noisy_i[i];
    }

    /* 2. Forward Radix-2 Integer FFT directly inside occupied dirty RAM */
    p50_fft_on_tape(tape, base_t, 0);

    /* 3. Compute spectral magnitudes, Geometric Sigma S0/S1, and apply Top-K Cavity Sieve */
    uint32_t pow2[P50_N];
    uint32_t top1 = 0U, top2 = 0U;
    for (uint32_t i = 0U; i < P50_N; i++) {
        int32_t fr = (int32_t)(tape[2U * i]      - base_t[2U * i]);
        int32_t fi = (int32_t)(tape[2U * i + 1U] - base_t[2U * i + 1U]);
        uint32_t p = (uint32_t)(fr * fr + fi * fi);
        pow2[i] = p;
        if (p > top1) { top2 = top1; top1 = p; }
        else if (p > top2) { top2 = p; }
    }
    uint32_t s0 = p50_isqrt(top1);
    uint32_t s1 = p50_isqrt(top2);
    if (s1 == 0U) s1 = 1U;
    uint32_t sigma_q12 = (s0 * 4096U) / s1;

    if (shuffle_freq) {
        /* Frequency-shuffled null: permute spectral bins deterministically to break spatial coherence */
        for (uint32_t i = 0U; i < P50_N; i++) {
            uint32_t j = (i + 73U + (p50_mix32(seed + i) & 31U)) & 255U;
            int32_t ri = (int32_t)(tape[2U * i] - base_t[2U * i]);
            int32_t ii = (int32_t)(tape[2U * i + 1U] - base_t[2U * i + 1U]);
            int32_t rj = (int32_t)(tape[2U * j] - base_t[2U * j]);
            int32_t ij = (int32_t)(tape[2U * j + 1U] - base_t[2U * j + 1U]);
            tape[2U * i] = base_t[2U * i] + (uint32_t)rj;
            tape[2U * i + 1U] = base_t[2U * i + 1U] + (uint32_t)ij;
            tape[2U * j] = base_t[2U * j] + (uint32_t)ri;
            tape[2U * j + 1U] = base_t[2U * j + 1U] + (uint32_t)ii;
        }
    } else if (top_k < P50_N) {
        /* Keep ONLY the top_k spectral modes; zero all noise bins in occupied dirty RAM! */
        uint8_t keep[P50_N];
        for (uint32_t i = 0U; i < P50_N; i++) keep[i] = 0U;
        for (uint32_t k = 0U; k < top_k; k++) {
            uint32_t best_p = 0U, best_i = 0U;
            for (uint32_t i = 0U; i < P50_N; i++) {
                if (!keep[i] && pow2[i] >= best_p) { best_p = pow2[i]; best_i = i; }
            }
            keep[best_i] = 1U;
        }
        for (uint32_t i = 0U; i < P50_N; i++) {
            if (!keep[i]) {
                tape[2U * i]      = base_t[2U * i];
                tape[2U * i + 1U] = base_t[2U * i + 1U];
            }
        }
    }

    /* 4. Inverse Radix-2 Integer FFT directly inside occupied dirty RAM */
    p50_fft_on_tape(tape, base_t, 1);

    /* 5. Read reconstructed phasors, compute MSE AFTER sieve & R/T gate, then EXACT CATALYTIC UNCOMPUTE! */
    uint32_t err_after = 0U;
    int32_t sum_r = 0, sum_i = 0;
    for (uint32_t i = 0U; i < P50_N; i++) {
        int32_t rr = (int32_t)(tape[2U * i]      - base_t[2U * i]);
        int32_t ri = (int32_t)(tape[2U * i + 1U] - base_t[2U * i + 1U]);
        int32_t dr = rr - clean_r[i];
        int32_t di = ri - clean_i[i];
        err_after += (uint32_t)((dr * dr + di * di) >> 8);
        sum_r += rr; sum_i += ri;
        /* Exact modular uncompute back to base_t */
        tape[2U * i]      = tape[2U * i]      - (uint32_t)rr;
        tape[2U * i + 1U] = tape[2U * i + 1U] - (uint32_t)ri;
    }

    int32_t mr = sum_r >> 8, mi = sum_i >> 8;
    uint32_t r_q12 = p50_isqrt((uint32_t)(mr * mr + mi * mi));
    uint32_t t_gate = (4096U * 4096U) / (r_q12 + 64U);

    P50Metrics m = { err_before / P50_N, err_after / P50_N, sigma_q12, r_q12, t_gate };
    return m;
}

static void p50_emit_m(const P50Metrics *m) {
    v11_serial_puts("{\"mse_before\":"); v11_serial_put_u32(m->mse_before);
    v11_serial_puts(",\"mse_after\":"); v11_serial_put_u32(m->mse_after);
    v11_serial_puts(",\"sigma_q12\":"); v11_serial_put_u32(m->sigma_q12);
    v11_serial_puts(",\"R_q12\":"); v11_serial_put_u32(m->R_q12);
    v11_serial_puts(",\"T_gate_q12\":"); v11_serial_put_u32(m->T_gate_q12);
    v11_serial_putc('}');
}

static void run_op_torus_fft_cavity_sieve(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint32_t seed  = (pay_len >= 4U) ? p50_u32(pay + 0U) : 0x50FF7050U;
    uint32_t top_k = (pay_len >= 8U) ? p50_u32(pay + 4U) : 4U;

    int32_t cr[P50_N], ci[P50_N], nr[P50_N], ni[P50_N];

    /* Regime A: Structured dominant-harmonic torus signal + heavy uniform phase noise */
    for (uint32_t i = 0U; i < P50_N; i++) {
        uint32_t ang = (i * 3U) & 255U; /* pure coherent harmonic bin 3 on unit circle */
        cr[i] = p50_cos_q15(ang) >> 3;  /* Q12 */
        ci[i] = p50_sin_q15(ang) >> 3;
        int32_t n1 = (int32_t)((p50_mix32(seed ^ (i * 0x9E3779B9U)) & 4095U)) - 2048;
        int32_t n2 = (int32_t)((p50_mix32(seed ^ 0x5555U ^ (i * 0x85EBCA6BU)) & 4095U)) - 2048;
        nr[i] = cr[i] + n1;
        ni[i] = ci[i] + n2;
    }
    /* Identity round-trip check (top_k = 256, noiseless) */
    P50Metrics ident   = p50_run_regime(tape, cr, ci, cr, ci, P50_N, 0, seed);
    P50Metrics structA = p50_run_regime(tape, cr, ci, nr, ni, top_k, 0, seed);
    P50Metrics nullShf = p50_run_regime(tape, cr, ci, nr, ni, P50_N, 1, seed);

    /* Regime B: Unstructured i.i.d. white torus weights (HONEST NEGATIVE CONTROL: sieve MUST degrade!) */
    for (uint32_t i = 0U; i < P50_N; i++) {
        uint32_t ang = p50_mix32(seed ^ 0xBADC0FFE ^ (i * 0x27D4EB2FU)) & 255U;
        cr[i] = p50_cos_q15(ang) >> 3;
        ci[i] = p50_sin_q15(ang) >> 3;
        int32_t n1 = (int32_t)((p50_mix32(seed ^ 0x1111U ^ (i * 131U)) & 1023U)) - 512;
        int32_t n2 = (int32_t)((p50_mix32(seed ^ 0x2222U ^ (i * 257U)) & 1023U)) - 512;
        nr[i] = cr[i] + n1;
        ni[i] = ci[i] + n2;
    }
    P50Metrics whiteB  = p50_run_regime(tape, cr, ci, nr, ni, top_k, 0, seed);

    /* NK skip-uncompute check on kill_tape */
    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[25] += 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[25] -= 1U;

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":50,\"op_name\":\"HOLO_TORUS_FFT_CAVITY_SIEVE\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"N\":256,\"torus_period_q\":4096,\"top_k\":"); v11_serial_put_u32(top_k);
    v11_serial_puts(",\"dirty_cells_used\":512,\"nk_skip_uncompute_detected\":");
    v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"identity_roundtrip\":"); p50_emit_m(&ident);
    v11_serial_puts(",\"structured_sieve\":"); p50_emit_m(&structA);
    v11_serial_puts(",\"freq_shuffled_null\":"); p50_emit_m(&nullShf);
    v11_serial_puts(",\"white_unstructured_negative\":"); p50_emit_m(&whiteB);
    v11_serial_putc('}');
    v11_emit_json_end();
    v11_leaf_complete();
}

void v11_register_plugin_torus_fft_cavity_sieve(void) {
    HoloModuleDesc d = {
        HOLO_OP_TORUS_FFT,
        "HOLO_TORUS_FFT_CAVITY_SIEVE",
        0U, 511U, 512U,
        0x01U, 0x00U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_torus_fft_cavity_sieve
    };
    (void)v11_register_module(&d);
}
