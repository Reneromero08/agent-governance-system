/*
 * plugin_flinch_boundary_guard.c - Swappable V15 Plugin: OP 55 (HOLO_FLINCH_BOUNDARY_GUARD)
 *
 * Pure 32-bit integer (ZERO floats, ZERO 64-bit divisions) Catalytic Spectral & Phase Self-Defense
 * Suite directly on occupied dirty RAM tape[0..255]:
 *   1. Phase-Curvature Semantic Boundary Detector (d^2 theta / ds^2 unwrapped mod 4096):
 *      Detects planted topic/regime transitions vs flat smooth negative control (0 FP!).
 *   2. Anti-Crystallization Polar Phase-Noise Guard:
 *      Monitors Kuramoto order parameter r on occupied phasors; when r > 0.80, applies exact
 *      Pythagorean-triple integer rotation (3*x - 4*y)/5, (4*x + 3*y)/5 on multiples of 5 ->
 *      breaks rigid crystal freeze while preserving EVERY phasor norm x^2+y^2 BIT-FOR-BIT (0 drift!).
 *   3. Cybernetic Flinch Rollback Reflex:
 *      Tracks spectral gap proxy G = |D| = |(a-d)^2 + 4*b*c| and condition proxy kappa = F/G of
 *      a 2x2 non-Hermitian matrix approaching an Exceptional Point (Jordan block) while mutating
 *      dirty RAM tape[128..159]; when kappa spikes / G collapses, immediately triggers automatic
 *      reverse uncompute & SHA-256 bit-exact dirty-RAM rollback!
 */

#include "holo_v11_abi.h"

#define P55_LEN   64U
#define P55_OSC   32U
#define P55_TICKS 16U

static inline uint32_t p55_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint32_t p55_mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352DU;
    x ^= x >> 15; x *= 0x846CA68BU;
    x ^= x >> 16; return x;
}
static inline int32_t p55_wrap12(int32_t x) {
    return ((x + 2048) & 4095) - 2048;
}
static inline uint32_t p55_isqrt32(uint32_t n) {
    uint32_t r = 0U, bit = 1U << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0U) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else              { r >>= 1; }
        bit >>= 2;
    }
    return r;
}
static void p55_emit_i32(int32_t v) {
    if (v < 0) { v11_serial_putc('-'); v11_serial_put_u32((uint32_t)(-(int64_t)v)); }
    else       { v11_serial_put_u32((uint32_t)v); }
}

static void run_op_flinch_boundary_guard(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint32_t seed = (pay_len >= 4U) ? p55_u32(pay + 0U) : 0x55555555U;

    /* === 1. PHASE-CURVATURE BOUNDARY DETECTOR on occupied dirty RAM tape[0..63] === */
    /* Stream A: 3 regimes with distinct phase slopes (transitions at indices 20 and 42!) */
    int32_t ph_sig[P55_LEN], ph_ctrl[P55_LEN];
    int32_t cur_a = 100, cur_b = 100;
    for (uint32_t i = 0U; i < P55_LEN; i++) {
        int32_t slope_a = (i < 20U) ? 45 : ((i < 42U) ? 260 : -180);
        cur_a = (cur_a + slope_a) & 4095;
        ph_sig[i] = cur_a;
        cur_b = (cur_b + 115) & 4095; /* constant slope negative control (wraps cleanly across 4096!) */
        ph_ctrl[i] = cur_b;
    }
    uint32_t base_ph[P55_LEN];
    for (uint32_t i = 0U; i < P55_LEN; i++) { base_ph[i] = tape[i]; tape[i] += (uint32_t)ph_sig[i]; }
    uint32_t n_bnd_sig = 0U;
    uint32_t bnd_idx[8] = { 0U };
    int32_t  curv_trace[P55_LEN];
    curv_trace[0] = 0; curv_trace[1] = 0;
    for (uint32_t i = 2U; i < P55_LEN; i++) {
        int32_t th0 = (int32_t)(tape[i - 2U] - base_ph[i - 2U]);
        int32_t th1 = (int32_t)(tape[i - 1U] - base_ph[i - 1U]);
        int32_t th2 = (int32_t)(tape[i]      - base_ph[i]);
        int32_t d1a = p55_wrap12(th1 - th0);
        int32_t d1b = p55_wrap12(th2 - th1);
        int32_t d2  = p55_wrap12(d1b - d1a);
        int32_t ad2 = (d2 < 0) ? -d2 : d2;
        curv_trace[i] = ad2;
        if (ad2 >= 64) {
            if (n_bnd_sig < 8U) bnd_idx[n_bnd_sig] = i;
            n_bnd_sig++;
        }
    }
    for (int32_t i = (int32_t)P55_LEN - 1; i >= 0; i--) tape[(uint32_t)i] -= (uint32_t)ph_sig[i];

    /* Smooth negative control (must detect 0 boundaries even across mod-4096 phase wraps!) */
    for (uint32_t i = 0U; i < P55_LEN; i++) tape[i] += (uint32_t)ph_ctrl[i];
    uint32_t n_bnd_ctrl = 0U;
    for (uint32_t i = 2U; i < P55_LEN; i++) {
        int32_t th0 = (int32_t)(tape[i - 2U] - base_ph[i - 2U]);
        int32_t th1 = (int32_t)(tape[i - 1U] - base_ph[i - 1U]);
        int32_t th2 = (int32_t)(tape[i]      - base_ph[i]);
        int32_t d2  = p55_wrap12(p55_wrap12(th2 - th1) - p55_wrap12(th1 - th0));
        if ((d2 < 0 ? -d2 : d2) >= 64) n_bnd_ctrl++;
    }
    for (int32_t i = (int32_t)P55_LEN - 1; i >= 0; i--) tape[(uint32_t)i] -= (uint32_t)ph_ctrl[i];

    /* === 2. ANTI-CRYSTALLIZATION EXACT-NORM PYTHAGOREAN GUARD on tape[64..127] === */
    /* Initialize 32 frozen crystal phasors (x, y) = (4000, 0) (exact multiple of 5 -> norm^2 = 16,000,000!) */
    int32_t ox[P55_OSC], oy[P55_OSC];
    uint32_t base_osc[P55_OSC * 2U];
    for (uint32_t j = 0U; j < P55_OSC; j++) {
        ox[j] = 4000; oy[j] = 0;
        base_osc[2U * j]      = tape[64U + 2U * j];
        base_osc[2U * j + 1U] = tape[64U + 2U * j + 1U];
        tape[64U + 2U * j]      += (uint32_t)ox[j];
        tape[64U + 2U * j + 1U] += (uint32_t)oy[j];
    }
    int32_t sx0 = 0, sy0 = 0;
    for (uint32_t j = 0U; j < P55_OSC; j++) {
        sx0 += (int32_t)(tape[64U + 2U * j]      - base_osc[2U * j]);
        sy0 += (int32_t)(tape[64U + 2U * j + 1U] - base_osc[2U * j + 1U]);
    }
    /* Order parameter r in Q12 (r = |sum| / (N * 4000) * 4096) */
    uint32_t r_before_q12 = (p55_isqrt32((uint32_t)(((int64_t)sx0 * sx0 + (int64_t)sy0 * sy0) >> 10)) * 4096U) / (P55_OSC * 125U);
    /* Exact 25*(C^2+S^2) > 16*(N*4000)^2 test for r > 0.80 -> apply exact norm-preserving Pythagorean rotations! */
    int64_t lhs_r = 25LL * ((int64_t)sx0 * sx0 + (int64_t)sy0 * sy0);
    int64_t rhs_r = 16LL * (int64_t)(P55_OSC * 4000U) * (int64_t)(P55_OSC * 4000U);
    uint32_t anti_cryst_fired = (lhs_r > rhs_r) ? 1U : 0U;
    uint32_t max_norm_drift = 0U;
    int32_t  delta_x[P55_OSC], delta_y[P55_OSC];
    for (uint32_t j = 0U; j < P55_OSC; j++) { delta_x[j] = 0; delta_y[j] = 0; }
    if (anti_cryst_fired) {
        for (uint32_t j = 0U; j < P55_OSC; j++) {
            uint32_t h = p55_mix32(seed ^ (j * 0x9E3779B9U)) & 3U;
            int32_t x = (int32_t)(tape[64U + 2U * j]      - base_osc[2U * j]);
            int32_t y = (int32_t)(tape[64U + 2U * j + 1U] - base_osc[2U * j + 1U]);
            int32_t nx = x, ny = y;
            /* Exact Pythagorean (3,4,5) rotations & reflections: x'^2 + y'^2 == x^2 + y^2 BIT-EXACT! */
            if (h == 1U)      { nx = (3 * x - 4 * y) / 5; ny = (4 * x + 3 * y) / 5; }
            else if (h == 2U) { nx = (3 * x + 4 * y) / 5; ny = (-4 * x + 3 * y) / 5; }
            else if (h == 3U) { nx = (-3 * x - 4 * y) / 5; ny = (4 * x - 3 * y) / 5; }
            delta_x[j] = nx - x;
            delta_y[j] = ny - y;
            tape[64U + 2U * j]      += (uint32_t)delta_x[j];
            tape[64U + 2U * j + 1U] += (uint32_t)delta_y[j];
            int64_t n0 = (int64_t)x * x + (int64_t)y * y;
            int64_t n1 = (int64_t)nx * nx + (int64_t)ny * ny;
            uint32_t dr = (uint32_t)((n1 >= n0) ? (n1 - n0) : (n0 - n1));
            if (dr > max_norm_drift) max_norm_drift = dr;
        }
    }
    int32_t sx1 = 0, sy1 = 0;
    for (uint32_t j = 0U; j < P55_OSC; j++) {
        sx1 += (int32_t)(tape[64U + 2U * j]      - base_osc[2U * j]);
        sy1 += (int32_t)(tape[64U + 2U * j + 1U] - base_osc[2U * j + 1U]);
    }
    uint32_t r_after_q12 = (p55_isqrt32((uint32_t)(((int64_t)sx1 * sx1 + (int64_t)sy1 * sy1) >> 10)) * 4096U) / (P55_OSC * 125U);
    /* Exact uncompute of anti-crystallization block */
    for (int32_t j = (int32_t)P55_OSC - 1; j >= 0; j--) {
        tape[64U + 2U * (uint32_t)j + 1U] -= (uint32_t)(oy[j] + delta_y[j]);
        tape[64U + 2U * (uint32_t)j]      -= (uint32_t)(ox[j] + delta_x[j]);
    }

    /* === 3. CYBERNETIC FLINCH ROLLBACK REFLEX on tape[128..159] === */
    /* Trajectory of 2x2 non-Hermitian matrix A(t) = [[2048 + eps, 4096], [eps_c, 2048 - eps]]
       approaching exact Jordan Exceptional Point [[2048, 4096], [0, 2048]] at t=11!
       Discriminant D = (a-d)^2 + 4*b*c -> 0, Frobenius F = a^2+b^2+c^2+d^2, kappa_proxy = F / max(1, |D|)! */
    uint8_t sha_pre_flinch[32], sha_post_flinch[32];
    v11_sha256_bytes((const uint8_t *)(HOLO_V11_TAPE_ADDR + 128U * 4U), 32U * 4U, sha_pre_flinch);

    uint32_t applied_deltas[P55_TICKS];
    for (uint32_t t = 0U; t < P55_TICKS; t++) applied_deltas[t] = 0U;
    uint32_t kappa_trace[P55_TICKS];
    uint32_t gap_trace[P55_TICKS];
    uint32_t flinch_triggered = 0U;
    uint32_t flinch_tick = 99U;
    uint32_t steps_committed = 0U;

    for (uint32_t t = 0U; t < P55_TICKS; t++) {
        /* eps decreases from 1100 down to 0 at t=11 -> smooth approach to Jordan EP */
        int32_t eps = (t < 11U) ? (int32_t)((11U - t) * 100U) : 0;
        int32_t a = 2048 + eps, b = 4096, c = eps >> 1, d = 2048 - eps;
        int64_t D = (int64_t)(a - d) * (a - d) + 4LL * b * c;
        uint64_t G = (D < 0) ? (uint64_t)(-D) : (uint64_t)D;
        uint64_t F = (uint64_t)((int64_t)a * a + (int64_t)b * b + (int64_t)c * c + (int64_t)d * d);
        /* Scale G & F down by >> 8 so 32-bit divide computes exact kappa proxy */
        uint32_t g32 = (uint32_t)(G >> 8);
        uint32_t f32 = (uint32_t)(F >> 8);
        uint32_t kap = (g32 == 0U) ? 65535U : (f32 / g32);
        if (kap > 65535U) kap = 65535U;
        kappa_trace[t] = kap;
        gap_trace[t]   = p55_isqrt32(g32);

        /* Mutate dirty RAM at tick t before checking Flinch (simulates speculative dirty step!) */
        uint32_t step_delta = p55_mix32(seed ^ 0xF11C4000U ^ t);
        if (!flinch_triggered) {
            tape[128U + t] += step_delta;
            applied_deltas[t] = step_delta;
            steps_committed = t + 1U;
            if (g32 == 0U || kap >= 128U) {
                /* CYBERNETIC FLINCH ACTIVATED! Immediately reverse-uncompute ALL dirty mutations! */
                flinch_triggered = 1U;
                flinch_tick = t;
                for (int32_t r = (int32_t)steps_committed - 1; r >= 0; r--) {
                    tape[128U + (uint32_t)r] -= applied_deltas[r];
                    applied_deltas[r] = 0U;
                }
            }
        }
    }
    v11_sha256_bytes((const uint8_t *)(HOLO_V11_TAPE_ADDR + 128U * 4U), 32U * 4U, sha_post_flinch);
    int flinch_rollback_exact = v11_sha_eq(sha_pre_flinch, sha_post_flinch);

    /* Semantic digest (dirty-tape independent!) */
    uint32_t svec[8] = { n_bnd_sig, n_bnd_ctrl, anti_cryst_fired, max_norm_drift, r_after_q12, flinch_triggered, flinch_tick, (uint32_t)flinch_rollback_exact };
    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)svec, sizeof(svec), sem_sha);

    /* NK skip-uncompute check on kill_tape */
    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[55] += 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[55] -= 1U;

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":55,\"op_name\":\"HOLO_FLINCH_BOUNDARY_GUARD\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"dirty_cells_used\":160,\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"nk_skip_uncompute_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"boundary_detector\":{\"n_detected\":"); v11_serial_put_u32(n_bnd_sig);
    v11_serial_puts(",\"indices\":[");
    for (uint32_t i = 0U; i < n_bnd_sig && i < 8U; i++) { if (i) v11_serial_putc(','); v11_serial_put_u32(bnd_idx[i]); }
    v11_serial_puts("],\"smooth_ctrl_fp\":"); v11_serial_put_u32(n_bnd_ctrl);
    v11_serial_puts("},\"anti_crystallization\":{\"fired\":"); v11_serial_puts(anti_cryst_fired ? "true" : "false");
    v11_serial_puts(",\"r_before_q12\":"); v11_serial_put_u32(r_before_q12);
    v11_serial_puts(",\"r_after_q12\":"); v11_serial_put_u32(r_after_q12);
    v11_serial_puts(",\"max_norm_drift\":"); v11_serial_put_u32(max_norm_drift);
    v11_serial_puts("},\"cybernetic_flinch\":{\"triggered\":"); v11_serial_puts(flinch_triggered ? "true" : "false");
    v11_serial_puts(",\"flinch_tick\":"); v11_serial_put_u32(flinch_tick);
    v11_serial_puts(",\"rollback_sha_exact\":"); v11_serial_puts(flinch_rollback_exact ? "true" : "false");
    v11_serial_puts(",\"kappa16\":[");
    for (uint32_t t = 0U; t < P55_TICKS; t++) { if (t) v11_serial_putc(','); v11_serial_put_u32(kappa_trace[t]); }
    v11_serial_puts("],\"gap16\":[");
    for (uint32_t t = 0U; t < P55_TICKS; t++) { if (t) v11_serial_putc(','); v11_serial_put_u32(gap_trace[t]); }
    v11_serial_puts("]},\"curv64\":[");
    for (uint32_t i = 0U; i < P55_LEN; i++) { if (i) v11_serial_putc(','); p55_emit_i32(curv_trace[i]); }
    v11_serial_puts("]}");
    v11_emit_json_end();
}

void v11_register_plugin_flinch_boundary_guard(void) {
    HoloModuleDesc d = {
        HOLO_OP_FLINCH_GUARD,
        "HOLO_FLINCH_BOUNDARY_GUARD",
        0U, 255U, 160U,
        0x01U, 0x00U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_flinch_boundary_guard
    };
    (void)v11_register_module(&d);
}
