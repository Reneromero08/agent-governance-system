/*
 * plugin_codebook_head2head.c - Swappable V14 Plugin: OP 52 (HOLO_CODEBOOK_HEAD2HEAD)
 *
 * Bare-metal quantized head-to-head audit directly testing Hyperdimensional Computing.md lines 30-54
 * and Learn.md Priority 4 lines 228-243 at EQUAL storage budget (M = 16 atoms x D = 64 Q12 coords):
 *   Receives 4 packed Q12 candidate codebooks from host Python:
 *     Arm 0: Real SVD SVh / trained weight rows (from real PyTorch EIGEN_BUDDY / neural training!)
 *     Arm 1: QR-orthonormalized SVh basis
 *     Arm 2: True random bipolar Kanerva hypervectors (normalized to Q12 unit norm)
 *     Arm 3: Unrelated / mismatched negative-control codebook
 *
 * For EVERY arm, directly on occupied dirty RAM tape[0..63] via exact Z/2^32Z modular cancellation:
 *   1. Exact integer Gram matrix off-diagonal max |G_ij| and RMS |G_ij| (in Q12: 4096 = 1.0)
 *   2. Exact catalytic bundle retrieval accuracy (0% & 25% corruption) of all 16 planted signs
 *   3. Exact catalytic key->filler binding & recovery (testing Counterargument #1 & #2 honestly!)
 *   4. 100% SHA-256 bit-exact dirty-RAM restoration!
 */

#include "holo_v11_abi.h"

#define P52_ARMS   4U
#define P52_M      16U
#define P52_D      64U

static inline uint32_t p52_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline int16_t p52_i16(const uint8_t *p) {
    return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static inline uint32_t p52_mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352DU;
    x ^= x >> 15; x *= 0x846CA68BU;
    x ^= x >> 16; return x;
}
static inline uint32_t p52_isqrt(uint32_t n) {
    uint32_t r = 0U, bit = 1U << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0U) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else              { r >>= 1; }
        bit >>= 2;
    }
    return r;
}

typedef struct {
    uint32_t gram_max_q12;
    uint32_t gram_rms_q12;
    uint32_t ret_0pct_ok;
    uint32_t ret_25pct_ok;
    uint32_t bind_recover_ok;
} P52ArmRes;

static P52ArmRes p52_eval_arm(
    volatile uint32_t *tape,
    const int16_t atoms[P52_M][P52_D],
    const int16_t query_atoms[P52_M][P52_D], /* same as atoms for Arms 0..2; unrelated for Arm 3! */
    uint32_t sign_bits, uint32_t seed
) {
    /* 1. Exact integer Gram off-diagonal max & RMS in Q12 (atoms are unit-norm Q12 -> dot >> 12 is Q12!) */
    uint32_t g_max = 0U;
    uint32_t g_sq_sum = 0U;
    uint32_t g_pairs = 0U;
    for (uint32_t i = 0U; i < P52_M; i++) {
        for (uint32_t j = i + 1U; j < P52_M; j++) {
            int32_t dot = 0;
            for (uint32_t d = 0U; d < P52_D; d++) dot += (int32_t)atoms[i][d] * (int32_t)atoms[j][d];
            int32_t g = dot >> 12;
            uint32_t ag = (uint32_t)(g < 0 ? -g : g);
            if (ag > g_max) g_max = ag;
            g_sq_sum += (ag * ag) >> 4;
            g_pairs++;
        }
    }
    uint32_t g_rms = p52_isqrt((g_sq_sum / g_pairs) << 4);

    /* 2. Catalytic bundle retrieval on occupied dirty RAM tape[0..63] under 0% & 25% damage */
    uint32_t ret_ok[2] = { 0U, 0U };
    for (uint32_t pass = 0U; pass < 2U; pass++) {
        int32_t bun[P52_D];
        for (uint32_t d = 0U; d < P52_D; d++) bun[d] = 0;
        for (uint32_t m = 0U; m < P52_M; m++) {
            int32_t s = ((sign_bits >> m) & 1U) ? 1 : -1;
            for (uint32_t d = 0U; d < P52_D; d++) bun[d] += s * (int32_t)atoms[m][d];
        }
        if (pass == 1U) {
            for (uint32_t d = 0U; d < P52_D; d++) {
                if ((p52_mix32(seed ^ 0xDA4A6E52U ^ (d * 0x9E3779B9U)) % 100U) < 25U) bun[d] = 0;
            }
        }
        uint32_t base_t[P52_D];
        for (uint32_t d = 0U; d < P52_D; d++) {
            base_t[d] = tape[d];
            tape[d] = tape[d] + (uint32_t)bun[d];
        }
        for (uint32_t m = 0U; m < P52_M; m++) {
            uint32_t y0 = 0U, y1 = 0U;
            for (uint32_t d = 0U; d < P52_D; d++) {
                uint32_t kw = (uint32_t)(int32_t)query_atoms[m][d];
                y0 += kw * base_t[d];
                y1 += kw * tape[d];
            }
            int32_t sc = (int32_t)(y1 - y0);
            int32_t pred = (sc > 0) ? 1 : -1;
            int32_t truth = ((sign_bits >> m) & 1U) ? 1 : -1;
            if (pred == truth) ret_ok[pass]++;
        }
        for (int32_t d = (int32_t)P52_D - 1; d >= 0; d--) tape[(uint32_t)d] = tape[(uint32_t)d] - (uint32_t)bun[(uint32_t)d];
    }

    /* 3. Held-out Key->Filler coordinatewise binding & nearest-neighbor recovery (8 pairs bundled!) */
    int32_t bind_bun[P52_D];
    for (uint32_t d = 0U; d < P52_D; d++) bind_bun[d] = 0;
    for (uint32_t p = 0U; p < 8U; p++) {
        /* Bind key atom[p] with filler atom[8 + ((p * 3 + 1) & 7)] via scaled coordinatewise product */
        uint32_t f_idx = 8U + ((p * 3U + 1U) & 7U);
        for (uint32_t d = 0U; d < P52_D; d++) {
            bind_bun[d] += ((int32_t)atoms[p][d] * (int32_t)atoms[f_idx][d]) >> 6;
        }
    }
    uint32_t base_t[P52_D];
    for (uint32_t d = 0U; d < P52_D; d++) { base_t[d] = tape[d]; tape[d] = tape[d] + (uint32_t)bind_bun[d]; }
    uint32_t bind_ok = 0U;
    for (uint32_t p = 0U; p < 8U; p++) {
        uint32_t exp_f = 8U + ((p * 3U + 1U) & 7U);
        int32_t best_sc = -2000000000;
        uint32_t best_f = 8U;
        for (uint32_t cand = 8U; cand < 16U; cand++) {
            uint32_t y0 = 0U, y1 = 0U;
            for (uint32_t d = 0U; d < P52_D; d++) {
                int32_t kq = ((int32_t)query_atoms[p][d] * (int32_t)query_atoms[cand][d]) >> 8;
                y0 += (uint32_t)kq * base_t[d];
                y1 += (uint32_t)kq * tape[d];
            }
            int32_t sc = (int32_t)(y1 - y0);
            if (sc > best_sc) { best_sc = sc; best_f = cand; }
        }
        if (best_f == exp_f) bind_ok++;
    }
    for (int32_t d = (int32_t)P52_D - 1; d >= 0; d--) tape[(uint32_t)d] = tape[(uint32_t)d] - (uint32_t)bind_bun[(uint32_t)d];

    P52ArmRes r = { g_max, g_rms, ret_ok[0], ret_ok[1], bind_ok };
    return r;
}

static int16_t g_p52_cb[P52_ARMS][P52_M][P52_D];

static void run_op_codebook_head2head(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    /* Header (8B): sign_bits(4), seed(4), followed by 4 * 16 * 64 * int16_t (8192 bytes) */
    uint32_t sign_bits = (pay_len >= 8U) ? p52_u32(pay + 0U) : 0xA55AU;
    uint32_t seed      = (pay_len >= 8U) ? p52_u32(pay + 4U) : 0x52525252U;
    uint32_t need = 8U + P52_ARMS * P52_M * P52_D * 2U;
    if (pay_len >= need) {
        uint32_t off = 8U;
        for (uint32_t a = 0U; a < P52_ARMS; a++) {
            for (uint32_t m = 0U; m < P52_M; m++) {
                for (uint32_t d = 0U; d < P52_D; d++) {
                    g_p52_cb[a][m][d] = p52_i16(pay + off);
                    off += 2U;
                }
            }
        }
    }

    /* Arms 0,1,2 query with own codebook; Arm 3 (negative control) bundles Arm 2 but queries with unrelated Arm 3! */
    P52ArmRes res[P52_ARMS];
    res[0] = p52_eval_arm(tape, g_p52_cb[0], g_p52_cb[0], sign_bits, seed);
    res[1] = p52_eval_arm(tape, g_p52_cb[1], g_p52_cb[1], sign_bits, seed);
    res[2] = p52_eval_arm(tape, g_p52_cb[2], g_p52_cb[2], sign_bits, seed);
    res[3] = p52_eval_arm(tape, g_p52_cb[2], g_p52_cb[3], sign_bits, seed);

    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[41] += 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[41] -= 1U;

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    const char *names[4] = { "real_svd_svh_raw", "qr_orthonormal_svh", "kanerva_random_bipolar", "unrelated_negative_ctrl" };
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":52,\"op_name\":\"HOLO_CODEBOOK_HEAD2HEAD\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"M\":16,\"D\":64,\"dirty_cells_used\":64,\"nk_skip_uncompute_detected\":");
    v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"arms\":[");
    for (uint32_t a = 0U; a < P52_ARMS; a++) {
        if (a) v11_serial_putc(',');
        v11_serial_puts("{\"name\":\""); v11_serial_puts(names[a]);
        v11_serial_puts("\",\"gram_max_q12\":"); v11_serial_put_u32(res[a].gram_max_q12);
        v11_serial_puts(",\"gram_rms_q12\":"); v11_serial_put_u32(res[a].gram_rms_q12);
        v11_serial_puts(",\"ret_0pct\":"); v11_serial_put_u32(res[a].ret_0pct_ok);
        v11_serial_puts(",\"ret_25pct\":"); v11_serial_put_u32(res[a].ret_25pct_ok);
        v11_serial_puts(",\"bind_8\":"); v11_serial_put_u32(res[a].bind_recover_ok);
        v11_serial_putc('}');
    }
    v11_serial_puts("]}");
    v11_emit_json_end();
}

void v11_register_plugin_codebook_head2head(void) {
    HoloModuleDesc d = {
        HOLO_OP_CODEBOOK_H2H,
        "HOLO_CODEBOOK_HEAD2HEAD",
        0U, 63U, 64U,
        0x01U, 0x00U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_codebook_head2head
    };
    (void)v11_register_module(&d);
}
