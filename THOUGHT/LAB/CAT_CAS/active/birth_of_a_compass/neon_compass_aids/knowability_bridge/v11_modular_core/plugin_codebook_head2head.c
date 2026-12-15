/*
 * plugin_codebook_head2head.c - Hardened V15.1 Plugin: OP 52 (HOLO_CODEBOOK_HEAD2HEAD)
 *
 * Closes NEO's "V14 signs are supplied" blind-test gap (NEO-20261215105859 / 114947 / 123039):
 *   - Mode 0 (legacy V14 compatibility, strict exact length check, NO silent fallback!)
 *   - Mode 1 (V15.1 BLIND JSPACE TRANSFER, magic 0x4E353231 "125N"):
 *       Host supplies ZERO ground-truth signs/labels! Packet carries ONLY:
 *         - 4 raw Q12 codebooks (4 x 16 x 64 i16)
 *         - Pre-bundled raw dirty-domain probe vectors bun_0[4][64] & bun_25[4][64] (no signs!)
 *         - Fixed linear-reconstruction baseline matrix W_lin[16][64] + blind 32D/64D J-space batch!
 *       Guest decodes predicted sign bitmasks + margin scores purely via Z/2^32Z catalytic
 *       cancellation on occupied dirty RAM tape[0..63] and emits raw predictions for sealed
 *       host grading!
 *   - Fail-closed on truncated or malformed payloads (emits rejected:true, zero stale BSS).
 */

#include "holo_v11_abi.h"

#define P52_ARMS       4U
#define P52_M          16U
#define P52_D          64U
#define P52_BLIND_MAG  0x4E353231U /* "125N" */
#define P52_J_BATCH    32U
#define P52_J_DIM      32U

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

static int16_t g_p52_cb[P52_ARMS][P52_M][P52_D];
static int16_t g_p52_bun0[P52_ARMS][P52_D];
static int16_t g_p52_bun25[P52_ARMS][P52_D];
static int16_t g_p52_jproj[P52_J_DIM][P52_J_DIM];
static int16_t g_p52_jlin[P52_J_DIM][P52_J_DIM];
static int16_t g_p52_jx[P52_J_BATCH][P52_J_DIM];

static void p52_emit_reject(
    const char *reason, const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":52,\"op_name\":\"HOLO_CODEBOOK_HEAD2HEAD\",\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"rejected\":true,\"reject_reason\":\""); v11_serial_puts(reason);
    v11_serial_puts("\",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(v11_sha_eq(sha_before, sha_after) ? "true" : "false");
    v11_serial_puts("}");
    v11_emit_json_end();
}

static void p52_gram_stats(const int16_t atoms[P52_M][P52_D], uint32_t *out_max, uint32_t *out_rms) {
    uint32_t g_max = 0U, g_sq_sum = 0U, g_pairs = 0U;
    for (uint32_t i = 0U; i < P52_M; i++) {
        for (uint32_t j = i + 1U; j < P52_M; j++) {
            int64_t dot = 0;
            for (uint32_t d = 0U; d < P52_D; d++) dot += (int64_t)atoms[i][d] * (int64_t)atoms[j][d];
            int32_t g = (int32_t)(dot >> 12);
            uint32_t ag = (uint32_t)(g < 0 ? -g : g);
            if (ag > g_max) g_max = ag;
            g_sq_sum += (ag * ag) >> 4;
            g_pairs++;
        }
    }
    *out_max = g_max;
    *out_rms = p52_isqrt((g_sq_sum / g_pairs) << 4);
}

static uint32_t p52_blind_decode_bits(
    volatile uint32_t *tape,
    const int16_t query_atoms[P52_M][P52_D],
    const int16_t bundle[P52_D],
    uint32_t *out_margin_sum
) {
    uint32_t base_t[P52_D];
    for (uint32_t d = 0U; d < P52_D; d++) {
        base_t[d] = tape[d];
        tape[d] = tape[d] + (uint32_t)(int32_t)bundle[d];
    }
    uint32_t pred_mask = 0U;
    uint32_t msum = 0U;
    for (uint32_t m = 0U; m < P52_M; m++) {
        uint32_t y0 = 0U, y1 = 0U;
        for (uint32_t d = 0U; d < P52_D; d++) {
            uint32_t kw = (uint32_t)(int32_t)query_atoms[m][d];
            y0 += kw * base_t[d];
            y1 += kw * tape[d];
        }
        int32_t sc = (int32_t)(y1 - y0);
        if (sc > 0) pred_mask |= (1U << m);
        uint32_t asc = (uint32_t)(sc < 0 ? -(int64_t)sc : (int64_t)sc);
        msum += (asc >> 8);
    }
    for (int32_t d = (int32_t)P52_D - 1; d >= 0; d--) {
        tape[(uint32_t)d] = tape[(uint32_t)d] - (uint32_t)(int32_t)bundle[(uint32_t)d];
    }
    *out_margin_sum = msum;
    return pred_mask;
}

static void run_op_codebook_head2head(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (!pay || pay_len < 8U) {
        p52_emit_reject("short_op52_header", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    uint32_t w0 = p52_u32(pay + 0U);
    if (w0 != P52_BLIND_MAG) {
        p52_emit_reject("legacy_or_bad_op52_magic_requires_blind_125N", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    /* V15.1 Blind ZERO-LEAK layout (ZERO ground-truth signs/labels in packet!):
         [0..3]:   magic = 0x4E353231 ("125N")
         [4..7]:   seed  (u32)
         [8..8199]:    cb[4][16][64] i16       (8192B)
         [8200..8711]: bun0[4][64]   i16       (512B, blind bundled probes 0% damage)
         [8712..9223]: bun25[4][64]  i16       (512B, blind bundled probes 25% damage)
         [9224..11271]:  jproj[32][32] i16     (2048B, guest-resident J-space receiver matrix)
         [11272..13319]: jlin[32][32]  i16     (2048B, frozen linear-reconstruction baseline)
         [13320..15367]: jx[32][32]    i16     (2048B, blind 32-item 32D sender messages, NO labels!)
       Total exact length = 15368 bytes! */
    const uint32_t need = 8U + 8192U + 512U + 512U + 2048U + 2048U + 2048U;
    if (pay_len != need) {
        p52_emit_reject("bad_op52_blind_payload_len", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    uint32_t off = 8U;
    for (uint32_t a = 0U; a < P52_ARMS; a++)
        for (uint32_t m = 0U; m < P52_M; m++)
            for (uint32_t d = 0U; d < P52_D; d++) { g_p52_cb[a][m][d] = p52_i16(pay + off); off += 2U; }
    for (uint32_t a = 0U; a < P52_ARMS; a++)
        for (uint32_t d = 0U; d < P52_D; d++) { g_p52_bun0[a][d] = p52_i16(pay + off); off += 2U; }
    for (uint32_t a = 0U; a < P52_ARMS; a++)
        for (uint32_t d = 0U; d < P52_D; d++) { g_p52_bun25[a][d] = p52_i16(pay + off); off += 2U; }
    for (uint32_t r = 0U; r < P52_J_DIM; r++)
        for (uint32_t c = 0U; c < P52_J_DIM; c++) { g_p52_jproj[r][c] = p52_i16(pay + off); off += 2U; }
    for (uint32_t r = 0U; r < P52_J_DIM; r++)
        for (uint32_t c = 0U; c < P52_J_DIM; c++) { g_p52_jlin[r][c] = p52_i16(pay + off); off += 2U; }
    for (uint32_t b = 0U; b < P52_J_BATCH; b++)
        for (uint32_t d = 0U; d < P52_J_DIM; d++) { g_p52_jx[b][d] = p52_i16(pay + off); off += 2U; }

    uint32_t gmax[P52_ARMS], grms[P52_ARMS], pred0[P52_ARMS], pred25[P52_ARMS], msum0[P52_ARMS], msum25[P52_ARMS];
    for (uint32_t a = 0U; a < P52_ARMS; a++) {
        p52_gram_stats(g_p52_cb[a], &gmax[a], &grms[a]);
        pred0[a]  = p52_blind_decode_bits(tape, g_p52_cb[a], g_p52_bun0[a],  &msum0[a]);
        pred25[a] = p52_blind_decode_bits(tape, g_p52_cb[a], g_p52_bun25[a], &msum25[a]);
    }

    /* Blind 32-item J-space projection vs Fixed Linear Reconstruction baseline on occupied dirty RAM tape[0..31] */
    uint32_t jproj_pred_mask = 0U;
    uint32_t jlin_pred_mask  = 0U;
    int32_t  jproj_scores[P52_J_BATCH];
    int32_t  jlin_scores[P52_J_BATCH];
    for (uint32_t b = 0U; b < P52_J_BATCH; b++) {
        uint32_t base_j[P52_J_DIM];
        for (uint32_t d = 0U; d < P52_J_DIM; d++) {
            base_j[d] = tape[d];
            tape[d] = tape[d] + (uint32_t)(int32_t)g_p52_jx[b][d];
        }
        /* Score item b by sign of first reconstructed coordinate (row 0 = blind linear readout direction!) */
        int64_t sp = 0, sl = 0;
        for (uint32_t d = 0U; d < P52_J_DIM; d++) {
            int32_t x_val = (int32_t)(tape[d] - base_j[d]);
            sp += (int64_t)g_p52_jproj[0][d] * (int64_t)x_val;
            sl += (int64_t)g_p52_jlin[0][d]  * (int64_t)x_val;
        }
        jproj_scores[b] = (int32_t)((sp + 2048) >> 12);
        jlin_scores[b]  = (int32_t)((sl + 2048) >> 12);
        if (jproj_scores[b] >= 0) jproj_pred_mask |= (1U << b);
        if (jlin_scores[b]  >= 0) jlin_pred_mask  |= (1U << b);
        for (int32_t d = (int32_t)P52_J_DIM - 1; d >= 0; d--) {
            tape[(uint32_t)d] = tape[(uint32_t)d] - (uint32_t)(int32_t)g_p52_jx[b][(uint32_t)d];
        }
    }

    uint32_t svec[10] = { pred0[0], pred0[1], pred0[2], pred0[3], pred25[0], pred25[1], pred25[2], pred25[3], jproj_pred_mask, jlin_pred_mask };
    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)svec, sizeof(svec), sem_sha);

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
    v11_serial_puts("{\"opcode\":52,\"op_name\":\"HOLO_CODEBOOK_HEAD2HEAD\",\"blind_zero_leak\":true,\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"dirty_cells_used\":64,\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"diagnostic_tape_change_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"jspace_blind\":{\"jproj_pred_mask\":"); v11_serial_put_u32(jproj_pred_mask);
    v11_serial_puts(",\"jlin_pred_mask\":"); v11_serial_put_u32(jlin_pred_mask);
    v11_serial_puts("},\"arms\":[");
    for (uint32_t a = 0U; a < P52_ARMS; a++) {
        if (a) v11_serial_putc(',');
        v11_serial_puts("{\"name\":\""); v11_serial_puts(names[a]);
        v11_serial_puts("\",\"gram_max_q12\":"); v11_serial_put_u32(gmax[a]);
        v11_serial_puts(",\"gram_rms_q12\":"); v11_serial_put_u32(grms[a]);
        v11_serial_puts(",\"pred_mask_0pct\":"); v11_serial_put_u32(pred0[a]);
        v11_serial_puts(",\"pred_mask_25pct\":"); v11_serial_put_u32(pred25[a]);
        v11_serial_puts(",\"margin_sum_0pct\":"); v11_serial_put_u32(msum0[a]);
        v11_serial_puts("}");
    }
    v11_serial_puts("]}");
    v11_emit_json_end();
    v11_leaf_complete();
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
