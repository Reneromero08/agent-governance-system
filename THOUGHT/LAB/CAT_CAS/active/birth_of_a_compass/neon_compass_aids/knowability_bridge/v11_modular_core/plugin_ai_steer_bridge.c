/*
 * plugin_ai_steer_bridge.c - Swappable V13 Plugin: OP 46 (HOLO_AI_STEER_BRIDGE)
 *
 * Bridges neural / LLM decision logits directly into OP 44's 4-way dynamic Catalytic IR router!
 * Strictly separates TWO explicit modes (ZERO silent fallback, per NEO-20261215075651 discipline):
 *   - mode == 0 (STANDALONE_CATALYTIC_PROJ):
 *       Runs a quantized 4-class linear projection (4 x 64 signed int16 weights + int32 biases
 *       over 64-dim feature input) DIRECTLY on occupied dirty RAM tape[0..63] via exact Z/2^32Z
 *       modular cancellation:
 *           y0[c] = sum_i w[c][i] * tape[i]  (mod 2^32)
 *           tape[i] += x[i]                  (mod 2^32)
 *           y1[c] = sum_i w[c][i] * tape[i]  (mod 2^32)
 *           logit[c] = (int32_t)(y1[c] - y0[c]) + bias[c]  (EXACT, zero leak of dirty tape t!)
 *           tape[i] -= x[i]                  (mod 2^32) -> 100% SHA-256 bit-exact restore!
 *   - mode == 1 (NEO3000_EXTERNAL_WITNESS):
 *       Accepts a cryptographically sealed external logit witness (e.g., from NEO3000's live
 *       Qwen3.5-0.8B 248,320-vocab head via NEO_EXACT_PROJECT 0x4E454F0C), verifies its FIPS 180-4
 *       SHA-256 digest & magic BEFORE publishing to the bus (fail-closed on any 1-bit tamper!).
 *
 * Publishes standardized 4-class steering signal onto bus slot 6:
 *   slot6 = 0x46000000U | ((top_class & 3U) << 16) | ((margin_pct & 0xFFU) << 8) | (regime & 0xFFU)
 *   Class 0 -> Wall 1 | Class 1 -> Wall 4 SAT | Class 2 -> HDC Memory | Class 3 -> Kuramoto + Wall 3
 */

#include "holo_v11_abi.h"

#define P46_MAGIC           0x4F503436U /* "OP46" */
#define P46_WIT_MAGIC       0x57495434U /* "WIT4" */
#define P46_DIM             64U
#define P46_N_CLASSES       4U

typedef struct {
    uint32_t magic;       /* 0..3:   P46_MAGIC */
    uint32_t mode;        /* 4..7:   0=STANDALONE_CATALYTIC_PROJ, 1=NEO3000_EXTERNAL_WITNESS */
    uint32_t publish_bus; /* 8..11:  1=publish to bus slot 6 & slot 3 */
    uint32_t reserved;    /* 12..15: 0 */
} P46Header;
_Static_assert(sizeof(P46Header) == 16U, "P46Header must be 16B");

/* Standalone mode=0 payload body after 16B header:
   int16_t x[64] (128B) + int16_t w[4][64] (512B) + int32_t bias[4] (16B) = 656B */
#define P46_MODE0_BODY_BYTES 656U

/* External NEO3000 witness mode=1 payload body after 16B header (96B total):
   magic(4) + vocab_rows(4) + top_token_id(4) + logits[4](16) + model_tag_sha[32] + witness_sha[32] + pad(4) */
typedef struct {
    uint32_t wit_magic;        /*  0.. 3: P46_WIT_MAGIC */
    uint32_t vocab_rows;       /*  4.. 7: e.g. 248320 for Qwen3.5-0.8B */
    uint32_t top_token_id;     /*  8..11: native chosen token ID */
    int32_t  logits[4];        /* 12..27: 4-class exact scaled logits */
    uint8_t  model_tag_sha[32];/* 28..59: model/weights commitment digest */
    uint8_t  witness_sha[32];  /* 60..91: SHA-256 over bytes [0..59] */
    uint32_t reserved;         /* 92..95: 0 */
} P46NeoWitness;
_Static_assert(sizeof(P46NeoWitness) == 96U, "P46NeoWitness must be 96B");

static void p46_copy(void *dst, const void *src, uint32_t n) {
    uint8_t *d = (uint8_t *)dst; const uint8_t *s = (const uint8_t *)src;
    for (uint32_t i = 0U; i < n; i++) d[i] = s[i];
}

static inline int16_t p46_rd_i16(const uint8_t *p) {
    return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline int32_t p46_rd_i32(const uint8_t *p) {
    return (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
}

static void p46_emit_i32(int32_t v) {
    if (v < 0) { v11_serial_putc('-'); v11_serial_put_u32((uint32_t)(-(int64_t)v)); }
    else       { v11_serial_put_u32((uint32_t)v); }
}

static void run_op_ai_steer_bridge(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    int ok = 1;
    const char *err_reason = "ok";
    P46Header hdr;
    int32_t logits[4] = { 0, 0, 0, 0 };
    uint32_t mode = 0U;
    uint32_t top_class = 0U;
    uint32_t margin_pct = 0U;
    uint32_t regime = 0U;
    uint32_t slot6_val = 0U;
    uint32_t vocab_rows = 0U, top_token = 0U;
    int witness_verified = 0;

    if (pay_len < sizeof(P46Header)) {
        ok = 0; err_reason = "short_op46_header";
    } else {
        p46_copy(&hdr, pay, sizeof(P46Header));
        mode = hdr.mode;
        if (hdr.magic != P46_MAGIC || (mode != 0U && mode != 1U)) {
            ok = 0; err_reason = "bad_op46_magic_or_mode";
        }
    }

    if (ok && mode == 0U) {
        if (pay_len < sizeof(P46Header) + P46_MODE0_BODY_BYTES) {
            ok = 0; err_reason = "short_mode0_payload";
        } else {
            const uint8_t *body = pay + sizeof(P46Header);
            int32_t x[P46_DIM];
            int32_t w[P46_N_CLASSES][P46_DIM];
            int32_t b[P46_N_CLASSES];
            uint32_t off = 0U;
            for (uint32_t i = 0U; i < P46_DIM; i++) { x[i] = (int32_t)p46_rd_i16(body + off); off += 2U; }
            for (uint32_t c = 0U; c < P46_N_CLASSES; c++) {
                for (uint32_t i = 0U; i < P46_DIM; i++) { w[c][i] = (int32_t)p46_rd_i16(body + off); off += 2U; }
            }
            for (uint32_t c = 0U; c < P46_N_CLASSES; c++) { b[c] = p46_rd_i32(body + off); off += 4U; }

            /* Exact Z/2^32Z catalytic linear projection on occupied dirty tape[0..63]! */
            uint32_t y0[P46_N_CLASSES] = { 0U, 0U, 0U, 0U };
            for (uint32_t c = 0U; c < P46_N_CLASSES; c++) {
                uint32_t acc = 0U;
                for (uint32_t i = 0U; i < P46_DIM; i++) acc += (uint32_t)w[c][i] * tape[i];
                y0[c] = acc;
            }
            for (uint32_t i = 0U; i < P46_DIM; i++) tape[i] = tape[i] + (uint32_t)x[i];
            for (uint32_t c = 0U; c < P46_N_CLASSES; c++) {
                uint32_t acc = 0U;
                for (uint32_t i = 0U; i < P46_DIM; i++) acc += (uint32_t)w[c][i] * tape[i];
                logits[c] = (int32_t)(acc - y0[c]) + b[c];
            }
            for (int32_t i = (int32_t)P46_DIM - 1; i >= 0; i--) {
                tape[(uint32_t)i] = tape[(uint32_t)i] - (uint32_t)x[(uint32_t)i];
            }
            witness_verified = 1;
        }
    } else if (ok && mode == 1U) {
        if (pay_len < sizeof(P46Header) + sizeof(P46NeoWitness)) {
            ok = 0; err_reason = "short_neo_witness_payload";
        } else {
            P46NeoWitness wit;
            p46_copy(&wit, pay + sizeof(P46Header), sizeof(P46NeoWitness));
            uint8_t chk[32];
            v11_sha256_bytes((const uint8_t *)&wit, 60U, chk);
            if (wit.wit_magic != P46_WIT_MAGIC || !v11_sha_eq(chk, wit.witness_sha)) {
                ok = 0; err_reason = "tampered_neo_witness_rejected";
            } else {
                vocab_rows = wit.vocab_rows;
                top_token  = wit.top_token_id;
                for (uint32_t c = 0U; c < 4U; c++) logits[c] = wit.logits[c];
                witness_verified = 1;
            }
        }
    }

    if (ok) {
        int32_t best = logits[0], second = -2147483647;
        top_class = 0U;
        for (uint32_t c = 1U; c < 4U; c++) {
            if (logits[c] > best) { second = best; best = logits[c]; top_class = c; }
            else if (logits[c] > second) { second = logits[c]; }
        }
        int32_t diff = best - second;
        int32_t denom = (best < 0 ? -best : best) + 1;
        int32_t mp = (diff > 0) ? ((diff * 100) / denom) : 0;
        if (mp > 100) mp = 100;
        margin_pct = (uint32_t)mp;
        regime = (margin_pct >= 20U) ? 2U : 1U;
        slot6_val = 0x46000000U | ((top_class & 3U) << 16) | ((margin_pct & 0xFFU) << 8) | (regime & 0xFFU);

        if (hdr.publish_bus && v11_get_in_pipeline()) {
            if (v11_bus_read(tape, 0U) != HOLO_V11_BUS_MAGIC) {
                v11_bus_write(tape, 0U, HOLO_V11_BUS_MAGIC);
                v11_bus_write(tape, 1U, top_class);
                v11_bus_write(tape, 2U, slot6_val);
            }
            v11_bus_write(tape, 3U, regime);
            v11_bus_write(tape, 6U, slot6_val);
            v11_bus_write(tape, 7U, (uint32_t)logits[top_class]);
        }
    }

    /* NK skip-uncompute check on kill_tape */
    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[3] = kill_tape[3] + 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[3] = kill_tape[3] - 1U;

    uint8_t logit_sha[32];
    v11_sha256_bytes((const uint8_t *)logits, sizeof(logits), logit_sha);

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":46,\"op_name\":\"HOLO_AI_STEER_BRIDGE\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"ok\":"); v11_serial_puts(ok ? "true" : "false");
    v11_serial_puts(",\"reason\":\""); v11_serial_puts(err_reason);
    v11_serial_puts("\",\"mode\":"); v11_serial_put_u32(mode);
    v11_serial_puts(",\"mode_name\":\""); v11_serial_puts(mode == 0U ? "STANDALONE_CATALYTIC_PROJ" : "NEO3000_EXTERNAL_WITNESS");
    v11_serial_puts("\",\"witness_verified\":"); v11_serial_puts(witness_verified ? "true" : "false");
    v11_serial_puts(",\"vocab_rows\":"); v11_serial_put_u32(vocab_rows);
    v11_serial_puts(",\"top_token_id\":"); v11_serial_put_u32(top_token);
    v11_serial_puts(",\"top_class\":"); v11_serial_put_u32(top_class);
    v11_serial_puts(",\"margin_pct\":"); v11_serial_put_u32(margin_pct);
    v11_serial_puts(",\"bus_slot6\":"); v11_serial_put_u32(slot6_val);
    v11_serial_puts(",\"logits\":[");
    for (uint32_t c = 0U; c < 4U; c++) { if (c) v11_serial_putc(','); p46_emit_i32(logits[c]); }
    v11_serial_puts("],\"logit_sha256\":\""); v11_serial_put_sha(logit_sha);
    v11_serial_puts("\",\"nk_skip_uncompute_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"dirty_cells_used\":64}");
    v11_emit_json_end();
    if (ok) v11_leaf_complete();
}

void v11_register_plugin_ai_steer_bridge(void) {
    HoloModuleDesc d = {
        HOLO_OP_AI_STEER_BRIDGE,
        "HOLO_AI_STEER_BRIDGE",
        0U, 63U, 64U,
        0x01U,        /* reads slot 0 */
        0xCFU,        /* writes slots 0,1,2,3,6,7 */
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_ai_steer_bridge
    };
    (void)v11_register_module(&d);
}
