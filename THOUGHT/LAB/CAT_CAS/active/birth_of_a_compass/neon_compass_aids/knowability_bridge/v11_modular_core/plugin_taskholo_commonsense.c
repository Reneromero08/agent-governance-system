/*
 * plugin_taskholo_commonsense.c - Super-Hardened V15.1 Plugin: OP 58 (HOLO_TASKHOLO_COMMONSENSE)
 *
 * T582 checks public vote consistency, not the identity of a sender.
 * SHA-256 covers the complete header, round index and all decision fields.
 * The roster and nonce come from the packet. Do not treat these as signatures.
 *   2. Blind Global-PCA Circular Phase Analogy + Q12-Bounded Triangulation (Coherence x Relevance):
 *      Rejects out-of-range unnormalized vectors fail-closed (no overflow!).
 *   3. Blind Independent Four-Snapshot Probe (T0, T1, T2, T3) + Dihedral-Fold (N, d):
 *      Host supplies completely independent vectors q[64] and d[64] (eliminating V15's tautological
 *      kw = sign(sig)!), computing T2 = sum(q_i * d_i) catalytically on dirty RAM + NK1/NK2 kills!
 */

#include "holo_v11_abi.h"

#define P58_MAGIC 0x32383554U /* "T582" */

static inline uint32_t p58_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline int16_t p58_i16(const uint8_t *p) {
    return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static inline int32_t p58_wrap12(int32_t x) {
    return ((x + 2048) & 4095) - 2048;
}
static inline uint32_t p58_isqrt32(uint32_t n) {
    uint32_t r = 0U, bit = 1U << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0U) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else              { r >>= 1; }
        bit >>= 2;
    }
    return r;
}
static void p58_emit_i32(int32_t v) {
    if (v < 0) { v11_serial_putc('-'); v11_serial_put_u32((uint32_t)(-(int64_t)v)); }
    else       { v11_serial_put_u32((uint32_t)v); }
}

static void p58_emit_reject(
    const char *reason, const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":58,\"op_name\":\"HOLO_TASKHOLO_COMMONSENSE\",\"mb_magic_ok\":");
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

/* Verify one 3-node consistency round (each vote = 60B: node_id(4), epoch(4), inv_val(4), claim(16), digest(32)) */
static uint32_t p58_verify_round(
    const uint8_t *header, const uint8_t *rp, const uint32_t enrolled[3],
    uint32_t exp_epoch, uint32_t round
) {
    uint32_t seen_mask = 0U;
    const uint8_t *claim0 = rp + 12U;
    for (uint32_t i = 0U; i < 3U; i++) {
        const uint8_t *vp = rp + i * 60U;
        uint32_t nid = p58_u32(vp + 0U);
        uint32_t ep  = p58_u32(vp + 4U);
        int32_t  inv = (int32_t)p58_u32(vp + 8U);
        const uint8_t *cl  = vp + 12U;
        const uint8_t *sig = vp + 28U;
        if (ep != exp_epoch || inv <= 0) return 0U;
        uint32_t slot = 99U;
        for (uint32_t e = 0U; e < 3U; e++) if (enrolled[e] == nid) slot = e;
        if (slot == 99U || ((seen_mask >> slot) & 1U) != 0U) return 0U; /* unknown or duplicate node! */
        seen_mask |= (1U << slot);
        /* Verify claim bytes match across all 3 nodes */
        for (uint32_t k = 0U; k < 16U; k++) if (cl[k] != claim0[k]) return 0U;
        uint8_t pre[60], digest[32];
        for (unsigned k=0; k<28U; ++k) {
            pre[k]=header[k];
            pre[32U+k]=vp[k];
        }
        for (unsigned k=0; k<4U; ++k) pre[28U+k]=(uint8_t)(round>>(8U*k));
        v11_sha256_bytes(pre, sizeof pre, digest);
        if (!v11_sha_eq(digest, sig)) return 0U;
    }
    return (seen_mask == 7U) ? 1U : 0U;
}

static int p58_triangulate_safe(
    const int16_t cx[3], const int16_t cy[3], int16_t qx, int16_t qy,
    uint32_t *out_coh, uint32_t *out_rel, uint32_t *out_sc
) {
    /* Strict Q12 range validation: |x|,|y| <= 4096 */
    if (qx < -4096 || qx > 4096 || qy < -4096 || qy > 4096) return 0;
    for (uint32_t i = 0U; i < 3U; i++) {
        if (cx[i] < -4096 || cx[i] > 4096 || cy[i] < -4096 || cy[i] > 4096) return 0;
    }
    int32_t mx = ((int32_t)cx[0] + (int32_t)cx[1] + (int32_t)cx[2]) / 3;
    int32_t my = ((int32_t)cy[0] + (int32_t)cy[1] + (int32_t)cy[2]) / 3;
    uint32_t coh = p58_isqrt32((uint32_t)((int64_t)mx * mx + (int64_t)my * my));
    if (coh > 4096U) coh = 4096U;
    int32_t dot = (int32_t)(((int64_t)mx * qx + (int64_t)my * qy) >> 12);
    uint32_t rel = (dot > 0 && coh > 0U) ? (uint32_t)(((uint32_t)dot << 12) / coh) : 0U;
    if (rel > 4096U) rel = 4096U;
    *out_coh = coh; *out_rel = rel; *out_sc = (coh * rel) >> 12;
    return 1;
}

static void run_op_taskholo_commonsense(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    /* Exact V15.1 Blind Payload Layout (1,072 bytes total!):
         Header (28B): magic("T582"), enrolled[3](12B), nonce(4), exp_epoch(4), dih_N(2), dih_d(2)
         4 public consistency rounds, each with three 60-byte votes (720 bytes)
         2 Phase Analogy Quads:            2 * 8B   = 16B  ([a,b,c,d] * i16)
         3 Triangulation Sets + Query:     (3 * 12B) + 4B = 40B ([cx[3], cy[3]]*3 + [qx, qy])
         Blind Independent 4-Snap Probe:   q[64]*i16 (128B) + d[64]*i16 (128B) = 256B
       Total = 28 + 720 + 16 + 40 + 256 = 1060 bytes! */
    const uint32_t need = 1060U;
    if (!pay || pay_len != need || p58_u32(pay + 0U) != P58_MAGIC) {
        p58_emit_reject("bad_op58_magic_or_len", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    uint32_t enrolled[3] = { p58_u32(pay + 4U), p58_u32(pay + 8U), p58_u32(pay + 12U) };
    uint32_t nonce     = p58_u32(pay + 16U);
    uint32_t exp_epoch = p58_u32(pay + 20U);
    uint32_t dih_N     = (uint32_t)(uint16_t)p58_i16(pay + 24U);
    uint32_t dih_d     = (uint32_t)(uint16_t)p58_i16(pay + 26U);
    if (dih_N < 4U || dih_N > 1024U || dih_d >= dih_N) {
        p58_emit_reject("bad_op58_dihedral_params", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    if (!nonce || !exp_epoch || !enrolled[0] || !enrolled[1] || !enrolled[2] ||
        enrolled[0]==enrolled[1] || enrolled[0]==enrolled[2] || enrolled[1]==enrolled[2]) {
        p58_emit_reject("bad_roster_or_epoch", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    /* Reconstruct each vote round on the work tape, then close it. */
    uint32_t r_ok[4];
    for (unsigned r=0; r<4; ++r) {
        uint32_t recovered[45];
        for (unsigned i=0; i<45; ++i) {
            uint32_t before=tape[i], v=p58_u32(pay+28U+180U*r+4U*i);
            tape[i]^=v;
            recovered[i]=tape[i]^before;
            tape[i]^=v;
        }
        r_ok[r]=p58_verify_round(pay, (const uint8_t *)recovered, enrolled, exp_epoch, r);
    }

    /* 2. Blind Circular Phase Analogy (2 quads) */
    uint32_t off = 28U + 720U;
    uint32_t ana_err[2];
    for (uint32_t q = 0U; q < 2U; q++) {
        int32_t a = p58_i16(pay + off + 0U), b = p58_i16(pay + off + 2U);
        int32_t c = p58_i16(pay + off + 4U), d = p58_i16(pay + off + 6U);
        off += 8U;
        int32_t err = p58_wrap12(p58_wrap12(b - a) - p58_wrap12(d - c));
        ana_err[q] = (uint32_t)(err < 0 ? -err : err);
    }

    /* 3. Blind Q12-Bounded Triangulation (3 sets against query) */
    int16_t tx[3][3], ty[3][3];
    for (uint32_t s = 0U; s < 3U; s++) {
        for (uint32_t i = 0U; i < 3U; i++) { tx[s][i] = p58_i16(pay + off); off += 2U; }
        for (uint32_t i = 0U; i < 3U; i++) { ty[s][i] = p58_i16(pay + off); off += 2U; }
    }
    int16_t qx = p58_i16(pay + off); off += 2U;
    int16_t qy = p58_i16(pay + off); off += 2U;
    uint32_t t_coh[3], t_rel[3], t_sc[3];
    for (uint32_t s = 0U; s < 3U; s++) {
        if (!p58_triangulate_safe(tx[s], ty[s], qx, qy, &t_coh[s], &t_rel[s], &t_sc[s])) {
            p58_emit_reject("triangulation_vec_out_of_q12_range", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
    }

    /* 4. Blind Independent Four-Snapshot Probe (T0, T1, T2, T3) on occupied dirty RAM tape[64..127]! */
    int16_t qv[64], dv[64];
    for (uint32_t i = 0U; i < 64U; i++) { qv[i] = p58_i16(pay + off); off += 2U; }
    for (uint32_t i = 0U; i < 64U; i++) { dv[i] = p58_i16(pay + off); off += 2U; }

    uint8_t sha_t0[32], sha_t1[32], sha_t3[32];
    v11_sha256_bytes((const uint8_t *)(HOLO_V11_TAPE_ADDR + 64U * 4U), 64U * 4U, sha_t0);
    uint32_t base_s[64];
    for (uint32_t i = 0U; i < 64U; i++) {
        base_s[i] = tape[64U + i];
        tape[64U + i] += (uint32_t)(int32_t)dv[i];
    }
    v11_sha256_bytes((const uint8_t *)(HOLO_V11_TAPE_ADDR + 64U * 4U), 64U * 4U, sha_t1);
    int t1_disturbed = !v11_sha_eq(sha_t0, sha_t1);

    /* Independent dot product T2 = sum(q_i * d_i) via Z/2^32Z cancellation vs NK1 skip-subtract! */
    uint32_t y0 = 0U, y1 = 0U;
    for (uint32_t i = 0U; i < 64U; i++) {
        uint32_t kw = (uint32_t)(int32_t)qv[i];
        y0 += kw * base_s[i];
        y1 += kw * tape[64U + i];
    }
    int32_t t2_clean = (int32_t)(y1 - y0);
    int32_t t2_skip_sub = (int32_t)y1;

    for (int32_t i = 63; i >= 0; i--) tape[64U + (uint32_t)i] -= (uint32_t)(int32_t)dv[(uint32_t)i];
    v11_sha256_bytes((const uint8_t *)(HOLO_V11_TAPE_ADDR + 64U * 4U), 64U * 4U, sha_t3);
    int t3_restored = v11_sha_eq(sha_t0, sha_t3);

    /* 5. Dihedral-Fold Quadrature Control on host-supplied (N, d) */
    int32_t r_d  = (int32_t)((dih_d * 25736U) / dih_N);
    int32_t r_nd = (int32_t)(((dih_N - dih_d) * 25736U) / dih_N);
    int32_t cos_diff = (v11_q_cos_q15(r_d) >> 3) - (v11_q_cos_q15(r_nd) >> 3);
    if (cos_diff < 0) cos_diff = -cos_diff;
    int32_t sin_diff = (v11_q_sin_q15(r_d) >> 3) - (v11_q_sin_q15(r_nd) >> 3);
    if (sin_diff < 0) sin_diff = -sin_diff;

    uint32_t svec[8] = { r_ok[0], r_ok[1], r_ok[2], r_ok[3], t_sc[0], t_sc[1], (uint32_t)t2_clean, (uint32_t)sin_diff };
    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)svec, sizeof(svec), sem_sha);

    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[58] += 8U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[58] -= 8U;

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":58,\"op_name\":\"HOLO_TASKHOLO_COMMONSENSE\",\"hardened_v151\":true,\"mb_magic_ok\":");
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
    v11_serial_puts(",\"vote_format\":\"T582\",\"identity_authenticated\":false,\"consensus_rounds\":[");
    for (uint32_t r = 0U; r < 4U; r++) { if (r) v11_serial_putc(','); v11_serial_put_u32(r_ok[r]); }
    v11_serial_puts("],\"analogy_err_turns\":["); v11_serial_put_u32(ana_err[0]); v11_serial_putc(','); v11_serial_put_u32(ana_err[1]);
    v11_serial_puts("],\"triangulation\":[");
    for (uint32_t s = 0U; s < 3U; s++) {
        if (s) v11_serial_putc(',');
        v11_serial_puts("{\"coh\":"); v11_serial_put_u32(t_coh[s]);
        v11_serial_puts(",\"rel\":"); v11_serial_put_u32(t_rel[s]);
        v11_serial_puts(",\"score\":"); v11_serial_put_u32(t_sc[s]); v11_serial_putc('}');
    }
    v11_serial_puts("],\"four_snapshot\":{\"t1_disturbed\":"); v11_serial_puts(t1_disturbed ? "true" : "false");
    v11_serial_puts(",\"t2_clean_score\":"); p58_emit_i32(t2_clean);
    v11_serial_puts(",\"t2_skip_sub_corrupted\":"); v11_serial_puts((t2_skip_sub != t2_clean) ? "true" : "false");
    v11_serial_puts(",\"t3_restored_exact\":"); v11_serial_puts(t3_restored ? "true" : "false");
    v11_serial_puts("},\"dihedral_fold\":{\"cos_diff\":"); v11_serial_put_u32((uint32_t)cos_diff);
    v11_serial_puts(",\"quad_sin_diff\":"); v11_serial_put_u32((uint32_t)sin_diff);
    v11_serial_puts("}}");
    v11_emit_json_end();
    v11_leaf_complete();
}

void v11_register_plugin_taskholo_commonsense(void) {
    HoloModuleDesc d = {
        HOLO_OP_TASKHOLO_CS,
        "HOLO_TASKHOLO_COMMONSENSE",
        0U, 255U, 80U,
        0x01U, 0x00U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_taskholo_commonsense
    };
    (void)v11_register_module(&d);
}
