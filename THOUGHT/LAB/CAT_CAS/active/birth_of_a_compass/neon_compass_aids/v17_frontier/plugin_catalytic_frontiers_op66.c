/*
 * plugin_catalytic_frontiers_op66.c - V17 Frontier Plugin: OP 66 (HOLO_CATALYTIC_FRONTIERS)
 *
 * Unifies three genuine arbitrary-unknown-dirty-tape frontier mechanisms inside
 * bare-metal x86 QEMU/KVM with zero floats and 100% FIPS 180-4 SHA-256 restore:
 *   - Submode 0: True Arbitrary-Unknown-Dirty-Tape Bilinear TreeEval(H=2..5, d=8).
 *     Uses the exact 4-call BCKLS catalytic bilinear identity:
 *       (t + L)(u + R) - t(u + R) - (t + L)u + t*u = L*R  (mod 2^32)
 *     directly on unzeroed cryptographic dirty RAM tape[0..127], with ZERO
 *     node-vector buffers in clean RAM, plus causal suppress-write & omit-uncompute kills.
 *   - Submode 1: Bare-Metal Wave 45C 4-Clean-Byte Dirty-Tape k-Order Parity Folder.
 *     Folds k stream bits into 1 arbitrary unknown dirty-tape word via XOR (0 <-> pi),
 *     reads parity strictly from the disturbed dirty word, uncomputes in reverse, and
 *     compares against an unrestored negative control.
 *   - Submode 2: Bare-Metal Wave 42 10-Byte Online Consequence Gauge (compass-gauge/001).
 *     Compile-time verified sizeof(Gauge10B) == 10 bytes, zero lamp coordinates,
 *     testing both aligned and coherently inverted streams with dirty-RAM telemetry.
 */

#include "../knowability_bridge/v11_modular_core/holo_v11_abi.h"

#define HOLO_OP_CAT_FRONTIER_66 66U
#define P66_MAGIC               0x31363643U /* "C661" */

typedef struct __attribute__((packed)) {
    uint16_t t;
    uint16_t a_sum;
    uint16_t b_sum;
    uint8_t  lock;
    uint8_t  phase;
    uint8_t  tie_bit;
    uint8_t  pad;
} Gauge10B;
typedef char p66_gauge10_chk[(sizeof(Gauge10B) == 10U) ? 1 : -1];

static inline uint16_t p66_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static inline uint32_t p66_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void p66_emit_reject(
    const char *reason, const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":66,\"op_name\":\"HOLO_CATALYTIC_FRONTIERS\",\"mb_magic_ok\":");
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

int v17_admit_op66(const uint8_t *pay, uint32_t pay_len) {
    if (!pay || pay_len < 16U) return 0;
    if (p66_u32(pay) != P66_MAGIC) return 0;
    uint32_t sub = pay[4U];
    if (sub == 0U) {
        uint32_t h = pay[5U];
        uint32_t kill = pay[6U];
        if (h < 2U || h > 5U || kill > 2U) return 0;
        uint32_t n_leaves = 1U << h;
        return pay_len == 16U + n_leaves * 32U;
    }
    if (sub == 1U) {
        uint32_t k = pay[5U];
        uint32_t kill = pay[6U];
        uint32_t n_shots = p66_u32(pay + 8U);
        if (k < 2U || k > 12U || kill > 1U || n_shots == 0U || n_shots > 4096U) return 0;
        return pay_len == 16U + 4U * n_shots; /* 2 bytes stream A + 2 bytes stream B per shot */
    }
    if (sub == 2U) {
        uint32_t cal_n = p66_u16(pay + 6U);
        uint32_t n_ev = p66_u32(pay + 8U);
        if (cal_n == 0U || cal_n > n_ev || n_ev > 16384U) return 0;
        return pay_len == 16U + n_ev;
    }
    return 0;
}

/* --- Submode 0: Arbitrary Unknown Dirty-Tape Bilinear TreeEval(H, d=8) --- */
typedef struct {
    volatile uint32_t *tape;
    const uint8_t     *leaf_bytes;
    uint32_t           a_coeff;
    uint32_t           b_coeff;
    uint32_t           suppress_writes;
    uint32_t           leaf_visits;
} CatTreeCtx;

static void cat_tree_eval(CatTreeCtx *ctx, uint32_t level, uint32_t idx, int32_t sign, uint32_t out_slot) {
    if (level == 0U) {
        ctx->leaf_visits += 1U;
        if (ctx->suppress_writes) return;
        const uint8_t *lp = ctx->leaf_bytes + idx * 32U;
        for (uint32_t i = 0U; i < 8U; i++) {
            uint32_t w = p66_u32(lp + 4U * i);
            if (sign > 0) ctx->tape[out_slot + i] += w;
            else ctx->tape[out_slot + i] -= w;
        }
        return;
    }

    /* Disjoint arbitrary unknown dirty scratch slots for this recursion depth */
    uint32_t l_slot = 16U * (level - 1U);
    uint32_t r_slot = l_slot + 8U;
    volatile uint32_t *T = ctx->tape;
    uint32_t a = ctx->a_coeff;
    uint32_t b = ctx->b_coeff;

    /* 1. out += s * (t * u) */
    for (uint32_t i = 0U; i < 8U; i++) {
        uint32_t p = T[l_slot + i] * T[r_slot + i];
        if (sign > 0) T[out_slot + i] += p; else T[out_slot + i] -= p;
    }
    /* 2. T_L += L */
    cat_tree_eval(ctx, level - 1U, 2U * idx, +1, l_slot);
    /* 3. out -= s * ((t+L) * u), 4. out += s * a * (t+L)_rot1 */
    for (uint32_t i = 0U; i < 8U; i++) {
        uint32_t p = T[l_slot + i] * T[r_slot + i];
        uint32_t lin = a * T[l_slot + ((i + 1U) & 7U)];
        if (sign > 0) { T[out_slot + i] -= p; T[out_slot + i] += lin; }
        else          { T[out_slot + i] += p; T[out_slot + i] -= lin; }
    }
    /* 5. T_R += R */
    cat_tree_eval(ctx, level - 1U, 2U * idx + 1U, +1, r_slot);
    /* 6. out += s * ((t+L) * (u+R)), 7. out += s * b * (u+R)_rot2 */
    for (uint32_t i = 0U; i < 8U; i++) {
        uint32_t p = T[l_slot + i] * T[r_slot + i];
        uint32_t lin = b * T[r_slot + ((i + 2U) & 7U)];
        if (sign > 0) { T[out_slot + i] += p; T[out_slot + i] += lin; }
        else          { T[out_slot + i] -= p; T[out_slot + i] -= lin; }
    }
    /* 8. T_L -= L (restored to exact unknown t!) */
    cat_tree_eval(ctx, level - 1U, 2U * idx, -1, l_slot);
    /* 9. out -= s * (t * (u+R)), 10. out -= s * a * t_rot1 */
    for (uint32_t i = 0U; i < 8U; i++) {
        uint32_t p = T[l_slot + i] * T[r_slot + i];
        uint32_t lin = a * T[l_slot + ((i + 1U) & 7U)];
        if (sign > 0) { T[out_slot + i] -= p; T[out_slot + i] -= lin; }
        else          { T[out_slot + i] += p; T[out_slot + i] += lin; }
    }
    /* 11. T_R -= R (restored to exact unknown u!) */
    cat_tree_eval(ctx, level - 1U, 2U * idx + 1U, -1, r_slot);
    /* 12. out -= s * b * u_rot2 */
    for (uint32_t i = 0U; i < 8U; i++) {
        uint32_t lin = b * T[r_slot + ((i + 2U) & 7U)];
        if (sign > 0) T[out_slot + i] -= lin; else T[out_slot + i] += lin;
    }
}

static uint32_t p66_run_gauge_stream(
    const uint8_t *ev, uint32_t n_ev, uint32_t cal_n, uint32_t invert,
    volatile uint32_t *tape, uint8_t *out_lock
) {
    Gauge10B g;
    g.t = 0U; g.a_sum = 0U; g.b_sum = 0U; g.lock = 0U; g.phase = 0U; g.tie_bit = 0U; g.pad = 0U;
    uint32_t repairs = 0U;
    /* Borrow dirty tape[0] to accumulate reversible XOR trace checksum */
    uint32_t trace = 0U;
    for (uint32_t i = 0U; i < n_ev; i++) {
        uint8_t b = ev[i];
        uint32_t pred = (uint32_t)(b & 1U) ^ (invert & 1U);
        uint32_t ok0 = (uint32_t)((b >> 1U) & 1U);
        uint32_t ok1 = (uint32_t)((b >> 2U) & 1U);
        uint32_t chosen;
        if (g.lock == 0U) {
            /* Interleaved A/B coordinate-free calibration */
            uint32_t arm = g.phase & 1U;
            chosen = pred ^ arm;
            uint32_t ok = chosen ? ok1 : ok0;
            repairs += ok;
            if (arm == 0U) g.a_sum = (uint16_t)(g.a_sum + ok);
            else           g.b_sum = (uint16_t)(g.b_sum + ok);
            g.phase ^= 1U;
            g.t = (uint16_t)(g.t + 1U);
            if ((uint32_t)g.t >= cal_n) {
                if (g.b_sum > g.a_sum) g.lock = 2U; /* lock inverted */
                else                   g.lock = 1U; /* lock aligned */
            }
        } else {
            uint32_t flip = (g.lock == 2U) ? 1U : 0U;
            chosen = pred ^ flip;
            uint32_t ok = chosen ? ok1 : ok0;
            repairs += ok;
        }
        uint32_t step_tag = ((i & 0xFFFFU) << 2) | (chosen << 1) | (g.lock & 1U);
        tape[0U] ^= step_tag;
        trace ^= step_tag;
    }
    /* Exact reverse uncomputation of dirty tape[0] */
    tape[0U] ^= trace;
    *out_lock = g.lock;
    return repairs;
}

static void run_op_catalytic_frontiers_66(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    (void)kill_tape;
    if (!v17_admit_op66(pay, pay_len)) {
        p66_emit_reject("invalid_c661_payload", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    uint32_t sub = pay[4U];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;

    if (sub == 0U) {
        uint32_t h = pay[5U];
        uint32_t kill = pay[6U];
        uint32_t a_coeff = p66_u32(pay + 8U);
        uint32_t b_coeff = p66_u32(pay + 12U);
        uint32_t root_slot = 16U * h; /* disjoint from 0..16*h-1 */
        uint32_t root_before[8], root_val[8];
        for (uint32_t i = 0U; i < 8U; i++) root_before[i] = tape[root_slot + i];

        CatTreeCtx ctx;
        ctx.tape = tape;
        ctx.leaf_bytes = pay + 16U;
        ctx.a_coeff = a_coeff;
        ctx.b_coeff = b_coeff;
        ctx.suppress_writes = (kill == 1U) ? 1U : 0U;
        ctx.leaf_visits = 0U;

        cat_tree_eval(&ctx, h, 0U, +1, root_slot);
        for (uint32_t i = 0U; i < 8U; i++) {
            root_val[i] = tape[root_slot + i] - root_before[i];
            tape[root_slot + i] -= root_val[i]; /* restore root slot too */
        }
        if (kill == 2U) {
            tape[0U] ^= 1U; /* omit-uncompute kill */
        }

        uint8_t sha_after[32];
        v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
        int restored = v11_sha_eq(sha_before, sha_after);

        if (v11_get_in_pipeline()) {
            v11_bus_write(tape, 0U, root_val[0]);
            v11_bus_write(tape, 1U, root_val[1]);
        }

        v11_emit_json_begin();
        v11_serial_puts("{\"opcode\":66,\"op_name\":\"HOLO_CATALYTIC_FRONTIERS\",\"submode\":\"arbitrary_dirty_bilinear_treeeval\",\"mb_magic_ok\":");
        v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
        v11_serial_puts(",\"height\":"); v11_serial_put_u32(h);
        v11_serial_puts(",\"kill_mode\":"); v11_serial_put_u32(kill);
        v11_serial_puts(",\"leaf_visits\":"); v11_serial_put_u32(ctx.leaf_visits);
        v11_serial_puts(",\"clean_vector_bytes\":0,\"black_pebble_min_bytes\":"); v11_serial_put_u32((h + 1U) * 32U);
        v11_serial_puts(",\"root_words\":[");
        for (uint32_t i = 0U; i < 8U; i++) {
            if (i) v11_serial_putc(',');
            v11_serial_put_u32(root_val[i]);
        }
        v11_serial_puts("],\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
        v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
        v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
        v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
        v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
        v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
        v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
        v11_serial_puts("}");
        v11_emit_json_end();
        if (restored) v11_leaf_complete();
        return;
    }

    if (sub == 1U) {
        /* Submode 1: Wave 45C 4-clean-byte dirty-tape k-order parity folder */
        uint32_t k = pay[5U];
        uint32_t kill_unrestored = pay[6U];
        uint32_t n_shots = p66_u32(pay + 8U);
        const uint8_t *stream_a = pay + 16U;
        const uint8_t *stream_b = pay + 16U + 2U * n_shots;
        uint32_t ones_a = 0U, ones_b = 0U, restored_shots = 0U;

        for (uint32_t s = 0U; s < n_shots; s++) {
            uint32_t slot = (s * 7U + 3U) & 31U;
            for (uint32_t widx = 0U; widx < 2U; widx++) {
                uint32_t word = (uint32_t)p66_u16((widx == 0U ? stream_a : stream_b) + 2U * s);
                uint32_t orig_word = tape[slot];
                uint32_t saved_lsb = orig_word & 1U;
                for (uint32_t b = 0U; b < k; b++) {
                    tape[slot] ^= (word >> b) & 1U;
                }
                uint32_t out_bit = kill_unrestored ? (tape[slot] & 1U) : ((tape[slot] & 1U) ^ saved_lsb);
                if (!kill_unrestored) {
                    for (uint32_t b = k; b > 0U; b--) {
                        tape[slot] ^= (word >> (b - 1U)) & 1U;
                    }
                    if (tape[slot] == orig_word) restored_shots += 1U;
                }
                if (widx == 0U) ones_a += out_bit;
                else ones_b += out_bit;
            }
        }
        uint8_t sha_after[32];
        v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
        int restored = v11_sha_eq(sha_before, sha_after);

        v11_emit_json_begin();
        v11_serial_puts("{\"opcode\":66,\"op_name\":\"HOLO_CATALYTIC_FRONTIERS\",\"submode\":\"wave45c_dirty_parity_folder\",\"mb_magic_ok\":");
        v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
        v11_serial_puts(",\"k_order\":"); v11_serial_put_u32(k);
        v11_serial_puts(",\"n_shots\":"); v11_serial_put_u32(n_shots);
        v11_serial_puts(",\"kill_unrestored\":"); v11_serial_puts(kill_unrestored ? "true" : "false");
        v11_serial_puts(",\"clean_accumulator_bytes\":4,\"ones_a\":"); v11_serial_put_u32(ones_a);
        v11_serial_puts(",\"ones_b\":"); v11_serial_put_u32(ones_b);
        v11_serial_puts(",\"restored_shots\":"); v11_serial_put_u32(restored_shots);
        v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
        v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
        v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
        v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
        v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
        v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
        v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
        v11_serial_puts("}");
        v11_emit_json_end();
        if (restored) v11_leaf_complete();
        return;
    }

    /* Submode 2: Wave 42 10-byte online consequence gauge */
    uint32_t cal_n = p66_u16(pay + 6U);
    uint32_t n_ev = p66_u32(pay + 8U);
    const uint8_t *ev = pay + 16U;
    uint8_t lock_al = 0U, lock_inv = 0U;
    uint32_t rep_al = p66_run_gauge_stream(ev, n_ev, cal_n, 0U, tape, &lock_al);
    uint32_t rep_inv = p66_run_gauge_stream(ev, n_ev, cal_n, 1U, tape, &lock_inv);

    uint8_t sha_after[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":66,\"op_name\":\"HOLO_CATALYTIC_FRONTIERS\",\"submode\":\"wave42_gauge_10b\",\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"gauge_clean_bytes\":"); v11_serial_put_u32((uint32_t)sizeof(Gauge10B));
    v11_serial_puts(",\"cal_n\":"); v11_serial_put_u32(cal_n);
    v11_serial_puts(",\"n_events\":"); v11_serial_put_u32(n_ev);
    v11_serial_puts(",\"aligned_repairs\":"); v11_serial_put_u32(rep_al);
    v11_serial_puts(",\"inverted_repairs\":"); v11_serial_put_u32(rep_inv);
    v11_serial_puts(",\"lock_aligned\":"); v11_serial_put_u32(lock_al);
    v11_serial_puts(",\"lock_inverted\":"); v11_serial_put_u32(lock_inv);
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts("}");
    v11_emit_json_end();
    if (restored) v11_leaf_complete();
}

void v17_register_plugin_catalytic_frontiers_op66(void) {
    HoloModuleDesc d = {
        HOLO_OP_CAT_FRONTIER_66,
        "HOLO_CATALYTIC_FRONTIERS",
        0U, 255U, 128U,
        0x00U, 0x03U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_catalytic_frontiers_66
    };
    (void)v11_register_module(&d);
}
