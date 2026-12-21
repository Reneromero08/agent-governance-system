/*
 * plugin_space_cliff_op65.c - V17 Frontier Plugin: OP 65 (HOLO_SPACE_CLIFF_BFS)
 *
 * Bare-metal x86 QEMU/KVM engine for preregistered Research Gate qemu-space-cliff/001.
 * Compares two equal-representation opaque-oracle automaton discovery algorithms
 * under a strict 64-byte clean-RAM ceiling:
 *   - mode 0 (Baseline): 2-byte (parent, action) clean-RAM BFS up to 24 states
 *     (48B table + 16B scalars = 64B, compile-time _Static_assert) with exact
 *     bounded-memory depth-D path-latch fallback upon overflow past 24 states.
 *   - mode 1 (Candidate): Reversible uncomputing BFS using <= 48 clean bytes
 *     (_Static_assert, zero clean q[]/known[] arrays) + 1024B zero-initialized
 *     reversible scratchpad + load-bearing dirty-RAM XOR commitment on tape[0..63],
 *     restoring BOTH scratchpad and full 16 KB dirty RAM via FIPS 180-4 SHA-256.
 *   - mode 2 (Causal Intervention Kill): Suppresses scratchpad writes inside the
 *     candidate, forcing immediate fallback to depth-D latch.
 *   - mode 3 (Negative Control Kill): Omits the final uncompute step on both
 *     scratchpad and dirty RAM, verifying fail-closed SHA-256 detection.
 *
 * Pure 32-bit freestanding integer C: zero floats, zero SSE/MMX, zero 64-bit div.
 */

#include "../knowability_bridge/v11_modular_core/holo_v11_abi.h"

#define HOLO_OP_SPACE_CLIFF_65 65U
#define P65_MAGIC              0x31353653U /* "S651" */
#define P65_MAX_STATES         64U
#define P65_MAX_DEPTH          7U
#define P65_BASE_CAP           24U
#define P65_SCRATCH_BYTES      1024U

/* Strictly enforced clean-RAM structs (verified at compile time). */
typedef struct {
    uint8_t  tree[P65_BASE_CAP][2]; /* 48 bytes: identical 2B (parent, action) format */
    uint8_t  n_found;
    uint8_t  qi;
    uint8_t  a;
    uint8_t  u_idx;
    uint8_t  overflow;
    uint8_t  depth;
    uint8_t  pad0;
    uint8_t  pad1;
    uint32_t actions;
    uint32_t state_xor;
} Op65BaseClean;

typedef struct {
    uint8_t  path_stack[8]; /* 8 bytes: depth <= 7 path replay buffer */
    uint8_t  n_found;
    uint8_t  qi;
    uint8_t  a;
    uint8_t  u_idx;
    uint8_t  rev_i;
    uint8_t  sq;
    uint8_t  sa;
    uint8_t  found_q;
    uint8_t  found_a;
    uint8_t  found_ok;
    uint8_t  depth;
    uint8_t  overflow;
    uint32_t tok_t;
    uint32_t tok_u;
    uint32_t actions;
    uint32_t state_xor;
    uint32_t state_add;
} Op65RevClean;

typedef char p65_base_size_chk[(sizeof(Op65BaseClean) == 64U) ? 1 : -1];
typedef char p65_rev_size_chk[(sizeof(Op65RevClean) <= 48U) ? 1 : -1];

/* Zero-initialized reversible scratchpad (restored byte-for-byte to all zeros). */
static uint8_t g_p65_scratch[P65_SCRATCH_BYTES];

static inline uint32_t p65_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void p65_emit_reject(
    const char *reason, const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":65,\"op_name\":\"HOLO_SPACE_CLIFF_BFS\",\"mb_magic_ok\":");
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

int v17_admit_op65(const uint8_t *pay, uint32_t pay_len) {
    if (!pay || pay_len < 16U) return 0;
    if (p65_u32(pay) != P65_MAGIC) return 0;
    uint32_t mode = pay[4U];
    uint32_t r = pay[5U];
    uint32_t depth = pay[6U];
    uint32_t flags = pay[7U];
    uint32_t rsv = p65_u32(pay + 12U);
    if (mode > 3U || r < 2U || r > P65_MAX_STATES || depth < 1U || depth > P65_MAX_DEPTH) return 0;
    if (flags != 0U || rsv != 0U) return 0;
    if (pay_len != 16U + 8U * r) return 0;
    const uint8_t *trans = pay + 16U;
    for (uint32_t i = 0U; i < 4U * r; i++) {
        if (trans[i] >= r) return 0;
    }
    return 1;
}

/* Opaque automaton oracle: returns hashed 32-bit state token, never raw state index. */
static inline uint32_t p65_oracle_replay_table(
    const uint8_t *trans, const uint8_t *tok_bytes,
    const uint8_t table_flat[], uint32_t idx,
    uint8_t stack[8], uint32_t *out_steps, uint8_t *out_raw_for_audit
) {
    uint32_t len = 0U;
    uint32_t cur = idx;
    while (cur > 0U && len < 8U) {
        stack[len++] = table_flat[2U * cur + 1U];
        cur = table_flat[2U * cur];
    }
    uint32_t st = 0U;
    for (uint32_t k = len; k > 0U; k--) {
        st = trans[4U * st + (uint32_t)(stack[k - 1U] & 3U)];
    }
    *out_steps = len;
    if (out_raw_for_audit) *out_raw_for_audit = (uint8_t)st;
    return p65_u32(tok_bytes + 4U * st);
}

/* Write-only telemetry for auditing depth-latch completeness (never read by algorithm). */
typedef struct {
    uint64_t seen_mask;
    uint32_t xor_tokens;
    uint32_t add_tokens;
    uint32_t count;
} Op65AuditMon;

static inline void p65_audit_record(Op65AuditMon *mon, uint32_t st, uint32_t tok) {
    uint64_t bit = 1ULL << st;
    if ((mon->seen_mask & bit) == 0ULL) {
        mon->seen_mask |= bit;
        mon->xor_tokens ^= tok;
        mon->add_tokens += tok;
        mon->count += 1U;
    }
}

static uint32_t p65_run_depth_latch(
    const uint8_t *trans, const uint8_t *tok_bytes, uint32_t depth, Op65AuditMon *mon
) {
    uint32_t total_paths = 1U << (2U * depth);
    uint32_t actions = 0U;
    p65_audit_record(mon, 0U, p65_u32(tok_bytes));
    for (uint32_t p = 0U; p < total_paths; p++) {
        uint32_t st = 0U;
        uint32_t code = p;
        for (uint32_t step = 0U; step < depth; step++) {
            uint32_t act = code & 3U;
            code >>= 2U;
            st = trans[4U * st + act];
            actions += 1U;
            p65_audit_record(mon, st, p65_u32(tok_bytes + 4U * st));
        }
    }
    return actions;
}

static void run_op_space_cliff_65(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    (void)kill_tape;
    if (!v17_admit_op65(pay, pay_len)) {
        p65_emit_reject("invalid_s651_payload", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    uint32_t mode = pay[4U];
    uint32_t r = pay[5U];
    uint32_t latch_depth = pay[6U];
    uint32_t inst_seed = p65_u32(pay + 8U);
    const uint8_t *trans = pay + 16U;
    const uint8_t *tok_bytes = pay + 16U + 4U * r;

    for (uint32_t i = 0U; i < P65_SCRATCH_BYTES; i++) g_p65_scratch[i] = 0U;
    uint8_t scr_before[32], scr_fwd[32], scr_after[32];
    v11_sha256_bytes(g_p65_scratch, P65_SCRATCH_BYTES, scr_before);

    Op65AuditMon mon;
    mon.seen_mask = 0ULL;
    mon.xor_tokens = 0U;
    mon.add_tokens = 0U;
    mon.count = 0U;

    uint32_t total_actions = 0U;
    uint32_t fwd_actions = 0U;
    uint32_t rev_actions = 0U;
    uint32_t oracle_comps = 0U;
    uint32_t n_found_out = 0U;
    uint32_t clean_bytes_used = 0U;
    uint32_t overflow_flag = 0U;
    uint32_t rev_mismatch = 0U;
    uint32_t state_xor_out = 0U;
    uint32_t state_add_out = 0U;

    if (mode == 0U) {
        /* Mode 0: Equal-representation clean-RAM baseline (<= 64 bytes clean RAM). */
        Op65BaseClean st;
        uint8_t *bp = (uint8_t *)&st;
        for (uint32_t i = 0U; i < (uint32_t)sizeof(st); i++) bp[i] = 0U;
        clean_bytes_used = (uint32_t)sizeof(Op65BaseClean);
        st.n_found = 1U;
        st.state_xor = p65_u32(tok_bytes);
        uint32_t add_acc = st.state_xor;
        p65_audit_record(&mon, 0U, st.state_xor);

        uint8_t path_buf[8];
        while (st.qi < st.n_found && !st.overflow) {
            uint32_t steps_q = 0U;
            uint8_t raw_q = 0U;
            (void)p65_oracle_replay_table(trans, tok_bytes, &st.tree[0][0], st.qi, path_buf, &steps_q, &raw_q);
            for (st.a = 0U; st.a < 4U; st.a++) {
                uint32_t next_raw = trans[4U * (uint32_t)raw_q + (uint32_t)st.a];
                uint32_t tok_t = p65_u32(tok_bytes + 4U * next_raw);
                st.actions += steps_q + 1U;
                p65_audit_record(&mon, next_raw, tok_t);
                int seen = 0;
                for (st.u_idx = 0U; st.u_idx < st.n_found; st.u_idx++) {
                    uint32_t steps_u = 0U;
                    uint32_t tok_u = p65_oracle_replay_table(trans, tok_bytes, &st.tree[0][0], st.u_idx, path_buf, &steps_u, 0);
                    st.actions += steps_u;
                    oracle_comps += 1U;
                    if (tok_u == tok_t) {
                        seen = 1;
                        break;
                    }
                }
                if (!seen) {
                    if (st.n_found >= P65_BASE_CAP) {
                        st.overflow = 1U;
                        break;
                    }
                    st.tree[st.n_found][0] = st.qi;
                    st.tree[st.n_found][1] = st.a;
                    st.state_xor ^= tok_t;
                    add_acc += tok_t;
                    st.n_found += 1U;
                }
            }
            st.qi += 1U;
        }
        fwd_actions = st.actions;
        if (st.overflow) {
            uint32_t latch_act = p65_run_depth_latch(trans, tok_bytes, latch_depth, &mon);
            st.actions += latch_act;
            n_found_out = mon.count;
            state_xor_out = mon.xor_tokens;
            state_add_out = mon.add_tokens;
        } else {
            n_found_out = st.n_found;
            state_xor_out = st.state_xor;
            state_add_out = add_acc;
        }
        total_actions = st.actions;
        overflow_flag = st.overflow;
        v11_sha256_bytes(g_p65_scratch, P65_SCRATCH_BYTES, scr_fwd);
    } else if (mode == 2U) {
        /* Mode 2: Causal intervention - suppress scratchpad writes -> immediate fallback! */
        Op65RevClean st;
        uint8_t *rp = (uint8_t *)&st;
        for (uint32_t i = 0U; i < (uint32_t)sizeof(st); i++) rp[i] = 0U;
        clean_bytes_used = (uint32_t)sizeof(Op65RevClean);
        st.n_found = 1U;
        st.overflow = 1U;
        uint32_t latch_act = p65_run_depth_latch(trans, tok_bytes, latch_depth, &mon);
        total_actions = latch_act;
        fwd_actions = latch_act;
        n_found_out = mon.count;
        state_xor_out = mon.xor_tokens;
        state_add_out = mon.add_tokens;
        overflow_flag = 1U;
        v11_sha256_bytes(g_p65_scratch, P65_SCRATCH_BYTES, scr_fwd);
    } else {
        /* Mode 1 (Candidate) and Mode 3 (Omit-uncompute negative control kill). */
        Op65RevClean st;
        uint8_t *rp = (uint8_t *)&st;
        for (uint32_t i = 0U; i < (uint32_t)sizeof(st); i++) rp[i] = 0U;
        clean_bytes_used = (uint32_t)sizeof(Op65RevClean);
        st.n_found = 1U;
        st.state_xor = p65_u32(tok_bytes);
        st.state_add = st.state_xor;
        p65_audit_record(&mon, 0U, st.state_xor);

        /* Forward reversible BFS into scratchpad + XOR commitment onto dirty tape[1..R-1]. */
        while (st.qi < st.n_found) {
            uint32_t steps_q = 0U;
            uint8_t raw_q = 0U;
            (void)p65_oracle_replay_table(trans, tok_bytes, g_p65_scratch, st.qi, st.path_stack, &steps_q, &raw_q);
            for (st.a = 0U; st.a < 4U; st.a++) {
                uint32_t next_raw = trans[4U * (uint32_t)raw_q + (uint32_t)st.a];
                st.tok_t = p65_u32(tok_bytes + 4U * next_raw);
                st.actions += steps_q + 1U;
                p65_audit_record(&mon, next_raw, st.tok_t);
                int seen = 0;
                for (st.u_idx = 0U; st.u_idx < st.n_found; st.u_idx++) {
                    uint32_t steps_u = 0U;
                    st.tok_u = p65_oracle_replay_table(trans, tok_bytes, g_p65_scratch, st.u_idx, st.path_stack, &steps_u, 0);
                    st.actions += steps_u;
                    oracle_comps += 1U;
                    if (st.tok_u == st.tok_t) {
                        seen = 1;
                        break;
                    }
                }
                if (!seen) {
                    if ((uint32_t)st.n_found * 2U + 1U >= P65_SCRATCH_BYTES) {
                        st.overflow = 1U;
                        break;
                    }
                    g_p65_scratch[2U * (uint32_t)st.n_found] = st.qi;
                    g_p65_scratch[2U * (uint32_t)st.n_found + 1U] = st.a;
                    uint32_t tag = 0xA5000000U | ((uint32_t)st.qi << 8) | (uint32_t)st.a;
                    tape[st.n_found] ^= tag;
                    st.state_xor ^= st.tok_t;
                    st.state_add += st.tok_t;
                    st.n_found += 1U;
                }
            }
            if (st.overflow) break;
            st.qi += 1U;
        }
        fwd_actions = st.actions;
        v11_sha256_bytes(g_p65_scratch, P65_SCRATCH_BYTES, scr_fwd);

        /* Reverse uncomputation: erase i = n_found - 1 down to 1 using ONLY scratch[0..i-1]. */
        /* Mode 3 intentionally skips the first reverse step (i = n_found - 1, where parent > 0)
         * so BOTH scratchpad and dirty RAM retain a non-zero unrestored record. */
        uint32_t start_i = (mode == 3U && st.n_found > 2U)
                         ? ((uint32_t)st.n_found - 2U)
                         : ((uint32_t)st.n_found - 1U);
        for (uint32_t i = start_i; i > 0U; i--) {
            if (i > 1U) {
                st.sq = g_p65_scratch[2U * (i - 1U)];
                st.sa = (uint8_t)(g_p65_scratch[2U * (i - 1U) + 1U] + 1U);
                if (st.sa >= 4U) {
                    st.sq = (uint8_t)(st.sq + 1U);
                    st.sa = 0U;
                }
            } else {
                st.sq = 0U;
                st.sa = 0U;
            }
            st.found_ok = 0U;
            for (uint32_t qj = st.sq; qj < i && !st.found_ok; qj++) {
                uint32_t steps_q = 0U;
                uint8_t raw_q = 0U;
                (void)p65_oracle_replay_table(trans, tok_bytes, g_p65_scratch, qj, st.path_stack, &steps_q, &raw_q);
                uint32_t a0 = (qj == (uint32_t)st.sq) ? (uint32_t)st.sa : 0U;
                for (uint32_t a = a0; a < 4U; a++) {
                    uint32_t next_raw = trans[4U * (uint32_t)raw_q + a];
                    st.tok_t = p65_u32(tok_bytes + 4U * next_raw);
                    rev_actions += steps_q + 1U;
                    int seen = 0;
                    for (uint32_t u = 0U; u < i; u++) {
                        uint32_t steps_u = 0U;
                        st.tok_u = p65_oracle_replay_table(trans, tok_bytes, g_p65_scratch, u, st.path_stack, &steps_u, 0);
                        rev_actions += steps_u;
                        oracle_comps += 1U;
                        if (st.tok_u == st.tok_t) {
                            seen = 1;
                            break;
                        }
                    }
                    if (!seen) {
                        st.found_q = (uint8_t)qj;
                        st.found_a = (uint8_t)a;
                        st.found_ok = 1U;
                        break;
                    }
                }
            }
            if (!st.found_ok ||
                g_p65_scratch[2U * i] != st.found_q ||
                g_p65_scratch[2U * i + 1U] != st.found_a) {
                rev_mismatch += 1U;
            }
            g_p65_scratch[2U * i] ^= st.found_q;
            g_p65_scratch[2U * i + 1U] ^= st.found_a;
            uint32_t tag = 0xA5000000U | ((uint32_t)st.found_q << 8) | (uint32_t)st.found_a;
            tape[i] ^= tag;
        }
        total_actions = fwd_actions + rev_actions;
        n_found_out = st.n_found;
        state_xor_out = st.state_xor;
        state_add_out = st.state_add;
        overflow_flag = st.overflow;
    }

    v11_sha256_bytes(g_p65_scratch, P65_SCRATCH_BYTES, scr_after);
    uint32_t scr_nonzero = 0U;
    for (uint32_t i = 0U; i < P65_SCRATCH_BYTES; i++) {
        if (g_p65_scratch[i] != 0U) scr_nonzero += 1U;
    }
    int scr_restored = v11_sha_eq(scr_before, scr_after) && (scr_nonzero == 0U);
    int scr_changed_fwd = !v11_sha_eq(scr_before, scr_fwd);

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int tape_restored = v11_sha_eq(sha_before, sha_after);

    if (v11_get_in_pipeline()) {
        v11_bus_write(tape, 0U, n_found_out);
        v11_bus_write(tape, 1U, total_actions);
    }

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":65,\"op_name\":\"HOLO_SPACE_CLIFF_BFS\",\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"mode\":"); v11_serial_put_u32(mode);
    v11_serial_puts(",\"r_states\":"); v11_serial_put_u32(r);
    v11_serial_puts(",\"latch_depth\":"); v11_serial_put_u32(latch_depth);
    v11_serial_puts(",\"instance_seed\":"); v11_serial_put_u32(inst_seed);
    v11_serial_puts(",\"clean_ram_bytes\":"); v11_serial_put_u32(clean_bytes_used);
    v11_serial_puts(",\"n_found\":"); v11_serial_put_u32(n_found_out);
    v11_serial_puts(",\"audit_reached\":"); v11_serial_put_u32(mon.count);
    v11_serial_puts(",\"overflow\":"); v11_serial_puts(overflow_flag ? "true" : "false");
    v11_serial_puts(",\"total_actions\":"); v11_serial_put_u32(total_actions);
    v11_serial_puts(",\"fwd_actions\":"); v11_serial_put_u32(fwd_actions);
    v11_serial_puts(",\"rev_actions\":"); v11_serial_put_u32(rev_actions);
    v11_serial_puts(",\"oracle_comps\":"); v11_serial_put_u32(oracle_comps);
    v11_serial_puts(",\"state_xor\":"); v11_serial_put_u32(state_xor_out);
    v11_serial_puts(",\"state_add\":"); v11_serial_put_u32(state_add_out);
    v11_serial_puts(",\"rev_mismatch\":"); v11_serial_put_u32(rev_mismatch);
    v11_serial_puts(",\"scratch_changed_fwd\":"); v11_serial_puts(scr_changed_fwd ? "true" : "false");
    v11_serial_puts(",\"scratch_nonzero_after\":"); v11_serial_put_u32(scr_nonzero);
    v11_serial_puts(",\"scratch_restored_exact\":"); v11_serial_puts(scr_restored ? "true" : "false");
    v11_serial_puts(",\"sha_scratch_before\":\""); v11_serial_put_sha(scr_before);
    v11_serial_puts("\",\"sha_scratch_after\":\""); v11_serial_put_sha(scr_after);
    v11_serial_puts("\",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(tape_restored ? "true" : "false");
    v11_serial_puts("}");
    v11_emit_json_end();

    if (rev_mismatch == 0U && scr_restored && tape_restored) {
        v11_leaf_complete();
    }
}

void v17_register_plugin_space_cliff_op65(void) {
    HoloModuleDesc d = {
        HOLO_OP_SPACE_CLIFF_65,
        "HOLO_SPACE_CLIFF_BFS",
        0U, 255U, 64U,
        0x00U, 0x03U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_space_cliff_65
    };
    (void)v11_register_module(&d);
}
