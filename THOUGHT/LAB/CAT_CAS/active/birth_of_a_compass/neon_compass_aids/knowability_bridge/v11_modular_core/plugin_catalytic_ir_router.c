/*
 * plugin_catalytic_ir_router.c - Swappable V12 Core Container: OP 44 (HOLO_CATALYTIC_IR_ROUTER)
 *
 * Implements Learn.md Priorities 16 & 19 (Self-Composing Catalytic Bytecode / IR Runtime):
 *   - Compact fixed-size binary IR graph (max 16 nodes, max 16 dynamic steps -> guaranteed halting!)
 *   - Strict Pre-Node-0 Fail-Closed Validator across ALL declared nodes (INCLUDING untaken /
 *     fallback branches!): verifies every node's opcode registration (blocking 0, 18, 44,
 *     0x4E454F0B), dirty-RAM bounds < 4000, return policy == EXACT_SHA256, jump targets,
 *     predicate bounds, payload slices, AND HoloCapV11 FIPS 180-4 SHA-256 seals BEFORE Node 0 runs!
 *   - Dynamic in-guest bus-predicated branching on live 8-word dirty-RAM bus (tape[4000..4007])
 *     with immediate dirty-node halt after every executed node and exact full-RAM uncomputation!
 */

#include "holo_v11_abi.h"

#define P44_IR_MAGIC      0x52493434U  /* "44IR" */
#define P44_MAX_NODES     16U
#define P44_MAX_STEPS     16U
#define P44_HALT_NODE     0xFFU
#define P44_NOP_BRANCH_OP 0xFFFFFFFEU  /* Pure control-flow bus branch node (no leaf side effects) */

/* Predicate kinds evaluated against ((bus[pred_slot] >> pred_shift) & pred_mask) vs pred_val */
#define P44_PRED_ALWAYS   0U
#define P44_PRED_EQ       1U
#define P44_PRED_GE       2U
#define P44_PRED_LT       3U
#define P44_PRED_MASK_NZ  4U
#define P44_PRED_NE       5U

typedef struct {
    uint32_t magic;       /*  0.. 3: P44_IR_MAGIC */
    uint32_t version;     /*  4.. 7: 1 */
    uint16_t n_nodes;     /*  8.. 9: 1..16 */
    uint16_t max_steps;   /* 10..11: 1..16 */
    uint16_t entry_node;  /* 12..13: 0..n_nodes-1 */
    uint16_t flags;       /* 14..15: reserved */
} P44IrHeader;
_Static_assert(sizeof(P44IrHeader) == 16U, "P44IrHeader must be 16 bytes");

typedef struct {
    uint32_t opcode;      /*  0.. 3: registered leaf opcode */
    uint32_t pay_off;     /*  4.. 7: byte offset into payload body */
    uint32_t pay_len;     /*  8..11: byte length of node payload */
    uint32_t pred_mask;   /* 12..15: mask applied after pred_shift */
    uint32_t pred_val;    /* 16..19: comparison constant */
    uint8_t  pred_kind;   /* 20:     0..5 */
    uint8_t  pred_slot;   /* 21:     0..7 */
    uint8_t  pred_shift;  /* 22:     0..31 */
    uint8_t  next_true;   /* 23:     0..n_nodes-1 or 0xFF=HALT */
    uint8_t  next_false;  /* 24:     0..n_nodes-1 or 0xFF=HALT */
    uint8_t  reserved[7]; /* 25..31: zero */
} P44IrNode;
_Static_assert(sizeof(P44IrNode) == 32U, "P44IrNode must be 32 bytes");

static void p44_copy(void *dst, const void *src, uint32_t n) {
    uint8_t *d = (uint8_t *)dst; const uint8_t *s = (const uint8_t *)src;
    for (uint32_t i = 0U; i < n; i++) d[i] = s[i];
}

static int p44_eval_pred(const P44IrNode *nd, uint32_t bus_val) {
    uint32_t v = (bus_val >> nd->pred_shift) & nd->pred_mask;
    switch (nd->pred_kind) {
        case P44_PRED_ALWAYS:  return 1;
        case P44_PRED_EQ:      return (v == nd->pred_val) ? 1 : 0;
        case P44_PRED_GE:      return (v >= nd->pred_val) ? 1 : 0;
        case P44_PRED_LT:      return (v <  nd->pred_val) ? 1 : 0;
        case P44_PRED_MASK_NZ: return ((v & nd->pred_val) != 0U) ? 1 : 0;
        case P44_PRED_NE:      return (v != nd->pred_val) ? 1 : 0;
        default:               return 0;
    }
}

static int p44_preflight_validate(
    const uint8_t *pay, uint32_t pay_len,
    P44IrHeader *out_hdr, P44IrNode out_nodes[P44_MAX_NODES],
    uint32_t *out_body_off, uint32_t *out_fail_node, const char **out_reason
) {
    if (pay_len < sizeof(P44IrHeader)) { *out_fail_node = 0U; *out_reason = "short_ir_header"; return 0; }
    p44_copy(out_hdr, pay, sizeof(P44IrHeader));
    if (out_hdr->magic != P44_IR_MAGIC || out_hdr->version != 1U) {
        *out_fail_node = 0U; *out_reason = "bad_ir_magic_or_version"; return 0;
    }
    if (out_hdr->n_nodes == 0U || out_hdr->n_nodes > P44_MAX_NODES) {
        *out_fail_node = 0U; *out_reason = "bad_ir_node_count"; return 0;
    }
    if (out_hdr->max_steps == 0U || out_hdr->max_steps > P44_MAX_STEPS) {
        *out_fail_node = 0U; *out_reason = "bad_ir_max_steps"; return 0;
    }
    if (out_hdr->entry_node >= out_hdr->n_nodes) {
        *out_fail_node = 0U; *out_reason = "bad_ir_entry_node"; return 0;
    }
    uint32_t table_bytes = (uint32_t)out_hdr->n_nodes * (uint32_t)sizeof(P44IrNode);
    uint32_t body_off = (uint32_t)sizeof(P44IrHeader) + table_bytes;
    if (body_off > pay_len) { *out_fail_node = 0U; *out_reason = "truncated_ir_node_table"; return 0; }
    uint32_t body_len = pay_len - body_off;

    for (uint32_t i = 0U; i < out_hdr->n_nodes; i++) {
        p44_copy(&out_nodes[i], pay + sizeof(P44IrHeader) + i * sizeof(P44IrNode), sizeof(P44IrNode));
        const P44IrNode *nd = &out_nodes[i];
        if (nd->opcode == 0U || nd->opcode == HOLO_OP_PIPELINE ||
            nd->opcode == HOLO_OP_IR_ROUTER || nd->opcode == HOLO_OP_NEO_UART_RESERVED) {
            *out_fail_node = i; *out_reason = "forbidden_ir_opcode"; return 0;
        }
        const HoloModuleDesc *m = (nd->opcode == P44_NOP_BRANCH_OP) ? 0 : v11_find_module(nd->opcode);
        if (nd->opcode != P44_NOP_BRANCH_OP) {
            if (!m || !m->fn) { *out_fail_node = i; *out_reason = "unregistered_ir_opcode"; return 0; }
            if (m->range_hi >= HOLO_V11_BUS_BASE || m->return_policy != HOLO_RET_EXACT_SHA256) {
                *out_fail_node = i; *out_reason = "invalid_ir_module_policy"; return 0;
            }
        }
        if (nd->pay_off > body_len || nd->pay_len > body_len - nd->pay_off) {
            *out_fail_node = i; *out_reason = "out_of_bounds_ir_payload"; return 0;
        }
        if (nd->pred_kind > P44_PRED_NE || nd->pred_slot >= HOLO_V11_BUS_WORDS || nd->pred_shift >= 32U) {
            *out_fail_node = i; *out_reason = "invalid_ir_predicate"; return 0;
        }
        if (nd->next_true != P44_HALT_NODE && nd->next_true >= out_hdr->n_nodes) {
            *out_fail_node = i; *out_reason = "out_of_bounds_next_true"; return 0;
        }
        if (nd->next_false != P44_HALT_NODE && nd->next_false >= out_hdr->n_nodes) {
            *out_fail_node = i; *out_reason = "out_of_bounds_next_false"; return 0;
        }
        /* Validate EVERY declared node's HoloCapV11 SHA-256 BEFORE Node 0 runs (even untaken branches!) */
        if (m && m->cap_policy != HOLO_CAP_POLICY_NONE && m->cap_policy != HOLO_CAP_POLICY_CAP10) {
            *out_fail_node = i; *out_reason = "unknown_ir_cap_policy"; return 0;
        }
        if (m && m->cap_policy == HOLO_CAP_POLICY_CAP10) {
            uint32_t cap_off = (uint32_t)m->cap_payload_off;
            if (nd->pay_len < HOLO_V11_CAP10_BYTES || cap_off > nd->pay_len - HOLO_V11_CAP10_BYTES) {
                *out_fail_node = i; *out_reason = "short_ir_capsule_payload"; return 0;
            }
            HoloCapV11 cap;
            uint8_t chk[32];
            p44_copy(&cap, pay + body_off + nd->pay_off + cap_off, HOLO_V11_CAP10_BYTES);
            if ((cap.flags & ~7U) != 0U || !v11_verify_cap11(&cap, chk)) {
                *out_fail_node = i; *out_reason = "tampered_ir_capsule_preflight"; return 0;
            }
        }
    }
    *out_body_off = body_off;
    *out_fail_node = 0U;
    *out_reason = "ok";
    return 1;
}

void run_op_catalytic_ir_router_v12(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    P44IrHeader hdr;
    P44IrNode nodes[P44_MAX_NODES];
    uint32_t body_off = 0U, fail_node = 0U;
    const char *fail_reason = "ok";

    if (!p44_preflight_validate(pay, pay_len, &hdr, nodes, &body_off, &fail_node, &fail_reason)) {
        uint8_t sha_after[32];
        v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, HOLO_V11_TAPE_BYTES, sha_after);
        v11_serial_puts("QEMU_JSON_BEGIN\n{\"opcode\":44,\"op_name\":\"HOLO_CATALYTIC_IR_ROUTER\",\"mb_magic_ok\":");
        v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
        v11_serial_puts(",\"abi_version\":"); v11_serial_put_u32(HOLO_V11_ABI_VERSION);
        v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
        v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
        v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
        v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
        v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(HOLO_V11_TAPE_BYTES);
        v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
        v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
        v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(v11_sha_eq(sha_before, sha_after) ? "true" : "false");
        v11_serial_puts(",\"preflight_ok\":false,\"preflight_rejected_node\":"); v11_serial_put_u32(fail_node);
        v11_serial_puts(",\"preflight_reason\":\""); v11_serial_puts(fail_reason);
        v11_serial_puts("\",\"nodes_executed\":0,\"nodes_restored\":0}\nQEMU_JSON_END\n");
        return;
    }

    static uint32_t p44_shadow_work[HOLO_V11_BUS_BASE];
    static uint32_t p44_shadow_bus[HOLO_V11_BUS_WORDS];
    uint8_t sha_work_before[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, HOLO_V11_WORK_BYTES, sha_work_before);
    for (uint32_t i = 0U; i < HOLO_V11_BUS_BASE; i++) p44_shadow_work[i] = tape[i];
    for (uint32_t i = 0U; i < HOLO_V11_BUS_WORDS; i++) {
        p44_shadow_bus[i] = tape[HOLO_V11_BUS_BASE + i];
        v11_set_bus_base(i, p44_shadow_bus[i]);
    }

    uint8_t trace_sha[32];
    p44_copy(trace_sha, sha_before, 32U);
    uint32_t exec_nodes[P44_MAX_STEPS], exec_ops[P44_MAX_STEPS], exec_branch[P44_MAX_STEPS];
    uint32_t step_bus[P44_MAX_STEPS][8];
    uint32_t steps = 0U, restored_cnt = 0U;
    int stopped_on_dirty = 0;
    int bus_mask_viol = 0;
    int step_cap_hit = 0;
    uint32_t cur = hdr.entry_node;

    v11_set_in_pipeline(1);
    while (cur != P44_HALT_NODE && steps < hdr.max_steps) {
        const P44IrNode *nd = &nodes[cur];
        exec_nodes[steps] = cur;
        exec_ops[steps]   = nd->opcode;
        uint32_t bus_pre[8];
        for (uint32_t b = 0U; b < 8U; b++) bus_pre[b] = v11_bus_read(tape, b);

        const HoloModuleDesc *m = 0;
        if (nd->opcode != P44_NOP_BRANCH_OP) {
            m = v11_find_module(nd->opcode);
            m->fn(tape, kill_tape, pay + body_off + nd->pay_off, nd->pay_len,
                  sha_work_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        }

        uint8_t sha_work_mid[32];
        v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, HOLO_V11_WORK_BYTES, sha_work_mid);
        int clean = v11_sha_eq(sha_work_before, sha_work_mid);
        if (m) {
            uint8_t bus_chg = 0U;
            for (uint32_t b = 0U; b < 8U; b++) {
                if (v11_bus_read(tape, b) != bus_pre[b]) bus_chg |= (uint8_t)(1U << b);
            }
            if ((bus_chg & (uint8_t)(~m->bus_write_mask)) != 0U) {
                bus_mask_viol = 1;
                clean = 0;
            }
        }
        if (clean) {
            restored_cnt++;
        } else {
            for (uint32_t i = 0U; i < HOLO_V11_BUS_BASE; i++) tape[i] = p44_shadow_work[i];
        }

        uint32_t bval = v11_bus_read(tape, nd->pred_slot);
        int taken = p44_eval_pred(nd, bval);
        exec_branch[steps] = (uint32_t)taken;

        uint8_t cbuf[108];
        p44_copy(cbuf, trace_sha, 32U);
        cbuf[32] = (uint8_t)(steps & 0xFFU);        cbuf[33] = (uint8_t)(cur & 0xFFU);
        cbuf[34] = (uint8_t)(taken & 0xFFU);        cbuf[35] = (uint8_t)(clean & 0xFFU);
        cbuf[36] = (uint8_t)(nd->opcode & 0xFFU);        cbuf[37] = (uint8_t)((nd->opcode >> 8) & 0xFFU);
        cbuf[38] = (uint8_t)((nd->opcode >> 16) & 0xFFU); cbuf[39] = (uint8_t)((nd->opcode >> 24) & 0xFFU);
        p44_copy(cbuf + 40U, sha_work_mid, 32U);
        for (uint32_t b = 0U; b < 8U; b++) {
            uint32_t v = v11_bus_read(tape, b);
            step_bus[steps][b] = v;
            cbuf[72U + 4U * b + 0U] = (uint8_t)(v & 0xFFU);
            cbuf[72U + 4U * b + 1U] = (uint8_t)((v >> 8) & 0xFFU);
            cbuf[72U + 4U * b + 2U] = (uint8_t)((v >> 16) & 0xFFU);
            cbuf[72U + 4U * b + 3U] = (uint8_t)((v >> 24) & 0xFFU);
        }
        cbuf[104] = nd->next_true; cbuf[105] = nd->next_false; cbuf[106] = 0U; cbuf[107] = 0U;
        v11_sha256_bytes(cbuf, 108U, trace_sha);

        steps++;
        if (!clean) { stopped_on_dirty = 1; break; }
        cur = taken ? nd->next_true : nd->next_false;
    }
    if (cur != P44_HALT_NODE && !stopped_on_dirty) step_cap_hit = 1;

    uint32_t final_bus[8];
    for (uint32_t i = 0U; i < 8U; i++) {
        final_bus[i] = v11_bus_read(tape, i);
        tape[HOLO_V11_BUS_BASE + i] = p44_shadow_bus[i];
    }
    v11_set_in_pipeline(0);

    uint8_t sha_after[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, HOLO_V11_TAPE_BYTES, sha_after);
    int restored_exact = v11_sha_eq(sha_before, sha_after);

    v11_serial_puts("QEMU_JSON_BEGIN\n{\"opcode\":44,\"op_name\":\"HOLO_CATALYTIC_IR_ROUTER\",\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"abi_version\":"); v11_serial_put_u32(HOLO_V11_ABI_VERSION);
    v11_serial_puts(",\"preflight_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(HOLO_V11_TAPE_BYTES);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored_exact ? "true" : "false");
    v11_serial_puts(",\"n_declared_nodes\":"); v11_serial_put_u32(hdr.n_nodes);
    v11_serial_puts(",\"nodes_executed\":"); v11_serial_put_u32(steps);
    v11_serial_puts(",\"nodes_restored\":"); v11_serial_put_u32(restored_cnt);
    v11_serial_puts(",\"stopped_on_dirty_node\":"); v11_serial_puts(stopped_on_dirty ? "true" : "false");
    v11_serial_puts(",\"bus_mask_violation\":"); v11_serial_puts(bus_mask_viol ? "true" : "false");
    v11_serial_puts(",\"step_cap_hit\":"); v11_serial_puts(step_cap_hit ? "true" : "false");
    v11_serial_puts(",\"executed_nodes\":[");
    for (uint32_t s = 0U; s < steps; s++) { if (s) v11_serial_putc(','); v11_serial_put_u32(exec_nodes[s]); }
    v11_serial_puts("],\"executed_opcodes\":[");
    for (uint32_t s = 0U; s < steps; s++) { if (s) v11_serial_putc(','); v11_serial_put_u32(exec_ops[s]); }
    v11_serial_puts("],\"branch_decisions\":[");
    for (uint32_t s = 0U; s < steps; s++) { if (s) v11_serial_putc(','); v11_serial_put_u32(exec_branch[s]); }
    v11_serial_puts("],\"final_bus\":[");
    for (uint32_t b = 0U; b < 8U; b++) { if (b) v11_serial_putc(','); v11_serial_put_u32(final_bus[b]); }
    v11_serial_puts("],\"step_bus_snapshots\":[");
    for (uint32_t s = 0U; s < steps; s++) {
        if (s) v11_serial_putc(',');
        v11_serial_putc('[');
        for (uint32_t b = 0U; b < 8U; b++) { if (b) v11_serial_putc(','); v11_serial_put_u32(step_bus[s][b]); }
        v11_serial_putc(']');
    }
    v11_serial_puts("],\"in_guest_ir_trace_sha256\":\""); v11_serial_put_sha(trace_sha);
    v11_serial_puts("\"}\nQEMU_JSON_END\n");
}
