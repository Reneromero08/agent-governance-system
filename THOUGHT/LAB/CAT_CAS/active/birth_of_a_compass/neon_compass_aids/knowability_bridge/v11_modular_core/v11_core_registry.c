/*
 * v11_core_registry.c - Frozen Modular Bare-Metal V11 Kernel Core!
 *
 * Implements:
 *   - Explicit HoloModuleDesc registration table (v11_register_module / v11_find_module)
 *   - Fail-closed pre-Stage-0 pipeline admission validator (validates ALL stages'
 *     opcode registration, exclusive dirty-RAM ranges < 4000, return policy, AND
 *     incoming HoloCapV11 FIPS 180-4 SHA-256 seals BEFORE Stage 0 executes!)
 *   - OP 18 (Universal Self-Steering Multi-Stage Pipeline Shell with preflight gate)
 *   - OP 42 (HOLO_REGISTRY_INTROSPECT: emits live module registry & ABI contract)
 *   - kmain() entry point preserving 100% of V10's Multiboot & .holo v1.4.0 framing.
 */

#include "holo_v11_abi.h"

#define V11_MAX_MODULES 64U

typedef struct {
    uint32_t flags, mem_lower, mem_upper, boot_device, cmdline, mods_count, mods_addr;
} v11_mb_info_t;

typedef struct {
    uint32_t mod_start, mod_end, string, reserved;
} v11_mb_mod_t;

typedef struct {
    uint8_t  magic[8];
    uint32_t version;
    uint32_t opcode;
    uint32_t flags;
    uint32_t payload_bytes;
    uint8_t  holo_json_sha[32];
    uint32_t tape_seed;
    uint32_t reserved;
} v11_pkt_hdr_t;
_Static_assert(sizeof(v11_pkt_hdr_t) == 64U, "v11_pkt_hdr_t must match V10/NEO 64B HOLO140 header");

static HoloModuleDesc g_v11_mods[V11_MAX_MODULES];
static uint32_t       g_v11_nmods = 0U;

static inline uint32_t c_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static void c_memcpy(void *dst, const void *src, uint32_t n) {
    uint8_t *d = (uint8_t *)dst; const uint8_t *s = (const uint8_t *)src;
    for (uint32_t i = 0U; i < n; i++) d[i] = s[i];
}

int v11_register_module(const HoloModuleDesc *desc) {
    if (!desc || !desc->fn || desc->opcode == 0U ||
        desc->opcode == HOLO_OP_PIPELINE ||
        desc->opcode == HOLO_OP_IR_ROUTER ||
        desc->opcode == HOLO_OP_NEO_UART_RESERVED) return 0;
    if (desc->range_hi >= HOLO_V11_BUS_BASE || desc->range_lo > desc->range_hi) return 0;
    if (desc->return_policy != HOLO_RET_EXACT_SHA256) return 0;
    for (uint32_t i = 0U; i < g_v11_nmods; i++) {
        if (g_v11_mods[i].opcode == desc->opcode) { g_v11_mods[i] = *desc; return 1; }
    }
    if (g_v11_nmods >= V11_MAX_MODULES) return 0;
    g_v11_mods[g_v11_nmods++] = *desc;
    return 1;
}

const HoloModuleDesc *v11_find_module(uint32_t opcode) {
    for (uint32_t i = 0U; i < g_v11_nmods; i++) {
        if (g_v11_mods[i].opcode == opcode) return &g_v11_mods[i];
    }
    return 0;
}

uint32_t v11_module_count(void) { return g_v11_nmods; }
const HoloModuleDesc *v11_module_at(uint32_t idx) { return (idx < g_v11_nmods) ? &g_v11_mods[idx] : 0; }

/* OP 42: Introspect live V11 modular registry (NEO & host self-check!) */
static void run_op_registry_introspect(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    (void)tape; (void)kill_tape; (void)pay; (void)pay_len;
    uint8_t sha_after[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES, sha_after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":42,\"op_name\":\"HOLO_REGISTRY_INTROSPECT\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"abi_version\":"); v11_serial_put_u32(HOLO_V11_ABI_VERSION);
    v11_serial_puts(",\"tape_addr\":"); v11_serial_put_u32(HOLO_V11_TAPE_ADDR);
    v11_serial_puts(",\"bus_base\":"); v11_serial_put_u32(HOLO_V11_BUS_BASE);
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(HOLO_V11_TAPE_BYTES);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(v11_sha_eq(sha_before, sha_after) ? "true" : "false");
    v11_serial_puts(",\"n_registered_modules\":"); v11_serial_put_u32(g_v11_nmods);
    v11_serial_puts(",\"modules\":[");
    for (uint32_t i = 0U; i < g_v11_nmods; i++) {
        const HoloModuleDesc *m = &g_v11_mods[i];
        if (i) v11_serial_putc(',');
        v11_serial_puts("{\"op\":"); v11_serial_put_u32(m->opcode);
        v11_serial_puts(",\"name\":\""); v11_serial_puts(m->name);
        v11_serial_puts("\",\"lo\":"); v11_serial_put_u32(m->range_lo);
        v11_serial_puts(",\"hi\":"); v11_serial_put_u32(m->range_hi);
        v11_serial_puts(",\"sc\":"); v11_serial_put_u32(m->scratch_bound);
        v11_serial_puts(",\"br\":"); v11_serial_put_u32(m->bus_read_mask);
        v11_serial_puts(",\"bw\":"); v11_serial_put_u32(m->bus_write_mask);
        v11_serial_puts(",\"cp\":"); v11_serial_put_u32(m->cap_policy);
        v11_serial_putc('}');
    }
    v11_serial_puts("]}");
    v11_emit_json_end();
}

/* Fail-closed pre-Stage-0 admission check across ALL stages in an OP 18 pipeline */
static int v11_preflight_validate_pipeline(
    const uint8_t *pay, uint32_t pay_len,
    uint32_t *out_n_stages, uint32_t *out_fail_stage, const char **out_reason
) {
    if (pay_len < 4U) { *out_fail_stage = 0U; *out_reason = "short_pipeline_header"; return 0; }
    uint32_t n_stages = c_rd_u32(pay + 0U);
    if (n_stages == 0U || n_stages > 16U) { *out_fail_stage = 0U; *out_reason = "bad_stage_count"; return 0; }
    uint32_t pos = 4U;
    for (uint32_t s = 0U; s < n_stages; s++) {
        if (pos + 8U > pay_len) { *out_fail_stage = s; *out_reason = "truncated_stage_hdr"; return 0; }
        uint32_t sub_op  = c_rd_u32(pay + pos); pos += 4U;
        uint32_t sub_len = c_rd_u32(pay + pos); pos += 4U;
        if (pos + sub_len > pay_len) { *out_fail_stage = s; *out_reason = "truncated_stage_body"; return 0; }
        const HoloModuleDesc *m = v11_find_module(sub_op);
        if (!m) { *out_fail_stage = s; *out_reason = "unregistered_opcode"; return 0; }
        if (m->range_hi >= HOLO_V11_BUS_BASE || m->return_policy != HOLO_RET_EXACT_SHA256) {
            *out_fail_stage = s; *out_reason = "invalid_module_policy"; return 0;
        }
        if (m->cap_policy == HOLO_CAP_POLICY_CAP10) {
            if (sub_len < (uint32_t)m->cap_payload_off + HOLO_V11_CAP10_BYTES) {
                *out_fail_stage = s; *out_reason = "short_capsule_payload"; return 0;
            }
            HoloCapV11 cap;
            uint8_t chk[32];
            c_memcpy(&cap, pay + pos + m->cap_payload_off, HOLO_V11_CAP10_BYTES);
            if (!v11_verify_cap11(&cap, chk)) {
                *out_fail_stage = s; *out_reason = "tampered_parent_capsule_preflight"; return 0;
            }
        }
        pos += (sub_len + 3U) & ~3U;
    }
    *out_n_stages = n_stages;
    *out_fail_stage = 0U;
    *out_reason = "ok";
    return 1;
}

static void run_op_holo_pipeline_v11(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint32_t n_stages = 0U, fail_stage = 0U;
    const char *fail_reason = "ok";
    if (!v11_preflight_validate_pipeline(pay, pay_len, &n_stages, &fail_stage, &fail_reason)) {
        uint8_t sha_after[32];
        v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, HOLO_V11_TAPE_BYTES, sha_after);
        v11_serial_puts("QEMU_JSON_BEGIN\n{\"opcode\":18,\"op_name\":\"HOLO_SELF_STEERING_MULTI_STAGE_PIPELINE\",\"mb_magic_ok\":true");
        v11_serial_puts(",\"abi_version\":"); v11_serial_put_u32(HOLO_V11_ABI_VERSION);
        v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
        v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
        v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
        v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
        v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(HOLO_V11_TAPE_BYTES);
        v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
        v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
        v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(v11_sha_eq(sha_before, sha_after) ? "true" : "false");
        v11_serial_puts(",\"preflight_ok\":false,\"preflight_rejected_stage\":"); v11_serial_put_u32(fail_stage);
        v11_serial_puts(",\"preflight_reason\":\""); v11_serial_puts(fail_reason);
        v11_serial_puts("\",\"stages_ok\":0,\"stages_restored\":0}\nQEMU_JSON_END\n");
        return;
    }

    uint32_t pos = 4U;
    uint8_t sha_work_before[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, HOLO_V11_WORK_BYTES, sha_work_before);
    for (uint32_t i = 0U; i < 8U; i++) v11_set_bus_base(i, tape[HOLO_V11_BUS_BASE + i]);

    uint8_t chain_sha[32];
    c_memcpy(chain_sha, sha_before, 32U);
    uint32_t stage_ops[16], stage_bus_snaps[16][8];
    uint32_t stages_ok = 0U, stages_restored = 0U;
    int bus_live_in_ram = 0;
    int stopped_on_dirty = 0;

    v11_set_in_pipeline(1);
    for (uint32_t s = 0U; s < n_stages; s++) {
        uint32_t sub_op  = c_rd_u32(pay + pos); pos += 4U;
        uint32_t sub_len = c_rd_u32(pay + pos); pos += 4U;
        stage_ops[s] = sub_op;
        const HoloModuleDesc *m = v11_find_module(sub_op);
        if (m && m->fn) {
            m->fn(tape, kill_tape, pay + pos, sub_len, sha_work_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            stages_ok++;
        }
        pos += (sub_len + 3U) & ~3U;

        uint8_t sha_work_mid[32];
        v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, HOLO_V11_WORK_BYTES, sha_work_mid);
        int stage_clean = v11_sha_eq(sha_work_before, sha_work_mid);
        if (stage_clean) stages_restored++;

        uint8_t cbuf[104];
        c_memcpy(cbuf, chain_sha, 32U);
        cbuf[32] = (uint8_t)(s & 0xFFU);         cbuf[33] = (uint8_t)((s >> 8) & 0xFFU);
        cbuf[34] = (uint8_t)((s >> 16) & 0xFFU); cbuf[35] = (uint8_t)((s >> 24) & 0xFFU);
        cbuf[36] = (uint8_t)(sub_op & 0xFFU);         cbuf[37] = (uint8_t)((sub_op >> 8) & 0xFFU);
        cbuf[38] = (uint8_t)((sub_op >> 16) & 0xFFU); cbuf[39] = (uint8_t)((sub_op >> 24) & 0xFFU);
        c_memcpy(cbuf + 40U, sha_work_mid, 32U);
        for (uint32_t b = 0U; b < 8U; b++) {
            uint32_t v = v11_bus_read(tape, b);
            stage_bus_snaps[s][b] = v;
            cbuf[72U + 4U * b + 0U] = (uint8_t)(v & 0xFFU);
            cbuf[72U + 4U * b + 1U] = (uint8_t)((v >> 8) & 0xFFU);
            cbuf[72U + 4U * b + 2U] = (uint8_t)((v >> 16) & 0xFFU);
            cbuf[72U + 4U * b + 3U] = (uint8_t)((v >> 24) & 0xFFU);
        }
        v11_sha256_bytes(cbuf, 104U, chain_sha);

        if (stage_bus_snaps[s][0] == HOLO_V11_BUS_MAGIC) {
            uint8_t sha_full_mid[32];
            v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, HOLO_V11_TAPE_BYTES, sha_full_mid);
            if (!v11_sha_eq(sha_before, sha_full_mid)) bus_live_in_ram = 1;
        }
        if (!stage_clean) {
            stopped_on_dirty = 1;
            break;
        }
    }

    uint32_t final_bus[8];
    for (uint32_t i = 0U; i < 8U; i++) {
        final_bus[i] = v11_bus_read(tape, i);
        uint32_t delta = tape[HOLO_V11_BUS_BASE + i] ^ v11_get_bus_base(i);
        tape[HOLO_V11_BUS_BASE + i] ^= delta;
    }
    v11_set_in_pipeline(0);

    uint8_t sha_after[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, HOLO_V11_TAPE_BYTES, sha_after);
    int restored_exact = v11_sha_eq(sha_before, sha_after);

    v11_serial_puts("QEMU_JSON_BEGIN\n{\"opcode\":18,\"op_name\":\"HOLO_SELF_STEERING_MULTI_STAGE_PIPELINE\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"abi_version\":"); v11_serial_put_u32(HOLO_V11_ABI_VERSION);
    v11_serial_puts(",\"preflight_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(HOLO_V11_TAPE_BYTES);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"sha_work_before\":\""); v11_serial_put_sha(sha_work_before);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored_exact ? "true" : "false");
    v11_serial_puts(",\"n_stages\":"); v11_serial_put_u32(n_stages);
    v11_serial_puts(",\"stages_ok\":"); v11_serial_put_u32(stages_ok);
    v11_serial_puts(",\"stages_restored\":"); v11_serial_put_u32(stages_restored);
    v11_serial_puts(",\"stopped_on_dirty_stage\":"); v11_serial_puts(stopped_on_dirty ? "true" : "false");
    v11_serial_puts(",\"bus_physically_live_in_ram\":"); v11_serial_puts(bus_live_in_ram ? "true" : "false");
    v11_serial_puts(",\"bus_steered_consumers\":"); v11_serial_put_u32(final_bus[5]);
    v11_serial_puts(",\"final_bus\":[");
    for (uint32_t b = 0U; b < 8U; b++) { if (b) v11_serial_putc(','); v11_serial_put_u32(final_bus[b]); }
    v11_serial_puts("],\"stage_bus_snapshots\":[");
    for (uint32_t s = 0U; s < stages_ok; s++) {
        if (s) v11_serial_putc(',');
        v11_serial_putc('[');
        for (uint32_t b = 0U; b < 8U; b++) { if (b) v11_serial_putc(','); v11_serial_put_u32(stage_bus_snaps[s][b]); }
        v11_serial_putc(']');
    }
    v11_serial_puts("],\"stage_opcodes\":[");
    for (uint32_t s = 0U; s < stages_ok; s++) { if (s) v11_serial_putc(','); v11_serial_put_u32(stage_ops[s]); }
    v11_serial_puts("],\"in_guest_chain_sha256\":\""); v11_serial_put_sha(chain_sha);
    v11_serial_puts("\"}\nQEMU_JSON_END\n");
}

/* Weak optional V12/V13 plugin hooks (so 4-TU V11 & 7-TU V12 builds link cleanly without newer plugins!) */
__attribute__((weak)) void v11_register_plugin_hdc_tape_memory(void) {}
__attribute__((weak)) void v11_register_plugin_kuramoto_substrate_lab(void) {}
__attribute__((weak)) void v11_register_plugin_ai_steer_bridge(void) {}
__attribute__((weak)) void v11_register_plugin_wall1_4reg_expander(void) {}
__attribute__((weak)) void v11_register_plugin_wall4_p140_strike(void) {}
__attribute__((weak)) void v11_register_plugin_resonator_cleanup(void) {}
__attribute__((weak)) void v11_register_plugin_torus_fft_cavity_sieve(void) {}
__attribute__((weak)) void v11_register_plugin_hdc_16k_sequence(void) {}
__attribute__((weak)) void v11_register_plugin_codebook_head2head(void) {}
__attribute__((weak)) void v11_register_plugin_music_superres(void) {}
__attribute__((weak)) void v11_register_plugin_topo_goe_sensors(void) {}
__attribute__((weak)) void v11_register_plugin_flinch_boundary_guard(void) {}
__attribute__((weak)) void v11_register_plugin_wall4_gf2_probsat(void) {}
__attribute__((weak)) void v11_register_plugin_factored_neural_patch(void) {}
__attribute__((weak)) void v11_register_plugin_taskholo_commonsense(void) {}
__attribute__((weak)) void run_op_catalytic_ir_router_v12(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    (void)tape; (void)kill_tape; (void)pay; (void)pay_len;
    (void)sha_before; (void)initrd_sha; (void)holo_sha; (void)initrd_len; (void)abc_sha;
    v11_serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"op44_plugin_not_linked\"}\nQEMU_JSON_END\n");
}

/* Weak extension hooks for external linkers (e.g., NEO3000 neo_install / neo_route_ok) */
__attribute__((weak)) void v11_register_external_modules(void) {}
__attribute__((weak)) int v11_external_route_ok(uint32_t opcode, const uint8_t *pay, uint32_t pay_len) {
    (void)opcode; (void)pay; (void)pay_len;
    return 1;
}

static void v11_init_all_modules(void) {
    g_v11_nmods = 0U;
    v11_register_legacy_ops();
    v11_register_plugin_wall1_turbo_512x();
    v11_register_plugin_hdc_tape_memory();
    v11_register_plugin_kuramoto_substrate_lab();
    v11_register_plugin_ai_steer_bridge();
    v11_register_plugin_wall1_4reg_expander();
    v11_register_plugin_wall4_p140_strike();
    v11_register_plugin_resonator_cleanup();
    v11_register_plugin_torus_fft_cavity_sieve();
    v11_register_plugin_hdc_16k_sequence();
    v11_register_plugin_codebook_head2head();
    v11_register_plugin_music_superres();
    v11_register_plugin_topo_goe_sensors();
    v11_register_plugin_flinch_boundary_guard();
    v11_register_plugin_wall4_gf2_probsat();
    v11_register_plugin_factored_neural_patch();
    v11_register_plugin_taskholo_commonsense();
    HoloModuleDesc info_d = {
        HOLO_OP_REGISTRY_INFO, "HOLO_REGISTRY_INTROSPECT",
        0U, 0U, 0U, 0x00U, 0x00U, HOLO_RET_EXACT_SHA256, HOLO_CAP_POLICY_NONE, 0U, 0U,
        run_op_registry_introspect
    };
    (void)v11_register_module(&info_d);
    v11_register_external_modules();
}

void kmain(uint32_t mb_magic, uint32_t mbi_addr) {
    v11_serial_init();
    v11_init_all_modules();

    uint8_t abc_sha[32];
    const uint8_t abc[3] = { 'a', 'b', 'c' };
    v11_sha256_bytes(abc, 3U, abc_sha);

    if (mb_magic != 0x2BADB002U) {
        v11_serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"bad_multiboot_magic\"}\nQEMU_JSON_END\n");
        v11_outb(0xF4, 0x01); return;
    }
    const v11_mb_info_t *mbi = (const v11_mb_info_t *)mbi_addr;
    if ((mbi->flags & 8U) == 0U || mbi->mods_count < 1U) {
        v11_serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"missing_initrd_holo_module\"}\nQEMU_JSON_END\n");
        v11_outb(0xF4, 0x01); return;
    }
    const v11_mb_mod_t *mod = (const v11_mb_mod_t *)mbi->mods_addr;
    if (mod->mod_end <= mod->mod_start || !(mod->mod_end <= HOLO_V11_TAPE_ADDR || mod->mod_start >= HOLO_V11_KILL_ADDR + 0x100000U)) {
        v11_serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"invalid_initrd_bounds\"}\nQEMU_JSON_END\n");
        v11_outb(0xF4, 0x01); return;
    }
    const uint8_t *pkt = (const uint8_t *)mod->mod_start;
    uint32_t pkt_len = mod->mod_end - mod->mod_start;
    if (pkt_len < 64U) {
        v11_serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"short_holo_packet\"}\nQEMU_JSON_END\n");
        v11_outb(0xF4, 0x01); return;
    }
    uint8_t initrd_sha[32];
    v11_sha256_bytes(pkt, pkt_len, initrd_sha);

    v11_pkt_hdr_t hdr;
    c_memcpy(&hdr, pkt, 64U);
    if (hdr.magic[0] != 'H' || hdr.magic[1] != 'O' || hdr.magic[2] != 'L' || hdr.magic[3] != 'O' ||
        hdr.magic[4] != '1' || hdr.magic[5] != '4' || hdr.magic[6] != '0' || hdr.magic[7] != 0 ||
        hdr.version != 1U || 64U + hdr.payload_bytes > pkt_len) {
        v11_serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"bad_holo_header\"}\nQEMU_JSON_END\n");
        v11_outb(0xF4, 0x01); return;
    }

    const uint8_t *pay = pkt + 64U;
    if (!v11_external_route_ok(hdr.opcode, pay, hdr.payload_bytes)) {
        v11_serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"external_route_rejected\"}\nQEMU_JSON_END\n");
        v11_outb(0xF4, 0x01); return;
    }

    volatile uint32_t *tape = (volatile uint32_t *)HOLO_V11_TAPE_ADDR;
    volatile uint32_t *kill_tape = (volatile uint32_t *)HOLO_V11_KILL_ADDR;
    uint32_t s = hdr.tape_seed;
    for (uint32_t i = 0U; i < HOLO_V11_TAPE_CELLS; i++) {
        s = s * 1664525U + 1013904223U;
        tape[i] = s;
        kill_tape[i] = s ^ 0xA5A55A5AU;
    }
    uint8_t sha_before[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, HOLO_V11_TAPE_BYTES, sha_before);

    if (hdr.opcode == HOLO_OP_PIPELINE) {
        run_op_holo_pipeline_v11(tape, kill_tape, pay, hdr.payload_bytes, sha_before, initrd_sha, hdr.holo_json_sha, pkt_len, abc_sha);
    } else if (hdr.opcode == HOLO_OP_IR_ROUTER) {
        run_op_catalytic_ir_router_v12(tape, kill_tape, pay, hdr.payload_bytes, sha_before, initrd_sha, hdr.holo_json_sha, pkt_len, abc_sha);
    } else {
        const HoloModuleDesc *m = v11_find_module(hdr.opcode);
        if (!m || !m->fn) {
            v11_serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"unknown_holo_opcode\"}\nQEMU_JSON_END\n");
            v11_outb(0xF4, 0x01); return;
        }
        m->fn(tape, kill_tape, pay, hdr.payload_bytes, sha_before, initrd_sha, hdr.holo_json_sha, pkt_len, abc_sha);
    }

    while ((v11_inb(0x3F8 + 5) & 0x40U) == 0U) {}
    v11_outb(0xF4, 0x00);
}
