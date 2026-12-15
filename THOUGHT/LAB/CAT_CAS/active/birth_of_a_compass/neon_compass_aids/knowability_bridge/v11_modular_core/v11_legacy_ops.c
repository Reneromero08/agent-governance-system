/*
 * v11_legacy_ops.c - Frozen V10 Opcodes (1..40) compiled ONCE as a modular .o library!
 *
 * Includes ../holo_qemu_unified_4pillar_vm_v10.c completely UNMODIFIED (preserving
 * NEO's exact V10 SHA-256 baseline) while redirecting kmain/pipeline out of the way,
 * exporting the shared hardware/crypto services declared in holo_v11_abi.h, and
 * registering all 39 legacy leaf opcodes into the explicit V11 module registry.
 */

#define kmain                v10_unused_kmain
#define run_op_holo_pipeline v10_unused_run_op_holo_pipeline
#define dispatch_single_opcode v10_unused_dispatch_single_opcode

#include "../holo_qemu_unified_4pillar_vm_v10.c"

#undef kmain
#undef run_op_holo_pipeline
#undef dispatch_single_opcode

#include "holo_v11_abi.h"

/* Suppress -Werror=unused-function on redirected V10 shell wrappers cleanly */
void v11_keep_legacy_wrappers_ref(void) {
    (void)v10_unused_kmain;
    (void)v10_unused_run_op_holo_pipeline;
    (void)v10_unused_dispatch_single_opcode;
}

/* Shared core services exported to modular V11 core & external plugins */
void     v11_serial_init(void) { serial_init(); }
void     v11_serial_putc(char c) { serial_putc(c); }
void     v11_serial_puts(const char *s) { serial_puts(s); }
void     v11_serial_put_u32(uint32_t v) { serial_put_u32(v); }
void     v11_serial_put_sha(const uint8_t h[32]) { serial_put_sha(h); }
void     v11_emit_json_begin(void) { emit_json_begin(); }
void     v11_emit_json_end(void) { emit_json_end(); }
void     v11_outb(uint16_t port, uint8_t val) { outb(port, val); }
uint8_t  v11_inb(uint16_t port) { return inb(port); }
void     v11_sha256_bytes(const uint8_t *data, uint32_t len, uint8_t out[32]) { sha256_bytes(data, len, out); }
int      v11_sha_eq(const uint8_t a[32], const uint8_t b[32]) { return sha_eq(a, b); }
uint32_t v11_bus_read(const volatile uint32_t *tape, uint32_t slot) { return bus_read(tape, slot); }
void     v11_bus_write(volatile uint32_t *tape, uint32_t slot, uint32_t val) { bus_write(tape, slot, val); }
void     v11_set_in_pipeline(int flag) { g_in_pipeline = flag; }
int      v11_get_in_pipeline(void) { return g_in_pipeline; }
void     v11_set_bus_base(uint32_t slot, uint32_t val) { g_bus_base[slot & 7U] = val; }
uint32_t v11_get_bus_base(uint32_t slot) { return g_bus_base[slot & 7U]; }
int32_t  v11_q_exp_neg_q15(int32_t dx_q12) { return q_exp_neg_q15(dx_q12); }
int32_t  v11_q_cos_q15(int32_t rad_q12) { return q_cos_q15(rad_q12); }
int32_t  v11_q_sin_q15(int32_t rad_q12) { return q_sin_q15(rad_q12); }

int v11_verify_cap11(const HoloCapV11 *cap, uint8_t out_check_sha[32]) {
    const uint8_t *raw = (const uint8_t *)cap;
    int magic_ok = (raw[0]=='H' && raw[1]=='O' && raw[2]=='L' && raw[3]=='O'
                 && raw[4]=='C' && raw[5]=='P' && raw[6]=='1' && raw[7]=='0');
    sha256_bytes(raw, HOLO_V11_CAP10_SEAL_OFF, out_check_sha);
    if (!magic_ok || (cap->flags & ~7U) != 0U) return 0;
    if (sha_eq(out_check_sha, cap->seal_sha)) return 1;
    /* Hardened V15.1: reject forged unsealed genesis capsules! Only an all-zero genesis placeholder is allowed. */
    if (cap->generation == 0U && cap->flags == 0U) {
        for (uint32_t i = 8U; i < HOLO_V11_CAP10_BYTES; i++) {
            if (raw[i] != 0U) return 0;
        }
        return 1;
    }
    return 0;
}

void v11_emit_cap11_hex(const HoloCapV11 *cap) {
    HoloCapV10 tmp;
    memcpy(&tmp, cap, HOLO_CAP10_BYTES);
    v10_emit_cap_hex(&tmp);
}

#define REG_OP(op, nm, rlo, rhi, sc, brm, bwm, cp, coff, fn_ptr) \
    do { \
        HoloModuleDesc d = { (op), (nm), (rlo), (rhi), (sc), (brm), (bwm), HOLO_RET_EXACT_SHA256, (cp), (coff), 0U, (fn_ptr) }; \
        (void)v11_register_module(&d); \
    } while (0)

/* Frozen V10 callbacks return void, including early exits. Mirror their
 * admission conditions before calling them. Never infer success from UART. */
int v11_legacy_admit(uint32_t op, const uint8_t *pay, uint32_t len) {
    static const uint16_t minimum[41] = {
        [1]=8, [2]=8, [3]=8, [4]=16, [10]=136,
        [5]=328, [6]=12, [7]=1716, [8]=1716, [9]=8, [11]=24, [12]=160,
        [13]=8, [14]=24, [15]=12, [16]=12, [17]=4, [19]=4264, [20]=16,
        [21]=8, [22]=24, [23]=1716, [24]=24, [25]=4100, [26]=4, [27]=12,
        [28]=20, [29]=24, [30]=1716, [31]=64, [32]=16, [33]=4, [34]=12,
        [35]=20, [36]=12, [37]=1716, [38]=16+HOLO_CAP9_BYTES,
        [39]=16+HOLO_CAP10_BYTES, [40]=24+HOLO_CAP10_BYTES
    };
    if (op == 0U || op > 40U || op == 18U || len < minimum[op]) return 0;
    if (op <= 4U) {
        uint32_t a = rd_u32(pay), b = rd_u32(pay + 4);
        if (op == 1U) return 8ULL + 4ULL*a + 8ULL*b <= len;
        if (op == 2U) return 8ULL + 8ULL*a + 44ULL*b <= len;
        if (op == 3U) return a <= Z2_MAX_VARS && b <= Z2_MAX_CLAUSES && 8ULL+6ULL*b <= len;
        return a <= CAV_MAX_VARS && b <= CAV_MAX_CLAUSES &&
               16ULL + 2ULL*(a + (a&1U)) + 6ULL*b <= len;
    }
    if (op == 7U)
        return rd_u32(pay+4) == EB_S && rd_u32(pay+8) == EB_D && rd_u32(pay+12) == EB_H;
    if (op == 10U || op == 12U) {
        uint32_t header = op == 10U ? 136U : 160U;
        uint32_t n = rd_u32(pay + header - 4U);
        if (n > 4096U) return 0;
        uint32_t pos = header + ((2U*n + 3U) & ~3U) + 32U;
        if (pos + 4U > len) return 0;
        uint32_t count = rd_u32(pay+pos);
        uint32_t tail = op == 10U ? 13U*23U*4U : 16U*715U*2U;
        return count <= 160U && pos + 4U + ((count + 3U) & ~3U) + tail <= len;
    }
    if (op == 38U) {
        HoloCapV9 cap;
        uint8_t digest[32];
        memcpy(&cap, pay+16, sizeof(cap));
        for (uint32_t i=0; i<8U; ++i)
            if (cap.magic[i] != (uint8_t)"HOLOCAP9"[i]) return 0;
        sha256_bytes((const uint8_t *)&cap, HOLO_CAP9_SEAL_OFF, digest);
        if (sha_eq(digest, cap.seal_sha)) return 1;
        for (uint32_t i=8; i<HOLO_CAP9_BYTES; ++i)
            if (pay[16U+i]) return 0;
    }
    return 1;
}

void v11_register_legacy_ops(void) {
    REG_OP( 1U, "WALL3_H5_H6",             0U,  511U,  512U, 0x00U, 0x00U, 0U,  0U, run_op_wall3_h5_h6);
    REG_OP( 2U, "WALL3_H3_TREE",           0U,  511U,  512U, 0x00U, 0x00U, 0U,  0U, run_op_wall3_h3_tree);
    REG_OP( 3U, "WALL4_COMPASS_Z2",        0U,  599U,  600U, 0x00U, 0x00U, 0U,  0U, run_op_wall4_compass_z2);
    REG_OP( 4U, "WALL4_BETHE_RBP",         0U,  599U,  600U, 0x00U, 0x00U, 0U,  0U, run_op_wall4_bethe_rbp);
    REG_OP( 5U, "WALL3_OH5_AND153",        0U,  511U,  512U, 0x00U, 0x00U, 0U,  0U, run_op_wall3_oh5);
    REG_OP( 6U, "COMPASS_SCORE27",         0U,  511U,  512U, 0x00U, 0x00U, 0U,  0U, run_op_compass_score27);
    REG_OP( 7U, "EIGEN_BUDDY_WALL1",       0U,  399U,  400U, 0x00U, 0x00U, 0U,  0U, run_op_eigen_buddy_wall1);
    REG_OP( 8U, "EB_COMPASS_WALL1",        0U,  399U,  400U, 0x1FU, 0x20U, 0U,  0U, run_op_eb_compass_wall1);
    REG_OP( 9U, "READER41_LAG_Q8",         0U,  511U,  512U, 0x00U, 0x00U, 0U,  0U, run_op_reader41_lag_q8);
    REG_OP(10U, "WALL3_AND4096",           0U,  511U,  512U, 0x00U, 0x00U, 0U,  0U, run_op_wall3_and4096);
    REG_OP(11U, "WALL4_STANDALONE",        0U,  599U,  600U, 0x00U, 0x00U, 0U,  0U, run_op_wall4_standalone);
    REG_OP(12U, "WALL3_AND10000",          0U,  511U,  512U, 0x00U, 0x00U, 0U,  0U, run_op_wall3_and10000);
    REG_OP(13U, "COMPASS_Q8_10LAG",        0U,  511U,  512U, 0x00U, 0x00U, 0U,  0U, run_op_compass_q8_10lag);
    REG_OP(14U, "WALL4_DEFLATED_K2",       0U,  599U,  600U, 0x00U, 0x00U, 0U,  0U, run_op_wall4_deflated_k2);
    REG_OP(15U, "WALL3_AND59049",          0U,  511U,  512U, 0x00U, 0x00U, 0U,  0U, run_op_wall3_and59049);
    REG_OP(16U, "COMPASS_ZQ_BENCH42",      0U,  511U,  512U, 0x00U, 0x00U, 0U,  0U, run_op_compass_zq_bench42);
    REG_OP(17U, "PRIMON247_INH64",         0U,  511U,  512U, 0x00U, 0x00U, 0U,  0U, run_op_primon247_inh64);
    REG_OP(19U, "WALL3_A5_W8_CONST",       0U,   63U,   64U, 0x01U, 0x40U, 0U,  0U, run_op_wall3_a5_w8);
    REG_OP(20U, "COMPASS_VOI_RING",        0U,  511U,  512U, 0x00U, 0x0FU, 0U,  0U, run_op_compass_voi_ring);
    REG_OP(21U, "PRIMON247_REWIRE128",     0U,  511U,  512U, 0x01U, 0x10U, 0U,  0U, run_op_primon247_rewire128);
    REG_OP(22U, "WALL4_THICK_LANCZOS",     0U,  599U,  600U, 0x7FU, 0xA0U, 0U,  0U, run_op_wall4_thick_lanczos);
    REG_OP(23U, "EB_COMPASS_BIRTHDAY",     0U,  399U,  400U, 0x09U, 0x20U, 0U,  0U, run_op_eb_compass_birthday);
    REG_OP(24U, "WALL4_SOFTSIGN_YLAN",     0U,  599U,  600U, 0x09U, 0xA0U, 0U,  0U, run_op_wall4_softsign_ylan);
    REG_OP(25U, "PRIMON249_6CHECK",        0U,  511U,  512U, 0x01U, 0x10U, 0U,  0U, run_op_primon249_6check);
    REG_OP(26U, "COMPASS_MDL_EM_GUARD",    0U, 1023U, 1024U, 0x11U, 0x10U, 0U,  0U, run_op_compass_mdl_em_guard);
    REG_OP(27U, "PRIMON248_BITPLANE5",     0U,  511U,  512U, 0x01U, 0x40U, 0U,  0U, run_op_primon248_bitplane5);
    REG_OP(28U, "COMPASS_VOI_JITTER",      0U,  511U,  512U, 0x00U, 0x1FU, 0U,  0U, run_op_compass_voi_jitter);
    REG_OP(29U, "WALL4_SKY_SOFTSIGN",      0U,  599U,  600U, 0x09U, 0xA0U, 0U,  0U, run_op_wall4_sky_softsign);
    REG_OP(30U, "EB_COMPASS_PACKED4096",   0U,  399U,  400U, 0x09U, 0x20U, 0U,  0U, run_op_eb_compass_packed4096);
    REG_OP(31U, "WALL2_TWOTAPE_BOUNCE", 2048U, 2399U,  352U, 0x29U, 0xA0U, 0U,  0U, run_op_wall2_twotape_bounce);
    REG_OP(32U, "WAVE34A_COLD48_BUS",      0U,  511U,  512U, 0x00U, 0xFFU, 0U,  0U, run_op_wave34a_cold48_bus);
    REG_OP(33U, "WAVE34B_GF2053",          0U,  511U,  512U, 0x01U, 0x10U, 0U,  0U, run_op_wave34b_gf2053);
    REG_OP(34U, "WAVE33B_CA3_128",         0U,  511U,  512U, 0x01U, 0x10U, 0U,  0U, run_op_wave33b_ca3_128);
    REG_OP(35U, "WALL3_SLM2_SUB120",       0U,  511U,  512U, 0x09U, 0x60U, 0U,  0U, run_op_wall3_slm2_sub120);
    REG_OP(36U, "WALL2_KTAPE_STORM",     512U, 3599U, 3088U, 0x09U, 0x20U, 0U,  0U, run_op_wall2_ktape_storm);
    REG_OP(37U, "EB_COMPASS_MTAPE_8192",   0U,  447U,  448U, 0x09U, 0x20U, 0U,  0U, run_op_eb_compass_mtape_8192);
    REG_OP(38U, "HOLO_CLOSED_LOOP_CORE",   0U,  506U,  507U, 0x09U, 0x20U, 0U,  0U, run_op_holo_closed_loop_core);
    REG_OP(39U, "HOLO_PHASE_ENTANGLED_4T", 0U,  522U,  523U, 0x09U, 0x20U, 1U, 16U, run_op_holo_phase_entangled_4t);
    REG_OP(40U, "HOLO_CROSS_WALL_SAT",     0U,  599U,  600U, 0x00U, 0x00U, 1U, 24U, run_op_holo_cross_wall_sat);
}
