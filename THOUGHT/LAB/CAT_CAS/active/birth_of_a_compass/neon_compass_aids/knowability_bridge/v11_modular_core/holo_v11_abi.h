#ifndef HOLO_V11_ABI_H
#define HOLO_V11_ABI_H

/*
 * holo_v11_abi.h - Standalone C11 Modular Kernel & Plugin ABI for Grand Unification V11.
 *
 * Designed for direct triangulation between AGS bare-metal Multiboot QEMU kernels
 * and NEO3000 modular inference adapters (NEO-20261215063857 / NEO-20261215062017).
 * Deliberately zero external/QEMU header dependencies (pure <stdint.h> / <stddef.h>).
 */

#include <stddef.h>
#include <stdint.h>

#define HOLO_V11_ABI_VERSION      11U
#define HOLO_V11_TAPE_ADDR        0x04000000U
#define HOLO_V11_KILL_ADDR        0x04100000U
#define HOLO_V11_TAPE_CELLS       4096U
#define HOLO_V11_TAPE_BYTES       16384U
#define HOLO_V11_WORK_BYTES       16000U
#define HOLO_V11_BUS_BASE         4000U
#define HOLO_V11_BUS_WORDS        8U
#define HOLO_V11_BUS_MAGIC        0x53544552U

/* Preserved universal pipeline opcode + V11/V12 opcodes + reserved NEO UART opcode */
#define HOLO_OP_PIPELINE          18U
#define HOLO_OP_TURBO_512X        41U
#define HOLO_OP_REGISTRY_INFO     42U
#define HOLO_OP_HDC_MEMORY        43U
#define HOLO_OP_IR_ROUTER         44U
#define HOLO_OP_KURAMOTO_LAB      45U
#define HOLO_OP_AI_STEER_BRIDGE   46U
#define HOLO_OP_WALL1_4REG_EXP    47U
#define HOLO_OP_WALL4_P140        48U
#define HOLO_OP_RESONATOR         49U
#define HOLO_OP_TORUS_FFT         50U
#define HOLO_OP_HDC_16K_SEQ       51U
#define HOLO_OP_CODEBOOK_H2H      52U
#define HOLO_OP_MUSIC_SUPERRES    53U
#define HOLO_OP_TOPO_GOE_SENSORS  54U
#define HOLO_OP_FLINCH_GUARD      55U
#define HOLO_OP_WALL4_GF2_SAT     56U
#define HOLO_OP_FACTORED_PATCH    57U
#define HOLO_OP_TASKHOLO_CS       58U
#define HOLO_OP_FRONTIER_UNIFY    59U
#define HOLO_OP_NEO_UART_RESERVED 0x4E454F0BU

/* Return & admission policies (fail-closed before Stage 0!) */
#define HOLO_RET_EXACT_SHA256     1U
#define HOLO_CAP_POLICY_NONE      0U
#define HOLO_CAP_POLICY_CAP10     1U

#define HOLO_V11_EB_S             10U
#define HOLO_V11_EB_D             8U
#define HOLO_V11_CAP10_BYTES      224U
#define HOLO_V11_CAP10_SEAL_OFF   192U

/* Frozen 224-byte cross-wall cryptographic .holo continuation capsule */
typedef struct {
    uint8_t  magic[8];              /*   0..  7 ( 8B): "HOLOCP10" */
    uint32_t generation;            /*   8.. 11 ( 4B) */
    uint32_t flags;                 /*  12.. 15 ( 4B): bit0=has_parent, bit1=w1_adapted, bit2=w4_bound */
    uint8_t  parent_sha[32];        /*  16.. 47 (32B) */
    uint8_t  tape_bind_sha[32];     /*  48.. 79 (32B) */
    int16_t  dhr[HOLO_V11_EB_D];    /*  80.. 95 (16B): EIGEN_BUDDY complex head real delta (Q12) */
    int16_t  dhi[HOLO_V11_EB_D];    /*  96..111 (16B): EIGEN_BUDDY complex head imag delta (Q12) */
    int16_t  dfeat[HOLO_V11_EB_S];  /* 112..131 (20B): residual local-feature skip delta (Q12) */
    uint16_t consolidations;        /* 132..133 ( 2B) */
    uint16_t wall4_p0_milli;        /* 134..135 ( 2B) */
    uint32_t total_refutations;     /* 136..139 ( 4B) */
    uint32_t total_solved;          /* 140..143 ( 4B) */
    uint32_t coh_wins;              /* 144..147 ( 4B) */
    uint32_t dec_wins;              /* 148..151 ( 4B) */
    uint32_t cross_wins;            /* 152..155 ( 4B) */
    uint32_t wall4_unsat_best;      /* 156..159 ( 4B) */
    uint8_t  wall4_witness_sha[32]; /* 160..191 (32B) */
    uint8_t  seal_sha[32];          /* 192..223 (32B): FIPS 180-4 SHA-256 over [0..191] */
} HoloCapV11;

typedef char holo_v11_cap_size_chk[(sizeof(HoloCapV11) == HOLO_V11_CAP10_BYTES) ? 1 : -1];
typedef char holo_v11_cap_seal_chk[(__builtin_offsetof(HoloCapV11, seal_sha) == HOLO_V11_CAP10_SEAL_OFF) ? 1 : -1];

/* Preserved leaf opcode call signature (identical to V10 for NEO compatibility!) */
typedef void (*holo_op_fn_t)(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
);

/* Explicit plugin module descriptor validated at preflight before Stage 0 */
typedef struct {
    uint32_t     opcode;
    const char  *name;
    uint16_t     range_lo;         /* Inclusive dirty-RAM cell start (0..3999) */
    uint16_t     range_hi;         /* Inclusive dirty-RAM cell end (<4000, disjoint from 8-word bus!) */
    uint32_t     scratch_bound;    /* Declared dirty cells used */
    uint8_t      bus_read_mask;    /* Bitmask over bus words 0..7 */
    uint8_t      bus_write_mask;   /* Bitmask over bus words 0..7 */
    uint8_t      return_policy;    /* Must be HOLO_RET_EXACT_SHA256 */
    uint8_t      cap_policy;       /* HOLO_CAP_POLICY_NONE or HOLO_CAP_POLICY_CAP10 */
    uint16_t     cap_payload_off;  /* Byte offset of HoloCapV11 inside payload if cap_policy==1 */
    uint16_t     reserved;
    holo_op_fn_t fn;
} HoloModuleDesc;

/* Module registry API (implemented in v11_core_registry.c) */
int                   v11_register_module(const HoloModuleDesc *desc);
const HoloModuleDesc *v11_find_module(uint32_t opcode);
uint32_t              v11_module_count(void);

/* The V11 callback layout stays frozen. Composable leaves explicitly commit
 * once after successful execution. Returning without a commit is a refusal.
 * Stages run synchronously, never recursively, on one guest CPU. */
void v11_leaf_complete(void);
/* An opt-in external wire format can report a different logical operation.
 * It uses a leaf payload digest and full-tape SHA, also when composed. */
int v11_register_payload_module(const HoloModuleDesc *desc, uint32_t logical_opcode);
int v11_legacy_admit(uint32_t op, const uint8_t *pay, uint32_t len);
const char *v11_leaf_admission(const HoloModuleDesc *m, const uint8_t *pay, uint32_t len);
typedef struct {
    int refused, dirty, bus_violation;
    uint8_t work_sha[32];
} HoloStageResult;
int v11_execute_stage(const HoloModuleDesc *m, volatile uint32_t *tape,
    volatile uint32_t *kill_tape, const uint8_t *pay, uint32_t len,
    const uint8_t work_sha[32], const uint8_t initrd_sha[32], const uint8_t holo_sha[32],
    uint32_t initrd_len, const uint8_t abc_sha[32], HoloStageResult *result);

const HoloModuleDesc *v11_module_at(uint32_t idx);

/* Core hardware & crypto services (exported by v11_legacy_ops.c) */
void     v11_serial_init(void);
void     v11_serial_putc(char c);
void     v11_serial_puts(const char *s);
void     v11_serial_put_u32(uint32_t v);
void     v11_serial_put_sha(const uint8_t h[32]);
void     v11_emit_json_begin(void);
void     v11_emit_json_end(void);
void     v11_outb(uint16_t port, uint8_t val);
uint8_t  v11_inb(uint16_t port);
void     v11_sha256_bytes(const uint8_t *data, uint32_t len, uint8_t out[32]);
int      v11_sha_eq(const uint8_t a[32], const uint8_t b[32]);
uint32_t v11_bus_read(const volatile uint32_t *tape, uint32_t slot);
void     v11_bus_write(volatile uint32_t *tape, uint32_t slot, uint32_t val);
void     v11_set_in_pipeline(int flag);
int      v11_get_in_pipeline(void);
void     v11_set_bus_base(uint32_t slot, uint32_t val);
uint32_t v11_get_bus_base(uint32_t slot);
int32_t  v11_q_exp_neg_q15(int32_t dx_q12);
int32_t  v11_q_cos_q15(int32_t rad_q12);
int32_t  v11_q_sin_q15(int32_t rad_q12);
int      v11_verify_cap11(const HoloCapV11 *cap, uint8_t out_check_sha[32]);
void     v11_emit_cap11_hex(const HoloCapV11 *cap);

/* Plugin registration entrypoints & weak NEO3000 / V12 optional link hooks */
void v11_register_legacy_ops(void);
void v11_register_plugin_wall1_turbo_512x(void);
void v11_register_plugin_hdc_tape_memory(void);
void v11_register_plugin_kuramoto_substrate_lab(void);
void v11_register_plugin_ai_steer_bridge(void);
void v11_register_plugin_wall1_4reg_expander(void);
void v11_register_plugin_wall4_p140_strike(void);
void v11_register_plugin_resonator_cleanup(void);
void v11_register_plugin_torus_fft_cavity_sieve(void);
void v11_register_plugin_hdc_16k_sequence(void);
void v11_register_plugin_codebook_head2head(void);
void v11_register_plugin_music_superres(void);
void v11_register_plugin_topo_goe_sensors(void);
void v11_register_plugin_flinch_boundary_guard(void);
void v11_register_plugin_wall4_gf2_probsat(void);
void v11_register_plugin_factored_neural_patch(void);
void v11_register_plugin_taskholo_commonsense(void);
void v11_register_plugin_frontier_unify(void);
int  v11_mb_magic_is_ok(void);
void run_op_catalytic_ir_router_v12(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
);
void v11_register_external_modules(void);
int  v11_external_route_ok(uint32_t opcode, const uint8_t *pay, uint32_t pay_len);

#endif /* HOLO_V11_ABI_H */
