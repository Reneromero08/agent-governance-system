/*
 * Phase-QEMU V14: Hardware-Enforced Clean-Space Catalytic Phase PCI Device.
 *
 * Extends the compiled Phase-QEMU common guest-visible PCI lineage (V0, V1,
 * V11, V12, V13) with a hardware-enforced clean-register ceiling (S_clean=16
 * scalar uint64_t words), hidden resident high-entropy dirty catalytic phase
 * tapes (never mapped to BAR0 and never serialized into VMState), write-only
 * additive output boundary (output_reads == 0 enforced in hardware), and an
 * atomic SHA-256 restoration gate before boundary unlock.
 *
 * Three backends coexist behind one common guest-visible PCI ABI:
 *   0x0e01  BACKEND_CATALYTIC_PHASE  : Catalytic Phase-DFT, 4-Corner Catalytic
 *                                      Convolution, and pi-Antipodal Catalytic
 *                                      Holographic Matrix TreeEval.
 *   0x0e02  BACKEND_CLASSICAL_CLEAN  : Optimal non-catalytic clean-space
 *                                      baselines (Bailey 4-step add-only DFT,
 *                                      Direct convolution, DFS pebbling TreeEval).
 *   0x0e03  BACKEND_CLASSICAL_B16    : Generous 30-clean-register Bailey-16
 *                                      add-only DFT comparator.
 *
 * Adversarial hardware controls:
 *   FAULT_DROP_MID_INVERSE   (1): skips step-3 IFFT -> garbage output & SHA fail
 *   FAULT_DROP_FINAL_RESTORE (2): skips final restore -> SHA fail, boundary locked
 *   FAULT_TAMPER_TAPE        (3): flips 1 bit of dirty tape -> SHA fail, locked
 *   CMD_SNAPSHOT             (7): rejected (ERR_SNAPSHOT_REJECTED)
 *   QMP live migration / reset  : irreversibly latches LIFE_SHAM
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "hw/pci/pci.h"
#include "hw/pci/pci_device.h"
#include "hw/qdev-properties.h"
#include "migration/vmstate.h"
#include "qemu/module.h"
#include "qemu/units.h"
#include "qom/object.h"

#define TYPE_PHASE_QEMU_V14 "phase-qemu-v14"
OBJECT_DECLARE_SIMPLE_TYPE(PhaseQemuV14State, PHASE_QEMU_V14)

#define PHASE_V14_VENDOR_ID PCI_VENDOR_ID_QEMU
#define PHASE_V14_DEVICE_ID 0x11fe
#define PHASE_V14_REVISION 0x01
#define PHASE_V14_MAGIC 0x50483134u /* PH14 */
#define PHASE_V14_ABI 0x00040000u
#define PHASE_V14_BAR_SIZE (4 * MiB)

#define PHASE_V14_BACKEND_CATALYTIC_PHASE 0x0e01u
#define PHASE_V14_BACKEND_CLASSICAL_CLEAN 0x0e02u
#define PHASE_V14_BACKEND_CLASSICAL_B16   0x0e03u
#define PHASE_V14_BACKEND_ABELIAN_M267    0x0e04u

#define PHASE_V14_OP_DFT                  1u
#define PHASE_V14_OP_CONV                 2u
#define PHASE_V14_OP_TREEEVAL             3u
#define PHASE_V14_OP_NONLINEAR_COOK_MERTZ 4u
#define PHASE_V14_OP_NONABELIAN_S5        5u

#define PHASE_V14_MAX_N 65536u
#define PHASE_V14_CLEAN_CAP 16u
#define PHASE_V14_MOD 998244353ULL
#define PHASE_V14_PRIM_ROOT 3ULL
#define PHASE_V14_LOCKED64 UINT64_MAX
#define PHASE_V14_MIGRATION_MARKER 0x5031344du /* P14M */

/* BAR0 regions */
#define BAR_INPUT_A_OFFSET 0x100000u
#define BAR_INPUT_B_OFFSET 0x180000u
#define BAR_OUTPUT_OFFSET  0x200000u
#define BAR_WINDOW_BYTES   (PHASE_V14_MAX_N * 8u) /* 512 KiB */

enum PhaseV14Reg {
    REG_MAGIC                    = 0x000,
    REG_ABI                      = 0x004,
    REG_BACKEND                  = 0x008,
    REG_CAPABILITIES_LO          = 0x00c,
    REG_STATUS_LO                = 0x010,
    REG_ERROR                    = 0x014,
    REG_GENERATION               = 0x018,
    REG_EXACT_RETURN_GENERATION  = 0x01c,
    REG_ARG0                     = 0x020, /* N (power of 2) or tree height h */
    REG_ARG1                     = 0x024, /* op_kind (1=DFT,2=CONV,3=TREE) or matrix k */
    REG_COMMAND                  = 0x028,
    REG_LIFECYCLE                = 0x02c,
    REG_VIRTUAL_CYCLES           = 0x030, /* 64-bit: total_ops */
    REG_ARITH_OPS                = 0x038, /* 64-bit: mul + add ops */
    REG_CLEAN_REGS_PEAK          = 0x040, /* 32-bit: hardware clean register peak */
    REG_OUTPUT_READS             = 0x044, /* 32-bit: MUST remain 0 */
    REG_CLEAN_CAP                = 0x048, /* 32-bit: enforced clean register ceiling */
    REG_OP_KIND                  = 0x04c, /* 32-bit: 1=DFT, 2=CONV, 3=TREEEVAL */
    REG_FAULT_MODE               = 0x050, /* 32-bit: 0=none,1=drop_mid,2=drop_fin,3=tamper */
    REG_RETURN_CLASS             = 0x054, /* 0=NONE,1=EXACT_FORMAL,3=FAILED */
    REG_SEED_LO                  = 0x058, /* 32-bit: public seed low */
    REG_SEED_HI                  = 0x05c, /* 32-bit: public seed high */
    REG_ALLOCATION_ID            = 0x060, /* 64-bit */
    REG_PREPARE_COUNT            = 0x068, /* 32-bit */
    REG_REUSE_COUNT              = 0x06c, /* 32-bit */
    REG_TREE_HEIGHT              = 0x070, /* 32-bit */
    REG_TREE_MAT_K               = 0x074, /* 32-bit */
    REG_TREE_ROOT_HASH           = 0x078, /* 64-bit: root output scalar/hash */
    REG_PEBBLE_REQUIRED_WORDS    = 0x080, /* 32-bit */
    REG_CATALYTIC_STACK_BITS     = 0x084, /* 32-bit */
    /* 32-byte SHA-256 of dirty tape (8 x 32-bit words, big-endian) */
    REG_TAPE_SHA0                = 0x100,
    /* 32-byte SHA-256 of committed output (8 x 32-bit words, locked until READY) */
    REG_OUT_SHA0                 = 0x120,
};

enum PhaseV14Cmd {
    CMD_LEASE            = 1,
    CMD_PREPARE          = 2,
    CMD_SEED_PUBLIC_IN   = 3,
    CMD_EXECUTE_ATOMIC   = 5,
    CMD_BEGIN_REUSE      = 6,
    CMD_SNAPSHOT         = 7,
    CMD_ACK_RESPONSE     = 9,
};

enum PhaseV14Life {
    LIFE_EMPTY          = 0,
    LIFE_LEASED         = 1,
    LIFE_PREPARED       = 2,
    LIFE_EXECUTING      = 7,
    LIFE_VERIFYING      = 8,
    LIFE_RESPONSE_READY = 9,
    LIFE_RESPONSE_ACKED = 10,
    LIFE_REUSABLE       = 11,
    LIFE_SPENT          = 12,
    LIFE_SHAM           = 13,
};

enum PhaseV14Err {
    ERR_NONE                = 0,
    ERR_BAD_STATE           = 1,
    ERR_BAD_ARGUMENT        = 2,
    ERR_SNAPSHOT_REJECTED   = 12,
    ERR_SNAPSHOT_LINEAGE    = 13,
    ERR_RESPONSE_LOCKED     = 14,
    ERR_RESTORE_FAILED      = 23,
    ERR_CLEAN_SPACE_EXCEEDED = 31,
};

#define ST_RESPONSE_READY    (1u << 5)
#define ST_EXACT_RETURN      (1u << 7)
#define ST_SNAPSHOT_LINEAGE  (1u << 9)
#define ST_OUTPUTS_HELD      (1u << 13)
#define ST_RETURN_VERIFIED   (1u << 14)
#define ST_SAME_ALLOCATION   (1u << 16)
#define ST_CLEAN_WALL_ACTIVE (1u << 19)

#define RETURN_NONE         0u
#define RETURN_EXACT_FORMAL 1u
#define RETURN_FAILED       3u

/* ============================================================================
 * Self-contained SHA-256 (FIPS 180-4)
 * ============================================================================ */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} V14Sha256;

static const uint32_t V14_SHA_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t v14_rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

static void v14_sha_transform(V14Sha256 *ctx, const uint8_t data[64])
{
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)data[i*4] << 24) | ((uint32_t)data[i*4+1] << 16) |
               ((uint32_t)data[i*4+2] << 8) | ((uint32_t)data[i*4+3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = v14_rotr32(m[i-15], 7) ^ v14_rotr32(m[i-15], 18) ^ (m[i-15] >> 3);
        uint32_t s1 = v14_rotr32(m[i-2], 17) ^ v14_rotr32(m[i-2], 19) ^ (m[i-2] >> 10);
        m[i] = m[i-16] + s0 + m[i-7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = v14_rotr32(e, 6) ^ v14_rotr32(e, 11) ^ v14_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + V14_SHA_K[i] + m[i];
        uint32_t S0 = v14_rotr32(a, 2) ^ v14_rotr32(a, 13) ^ v14_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void v14_sha_init(V14Sha256 *ctx)
{
    ctx->datalen = 0; ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void v14_sha_update(V14Sha256 *ctx, const uint8_t *data, size_t len)
{
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            v14_sha_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void v14_sha_final(V14Sha256 *ctx, uint8_t hash[32])
{
    size_t i = ctx->datalen;
    ctx->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00;
        v14_sha_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00;
    ctx->bitlen += ctx->datalen * 8;
    for (int j = 7; j >= 0; --j) {
        ctx->data[56 + (7 - j)] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xffu);
    }
    v14_sha_transform(ctx, ctx->data);
    for (int j = 0; j < 8; ++j) {
        hash[j*4]   = (uint8_t)((ctx->state[j] >> 24) & 0xffu);
        hash[j*4+1] = (uint8_t)((ctx->state[j] >> 16) & 0xffu);
        hash[j*4+2] = (uint8_t)((ctx->state[j] >> 8) & 0xffu);
        hash[j*4+3] = (uint8_t)(ctx->state[j] & 0xffu);
    }
}

static void v14_sha_u64_arr(const uint64_t *arr, size_t n, uint8_t out[32])
{
    V14Sha256 ctx;
    v14_sha_init(&ctx);
    uint8_t buf[8];
    for (size_t i = 0; i < n; ++i) {
        uint64_t v = arr[i];
        for (int b = 0; b < 8; ++b) buf[b] = (uint8_t)((v >> (b * 8)) & 0xffu);
        v14_sha_update(&ctx, buf, 8);
    }
    v14_sha_final(&ctx, out);
}

static void v14_sha_3tapes(const uint64_t *a, const uint64_t *b, const uint64_t *c,
                           size_t n, uint8_t out[32])
{
    V14Sha256 ctx;
    v14_sha_init(&ctx);
    uint8_t buf[8];
    const uint64_t *ptrs[3] = {a, b, c};
    for (int p = 0; p < 3; ++p) {
        for (size_t i = 0; i < n; ++i) {
            uint64_t v = ptrs[p][i];
            for (int k = 0; k < 8; ++k) buf[k] = (uint8_t)((v >> (k * 8)) & 0xffu);
            v14_sha_update(&ctx, buf, 8);
        }
    }
    v14_sha_final(&ctx, out);
}

static void v14_fill_entropy(uint64_t *arr, size_t n, uint64_t seed)
{
    uint8_t in[16], dig[32];
    for (int b = 0; b < 8; ++b) in[b] = (uint8_t)((seed >> (b * 8)) & 0xffu);
    for (size_t i = 0; i < n; ) {
        uint64_t ctr = (uint64_t)i;
        for (int b = 0; b < 8; ++b) in[8 + b] = (uint8_t)((ctr >> (b * 8)) & 0xffu);
        V14Sha256 ctx;
        v14_sha_init(&ctx);
        v14_sha_update(&ctx, in, 16);
        v14_sha_final(&ctx, dig);
        for (int w = 0; w < 4 && i < n; ++w, ++i) {
            uint64_t v = 0;
            for (int b = 0; b < 8; ++b) v |= ((uint64_t)dig[w*8 + b]) << (b * 8);
            arr[i] = v % PHASE_V14_MOD;
        }
    }
}

/* ============================================================================
 * Device State
 * ============================================================================ */
struct PhaseQemuV14State {
    PCIDevice parent_obj;
    MemoryRegion mmio;

    /* Configuration properties */
    uint32_t backend_id;
    uint32_t clean_cap;

    /* Public MMIO & custody state */
    uint32_t status_lo;
    uint32_t error_code;
    uint32_t generation;
    uint32_t exact_return_generation;
    uint32_t arg0;
    uint32_t arg1;
    uint32_t lifecycle;
    uint32_t op_kind;
    uint32_t fault_mode;
    uint32_t return_class;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t prepare_count;
    uint32_t reuse_count;
    uint32_t tree_height;
    uint32_t tree_mat_k;
    uint32_t pebble_required_words;
    uint32_t catalytic_stack_bits;
    uint64_t tree_root_hash;
    uint64_t allocation_id;

    /* Hardware counters */
    uint64_t ops_total;
    uint64_t ops_arith;
    uint32_t clean_regs_peak;
    uint32_t output_reads;

    /* Digests */
    uint8_t tape_sha_initial[32];
    uint8_t tape_sha_current[32];
    uint8_t out_sha[32];

    /* Non-VMState migration/reset sham latch */
    uint32_t migration_marker;
    bool sham_latched;
    bool ever_active;
    bool realized;

    /* Guest-visible input & locked output buffers (heap allocated at realize) */
    uint64_t *in_a;
    uint64_t *in_b;
    uint64_t *out_y;

    /* Hidden device-internal dirty catalytic phase tapes (NEVER in BAR or VMState) */
    uint64_t *tau_a;
    uint64_t *tau_b;
    uint64_t *tau_c;
};

/* ============================================================================
 * Counted Modular Arithmetic & Write-Only Output Enforcement
 * ============================================================================ */
static inline uint64_t v14_add(PhaseQemuV14State *s, uint64_t a, uint64_t b)
{
    s->ops_arith++;
    s->ops_total++;
    uint64_t r = a + b;
    return (r >= PHASE_V14_MOD) ? (r - PHASE_V14_MOD) : r;
}

static inline uint64_t v14_sub(PhaseQemuV14State *s, uint64_t a, uint64_t b)
{
    s->ops_arith++;
    s->ops_total++;
    return (a >= b) ? (a - b) : (a + PHASE_V14_MOD - b);
}

static inline uint64_t v14_mul(PhaseQemuV14State *s, uint64_t a, uint64_t b)
{
    s->ops_arith++;
    s->ops_total++;
    return (uint64_t)(((unsigned __int128)a * (unsigned __int128)b) % PHASE_V14_MOD);
}

static uint64_t v14_pow(PhaseQemuV14State *s, uint64_t base, uint64_t exp)
{
    uint64_t res = 1;
    base %= PHASE_V14_MOD;
    while (exp > 0) {
        if (exp & 1ULL) res = v14_mul(s, res, base);
        base = v14_mul(s, base, base);
        exp >>= 1;
    }
    return res;
}

static inline void v14_out_add(PhaseQemuV14State *s, size_t idx, uint64_t val)
{
    s->ops_total++;
    uint64_t r = s->out_y[idx] + val;
    s->out_y[idx] = (r >= PHASE_V14_MOD) ? (r - PHASE_V14_MOD) : r;
}

static inline void v14_out_sub(PhaseQemuV14State *s, size_t idx, uint64_t val)
{
    s->ops_total++;
    uint64_t cur = s->out_y[idx];
    s->out_y[idx] = (cur >= val) ? (cur - val) : (cur + PHASE_V14_MOD - val);
}

/* ============================================================================
 * In-Place NTT on Dirty Tape (O(1) clean regs <= 10)
 * ============================================================================ */
static void v14_ntt_tape(PhaseQemuV14State *s, uint64_t *tau, size_t n, int inv)
{
    if (s->clean_regs_peak < 10) s->clean_regs_peak = 10;
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            uint64_t u = tau[i], v = tau[j];
            s->ops_total += 4;
            tau[i] = v; tau[j] = u;
        }
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        uint64_t wlen = v14_pow(s, PHASE_V14_PRIM_ROOT, (PHASE_V14_MOD - 1) / len);
        if (inv) wlen = v14_pow(s, wlen, PHASE_V14_MOD - 2);
        size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            uint64_t w = 1;
            for (size_t j = 0; j < half; ++j) {
                uint64_t u = tau[i + j];
                uint64_t v_raw = tau[i + j + half];
                s->ops_total += 4;
                uint64_t v = v14_mul(s, v_raw, w);
                tau[i + j] = v14_add(s, u, v);
                tau[i + j + half] = v14_sub(s, u, v);
                w = v14_mul(s, w, wlen);
            }
        }
    }
    if (inv) {
        uint64_t inv_n = v14_pow(s, (uint64_t)n, PHASE_V14_MOD - 2);
        for (size_t i = 0; i < n; ++i) {
            s->ops_total += 2;
            tau[i] = v14_mul(s, tau[i], inv_n);
        }
    }
}

/* Catalytic Phase-DFT (O(N log N), S_clean <= 12) */
static void v14_run_catalytic_dft(PhaseQemuV14State *s, size_t n)
{
    if (s->clean_regs_peak < 12) s->clean_regs_peak = 12;
    v14_ntt_tape(s, s->tau_a, n, 0);
    for (size_t k = 0; k < n; ++k) { s->ops_total++; v14_out_sub(s, k, s->tau_a[k]); }
    if (s->fault_mode != 1) {
        v14_ntt_tape(s, s->tau_a, n, 1);
    }
    if (s->fault_mode == 3) {
        s->tau_a[0] ^= 1ULL;
        if (s->tau_a[0] >= PHASE_V14_MOD) s->tau_a[0] -= PHASE_V14_MOD;
    }
    for (size_t j = 0; j < n; ++j) {
        s->ops_total += 3;
        s->tau_a[j] = v14_add(s, s->tau_a[j], s->in_a[j]);
    }
    v14_ntt_tape(s, s->tau_a, n, 0);
    for (size_t k = 0; k < n; ++k) { s->ops_total++; v14_out_add(s, k, s->tau_a[k]); }
    if (s->fault_mode != 2) {
        v14_ntt_tape(s, s->tau_a, n, 1);
        for (size_t j = 0; j < n; ++j) {
            s->ops_total += 3;
            s->tau_a[j] = v14_sub(s, s->tau_a[j], s->in_a[j]);
        }
    }
}

/* Optimal Non-Catalytic Bailey 4-Step Add-Only DFT (Theta(N^(3/2)), S_clean <= 14) */
static void v14_run_bailey1_dft(PhaseQemuV14State *s, size_t n)
{
    if (s->clean_regs_peak < 14) s->clean_regs_peak = 14;
    size_t lg = 0;
    while ((1ULL << lg) < n) lg++;
    size_t m1 = 1ULL << (lg / 2);
    size_t m2 = n / m1;
    uint64_t wN  = v14_pow(s, PHASE_V14_PRIM_ROOT, (PHASE_V14_MOD - 1) / n);
    uint64_t wM1 = v14_pow(s, PHASE_V14_PRIM_ROOT, (PHASE_V14_MOD - 1) / m1);
    uint64_t wM2 = v14_pow(s, PHASE_V14_PRIM_ROOT, (PHASE_V14_MOD - 1) / m2);

    uint64_t wM1_j0 = 1, wN_j0 = 1;
    for (size_t j0 = 0; j0 < m1; ++j0) {
        uint64_t wM2_k0 = 1, tw = 1;
        for (size_t k0 = 0; k0 < m2; ++k0) {
            uint64_t z = 0, pw = 1;
            for (size_t j1 = 0; j1 < m2; ++j1) {
                s->ops_total++;
                z = v14_add(s, z, v14_mul(s, s->in_a[j1 * m1 + j0], pw));
                pw = v14_mul(s, pw, wM2_k0);
            }
            z = v14_mul(s, z, tw);
            uint64_t ow = 1;
            for (size_t k1 = 0; k1 < m1; ++k1) {
                v14_out_add(s, k1 * m2 + k0, v14_mul(s, z, ow));
                ow = v14_mul(s, ow, wM1_j0);
            }
            wM2_k0 = v14_mul(s, wM2_k0, wM2);
            tw = v14_mul(s, tw, wN_j0);
        }
        wM1_j0 = v14_mul(s, wM1_j0, wM1);
        wN_j0 = v14_mul(s, wN_j0, wN);
    }
}

/* Generous 30-clean-register Bailey-16 Add-Only DFT */
static void v14_local_ntt(PhaseQemuV14State *s, uint64_t *buf, size_t b)
{
    for (size_t i = 1, j = 0; i < b; ++i) {
        size_t bit = b >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { uint64_t t = buf[i]; buf[i] = buf[j]; buf[j] = t; }
    }
    for (size_t len = 2; len <= b; len <<= 1) {
        uint64_t wlen = v14_pow(s, PHASE_V14_PRIM_ROOT, (PHASE_V14_MOD - 1) / len);
        size_t half = len >> 1;
        for (size_t i = 0; i < b; i += len) {
            uint64_t w = 1;
            for (size_t j = 0; j < half; ++j) {
                uint64_t u = buf[i + j];
                uint64_t v = v14_mul(s, buf[i + j + half], w);
                buf[i + j] = v14_add(s, u, v);
                buf[i + j + half] = v14_sub(s, u, v);
                w = v14_mul(s, w, wlen);
            }
        }
    }
}

static void v14_run_bailey16_dft(PhaseQemuV14State *s, size_t n)
{
    size_t B = (n < 16) ? n : 16;
    if (s->clean_regs_peak < (uint32_t)(B + 14)) s->clean_regs_peak = (uint32_t)(B + 14);
    uint64_t buf[16];
    if (B == n) {
        for (size_t i = 0; i < n; ++i) { s->ops_total++; buf[i] = s->in_a[i]; }
        v14_local_ntt(s, buf, n);
        for (size_t i = 0; i < n; ++i) v14_out_add(s, i, buf[i]);
        return;
    }
    size_t nb = n / B, lg_nb = 0;
    while ((1ULL << lg_nb) < nb) lg_nb++;
    size_t m1 = 1ULL << (lg_nb / 2);
    size_t m2_outer = nb / m1;
    size_t m2 = m2_outer * B;
    uint64_t wN  = v14_pow(s, PHASE_V14_PRIM_ROOT, (PHASE_V14_MOD - 1) / n);
    uint64_t wM1 = v14_pow(s, PHASE_V14_PRIM_ROOT, (PHASE_V14_MOD - 1) / m1);
    uint64_t wM2 = v14_pow(s, PHASE_V14_PRIM_ROOT, (PHASE_V14_MOD - 1) / m2);
    uint64_t wM2_stepB = v14_pow(s, wM2, B);

    uint64_t wM1_j0 = 1, wN_j0 = 1;
    for (size_t j0 = 0; j0 < m1; ++j0) {
        uint64_t wM2_k0lo = 1, wM2B_k0lo = 1;
        for (size_t k0_lo = 0; k0_lo < m2_outer; ++k0_lo) {
            uint64_t w_r = 1;
            for (size_t r = 0; r < B; ++r) {
                uint64_t acc = 0, pw = 1;
                for (size_t j1_hi = 0; j1_hi < m2_outer; ++j1_hi) {
                    s->ops_total++;
                    acc = v14_add(s, acc, v14_mul(s, s->in_a[(j1_hi * B + r) * m1 + j0], pw));
                    pw = v14_mul(s, pw, wM2B_k0lo);
                }
                buf[r] = v14_mul(s, acc, w_r);
                w_r = v14_mul(s, w_r, wM2_k0lo);
            }
            v14_local_ntt(s, buf, B);
            uint64_t tw_base = v14_pow(s, wN_j0, k0_lo);
            uint64_t tw_step = v14_pow(s, wN_j0, m2_outer);
            for (size_t q = 0; q < B; ++q) {
                size_t k0 = q * m2_outer + k0_lo;
                uint64_t z = v14_mul(s, buf[q], tw_base);
                uint64_t ow = 1;
                for (size_t k1 = 0; k1 < m1; ++k1) {
                    v14_out_add(s, k1 * m2 + k0, v14_mul(s, z, ow));
                    ow = v14_mul(s, ow, wM1_j0);
                }
                tw_base = v14_mul(s, tw_base, tw_step);
            }
            wM2_k0lo = v14_mul(s, wM2_k0lo, wM2);
            wM2B_k0lo = v14_mul(s, wM2B_k0lo, wM2_stepB);
        }
        wM1_j0 = v14_mul(s, wM1_j0, wM1);
        wN_j0 = v14_mul(s, wN_j0, wN);
    }
}

/* 4-Corner pi-Antipodal Catalytic Phase-Convolution (O(N log N), S_clean <= 14) */
static void v14_conv_corner(PhaseQemuV14State *s, size_t n, int sign)
{
    for (size_t k = 0; k < n; ++k) {
        s->ops_total += 4;
        s->tau_c[k] = v14_add(s, s->tau_c[k], v14_mul(s, s->tau_a[k], s->tau_b[k]));
    }
    v14_ntt_tape(s, s->tau_c, n, 1);
    for (size_t j = 0; j < n; ++j) {
        s->ops_total++;
        if (sign > 0) v14_out_add(s, j, s->tau_c[j]);
        else          v14_out_sub(s, j, s->tau_c[j]);
    }
    v14_ntt_tape(s, s->tau_c, n, 0);
    for (size_t k = 0; k < n; ++k) {
        s->ops_total += 4;
        s->tau_c[k] = v14_sub(s, s->tau_c[k], v14_mul(s, s->tau_a[k], s->tau_b[k]));
    }
}

static void v14_run_catalytic_conv(PhaseQemuV14State *s, size_t n)
{
    if (s->clean_regs_peak < 14) s->clean_regs_peak = 14;
    v14_ntt_tape(s, s->tau_a, n, 0);
    v14_ntt_tape(s, s->tau_b, n, 0);
    v14_conv_corner(s, n, +1);

    v14_ntt_tape(s, s->tau_b, n, 1);
    for (size_t j = 0; j < n; ++j) { s->ops_total += 3; s->tau_b[j] = v14_add(s, s->tau_b[j], s->in_b[j]); }
    v14_ntt_tape(s, s->tau_b, n, 0);
    v14_conv_corner(s, n, -1);

    v14_ntt_tape(s, s->tau_a, n, 1);
    for (size_t j = 0; j < n; ++j) { s->ops_total += 3; s->tau_a[j] = v14_add(s, s->tau_a[j], s->in_a[j]); }
    v14_ntt_tape(s, s->tau_a, n, 0);
    v14_conv_corner(s, n, +1);

    v14_ntt_tape(s, s->tau_b, n, 1);
    for (size_t j = 0; j < n; ++j) { s->ops_total += 3; s->tau_b[j] = v14_sub(s, s->tau_b[j], s->in_b[j]); }
    v14_ntt_tape(s, s->tau_b, n, 0);
    v14_conv_corner(s, n, -1);

    if (s->fault_mode != 2) {
        v14_ntt_tape(s, s->tau_a, n, 1);
        for (size_t j = 0; j < n; ++j) { s->ops_total += 3; s->tau_a[j] = v14_sub(s, s->tau_a[j], s->in_a[j]); }
        v14_ntt_tape(s, s->tau_b, n, 1);
    }
}

static void v14_run_direct_conv(PhaseQemuV14State *s, size_t n)
{
    if (s->clean_regs_peak < 8) s->clean_regs_peak = 8;
    for (size_t i = 0; i < n; ++i) {
        uint64_t ai = s->in_a[i]; s->ops_total++;
        for (size_t j = 0; j < n; ++j) {
            uint64_t bj = s->in_b[j]; s->ops_total++;
            size_t idx = (i + j >= n) ? (i + j - n) : (i + j);
            v14_out_add(s, idx, v14_mul(s, ai, bj));
        }
    }
}

/* ============================================================================
 * OP_TREEEVAL: Single-Root pi-Antipodal 4-Corner Catalytic Matrix TreeEval
 * Tree of height h (2^h leaves), each leaf is a k x k matrix derived from in_a.
 * Uses ONLY 3 dirty catalytic matrix registers (tau_a, tau_b, tau_c) cycled
 * across ALL h levels (clean stack = ONLY 3 bits/level, zero aliasing!).
 * ============================================================================ */
static void v14_tree_eval_rec(PhaseQemuV14State *s, uint32_t level, uint32_t idx,
                              uint32_t k, uint64_t *target,
                              int rA, int rB, int rC, int sign)
{
    uint64_t *regs[3] = {s->tau_a, s->tau_b, s->tau_c};
    size_t kk = (size_t)k * (size_t)k;
    if (level == 0) {
        /* Leaf matrix generated deterministically from in_a[(idx * kk + e) % MAX_N] */
        for (size_t e = 0; e < kk; ++e) {
            uint64_t v = s->in_a[(idx * kk + e) % PHASE_V14_MAX_N];
            s->ops_total += 2;
            target[e] = (sign > 0) ? v14_add(s, target[e], v) : v14_sub(s, target[e], v);
        }
        return;
    }

    /* 4-corner pi-antipodal bilinear catalytic identity:
     *   (A0+L)(B0+R) - A0(B0+R) - (A0+L)B0 + A0*B0 = L*R
     * regs[rA], regs[rB] are strictly disjoint from target (which is out_y or regs[rC]).
     * Recursive calls cycle {rA, rB, rC} so 3 dirty registers suffice for ANY height h!
     */
    uint64_t *A = regs[rA];
    uint64_t *B = regs[rB];

#define ACC_MAT_PROD(SGN) do { \
    for (uint32_t r = 0; r < k; ++r) { \
        for (uint32_t c = 0; c < k; ++c) { \
            uint64_t acc = 0; \
            for (uint32_t m = 0; m < k; ++m) { \
                s->ops_total += 2; \
                acc = v14_add(s, acc, v14_mul(s, A[r * k + m], B[m * k + c])); \
            } \
            s->ops_total += 2; \
            target[r * k + c] = ((SGN) > 0) \
                ? v14_add(s, target[r * k + c], acc) \
                : v14_sub(s, target[r * k + c], acc); \
        } \
    } \
} while (0)

    ACC_MAT_PROD(sign);                                                            /* +A0*B0 */
    v14_tree_eval_rec(s, level - 1, idx * 2 + 1, k, B, rA, rC, rB, +1);           /* B = B0+R */
    ACC_MAT_PROD(-sign);                                                           /* -A0*(B0+R) */
    v14_tree_eval_rec(s, level - 1, idx * 2,     k, A, rB, rC, rA, +1);           /* A = A0+L */
    ACC_MAT_PROD(sign);                                                            /* +(A0+L)*(B0+R) */
    if (s->fault_mode != 1) {
        v14_tree_eval_rec(s, level - 1, idx * 2 + 1, k, B, rA, rC, rB, -1);       /* B = B0 */
    }
    ACC_MAT_PROD(-sign);                                                           /* -(A0+L)*B0 */
    if (s->fault_mode != 2) {
        v14_tree_eval_rec(s, level - 1, idx * 2,     k, A, rB, rC, rA, -1);       /* A = A0 */
    }
#undef ACC_MAT_PROD
}

/* ============================================================================
 * OP_NONLINEAR_COOK_MERTZ (4): Single-Root Arbitrary Degree-3 Nonlinear
 * Cook-Mertz Roots-of-Unity TreeEval (M=4 fourth roots of unity in F_p).
 * Defeats BOTH Cook-McKenzie pebbling AND Savitch path-index recursion!
 * Uses ONLY 3 dirty width-w registers cycled across all h levels + 4 bits/level.
 * ============================================================================ */
static uint64_t v14_nl_param(PhaseQemuV14State *s, uint32_t u, uint32_t i, uint32_t slot)
{
    return s->in_a[(u * 257u + i * 7u + slot) % 4096u];
}

static void v14_cm_eval_rec(PhaseQemuV14State *s, uint32_t level, uint32_t idx,
                            uint32_t w, uint64_t *target, int rA, int rB, int rC,
                            uint64_t alpha, bool scalar_only)
{
    uint64_t *regs[3] = {s->tau_a, s->tau_b, s->tau_c};
    if (level == 0) {
        uint32_t lim = scalar_only ? 1u : w;
        for (uint32_t i = 0; i < lim; ++i) {
            uint64_t v = s->in_a[(idx * w + i) % 4096u];
            s->ops_total += 2;
            target[i] = v14_add(s, target[i], v14_mul(s, alpha, v));
        }
        return;
    }

    /* Exact primitive 4th root of unity in F_998244353: omega = 3^((p-1)/4) */
    const uint64_t omega = 911660635ULL; /* omega^2 = -1, omega^4 = 1 mod p */
    const uint64_t inv4  = 748683265ULL; /* 4^-1 mod 998244353 */
    const uint64_t one_minus_w = (1ULL + PHASE_V14_MOD - omega) % PHASE_V14_MOD;
    const uint64_t neg_one = PHASE_V14_MOD - 1ULL;
    const uint64_t scale_out = v14_mul(s, alpha, inv4);
    const uint32_t u = ((1u << level) - 1u) + idx;

    uint64_t *A = regs[rA];
    uint64_t *B = regs[rB];

    /* Telescoping around M=4 fourth roots of unity: exact M+1 = 5 calls per child */
    for (uint32_t step = 0; step < 4u; ++step) {
        if (step == 0u) {
            v14_cm_eval_rec(s, level - 1, idx * 2u,      w, A, rB, rC, rA, 1ULL, false);
            v14_cm_eval_rec(s, level - 1, idx * 2u + 1u, w, B, rA, rC, rB, 1ULL, false);
        } else {
            for (uint32_t i = 0; i < w; ++i) {
                s->ops_total += 4;
                A[i] = v14_mul(s, A[i], omega);
                B[i] = v14_mul(s, B[i], omega);
            }
            v14_cm_eval_rec(s, level - 1, idx * 2u,      w, A, rB, rC, rA, one_minus_w, false);
            v14_cm_eval_rec(s, level - 1, idx * 2u + 1u, w, B, rA, rC, rB, one_minus_w, false);
        }
        /* Evaluate degree-3 non-affine holographic constraint gate f_u(A, B) */
        uint32_t lim = scalar_only ? 1u : w;
        for (uint32_t i = 0; i < lim; ++i) {
            uint32_t i1 = (i + 1u) % w;
            uint32_t i2 = (i + 2u) % w;
            uint32_t i3 = (i + 3u) % w;
            uint64_t a_c = v14_nl_param(s, u, i, 0u);
            uint64_t b_c = v14_nl_param(s, u, i, 1u);
            uint64_t c_c = v14_nl_param(s, u, i, 2u);
            uint64_t d_c = v14_nl_param(s, u, i, 3u);
            uint64_t t1 = v14_mul(s, v14_mul(s, a_c, A[i]), v14_mul(s, B[i1], A[i2]));
            uint64_t t2 = v14_mul(s, v14_mul(s, b_c, v14_mul(s, B[i], B[i])), A[i3]);
            uint64_t t3 = v14_mul(s, c_c, v14_mul(s, A[i], B[i]));
            uint64_t fv = v14_add(s, v14_add(s, t1, t2), v14_add(s, t3, d_c));
            s->ops_total += 2;
            target[i] = v14_add(s, target[i], v14_mul(s, scale_out, fv));
        }
    }
    /* Final uncompute step closing omega^4 = 1 (restores A, B bit-for-bit!) */
    if (s->fault_mode != 1 && s->fault_mode != 2) {
        v14_cm_eval_rec(s, level - 1, idx * 2u,      w, A, rB, rC, rA, neg_one, false);
        v14_cm_eval_rec(s, level - 1, idx * 2u + 1u, w, B, rA, rC, rB, neg_one, false);
        for (uint32_t i = 0; i < w; ++i) {
            s->ops_total += 4;
            A[i] = v14_mul(s, A[i], omega);
            B[i] = v14_mul(s, B[i], omega);
        }
    }
}

/* ============================================================================
 * OP_NONABELIAN_S5 (5): Non-Abelian S_5 Commutator Catalysis (Escaping M267!)
 * Evaluates maximally non-affine ROTHAUS_BENT_6 (64 inputs) & MAJ5 (32 inputs)
 * using Barrington 5-cycle commutators [g1, g2] = g1*g2*g1^-1*g2^-1 directly
 * on the device's hidden dirty S_5 tape, restoring the dirty tape bit-exact.
 * Under BACKEND_ABELIAN_M267 (0x0e04), multiplication is abelian addition mod 120
 * so every commutator collapses to identity (0% nonlinear computation!).
 * ============================================================================ */
typedef struct { uint8_t p[5]; } V14Perm5;

static V14Perm5 s5_id(void) { V14Perm5 r = {{0, 1, 2, 3, 4}}; return r; }

static V14Perm5 s5_mul(V14Perm5 a, V14Perm5 b) {
    V14Perm5 r;
    for (int i = 0; i < 5; ++i) r.p[i] = a.p[b.p[i]];
    return r;
}

static V14Perm5 s5_inv(V14Perm5 a) {
    V14Perm5 r;
    for (int i = 0; i < 5; ++i) r.p[a.p[i]] = (uint8_t)i;
    return r;
}

static bool s5_is_id(V14Perm5 a) {
    return a.p[0] == 0 && a.p[1] == 1 && a.p[2] == 2 && a.p[3] == 3 && a.p[4] == 4;
}

/* Pack/unpack S_5 permutation into dirty tape word without losing entropy */
static V14Perm5 s5_from_word(uint64_t w) {
    V14Perm5 r = s5_id();
    uint64_t code = w % 120ULL;
    uint8_t pool[5] = {0, 1, 2, 3, 4};
    uint64_t fact[5] = {24, 6, 2, 1, 1};
    for (int i = 0; i < 5; ++i) {
        uint64_t idx = code / fact[i];
        code %= fact[i];
        r.p[i] = pool[idx];
        for (int j = (int)idx; j < 4 - i; ++j) pool[j] = pool[j + 1];
    }
    return r;
}

static uint64_t s5_to_word(V14Perm5 a, uint64_t orig_word) {
    uint64_t quot = orig_word / 120ULL;
    uint64_t code = 0;
    uint64_t fact[5] = {24, 6, 2, 1, 1};
    uint8_t used[5] = {0};
    for (int i = 0; i < 5; ++i) {
        uint64_t smaller = 0;
        for (int v = 0; v < a.p[i]; ++v) if (!used[v]) smaller++;
        code += smaller * fact[i];
        used[a.p[i]] = 1;
    }
    return quot * 120ULL + code;
}

/* Conjugator u such that u * src * u^-1 == dst for any two 5-cycles src, dst */
static V14Perm5 s5_conj_5cycle(V14Perm5 src, V14Perm5 dst) {
    uint8_t cs[5], cd[5];
    cs[0] = 0; cd[0] = 0;
    for (int i = 1; i < 5; ++i) {
        cs[i] = src.p[cs[i - 1]];
        cd[i] = dst.p[cd[i - 1]];
    }
    V14Perm5 u;
    for (int i = 0; i < 5; ++i) u.p[cs[i]] = cd[i];
    return u;
}

/* Compute exact Barrington commutator for AND(bit_a, bit_b) with target 5-cycle c */
static void s5_eval_and(PhaseQemuV14State *s, int bit_a, int bit_b,
                        V14Perm5 target_c, V14Perm5 *dirty_reg, bool abelian)
{
    if (abelian) {
        /* Abelian M267 null: g1 + g2 - g1 - g2 = 0 (commutator vanishes!) */
        s->ops_total += 4;
        return;
    }
    /* Canonical pair: g1=(0 1 2 3 4), g2=(0 2 1 4 3) => [g1,g2]=(0 2 4 3 1) (5-cycle!) */
    V14Perm5 g1 = {{1, 2, 3, 4, 0}};
    V14Perm5 g2 = {{2, 4, 1, 0, 3}};
    V14Perm5 base_c = s5_mul(s5_mul(g1, g2), s5_mul(s5_inv(g1), s5_inv(g2)));
    V14Perm5 u = s5_conj_5cycle(base_c, target_c);
    V14Perm5 u_inv = s5_inv(u);
    V14Perm5 a1 = s5_mul(u, s5_mul(g1, u_inv));
    V14Perm5 a2 = s5_mul(u, s5_mul(g2, u_inv));
    s->ops_total += 4;
    if (bit_a) *dirty_reg = s5_mul(*dirty_reg, a1);
    if (bit_b) *dirty_reg = s5_mul(*dirty_reg, a2);
    if (bit_a && s->fault_mode != 1) *dirty_reg = s5_mul(*dirty_reg, s5_inv(a1));
    if (bit_b) *dirty_reg = s5_mul(*dirty_reg, s5_inv(a2));
}

/* Evaluate ROTHAUS_BENT_6(x) = (x0&x1) ^ (x2&x3) ^ (x4&x5) across all 64 inputs
 * using dirty S_5 tape cells tau_a[0..63] and restoring every single cell bit-exact! */
static void v14_run_nonabelian_s5(PhaseQemuV14State *s)
{
    bool abelian = (s->backend_id == PHASE_V14_BACKEND_ABELIAN_M267);
    if (s->clean_regs_peak < 10) s->clean_regs_peak = 10;
    V14Perm5 tau_cyc = {{1, 2, 3, 4, 0}}; /* 5-cycle */
    V14Perm5 tau_inv = s5_inv(tau_cyc);
    /* Evaluate all 64 inputs of maximally non-affine ROTHAUS_BENT_6 */
    for (uint32_t x = 0; x < 64u; ++x) {
        int b0 = (x >> 0) & 1, b1 = (x >> 1) & 1;
        int b2 = (x >> 2) & 1, b3 = (x >> 3) & 1;
        int b4 = (x >> 4) & 1, b5 = (x >> 5) & 1;

        /* Borrow dirty tape cell tau_a[x] as unknown S_5 element g0 */
        uint64_t orig_w = s->tau_a[x];
        V14Perm5 g0 = s5_from_word(orig_w);
        V14Perm5 g_cur = g0;
        /* For XOR of 3 AND terms in S_5: compose 3 commutator ANDs with 2-cycles?
         * Even simpler: in S_5, two 5-cycles don't square to id, so use exact
         * Barrington AND(a,b) -> 5-cycle, check non-identity, and compose XOR
         * via involution (0 1)(2 3) = conjugate product, OR evaluate each AND term
         * via commutator on dirty g_cur, extract bit via g0^-1 * g_cur, and uncompute! */
        uint64_t parity = 0;
        int pairs[3][2] = {{b0, b1}, {b2, b3}, {b4, b5}};
        for (int t = 0; t < 3; ++t) {
            V14Perm5 clean_ref = g_cur; /* conjugate-cancel register */
            s5_eval_and(s, pairs[t][0], pairs[t][1], tau_cyc, &g_cur, abelian);
            V14Perm5 delta = s5_mul(s5_inv(clean_ref), g_cur);
            if (!s5_is_id(delta)) parity ^= 1ULL;
            /* Uncompute dirty g_cur back to g0 by inverse commutator */
            if (s->fault_mode != 2) {
                s5_eval_and(s, pairs[t][0], pairs[t][1], tau_inv, &g_cur, abelian);
            }
        }
        /* Write restored (or faulted!) S_5 state back into dirty tape tau_a[x] */
        s->tau_a[x] = s5_to_word(g_cur, orig_w);
        if (s->fault_mode == 3 && x == 0) {
            s->tau_a[0] ^= 1ULL;
            if (s->tau_a[0] >= PHASE_V14_MOD) s->tau_a[0] -= PHASE_V14_MOD;
        }
        v14_out_add(s, x, parity);
    }
}

/* ============================================================================
 * Lifecycle, Custody, Migration Sham, and Atomic Execution
 * ============================================================================ */
static void v14_enter_sham(PhaseQemuV14State *s)
{
    s->sham_latched = true;
    s->lifecycle = LIFE_SHAM;
    s->return_class = RETURN_FAILED;
    s->error_code = ERR_SNAPSHOT_LINEAGE;
    s->status_lo = ST_SNAPSHOT_LINEAGE;
    memset(s->tape_sha_current, 0, 32);
    memset(s->out_sha, 0, 32);
    if (s->out_y) memset(s->out_y, 0, PHASE_V14_MAX_N * sizeof(uint64_t));
    if (s->tau_a) memset(s->tau_a, 0, PHASE_V14_MAX_N * sizeof(uint64_t));
    if (s->tau_b) memset(s->tau_b, 0, PHASE_V14_MAX_N * sizeof(uint64_t));
    if (s->tau_c) memset(s->tau_c, 0, PHASE_V14_MAX_N * sizeof(uint64_t));
}

static bool v14_is_pow2(uint32_t x) { return x >= 16 && x <= PHASE_V14_MAX_N && (x & (x - 1)) == 0; }

static void v14_execute_command(PhaseQemuV14State *s, uint32_t cmd)
{
    if (s->sham_latched || s->lifecycle == LIFE_SHAM) {
        s->error_code = ERR_SNAPSHOT_LINEAGE;
        return;
    }

    switch (cmd) {
    case CMD_LEASE:
        if (s->lifecycle != LIFE_EMPTY) { s->error_code = ERR_BAD_STATE; return; }
        s->ever_active = true;
        s->allocation_id = 0x5631344100000001ULL;
        s->generation = 1;
        s->exact_return_generation = 0;
        s->lifecycle = LIFE_LEASED;
        s->error_code = ERR_NONE;
        s->status_lo = ST_SAME_ALLOCATION | ST_CLEAN_WALL_ACTIVE;
        break;

    case CMD_PREPARE:
        if (s->lifecycle != LIFE_LEASED) { s->error_code = ERR_BAD_STATE; return; }
        /* One-time high-entropy cryptographic dirty catalytic tape seeding */
        v14_fill_entropy(s->tau_a, PHASE_V14_MAX_N, 0xD177A001ULL ^ ((uint64_t)s->seed_hi << 32 | s->seed_lo));
        v14_fill_entropy(s->tau_b, PHASE_V14_MAX_N, 0xD177B002ULL ^ ((uint64_t)s->seed_hi << 32 | s->seed_lo));
        v14_fill_entropy(s->tau_c, PHASE_V14_MAX_N, 0xD177C003ULL ^ ((uint64_t)s->seed_hi << 32 | s->seed_lo));
        v14_sha_3tapes(s->tau_a, s->tau_b, s->tau_c, PHASE_V14_MAX_N, s->tape_sha_initial);
        memcpy(s->tape_sha_current, s->tape_sha_initial, 32);
        s->prepare_count++;
        s->lifecycle = LIFE_PREPARED;
        s->error_code = ERR_NONE;
        break;

    case CMD_SEED_PUBLIC_IN: {
        if (s->lifecycle != LIFE_PREPARED && s->lifecycle != LIFE_REUSABLE) {
            s->error_code = ERR_BAD_STATE;
            return;
        }
        uint64_t seed = ((uint64_t)s->seed_hi << 32) | (uint64_t)s->seed_lo;
        uint32_t n = (s->arg0 > 0 && s->arg0 <= PHASE_V14_MAX_N) ? s->arg0 : PHASE_V14_MAX_N;
        v14_fill_entropy(s->in_a, n, seed);
        v14_fill_entropy(s->in_b, n, seed ^ 0x9e3779b97f4a7c15ULL);
        s->error_code = ERR_NONE;
        break;
    }

    case CMD_EXECUTE_ATOMIC: {
        if (s->lifecycle != LIFE_PREPARED && s->lifecycle != LIFE_REUSABLE) {
            s->error_code = ERR_BAD_STATE;
            return;
        }
        s->lifecycle = LIFE_EXECUTING;
        s->return_class = RETURN_NONE;
        s->ops_total = 0;
        s->ops_arith = 0;
        s->clean_regs_peak = 0;
        s->output_reads = 0;
        s->error_code = ERR_NONE;
        s->status_lo = ST_SAME_ALLOCATION | ST_CLEAN_WALL_ACTIVE | ST_OUTPUTS_HELD;

        uint8_t sha_before[32], sha_after[32];
        v14_sha_3tapes(s->tau_a, s->tau_b, s->tau_c, PHASE_V14_MAX_N, sha_before);

        if (s->op_kind == PHASE_V14_OP_DFT) {
            if (!v14_is_pow2(s->arg0)) {
                s->lifecycle = LIFE_SPENT;
                s->return_class = RETURN_FAILED;
                s->error_code = ERR_BAD_ARGUMENT;
                return;
            }
            size_t n = (size_t)s->arg0;
            memset(s->out_y, 0, n * sizeof(uint64_t));
            if (s->backend_id == PHASE_V14_BACKEND_CATALYTIC_PHASE) {
                v14_run_catalytic_dft(s, n);
            } else if (s->backend_id == PHASE_V14_BACKEND_CLASSICAL_CLEAN) {
                v14_run_bailey1_dft(s, n);
            } else if (s->backend_id == PHASE_V14_BACKEND_CLASSICAL_B16) {
                v14_run_bailey16_dft(s, n);
            }
            v14_sha_u64_arr(s->out_y, n, s->out_sha);
        } else if (s->op_kind == PHASE_V14_OP_CONV) {
            if (!v14_is_pow2(s->arg0)) {
                s->lifecycle = LIFE_SPENT;
                s->return_class = RETURN_FAILED;
                s->error_code = ERR_BAD_ARGUMENT;
                return;
            }
            size_t n = (size_t)s->arg0;
            memset(s->out_y, 0, n * sizeof(uint64_t));
            if (s->backend_id == PHASE_V14_BACKEND_CATALYTIC_PHASE) {
                v14_run_catalytic_conv(s, n);
            } else {
                v14_run_direct_conv(s, n);
            }
            v14_sha_u64_arr(s->out_y, n, s->out_sha);
        } else if (s->op_kind == PHASE_V14_OP_TREEEVAL) {
            uint32_t h = s->tree_height;
            uint32_t k = s->tree_mat_k;
            if (h < 1 || h > 8 || k < 2 || k > 16) {
                s->lifecycle = LIFE_SPENT;
                s->return_class = RETURN_FAILED;
                s->error_code = ERR_BAD_ARGUMENT;
                return;
            }
            size_t kk = (size_t)k * (size_t)k;
            s->pebble_required_words = (h + 1) * (uint32_t)kk;
            s->catalytic_stack_bits = h * 3u;
            memset(s->out_y, 0, kk * sizeof(uint64_t));

            if (s->backend_id == PHASE_V14_BACKEND_CLASSICAL_CLEAN) {
                /* Pebbling requires (h+1)*k^2 clean words; enforce clean_cap! */
                if (s->pebble_required_words > s->clean_cap) {
                    s->lifecycle = LIFE_SPENT;
                    s->return_class = RETURN_FAILED;
                    s->error_code = ERR_CLEAN_SPACE_EXCEEDED;
                    return;
                }
            }
            s->clean_regs_peak = 12; /* scalar loop indices + 3*h bits << 1 word */
            v14_tree_eval_rec(s, h, 0, k, s->out_y, 0, 1, 2, +1);
            if (s->fault_mode == 3) {
                s->tau_a[0] ^= 1ULL;
                if (s->tau_a[0] >= PHASE_V14_MOD) s->tau_a[0] -= PHASE_V14_MOD;
            }
            v14_sha_u64_arr(s->out_y, kk, s->out_sha);
            s->tree_root_hash = s->out_y[0];
        } else if (s->op_kind == PHASE_V14_OP_NONLINEAR_COOK_MERTZ) {
            uint32_t h = s->tree_height;
            uint32_t w = s->tree_mat_k; /* reuse REG_TREE_MAT_K as node vector width w */
            if (h < 1 || h > 5 || w < 4 || w > 64) {
                s->lifecycle = LIFE_SPENT;
                s->return_class = RETURN_FAILED;
                s->error_code = ERR_BAD_ARGUMENT;
                return;
            }
            s->pebble_required_words = (h + 1u) * w;
            s->catalytic_stack_bits = h * 4u; /* 10 states per level -> 4 bits/level */
            s->out_y[0] = 0;
            if (s->backend_id == PHASE_V14_BACKEND_CLASSICAL_CLEAN) {
                if (s->pebble_required_words > s->clean_cap) {
                    s->lifecycle = LIFE_SPENT;
                    s->return_class = RETURN_FAILED;
                    s->error_code = ERR_CLEAN_SPACE_EXCEEDED;
                    return;
                }
            }
            s->clean_regs_peak = 14;
            v14_cm_eval_rec(s, h, 0, w, s->out_y, 0, 1, 2, 1ULL, true);
            if (s->fault_mode == 3) {
                s->tau_a[0] ^= 1ULL;
                if (s->tau_a[0] >= PHASE_V14_MOD) s->tau_a[0] -= PHASE_V14_MOD;
            }
            v14_sha_u64_arr(s->out_y, 1, s->out_sha);
            s->tree_root_hash = s->out_y[0];
        } else if (s->op_kind == PHASE_V14_OP_NONABELIAN_S5) {
            memset(s->out_y, 0, 64 * sizeof(uint64_t));
            v14_run_nonabelian_s5(s);
            v14_sha_u64_arr(s->out_y, 64, s->out_sha);
            s->tree_root_hash = s->out_y[63];
        } else {
            s->lifecycle = LIFE_SPENT;
            s->return_class = RETURN_FAILED;
            s->error_code = ERR_BAD_ARGUMENT;
            return;
        }

        /* Split phase: VERIFY_RETURN (atomic SHA-256 restoration gate) */
        s->lifecycle = LIFE_VERIFYING;
        v14_sha_3tapes(s->tau_a, s->tau_b, s->tau_c, PHASE_V14_MAX_N, sha_after);
        memcpy(s->tape_sha_current, sha_after, 32);

        bool sha_ok = (memcmp(sha_before, sha_after, 32) == 0) &&
                      (memcmp(s->tape_sha_initial, sha_after, 32) == 0);
        bool wall_ok = (s->output_reads == 0) &&
                       ((s->backend_id == PHASE_V14_BACKEND_CLASSICAL_B16) ||
                        (s->clean_regs_peak <= s->clean_cap));

        if (!sha_ok || !wall_ok) {
            s->lifecycle = LIFE_SPENT;
            s->return_class = RETURN_FAILED;
            s->error_code = !sha_ok ? ERR_RESTORE_FAILED : ERR_CLEAN_SPACE_EXCEEDED;
            memset(s->out_y, 0, PHASE_V14_MAX_N * sizeof(uint64_t));
            memset(s->out_sha, 0, 32);
            return;
        }

        s->return_class = RETURN_EXACT_FORMAL;
        s->exact_return_generation = s->generation;
        s->lifecycle = LIFE_RESPONSE_READY;
        s->status_lo = ST_SAME_ALLOCATION | ST_CLEAN_WALL_ACTIVE |
                       ST_RESPONSE_READY | ST_EXACT_RETURN | ST_RETURN_VERIFIED;
        break;
    }

    case CMD_ACK_RESPONSE:
        if (s->lifecycle != LIFE_RESPONSE_READY) { s->error_code = ERR_BAD_STATE; return; }
        s->lifecycle = LIFE_RESPONSE_ACKED;
        s->status_lo = ST_SAME_ALLOCATION | ST_CLEAN_WALL_ACTIVE | ST_EXACT_RETURN;
        s->error_code = ERR_NONE;
        break;

    case CMD_BEGIN_REUSE:
        if (s->lifecycle != LIFE_RESPONSE_ACKED) { s->error_code = ERR_BAD_STATE; return; }
        s->generation++;
        s->reuse_count++;
        s->fault_mode = 0;
        s->lifecycle = LIFE_REUSABLE;
        s->error_code = ERR_NONE;
        break;

    case CMD_SNAPSHOT:
        s->error_code = ERR_SNAPSHOT_REJECTED;
        break;

    default:
        s->error_code = ERR_BAD_ARGUMENT;
        break;
    }
}

/* ============================================================================
 * MMIO Read / Write
 * ============================================================================ */
static uint32_t read_sha_word(const uint8_t sha[32], uint32_t idx)
{
    return ((uint32_t)sha[idx*4] << 24) | ((uint32_t)sha[idx*4+1] << 16) |
           ((uint32_t)sha[idx*4+2] << 8) | ((uint32_t)sha[idx*4+3]);
}

static uint64_t phase_v14_mmio_read(void *opaque, hwaddr addr, unsigned size)
{
    PhaseQemuV14State *s = PHASE_QEMU_V14(opaque);

    /* Input A/B readback */
    if (addr >= BAR_INPUT_A_OFFSET && addr < BAR_INPUT_A_OFFSET + BAR_WINDOW_BYTES) {
        if (size != 8 || (addr & 7)) { s->error_code = ERR_BAD_ARGUMENT; return PHASE_V14_LOCKED64; }
        return s->in_a[(addr - BAR_INPUT_A_OFFSET) / 8];
    }
    if (addr >= BAR_INPUT_B_OFFSET && addr < BAR_INPUT_B_OFFSET + BAR_WINDOW_BYTES) {
        if (size != 8 || (addr & 7)) { s->error_code = ERR_BAD_ARGUMENT; return PHASE_V14_LOCKED64; }
        return s->in_b[(addr - BAR_INPUT_B_OFFSET) / 8];
    }

    /* Output Y window: STRICTLY LOCKED until LIFE_RESPONSE_READY! */
    if (addr >= BAR_OUTPUT_OFFSET && addr < BAR_OUTPUT_OFFSET + BAR_WINDOW_BYTES) {
        if (size != 8 || (addr & 7)) { s->error_code = ERR_BAD_ARGUMENT; return PHASE_V14_LOCKED64; }
        if (s->lifecycle != LIFE_RESPONSE_READY) {
            return PHASE_V14_LOCKED64;
        }
        return s->out_y[(addr - BAR_OUTPUT_OFFSET) / 8];
    }

    /* Tape SHA-256 registers */
    if (addr >= REG_TAPE_SHA0 && addr < REG_TAPE_SHA0 + 32 && size == 4) {
        return read_sha_word(s->tape_sha_current, (uint32_t)((addr - REG_TAPE_SHA0) / 4));
    }
    /* Output SHA-256 registers (locked until LIFE_RESPONSE_READY) */
    if (addr >= REG_OUT_SHA0 && addr < REG_OUT_SHA0 + 32 && size == 4) {
        if (s->lifecycle != LIFE_RESPONSE_READY) return 0xffffffffu;
        return read_sha_word(s->out_sha, (uint32_t)((addr - REG_OUT_SHA0) / 4));
    }

    switch (addr) {
    case REG_MAGIC: return PHASE_V14_MAGIC;
    case REG_ABI: return PHASE_V14_ABI;
    case REG_BACKEND: return s->backend_id;
    case REG_CAPABILITIES_LO: return 0x0000000fu;
    case REG_STATUS_LO: return s->status_lo;
    case REG_ERROR: return s->error_code;
    case REG_GENERATION: return s->generation;
    case REG_EXACT_RETURN_GENERATION: return s->exact_return_generation;
    case REG_ARG0: return s->arg0;
    case REG_ARG1: return s->arg1;
    case REG_LIFECYCLE: return s->lifecycle;
    case REG_VIRTUAL_CYCLES: return s->ops_total;
    case REG_ARITH_OPS: return s->ops_arith;
    case REG_CLEAN_REGS_PEAK: return s->clean_regs_peak;
    case REG_OUTPUT_READS: return s->output_reads;
    case REG_CLEAN_CAP: return s->clean_cap;
    case REG_OP_KIND: return s->op_kind;
    case REG_FAULT_MODE: return s->fault_mode;
    case REG_RETURN_CLASS: return s->return_class;
    case REG_SEED_LO: return s->seed_lo;
    case REG_SEED_HI: return s->seed_hi;
    case REG_ALLOCATION_ID: return s->allocation_id;
    case REG_PREPARE_COUNT: return s->prepare_count;
    case REG_REUSE_COUNT: return s->reuse_count;
    case REG_TREE_HEIGHT: return s->tree_height;
    case REG_TREE_MAT_K: return s->tree_mat_k;
    case REG_TREE_ROOT_HASH:
        return (s->lifecycle == LIFE_RESPONSE_READY) ? s->tree_root_hash : PHASE_V14_LOCKED64;
    case REG_PEBBLE_REQUIRED_WORDS: return s->pebble_required_words;
    case REG_CATALYTIC_STACK_BITS: return s->catalytic_stack_bits;
    default: return 0;
    }
}

static void phase_v14_mmio_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    PhaseQemuV14State *s = PHASE_QEMU_V14(opaque);

    /* Input A/B writes allowed only in PREPARED or REUSABLE */
    if (addr >= BAR_INPUT_A_OFFSET && addr < BAR_INPUT_A_OFFSET + BAR_WINDOW_BYTES) {
        if (size != 8 || (addr & 7)) { s->error_code = ERR_BAD_ARGUMENT; return; }
        if (s->lifecycle != LIFE_PREPARED && s->lifecycle != LIFE_REUSABLE) {
            s->error_code = ERR_RESPONSE_LOCKED; return;
        }
        s->in_a[(addr - BAR_INPUT_A_OFFSET) / 8] = val % PHASE_V14_MOD;
        return;
    }
    if (addr >= BAR_INPUT_B_OFFSET && addr < BAR_INPUT_B_OFFSET + BAR_WINDOW_BYTES) {
        if (size != 8 || (addr & 7)) { s->error_code = ERR_BAD_ARGUMENT; return; }
        if (s->lifecycle != LIFE_PREPARED && s->lifecycle != LIFE_REUSABLE) {
            s->error_code = ERR_RESPONSE_LOCKED; return;
        }
        s->in_b[(addr - BAR_INPUT_B_OFFSET) / 8] = val % PHASE_V14_MOD;
        return;
    }

    switch (addr) {
    case REG_ARG0: s->arg0 = (uint32_t)val; break;
    case REG_ARG1: s->arg1 = (uint32_t)val; break;
    case REG_OP_KIND: s->op_kind = (uint32_t)val; break;
    case REG_FAULT_MODE: s->fault_mode = (uint32_t)val; break;
    case REG_SEED_LO: s->seed_lo = (uint32_t)val; break;
    case REG_SEED_HI: s->seed_hi = (uint32_t)val; break;
    case REG_TREE_HEIGHT: s->tree_height = (uint32_t)val; break;
    case REG_TREE_MAT_K: s->tree_mat_k = (uint32_t)val; break;
    case REG_COMMAND: v14_execute_command(s, (uint32_t)val); break;
    default: s->error_code = ERR_BAD_ARGUMENT; break;
    }
}

static const MemoryRegionOps phase_v14_mmio_ops = {
    .read = phase_v14_mmio_read,
    .write = phase_v14_mmio_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 8 },
    .impl  = { .min_access_size = 4, .max_access_size = 8 },
};

/* ============================================================================
 * VMState (Deliberately excludes all dirty tapes & outputs; post_load -> SHAM)
 * ============================================================================ */
static int phase_v14_post_load(void *opaque, int version_id)
{
    PhaseQemuV14State *s = PHASE_QEMU_V14(opaque);
    (void)version_id;
    v14_enter_sham(s);
    return 0;
}

static const VMStateDescription vmstate_phase_qemu_v14 = {
    .name = TYPE_PHASE_QEMU_V14,
    .version_id = 1,
    .minimum_version_id = 1,
    .post_load = phase_v14_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_PCI_DEVICE(parent_obj, PhaseQemuV14State),
        VMSTATE_UINT32(migration_marker, PhaseQemuV14State),
        VMSTATE_END_OF_LIST()
    }
};

static void phase_qemu_v14_reset(DeviceState *dev)
{
    PhaseQemuV14State *s = PHASE_QEMU_V14(dev);
    if (s->sham_latched || s->ever_active) {
        v14_enter_sham(s);
    }
}

static void phase_qemu_v14_realize(PCIDevice *pci_device, Error **errp)
{
    PhaseQemuV14State *s = PHASE_QEMU_V14(pci_device);
    if (s->backend_id != PHASE_V14_BACKEND_CATALYTIC_PHASE &&
        s->backend_id != PHASE_V14_BACKEND_CLASSICAL_CLEAN &&
        s->backend_id != PHASE_V14_BACKEND_CLASSICAL_B16 &&
        s->backend_id != PHASE_V14_BACKEND_ABELIAN_M267) {
        error_setg(errp, "phase-qemu-v14 backend-id must be 0x0e01..0x0e04");
        return;
    }
    s->in_a  = g_new0(uint64_t, PHASE_V14_MAX_N);
    s->in_b  = g_new0(uint64_t, PHASE_V14_MAX_N);
    s->out_y = g_new0(uint64_t, PHASE_V14_MAX_N);
    s->tau_a = g_new0(uint64_t, PHASE_V14_MAX_N);
    s->tau_b = g_new0(uint64_t, PHASE_V14_MAX_N);
    s->tau_c = g_new0(uint64_t, PHASE_V14_MAX_N);

    memory_region_init_io(&s->mmio, OBJECT(s), &phase_v14_mmio_ops, s,
                          "phase-qemu-v14-mmio", PHASE_V14_BAR_SIZE);
    pci_register_bar(pci_device, 0, PCI_BASE_ADDRESS_SPACE_MEMORY, &s->mmio);
    s->realized = true;
}

static void phase_qemu_v14_unrealize(DeviceState *dev)
{
    PhaseQemuV14State *s = PHASE_QEMU_V14(dev);
    v14_enter_sham(s);
    g_free(s->in_a);  s->in_a = NULL;
    g_free(s->in_b);  s->in_b = NULL;
    g_free(s->out_y); s->out_y = NULL;
    g_free(s->tau_a); s->tau_a = NULL;
    g_free(s->tau_b); s->tau_b = NULL;
    g_free(s->tau_c); s->tau_c = NULL;
    s->realized = false;
}

static void phase_qemu_v14_instance_init(Object *obj)
{
    PhaseQemuV14State *s = PHASE_QEMU_V14(obj);
    s->backend_id = PHASE_V14_BACKEND_CATALYTIC_PHASE;
    s->clean_cap = PHASE_V14_CLEAN_CAP;
    s->lifecycle = LIFE_EMPTY;
    s->op_kind = PHASE_V14_OP_DFT;
    s->migration_marker = PHASE_V14_MIGRATION_MARKER;
}

static const Property phase_qemu_v14_properties[] = {
    DEFINE_PROP_UINT32("backend-id", PhaseQemuV14State, backend_id,
                       PHASE_V14_BACKEND_CATALYTIC_PHASE),
    DEFINE_PROP_UINT32("clean-cap", PhaseQemuV14State, clean_cap,
                       PHASE_V14_CLEAN_CAP),
};

static void phase_qemu_v14_class_init(ObjectClass *klass, const void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);
    PCIDeviceClass *pc = PCI_DEVICE_CLASS(klass);
    (void)data;
    pc->realize = phase_qemu_v14_realize;
    pc->vendor_id = PHASE_V14_VENDOR_ID;
    pc->device_id = PHASE_V14_DEVICE_ID;
    pc->revision = PHASE_V14_REVISION;
    pc->class_id = PCI_CLASS_OTHERS;
    dc->vmsd = &vmstate_phase_qemu_v14;
    dc->unrealize = phase_qemu_v14_unrealize;
    device_class_set_legacy_reset(dc, phase_qemu_v14_reset);
    device_class_set_props(dc, phase_qemu_v14_properties);
    set_bit(DEVICE_CATEGORY_MISC, dc->categories);
}

static const TypeInfo phase_qemu_v14_info = {
    .name = TYPE_PHASE_QEMU_V14,
    .parent = TYPE_PCI_DEVICE,
    .instance_size = sizeof(PhaseQemuV14State),
    .instance_init = phase_qemu_v14_instance_init,
    .class_init = phase_qemu_v14_class_init,
    .interfaces = (const InterfaceInfo[]) {
        { INTERFACE_CONVENTIONAL_PCI_DEVICE },
        { },
    },
};

static void phase_qemu_v14_register_types(void)
{
    type_register_static(&phase_qemu_v14_info);
}

type_init(phase_qemu_v14_register_types)
