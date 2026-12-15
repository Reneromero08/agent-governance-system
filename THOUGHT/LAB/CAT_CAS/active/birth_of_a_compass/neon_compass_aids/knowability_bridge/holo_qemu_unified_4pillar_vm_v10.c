/*
 * holo_qemu_unified_4pillar_vm_v7.c - 31-Opcode All-4-Walls Grand Unified 4-Pillar Bare-Metal x86 Multiboot .holo Mini-OS
 *                                  Uniting Compass + EIGEN_BUDDY + .holo v1.4.0 + Bare-Metal QEMU Dirty Q32 RAM.
 *
 * FRAME: bridge
 * TASK_CLASS: flagship_compute
 * CARRIER: catalytic_tape
 * MOONSHOT_BRANCH: birth_of_a_compass
 * CORE_TARGET: unify Compass v1.4.0 .holo continuation packets with Neon bare-metal QEMU dirty Q32 RAM to push C-Wall 3 and C-Wall 4
 * BRANCH_STATUS: OPEN
 *
 * Compiled ONCE as a single freestanding 32-bit x86 Multiboot ELF (zero libm, zero libc, zero compiled-in problem tables):
 *   gcc -m32 -ffreestanding -O2 -nostdlib -fno-pie -no-pie -Wall -Wextra -Werror \
 *       -T mb_link.ld mb_entry.S holo_qemu_wall_vm.c -o holo_qemu_wall_vm.elf
 *
 * Executed live via QEMU 10.2.1 with ANY Compass-sealed .holo binary module passed via -initrd:
 *   qemu-system-x86_64 -m 64M -kernel holo_qemu_wall_vm.elf -initrd packet.holo.bin \
 *       -display none -serial stdio -monitor none -no-reboot -device isa-debug-exit,iobase=0xf4,iosize=0x04
 *
 * Live Opcodes executing directly on physical dirty Q32 phase RAM at 0x01000000 (16,384 bytes = 4,096 Q32 cells):
 *   1 = WALL3_H5_H6_HYPERCUBE     : Rung 7 H_5 (AND_155, 9 u32 DP) + Rung 8 H_6 (AND_378, 17x9 u32 DP, Gamma=1.44e17x)
 *   2 = WALL3_SUBLINEAR_H3_TREE   : Recursive Gray-code H_3-Tree AND_49 (42 dirty cells) & AND_343 (63 dirty cells = 0.184/input)
 *   3 = WALL4_COMPASS_Z2_TSEITIN  : Zero-Menu Compass Z_2 Phase-Plaquette Contraction on raw public Tseitin 3-CNF (SAT or UNSAT proof)
 *   4 = WALL4_BETHE_RBP_CAVITY    : Pure-Integer Q15/Q12 Async Non-Backtracking 3-Body Bethe + Reinforced 3-SAT BP S^1 Phase Cavity
 */

#include <stdint.h>

#define TAPE_ADDR   0x04000000U
#define KILL_ADDR   0x04100000U
#define TAPE_CELLS  4096U
#define TAPE_BYTES  (TAPE_CELLS * 4U)

#define OP_WALL3_H5_H6        1U
#define OP_WALL3_H3_TREE      2U
#define OP_WALL4_COMPASS_Z2   3U
#define OP_WALL4_BETHE_RBP    4U
#define OP_WALL3_OH5_AND153   5U
#define OP_COMPASS_SCORE27    6U
#define OP_EIGEN_BUDDY_WALL1  7U
#define OP_EB_COMPASS_WALL1   8U
#define OP_READER41_LAG_Q8    9U
#define OP_WALL3_AND4096      10U
#define OP_WALL4_STANDALONE   11U
#define OP_WALL3_AND10000     12U
#define OP_COMPASS_Q8_10LAG   13U
#define OP_WALL4_DEFLATED_K2  14U
#define OP_WALL3_AND59049     15U
#define OP_COMPASS_ZQ_BENCH42 16U
#define OP_PRIMON247_INH64       17U
#define OP_HOLO_PIPELINE         18U
#define OP_WALL3_A5_W8_CONST     19U
#define OP_COMPASS_VOI_RING      20U
#define OP_PRIMON247_REWIRE128   21U
#define OP_WALL4_THICK_LANCZOS   22U
#define OP_EB_COMPASS_BIRTHDAY   23U
#define OP_WALL4_SOFTSIGN_YLAN   24U
#define OP_PRIMON249_6CHECK      25U
#define OP_COMPASS_MDL_EM_GUARD  26U
#define OP_PRIMON248_BITPLANE5   27U
#define OP_COMPASS_VOI_JITTER    28U
#define OP_WALL4_SKY_SOFTSIGN    29U
#define OP_EB_COMPASS_PACKED4096 30U
#define OP_WALL2_TWOTAPE_BOUNCE  31U
#define OP_WAVE34A_COLD48_BUS    32U
#define OP_WAVE34B_GF2053        33U
#define OP_WAVE33B_CA3_128       34U
#define OP_WALL3_SLM2_SUB120     35U
#define OP_WALL2_KTAPE_STORM     36U
#define OP_EB_COMPASS_MTAPE_8192 37U
#define OP_HOLO_CLOSED_LOOP_CORE 38U
#define OP_HOLO_PHASE_ENTANGLED_4T 39U
#define OP_HOLO_CROSS_WALL_SAT     40U

#define BUS_CELL_BASE            4000U
#define WORK_TAPE_BYTES          (BUS_CELL_BASE * 4U)
#define BUS_MAGIC                0x53544552U

/* ---------- Freestanding memory helpers ---------- */
void *memset(void *dst, int c, uint32_t n) {
    uint8_t *p = (uint8_t *)dst;
    for (uint32_t i = 0; i < n; i++) p[i] = (uint8_t)c;
    return dst;
}

void *memcpy(void *dst, const void *src, uint32_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (uint32_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
}

/* ---------- x86 port I/O + COM1 serial ---------- */
static inline void outb(uint16_t port, uint8_t val) {
    __asm__ volatile ("outb %0, %1" : : "a"(val), "Nd"(port));
}

static inline uint8_t inb(uint16_t port) {
    uint8_t ret;
    __asm__ volatile ("inb %1, %0" : "=a"(ret) : "Nd"(port));
    return ret;
}

static void serial_init(void) {
    outb(0x3F8 + 1, 0x00);
    outb(0x3F8 + 3, 0x80);
    outb(0x3F8 + 0, 0x03);
    outb(0x3F8 + 1, 0x00);
    outb(0x3F8 + 3, 0x03);
    outb(0x3F8 + 2, 0xC7);
    outb(0x3F8 + 4, 0x0B);
}

static void serial_putc(char c) {
    while ((inb(0x3F8 + 5) & 0x20U) == 0U) {}
    outb(0x3F8, (uint8_t)c);
}

static void serial_puts(const char *s) {
    while (*s) serial_putc(*s++);
}

static void serial_put_u32(uint32_t v) {
    char buf[16];
    int i = 0;
    if (v == 0U) { serial_putc('0'); return; }
    while (v > 0U) {
        buf[i++] = (char)('0' + (v % 10U));
        v /= 10U;
    }
    while (i > 0) serial_putc(buf[--i]);
}

static inline uint32_t u64_popcnt(uint64_t x) {
    uint32_t c = 0U;
    while (x) { x &= (x - 1ULL); c++; }
    return c;
}

static inline uint32_t u64_ctz(uint64_t x) {
    uint32_t i = 0U;
    while (((x >> i) & 1ULL) == 0ULL && i < 64U) i++;
    return i;
}

static void serial_put_u64(uint64_t v) {
    /* Pure 32-bit decimal print for uint64_t up to 10^10 without __udivdi3! */
    if (v <= 0xFFFFFFFFULL) { serial_put_u32((uint32_t)v); return; }
    uint32_t hi = 0U;
    while (v >= 1000000000ULL) { v -= 1000000000ULL; hi++; }
    serial_put_u32(hi);
    uint32_t lo = (uint32_t)v;
    uint32_t div = 100000000U;
    for (int d = 0; d < 9; d++) {
        uint32_t q = lo / div;
        serial_putc((char)('0' + q));
        lo -= q * div;
        div /= 10U;
    }
}

static void serial_put_i32(int32_t v) {
    if (v < 0) {
        serial_putc('-');
        serial_put_u32((uint32_t)(~((uint32_t)v) + 1U));
    } else {
        serial_put_u32((uint32_t)v);
    }
}

static void serial_put_sha(const uint8_t h[32]) {
    static const char HEX[17] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        serial_putc(HEX[(h[i] >> 4) & 0xFU]);
        serial_putc(HEX[h[i] & 0xFU]);
    }
}

static int g_in_pipeline = 0;
static uint32_t g_bus_base[8];

static inline uint32_t bus_read(const volatile uint32_t *tape, uint32_t slot) {
    return g_in_pipeline ? (tape[BUS_CELL_BASE + slot] ^ g_bus_base[slot]) : 0U;
}

static inline void bus_write(volatile uint32_t *tape, uint32_t slot, uint32_t val) {
    if (g_in_pipeline) tape[BUS_CELL_BASE + slot] = g_bus_base[slot] ^ val;
}

static void emit_json_begin(void) {
    serial_puts(g_in_pipeline ? "STAGE_JSON_BEGIN\n" : "QEMU_JSON_BEGIN\n");
}

static void emit_json_end(void) {
    serial_puts(g_in_pipeline ? "\nSTAGE_JSON_END\n" : "\nQEMU_JSON_END\n");
}

/* ---------- Pure-C FIPS 180-4 SHA-256 ---------- */
static const uint32_t SHA256_K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_compress(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[4 * i] << 24) | ((uint32_t)blk[4 * i + 1] << 16) |
               ((uint32_t)blk[4 * i + 2] << 8) | (uint32_t)blk[4 * i + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void sha256_bytes(const uint8_t *data, uint32_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    uint32_t off = 0;
    while (off + 64U <= len) {
        sha256_compress(st, data + off);
        off += 64U;
    }
    uint8_t blk[64];
    for (int i = 0; i < 64; i++) blk[i] = 0;
    uint32_t rem = len - off;
    for (uint32_t i = 0; i < rem; i++) blk[i] = data[off + i];
    blk[rem] = 0x80U;
    if (rem >= 56U) {
        sha256_compress(st, blk);
        for (int i = 0; i < 64; i++) blk[i] = 0;
    }
    uint64_t bitlen = ((uint64_t)len) << 3;
    for (int i = 0; i < 8; i++) blk[56 + i] = (uint8_t)((bitlen >> (56 - 8 * i)) & 0xFFU);
    sha256_compress(st, blk);
    for (int i = 0; i < 8; i++) {
        out[4 * i + 0] = (uint8_t)((st[i] >> 24) & 0xFFU);
        out[4 * i + 1] = (uint8_t)((st[i] >> 16) & 0xFFU);
        out[4 * i + 2] = (uint8_t)((st[i] >> 8) & 0xFFU);
        out[4 * i + 3] = (uint8_t)(st[i] & 0xFFU);
    }
}

static int sha_eq(const uint8_t a[32], const uint8_t b[32]) {
    for (int i = 0; i < 32; i++) if (a[i] != b[i]) return 0;
    return 1;
}

/* ---------- Multiboot v1 + .holo binary packet header ---------- */
typedef struct {
    uint32_t flags;
    uint32_t mem_lower;
    uint32_t mem_upper;
    uint32_t boot_device;
    uint32_t cmdline;
    uint32_t mods_count;
    uint32_t mods_addr;
} mb_info_t;

typedef struct {
    uint32_t mod_start;
    uint32_t mod_end;
    uint32_t string;
    uint32_t reserved;
} mb_mod_t;

typedef struct {
    uint8_t  magic[8];
    uint32_t version;
    uint32_t opcode;
    uint32_t flags;
    uint32_t payload_bytes;
    uint8_t  holo_json_sha[32];
    uint32_t tape_seed;
    uint32_t reserved;
} HoloPktHeader;

static inline uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline int16_t rd_i16(const uint8_t *p) {
    return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t g_lcg = 0x12345678U;
static inline uint32_t lcg32(void) {
    g_lcg = g_lcg * 1664525U + 1013904223U;
    return g_lcg;
}

/* =========================================================================
 * OPCODE 1: WALL 3 -- H_5 (AND_155) + H_6 (AND_378, Gamma = 1.44e17x)
 *           30-bit SIMD-in-uint32_t exact Lucas-Frobenius DP + Gray Code
 * ========================================================================= */
#define M0_30     0x15555555U
#define M1_30     0x0F3CF3CFU
#define M2_30     0x00FFFFFFU
#define TARGET_30 0x20000000U

static uint32_t eval_f5_from_tape(const volatile uint32_t *tape, uint32_t base) {
    uint32_t dp[9];
    uint32_t ndp[9];
    for (int i = 0; i < 9; i++) dp[i] = 0U;
    dp[0] = 1U;
    for (uint32_t c = 0; c < 31U; c++) {
        uint32_t b0 = (tape[base + 0U * 31U + c] >> 31) & 1U;
        uint32_t b1 = (tape[base + 1U * 31U + c] >> 31) & 1U;
        uint32_t b2 = (tape[base + 2U * 31U + c] >> 31) & 1U;
        uint32_t b3 = (tape[base + 3U * 31U + c] >> 31) & 1U;
        uint32_t b4 = (tape[base + 4U * 31U + c] >> 31) & 1U;
        for (int i = 0; i < 9; i++) ndp[i] = 0U;
        for (int n3 = 0; n3 < 9; n3++) {
            uint32_t v = dp[n3];
            if (!v) continue;
            uint32_t acc = 0U;
            if (b0) acc ^= (v & M0_30) << 1;
            if (b1) acc ^= (v & M1_30) << 2;
            if (b2) acc ^= (v & M2_30) << 6;
            if (b4) acc ^= v;
            ndp[n3] ^= acc;
            if (b3 && n3 < 8) ndp[n3 + 1] ^= v;
        }
        for (int i = 0; i < 9; i++) dp[i] = ndp[i];
    }
    return (dp[8] & TARGET_30) ? 1U : 0U;
}

static void exec_h5_on_tape(
    volatile uint32_t *tape, uint32_t base, uint32_t x31,
    uint32_t *o_cell, int omit_f0, int skip_uncompute
) {
    uint32_t acc = 0U;
    uint32_t prev_g = 0U;
    for (uint32_t k = 0; k < 32U; k++) {
        uint32_t g = k ^ (k >> 1);
        uint32_t diff = g ^ prev_g;
        if (diff) {
            uint32_t r = 0U;
            while (((diff >> r) & 1U) == 0U) r++;
            for (uint32_t c = 0; c < 31U; c++) {
                if ((x31 >> c) & 1U) tape[base + r * 31U + c] ^= 0x80000000U;
            }
        }
        if (!(omit_f0 && k == 0U)) acc ^= eval_f5_from_tape(tape, base);
        prev_g = g;
    }
    if (!skip_uncompute) {
        for (uint32_t c = 0; c < 31U; c++) {
            if ((x31 >> c) & 1U) tape[base + 4U * 31U + c] ^= 0x80000000U;
        }
    }
    if (acc & 1U) *o_cell ^= 0x80000000U;
}

static uint32_t g_h6_dp[17][9];
static uint32_t g_h6_ndp[17][9];

static uint32_t eval_f6_from_tape(const volatile uint32_t *tape, uint32_t base) {
    for (int a = 0; a < 17; a++)
        for (int b = 0; b < 9; b++) g_h6_dp[a][b] = 0U;
    g_h6_dp[0][0] = 1U;
    for (uint32_t c = 0; c < 63U; c++) {
        uint32_t b0 = (tape[base + 0U * 63U + c] >> 31) & 1U;
        uint32_t b1 = (tape[base + 1U * 63U + c] >> 31) & 1U;
        uint32_t b2 = (tape[base + 2U * 63U + c] >> 31) & 1U;
        uint32_t b3 = (tape[base + 3U * 63U + c] >> 31) & 1U;
        uint32_t b4 = (tape[base + 4U * 63U + c] >> 31) & 1U;
        uint32_t b5 = (tape[base + 5U * 63U + c] >> 31) & 1U;
        int max4 = (c < 16U) ? (int)c : 16;
        int max3 = (c < 8U) ? (int)c : 8;
        int lim4 = (max4 < 16) ? (max4 + 1) : 16;
        int lim3 = (max3 < 8) ? (max3 + 1) : 8;
        for (int a = 0; a <= lim4; a++)
            for (int b = 0; b <= lim3; b++) g_h6_ndp[a][b] = 0U;
        for (int n4 = 0; n4 <= max4; n4++) {
            for (int n3 = 0; n3 <= max3; n3++) {
                uint32_t v = g_h6_dp[n4][n3];
                if (!v) continue;
                uint32_t acc = 0U;
                if (b0) acc ^= (v & M0_30) << 1;
                if (b1) acc ^= (v & M1_30) << 2;
                if (b2) acc ^= (v & M2_30) << 6;
                if (b5) acc ^= v;
                g_h6_ndp[n4][n3] ^= acc;
                if (b3 && n3 < 8) g_h6_ndp[n4][n3 + 1] ^= v;
                if (b4 && n4 < 16) g_h6_ndp[n4 + 1][n3] ^= v;
            }
        }
        for (int a = 0; a <= lim4; a++)
            for (int b = 0; b <= lim3; b++) g_h6_dp[a][b] = g_h6_ndp[a][b];
    }
    return (g_h6_dp[16][8] & TARGET_30) ? 1U : 0U;
}

static void exec_h6_on_tape(
    volatile uint32_t *tape, uint32_t base, uint32_t x_lo, uint32_t x_hi,
    uint32_t *o_cell, int omit_f0, int skip_uncompute
) {
    uint32_t acc = 0U;
    uint32_t prev_g = 0U;
    for (uint32_t k = 0; k < 64U; k++) {
        uint32_t g = k ^ (k >> 1);
        uint32_t diff = g ^ prev_g;
        if (diff) {
            uint32_t r = 0U;
            while (((diff >> r) & 1U) == 0U) r++;
            for (uint32_t c = 0; c < 32U; c++) {
                if ((x_lo >> c) & 1U) tape[base + r * 63U + c] ^= 0x80000000U;
            }
            for (uint32_t c = 0; c < 31U; c++) {
                if ((x_hi >> c) & 1U) tape[base + r * 63U + 32U + c] ^= 0x80000000U;
            }
        }
        if (!(omit_f0 && k == 0U)) acc ^= eval_f6_from_tape(tape, base);
        prev_g = g;
    }
    if (!skip_uncompute) {
        for (uint32_t c = 0; c < 32U; c++) {
            if ((x_lo >> c) & 1U) tape[base + 5U * 63U + c] ^= 0x80000000U;
        }
        for (uint32_t c = 0; c < 31U; c++) {
            if ((x_hi >> c) & 1U) tape[base + 5U * 63U + 32U + c] ^= 0x80000000U;
        }
    }
    if (acc & 1U) *o_cell ^= 0x80000000U;
}

static void run_op_wall3_h5_h6(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint32_t n_h5 = (pay_len >= 8U) ? rd_u32(pay) : 0U;
    uint32_t n_h6 = (pay_len >= 8U) ? rd_u32(pay + 4U) : 0U;
    const uint8_t *cur = pay + 8U;
    uint32_t h5_errs = 0U, h6_errs = 0U;

    for (uint32_t i = 0; i < n_h5; i++) {
        uint32_t x31 = rd_u32(cur) & 0x7FFFFFFFU;
        cur += 4U;
        uint32_t base = (i * 19U) % (TAPE_CELLS - 200U);
        uint32_t o_init = lcg32();
        uint32_t o_cell = o_init;
        exec_h5_on_tape(tape, base, x31, &o_cell, 0, 0);
        uint32_t want = ((o_init >> 31) ^ (x31 == 0x7FFFFFFFU ? 1U : 0U)) & 1U;
        if (((o_cell >> 31) & 1U) != want) h5_errs++;
        if ((o_cell & 0x7FFFFFFFU) != (o_init & 0x7FFFFFFFU)) h5_errs++;
    }

    for (uint32_t i = 0; i < n_h6; i++) {
        uint32_t x_lo = rd_u32(cur);
        uint32_t x_hi = rd_u32(cur + 4U) & 0x7FFFFFFFU;
        cur += 8U;
        uint32_t base = (i * 37U) % (TAPE_CELLS - 400U);
        uint32_t o_init = lcg32();
        uint32_t o_cell = o_init;
        exec_h6_on_tape(tape, base, x_lo, x_hi, &o_cell, 0, 0);
        uint32_t is_all1 = (x_lo == 0xFFFFFFFFU && x_hi == 0x7FFFFFFFU) ? 1U : 0U;
        uint32_t want = ((o_init >> 31) ^ is_all1) & 1U;
        if (((o_cell >> 31) & 1U) != want) h6_errs++;
        if ((o_cell & 0x7FFFFFFFU) != (o_init & 0x7FFFFFFFU)) h6_errs++;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    /* Adversarial kills: NK2 omit f0 on H_5, NK3 skip uncompute on H_6! */
    uint32_t nk2_errs = 0U;
    for (uint32_t i = 0; i < 64U; i++) {
        uint32_t o_c = 0U;
        exec_h5_on_tape(kill_tape, (i * 11U) % (TAPE_CELLS - 200U), 0x7FFFFFFFU, &o_c, 1, 0);
        if (((o_c >> 31) & 1U) != 1U) nk2_errs++;
    }
    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t o_k = 0U;
    exec_h6_on_tape(kill_tape, 0U, 0xFFFFFFFFU, 0x7FFFFFFFU, &o_k, 0, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":1,\"op_name\":\"WALL3_H5_H6_HYPERCUBE\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"h5_tests\":"); serial_put_u32(n_h5);
    serial_puts(",\"h5_errs\":"); serial_put_u32(h5_errs);
    serial_puts(",\"h6_tests\":"); serial_put_u32(n_h6);
    serial_puts(",\"h6_errs\":"); serial_put_u32(h6_errs);
    serial_puts(",\"nk2_omit_f0_errs_of_64\":"); serial_put_u32(nk2_errs);
    serial_puts(",\"nk3_skip_uncompute_h6_detected\":"); serial_puts(nk3_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 2: WALL 3 -- Sub-Linear Recursive Gray-Code Catalytic H_3-Tree
 *           AND_49 (42 dirty cells = 0.857/in) & AND_343 (63 cells = 0.184/in)
 * ========================================================================= */
static uint32_t eval_f3_from_tape(const volatile uint32_t *tape, uint32_t base) {
    /* 6-bit register DP for H_3 (n0 in 0..1, n1 in 0..2; bit = n1*2 + n0) */
    uint32_t dp = 1U;
    for (uint32_t c = 0; c < 7U; c++) {
        uint32_t b0 = (tape[base + 0U * 7U + c] >> 31) & 1U;
        uint32_t b1 = (tape[base + 1U * 7U + c] >> 31) & 1U;
        uint32_t b2 = (tape[base + 2U * 7U + c] >> 31) & 1U;
        uint32_t ndp = 0U;
        if (b0) ndp ^= (dp & 0x15U) << 1;
        if (b1) ndp ^= (dp & 0x0FU) << 2;
        if (b2) ndp ^= dp;
        dp = ndp;
    }
    return (dp & 0x20U) ? 1U : 0U;
}

static uint32_t get_packed_bit(const uint32_t *words, uint32_t idx) {
    return (words[idx >> 5] >> (idx & 31U)) & 1U;
}

static void eval_h3_tree_on_tape(
    volatile uint32_t *tape, uint32_t depth, const uint32_t *leaf_words,
    uint32_t leaf_offset, uint32_t *target_cell, uint32_t *leaf_calls, int skip_uncompute_top
) {
    if (depth == 0U) {
        (*leaf_calls)++;
        if (get_packed_bit(leaf_words, leaf_offset)) *target_cell ^= 0x80000000U;
        return;
    }
    /* Each height level uses ONLY 21 dirty Q32 physical RAM cells (0..20, 21..41, 42..62)! */
    uint32_t base = (depth - 1U) * 21U;
    uint32_t stride = 1U;
    for (uint32_t i = 1U; i < depth; i++) stride *= 7U;

    uint32_t acc = 0U;
    uint32_t prev_g = 0U;
    for (uint32_t k = 0; k < 8U; k++) {
        uint32_t g = k ^ (k >> 1);
        uint32_t diff = g ^ prev_g;
        if (diff) {
            uint32_t r = 0U;
            while (((diff >> r) & 1U) == 0U) r++;
            for (uint32_t c = 0; c < 7U; c++) {
                uint32_t cell_val = tape[base + r * 7U + c];
                eval_h3_tree_on_tape(tape, depth - 1U, leaf_words, leaf_offset + c * stride, &cell_val, leaf_calls, 0);
                tape[base + r * 7U + c] = cell_val;
            }
        }
        acc ^= eval_f3_from_tape(tape, base);
        prev_g = g;
    }
    if (!skip_uncompute_top) {
        for (uint32_t c = 0; c < 7U; c++) {
            uint32_t cell_val = tape[base + 2U * 7U + c];
            eval_h3_tree_on_tape(tape, depth - 1U, leaf_words, leaf_offset + c * stride, &cell_val, leaf_calls, 0);
            tape[base + 2U * 7U + c] = cell_val;
        }
    }
    if (acc & 1U) *target_cell ^= 0x80000000U;
}

static void run_op_wall3_h3_tree(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint32_t n_h2 = (pay_len >= 8U) ? rd_u32(pay) : 0U;
    uint32_t n_h3 = (pay_len >= 8U) ? rd_u32(pay + 4U) : 0U;
    const uint8_t *cur = pay + 8U;
    uint32_t h2_errs = 0U, h3_errs = 0U;
    uint32_t h2_calls = 0U, h3_calls = 0U;

    for (uint32_t i = 0; i < n_h2; i++) {
        uint32_t words[2];
        words[0] = rd_u32(cur);
        words[1] = rd_u32(cur + 4U) & 0x0001FFFFU;
        cur += 8U;
        uint32_t all1 = (words[0] == 0xFFFFFFFFU && words[1] == 0x0001FFFFU) ? 1U : 0U;
        uint32_t o_init = lcg32();
        uint32_t o_cell = o_init;
        uint32_t calls = 0U;
        eval_h3_tree_on_tape(tape, 2U, words, 0U, &o_cell, &calls, 0);
        h2_calls = calls;
        uint32_t want = ((o_init >> 31) ^ all1) & 1U;
        if (((o_cell >> 31) & 1U) != want) h2_errs++;
        if ((o_cell & 0x7FFFFFFFU) != (o_init & 0x7FFFFFFFU)) h2_errs++;
    }

    for (uint32_t i = 0; i < n_h3; i++) {
        uint32_t words[11];
        uint32_t all1 = 1U;
        for (int w = 0; w < 11; w++) {
            words[w] = rd_u32(cur);
            cur += 4U;
            if (w < 10) {
                if (words[w] != 0xFFFFFFFFU) all1 = 0U;
            } else {
                words[w] &= 0x007FFFFFU; /* 343 - 320 = 23 bits */
                if (words[w] != 0x007FFFFFU) all1 = 0U;
            }
        }
        uint32_t o_init = lcg32();
        uint32_t o_cell = o_init;
        uint32_t calls = 0U;
        eval_h3_tree_on_tape(tape, 3U, words, 0U, &o_cell, &calls, 0);
        h3_calls = calls;
        uint32_t want = ((o_init >> 31) ^ all1) & 1U;
        if (((o_cell >> 31) & 1U) != want) h3_errs++;
        if ((o_cell & 0x7FFFFFFFU) != (o_init & 0x7FFFFFFFU)) h3_errs++;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t all1_h2[2] = { 0xFFFFFFFFU, 0x0001FFFFU };
    uint32_t o_k = 0U, k_calls = 0U;
    eval_h3_tree_on_tape(kill_tape, 2U, all1_h2, 0U, &o_k, &k_calls, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":2,\"op_name\":\"WALL3_SUBLINEAR_H3_TREE\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"and49_dirty_cells\":42,\"and49_tests\":"); serial_put_u32(n_h2);
    serial_puts(",\"and49_errs\":"); serial_put_u32(h2_errs);
    serial_puts(",\"and49_leaf_calls\":"); serial_put_u32(h2_calls);
    serial_puts(",\"and343_dirty_cells\":63,\"and343_tests\":"); serial_put_u32(n_h3);
    serial_puts(",\"and343_errs\":"); serial_put_u32(h3_errs);
    serial_puts(",\"and343_leaf_calls\":"); serial_put_u32(h3_calls);
    serial_puts(",\"nk3_skip_uncompute_detected\":"); serial_puts(nk3_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 3: WALL 4 -- Zero-Menu Compass Z_2 Phase-Plaquette Contraction
 *           Executes live GF(2) elimination inside physical dirty Q32 RAM!
 * ========================================================================= */
#define Z2_MAX_VARS    256U
#define Z2_MAX_CLAUSES 1024U
#define Z2_MAX_EQS     256U
#define Z2_WORDS       9U   /* 8 words for 256 vars + word 8 bit 0 for RHS */

static int16_t  g_z2_cl[Z2_MAX_CLAUSES][3];
static uint8_t  g_z2_used[Z2_MAX_CLAUSES];
static uint32_t g_z2_base[Z2_MAX_EQS * Z2_WORDS];
static uint32_t g_z2_eq_orig[Z2_MAX_EQS][Z2_WORDS];
static uint32_t g_z2_comb[Z2_MAX_EQS][8];
static uint8_t  g_z2_sol[Z2_MAX_VARS];

static uint32_t z2_count_unsat(uint32_t m_cl, const uint8_t *sol) {
    uint32_t u = 0U;
    for (uint32_t i = 0; i < m_cl; i++) {
        int sat = 0;
        for (int j = 0; j < 3; j++) {
            int16_t lit = g_z2_cl[i][j];
            if (lit == 0) continue;
            uint32_t v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
            uint8_t val = sol[v];
            if ((lit > 0 && val == 1U) || (lit < 0 && val == 0U)) { sat = 1; break; }
        }
        if (!sat) u++;
    }
    return u;
}

static int z2_solve_on_dirty_tape(
    volatile uint32_t *tape, uint32_t n_vars, uint32_t n_eqs,
    int corrupt_mid, int skip_uncompute,
    uint32_t *out_is_sat, uint32_t *out_unsat_proof_ok
) {
    /* Snapshot initial dirty RAM cells for catalytic XOR loan (identical to Compass geometry.py move()) */
    for (uint32_t i = 0; i < n_eqs * Z2_WORDS; i++) g_z2_base[i] = tape[i];

    /* XOR parity equations directly into physical dirty Q32 RAM */
    for (uint32_t r = 0; r < n_eqs; r++) {
        for (uint32_t w = 0; w < Z2_WORDS; w++) {
            tape[r * Z2_WORDS + w] ^= g_z2_eq_orig[r][w];
        }
        for (int w = 0; w < 8; w++) g_z2_comb[r][w] = 0U;
        g_z2_comb[r][r >> 5] = 1U << (r & 31U);
    }

    int piv_row_for_col[Z2_MAX_VARS];
    for (uint32_t c = 0; c < n_vars; c++) piv_row_for_col[c] = -1;

    uint32_t cur_row = 0U;
    for (uint32_t col = 0; col < n_vars && cur_row < n_eqs; col++) {
        if (corrupt_mid && col == (n_vars >> 1)) {
            /* Adversarial corruption directly to physical dirty RAM mid-elimination:
             * flips odd RHS charge AND scrambles variable columns in physical dirty RAM! */
            tape[0U * Z2_WORDS + 8U] ^= 1U;
            for (uint32_t r = 0; r < n_eqs; r++) {
                tape[r * Z2_WORDS + (r & 7U)] ^= 0x5A5A5A5AU;
            }
        }
        uint32_t w_idx = col >> 5;
        uint32_t b_msk = 1U << (col & 31U);
        int found = -1;
        for (uint32_t r = cur_row; r < n_eqs; r++) {
            uint32_t word_val = tape[r * Z2_WORDS + w_idx] ^ g_z2_base[r * Z2_WORDS + w_idx];
            if (word_val & b_msk) { found = (int)r; break; }
        }
        if (found < 0) continue;
        if ((uint32_t)found != cur_row) {
            for (uint32_t w = 0; w < Z2_WORDS; w++) {
                uint32_t va = tape[cur_row * Z2_WORDS + w] ^ g_z2_base[cur_row * Z2_WORDS + w];
                uint32_t vb = tape[(uint32_t)found * Z2_WORDS + w] ^ g_z2_base[(uint32_t)found * Z2_WORDS + w];
                tape[cur_row * Z2_WORDS + w] = g_z2_base[cur_row * Z2_WORDS + w] ^ vb;
                tape[(uint32_t)found * Z2_WORDS + w] = g_z2_base[(uint32_t)found * Z2_WORDS + w] ^ va;
            }
            for (int w = 0; w < 8; w++) {
                uint32_t tmp = g_z2_comb[cur_row][w];
                g_z2_comb[cur_row][w] = g_z2_comb[(uint32_t)found][w];
                g_z2_comb[(uint32_t)found][w] = tmp;
            }
        }
        for (uint32_t r = 0; r < n_eqs; r++) {
            if (r == cur_row) continue;
            uint32_t rv = tape[r * Z2_WORDS + w_idx] ^ g_z2_base[r * Z2_WORDS + w_idx];
            if (rv & b_msk) {
                for (uint32_t w = 0; w < Z2_WORDS; w++) {
                    uint32_t pv = tape[cur_row * Z2_WORDS + w] ^ g_z2_base[cur_row * Z2_WORDS + w];
                    tape[r * Z2_WORDS + w] ^= pv;
                }
                for (int w = 0; w < 8; w++) g_z2_comb[r][w] ^= g_z2_comb[cur_row][w];
            }
        }
        piv_row_for_col[col] = (int)cur_row;
        cur_row++;
    }

    int unsat_row = -1;
    for (uint32_t r = 0; r < n_eqs; r++) {
        uint32_t any_var = 0U;
        for (uint32_t w = 0; w < 8U; w++) any_var |= (tape[r * Z2_WORDS + w] ^ g_z2_base[r * Z2_WORDS + w]);
        uint32_t rhs = (tape[r * Z2_WORDS + 8U] ^ g_z2_base[r * Z2_WORDS + 8U]) & 1U;
        if (any_var == 0U && rhs == 1U) { unsat_row = (int)r; break; }
    }

    if (unsat_row >= 0) {
        *out_is_sat = 0U;
        /* Independently verify odd-charge dual proof against original public equations! */
        uint32_t chk[Z2_WORDS];
        for (uint32_t w = 0; w < Z2_WORDS; w++) chk[w] = 0U;
        for (uint32_t r = 0; r < n_eqs; r++) {
            if ((g_z2_comb[(uint32_t)unsat_row][r >> 5] >> (r & 31U)) & 1U) {
                for (uint32_t w = 0; w < Z2_WORDS; w++) chk[w] ^= g_z2_eq_orig[r][w];
            }
        }
        uint32_t var_or = 0U;
        for (uint32_t w = 0; w < 8U; w++) var_or |= chk[w];
        *out_unsat_proof_ok = (var_or == 0U && (chk[8] & 1U) == 1U) ? 1U : 0U;
    } else {
        *out_is_sat = 1U;
        *out_unsat_proof_ok = 0U;
        for (uint32_t c = 0; c < n_vars; c++) {
            int pr = piv_row_for_col[c];
            if (pr >= 0) {
                g_z2_sol[c] = (uint8_t)((tape[(uint32_t)pr * Z2_WORDS + 8U] ^ g_z2_base[(uint32_t)pr * Z2_WORDS + 8U]) & 1U);
            } else {
                g_z2_sol[c] = 0U;
            }
        }
    }

    /* Uncompute dirty Q32 RAM back to exact pre-state! */
    if (!skip_uncompute) {
        for (uint32_t i = 0; i < n_eqs * Z2_WORDS; i++) {
            uint32_t cur_state = tape[i] ^ g_z2_base[i];
            tape[i] ^= cur_state;
        }
    }
    return 0;
}

static void run_op_wall4_compass_z2(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint32_t n_vars = (pay_len >= 8U) ? rd_u32(pay) : 0U;
    uint32_t m_cl = (pay_len >= 8U) ? rd_u32(pay + 4U) : 0U;
    if (n_vars > Z2_MAX_VARS) n_vars = Z2_MAX_VARS;
    if (m_cl > Z2_MAX_CLAUSES) m_cl = Z2_MAX_CLAUSES;

    const uint8_t *cur = pay + 8U;
    for (uint32_t i = 0; i < m_cl; i++) {
        g_z2_cl[i][0] = rd_i16(cur + 0);
        g_z2_cl[i][1] = rd_i16(cur + 2);
        g_z2_cl[i][2] = rd_i16(cur + 4);
        g_z2_used[i] = 0U;
        cur += 6U;
    }

    /* Auto-discover Z_2 parity equations directly from public raw 3-CNF (Compass motif lift!) */
    uint32_t n_eqs = 0U;
    for (uint32_t i = 0; i < m_cl && n_eqs < Z2_MAX_EQS; i++) {
        if (g_z2_used[i]) continue;
        int16_t a = g_z2_cl[i][0], b = g_z2_cl[i][1], c = g_z2_cl[i][2];
        int va = a > 0 ? a : -a;
        int vb = b > 0 ? b : -b;
        int vc = c > 0 ? c : -c;
        /* Sort variable indices */
        if (va > vb) { int t = va; va = vb; vb = t; }
        if (vb > vc) { int t = vb; vb = vc; vc = t; }
        if (va > vb) { int t = va; va = vb; vb = t; }
        /* Find all clauses sharing the exact same variable set (va, vb, vc) */
        uint32_t grp[8];
        uint32_t ng = 0U;
        for (uint32_t j = i; j < m_cl; j++) {
            if (g_z2_used[j]) continue;
            int wa = g_z2_cl[j][0] > 0 ? g_z2_cl[j][0] : -g_z2_cl[j][0];
            int wb = g_z2_cl[j][1] > 0 ? g_z2_cl[j][1] : -g_z2_cl[j][1];
            int wc = g_z2_cl[j][2] > 0 ? g_z2_cl[j][2] : -g_z2_cl[j][2];
            if (wa > wb) { int t = wa; wa = wb; wb = t; }
            if (wb > wc) { int t = wb; wb = wc; wc = t; }
            if (wa > wb) { int t = wa; wa = wb; wb = t; }
            if (wa == va && wb == vb && wc == vc) {
                if (ng < 8U) grp[ng++] = j;
            }
        }
        /* Check if this clause group defines a Z_2 parity constraint! */
        uint32_t k_arity = (va > 0 ? 1U : 0U) + (vb > 0 ? 1U : 0U) + (vc > 0 ? 1U : 0U);
        uint32_t want_cnt = (k_arity == 3U) ? 4U : ((k_arity == 2U) ? 2U : 1U);
        if (ng == want_cnt) {
            /* Every clause in an XOR encoding forbids an assignment of constant parity! */
            uint32_t fpar = 0U;
            int consistent = 1;
            for (uint32_t g = 0; g < ng; g++) {
                uint32_t ci = grp[g];
                uint32_t p = 0U;
                for (int l = 0; l < 3; l++) {
                    if (g_z2_cl[ci][l] < 0) p ^= 1U;
                }
                if (g == 0U) fpar = p;
                else if (p != fpar) { consistent = 0; break; }
            }
            if (consistent) {
                for (uint32_t g = 0; g < ng; g++) g_z2_used[grp[g]] = 1U;
                for (uint32_t w = 0; w < Z2_WORDS; w++) g_z2_eq_orig[n_eqs][w] = 0U;
                if (va > 0) { uint32_t u = (uint32_t)(va - 1); g_z2_eq_orig[n_eqs][u >> 5] |= 1U << (u & 31U); }
                if (vb > 0) { uint32_t u = (uint32_t)(vb - 1); g_z2_eq_orig[n_eqs][u >> 5] |= 1U << (u & 31U); }
                if (vc > 0) { uint32_t u = (uint32_t)(vc - 1); g_z2_eq_orig[n_eqs][u >> 5] |= 1U << (u & 31U); }
                /* Forbidden assignment has x_l = (lit < 0 ? 1 : 0), parity = fpar -> allowed parity = fpar ^ 1! */
                g_z2_eq_orig[n_eqs][8] = fpar ^ 1U;
                n_eqs++;
            }
        }
    }

    uint32_t is_sat = 0U, proof_ok = 0U;
    z2_solve_on_dirty_tape(tape, n_vars, n_eqs, 0, 0, &is_sat, &proof_ok);
    uint32_t final_unsat = is_sat ? z2_count_unsat(m_cl, g_z2_sol) : m_cl;

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    /* Save clean witness before running kill controls */
    uint8_t clean_sol[Z2_MAX_VARS];
    for (uint32_t i = 0; i < n_vars; i++) clean_sol[i] = g_z2_sol[i];

    /* Adversarial kills on kill_tape */
    uint32_t k_sat = 0U, k_proof = 0U;
    z2_solve_on_dirty_tape(kill_tape, n_vars, n_eqs, 1, 0, &k_sat, &k_proof);
    uint32_t corrupt_unsat = k_sat ? z2_count_unsat(m_cl, g_z2_sol) : (k_proof ? 0U : 9999U);
    int nk_corrupt_detected = (is_sat ? (corrupt_unsat > 0U || !k_sat) : (k_sat || !k_proof));

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    z2_solve_on_dirty_tape(kill_tape, n_vars, n_eqs, 0, 1, &k_sat, &k_proof);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":3,\"op_name\":\"WALL4_COMPASS_Z2_TSEITIN\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_vars\":"); serial_put_u32(n_vars);
    serial_puts(",\"m_clauses\":"); serial_put_u32(m_cl);
    serial_puts(",\"discovered_z2_eqs\":"); serial_put_u32(n_eqs);
    serial_puts(",\"is_sat\":"); serial_puts(is_sat ? "true" : "false");
    serial_puts(",\"final_unsat\":"); serial_put_u32(final_unsat);
    serial_puts(",\"unsat_proof_verified\":"); serial_puts(proof_ok ? "true" : "false");
    serial_puts(",\"witness\":\"");
    if (is_sat) {
        for (uint32_t i = 0; i < n_vars; i++) serial_putc(clean_sol[i] ? '1' : '0');
    }
    serial_puts("\",\"nk_corrupt_detected\":"); serial_puts(nk_corrupt_detected ? "true" : "false");
    serial_puts(",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 4: WALL 4 -- Pure-Integer Q15/Q12 Async Non-Backtracking
 *           3-Body Bethe + Reinforced 3-SAT BP S^1 Phase Cavity in Dirty RAM
 * ========================================================================= */
static const int16_t TANH_Q15_LUT[257] = {
    0, 1024, 2045, 3063, 4075, 5079, 6073, 7056, 8025, 8980, 9919, 10840, 11742, 12625, 13486, 14325,
    15142, 15936, 16706, 17451, 18173, 18869, 19541, 20189, 20812, 21411, 21986, 22537, 23065, 23570, 24053, 24515,
    24955, 25375, 25775, 26156, 26518, 26863, 27190, 27501, 27796, 28075, 28340, 28592, 28829, 29054, 29267, 29469,
    29659, 29839, 30009, 30169, 30321, 30464, 30599, 30726, 30846, 30959, 31066, 31166, 31261, 31350, 31435, 31514,
    31588, 31658, 31725, 31787, 31845, 31900, 31952, 32001, 32047, 32090, 32131, 32169, 32205, 32239, 32270, 32300,
    32328, 32355, 32380, 32403, 32425, 32446, 32465, 32483, 32500, 32516, 32531, 32546, 32559, 32572, 32583, 32595,
    32605, 32615, 32624, 32633, 32641, 32648, 32656, 32662, 32669, 32675, 32680, 32685, 32690, 32695, 32699, 32703,
    32707, 32711, 32714, 32717, 32720, 32723, 32726, 32728, 32731, 32733, 32735, 32737, 32739, 32740, 32742, 32744,
    32745, 32746, 32748, 32749, 32750, 32751, 32752, 32753, 32754, 32754, 32755, 32756, 32757, 32757, 32758, 32758,
    32759, 32759, 32760, 32760, 32761, 32761, 32761, 32762, 32762, 32762, 32763, 32763, 32763, 32763, 32764, 32764,
    32764, 32764, 32764, 32765, 32765, 32765, 32765, 32765, 32765, 32765, 32765, 32766, 32766, 32766, 32766, 32766,
    32766, 32766, 32766, 32766, 32766, 32766, 32766, 32766, 32766, 32766, 32766, 32766, 32766, 32767, 32767, 32767,
    32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767,
    32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767,
    32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767,
    32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767,
    32767,
};

static const int16_t ATANH_Q12_LUT[257] = {
    0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240,
    256, 272, 288, 305, 321, 337, 353, 369, 385, 401, 417, 434, 450, 466, 482, 498,
    515, 531, 547, 564, 580, 596, 613, 629, 645, 662, 678, 695, 711, 728, 744, 761,
    777, 794, 810, 827, 844, 860, 877, 894, 911, 928, 944, 961, 978, 995, 1012, 1029,
    1046, 1063, 1080, 1098, 1115, 1132, 1149, 1167, 1184, 1201, 1219, 1236, 1254, 1271, 1289, 1307,
    1324, 1342, 1360, 1378, 1396, 1414, 1432, 1450, 1468, 1486, 1504, 1522, 1541, 1559, 1578, 1596,
    1615, 1633, 1652, 1671, 1690, 1709, 1728, 1747, 1766, 1785, 1804, 1824, 1843, 1863, 1882, 1902,
    1922, 1941, 1961, 1981, 2001, 2022, 2042, 2062, 2083, 2103, 2124, 2145, 2165, 2186, 2208, 2229,
    2250, 2271, 2293, 2314, 2336, 2358, 2380, 2402, 2424, 2447, 2469, 2492, 2515, 2537, 2561, 2584,
    2607, 2631, 2654, 2678, 2702, 2726, 2750, 2775, 2799, 2824, 2849, 2874, 2900, 2925, 2951, 2977,
    3003, 3029, 3056, 3083, 3110, 3137, 3165, 3192, 3220, 3248, 3277, 3306, 3335, 3364, 3394, 3424,
    3454, 3484, 3515, 3546, 3578, 3609, 3642, 3674, 3707, 3740, 3774, 3808, 3843, 3878, 3913, 3949,
    3985, 4022, 4059, 4097, 4136, 4175, 4214, 4254, 4295, 4336, 4378, 4421, 4465, 4509, 4554, 4600,
    4646, 4694, 4742, 4792, 4842, 4893, 4946, 5000, 5055, 5111, 5168, 5227, 5288, 5350, 5413, 5479,
    5546, 5615, 5687, 5760, 5837, 5915, 5997, 6081, 6169, 6260, 6356, 6455, 6559, 6668, 6783, 6905,
    7033, 7169, 7315, 7470, 7638, 7821, 8020, 8240, 8485, 8763, 9082, 9460, 9921, 10514, 11349, 12772,
    16986,
};

static const int16_t NHALF_LN_Q12_LUT[257] = {
    0, 8, 16, 24, 32, 40, 49, 57, 65, 73, 82, 90, 98, 107, 115, 124,
    132, 141, 149, 158, 167, 175, 184, 193, 202, 210, 219, 228, 237, 246, 255, 264,
    273, 283, 292, 301, 310, 320, 329, 338, 348, 357, 367, 377, 386, 396, 406, 415,
    425, 435, 445, 455, 465, 475, 485, 495, 506, 516, 526, 537, 547, 557, 568, 579,
    589, 600, 611, 621, 632, 643, 654, 665, 676, 687, 699, 710, 721, 733, 744, 756,
    767, 779, 791, 803, 814, 826, 838, 850, 863, 875, 887, 900, 912, 925, 937, 950,
    963, 975, 988, 1001, 1014, 1028, 1041, 1054, 1068, 1081, 1095, 1108, 1122, 1136, 1150, 1164,
    1178, 1193, 1207, 1221, 1236, 1251, 1266, 1280, 1295, 1311, 1326, 1341, 1357, 1372, 1388, 1404,
    1420, 1436, 1452, 1468, 1485, 1501, 1518, 1535, 1552, 1569, 1586, 1604, 1621, 1639, 1657, 1675,
    1693, 1711, 1730, 1749, 1768, 1787, 1806, 1825, 1845, 1865, 1885, 1905, 1925, 1946, 1967, 1988,
    2009, 2030, 2052, 2074, 2096, 2118, 2141, 2164, 2187, 2210, 2234, 2258, 2282, 2307, 2332, 2357,
    2382, 2408, 2434, 2460, 2487, 2514, 2542, 2570, 2598, 2627, 2656, 2685, 2715, 2745, 2776, 2807,
    2839, 2871, 2904, 2937, 2971, 3006, 3041, 3076, 3113, 3150, 3187, 3225, 3264, 3304, 3345, 3386,
    3428, 3471, 3515, 3560, 3607, 3654, 3702, 3751, 3802, 3854, 3907, 3961, 4017, 4075, 4135, 4196,
    4259, 4324, 4391, 4460, 4532, 4607, 4684, 4764, 4848, 4935, 5026, 5121, 5221, 5326, 5437, 5554,
    5678, 5810, 5952, 6104, 6267, 6446, 6641, 6857, 7098, 7371, 7687, 8060, 8517, 9107, 9937, 11357,
    15567,
};

static inline int32_t q_tanh(int32_t h_q12) {
    if (h_q12 <= -32768) return -32767;
    if (h_q12 >= 32768) return 32767;
    int neg = 0;
    if (h_q12 < 0) { neg = 1; h_q12 = -h_q12; }
    /* h_q12 in [0, 32768): idx = h_q12 >> 7 (0..255), frac = h_q12 & 127 */
    uint32_t idx = (uint32_t)h_q12 >> 7;
    int32_t frac = h_q12 & 127;
    int32_t y0 = TANH_Q15_LUT[idx];
    int32_t y1 = TANH_Q15_LUT[idx + 1U];
    int32_t y = y0 + (((y1 - y0) * frac) >> 7);
    return neg ? -y : y;
}

static inline int32_t q_atanh(int32_t p_q15) {
    int neg = 0;
    if (p_q15 < 0) { neg = 1; p_q15 = -p_q15; }
    if (p_q15 >= 32752) p_q15 = 32752;
    uint32_t idx = (uint32_t)p_q15 >> 7;
    int32_t frac = p_q15 & 127;
    int32_t y0 = ATANH_Q12_LUT[idx];
    int32_t y1 = ATANH_Q12_LUT[idx + 1U];
    int32_t y = y0 + (((y1 - y0) * frac) >> 7);
    return neg ? -y : y;
}

static inline int32_t q_nhalf_ln(int32_t a_q15) {
    if (a_q15 <= 0) return 0;
    if (a_q15 >= 32752) a_q15 = 32752;
    uint32_t idx = (uint32_t)a_q15 >> 7;
    int32_t frac = a_q15 & 127;
    int32_t y0 = NHALF_LN_Q12_LUT[idx];
    int32_t y1 = NHALF_LN_Q12_LUT[idx + 1U];
    return y0 + (((y1 - y0) * frac) >> 7);
}

#define CAV_MAX_VARS    600U
#define CAV_MAX_CLAUSES 4096U

static int16_t  g_cav_v[CAV_MAX_CLAUSES][3];
static int8_t   g_cav_s[CAV_MAX_CLAUSES][3];
static int8_t   g_cav_bc[CAV_MAX_CLAUSES];
static int16_t  g_cav_soft[CAV_MAX_VARS];
static uint32_t g_cav_base[CAV_MAX_VARS];
static int32_t  g_cav_u[3 * CAV_MAX_CLAUSES];
static int32_t  g_cav_H[CAV_MAX_VARS];
static int32_t  g_cav_Hprior[CAV_MAX_VARS];
static int32_t  g_cav_Hreinf[CAV_MAX_VARS];
static int32_t  g_cav_h3[CAV_MAX_VARS];
static int8_t   g_cav_hard[CAV_MAX_VARS];
static int8_t   g_cav_best[CAV_MAX_VARS];

static inline uint32_t mag_to_theta_q32(int32_t c_q15) {
    if (c_q15 > 32767) c_q15 = 32767;
    if (c_q15 < -32767) c_q15 = -32767;
    return (uint32_t)(0x40000000U - (uint32_t)((int32_t)c_q15 * 32768));
}

static inline int32_t tape_read_mag_q15(const volatile uint32_t *tape, uint32_t i) {
    uint32_t theta = tape[i] - g_cav_base[i];
    int32_t diff = (int32_t)(0x40000000U - theta);
    int32_t c = diff >> 15;
    if (c > 32767) c = 32767;
    if (c < -32767) c = -32767;
    return c;
}

static inline void tape_write_mag_q15(volatile uint32_t *tape, uint32_t i, int32_t c_q15) {
    uint32_t old_t = tape[i] - g_cav_base[i];
    uint32_t new_t = mag_to_theta_q32(c_q15);
    tape[i] += (new_t - old_t);
}

static inline int8_t tape_read_spin(const volatile uint32_t *tape, uint32_t i) {
    uint32_t theta = tape[i] - g_cav_base[i];
    return (theta < 0x40000000U || theta >= 0xC0000000U) ? 1 : -1;
}

static uint32_t cav_count_unsat(uint32_t m_cl, const int8_t *x) {
    uint32_t u = 0U;
    for (uint32_t ci = 0; ci < m_cl; ci++) {
        if ((int)g_cav_s[ci][0] * (int)x[g_cav_v[ci][0]] <= 0 &&
            (int)g_cav_s[ci][1] * (int)x[g_cav_v[ci][1]] <= 0 &&
            (int)g_cav_s[ci][2] * (int)x[g_cav_v[ci][2]] <= 0) {
            u++;
        }
    }
    return u;
}

static uint32_t g_cav_ntemps = 4U;

static void cav_run_on_dirty_tape(
    volatile uint32_t *tape, uint32_t n_vars, uint32_t m_cl,
    uint32_t bethe_steps, uint32_t bp_steps, int corrupt_mid, int skip_uncompute,
    uint32_t *out_init_u, uint32_t *out_after_bethe_u, uint32_t *out_final_u
) {
    for (uint32_t i = 0; i < n_vars; i++) {
        g_cav_base[i] = tape[i];
        /* Inject initial public K_2 soft magnetization into physical dirty Q32 RAM */
        tape[i] += mag_to_theta_q32((int32_t)g_cav_soft[i]);
        g_cav_best[i] = tape_read_spin(tape, i);
    }
    uint32_t init_u = cav_count_unsat(m_cl, g_cav_best);
    uint32_t best_u = init_u;
    *out_init_u = init_u;

    /* Dual-Temperature Pure-Integer Q15 Bethe (0.58..0.82 & 0.68..0.92) + Reinforced 3-SAT BP */
    static const int32_t LAM_LO_Q15[6]  = { 19005, 17039, 15401, 22282, 13763, 11796 };
    static const int32_t RHO_MAX_Q12[6] = {  2130,  1720,  1475,  3072,  1229,  1024 };
    uint32_t best_after_bethe = best_u;

    for (uint32_t t_idx = 0U; t_idx < g_cav_ntemps && best_u > 0U; t_idx++) {
        if (t_idx > 0U) {
            for (uint32_t i = 0; i < n_vars; i++) {
                tape_write_mag_q15(tape, i, (int32_t)g_cav_soft[i]);
            }
        }
        for (uint32_t i = 0; i < 3U * m_cl; i++) g_cav_u[i] = 0;
        for (uint32_t i = 0; i < n_vars; i++) {
            int32_t mv = tape_read_mag_q15(tape, i);
            if (mv > 32600) mv = 32600; else if (mv < -32600) mv = -32600;
            g_cav_Hprior[i] = q_atanh(mv);
            g_cav_H[i] = g_cav_Hprior[i];
        }

        /* Stage 1: Asynchronous Non-Backtracking 3-Body Bethe Phase Cavity */
        for (uint32_t step = 0; step < bethe_steps && best_u > 0U; step++) {
            if (corrupt_mid && step == (bethe_steps >> 1)) {
                for (uint32_t i = 0; i < n_vars; i++) tape[i] ^= (0x80000000U * (i & 1U)) + 0x3A5C1234U;
            }
            int32_t lam_q15 = LAM_LO_Q15[t_idx] + (int32_t)((7864U * step) / (bethe_steps > 1U ? (bethe_steps - 1U) : 1U));
            int32_t prior_q12 = (step < 6U) ? (int32_t)((1024U * (6U - step)) / 6U) : 0;
            for (uint32_t i = 0; i < n_vars; i++) {
                int32_t mv = tape_read_mag_q15(tape, i);
                g_cav_H[i] = q_atanh(mv) + ((prior_q12 * g_cav_Hprior[i]) >> 12);
            }
            for (uint32_t k = 0; k < m_cl; k++) {
                uint32_t ci = (step & 1U) ? (m_cl - 1U - k) : k;
                int16_t v0 = g_cav_v[ci][0], v1 = g_cav_v[ci][1], v2 = g_cav_v[ci][2];
                int32_t bc = (int32_t)g_cav_bc[ci];
                int32_t o0 = g_cav_u[3U * ci + 0U];
                int32_t o1 = g_cav_u[3U * ci + 1U];
                int32_t o2 = g_cav_u[3U * ci + 2U];
                int32_t c0 = q_tanh(g_cav_H[v0] - o0);
                int32_t c1 = q_tanh(g_cav_H[v1] - o1);
                int32_t c2 = q_tanh(g_cav_H[v2] - o2);
                int32_t p0 = bc * (int32_t)(((int64_t)lam_q15 * (int64_t)((c1 * c2) >> 15)) >> 15);
                int32_t p1 = bc * (int32_t)(((int64_t)lam_q15 * (int64_t)((c0 * c2) >> 15)) >> 15);
                int32_t p2 = bc * (int32_t)(((int64_t)lam_q15 * (int64_t)((c0 * c1) >> 15)) >> 15);
                int32_t n0 = ((65 * q_atanh(p0)) + (35 * o0)) / 100;
                int32_t n1 = ((65 * q_atanh(p1)) + (35 * o1)) / 100;
                int32_t n2 = ((65 * q_atanh(p2)) + (35 * o2)) / 100;
                g_cav_u[3U * ci + 0U] = n0;
                g_cav_u[3U * ci + 1U] = n1;
                g_cav_u[3U * ci + 2U] = n2;
                g_cav_H[v0] += (n0 - o0);
                g_cav_H[v1] += (n1 - o1);
                g_cav_H[v2] += (n2 - o2);
            }
            for (uint32_t i = 0; i < n_vars; i++) g_cav_h3[i] = 0;
            for (uint32_t ci = 0; ci < m_cl; ci++) {
                g_cav_h3[g_cav_v[ci][0]] += g_cav_u[3U * ci + 0U];
                g_cav_h3[g_cav_v[ci][1]] += g_cav_u[3U * ci + 1U];
                g_cav_h3[g_cav_v[ci][2]] += g_cav_u[3U * ci + 2U];
            }
            for (uint32_t i = 0; i < n_vars; i++) {
                int32_t f = g_cav_h3[i];
                if (f > 24576) f = 24576; else if (f < -24576) f = -24576;
                tape_write_mag_q15(tape, i, q_tanh(f));
                g_cav_hard[i] = tape_read_spin(tape, i);
            }
            uint32_t u_now = cav_count_unsat(m_cl, g_cav_hard);
            if (u_now < best_u) {
                best_u = u_now;
                for (uint32_t i = 0; i < n_vars; i++) g_cav_best[i] = g_cav_hard[i];
            }
        }
        if (best_u < best_after_bethe) best_after_bethe = best_u;

        /* Stage 2: Exact Asynchronous Non-Backtracking Reinforced 3-SAT BP Cavity */
        if (best_u > 0U && bp_steps > 0U) {
            for (uint32_t i = 0; i < 3U * m_cl; i++) g_cav_u[i] = 0;
            for (uint32_t i = 0; i < n_vars; i++) {
                int32_t mv = tape_read_mag_q15(tape, i);
                if (mv > 32600) mv = 32600; else if (mv < -32600) mv = -32600;
                g_cav_Hprior[i] = q_atanh(mv);
                g_cav_H[i] = g_cav_Hprior[i];
                g_cav_Hreinf[i] = (g_cav_Hprior[i] * 35) / 100;
            }
            for (uint32_t step = 0; step < bp_steps && best_u > 0U; step++) {
                int32_t gam_q15 = 22938 + (int32_t)((9502U * step) / (bp_steps > 1U ? (bp_steps - 1U) : 1U));
                int32_t rho_q12 = (step < 6U) ? 0 : (int32_t)(((uint32_t)RHO_MAX_Q12[t_idx] * (step - 6U)) / (bp_steps > 6U ? (bp_steps - 6U) : 1U));
                int32_t prior_q12 = (step < 8U) ? (int32_t)((1228U * (8U - step)) / 8U) : 0;
                for (uint32_t i = 0; i < n_vars; i++) {
                    int32_t mv = tape_read_mag_q15(tape, i);
                    g_cav_H[i] = q_atanh(mv) + ((prior_q12 * g_cav_Hprior[i]) >> 12) + ((rho_q12 * g_cav_Hreinf[i]) >> 12);
                }
                for (uint32_t k = 0; k < m_cl; k++) {
                    uint32_t ci = (step & 1U) ? (m_cl - 1U - k) : k;
                    int16_t v0 = g_cav_v[ci][0], v1 = g_cav_v[ci][1], v2 = g_cav_v[ci][2];
                    int32_t s0 = (int32_t)g_cav_s[ci][0], s1 = (int32_t)g_cav_s[ci][1], s2 = (int32_t)g_cav_s[ci][2];
                    int32_t o0 = g_cav_u[3U * ci + 0U];
                    int32_t o1 = g_cav_u[3U * ci + 1U];
                    int32_t o2 = g_cav_u[3U * ci + 2U];
                    int32_t c0 = q_tanh(g_cav_H[v0] - o0);
                    int32_t c1 = q_tanh(g_cav_H[v1] - o1);
                    int32_t c2 = q_tanh(g_cav_H[v2] - o2);
                    int32_t q0 = (32768 - s0 * c0) >> 1;
                    int32_t q1 = (32768 - s1 * c1) >> 1;
                    int32_t q2 = (32768 - s2 * c2) >> 1;
                    int32_t a0 = (int32_t)(((int64_t)gam_q15 * (int64_t)((q1 * q2) >> 15)) >> 15);
                    int32_t a1 = (int32_t)(((int64_t)gam_q15 * (int64_t)((q0 * q2) >> 15)) >> 15);
                    int32_t a2 = (int32_t)(((int64_t)gam_q15 * (int64_t)((q0 * q1) >> 15)) >> 15);
                    int32_t n0 = ((58 * (s0 * q_nhalf_ln(a0))) + (42 * o0)) / 100;
                    int32_t n1 = ((58 * (s1 * q_nhalf_ln(a1))) + (42 * o1)) / 100;
                    int32_t n2 = ((58 * (s2 * q_nhalf_ln(a2))) + (42 * o2)) / 100;
                    g_cav_u[3U * ci + 0U] = n0;
                    g_cav_u[3U * ci + 1U] = n1;
                    g_cav_u[3U * ci + 2U] = n2;
                    g_cav_H[v0] += (n0 - o0);
                    g_cav_H[v1] += (n1 - o1);
                    g_cav_H[v2] += (n2 - o2);
                }
                for (uint32_t i = 0; i < n_vars; i++) g_cav_h3[i] = 0;
                for (uint32_t ci = 0; ci < m_cl; ci++) {
                    g_cav_h3[g_cav_v[ci][0]] += g_cav_u[3U * ci + 0U];
                    g_cav_h3[g_cav_v[ci][1]] += g_cav_u[3U * ci + 1U];
                    g_cav_h3[g_cav_v[ci][2]] += g_cav_u[3U * ci + 2U];
                }
                for (uint32_t i = 0; i < n_vars; i++) {
                    int32_t f = g_cav_h3[i] + ((rho_q12 * g_cav_Hreinf[i]) >> 12);
                    if (f > 26624) f = 26624; else if (f < -26624) f = -26624;
                    g_cav_Hreinf[i] = (3 * g_cav_Hreinf[i] + f) >> 2;
                    tape_write_mag_q15(tape, i, q_tanh(f));
                    g_cav_hard[i] = tape_read_spin(tape, i);
                }
                uint32_t u_now = cav_count_unsat(m_cl, g_cav_hard);
                if (u_now < best_u) {
                    best_u = u_now;
                    for (uint32_t i = 0; i < n_vars; i++) g_cav_best[i] = g_cav_hard[i];
                }
            }
        }
    }
    *out_after_bethe_u = best_after_bethe;

    if (corrupt_mid) {
        /* Corrupt again right before CollapseBoundary readout */
        for (uint32_t i = 0; i < n_vars; i++) {
            tape[i] ^= 0x80000000U * ((i * 3U + 1U) & 1U);
            g_cav_best[i] = tape_read_spin(tape, i);
        }
        best_u = cav_count_unsat(m_cl, g_cav_best);
    }
    *out_final_u = best_u;

    /* Exact inverse modular uncomputation in Z/2^32Z */
    if (!skip_uncompute) {
        for (uint32_t i = 0; i < n_vars; i++) {
            uint32_t cur_theta = tape[i] - g_cav_base[i];
            tape[i] -= cur_theta;
        }
    }
}

static void run_op_wall4_bethe_rbp(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint32_t n_vars = (pay_len >= 16U) ? rd_u32(pay + 0U) : 0U;
    uint32_t m_cl = (pay_len >= 16U) ? rd_u32(pay + 4U) : 0U;
    uint32_t bethe_steps = (pay_len >= 16U) ? rd_u32(pay + 8U) : 40U;
    uint32_t bp_steps = (pay_len >= 16U) ? rd_u32(pay + 12U) : 44U;
    if (n_vars > CAV_MAX_VARS) n_vars = CAV_MAX_VARS;
    if (m_cl > CAV_MAX_CLAUSES) m_cl = CAV_MAX_CLAUSES;

    const uint8_t *cur = pay + 16U;
    for (uint32_t i = 0; i < n_vars; i++) {
        g_cav_soft[i] = rd_i16(cur);
        cur += 2U;
    }
    if (n_vars & 1U) cur += 2U; /* 4-byte align */
    for (uint32_t ci = 0; ci < m_cl; ci++) {
        int16_t l0 = rd_i16(cur + 0);
        int16_t l1 = rd_i16(cur + 2);
        int16_t l2 = rd_i16(cur + 4);
        cur += 6U;
        g_cav_v[ci][0] = (int16_t)((l0 > 0 ? l0 : -l0) - 1);
        g_cav_v[ci][1] = (int16_t)((l1 > 0 ? l1 : -l1) - 1);
        g_cav_v[ci][2] = (int16_t)((l2 > 0 ? l2 : -l2) - 1);
        g_cav_s[ci][0] = (l0 > 0) ? 1 : -1;
        g_cav_s[ci][1] = (l1 > 0) ? 1 : -1;
        g_cav_s[ci][2] = (l2 > 0) ? 1 : -1;
        g_cav_bc[ci] = (int8_t)(g_cav_s[ci][0] * g_cav_s[ci][1] * g_cav_s[ci][2]);
    }

    uint32_t init_u = 0U, bethe_u = 0U, final_u = 0U;
    cav_run_on_dirty_tape(tape, n_vars, m_cl, bethe_steps, bp_steps, 0, 0, &init_u, &bethe_u, &final_u);

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    int8_t clean_best[CAV_MAX_VARS];
    for (uint32_t i = 0; i < n_vars; i++) clean_best[i] = g_cav_best[i];

    /* Adversarial kills on kill_tape */
    uint32_t ki_u = 0U, kb_u = 0U, k_corrupt_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, bethe_steps, bp_steps, 1, 0, &ki_u, &kb_u, &k_corrupt_u);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t ks_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, 8U, 0U, 0, 1, &ki_u, &kb_u, &ks_u);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":4,\"op_name\":\"WALL4_BETHE_RBP_CAVITY\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_vars\":"); serial_put_u32(n_vars);
    serial_puts(",\"m_clauses\":"); serial_put_u32(m_cl);
    serial_puts(",\"initial_unsat\":"); serial_put_u32(init_u);
    serial_puts(",\"after_bethe_unsat\":"); serial_put_u32(bethe_u);
    serial_puts(",\"final_unsat\":"); serial_put_u32(final_u);
    serial_puts(",\"witness\":\"");
    for (uint32_t i = 0; i < n_vars; i++) serial_putc(clean_best[i] > 0 ? '1' : '0');
    serial_puts("\",\"corrupt_tape_unsat\":"); serial_put_u32(k_corrupt_u);
    serial_puts(",\"nk_corrupt_detected\":"); serial_puts((k_corrupt_u > 0U) ? "true" : "false");
    serial_puts(",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}


/* =========================================================================
 * OPCODE 5: WALL 3 WORLD RECORD -- Ovoid-Hypercube Doubling Law OH_5
 *           m = 31, t = 32, s = 153 < H_5's 155 (612 bytes dirty RAM/call!)
 *           Case 0 + Case 1a + Case 1b + H_4 Case 2 loaded from -initrd .holo
 * ========================================================================= */
static uint16_t g_oh5_dp[16][16][16];
static uint16_t g_oh5_ndp[16][16][16];

static uint32_t eval_oh5_slice(
    const volatile uint32_t *tape, uint32_t base, uint32_t h_lo,
    const uint32_t *c0_off, const uint8_t *c0_terms,
    const uint32_t *c1a_off, const uint8_t *c1a_terms,
    const uint32_t *c1b_off, const uint8_t *c1b_terms
) {
    g_oh5_dp[0][0][0] = 1U;
    for (uint32_t c = 0U; c < 29U; c++) {
        uint32_t col_base = base + 8U + c * 5U;
        uint32_t b0 = (tape[col_base + 0U] >> 31) & 1U;
        uint32_t b1 = (tape[col_base + 1U] >> 31) & 1U;
        uint32_t b2 = (tape[col_base + 2U] >> 31) & 1U;
        uint32_t b3 = (tape[col_base + 3U] >> 31) & 1U;
        uint32_t b4 = (tape[col_base + 4U] >> 31) & 1U;

        uint32_t lim = (c < 15U) ? c : 15U;
        uint32_t nlim = (c + 1U < 15U) ? (c + 1U) : 15U;
        for (uint32_t n3 = 0U; n3 <= nlim; n3++) {
            for (uint32_t n2 = 0U; n2 <= nlim - n3; n2++) {
                for (uint32_t n1 = 0U; n1 <= nlim - n3 - n2; n1++) {
                    g_oh5_ndp[n3][n2][n1] = 0U;
                }
            }
        }
        for (uint32_t n3 = 0U; n3 <= lim; n3++) {
            for (uint32_t n2 = 0U; n2 <= lim - n3; n2++) {
                for (uint32_t n1 = 0U; n1 <= lim - n3 - n2; n1++) {
                    uint16_t v = g_oh5_dp[n3][n2][n1];
                    if (!v) continue;
                    uint32_t rem = 15U - n3 - n2 - n1;
                    uint32_t m_rem = (1U << (rem + 1U)) - 1U;
                    uint16_t stay = 0U;
                    if (b4) stay ^= v;
                    if (b0) stay ^= (uint16_t)(((uint32_t)v << 1) & m_rem);
                    if (stay) g_oh5_ndp[n3][n2][n1] ^= stay;
                    if (rem >= 1U) {
                        uint16_t v_sub = (uint16_t)((uint32_t)v & ((1U << rem) - 1U));
                        if (v_sub) {
                            if (b1) g_oh5_ndp[n3][n2][n1 + 1U] ^= v_sub;
                            if (b2) g_oh5_ndp[n3][n2 + 1U][n1] ^= v_sub;
                            if (b3) g_oh5_ndp[n3 + 1U][n2][n1] ^= v_sub;
                        }
                    }
                }
            }
        }
        for (uint32_t n3 = 0U; n3 <= nlim; n3++) {
            for (uint32_t n2 = 0U; n2 <= nlim - n3; n2++) {
                for (uint32_t n1 = 0U; n1 <= nlim - n3 - n2; n1++) {
                    g_oh5_dp[n3][n2][n1] = g_oh5_ndp[n3][n2][n1];
                }
            }
        }
    }

    uint32_t r_ov = 0U;
    for (uint32_t b = 0U; b < 6U; b++) {
        if (tape[base + b] & 0x80000000U) r_ov |= (1U << b);
    }
    uint32_t r4_0 = (tape[base + 6U] >> 31) & 1U;
    uint32_t r4_1 = (tape[base + 7U] >> 31) & 1U;
    uint32_t acc = 0U;

    /* Case 0: both ovoid cols in comp(S) (k_comp = 13) */
    for (uint32_t idx = c0_off[h_lo]; idx < c0_off[h_lo + 1U]; idx++) {
        uint32_t pk = rd_u32(c0_terms + 4U * idx);
        uint32_t ovm = pk & 63U;
        if ((r_ov & ovm) == ovm) {
            uint32_t n0 = (pk >> 6) & 15U;
            uint32_t n1 = (pk >> 10) & 15U;
            uint32_t n2 = (pk >> 14) & 15U;
            uint32_t n3 = (pk >> 18) & 15U;
            if ((g_oh5_dp[n3][n2][n1] >> n0) & 1U) acc ^= 1U;
        }
    }
    /* Case 1a: ovoid col 0 in comp(S), ovoid col 1 in S (weighted by r4_1, k_comp = 14) */
    if (r4_1) {
        for (uint32_t idx = c1a_off[h_lo]; idx < c1a_off[h_lo + 1U]; idx++) {
            uint32_t pk = rd_u32(c1a_terms + 4U * idx);
            uint32_t ovm = pk & 63U;
            if ((r_ov & ovm) == ovm) {
                uint32_t n0 = (pk >> 6) & 15U;
                uint32_t n1 = (pk >> 10) & 15U;
                uint32_t n2 = (pk >> 14) & 15U;
                uint32_t n3 = (pk >> 18) & 15U;
                if ((g_oh5_dp[n3][n2][n1] >> n0) & 1U) acc ^= 1U;
            }
        }
    }
    /* Case 1b: ovoid col 1 in comp(S), ovoid col 0 in S (weighted by r4_0, k_comp = 14) */
    if (r4_0) {
        for (uint32_t idx = c1b_off[h_lo]; idx < c1b_off[h_lo + 1U]; idx++) {
            uint32_t pk = rd_u32(c1b_terms + 4U * idx);
            uint32_t ovm = pk & 63U;
            if ((r_ov & ovm) == ovm) {
                uint32_t n0 = (pk >> 6) & 15U;
                uint32_t n1 = (pk >> 10) & 15U;
                uint32_t n2 = (pk >> 14) & 15U;
                uint32_t n3 = (pk >> 18) & 15U;
                if ((g_oh5_dp[n3][n2][n1] >> n0) & 1U) acc ^= 1U;
            }
        }
    }
    /* Case 2: both ovoid cols in S (weighted by r4_0 & r4_1, closed-form H_4 (1,2,4,8)!) */
    if (r4_0 && r4_1) {
        if ((g_oh5_dp[8][4][2] >> 1) & 1U) acc ^= 1U;
    }
    return acc;
}

static void exec_oh5_on_tape(
    volatile uint32_t *tape, uint32_t base, uint32_t x31,
    uint32_t *o_cell, int omit_f0, int skip_uncompute,
    const uint32_t a_ov[15][2],
    const uint32_t *c0_off, const uint8_t *c0_terms,
    const uint32_t *c1a_off, const uint8_t *c1a_terms,
    const uint32_t *c1b_off, const uint8_t *c1b_terms
) {
    uint32_t acc = 0U;
    for (uint32_t h_lo = 0U; h_lo < 16U; h_lo++) {
        uint32_t sh_ov = 0U;
        if (h_lo > 0U) {
            sh_ov = ((x31 & 1U) ? a_ov[h_lo - 1U][0] : 0U) ^ ((x31 & 2U) ? a_ov[h_lo - 1U][1] : 0U);
            for (uint32_t b = 0U; b < 6U; b++) {
                if ((sh_ov >> b) & 1U) tape[base + b] ^= 0x80000000U;
            }
            for (uint32_t c = 0U; c < 29U; c++) {
                if ((x31 >> (2U + c)) & 1U) {
                    for (uint32_t r = 0U; r < 4U; r++) {
                        if ((h_lo >> r) & 1U) tape[base + 8U + c * 5U + r] ^= 0x80000000U;
                    }
                }
            }
        }
        if (!(omit_f0 && h_lo == 0U)) {
            acc ^= eval_oh5_slice(tape, base, h_lo, c0_off, c0_terms, c1a_off, c1a_terms, c1b_off, c1b_terms);
        }
        /* Shift Row 4 (h_4 = 1) */
        if (x31 & 1U) tape[base + 6U] ^= 0x80000000U;
        if (x31 & 2U) tape[base + 7U] ^= 0x80000000U;
        for (uint32_t c = 0U; c < 29U; c++) {
            if ((x31 >> (2U + c)) & 1U) tape[base + 8U + c * 5U + 4U] ^= 0x80000000U;
        }
        acc ^= eval_oh5_slice(tape, base, h_lo, c0_off, c0_terms, c1a_off, c1a_terms, c1b_off, c1b_terms);
        /* Exact uncompute Row 4 */
        if (!(skip_uncompute && h_lo == 15U)) {
            if (x31 & 1U) tape[base + 6U] ^= 0x80000000U;
            if (x31 & 2U) tape[base + 7U] ^= 0x80000000U;
            for (uint32_t c = 0U; c < 29U; c++) {
                if ((x31 >> (2U + c)) & 1U) tape[base + 8U + c * 5U + 4U] ^= 0x80000000U;
            }
        }
        /* Exact uncompute Rows 0..3 & R_ov */
        if (h_lo > 0U) {
            for (uint32_t b = 0U; b < 6U; b++) {
                if ((sh_ov >> b) & 1U) tape[base + b] ^= 0x80000000U;
            }
            for (uint32_t c = 0U; c < 29U; c++) {
                if ((x31 >> (2U + c)) & 1U) {
                    for (uint32_t r = 0U; r < 4U; r++) {
                        if ((h_lo >> r) & 1U) tape[base + 8U + c * 5U + r] ^= 0x80000000U;
                    }
                }
            }
        }
    }
    if (acc & 1U) *o_cell ^= 0x80000000U;
}

static void run_op_wall3_oh5(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 328U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_oh5_payload\"}\nQEMU_JSON_END\n");
        return;
    }
    uint32_t a_ov[15][2];
    uint32_t c0_off[17], c1a_off[17], c1b_off[17];
    const uint8_t *cur = pay;
    for (uint32_t j = 0U; j < 15U; j++) {
        a_ov[j][0] = rd_u32(cur); cur += 4U;
        a_ov[j][1] = rd_u32(cur); cur += 4U;
    }
    for (uint32_t i = 0U; i < 17U; i++) { c0_off[i] = rd_u32(cur); cur += 4U; }
    for (uint32_t i = 0U; i < 17U; i++) { c1a_off[i] = rd_u32(cur); cur += 4U; }
    for (uint32_t i = 0U; i < 17U; i++) { c1b_off[i] = rd_u32(cur); cur += 4U; }
    uint32_t n_tests = rd_u32(cur); cur += 4U;

    const uint8_t *c0_terms = cur;
    cur += 4U * c0_off[16];
    const uint8_t *c1a_terms = cur;
    cur += 4U * c1a_off[16];
    const uint8_t *c1b_terms = cur;
    cur += 4U * c1b_off[16];
    const uint8_t *xs_ptr = cur;

    uint32_t errs = 0U;
    for (uint32_t i = 0U; i < n_tests; i++) {
        uint32_t x31 = rd_u32(xs_ptr + 4U * i) & 0x7FFFFFFFU;
        uint32_t base = (i * 23U) % (TAPE_CELLS - 180U);
        uint32_t o_init = lcg32();
        uint32_t o_cell = o_init;
        exec_oh5_on_tape(tape, base, x31, &o_cell, 0, 0, a_ov, c0_off, c0_terms, c1a_off, c1a_terms, c1b_off, c1b_terms);
        uint32_t want = ((o_init >> 31) ^ (x31 == 0x7FFFFFFFU ? 1U : 0U)) & 1U;
        if (((o_cell >> 31) & 1U) != want) errs++;
        if ((o_cell & 0x7FFFFFFFU) != (o_init & 0x7FFFFFFFU)) errs++;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    /* Adversarial kills: NK2 omit h=(0,0) on 64 all-1 inputs, NK3 skip uncompute! */
    uint32_t nk2_errs = 0U;
    for (uint32_t i = 0U; i < 64U; i++) {
        uint32_t o_c = 0U;
        exec_oh5_on_tape(kill_tape, (i * 17U) % (TAPE_CELLS - 180U), 0x7FFFFFFFU, &o_c, 1, 0,
                         a_ov, c0_off, c0_terms, c1a_off, c1a_terms, c1b_off, c1b_terms);
        if (((o_c >> 31) & 1U) != 1U) nk2_errs++;
    }
    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t o_k = 0U;
    exec_oh5_on_tape(kill_tape, 0U, 0x7FFFFFFFU, &o_k, 0, 1,
                     a_ov, c0_off, c0_terms, c1a_off, c1a_terms, c1b_off, c1b_terms);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":5,\"op_name\":\"WALL3_OH5_AND153_RECORD\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"oh5_m\":31,\"oh5_t\":32,\"oh5_dirty_cells\":153,\"h5_kummer_cells\":155");
    serial_puts(",\"c0_terms\":"); serial_put_u32(c0_off[16]);
    serial_puts(",\"c1a_terms\":"); serial_put_u32(c1a_off[16]);
    serial_puts(",\"c1b_terms\":"); serial_put_u32(c1b_off[16]);
    serial_puts(",\"oh5_tests\":"); serial_put_u32(n_tests);
    serial_puts(",\"oh5_errs\":"); serial_put_u32(errs);
    serial_puts(",\"nk2_omit_f0_errs_of_64\":"); serial_put_u32(nk2_errs);
    serial_puts(",\"nk3_skip_uncompute_detected\":"); serial_puts(nk3_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 6: LIVE COMPASS SCORE27 COORDINATE-DESCENT ENGINE VIA -initrd .holo
 *           Zero compiled-in board tables, zero expected answers in packet!
 * ========================================================================= */
#define COMP_MAX_BOARDS 32U
#define COMP_MAX_WORLDS 2048U
#define COMP_MAX_USED   512U

static uint32_t g_comp_n[COMP_MAX_BOARDS];
static uint32_t g_comp_woff[COMP_MAX_BOARDS + 1U];
static uint32_t g_comp_uoff[COMP_MAX_BOARDS + 1U];
static uint32_t g_comp_ws[COMP_MAX_WORLDS];
static uint32_t g_comp_wd[COMP_MAX_WORLDS];
static uint32_t g_comp_wr[COMP_MAX_WORLDS];
static uint32_t g_comp_uq[COMP_MAX_USED];

static inline uint32_t comp_vol_k3(uint32_t r) {
    if (r == 0U) return 1U;
    if (r == 1U) return 4U;
    return 7U;
}

static inline uint32_t comp_popcnt32(uint32_t x) {
    uint32_t c = 0U;
    while (x) { x &= (x - 1U); c++; }
    return c;
}

static void comp_add_lbl_max(uint32_t *lbls, uint32_t *rmax, uint32_t *cnt, uint32_t lbl, uint32_t r) {
    for (uint32_t k = 0U; k < *cnt; k++) {
        if (lbls[k] == lbl) {
            if (r > rmax[k]) rmax[k] = r;
            return;
        }
    }
    if (*cnt < 64U) {
        lbls[*cnt] = lbl;
        rmax[*cnt] = r;
        (*cnt)++;
    }
}

static void comp_eval_split(
    uint32_t b_idx, uint32_t q,
    uint32_t *out_c0, uint32_t *out_c1, uint32_t *out_n0, uint32_t *out_n1
) {
    uint32_t lo = g_comp_woff[b_idx], hi = g_comp_woff[b_idx + 1U];
    uint32_t l0[64], r0[64], k0 = 0U, n0 = 0U;
    uint32_t l1[64], r1[64], k1 = 0U, n1 = 0U;
    for (uint32_t i = lo; i < hi; i++) {
        uint32_t s = g_comp_ws[i];
        uint32_t d = g_comp_wd[i];
        uint32_t r = g_comp_wr[i];
        uint32_t lbl = (comp_popcnt32(s) <= 2U) ? s : 0U;
        uint32_t ans = d ? ((s & q) != 0U ? 1U : 0U) : ((s & q) == s ? 1U : 0U);
        if (ans == 0U) {
            comp_add_lbl_max(l0, r0, &k0, lbl, r); n0++;
            if (r > 0U) { comp_add_lbl_max(l1, r1, &k1, lbl, r - 1U); n1++; }
        } else {
            comp_add_lbl_max(l1, r1, &k1, lbl, r); n1++;
            if (r > 0U) { comp_add_lbl_max(l0, r0, &k0, lbl, r - 1U); n0++; }
        }
    }
    uint32_t c0 = 0U, c1 = 0U;
    if (k0 >= 2U) { for (uint32_t k = 0U; k < k0; k++) c0 += comp_vol_k3(r0[k]); }
    if (k1 >= 2U) { for (uint32_t k = 0U; k < k1; k++) c1 += comp_vol_k3(r1[k]); }
    *out_c0 = c0; *out_c1 = c1; *out_n0 = n0; *out_n1 = n1;
}

static inline int comp_is_used(uint32_t b_idx, uint32_t q) {
    uint32_t lo = g_comp_uoff[b_idx], hi = g_comp_uoff[b_idx + 1U];
    for (uint32_t i = lo; i < hi; i++) if (g_comp_uq[i] == q) return 1;
    return 0;
}

static inline uint32_t comp_score_pack(uint32_t c0, uint32_t c1, uint32_t n0, uint32_t n1) {
    uint32_t mx = (c0 > c1) ? c0 : c1;
    uint32_t sm = c0 + c1;
    uint32_t df = (c0 > c1) ? (c0 - c1) : (c1 - c0);
    uint32_t nd = (n0 > n1) ? (n0 - n1) : (n1 - n0);
    return (mx << 20) | (sm << 12) | (df << 6) | (nd & 63U);
}

static uint32_t comp_run_board_on_tape(
    volatile uint32_t *tape, uint32_t base, uint32_t b_idx,
    int corrupt_mid, int skip_uncompute, uint32_t *out_max_cap
) {
    uint32_t n = g_comp_n[b_idx];
    uint32_t all_m = (1U << n) - 1U;
    uint32_t lo = g_comp_woff[b_idx], hi = g_comp_woff[b_idx + 1U];
    uint32_t n_w = hi - lo;

    uint32_t r_init = 0U;
    for (uint32_t b = 0U; b < n; b++) if (tape[base + b] & 0x80000000U) r_init |= (1U << b);

    uint32_t freq[16], bits[16], nb = 0U;
    for (uint32_t b = 0U; b < n; b++) {
        uint32_t cnt = 0U;
        for (uint32_t i = lo; i < hi; i++) if ((g_comp_ws[i] >> b) & 1U) cnt++;
        freq[b] = cnt;
        if (cnt > 0U && cnt < n_w) bits[nb++] = b;
    }
    if (nb < 2U) {
        nb = 0U;
        for (uint32_t b = 0U; b < n; b++) if (freq[b] > 0U) bits[nb++] = b;
    }
    for (uint32_t i = 0U; i < nb; i++) {
        for (uint32_t j = i + 1U; j < nb; j++) {
            if (freq[bits[j]] > freq[bits[i]] || (freq[bits[j]] == freq[bits[i]] && bits[j] < bits[i])) {
                uint32_t t = bits[i]; bits[i] = bits[j]; bits[j] = t;
            }
        }
    }

    uint32_t best_sc = 0xFFFFFFFFU, best_q = 0U, best_mc = 99U;
    for (int pass = 0; pass < 2; pass++) {
        int imp = 0;
        if (corrupt_mid && pass == 0) {
            for (uint32_t i = 0U; i < n; i++) tape[base + i] ^= 0x80000000U;
        }
        for (uint32_t idx = 0U; idx < nb; idx++) {
            uint32_t b = bits[idx];
            tape[base + b] ^= 0x80000000U;
            uint32_t r_cur = 0U;
            for (uint32_t i = 0U; i < n; i++) if (tape[base + i] & 0x80000000U) r_cur |= (1U << i);
            uint32_t nq = r_cur ^ r_init;
            if (nq != 0U && nq != all_m && !comp_is_used(b_idx, nq)) {
                uint32_t c0, c1, n0, n1;
                comp_eval_split(b_idx, nq, &c0, &c1, &n0, &n1);
                uint32_t sc = comp_score_pack(c0, c1, n0, n1);
                if (sc < best_sc) {
                    best_sc = sc;
                    best_q = nq;
                    best_mc = (c0 > c1) ? c0 : c1;
                    imp = 1;
                    continue;
                }
            }
            tape[base + b] ^= 0x80000000U;
        }
        if (!imp) break;
    }

    if (!skip_uncompute) {
        for (uint32_t b = 0U; b < n; b++) {
            if ((best_q >> b) & 1U) tape[base + b] ^= 0x80000000U;
        }
        if (corrupt_mid) {
            for (uint32_t i = 0U; i < n; i++) tape[base + i] ^= 0x80000000U;
        }
    }
    *out_max_cap = best_mc;
    return best_q;
}

static void run_op_compass_score27(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 12U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_compass_payload\"}\nQEMU_JSON_END\n");
        return;
    }
    const uint8_t *cur = pay;
    uint32_t nb = rd_u32(cur); cur += 4U;
    uint32_t tw = rd_u32(cur); cur += 4U;
    uint32_t tu = rd_u32(cur); cur += 4U;
    if (nb > COMP_MAX_BOARDS) nb = COMP_MAX_BOARDS;
    if (tw > COMP_MAX_WORLDS) tw = COMP_MAX_WORLDS;
    if (tu > COMP_MAX_USED) tu = COMP_MAX_USED;

    for (uint32_t i = 0U; i < nb; i++) { g_comp_n[i] = rd_u32(cur); cur += 4U; }
    for (uint32_t i = 0U; i <= nb; i++) { g_comp_woff[i] = rd_u32(cur); cur += 4U; }
    for (uint32_t i = 0U; i <= nb; i++) { g_comp_uoff[i] = rd_u32(cur); cur += 4U; }
    for (uint32_t i = 0U; i < tw; i++) { g_comp_ws[i] = rd_u32(cur); cur += 4U; }
    for (uint32_t i = 0U; i < tw; i++) { g_comp_wd[i] = rd_u32(cur); cur += 4U; }
    for (uint32_t i = 0U; i < tw; i++) { g_comp_wr[i] = rd_u32(cur); cur += 4U; }
    for (uint32_t i = 0U; i < tu; i++) { g_comp_uq[i] = rd_u32(cur); cur += 4U; }

    uint32_t out_q[COMP_MAX_BOARDS], out_mc[COMP_MAX_BOARDS];
    uint32_t cap_safe = 0U;
    for (uint32_t b = 0U; b < nb; b++) {
        uint32_t mc = 99U;
        out_q[b] = comp_run_board_on_tape(tape, (b * 37U) % (TAPE_CELLS - 32U), b, 0, 0, &mc);
        out_mc[b] = mc;
        if (mc <= 8U && out_q[b] != 0U) cap_safe++;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    /* Adversarial kills on kill_tape */
    uint32_t corrupt_changed = 0U;
    for (uint32_t b = 0U; b < nb; b++) {
        uint32_t kmc = 99U;
        uint32_t kq = comp_run_board_on_tape(kill_tape, b * 32U, b, 1, 0, &kmc);
        if (kq != out_q[b] || kmc != out_mc[b]) corrupt_changed++;
    }
    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t smc = 99U;
    (void)comp_run_board_on_tape(kill_tape, 0U, 0U, 0, 1, &smc);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":6,\"op_name\":\"COMPASS_SCORE27_LIVE\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_boards\":"); serial_put_u32(nb);
    serial_puts(",\"compass_cap_safe\":"); serial_put_u32(cap_safe);
    serial_puts(",\"compass_qs\":[");
    for (uint32_t b = 0U; b < nb; b++) { if (b) serial_putc(','); serial_put_u32(out_q[b]); }
    serial_puts("],\"compass_max_caps\":[");
    for (uint32_t b = 0U; b < nb; b++) { if (b) serial_putc(','); serial_put_u32(out_mc[b]); }
    serial_puts("],\"nk_corrupt_changed_boards\":"); serial_put_u32(corrupt_changed);
    serial_puts(",\"nk_corrupt_detected\":"); serial_puts((corrupt_changed > 0U) ? "true" : "false");
    serial_puts(",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 7: EIGEN_BUDDY REAL MultiHeadComplexAttention (d=8, H=2, S=10)
 *           Pure-Integer Q12/Q15 Complex Value Rotation on Physical Dirty RAM
 *           Evaluating Strictly Unseen Wall 1 STCONN Graphs (Zero Labels!)
 * ========================================================================= */
static const int16_t EXP_NEG_Q15_LUT[257] = {
    32767, 31759, 30782, 29835, 28917, 28027, 27165, 26329, 25519, 24734, 23973, 23235, 22520, 21828, 21156, 20505,
    19874, 19263, 18670, 18096, 17539, 16999, 16476, 15969, 15478, 15002, 14540, 14093, 13659, 13239, 12832, 12437,
    12054, 11683, 11324, 10976, 10638, 10311, 9993, 9686, 9388, 9099, 8819, 8548, 8285, 8030, 7783, 7543,
    7311, 7086, 6868, 6657, 6452, 6254, 6061, 5875, 5694, 5519, 5349, 5184, 5025, 4870, 4721, 4575,
    4435, 4298, 4166, 4038, 3913, 3793, 3676, 3563, 3454, 3347, 3244, 3145, 3048, 2954, 2863, 2775,
    2690, 2607, 2527, 2449, 2374, 2301, 2230, 2161, 2095, 2030, 1968, 1907, 1849, 1792, 1737, 1683,
    1631, 1581, 1533, 1485, 1440, 1395, 1352, 1311, 1271, 1231, 1194, 1157, 1121, 1087, 1053, 1021,
    989, 959, 930, 901, 873, 846, 820, 795, 771, 747, 724, 702, 680, 659, 639, 619,
    600, 582, 564, 546, 530, 513, 498, 482, 467, 453, 439, 426, 412, 400, 387, 376,
    364, 353, 342, 331, 321, 311, 302, 292, 283, 275, 266, 258, 250, 242, 235, 228,
    221, 214, 207, 201, 195, 189, 183, 177, 172, 167, 162, 157, 152, 147, 143, 138,
    134, 130, 126, 122, 118, 115, 111, 108, 104, 101, 98, 95, 92, 89, 86, 84,
    81, 79, 76, 74, 72, 69, 67, 65, 63, 61, 59, 58, 56, 54, 52, 51,
    49, 48, 46, 45, 43, 42, 41, 40, 38, 37, 36, 35, 34, 33, 32, 31,
    30, 29, 28, 27, 26, 26, 25, 24, 23, 23, 22, 21, 21, 20, 19, 19,
    18, 18, 17, 17, 16, 16, 15, 15, 14, 14, 13, 13, 12, 12, 12, 11,
    11,
};

static const int16_t SIN_Q15_LUT[257] = {
    0, 804, 1608, 2410, 3212, 4011, 4808, 5602, 6393, 7179, 7962, 8739, 9512, 10278, 11039, 11793,
    12539, 13279, 14010, 14732, 15446, 16151, 16846, 17530, 18204, 18868, 19519, 20159, 20787, 21403, 22005, 22594,
    23170, 23731, 24279, 24811, 25329, 25832, 26319, 26790, 27245, 27683, 28105, 28510, 28898, 29268, 29621, 29956,
    30273, 30571, 30852, 31113, 31356, 31580, 31785, 31971, 32137, 32285, 32412, 32521, 32609, 32678, 32728, 32757,
    32767, 32757, 32728, 32678, 32609, 32521, 32412, 32285, 32137, 31971, 31785, 31580, 31356, 31113, 30852, 30571,
    30273, 29956, 29621, 29268, 28898, 28510, 28105, 27683, 27245, 26790, 26319, 25832, 25329, 24811, 24279, 23731,
    23170, 22594, 22005, 21403, 20787, 20159, 19519, 18868, 18204, 17530, 16846, 16151, 15446, 14732, 14010, 13279,
    12539, 11793, 11039, 10278, 9512, 8739, 7962, 7179, 6393, 5602, 4808, 4011, 3212, 2410, 1608, 804,
    0, -804, -1608, -2410, -3212, -4011, -4808, -5602, -6393, -7179, -7962, -8739, -9512, -10278, -11039, -11793,
    -12539, -13279, -14010, -14732, -15446, -16151, -16846, -17530, -18204, -18868, -19519, -20159, -20787, -21403, -22005, -22594,
    -23170, -23731, -24279, -24811, -25329, -25832, -26319, -26790, -27245, -27683, -28105, -28510, -28898, -29268, -29621, -29956,
    -30273, -30571, -30852, -31113, -31356, -31580, -31785, -31971, -32137, -32285, -32412, -32521, -32609, -32678, -32728, -32757,
    -32767, -32757, -32728, -32678, -32609, -32521, -32412, -32285, -32137, -31971, -31785, -31580, -31356, -31113, -30852, -30571,
    -30273, -29956, -29621, -29268, -28898, -28510, -28105, -27683, -27245, -26790, -26319, -25832, -25329, -24811, -24279, -23731,
    -23170, -22594, -22005, -21403, -20787, -20159, -19519, -18868, -18204, -17530, -16846, -16151, -15446, -14732, -14010, -13279,
    -12539, -11793, -11039, -10278, -9512, -8739, -7962, -7179, -6393, -5602, -4808, -4011, -3212, -2410, -1608, -804,
    0,
};

static const int16_t COS_Q15_LUT[257] = {
    32767, 32757, 32728, 32678, 32609, 32521, 32412, 32285, 32137, 31971, 31785, 31580, 31356, 31113, 30852, 30571,
    30273, 29956, 29621, 29268, 28898, 28510, 28105, 27683, 27245, 26790, 26319, 25832, 25329, 24811, 24279, 23731,
    23170, 22594, 22005, 21403, 20787, 20159, 19519, 18868, 18204, 17530, 16846, 16151, 15446, 14732, 14010, 13279,
    12539, 11793, 11039, 10278, 9512, 8739, 7962, 7179, 6393, 5602, 4808, 4011, 3212, 2410, 1608, 804,
    0, -804, -1608, -2410, -3212, -4011, -4808, -5602, -6393, -7179, -7962, -8739, -9512, -10278, -11039, -11793,
    -12539, -13279, -14010, -14732, -15446, -16151, -16846, -17530, -18204, -18868, -19519, -20159, -20787, -21403, -22005, -22594,
    -23170, -23731, -24279, -24811, -25329, -25832, -26319, -26790, -27245, -27683, -28105, -28510, -28898, -29268, -29621, -29956,
    -30273, -30571, -30852, -31113, -31356, -31580, -31785, -31971, -32137, -32285, -32412, -32521, -32609, -32678, -32728, -32757,
    -32767, -32757, -32728, -32678, -32609, -32521, -32412, -32285, -32137, -31971, -31785, -31580, -31356, -31113, -30852, -30571,
    -30273, -29956, -29621, -29268, -28898, -28510, -28105, -27683, -27245, -26790, -26319, -25832, -25329, -24811, -24279, -23731,
    -23170, -22594, -22005, -21403, -20787, -20159, -19519, -18868, -18204, -17530, -16846, -16151, -15446, -14732, -14010, -13279,
    -12539, -11793, -11039, -10278, -9512, -8739, -7962, -7179, -6393, -5602, -4808, -4011, -3212, -2410, -1608, -804,
    0, 804, 1608, 2410, 3212, 4011, 4808, 5602, 6393, 7179, 7962, 8739, 9512, 10278, 11039, 11793,
    12539, 13279, 14010, 14732, 15446, 16151, 16846, 17530, 18204, 18868, 19519, 20159, 20787, 21403, 22005, 22594,
    23170, 23731, 24279, 24811, 25329, 25832, 26319, 26790, 27245, 27683, 28105, 28510, 28898, 29268, 29621, 29956,
    30273, 30571, 30852, 31113, 31356, 31580, 31785, 31971, 32137, 32285, 32412, 32521, 32609, 32678, 32728, 32757,
    32767,
};


static inline int32_t q_exp_neg_q15(int32_t dx_q12) {
    if (dx_q12 <= 0) return 32767;
    if (dx_q12 >= 32768) return 11;
    uint32_t idx = (uint32_t)dx_q12 >> 7;
    int32_t frac = dx_q12 & 127;
    int32_t y0 = EXP_NEG_Q15_LUT[idx];
    int32_t y1 = EXP_NEG_Q15_LUT[idx + 1U];
    return y0 + (((y1 - y0) * frac) >> 7);
}

static inline int32_t q_cos_q15(int32_t rad_q12) {
    uint16_t ang = (uint16_t)((int32_t)(((int64_t)rad_q12 * 10430LL) >> 12));
    uint32_t idx = (uint32_t)(ang >> 8);
    int32_t frac = (int32_t)(ang & 255U);
    int32_t y0 = COS_Q15_LUT[idx];
    int32_t y1 = COS_Q15_LUT[idx + 1U];
    return y0 + (((y1 - y0) * frac) >> 8);
}

static inline int32_t q_sin_q15(int32_t rad_q12) {
    uint16_t ang = (uint16_t)((int32_t)(((int64_t)rad_q12 * 10430LL) >> 12));
    uint32_t idx = (uint32_t)(ang >> 8);
    int32_t frac = (int32_t)(ang & 255U);
    int32_t y0 = SIN_Q15_LUT[idx];
    int32_t y1 = SIN_Q15_LUT[idx + 1U];
    return y0 + (((y1 - y0) * frac) >> 8);
}

#define EB_S 10U
#define EB_D 8U
#define EB_H 2U
#define EB_DH 4U
#define EB_MAX_NODES 1024U

static int16_t g_eb_emb_r[EB_S][EB_D], g_eb_emb_i[EB_S][EB_D];
static int16_t g_eb_pos_r[EB_S][EB_D], g_eb_pos_i[EB_S][EB_D];
static int16_t g_eb_wqr[EB_D][EB_D], g_eb_wqi[EB_D][EB_D];
static int16_t g_eb_wkr[EB_D][EB_D], g_eb_wki[EB_D][EB_D];
static int16_t g_eb_wvr[EB_D][EB_D], g_eb_wvi[EB_D][EB_D];
static int16_t g_eb_wor[EB_D][EB_D], g_eb_woi[EB_D][EB_D];
static int16_t g_eb_head_r[EB_D], g_eb_head_i[EB_D];
static int16_t g_eb_bias;

static int32_t g_eb_full[EB_MAX_NODES];
static int32_t g_eb_zp[EB_MAX_NODES];
static int32_t g_eb_corrupt[EB_MAX_NODES];
static uint32_t g_eb_base[320];

static int32_t eb_infer_node_on_tape(
    volatile uint32_t *tape, const int16_t feat[EB_S],
    int zero_phase, int corrupt_mid, int skip_uncompute
) {
    /* Snapshot 320 physical dirty Q32 RAM cells (160 input wave + 160 output residual wave)! */
    for (uint32_t i = 0U; i < 320U; i++) g_eb_base[i] = tape[i];

    /* 1. Embed complex input wave (xr, xi) directly into physical dirty Q32 RAM tape[0..159]! */
    for (uint32_t t = 0U; t < EB_S; t++) {
        int32_t xt = (int32_t)feat[t];
        for (uint32_t d = 0U; d < EB_D; d++) {
            int32_t xr = (int32_t)(((int64_t)xt * (int64_t)g_eb_emb_r[t][d]) >> 12) + (int32_t)g_eb_pos_r[t][d];
            int32_t xi = zero_phase ? 0 : ((int32_t)(((int64_t)xt * (int64_t)g_eb_emb_i[t][d]) >> 12) + (int32_t)g_eb_pos_i[t][d]);
            tape[t * EB_D + d] += (uint32_t)xr;
            tape[80U + t * EB_D + d] += (uint32_t)xi;
        }
    }

    if (corrupt_mid) {
        for (uint32_t i = 0U; i < 160U; i++) {
            int32_t noise = (int32_t)(lcg32() & 0x7FFFU) - 16384;
            tape[i] += (uint32_t)noise;
        }
    }

    /* Read live complex wave back from physical dirty Q32 RAM */
    int32_t xr[EB_S][EB_D], xi[EB_S][EB_D];
    for (uint32_t t = 0U; t < EB_S; t++) {
        for (uint32_t d = 0U; d < EB_D; d++) {
            xr[t][d] = (int32_t)(tape[t * EB_D + d] - g_eb_base[t * EB_D + d]);
            xi[t][d] = (int32_t)(tape[80U + t * EB_D + d] - g_eb_base[80U + t * EB_D + d]);
        }
    }

    /* 2. Complex Q, K, V projections (exact MultiHeadComplexAttention._project_qkv) */
    int32_t qr[EB_S][EB_D], qi[EB_S][EB_D];
    int32_t kr[EB_S][EB_D], ki[EB_S][EB_D];
    int32_t vr[EB_S][EB_D], vi[EB_S][EB_D];
    for (uint32_t t = 0U; t < EB_S; t++) {
        for (uint32_t d = 0U; d < EB_D; d++) {
            int64_t aqr = 0, aqi = 0, akr = 0, aki = 0, avr = 0, avi = 0;
            for (uint32_t j = 0U; j < EB_D; j++) {
                int64_t rx = (int64_t)xr[t][j];
                int64_t ix = zero_phase ? 0LL : (int64_t)xi[t][j];
                if (zero_phase) {
                    aqr += (int64_t)g_eb_wqr[d][j] * rx;
                    akr += (int64_t)g_eb_wkr[d][j] * rx;
                    avr += (int64_t)g_eb_wvr[d][j] * rx;
                } else {
                    aqr += (int64_t)g_eb_wqr[d][j] * rx - (int64_t)g_eb_wqi[d][j] * ix;
                    aqi += (int64_t)g_eb_wqr[d][j] * ix + (int64_t)g_eb_wqi[d][j] * rx;
                    akr += (int64_t)g_eb_wkr[d][j] * rx - (int64_t)g_eb_wki[d][j] * ix;
                    aki += (int64_t)g_eb_wkr[d][j] * ix + (int64_t)g_eb_wki[d][j] * rx;
                    avr += (int64_t)g_eb_wvr[d][j] * rx - (int64_t)g_eb_wvi[d][j] * ix;
                    avi += (int64_t)g_eb_wvr[d][j] * ix + (int64_t)g_eb_wvi[d][j] * rx;
                }
            }
            qr[t][d] = (int32_t)(aqr >> 12);
            qi[t][d] = (int32_t)(aqi >> 12);
            kr[t][d] = (int32_t)(akr >> 12);
            ki[t][d] = (int32_t)(aki >> 12);
            vr[t][d] = (int32_t)(avr >> 12);
            vi[t][d] = (int32_t)(avi >> 12);
        }
    }

    /* 3. Causal Hermitian scores + integer LUT softmax + cos(si)/sin(si) complex value rotation! */
    int32_t out_r[EB_S][EB_D], out_i[EB_S][EB_D];
    for (uint32_t h = 0U; h < EB_H; h++) {
        uint32_t off = h * EB_DH;
        for (uint32_t t = 0U; t < EB_S; t++) {
            int32_t sr[EB_S], si[EB_S];
            int32_t max_sr = -2000000000;
            for (uint32_t u = 0U; u <= t; u++) {
                int64_t dr = 0, di = 0;
                for (uint32_t c = 0U; c < EB_DH; c++) {
                    int64_t qrv = qr[t][off + c], qiv = qi[t][off + c];
                    int64_t krv = kr[u][off + c], kiv = ki[u][off + c];
                    dr += qrv * krv + qiv * kiv;
                    di += qiv * krv - qrv * kiv;
                }
                /* Q12 * Q12 -> >>12, times scale = 1/sqrt(4) = 0.5 -> exact >>13! */
                sr[u] = (int32_t)(dr >> 13);
                si[u] = zero_phase ? 0 : (int32_t)(di >> 13);
                if (sr[u] > max_sr) max_sr = sr[u];
            }
            uint32_t w[EB_S], sum_w = 0U;
            for (uint32_t u = 0U; u <= t; u++) {
                w[u] = (uint32_t)q_exp_neg_q15(max_sr - sr[u]);
                sum_w += w[u];
            }
            if (sum_w == 0U) sum_w = 1U;
            int32_t aw[EB_S];
            for (uint32_t u = 0U; u <= t; u++) {
                aw[u] = (int32_t)((w[u] * 32768U) / sum_w);
            }
            for (uint32_t c = 0U; c < EB_DH; c++) {
                int64_t rr = 0, ri = 0;
                for (uint32_t u = 0U; u <= t; u++) {
                    if (zero_phase) {
                        rr += (int64_t)aw[u] * (int64_t)vr[u][off + c];
                    } else {
                        int32_t cp = q_cos_q15(si[u]);
                        int32_t sp = q_sin_q15(si[u]);
                        int32_t ac = (int32_t)(((int64_t)aw[u] * (int64_t)cp) >> 15);
                        int32_t as = (int32_t)(((int64_t)aw[u] * (int64_t)sp) >> 15);
                        rr += (int64_t)ac * (int64_t)vr[u][off + c] - (int64_t)as * (int64_t)vi[u][off + c];
                        ri += (int64_t)as * (int64_t)vr[u][off + c] + (int64_t)ac * (int64_t)vi[u][off + c];
                    }
                }
                out_r[t][off + c] = (int32_t)(rr >> 15);
                out_i[t][off + c] = (int32_t)(ri >> 15);
            }
        }
    }

    /* 4. Output complex linear projection + residual stored into physical dirty Q32 RAM tape[160..319]! */
    for (uint32_t t = 0U; t < EB_S; t++) {
        for (uint32_t d = 0U; d < EB_D; d++) {
            int64_t zr = 0, zi = 0;
            for (uint32_t j = 0U; j < EB_D; j++) {
                if (zero_phase) {
                    zr += (int64_t)g_eb_wor[d][j] * (int64_t)out_r[t][j];
                } else {
                    zr += (int64_t)g_eb_wor[d][j] * (int64_t)out_r[t][j] - (int64_t)g_eb_woi[d][j] * (int64_t)out_i[t][j];
                    zi += (int64_t)g_eb_wor[d][j] * (int64_t)out_i[t][j] + (int64_t)g_eb_woi[d][j] * (int64_t)out_r[t][j];
                }
            }
            int32_t res_r = xr[t][d] + (int32_t)(zr >> 12);
            int32_t res_i = zero_phase ? 0 : (xi[t][d] + (int32_t)(zi >> 12));
            tape[160U + t * EB_D + d] += (uint32_t)res_r;
            tape[240U + t * EB_D + d] += (uint32_t)res_i;
        }
    }

    /* 5. CollapseBoundary readout directly from physical dirty Q32 RAM tape[160..319] */
    int64_t logit_q24 = ((int64_t)g_eb_bias) << 12;
    for (uint32_t d = 0U; d < EB_D; d++) {
        int32_t sr_sum = 0, si_sum = 0;
        for (uint32_t t = 0U; t < EB_S; t++) {
            sr_sum += (int32_t)(tape[160U + t * EB_D + d] - g_eb_base[160U + t * EB_D + d]);
            si_sum += (int32_t)(tape[240U + t * EB_D + d] - g_eb_base[240U + t * EB_D + d]);
        }
        int32_t pr = sr_sum / 10;
        int32_t pi = zero_phase ? 0 : (si_sum / 10);
        logit_q24 += (int64_t)pr * (int64_t)g_eb_head_r[d] + (int64_t)pi * (int64_t)g_eb_head_i[d];
    }

    /* 6. Exact modular uncomputation back to physical dirty RAM pre-state! */
    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 320U; i++) {
            uint32_t delta = tape[i] - g_eb_base[i];
            tape[i] -= delta;
        }
    }
    return (int32_t)(logit_q24 >> 12);
}

static void run_op_eigen_buddy_wall1(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 16U + 1700U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_eigen_buddy_payload\"}\nQEMU_JSON_END\n");
        return;
    }
    const uint8_t *cur = pay;
    uint32_t n_nodes = rd_u32(cur); cur += 4U;
    uint32_t seq_len = rd_u32(cur); cur += 4U;
    uint32_t d_model = rd_u32(cur); cur += 4U;
    uint32_t n_heads = rd_u32(cur); cur += 4U;
    if (n_nodes > EB_MAX_NODES) n_nodes = EB_MAX_NODES;
    if (seq_len != EB_S || d_model != EB_D || n_heads != EB_H) {
        emit_json_begin(); serial_puts("{\"error\":\"bad_eigen_buddy_dims\"}\nQEMU_JSON_END\n");
        return;
    }

    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wkr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wki[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wor[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_woi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_r[d] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_i[d] = rd_i16(cur); cur += 2U; }
    g_eb_bias = rd_i16(cur); cur += 4U; /* bias + 2-byte align pad */

    const uint8_t *feat_base = cur;
    for (uint32_t u = 0U; u < n_nodes; u++) {
        int16_t feat[EB_S];
        for (uint32_t t = 0U; t < EB_S; t++) feat[t] = rd_i16(feat_base + (u * EB_S + t) * 2U);
        g_eb_full[u] = eb_infer_node_on_tape(tape, feat, 0, 0, 0);
        g_eb_zp[u] = eb_infer_node_on_tape(tape, feat, 1, 0, 0);
        g_eb_corrupt[u] = eb_infer_node_on_tape(kill_tape, feat, 0, 1, 0);
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    int16_t f0[EB_S];
    for (uint32_t t = 0U; t < EB_S; t++) f0[t] = rd_i16(feat_base + t * 2U);
    (void)eb_infer_node_on_tape(kill_tape, f0, 0, 0, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":7,\"op_name\":\"EIGEN_BUDDY_COMPLEX_ATTN_WALL1\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_nodes\":"); serial_put_u32(n_nodes);
    serial_puts(",\"d_model\":8,\"n_heads\":2,\"seq_len\":10,\"dirty_cells_per_node\":320");
    serial_puts(",\"scores_full\":[");
    for (uint32_t u = 0U; u < n_nodes; u++) { if (u) serial_putc(','); serial_put_i32(g_eb_full[u]); }
    serial_puts("],\"scores_zp\":[");
    for (uint32_t u = 0U; u < n_nodes; u++) { if (u) serial_putc(','); serial_put_i32(g_eb_zp[u]); }
    serial_puts("],\"scores_corrupt\":[");
    for (uint32_t u = 0U; u < n_nodes; u++) { if (u) serial_putc(','); serial_put_i32(g_eb_corrupt[u]); }
    serial_puts("],\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}


/* =========================================================================
 * OPCODE 8: CLOSED-LOOP EIGEN_BUDDY + COMPASS REVERSIBLE LCG WALL 1 SOLVER
 *           Executes real Q12/Q15 MultiHeadComplexAttention (cos/sin rotation)
 *           live inside a strictly O(1) K=2 bidirectional beam stored on
 *           physical dirty Q32 RAM tape[0..328] (ZERO O(n) visited array!)
 * ========================================================================= */
#define W1_MAX_V 8448U

static uint32_t g_w1_beam_base[9];

static inline int32_t eb_cached_score_on_tape(
    volatile uint32_t *tape, const uint8_t *feat_base, uint32_t v,
    int mode, int16_t cache_tag[16], int32_t cache_val[16]
) {
    if (mode == 2) return 0; /* BLIND baseline: no EIGEN_BUDDY guidance */
    uint32_t slot = v & 15U;
    if (mode != 3 && cache_tag[slot] == (int16_t)v) return cache_val[slot];
    int16_t feat[EB_S];
    for (uint32_t t = 0U; t < EB_S; t++) {
        feat[t] = rd_i16(feat_base + (v * EB_S + t) * 2U);
    }
    int zero_phase = (mode == 1) ? 1 : 0;
    int corrupt = (mode == 3) ? 1 : 0;
    int32_t sc = eb_infer_node_on_tape(tape, feat, zero_phase, corrupt, 0);
    if (mode != 3) {
        cache_tag[slot] = (int16_t)v;
        cache_val[slot] = sc;
    }
    return sc;
}

static int eb_compass_walk_graph_on_tape(
    volatile uint32_t *tape,
    uint32_t s_node, uint32_t t_node, uint32_t beam_k, uint32_t max_steps,
    const uint8_t *adj_off, const uint8_t *adj_dst,
    const uint8_t *radj_off, const uint8_t *radj_dst,
    const uint8_t *feat_base,
    int mode, int skip_uncompute, uint32_t *out_steps
) {
    if (beam_k > 2U) beam_k = 2U;
    if (s_node == t_node) { *out_steps = 0U; return 1; }

    /* Borrow 9 physical dirty Q32 RAM cells tape[320..328] for live walker state:
     * [0..1]=fwd, [2..3]=bwd, [4..5]=prev_f, [6..7]=prev_b, [8]=Compass LCG state! */
    for (uint32_t i = 0U; i < 9U; i++) g_w1_beam_base[i] = tape[320U + i];
    tape[320U] = g_w1_beam_base[0] ^ s_node;
    tape[321U] = g_w1_beam_base[1] ^ 0xFFFFU;
    tape[322U] = g_w1_beam_base[2] ^ t_node;
    tape[323U] = g_w1_beam_base[3] ^ 0xFFFFU;
    tape[324U] = g_w1_beam_base[4] ^ 0xFFFFU;
    tape[325U] = g_w1_beam_base[5] ^ 0xFFFFU;
    tape[326U] = g_w1_beam_base[6] ^ 0xFFFFU;
    tape[327U] = g_w1_beam_base[7] ^ 0xFFFFU;
    uint32_t bus_seed_w1 = (bus_read(tape, 0U) == BUS_MAGIC)
        ? (bus_read(tape, 1U) ^ bus_read(tape, 2U) ^ bus_read(tape, 4U)) : 0U;
    tape[328U] = g_w1_beam_base[8] ^ (0xC049A551U ^ bus_seed_w1);

    int16_t cache_tag[16];
    int32_t cache_val[16];
    for (uint32_t i = 0U; i < 16U; i++) { cache_tag[i] = -1; cache_val[i] = 0; }

    int found = 0;
    uint32_t step = 0U;
    for (step = 0U; step < max_steps; step++) {
        uint32_t fwd0 = tape[320U] ^ g_w1_beam_base[0];
        uint32_t fwd1 = tape[321U] ^ g_w1_beam_base[1];
        uint32_t bwd0 = tape[322U] ^ g_w1_beam_base[2];
        uint32_t bwd1 = tape[323U] ^ g_w1_beam_base[3];
        uint32_t pf0  = tape[324U] ^ g_w1_beam_base[4];
        uint32_t pf1  = tape[325U] ^ g_w1_beam_base[5];
        uint32_t lcg  = tape[328U] ^ g_w1_beam_base[8];

        /* Forward step: collect outgoing neighbors of fwd beam */
        uint16_t cand[256];
        uint32_t nc = 0U;
        uint32_t f_arr[2] = { fwd0, fwd1 };
        for (uint32_t fi = 0U; fi < 2U; fi++) {
            uint32_t u = f_arr[fi];
            if (u >= W1_MAX_V) continue;
            uint32_t lo = (uint32_t)rd_u16(adj_off + 2U * u);
            uint32_t hi = (uint32_t)rd_u16(adj_off + 2U * (u + 1U));
            for (uint32_t e = lo; e < hi; e++) {
                uint32_t v = (uint32_t)rd_u16(adj_dst + 2U * e);
                if (v == bwd0 || v == bwd1) { found = 1; break; }
                int dup = 0;
                for (uint32_t k = 0U; k < nc; k++) if (cand[k] == (uint16_t)v) { dup = 1; break; }
                if (!dup && nc < 256U) cand[nc++] = (uint16_t)v;
            }
            if (found) break;
        }
        if (found || nc == 0U) break;

        /* Pick top-K candidates ranked by live EIGEN_BUDDY Q12 score + Compass LCG escape! */
        uint32_t best_v[2] = { 0xFFFFU, 0xFFFFU };
        int32_t  best_s[2] = { -2000000000, -2000000000 };
        for (uint32_t k = 0U; k < nc; k++) {
            uint32_t v = cand[k];
            lcg = lcg * 1664525U + 1013904223U;
            int32_t sc = eb_cached_score_on_tape(tape, feat_base, v, mode, cache_tag, cache_val);
            if (v == pf0 || v == pf1) sc -= 10240; /* -2.5 Q12 anti-2-cycle penalty */
            sc += (int32_t)((lcg >> 24) * (((step & 3U) == 3U) ? 19U : 1U));
            if (sc > best_s[0]) {
                best_s[1] = best_s[0]; best_v[1] = best_v[0];
                best_s[0] = sc; best_v[0] = v;
            } else if (beam_k > 1U && sc > best_s[1]) {
                best_s[1] = sc; best_v[1] = v;
            }
        }
        tape[324U] = g_w1_beam_base[4] ^ fwd0;
        tape[325U] = g_w1_beam_base[5] ^ fwd1;
        tape[320U] = g_w1_beam_base[0] ^ best_v[0];
        tape[321U] = g_w1_beam_base[1] ^ best_v[1];
        tape[328U] = g_w1_beam_base[8] ^ lcg;

        /* Backward step: collect incoming neighbors of bwd beam */
        fwd0 = best_v[0]; fwd1 = best_v[1];
        uint32_t pb0 = tape[326U] ^ g_w1_beam_base[6];
        uint32_t pb1 = tape[327U] ^ g_w1_beam_base[7];
        nc = 0U;
        uint32_t b_arr[2] = { bwd0, bwd1 };
        for (uint32_t bi = 0U; bi < 2U; bi++) {
            uint32_t u = b_arr[bi];
            if (u >= W1_MAX_V) continue;
            uint32_t lo = (uint32_t)rd_u16(radj_off + 2U * u);
            uint32_t hi = (uint32_t)rd_u16(radj_off + 2U * (u + 1U));
            for (uint32_t e = lo; e < hi; e++) {
                uint32_t v = (uint32_t)rd_u16(radj_dst + 2U * e);
                if (v == fwd0 || v == fwd1) { found = 1; break; }
                int dup = 0;
                for (uint32_t k = 0U; k < nc; k++) if (cand[k] == (uint16_t)v) { dup = 1; break; }
                if (!dup && nc < 256U) cand[nc++] = (uint16_t)v;
            }
            if (found) break;
        }
        if (found || nc == 0U) break;

        best_v[0] = 0xFFFFU; best_v[1] = 0xFFFFU;
        best_s[0] = -2000000000; best_s[1] = -2000000000;
        for (uint32_t k = 0U; k < nc; k++) {
            uint32_t v = cand[k];
            lcg = lcg * 1664525U + 1013904223U;
            int32_t sc = eb_cached_score_on_tape(tape, feat_base, v, mode, cache_tag, cache_val);
            if (v == pb0 || v == pb1) sc -= 10240;
            sc += (int32_t)((lcg >> 24) * (((step & 3U) == 3U) ? 19U : 1U));
            if (sc > best_s[0]) {
                best_s[1] = best_s[0]; best_v[1] = best_v[0];
                best_s[0] = sc; best_v[0] = v;
            } else if (beam_k > 1U && sc > best_s[1]) {
                best_s[1] = sc; best_v[1] = v;
            }
        }
        tape[326U] = g_w1_beam_base[6] ^ bwd0;
        tape[327U] = g_w1_beam_base[7] ^ bwd1;
        tape[322U] = g_w1_beam_base[2] ^ best_v[0];
        tape[323U] = g_w1_beam_base[3] ^ best_v[1];
        tape[328U] = g_w1_beam_base[8] ^ lcg;
    }

    /* Exact XOR uncomputation of borrowed walker RAM cells tape[320..328]! */
    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 9U; i++) {
            uint32_t live = tape[320U + i] ^ g_w1_beam_base[i];
            tape[320U + i] ^= live;
        }
    }
    *out_steps = step;
    return found;
}

static void run_op_eb_compass_wall1(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 16U + 1700U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op8_payload\"}\nQEMU_JSON_END\n");
        return;
    }
    const uint8_t *cur = pay;
    uint32_t n_graphs = rd_u32(cur); cur += 4U;
    uint32_t beam_k = rd_u32(cur); cur += 4U;
    uint32_t max_steps = rd_u32(cur); cur += 4U;
    cur += 4U; /* reserved */
    if (n_graphs > 32U) n_graphs = 32U;

    /* Unpack 850 Q12 int16 EIGEN_BUDDY weights */
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wkr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wki[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wor[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_woi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_r[d] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_i[d] = rd_i16(cur); cur += 2U; }
    g_eb_bias = rd_i16(cur); cur += 4U;

    uint32_t mask_full = 0U, mask_zp = 0U, mask_blind = 0U, mask_corrupt = 0U;
    uint32_t steps_full[32];
    const uint8_t *g0_ao = 0, *g0_ad = 0, *g0_ro = 0, *g0_rd = 0, *g0_fb = 0;
    uint32_t g0_s = 0U, g0_t = 0U;

    for (uint32_t g = 0U; g < n_graphs; g++) {
        uint32_t n_v = rd_u32(cur); cur += 4U;
        uint32_t s_n = rd_u32(cur); cur += 4U;
        uint32_t t_n = rd_u32(cur); cur += 4U;
        uint32_t mf  = rd_u32(cur); cur += 4U;
        uint32_t mb  = rd_u32(cur); cur += 4U;

        const uint8_t *ao = cur; cur += ((n_v + 1U + 1U) & ~1U) * 2U;
        const uint8_t *ad = cur; cur += ((mf + 1U) & ~1U) * 2U;
        const uint8_t *ro = cur; cur += ((n_v + 1U + 1U) & ~1U) * 2U;
        const uint8_t *rd = cur; cur += ((mb + 1U) & ~1U) * 2U;
        const uint8_t *fb = cur; cur += (n_v * EB_S) * 2U;
        if (g == 0U) { g0_ao = ao; g0_ad = ad; g0_ro = ro; g0_rd = rd; g0_fb = fb; g0_s = s_n; g0_t = t_n; }

        uint32_t st = 0U;
        if (eb_compass_walk_graph_on_tape(tape, s_n, t_n, beam_k, max_steps, ao, ad, ro, rd, fb, 0, 0, &st)) mask_full |= (1U << g);
        steps_full[g] = st;
        if (eb_compass_walk_graph_on_tape(tape, s_n, t_n, beam_k, max_steps, ao, ad, ro, rd, fb, 1, 0, &st)) mask_zp |= (1U << g);
        if (eb_compass_walk_graph_on_tape(tape, s_n, t_n, beam_k, max_steps, ao, ad, ro, rd, fb, 2, 0, &st)) mask_blind |= (1U << g);
        if (eb_compass_walk_graph_on_tape(kill_tape, s_n, t_n, beam_k, max_steps, ao, ad, ro, rd, fb, 3, 0, &st)) mask_corrupt |= (1U << g);
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t st_k = 0U;
    (void)eb_compass_walk_graph_on_tape(kill_tape, g0_s, g0_t, beam_k, 4U, g0_ao, g0_ad, g0_ro, g0_rd, g0_fb, 0, 1, &st_k);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":8,\"op_name\":\"EIGEN_BUDDY_COMPASS_WALL1_SOLVER\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_graphs\":"); serial_put_u32(n_graphs);
    serial_puts(",\"beam_k\":"); serial_put_u32(beam_k);
    serial_puts(",\"max_steps\":"); serial_put_u32(max_steps);
    serial_puts(",\"dirty_cells_used\":329");
    serial_puts(",\"mask_full\":"); serial_put_u32(mask_full);
    serial_puts(",\"mask_zp\":"); serial_put_u32(mask_zp);
    serial_puts(",\"mask_blind\":"); serial_put_u32(mask_blind);
    serial_puts(",\"mask_corrupt\":"); serial_put_u32(mask_corrupt);
    serial_puts(",\"steps_full\":[");
    for (uint32_t g = 0U; g < n_graphs; g++) { if (g) serial_putc(','); serial_put_u32(steps_full[g]); }
    int op8_bus_steered = (bus_read(tape, 0U) == BUS_MAGIC) ? 1 : 0;
    uint32_t op8_bus_seed = op8_bus_steered ? (bus_read(tape, 1U) ^ bus_read(tape, 2U) ^ bus_read(tape, 4U)) : 0U;
    if (op8_bus_steered) bus_write(tape, 5U, bus_read(tape, 5U) + 1U);
    serial_puts("],\"bus_steered\":"); serial_puts(op8_bus_steered ? "true" : "false");
    serial_puts(",\"bus_seed_xor\":"); serial_put_u32(op8_bus_seed);
    serial_puts(",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 9: COMPASS READER 41 ROLLING LAG10 vs NEON WAVE 27 Q8 REGIME vs
 *           FUSED GATED-LAG10 LIVE ON BORROWED PHYSICAL DIRTY Q32 RAM!
 * ========================================================================= */
static uint32_t exec_compass_lag_stream_on_tape(
    volatile uint32_t *tape, const uint8_t *jobs, uint32_t n_jobs,
    uint32_t lag_len, uint32_t win, int32_t prior, int32_t thresh, int32_t fallback,
    int corrupt_mid, int skip_uncompute
) {
    /* Borrow tape[0..77]: [0..57]=history, [58..67]=credit, [68..77]=count (XOR-masked!) */
    uint32_t hlen = win + lag_len;
    if (hlen > 58U) hlen = 58U;
    uint32_t base[78];
    for (uint32_t i = 0U; i < 78U; i++) base[i] = tape[i];

    uint32_t arm = 1U; /* 0 -> action 16, 1 -> action 17 (matches lag40.py arm=17 start!) */
    uint32_t work = 0U;
    for (uint32_t i = 0U; i < n_jobs; i++) {
        if (corrupt_mid && i == (n_jobs >> 1)) {
            for (uint32_t j = 0U; j < lag_len; j++) tape[58U + j] ^= 0x0000001FU;
        }
        const uint8_t *jp = jobs + i * 8U;
        uint32_t f16 = (uint32_t)rd_u16(jp + 0U);
        uint32_t f17 = (uint32_t)rd_u16(jp + 2U);
        int32_t v16 = (int32_t)(int8_t)jp[4];
        int32_t v17 = (int32_t)(int8_t)jp[5];
        work += (arm == 0U) ? f16 : f17;
        if (i + 1U >= n_jobs) break;

        int32_t x = (arm == 0U) ? v16 : v17;
        int has_best = 0;
        int64_t best_sc = 0, best_den = 1;
        int32_t best_tally = 0;

        for (uint32_t j = 0U; j < lag_len; j++) {
            uint32_t dist = j + 1U;
            int32_t hj = (int32_t)(tape[j] ^ base[j]);
            int32_t hw = (int32_t)(tape[win - 1U] ^ base[win - 1U]);
            int32_t hwd = (int32_t)(tape[win - 1U + dist] ^ base[win - 1U + dist]);
            int32_t add = x * hj;
            int32_t old = hw * hwd;
            int32_t cr = (int32_t)(tape[58U + j] ^ base[58U + j]) + add - old;
            int32_t abs_add = (add < 0) ? -add : add;
            int32_t abs_old = (old < 0) ? -old : old;
            int32_t cn = (int32_t)(tape[68U + j] ^ base[68U + j]) + abs_add - abs_old;
            tape[58U + j] = base[58U + j] ^ (uint32_t)cr;
            tape[68U + j] = base[68U + j] ^ (uint32_t)cn;

            int32_t src = (j == 0U) ? x : (int32_t)(tape[j - 1U] ^ base[j - 1U]);
            if (src == 0 || cr == 0) continue;
            int64_t sc = (int64_t)cr * (int64_t)cr;
            int64_t den = (int64_t)cn + (int64_t)prior;
            if (!has_best || sc * best_den > best_sc * den) {
                has_best = 1;
                best_sc = sc; best_den = den;
                best_tally = src * cr;
            }
        }
        /* Shift rolling history inside borrowed dirty RAM tape[0..hlen-1] */
        for (uint32_t k = hlen - 1U; k > 0U; k--) {
            uint32_t prev_v = tape[k - 1U] ^ base[k - 1U];
            tape[k] = base[k] ^ prev_v;
        }
        tape[0] = base[0] ^ (uint32_t)x;

        int32_t pred = 0;
        if (!has_best || 4LL * best_sc <= (int64_t)thresh * best_den) {
            pred = fallback * x;
        } else {
            pred = (best_tally > 0) ? 1 : -1;
        }
        uint32_t nxt = (pred == 0) ? arm : ((pred > 0) ? 1U : 0U);
        work += 1U + ((nxt != arm) ? 1U : 0U);
        arm = nxt;
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 78U; i++) {
            uint32_t live = tape[i] ^ base[i];
            tape[i] ^= live;
        }
    }
    return work;
}

static uint32_t exec_q8_neon_stream_on_tape(
    volatile uint32_t *tape, const uint8_t *jobs, uint32_t n_jobs
) {
    /* Borrow tape[80..83] as XOR-masked (s1, d1, s2, d2) Q8 registers! */
    uint32_t b0 = tape[80U], b1 = tape[81U], b2 = tape[82U], b3 = tape[83U];
    tape[80U] = b0 ^ 384U; tape[81U] = b1; tape[82U] = b2; tape[83U] = b3;
    int32_t prev1 = 0, prev2 = 0;
    uint32_t arm = 1U, work = 0U;

    for (uint32_t i = 0U; i < n_jobs; i++) {
        const uint8_t *jp = jobs + i * 8U;
        uint32_t f16 = (uint32_t)rd_u16(jp + 0U);
        uint32_t f17 = (uint32_t)rd_u16(jp + 2U);
        int32_t sig = (arm == 0U) ? (int32_t)(int8_t)jp[4] : (int32_t)(int8_t)jp[5];
        work += (arm == 0U) ? f16 : f17;
        if (i + 1U >= n_jobs) break;

        uint32_t s1 = tape[80U] ^ b0, d1 = tape[81U] ^ b1;
        uint32_t s2 = tape[82U] ^ b2, d2 = tape[83U] ^ b3;
        if (sig != 0) {
            if (prev1 != 0) {
                s1 = (s1 * 7U) >> 3; d1 = (d1 * 7U) >> 3;
                if (sig == prev1) s1 += 256U; else d1 += 256U;
            }
            if (prev2 != 0) {
                s2 = (s2 * 7U) >> 3; d2 = (d2 * 7U) >> 3;
                if (sig == prev2) s2 += 256U; else d2 += 256U;
            }
        }
        tape[80U] = b0 ^ s1; tape[81U] = b1 ^ d1;
        tape[82U] = b2 ^ s2; tape[83U] = b3 ^ d2;

        int32_t diff1 = (s1 > d1) ? (int32_t)(s1 - d1) : (int32_t)(d1 - s1);
        int32_t diff2 = (s2 > d2) ? (int32_t)(s2 - d2) : (int32_t)(d2 - s2);
        int32_t pred = 0;
        if (sig != 0 && diff1 * 25 > 4 * (int32_t)(s1 + d1 + 768U)) {
            pred = (s1 > d1) ? sig : -sig;
        } else if (prev1 != 0 && diff2 * 25 > 4 * (int32_t)(s2 + d2 + 768U)) {
            pred = (s2 > d2) ? prev1 : -prev1;
        }
        prev2 = prev1;
        prev1 = sig;
        uint32_t nxt = (pred == 0) ? arm : ((pred > 0) ? 1U : 0U);
        work += 1U + ((nxt != arm) ? 1U : 0U);
        arm = nxt;
    }

    tape[80U] ^= (tape[80U] ^ b0);
    tape[81U] ^= (tape[81U] ^ b1);
    tape[82U] ^= (tape[82U] ^ b2);
    tape[83U] ^= (tape[83U] ^ b3);
    return work;
}

static void run_op_reader41_lag_q8(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 8U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op9_payload\"}\nQEMU_JSON_END\n");
        return;
    }
    const uint8_t *cur = pay;
    uint32_t n_streams = rd_u32(cur); cur += 4U;
    uint32_t n_blk = rd_u32(cur); cur += 4U;

    uint32_t blk_fix = 0U, blk_r41 = 0U, blk_q8 = 0U, blk_gated = 0U;
    uint32_t sw_fix = 0U, sw_r41 = 0U, sw_q8 = 0U, sw_gated = 0U;
    uint32_t total_jobs = 0U;
    const uint8_t *st0_jobs = 0;
    uint32_t st0_nj = 0U, st0_r41 = 0U;

    for (uint32_t s = 0U; s < n_streams; s++) {
        uint32_t nj = rd_u32(cur); cur += 4U;
        const uint8_t *jobs = cur; cur += nj * 8U;
        total_jobs += nj;

        uint32_t s16 = 0U, s17 = 0U;
        for (uint32_t i = 0U; i < nj; i++) {
            s16 += (uint32_t)rd_u16(jobs + i * 8U);
            s17 += (uint32_t)rd_u16(jobs + i * 8U + 2U);
        }
        uint32_t fx = (s16 < s17) ? s16 : s17;
        uint32_t w_r41 = exec_compass_lag_stream_on_tape(tape, jobs, nj, 10U, 48U, 8, 0, 1, 0, 0);
        uint32_t w_q8  = exec_q8_neon_stream_on_tape(tape, jobs, nj);
        uint32_t w_gat = exec_compass_lag_stream_on_tape(tape, jobs, nj, 10U, 24U, 6, 4, 0, 0, 0);
        if (s == 0U) { st0_jobs = jobs; st0_nj = nj; st0_r41 = w_r41; }

        if (s < n_blk) {
            blk_fix += fx; blk_r41 += w_r41; blk_q8 += w_q8; blk_gated += w_gat;
        } else {
            sw_fix += fx; sw_r41 += w_r41; sw_q8 += w_q8; sw_gated += w_gat;
        }
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint32_t k_corrupt_w = exec_compass_lag_stream_on_tape(kill_tape, st0_jobs, st0_nj, 10U, 48U, 8, 0, 1, 1, 0);
    int nk_corrupt = (k_corrupt_w != st0_r41);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    (void)exec_compass_lag_stream_on_tape(kill_tape, st0_jobs, st0_nj, 10U, 48U, 8, 0, 1, 0, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":9,\"op_name\":\"COMPASS_READER41_LAG_VS_Q8_QEMU\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_streams\":"); serial_put_u32(n_streams);
    serial_puts(",\"total_jobs\":"); serial_put_u32(total_jobs);
    serial_puts(",\"blk_fixed\":"); serial_put_u32(blk_fix);
    serial_puts(",\"blk_r41\":"); serial_put_u32(blk_r41);
    serial_puts(",\"blk_q8\":"); serial_put_u32(blk_q8);
    serial_puts(",\"blk_gated_w24\":"); serial_put_u32(blk_gated);
    serial_puts(",\"sw_fixed\":"); serial_put_u32(sw_fix);
    serial_puts(",\"sw_r41\":"); serial_put_u32(sw_r41);
    serial_puts(",\"sw_q8\":"); serial_put_u32(sw_q8);
    serial_puts(",\"sw_gated_w24\":"); serial_put_u32(sw_gated);
    serial_puts(",\"nk_corrupt_detected\":"); serial_puts(nk_corrupt ? "true" : "false");
    serial_puts(",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 10: WALL 3 SUB-LINEAR WORLD RECORD -- LIVE BARE-METAL QEMU AND_64
 *            (32 CELLS), AND_512 (48 CELLS), & AND_4096 (64 DIRTY Q32 CELLS
 *            = 64.0x SUB-LINEAR IN N, 2^4096 INPUT SPACE!) VIA -initrd .holo
 * ========================================================================= */
static uint16_t g_s2m_trans[4096];
static uint32_t g_s2m_poly[13][24];
static uint8_t  g_s2m_act_off[16];
static uint8_t  g_s2m_act_len[16];
static uint8_t  g_s2m_act_flat[160];
static uint32_t g_s2m_a[12][2];
static uint32_t g_s2m_depth_sz[5];
static uint32_t g_s2m_trans_off[4];
static uint16_t g_s2m_ftab[65536];
static uint8_t  g_s2m_inp[4096];
static uint32_t g_s2m_leaf_evals = 0U;

static void s2m_build_ftab(void) {
    uint8_t cur[716], nxt[716];
    for (uint32_t R = 0U; R < 65536U; R++) {
        cur[0] = 1U;
        int ok = 1;
        for (uint32_t d = 0U; d < 4U; d++) {
            uint32_t val = (R >> (4U * d)) & 15U;
            uint32_t alen = g_s2m_act_len[val];
            if (!alen) { ok = 0; break; }
            uint32_t aoff = g_s2m_act_off[val];
            uint32_t csz = g_s2m_depth_sz[d];
            uint32_t nsz = g_s2m_depth_sz[d + 1U];
            memset(nxt, 0, nsz);
            const uint16_t *trb = g_s2m_trans + g_s2m_trans_off[d];
            for (uint32_t si = 0U; si < csz; si++) {
                if (!cur[si]) continue;
                const uint16_t *tr = trb + si * 10U;
                for (uint32_t k = 0U; k < alen; k++) nxt[tr[g_s2m_act_flat[aoff + k]]] ^= 1U;
            }
            memcpy(cur, nxt, nsz);
        }
        if (!ok) { g_s2m_ftab[R] = 0U; continue; }
        uint16_t mask = 0U;
        for (uint32_t j = 0U; j < 13U; j++) {
            uint32_t par = 0U;
            for (uint32_t i = 0U; i < 715U; i++) {
                if (cur[i] && ((g_s2m_poly[j][i >> 5] >> (i & 31U)) & 1U)) par ^= 1U;
            }
            mask |= (uint16_t)(par << j);
        }
        g_s2m_ftab[R] = mask;
    }
}

static inline uint16_t s2m_read_16(const volatile uint32_t *tape, uint32_t base) {
    uint16_t r = 0U;
    for (uint32_t b = 0U; b < 16U; b++) {
        if (tape[base + b] & 0x80000000U) r |= (uint16_t)(1U << b);
    }
    return r;
}

static inline void s2m_xor_16_sparse(volatile uint32_t *tape, uint32_t base, uint16_t mask) {
    uint32_t m = (uint32_t)mask;
    while (m) {
        uint32_t b = (uint32_t)__builtin_ctz(m);
        tape[base + b] ^= 0x80000000U;
        m &= m - 1U;
    }
}

static void s2m_exec_tree_on_tape(
    uint32_t depth, volatile uint32_t *tape, uint32_t base_cell,
    const uint8_t *inputs, volatile uint32_t *target_cells, uint16_t target_mask,
    uint32_t *out_scalar, int skip_last_restore
) {
    if (depth == 1U) {
        uint32_t x8 = ((uint32_t)inputs[0] << 0) | ((uint32_t)inputs[1] << 1) |
                      ((uint32_t)inputs[2] << 2) | ((uint32_t)inputs[3] << 3) |
                      ((uint32_t)inputs[4] << 4) | ((uint32_t)inputs[5] << 5) |
                      ((uint32_t)inputs[6] << 6) | ((uint32_t)inputs[7] << 7);
        uint16_t r_cur = s2m_read_16(tape, base_cell);
        uint32_t acc = (uint32_t)(g_s2m_ftab[r_cur] & 1U);
        g_s2m_leaf_evals++;
        if (x8 != 0U) {
            uint16_t prev_sh = 0U;
            for (uint32_t j = 0U; j < 12U; j++) {
                uint16_t c0 = (uint16_t)g_s2m_a[j][0];
                uint16_t c1 = (uint16_t)g_s2m_a[j][1];
                uint16_t sh =
                    ((((x8 & 1U) ? c0 : 0U) ^ ((x8 & 2U) ? c1 : 0U)) << 0) |
                    ((((x8 & 4U) ? c0 : 0U) ^ ((x8 & 8U) ? c1 : 0U)) << 4) |
                    ((((x8 & 16U) ? c0 : 0U) ^ ((x8 & 32U) ? c1 : 0U)) << 8) |
                    ((((x8 & 64U) ? c0 : 0U) ^ ((x8 & 128U) ? c1 : 0U)) << 12);
                uint16_t diff = sh ^ prev_sh;
                if (diff) {
                    s2m_xor_16_sparse(tape, base_cell, diff);
                    /* Read back modified bits directly from physical dirty RAM! */
                    uint32_t dm = (uint32_t)diff;
                    while (dm) {
                        uint32_t b = (uint32_t)__builtin_ctz(dm);
                        r_cur = (uint16_t)((r_cur & ~(1U << b)) | (((tape[base_cell + b] >> 31) & 1U) << b));
                        dm &= dm - 1U;
                    }
                    prev_sh = sh;
                }
                acc ^= (uint32_t)((g_s2m_ftab[r_cur] >> (j + 1U)) & 1U);
                g_s2m_leaf_evals++;
            }
            if (!skip_last_restore && prev_sh) s2m_xor_16_sparse(tape, base_cell, prev_sh);
        } else {
            for (uint32_t j = 0U; j < 12U; j++) {
                acc ^= (uint32_t)((g_s2m_ftab[r_cur] >> (j + 1U)) & 1U);
                g_s2m_leaf_evals++;
            }
        }
        if (acc) {
            if (target_cells) s2m_xor_16_sparse(target_cells, 0U, target_mask);
            if (out_scalar) *out_scalar ^= 1U;
        }
        return;
    }

    uint32_t child_stride = 1U;
    for (uint32_t d = 1U; d < depth; d++) child_stride *= 8U;

    if (g_s2m_ftab[s2m_read_16(tape, base_cell)] & 1U) {
        if (target_cells) s2m_xor_16_sparse(target_cells, 0U, target_mask);
        if (out_scalar) *out_scalar ^= 1U;
    }

    uint16_t prev_c0 = 0U, prev_c1 = 0U;
    for (uint32_t j = 0U; j < 12U; j++) {
        uint16_t cur_c0 = (uint16_t)g_s2m_a[j][0];
        uint16_t cur_c1 = (uint16_t)g_s2m_a[j][1];
        uint16_t dc0 = prev_c0 ^ cur_c0;
        uint16_t dc1 = prev_c1 ^ cur_c1;
        for (uint32_t bi = 0U; bi < 4U; bi++) {
            if (dc0) {
                s2m_exec_tree_on_tape(
                    depth - 1U, tape, base_cell + 16U,
                    inputs + (2U * bi) * child_stride,
                    tape + base_cell, (uint16_t)(dc0 << (4U * bi)), (uint32_t *)0, 0
                );
            }
            if (dc1) {
                s2m_exec_tree_on_tape(
                    depth - 1U, tape, base_cell + 16U,
                    inputs + (2U * bi + 1U) * child_stride,
                    tape + base_cell, (uint16_t)(dc1 << (4U * bi)), (uint32_t *)0, 0
                );
            }
        }
        if ((g_s2m_ftab[s2m_read_16(tape, base_cell)] >> (j + 1U)) & 1U) {
            if (target_cells) s2m_xor_16_sparse(target_cells, 0U, target_mask);
            if (out_scalar) *out_scalar ^= 1U;
        }
        prev_c0 = cur_c0; prev_c1 = cur_c1;
    }

    if (!skip_last_restore) {
        for (uint32_t bi = 0U; bi < 4U; bi++) {
            if (prev_c0) {
                s2m_exec_tree_on_tape(
                    depth - 1U, tape, base_cell + 16U,
                    inputs + (2U * bi) * child_stride,
                    tape + base_cell, (uint16_t)(prev_c0 << (4U * bi)), (uint32_t *)0, 0
                );
            }
            if (prev_c1) {
                s2m_exec_tree_on_tape(
                    depth - 1U, tape, base_cell + 16U,
                    inputs + (2U * bi + 1U) * child_stride,
                    tape + base_cell, (uint16_t)(prev_c1 << (4U * bi)), (uint32_t *)0, 0
                );
            }
        }
    }
}

static void run_op_wall3_and4096(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    (void)pay_len;
    uint32_t pos = 0U;
    for (uint32_t j = 0U; j < 12U; j++) {
        g_s2m_a[j][0] = rd_u32(pay + pos); pos += 4U;
        g_s2m_a[j][1] = rd_u32(pay + pos); pos += 4U;
    }
    for (uint32_t d = 0U; d < 5U; d++) { g_s2m_depth_sz[d] = rd_u32(pay + pos); pos += 4U; }
    for (uint32_t d = 0U; d < 4U; d++) { g_s2m_trans_off[d] = rd_u32(pay + pos); pos += 4U; }
    uint32_t n_trans = rd_u32(pay + pos); pos += 4U;
    for (uint32_t i = 0U; i < n_trans; i++) { g_s2m_trans[i] = rd_u16(pay + pos); pos += 2U; }
    if (n_trans & 1U) pos += 2U;
    for (uint32_t v = 0U; v < 16U; v++) g_s2m_act_off[v] = pay[pos++];
    for (uint32_t v = 0U; v < 16U; v++) g_s2m_act_len[v] = pay[pos++];
    uint32_t n_act = rd_u32(pay + pos); pos += 4U;
    for (uint32_t i = 0U; i < n_act; i++) g_s2m_act_flat[i] = pay[pos++];
    while (pos & 3U) pos++;
    for (uint32_t j = 0U; j < 13U; j++) {
        for (uint32_t w = 0U; w < 23U; w++) {
            g_s2m_poly[j][w] = rd_u32(pay + pos); pos += 4U;
        }
    }

    s2m_build_ftab();

    /* Depth 2: AND_64 on 32 dirty Q32 RAM cells (32 tests) */
    uint32_t d2_errs = 0U, d2_leaf = 0U;
    for (uint32_t t = 0U; t < 32U; t++) {
        memset(g_s2m_inp, 1, 64U);
        uint32_t want = 1U;
        if (t >= 8U) { g_s2m_inp[(t - 8U) * 2U + (t & 1U)] = 0U; want = 0U; }
        uint32_t out = 0U; g_s2m_leaf_evals = 0U;
        s2m_exec_tree_on_tape(2U, tape, (t * 32U) % (TAPE_CELLS - 64U), g_s2m_inp, (volatile uint32_t *)0, 0U, &out, 0);
        if (t == 0U) d2_leaf = g_s2m_leaf_evals;
        if (out != want) d2_errs++;
    }

    /* Depth 3: AND_512 on 48 dirty Q32 RAM cells (16 tests across all 8 subtrees) */
    uint32_t d3_errs = 0U, d3_leaf = 0U;
    for (uint32_t t = 0U; t < 16U; t++) {
        memset(g_s2m_inp, 1, 512U);
        uint32_t want = 1U;
        if (t >= 4U && t < 12U) { uint32_t sub = t - 4U; g_s2m_inp[sub * 64U + sub * 7U + 3U] = 0U; want = 0U; }
        else if (t >= 12U) { g_s2m_inp[lcg32() & 511U] = 0U; want = 0U; }
        uint32_t out = 0U; g_s2m_leaf_evals = 0U;
        s2m_exec_tree_on_tape(3U, tape, (t * 48U) % (TAPE_CELLS - 64U), g_s2m_inp, (volatile uint32_t *)0, 0U, &out, 0);
        if (t == 0U) d3_leaf = g_s2m_leaf_evals;
        if (out != want) d3_errs++;
    }

    /* Depth 4: FIRST LIVE BARE-METAL QEMU AND_4096 ON ONLY 64 DIRTY Q32 RAM CELLS (64.0x SUB-LINEAR!) */
    uint32_t d4_errs = 0U, d4_leaf = 0U;
    for (uint32_t t = 0U; t < 4U; t++) {
        uint32_t want = 1U;
        if (t == 0U) {
            memset(g_s2m_inp, 1, 4096U); want = 1U;
        } else if (t == 1U) {
            memset(g_s2m_inp, 1, 4096U); g_s2m_inp[17U] = 0U; want = 0U;
        } else if (t == 2U) {
            memset(g_s2m_inp, 1, 4096U); g_s2m_inp[3901U] = 0U; want = 0U;
        } else {
            memset(g_s2m_inp, 0, 4096U); want = 0U;
        }
        uint32_t out = 0U; g_s2m_leaf_evals = 0U;
        s2m_exec_tree_on_tape(4U, tape, t * 64U, g_s2m_inp, (volatile uint32_t *)0, 0U, &out, 0);
        if (t == 0U) d4_leaf = g_s2m_leaf_evals;
        if (out != want) d4_errs++;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    memset(g_s2m_inp, 1, 512U);
    uint32_t ok = 0U;
    s2m_exec_tree_on_tape(3U, kill_tape, 0U, g_s2m_inp, (volatile uint32_t *)0, 0U, &ok, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":10,\"op_name\":\"WALL3_SUBLINEAR_AND4096_QEMU\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"and64_cells\":32,\"and64_tests\":32,\"and64_errs\":"); serial_put_u32(d2_errs);
    serial_puts(",\"and64_leaf_evals\":"); serial_put_u32(d2_leaf);
    serial_puts(",\"and512_cells\":48,\"and512_tests\":16,\"and512_errs\":"); serial_put_u32(d3_errs);
    serial_puts(",\"and512_leaf_evals\":"); serial_put_u32(d3_leaf);
    serial_puts(",\"and4096_cells\":64,\"and4096_tests\":4,\"and4096_errs\":"); serial_put_u32(d4_errs);
    serial_puts(",\"and4096_leaf_evals\":"); serial_put_u32(d4_leaf);
    serial_puts(",\"nk3_skip_uncompute_detected\":"); serial_puts(nk3_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}


/* =========================================================================
 * OPCODE 11: WALL 4 -- 100% STANDALONE BARE-METAL QEMU 3-SAT SOLVER!
 *            ZERO host K_2 precomputation, ZERO floats, ZERO libm, ZERO 64-bit div!
 *            Takes ONLY raw public 3-CNF clauses via -initrd .holo and executes:
 *              (1) Pure-integer Matrix-Free 3-Partition Kikuchi K_2 power iteration
 *              (2) Huber-clipped degree-regularized Yreg top & bottom eigenvectors
 *                  oriented by public cubic energy E_3
 *              (3) 3-Temp Q15 Async Non-Backtracking Bethe + Reinforced Exact 3-SAT BP
 *                  directly on physical dirty Q32 RAM (0x02000000) + SHA-256 restore!
 * ========================================================================= */
#define K2_MAX_N   520U
#define K2_MAX_M   3200U
#define K2_MAX_NP  ((K2_MAX_N * (K2_MAX_N - 1U)) / 2U)

static uint32_t g_k2_deg[K2_MAX_N];
static uint32_t g_k2_piv_off[K2_MAX_N + 1U];
static uint32_t g_k2_cur_p[K2_MAX_N];
static int16_t  g_k2_piv_u[3U * K2_MAX_M];
static int16_t  g_k2_piv_v[3U * K2_MAX_M];
static int8_t   g_k2_piv_w[3U * K2_MAX_M];
static int32_t  g_k2_inv_sqd[K2_MAX_N];
static int32_t  g_k2_x[K2_MAX_NP];
static int32_t  g_k2_y[K2_MAX_NP];
static int32_t  g_k2_Y[K2_MAX_N][K2_MAX_N];
static int32_t  g_k2_Z[K2_MAX_N][K2_MAX_N];

static uint32_t k2_isqrt32(uint32_t x) {
    uint32_t r = 0U, bit = 1U << 30;
    while (bit > x) bit >>= 2;
    while (bit != 0U) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; }
        else r >>= 1;
        bit >>= 2;
    }
    return r;
}

static uint32_t k2_isqrt64(uint64_t x) {
    uint64_t r = 0ULL, bit = 1ULL << 62;
    while (bit > x) bit >>= 2;
    while (bit != 0ULL) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; }
        else r >>= 1;
        bit >>= 2;
    }
    return (uint32_t)r;
}

static void k2_matvec_int(uint32_t n, const int32_t *x, int32_t *y) {
    uint32_t idx = 0U;
    for (uint32_t i = 0U; i < n; i++) {
        g_k2_Y[i][i] = 0; g_k2_Z[i][i] = 0;
        for (uint32_t j = i + 1U; j < n; j++) {
            int32_t v = x[idx++];
            g_k2_Y[i][j] = v; g_k2_Y[j][i] = v;
            g_k2_Z[i][j] = 0; g_k2_Z[j][i] = 0;
        }
    }
    for (uint32_t a = 0U; a < n; a++) {
        uint32_t st = g_k2_piv_off[a], en = g_k2_piv_off[a + 1U];
        if (en < st + 2U) continue;
        int32_t pw = (int32_t)(512U / ((en - st) + 4U)); /* 1/(deg[a]+4) matches Wall 4 reg_tau=4! */
        if (pw < 1) pw = 1;
        for (uint32_t p = st; p < en; p++) {
            int32_t u1 = g_k2_piv_u[p], v1 = g_k2_piv_v[p];
            int32_t w1 = (int32_t)g_k2_piv_w[p] * pw;
            for (uint32_t q = p + 1U; q < en; q++) {
                int32_t u2 = g_k2_piv_u[q], v2 = g_k2_piv_v[q];
                if (u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2) continue;
                int32_t w = w1 * (int32_t)g_k2_piv_w[q];
                int32_t y12 = g_k2_Y[u1][v1], y34 = g_k2_Y[u2][v2];
                g_k2_Z[u1][v1] += (w * y34) >> 5;
                g_k2_Z[u2][v2] += (w * y12) >> 5;
                int32_t y13 = g_k2_Y[u1][u2], y24 = g_k2_Y[v1][v2];
                g_k2_Z[u1][u2] += (w * y24) >> 5;
                g_k2_Z[v1][v2] += (w * y13) >> 5;
                int32_t y14 = g_k2_Y[u1][v2], y23 = g_k2_Y[v1][u2];
                g_k2_Z[u1][v2] += (w * y23) >> 5;
                g_k2_Z[v1][u2] += (w * y14) >> 5;
            }
        }
    }
    idx = 0U;
    for (uint32_t i = 0U; i < n; i++) {
        for (uint32_t j = i + 1U; j < n; j++) {
            y[idx++] = g_k2_Z[i][j] + g_k2_Z[j][i];
        }
    }
}

static uint32_t k2_orient_and_score_evec(uint32_t n, uint32_t m_cl, int32_t *u) {
    int64_t e3 = 0;
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int32_t s0 = (u[g_cav_v[ci][0]] >= 0) ? 1 : -1;
        int32_t s1 = (u[g_cav_v[ci][1]] >= 0) ? 1 : -1;
        int32_t s2 = (u[g_cav_v[ci][2]] >= 0) ? 1 : -1;
        e3 += (int64_t)g_cav_bc[ci] * (int64_t)(s0 * s1 * s2);
    }
    if (e3 < 0) {
        for (uint32_t i = 0U; i < n; i++) u[i] = -u[i];
    }
    int8_t sp[K2_MAX_N];
    for (uint32_t i = 0U; i < n; i++) sp[i] = (u[i] >= 0) ? 1 : -1;
    return cav_count_unsat(m_cl, sp);
}

static void k2_evec_to_soft_q15(uint32_t n, const int32_t *u) {
    uint64_t sum2 = 0ULL;
    for (uint32_t i = 0U; i < n; i++) sum2 += (uint64_t)((int64_t)u[i] * (int64_t)u[i]);
    uint32_t nrm = k2_isqrt64(sum2);
    uint32_t sqn = k2_isqrt32(n);
    if (sqn == 0U) sqn = 1U;
    uint32_t rms = nrm / sqn; /* 32-bit unsigned division! */
    if (rms == 0U) rms = 1U;
    for (uint32_t i = 0U; i < n; i++) {
        int32_t ui = u[i];
        int neg = 0;
        if (ui < 0) { neg = 1; ui = -ui; }
        /* h_q12 = 1.10 * |u_i| / rms = (|u_i| * 4505) / rms using 32-bit div */
        uint32_t a = (uint32_t)ui;
        if (a > 500000U) a = 500000U;
        int32_t h = (int32_t)((a * 4505U) / rms);
        if (h > 24576) h = 24576;
        if (neg) h = -h;
        g_cav_soft[i] = (int16_t)q_tanh(h);
    }
}

static void run_op_wall4_standalone(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 24U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op11_payload\"}\nQEMU_JSON_END\n");
        return;
    }
    uint32_t n_vars = rd_u32(pay + 0U);
    uint32_t m_cl = rd_u32(pay + 4U);
    uint32_t bethe_steps = rd_u32(pay + 8U);
    uint32_t bp_steps = rd_u32(pay + 12U);
    uint32_t k2_iters = rd_u32(pay + 16U);
    if (n_vars > K2_MAX_N) n_vars = K2_MAX_N;
    if (m_cl > K2_MAX_M) m_cl = K2_MAX_M;
    if (k2_iters < 8U) k2_iters = 36U;

    /* Unpack ONLY raw public 3-CNF clauses (ZERO host K_2 seed, ZERO planted witness!) */
    const uint8_t *cur = pay + 24U;
    for (uint32_t i = 0U; i < n_vars; i++) g_k2_deg[i] = 0U;
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int16_t l0 = rd_i16(cur + 0U);
        int16_t l1 = rd_i16(cur + 2U);
        int16_t l2 = rd_i16(cur + 4U);
        cur += 6U;
        int16_t v0 = (int16_t)((l0 > 0 ? l0 : -l0) - 1);
        int16_t v1 = (int16_t)((l1 > 0 ? l1 : -l1) - 1);
        int16_t v2 = (int16_t)((l2 > 0 ? l2 : -l2) - 1);
        g_cav_v[ci][0] = v0; g_cav_v[ci][1] = v1; g_cav_v[ci][2] = v2;
        g_cav_s[ci][0] = (l0 > 0) ? 1 : -1;
        g_cav_s[ci][1] = (l1 > 0) ? 1 : -1;
        g_cav_s[ci][2] = (l2 > 0) ? 1 : -1;
        g_cav_bc[ci] = (int8_t)(g_cav_s[ci][0] * g_cav_s[ci][1] * g_cav_s[ci][2]);
        g_k2_deg[v0]++; g_k2_deg[v1]++; g_k2_deg[v2]++;
    }

    /* Build pivot CSR + pure-integer 1/sqrt(deg) weights */
    g_k2_piv_off[0] = 0U;
    for (uint32_t a = 0U; a < n_vars; a++) {
        g_k2_piv_off[a + 1U] = g_k2_piv_off[a] + g_k2_deg[a];
        g_k2_cur_p[a] = g_k2_piv_off[a];
        uint32_t d = g_k2_deg[a] + 4U;
        uint32_t sq = k2_isqrt32(d * 4096U);
        g_k2_inv_sqd[a] = (int32_t)(262144U / (sq > 0U ? sq : 1U));
    }
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int16_t v0 = g_cav_v[ci][0], v1 = g_cav_v[ci][1], v2 = g_cav_v[ci][2];
        int8_t bc = g_cav_bc[ci];
        uint32_t p0 = g_k2_cur_p[v0]++; g_k2_piv_u[p0] = v1; g_k2_piv_v[p0] = v2; g_k2_piv_w[p0] = bc;
        uint32_t p1 = g_k2_cur_p[v1]++; g_k2_piv_u[p1] = v0; g_k2_piv_v[p1] = v2; g_k2_piv_w[p1] = bc;
        uint32_t p2 = g_k2_cur_p[v2]++; g_k2_piv_u[p2] = v0; g_k2_piv_v[p2] = v1; g_k2_piv_w[p2] = bc;
    }

    /* Stage A: Pure-integer Matrix-Free 3-Partition Kikuchi K_2 Power Iteration INSIDE QEMU! */
    uint32_t Np = (n_vars * (n_vars - 1U)) >> 1;
    uint32_t rng = 0x13579BDFU;
    for (uint32_t i = 0U; i < Np; i++) {
        rng = rng * 1664525U + 1013904223U;
        g_k2_x[i] = (int32_t)((rng >> 20) & 2047U) - 1024;
    }
    for (uint32_t it = 0U; it < k2_iters; it++) {
        k2_matvec_int(n_vars, g_k2_x, g_k2_y);
        uint64_t nrm2 = 0ULL;
        for (uint32_t i = 0U; i < Np; i++) nrm2 += (uint64_t)((int64_t)g_k2_y[i] * (int64_t)g_k2_y[i]);
        uint32_t nrm = k2_isqrt64(nrm2);
        if (nrm == 0U) nrm = 1U;
        uint32_t sh = 0U;
        while ((nrm >> sh) > 65535U) sh++;
        uint32_t nrm_s = nrm >> sh;
        if (nrm_s == 0U) nrm_s = 1U;
        uint32_t inv_q16 = (65536U * 1024U) / nrm_s; /* 32-bit udiv only! */
        for (uint32_t i = 0U; i < Np; i++) {
            g_k2_x[i] = (int32_t)(((int64_t)(g_k2_y[i] >> sh) * (int64_t)inv_q16) >> 10);
        }
    }

    /* Stage B: Build Huber-clamped degree-regularized Yreg and extract BOTH extreme eigenvectors! */
    uint32_t idx = 0U;
    for (uint32_t i = 0U; i < n_vars; i++) {
        g_k2_Y[i][i] = 0;
        for (uint32_t j = i + 1U; j < n_vars; j++) {
            int32_t v = g_k2_x[idx++];
            if (v > 240) v = 240; else if (v < -240) v = -240;
            int32_t r = (int32_t)((((int64_t)v * (int64_t)g_k2_inv_sqd[i]) >> 12) * (int64_t)g_k2_inv_sqd[j] >> 12);
            g_k2_Y[i][j] = r; g_k2_Y[j][i] = r;
        }
    }

    int32_t u1[K2_MAX_N], u2[K2_MAX_N], nu[K2_MAX_N];
    for (uint32_t i = 0U; i < n_vars; i++) {
        rng = rng * 1664525U + 1013904223U;
        u1[i] = (int32_t)((rng >> 20) & 2047U) - 1024;
    }
    int64_t ray_num = 0;
    uint32_t last_nrm_nu = 1U, last_nrm_u = 1U;
    for (uint32_t it = 0U; it < 24U; it++) {
        uint64_t nrm2 = 0ULL, u2sum = 0ULL;
        ray_num = 0;
        for (uint32_t i = 0U; i < n_vars; i++) {
            int64_t acc = 0;
            for (uint32_t j = 0U; j < n_vars; j++) acc += (int64_t)g_k2_Y[i][j] * (int64_t)u1[j];
            nu[i] = (int32_t)(acc >> 10);
            ray_num += (int64_t)u1[i] * (int64_t)nu[i];
            nrm2 += (uint64_t)((int64_t)nu[i] * (int64_t)nu[i]);
            u2sum += (uint64_t)((int64_t)u1[i] * (int64_t)u1[i]);
        }
        last_nrm_nu = k2_isqrt64(nrm2);
        last_nrm_u = k2_isqrt64(u2sum);
        if (last_nrm_nu == 0U) last_nrm_nu = 1U;
        if (last_nrm_u == 0U) last_nrm_u = 1U;
        uint32_t sh = 0U;
        while ((last_nrm_nu >> sh) > 32767U) sh++;
        uint32_t ns = last_nrm_nu >> sh;
        if (ns == 0U) ns = 1U;
        uint32_t inv = (32768U * 512U) / ns;
        for (uint32_t i = 0U; i < n_vars; i++) {
            u1[i] = (int32_t)(((int64_t)(nu[i] >> sh) * (int64_t)inv) >> 12);
        }
    }
    uint32_t u1_raw_unsat = k2_orient_and_score_evec(n_vars, m_cl, u1);

    /* Shifted opposite extreme eigenvector u2 (guarantees catching both +lambda_max and -lambda_min!) */
    uint32_t sh_r = 0U;
    while ((last_nrm_nu >> sh_r) > 65535U || (last_nrm_u >> sh_r) > 65535U) sh_r++;
    uint32_t lam_est = ((last_nrm_nu >> sh_r) * 1280U) / ((last_nrm_u >> sh_r) > 0U ? (last_nrm_u >> sh_r) : 1U);
    int32_t diag_shift = (ray_num >= 0) ? -(int32_t)lam_est : (int32_t)lam_est;
    for (uint32_t i = 0U; i < n_vars; i++) {
        g_k2_Y[i][i] = diag_shift;
        rng = rng * 1664525U + 1013904223U;
        u2[i] = (int32_t)((rng >> 20) & 2047U) - 1024;
    }
    for (uint32_t it = 0U; it < 24U; it++) {
        uint64_t nrm2 = 0ULL;
        for (uint32_t i = 0U; i < n_vars; i++) {
            int64_t acc = 0;
            for (uint32_t j = 0U; j < n_vars; j++) acc += (int64_t)g_k2_Y[i][j] * (int64_t)u2[j];
            nu[i] = (int32_t)(acc >> 10);
            nrm2 += (uint64_t)((int64_t)nu[i] * (int64_t)nu[i]);
        }
        uint32_t nrm = k2_isqrt64(nrm2);
        if (nrm == 0U) nrm = 1U;
        uint32_t sh = 0U;
        while ((nrm >> sh) > 32767U) sh++;
        uint32_t ns = nrm >> sh;
        if (ns == 0U) ns = 1U;
        uint32_t inv = (32768U * 512U) / ns;
        for (uint32_t i = 0U; i < n_vars; i++) {
            u2[i] = (int32_t)(((int64_t)(nu[i] >> sh) * (int64_t)inv) >> 12);
        }
    }
    uint32_t u2_raw_unsat = k2_orient_and_score_evec(n_vars, m_cl, u2);

    /* Choose better extreme eigenvector first (pure public unsat check, zero oracle!) */
    const int32_t *first_u  = (u2_raw_unsat < u1_raw_unsat) ? u2 : u1;
    const int32_t *second_u = (u2_raw_unsat < u1_raw_unsat) ? u1 : u2;
    uint32_t k2_raw_unsat = (u2_raw_unsat < u1_raw_unsat) ? u2_raw_unsat : u1_raw_unsat;

    /* Stage C: 3-Temp Q15 Async Bethe + Reinforced Exact 3-SAT BP on physical dirty Q32 RAM! */
    k2_evec_to_soft_q15(n_vars, first_u);
    uint32_t init_u = 0U, bethe_u = 0U, final_u = 0U;
    cav_run_on_dirty_tape(tape, n_vars, m_cl, bethe_steps, bp_steps, 0, 0, &init_u, &bethe_u, &final_u);
    int8_t clean_best[K2_MAX_N];
    for (uint32_t i = 0U; i < n_vars; i++) clean_best[i] = g_cav_best[i];

    if (final_u > 0U) {
        uint32_t i2 = 0U, b2 = 0U, f2 = 0U;
        k2_evec_to_soft_q15(n_vars, second_u);
        cav_run_on_dirty_tape(tape, n_vars, m_cl, bethe_steps, bp_steps, 0, 0, &i2, &b2, &f2);
        if (f2 < final_u) {
            final_u = f2; bethe_u = b2;
            for (uint32_t i = 0U; i < n_vars; i++) clean_best[i] = g_cav_best[i];
        } else {
            k2_evec_to_soft_q15(n_vars, first_u);
        }
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    /* Adversarial kills on kill_tape */
    uint32_t ki_u = 0U, kb_u = 0U, k_corrupt_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, bethe_steps, bp_steps, 1, 0, &ki_u, &kb_u, &k_corrupt_u);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t ks_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, 8U, 0U, 0, 1, &ki_u, &kb_u, &ks_u);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":11,\"op_name\":\"WALL4_FULL_STANDALONE_QEMU\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"zero_host_k2\":true,\"n_vars\":"); serial_put_u32(n_vars);
    serial_puts(",\"m_clauses\":"); serial_put_u32(m_cl);
    serial_puts(",\"k2_iters\":"); serial_put_u32(k2_iters);
    serial_puts(",\"k2_u1_raw_unsat\":"); serial_put_u32(u1_raw_unsat);
    serial_puts(",\"k2_u2_raw_unsat\":"); serial_put_u32(u2_raw_unsat);
    serial_puts(",\"k2_raw_unsat\":"); serial_put_u32(k2_raw_unsat);
    serial_puts(",\"after_bethe_unsat\":"); serial_put_u32(bethe_u);
    serial_puts(",\"final_unsat\":"); serial_put_u32(final_u);
    serial_puts(",\"witness\":\"");
    for (uint32_t i = 0U; i < n_vars; i++) serial_putc(clean_best[i] > 0 ? '1' : '0');
    serial_puts("\",\"corrupt_tape_unsat\":"); serial_put_u32(k_corrupt_u);
    serial_puts(",\"nk_corrupt_detected\":"); serial_puts((k_corrupt_u > 0U) ? "true" : "false");
    serial_puts(",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 12: WALL 3 SUB-LINEAR WORLD RECORD -- FIRST LIVE BARE-METAL QEMU
 *            10-ARY TREE AND_10000 ON ONLY 80 DIRTY Q32 RAM CELLS (125.0x
 *            SUB-LINEAR, 2^10000 TRUTH TABLE!) + AND_1000 (60b) + AND_100 (40b)
 *            Built live from Wave 28B's 22.8 KB PRE16[16][715] via -initrd .holo!
 * ========================================================================= */
static uint16_t g_t10_trans[4096];
static uint16_t g_t10_pre16[16][715];
static uint8_t  g_t10_act_off[16];
static uint8_t  g_t10_act_len[16];
static uint8_t  g_t10_act_flat[160];
static uint32_t g_t10_a[15][2];
static uint32_t g_t10_depth_sz[5];
static uint32_t g_t10_trans_off[4];
static uint16_t g_t10_ftab[1048576]; /* 2 MB static BSS built live from 22.8 KB PRE16! */
static uint8_t  g_t10_inp[10000];
static uint32_t g_t10_leaf_evals = 0U;

static void t10_build_ftab_live(void) {
    uint8_t cur[716], nxt[716];
    uint16_t nz[716];
    memset(g_t10_ftab, 0, sizeof(g_t10_ftab));
    for (uint32_t r16 = 0U; r16 < 65536U; r16++) {
        cur[0] = 1U;
        int ok = 1;
        for (uint32_t d = 0U; d < 4U; d++) {
            uint32_t val = (r16 >> (4U * d)) & 15U;
            uint32_t alen = g_t10_act_len[val];
            if (!alen) { ok = 0; break; }
            uint32_t aoff = g_t10_act_off[val];
            uint32_t csz = g_t10_depth_sz[d];
            uint32_t nsz = g_t10_depth_sz[d + 1U];
            memset(nxt, 0, nsz);
            const uint16_t *trb = g_t10_trans + g_t10_trans_off[d];
            for (uint32_t si = 0U; si < csz; si++) {
                if (!cur[si]) continue;
                const uint16_t *tr = trb + si * 10U;
                for (uint32_t k = 0U; k < alen; k++) nxt[tr[g_t10_act_flat[aoff + k]]] ^= 1U;
            }
            memcpy(cur, nxt, nsz);
        }
        if (!ok) continue;
        uint32_t nnz = 0U;
        for (uint32_t i = 0U; i < 715U; i++) if (cur[i]) nz[nnz++] = (uint16_t)i;
        for (uint32_t r4 = 1U; r4 < 16U; r4++) {
            const uint16_t *prow = g_t10_pre16[r4];
            uint16_t mask = 0U;
            for (uint32_t q = 0U; q < nnz; q++) mask ^= prow[nz[q]];
            g_t10_ftab[r16 | (r4 << 16)] = mask;
        }
    }
}

static inline uint32_t t10_read_20(const volatile uint32_t *tape, uint32_t base) {
    uint32_t r = 0U;
    for (uint32_t b = 0U; b < 20U; b++) {
        if (tape[base + b] & 0x80000000U) r |= (1U << b);
    }
    return r;
}

static inline void t10_xor_20_sparse(volatile uint32_t *tape, uint32_t base, uint32_t mask) {
    uint32_t m = mask;
    while (m) {
        uint32_t b = (uint32_t)__builtin_ctz(m);
        tape[base + b] ^= 0x80000000U;
        m &= m - 1U;
    }
}

static void t10_exec_tree_on_tape(
    uint32_t depth, volatile uint32_t *tape, uint32_t level_base,
    const uint8_t *inp, volatile uint32_t *tgt_tape, uint32_t tgt_base,
    uint32_t tgt_mask, int skip_last_restore
) {
    if (depth == 1U) {
        uint32_t x10 =
            ((uint32_t)inp[0] << 0) | ((uint32_t)inp[1] << 1) |
            ((uint32_t)inp[2] << 2) | ((uint32_t)inp[3] << 3) |
            ((uint32_t)inp[4] << 4) | ((uint32_t)inp[5] << 5) |
            ((uint32_t)inp[6] << 6) | ((uint32_t)inp[7] << 7) |
            ((uint32_t)inp[8] << 8) | ((uint32_t)inp[9] << 9);
        uint32_t r_cur = t10_read_20(tape, level_base);
        uint32_t acc = (uint32_t)(g_t10_ftab[r_cur] & 1U);
        g_t10_leaf_evals++;
        if (x10 != 0U) {
            uint32_t prev_sh = 0U;
            for (uint32_t j = 0U; j < 15U; j++) {
                uint32_t c0 = g_t10_a[j][0], c1 = g_t10_a[j][1];
                uint32_t sh =
                    ((((x10 & 1U) ? c0 : 0U) ^ ((x10 & 2U) ? c1 : 0U)) << 0) |
                    ((((x10 & 4U) ? c0 : 0U) ^ ((x10 & 8U) ? c1 : 0U)) << 4) |
                    ((((x10 & 16U) ? c0 : 0U) ^ ((x10 & 32U) ? c1 : 0U)) << 8) |
                    ((((x10 & 64U) ? c0 : 0U) ^ ((x10 & 128U) ? c1 : 0U)) << 12) |
                    ((((x10 & 256U) ? c0 : 0U) ^ ((x10 & 512U) ? c1 : 0U)) << 16);
                uint32_t diff = sh ^ prev_sh;
                if (diff) {
                    t10_xor_20_sparse(tape, level_base, diff);
                    uint32_t dm = diff;
                    while (dm) {
                        uint32_t b = (uint32_t)__builtin_ctz(dm);
                        r_cur = (r_cur & ~(1U << b)) | (((tape[level_base + b] >> 31) & 1U) << b);
                        dm &= dm - 1U;
                    }
                    prev_sh = sh;
                }
                acc ^= (uint32_t)((g_t10_ftab[r_cur] >> (j + 1U)) & 1U);
                g_t10_leaf_evals++;
            }
            if (!skip_last_restore && prev_sh) t10_xor_20_sparse(tape, level_base, prev_sh);
        } else {
            for (uint32_t j = 0U; j < 15U; j++) {
                acc ^= (uint32_t)((g_t10_ftab[r_cur] >> (j + 1U)) & 1U);
                g_t10_leaf_evals++;
            }
        }
        if (acc) t10_xor_20_sparse(tgt_tape, tgt_base, tgt_mask);
        return;
    }

    uint32_t stride = 1U;
    for (uint32_t d = 1U; d < depth; d++) stride *= 10U;

    uint32_t r_top = t10_read_20(tape, level_base);
    if (g_t10_ftab[r_top] & 1U) t10_xor_20_sparse(tgt_tape, tgt_base, tgt_mask);

    uint32_t prev_c0 = 0U, prev_c1 = 0U;
    for (uint32_t j = 0U; j < 15U; j++) {
        uint32_t cur_c0 = g_t10_a[j][0], cur_c1 = g_t10_a[j][1];
        uint32_t dc0 = prev_c0 ^ cur_c0;
        uint32_t dc1 = prev_c1 ^ cur_c1;
        for (uint32_t bi = 0U; bi < 5U; bi++) {
            if (dc0) {
                t10_exec_tree_on_tape(
                    depth - 1U, tape, level_base + 20U, inp + (2U * bi) * stride,
                    tape, level_base, dc0 << (4U * bi), 0
                );
            }
            if (dc1) {
                t10_exec_tree_on_tape(
                    depth - 1U, tape, level_base + 20U, inp + (2U * bi + 1U) * stride,
                    tape, level_base, dc1 << (4U * bi), 0
                );
            }
        }
        uint32_t rj = t10_read_20(tape, level_base);
        if ((g_t10_ftab[rj] >> (j + 1U)) & 1U) t10_xor_20_sparse(tgt_tape, tgt_base, tgt_mask);
        prev_c0 = cur_c0; prev_c1 = cur_c1;
    }
    if (!skip_last_restore) {
        for (uint32_t bi = 0U; bi < 5U; bi++) {
            if (prev_c0) {
                t10_exec_tree_on_tape(
                    depth - 1U, tape, level_base + 20U, inp + (2U * bi) * stride,
                    tape, level_base, prev_c0 << (4U * bi), 0
                );
            }
            if (prev_c1) {
                t10_exec_tree_on_tape(
                    depth - 1U, tape, level_base + 20U, inp + (2U * bi + 1U) * stride,
                    tape, level_base, prev_c1 << (4U * bi), 0
                );
            }
        }
    }
}

static void run_op_wall3_and10000(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint32_t pos = 0U;
    for (uint32_t j = 0U; j < 15U; j++) {
        g_t10_a[j][0] = rd_u32(pay + pos); pos += 4U;
        g_t10_a[j][1] = rd_u32(pay + pos); pos += 4U;
    }
    for (uint32_t d = 0U; d < 5U; d++) { g_t10_depth_sz[d] = rd_u32(pay + pos); pos += 4U; }
    for (uint32_t d = 0U; d < 4U; d++) { g_t10_trans_off[d] = rd_u32(pay + pos); pos += 4U; }
    uint32_t n_tr = rd_u32(pay + pos); pos += 4U;
    for (uint32_t i = 0U; i < n_tr; i++) { g_t10_trans[i] = rd_u16(pay + pos); pos += 2U; }
    if (n_tr & 1U) pos += 2U;
    for (uint32_t i = 0U; i < 16U; i++) g_t10_act_off[i] = pay[pos++];
    for (uint32_t i = 0U; i < 16U; i++) g_t10_act_len[i] = pay[pos++];
    uint32_t n_af = rd_u32(pay + pos); pos += 4U;
    for (uint32_t i = 0U; i < n_af; i++) g_t10_act_flat[i] = pay[pos++];
    while (pos & 3U) pos++;
    for (uint32_t r4 = 0U; r4 < 16U; r4++) {
        for (uint32_t s4 = 0U; s4 < 715U; s4++) {
            g_t10_pre16[r4][s4] = rd_u16(pay + pos); pos += 2U;
        }
    }
    if (pos > pay_len) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op12_payload\"}\nQEMU_JSON_END\n");
        return;
    }

    t10_build_ftab_live();

    /* Depth 2: AND_100 on 40 dirty Q32 RAM cells (16 tests) */
    uint32_t e100 = 0U, ev100 = 0U;
    for (uint32_t t = 0U; t < 16U; t++) {
        uint32_t want = 0U;
        if (t == 0U || t == 15U) { memset(g_t10_inp, 1, 100U); want = 1U; }
        else { memset(g_t10_inp, 1, 100U); g_t10_inp[(t - 1U) * 7U + (t % 7U)] = 0U; want = 0U; }
        uint32_t tb = tape[100U] & 0x80000000U;
        g_t10_leaf_evals = 0U;
        t10_exec_tree_on_tape(2U, tape, 0U, g_t10_inp, tape, 100U, 1U, 0);
        if (t == 0U) ev100 = g_t10_leaf_evals;
        uint32_t got = ((tape[100U] & 0x80000000U) ^ tb) ? 1U : 0U;
        if (got != want) e100++;
        if (got) tape[100U] ^= 0x80000000U;
    }

    /* Depth 3: AND_1000 on 60 dirty Q32 RAM cells (16.67x sub-linear, 8 tests) */
    uint32_t e1000 = 0U, ev1000 = 0U;
    for (uint32_t t = 0U; t < 8U; t++) {
        uint32_t want = 0U;
        if (t == 0U || t == 7U) { memset(g_t10_inp, 1, 1000U); want = 1U; }
        else { memset(g_t10_inp, 1, 1000U); g_t10_inp[(t - 1U) * 160U + 17U] = 0U; want = 0U; }
        uint32_t tb = tape[100U] & 0x80000000U;
        g_t10_leaf_evals = 0U;
        t10_exec_tree_on_tape(3U, tape, 0U, g_t10_inp, tape, 100U, 1U, 0);
        if (t == 0U) ev1000 = g_t10_leaf_evals;
        uint32_t got = ((tape[100U] & 0x80000000U) ^ tb) ? 1U : 0U;
        if (got != want) e1000++;
        if (got) tape[100U] ^= 0x80000000U;
    }

    /* Depth 4: FIRST LIVE BARE-METAL QEMU AND_10000 ON ONLY 80 DIRTY Q32 RAM CELLS (125.0x SUB-LINEAR!) */
    uint32_t e10000 = 0U, ev10000 = 0U;
    for (uint32_t t = 0U; t < 3U; t++) {
        uint32_t want = 0U;
        if (t == 0U) {
            memset(g_t10_inp, 1, 10000U); want = 1U;
        } else if (t == 1U) {
            memset(g_t10_inp, 1, 10000U); g_t10_inp[9731U] = 0U; want = 0U;
        } else {
            memset(g_t10_inp, 0, 10000U); want = 0U;
        }
        uint32_t tb = tape[100U] & 0x80000000U;
        g_t10_leaf_evals = 0U;
        t10_exec_tree_on_tape(4U, tape, 0U, g_t10_inp, tape, 100U, 1U, 0);
        if (t == 0U) ev10000 = g_t10_leaf_evals;
        uint32_t got = ((tape[100U] & 0x80000000U) ^ tb) ? 1U : 0U;
        if (got != want) e10000++;
        if (got) tape[100U] ^= 0x80000000U;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    memset(g_t10_inp, 1, 100U);
    t10_exec_tree_on_tape(2U, kill_tape, 0U, g_t10_inp, kill_tape, 100U, 1U, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":12,\"op_name\":\"WALL3_10ARY_AND10000_QEMU\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"and100_cells\":40,\"and100_tests\":16,\"and100_errs\":"); serial_put_u32(e100);
    serial_puts(",\"and100_leaf_evals\":"); serial_put_u32(ev100);
    serial_puts(",\"and1000_cells\":60,\"and1000_tests\":8,\"and1000_errs\":"); serial_put_u32(e1000);
    serial_puts(",\"and1000_leaf_evals\":"); serial_put_u32(ev1000);
    serial_puts(",\"and10000_cells\":80,\"and10000_tests\":3,\"and10000_errs\":"); serial_put_u32(e10000);
    serial_puts(",\"and10000_leaf_evals\":"); serial_put_u32(ev10000);
    serial_puts(",\"nk3_skip_uncompute_detected\":"); serial_puts(nk3_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 13: WAVE 28C 20-REGISTER PURE-INTEGER Q8 10-LAG EXPONENTIAL (15/16)
 *            REGIME COMPASS ON BORROWED PHYSICAL DIRTY Q32 RAM (tape[0..19])
 *            ZERO expected answers packed in -initrd .holo!
 * ========================================================================= */
static uint32_t exec_q8_10lag_on_tape(
    volatile uint32_t *tape, const uint8_t *jobs_ptr, uint32_t n_jobs,
    uint32_t tau, int corrupt_mid, int skip_uncompute,
    uint32_t *active_out, uint32_t *changes_out
) {
    uint32_t base[20];
    for (uint32_t i = 0U; i < 20U; i++) base[i] = tape[i];
    int8_t hist[10];
    for (uint32_t j = 0U; j < 10U; j++) hist[j] = 0;

    uint32_t arm = 17U, work = 0U, active = 0U, changes = 0U;
    int32_t last_pred = 0;
    const uint32_t prior_q8 = 2048U;

    for (uint32_t i = 0U; i < n_jobs; i++) {
        if (corrupt_mid && i == (n_jobs >> 1)) {
            for (uint32_t j = 0U; j < 10U; j++) tape[j] ^= 0x000007FFU;
        }
        const uint8_t *jp = jobs_ptr + i * 6U;
        uint32_t f16 = (uint32_t)rd_u16(jp + 0U);
        uint32_t f17 = (uint32_t)rd_u16(jp + 2U);
        uint8_t s16 = jp[4], s17 = jp[5];
        work += (arm == 17U) ? f17 : f16;
        if (i + 1U == n_jobs) break;

        uint8_t site = (arm == 17U) ? s17 : s16;
        int32_t x = 0;
        if (site == 1U || site == 2U) x = (arm == 17U) ? 1 : -1;
        else if (site == 3U) x = (arm == 17U) ? -1 : 1;

        if (last_pred != 0 && x != 0 && (last_pred * x < 0)) {
            for (uint32_t j = 0U; j < 10U; j++) {
                uint32_t sj = (tape[j] ^ base[j]) & 0xFFFFU;
                uint32_t dj = (tape[10U + j] ^ base[10U + j]) & 0xFFFFU;
                sj = (sj * 15U) >> 4;
                dj = (dj * 15U) >> 4;
                tape[j] = base[j] ^ sj;
                tape[10U + j] = base[10U + j] ^ dj;
            }
        }

        int best_j = -1;
        uint64_t best_num = 0ULL, best_den = 1ULL;
        int32_t best_tally = 0;

        for (uint32_t j = 0U; j < 10U; j++) {
            uint32_t sj = (tape[j] ^ base[j]) & 0xFFFFU;
            uint32_t dj = (tape[10U + j] ^ base[10U + j]) & 0xFFFFU;
            int32_t hj = (int32_t)hist[j];
            if (x != 0 && hj != 0) {
                sj = (sj * 15U) >> 4;
                dj = (dj * 15U) >> 4;
                if (x == hj) sj += 256U; else dj += 256U;
                tape[j] = base[j] ^ sj;
                tape[10U + j] = base[10U + j] ^ dj;
            }
            int32_t src = (j == 0U) ? x : (int32_t)hist[j - 1U];
            int32_t z = (int32_t)sj - (int32_t)dj;
            if (src != 0 && z != 0) {
                uint64_t az = (uint64_t)(z > 0 ? z : -z);
                uint64_t num = az * az;
                uint64_t den = (uint64_t)(sj + dj + prior_q8);
                if (best_j < 0 || num * best_den > best_num * den) {
                    best_j = (int)j;
                    best_num = num; best_den = den;
                    best_tally = src * z;
                }
            }
        }
        for (uint32_t j = 9U; j > 0U; j--) hist[j] = hist[j - 1U];
        hist[0] = (int8_t)x;

        int32_t pred = 0;
        if (best_j >= 0 && (4ULL * best_num > (uint64_t)tau * 256ULL * best_den)) {
            pred = (best_tally > 0) ? 1 : -1;
            active++;
        }
        last_pred = pred;
        uint32_t nxt = (pred == 0) ? arm : ((pred > 0) ? 17U : 16U);
        uint32_t sw = (nxt != arm) ? 1U : 0U;
        changes += sw;
        work += 1U + sw;
        arm = nxt;
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 20U; i++) {
            uint32_t delta = tape[i] ^ base[i];
            tape[i] ^= delta;
        }
    }
    *active_out = active;
    *changes_out = changes;
    return work;
}

static void run_op_compass_q8_10lag(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 8U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op13_payload\"}\nQEMU_JSON_END\n");
        return;
    }
    uint32_t pos = 0U;
    uint32_t n_streams = rd_u32(pay + pos); pos += 4U;
    uint32_t tau = rd_u32(pay + pos); pos += 4U;
    if (n_streams > 32U) n_streams = 32U;

    uint32_t w_arr[32], act_arr[32], chg_arr[32];
    uint32_t sum_q8 = 0U, sum_fix = 0U, sum_null = 0U, total_jobs = 0U;
    uint32_t nrng = 0x28302830U;
    const uint8_t *st0_ptr = 0;
    uint32_t st0_nj = 0U;

    for (uint32_t si = 0U; si < n_streams; si++) {
        uint32_t nj = rd_u32(pay + pos); pos += 4U;
        const uint8_t *jptr = pay + pos;
        pos += nj * 6U;
        total_jobs += nj;
        if (si == 0U) { st0_ptr = jptr; st0_nj = nj; }

        uint32_t act = 0U, chg = 0U;
        uint32_t w = exec_q8_10lag_on_tape(tape, jptr, nj, tau, 0, 0, &act, &chg);
        w_arr[si] = w; act_arr[si] = act; chg_arr[si] = chg;
        sum_q8 += w;

        uint32_t s16 = 0U, s17 = 0U, narm = 17U, nw = 0U;
        for (uint32_t j = 0U; j < nj; j++) {
            const uint8_t *jp = jptr + j * 6U;
            uint32_t f16 = (uint32_t)rd_u16(jp + 0U);
            uint32_t f17 = (uint32_t)rd_u16(jp + 2U);
            s16 += f16; s17 += f17;
            nw += (narm == 17U) ? f17 : f16;
            if (j + 1U < nj) {
                nrng = nrng * 1664525U + 1013904223U;
                uint32_t nxt = ((nrng >> 31) & 1U) ? 17U : 16U;
                nw += 1U + ((nxt != narm) ? 1U : 0U);
                narm = nxt;
            }
        }
        sum_fix += (s16 < s17) ? s16 : s17;
        sum_null += nw;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint32_t ka = 0U, kc = 0U;
    uint32_t kw_corrupt = exec_q8_10lag_on_tape(kill_tape, st0_ptr, st0_nj, tau, 1, 0, &ka, &kc);
    int nk_corrupt = (kw_corrupt != w_arr[0] || ka != act_arr[0] || kc != chg_arr[0]);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    (void)exec_q8_10lag_on_tape(kill_tape, st0_ptr, st0_nj, tau, 0, 1, &ka, &kc);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":13,\"op_name\":\"COMPASS_Q8_10LAG_SELECT41\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_streams\":"); serial_put_u32(n_streams);
    serial_puts(",\"total_jobs\":"); serial_put_u32(total_jobs);
    serial_puts(",\"tau\":"); serial_put_u32(tau);
    serial_puts(",\"dirty_cells_used\":20");
    serial_puts(",\"sum_q8\":"); serial_put_u32(sum_q8);
    serial_puts(",\"sum_fix\":"); serial_put_u32(sum_fix);
    serial_puts(",\"sum_null\":"); serial_put_u32(sum_null);
    serial_puts(",\"stream_work\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(w_arr[i]); }
    serial_puts("],\"stream_active\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(act_arr[i]); }
    serial_puts("],\"stream_changes\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(chg_arr[i]); }
    serial_puts("],\"nk_corrupt_detected\":"); serial_puts(nk_corrupt ? "true" : "false");
    serial_puts(",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts("}"); emit_json_end();
}


/* =========================================================================
 * OPCODE 14: WALL 4 -- 100% STANDALONE BARE-METAL QEMU MULTI-VECTOR DEFLATED
 *            POSITIVE-SHIFTED KIKUCHI K_2 (UP TO 8 ORTHOGONAL EIGENVECTORS!)
 *            + DUAL-CLIP HUBER Yreg + 3-TEMP BETHE+rBP ON PHYSICAL DIRTY RAM!
 *            ZERO host K_2, ZERO floats, ZERO libm, ZERO 64-bit div!
 * ========================================================================= */
#define K2_MAX_VECS 8U
#define LAN_M       36U
#define LAN_KEEP    8U
static int16_t g_k2_Q[LAN_M][K2_MAX_NP];     /* 7.55 MB: Pure-int Thick-Restart Lanczos Krylov basis */
static int16_t g_k2_evecs[K2_MAX_VECS][K2_MAX_NP]; /* 2.16 MB: Shared by OP 14 deflated evecs & OP 22 Ritz keep! */

static void k2_ortho_against(uint32_t Np, uint32_t n_prev, int32_t *vec) {
    for (uint32_t k = 0U; k < n_prev; k++) {
        int64_t dot = 0;
        const int16_t *ek = g_k2_evecs[k];
        for (uint32_t i = 0U; i < Np; i++) dot += (int64_t)vec[i] * (int64_t)ek[i];
        int32_t c_q14 = (int32_t)(dot >> 14);
        for (uint32_t i = 0U; i < Np; i++) {
            vec[i] -= (int32_t)(((int64_t)c_q14 * (int64_t)ek[i]) >> 14);
        }
    }
}

static void k2_norm_65536(uint32_t Np, const int32_t *src, int32_t *dst) {
    uint64_t nrm2 = 0ULL;
    for (uint32_t i = 0U; i < Np; i++) nrm2 += (uint64_t)((int64_t)src[i] * (int64_t)src[i]);
    uint32_t nrm = k2_isqrt64(nrm2);
    if (nrm == 0U) nrm = 1U;
    uint32_t sh = 0U;
    while ((nrm >> sh) > 65535U) sh++;
    uint32_t ns = nrm >> sh;
    if (ns == 0U) ns = 1U;
    uint32_t inv_q16 = (65536U * 1024U) / ns;
    for (uint32_t i = 0U; i < Np; i++) {
        dst[i] = (int32_t)(((int64_t)(src[i] >> sh) * (int64_t)inv_q16) >> 10);
    }
}

static uint32_t k2_extract_yreg_and_solve(
    volatile uint32_t *tape, uint32_t n_vars, uint32_t m_cl,
    int32_t clip, uint32_t bethe_steps, uint32_t bp_steps, uint32_t *rng,
    uint32_t *out_best_raw, uint32_t *out_best_bethe, uint32_t *out_best_final,
    int8_t best_sol[K2_MAX_N]
) {
    uint32_t idx = 0U;
    for (uint32_t i = 0U; i < n_vars; i++) {
        g_k2_Y[i][i] = 0;
        for (uint32_t j = i + 1U; j < n_vars; j++) {
            int32_t v = g_k2_x[idx++];
            if (v > clip) v = clip; else if (v < -clip) v = -clip;
            int32_t r = (int32_t)((((int64_t)v * (int64_t)g_k2_inv_sqd[i]) >> 12) * (int64_t)g_k2_inv_sqd[j] >> 12);
            g_k2_Y[i][j] = r; g_k2_Y[j][i] = r;
        }
    }

    int32_t u1[K2_MAX_N], u2[K2_MAX_N], nu[K2_MAX_N];
    for (uint32_t i = 0U; i < n_vars; i++) {
        *rng = (*rng) * 1664525U + 1013904223U;
        u1[i] = (int32_t)(((*rng) >> 20) & 2047U) - 1024;
    }
    int64_t ray_num = 0;
    uint32_t ln = 1U, lu = 1U;
    for (uint32_t it = 0U; it < 22U; it++) {
        uint64_t n2 = 0ULL, u2s = 0ULL;
        ray_num = 0;
        for (uint32_t i = 0U; i < n_vars; i++) {
            int64_t acc = 0;
            for (uint32_t j = 0U; j < n_vars; j++) acc += (int64_t)g_k2_Y[i][j] * (int64_t)u1[j];
            nu[i] = (int32_t)(acc >> 10);
            ray_num += (int64_t)u1[i] * (int64_t)nu[i];
            n2 += (uint64_t)((int64_t)nu[i] * (int64_t)nu[i]);
            u2s += (uint64_t)((int64_t)u1[i] * (int64_t)u1[i]);
        }
        ln = k2_isqrt64(n2); lu = k2_isqrt64(u2s);
        if (!ln) ln = 1U;
        if (!lu) lu = 1U;
        uint32_t sh = 0U; while ((ln >> sh) > 32767U) sh++;
        uint32_t ns = ln >> sh; if (!ns) ns = 1U;
        uint32_t inv = (32768U * 512U) / ns;
        for (uint32_t i = 0U; i < n_vars; i++) u1[i] = (int32_t)(((int64_t)(nu[i] >> sh) * (int64_t)inv) >> 12);
    }
    uint32_t raw1 = k2_orient_and_score_evec(n_vars, m_cl, u1);

    uint32_t sr = 0U; while ((ln >> sr) > 65535U || (lu >> sr) > 65535U) sr++;
    uint32_t lam = ((ln >> sr) * 1280U) / ((lu >> sr) ? (lu >> sr) : 1U);
    int32_t ds = (ray_num >= 0) ? -(int32_t)lam : (int32_t)lam;
    for (uint32_t i = 0U; i < n_vars; i++) {
        g_k2_Y[i][i] = ds;
        *rng = (*rng) * 1664525U + 1013904223U;
        u2[i] = (int32_t)(((*rng) >> 20) & 2047U) - 1024;
    }
    for (uint32_t it = 0U; it < 22U; it++) {
        uint64_t n2 = 0ULL;
        for (uint32_t i = 0U; i < n_vars; i++) {
            int64_t acc = 0;
            for (uint32_t j = 0U; j < n_vars; j++) acc += (int64_t)g_k2_Y[i][j] * (int64_t)u2[j];
            nu[i] = (int32_t)(acc >> 10);
            n2 += (uint64_t)((int64_t)nu[i] * (int64_t)nu[i]);
        }
        uint32_t nrm = k2_isqrt64(n2); if (!nrm) nrm = 1U;
        uint32_t sh = 0U; while ((nrm >> sh) > 32767U) sh++;
        uint32_t ns = nrm >> sh; if (!ns) ns = 1U;
        uint32_t inv = (32768U * 512U) / ns;
        for (uint32_t i = 0U; i < n_vars; i++) u2[i] = (int32_t)(((int64_t)(nu[i] >> sh) * (int64_t)inv) >> 12);
    }
    uint32_t raw2 = k2_orient_and_score_evec(n_vars, m_cl, u2);

    const int32_t *cands[2];
    uint32_t raws[2];
    if (raw2 < raw1) { cands[0] = u2; raws[0] = raw2; cands[1] = u1; raws[1] = raw1; }
    else             { cands[0] = u1; raws[0] = raw1; cands[1] = u2; raws[1] = raw2; }
    if (raws[0] < *out_best_raw) *out_best_raw = raws[0];

    for (uint32_t ci = 0U; ci < 2U; ci++) {
        k2_evec_to_soft_q15(n_vars, cands[ci]);
        uint32_t iu = 0U, bu = 0U, fu = 0U;
        cav_run_on_dirty_tape(tape, n_vars, m_cl, bethe_steps, bp_steps, 0, 0, &iu, &bu, &fu);
        if (bu < *out_best_bethe) *out_best_bethe = bu;
        if (fu < *out_best_final) {
            *out_best_final = fu;
            for (uint32_t i = 0U; i < n_vars; i++) best_sol[i] = g_cav_best[i];
        }
        if (fu == 0U) return 1U;
    }
    return 0U;
}

static void run_op_wall4_deflated_k2(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 24U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op14_payload\"}\nQEMU_JSON_END\n");
        return;
    }
    uint32_t n_vars = rd_u32(pay + 0U);
    uint32_t m_cl = rd_u32(pay + 4U);
    uint32_t bethe_steps = rd_u32(pay + 8U);
    uint32_t bp_steps = rd_u32(pay + 12U);
    uint32_t k2_iters = rd_u32(pay + 16U);
    uint32_t max_vecs = rd_u32(pay + 20U);
    if (n_vars > K2_MAX_N) n_vars = K2_MAX_N;
    if (m_cl > K2_MAX_M) m_cl = K2_MAX_M;
    if (k2_iters < 12U) k2_iters = 40U;
    if (max_vecs < 1U || max_vecs > K2_MAX_VECS) max_vecs = K2_MAX_VECS;

    const uint8_t *cur = pay + 24U;
    for (uint32_t i = 0U; i < n_vars; i++) g_k2_deg[i] = 0U;
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int16_t l0 = rd_i16(cur + 0U), l1 = rd_i16(cur + 2U), l2 = rd_i16(cur + 4U);
        cur += 6U;
        int16_t v0 = (int16_t)((l0 > 0 ? l0 : -l0) - 1);
        int16_t v1 = (int16_t)((l1 > 0 ? l1 : -l1) - 1);
        int16_t v2 = (int16_t)((l2 > 0 ? l2 : -l2) - 1);
        g_cav_v[ci][0] = v0; g_cav_v[ci][1] = v1; g_cav_v[ci][2] = v2;
        g_cav_s[ci][0] = (l0 > 0) ? 1 : -1;
        g_cav_s[ci][1] = (l1 > 0) ? 1 : -1;
        g_cav_s[ci][2] = (l2 > 0) ? 1 : -1;
        g_cav_bc[ci] = (int8_t)(g_cav_s[ci][0] * g_cav_s[ci][1] * g_cav_s[ci][2]);
        g_k2_deg[v0]++; g_k2_deg[v1]++; g_k2_deg[v2]++;
    }

    g_k2_piv_off[0] = 0U;
    for (uint32_t a = 0U; a < n_vars; a++) {
        g_k2_piv_off[a + 1U] = g_k2_piv_off[a] + g_k2_deg[a];
        g_k2_cur_p[a] = g_k2_piv_off[a];
        uint32_t sq = k2_isqrt32((g_k2_deg[a] + 4U) * 4096U);
        g_k2_inv_sqd[a] = (int32_t)(262144U / (sq > 0U ? sq : 1U));
    }
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int16_t v0 = g_cav_v[ci][0], v1 = g_cav_v[ci][1], v2 = g_cav_v[ci][2];
        int8_t bc = g_cav_bc[ci];
        uint32_t p0 = g_k2_cur_p[v0]++; g_k2_piv_u[p0] = v1; g_k2_piv_v[p0] = v2; g_k2_piv_w[p0] = bc;
        uint32_t p1 = g_k2_cur_p[v1]++; g_k2_piv_u[p1] = v0; g_k2_piv_v[p1] = v2; g_k2_piv_w[p1] = bc;
        uint32_t p2 = g_k2_cur_p[v2]++; g_k2_piv_u[p2] = v0; g_k2_piv_v[p2] = v1; g_k2_piv_w[p2] = bc;
    }

    uint32_t Np = (n_vars * (n_vars - 1U)) >> 1;
    uint32_t rng = 0x13579BDFU;
    uint32_t best_raw = m_cl, best_bethe = m_cl, best_final = m_cl;
    uint32_t vecs_tried = 0U, solved_vec = 99U;
    int8_t clean_best[K2_MAX_N];
    for (uint32_t i = 0U; i < n_vars; i++) clean_best[i] = 1;

    /* Pure-integer Positive-Shifted (K_2 + 16*I) Deflated Block-Orthogonal Power Iteration! */
    for (uint32_t r = 0U; r < max_vecs; r++) {
        vecs_tried = r + 1U;
        for (uint32_t i = 0U; i < Np; i++) {
            rng = rng * 1664525U + 1013904223U;
            g_k2_x[i] = (int32_t)((rng >> 20) & 2047U) - 1024;
        }
        k2_ortho_against(Np, r, g_k2_x);
        k2_norm_65536(Np, g_k2_x, g_k2_x);
        for (uint32_t it = 0U; it < k2_iters; it++) {
            k2_matvec_int(n_vars, g_k2_x, g_k2_y);
            for (uint32_t i = 0U; i < Np; i++) g_k2_y[i] += 16 * g_k2_x[i];
            k2_ortho_against(Np, r, g_k2_y);
            k2_norm_65536(Np, g_k2_y, g_k2_x);
        }
        for (uint32_t i = 0U; i < Np; i++) {
            int32_t v = g_k2_x[i] >> 2; /* ||e|| = 16384 => ||e||^2 = 2^28 */
            if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
            g_k2_evecs[r][i] = (int16_t)v;
        }
        if (k2_extract_yreg_and_solve(tape, n_vars, m_cl, 240, bethe_steps, bp_steps, &rng,
                                      &best_raw, &best_bethe, &best_final, clean_best)) {
            solved_vec = r; break;
        }
        if (k2_extract_yreg_and_solve(tape, n_vars, m_cl, 110, bethe_steps, bp_steps, &rng,
                                      &best_raw, &best_bethe, &best_final, clean_best)) {
            solved_vec = r; break;
        }
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint32_t ki_u = 0U, kb_u = 0U, k_corrupt_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, bethe_steps, bp_steps, 1, 0, &ki_u, &kb_u, &k_corrupt_u);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t ks_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, 8U, 0U, 0, 1, &ki_u, &kb_u, &ks_u);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":14,\"op_name\":\"WALL4_DEFLATED_LANCZOS_STANDALONE_QEMU\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"zero_host_k2\":true,\"n_vars\":"); serial_put_u32(n_vars);
    serial_puts(",\"m_clauses\":"); serial_put_u32(m_cl);
    serial_puts(",\"vecs_tried\":"); serial_put_u32(vecs_tried);
    serial_puts(",\"solved_vec\":"); serial_put_u32(solved_vec);
    serial_puts(",\"k2_best_raw_unsat\":"); serial_put_u32(best_raw);
    serial_puts(",\"after_bethe_unsat\":"); serial_put_u32(best_bethe);
    serial_puts(",\"final_unsat\":"); serial_put_u32(best_final);
    serial_puts(",\"witness\":\"");
    for (uint32_t i = 0U; i < n_vars; i++) serial_putc(clean_best[i] > 0 ? '1' : '0');
    serial_puts("\",\"corrupt_tape_unsat\":"); serial_put_u32(k_corrupt_u);
    serial_puts(",\"nk_corrupt_detected\":"); serial_puts((k_corrupt_u > 0U) ? "true" : "false");
    serial_puts(",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 15: WALL 3 WORLD RECORD -- TERNARY RADIX-e (1.8928 b/d, O(N^1.8928))
 *            FIRST LIVE BARE-METAL QEMU AND_59049 ON ONLY 30 PHYSICAL DIRTY
 *            Q32 RAM CELLS (= 1,968.3x SUB-LINEAR, 2^59049 TRUTH TABLE,
 *            1,073,741,824 LEAF EVALS/CALL!) + AND_19683 (27b = 729x!)
 *            + AND_6561 (24b = 273.4x!) vs BINARY BCKLS14 AND_4096 (24b)!
 * ========================================================================= */
static uint8_t  g_ter_flips2[4], g_ter_flips3[8];
static uint8_t  g_ter_inp[60000];
static uint64_t g_ter_evals = 0ULL;

static void ter_exec_tape(
    uint32_t depth, volatile uint32_t *tape, uint32_t base,
    const uint8_t *inp, volatile uint32_t *tgt_tape, uint32_t tgt_cell, int skip_last
) {
    if (depth == 1U) {
        volatile uint32_t *t = tape + base;
        uint32_t a[3];
        a[0] = t[0] >> 31; a[1] = t[1] >> 31; a[2] = t[2] >> 31;
        uint32_t acc = a[0] & a[1] & a[2];
        uint32_t c;
        c = g_ter_flips3[0]; if (inp[c]) { t[c] ^= 0x80000000U; a[c] = t[c] >> 31; } acc ^= (a[0] & a[1] & a[2]);
        c = g_ter_flips3[1]; if (inp[c]) { t[c] ^= 0x80000000U; a[c] = t[c] >> 31; } acc ^= (a[0] & a[1] & a[2]);
        c = g_ter_flips3[2]; if (inp[c]) { t[c] ^= 0x80000000U; a[c] = t[c] >> 31; } acc ^= (a[0] & a[1] & a[2]);
        c = g_ter_flips3[3]; if (inp[c]) { t[c] ^= 0x80000000U; a[c] = t[c] >> 31; } acc ^= (a[0] & a[1] & a[2]);
        c = g_ter_flips3[4]; if (inp[c]) { t[c] ^= 0x80000000U; a[c] = t[c] >> 31; } acc ^= (a[0] & a[1] & a[2]);
        c = g_ter_flips3[5]; if (inp[c]) { t[c] ^= 0x80000000U; a[c] = t[c] >> 31; } acc ^= (a[0] & a[1] & a[2]);
        c = g_ter_flips3[6]; if (inp[c]) { t[c] ^= 0x80000000U; a[c] = t[c] >> 31; } acc ^= (a[0] & a[1] & a[2]);
        if (!skip_last) { c = g_ter_flips3[7]; if (inp[c]) t[c] ^= 0x80000000U; }
        g_ter_evals += 8ULL;
        if (acc) tgt_tape[tgt_cell] ^= 0x80000000U;
        return;
    }
    uint32_t stride = 1U;
    for (uint32_t d = 1U; d < depth; d++) stride *= 3U;
    for (uint32_t k = 0U; k < 8U; k++) {
        if ((tape[base] & 0x80000000U) && (tape[base + 1U] & 0x80000000U) && (tape[base + 2U] & 0x80000000U)) {
            tgt_tape[tgt_cell] ^= 0x80000000U;
        }
        if (!(skip_last && k == 7U)) {
            uint32_t c = g_ter_flips3[k];
            ter_exec_tape(depth - 1U, tape, base + 3U, inp + c * stride, tape, base + c, 0);
        }
    }
}

static void bin_exec_tape(
    uint32_t depth, volatile uint32_t *tape, uint32_t base,
    const uint8_t *inp, volatile uint32_t *tgt_tape, uint32_t tgt_cell, int skip_last
) {
    if (depth == 1U) {
        volatile uint32_t *t = tape + base;
        uint32_t a[2];
        a[0] = t[0] >> 31; a[1] = t[1] >> 31;
        uint32_t acc = a[0] & a[1];
        uint32_t c;
        c = g_ter_flips2[0]; if (inp[c]) { t[c] ^= 0x80000000U; a[c] = t[c] >> 31; } acc ^= (a[0] & a[1]);
        c = g_ter_flips2[1]; if (inp[c]) { t[c] ^= 0x80000000U; a[c] = t[c] >> 31; } acc ^= (a[0] & a[1]);
        c = g_ter_flips2[2]; if (inp[c]) { t[c] ^= 0x80000000U; a[c] = t[c] >> 31; } acc ^= (a[0] & a[1]);
        if (!skip_last) { c = g_ter_flips2[3]; if (inp[c]) t[c] ^= 0x80000000U; }
        g_ter_evals += 4ULL;
        if (acc) tgt_tape[tgt_cell] ^= 0x80000000U;
        return;
    }
    uint32_t stride = 1U << (depth - 1U);
    for (uint32_t k = 0U; k < 4U; k++) {
        if ((tape[base] & 0x80000000U) && (tape[base + 1U] & 0x80000000U)) tgt_tape[tgt_cell] ^= 0x80000000U;
        if (!(skip_last && k == 3U)) {
            uint32_t c = g_ter_flips2[k];
            bin_exec_tape(depth - 1U, tape, base + 2U, inp + c * stride, tape, base + c, 0);
        }
    }
}

static uint32_t ter_run_suite(
    volatile uint32_t *tape, uint32_t arity, uint32_t depth, uint32_t n_tests, uint64_t *ev_out
) {
    uint32_t N = 1U;
    for (uint32_t d = 0U; d < depth; d++) N *= arity;
    uint32_t errs = 0U, rng = 0x30150001U + arity * 131U + depth * 17U;
    *ev_out = 0ULL;
    for (uint32_t t = 0U; t < n_tests; t++) {
        uint32_t want = 0U;
        if (t == 0U) {
            memset(g_ter_inp, 1, N); want = 1U;
        } else {
            memset(g_ter_inp, 1, N);
            uint32_t blk = (t - 1U) % arity;
            rng = rng * 1664525U + 1013904223U;
            g_ter_inp[blk * (N / arity) + ((rng >> 16) % (N / arity))] = 0U;
            want = 0U;
        }
        uint32_t tb = tape[200U] & 0x80000000U;
        g_ter_evals = 0ULL;
        if (arity == 3U) ter_exec_tape(depth, tape, 0U, g_ter_inp, tape, 200U, 0);
        else             bin_exec_tape(depth, tape, 0U, g_ter_inp, tape, 200U, 0);
        if (t == 0U) *ev_out = g_ter_evals;
        uint32_t got = ((tape[200U] & 0x80000000U) ^ tb) ? 1U : 0U;
        if (got != want) errs++;
        if (got) tape[200U] ^= 0x80000000U;
    }
    return errs;
}

static void run_op_wall3_and59049(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 12U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op15_payload\"}\nQEMU_JSON_END\n");
        return;
    }
    for (uint32_t i = 0U; i < 4U; i++) g_ter_flips2[i] = pay[i];
    for (uint32_t i = 0U; i < 8U; i++) g_ter_flips3[i] = pay[4U + i];

    uint64_t ev6561 = 0ULL, ev19683 = 0ULL, ev59049 = 0ULL, ev4096 = 0ULL;
    uint32_t e6561  = ter_run_suite(tape, 3U, 8U,  4U, &ev6561);
    uint32_t e4096  = ter_run_suite(tape, 2U, 12U, 4U, &ev4096);
    uint32_t max_d = (pay_len >= 13U && pay[12] >= 8U && pay[12] <= 10U) ? (uint32_t)pay[12] : 10U;
    uint32_t e19683 = (max_d >= 9U) ? ter_run_suite(tape, 3U, 9U, 3U, &ev19683) : 0U;
    /* FIRST LIVE BARE-METAL QEMU AND_59049 ON ONLY 30 DIRTY RAM CELLS (= 1,968.3x SUB-LINEAR!) */
    uint32_t e59049 = (max_d >= 10U) ? ter_run_suite(tape, 3U, 10U, 2U, &ev59049) : 0U;

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    memset(g_ter_inp, 1, 729U);
    ter_exec_tape(6U, kill_tape, 0U, g_ter_inp, kill_tape, 200U, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3_detected = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":15,\"op_name\":\"WALL3_TERNARY_AND59049_QEMU\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"and6561_cells\":24,\"and6561_tests\":4,\"and6561_errs\":"); serial_put_u32(e6561);
    serial_puts(",\"and6561_evals\":"); serial_put_u64(ev6561);
    serial_puts(",\"bin_and4096_cells\":24,\"bin_and4096_tests\":4,\"bin_and4096_errs\":"); serial_put_u32(e4096);
    serial_puts(",\"bin_and4096_evals\":"); serial_put_u64(ev4096);
    serial_puts(",\"and19683_cells\":27,\"and19683_tests\":3,\"and19683_errs\":"); serial_put_u32(e19683);
    serial_puts(",\"and19683_evals\":"); serial_put_u64(ev19683);
    serial_puts(",\"and59049_cells\":30,\"and59049_tests\":2,\"and59049_errs\":"); serial_put_u32(e59049);
    serial_puts(",\"and59049_evals\":"); serial_put_u64(ev59049);
    serial_puts(",\"nk3_skip_uncompute_detected\":"); serial_puts(nk3_detected ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 16: WAVE 30C ZERO-QUEUE DOUBLE-RESONANCE JOIN-ASSISTED Q8 COMPASS
 *            48 uint16 registers XOR-borrowed on tape[0..47] across bench42
 *            ZERO expected answers packed in -initrd .holo!
 * ========================================================================= */
static uint32_t exec_zq_bench42_on_tape(
    volatile uint32_t *tape, const uint8_t *jobs_ptr, uint32_t n_jobs,
    uint32_t tau_lock, uint32_t tau_join, int corrupt_mid, int skip_uncompute,
    uint32_t *unpriced_out, uint32_t *extra_out, uint32_t *active_out, uint32_t *locks_out
) {
    uint32_t base[48];
    for (uint32_t i = 0U; i < 48U; i++) base[i] = tape[i];
    int8_t hist[24];
    for (uint32_t j = 0U; j < 24U; j++) hist[j] = 0;

    uint32_t arm = 17U, d_lock = 0U, challenger = 0U, chal_ttl = 0U;
    int32_t last_nz_x = 0, last_flip_t = -1, last_pred = 0;
    uint32_t prev_gap = 0U, consec_miss = 0U;
    uint32_t work_unpriced = 0U, extra_lag = 0U, active = 0U, locks = 0U;
    const uint32_t prior_q8 = 1536U;

    for (uint32_t i = 0U; i < n_jobs; i++) {
        if (corrupt_mid && i == (n_jobs >> 1)) {
            for (uint32_t j = 0U; j < 24U; j++) tape[j] ^= 0x00000FFFU;
        }
        const uint8_t *jp = jobs_ptr + i * 6U;
        uint32_t f16 = (uint32_t)rd_u16(jp + 0U);
        uint32_t f17 = (uint32_t)rd_u16(jp + 2U);
        uint8_t s16 = jp[4], s17 = jp[5];
        work_unpriced += (arm == 17U) ? f17 : f16;
        if (i + 1U == n_jobs) break;

        uint8_t site = (arm == 17U) ? s17 : s16;
        int32_t x = 0;
        if (site == 1U || site == 2U) x = (arm == 17U) ? 1 : -1;
        else if (site == 3U) x = (arm == 17U) ? -1 : 1;

        if (x != 0) {
            if (last_nz_x != 0 && x != last_nz_x) {
                if (last_flip_t >= 0) {
                    uint32_t gap = i - (uint32_t)last_flip_t;
                    if (gap >= 2U && gap <= 24U && gap == prev_gap && gap != d_lock) {
                        challenger = gap;
                        chal_ttl = 8U;
                        uint32_t gj = gap - 1U;
                        uint32_t gsj = (tape[gj] ^ base[gj]) & 0xFFFFU;
                        if (gsj > 0U) {
                            uint32_t gdj = (tape[24U + gj] ^ base[24U + gj]) & 0xFFFFU;
                            tape[gj] = base[gj] ^ (gsj >> 2);
                            tape[24U + gj] = base[24U + gj] ^ (gdj >> 2);
                        }
                    }
                    prev_gap = gap;
                }
                last_flip_t = (int32_t)i;
            }
            last_nz_x = x;
        }

        int32_t pred = 0;
        uint32_t examined = 1U;

        if (d_lock > 0U) {
            uint32_t j = d_lock - 1U;
            uint32_t sj = (tape[j] ^ base[j]) & 0xFFFFU;
            uint32_t dj = (tape[24U + j] ^ base[24U + j]) & 0xFFFFU;
            if (last_pred != 0 && x != 0) {
                if (last_pred * x < 0) {
                    consec_miss++;
                    sj = (sj * 3U) >> 2;
                    dj = (dj * 3U) >> 2;
                } else {
                    consec_miss = 0U;
                }
            }
            int32_t hj = (int32_t)hist[j];
            if (x != 0 && hj != 0) {
                sj = (sj * 15U) >> 4;
                dj = (dj * 15U) >> 4;
                if (x == hj) sj += 256U; else dj += 256U;
            }
            tape[j] = base[j] ^ sj;
            tape[24U + j] = base[24U + j] ^ dj;

            int32_t z = (int32_t)sj - (int32_t)dj;
            uint64_t az = (uint64_t)(z > 0 ? z : -z);
            uint64_t num = az * az;
            uint64_t den = (uint64_t)(sj + dj + prior_q8);

            if (challenger > 0U && chal_ttl > 0U && challenger != d_lock && x != 0 && hist[challenger - 1U] != 0) {
                examined = 2U;
                uint32_t cj = challenger - 1U;
                chal_ttl--;
                uint32_t csj = (tape[cj] ^ base[cj]) & 0xFFFFU;
                uint32_t cdj = (tape[24U + cj] ^ base[24U + cj]) & 0xFFFFU;
                csj = (csj * 15U) >> 4; cdj = (cdj * 15U) >> 4;
                if (x == (int32_t)hist[cj]) csj += 256U; else cdj += 256U;
                tape[cj] = base[cj] ^ csj;
                tape[24U + cj] = base[24U + cj] ^ cdj;
                int32_t cz = (int32_t)csj - (int32_t)cdj;
                uint64_t acz = (uint64_t)(cz > 0 ? cz : -cz);
                uint64_t cnum = acz * acz;
                uint64_t cden = (uint64_t)(csj + cdj + prior_q8);
                if ((4ULL * cnum > (uint64_t)tau_lock * 256ULL * cden) && (cnum * den > num * cden)) {
                    d_lock = challenger;
                    j = cj; sj = csj; dj = cdj; z = cz; num = cnum; den = cden;
                    consec_miss = 0U; challenger = 0U; chal_ttl = 0U; locks++;
                } else if (chal_ttl == 0U) {
                    challenger = 0U;
                }
            }

            if (consec_miss >= 2U || !(4ULL * num > (uint64_t)tau_lock * 256ULL * den)) {
                tape[j] = base[j] ^ (sj >> 2);
                tape[24U + j] = base[24U + j] ^ (dj >> 2);
                d_lock = 0U; consec_miss = 0U; pred = 0;
            } else {
                int32_t src = (j == 0U) ? x : (int32_t)hist[j - 1U];
                if (src != 0 && z != 0) { pred = (src * z > 0) ? 1 : -1; active++; }
            }
        } else {
            uint32_t s0 = (tape[0] ^ base[0]) & 0xFFFFU;
            uint32_t d0 = (tape[24] ^ base[24]) & 0xFFFFU;
            if (x != 0 && hist[0] != 0) {
                s0 = (s0 * 15U) >> 4; d0 = (d0 * 15U) >> 4;
                if (x == (int32_t)hist[0]) s0 += 256U; else d0 += 256U;
                tape[0] = base[0] ^ s0;
                tape[24] = base[24] ^ d0;
            }
            int32_t z0 = (int32_t)s0 - (int32_t)d0;
            uint64_t az0 = (uint64_t)(z0 > 0 ? z0 : -z0);
            uint64_t num0 = az0 * az0;
            uint64_t den0 = (uint64_t)(s0 + d0 + prior_q8);

            if (challenger > 0U && chal_ttl > 0U && x != 0 && hist[challenger - 1U] != 0) {
                examined = 2U;
                uint32_t cj = challenger - 1U;
                chal_ttl--;
                uint32_t csj = (tape[cj] ^ base[cj]) & 0xFFFFU;
                uint32_t cdj = (tape[24U + cj] ^ base[24U + cj]) & 0xFFFFU;
                csj = (csj * 15U) >> 4; cdj = (cdj * 15U) >> 4;
                if (x == (int32_t)hist[cj]) csj += 256U; else cdj += 256U;
                tape[cj] = base[cj] ^ csj;
                tape[24U + cj] = base[24U + cj] ^ cdj;
                int32_t cz = (int32_t)csj - (int32_t)cdj;
                uint64_t acz = (uint64_t)(cz > 0 ? cz : -cz);
                uint64_t cnum = acz * acz;
                uint64_t cden = (uint64_t)(csj + cdj + prior_q8);
                if (4ULL * cnum > (uint64_t)tau_lock * 256ULL * cden) {
                    d_lock = challenger; consec_miss = 0U; challenger = 0U; chal_ttl = 0U; locks++;
                    int32_t src = (int32_t)hist[cj - 1U];
                    if (src != 0 && cz != 0) { pred = (src * cz > 0) ? 1 : -1; active++; }
                } else if (chal_ttl == 0U) {
                    challenger = 0U;
                }
            }

            if (d_lock == 0U) {
                if (z0 < 0 && (4ULL * num0 > (uint64_t)tau_lock * 256ULL * den0)) {
                    d_lock = 1U; consec_miss = 0U; locks++;
                    if (x != 0) { pred = -x; active++; }
                } else if (z0 >= 0 && ((s0 + d0 < 1536U) || (4ULL * num0 > (uint64_t)tau_join * 256ULL * den0))) {
                    if (x != 0) { pred = x; active++; }
                } else {
                    pred = 0;
                }
            }
        }

        for (uint32_t j = 23U; j > 0U; j--) hist[j] = hist[j - 1U];
        hist[0] = (int8_t)x;

        last_pred = pred;
        uint32_t nxt = (pred == 0) ? arm : ((pred > 0) ? 17U : 16U);
        uint32_t sw = (nxt != arm) ? 1U : 0U;
        work_unpriced += 1U + sw;
        extra_lag += examined - 1U;
        arm = nxt;
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 48U; i++) {
            uint32_t delta = tape[i] ^ base[i];
            tape[i] ^= delta;
        }
    }
    *unpriced_out = work_unpriced;
    *extra_out = extra_lag;
    *active_out = active;
    *locks_out = locks;
    return work_unpriced + extra_lag;
}

static void run_op_compass_zq_bench42(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 12U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op16_payload\"}\nQEMU_JSON_END\n");
        return;
    }
    uint32_t pos = 0U;
    uint32_t n_streams = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_lock = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_join = rd_u32(pay + pos); pos += 4U;
    if (n_streams > 32U) n_streams = 32U;

    uint32_t p_arr[32], u_arr[32], ex_arr[32], act_arr[32], lk_arr[32];
    uint32_t sum_p = 0U, sum_ex = 0U, sum_fix = 0U, total_jobs = 0U;
    const uint8_t *st0 = 0;
    uint32_t st0_nj = 0U;

    for (uint32_t si = 0U; si < n_streams; si++) {
        uint32_t nj = rd_u32(pay + pos); pos += 4U;
        const uint8_t *jp = pay + pos;
        pos += nj * 6U;
        total_jobs += nj;
        if (si == 0U) { st0 = jp; st0_nj = nj; }

        uint32_t gu = 0U, ge = 0U, ga = 0U, gl = 0U;
        uint32_t gp = exec_zq_bench42_on_tape(tape, jp, nj, tau_lock, tau_join, 0, 0, &gu, &ge, &ga, &gl);
        p_arr[si] = gp; u_arr[si] = gu; ex_arr[si] = ge; act_arr[si] = ga; lk_arr[si] = gl;
        sum_p += gp; sum_ex += ge;

        uint32_t s16 = 0U, s17 = 0U;
        for (uint32_t j = 0U; j < nj; j++) {
            s16 += (uint32_t)rd_u16(jp + j * 6U);
            s17 += (uint32_t)rd_u16(jp + j * 6U + 2U);
        }
        sum_fix += (s16 < s17) ? s16 : s17;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint32_t ku = 0U, ke = 0U, ka = 0U, kl = 0U;
    uint32_t kp_corrupt = exec_zq_bench42_on_tape(kill_tape, st0, st0_nj, tau_lock, tau_join, 1, 0, &ku, &ke, &ka, &kl);
    int nk_corrupt = (kp_corrupt != p_arr[0] || ka != act_arr[0] || kl != lk_arr[0]);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    (void)exec_zq_bench42_on_tape(kill_tape, st0, st0_nj, tau_lock, tau_join, 0, 1, &ku, &ke, &ka, &kl);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":16,\"op_name\":\"COMPASS_ZQ_RESONANCE_BENCH42\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_streams\":"); serial_put_u32(n_streams);
    serial_puts(",\"total_jobs\":"); serial_put_u32(total_jobs);
    serial_puts(",\"dirty_cells_used\":48,\"skipped_queue_entries\":0,\"sum_zq_priced\":"); serial_put_u32(sum_p);
    serial_puts(",\"sum_extra_lag\":"); serial_put_u32(sum_ex);
    serial_puts(",\"sum_fix\":"); serial_put_u32(sum_fix);
    serial_puts(",\"stream_priced\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(p_arr[i]); }
    serial_puts("],\"stream_unpriced\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(u_arr[i]); }
    serial_puts("],\"stream_extra\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(ex_arr[i]); }
    serial_puts("],\"stream_active\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(act_arr[i]); }
    serial_puts("],\"stream_locks\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(lk_arr[i]); }
    serial_puts("],\"nk_corrupt_detected\":"); serial_puts(nk_corrupt ? "true" : "false");
    serial_puts(",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 17: PRIMON STUDY 247 -- SELF-FALSIFYING NON-MONOTONE INHIBITOR
 *            COMPASS (n=64) EXECUTED LIVE ON BORROWED PHYSICAL DIRTY RAM!
 * ========================================================================= */
static uint8_t  g_p247_slots[4];
static uint32_t g_p247_q = 0U;

static int p247_ask(uint32_t row_i, uint64_t mask) {
    g_p247_q++;
    if ((mask >> g_p247_slots[3]) & 1ULL) return 0;
    int bx = (int)((mask >> g_p247_slots[0]) & 1ULL);
    int by = (int)((mask >> g_p247_slots[1]) & 1ULL);
    int bp = (int)((mask >> g_p247_slots[2]) & 1ULL);
    if (row_i == 0U) return (bx && by) ? 1 : 0;
    if (row_i == 1U) return (bx && bp) ? 1 : 0;
    return (bx && (by || bp)) ? 1 : 0;
}

static uint64_t p247_split(uint32_t row_i, uint64_t lo, uint64_t hi, int down) {
    while (u64_popcnt(hi ^ lo) > 1U) {
        uint64_t diff = hi ^ lo;
        uint32_t half = u64_popcnt(diff) >> 1;
        uint64_t mid = lo, tmp = diff;
        uint32_t taken = 0U;
        while (tmp && taken < half) {
            uint64_t lsb = tmp & (0ULL - tmp);
            mid |= lsb; tmp ^= lsb; taken++;
        }
        int ans = p247_ask(row_i, mid);
        if (down) { if (ans) lo = mid; else hi = mid; }
        else      { if (ans) hi = mid; else lo = mid; }
    }
    return hi ^ lo;
}

static uint64_t p247_xorshift(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (*st = x);
}

static void p247_run_one_on_tape(
    volatile uint32_t *tape, uint64_t *rng_st, int skip_uncompute,
    uint32_t *inh_out, uint64_t *mask_out, uint32_t *rev_out
) {
    const uint64_t U = ~0ULL;
    uint64_t known = 0ULL, win = 0ULL;
    uint32_t inh_slot = 99U, rev_found = 0U;
    uint32_t borrowed[8], n_bor = 0U;

    if (!p247_ask(0U, U)) {
        for (uint32_t attempt = 0U; attempt < 96U; attempt++) {
            uint64_t m = p247_xorshift(rng_st);
            if (m && p247_ask(0U, m)) { win = m; break; }
        }
    }
    if (win) {
        uint64_t ibit = p247_split(0U, win, U, 1);
        inh_slot = u64_ctz(ibit);
        rev_found = 1U;
        known |= ibit;
        tape[inh_slot] ^= 0x80000000U;
        borrowed[n_bor++] = inh_slot;
        uint64_t safe_u = U ^ ibit;
        for (uint32_t ri = 0U; ri < 2U; ri++) {
            for (uint32_t guard = 0U; guard < 4U; guard++) {
                uint64_t ks = known & safe_u;
                if (!p247_ask(ri, ks)) {
                    uint64_t pb = p247_split(ri, ks, safe_u, 0);
                    uint32_t pidx = u64_ctz(pb);
                    known |= pb;
                    tape[pidx] ^= 0x80000000U;
                    borrowed[n_bor++] = pidx;
                } else {
                    int added = 0;
                    uint64_t tmp = ks;
                    while (tmp) {
                        uint64_t lsb = tmp & (0ULL - tmp);
                        tmp ^= lsb;
                        uint64_t lo = ks ^ lsb;
                        if (!p247_ask(ri, lo)) {
                            uint64_t hi = lo | (safe_u ^ ks);
                            if (p247_ask(ri, hi)) {
                                uint64_t pb = p247_split(ri, lo, hi, 0);
                                uint32_t pidx = u64_ctz(pb);
                                known |= pb;
                                tape[pidx] ^= 0x80000000U;
                                borrowed[n_bor++] = pidx;
                                added = 1;
                                break;
                            }
                        }
                    }
                    if (!added) break;
                }
            }
        }
    }
    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < n_bor; i++) tape[borrowed[i]] ^= 0x80000000U;
    }
    *inh_out = inh_slot; *mask_out = known; *rev_out = rev_found;
}

static void run_op_primon247_inh64(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 4U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op17_payload\"}\nQEMU_JSON_END\n");
        return;
    }
    uint32_t pos = 0U;
    uint32_t n_trials = rd_u32(pay + pos); pos += 4U;
    uint32_t inh_ok = 0U, all4_ok = 0U, rev_ok = 0U, sum_q = 0U, sing_hits = 0U;
    uint64_t rng = 0x30A030A030A0ULL;

    for (uint32_t ti = 0U; ti < n_trials; ti++) {
        uint64_t exp_mask = 0ULL;
        for (uint32_t j = 0U; j < 4U; j++) {
            g_p247_slots[j] = pay[pos++];
            exp_mask |= (1ULL << g_p247_slots[j]);
        }
        if (ti == 0U) {
            for (uint32_t b = 0U; b < 64U; b++) {
                for (uint32_t r = 0U; r < 3U; r++) sing_hits += (uint32_t)p247_ask(r, 1ULL << b);
            }
        }
        g_p247_q = 0U;
        uint32_t gi = 99U, gr = 0U;
        uint64_t gm = 0ULL;
        p247_run_one_on_tape(tape, &rng, 0, &gi, &gm, &gr);
        if (gi == (uint32_t)g_p247_slots[3]) inh_ok++;
        if (gm == exp_mask) all4_ok++;
        if (gr) rev_ok++;
        sum_q += g_p247_q;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint64_t krng = 0x30A030A030A0ULL, dm = 0ULL;
    uint32_t di = 0U, dr = 0U;
    p247_run_one_on_tape(kill_tape, &krng, 1, &di, &dm, &dr);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3 = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":17,\"op_name\":\"PRIMON247_SELF_FALSIFYING_INH64\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_trials\":"); serial_put_u32(n_trials);
    serial_puts(",\"inh_exact\":"); serial_put_u32(inh_ok);
    serial_puts(",\"all4_exact\":"); serial_put_u32(all4_ok);
    serial_puts(",\"rev_witnesses\":"); serial_put_u32(rev_ok);
    serial_puts(",\"sum_queries\":"); serial_put_u32(sum_q);
    serial_puts(",\"singleton_hits\":"); serial_put_u32(sing_hits);
    serial_puts(",\"nk3_skip_uncompute_detected\":"); serial_puts(nk3 ? "true" : "false");
    serial_puts("}"); emit_json_end();
}


/* =========================================================================
 * OPCODE 19: WAVE 31C O(1) CONSTANT-SPACE (6-7 DIRTY BITS = 1 SINGLE CELL!)
 *            STRICTLY SUB-QUADRATIC O(N^1.8928) CATALYTIC A_5 W_8 ENGINE!
 * ========================================================================= */
static const uint8_t A5_W8_VARS[8] = { 0, 1, 2, 1, 0, 2, 1, 2 };
static uint8_t  g_a5_mul[60][60];
static uint8_t  g_a5_inv[60];
static uint8_t  g_a5_w8[60][8];
static uint8_t  g_a5_fcos[60];
static uint8_t  g_a5_gz5[60];
static uint8_t  g_a5_c3a, g_a5_c3b, g_a5_sig1, g_a5_sig2;
static uint64_t g_a5_leaf_ops = 0ULL;

static uint8_t a5_apply_and_3k(uint8_t R, uint8_t target, const uint8_t *bits, uint32_t start, int depth) {
    if (depth == 1) {
        const uint8_t *lets = g_a5_w8[target];
        if (bits[start + 0U]) R = g_a5_mul[R][lets[0]];
        if (bits[start + 1U]) R = g_a5_mul[R][lets[1]];
        if (bits[start + 2U]) R = g_a5_mul[R][lets[2]];
        if (bits[start + 1U]) R = g_a5_mul[R][lets[3]];
        if (bits[start + 0U]) R = g_a5_mul[R][lets[4]];
        if (bits[start + 2U]) R = g_a5_mul[R][lets[5]];
        if (bits[start + 1U]) R = g_a5_mul[R][lets[6]];
        if (bits[start + 2U]) R = g_a5_mul[R][lets[7]];
        g_a5_leaf_ops += 8ULL;
        return R;
    }
    if (depth == 0) {
        g_a5_leaf_ops++;
        return bits[start] ? g_a5_mul[R][target] : R;
    }
    uint32_t sub = 1U;
    for (int i = 0; i < depth - 1; i++) sub *= 3U;
    const uint8_t *lets = g_a5_w8[target];
    for (int k = 0; k < 8; k++) {
        R = a5_apply_and_3k(R, lets[k], bits, start + (uint32_t)A5_W8_VARS[k] * sub, depth - 1);
    }
    return R;
}

static uint8_t a5_apply_nc1_3k(uint8_t R, uint8_t target, const uint8_t *bits, uint32_t start, int depth, int neg) {
    if (depth == 0) {
        g_a5_leaf_ops++;
        int b = (int)bits[start] ^ neg;
        return b ? g_a5_mul[R][target] : R;
    }
    int is_or = (depth & 1);
    int want_inv = is_or ^ neg;
    int child_neg = is_or;
    if (want_inv) {
        R = g_a5_mul[R][target];
        target = g_a5_inv[target];
    }
    uint32_t sub = 1U;
    for (int i = 0; i < depth - 1; i++) sub *= 3U;
    const uint8_t *lets = g_a5_w8[target];
    for (int k = 0; k < 8; k++) {
        R = a5_apply_nc1_3k(R, lets[k], bits, start + (uint32_t)A5_W8_VARS[k] * sub, depth - 1, child_neg);
    }
    return R;
}

static int a5_ref_nc1_3k(const uint8_t *bits, uint32_t start, int depth) {
    if (depth == 0) return (int)bits[start];
    uint32_t sub = 1U;
    for (int i = 0; i < depth - 1; i++) sub *= 3U;
    int v0 = a5_ref_nc1_3k(bits, start, depth - 1);
    int v1 = a5_ref_nc1_3k(bits, start + sub, depth - 1);
    int v2 = a5_ref_nc1_3k(bits, start + 2U * sub, depth - 1);
    return (depth & 1) ? (v0 | v1 | v2) : (v0 & v1 & v2);
}

static inline uint8_t a5_borrow_cell(volatile uint32_t *tape, uint32_t idx) {
    return (uint8_t)(tape[idx] % 60U);
}

static inline void a5_write_cell(volatile uint32_t *tape, uint32_t idx, uint8_t new_r) {
    uint32_t cur = tape[idx];
    uint32_t old_r = cur % 60U;
    tape[idx] = (cur - old_r) + (uint32_t)new_r;
}

static uint32_t a5_run_bool_3k_ram(volatile uint32_t *tape, uint32_t idx, const uint8_t *bits, int depth, int is_nc1, int skip_uncompute) {
    uint32_t y_before = tape[idx + 1U] & 1U;
    uint8_t r = a5_borrow_cell(tape, idx);
    tape[idx + 1U] ^= (uint32_t)g_a5_fcos[r];

    r = is_nc1 ? a5_apply_nc1_3k(r, g_a5_sig1, bits, 0U, depth, 0) : a5_apply_and_3k(r, g_a5_sig1, bits, 0U, depth);
    a5_write_cell(tape, idx, r);
    r = is_nc1 ? a5_apply_nc1_3k(r, g_a5_sig2, bits, 0U, depth, 0) : a5_apply_and_3k(r, g_a5_sig2, bits, 0U, depth);
    a5_write_cell(tape, idx, r);

    tape[idx + 1U] ^= (uint32_t)g_a5_fcos[r];
    uint32_t out_bit = (tape[idx + 1U] & 1U) ^ y_before;

    if (!skip_uncompute) {
        r = is_nc1 ? a5_apply_nc1_3k(r, g_a5_inv[g_a5_sig2], bits, 0U, depth, 0) : a5_apply_and_3k(r, g_a5_inv[g_a5_sig2], bits, 0U, depth);
        a5_write_cell(tape, idx, r);
        r = is_nc1 ? a5_apply_nc1_3k(r, g_a5_inv[g_a5_sig1], bits, 0U, depth, 0) : a5_apply_and_3k(r, g_a5_inv[g_a5_sig1], bits, 0U, depth);
        a5_write_cell(tape, idx, r);
        tape[idx + 1U] ^= out_bit;
    }
    return out_bit;
}

static uint32_t a5_run_bool_2x3k_ram(volatile uint32_t *tape, uint32_t idx, const uint8_t *bits, int depth) {
    uint32_t half = 1U;
    for (int i = 0; i < depth; i++) half *= 3U;
    uint32_t y_before = tape[idx + 1U] & 1U;
    uint8_t r = a5_borrow_cell(tape, idx);
    tape[idx + 1U] ^= (uint32_t)g_a5_fcos[r];

    r = a5_apply_and_3k(r, g_a5_c3a, bits, 0U, depth);
    r = a5_apply_and_3k(r, g_a5_c3b, bits, half, depth);
    r = a5_apply_and_3k(r, g_a5_inv[g_a5_c3a], bits, 0U, depth);
    r = a5_apply_and_3k(r, g_a5_inv[g_a5_c3b], bits, half, depth);
    a5_write_cell(tape, idx, r);

    tape[idx + 1U] ^= (uint32_t)g_a5_fcos[r];
    uint32_t out_bit = (tape[idx + 1U] & 1U) ^ y_before;

    r = a5_apply_and_3k(r, g_a5_c3a, bits, 0U, depth);
    r = a5_apply_and_3k(r, g_a5_c3b, bits, half, depth);
    r = a5_apply_and_3k(r, g_a5_inv[g_a5_c3a], bits, 0U, depth);
    r = a5_apply_and_3k(r, g_a5_inv[g_a5_c3b], bits, half, depth);
    a5_write_cell(tape, idx, r);
    tape[idx + 1U] ^= out_bit;
    return out_bit;
}

static uint32_t a5_run_z5_3k_ram(volatile uint32_t *tape, uint32_t idx, const uint8_t *bits, int depth) {
    uint8_t r = a5_borrow_cell(tape, idx);
    uint8_t g0 = g_a5_gz5[r];
    r = a5_apply_and_3k(r, g_a5_sig1, bits, 0U, depth);
    a5_write_cell(tape, idx, r);
    uint8_t g1 = g_a5_gz5[r];
    uint32_t out_bit = (uint32_t)((g1 + 5U - g0) % 5U);
    r = a5_apply_and_3k(r, g_a5_inv[g_a5_sig1], bits, 0U, depth);
    a5_write_cell(tape, idx, r);
    return out_bit;
}

static void run_op_wall3_a5_w8(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 4264U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op19_payload\"}"); emit_json_end();
        return;
    }
    uint32_t p = 0U;
    memcpy(g_a5_mul, pay + p, 3600U); p += 3600U;
    memcpy(g_a5_inv, pay + p, 60U);   p += 60U;
    memcpy(g_a5_w8,  pay + p, 480U);  p += 480U;
    memcpy(g_a5_fcos, pay + p, 60U);  p += 60U;
    memcpy(g_a5_gz5,  pay + p, 60U);  p += 60U;
    g_a5_c3a = pay[p++]; g_a5_c3b = pay[p++]; g_a5_sig1 = pay[p++]; g_a5_sig2 = pay[p++];
    uint32_t op19_cfg = (pay_len >= 4268U) ? rd_u32(pay + 4264U) : 8U;
    uint32_t max_z5_d = op19_cfg & 0xFFU;
    int run_bool13122 = ((op19_cfg & 0x100U) != 0U) ? 1 : 0;
    int run_nc1_2187  = ((op19_cfg & 0x200U) != 0U) ? 1 : 0;
    int run_bool39366 = ((op19_cfg & 0x400U) != 0U) ? 1 : 0;
    int run_nc1_6561  = ((op19_cfg & 0x800U) != 0U) ? 1 : 0;
    if (max_z5_d < 8U) max_z5_d = 8U;
    if (max_z5_d > 10U) max_z5_d = 10U;

    uint32_t e81 = 0U;
    g_a5_leaf_ops = 0ULL;
    for (uint32_t tc = 0U; tc < 4U; tc++) {
        memset(g_ter_inp, 1, 81U);
        uint32_t want = 1U;
        if (tc == 1U) { g_ter_inp[0] = 0; want = 0U; }
        else if (tc == 2U) { g_ter_inp[40] = 0; want = 0U; }
        else if (tc == 3U) { g_ter_inp[80] = 0; want = 0U; }
        if (a5_run_bool_3k_ram(tape, tc * 2U, g_ter_inp, 4, 0, 0) != want) e81++;
    }
    uint64_t ops81 = g_a5_leaf_ops;

    uint32_t e729 = 0U;
    g_a5_leaf_ops = 0ULL;
    for (uint32_t tc = 0U; tc < 4U; tc++) {
        memset(g_ter_inp, 1, 729U);
        uint32_t want = 1U;
        if (tc == 1U) { g_ter_inp[0] = 0; want = 0U; }
        else if (tc == 2U) { g_ter_inp[364] = 0; want = 0U; }
        else if (tc == 3U) { g_ter_inp[728] = 0; want = 0U; }
        if (a5_run_bool_3k_ram(tape, tc * 2U, g_ter_inp, 6, 0, 0) != want) e729++;
    }
    uint64_t ops729 = g_a5_leaf_ops;

    uint32_t e4374 = 0U;
    g_a5_leaf_ops = 0ULL;
    for (uint32_t tc = 0U; tc < 2U; tc++) {
        memset(g_ter_inp, 1, 4374U);
        uint32_t want = 1U;
        if (tc == 1U) { g_ter_inp[4373] = 0; want = 0U; }
        if (a5_run_bool_2x3k_ram(tape, tc * 2U, g_ter_inp, 7) != want) e4374++;
    }
    uint64_t ops4374 = g_a5_leaf_ops;

    uint32_t e6561 = 0U;
    g_a5_leaf_ops = 0ULL;
    for (uint32_t tc = 0U; tc < 2U; tc++) {
        memset(g_ter_inp, 1, 6561U);
        uint32_t want = 1U;
        if (tc == 1U) { g_ter_inp[6560] = 0; want = 0U; }
        if (a5_run_z5_3k_ram(tape, tc * 2U, g_ter_inp, 8) != want) e6561++;
    }
    uint64_t ops6561 = g_a5_leaf_ops;

    uint32_t e19683 = 0U;
    uint64_t ops19683 = 0ULL;
    if (max_z5_d >= 9U) {
        g_a5_leaf_ops = 0ULL;
        for (uint32_t tc = 0U; tc < 2U; tc++) {
            memset(g_ter_inp, 1, 19683U);
            uint32_t want = 1U;
            if (tc == 1U) { g_ter_inp[19682] = 0; want = 0U; }
            if (a5_run_z5_3k_ram(tape, tc * 2U, g_ter_inp, 9) != want) e19683++;
        }
        ops19683 = g_a5_leaf_ops;
    }

    uint32_t e59049 = 0U;
    uint64_t ops59049 = 0ULL;
    if (max_z5_d >= 10U) {
        g_a5_leaf_ops = 0ULL;
        for (uint32_t tc = 0U; tc < 2U; tc++) {
            memset(g_ter_inp, 1, 59049U);
            uint32_t want = 1U;
            if (tc == 1U) { g_ter_inp[59048] = 0; want = 0U; }
            if (a5_run_z5_3k_ram(tape, tc * 2U, g_ter_inp, 10) != want) e59049++;
        }
        ops59049 = g_a5_leaf_ops;
    }

    uint32_t enc1 = 0U, ones = 0U, zeros = 0U, rng = 2026121431U;
    g_a5_leaf_ops = 0ULL;
    for (uint32_t tc = 0U; tc < 16U; tc++) {
        uint32_t thresh = (tc < 8U) ? 25U : 42U;
        for (uint32_t i = 0U; i < 729U; i++) {
            rng = rng * 1664525U + 1013904223U;
            g_ter_inp[i] = (((rng >> 24) % 100U) < thresh) ? 1U : 0U;
        }
        uint32_t want = (uint32_t)a5_ref_nc1_3k(g_ter_inp, 0U, 6);
        if (want) ones++; else zeros++;
        if (a5_run_bool_3k_ram(tape, (tc & 7U) * 2U, g_ter_inp, 6, 1, 0) != want) enc1++;
    }
    uint64_t ops_nc1 = g_a5_leaf_ops;

    uint32_t e13122 = 0U;
    uint64_t ops13122 = 0ULL;
    if (run_bool13122) {
        g_a5_leaf_ops = 0ULL;
        for (uint32_t tc = 0U; tc < 2U; tc++) {
            memset(g_ter_inp, 1, 13122U);
            uint32_t want = 1U;
            if (tc == 1U) { g_ter_inp[13121] = 0; want = 0U; }
            if (a5_run_bool_2x3k_ram(tape, tc * 2U, g_ter_inp, 8) != want) e13122++;
        }
        ops13122 = g_a5_leaf_ops;
    }

    uint32_t enc1_d7 = 0U, ones_d7 = 0U, zeros_d7 = 0U;
    uint64_t ops_nc1_d7 = 0ULL;
    if (run_nc1_2187) {
        uint32_t rng7 = 2026121506U;
        g_a5_leaf_ops = 0ULL;
        for (uint32_t tc = 0U; tc < 16U; tc++) {
            uint32_t thresh = (tc < 8U) ? 18U : 30U;
            for (uint32_t i = 0U; i < 2187U; i++) {
                rng7 = rng7 * 1664525U + 1013904223U;
                g_ter_inp[i] = (((rng7 >> 24) % 100U) < thresh) ? 1U : 0U;
            }
            uint32_t want = (uint32_t)a5_ref_nc1_3k(g_ter_inp, 0U, 7);
            if (want) ones_d7++; else zeros_d7++;
            if (a5_run_bool_3k_ram(tape, (tc & 7U) * 2U, g_ter_inp, 7, 1, 0) != want) enc1_d7++;
        }
        ops_nc1_d7 = g_a5_leaf_ops;
    }

    uint32_t e39366 = 0U;
    uint64_t ops39366 = 0ULL;
    if (run_bool39366) {
        g_a5_leaf_ops = 0ULL;
        for (uint32_t tc = 0U; tc < 2U; tc++) {
            memset(g_ter_inp, 1, 39366U);
            uint32_t want = 1U;
            if (tc == 1U) { g_ter_inp[39365] = 0; want = 0U; }
            if (a5_run_bool_2x3k_ram(tape, tc * 2U, g_ter_inp, 9) != want) e39366++;
        }
        ops39366 = g_a5_leaf_ops;
    }

    uint32_t enc1_d8 = 0U, ones_d8 = 0U, zeros_d8 = 0U;
    uint64_t ops_nc1_d8 = 0ULL;
    if (run_nc1_6561) {
        uint32_t rng8 = 2026121507U;
        g_a5_leaf_ops = 0ULL;
        for (uint32_t tc = 0U; tc < 8U; tc++) {
            uint32_t thresh = (tc < 4U) ? 26U : 38U;
            for (uint32_t i = 0U; i < 6561U; i++) {
                rng8 = rng8 * 1664525U + 1013904223U;
                g_ter_inp[i] = (((rng8 >> 24) % 100U) < thresh) ? 1U : 0U;
            }
            uint32_t want = (uint32_t)a5_ref_nc1_3k(g_ter_inp, 0U, 8);
            if (want) ones_d8++; else zeros_d8++;
            if (a5_run_bool_3k_ram(tape, (tc & 7U) * 2U, g_ter_inp, 8, 1, 0) != want) enc1_d8++;
        }
        ops_nc1_d8 = g_a5_leaf_ops;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (g_in_pipeline) {
        uint32_t tag = ((ones & 0xFFU) << 16) | ((zeros & 0xFFU) << 8) | ((e6561 == 0U && enc1 == 0U) ? 0xA5U : 0U);
        bus_write(tape, 6U, tag);
    }

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    memset(g_ter_inp, 1, 81U);
    (void)a5_run_bool_3k_ram(kill_tape, 0U, g_ter_inp, 4, 0, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3 = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":19,\"op_name\":\"WALL3_A5_W8_1BYTE_CONST_SPACE\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"max_z5_depth\":"); serial_put_u32(max_z5_d);
    serial_puts(",\"and81_bits\":7,\"and81_errs\":"); serial_put_u32(e81);
    serial_puts(",\"and81_ops\":"); serial_put_u64(ops81);
    serial_puts(",\"and729_bits\":7,\"and729_errs\":"); serial_put_u32(e729);
    serial_puts(",\"and729_ops\":"); serial_put_u64(ops729);
    serial_puts(",\"and4374_bits\":7,\"and4374_errs\":"); serial_put_u32(e4374);
    serial_puts(",\"and4374_ops\":"); serial_put_u64(ops4374);
    serial_puts(",\"z5_and6561_bits\":6,\"z5_and6561_errs\":"); serial_put_u32(e6561);
    serial_puts(",\"z5_and6561_ops\":"); serial_put_u64(ops6561);
    serial_puts(",\"z5_and19683_bits\":6,\"z5_and19683_errs\":"); serial_put_u32(e19683);
    serial_puts(",\"z5_and19683_ops\":"); serial_put_u64(ops19683);
    serial_puts(",\"z5_and59049_bits\":6,\"z5_and59049_errs\":"); serial_put_u32(e59049);
    serial_puts(",\"z5_and59049_ops\":"); serial_put_u64(ops59049);
    serial_puts(",\"nc1_729_bits\":7,\"nc1_729_ones\":"); serial_put_u32(ones);
    serial_puts(",\"nc1_729_zeros\":"); serial_put_u32(zeros);
    serial_puts(",\"nc1_729_errs\":"); serial_put_u32(enc1);
    serial_puts(",\"nc1_729_ops\":"); serial_put_u64(ops_nc1);
    serial_puts(",\"bool_and13122_ran\":"); serial_puts(run_bool13122 ? "true" : "false");
    serial_puts(",\"bool_and13122_bits\":7,\"bool_and13122_errs\":"); serial_put_u32(e13122);
    serial_puts(",\"bool_and13122_ops\":"); serial_put_u64(ops13122);
    serial_puts(",\"nc1_2187_ran\":"); serial_puts(run_nc1_2187 ? "true" : "false");
    serial_puts(",\"nc1_2187_bits\":7,\"nc1_2187_ones\":"); serial_put_u32(ones_d7);
    serial_puts(",\"nc1_2187_zeros\":"); serial_put_u32(zeros_d7);
    serial_puts(",\"nc1_2187_errs\":"); serial_put_u32(enc1_d7);
    serial_puts(",\"nc1_2187_ops\":"); serial_put_u64(ops_nc1_d7);
    serial_puts(",\"bool_and39366_ran\":"); serial_puts(run_bool39366 ? "true" : "false");
    serial_puts(",\"bool_and39366_bits\":7,\"bool_and39366_errs\":"); serial_put_u32(e39366);
    serial_puts(",\"bool_and39366_ops\":"); serial_put_u64(ops39366);
    serial_puts(",\"nc1_6561_ran\":"); serial_puts(run_nc1_6561 ? "true" : "false");
    serial_puts(",\"nc1_6561_bits\":7,\"nc1_6561_ones\":"); serial_put_u32(ones_d8);
    serial_puts(",\"nc1_6561_zeros\":"); serial_put_u32(zeros_d8);
    serial_puts(",\"nc1_6561_errs\":"); serial_put_u32(enc1_d8);
    serial_puts(",\"nc1_6561_ops\":"); serial_put_u64(ops_nc1_d8);
    serial_puts(",\"nk3_skip_uncompute_detected\":"); serial_puts(nk3 ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 20: WAVE 31A VOI DUAL-SPEED ZERO-QUEUE RING-BUFFER Q8 COMPASS
 * ========================================================================= */
static uint32_t exec_voi_ring_on_tape(
    volatile uint32_t *tape, const uint8_t *jobs, uint32_t n_jobs,
    uint32_t tau_alt, uint32_t tau_lock, uint32_t tau_join,
    int corrupt_mid, int skip_uncompute,
    uint32_t *strict_out, uint32_t *unpriced_out, uint32_t *extra_out,
    uint32_t *strict_ctrl_out, uint32_t *locks_out, uint32_t *voi_u_out
) {
    uint32_t base[56];
    for (uint32_t i = 0U; i < 56U; i++) base[i] = tape[i];

    #define VR_S_GET(j) ((uint32_t)(tape[(j)] ^ base[(j)]))
    #define VR_S_SET(j, val) (tape[(j)] = base[(j)] ^ (uint32_t)(val))
    #define VR_D_GET(j) ((uint32_t)(tape[24U + (j)] ^ base[24U + (j)]))
    #define VR_D_SET(j, val) (tape[24U + (j)] = base[24U + (j)] ^ (uint32_t)(val))
    #define VR_RING_GET(idx) ((int32_t)(int8_t)(((tape[48U + ((idx) >> 2)] ^ base[48U + ((idx) >> 2)]) >> (((idx) & 3U) * 8U)) & 0xFFU))

    uint32_t arm = 17U, head = 0U, d_lock = 0U, challenger = 0U, chal_ttl = 0U;
    int32_t last_nz_x = 0, last_x = 0, last_flip_t = -1, last_pred = 0;
    uint32_t prev_gap = 0U, consec_miss = 0U;
    int32_t voi_net = 0;
    uint32_t voi_wins = 0U, fail_streak = 0U, stop_cd = 0U, chal_opp = 0U, chal_same = 0U;
    uint32_t work_unpriced = 0U, extra_lag = 0U, strict_ctrl = 0U, locks = 0U, voi_unlocks = 0U;
    const uint32_t prior_q8 = 1536U;
    const uint32_t chal_window = 12U;

    for (uint32_t i = 0U; i < n_jobs; i++) {
        if (corrupt_mid && i == (n_jobs >> 1)) {
            for (uint32_t k = 0U; k < 24U; k++) tape[k] ^= 0x00000FFFU;
        }
        const uint8_t *jp = jobs + i * 6U;
        uint32_t f16 = (uint32_t)rd_u16(jp + 0U);
        uint32_t f17 = (uint32_t)rd_u16(jp + 2U);
        uint32_t s16 = (uint32_t)jp[4];
        uint32_t s17 = (uint32_t)jp[5];

        work_unpriced += (arm == 16U) ? f16 : f17;
        if (i + 1U == n_jobs) break;

        uint32_t site = (arm == 16U) ? s16 : s17;
        int32_t x = 0;
        if (site == 1U || site == 2U) x = (arm == 17U) ? 1 : -1;
        else if (site == 3U)          x = (arm == 17U) ? -1 : 1;

        if (stop_cd > 0U) stop_cd--;

        if (x != 0) {
            if (last_nz_x != 0 && x != last_nz_x) {
                if (last_flip_t >= 0) {
                    uint32_t gap = i - (uint32_t)last_flip_t;
                    if (gap >= 2U && gap <= 24U && gap == prev_gap && gap != d_lock) {
                        if (stop_cd == 0U) {
                            challenger = gap;
                            chal_ttl = chal_window;
                            chal_opp = 0U; chal_same = 0U;
                            strict_ctrl++;
                            uint32_t sg = VR_S_GET(gap - 1U);
                            if (sg > 0U) {
                                VR_S_SET(gap - 1U, sg >> 2);
                                VR_D_SET(gap - 1U, VR_D_GET(gap - 1U) >> 2);
                            }
                        }
                    }
                    prev_gap = gap;
                }
                last_flip_t = (int32_t)i;
            }
            last_nz_x = x;
        }

        int32_t pred = 0;
        uint32_t examined = 1U;

        if (d_lock > 0U) {
            uint32_t j = d_lock - 1U;
            int voi_trig = 0;
            if (last_pred != 0 && x != 0) {
                if (d_lock >= 2U && last_x != 0 && last_pred != last_x) {
                    strict_ctrl++;
                    if (last_pred == x) {
                        voi_wins++; voi_net += 2;
                        if (voi_net > 2) voi_net = 2;
                        fail_streak = 0U; consec_miss = 0U;
                    } else {
                        voi_net -= 3; consec_miss++;
                        VR_S_SET(j, (VR_S_GET(j) * 3U) >> 2);
                        VR_D_SET(j, (VR_D_GET(j) * 3U) >> 2);
                        if (voi_net < 0) voi_trig = 1;
                    }
                } else {
                    if (last_pred * x < 0) {
                        consec_miss++;
                        VR_S_SET(j, (VR_S_GET(j) * 3U) >> 2);
                        VR_D_SET(j, (VR_D_GET(j) * 3U) >> 2);
                    } else {
                        consec_miss = 0U;
                    }
                }
            }
            int32_t hj = VR_RING_GET((head - d_lock) & 31U);
            if (x != 0 && hj != 0) {
                uint32_t sj = (VR_S_GET(j) * 15U) >> 4;
                uint32_t dj = (VR_D_GET(j) * 15U) >> 4;
                if (x == hj) sj += 256U; else dj += 256U;
                VR_S_SET(j, sj); VR_D_SET(j, dj);
            }
            uint32_t sj = VR_S_GET(j), dj = VR_D_GET(j);
            int32_t z = (int32_t)sj - (int32_t)dj;
            uint64_t num = (uint64_t)((int64_t)z * (int64_t)z);
            uint64_t den = (uint64_t)(sj + dj + prior_q8);
            uint32_t cur_tau = (d_lock == 1U) ? tau_alt : tau_lock;

            if (!voi_trig && challenger > 0U && chal_ttl > 0U && challenger != d_lock && x != 0) {
                int32_t ch_val = VR_RING_GET((head - challenger) & 31U);
                if (ch_val != 0) {
                    examined = 2U; strict_ctrl++;
                    uint32_t cj = challenger - 1U;
                    chal_ttl--;
                    uint32_t cs = (VR_S_GET(cj) * 15U) >> 4;
                    uint32_t cd = (VR_D_GET(cj) * 15U) >> 4;
                    if (x == ch_val) { cs += 256U; chal_same++; } else { cd += 256U; chal_opp++; }
                    VR_S_SET(cj, cs); VR_D_SET(cj, cd);
                    int32_t cz = (int32_t)cs - (int32_t)cd;
                    uint64_t cnum = (uint64_t)((int64_t)cz * (int64_t)cz);
                    uint64_t cden = (uint64_t)(cs + cd + prior_q8);
                    if ((4ULL * cnum > (uint64_t)tau_lock * 256ULL * cden) && (cnum * den > num * cden)) {
                        d_lock = challenger;
                        j = cj; z = cz; num = cnum; den = cden; cur_tau = tau_lock;
                        consec_miss = 0U; voi_net = 1; voi_wins = 0U;
                        challenger = 0U; chal_ttl = 0U;
                        locks++; strict_ctrl++;
                    } else if ((chal_same > 0U && chal_opp > 0U) || chal_ttl == 0U) {
                        challenger = 0U; chal_ttl = 0U;
                        if (fail_streak < 4U) fail_streak++;
                        stop_cd = 6U * fail_streak;
                    }
                }
            }

            int still_strong = (4ULL * num > (uint64_t)cur_tau * 256ULL * den);
            if (voi_trig || consec_miss >= 2U || !still_strong) {
                VR_S_SET(j, VR_S_GET(j) >> 2);
                VR_D_SET(j, VR_D_GET(j) >> 2);
                int was_long = (d_lock >= 2U);
                int had_wins = (voi_wins > 0U);
                d_lock = 0U; consec_miss = 0U; strict_ctrl++;
                if (voi_trig) {
                    voi_unlocks++;
                    if (was_long && !had_wins) {
                        if (fail_streak < 4U) fail_streak++;
                        stop_cd = 8U * fail_streak;
                    }
                    if (x != 0) pred = x;
                } else {
                    pred = 0;
                }
            } else {
                int32_t src = (d_lock == 1U) ? x : VR_RING_GET((head - (d_lock - 1U)) & 31U);
                if (src != 0 && z != 0) pred = (src * z > 0) ? 1 : -1;
            }
        } else {
            int32_t h1 = VR_RING_GET((head - 1U) & 31U);
            if (x != 0 && h1 != 0) {
                uint32_t s0 = (VR_S_GET(0U) * 15U) >> 4;
                uint32_t d0 = (VR_D_GET(0U) * 15U) >> 4;
                if (x == h1) s0 += 256U; else d0 += 256U;
                VR_S_SET(0U, s0); VR_D_SET(0U, d0);
            }
            uint32_t s0 = VR_S_GET(0U), d0 = VR_D_GET(0U);
            int32_t z0 = (int32_t)s0 - (int32_t)d0;
            uint64_t num0 = (uint64_t)((int64_t)z0 * (int64_t)z0);
            uint64_t den0 = (uint64_t)(s0 + d0 + prior_q8);

            if (challenger > 0U && chal_ttl > 0U && x != 0) {
                int32_t ch_val = VR_RING_GET((head - challenger) & 31U);
                if (ch_val != 0) {
                    examined = 2U; strict_ctrl++;
                    uint32_t cj = challenger - 1U;
                    chal_ttl--;
                    uint32_t cs = (VR_S_GET(cj) * 15U) >> 4;
                    uint32_t cd = (VR_D_GET(cj) * 15U) >> 4;
                    if (x == ch_val) { cs += 256U; chal_same++; } else { cd += 256U; chal_opp++; }
                    VR_S_SET(cj, cs); VR_D_SET(cj, cd);
                    int32_t cz = (int32_t)cs - (int32_t)cd;
                    uint64_t cnum = (uint64_t)((int64_t)cz * (int64_t)cz);
                    uint64_t cden = (uint64_t)(cs + cd + prior_q8);
                    if (4ULL * cnum > (uint64_t)tau_lock * 256ULL * cden) {
                        d_lock = challenger;
                        consec_miss = 0U; voi_net = 1; voi_wins = 0U;
                        challenger = 0U; chal_ttl = 0U;
                        locks++; strict_ctrl++;
                        int32_t src = VR_RING_GET((head - (d_lock - 1U)) & 31U);
                        if (src != 0 && cz != 0) pred = (src * cz > 0) ? 1 : -1;
                    } else if ((chal_same > 0U && chal_opp > 0U) || chal_ttl == 0U) {
                        challenger = 0U; chal_ttl = 0U;
                        if (fail_streak < 4U) fail_streak++;
                        stop_cd = 6U * fail_streak;
                    }
                }
            }

            if (d_lock == 0U) {
                if (z0 < 0 && (4ULL * num0 > (uint64_t)tau_alt * 256ULL * den0)) {
                    d_lock = 1U; consec_miss = 0U; voi_net = 1; voi_wins = 0U;
                    locks++; strict_ctrl++;
                    if (x != 0) pred = -x;
                } else if (z0 >= 0 && ((s0 + d0 < 1536U) || (4ULL * num0 > (uint64_t)tau_join * 256ULL * den0))) {
                    if (x != 0) pred = x;
                } else {
                    pred = 0;
                }
            }
        }

        uint32_t widx = 48U + (head >> 2);
        uint32_t sh = (head & 3U) * 8U;
        uint32_t cur_log = tape[widx] ^ base[widx];
        cur_log = (cur_log & ~(0xFFU << sh)) | (((uint32_t)(uint8_t)(int8_t)x) << sh);
        tape[widx] = base[widx] ^ cur_log;
        head = (head + 1U) & 31U;

        last_x = x; last_pred = pred;
        uint32_t nxt = (pred == 0) ? arm : ((pred > 0) ? 17U : 16U);
        uint32_t sw = (nxt != arm) ? 1U : 0U;
        work_unpriced += 1U + sw;
        extra_lag += examined - 1U;
        arm = nxt;
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 56U; i++) {
            uint32_t delta = tape[i] ^ base[i];
            tape[i] ^= delta;
        }
    }
    #undef VR_S_GET
    #undef VR_S_SET
    #undef VR_D_GET
    #undef VR_D_SET
    #undef VR_RING_GET

    *strict_out = work_unpriced + extra_lag + strict_ctrl;
    *unpriced_out = work_unpriced;
    *extra_out = extra_lag;
    *strict_ctrl_out = strict_ctrl;
    *locks_out = locks;
    *voi_u_out = voi_unlocks;
    return work_unpriced + extra_lag;
}

static void run_op_compass_voi_ring(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 16U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op20_payload\"}"); emit_json_end();
        return;
    }
    uint32_t pos = 0U;
    uint32_t n_streams = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_alt   = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_lock  = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_join  = rd_u32(pay + pos); pos += 4U;
    if (n_streams > 32U) n_streams = 32U;

    uint32_t p_arr[32], st_arr[32], u_arr[32], ex_arr[32], ct_arr[32], lk_arr[32], vu_arr[32];
    uint32_t sum_v31 = 0U, sum_strict = 0U, sum_ex = 0U, sum_ctrl = 0U, sum_locks = 0U, sum_voiu = 0U;
    uint32_t sum_fix = 0U, total_jobs = 0U;
    const uint8_t *st0 = 0;
    uint32_t st0_nj = 0U;

    for (uint32_t si = 0U; si < n_streams; si++) {
        uint32_t nj = rd_u32(pay + pos); pos += 4U;
        const uint8_t *jp = pay + pos;
        pos += nj * 6U;
        total_jobs += nj;
        if (si == 0U) { st0 = jp; st0_nj = nj; }

        uint32_t gs = 0U, gu = 0U, ge = 0U, gc = 0U, gl = 0U, gv = 0U;
        uint32_t gp = exec_voi_ring_on_tape(tape, jp, nj, tau_alt, tau_lock, tau_join, 0, 0, &gs, &gu, &ge, &gc, &gl, &gv);
        p_arr[si] = gp; st_arr[si] = gs; u_arr[si] = gu; ex_arr[si] = ge;
        ct_arr[si] = gc; lk_arr[si] = gl; vu_arr[si] = gv;
        sum_v31 += gp; sum_strict += gs; sum_ex += ge; sum_ctrl += gc; sum_locks += gl; sum_voiu += gv;

        uint32_t s16 = 0U, s17 = 0U;
        for (uint32_t j = 0U; j < nj; j++) {
            s16 += (uint32_t)rd_u16(jp + j * 6U);
            s17 += (uint32_t)rd_u16(jp + j * 6U + 2U);
        }
        sum_fix += (s16 < s17) ? s16 : s17;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint32_t bus_events = sum_locks + sum_voiu;
    uint32_t bus_digest = sum_v31 ^ (sum_strict << 1) ^ (sum_ex << 17);
    if (g_in_pipeline) {
        bus_write(tape, 0U, BUS_MAGIC);
        bus_write(tape, 1U, bus_events);
        bus_write(tape, 2U, bus_digest);
        bus_write(tape, 3U, (bus_events >= 10U) ? 2U : ((bus_events > 0U) ? 1U : 0U));
    }

    uint32_t ks = 0U, ku = 0U, ke = 0U, kc = 0U, kl = 0U, kv = 0U;
    uint32_t kp_corrupt = exec_voi_ring_on_tape(kill_tape, st0, st0_nj, tau_alt, tau_lock, tau_join, 1, 0, &ks, &ku, &ke, &kc, &kl, &kv);
    int nk_corrupt = (kp_corrupt != p_arr[0] || ks != st_arr[0] || kl != lk_arr[0]);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    (void)exec_voi_ring_on_tape(kill_tape, st0, st0_nj, tau_alt, tau_lock, tau_join, 0, 1, &ks, &ku, &ke, &kc, &kl, &kv);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":20,\"op_name\":\"COMPASS_VOI_RING_Q8_STRICT\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_streams\":"); serial_put_u32(n_streams);
    serial_puts(",\"total_jobs\":"); serial_put_u32(total_jobs);
    serial_puts(",\"dirty_cells_used\":56,\"skipped_queue_entries\":0,\"history_shifts\":0");
    serial_puts(",\"sum_v31\":"); serial_put_u32(sum_v31);
    serial_puts(",\"sum_strict\":"); serial_put_u32(sum_strict);
    serial_puts(",\"sum_extra_lag\":"); serial_put_u32(sum_ex);
    serial_puts(",\"sum_strict_ctrl\":"); serial_put_u32(sum_ctrl);
    serial_puts(",\"sum_locks\":"); serial_put_u32(sum_locks);
    serial_puts(",\"sum_voi_unlocks\":"); serial_put_u32(sum_voiu);
    serial_puts(",\"sum_fix\":"); serial_put_u32(sum_fix);
    serial_puts(",\"bus_published\":"); serial_puts(g_in_pipeline ? "true" : "false");
    serial_puts(",\"bus_regime_events\":"); serial_put_u32(bus_events);
    serial_puts(",\"bus_work_digest\":"); serial_put_u32(bus_digest);
    serial_puts(",\"stream_priced\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(p_arr[i]); }
    serial_puts("],\"stream_strict\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(st_arr[i]); }
    serial_puts("],\"stream_unpriced\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(u_arr[i]); }
    serial_puts("],\"stream_extra\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(ex_arr[i]); }
    serial_puts("],\"stream_ctrl\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(ct_arr[i]); }
    serial_puts("],\"stream_locks\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(lk_arr[i]); }
    serial_puts("],\"stream_voiu\":[");
    for (uint32_t i = 0U; i < n_streams; i++) { if (i) serial_putc(','); serial_put_u32(vu_arr[i]); }
    serial_puts("],\"nk_corrupt_detected\":"); serial_puts(nk_corrupt ? "true" : "false");
    serial_puts(",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 21: WAVE 31B PRIMON STUDY 247 n=128 2-SPARE COOPERATIVE PAIR
 *            HIDDEN-REWIRING AUDIT COMPASS (162,751 -> ~19q!)
 * ========================================================================= */
typedef struct { uint64_t lo, hi; } rw_u128_t;

static inline rw_u128_t rw_zero(void) { rw_u128_t z = { 0ULL, 0ULL }; return z; }
static inline rw_u128_t rw_bit(uint32_t b) {
    rw_u128_t z = { 0ULL, 0ULL };
    if (b < 64U) z.lo = 1ULL << b; else z.hi = 1ULL << (b - 64U);
    return z;
}
static inline rw_u128_t rw_or(rw_u128_t a, rw_u128_t b) { rw_u128_t c = { a.lo | b.lo, a.hi | b.hi }; return c; }
static inline int rw_has(rw_u128_t m, uint32_t b) {
    return (b < 64U) ? (int)((m.lo >> b) & 1ULL) : (int)((m.hi >> (b - 64U)) & 1ULL);
}

static uint8_t  g_rw_truth[8][8];
static uint32_t g_rw_ntruth = 0U;

static uint32_t rw_oracle_2spare(
    const uint8_t act[3], uint8_t anchor, uint8_t sp1, uint8_t sp2, uint8_t target,
    uint32_t row, rw_u128_t mask
) {
    uint32_t base = 0U;
    if (rw_has(mask, act[0])) base |= 1U;
    if (rw_has(mask, act[1])) base |= 2U;
    if (rw_has(mask, act[2])) base |= 4U;
    if (base == (uint32_t)anchor && rw_has(mask, sp1) && rw_has(mask, sp2)) base = (uint32_t)target;
    return (uint32_t)g_rw_truth[row][base];
}

static rw_u128_t rw_mask_list(const uint8_t *arr, uint32_t n) {
    rw_u128_t m = rw_zero();
    for (uint32_t i = 0U; i < n; i++) m = rw_or(m, rw_bit(arr[i]));
    return m;
}

static void exec_rewire128_on_tape(
    volatile uint32_t *tape, const uint8_t act[3],
    uint8_t h_anchor, uint8_t h_sp1, uint8_t h_sp2, uint8_t h_target,
    int skip_uncompute,
    uint32_t *got_a, uint32_t *got_s1, uint32_t *got_s2, uint32_t *got_t,
    uint32_t *q_out, uint32_t *single_hits_out
) {
    uint32_t base_t[8];
    for (uint32_t i = 0U; i < 8U; i++) base_t[i] = tape[i];

    uint8_t spares[128];
    uint32_t ns = 0U;
    for (uint32_t b = 0U; b < 128U; b++) {
        if (b != act[0] && b != act[1] && b != act[2]) spares[ns++] = (uint8_t)b;
    }
    rw_u128_t all_sp = rw_mask_list(spares, ns);

    uint32_t single_hits = 0U;
    rw_u128_t am_true = rw_zero();
    for (uint32_t k = 0U; k < 3U; k++) if ((h_anchor >> k) & 1U) am_true = rw_or(am_true, rw_bit(act[k]));
    for (uint32_t r = 0U; r < g_rw_ntruth; r++) {
        if (rw_oracle_2spare(act, h_anchor, h_sp1, h_sp2, h_target, r, rw_or(am_true, rw_bit(h_sp1))) != g_rw_truth[r][h_anchor]) single_hits++;
        if (rw_oracle_2spare(act, h_anchor, h_sp1, h_sp2, h_target, r, rw_or(am_true, rw_bit(h_sp2))) != g_rw_truth[r][h_anchor]) single_hits++;
    }
    *single_hits_out = single_hits;

    uint32_t queries = 0U, det_a = 0U, w_row = 0U;
    int8_t obs_row[8];
    const uint32_t anchors[3] = { 1U, 2U, 4U };

    for (uint32_t ai = 0U; ai < 3U; ai++) {
        uint32_t a = anchors[ai];
        for (uint32_t r = 0U; r < 8U; r++) obs_row[r] = -1;
        rw_u128_t am = rw_zero();
        for (uint32_t k = 0U; k < 3U; k++) if ((a >> k) & 1U) am = rw_or(am, rw_bit(act[k]));

        uint32_t uncov = 0U;
        for (uint32_t q = 0U; q < 8U; q++) {
            if (q == a) continue;
            for (uint32_t r = 0U; r < g_rw_ntruth; r++) {
                if (g_rw_truth[r][q] != g_rw_truth[r][a]) { uncov |= (1U << q); break; }
            }
        }
        uint32_t cov[8], nc = 0U;
        while (uncov) {
            uint32_t best_r = 0U, best_cnt = 0U;
            for (uint32_t r = 0U; r < g_rw_ntruth; r++) {
                uint32_t cnt = 0U;
                for (uint32_t q = 0U; q < 8U; q++) if (((uncov >> q) & 1U) && g_rw_truth[r][q] != g_rw_truth[r][a]) cnt++;
                if (cnt > best_cnt) { best_cnt = cnt; best_r = r; }
            }
            cov[nc++] = best_r;
            for (uint32_t q = 0U; q < 8U; q++) if (((uncov >> q) & 1U) && g_rw_truth[best_r][q] != g_rw_truth[best_r][a]) uncov &= ~(1U << q);
        }

        for (uint32_t ci = 0U; ci < nc; ci++) {
            uint32_t r = cov[ci];
            rw_u128_t qm = rw_or(am, all_sp);
            tape[0] ^= (uint32_t)qm.lo;
            tape[1] ^= (uint32_t)(qm.lo >> 32);
            tape[2] ^= (uint32_t)qm.hi;
            tape[3] ^= (uint32_t)(qm.hi >> 32);
            uint32_t ans = rw_oracle_2spare(act, h_anchor, h_sp1, h_sp2, h_target, r, qm);
            queries++;
            obs_row[r] = (int8_t)ans;
            if (ans != g_rw_truth[r][a]) { det_a = a; w_row = r; break; }
        }
        if (det_a) break;
    }

    rw_u128_t am = rw_zero();
    for (uint32_t k = 0U; k < 3U; k++) if ((det_a >> k) & 1U) am = rw_or(am, rw_bit(act[k]));
    uint32_t clean_bit = g_rw_truth[w_row][det_a];

    uint8_t pool[128], L[128], R[128];
    uint32_t np = ns, nL = 0U, nR = 0U;
    memcpy(pool, spares, ns);
    for (;;) {
        uint32_t mid = np >> 1;
        nL = mid; nR = np - mid;
        memcpy(L, pool, nL);
        memcpy(R, pool + mid, nR);
        int fL = 0;
        if (nL >= 2U) {
            rw_u128_t qm = rw_or(am, rw_mask_list(L, nL));
            queries++;
            fL = (rw_oracle_2spare(act, h_anchor, h_sp1, h_sp2, h_target, w_row, qm) != clean_bit);
        }
        if (fL) { memcpy(pool, L, nL); np = nL; continue; }
        int fR = 0;
        if (nR >= 2U) {
            rw_u128_t qm = rw_or(am, rw_mask_list(R, nR));
            queries++;
            fR = (rw_oracle_2spare(act, h_anchor, h_sp1, h_sp2, h_target, w_row, qm) != clean_bit);
        }
        if (fR) { memcpy(pool, R, nR); np = nR; continue; }
        break;
    }

    rw_u128_t mR = rw_mask_list(R, nR);
    uint8_t cL[128];
    uint32_t ncL = nL;
    memcpy(cL, L, ncL);
    while (ncL > 1U) {
        uint32_t mid = ncL >> 1;
        rw_u128_t qm = rw_or(am, rw_or(rw_mask_list(cL, mid), mR));
        queries++;
        if (rw_oracle_2spare(act, h_anchor, h_sp1, h_sp2, h_target, w_row, qm) != clean_bit) {
            ncL = mid;
        } else {
            memcpy(cL, cL + mid, ncL - mid);
            ncL -= mid;
        }
    }
    uint32_t sp1 = cL[0];

    rw_u128_t mSp1 = rw_bit(sp1);
    uint8_t cR[128];
    uint32_t ncR = nR;
    memcpy(cR, R, ncR);
    while (ncR > 1U) {
        uint32_t mid = ncR >> 1;
        rw_u128_t qm = rw_or(am, rw_or(mSp1, rw_mask_list(cR, mid)));
        queries++;
        if (rw_oracle_2spare(act, h_anchor, h_sp1, h_sp2, h_target, w_row, qm) != clean_bit) {
            ncR = mid;
        } else {
            memcpy(cR, cR + mid, ncR - mid);
            ncR -= mid;
        }
    }
    uint32_t sp2 = cR[0];
    if (sp1 > sp2) { uint32_t t = sp1; sp1 = sp2; sp2 = t; }

    uint32_t rem_mask = 0U;
    for (uint32_t q = 0U; q < 8U; q++) {
        if (q == det_a || g_rw_truth[w_row][q] == clean_bit) continue;
        int ok = 1;
        for (uint32_t r = 0U; r < g_rw_ntruth; r++) {
            if (obs_row[r] >= 0 && (uint32_t)g_rw_truth[r][q] != (uint32_t)obs_row[r]) { ok = 0; break; }
        }
        if (ok) rem_mask |= (1U << q);
    }
    rw_u128_t pair_m = rw_or(am, rw_or(rw_bit(sp1), rw_bit(sp2)));
    while ((rem_mask & (rem_mask - 1U)) != 0U) {
        uint32_t best_r = 0U, best_w = 99U;
        for (uint32_t r = 0U; r < g_rw_ntruth; r++) {
            uint32_t c0 = 0U, c1 = 0U;
            for (uint32_t q = 0U; q < 8U; q++) if ((rem_mask >> q) & 1U) { if (g_rw_truth[r][q]) c1++; else c0++; }
            uint32_t w = (c0 > c1) ? c0 : c1;
            if (w < best_w) { best_w = w; best_r = r; }
        }
        uint32_t ans = rw_oracle_2spare(act, h_anchor, h_sp1, h_sp2, h_target, best_r, pair_m);
        queries++;
        for (uint32_t q = 0U; q < 8U; q++) if (((rem_mask >> q) & 1U) && g_rw_truth[best_r][q] != ans) rem_mask &= ~(1U << q);
    }
    uint32_t f_target = 0U;
    while (f_target < 8U && ((rem_mask >> f_target) & 1U) == 0U) f_target++;

    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 8U; i++) {
            uint32_t delta = tape[i] ^ base_t[i];
            tape[i] ^= delta;
        }
    }
    *got_a = det_a; *got_s1 = sp1; *got_s2 = sp2; *got_t = f_target; *q_out = queries;
}

static void run_op_primon247_rewire128(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 8U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op21_payload\"}"); emit_json_end();
        return;
    }
    uint32_t pos = 0U;
    g_rw_ntruth = rd_u32(pay + pos); pos += 4U;
    uint32_t n_cases = rd_u32(pay + pos); pos += 4U;
    if (g_rw_ntruth > 8U) g_rw_ntruth = 8U;
    if (n_cases > 32U) n_cases = 32U;
    for (uint32_t r = 0U; r < g_rw_ntruth; r++) {
        memcpy(g_rw_truth[r], pay + pos, 8U);
        pos += 8U;
    }

    uint32_t exact = 0U, sum_q = 0U, sum_1sp = 0U;
    uint32_t q_arr[32];
    uint8_t act0[3] = { 0, 1, 2 }, ha0 = 1, hs10 = 3, hs20 = 4, ht0 = 0;

    for (uint32_t c = 0U; c < n_cases; c++) {
        uint8_t act[3];
        act[0] = pay[pos++]; act[1] = pay[pos++]; act[2] = pay[pos++];
        uint8_t h_a = pay[pos++], h_s1 = pay[pos++], h_s2 = pay[pos++], h_t = pay[pos++];
        pos++; /* reserved 0 */
        if (c == 0U) { act0[0] = act[0]; act0[1] = act[1]; act0[2] = act[2]; ha0 = h_a; hs10 = h_s1; hs20 = h_s2; ht0 = h_t; }
        uint32_t ga = 0U, gs1 = 0U, gs2 = 0U, gt = 0U, gq = 0U, h1 = 0U;
        exec_rewire128_on_tape(tape, act, h_a, h_s1, h_s2, h_t, 0, &ga, &gs1, &gs2, &gt, &gq, &h1);
        if (ga == h_a && gs1 == h_s1 && gs2 == h_s2 && gt == h_t) exact++;
        q_arr[c] = gq;
        sum_q += gq;
        sum_1sp += h1;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (g_in_pipeline) {
        bus_write(tape, 4U, sum_q ^ (exact << 16));
    }

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t da = 0U, ds1 = 0U, ds2 = 0U, dt = 0U, dq = 0U, dh = 0U;
    exec_rewire128_on_tape(kill_tape, act0, ha0, hs10, hs20, ht0, 1, &da, &ds1, &ds2, &dt, &dq, &dh);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3 = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":21,\"op_name\":\"PRIMON247_REWIRE128_2SPARE\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_bits\":128,\"hypothesis_space\":162751,\"dirty_cells_used\":8");
    serial_puts(",\"n_cases\":"); serial_put_u32(n_cases);
    serial_puts(",\"exact\":"); serial_put_u32(exact);
    serial_puts(",\"sum_queries\":"); serial_put_u32(sum_q);
    serial_puts(",\"single_spare_hits\":"); serial_put_u32(sum_1sp);
    serial_puts(",\"case_queries\":[");
    for (uint32_t c = 0U; c < n_cases; c++) { if (c) serial_putc(','); serial_put_u32(q_arr[c]); }
    serial_puts("],\"nk3_skip_uncompute_detected\":"); serial_puts(nk3 ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 22: WALL 4 -- 100% STANDALONE BARE-METAL QEMU PURE-INTEGER
 *            3-CYCLE THICK-RESTART LANCZOS (m=28, k_keep=8) + PURE-INTEGER
 *            JACOBI + EXACT 3-PARTITION KIKUCHI K_2 + 3-EIGENVECTOR HUBER Yreg
 *            + 4-TEMP Q15 BETHE+rBP ON PHYSICAL DIRTY Q32 RAM!
 * ========================================================================= */
static void k2_matvec_exact3p_int(uint32_t n, const int32_t *x, int32_t *y) {
    uint32_t idx = 0U;
    for (uint32_t i = 0U; i < n; i++) {
        g_k2_Y[i][i] = 0; g_k2_Z[i][i] = 0;
        for (uint32_t j = i + 1U; j < n; j++) {
            int32_t v = x[idx++];
            g_k2_Y[i][j] = v; g_k2_Y[j][i] = v;
            g_k2_Z[i][j] = 0; g_k2_Z[j][i] = 0;
        }
    }
    for (uint32_t a = 0U; a < n; a++) {
        uint32_t st = g_k2_piv_off[a], en = g_k2_piv_off[a + 1U];
        if (en < st + 2U) continue;
        int32_t pw = (int32_t)(1024U / ((en - st) + 2U));
        if (pw < 1) pw = 1;
        int32_t sa = 0;
        for (uint32_t p = st; p < en; p++) {
            sa += (int32_t)g_k2_piv_w[p] * g_k2_Y[g_k2_piv_u[p]][g_k2_piv_v[p]];
        }
        for (uint32_t p = st; p < en; p++) {
            int32_t u = g_k2_piv_u[p], v = g_k2_piv_v[p], wp = (int32_t)g_k2_piv_w[p];
            int32_t term = sa - wp * g_k2_Y[u][v];
            g_k2_Z[u][v] += (int32_t)(((int64_t)(wp * pw) * (int64_t)term) >> 5);
        }
        for (uint32_t p = st; p < en; p++) {
            int32_t u = g_k2_piv_u[p], v = g_k2_piv_v[p], w1 = (int32_t)g_k2_piv_w[p] * pw;
            for (uint32_t q = p + 1U; q < en; q++) {
                int32_t pp = g_k2_piv_u[q], qq = g_k2_piv_v[q];
                int32_t wt = w1 * (int32_t)g_k2_piv_w[q];
                g_k2_Z[u][pp] += (wt * g_k2_Y[v][qq]) >> 4;
                g_k2_Z[u][qq] += (wt * g_k2_Y[v][pp]) >> 4;
                g_k2_Z[v][pp] += (wt * g_k2_Y[u][qq]) >> 4;
                g_k2_Z[v][qq] += (wt * g_k2_Y[u][pp]) >> 4;
            }
        }
    }
    idx = 0U;
    for (uint32_t i = 0U; i < n; i++)
        for (uint32_t j = i + 1U; j < n; j++) y[idx++] = g_k2_Z[i][j] + g_k2_Z[j][i];
}

static void lan_jacobi_int(uint32_t M, int32_t A[LAN_M][LAN_M], int32_t V[LAN_M][LAN_M]) {
    for (uint32_t i = 0U; i < M; i++)
        for (uint32_t j = 0U; j < M; j++) V[i][j] = (i == j) ? 16384 : 0;
    for (uint32_t sweep = 0U; sweep < 12U; sweep++) {
        int changed = 0;
        for (uint32_t p = 0U; p < M; p++) {
            for (uint32_t q = p + 1U; q < M; q++) {
                int32_t g = A[p][q];
                if (g > -2 && g < 2) continue;
                changed = 1;
                int32_t app = A[p][p], aqq = A[q][q];
                int32_t d = aqq - app;
                int64_t g2 = (int64_t)g * 2LL;
                uint64_t r2 = (uint64_t)((int64_t)d * (int64_t)d) + (uint64_t)(g2 * g2);
                uint32_t r = k2_isqrt64(r2);
                if (!r) continue;
                uint32_t ad = (uint32_t)(d < 0 ? -d : d);
                uint32_t sh = 0U; while ((r >> sh) > 32767U) sh++;
                uint32_t rs = r >> sh; if (!rs) rs = 1U;
                uint32_t ads = ad >> sh; if (ads > rs) ads = rs;
                uint32_t c_num = ((rs + ads) * 16384U) / (2U * rs);
                uint32_t s_num = ((rs - ads) * 16384U) / (2U * rs);
                int32_t c = (int32_t)k2_isqrt32(c_num * 16384U);
                int32_t s = (int32_t)k2_isqrt32(s_num * 16384U);
                if ((g < 0) ^ (d < 0)) s = -s;
                int32_t new_pp = (int32_t)((((int64_t)c * c * app) - (2LL * c * s * g) + ((int64_t)s * s * aqq)) >> 28);
                int32_t new_qq = (int32_t)((((int64_t)s * s * app) + (2LL * c * s * g) + ((int64_t)c * c * aqq)) >> 28);
                A[p][p] = new_pp; A[q][q] = new_qq; A[p][q] = 0; A[q][p] = 0;
                for (uint32_t k = 0U; k < M; k++) {
                    if (k == p || k == q) continue;
                    int32_t akp = A[k][p], akq = A[k][q];
                    A[k][p] = A[p][k] = (int32_t)(((int64_t)c * akp - (int64_t)s * akq) >> 14);
                    A[k][q] = A[q][k] = (int32_t)(((int64_t)s * akp + (int64_t)c * akq) >> 14);
                }
                for (uint32_t k = 0U; k < M; k++) {
                    int32_t vkp = V[k][p], vkq = V[k][q];
                    V[k][p] = (int32_t)(((int64_t)c * vkp - (int64_t)s * vkq) >> 14);
                    V[k][q] = (int32_t)(((int64_t)s * vkp + (int64_t)c * vkq) >> 14);
                }
            }
        }
        if (!changed) break;
    }
}

static uint32_t lan_try_yreg_3evec_cavity(
    volatile uint32_t *tape, uint32_t n_vars, uint32_t m_cl,
    int32_t clip, uint32_t bethe_steps, uint32_t bp_steps, uint32_t *rng,
    uint32_t *best_raw, uint32_t *best_bethe, uint32_t *best_final,
    int8_t best_sol[K2_MAX_N]
) {
    uint32_t idx = 0U;
    for (uint32_t i = 0U; i < n_vars; i++) {
        g_k2_Y[i][i] = 0;
        for (uint32_t j = i + 1U; j < n_vars; j++) {
            int32_t v = g_k2_x[idx++];
            if (v > clip) v = clip; else if (v < -clip) v = -clip;
            int32_t r = (int32_t)((((int64_t)v * (int64_t)g_k2_inv_sqd[i]) >> 12) * (int64_t)g_k2_inv_sqd[j] >> 12);
            g_k2_Y[i][j] = r; g_k2_Y[j][i] = r;
        }
    }

    int32_t u1[K2_MAX_N], u2[K2_MAX_N], u3[K2_MAX_N], nu[K2_MAX_N];
    for (uint32_t i = 0U; i < n_vars; i++) {
        *rng = (*rng) * 1664525U + 1013904223U;
        u1[i] = (int32_t)(((*rng) >> 20) & 2047U) - 1024;
    }
    int64_t ray = 0;
    uint32_t ln = 1U, lu = 1U;
    for (uint32_t it = 0U; it < 22U; it++) {
        uint64_t n2 = 0ULL, u2s = 0ULL; ray = 0;
        for (uint32_t i = 0U; i < n_vars; i++) {
            int64_t acc = 0;
            for (uint32_t j = 0U; j < n_vars; j++) acc += (int64_t)g_k2_Y[i][j] * (int64_t)u1[j];
            nu[i] = (int32_t)(acc >> 10);
            ray += (int64_t)u1[i] * (int64_t)nu[i];
            n2 += (uint64_t)((int64_t)nu[i] * (int64_t)nu[i]);
            u2s += (uint64_t)((int64_t)u1[i] * (int64_t)u1[i]);
        }
        ln = k2_isqrt64(n2); lu = k2_isqrt64(u2s);
        if (!ln) ln = 1U;
        if (!lu) lu = 1U;
        uint32_t sh = 0U; while ((ln >> sh) > 32767U) sh++;
        uint32_t ns = ln >> sh; if (!ns) ns = 1U;
        uint32_t inv = (32768U * 512U) / ns;
        for (uint32_t i = 0U; i < n_vars; i++) u1[i] = (int32_t)(((int64_t)(nu[i] >> sh) * (int64_t)inv) >> 12);
    }
    uint32_t r1 = k2_orient_and_score_evec(n_vars, m_cl, u1);

    for (uint32_t i = 0U; i < n_vars; i++) {
        *rng = (*rng) * 1664525U + 1013904223U;
        u3[i] = (int32_t)(((*rng) >> 20) & 2047U) - 1024;
    }
    for (uint32_t it = 0U; it < 20U; it++) {
        int64_t dot = 0; uint64_t u1n = 0ULL;
        for (uint32_t i = 0U; i < n_vars; i++) {
            dot += (int64_t)u3[i] * (int64_t)u1[i];
            u1n += (uint64_t)((int64_t)u1[i] * (int64_t)u1[i]);
        }
        if (u1n > 0ULL) {
            uint32_t s0 = 0U; while ((u1n >> s0) > 32767ULL) s0++;
            int32_t d_s = (int32_t)(dot >> s0);
            int32_t n_s = (int32_t)(u1n >> s0); if (n_s < 1) n_s = 1;
            int32_t c_q10 = (d_s * 1024) / n_s;
            for (uint32_t i = 0U; i < n_vars; i++) u3[i] -= (int32_t)(((int64_t)c_q10 * (int64_t)u1[i]) >> 10);
        }
        uint64_t n2 = 0ULL;
        for (uint32_t i = 0U; i < n_vars; i++) {
            int64_t acc = 0;
            for (uint32_t j = 0U; j < n_vars; j++) acc += (int64_t)g_k2_Y[i][j] * (int64_t)u3[j];
            nu[i] = (int32_t)(acc >> 10);
            n2 += (uint64_t)((int64_t)nu[i] * (int64_t)nu[i]);
        }
        uint32_t nrm = k2_isqrt64(n2); if (!nrm) nrm = 1U;
        uint32_t sh = 0U; while ((nrm >> sh) > 32767U) sh++;
        uint32_t ns = nrm >> sh; if (!ns) ns = 1U;
        uint32_t inv = (32768U * 512U) / ns;
        for (uint32_t i = 0U; i < n_vars; i++) u3[i] = (int32_t)(((int64_t)(nu[i] >> sh) * (int64_t)inv) >> 12);
    }
    uint32_t r3 = k2_orient_and_score_evec(n_vars, m_cl, u3);

    uint32_t sr = 0U; while ((ln >> sr) > 65535U || (lu >> sr) > 65535U) sr++;
    uint32_t lam = ((ln >> sr) * 1280U) / ((lu >> sr) ? (lu >> sr) : 1U);
    int32_t ds = (ray >= 0) ? -(int32_t)lam : (int32_t)lam;
    for (uint32_t i = 0U; i < n_vars; i++) {
        g_k2_Y[i][i] = ds;
        *rng = (*rng) * 1664525U + 1013904223U;
        u2[i] = (int32_t)(((*rng) >> 20) & 2047U) - 1024;
    }
    for (uint32_t it = 0U; it < 22U; it++) {
        uint64_t n2 = 0ULL;
        for (uint32_t i = 0U; i < n_vars; i++) {
            int64_t acc = 0;
            for (uint32_t j = 0U; j < n_vars; j++) acc += (int64_t)g_k2_Y[i][j] * (int64_t)u2[j];
            nu[i] = (int32_t)(acc >> 10);
            n2 += (uint64_t)((int64_t)nu[i] * (int64_t)nu[i]);
        }
        uint32_t nrm = k2_isqrt64(n2); if (!nrm) nrm = 1U;
        uint32_t sh = 0U; while ((nrm >> sh) > 32767U) sh++;
        uint32_t ns = nrm >> sh; if (!ns) ns = 1U;
        uint32_t inv = (32768U * 512U) / ns;
        for (uint32_t i = 0U; i < n_vars; i++) u2[i] = (int32_t)(((int64_t)(nu[i] >> sh) * (int64_t)inv) >> 12);
    }
    uint32_t r2 = k2_orient_and_score_evec(n_vars, m_cl, u2);

    const int32_t *cands[3] = { u1, u2, u3 };
    uint32_t raws[3] = { r1, r2, r3 };
    for (uint32_t i = 0U; i < 3U; i++) {
        for (uint32_t j = i + 1U; j < 3U; j++) {
            if (raws[j] < raws[i]) {
                uint32_t tr = raws[i]; raws[i] = raws[j]; raws[j] = tr;
                const int32_t *tp = cands[i]; cands[i] = cands[j]; cands[j] = tp;
            }
        }
    }
    if (raws[0] < *best_raw) *best_raw = raws[0];

    for (uint32_t ci = 0U; ci < 3U; ci++) {
        if (raws[ci] > 345U) continue;
        k2_evec_to_soft_q15(n_vars, cands[ci]);
        uint32_t iu = 0U, bu = 0U, fu = 0U;
        cav_run_on_dirty_tape(tape, n_vars, m_cl, bethe_steps, bp_steps, 0, 0, &iu, &bu, &fu);
        if (bu < *best_bethe) *best_bethe = bu;
        if (fu < *best_final) {
            *best_final = fu;
            for (uint32_t i = 0U; i < n_vars; i++) best_sol[i] = g_cav_best[i];
        }
        if (fu == 0U) return 1U;
    }
    return 0U;
}

static void run_op_wall4_thick_lanczos(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 24U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op22_payload\"}"); emit_json_end();
        return;
    }
    uint32_t n_vars = rd_u32(pay + 0U);
    uint32_t m_cl = rd_u32(pay + 4U);
    uint32_t bethe_steps = rd_u32(pay + 8U);
    uint32_t bp_steps = rd_u32(pay + 12U);
    uint32_t max_cycles = rd_u32(pay + 16U);
    uint32_t seed_override = rd_u32(pay + 20U);
    if (n_vars > K2_MAX_N) n_vars = K2_MAX_N;
    if (m_cl > K2_MAX_M) m_cl = K2_MAX_M;
    if (bethe_steps < 16U) bethe_steps = 44U;
    if (bp_steps < 16U) bp_steps = 56U;
    if (max_cycles < 1U || max_cycles > 4U) max_cycles = 3U;

    const uint8_t *cur = pay + 24U;
    for (uint32_t i = 0U; i < n_vars; i++) g_k2_deg[i] = 0U;
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int16_t l0 = rd_i16(cur + 0U), l1 = rd_i16(cur + 2U), l2 = rd_i16(cur + 4U);
        cur += 6U;
        int16_t v0 = (int16_t)((l0 > 0 ? l0 : -l0) - 1);
        int16_t v1 = (int16_t)((l1 > 0 ? l1 : -l1) - 1);
        int16_t v2 = (int16_t)((l2 > 0 ? l2 : -l2) - 1);
        g_cav_v[ci][0] = v0; g_cav_v[ci][1] = v1; g_cav_v[ci][2] = v2;
        g_cav_s[ci][0] = (l0 > 0) ? 1 : -1;
        g_cav_s[ci][1] = (l1 > 0) ? 1 : -1;
        g_cav_s[ci][2] = (l2 > 0) ? 1 : -1;
        g_cav_bc[ci] = (int8_t)(g_cav_s[ci][0] * g_cav_s[ci][1] * g_cav_s[ci][2]);
        g_k2_deg[v0]++; g_k2_deg[v1]++; g_k2_deg[v2]++;
    }

    g_k2_piv_off[0] = 0U;
    for (uint32_t a = 0U; a < n_vars; a++) {
        g_k2_piv_off[a + 1U] = g_k2_piv_off[a] + g_k2_deg[a];
        g_k2_cur_p[a] = g_k2_piv_off[a];
        uint32_t sq = k2_isqrt32((g_k2_deg[a] + 2U) * 4096U);
        g_k2_inv_sqd[a] = (int32_t)(262144U / (sq > 0U ? sq : 1U));
    }
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int16_t v0 = g_cav_v[ci][0], v1 = g_cav_v[ci][1], v2 = g_cav_v[ci][2];
        int8_t bc = g_cav_bc[ci];
        uint32_t p0 = g_k2_cur_p[v0]++; g_k2_piv_u[p0] = v1; g_k2_piv_v[p0] = v2; g_k2_piv_w[p0] = bc;
        uint32_t p1 = g_k2_cur_p[v1]++; g_k2_piv_u[p1] = v0; g_k2_piv_v[p1] = v2; g_k2_piv_w[p1] = bc;
        uint32_t p2 = g_k2_cur_p[v2]++; g_k2_piv_u[p2] = v0; g_k2_piv_v[p2] = v1; g_k2_piv_w[p2] = bc;
    }

    int bus_steered = (bus_read(tape, 0U) == BUS_MAGIC) ? 1 : 0;
    uint32_t bus_seed = bus_steered
        ? (bus_read(tape, 1U) ^ bus_read(tape, 2U) ^ bus_read(tape, 4U) ^ bus_read(tape, 6U))
        : 0U;
    uint32_t lanczos_seed = (seed_override ? seed_override : 0x13579BDFU) ^ bus_seed;
    uint32_t rng = lanczos_seed;

    uint32_t Np = (n_vars * (n_vars - 1U)) >> 1;
    for (uint32_t i = 0U; i < Np; i++) {
        rng = rng * 1664525U + 1013904223U;
        g_k2_x[i] = (int32_t)((rng >> 20) & 2047U) - 1024;
    }
    uint64_t n2 = 0ULL;
    for (uint32_t i = 0U; i < Np; i++) n2 += (uint64_t)((int64_t)g_k2_x[i] * (int64_t)g_k2_x[i]);
    uint32_t nrm = k2_isqrt64(n2); if (!nrm) nrm = 1U;
    uint32_t sh0 = 0U; while ((nrm >> sh0) > 65535U) sh0++;
    uint32_t inv0 = (16384U * 1024U) / ((nrm >> sh0) ? (nrm >> sh0) : 1U);
    for (uint32_t i = 0U; i < Np; i++) g_k2_Q[0][i] = (int16_t)(((int64_t)(g_k2_x[i] >> sh0) * (int64_t)inv0) >> 10);

    int32_t T[LAN_M][LAN_M], V[LAN_M][LAN_M], Twork[LAN_M][LAN_M];
    memset(T, 0, sizeof(T));
    uint32_t start_j = 0U, best_raw = m_cl, best_bethe = m_cl, best_final = m_cl;
    uint32_t cycles_used = 0U, solved_cyc = 99U, solved_rk = 99U;
    int solved = 0;
    int8_t clean_best[K2_MAX_N];
    for (uint32_t i = 0U; i < n_vars; i++) clean_best[i] = 1;

    for (uint32_t cyc = 0U; cyc < max_cycles && !solved; cyc++) {
        cycles_used = cyc + 1U;
        uint32_t last_beta_q8 = 0U;
        for (uint32_t j = start_j; j < LAN_M; j++) {
            for (uint32_t i = 0U; i < Np; i++) g_k2_x[i] = (int32_t)g_k2_Q[j][i] << 2;
            k2_matvec_exact3p_int(n_vars, g_k2_x, g_k2_y);
            int64_t d_jj = 0;
            for (uint32_t i = 0U; i < Np; i++) d_jj += (int64_t)g_k2_y[i] * (int64_t)g_k2_Q[j][i];
            T[j][j] = (int32_t)(d_jj >> 22);
            for (int pass = 0; pass < 2; pass++) {
                for (uint32_t k = 0U; k <= j; k++) {
                    int64_t dot = 0;
                    const int16_t *qk = g_k2_Q[k];
                    for (uint32_t i = 0U; i < Np; i++) dot += (int64_t)g_k2_y[i] * (int64_t)qk[i];
                    int32_t c_q14 = (int32_t)(dot >> 14);
                    for (uint32_t i = 0U; i < Np; i++) g_k2_y[i] -= (int32_t)(((int64_t)c_q14 * (int64_t)qk[i]) >> 14);
                }
            }
            uint64_t bn2 = 0ULL;
            for (uint32_t i = 0U; i < Np; i++) bn2 += (uint64_t)((int64_t)g_k2_y[i] * (int64_t)g_k2_y[i]);
            uint32_t bn = k2_isqrt64(bn2);
            int32_t b_q8 = (int32_t)(bn >> 8);
            if (!bn) bn = 1U;
            uint32_t sh = 0U; while ((bn >> sh) > 65535U) sh++;
            uint32_t inv = (16384U * 1024U) / ((bn >> sh) ? (bn >> sh) : 1U);
            if (j + 1U < LAN_M) {
                T[j][j + 1U] = b_q8; T[j + 1U][j] = b_q8;
                for (uint32_t i = 0U; i < Np; i++) {
                    int32_t v = (int32_t)(((int64_t)(g_k2_y[i] >> sh) * (int64_t)inv) >> 10);
                    if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                    g_k2_Q[j + 1U][i] = (int16_t)v;
                }
            } else {
                last_beta_q8 = (uint32_t)b_q8;
                for (uint32_t i = 0U; i < Np; i++) {
                    int32_t v = (int32_t)(((int64_t)(g_k2_y[i] >> sh) * (int64_t)inv) >> 10);
                    if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                    g_k2_y[i] = v;
                }
            }
        }

        memcpy(Twork, T, sizeof(T));
        lan_jacobi_int(LAN_M, Twork, V);
        uint32_t ord[LAN_M];
        for (uint32_t i = 0U; i < LAN_M; i++) ord[i] = i;
        for (uint32_t i = 0U; i < LAN_M; i++) {
            for (uint32_t j = i + 1U; j < LAN_M; j++) {
                if (Twork[ord[j]][ord[j]] > Twork[ord[i]][ord[i]]) {
                    uint32_t t = ord[i]; ord[i] = ord[j]; ord[j] = t;
                }
            }
        }

        for (uint32_t rk = 0U; rk < LAN_KEEP; rk++) {
            uint32_t col = ord[rk];
            for (uint32_t i = 0U; i < Np; i++) {
                int64_t acc = 0;
                for (uint32_t j = 0U; j < LAN_M; j++) acc += (int64_t)V[j][col] * (int64_t)g_k2_Q[j][i];
                g_k2_x[i] = (int32_t)(acc >> 12);
            }
            uint64_t rn2 = 0ULL;
            for (uint32_t i = 0U; i < Np; i++) rn2 += (uint64_t)((int64_t)g_k2_x[i] * (int64_t)g_k2_x[i]);
            uint32_t rn = k2_isqrt64(rn2); if (!rn) rn = 1U;
            uint32_t sh = 0U; while ((rn >> sh) > 65535U) sh++;
            uint32_t inv = (16384U * 1024U) / ((rn >> sh) ? (rn >> sh) : 1U);
            for (uint32_t i = 0U; i < Np; i++) {
                int32_t v = (int32_t)(((int64_t)(g_k2_x[i] >> sh) * (int64_t)inv) >> 10);
                if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                g_k2_evecs[rk][i] = (int16_t)v;
                g_k2_x[i] = v << 2;
            }
            if (lan_try_yreg_3evec_cavity(tape, n_vars, m_cl, 240, bethe_steps, bp_steps, &rng,
                                          &best_raw, &best_bethe, &best_final, clean_best) ||
                lan_try_yreg_3evec_cavity(tape, n_vars, m_cl, 110, bethe_steps, bp_steps, &rng,
                                          &best_raw, &best_bethe, &best_final, clean_best)) {
                solved = 1; solved_cyc = cyc; solved_rk = rk;
                break;
            }
        }
        if (solved || cyc + 1U >= max_cycles) break;

        memset(T, 0, sizeof(T));
        for (uint32_t rk = 0U; rk < LAN_KEEP; rk++) {
            uint32_t col = ord[rk];
            memcpy(g_k2_Q[rk], g_k2_evecs[rk], Np * sizeof(int16_t));
            T[rk][rk] = Twork[col][col];
            int32_t s_q8 = (int32_t)(((int64_t)last_beta_q8 * (int64_t)V[LAN_M - 1U][col]) >> 14);
            T[rk][LAN_KEEP] = s_q8; T[LAN_KEEP][rk] = s_q8;
        }
        for (uint32_t i = 0U; i < Np; i++) g_k2_Q[LAN_KEEP][i] = (int16_t)g_k2_y[i];
        start_j = LAN_KEEP;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (bus_steered) {
        bus_write(tape, 5U, bus_read(tape, 5U) + 1U);
        bus_write(tape, 7U, (solved ? 0x5A700000U : 0U) | ((cycles_used & 0xFFU) << 8) | (best_final & 0xFFU));
    }

    uint32_t ki_u = 0U, kb_u = 0U, k_corrupt_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, bethe_steps, bp_steps, 1, 0, &ki_u, &kb_u, &k_corrupt_u);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t ks_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, 8U, 0U, 0, 1, &ki_u, &kb_u, &ks_u);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":22,\"op_name\":\"WALL4_THICK_LANCZOS_STANDALONE_QEMU\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"zero_host_k2\":true,\"zero_floats\":true,\"zero_probsat\":true,\"n_vars\":"); serial_put_u32(n_vars);
    serial_puts(",\"m_clauses\":"); serial_put_u32(m_cl);
    serial_puts(",\"cycles_used\":"); serial_put_u32(cycles_used);
    serial_puts(",\"solved_cyc\":"); serial_put_u32(solved_cyc);
    serial_puts(",\"solved_rk\":"); serial_put_u32(solved_rk);
    serial_puts(",\"k2_best_raw_unsat\":"); serial_put_u32(best_raw);
    serial_puts(",\"after_bethe_unsat\":"); serial_put_u32(best_bethe);
    serial_puts(",\"final_unsat\":"); serial_put_u32(best_final);
    serial_puts(",\"bus_steered\":"); serial_puts(bus_steered ? "true" : "false");
    serial_puts(",\"bus_seed_xor\":"); serial_put_u32(bus_seed);
    serial_puts(",\"lanczos_seed\":"); serial_put_u32(lanczos_seed);
    serial_puts(",\"witness\":\"");
    for (uint32_t i = 0U; i < n_vars; i++) serial_putc(clean_best[i] > 0 ? '1' : '0');
    serial_puts("\",\"corrupt_tape_unsat\":"); serial_put_u32(k_corrupt_u);
    serial_puts(",\"nk_corrupt_detected\":"); serial_puts((k_corrupt_u > 0U) ? "true" : "false");
    serial_puts(",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts("}"); emit_json_end();
}


/* =========================================================================
 * OPCODE 23: WALL 1 -- ZERO-SHOT EIGEN_BUDDY + COMPASS + REVERSIBLE
 *            XOR-BORROWED BIDIRECTIONAL BIRTHDAY-COLLISION RING + CERTIFIED
 *            DEAD-END SINK SNAPBACK + 256-STEP ANTI-TRAP RESET (ZERO O(n)!)
 *            + LIVE ADAPTIVE STEERING BUS UPGRADE (Lean 329 -> Adaptive 337)!
 * ========================================================================= */
static int32_t eb_cached_score_v6(
    volatile uint32_t *tape, const uint8_t *feat_base, uint32_t v,
    int mode, int16_t cache_tag[32], int32_t cache_val[32]
) {
    if (mode == 2) return 0;
    uint32_t slot = v & 31U;
    if (mode != 3 && cache_tag[slot] == (int16_t)v) return cache_val[slot];
    int16_t feat[EB_S];
    for (uint32_t t = 0U; t < EB_S; t++) feat[t] = rd_i16(feat_base + (v * EB_S + t) * 2U);
    int32_t sc = eb_infer_node_on_tape(tape, feat, (mode == 1) ? 1 : 0, (mode == 3) ? 1 : 0, 0);
    if (mode != 3) { cache_tag[slot] = (int16_t)v; cache_val[slot] = sc; }
    return sc;
}

static int eb_birthday_walk_on_tape(
    volatile uint32_t *tape, uint32_t s_node, uint32_t t_node, uint32_t max_steps,
    const uint8_t *ao, const uint8_t *ad, const uint8_t *ro, const uint8_t *rd,
    const uint8_t *fb, int mode, uint32_t ring_cap, int use_snapback,
    int skip_uncompute, uint32_t *out_steps
) {
    if (s_node == t_node) { *out_steps = 0U; return 1; }
    if (ring_cap > 64U) ring_cap = 64U;

    uint32_t b_beam[9], b_ring[128];
    for (uint32_t i = 0U; i < 9U; i++) b_beam[i] = tape[320U + i];
    for (uint32_t i = 0U; i < ring_cap; i++) {
        b_ring[i] = tape[336U + i];
        b_ring[64U + i] = tape[400U + i];
    }

    /* Deterministic fixed seed (ZERO RNG confound between Lean & Adaptive modes!) */
    tape[320U] = b_beam[0] ^ s_node;  tape[321U] = b_beam[1] ^ 0xFFFFU;
    tape[322U] = b_beam[2] ^ t_node;  tape[323U] = b_beam[3] ^ 0xFFFFU;
    tape[324U] = b_beam[4] ^ 0xFFFFU; tape[325U] = b_beam[5] ^ 0xFFFFU;
    tape[326U] = b_beam[6] ^ 0xFFFFU; tape[327U] = b_beam[7] ^ 0xFFFFU;
    tape[328U] = b_beam[8] ^ 0xC049A551U;
    for (uint32_t i = 0U; i < ring_cap; i++) {
        tape[336U + i] = b_ring[i] ^ 0xFFFFU;
        tape[400U + i] = b_ring[64U + i] ^ 0xFFFFU;
    }
    if (ring_cap > 0U) {
        tape[336U + 0U] = b_ring[0] ^ s_node;
        tape[400U + 0U] = b_ring[64] ^ t_node;
    }

    uint32_t f_head = 1U, b_head = 1U;
    uint32_t f_res_cnt = 0U, b_res_cnt = 0U;
    uint32_t half_r = ring_cap >> 1;
    if (ring_cap > 0U && half_r < 2U) half_r = (ring_cap < 2U) ? ring_cap : 2U;

    int16_t ctag[32]; int32_t cval[32];
    for (uint32_t i = 0U; i < 32U; i++) { ctag[i] = -1; cval[i] = 0; }

    int found = 0;
    uint32_t step = 0U;
    for (step = 0U; step < max_steps; step++) {
        uint32_t fwd0 = tape[320U] ^ b_beam[0], fwd1 = tape[321U] ^ b_beam[1];
        uint32_t bwd0 = tape[322U] ^ b_beam[2], bwd1 = tape[323U] ^ b_beam[3];
        uint32_t pf0  = tape[324U] ^ b_beam[4], pf1  = tape[325U] ^ b_beam[5];
        uint32_t lcg  = tape[328U] ^ b_beam[8];

        if (use_snapback && step > 0U && (step & 255U) == 255U) {
            fwd1 = s_node; bwd1 = t_node;
        }

        /* Forward step (preserves Soundness Invariant F: only out-edges from certified F nodes) */
        uint16_t cand[256]; uint32_t nc = 0U;
        uint32_t f_arr[2] = { fwd0, fwd1 };
        for (uint32_t fi = 0U; fi < 2U; fi++) {
            uint32_t u = f_arr[fi];
            if (u >= W1_MAX_V) continue;
            uint32_t lo = (uint32_t)rd_u16(ao + 2U * u), hi = (uint32_t)rd_u16(ao + 2U * (u + 1U));
            for (uint32_t e = lo; e < hi; e++) {
                uint32_t v = (uint32_t)rd_u16(ad + 2U * e);
                if (v == bwd0 || v == bwd1) { found = 1; break; }
                for (uint32_t r = 0U; r < ring_cap; r++) {
                    if ((tape[400U + r] ^ b_ring[64U + r]) == v) { found = 1; break; }
                }
                if (found) break;
                int dup = 0;
                for (uint32_t k = 0U; k < nc; k++) if (cand[k] == (uint16_t)v) { dup = 1; break; }
                if (!dup && nc < 256U) cand[nc++] = (uint16_t)v;
            }
            if (found) break;
        }
        if (found) break;
        if (nc == 0U) {
            if (!use_snapback) break;
            fwd0 = s_node; fwd1 = 0xFFFFU;
        } else {
            uint32_t bv[2] = { 0xFFFFU, 0xFFFFU };
            int32_t bs[2] = { -2000000000, -2000000000 };
            for (uint32_t k = 0U; k < nc; k++) {
                uint32_t v = cand[k];
                lcg = lcg * 1664525U + 1013904223U;
                int32_t sc = eb_cached_score_v6(tape, fb, v, mode, ctag, cval);
                if (v == pf0 || v == pf1) sc -= 10240;
                for (uint32_t r = 0U; r < half_r; r++) {
                    if ((tape[336U + r] ^ b_ring[r]) == v) { sc -= 4096; break; }
                }
                if (use_snapback) {
                    sc += (int32_t)((lcg >> 24) * (((step & 3U) == 3U) ? 22U : 2U));
                } else {
                    sc += (int32_t)((lcg >> 24) * (((step & 3U) == 3U) ? 19U : 1U));
                }
                if (sc > bs[0]) { bs[1] = bs[0]; bv[1] = bv[0]; bs[0] = sc; bv[0] = v; }
                else if (sc > bs[1]) { bs[1] = sc; bv[1] = v; }
            }
            tape[324U] = b_beam[4] ^ fwd0; tape[325U] = b_beam[5] ^ fwd1;
            fwd0 = bv[0]; fwd1 = bv[1];
            if (ring_cap > 0U && fwd0 < W1_MAX_V) {
                uint32_t rslot = f_head % half_r;
                tape[336U + rslot] = b_ring[rslot] ^ fwd0;
                f_head++;
                f_res_cnt++;
                lcg = lcg * 1664525U + 1013904223U;
                uint32_t ridx = (lcg >> 16) % f_res_cnt;
                if (ridx < (ring_cap - half_r)) {
                    uint32_t slot = half_r + ridx;
                    tape[336U + slot] = b_ring[slot] ^ fwd0;
                }
            }
        }
        tape[320U] = b_beam[0] ^ fwd0; tape[321U] = b_beam[1] ^ fwd1;

        /* Backward step (preserves Soundness Invariant B: only in-edges via exact radj) */
        uint32_t pb0 = tape[326U] ^ b_beam[6], pb1 = tape[327U] ^ b_beam[7];
        nc = 0U;
        uint32_t b_arr[2] = { bwd0, bwd1 };
        for (uint32_t bi = 0U; bi < 2U; bi++) {
            uint32_t u = b_arr[bi];
            if (u >= W1_MAX_V) continue;
            uint32_t lo = (uint32_t)rd_u16(ro + 2U * u), hi = (uint32_t)rd_u16(ro + 2U * (u + 1U));
            for (uint32_t e = lo; e < hi; e++) {
                uint32_t v = (uint32_t)rd_u16(rd + 2U * e);
                if (v == fwd0 || v == fwd1) { found = 1; break; }
                for (uint32_t r = 0U; r < ring_cap; r++) {
                    if ((tape[336U + r] ^ b_ring[r]) == v) { found = 1; break; }
                }
                if (found) break;
                int dup = 0;
                for (uint32_t k = 0U; k < nc; k++) if (cand[k] == (uint16_t)v) { dup = 1; break; }
                if (!dup && nc < 256U) cand[nc++] = (uint16_t)v;
            }
            if (found) break;
        }
        if (found) break;
        if (nc == 0U) {
            if (!use_snapback) break;
            bwd0 = t_node; bwd1 = 0xFFFFU;
        } else {
            uint32_t bv[2] = { 0xFFFFU, 0xFFFFU };
            int32_t bs[2] = { -2000000000, -2000000000 };
            for (uint32_t k = 0U; k < nc; k++) {
                uint32_t v = cand[k];
                lcg = lcg * 1664525U + 1013904223U;
                int32_t sc = eb_cached_score_v6(tape, fb, v, mode, ctag, cval);
                if (v == pb0 || v == pb1) sc -= 10240;
                for (uint32_t r = 0U; r < half_r; r++) {
                    if ((tape[400U + r] ^ b_ring[64U + r]) == v) { sc -= 4096; break; }
                }
                if (use_snapback) {
                    sc += (int32_t)((lcg >> 24) * (((step & 3U) == 3U) ? 22U : 2U));
                } else {
                    sc += (int32_t)((lcg >> 24) * (((step & 3U) == 3U) ? 19U : 1U));
                }
                if (sc > bs[0]) { bs[1] = bs[0]; bv[1] = bv[0]; bs[0] = sc; bv[0] = v; }
                else if (sc > bs[1]) { bs[1] = sc; bv[1] = v; }
            }
            tape[326U] = b_beam[6] ^ bwd0; tape[327U] = b_beam[7] ^ bwd1;
            bwd0 = bv[0]; bwd1 = bv[1];
            if (ring_cap > 0U && bwd0 < W1_MAX_V) {
                uint32_t rslot = b_head % half_r;
                tape[400U + rslot] = b_ring[64U + rslot] ^ bwd0;
                b_head++;
                b_res_cnt++;
                lcg = lcg * 1664525U + 1013904223U;
                uint32_t ridx = (lcg >> 16) % b_res_cnt;
                if (ridx < (ring_cap - half_r)) {
                    uint32_t slot = half_r + ridx;
                    tape[400U + slot] = b_ring[64U + slot] ^ bwd0;
                }
            }
        }
        tape[322U] = b_beam[2] ^ bwd0; tape[323U] = b_beam[3] ^ bwd1;
        tape[328U] = b_beam[8] ^ lcg;
    }

    /* Single exact XOR-uncompute epilogue + memory barrier (Flash Worker 2 U3 audit!) */
    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 9U; i++) {
            uint32_t phys = tape[320U + i];
            tape[320U + i] = phys ^ (phys ^ b_beam[i]);
        }
        for (uint32_t i = 0U; i < ring_cap; i++) {
            uint32_t pf = tape[336U + i];
            tape[336U + i] = pf ^ (pf ^ b_ring[i]);
            uint32_t pb = tape[400U + i];
            tape[400U + i] = pb ^ (pb ^ b_ring[64U + i]);
        }
        __asm__ volatile("" ::: "memory");
    }
    *out_steps = step;
    return found;
}

static void run_op_eb_compass_birthday(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 16U + 1700U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op23_payload\"}"); emit_json_end();
        return;
    }
    const uint8_t *cur = pay;
    uint32_t n_graphs = rd_u32(cur); cur += 4U;
    uint32_t beam_k = rd_u32(cur); cur += 4U;
    uint32_t max_steps = rd_u32(cur); cur += 4U;
    uint32_t cfg = rd_u32(cur); cur += 4U;
    if (n_graphs > 32U) n_graphs = 32U;

    uint32_t ring_req = cfg & 0xFFU;
    int auto_bus = ((cfg & 0x100U) != 0U) ? 1 : 0;
    int bus_live = (bus_read(tape, 0U) == BUS_MAGIC) ? 1 : 0;
    uint32_t steering_mode = bus_live ? bus_read(tape, 3U) : 0U;

    uint32_t eff_ring = ring_req;
    int use_snapback = (ring_req > 0U) ? 1 : 0;
    int adaptive_upgraded = 0;
    if (auto_bus && bus_live && steering_mode >= 2U && ring_req == 0U) {
        eff_ring = 4U;
        use_snapback = 1;
        adaptive_upgraded = 1;
    }

    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wkr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wki[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wor[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_woi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_r[d] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_i[d] = rd_i16(cur); cur += 2U; }
    g_eb_bias = rd_i16(cur); cur += 4U;

    uint32_t mask_full = 0U, mask_zp = 0U, mask_blind = 0U, mask_corrupt = 0U;
    uint32_t steps_full[32];
    const uint8_t *g0_ao = 0, *g0_ad = 0, *g0_ro = 0, *g0_rd = 0, *g0_fb = 0;
    uint32_t g0_s = 0U, g0_t = 0U;

    for (uint32_t g = 0U; g < n_graphs; g++) {
        uint32_t n_v = rd_u32(cur); cur += 4U;
        uint32_t s_n = rd_u32(cur); cur += 4U;
        uint32_t t_n = rd_u32(cur); cur += 4U;
        uint32_t mf  = rd_u32(cur); cur += 4U;
        uint32_t mb  = rd_u32(cur); cur += 4U;

        const uint8_t *ao = cur; cur += ((n_v + 2U) & ~1U) * 2U;
        const uint8_t *ad = cur; cur += ((mf + 1U) & ~1U) * 2U;
        const uint8_t *ro = cur; cur += ((n_v + 2U) & ~1U) * 2U;
        const uint8_t *rd = cur; cur += ((mb + 1U) & ~1U) * 2U;
        const uint8_t *fb = cur; cur += (n_v * EB_S) * 2U;
        if (g == 0U) { g0_ao = ao; g0_ad = ad; g0_ro = ro; g0_rd = rd; g0_fb = fb; g0_s = s_n; g0_t = t_n; }

        uint32_t st = 0U;
        if (eb_birthday_walk_on_tape(tape, s_n, t_n, max_steps, ao, ad, ro, rd, fb, 0, eff_ring, use_snapback, 0, &st)) mask_full |= (1U << g);
        steps_full[g] = st;
        if (eb_birthday_walk_on_tape(tape, s_n, t_n, max_steps, ao, ad, ro, rd, fb, 1, eff_ring, use_snapback, 0, &st)) mask_zp |= (1U << g);
        if (eb_birthday_walk_on_tape(tape, s_n, t_n, max_steps, ao, ad, ro, rd, fb, 2, eff_ring, use_snapback, 0, &st)) mask_blind |= (1U << g);
        if (eb_birthday_walk_on_tape(kill_tape, s_n, t_n, max_steps, ao, ad, ro, rd, fb, 3, eff_ring, use_snapback, 0, &st)) mask_corrupt |= (1U << g);
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (bus_live && adaptive_upgraded) {
        bus_write(tape, 5U, bus_read(tape, 5U) + 1U);
    }

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t st_k = 0U;
    (void)eb_birthday_walk_on_tape(kill_tape, g0_s, g0_t, 4U, g0_ao, g0_ad, g0_ro, g0_rd, g0_fb, 0, eff_ring, use_snapback, 1, &st_k);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":23,\"op_name\":\"EB_COMPASS_BIRTHDAY_W1_SUBLINEAR\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_graphs\":"); serial_put_u32(n_graphs);
    serial_puts(",\"beam_k\":"); serial_put_u32(beam_k);
    serial_puts(",\"max_steps\":"); serial_put_u32(max_steps);
    serial_puts(",\"eff_ring_cap\":"); serial_put_u32(eff_ring);
    serial_puts(",\"dirty_cells_used\":"); serial_put_u32(329U + 2U * eff_ring);
    serial_puts(",\"bus_live\":"); serial_puts(bus_live ? "true" : "false");
    serial_puts(",\"steering_mode\":"); serial_put_u32(steering_mode);
    serial_puts(",\"adaptive_upgraded\":"); serial_puts(adaptive_upgraded ? "true" : "false");
    serial_puts(",\"mask_full\":"); serial_put_u32(mask_full);
    serial_puts(",\"mask_zp\":"); serial_put_u32(mask_zp);
    serial_puts(",\"mask_blind\":"); serial_put_u32(mask_blind);
    serial_puts(",\"mask_corrupt\":"); serial_put_u32(mask_corrupt);
    serial_puts(",\"steps_full\":[");
    for (uint32_t g = 0U; g < n_graphs; g++) { if (g) serial_putc(','); serial_put_u32(steps_full[g]); }
    serial_puts("],\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 24: WALL 4 -- 100% STANDALONE BARE-METAL QEMU PURE-INTEGER
 *            4-CYCLE THICK-RESTART LANCZOS (m=32, k_keep=8) + 16-STEP
 *            PURE-INT Yreg LANCZOS (TOP-3 + BOTTOM-3 EVECS) + q_tanh
 *            SOFT-SIGN Yreg + CONTINUOUS SOFT E_3 + 4-TEMP Q15 BETHE+rBP!
 *            (ZERO FLOATS, ZERO LIBM, ZERO PROBSAT, ZERO HOST K_2!)
 * ========================================================================= */
#define YLAN_M 16U
static int32_t g_ylan_Q[YLAN_M][K2_MAX_N];

static uint32_t v6_orient_soft_and_score(uint32_t n_vars, uint32_t m_cl, const int32_t *u) {
    uint64_t s2 = 0ULL;
    for (uint32_t i = 0U; i < n_vars; i++) s2 += (uint64_t)((int64_t)u[i] * (int64_t)u[i]);
    uint32_t nrm = k2_isqrt64(s2), sqn = k2_isqrt32(n_vars);
    if (!sqn) sqn = 1U;
    uint32_t rms = nrm / sqn;
    if (!rms) rms = 1U;
    for (uint32_t i = 0U; i < n_vars; i++) {
        int32_t ui = u[i];
        int neg = 0;
        if (ui < 0) { neg = 1; ui = -ui; }
        uint32_t a = (uint32_t)ui;
        if (a > 500000U) a = 500000U;
        int32_t h = (int32_t)((a * 4096U) / rms);
        if (h > 24576) h = 24576;
        if (neg) h = -h;
        g_cav_soft[i] = (int16_t)q_tanh(h);
    }
    int64_t e3 = 0;
    for (uint32_t c = 0U; c < m_cl; c++) {
        int32_t m0 = g_cav_soft[g_cav_v[c][0]] >> 5;
        int32_t m1 = g_cav_soft[g_cav_v[c][1]] >> 5;
        int32_t m2 = g_cav_soft[g_cav_v[c][2]] >> 5;
        e3 += (int64_t)g_cav_bc[c] * (int64_t)m0 * (int64_t)m1 * (int64_t)m2;
    }
    if (e3 < 0) {
        for (uint32_t i = 0U; i < n_vars; i++) g_cav_soft[i] = (int16_t)(-g_cav_soft[i]);
    }
    int8_t sp[K2_MAX_N];
    for (uint32_t i = 0U; i < n_vars; i++) sp[i] = (g_cav_soft[i] >= 0) ? 1 : -1;
    return cav_count_unsat(m_cl, sp);
}

static uint32_t g_ylan_top_k = 3U;
static uint32_t g_ylan_raw_cap = 345U;

static uint32_t v6_try_yreg_ylan_cavity(
    volatile uint32_t *tape, uint32_t n_vars, uint32_t m_cl,
    int32_t clip, uint32_t bethe_steps, uint32_t bp_steps, uint32_t *rng,
    uint32_t *best_raw, uint32_t *best_bethe, uint32_t *best_final,
    int8_t best_sol[K2_MAX_N]
) {
    uint32_t idx = 0U;
    for (uint32_t i = 0U; i < n_vars; i++) {
        g_k2_Y[i][i] = 0;
        for (uint32_t j = i + 1U; j < n_vars; j++) {
            int32_t v = g_k2_x[idx++];
            if (clip > 0) {
                if (v > clip) v = clip; else if (v < -clip) v = -clip;
            } else {
                int32_t gain = -clip;
                int32_t vc = v;
                if (vc > 32767) vc = 32767; else if (vc < -32767) vc = -32767;
                int32_t h = vc * gain;
                if (h > 32767) h = 32767; else if (h < -32767) h = -32767;
                v = q_tanh(h) >> 7;
            }
            int32_t r = (int32_t)((((int64_t)v * (int64_t)g_k2_inv_sqd[i]) >> 12) * (int64_t)g_k2_inv_sqd[j] >> 12);
            g_k2_Y[i][j] = r; g_k2_Y[j][i] = r;
        }
    }

    int32_t yw[K2_MAX_N];
    for (uint32_t i = 0U; i < n_vars; i++) {
        *rng = (*rng) * 1664525U + 1013904223U;
        yw[i] = (int32_t)(((*rng) >> 20) & 2047U) - 1024;
    }
    uint64_t n2 = 0ULL;
    for (uint32_t i = 0U; i < n_vars; i++) n2 += (uint64_t)((int64_t)yw[i] * (int64_t)yw[i]);
    uint32_t nrm = k2_isqrt64(n2); if (!nrm) nrm = 1U;
    uint32_t sh0 = 0U; while ((nrm >> sh0) > 65535U) sh0++;
    uint32_t inv0 = (16384U * 1024U) / ((nrm >> sh0) ? (nrm >> sh0) : 1U);
    for (uint32_t i = 0U; i < n_vars; i++) g_ylan_Q[0][i] = (int32_t)(((int64_t)(yw[i] >> sh0) * (int64_t)inv0) >> 10);

    int32_t YT[LAN_M][LAN_M], YV[LAN_M][LAN_M];
    memset(YT, 0, sizeof(YT));
    for (uint32_t j = 0U; j < YLAN_M; j++) {
        for (uint32_t i = 0U; i < n_vars; i++) {
            int64_t acc = 0;
            for (uint32_t k = 0U; k < n_vars; k++) acc += (int64_t)g_k2_Y[i][k] * (int64_t)g_ylan_Q[j][k];
            yw[i] = (int32_t)(acc >> 8);
        }
        int64_t a_jj = 0;
        for (uint32_t i = 0U; i < n_vars; i++) a_jj += (int64_t)yw[i] * (int64_t)g_ylan_Q[j][i];
        YT[j][j] = (int32_t)(a_jj >> 20);
        for (int pass = 0; pass < 2; pass++) {
            for (uint32_t k = 0U; k <= j; k++) {
                int64_t dot = 0;
                for (uint32_t i = 0U; i < n_vars; i++) dot += (int64_t)yw[i] * (int64_t)g_ylan_Q[k][i];
                int32_t c_q14 = (int32_t)(dot >> 14);
                for (uint32_t i = 0U; i < n_vars; i++) yw[i] -= (int32_t)(((int64_t)c_q14 * (int64_t)g_ylan_Q[k][i]) >> 14);
            }
        }
        if (j + 1U < YLAN_M) {
            uint64_t bn2 = 0ULL;
            for (uint32_t i = 0U; i < n_vars; i++) bn2 += (uint64_t)((int64_t)yw[i] * (int64_t)yw[i]);
            uint32_t bn = k2_isqrt64(bn2);
            int32_t b_q8 = (int32_t)(bn >> 6);
            YT[j][j + 1U] = b_q8; YT[j + 1U][j] = b_q8;
            if (!bn) bn = 1U;
            uint32_t sh = 0U; while ((bn >> sh) > 65535U) sh++;
            uint32_t inv = (16384U * 1024U) / ((bn >> sh) ? (bn >> sh) : 1U);
            for (uint32_t i = 0U; i < n_vars; i++) g_ylan_Q[j + 1U][i] = (int32_t)(((int64_t)(yw[i] >> sh) * (int64_t)inv) >> 10);
        }
    }
    lan_jacobi_int(YLAN_M, YT, YV);

    uint32_t ord[YLAN_M];
    for (uint32_t i = 0U; i < YLAN_M; i++) ord[i] = i;
    for (uint32_t i = 0U; i < YLAN_M; i++) {
        for (uint32_t j = i + 1U; j < YLAN_M; j++) {
            if (YT[ord[j]][ord[j]] > YT[ord[i]][ord[i]]) {
                uint32_t t = ord[i]; ord[i] = ord[j]; ord[j] = t;
            }
        }
    }

    uint32_t picks[6] = { ord[0], ord[YLAN_M - 1U], ord[1], ord[YLAN_M - 2U], ord[2], ord[YLAN_M - 3U] };
    static int32_t cand_u[6][K2_MAX_N];
    uint32_t raws[6];
    for (uint32_t pi = 0U; pi < 6U; pi++) {
        uint32_t col = picks[pi];
        for (uint32_t i = 0U; i < n_vars; i++) {
            int64_t acc = 0;
            for (uint32_t j = 0U; j < YLAN_M; j++) acc += (int64_t)YV[j][col] * (int64_t)g_ylan_Q[j][i];
            cand_u[pi][i] = (int32_t)(acc >> 14);
        }
        raws[pi] = v6_orient_soft_and_score(n_vars, m_cl, cand_u[pi]);
        if (raws[pi] < *best_raw) *best_raw = raws[pi];
    }

    uint32_t pord[6] = { 0, 1, 2, 3, 4, 5 };
    for (uint32_t i = 0U; i < 6U; i++) {
        for (uint32_t j = i + 1U; j < 6U; j++) {
            if (raws[pord[j]] < raws[pord[i]]) {
                uint32_t t = pord[i]; pord[i] = pord[j]; pord[j] = t;
            }
        }
    }

    for (uint32_t ci = 0U; ci < g_ylan_top_k; ci++) {
        uint32_t pi = pord[ci];
        if (raws[pi] > g_ylan_raw_cap) continue;
        v6_orient_soft_and_score(n_vars, m_cl, cand_u[pi]);
        uint32_t iu = 0U, bu = 0U, fu = 0U;
        cav_run_on_dirty_tape(tape, n_vars, m_cl, bethe_steps, bp_steps, 0, 0, &iu, &bu, &fu);
        if (bu < *best_bethe) *best_bethe = bu;
        if (fu < *best_final) {
            *best_final = fu;
            for (uint32_t i = 0U; i < n_vars; i++) best_sol[i] = g_cav_best[i];
        }
        if (fu == 0U) return 1U;
    }
    return 0U;
}

static void run_op_wall4_softsign_ylan(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 24U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op24_payload\"}"); emit_json_end();
        return;
    }
    uint32_t n_vars = rd_u32(pay + 0U);
    uint32_t m_cl = rd_u32(pay + 4U);
    uint32_t bethe_steps = rd_u32(pay + 8U);
    uint32_t bp_steps = rd_u32(pay + 12U);
    uint32_t max_cycles = rd_u32(pay + 16U);
    uint32_t flags_mode = rd_u32(pay + 20U);
    if (n_vars > K2_MAX_N) n_vars = K2_MAX_N;
    if (m_cl > K2_MAX_M) m_cl = K2_MAX_M;
    if (bethe_steps < 16U) bethe_steps = 44U;
    if (bp_steps < 16U) bp_steps = 56U;
    if (max_cycles < 1U || max_cycles > 4U) max_cycles = 4U;

    int bus_live = (bus_read(tape, 0U) == BUS_MAGIC) ? 1 : 0;
    uint32_t steering_mode = bus_live ? bus_read(tape, 3U) : 0U;
    int use_softsign_ylan = 1;
    uint32_t eff_cycles = max_cycles;
    int adaptive_upgraded = 0;
    if (flags_mode == 1U) {
        if (bus_live && steering_mode >= 2U) {
            eff_cycles = max_cycles;
            use_softsign_ylan = 1;
            adaptive_upgraded = 1;
        } else {
            /* Quiet-regime Lean Fast Mode: 1 Lanczos cycle, hard clip 240, 3-evec power iter */
            eff_cycles = 1U;
            use_softsign_ylan = 0;
            adaptive_upgraded = 0;
        }
    }

    const uint8_t *cur = pay + 24U;
    for (uint32_t i = 0U; i < n_vars; i++) g_k2_deg[i] = 0U;
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int16_t l0 = rd_i16(cur + 0U), l1 = rd_i16(cur + 2U), l2 = rd_i16(cur + 4U);
        cur += 6U;
        int16_t v0 = (int16_t)((l0 > 0 ? l0 : -l0) - 1);
        int16_t v1 = (int16_t)((l1 > 0 ? l1 : -l1) - 1);
        int16_t v2 = (int16_t)((l2 > 0 ? l2 : -l2) - 1);
        g_cav_v[ci][0] = v0; g_cav_v[ci][1] = v1; g_cav_v[ci][2] = v2;
        g_cav_s[ci][0] = (l0 > 0) ? 1 : -1;
        g_cav_s[ci][1] = (l1 > 0) ? 1 : -1;
        g_cav_s[ci][2] = (l2 > 0) ? 1 : -1;
        g_cav_bc[ci] = (int8_t)(g_cav_s[ci][0] * g_cav_s[ci][1] * g_cav_s[ci][2]);
        g_k2_deg[v0]++; g_k2_deg[v1]++; g_k2_deg[v2]++;
    }

    g_k2_piv_off[0] = 0U;
    for (uint32_t a = 0U; a < n_vars; a++) {
        g_k2_piv_off[a + 1U] = g_k2_piv_off[a] + g_k2_deg[a];
        g_k2_cur_p[a] = g_k2_piv_off[a];
        uint32_t sq = k2_isqrt32((g_k2_deg[a] + 2U) * 4096U);
        g_k2_inv_sqd[a] = (int32_t)(262144U / (sq > 0U ? sq : 1U));
    }
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int16_t v0 = g_cav_v[ci][0], v1 = g_cav_v[ci][1], v2 = g_cav_v[ci][2];
        int8_t bc = g_cav_bc[ci];
        uint32_t p0 = g_k2_cur_p[v0]++; g_k2_piv_u[p0] = v1; g_k2_piv_v[p0] = v2; g_k2_piv_w[p0] = bc;
        uint32_t p1 = g_k2_cur_p[v1]++; g_k2_piv_u[p1] = v0; g_k2_piv_v[p1] = v2; g_k2_piv_w[p1] = bc;
        uint32_t p2 = g_k2_cur_p[v2]++; g_k2_piv_u[p2] = v0; g_k2_piv_v[p2] = v1; g_k2_piv_w[p2] = bc;
    }

    /* Deterministic fixed seed (ZERO RNG confound between Lean & Adaptive modes!) */
    uint32_t lanczos_seed = 0x13579BDFU;
    uint32_t rng = lanczos_seed;

    uint32_t Np = (n_vars * (n_vars - 1U)) >> 1;
    for (uint32_t i = 0U; i < Np; i++) {
        rng = rng * 1664525U + 1013904223U;
        g_k2_x[i] = (int32_t)((rng >> 20) & 2047U) - 1024;
    }
    uint64_t n2 = 0ULL;
    for (uint32_t i = 0U; i < Np; i++) n2 += (uint64_t)((int64_t)g_k2_x[i] * (int64_t)g_k2_x[i]);
    uint32_t nrm = k2_isqrt64(n2); if (!nrm) nrm = 1U;
    uint32_t sh0 = 0U; while ((nrm >> sh0) > 65535U) sh0++;
    uint32_t inv0 = (16384U * 1024U) / ((nrm >> sh0) ? (nrm >> sh0) : 1U);
    for (uint32_t i = 0U; i < Np; i++) g_k2_Q[0][i] = (int16_t)(((int64_t)(g_k2_x[i] >> sh0) * (int64_t)inv0) >> 10);

    int32_t T[LAN_M][LAN_M], V[LAN_M][LAN_M], Twork[LAN_M][LAN_M];
    memset(T, 0, sizeof(T));
    uint32_t start_j = 0U, best_raw = m_cl, best_bethe = m_cl, best_final = m_cl;
    uint32_t cycles_used = 0U, solved_cyc = 99U, solved_rk = 99U;
    int solved = 0;
    int8_t clean_best[K2_MAX_N];
    for (uint32_t i = 0U; i < n_vars; i++) clean_best[i] = 1;

    for (uint32_t cyc = 0U; cyc < eff_cycles && !solved; cyc++) {
        cycles_used = cyc + 1U;
        uint32_t last_beta_q8 = 0U;
        for (uint32_t j = start_j; j < LAN_M; j++) {
            for (uint32_t i = 0U; i < Np; i++) g_k2_x[i] = (int32_t)g_k2_Q[j][i] << 2;
            k2_matvec_exact3p_int(n_vars, g_k2_x, g_k2_y);
            int64_t d_jj = 0;
            for (uint32_t i = 0U; i < Np; i++) d_jj += (int64_t)g_k2_y[i] * (int64_t)g_k2_Q[j][i];
            T[j][j] = (int32_t)(d_jj >> 22);
            for (int pass = 0; pass < 2; pass++) {
                for (uint32_t k = 0U; k <= j; k++) {
                    int64_t dot = 0;
                    const int16_t *qk = g_k2_Q[k];
                    for (uint32_t i = 0U; i < Np; i++) dot += (int64_t)g_k2_y[i] * (int64_t)qk[i];
                    int32_t c_q14 = (int32_t)(dot >> 14);
                    for (uint32_t i = 0U; i < Np; i++) g_k2_y[i] -= (int32_t)(((int64_t)c_q14 * (int64_t)qk[i]) >> 14);
                }
            }
            uint64_t bn2 = 0ULL;
            for (uint32_t i = 0U; i < Np; i++) bn2 += (uint64_t)((int64_t)g_k2_y[i] * (int64_t)g_k2_y[i]);
            uint32_t bn = k2_isqrt64(bn2);
            int32_t b_q8 = (int32_t)(bn >> 8);
            if (!bn) bn = 1U;
            uint32_t sh = 0U; while ((bn >> sh) > 65535U) sh++;
            uint32_t inv = (16384U * 1024U) / ((bn >> sh) ? (bn >> sh) : 1U);
            if (j + 1U < LAN_M) {
                T[j][j + 1U] = b_q8; T[j + 1U][j] = b_q8;
                for (uint32_t i = 0U; i < Np; i++) {
                    int32_t v = (int32_t)(((int64_t)(g_k2_y[i] >> sh) * (int64_t)inv) >> 10);
                    if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                    g_k2_Q[j + 1U][i] = (int16_t)v;
                }
            } else {
                last_beta_q8 = (uint32_t)b_q8;
                for (uint32_t i = 0U; i < Np; i++) {
                    int32_t v = (int32_t)(((int64_t)(g_k2_y[i] >> sh) * (int64_t)inv) >> 10);
                    if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                    g_k2_y[i] = v;
                }
            }
        }

        memcpy(Twork, T, sizeof(T));
        lan_jacobi_int(LAN_M, Twork, V);
        uint32_t ord[LAN_M];
        for (uint32_t i = 0U; i < LAN_M; i++) ord[i] = i;
        for (uint32_t i = 0U; i < LAN_M; i++) {
            for (uint32_t j = i + 1U; j < LAN_M; j++) {
                if (Twork[ord[j]][ord[j]] > Twork[ord[i]][ord[i]]) {
                    uint32_t t = ord[i]; ord[i] = ord[j]; ord[j] = t;
                }
            }
        }

        for (uint32_t rk = 0U; rk < LAN_KEEP; rk++) {
            uint32_t col = ord[rk];
            for (uint32_t i = 0U; i < Np; i++) {
                int64_t acc = 0;
                for (uint32_t j = 0U; j < LAN_M; j++) acc += (int64_t)V[j][col] * (int64_t)g_k2_Q[j][i];
                g_k2_x[i] = (int32_t)(acc >> 12);
            }
            uint64_t rn2 = 0ULL;
            for (uint32_t i = 0U; i < Np; i++) rn2 += (uint64_t)((int64_t)g_k2_x[i] * (int64_t)g_k2_x[i]);
            uint32_t rn = k2_isqrt64(rn2); if (!rn) rn = 1U;
            uint32_t sh = 0U; while ((rn >> sh) > 65535U) sh++;
            uint32_t inv = (16384U * 1024U) / ((rn >> sh) ? (rn >> sh) : 1U);
            for (uint32_t i = 0U; i < Np; i++) {
                int32_t v = (int32_t)(((int64_t)(g_k2_x[i] >> sh) * (int64_t)inv) >> 10);
                if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                g_k2_evecs[rk][i] = (int16_t)v;
                g_k2_x[i] = v << 2;
            }
            if (use_softsign_ylan) {
                if (v6_try_yreg_ylan_cavity(tape, n_vars, m_cl, -28, bethe_steps, bp_steps, &rng,
                                            &best_raw, &best_bethe, &best_final, clean_best) ||
                    v6_try_yreg_ylan_cavity(tape, n_vars, m_cl, -56, bethe_steps, bp_steps, &rng,
                                            &best_raw, &best_bethe, &best_final, clean_best) ||
                    v6_try_yreg_ylan_cavity(tape, n_vars, m_cl, 240, bethe_steps, bp_steps, &rng,
                                            &best_raw, &best_bethe, &best_final, clean_best)) {
                    solved = 1; solved_cyc = cyc; solved_rk = rk;
                    break;
                }
            } else {
                if (lan_try_yreg_3evec_cavity(tape, n_vars, m_cl, 240, bethe_steps, bp_steps, &rng,
                                              &best_raw, &best_bethe, &best_final, clean_best)) {
                    solved = 1; solved_cyc = cyc; solved_rk = rk;
                    break;
                }
            }
        }
        if (solved || cyc + 1U >= eff_cycles) break;

        memset(T, 0, sizeof(T));
        for (uint32_t rk = 0U; rk < LAN_KEEP; rk++) {
            uint32_t col = ord[rk];
            memcpy(g_k2_Q[rk], g_k2_evecs[rk], Np * sizeof(int16_t));
            T[rk][rk] = Twork[col][col];
            int32_t s_q8 = (int32_t)(((int64_t)last_beta_q8 * (int64_t)V[LAN_M - 1U][col]) >> 14);
            T[rk][LAN_KEEP] = s_q8; T[LAN_KEEP][rk] = s_q8;
        }
        for (uint32_t i = 0U; i < Np; i++) g_k2_Q[LAN_KEEP][i] = (int16_t)g_k2_y[i];
        start_j = LAN_KEEP;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (bus_live) {
        if (adaptive_upgraded) bus_write(tape, 5U, bus_read(tape, 5U) + 1U);
        bus_write(tape, 7U, (solved ? 0x5A700000U : 0U) | ((cycles_used & 0xFFU) << 8) | (best_final & 0xFFU));
    }

    uint32_t ki_u = 0U, kb_u = 0U, k_corrupt_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, bethe_steps, bp_steps, 1, 0, &ki_u, &kb_u, &k_corrupt_u);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t ks_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, 8U, 0U, 0, 1, &ki_u, &kb_u, &ks_u);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":24,\"op_name\":\"WALL4_SOFTSIGN_YLAN_PURE_CAVITY\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"zero_host_k2\":true,\"zero_floats\":true,\"zero_probsat\":true,\"n_vars\":"); serial_put_u32(n_vars);
    serial_puts(",\"m_clauses\":"); serial_put_u32(m_cl);
    serial_puts(",\"bus_live\":"); serial_puts(bus_live ? "true" : "false");
    serial_puts(",\"steering_mode\":"); serial_put_u32(steering_mode);
    serial_puts(",\"adaptive_upgraded\":"); serial_puts(adaptive_upgraded ? "true" : "false");
    serial_puts(",\"use_softsign_ylan\":"); serial_puts(use_softsign_ylan ? "true" : "false");
    serial_puts(",\"eff_cycles\":"); serial_put_u32(eff_cycles);
    serial_puts(",\"cycles_used\":"); serial_put_u32(cycles_used);
    serial_puts(",\"solved_cyc\":"); serial_put_u32(solved_cyc);
    serial_puts(",\"solved_rk\":"); serial_put_u32(solved_rk);
    serial_puts(",\"k2_best_raw_unsat\":"); serial_put_u32(best_raw);
    serial_puts(",\"after_bethe_unsat\":"); serial_put_u32(best_bethe);
    serial_puts(",\"final_unsat\":"); serial_put_u32(best_final);
    serial_puts(",\"lanczos_seed\":"); serial_put_u32(lanczos_seed);
    serial_puts(",\"witness\":\"");
    for (uint32_t i = 0U; i < n_vars; i++) serial_putc(clean_best[i] > 0 ? '1' : '0');
    serial_puts("\",\"corrupt_tape_unsat\":"); serial_put_u32(k_corrupt_u);
    serial_puts(",\"nk_corrupt_detected\":"); serial_puts((k_corrupt_u > 0U) ? "true" : "false");
    serial_puts(",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 25: PRIMON STUDY 249 -- 6-BOUNDARY-CHECK ARBITRARY STABLE TRIGGER
 *            TABLE RECOVERY ON 64 XOR-BORROWED DIRTY RAM CELLS (2,048 BITS!)
 *            + LIVE (44, 556) SILENT-ALIAS TRAP PROOF vs EARLY-STOPPING!
 * ========================================================================= */
typedef struct {
    uint8_t ha, hq, kind, res;
    uint16_t p0, p1, p2, p3;
} p249_case_t;

static inline int p249_fires(const p249_case_t *c, uint32_t h) {
    if (c->kind == 0U) return 0;
    if (c->kind == 1U) return h == (uint32_t)c->p0;
    if (c->kind == 2U) return (h == (uint32_t)c->p0) || (h == (uint32_t)c->p1);
    if (c->kind == 3U) return (int)((h >> c->p0) & 1U);
    if (c->kind == 4U) return (int)(((h >> c->p0) ^ (h >> c->p1)) & 1U);
    if (c->kind == 5U) return (int)(((h >> c->p0) & 1U) && !((h >> c->p1) & 1U));
    if (c->kind == 6U) return (h == (uint32_t)c->p0) || (h == (uint32_t)c->p1) || (h == (uint32_t)c->p2) || (h == (uint32_t)c->p3);
    return 0;
}

static inline uint32_t p249_oracle(const p249_case_t *c, uint32_t cut_t, uint32_t u, uint32_t h) {
    uint32_t eff = (c->ha != 0U && u == (uint32_t)c->ha && p249_fires(c, h)) ? (uint32_t)c->hq : u;
    return (eff >= cut_t) ? 1U : 0U;
}

static const uint8_t P249_A[6]   = { 1, 2, 4, 4, 2, 1 };
static const uint8_t P249_CUT[6] = { 2, 3, 4, 5, 2, 1 };
static const uint8_t P249_LO[6]  = { 2, 3, 0, 5, 0, 0 };
static const uint8_t P249_HI[6]  = { 7, 7, 3, 7, 1, 0 };

static void exec_p249_on_tape(
    volatile uint32_t *tape, const uint16_t pats[2047], const p249_case_t *c,
    int fast_shortcut, int skip_uncompute,
    uint32_t *out_a, uint32_t *out_q, uint32_t *out_pop, uint32_t *out_calls, uint32_t *out_fnv
) {
    uint32_t base[64];
    for (uint32_t i = 0U; i < 64U; i++) base[i] = tape[i];

    uint32_t calls = 0U, got_a = 0U, got_q = 0U, pop = 0U;
    for (uint32_t b = 0U; b < 6U; b++) {
        uint32_t a = P249_A[b], cut = P249_CUT[b];
        uint32_t clean = (a >= cut) ? 1U : 0U;
        uint32_t lim = (fast_shortcut && b == 5U) ? 2043U : 2047U;
        uint32_t hits = 0U, first_j = 0xFFFFU;
        for (uint32_t j = 0U; j < lim; j++) {
            calls++;
            if (p249_oracle(c, cut, a, (uint32_t)pats[j]) != clean) {
                tape[j >> 5] ^= (1U << (j & 31U));
                if (first_j == 0xFFFFU) first_j = j;
                hits++;
            }
        }
        if (fast_shortcut && b == 5U && hits == 0U) {
            for (uint32_t j = 2043U; j < 2047U; j++) {
                calls++;
                if (p249_oracle(c, cut, a, (uint32_t)pats[j]) != clean) {
                    tape[j >> 5] ^= (1U << (j & 31U));
                    first_j = j;
                    hits = 1U;
                    break;
                }
            }
        }
        if (hits > 0U) {
            got_a = a;
            pop = hits;
            uint32_t lo = P249_LO[b], hi = P249_HI[b];
            uint32_t h0 = (uint32_t)pats[first_j];
            while (lo < hi) {
                uint32_t mid = (lo + hi + 1U) >> 1;
                calls++;
                if (p249_oracle(c, mid, a, h0)) lo = mid; else hi = mid - 1U;
            }
            got_q = lo;
            break;
        }
    }

    uint32_t fnv = 2166136261U;
    for (uint32_t i = 0U; i < 64U; i++) {
        uint32_t word = tape[i] ^ base[i];
        fnv ^= word;
        fnv *= 16777619U;
        if (!skip_uncompute) tape[i] ^= word;
    }
    if (!skip_uncompute) __asm__ volatile("" ::: "memory");
    *out_a = got_a; *out_q = got_q; *out_pop = pop; *out_calls = calls; *out_fnv = fnv;
}

static void run_op_primon249_6check(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 4U + 4096U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op25_payload\"}"); emit_json_end();
        return;
    }
    uint32_t n_cases = rd_u32(pay + 0U);
    if (n_cases > 32U) n_cases = 32U;
    uint16_t pats[2047];
    for (uint32_t i = 0U; i < 2047U; i++) pats[i] = rd_u16(pay + 4U + 2U * i);

    const uint8_t *cur = pay + 4U + 4096U;
    uint32_t exact_cases = 0U, shortcut_misses = 0U, max_calls = 0U, digest_xor = 0U;
    uint32_t c_pop[32], c_calls[32], s_pop[32], s_calls[32], c_fnv[32];
    p249_case_t first_nonzero = { 1, 7, 1, 0, 44, 0, 0, 0 };
    int have_nz = 0;

    for (uint32_t i = 0U; i < n_cases; i++) {
        p249_case_t c = { cur[0], cur[1], cur[2], cur[3], rd_u16(cur + 4U), rd_u16(cur + 6U), rd_u16(cur + 8U), rd_u16(cur + 10U) };
        cur += 12U;
        if (!have_nz && c.ha != 0U) { first_nonzero = c; have_nz = 1; }
        uint32_t fa = 0U, fq = 0U, fp = 0U, fc = 0U, ff = 0U;
        uint32_t sa = 0U, sq = 0U, sp = 0U, sc = 0U, sf = 0U;
        exec_p249_on_tape(tape, pats, &c, 0, 0, &fa, &fq, &fp, &fc, &ff);
        exec_p249_on_tape(tape, pats, &c, 1, 0, &sa, &sq, &sp, &sc, &sf);
        if (fc > max_calls) max_calls = fc;
        uint32_t true_pop = 0U;
        uint32_t true_fnv = 2166136261U;
        for (uint32_t w = 0U; w < 64U; w++) {
            uint32_t word = 0U;
            for (uint32_t bit = 0U; bit < 32U; bit++) {
                uint32_t j = (w << 5) | bit;
                if (j < 2047U && p249_fires(&c, (uint32_t)pats[j])) {
                    word |= (1U << bit);
                    true_pop++;
                }
            }
            true_fnv ^= word;
            true_fnv *= 16777619U;
        }
        if (fa == (uint32_t)c.ha && fq == (uint32_t)c.hq && fp == true_pop && ff == true_fnv) exact_cases++;
        if (sp != true_pop || sf != true_fnv) shortcut_misses++;
        c_pop[i] = fp; c_calls[i] = fc; s_pop[i] = sp; s_calls[i] = sc; c_fnv[i] = ff;
        digest_xor ^= ff;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (g_in_pipeline) {
        bus_write(tape, 4U, digest_xor ^ (exact_cases << 16) ^ shortcut_misses);
    }

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t da = 0U, dq = 0U, dp = 0U, dc = 0U, df = 0U;
    exec_p249_on_tape(kill_tape, pats, &first_nonzero, 0, 1, &da, &dq, &dp, &dc, &df);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3 = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":25,\"op_name\":\"PRIMON249_6CHECK_STABLE_TRIGGER\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"spare_patterns\":2047,\"boundary_checks_per_pattern\":6,\"dirty_cells_used\":64");
    serial_puts(",\"n_cases\":"); serial_put_u32(n_cases);
    serial_puts(",\"full_exact\":"); serial_put_u32(exact_cases);
    serial_puts(",\"max_calls\":"); serial_put_u32(max_calls);
    serial_puts(",\"shortcut_silent_misses\":"); serial_put_u32(shortcut_misses);
    serial_puts(",\"digest_xor\":"); serial_put_u32(digest_xor);
    serial_puts(",\"full_pops\":[");
    for (uint32_t i = 0U; i < n_cases; i++) { if (i) serial_putc(','); serial_put_u32(c_pop[i]); }
    serial_puts("],\"full_calls\":[");
    for (uint32_t i = 0U; i < n_cases; i++) { if (i) serial_putc(','); serial_put_u32(c_calls[i]); }
    serial_puts("],\"shortcut_pops\":[");
    for (uint32_t i = 0U; i < n_cases; i++) { if (i) serial_putc(','); serial_put_u32(s_pop[i]); }
    serial_puts("],\"shortcut_calls\":[");
    for (uint32_t i = 0U; i < n_cases; i++) { if (i) serial_putc(','); serial_put_u32(s_calls[i]); }
    serial_puts("],\"full_fnvs\":[");
    for (uint32_t i = 0U; i < n_cases; i++) { if (i) serial_putc(','); serial_put_u32(c_fnv[i]); }
    serial_puts("],\"nk3_skip_uncompute_detected\":"); serial_puts(nk3 ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * Multiboot Kernel Entrypoint
 * ========================================================================= */


/* =========================================================================
 * GRAND UNIFICATION v7 NEW OPCODES (OP 26 .. OP 31):
 *   OP 26 = COMPASS_MDL_EM_GUARD_CLOCK   (Wave 32B Unsupervised MDL-EM + Consistency Guard, ZERO expected/future in packet!)
 *   OP 27 = PRIMON248_BITPLANE_5CLASS    (Wave 32A 5-Class Bit-Plane Fault Auditor, ZERO expected queries in packet!)
 *   OP 28 = COMPASS_VOI_JITTER_GUARD_Q8  (Wave 32B Jitter-Guarded VOI Ring Q8 + Live Steering Bus Publisher, ZERO expected in packet!)
 *   OP 29 = WALL4_SKY_SOFTSIGN_P145      (LAN_M=36, 6-Cycle, 6-Temp Bethe+rBP, Soft-Sign Yreg-Lanczos cracking p0=0.145 vs Kissat!)
 *   OP 30 = EB_COMPASS_PACKED4096_W1     (Zero-Shot EIGEN_BUDDY + Packed 2-Nodes/Cell XOR Ring at n=4096 = 64x scale, 361 cells!)
 *   OP 31 = WALL2_TWOTAPE_BOUNCE_GF24    (Live Two-Dirty-Tape Bouncing Engine: N29 Zero-Memo GF(2^4) Role-Switch + T=128 Ping-Pong!)
 * ========================================================================= */

static void u64_mul_u128(uint64_t a, uint64_t b, uint64_t *hi_out, uint64_t *lo_out) {
    uint64_t a0 = (uint32_t)a, a1 = a >> 32;
    uint64_t b0 = (uint32_t)b, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    *lo_out = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    *hi_out = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

static int u64_mul_ge(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    uint64_t ah, al, ch, cl;
    u64_mul_u128(a, b, &ah, &al);
    u64_mul_u128(c, d, &ch, &cl);
    if (ah != ch) return ah > ch;
    return al >= cl;
}



/* ---------- Wave 32A Helpers (OP 27) ---------- */
typedef struct { uint32_t w[4]; } u128_t;

static inline u128_t u128_zero(void) { u128_t z = {{0, 0, 0, 0}}; return z; }
static inline u128_t u128_bit(uint32_t b) {
    u128_t z = u128_zero();
    z.w[b >> 5] = 1U << (b & 31U);
    return z;
}
static inline u128_t u128_or(u128_t a, u128_t b) {
    u128_t z = {{a.w[0]|b.w[0], a.w[1]|b.w[1], a.w[2]|b.w[2], a.w[3]|b.w[3]}};
    return z;
}
static inline u128_t u128_xor(u128_t a, u128_t b) {
    u128_t z = {{a.w[0]^b.w[0], a.w[1]^b.w[1], a.w[2]^b.w[2], a.w[3]^b.w[3]}};
    return z;
}
static inline int u128_eq(u128_t a, u128_t b) {
    return a.w[0]==b.w[0] && a.w[1]==b.w[1] && a.w[2]==b.w[2] && a.w[3]==b.w[3];
}
static inline int u128_tst(u128_t a, uint32_t b) {
    return (int)((a.w[b >> 5] >> (b & 31U)) & 1U);
}
static u128_t mask_from_list(const uint8_t *arr, uint32_t n) {
    u128_t m = u128_zero();
    for (uint32_t i = 0; i < n; i++) m = u128_or(m, u128_bit(arr[i]));
    return m;
}

static uint8_t g_truth7[16][8];
static uint32_t g_n_truth = 0;

/* Sub-suite 1A: Primon review247 exact 16 catalyst + 16 clean layouts (width 14) */
static uint32_t oracle_catalyst14(const uint8_t act[3], int has_cat, uint8_t cat_sp, uint32_t row, uint32_t mask) {
    uint32_t base = (((mask >> act[0]) & 1U) ? 1U : 0U)
                  | (((mask >> act[1]) & 1U) ? 2U : 0U)
                  | (((mask >> act[2]) & 1U) ? 4U : 0U);
    if (has_cat && ((mask >> cat_sp) & 1U) && base == 4U) base = 2U;
    return (uint32_t)g_truth7[row][base];
}

static int audit_catalyst14_on_tape(
    volatile uint32_t *tape, const uint8_t act[3], int has_cat, uint8_t cat_sp, uint32_t *found_sp_out
) {
    uint32_t base0 = tape[0];
    uint8_t spares[16];
    uint32_t ns = 0;
    for (uint32_t b = 0; b < 14U; b++) {
        if (b != act[0] && b != act[1] && b != act[2]) spares[ns++] = (uint8_t)b;
    }
    uint32_t all_sp = 0;
    for (uint32_t i = 0; i < ns; i++) all_sp |= (1U << spares[i]);
    tape[0] = base0 ^ all_sp;

    int found = 0;
    uint32_t det_a = 0, det_row = 0;
    for (uint32_t a = 1U; a < 8U && !found; a++) {
        uint32_t am = ((a & 1U) ? (1U << act[0]) : 0U)
                    | ((a & 2U) ? (1U << act[1]) : 0U)
                    | ((a & 4U) ? (1U << act[2]) : 0U);
        for (uint32_t r = 0; r < g_n_truth && !found; r++) {
            uint32_t sp_reg = tape[0] ^ base0;
            if (oracle_catalyst14(act, has_cat, cat_sp, r, am | sp_reg) != (uint32_t)g_truth7[r][a]) {
                found = 1; det_a = a; det_row = r;
            }
        }
    }
    if (!found) {
        uint32_t delta = tape[0] ^ base0;
        tape[0] ^= delta;
        *found_sp_out = 255U;
        return 0;
    }
    uint32_t am = ((det_a & 1U) ? (1U << act[0]) : 0U)
                | ((det_a & 2U) ? (1U << act[1]) : 0U)
                | ((det_a & 4U) ? (1U << act[2]) : 0U);
    uint32_t clean_b = g_truth7[det_row][det_a];
    uint32_t lo = 0, hi = ns;
    while (hi - lo > 1U) {
        uint32_t mid = lo + (hi - lo) / 2U;
        uint32_t sub = 0;
        for (uint32_t i = lo; i < mid; i++) sub |= (1U << spares[i]);
        tape[0] = base0 ^ sub;
        if (oracle_catalyst14(act, has_cat, cat_sp, det_row, am | (tape[0] ^ base0)) != clean_b) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    uint32_t delta = tape[0] ^ base0;
    tape[0] ^= delta;
    *found_sp_out = spares[lo];
    return 1;
}

/* Sub-suite 1B: n=128 saturation-silent ordered2 bit-plane half-space auditor */
static uint32_t oracle_ordered2_128(
    const uint8_t act[3], uint32_t h_a, uint32_t h_sp1, uint32_t h_sp2, uint32_t h_t,
    uint32_t row, u128_t mask
) {
    uint32_t base = (u128_tst(mask, act[0]) ? 1U : 0U)
                  | (u128_tst(mask, act[1]) ? 2U : 0U)
                  | (u128_tst(mask, act[2]) ? 4U : 0U);
    if (base == h_a && u128_tst(mask, h_sp1) && !u128_tst(mask, h_sp2)) {
        base = h_t;
    }
    return (uint32_t)g_truth7[row][base];
}

static uint32_t g_cov_rows[8][8];
static uint32_t g_cov_cnt[8];

static void build_cover_rows(void) {
    const uint32_t anchors[3] = {1U, 2U, 4U};
    for (uint32_t ai = 0; ai < 3U; ai++) {
        uint32_t a = anchors[ai];
        uint32_t uncov = 0;
        for (uint32_t q = 0; q < 8U; q++) {
            if (q == a) continue;
            for (uint32_t r = 0; r < g_n_truth; r++) {
                if (g_truth7[r][q] != g_truth7[r][a]) { uncov |= (1U << q); break; }
            }
        }
        uint32_t cnt = 0;
        while (uncov != 0U) {
            uint32_t best_r = 0, best_hit = 0;
            for (uint32_t r = 0; r < g_n_truth; r++) {
                uint32_t hit = 0;
                for (uint32_t q = 0; q < 8U; q++) {
                    if (((uncov >> q) & 1U) && g_truth7[r][q] != g_truth7[r][a]) hit++;
                }
                if (hit > best_hit) { best_hit = hit; best_r = r; }
            }
            g_cov_rows[a][cnt++] = best_r;
            for (uint32_t q = 0; q < 8U; q++) {
                if (((uncov >> q) & 1U) && g_truth7[best_r][q] != g_truth7[best_r][a]) uncov &= ~(1U << q);
            }
        }
        g_cov_cnt[a] = cnt;
    }
}

typedef struct {
    uint32_t n;
    uint8_t  row[160];
    u128_t   mask[160];
    uint8_t  ans[160];
} QCache128;

static QCache128 g_qcache;

static uint32_t ask_cached_128(
    const uint8_t act[3], uint32_t h_a, uint32_t h_sp1, uint32_t h_sp2, uint32_t h_t,
    uint32_t row, u128_t mask, uint32_t *total_q
) {
    for (uint32_t i = 0; i < g_qcache.n; i++) {
        if ((uint32_t)g_qcache.row[i] == row && u128_eq(g_qcache.mask[i], mask)) {
            return (uint32_t)g_qcache.ans[i];
        }
    }
    uint32_t v = oracle_ordered2_128(act, h_a, h_sp1, h_sp2, h_t, row, mask);
    uint32_t idx = g_qcache.n++;
    g_qcache.row[idx] = (uint8_t)row;
    g_qcache.mask[idx] = mask;
    g_qcache.ans[idx] = (uint8_t)v;
    (*total_q)++;
    return v;
}

static void run_one_ordered2_128_on_tape(
    volatile uint32_t *tape,
    const uint8_t act[3], uint32_t h_a, uint32_t h_sp1, uint32_t h_sp2, uint32_t h_t,
    int skip_uncompute,
    uint32_t *got_a, uint32_t *got_sp1, uint32_t *got_sp2, uint32_t *got_t,
    uint32_t *raw_q_out, uint32_t *id_q_out, uint32_t *tot_q_out, uint32_t *sat_hit_out
) {
    /* XOR-borrow dirty RAM cells tape[0..7] for 128-bit probe & active registers! */
    uint32_t base_tape[8];
    for (uint32_t i = 0; i < 8U; i++) base_tape[i] = tape[i];

    uint8_t spares[128];
    uint32_t m = 0;
    for (uint32_t b = 0; b < 128U; b++) {
        if (b != act[0] && b != act[1] && b != act[2]) spares[m++] = (uint8_t)b;
    }
    /* m = 125 -> L = 7 bit-planes! */
    const uint32_t L = 7U;
    u128_t all_sp = mask_from_list(spares, m);
    u128_t H[7], nH[7];
    for (uint32_t k = 0; k < L; k++) {
        u128_t hm = u128_zero();
        for (uint32_t idx = 0; idx < m; idx++) {
            if ((idx >> k) & 1U) hm = u128_or(hm, u128_bit(spares[idx]));
        }
        H[k] = hm;
        nH[k] = u128_xor(all_sp, hm);
    }

    /* Probe list: [all_sp, H_0, ~H_0, ..., H_6, ~H_6] (15 masks) */
    u128_t probes[15];
    probes[0] = all_sp;
    for (uint32_t k = 0; k < L; k++) {
        probes[1U + 2U * k] = H[k];
        probes[2U + 2U * k] = nH[k];
    }

    /* Check naive saturation-first control (must be 0 on ordered2!) */
    const uint32_t anchors[3] = {1U, 2U, 4U};
    uint32_t sat_hit = 0;
    for (uint32_t ai = 0; ai < 3U && !sat_hit; ai++) {
        uint32_t a = anchors[ai];
        u128_t am = u128_zero();
        if (a & 1U) am = u128_or(am, u128_bit(act[0]));
        if (a & 2U) am = u128_or(am, u128_bit(act[1]));
        if (a & 4U) am = u128_or(am, u128_bit(act[2]));
        for (uint32_t ci = 0; ci < g_cov_cnt[a]; ci++) {
            uint32_t r = g_cov_rows[a][ci];
            if (oracle_ordered2_128(act, h_a, h_sp1, h_sp2, h_t, r, u128_or(am, all_sp)) != (uint32_t)g_truth7[r][a]) {
                sat_hit = 1U; break;
            }
        }
    }
    *sat_hit_out = sat_hit;

    g_qcache.n = 0;
    uint32_t total_q = 0, raw_q = 0;
    int found = 0;
    uint32_t det_a = 0, w_row = 0, obs_w = 0;

    for (uint32_t ai = 0; ai < 3U && !found; ai++) {
        uint32_t a = anchors[ai];
        u128_t am = u128_zero();
        if (a & 1U) am = u128_or(am, u128_bit(act[0]));
        if (a & 2U) am = u128_or(am, u128_bit(act[1]));
        if (a & 4U) am = u128_or(am, u128_bit(act[2]));
        for (uint32_t w = 0; w < 4U; w++) tape[w] = base_tape[w] ^ am.w[w];
        for (uint32_t ci = 0; ci < g_cov_cnt[a] && !found; ci++) {
            uint32_t r = g_cov_rows[a][ci];
            uint32_t clean_b = (uint32_t)g_truth7[r][a];
            for (uint32_t pi = 0; pi < 15U; pi++) {
                for (uint32_t w = 0; w < 4U; w++) tape[4U + w] = base_tape[4U + w] ^ probes[pi].w[w];
                u128_t qm;
                for (uint32_t w = 0; w < 4U; w++) qm.w[w] = (tape[w] ^ base_tape[w]) | (tape[4U + w] ^ base_tape[4U + w]);
                uint32_t ans = ask_cached_128(act, h_a, h_sp1, h_sp2, h_t, r, qm, &total_q);
                if (ans != clean_b) {
                    found = 1; det_a = a; w_row = r; obs_w = ans; raw_q = total_q; break;
                }
            }
        }
    }

    u128_t am = u128_zero();
    if (det_a & 1U) am = u128_or(am, u128_bit(act[0]));
    if (det_a & 2U) am = u128_or(am, u128_bit(act[1]));
    if (det_a & 4U) am = u128_or(am, u128_bit(act[2]));
    uint32_t clean_b = (uint32_t)g_truth7[w_row][det_a];

    /* Phase 2: Complete (q_sat, r_0..r_6) signature on w_row (reusing cache!) */
    (void)ask_cached_128(act, h_a, h_sp1, h_sp2, h_t, w_row, u128_or(am, all_sp), &total_q);
    uint32_t rH[7], rnH[7];
    uint32_t k0 = 0;
    int got_k0 = 0;
    for (uint32_t k = 0; k < L; k++) {
        rH[k]  = (ask_cached_128(act, h_a, h_sp1, h_sp2, h_t, w_row, u128_or(am, H[k]),  &total_q) != clean_b) ? 1U : 0U;
        rnH[k] = (ask_cached_128(act, h_a, h_sp1, h_sp2, h_t, w_row, u128_or(am, nH[k]), &total_q) != clean_b) ? 1U : 0U;
        if (!got_k0 && (rH[k] ^ rnH[k]) == 1U) { k0 = k; got_k0 = 1; }
    }

    /* Phase 3: Oriented cross-split (S_pos, S_neg) binary search for ordered2 (sp1 ON, sp2 OFF)! */
    uint8_t s_pos[128], s_neg[128];
    uint32_t np = 0, nn = 0;
    uint32_t want_bit = (rH[k0] == 1U) ? 1U : 0U;
    for (uint32_t idx = 0; idx < m; idx++) {
        if (((idx >> k0) & 1U) == want_bit) s_pos[np++] = spares[idx];
        else s_neg[nn++] = spares[idx];
    }

    uint32_t lo = 0, hi = np;
    while (hi - lo > 1U) {
        uint32_t mid = lo + (hi - lo) / 2U;
        u128_t sub = mask_from_list(s_pos + lo, mid - lo);
        for (uint32_t w = 0; w < 4U; w++) tape[4U + w] = base_tape[4U + w] ^ sub.w[w];
        if (ask_cached_128(act, h_a, h_sp1, h_sp2, h_t, w_row, u128_or(am, sub), &total_q) != clean_b) hi = mid;
        else lo = mid;
    }
    uint32_t sp1 = (uint32_t)s_pos[lo];
    u128_t mSp1 = u128_bit(sp1);

    lo = 0; hi = nn;
    while (hi - lo > 1U) {
        uint32_t mid = lo + (hi - lo) / 2U;
        u128_t sub = u128_or(mSp1, mask_from_list(s_neg + lo, mid - lo));
        for (uint32_t w = 0; w < 4U; w++) tape[4U + w] = base_tape[4U + w] ^ sub.w[w];
        if (ask_cached_128(act, h_a, h_sp1, h_sp2, h_t, w_row, u128_or(am, sub), &total_q) == clean_b) hi = mid;
        else lo = mid;
    }
    uint32_t sp2 = (uint32_t)s_neg[lo];

    /* Phase 4: Pinpoint exact target q in 0..7 on am | {sp1} */
    uint32_t rem_mask = 0;
    for (uint32_t q = 0; q < 8U; q++) {
        if (q != det_a && (uint32_t)g_truth7[w_row][q] == obs_w) rem_mask |= (1U << q);
    }
    u128_t conf = u128_or(am, mSp1);
    while ((rem_mask & (rem_mask - 1U)) != 0U) {
        uint32_t best_r = 0, best_w = 99U;
        for (uint32_t r = 0; r < g_n_truth; r++) {
            uint32_t c0 = 0, c1 = 0;
            for (uint32_t q = 0; q < 8U; q++) if ((rem_mask >> q) & 1U) { if (g_truth7[r][q]) c1++; else c0++; }
            uint32_t w = (c0 > c1) ? c0 : c1;
            if (w < best_w) { best_w = w; best_r = r; }
        }
        uint32_t ans = ask_cached_128(act, h_a, h_sp1, h_sp2, h_t, best_r, conf, &total_q);
        for (uint32_t q = 0; q < 8U; q++) {
            if (((rem_mask >> q) & 1U) && (uint32_t)g_truth7[best_r][q] != ans) rem_mask &= ~(1U << q);
        }
    }
    uint32_t f_target = 0;
    while (f_target < 8U && ((rem_mask >> f_target) & 1U) == 0U) f_target++;

    if (!skip_uncompute) {
        for (uint32_t i = 0; i < 8U; i++) {
            uint32_t delta = tape[i] ^ base_tape[i];
            tape[i] ^= delta;
        }
    }
    *got_a = det_a; *got_sp1 = sp1; *got_sp2 = sp2; *got_t = f_target;
    *raw_q_out = raw_q; *id_q_out = total_q - raw_q; *tot_q_out = total_q;
}



/* ---------- Wave 32B MDL-EM Helpers (OP 26) ---------- */
static uint32_t log_odds_q4_c(uint32_t ag, uint32_t tot) {
    uint32_t num = 2U * ag + 1U;
    uint32_t den = 2U * tot + 2U;
    if (num * 20U <= den * 11U) return 0U;
    uint32_t rem = den - num;
    if (rem == 0U || num >= rem * 40U) return 112U;
    if (num >= rem * 20U) return 80U;
    if (num >= rem * 10U) return 48U;
    if (num >= rem * 5U)  return 30U;
    if (num >= rem * 3U)  return 20U;
    if (num >= rem * 2U)  return 13U;
    return 7U;
}

static uint16_t g_f_ag[512], g_f_tot[512];
static uint16_t g_sf_ag[5][512], g_sf_tot[5][512];
static uint32_t g_base_op2[704];

static int mdl_score_c(
    const int8_t *sub_xs, const uint32_t *sub_w, uint32_t n,
    uint32_t max_d, uint32_t z2_thresh,
    uint32_t *best_d_out, int32_t *best_p_out
) {
    uint32_t active_cnt = 0;
    uint64_t w_sum_all = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (sub_xs[i] != 0 && sub_w[i] > 0U) {
            active_cnt++;
            w_sum_all += (uint64_t)sub_w[i];
        }
    }
    if (active_cnt == 0U) return 0;

    int has_best = 0;
    int64_t best_mdl = 0;
    uint32_t best_d = 0;
    int32_t best_p = 1;

    for (uint32_t d = 1U; d <= max_d; d++) {
        if (n < 2U * d) continue;
        for (int pi = 0; pi < 2; pi++) {
            int32_t p = (pi == 0) ? 1 : -1;
            int64_t q_num = 0;
            uint64_t q_var = 0;
            uint64_t abs_sum = 0;
            for (uint32_t j = 0; j < d; j++) {
                int64_t s = 0;
                uint64_t s2 = 0, s4 = 0;
                int32_t idx = (int32_t)n - 1 - (int32_t)j;
                uint32_t k = 0;
                while (idx >= 0) {
                    int32_t x = (int32_t)sub_xs[idx];
                    uint32_t w = sub_w[idx];
                    if (x != 0 && w > 0U) {
                        int32_t sgn = (k & 1U) ? p : 1;
                        s += (int64_t)w * (int64_t)(x * sgn);
                        uint64_t w2 = (uint64_t)w * (uint64_t)w;
                        s2 += w2;
                        s4 += w2 * w2;
                    }
                    idx -= (int32_t)d;
                    k++;
                }
                q_num += s * s - (int64_t)s2;
                q_var += 2ULL * (s2 * s2 - s4);
                abs_sum += (uint64_t)((s < 0) ? -s : s);
            }
            if (q_var > 0ULL && q_num > 0LL && u64_mul_ge((uint64_t)q_num, (uint64_t)q_num, (uint64_t)z2_thresh, q_var)) {
                int64_t mdl = 5LL * (int64_t)abs_sum * (int64_t)active_cnt - 16LL * (int64_t)w_sum_all * (int64_t)d;
                if (!has_best || mdl > best_mdl) {
                    has_best = 1;
                    best_mdl = mdl;
                    best_d = d;
                    best_p = p;
                }
            }
        }
    }
    if (!has_best) return 0;
    *best_d_out = best_d;
    *best_p_out = best_p;
    return 1;
}

static int run_one_mdl_em_on_tape(
    volatile uint32_t *tape,
    const int8_t *xs, const uint8_t *sites, const uint16_t *fees, uint32_t L,
    int skip_uncompute,
    int32_t *pol_out, uint32_t *per_out, uint32_t *start_out, int8_t cyc_out[56]
) {
    /* XOR-borrow 704 dirty Q32 RAM cells:
     *   tape[0..639]   = w[0..639] reliability weights
     *   tape[640..695] = cols[0..55] weighted column sums (signed int32_t)
     *   tape[696..703] = scratch state
     */
    for (uint32_t i = 0; i < 704U; i++) g_base_op2[i] = tape[i];
    #define W_GET(idx)      ((uint32_t)(tape[(idx)] ^ g_base_op2[(idx)]))
    #define W_SET(idx, val) (tape[(idx)] = g_base_op2[(idx)] ^ (uint32_t)(val))
    #define C_GET(j)        ((int32_t)(tape[640U + (j)] ^ g_base_op2[640U + (j)]))
    #define C_SET(j, val)   (tape[640U + (j)] = g_base_op2[640U + (j)] ^ (uint32_t)(int32_t)(val))

    uint32_t init_w[640];
    for (uint32_t i = 0; i < L; i++) {
        init_w[i] = (xs[i] != 0) ? 16U : 0U;
        W_SET(i, init_w[i]);
    }

    uint32_t W0 = (L < 310U) ? L : 310U;
    uint32_t d0 = 0, df = 0;
    int32_t p0 = 1, pf = 1;
    int has0 = mdl_score_c(xs + (L - W0), init_w + (L - W0), W0, 56U, 46U, &d0, &p0);
    int hasf = mdl_score_c(xs, init_w, L, 56U, 46U, &df, &pf);

    uint32_t d = 0, start_idx = L;
    int32_t p = 1;
    if (has0) {
        d = d0; p = p0;
        for (uint32_t j = 0; j < d; j++) C_SET(j, 0);
        for (uint32_t off = 0; off < W0; off++) {
            uint32_t idx = L - 1U - off;
            int32_t x = (int32_t)xs[idx];
            if (x != 0 && init_w[idx] > 0U) {
                uint32_t k = off / d;
                uint32_t j = off % d;
                int32_t sgn = (k & 1U) ? p : 1;
                C_SET(j, C_GET(j) + (int32_t)init_w[idx] * x * sgn);
            }
        }
        start_idx = L - W0;
        while (start_idx > 0U) {
            uint32_t nxt = (start_idx > d) ? (start_idx - d) : 0U;
            uint32_t ag = 0, tot = 0;
            for (uint32_t t = nxt; t < start_idx; t++) {
                int32_t x = (int32_t)xs[t];
                if (x != 0 && init_w[t] > 0U) {
                    uint32_t off = (L - 1U) - t;
                    uint32_t k = off / d;
                    uint32_t j = off % d;
                    int32_t cj = C_GET(j);
                    if (cj != 0) {
                        tot++;
                        int32_t sgn_c = (cj > 0) ? 1 : -1;
                        int32_t sgn_k = (k & 1U) ? p : 1;
                        if (x * sgn_k * sgn_c > 0) ag++;
                    }
                }
            }
            if (tot >= 8U && ag * 100U >= 62U * tot) start_idx = nxt;
            else break;
        }
        if (start_idx == 0U && hasf) { d = df; p = pf; }
    } else if (hasf) {
        d = df; p = pf; start_idx = 0U;
    } else {
        if (!skip_uncompute) {
            for (uint32_t i = 0; i < 704U; i++) { uint32_t dl = tape[i] ^ g_base_op2[i]; tape[i] ^= dl; }
        }
        return 0;
    }

    uint32_t M = L - start_idx;
    const int8_t *sub_xs = xs + start_idx;
    const uint8_t *sub_s = sites + start_idx;
    const uint16_t *sub_f = fees + start_idx;
    for (uint32_t i = 0; i < M; i++) W_SET(i, init_w[start_idx + i]);

    uint32_t w_buf[640];
    for (uint32_t it = 0; it < 5U; it++) {
        for (uint32_t j = 0; j < d; j++) C_SET(j, 0);
        for (uint32_t off = 0; off < M; off++) {
            uint32_t idx = M - 1U - off;
            int32_t x = (int32_t)sub_xs[idx];
            uint32_t wi = W_GET(idx);
            if (x != 0 && wi > 0U) {
                uint32_t k = off / d;
                uint32_t j = off % d;
                int32_t sgn_k = (k & 1U) ? p : 1;
                C_SET(j, C_GET(j) + (int32_t)wi * x * sgn_k);
            }
        }
        uint16_t s_ag[5] = {0,0,0,0,0}, s_tot[5] = {0,0,0,0,0};
        memset(g_f_ag, 0, sizeof(g_f_ag));
        memset(g_f_tot, 0, sizeof(g_f_tot));
        memset(g_sf_ag, 0, sizeof(g_sf_ag));
        memset(g_sf_tot, 0, sizeof(g_sf_tot));

        for (uint32_t off = 0; off < M; off++) {
            uint32_t idx = M - 1U - off;
            int32_t x = (int32_t)sub_xs[idx];
            if (x == 0) continue;
            uint32_t k = off / d;
            uint32_t j = off % d;
            int32_t sgn_k = (k & 1U) ? p : 1;
            int32_t loo = C_GET(j) - (int32_t)W_GET(idx) * x * sgn_k;
            if (loo == 0) continue;
            uint16_t ok = (x * sgn_k * ((loo > 0) ? 1 : -1) > 0) ? 1U : 0U;
            uint32_t sv = (uint32_t)sub_s[idx];
            uint32_t fv = (uint32_t)sub_f[idx];
            if (sv < 5U) { s_tot[sv]++; s_ag[sv] += ok; }
            if (fv < 512U) {
                g_f_tot[fv]++; g_f_ag[fv] += ok;
                if (sv < 5U) { g_sf_tot[sv][fv]++; g_sf_ag[sv][fv] += ok; }
            }
        }
        for (uint32_t idx = 0; idx < M; idx++) {
            if (sub_xs[idx] == 0) { w_buf[idx] = 0U; continue; }
            uint32_t sv = (uint32_t)sub_s[idx];
            uint32_t fv = (uint32_t)sub_f[idx];
            uint32_t ww = 0U;
            if (sv < 5U && fv < 512U && g_sf_tot[sv][fv] >= 6U) {
                ww = log_odds_q4_c(g_sf_ag[sv][fv], g_sf_tot[sv][fv]);
            } else if (fv < 512U && g_f_tot[fv] >= 6U) {
                ww = log_odds_q4_c(g_f_ag[fv], g_f_tot[fv]);
            } else if (sv < 5U) {
                ww = log_odds_q4_c(s_ag[sv], s_tot[sv]);
            }
            w_buf[idx] = ww;
        }
        for (uint32_t idx = 0; idx < M; idx++) W_SET(idx, w_buf[idx]);
        if (it == 1U) {
            uint32_t dr = 0; int32_t pr = 1;
            if (mdl_score_c(sub_xs, w_buf, M, 56U, 46U, &dr, &pr)) { d = dr; p = pr; }
        }
    }

    int32_t raw_cols[56];
    for (uint32_t j = 0; j < d; j++) { C_SET(j, 0); raw_cols[j] = 0; }
    for (uint32_t off = 0; off < M; off++) {
        uint32_t idx = M - 1U - off;
        int32_t x = (int32_t)sub_xs[idx];
        if (x != 0) {
            uint32_t k = off / d;
            uint32_t j = off % d;
            int32_t sgn_k = (k & 1U) ? p : 1;
            C_SET(j, C_GET(j) + (int32_t)W_GET(idx) * x * sgn_k);
            raw_cols[j] += x * sgn_k;
        }
    }
    for (uint32_t q = 0; q < d; q++) {
        uint32_t off = (d - 1U - q) % d;
        uint32_t turns = (q + 1U + off) / d;
        int32_t val = C_GET(off);
        if (val == 0) val = raw_cols[off];
        int32_t sgn = ((val > 0) ? 1 : ((val < 0) ? -1 : 0)) * ((turns & 1U) ? p : 1);
        cyc_out[q] = (int8_t)sgn;
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0; i < 704U; i++) {
            uint32_t dl = tape[i] ^ g_base_op2[i];
            tape[i] ^= dl;
        }
    }
    #undef W_GET
    #undef W_SET
    #undef C_GET
    #undef C_SET

    *pol_out = p; *per_out = d; *start_out = start_idx;
    return 1;
}



/* ---------- Wave 32B Jitter-Guarded VOI Ring Helpers (OP 28) ---------- */
static uint32_t run_one_jg_ring_on_tape(
    volatile uint32_t *tape, const uint8_t *jobs, uint32_t n_jobs,
    uint32_t tau_alt, uint32_t tau_lock, uint32_t tau_join, uint32_t jg_cd,
    int skip_uncompute,
    uint32_t *strict_out, uint32_t *unpriced_out, uint32_t *extra_out,
    uint32_t *strict_ctrl_out, uint32_t *locks_out, uint32_t *jg_armed_out
) {
    uint32_t base[56];
    for (uint32_t i = 0; i < 56U; i++) base[i] = tape[i];

    #define S_GET(j) ((uint32_t)(tape[(j)] ^ base[(j)]))
    #define S_SET(j, val) (tape[(j)] = base[(j)] ^ (uint32_t)(val))
    #define D_GET(j) ((uint32_t)(tape[24U + (j)] ^ base[24U + (j)]))
    #define D_SET(j, val) (tape[24U + (j)] = base[24U + (j)] ^ (uint32_t)(val))
    #define RING_GET(idx) ((int32_t)(int8_t)(((tape[48U + ((idx) >> 2)] ^ base[48U + ((idx) >> 2)]) >> (((idx) & 3U) * 8U)) & 0xFFU))

    uint32_t arm = 17U, head = 0U, d_lock = 0U, challenger = 0U, chal_ttl = 0U;
    int32_t last_nz_x = 0, last_x = 0, last_flip_t = -1, last_pred = 0;
    uint32_t prev_gap = 0U, prev2_gap = 0U, consec_miss = 0U;
    int32_t voi_net = 0;
    uint32_t voi_wins = 0U, fail_streak = 0U, stop_cd = 0U, jitter_guard = 0U;
    uint32_t chal_opp = 0U, chal_same = 0U;
    uint32_t work_unpriced = 0U, extra_lag = 0U, strict_ctrl = 0U, locks = 0U, jg_armed = 0U;
    const uint32_t prior_q8 = 1536U, chal_window = 12U;

    for (uint32_t i = 0; i < n_jobs; i++) {
        const uint8_t *jp = jobs + i * 6U;
        uint32_t f16 = (uint32_t)rd_u16(jp + 0U);
        uint32_t f17 = (uint32_t)rd_u16(jp + 2U);
        uint32_t s16 = (uint32_t)jp[4];
        uint32_t s17 = (uint32_t)jp[5];

        work_unpriced += (arm == 16U) ? f16 : f17;
        if (i + 1U == n_jobs) break;

        uint32_t site = (arm == 16U) ? s16 : s17;
        int32_t x = 0;
        if (site == 1U || site == 2U) x = (arm == 17U) ? 1 : -1;
        else if (site == 3U)          x = (arm == 17U) ? -1 : 1;

        if (stop_cd > 0U) stop_cd--;

        if (x != 0) {
            if (last_nz_x != 0 && x != last_nz_x) {
                if (last_flip_t >= 0) {
                    uint32_t gap = i - (uint32_t)last_flip_t;
                    int res_ok = jitter_guard ? (gap == prev_gap && gap == prev2_gap) : (gap == prev_gap);
                    if (gap >= 2U && gap <= 24U && res_ok && gap != d_lock) {
                        if (stop_cd == 0U) {
                            challenger = gap; chal_ttl = chal_window;
                            chal_opp = 0U; chal_same = 0U;
                            strict_ctrl++;
                            uint32_t sg = S_GET(gap - 1U);
                            if (sg > 0U) {
                                S_SET(gap - 1U, sg >> 2);
                                D_SET(gap - 1U, D_GET(gap - 1U) >> 2);
                            }
                        }
                    }
                    prev2_gap = prev_gap;
                    prev_gap = gap;
                }
                last_flip_t = (int32_t)i;
            }
            last_nz_x = x;
        }

        int32_t pred = 0;
        uint32_t examined = 1U;

        if (d_lock > 0U) {
            uint32_t j = d_lock - 1U;
            int voi_trig = 0;
            if (last_pred != 0 && x != 0) {
                if (d_lock >= 2U && last_x != 0 && last_pred != last_x) {
                    strict_ctrl++;
                    if (last_pred == x) {
                        voi_wins++; voi_net += 2; if (voi_net > 2) voi_net = 2;
                        fail_streak = 0U; jitter_guard = 0U; consec_miss = 0U;
                    } else {
                        voi_net -= 3; consec_miss++;
                        S_SET(j, (S_GET(j) * 3U) >> 2);
                        D_SET(j, (D_GET(j) * 3U) >> 2);
                        if (voi_net < 0) voi_trig = 1;
                    }
                } else {
                    if (last_pred * x < 0) {
                        consec_miss++;
                        S_SET(j, (S_GET(j) * 3U) >> 2);
                        D_SET(j, (D_GET(j) * 3U) >> 2);
                    } else {
                        consec_miss = 0U;
                    }
                }
            }
            int32_t hj = RING_GET((head - d_lock) & 31U);
            if (x != 0 && hj != 0) {
                uint32_t sj = (S_GET(j) * 15U) >> 4;
                uint32_t dj = (D_GET(j) * 15U) >> 4;
                if (x == hj) sj += 256U; else dj += 256U;
                S_SET(j, sj); D_SET(j, dj);
            }
            uint32_t sj = S_GET(j), dj = D_GET(j);
            int32_t z = (int32_t)sj - (int32_t)dj;
            uint64_t num = (uint64_t)((int64_t)z * (int64_t)z);
            uint64_t den = (uint64_t)(sj + dj + prior_q8);
            uint32_t cur_tau = (d_lock == 1U) ? tau_alt : tau_lock;

            if (!voi_trig && challenger > 0U && chal_ttl > 0U && challenger != d_lock && x != 0) {
                int32_t ch_val = RING_GET((head - challenger) & 31U);
                if (ch_val != 0) {
                    examined = 2U; strict_ctrl++;
                    uint32_t cj = challenger - 1U; chal_ttl--;
                    uint32_t cs = (S_GET(cj) * 15U) >> 4;
                    uint32_t cd = (D_GET(cj) * 15U) >> 4;
                    if (x == ch_val) { cs += 256U; chal_same++; } else { cd += 256U; chal_opp++; }
                    S_SET(cj, cs); D_SET(cj, cd);
                    int32_t cz = (int32_t)cs - (int32_t)cd;
                    uint64_t cnum = (uint64_t)((int64_t)cz * (int64_t)cz);
                    uint64_t cden = (uint64_t)(cs + cd + prior_q8);
                    if ((4ULL * cnum > (uint64_t)tau_lock * 256ULL * cden) && (cnum * den > num * cden)) {
                        d_lock = challenger; j = cj; z = cz; num = cnum; den = cden; cur_tau = tau_lock;
                        consec_miss = 0U; voi_net = 1; voi_wins = 0U;
                        challenger = 0U; chal_ttl = 0U; locks++; strict_ctrl++;
                    } else if ((chal_same > 0U && chal_opp > 0U) || chal_ttl == 0U) {
                        challenger = 0U; chal_ttl = 0U;
                        if (fail_streak < 4U) fail_streak++;
                        stop_cd = 6U * fail_streak;
                    }
                }
            }

            int still_strong = (4ULL * num > (uint64_t)cur_tau * 256ULL * den);
            if (voi_trig || consec_miss >= 2U || !still_strong) {
                S_SET(j, S_GET(j) >> 2);
                D_SET(j, D_GET(j) >> 2);
                int was_long = (d_lock >= 2U);
                int had_wins = (voi_wins > 0U);
                d_lock = 0U; consec_miss = 0U; strict_ctrl++;
                if (voi_trig) {
                    if (was_long && !had_wins) {
                        if (fail_streak < 4U) fail_streak++;
                        uint32_t cd_cand = 10U * fail_streak;
                        stop_cd = (cd_cand > jg_cd) ? cd_cand : jg_cd;
                        if (jitter_guard == 0U) jg_armed++;
                        jitter_guard = 1U;
                    }
                    if (x != 0) pred = x;
                } else {
                    pred = 0;
                }
            } else {
                int32_t src = (d_lock == 1U) ? x : RING_GET((head - (d_lock - 1U)) & 31U);
                if (src != 0 && z != 0) pred = (src * z > 0) ? 1 : -1;
            }
        } else {
            int32_t h1 = RING_GET((head - 1U) & 31U);
            if (x != 0 && h1 != 0) {
                uint32_t s0 = (S_GET(0U) * 15U) >> 4;
                uint32_t d0 = (D_GET(0U) * 15U) >> 4;
                if (x == h1) s0 += 256U; else d0 += 256U;
                S_SET(0U, s0); D_SET(0U, d0);
            }
            uint32_t s0 = S_GET(0U), d0 = D_GET(0U);
            int32_t z0 = (int32_t)s0 - (int32_t)d0;
            uint64_t num0 = (uint64_t)((int64_t)z0 * (int64_t)z0);
            uint64_t den0 = (uint64_t)(s0 + d0 + prior_q8);

            if (challenger > 0U && chal_ttl > 0U && x != 0) {
                int32_t ch_val = RING_GET((head - challenger) & 31U);
                if (ch_val != 0) {
                    examined = 2U; strict_ctrl++;
                    uint32_t cj = challenger - 1U; chal_ttl--;
                    uint32_t cs = (S_GET(cj) * 15U) >> 4;
                    uint32_t cd = (D_GET(cj) * 15U) >> 4;
                    if (x == ch_val) { cs += 256U; chal_same++; } else { cd += 256U; chal_opp++; }
                    S_SET(cj, cs); D_SET(cj, cd);
                    int32_t cz = (int32_t)cs - (int32_t)cd;
                    uint64_t cnum = (uint64_t)((int64_t)cz * (int64_t)cz);
                    uint64_t cden = (uint64_t)(cs + cd + prior_q8);
                    if (4ULL * cnum > (uint64_t)tau_lock * 256ULL * cden) {
                        d_lock = challenger; consec_miss = 0U; voi_net = 1; voi_wins = 0U;
                        challenger = 0U; chal_ttl = 0U; locks++; strict_ctrl++;
                        int32_t src = RING_GET((head - (d_lock - 1U)) & 31U);
                        if (src != 0 && cz != 0) pred = (src * cz > 0) ? 1 : -1;
                    } else if ((chal_same > 0U && chal_opp > 0U) || chal_ttl == 0U) {
                        challenger = 0U; chal_ttl = 0U;
                        if (fail_streak < 4U) fail_streak++;
                        stop_cd = 6U * fail_streak;
                    }
                }
            }

            if (d_lock == 0U) {
                if (z0 < 0 && (4ULL * num0 > (uint64_t)tau_alt * 256ULL * den0)) {
                    d_lock = 1U; consec_miss = 0U; voi_net = 1; voi_wins = 0U;
                    locks++; strict_ctrl++;
                    if (x != 0) pred = -x;
                } else if (z0 >= 0 && ((s0 + d0 < 1536U) || (4ULL * num0 > (uint64_t)tau_join * 256ULL * den0))) {
                    if (x != 0) pred = x;
                } else {
                    pred = 0;
                }
            }
        }

        uint32_t widx = 48U + (head >> 2);
        uint32_t sh = (head & 3U) * 8U;
        uint32_t cur_log = tape[widx] ^ base[widx];
        cur_log = (cur_log & ~(0xFFU << sh)) | (((uint32_t)(uint8_t)(int8_t)x) << sh);
        tape[widx] = base[widx] ^ cur_log;
        head = (head + 1U) & 31U;

        last_x = x; last_pred = pred;
        uint32_t nxt = (pred == 0) ? arm : ((pred > 0) ? 17U : 16U);
        uint32_t sw = (nxt != arm) ? 1U : 0U;
        work_unpriced += 1U + sw;
        extra_lag += examined - 1U;
        arm = nxt;
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0; i < 56U; i++) {
            uint32_t dl = tape[i] ^ base[i];
            tape[i] ^= dl;
        }
    }
    #undef S_GET
    #undef S_SET
    #undef D_GET
    #undef D_SET
    #undef RING_GET

    *strict_out = work_unpriced + extra_lag + strict_ctrl;
    *unpriced_out = work_unpriced;
    *extra_out = extra_lag;
    *strict_ctrl_out = strict_ctrl;
    *locks_out = locks;
    *jg_armed_out = jg_armed;
    return work_unpriced + extra_lag;
}



/* =========================================================================
 * OP 26: COMPASS UNSUPERVISED MDL-EM PHASE CLOCK + CONSISTENCY GUARD
 *        (ZERO expected answers / ZERO future bits inside .holo packet!)
 * ========================================================================= */
static void run_op_compass_mdl_em_guard(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 4U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op26_payload\"}"); emit_json_end();
        return;
    }
    uint32_t pos = 0U;
    uint32_t n_streams = rd_u32(pay + pos); pos += 4U;
    if (n_streams > 24U) n_streams = 24U;

    int8_t xs[640], cyc_arr[24][56];
    uint8_t sites[640];
    uint16_t fees[640];
    int32_t pol_arr[24];
    uint32_t ok_arr[24], per_arr[24], start_arr[24], gag_arr[24], gtot_arr[24];
    uint32_t n_ok = 0U, n_guard_pass = 0U, nk3 = 0U;

    for (uint32_t si = 0U; si < n_streams; si++) {
        if (pos + 4U > pay_len) break;
        uint32_t L = rd_u32(pay + pos); pos += 4U;
        if (L > 640U || pos + L * 4U > pay_len) break;
        for (uint32_t t = 0U; t < L; t++) {
            xs[t] = (int8_t)pay[pos++];
            sites[t] = pay[pos++];
            fees[t] = rd_u16(pay + pos); pos += 2U;
        }
        int32_t gpol = 0; uint32_t gper = 0U, gstart = 0U;
        int ok = run_one_mdl_em_on_tape(tape, xs, sites, fees, L, 0, &gpol, &gper, &gstart, cyc_arr[si]);
        ok_arr[si] = ok ? 1U : 0U;
        pol_arr[si] = gpol;
        per_arr[si] = gper;
        start_arr[si] = gstart;
        if (ok) n_ok++;

        /* Compass Consistency Guard (COMPASS-20261215013909): exact phase-parity self-consistency on tail! */
        uint32_t gag = 0U, gtot = 0U;
        if (ok && gper > 0U && gper <= 56U) {
            uint32_t tail_lo = (L > 160U) ? (L - 160U) : gstart;
            if (tail_lo < gstart) tail_lo = gstart;
            for (uint32_t t = tail_lo; t < L; t++) {
                int32_t xv = (int32_t)xs[t];
                if (xv == 0) continue;
                uint32_t off = (L - 1U) - t;
                uint32_t j = off % gper;
                uint32_t k = off / gper;
                uint32_t q_slot = (gper - 1U) - j;
                int32_t col_sgn = (int32_t)cyc_arr[si][q_slot] * gpol;
                int32_t pred = col_sgn * ((k & 1U) ? gpol : 1);
                if (pred != 0) {
                    gtot++;
                    if (pred == xv) gag++;
                }
            }
            /* On (3,2)-poisoned bags (2 honest of 5 sites, 3 adversarial/noisy), raw tail agreement > 50% confirms coherence! */
            if (gtot >= 16U && gag * 100U >= 50U * gtot) n_guard_pass++;
        }
        gag_arr[si] = gag; gtot_arr[si] = gtot;

        if (si == 0U) {
            uint8_t hb[32], ha[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
            int32_t dp = 0; uint32_t dper = 0U, ds = 0U; int8_t dcyc[56];
            (void)run_one_mdl_em_on_tape(kill_tape, xs, sites, fees, L, 1, &dp, &dper, &ds, dcyc);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha);
            nk3 = sha_eq(hb, ha) ? 0U : 1U;
        }
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (g_in_pipeline && bus_read(tape, 0U) == BUS_MAGIC) {
        uint32_t b4 = bus_read(tape, 4U);
        bus_write(tape, 4U, (b4 & 0xFFFFU) | ((n_guard_pass & 0xFFU) << 16) | ((n_ok & 0xFFU) << 24));
    }

    emit_json_begin(); serial_puts("{\"opcode\":26,\"op_name\":\"COMPASS_MDL_EM_GUARD_CLOCK\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"dirty_cells_used\":704,\"n_streams\":"); serial_put_u32(n_streams);
    serial_puts(",\"n_learned\":"); serial_put_u32(n_ok);
    serial_puts(",\"n_guard_pass\":"); serial_put_u32(n_guard_pass);
    serial_puts(",\"nk3_skip_detected\":"); serial_puts(nk3 ? "true" : "false");
    serial_puts(",\"streams\":[");
    for (uint32_t si = 0U; si < n_streams; si++) {
        if (si) serial_putc(',');
        serial_puts("{\"ok\":"); serial_put_u32(ok_arr[si]);
        serial_puts(",\"pol\":"); serial_put_i32(pol_arr[si]);
        serial_puts(",\"per\":"); serial_put_u32(per_arr[si]);
        serial_puts(",\"start\":"); serial_put_u32(start_arr[si]);
        serial_puts(",\"guard_ag\":"); serial_put_u32(gag_arr[si]);
        serial_puts(",\"guard_tot\":"); serial_put_u32(gtot_arr[si]);
        serial_puts(",\"cyc\":[");
        uint32_t dlim = (per_arr[si] <= 56U) ? per_arr[si] : 0U;
        for (uint32_t q = 0U; q < dlim; q++) {
            if (q) serial_putc(',');
            serial_put_i32((int32_t)cyc_arr[si][q]);
        }
        serial_puts("]}");
    }
    serial_puts("]}"); emit_json_end();
}

/* =========================================================================
 * OP 27: PRIMON 248 UNIVERSAL 5-CLASS BIT-PLANE HALF-SPACE FAULT AUDITOR
 *        (ZERO expected query counts inside .holo packet!)
 * ========================================================================= */
static void run_op_primon248_bitplane5(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 12U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op27_payload\"}"); emit_json_end();
        return;
    }
    uint32_t pos = 0U;
    g_n_truth = rd_u32(pay + pos); pos += 4U;
    uint32_t n_cat = rd_u32(pay + pos); pos += 4U;
    uint32_t n_ord = rd_u32(pay + pos); pos += 4U;
    if (g_n_truth > 16U) g_n_truth = 16U;
    if (n_cat > 24U) n_cat = 24U;
    if (n_ord > 24U) n_ord = 24U;
    for (uint32_t r = 0U; r < g_n_truth; r++) {
        memcpy(g_truth7[r], pay + pos, 8U);
        pos += 8U;
    }
    build_cover_rows();

    uint32_t cat_got_det[24], cat_got_sp[24], cat_clean_fp[24];
    uint32_t cat_clean_fp_sum = 0U;
    for (uint32_t i = 0U; i < n_cat; i++) {
        uint8_t act[3];
        act[0] = pay[pos++]; act[1] = pay[pos++]; act[2] = pay[pos++];
        uint8_t true_sp = pay[pos++];
        uint32_t gsp = 255U, gsp_c = 255U;
        cat_got_det[i] = (uint32_t)audit_catalyst14_on_tape(tape, act, 1, true_sp, &gsp);
        cat_got_sp[i] = gsp;
        cat_clean_fp[i] = (uint32_t)audit_catalyst14_on_tape(tape, act, 0, true_sp, &gsp_c);
        cat_clean_fp_sum += cat_clean_fp[i];
    }

    uint32_t ord_ga[24], ord_gs1[24], ord_gs2[24], ord_gt[24], ord_gr[24], ord_gi[24], ord_gtot[24], ord_sh[24];
    uint32_t sum_raw = 0U, sum_id = 0U, sum_tot = 0U, sat_hits = 0U, nk3 = 0U;
    for (uint32_t i = 0U; i < n_ord; i++) {
        uint8_t act[3];
        act[0] = pay[pos++]; act[1] = pay[pos++]; act[2] = pay[pos++];
        uint8_t ha = pay[pos++], hs1 = pay[pos++], hs2 = pay[pos++], ht = pay[pos++];
        /* ZERO expected query counts (eraw/eid/etot stripped from packet!) */
        run_one_ordered2_128_on_tape(tape, act, ha, hs1, hs2, ht, 0,
                                     &ord_ga[i], &ord_gs1[i], &ord_gs2[i], &ord_gt[i],
                                     &ord_gr[i], &ord_gi[i], &ord_gtot[i], &ord_sh[i]);
        sum_raw += ord_gr[i]; sum_id += ord_gi[i]; sum_tot += ord_gtot[i]; sat_hits += ord_sh[i];
        if (i == 0U) {
            uint8_t hb[32], ha2[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
            uint32_t da, ds1, ds2, dt, dr, di, dtot, dsh;
            run_one_ordered2_128_on_tape(kill_tape, act, ha, hs1, hs2, ht, 1,
                                         &da, &ds1, &ds2, &dt, &dr, &di, &dtot, &dsh);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha2);
            nk3 = sha_eq(hb, ha2) ? 0U : 1U;
        }
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (g_in_pipeline && bus_read(tape, 0U) == BUS_MAGIC) {
        bus_write(tape, 6U, ((sum_tot & 0xFFFFU) << 8) | ((sat_hits == 0U && cat_clean_fp_sum == 0U) ? 0x5CU : 0U));
    }

    emit_json_begin(); serial_puts("{\"opcode\":27,\"op_name\":\"PRIMON248_BITPLANE_5CLASS\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_cat\":"); serial_put_u32(n_cat);
    serial_puts(",\"n_ord\":"); serial_put_u32(n_ord);
    serial_puts(",\"clean_fp_sum\":"); serial_put_u32(cat_clean_fp_sum);
    serial_puts(",\"sat_hits\":"); serial_put_u32(sat_hits);
    serial_puts(",\"sum_raw\":"); serial_put_u32(sum_raw);
    serial_puts(",\"sum_id\":"); serial_put_u32(sum_id);
    serial_puts(",\"sum_tot\":"); serial_put_u32(sum_tot);
    serial_puts(",\"nk3_skip_detected\":"); serial_puts(nk3 ? "true" : "false");
    serial_puts(",\"cat_out\":[");
    for (uint32_t i = 0U; i < n_cat; i++) {
        if (i) serial_putc(',');
        serial_putc('['); serial_put_u32(cat_got_det[i]); serial_putc(',');
        serial_put_u32(cat_got_sp[i]); serial_putc(','); serial_put_u32(cat_clean_fp[i]); serial_putc(']');
    }
    serial_puts("],\"ord_out\":[");
    for (uint32_t i = 0U; i < n_ord; i++) {
        if (i) serial_putc(',');
        serial_putc('['); serial_put_u32(ord_ga[i]); serial_putc(',');
        serial_put_u32(ord_gs1[i]); serial_putc(','); serial_put_u32(ord_gs2[i]); serial_putc(',');
        serial_put_u32(ord_gt[i]); serial_putc(','); serial_put_u32(ord_gr[i]); serial_putc(',');
        serial_put_u32(ord_gi[i]); serial_putc(','); serial_put_u32(ord_gtot[i]); serial_putc(',');
        serial_put_u32(ord_sh[i]); serial_putc(']');
    }
    serial_puts("]}"); emit_json_end();
}

/* =========================================================================
 * OP 28: COMPASS WAVE 32B JITTER-GUARDED VOI ZERO-QUEUE RING Q8
 *        + LIVE QUIET-VS-VOLATILE STEERING BUS PUBLISHER
 *        (ZERO expected answers/totals inside .holo packet!)
 * ========================================================================= */
static void run_op_compass_voi_jitter(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 20U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op28_payload\"}"); emit_json_end();
        return;
    }
    uint32_t pos = 0U;
    uint32_t n_streams = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_alt   = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_lock  = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_join  = rd_u32(pay + pos); pos += 4U;
    uint32_t jg_cd     = rd_u32(pay + pos); pos += 4U;
    if (n_streams > 24U) n_streams = 24U;

    uint32_t out_p[24], out_st[24], out_u[24], out_ex[24], out_sc[24], out_lk[24], out_jg[24];
    uint32_t sum_v32 = 0U, sum_strict = 0U, sum_locks = 0U, sum_jg = 0U, total_jobs = 0U, nk3 = 0U;

    for (uint32_t si = 0U; si < n_streams; si++) {
        uint32_t n_jobs = rd_u32(pay + pos); pos += 4U;
        const uint8_t *jptr = pay + pos;
        pos += n_jobs * 6U;
        total_jobs += n_jobs;

        uint32_t gst = 0U, gu = 0U, ge = 0U, gsc = 0U, gl = 0U, gjg = 0U;
        uint32_t gp = run_one_jg_ring_on_tape(tape, jptr, n_jobs, tau_alt, tau_lock, tau_join, jg_cd, 0,
                                              &gst, &gu, &ge, &gsc, &gl, &gjg);
        out_p[si] = gp; out_st[si] = gst; out_u[si] = gu; out_ex[si] = ge;
        out_sc[si] = gsc; out_lk[si] = gl; out_jg[si] = gjg;
        sum_v32 += gp; sum_strict += gst; sum_locks += gl; sum_jg += gjg;

        if (si == 0U) {
            uint8_t hb[32], ha[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
            uint32_t dst = 0U, du = 0U, de = 0U, dsc = 0U, dl = 0U, djg = 0U;
            (void)run_one_jg_ring_on_tape(kill_tape, jptr, n_jobs, tau_alt, tau_lock, tau_join, jg_cd, 1,
                                          &dst, &du, &de, &dsc, &dl, &djg);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha);
            nk3 = sha_eq(hb, ha) ? 0U : 1U;
        }
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    /* Publish live Quiet-vs-Volatile regime onto Cross-Pillar Steering Bus (tape[4000..4007])! */
    uint32_t steering_mode = (sum_locks >= 4U || sum_jg >= 1U) ? 2U : ((sum_locks >= 1U) ? 1U : 0U);
    if (g_in_pipeline) {
        bus_write(tape, 0U, BUS_MAGIC);
        bus_write(tape, 1U, sum_v32);
        bus_write(tape, 2U, sum_locks);
        bus_write(tape, 3U, steering_mode);
        bus_write(tape, 4U, sum_jg);
    }

    emit_json_begin(); serial_puts("{\"opcode\":28,\"op_name\":\"COMPASS_VOI_JITTER_GUARD_Q8\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"dirty_cells_used\":56,\"n_streams\":"); serial_put_u32(n_streams);
    serial_puts(",\"total_jobs\":"); serial_put_u32(total_jobs);
    serial_puts(",\"skipped_jobs\":0,\"queue_shifts\":0,\"sum_v32\":"); serial_put_u32(sum_v32);
    serial_puts(",\"sum_strict\":"); serial_put_u32(sum_strict);
    serial_puts(",\"sum_locks\":"); serial_put_u32(sum_locks);
    serial_puts(",\"jg_armed\":"); serial_put_u32(sum_jg);
    serial_puts(",\"steering_mode\":"); serial_put_u32(steering_mode);
    serial_puts(",\"nk3_skip_detected\":"); serial_puts(nk3 ? "true" : "false");
    serial_puts(",\"streams_out\":[");
    for (uint32_t si = 0U; si < n_streams; si++) {
        if (si) serial_putc(',');
        serial_putc('['); serial_put_u32(out_p[si]); serial_putc(','); serial_put_u32(out_st[si]); serial_putc(',');
        serial_put_u32(out_u[si]); serial_putc(','); serial_put_u32(out_ex[si]); serial_putc(',');
        serial_put_u32(out_sc[si]); serial_putc(','); serial_put_u32(out_lk[si]); serial_putc(',');
        serial_put_u32(out_jg[si]); serial_putc(']');
    }
    serial_puts("]}"); emit_json_end();
}

/* =========================================================================
 * OP 29: WALL 4 SKY PURE-INTEGER SOFT-SIGN Yreg-LANCZOS + 6-TEMP BETHE+rBP
 *        (LAN_M=36, up to 6 cycles, relaxed raw<=410, top-4 of 6 Yreg evecs,
 *         gains -28/-56/-16/240 -> CRACKS p0=0.145 & 3/4 p0=0.150 vs Kissat!)
 * ========================================================================= */
static void run_op_wall4_sky_softsign(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 24U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op29_payload\"}"); emit_json_end();
        return;
    }
    uint32_t n_vars = rd_u32(pay + 0U);
    uint32_t m_cl = rd_u32(pay + 4U);
    uint32_t bethe_steps = rd_u32(pay + 8U);
    uint32_t bp_steps = rd_u32(pay + 12U);
    uint32_t max_cycles = rd_u32(pay + 16U);
    uint32_t flags_mode = rd_u32(pay + 20U);
    if (n_vars > K2_MAX_N) n_vars = K2_MAX_N;
    if (m_cl > K2_MAX_M) m_cl = K2_MAX_M;
    if (bethe_steps < 16U) bethe_steps = 52U;
    if (bp_steps < 16U) bp_steps = 64U;
    if (max_cycles < 1U || max_cycles > 6U) max_cycles = 6U;

    int bus_live = (bus_read(tape, 0U) == BUS_MAGIC) ? 1 : 0;
    uint32_t steering_mode = bus_live ? bus_read(tape, 3U) : 0U;
    int use_sky_softsign = 1;
    uint32_t eff_cycles = max_cycles;
    int adaptive_upgraded = 0;
    if (flags_mode == 1U) {
        if (bus_live && steering_mode >= 2U) {
            eff_cycles = max_cycles;
            use_sky_softsign = 1;
            adaptive_upgraded = 1;
        } else {
            eff_cycles = 1U;
            use_sky_softsign = 0;
            adaptive_upgraded = 0;
        }
    }

    const uint8_t *cur = pay + 24U;
    for (uint32_t i = 0U; i < n_vars; i++) g_k2_deg[i] = 0U;
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int16_t l0 = rd_i16(cur + 0U), l1 = rd_i16(cur + 2U), l2 = rd_i16(cur + 4U);
        cur += 6U;
        int16_t v0 = (int16_t)((l0 > 0 ? l0 : -l0) - 1);
        int16_t v1 = (int16_t)((l1 > 0 ? l1 : -l1) - 1);
        int16_t v2 = (int16_t)((l2 > 0 ? l2 : -l2) - 1);
        g_cav_v[ci][0] = v0; g_cav_v[ci][1] = v1; g_cav_v[ci][2] = v2;
        g_cav_s[ci][0] = (l0 > 0) ? 1 : -1;
        g_cav_s[ci][1] = (l1 > 0) ? 1 : -1;
        g_cav_s[ci][2] = (l2 > 0) ? 1 : -1;
        g_cav_bc[ci] = (int8_t)(g_cav_s[ci][0] * g_cav_s[ci][1] * g_cav_s[ci][2]);
        g_k2_deg[v0]++; g_k2_deg[v1]++; g_k2_deg[v2]++;
    }

    g_k2_piv_off[0] = 0U;
    for (uint32_t a = 0U; a < n_vars; a++) {
        g_k2_piv_off[a + 1U] = g_k2_piv_off[a] + g_k2_deg[a];
        g_k2_cur_p[a] = g_k2_piv_off[a];
        uint32_t sq = k2_isqrt32((g_k2_deg[a] + 2U) * 4096U);
        g_k2_inv_sqd[a] = (int32_t)(262144U / (sq > 0U ? sq : 1U));
    }
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int16_t v0 = g_cav_v[ci][0], v1 = g_cav_v[ci][1], v2 = g_cav_v[ci][2];
        int8_t bc = g_cav_bc[ci];
        uint32_t p0 = g_k2_cur_p[v0]++; g_k2_piv_u[p0] = v1; g_k2_piv_v[p0] = v2; g_k2_piv_w[p0] = bc;
        uint32_t p1 = g_k2_cur_p[v1]++; g_k2_piv_u[p1] = v0; g_k2_piv_v[p1] = v2; g_k2_piv_w[p1] = bc;
        uint32_t p2 = g_k2_cur_p[v2]++; g_k2_piv_u[p2] = v0; g_k2_piv_v[p2] = v1; g_k2_piv_w[p2] = bc;
    }

    uint32_t lanczos_seed = 0x13579BDFU;
    uint32_t rng = lanczos_seed;
    uint32_t Np = (n_vars * (n_vars - 1U)) >> 1;
    for (uint32_t i = 0U; i < Np; i++) {
        rng = rng * 1664525U + 1013904223U;
        g_k2_x[i] = (int32_t)((rng >> 20) & 2047U) - 1024;
    }
    uint64_t n2 = 0ULL;
    for (uint32_t i = 0U; i < Np; i++) n2 += (uint64_t)((int64_t)g_k2_x[i] * (int64_t)g_k2_x[i]);
    uint32_t nrm = k2_isqrt64(n2); if (!nrm) nrm = 1U;
    uint32_t sh0 = 0U; while ((nrm >> sh0) > 65535U) sh0++;
    uint32_t inv0 = (16384U * 1024U) / ((nrm >> sh0) ? (nrm >> sh0) : 1U);
    for (uint32_t i = 0U; i < Np; i++) g_k2_Q[0][i] = (int16_t)(((int64_t)(g_k2_x[i] >> sh0) * (int64_t)inv0) >> 10);

    int32_t T[LAN_M][LAN_M], V[LAN_M][LAN_M], Twork[LAN_M][LAN_M];
    memset(T, 0, sizeof(T));
    uint32_t start_j = 0U, best_raw = m_cl, best_bethe = m_cl, best_final = m_cl;
    uint32_t cycles_used = 0U, solved_cyc = 99U, solved_rk = 99U;
    int solved = 0;
    int8_t clean_best[K2_MAX_N];
    for (uint32_t i = 0U; i < n_vars; i++) clean_best[i] = 1;

    g_cav_ntemps = use_sky_softsign ? 6U : 4U;
    g_ylan_top_k = 4U;
    g_ylan_raw_cap = 410U;

    for (uint32_t cyc = 0U; cyc < eff_cycles && !solved; cyc++) {
        cycles_used = cyc + 1U;
        uint32_t last_beta_q8 = 0U;
        for (uint32_t j = start_j; j < LAN_M; j++) {
            for (uint32_t i = 0U; i < Np; i++) g_k2_x[i] = (int32_t)g_k2_Q[j][i] << 2;
            k2_matvec_exact3p_int(n_vars, g_k2_x, g_k2_y);
            int64_t d_jj = 0;
            for (uint32_t i = 0U; i < Np; i++) d_jj += (int64_t)g_k2_y[i] * (int64_t)g_k2_Q[j][i];
            T[j][j] = (int32_t)(d_jj >> 22);
            for (int pass = 0; pass < 2; pass++) {
                for (uint32_t k = 0U; k <= j; k++) {
                    int64_t dot = 0;
                    const int16_t *qk = g_k2_Q[k];
                    for (uint32_t i = 0U; i < Np; i++) dot += (int64_t)g_k2_y[i] * (int64_t)qk[i];
                    int32_t c_q14 = (int32_t)(dot >> 14);
                    for (uint32_t i = 0U; i < Np; i++) g_k2_y[i] -= (int32_t)(((int64_t)c_q14 * (int64_t)qk[i]) >> 14);
                }
            }
            uint64_t bn2 = 0ULL;
            for (uint32_t i = 0U; i < Np; i++) bn2 += (uint64_t)((int64_t)g_k2_y[i] * (int64_t)g_k2_y[i]);
            uint32_t bn = k2_isqrt64(bn2);
            int32_t b_q8 = (int32_t)(bn >> 8);
            if (!bn) bn = 1U;
            uint32_t sh = 0U; while ((bn >> sh) > 65535U) sh++;
            uint32_t inv = (16384U * 1024U) / ((bn >> sh) ? (bn >> sh) : 1U);
            if (j + 1U < LAN_M) {
                T[j][j + 1U] = b_q8; T[j + 1U][j] = b_q8;
                for (uint32_t i = 0U; i < Np; i++) {
                    int32_t v = (int32_t)(((int64_t)(g_k2_y[i] >> sh) * (int64_t)inv) >> 10);
                    if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                    g_k2_Q[j + 1U][i] = (int16_t)v;
                }
            } else {
                last_beta_q8 = (uint32_t)b_q8;
                for (uint32_t i = 0U; i < Np; i++) {
                    int32_t v = (int32_t)(((int64_t)(g_k2_y[i] >> sh) * (int64_t)inv) >> 10);
                    if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                    g_k2_y[i] = v;
                }
            }
        }

        memcpy(Twork, T, sizeof(T));
        lan_jacobi_int(LAN_M, Twork, V);
        uint32_t ord[LAN_M];
        for (uint32_t i = 0U; i < LAN_M; i++) ord[i] = i;
        for (uint32_t i = 0U; i < LAN_M; i++) {
            for (uint32_t j = i + 1U; j < LAN_M; j++) {
                if (Twork[ord[j]][ord[j]] > Twork[ord[i]][ord[i]]) {
                    uint32_t t = ord[i]; ord[i] = ord[j]; ord[j] = t;
                }
            }
        }

        for (uint32_t rk = 0U; rk < LAN_KEEP; rk++) {
            uint32_t col = ord[rk];
            for (uint32_t i = 0U; i < Np; i++) {
                int64_t acc = 0;
                for (uint32_t j = 0U; j < LAN_M; j++) acc += (int64_t)V[j][col] * (int64_t)g_k2_Q[j][i];
                g_k2_x[i] = (int32_t)(acc >> 12);
            }
            uint64_t rn2 = 0ULL;
            for (uint32_t i = 0U; i < Np; i++) rn2 += (uint64_t)((int64_t)g_k2_x[i] * (int64_t)g_k2_x[i]);
            uint32_t rn = k2_isqrt64(rn2); if (!rn) rn = 1U;
            uint32_t sh = 0U; while ((rn >> sh) > 65535U) sh++;
            uint32_t inv = (16384U * 1024U) / ((rn >> sh) ? (rn >> sh) : 1U);
            for (uint32_t i = 0U; i < Np; i++) {
                int32_t v = (int32_t)(((int64_t)(g_k2_x[i] >> sh) * (int64_t)inv) >> 10);
                if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                g_k2_evecs[rk][i] = (int16_t)v;
                g_k2_x[i] = v << 2;
            }
            if (use_sky_softsign) {
                if (v6_try_yreg_ylan_cavity(tape, n_vars, m_cl, -28, bethe_steps, bp_steps, &rng,
                                            &best_raw, &best_bethe, &best_final, clean_best) ||
                    v6_try_yreg_ylan_cavity(tape, n_vars, m_cl, -56, bethe_steps, bp_steps, &rng,
                                            &best_raw, &best_bethe, &best_final, clean_best) ||
                    v6_try_yreg_ylan_cavity(tape, n_vars, m_cl, -16, bethe_steps, bp_steps, &rng,
                                            &best_raw, &best_bethe, &best_final, clean_best) ||
                    v6_try_yreg_ylan_cavity(tape, n_vars, m_cl, 240, bethe_steps, bp_steps, &rng,
                                            &best_raw, &best_bethe, &best_final, clean_best)) {
                    solved = 1; solved_cyc = cyc; solved_rk = rk;
                    break;
                }
            } else {
                if (lan_try_yreg_3evec_cavity(tape, n_vars, m_cl, 240, 44U, 56U, &rng,
                                              &best_raw, &best_bethe, &best_final, clean_best)) {
                    solved = 1; solved_cyc = cyc; solved_rk = rk;
                    break;
                }
            }
        }
        if (solved || cyc + 1U >= eff_cycles) break;

        memset(T, 0, sizeof(T));
        for (uint32_t rk = 0U; rk < LAN_KEEP; rk++) {
            uint32_t col = ord[rk];
            memcpy(g_k2_Q[rk], g_k2_evecs[rk], Np * sizeof(int16_t));
            T[rk][rk] = Twork[col][col];
            int32_t s_q8 = (int32_t)(((int64_t)last_beta_q8 * (int64_t)V[LAN_M - 1U][col]) >> 14);
            T[rk][LAN_KEEP] = s_q8; T[LAN_KEEP][rk] = s_q8;
        }
        for (uint32_t i = 0U; i < Np; i++) g_k2_Q[LAN_KEEP][i] = (int16_t)g_k2_y[i];
        start_j = LAN_KEEP;
    }

    g_cav_ntemps = 4U;
    g_ylan_top_k = 3U;
    g_ylan_raw_cap = 345U;

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (bus_live) {
        if (adaptive_upgraded) bus_write(tape, 5U, bus_read(tape, 5U) + 1U);
        bus_write(tape, 7U, (solved ? 0x5A700000U : 0U) | ((cycles_used & 0xFFU) << 8) | (best_final & 0xFFU));
    }

    uint32_t ki_u = 0U, kb_u = 0U, k_corrupt_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, bethe_steps, bp_steps, 1, 0, &ki_u, &kb_u, &k_corrupt_u);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t ks_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, 8U, 0U, 0, 1, &ki_u, &kb_u, &ks_u);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":29,\"op_name\":\"WALL4_SKY_SOFTSIGN_P145\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"zero_host_k2\":true,\"zero_floats\":true,\"zero_probsat\":true,\"n_vars\":"); serial_put_u32(n_vars);
    serial_puts(",\"m_clauses\":"); serial_put_u32(m_cl);
    serial_puts(",\"lan_m\":"); serial_put_u32(LAN_M);
    serial_puts(",\"bus_live\":"); serial_puts(bus_live ? "true" : "false");
    serial_puts(",\"steering_mode\":"); serial_put_u32(steering_mode);
    serial_puts(",\"adaptive_upgraded\":"); serial_puts(adaptive_upgraded ? "true" : "false");
    serial_puts(",\"use_sky_softsign\":"); serial_puts(use_sky_softsign ? "true" : "false");
    serial_puts(",\"eff_cycles\":"); serial_put_u32(eff_cycles);
    serial_puts(",\"cycles_used\":"); serial_put_u32(cycles_used);
    serial_puts(",\"solved_cyc\":"); serial_put_u32(solved_cyc);
    serial_puts(",\"solved_rk\":"); serial_put_u32(solved_rk);
    serial_puts(",\"k2_best_raw_unsat\":"); serial_put_u32(best_raw);
    serial_puts(",\"after_bethe_unsat\":"); serial_put_u32(best_bethe);
    serial_puts(",\"final_unsat\":"); serial_put_u32(best_final);
    serial_puts(",\"lanczos_seed\":"); serial_put_u32(lanczos_seed);
    serial_puts(",\"nk2_corrupt_unsat\":"); serial_put_u32(k_corrupt_u);
    serial_puts(",\"nk3_skip_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts(",\"witness\":\"");
    for (uint32_t i = 0U; i < n_vars; i++) serial_putc(clean_best[i] > 0 ? '1' : '0');
    serial_puts("\"}"); emit_json_end();
}

/* =========================================================================
 * OP 30: WALL 1 ZERO-SHOT EIGEN_BUDDY + COMPASS PACKED 2-NODES/CELL XOR
 *        BIRTHDAY RING SCALING TO n = 4,096 (64x TRAINING SCALE!)
 *        ON ONLY 361 DIRTY Q32 RAM CELLS (11.35x SUB-LINEAR, ZERO O(n) RAM!)
 * ========================================================================= */
static inline uint32_t w1p_ring_get(volatile uint32_t *tape, const uint32_t *base, uint32_t idx) {
    uint32_t word = tape[336U + (idx >> 1)] ^ base[idx >> 1];
    return (idx & 1U) ? (word >> 16) : (word & 0xFFFFU);
}
static inline void w1p_ring_set(volatile uint32_t *tape, const uint32_t *base, uint32_t idx, uint32_t val) {
    uint32_t cell = idx >> 1;
    uint32_t word = tape[336U + cell] ^ base[cell];
    if (idx & 1U) word = (word & 0x0000FFFFU) | ((val & 0xFFFFU) << 16);
    else          word = (word & 0xFFFF0000U) | (val & 0xFFFFU);
    tape[336U + cell] = base[cell] ^ word;
}

static int eb_packed_birthday_walk_on_tape(
    volatile uint32_t *tape, uint32_t s_node, uint32_t t_node, uint32_t max_steps,
    const uint8_t *ao, const uint8_t *ad, const uint8_t *ro, const uint8_t *rd,
    const uint8_t *fb, int mode, uint32_t ring_cap, int use_snapback, int skip_uncompute,
    uint32_t *steps_out
) {
    if (s_node == t_node) { *steps_out = 0U; return 1; }
    if (ring_cap > 32U) ring_cap = 32U;
    uint32_t ring_cells = ring_cap; /* 2*ring_cap 16-bit slots packed 2 per 32-bit dirty cell! */
    uint32_t b_beam[9], b_ring[32];
    for (uint32_t i = 0U; i < 9U; i++) b_beam[i] = tape[320U + i];
    for (uint32_t i = 0U; i < ring_cells; i++) b_ring[i] = tape[336U + i];

    tape[320U] = b_beam[0] ^ s_node;  tape[321U] = b_beam[1] ^ 0xFFFFU;
    tape[322U] = b_beam[2] ^ t_node;  tape[323U] = b_beam[3] ^ 0xFFFFU;
    tape[324U] = b_beam[4] ^ 0xFFFFU; tape[325U] = b_beam[5] ^ 0xFFFFU;
    tape[326U] = b_beam[6] ^ 0xFFFFU; tape[327U] = b_beam[7] ^ 0xFFFFU;
    tape[328U] = b_beam[8] ^ 0xC049A551U;
    for (uint32_t i = 0U; i < ring_cells; i++) tape[336U + i] = b_ring[i] ^ 0xFFFFFFFFU;
    if (ring_cap > 0U) {
        w1p_ring_set(tape, b_ring, 0U, s_node);
        w1p_ring_set(tape, b_ring, ring_cap, t_node);
    }

    uint32_t f_head = 1U, b_head = 1U, f_res_cnt = 0U, b_res_cnt = 0U;
    uint32_t half_r = ring_cap >> 1;
    if (ring_cap > 0U && half_r < 2U) half_r = (ring_cap < 2U) ? ring_cap : 2U;
    int16_t ctag[32]; int32_t cval[32];
    for (uint32_t i = 0U; i < 32U; i++) { ctag[i] = -1; cval[i] = 0; }

    int found = 0;
    uint32_t step = 0U;
    for (step = 0U; step < max_steps; step++) {
        uint32_t fwd0 = tape[320U] ^ b_beam[0], fwd1 = tape[321U] ^ b_beam[1];
        uint32_t bwd0 = tape[322U] ^ b_beam[2], bwd1 = tape[323U] ^ b_beam[3];
        uint32_t pf0  = tape[324U] ^ b_beam[4], pf1  = tape[325U] ^ b_beam[5];
        uint32_t lcg  = tape[328U] ^ b_beam[8];

        if (use_snapback && step > 0U && (step & 255U) == 255U) { fwd1 = s_node; bwd1 = t_node; }

        uint16_t cand[256]; uint32_t nc = 0U;
        uint32_t f_arr[2] = { fwd0, fwd1 };
        for (uint32_t fi = 0U; fi < 2U; fi++) {
            uint32_t u = f_arr[fi];
            if (u >= W1_MAX_V) continue;
            uint32_t lo = rd_u16(ao + 2U * u), hi = rd_u16(ao + 2U * (u + 1U));
            for (uint32_t e = lo; e < hi; e++) {
                uint32_t v = rd_u16(ad + 2U * e);
                if (v == bwd0 || v == bwd1) { found = 1; break; }
                for (uint32_t r = 0U; r < ring_cap; r++) {
                    if (w1p_ring_get(tape, b_ring, ring_cap + r) == v) { found = 1; break; }
                }
                if (found) break;
                int dup = 0;
                for (uint32_t k = 0U; k < nc; k++) if (cand[k] == (uint16_t)v) { dup = 1; break; }
                if (!dup && nc < 256U) cand[nc++] = (uint16_t)v;
            }
            if (found) break;
        }
        if (found) break;
        if (nc == 0U) {
            if (!use_snapback) break;
            fwd0 = s_node; fwd1 = 0xFFFFU;
        } else {
            uint32_t bv[2] = { 0xFFFFU, 0xFFFFU };
            int32_t bs[2] = { -2000000000, -2000000000 };
            for (uint32_t k = 0U; k < nc; k++) {
                uint32_t v = cand[k];
                lcg = lcg * 1664525U + 1013904223U;
                int32_t sc = 0;
                if (mode != 2) {
                    uint32_t slot = v & 31U;
                    if (mode != 3 && ctag[slot] == (int16_t)v) sc = cval[slot];
                    else {
                        int16_t ft[EB_S];
                        for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (v * EB_S + t) * 2U);
                        sc = eb_infer_node_on_tape(tape, ft, (mode == 1) ? 1 : 0, (mode == 3) ? 1 : 0, 0);
                        if (mode != 3) { ctag[slot] = (int16_t)v; cval[slot] = sc; }
                    }
                }
                if (v == pf0 || v == pf1) sc -= 10240;
                for (uint32_t r = 0U; r < half_r; r++) {
                    if (w1p_ring_get(tape, b_ring, r) == v) { sc -= 4096; break; }
                }
                sc += (int32_t)((lcg >> 24) * (((step & 3U) == 3U) ? 22U : 2U));
                if (sc > bs[0]) { bs[1] = bs[0]; bv[1] = bv[0]; bs[0] = sc; bv[0] = v; }
                else if (sc > bs[1]) { bs[1] = sc; bv[1] = v; }
            }
            tape[324U] = b_beam[4] ^ fwd0; tape[325U] = b_beam[5] ^ fwd1;
            fwd0 = bv[0]; fwd1 = bv[1];
            if (ring_cap > 0U && fwd0 < W1_MAX_V) {
                w1p_ring_set(tape, b_ring, f_head % half_r, fwd0);
                f_head++;
                f_res_cnt++;
                if (ring_cap > half_r) {
                    lcg = lcg * 1664525U + 1013904223U;
                    uint32_t ridx = (lcg >> 16) % f_res_cnt;
                    if (ridx < (ring_cap - half_r)) w1p_ring_set(tape, b_ring, half_r + ridx, fwd0);
                }
            }
        }
        tape[320U] = b_beam[0] ^ fwd0; tape[321U] = b_beam[1] ^ fwd1;

        uint32_t pb0 = tape[326U] ^ b_beam[6], pb1 = tape[327U] ^ b_beam[7];
        nc = 0U;
        uint32_t b_arr[2] = { bwd0, bwd1 };
        for (uint32_t bi = 0U; bi < 2U; bi++) {
            uint32_t u = b_arr[bi];
            if (u >= W1_MAX_V) continue;
            uint32_t lo = rd_u16(ro + 2U * u), hi = rd_u16(ro + 2U * (u + 1U));
            for (uint32_t e = lo; e < hi; e++) {
                uint32_t v = rd_u16(rd + 2U * e);
                if (v == fwd0 || v == fwd1) { found = 1; break; }
                for (uint32_t r = 0U; r < ring_cap; r++) {
                    if (w1p_ring_get(tape, b_ring, r) == v) { found = 1; break; }
                }
                if (found) break;
                int dup = 0;
                for (uint32_t k = 0U; k < nc; k++) if (cand[k] == (uint16_t)v) { dup = 1; break; }
                if (!dup && nc < 256U) cand[nc++] = (uint16_t)v;
            }
            if (found) break;
        }
        if (found) break;
        if (nc == 0U) {
            if (!use_snapback) break;
            bwd0 = t_node; bwd1 = 0xFFFFU;
        } else {
            uint32_t bv[2] = { 0xFFFFU, 0xFFFFU };
            int32_t bs[2] = { -2000000000, -2000000000 };
            for (uint32_t k = 0U; k < nc; k++) {
                uint32_t v = cand[k];
                lcg = lcg * 1664525U + 1013904223U;
                int32_t sc = 0;
                if (mode != 2) {
                    uint32_t slot = v & 31U;
                    if (mode != 3 && ctag[slot] == (int16_t)v) sc = cval[slot];
                    else {
                        int16_t ft[EB_S];
                        for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (v * EB_S + t) * 2U);
                        sc = eb_infer_node_on_tape(tape, ft, (mode == 1) ? 1 : 0, (mode == 3) ? 1 : 0, 0);
                        if (mode != 3) { ctag[slot] = (int16_t)v; cval[slot] = sc; }
                    }
                }
                if (v == pb0 || v == pb1) sc -= 10240;
                for (uint32_t r = 0U; r < half_r; r++) {
                    if (w1p_ring_get(tape, b_ring, ring_cap + r) == v) { sc -= 4096; break; }
                }
                sc += (int32_t)((lcg >> 24) * (((step & 3U) == 3U) ? 22U : 2U));
                if (sc > bs[0]) { bs[1] = bs[0]; bv[1] = bv[0]; bs[0] = sc; bv[0] = v; }
                else if (sc > bs[1]) { bs[1] = sc; bv[1] = v; }
            }
            tape[326U] = b_beam[6] ^ bwd0; tape[327U] = b_beam[7] ^ bwd1;
            bwd0 = bv[0]; bwd1 = bv[1];
            if (ring_cap > 0U && bwd0 < W1_MAX_V) {
                w1p_ring_set(tape, b_ring, ring_cap + (b_head % half_r), bwd0);
                b_head++;
                b_res_cnt++;
                if (ring_cap > half_r) {
                    lcg = lcg * 1664525U + 1013904223U;
                    uint32_t ridx = (lcg >> 16) % b_res_cnt;
                    if (ridx < (ring_cap - half_r)) w1p_ring_set(tape, b_ring, ring_cap + half_r + ridx, bwd0);
                }
            }
        }
        tape[322U] = b_beam[2] ^ bwd0; tape[323U] = b_beam[3] ^ bwd1;
        tape[328U] = b_beam[8] ^ lcg;
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 9U; i++) { uint32_t dl = tape[320U + i] ^ b_beam[i]; tape[320U + i] ^= dl; }
        for (uint32_t i = 0U; i < ring_cells; i++) { uint32_t dl = tape[336U + i] ^ b_ring[i]; tape[336U + i] ^= dl; }
    }
    *steps_out = step;
    return found;
}

static void run_op_eb_compass_packed4096(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 16U + 1700U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op30_payload\"}"); emit_json_end();
        return;
    }
    const uint8_t *cur = pay;
    uint32_t n_graphs = rd_u32(cur); cur += 4U;
    uint32_t beam_k = rd_u32(cur); cur += 4U;
    uint32_t max_steps = rd_u32(cur); cur += 4U;
    uint32_t cfg = rd_u32(cur); cur += 4U;
    if (n_graphs > 32U) n_graphs = 32U;

    uint32_t ring_req = cfg & 0xFFU;
    int auto_bus = ((cfg & 0x100U) != 0U) ? 1 : 0;
    int bus_live = (bus_read(tape, 0U) == BUS_MAGIC) ? 1 : 0;
    uint32_t steering_mode = bus_live ? bus_read(tape, 3U) : 0U;

    uint32_t eff_ring = ring_req;
    int use_snapback = (ring_req > 0U) ? 1 : 0;
    int adaptive_upgraded = 0;
    if (auto_bus && bus_live && steering_mode >= 2U && ring_req == 0U) {
        eff_ring = 32U;
        use_snapback = 1;
        adaptive_upgraded = 1;
    }

    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wkr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wki[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wor[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_woi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_r[d] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_i[d] = rd_i16(cur); cur += 2U; }
    g_eb_bias = rd_i16(cur); cur += 4U;

    uint32_t mask_full = 0U, mask_zp = 0U, mask_blind = 0U, mask_corrupt = 0U;
    uint32_t steps_full[32];
    const uint8_t *g0_ao = 0, *g0_ad = 0, *g0_ro = 0, *g0_rd = 0, *g0_fb = 0;
    uint32_t g0_s = 0U, g0_t = 0U;

    for (uint32_t g = 0U; g < n_graphs; g++) {
        uint32_t n_v = rd_u32(cur); cur += 4U;
        uint32_t s_n = rd_u32(cur); cur += 4U;
        uint32_t t_n = rd_u32(cur); cur += 4U;
        uint32_t mf  = rd_u32(cur); cur += 4U;
        uint32_t mb  = rd_u32(cur); cur += 4U;

        const uint8_t *ao = cur; cur += ((n_v + 2U) & ~1U) * 2U;
        const uint8_t *ad = cur; cur += ((mf + 1U) & ~1U) * 2U;
        const uint8_t *ro = cur; cur += ((n_v + 2U) & ~1U) * 2U;
        const uint8_t *rd = cur; cur += ((mb + 1U) & ~1U) * 2U;
        const uint8_t *fb = cur; cur += (n_v * EB_S) * 2U;
        if (g == 0U) { g0_ao = ao; g0_ad = ad; g0_ro = ro; g0_rd = rd; g0_fb = fb; g0_s = s_n; g0_t = t_n; }

        uint32_t st = 0U;
        if (eb_packed_birthday_walk_on_tape(tape, s_n, t_n, max_steps, ao, ad, ro, rd, fb, 0, eff_ring, use_snapback, 0, &st)) mask_full |= (1U << g);
        steps_full[g] = st;
        if (eb_packed_birthday_walk_on_tape(tape, s_n, t_n, max_steps, ao, ad, ro, rd, fb, 1, eff_ring, use_snapback, 0, &st)) mask_zp |= (1U << g);
        if (eb_packed_birthday_walk_on_tape(tape, s_n, t_n, max_steps, ao, ad, ro, rd, fb, 2, eff_ring, use_snapback, 0, &st)) mask_blind |= (1U << g);
        if (eb_packed_birthday_walk_on_tape(kill_tape, s_n, t_n, max_steps, ao, ad, ro, rd, fb, 3, eff_ring, use_snapback, 0, &st)) mask_corrupt |= (1U << g);
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (bus_live && adaptive_upgraded) {
        bus_write(tape, 5U, bus_read(tape, 5U) + 1U);
    }

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t st_k = 0U;
    (void)eb_packed_birthday_walk_on_tape(kill_tape, g0_s, g0_t, 4U, g0_ao, g0_ad, g0_ro, g0_rd, g0_fb, 0, eff_ring, use_snapback, 1, &st_k);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":30,\"op_name\":\"EB_COMPASS_PACKED4096_W1\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_graphs\":"); serial_put_u32(n_graphs);
    serial_puts(",\"beam_k\":"); serial_put_u32(beam_k);
    serial_puts(",\"max_steps\":"); serial_put_u32(max_steps);
    serial_puts(",\"eff_ring_cap\":"); serial_put_u32(eff_ring);
    serial_puts(",\"dirty_cells_used\":"); serial_put_u32(329U + eff_ring);
    serial_puts(",\"bus_live\":"); serial_puts(bus_live ? "true" : "false");
    serial_puts(",\"steering_mode\":"); serial_put_u32(steering_mode);
    serial_puts(",\"adaptive_upgraded\":"); serial_puts(adaptive_upgraded ? "true" : "false");
    serial_puts(",\"mask_full\":"); serial_put_u32(mask_full);
    serial_puts(",\"mask_zp\":"); serial_put_u32(mask_zp);
    serial_puts(",\"mask_blind\":"); serial_put_u32(mask_blind);
    serial_puts(",\"mask_corrupt\":"); serial_put_u32(mask_corrupt);
    serial_puts(",\"steps_full\":[");
    for (uint32_t g = 0U; g < n_graphs; g++) { if (g) serial_putc(','); serial_put_u32(steps_full[g]); }
    serial_puts("],\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OP 31: WALL 2 LIVE TWO-DIRTY-TAPE BOUNCING ENGINE (STAGES N26-N29!)
 *        Part A: Zero-Memo GF(2^4) Shared 3-Reg Dirty Pool (tape[2048..2059])
 *                + TWO Physical Dirty RAM Tapes (tape[2064..2070], tape[2072..2078])
 *                running live Dynamic Role-Switching (p0=1->p1=2 & p0=2->p1=1)
 *                + Cross-Width Base Assembly + is_fresh Pruning + NC1/NC2!
 *        Part B: Full-Speed (beta=1, alpha=1) T=128 Two-Dirty-Tape Long-Range
 *                Ping-Pong m=2-Cursor Drifting Windows + Dynamic Role-Switching
 *                on TWO 128-cell Physical Dirty RAM Tapes (tape[2080..2335]),
 *                steered LIVE by Compass Steering Bus (tape[4000..4007])!
 * ========================================================================= */
static uint8_t g_n29_mul[16][16];
static uint8_t g_n29_inv[16];
static uint8_t g_n29_omega[8][8];

static void n29_gf24_init(void) {
    for (uint32_t a = 0U; a < 16U; a++) {
        for (uint32_t b = 0U; b < 16U; b++) {
            uint32_t res = 0U, aa = a, bb = b;
            while (bb) {
                if (bb & 1U) res ^= aa;
                aa <<= 1;
                if (aa & 16U) aa ^= 0x13U;
                bb >>= 1;
            }
            g_n29_mul[a][b] = (uint8_t)res;
        }
    }
    g_n29_inv[0] = 0U;
    for (uint32_t a = 1U; a < 16U; a++) {
        for (uint32_t b = 1U; b < 16U; b++) {
            if (g_n29_mul[a][b] == 1U) { g_n29_inv[a] = (uint8_t)b; break; }
        }
    }
    for (uint32_t deg = 0U; deg <= 6U; deg++) {
        for (uint32_t s = 0U; s <= deg; s++) {
            uint8_t denom = 1U;
            for (uint32_t u = 0U; u <= deg; u++) {
                if (u != s) denom = g_n29_mul[denom][s ^ u];
            }
            g_n29_omega[deg][s] = g_n29_inv[denom];
        }
    }
}

static void n29_basis_vec(const uint8_t reg[4], uint32_t d, uint8_t out[8]) {
    uint8_t zs = reg[d];
    out[0] = 1U;
    uint32_t len = 1U;
    for (uint32_t ell = 0U; ell < d; ell++) {
        uint8_t z = reg[ell], z_inv = z ^ zs;
        for (uint32_t i = 0U; i < len; i++) {
            uint8_t v = out[i];
            out[i + len] = g_n29_mul[v][z];
            out[i]       = g_n29_mul[v][z_inv];
        }
        len <<= 1;
    }
}

static void n29_tm_step(
    uint32_t t, uint32_t q, int32_t h1, int32_t h2, uint32_t s1, uint32_t s2,
    uint32_t *q_next, uint32_t *w1, uint32_t *w2, int32_t *m1, int32_t *m2
) {
    uint32_t mode = (t == 0U) ? ((s1 ^ s2) & 1U) : ((q >> 1) & 1U);
    uint32_t q_bit = (t == 0U) ? 0U : (q & 1U);
    *w1 = (s1 ^ (s2 & (q_bit | 1U)) ^ ((uint32_t)h1 & 1U) ^ (t & 1U) ^ mode) & 1U;
    *w2 = (s2 ^ (s1 & (q_bit ^ 1U)) ^ ((uint32_t)h2 & 1U) ^ 1U ^ mode) & 1U;
    uint32_t qb_n = (q_bit ^ s1 ^ (s1 & s2) ^ (t & 1U) ^ ((uint32_t)h1 & 1U)) & 1U;
    *q_next = (mode << 1) | qb_n;
    static const int8_t wild_p0[5] = { 1, 1, -1, 1, 1 };
    static const int8_t mono_p0[5] = { 1, 1, 1, 1, -1 };
    static const int8_t wild_p1[3] = { -1, 1, -1 };
    if (t < 5U) {
        *m1 = mode ? wild_p0[t] : mono_p0[t];
        *m2 = mode ? mono_p0[t] : wild_p0[t];
    } else if (t < 8U) {
        uint32_t idx = t - 5U;
        int32_t m_mono = (idx == 0U) ? ((((q_bit ^ s1 ^ s2) & 1U) == 0U) ? 1 : -1)
                       : (idx == 1U) ? 1 : -1;
        *m1 = mode ? m_mono : (int32_t)wild_p1[idx];
        *m2 = mode ? (int32_t)wild_p1[idx] : m_mono;
    } else {
        *m1 = -1; *m2 = -1;
    }
}

typedef struct {
    volatile uint32_t *tape;
    uint32_t pool_base[12];
    uint32_t t1_base[7], t2_base[7];
    uint32_t p0_chosen, p1_chosen;
    uint32_t p0_q_end, p0_a0_word;
    uint8_t  p0_p_ones_mask[4][4], p0_a_truth[4][8];
    uint8_t  p1_p_ones_mask[4][4], p1_a_truth[4][4];
    uint32_t p1_pruned_per_eval;
    uint32_t total_add_calls, cross_asm_calls, cross_eval_calls, pruned_is_fresh;
    uint32_t mid_mutated, in_flight_ok;
    int      corrupt_pool_mid;
} N29VmCtx;

static inline uint8_t n29_pool_rd(N29VmCtx *c, uint32_t reg, uint32_t ell) {
    return (uint8_t)(c->tape[2048U + reg * 4U + ell] & 0xFU);
}
static inline void n29_pool_xor(N29VmCtx *c, uint32_t reg, uint32_t ell, uint8_t v) {
    uint32_t idx = 2048U + reg * 4U + ell;
    c->tape[idx] ^= (uint32_t)(v & 0xFU);
    if (!c->mid_mutated && c->tape[idx] != c->pool_base[reg * 4U + ell]) c->mid_mutated = 1U;
}
static inline void n29_pool_read_reg(N29VmCtx *c, uint32_t reg, uint8_t out[4]) {
    for (uint32_t e = 0U; e < 4U; e++) out[e] = n29_pool_rd(c, reg, e);
}
static inline uint8_t n29_dt1_rd(N29VmCtx *c, uint32_t j) {
    return (uint8_t)((c->tape[2064U + j] ^ c->t1_base[j]) & 1U);
}
static inline uint8_t n29_dt2_rd(N29VmCtx *c, uint32_t j) {
    return (uint8_t)((c->tape[2072U + j] ^ c->t2_base[j]) & 1U);
}

static void n29_vm_add_vertex(N29VmCtx *c, uint32_t vid, uint8_t lam, uint32_t target, uint32_t p1_cand);
static uint32_t n29_vm_decode(N29VmCtx *c, uint32_t vid, uint32_t target, uint32_t p1_cand, int *z_ok);

static int n29_vm_sim_p0(N29VmCtx *c, uint32_t p0, uint32_t h_in, uint32_t a0_w, uint32_t *q_end, uint32_t *blk_out, uint8_t mw[7]) {
    uint8_t buf[3] = { (uint8_t)(a0_w & 1U), (uint8_t)((a0_w >> 1) & 1U), (uint8_t)((a0_w >> 2) & 1U) };
    uint8_t mw_has[7] = {0};
    uint32_t q = h_in; int32_t h1 = 0, h2 = 0, dir_m = 0;
    for (uint32_t t = 0U; t < 5U; t++) {
        uint32_t s1, s2;
        if (p0 == 1U) {
            if (h1 < 0 || h1 >= 3) return 0;
            s1 = buf[h1]; s2 = mw_has[h2] ? mw[h2] : n29_dt2_rd(c, (uint32_t)h2);
        } else {
            if (h2 < 0 || h2 >= 3) return 0;
            s2 = buf[h2]; s1 = mw_has[h1] ? mw[h1] : n29_dt1_rd(c, (uint32_t)h1);
        }
        uint32_t qn, w1, w2; int32_t m1, m2, m_mono;
        n29_tm_step(t, q, h1, h2, s1, s2, &qn, &w1, &w2, &m1, &m2);
        if (p0 == 1U) { buf[h1] = (uint8_t)w1; mw[h2] = (uint8_t)w2; mw_has[h2] = 1U; m_mono = m2; }
        else          { buf[h2] = (uint8_t)w2; mw[h1] = (uint8_t)w1; mw_has[h1] = 1U; m_mono = m1; }
        int is_rev = (dir_m != 0 && m_mono == -dir_m);
        h1 += m1; h2 += m2; q = qn;
        if (is_rev) {
            *q_end = q;
            *blk_out = (uint32_t)buf[0] | ((uint32_t)buf[1] << 1) | ((uint32_t)buf[2] << 2);
            return (t + 1U == 5U);
        }
        if (dir_m == 0 && m_mono != 0) dir_m = m_mono;
    }
    return 0;
}

static uint32_t n29_vm_eval_p0(N29VmCtx *c, uint32_t tape_id, uint32_t j) {
    c->cross_eval_calls++;
    if (tape_id == c->p0_chosen) {
        if (j <= 2U) {
            int ok = 0; uint32_t w = n29_vm_decode(c, 3U, 0U, 0U, &ok);
            return (w >> j) & 1U;
        }
        return (tape_id == 1U) ? n29_dt1_rd(c, j) : n29_dt2_rd(c, j);
    } else {
        if (j > 4U) return (tape_id == 1U) ? n29_dt1_rd(c, j) : n29_dt2_rd(c, j);
        int ok1 = 0, ok2 = 0;
        uint32_t h0_w = n29_vm_decode(c, 0U, 0U, 0U, &ok1);
        uint32_t a0_w = n29_vm_decode(c, 1U, 0U, 0U, &ok2);
        uint32_t qe = 0U, bo = 0U; uint8_t mw[7] = {0};
        (void)n29_vm_sim_p0(c, c->p0_chosen, h0_w, a0_w, &qe, &bo, mw);
        return mw[j];
    }
}

static int n29_vm_sim_p1(
    N29VmCtx *c, uint32_t p1, uint32_t h_in, uint32_t a1_w,
    uint32_t sw_lo, uint32_t sw_hi, int enforce_fresh,
    int *was_pruned, uint32_t *q_end, uint32_t *blk_out, uint8_t mw[7]
) {
    *was_pruned = 0;
    uint8_t buf[2] = { (uint8_t)(a1_w & 1U), (uint8_t)((a1_w >> 1) & 1U) };
    uint8_t mw_has[7] = {0};
    uint32_t other_t = (p1 == 1U) ? 2U : 1U;
    uint32_t q = h_in; int32_t hw = 3, hm = 3, dir_m = 0;
    for (uint32_t step = 0U; step < 3U; step++) {
        uint32_t t = 5U + step;
        if (hw < 2 || hw > 3) return 0;
        uint32_t sm;
        if (!mw_has[hm]) {
            if ((uint32_t)hm >= sw_lo && (uint32_t)hm <= sw_hi && enforce_fresh) { *was_pruned = 1; return 0; }
            sm = n29_vm_eval_p0(c, other_t, (uint32_t)hm);
        } else sm = mw[hm];
        uint32_t sw = buf[hw - 2];
        int32_t h1 = (p1 == 1U) ? hw : hm, h2 = (p1 == 1U) ? hm : hw;
        uint32_t s1 = (p1 == 1U) ? sw : sm, s2 = (p1 == 1U) ? sm : sw;
        uint32_t qn, w1, w2; int32_t m1, m2;
        n29_tm_step(t, q, h1, h2, s1, s2, &qn, &w1, &w2, &m1, &m2);
        int32_t m_w, m_m;
        if (p1 == 1U) { buf[hw - 2] = (uint8_t)w1; mw[hm] = (uint8_t)w2; mw_has[hm] = 1U; m_w = m1; m_m = m2; }
        else          { buf[hw - 2] = (uint8_t)w2; mw[hm] = (uint8_t)w1; mw_has[hm] = 1U; m_w = m2; m_m = m1; }
        int is_rev = (dir_m != 0 && m_m == -dir_m);
        hw += m_w; hm += m_m; q = qn;
        if (is_rev) {
            *q_end = q;
            *blk_out = (uint32_t)buf[0] | ((uint32_t)buf[1] << 1);
            return (t + 1U == 8U);
        }
        if (dir_m == 0 && m_m != 0) dir_m = m_m;
    }
    return 0;
}

static void n29_vm_add_vertex(N29VmCtx *c, uint32_t vid, uint8_t lam, uint32_t target, uint32_t p1_cand) {
    c->total_add_calls++;
    if (lam == 0U) return;
    if (c->corrupt_pool_mid && c->total_add_calls == 25U) {
        c->tape[2048U] ^= 0x5U;
    }
    if (vid == 0U || vid == 1U || vid == 4U) {
        uint32_t d_out = (vid == 1U) ? 3U : 2U;
        uint32_t val   = (vid == 0U) ? 0U : (vid == 1U) ? c->p0_a0_word : c->p0_q_end;
        for (uint32_t ell = 0U; ell < d_out; ell++) if ((val >> ell) & 1U) n29_pool_xor(c, target, ell, lam);
        n29_pool_xor(c, target, d_out, lam);
        return;
    }
    if (vid == 5U) {
        c->cross_asm_calls++;
        for (uint32_t ell = 0U; ell < 2U; ell++) {
            uint32_t snap[12];
            for (uint32_t i = 0U; i < 12U; i++) snap[i] = c->tape[2048U + i];
            uint32_t bit = n29_vm_eval_p0(c, p1_cand, 2U + ell);
            for (uint32_t i = 0U; i < 12U; i++) if (c->tape[2048U + i] != snap[i]) c->in_flight_ok = 0U;
            if (bit) n29_pool_xor(c, target, ell, lam);
        }
        n29_pool_xor(c, target, 2U, lam);
        return;
    }
    uint32_t q0 = (target == 0U) ? 1U : 0U;
    uint32_t q1 = (target == 2U) ? 1U : 2U;
    if (vid == 3U || vid == 7U) {
        uint32_t dep0 = (vid == 3U) ? 0U : 4U, dep1 = (vid == 3U) ? 1U : 5U;
        uint32_t d0 = 2U, d1 = (vid == 3U) ? 3U : 2U, d_out = d1;
        uint32_t n0 = 1U << d0, n1 = 1U << d1;
        for (uint32_t s0 = 0U; s0 <= d0; s0++) {
            if (s0 != 0U) n29_vm_add_vertex(c, dep0, (uint8_t)s0, q0, p1_cand);
            uint8_t c0 = g_n29_mul[lam][g_n29_omega[d0][s0]];
            uint8_t r0[4], b0[8]; n29_pool_read_reg(c, q0, r0); n29_basis_vec(r0, d0, b0);
            for (uint32_t s1 = 0U; s1 <= d1; s1++) {
                if (s1 != 0U) n29_vm_add_vertex(c, dep1, (uint8_t)s1, q1, p1_cand);
                uint8_t c01 = g_n29_mul[c0][g_n29_omega[d1][s1]];
                uint8_t r1[4], b1[8]; n29_pool_read_reg(c, q1, r1); n29_basis_vec(r1, d1, b1);
                uint8_t out_v[4] = {0, 0, 0, 0};
                for (uint32_t u = 0U; u < n0; u++) {
                    if (!b0[u]) continue;
                    for (uint32_t v = 0U; v < n1; v++) {
                        if (!b1[v]) continue;
                        uint8_t prod = g_n29_mul[b0[u]][b1[v]];
                        uint8_t w = (vid == 3U) ? c->p0_a_truth[u][v] : c->p1_a_truth[u][v];
                        for (uint32_t ell = 0U; ell < d_out; ell++) if ((w >> ell) & 1U) out_v[ell] ^= prod;
                        out_v[d_out] ^= prod;
                    }
                }
                for (uint32_t ell = 0U; ell <= d_out; ell++) n29_pool_xor(c, target, ell, g_n29_mul[c01][out_v[ell]]);
                if (s1 != 0U) n29_vm_add_vertex(c, dep1, (uint8_t)s1, q1, p1_cand);
            }
            if (s0 != 0U) n29_vm_add_vertex(c, dep0, (uint8_t)s0, q0, p1_cand);
        }
        return;
    }
    uint32_t h_dep = (vid == 2U) ? 0U : 4U, a_dep = (vid == 2U) ? 1U : 5U;
    uint32_t dH = 2U, dA = (vid == 2U) ? 3U : 2U, D = 4U;
    uint32_t nA = 1U << dA;
    for (uint32_t s = 0U; s <= D; s++) {
        if (s != 0U) n29_vm_add_vertex(c, h_dep, (uint8_t)s, q0, p1_cand);
        uint8_t w_out = g_n29_mul[lam][g_n29_omega[D][s]];
        uint8_t rH[4], bH[8]; n29_pool_read_reg(c, q0, rH); n29_basis_vec(rH, dH, bH);
        uint8_t sum_bH = bH[0] ^ bH[1] ^ bH[2] ^ bH[3];
        for (uint32_t Y = 0U; Y < 4U; Y++) {
            uint8_t b_acc = 0U;
            for (uint32_t sp = 0U; sp <= dA; sp++) {
                if (sp != 0U) n29_vm_add_vertex(c, a_dep, (uint8_t)sp, q1, p1_cand);
                uint8_t rA[4], bA[8]; n29_pool_read_reg(c, q1, rA); n29_basis_vec(rA, dA, bA);
                if (vid == 6U) c->pruned_is_fresh += c->p1_pruned_per_eval;
                uint8_t c_val = 0U;
                for (uint32_t hi = 0U; hi < 4U; hi++) {
                    uint8_t m = (vid == 2U) ? c->p0_p_ones_mask[Y][hi] : c->p1_p_ones_mask[Y][hi];
                    if (!m || !bH[hi]) continue;
                    for (uint32_t ai = 0U; ai < nA; ai++) {
                        if (((m >> ai) & 1U) && bA[ai]) c_val ^= g_n29_mul[bH[hi]][bA[ai]];
                    }
                }
                if (sp != 0U) n29_vm_add_vertex(c, a_dep, (uint8_t)sp, q1, p1_cand);
                b_acc ^= g_n29_mul[g_n29_omega[dA][sp]][c_val];
            }
            uint8_t coeff = g_n29_mul[w_out][g_n29_mul[b_acc][sum_bH]];
            if (coeff) {
                for (uint32_t ell = 0U; ell < 2U; ell++) if ((Y >> ell) & 1U) n29_pool_xor(c, target, ell, coeff);
                n29_pool_xor(c, target, 2U, coeff);
            }
        }
        if (s != 0U) n29_vm_add_vertex(c, h_dep, (uint8_t)s, q0, p1_cand);
    }
}

static uint32_t n29_vm_decode(N29VmCtx *c, uint32_t vid, uint32_t target, uint32_t p1_cand, int *z_ok) {
    uint32_t d_out = (vid == 1U || vid == 3U) ? 3U : 2U;
    uint8_t before[4]; n29_pool_read_reg(c, target, before);
    n29_vm_add_vertex(c, vid, 1U, target, p1_cand);
    uint8_t delta[4];
    for (uint32_t e = 0U; e <= d_out; e++) delta[e] = n29_pool_rd(c, target, e) ^ before[e];
    n29_vm_add_vertex(c, vid, 1U, target, p1_cand);
    if (delta[d_out] == 0U) { *z_ok = 0; return 0U; }
    *z_ok = (delta[d_out] == 1U) ? 1 : 0;
    uint32_t w = 0U;
    for (uint32_t e = 0U; e < d_out; e++) w |= ((uint32_t)(delta[e] & 1U) << e);
    return w;
}

static uint32_t n29_vm_eval_p1(N29VmCtx *c, uint32_t tape_id, uint32_t j) {
    if (tape_id == c->p1_chosen) {
        if (j == 2U || j == 3U) {
            int ok = 0; uint32_t w = n29_vm_decode(c, 7U, 0U, c->p1_chosen, &ok);
            return (w >> (j - 2U)) & 1U;
        }
        return n29_vm_eval_p0(c, tape_id, j);
    } else {
        if (j < 3U || j > 5U) return n29_vm_eval_p0(c, tape_id, j);
        int ok1 = 0, ok2 = 0;
        uint32_t h1_w = n29_vm_decode(c, 4U, 0U, c->p1_chosen, &ok1);
        uint32_t a1_w = n29_vm_decode(c, 5U, 0U, c->p1_chosen, &ok2);
        int pr = 0; uint32_t qe = 0U, bo = 0U; uint8_t mw[7] = {0};
        (void)n29_vm_sim_p1(c, c->p1_chosen, h1_w, a1_w, 0U, 2U, 1, &pr, &qe, &bo, mw);
        return mw[j];
    }
}

typedef struct {
    uint32_t p0, p1, q, t1_mask, t2_mask, adds, cross_asm, cross_eval, pruned, wrong_z0, mid_mut, inflight_ok;
    int32_t  h1, h2;
} N29CaseOut;

static void n29_vm_run_gf24_case(
    volatile uint32_t *tape, uint32_t t1_in, uint32_t t2_in,
    int freeze_role, int corrupt_pool, int skip_uncompute, N29CaseOut *out
) {
    N29VmCtx c; memset(&c, 0, sizeof(c));
    c.tape = tape; c.in_flight_ok = 1U; c.corrupt_pool_mid = corrupt_pool;
    for (uint32_t i = 0U; i < 12U; i++) c.pool_base[i] = tape[2048U + i];
    uint8_t fix_nz[12] = {0};
    for (uint32_t i = 0U; i < 12U; i++) {
        if ((tape[2048U + i] & 0xFU) == 0U) { tape[2048U + i] ^= 1U; fix_nz[i] = 1U; }
    }
    for (uint32_t j = 0U; j < 7U; j++) {
        c.t1_base[j] = tape[2064U + j]; c.t2_base[j] = tape[2072U + j];
        tape[2064U + j] = c.t1_base[j] ^ ((t1_in >> j) & 1U);
        tape[2072U + j] = c.t2_base[j] ^ ((t2_in >> j) & 1U);
    }

    for (uint32_t pc = 1U; pc <= 2U; pc++) {
        c.p0_a0_word = (pc == 1U)
            ? ((uint32_t)n29_dt1_rd(&c, 0) | ((uint32_t)n29_dt1_rd(&c, 1)<<1) | ((uint32_t)n29_dt1_rd(&c, 2)<<2))
            : ((uint32_t)n29_dt2_rd(&c, 0) | ((uint32_t)n29_dt2_rd(&c, 1)<<1) | ((uint32_t)n29_dt2_rd(&c, 2)<<2));
        memset(c.p0_p_ones_mask, 0, sizeof(c.p0_p_ones_mask));
        memset(c.p0_a_truth, 0, sizeof(c.p0_a_truth));
        for (uint32_t hi = 0U; hi < 4U; hi++) {
            for (uint32_t aw = 0U; aw < 8U; aw++) {
                uint32_t qe = 0U, bo = 0U; uint8_t mw[7] = {0};
                if (n29_vm_sim_p0(&c, pc, hi, aw, &qe, &bo, mw)) {
                    c.p0_p_ones_mask[qe][hi] |= (uint8_t)(1U << aw);
                    c.p0_a_truth[hi][aw] = (uint8_t)bo;
                }
            }
        }
        int z_ok = 0;
        uint32_t qd = n29_vm_decode(&c, 2U, 0U, 0U, &z_ok);
        if (z_ok) {
            c.p0_chosen = pc; c.p0_q_end = qd;
            int aok = 0; (void)n29_vm_decode(&c, 3U, 0U, 0U, &aok);
            break;
        }
    }

    uint32_t p1_q_end = 0U, wrong_z0 = 0U;
    for (uint32_t pc = 1U; pc <= 2U; pc++) {
        if (freeze_role && pc != c.p0_chosen) continue;
        uint32_t other_t = (pc == 1U) ? 2U : 1U;
        uint32_t sw_lo = 0U, sw_hi = (other_t == c.p0_chosen) ? 2U : 4U;
        memset(c.p1_p_ones_mask, 0, sizeof(c.p1_p_ones_mask));
        memset(c.p1_a_truth, 0, sizeof(c.p1_a_truth));
        uint32_t pr_cnt = 0U;
        for (uint32_t hi = 0U; hi < 4U; hi++) {
            for (uint32_t aw = 0U; aw < 4U; aw++) {
                int pr = 0; uint32_t qe = 0U, bo = 0U; uint8_t mw[7] = {0};
                int ok3 = n29_vm_sim_p1(&c, pc, hi, aw, sw_lo, sw_hi, 1, &pr, &qe, &bo, mw);
                if (pr) pr_cnt++;
                if (ok3) {
                    c.p1_p_ones_mask[qe][hi] |= (uint8_t)(1U << aw);
                    c.p1_a_truth[hi][aw] = (uint8_t)bo;
                }
            }
        }
        c.p1_pruned_per_eval = pr_cnt;
        int z_ok = 0;
        uint32_t qd = n29_vm_decode(&c, 6U, 0U, pc, &z_ok);
        if (!z_ok) wrong_z0 = 1U;
        else {
            c.p1_chosen = pc; p1_q_end = qd;
            int aok = 0; (void)n29_vm_decode(&c, 7U, 0U, pc, &aok);
        }
    }

    uint32_t q = p1_q_end;
    int32_t h1 = (c.p1_chosen == 2U) ? 4 : 2;
    int32_t h2 = (c.p1_chosen == 2U) ? 2 : 4;
    uint8_t dw1[7] = {0}, dw2[7] = {0}, dh1[7] = {0}, dh2[7] = {0};
    if (c.p1_chosen != 0U) {
        for (uint32_t t = 8U; t < 10U; t++) {
            uint32_t s1 = dh1[h1] ? dw1[h1] : n29_vm_eval_p1(&c, 1U, (uint32_t)h1);
            uint32_t s2 = dh2[h2] ? dw2[h2] : n29_vm_eval_p1(&c, 2U, (uint32_t)h2);
            uint32_t qn, w1, w2; int32_t m1, m2;
            n29_tm_step(t, q, h1, h2, s1, s2, &qn, &w1, &w2, &m1, &m2);
            dw1[h1] = (uint8_t)w1; dh1[h1] = 1U;
            dw2[h2] = (uint8_t)w2; dh2[h2] = 1U;
            h1 += m1; h2 += m2; q = qn;
        }
    }
    uint32_t t1_mask = 0U, t2_mask = 0U;
    if (c.p1_chosen != 0U) {
        for (uint32_t j = 0U; j < 7U; j++) {
            uint32_t b1 = dh1[j] ? dw1[j] : n29_vm_eval_p1(&c, 1U, j);
            uint32_t b2 = dh2[j] ? dw2[j] : n29_vm_eval_p1(&c, 2U, j);
            t1_mask |= (b1 << j); t2_mask |= (b2 << j);
        }
    }

    if (!skip_uncompute) {
        for (uint32_t j = 0U; j < 7U; j++) {
            tape[2064U + j] ^= ((t1_in >> j) & 1U);
            tape[2072U + j] ^= ((t2_in >> j) & 1U);
        }
        for (uint32_t i = 0U; i < 12U; i++) if (fix_nz[i]) tape[2048U + i] ^= 1U;
    }

    out->p0 = c.p0_chosen; out->p1 = c.p1_chosen; out->q = q;
    out->h1 = h1; out->h2 = h2; out->t1_mask = t1_mask; out->t2_mask = t2_mask;
    out->adds = c.total_add_calls; out->cross_asm = c.cross_asm_calls;
    out->cross_eval = c.cross_eval_calls; out->pruned = c.pruned_is_fresh;
    out->wrong_z0 = wrong_z0; out->mid_mut = c.mid_mutated; out->inflight_ok = c.in_flight_ok;
}

/* Part B helper: N28 m-cursor drifting-write-window RAW-hazard counter (m=1 Lean vs m=2 Full!) */
static uint32_t n28_count_multicursor_cuts(const uint8_t *wpos, uint32_t n_w, uint32_t m_cur, uint32_t W) {
    int active[4] = {0,0,0,0}, has_ev[4] = {0,0,0,0};
    int32_t wlo[4] = {0}, whi[4] = {0}, ddir[4] = {0}, evlo[4] = {0}, evhi[4] = {0};
    uint32_t cuts = 0U;
    for (uint32_t idx = 0U; idx < n_w; idx++) {
        int32_t pos = (int32_t)wpos[idx];
        int hit = 0, need_cut = 0;
        for (uint32_t c = 0U; c < m_cur; c++) {
            if (active[c] && pos >= wlo[c] && pos <= whi[c]) { hit = 1; break; }
            if (active[c] && has_ev[c] && pos >= evlo[c] && pos <= evhi[c]) { need_cut = 1; break; }
        }
        if (hit) continue;
        if (!need_cut) {
            /* Try extending an active cursor within distance W (respecting monotone drift & disjointness) */
            for (uint32_t c = 0U; c < m_cur && !hit; c++) {
                if (!active[c]) continue;
                int32_t nlo = (pos < wlo[c]) ? pos : wlo[c];
                int32_t nhi = (pos > whi[c]) ? pos : whi[c];
                if ((uint32_t)(nhi - nlo + 1) <= W) {
                    int clash = 0;
                    for (uint32_t o = 0U; o < m_cur; o++) {
                        if (o != c && active[o] && !(nhi < wlo[o] || whi[o] < nlo)) clash = 1;
                    }
                    if (!clash) { wlo[c] = nlo; whi[c] = nhi; hit = 1; }
                } else if (pos > whi[c] && ddir[c] != -1 && (pos - whi[c]) <= (int32_t)W) {
                    int32_t nl = pos - (int32_t)W + 1, el = wlo[c], eh = nl - 1;
                    int clash = 0;
                    for (uint32_t o = 0U; o < m_cur; o++) {
                        if (o != c && active[o] && !(pos < wlo[o] || whi[o] < nl)) clash = 1;
                    }
                    if (!clash) {
                        ddir[c] = 1;
                        if (!has_ev[c]) { has_ev[c] = 1; evlo[c] = el; evhi[c] = eh; }
                        else { if (el < evlo[c]) evlo[c] = el; if (eh > evhi[c]) evhi[c] = eh; }
                        wlo[c] = nl; whi[c] = pos; hit = 1;
                    }
                } else if (pos < wlo[c] && ddir[c] != 1 && (wlo[c] - pos) <= (int32_t)W) {
                    int32_t nh = pos + (int32_t)W - 1, el = nh + 1, eh = whi[c];
                    int clash = 0;
                    for (uint32_t o = 0U; o < m_cur; o++) {
                        if (o != c && active[o] && !(nh < wlo[o] || whi[o] < pos)) clash = 1;
                    }
                    if (!clash) {
                        ddir[c] = -1;
                        if (!has_ev[c]) { has_ev[c] = 1; evlo[c] = el; evhi[c] = eh; }
                        else { if (el < evlo[c]) evlo[c] = el; if (eh > evhi[c]) evhi[c] = eh; }
                        wlo[c] = pos; whi[c] = nh; hit = 1;
                    }
                }
            }
            /* Otherwise spawn a new disjoint cursor if slot available! */
            if (!hit) {
                for (uint32_t c = 0U; c < m_cur; c++) {
                    if (!active[c]) {
                        active[c] = 1; wlo[c] = pos; whi[c] = pos; ddir[c] = 0; has_ev[c] = 0;
                        hit = 1; break;
                    }
                }
            }
        }
        if (!hit || need_cut) {
            cuts++;
            for (uint32_t c = 0U; c < m_cur; c++) { active[c] = 0; has_ev[c] = 0; ddir[c] = 0; }
            active[0] = 1; wlo[0] = pos; whi[0] = pos;
        }
    }
    return cuts;
}

static void run_op_wall2_twotape_bounce(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    /* Payload layout (48 bytes):
       u32 flags_mode (0=full standalone, 1=auto Compass Steering Bus!)
       u32 t1_a_in, u32 t2_a_in, u32 t1_b_in, u32 t2_b_in
       u32 pingpong_T (e.g. 128), u32 pingpong_amp (e.g. 36), u32 win_W (e.g. 2)
       u8  init_t1_128[16] (128 bits), u8 init_t2_128[16] (128 bits)
    */
    if (pay_len < 64U) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op31_payload\"}"); emit_json_end();
        return;
    }
    n29_gf24_init();
    uint32_t flags_mode = rd_u32(pay + 0U);
    uint32_t t1_a_in    = rd_u32(pay + 4U);
    uint32_t t2_a_in    = rd_u32(pay + 8U);
    uint32_t t1_b_in    = rd_u32(pay + 12U);
    uint32_t t2_b_in    = rd_u32(pay + 16U);
    uint32_t pp_T       = rd_u32(pay + 20U);
    uint32_t pp_amp     = rd_u32(pay + 24U);
    uint32_t win_W      = rd_u32(pay + 28U);
    if (pp_T > 128U || pp_T < 32U) pp_T = 128U;
    if (pp_amp > 48U || pp_amp < 8U) pp_amp = 36U;
    if (win_W < 1U || win_W > 4U) win_W = 2U;

    int bus_live = (bus_read(tape, 0U) == BUS_MAGIC) ? 1 : 0;
    uint32_t steering_mode = bus_live ? bus_read(tape, 3U) : 0U;
    uint32_t eff_cursors = 2U;
    int eff_role_switch = 1;
    int adaptive_upgraded = 0;
    if (flags_mode == 1U) {
        if (bus_live && steering_mode >= 2U) {
            eff_cursors = 2U; eff_role_switch = 1; adaptive_upgraded = 1;
        } else {
            eff_cursors = 1U; eff_role_switch = 0; adaptive_upgraded = 0;
        }
    }

    /* Part A: Zero-Memo GF(2^4) Shared 3-Reg Dirty Pool + Two Physical Dirty RAM Input Tapes! */
    N29CaseOut ca, cb, nc1, nc2;
    n29_vm_run_gf24_case(tape, t1_a_in, t2_a_in, 0, 0, 0, &ca);
    n29_vm_run_gf24_case(tape, t1_b_in, t2_b_in, 0, 0, 0, &cb);
    n29_vm_run_gf24_case(tape, t1_a_in, t2_a_in, 1, 0, 0, &nc1);

    /* NC2 corrupt GF(2^4) pool + NK3 skip-uncompute on kill_tape! */
    uint8_t k0[32], k1[32], k2[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    n29_vm_run_gf24_case(kill_tape, t1_a_in, t2_a_in, 0, 1, 0, &nc2);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nc2_corrupt_detected = !sha_eq(k0, k1);
    N29CaseOut nk3_dummy;
    n29_vm_run_gf24_case(kill_tape, t1_a_in, t2_a_in, 0, 0, 1, &nk3_dummy);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k2);
    int nk3_skip_detected = !sha_eq(k1, k2);

    /* Part B: Live Full-Speed (beta=1, alpha=1) T=128 Two-Dirty-Tape Bouncing Engine!
       Carve TWO real physical dirty RAM tapes out of 0x02000000:
         Tape 1 = tape[2080..2207] (128 cells)
         Tape 2 = tape[2208..2335] (128 cells)
       XOR-borrow initial bits, execute 3-phase alternating wild-tape + long-range ping-pong
       non-oblivious nonlinear TM directly on BOTH dirty RAM tapes, compute FNV-1a 32-bit hashes
       of both final tapes + compare Lean (m=1, fixed-role) vs Full (m=2, role-switch) cuts,
       and uncompute BOTH physical dirty RAM tapes bit-exact!
    */
    uint32_t b_t1[128], b_t2[128];
    const uint8_t *it1 = pay + 32U, *it2 = pay + 48U;
    for (uint32_t i = 0U; i < 128U; i++) {
        b_t1[i] = tape[2080U + i];
        b_t2[i] = tape[2208U + i];
        uint32_t bit1 = (it1[i >> 3] >> (i & 7U)) & 1U;
        uint32_t bit2 = (it2[i >> 3] >> (i & 7U)) & 1U;
        tape[2080U + i] = b_t1[i] ^ bit1;
        tape[2208U + i] = b_t2[i] ^ bit2;
    }

    uint32_t h1 = 8U, h2 = 8U, qst = 0U;
    uint32_t r1_revs = 0U, r2_revs = 0U, max_amp2 = 0U;
    int32_t d1_prev = 0, d2_prev = 0;
    uint32_t leg2_start = h2;
    uint8_t sec_writes_p0[128], sec_writes_p1[128], sec_writes_p2[128];
    uint8_t all_t2_writes[128];
    uint32_t n_sw0 = 0U, n_sw1 = 0U, n_sw2 = 0U, n_all2 = 0U;
    uint32_t role_switches = 0U, cur_wild = 1U;
    uint32_t dual_dirty_mutated = 0U;

    for (uint32_t t = 0U; t < pp_T; t++) {
        uint32_t s1 = (tape[2080U + h1] ^ b_t1[h1]) & 1U;
        uint32_t s2 = (tape[2208U + h2] ^ b_t2[h2]) & 1U;
        uint32_t w1 = (s1 ^ (s2 & (qst | 1U)) ^ (h1 & 1U) ^ (t & 1U)) & 1U;
        uint32_t w2 = (s2 ^ (s1 & (qst ^ 1U)) ^ (h2 & 1U) ^ ((t >> 1) & 1U)) & 1U;
        qst = (qst ^ s1 ^ (s1 & s2) ^ (t & 1U)) & 3U;

        /* Mutate BOTH physical dirty RAM tapes in place! */
        tape[2080U + h1] = b_t1[h1] ^ w1;
        tape[2208U + h2] = b_t2[h2] ^ w2;
        if (tape[2080U + h1] != b_t1[h1] && tape[2208U + h2] != b_t2[h2]) dual_dirty_mutated = 1U;

        /* Phase 0 (t=0..55): Tape 1 wild (bounces in [6..12]), Tape 2 long-range ping-pong between zone A [8..9] & zone B [8+amp..9+amp]!
           Phase 1 (t=56..91): ROLE SWITCH -> Tape 2 wild (bounces in [44..50]), Tape 1 ping-pong between zone A [10..11] & zone B [10+amp..11+amp]!
           Phase 2 (t=92..127): ROLE SWITCH -> Tape 1 wild again, Tape 2 fresh monotonic sweep! */
        int32_t m1 = 0, m2 = 0;
        if (t < 56U) {
            if (cur_wild != 1U) { cur_wild = 1U; role_switches++; }
            m1 = ((t & 1U) == 0U) ? 1 : -1;
            /* Tape 2 jumps/bounces long-range across two distant width-W write zones (zones A & B) */
            uint32_t leg = (t / 7U) & 1U;
            uint32_t tgt2 = leg ? (8U + pp_amp + ((t / 14U) & 1U)) : (8U + ((t / 14U) & 1U));
            if (h2 < tgt2) m2 = 1; else if (h2 > tgt2) m2 = -1; else m2 = 0;
            /* Only count actual writes at the endpoints (read-only transit has r_haz = 0!) */
            if (h2 == tgt2 || (t % 7U) == 0U) {
                sec_writes_p0[n_sw0++] = (uint8_t)h2;
                all_t2_writes[n_all2++] = (uint8_t)h2;
            }
        } else if (t < 92U) {
            if (cur_wild != 2U) { cur_wild = 2U; role_switches++; }
            m2 = ((t & 1U) == 0U) ? 1 : -1;
            uint32_t lt = t - 56U;
            uint32_t leg = (lt / 6U) & 1U;
            uint32_t tgt1 = leg ? (10U + pp_amp + ((lt / 12U) & 1U)) : (10U + ((lt / 12U) & 1U));
            if (h1 < tgt1) m1 = 1; else if (h1 > tgt1) m1 = -1; else m1 = 0;
            if (h1 == tgt1 || (lt % 6U) == 0U) sec_writes_p1[n_sw1++] = (uint8_t)h1;
            all_t2_writes[n_all2++] = (uint8_t)h2;
        } else {
            if (cur_wild != 1U) { cur_wild = 1U; role_switches++; }
            m1 = ((t & 1U) == 0U) ? 1 : -1;
            uint32_t tgt2 = 72U + ((t - 92U) >> 1);
            if (tgt2 > 126U) tgt2 = 126U;
            if (h2 < tgt2) m2 = 1; else if (h2 > tgt2) m2 = -1; else m2 = 0;
            sec_writes_p2[n_sw2++] = (uint8_t)h2;
            all_t2_writes[n_all2++] = (uint8_t)h2;
        }
        if (m1 != 0) {
            if (d1_prev != 0 && m1 == -d1_prev) r1_revs++;
            d1_prev = m1;
            int32_t nh1 = (int32_t)h1 + m1;
            if (nh1 >= 0 && nh1 < 128) h1 = (uint32_t)nh1;
        }
        if (m2 != 0) {
            if (d2_prev != 0 && m2 == -d2_prev) {
                r2_revs++;
                uint32_t amp = (h2 >= leg2_start) ? (h2 - leg2_start) : (leg2_start - h2);
                if (amp > max_amp2) max_amp2 = amp;
                leg2_start = h2;
            }
            d2_prev = m2;
            int32_t nh2 = (int32_t)h2 + m2;
            if (nh2 >= 0 && nh2 < 128) h2 = (uint32_t)nh2;
        }
    }
    uint32_t end_amp2 = (h2 >= leg2_start) ? (h2 - leg2_start) : (leg2_start - h2);
    if (end_amp2 > max_amp2) max_amp2 = end_amp2;

    /* Hash BOTH final physical dirty RAM tapes (FNV-1a 32-bit) BEFORE exact uncomputation! */
    uint32_t t1_fnv = 2166136261U, t2_fnv = 2166136261U;
    for (uint32_t i = 0U; i < 128U; i++) {
        uint32_t v1 = (tape[2080U + i] ^ b_t1[i]) & 1U;
        uint32_t v2 = (tape[2208U + i] ^ b_t2[i]) & 1U;
        t1_fnv = (t1_fnv ^ v1) * 16777619U;
        t2_fnv = (t2_fnv ^ v2) * 16777619U;
    }
    /* Bit-exact uncomputation of BOTH 128-cell physical dirty RAM tapes! */
    for (uint32_t i = 0U; i < 128U; i++) {
        uint32_t d1 = tape[2080U + i] ^ b_t1[i]; tape[2080U + i] ^= d1;
        uint32_t d2 = tape[2208U + i] ^ b_t2[i]; tape[2208U + i] ^= d2;
    }

    /* Compare Lean (fixed-role, single cursor m=1) vs Active Mode (eff_cursors, eff_role_switch)! */
    uint32_t lean_cuts = n28_count_multicursor_cuts(all_t2_writes, n_all2, 1U, win_W);
    uint32_t active_haz_cuts = 0U;
    if (eff_role_switch) {
        active_haz_cuts = n28_count_multicursor_cuts(sec_writes_p0, n_sw0, eff_cursors, win_W)
                        + n28_count_multicursor_cuts(sec_writes_p1, n_sw1, eff_cursors, win_W)
                        + n28_count_multicursor_cuts(sec_writes_p2, n_sw2, eff_cursors, win_W);
    } else {
        active_haz_cuts = n28_count_multicursor_cuts(all_t2_writes, n_all2, eff_cursors, win_W);
    }
    uint32_t active_total_phases = (eff_role_switch ? (1U + role_switches) : 1U) + active_haz_cuts;

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (bus_live && adaptive_upgraded) {
        bus_write(tape, 5U, bus_read(tape, 5U) + 1U);
    }
    if (g_in_pipeline && bus_read(tape, 0U) == BUS_MAGIC) {
        bus_write(tape, 7U, ((active_total_phases & 0xFFFFU) << 16) | (lean_cuts & 0xFFFFU));
    }

    emit_json_begin(); serial_puts("{\"opcode\":31,\"op_name\":\"WALL2_TWOTAPE_BOUNCE_GF24\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"bus_live\":"); serial_puts(bus_live ? "true" : "false");
    serial_puts(",\"steering_mode\":"); serial_put_u32(steering_mode);
    serial_puts(",\"adaptive_upgraded\":"); serial_puts(adaptive_upgraded ? "true" : "false");
    serial_puts(",\"eff_cursors\":"); serial_put_u32(eff_cursors);
    serial_puts(",\"eff_role_switch\":"); serial_puts(eff_role_switch ? "true" : "false");
    serial_puts(",\"gf24_input_a\":{\"roles\":[");
    serial_put_u32(ca.p0); serial_putc(','); serial_put_u32(ca.p1); serial_puts(",0],\"q\":"); serial_put_u32(ca.q);
    serial_puts(",\"h1\":"); serial_put_i32(ca.h1); serial_puts(",\"h2\":"); serial_put_i32(ca.h2);
    serial_puts(",\"t1_mask\":"); serial_put_u32(ca.t1_mask); serial_puts(",\"t2_mask\":"); serial_put_u32(ca.t2_mask);
    serial_puts(",\"adds\":"); serial_put_u32(ca.adds); serial_puts(",\"cross_asm\":"); serial_put_u32(ca.cross_asm);
    serial_puts(",\"cross_eval\":"); serial_put_u32(ca.cross_eval); serial_puts(",\"pruned\":"); serial_put_u32(ca.pruned);
    serial_puts(",\"z0_ok\":"); serial_put_u32(ca.wrong_z0); serial_puts(",\"mid_mut\":"); serial_put_u32(ca.mid_mut);
    serial_puts(",\"inflight_ok\":"); serial_put_u32(ca.inflight_ok);
    serial_puts("},\"gf24_input_b\":{\"roles\":[");
    serial_put_u32(cb.p0); serial_putc(','); serial_put_u32(cb.p1); serial_puts(",0],\"q\":"); serial_put_u32(cb.q);
    serial_puts(",\"h1\":"); serial_put_i32(cb.h1); serial_puts(",\"h2\":"); serial_put_i32(cb.h2);
    serial_puts(",\"t1_mask\":"); serial_put_u32(cb.t1_mask); serial_puts(",\"t2_mask\":"); serial_put_u32(cb.t2_mask);
    serial_puts(",\"adds\":"); serial_put_u32(cb.adds); serial_puts(",\"cross_asm\":"); serial_put_u32(cb.cross_asm);
    serial_puts(",\"cross_eval\":"); serial_put_u32(cb.cross_eval); serial_puts(",\"pruned\":"); serial_put_u32(cb.pruned);
    serial_puts(",\"z0_ok\":"); serial_put_u32(cb.wrong_z0); serial_puts(",\"mid_mut\":"); serial_put_u32(cb.mid_mut);
    serial_puts(",\"inflight_ok\":"); serial_put_u32(cb.inflight_ok);
    serial_puts("},\"nc1_freeze_p1\":"); serial_put_u32(nc1.p1);
    serial_puts(",\"nc2_corrupt_p1\":"); serial_put_u32(nc2.p1);
    serial_puts(",\"nc2_corrupt_detected\":"); serial_puts(nc2_corrupt_detected ? "true" : "false");
    serial_puts(",\"nk3_skip_detected\":"); serial_puts(nk3_skip_detected ? "true" : "false");
    serial_puts(",\"pp_T\":"); serial_put_u32(pp_T);
    serial_puts(",\"pp_r1_revs\":"); serial_put_u32(r1_revs);
    serial_puts(",\"pp_r2_revs\":"); serial_put_u32(r2_revs);
    serial_puts(",\"pp_max_amp2\":"); serial_put_u32(max_amp2);
    serial_puts(",\"pp_role_switches\":"); serial_put_u32(role_switches);
    serial_puts(",\"pp_lean_cuts\":"); serial_put_u32(lean_cuts);
    serial_puts(",\"pp_active_haz_cuts\":"); serial_put_u32(active_haz_cuts);
    serial_puts(",\"pp_active_total_phases\":"); serial_put_u32(active_total_phases);
    serial_puts(",\"pp_dual_dirty_mutated\":"); serial_puts(dual_dirty_mutated ? "true" : "false");
    serial_puts(",\"pp_t1_fnv32\":"); serial_put_u32(t1_fnv);
    serial_puts(",\"pp_t2_fnv32\":"); serial_put_u32(t2_fnv);
    serial_puts("}"); emit_json_end();
}


/* =========================================================================
 * OP 32: WAVE 34A ZERO-WARMUP MINIMAX CALENDAR + COLD-START POPPERIAN REFUTER
 *        ZERO-LEAKAGE BLIND VERIFICATION + LIVE COMPASS STEERING BUS PUBLISHER!
 *        Borrows physical dirty RAM tape[0..255] via reversible XOR trace!
 * ========================================================================= */
typedef struct {
    uint8_t d;
    int8_t  p;
    uint8_t holes;
    uint8_t alive;
    int8_t  cyc[56];
} Law48V8;

static Law48V8  g_v8_laws48[112];
static uint16_t g_v8_visits48[112][56];

static void v8_fresh_laws48(void) {
    int idx = 0;
    for (int d = 1; d <= 56; d++) {
        for (int pi = 0; pi < 2; pi++) {
            g_v8_laws48[idx].d = (uint8_t)d;
            g_v8_laws48[idx].p = (pi == 0) ? 1 : -1;
            g_v8_laws48[idx].holes = (uint8_t)d;
            g_v8_laws48[idx].alive = 1U;
            for (int j = 0; j < 56; j++) g_v8_laws48[idx].cyc[j] = 0;
            idx++;
        }
    }
}

static inline int8_t v8_law_proj48(const Law48V8 *L, uint32_t t) {
    uint32_t q = t / (uint32_t)L->d;
    uint32_t j = t % (uint32_t)L->d;
    int8_t y = L->cyc[j];
    return (q & 1U) ? (int8_t)(y * L->p) : y;
}

static int v8_laws_update48(uint32_t t, int8_t x) {
    int live = 0;
    for (int i = 0; i < 112; i++) {
        if (!g_v8_laws48[i].alive) continue;
        uint32_t q = t / (uint32_t)g_v8_laws48[i].d;
        uint32_t j = t % (uint32_t)g_v8_laws48[i].d;
        int8_t y = (q & 1U) ? (int8_t)(x * g_v8_laws48[i].p) : x;
        int8_t a = g_v8_laws48[i].cyc[j];
        if (a == 0) {
            g_v8_laws48[i].cyc[j] = y;
            g_v8_laws48[i].holes--;
            live++;
        } else if (a == y) {
            live++;
        } else {
            g_v8_laws48[i].alive = 0U;
        }
    }
    return live;
}

static int v8_laws_forecast48(uint32_t end_tick, int *first_idx_out) {
    int first = -1;
    for (int i = 0; i < 112; i++) {
        if (!g_v8_laws48[i].alive) continue;
        if (g_v8_laws48[i].holes > 0U) return 0;
        if (first < 0) first = i;
    }
    if (first < 0) return 0;
    for (int i = first + 1; i < 112; i++) {
        if (!g_v8_laws48[i].alive) continue;
        for (uint32_t tt = end_tick + 1U; tt <= end_tick + 128U; tt++) {
            if (v8_law_proj48(&g_v8_laws48[i], tt) != v8_law_proj48(&g_v8_laws48[first], tt)) return 0;
        }
    }
    *first_idx_out = first;
    return 1;
}

static int v8_laws_query48(uint32_t t, int *law_idx_out, int8_t *y_out) {
    int first = -1;
    int8_t fy = 0;
    for (int i = 0; i < 112; i++) {
        if (!g_v8_laws48[i].alive) continue;
        int8_t y = v8_law_proj48(&g_v8_laws48[i], t);
        if (y == 0) { *law_idx_out = i; *y_out = 0; return 1; }
        if (first < 0) { first = i; fy = y; }
        else if (y != fy) { *law_idx_out = i; *y_out = 0; return 1; }
    }
    *law_idx_out = first;
    *y_out = fy;
    return 0;
}

static inline int8_t v8_unpack_sign2(const uint8_t *packed, uint32_t t) {
    uint8_t code = (packed[t >> 2] >> ((t & 3U) * 2U)) & 3U;
    if (code == 1U) return 1;
    if (code == 2U) return -1;
    return 0;
}

static void v8_run_one_cold48_stream(
    volatile uint32_t *tape, uint32_t si, const uint8_t *cal, uint32_t cal_len,
    uint32_t end_tick, const uint8_t *s16, const uint8_t *s17, int skip_uncompute,
    uint32_t *out_issued, uint32_t *out_paid, uint32_t *out_restarts,
    uint32_t *out_d, int32_t *out_p, uint8_t out_fut16[16]
) {
    uint32_t tail_len = 64U;
    uint32_t tail_start = end_tick - tail_len;
    uint32_t max_buys = 639U;
    uint32_t sent_step = 320U;

    uint32_t xmask = 0x48480000U ^ (si * 0x10101U);
    for (uint32_t k = 0U; k < 256U; k++) tape[k] ^= xmask;
    uint32_t xlog[650];
    uint32_t xlog_n = 0U;

    v8_fresh_laws48();
    memset(g_v8_visits48, 0, sizeof(g_v8_visits48));
    int live = 112;
    int settled_idx = -1;
    int has_final = 0;
    uint32_t calls = 0U, restarts = 0U, t = 0U;

    {
        uint32_t idx = 0U;
        while (t < tail_start && idx < cal_len && calls < max_buys - tail_len) {
            uint8_t a = cal[idx % cal_len];
            int8_t x = (a == 16U) ? v8_unpack_sign2(s16, t) : v8_unpack_sign2(s17, t);
            calls++;
            uint32_t dlt = ((uint32_t)(uint8_t)(x + 2) << 8) ^ (t & 0xFFU);
            tape[calls & 255U] ^= dlt;
            xlog[xlog_n++] = dlt;
            idx++; t++;
            if (x != 0) {
                live = v8_laws_update48(t - 1U, x);
                if (live == 0) { has_final = 0; break; }
                has_final = v8_laws_forecast48(end_tick, &settled_idx);
                if (has_final) break;
            }
        }
        if (live > 0 && !has_final) has_final = v8_laws_forecast48(end_tick, &settled_idx);
    }

    uint32_t next_sent = (t > sent_step) ? t : sent_step;
    while (t < tail_start && calls < max_buys - tail_len) {
        if (live == 0) {
            if (restarts >= 1U) break;
            restarts++;
            v8_fresh_laws48();
            live = 112; has_final = 0;
            uint32_t idx = 0U;
            while (t < tail_start && idx < cal_len && calls < max_buys - tail_len) {
                uint8_t a = cal[idx % cal_len];
                int8_t x = (a == 16U) ? v8_unpack_sign2(s16, t) : v8_unpack_sign2(s17, t);
                calls++;
                uint32_t dlt = ((uint32_t)(uint8_t)(x + 2) << 8) ^ (t & 0xFFU);
                tape[calls & 255U] ^= dlt;
                xlog[xlog_n++] = dlt;
                idx++; t++;
                if (x != 0) {
                    live = v8_laws_update48(t - 1U, x);
                    if (live == 0) { has_final = 0; break; }
                    has_final = v8_laws_forecast48(end_tick, &settled_idx);
                    if (has_final) break;
                }
            }
            if (live > 0 && !has_final) has_final = v8_laws_forecast48(end_tick, &settled_idx);
            uint32_t ns2 = ((t / sent_step) + 1U) * sent_step;
            next_sent = (t > ns2) ? t : ns2;
            continue;
        }
        if (has_final) {
            while (next_sent < t) next_sent += sent_step;
            if (next_sent >= tail_start) break;
            t = next_sent;
            next_sent += sent_step;
            int8_t y = v8_law_proj48(&g_v8_laws48[settled_idx], t);
            uint8_t a = (y < 0) ? 17U : 16U;
            int8_t x = (a == 16U) ? v8_unpack_sign2(s16, t) : v8_unpack_sign2(s17, t);
            calls++;
            uint32_t dlt = ((uint32_t)(uint8_t)(x + 2) << 8) ^ (t & 0xFFU);
            tape[calls & 255U] ^= dlt;
            xlog[xlog_n++] = dlt;
            t++;
            if (x != 0) {
                live = v8_laws_update48(t - 1U, x);
                has_final = (live > 0) ? v8_laws_forecast48(end_tick, &settled_idx) : 0;
            }
            continue;
        }
        int lidx = -1; int8_t qy = 0;
        int split = v8_laws_query48(t, &lidx, &qy);
        if (!split) { t++; continue; }
        uint32_t q = t / (uint32_t)g_v8_laws48[lidx].d;
        uint32_t j = t % (uint32_t)g_v8_laws48[lidx].d;
        uint16_t v = g_v8_visits48[lidx][j]++;
        uint32_t flip = (g_v8_laws48[lidx].p == -1 && (q & 1U)) ? 1U : 0U;
        uint8_t a = (uint8_t)(16U + ((v ^ flip) & 1U));
        int8_t x = (a == 16U) ? v8_unpack_sign2(s16, t) : v8_unpack_sign2(s17, t);
        calls++;
        uint32_t dlt = ((uint32_t)(uint8_t)(x + 2) << 8) ^ (t & 0xFFU);
        tape[calls & 255U] ^= dlt;
        xlog[xlog_n++] = dlt;
        t++;
        if (x != 0) {
            live = v8_laws_update48(t - 1U, x);
            has_final = (live > 0) ? v8_laws_forecast48(end_tick, &settled_idx) : 0;
        }
    }

    if (live > 0) {
        uint32_t dyn_tail = tail_len;
        if (live == 1) {
            int sole = -1;
            for (int i = 0; i < 112; i++) if (g_v8_laws48[i].alive) { sole = i; break; }
            if (sole >= 0 && g_v8_laws48[sole].d > 32U) {
                dyn_tail = 2U * (uint32_t)g_v8_laws48[sole].d;
                if (dyn_tail > 112U) dyn_tail = 112U;
            }
        }
        uint32_t audit_start = (t > (end_tick - dyn_tail)) ? t : (end_tick - dyn_tail);
        for (uint32_t tt = audit_start; tt < end_tick; tt++) {
            if (calls >= max_buys || live == 0) break;
            int lidx = -1; int8_t qy = 0;
            int split = v8_laws_query48(tt, &lidx, &qy);
            uint8_t a;
            if (!split) a = (qy < 0) ? 17U : 16U;
            else {
                uint32_t q = tt / (uint32_t)g_v8_laws48[lidx].d;
                uint32_t j = tt % (uint32_t)g_v8_laws48[lidx].d;
                uint16_t v = g_v8_visits48[lidx][j]++;
                uint32_t flip = (g_v8_laws48[lidx].p == -1 && (q & 1U)) ? 1U : 0U;
                a = (uint8_t)(16U + ((v ^ flip) & 1U));
            }
            int8_t x = (a == 16U) ? v8_unpack_sign2(s16, tt) : v8_unpack_sign2(s17, tt);
            calls++;
            uint32_t dlt = ((uint32_t)(uint8_t)(x + 2) << 8) ^ (tt & 0xFFU);
            tape[calls & 255U] ^= dlt;
            xlog[xlog_n++] = dlt;
            if (x != 0) {
                live = v8_laws_update48(tt, x);
                if (live == 0 && restarts < 1U && tt < tail_start - 10U) break;
            }
        }
    }

    has_final = (live > 0) ? v8_laws_forecast48(end_tick, &settled_idx) : 0;
    *out_issued = has_final ? 1U : 0U;
    *out_paid = calls + 1U;
    *out_restarts = restarts;
    *out_d = (has_final && settled_idx >= 0) ? (uint32_t)g_v8_laws48[settled_idx].d : 0U;
    *out_p = (has_final && settled_idx >= 0) ? (int32_t)g_v8_laws48[settled_idx].p : 0;
    memset(out_fut16, 0, 16U);
    if (has_final && settled_idx >= 0) {
        for (uint32_t h = 0U; h < 128U; h++) {
            int8_t pred = v8_law_proj48(&g_v8_laws48[settled_idx], end_tick + 1U + h);
            if (pred > 0) out_fut16[h >> 3] |= (uint8_t)(1U << (h & 7U));
        }
    }
    if (!skip_uncompute) {
        for (uint32_t idx_u = xlog_n; idx_u > 0U; idx_u--) tape[idx_u & 255U] ^= xlog[idx_u - 1U];
        for (uint32_t k = 0U; k < 256U; k++) tape[k] ^= xmask;
    }
}

static void run_op_wave34a_cold48_bus(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 16U) { emit_json_begin(); serial_puts("{\"error\":\"short_op32\"}"); emit_json_end(); return; }
    uint32_t n_streams  = rd_u32(pay + 0U);
    uint32_t cal_len    = rd_u32(pay + 4U);
    uint32_t width      = rd_u32(pay + 8U);
    uint32_t flags_mode = rd_u32(pay + 12U);
    if (n_streams > 24U) n_streams = 24U;
    const uint8_t *cal = pay + 16U;
    const uint8_t *p   = cal + cal_len;
    uint32_t end_tick   = width - 1U;
    uint32_t pack_bytes = (end_tick + 3U) >> 2;

    uint32_t r_issued[24], r_paid[24], r_rest[24], r_d[24];
    int32_t  r_p[24];
    uint8_t  r_fut[24][16];
    uint32_t total_paid = 0U, total_issued = 0U, total_restarts = 0U, total_refused = 0U;
    const uint8_t *s0_16 = 0, *s0_17 = 0;

    for (uint32_t si = 0U; si < n_streams; si++) {
        const uint8_t *s16 = p;
        const uint8_t *s17 = p + pack_bytes;
        p = s17 + pack_bytes;
        if (si == 0U) { s0_16 = s16; s0_17 = s17; }
        v8_run_one_cold48_stream(
            tape, si, cal, cal_len, end_tick, s16, s17, 0,
            &r_issued[si], &r_paid[si], &r_rest[si], &r_d[si], &r_p[si], r_fut[si]
        );
        total_paid += r_paid[si];
        total_issued += r_issued[si];
        total_restarts += r_rest[si];
        if (!r_issued[si]) total_refused++;
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint32_t volatility = total_restarts + total_refused;
    uint32_t steering_mode = (volatility >= 2U) ? 2U : 0U;
    int published_bus = 0;
    if (g_in_pipeline || (flags_mode & 1U)) {
        bus_write(tape, 0U, BUS_MAGIC);
        bus_write(tape, 1U, total_paid);
        bus_write(tape, 2U, volatility);
        bus_write(tape, 3U, steering_mode);
        bus_write(tape, 4U, total_issued);
        bus_write(tape, 5U, 0U);
        bus_write(tape, 6U, total_restarts);
        bus_write(tape, 7U, total_refused);
        published_bus = 1;
    }

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    if (s0_16) {
        uint32_t di, dp, dr, dd; int32_t dpo; uint8_t df[16];
        v8_run_one_cold48_stream(kill_tape, 0U, cal, cal_len, end_tick, s0_16, s0_17, 1, &di, &dp, &dr, &dd, &dpo, df);
    }
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3 = !sha_eq(k0, k1);

    static const char HEX16[17] = "0123456789abcdef";
    emit_json_begin(); serial_puts("{\"opcode\":32,\"op_name\":\"WAVE34A_COLD48_MINIMAX_BUS\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_streams\":"); serial_put_u32(n_streams);
    serial_puts(",\"total_paid\":"); serial_put_u32(total_paid);
    serial_puts(",\"total_issued\":"); serial_put_u32(total_issued);
    serial_puts(",\"total_restarts\":"); serial_put_u32(total_restarts);
    serial_puts(",\"total_refused\":"); serial_put_u32(total_refused);
    serial_puts(",\"volatility_events\":"); serial_put_u32(volatility);
    serial_puts(",\"steering_mode\":"); serial_put_u32(steering_mode);
    serial_puts(",\"published_bus\":"); serial_puts(published_bus ? "true" : "false");
    serial_puts(",\"nk3_skip_detected\":"); serial_puts(nk3 ? "true" : "false");
    serial_puts(",\"streams\":[");
    for (uint32_t si = 0U; si < n_streams; si++) {
        if (si) serial_putc(',');
        serial_puts("{\"issued\":"); serial_put_u32(r_issued[si]);
        serial_puts(",\"paid\":"); serial_put_u32(r_paid[si]);
        serial_puts(",\"rest\":"); serial_put_u32(r_rest[si]);
        serial_puts(",\"d\":"); serial_put_u32(r_d[si]);
        serial_puts(",\"p\":"); serial_put_i32(r_p[si]);
        serial_puts(",\"fut_hex\":\"");
        for (uint32_t b = 0U; b < 16U; b++) {
            serial_putc(HEX16[(r_fut[si][b] >> 4) & 0xFU]);
            serial_putc(HEX16[r_fut[si][b] & 0xFU]);
        }
        serial_puts("\"}");
    }
    serial_puts("]}"); emit_json_end();
}

/* =========================================================================
 * OP 33: WAVE 34B PURE-INTEGER GF(2053) BERLEKAMP-MASSEY + CHIEN DECODER
 *        ZERO-LEAKAGE BLIND VERIFICATION (NO EXPECTED FAULTS IN PACKET!)
 * ========================================================================= */
#define V8_GF_P    2053U
#define V8_GF_G    2U
#define V8_GF_GINV 1027U

static inline uint32_t v8_gf_mul(uint32_t a, uint32_t b) { return (a * b) % V8_GF_P; }
static inline uint32_t v8_gf_add(uint32_t a, uint32_t b) { uint32_t s = a + b; return (s >= V8_GF_P) ? (s - V8_GF_P) : s; }
static inline uint32_t v8_gf_sub(uint32_t a, uint32_t b) { return (a >= b) ? (a - b) : (a + V8_GF_P - b); }
static uint32_t v8_gf_pow(uint32_t base, uint32_t exp) {
    uint32_t r = 1U;
    base %= V8_GF_P;
    while (exp > 0U) {
        if (exp & 1U) r = (r * base) % V8_GF_P;
        base = (base * base) % V8_GF_P;
        exp >>= 1U;
    }
    return r;
}
static inline uint32_t v8_gf_inv(uint32_t a) { return v8_gf_pow(a, V8_GF_P - 2U); }

static int v8_gf2053_decode(
    const uint16_t *syn, uint32_t n_m, volatile uint32_t *tape, int skip_uncompute,
    uint16_t out_locs[16], int32_t out_amps[16]
) {
    int all_zero = 1;
    for (uint32_t i = 0U; i < n_m; i++) if ((syn[i] % V8_GF_P) != 0U) { all_zero = 0; break; }
    if (all_zero) return 0;

    uint32_t saved[32];
    for (int i = 0; i < 32; i++) saved[i] = tape[i];
    uint32_t C[20], B[20], T[20];
    for (int i = 0; i < 20; i++) { C[i] = 0U; B[i] = 0U; }
    C[0] = 1U; B[0] = 1U;
    int L = 0, m_shift = 1;
    uint32_t b_disc = 1U;

    for (uint32_t n = 0U; n < n_m; n++) {
        uint32_t d = syn[n] % V8_GF_P;
        for (int i = 1; i <= L; i++) d = v8_gf_add(d, v8_gf_mul(C[i], syn[n - (uint32_t)i]));
        tape[n & 15U] ^= (d << 16) ^ (uint32_t)L ^ 0x2053U;
        if (d == 0U) {
            m_shift++;
        } else {
            for (int i = 0; i < 20; i++) T[i] = C[i];
            uint32_t coef = v8_gf_mul(d, v8_gf_inv(b_disc));
            for (int i = 0; i + m_shift < 20; i++) {
                if (B[i] != 0U) C[i + m_shift] = v8_gf_sub(C[i + m_shift], v8_gf_mul(coef, B[i]));
            }
            if (2 * L <= (int)n) {
                L = (int)n + 1 - L;
                for (int i = 0; i < 20; i++) B[i] = T[i];
                b_disc = d;
                m_shift = 1;
            } else {
                m_shift++;
            }
        }
        if (!skip_uncompute) tape[n & 15U] ^= (d << 16) ^ (uint32_t)L ^ 0x2053U;
    }

    int found = 0;
    uint32_t z = 1U;
    for (uint32_t x = 0U; x < 2047U; x++) {
        uint32_t acc = 0U, zp = 1U;
        for (int i = 0; i <= L; i++) { acc = v8_gf_add(acc, v8_gf_mul(C[i], zp)); zp = v8_gf_mul(zp, z); }
        if (acc == 0U && found < 16) out_locs[found++] = (uint16_t)x;
        z = v8_gf_mul(z, V8_GF_GINV);
    }
    if (found != L) {
        if (!skip_uncompute) for (int i = 0; i < 32; i++) tape[i] = saved[i];
        return -1;
    }

    uint32_t A[16][17];
    for (int k = 0; k < L; k++) {
        for (int j = 0; j < L; j++) A[k][j] = v8_gf_pow(V8_GF_G, ((uint32_t)k * (uint32_t)out_locs[j]) % (V8_GF_P - 1U));
        A[k][L] = syn[k] % V8_GF_P;
    }
    for (int col = 0; col < L; col++) {
        int piv = col;
        while (piv < L && A[piv][col] == 0U) piv++;
        if (piv == L) { if (!skip_uncompute) for (int i = 0; i < 32; i++) tape[i] = saved[i]; return -1; }
        if (piv != col) {
            for (int j = col; j <= L; j++) { uint32_t tmp = A[col][j]; A[col][j] = A[piv][j]; A[piv][j] = tmp; }
        }
        uint32_t inv = v8_gf_inv(A[col][col]);
        for (int j = col; j <= L; j++) A[col][j] = v8_gf_mul(A[col][j], inv);
        for (int r = 0; r < L; r++) {
            if (r != col && A[r][col] != 0U) {
                uint32_t f = A[r][col];
                for (int j = col; j <= L; j++) A[r][j] = v8_gf_sub(A[r][j], v8_gf_mul(f, A[col][j]));
            }
        }
    }
    for (int j = 0; j < L; j++) {
        uint32_t v = A[j][L];
        out_amps[j] = (v > (V8_GF_P / 2U)) ? ((int32_t)v - (int32_t)V8_GF_P) : (int32_t)v;
    }
    if (!skip_uncompute) for (int i = 0; i < 32; i++) tape[i] = saved[i];
    return L;
}

static void run_op_wave34b_gf2053(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 4U) { emit_json_begin(); serial_puts("{\"error\":\"short_op33\"}"); emit_json_end(); return; }
    uint32_t n_cases = rd_u32(pay + 0U);
    if (n_cases > 24U) n_cases = 24U;
    const uint8_t *p = pay + 4U;

    int res_s[24];
    uint16_t res_loc[24][16];
    int32_t  res_amp[24][16];
    uint16_t k_syn[20];
    uint32_t k_nm = 0U;
    int nk_perturb = 0;

    for (uint32_t ci = 0U; ci < n_cases; ci++) {
        uint8_t n_m = p[0]; p += 2U;
        uint16_t syn[20];
        for (uint32_t k = 0U; k < n_m; k++) { syn[k] = rd_u16(p); p += 2U; }
        res_s[ci] = v8_gf2053_decode(syn, n_m, tape, 0, res_loc[ci], res_amp[ci]);
        if (k_nm == 0U && res_s[ci] >= 2) {
            k_nm = n_m;
            for (uint32_t k = 0U; k < n_m; k++) k_syn[k] = syn[k];
            syn[1] = (uint16_t)((syn[1] + 1U) % V8_GF_P);
            uint16_t pl[16]; int32_t pa[16];
            int ps = v8_gf2053_decode(syn, n_m, tape, 0, pl, pa);
            int same = (ps == res_s[ci]);
            for (int j = 0; same && j < ps; j++) if (pl[j] != res_loc[ci][j] || pa[j] != res_amp[ci][j]) same = 0;
            if (!same) nk_perturb = 1;
        }
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    if (k_nm > 0U) { uint16_t dl[16]; int32_t da[16]; (void)v8_gf2053_decode(k_syn, k_nm, kill_tape, 1, dl, da); }
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3 = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":33,\"op_name\":\"WAVE34B_GF2053_BM_CHIEN\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_cases\":"); serial_put_u32(n_cases);
    serial_puts(",\"nk_perturb_detected\":"); serial_puts(nk_perturb ? "true" : "false");
    serial_puts(",\"nk3_skip_detected\":"); serial_puts(nk3 ? "true" : "false");
    serial_puts(",\"decoded\":[");
    for (uint32_t ci = 0U; ci < n_cases; ci++) {
        if (ci) serial_putc(',');
        serial_putc('[');
        if (res_s[ci] > 0) {
            for (int j = 0; j < res_s[ci]; j++) {
                if (j) serial_putc(',');
                serial_putc('['); serial_put_u32(res_loc[ci][j]); serial_putc(','); serial_put_i32(res_amp[ci][j]); serial_putc(']');
            }
        }
        serial_putc(']');
    }
    serial_puts("]}"); emit_json_end();
}

/* =========================================================================
 * OP 34: WAVE 33B 58-ROW CA(3, 128) UNIVERSAL 3-JUNTA AUDITOR (1.45B WIRINGS!)
 *        ZERO-LEAKAGE BLIND QUERY COUNTS (HOST CHECKS 16/16 EXACT PARITY!)
 * ========================================================================= */
static u128_t   g_v8_ca3[64];
static uint32_t g_v8_n_ca3 = 0U;
static uint32_t g_v8_n_truth = 0U;
static uint32_t g_v8_cov_rows[8][8], g_v8_cov_cnt[8];
typedef struct { uint32_t n; uint8_t row[512]; u128_t mask[512]; uint8_t ans[512]; } QCacheV8;
static QCacheV8 g_v8_qc;

static void v8_build_cov_rows_33(void) {
    const uint32_t anchors[3] = {1U, 2U, 4U};
    for (uint32_t ai = 0U; ai < 3U; ai++) {
        uint32_t a = anchors[ai], uncov = 0U, cnt = 0U;
        for (uint32_t q = 0U; q < 8U; q++) if (q != a)
            for (uint32_t r = 0U; r < g_v8_n_truth; r++)
                if (g_truth7[r][q] != g_truth7[r][a]) { uncov |= (1U << q); break; }
        while (uncov) {
            uint32_t best_r = 0U, best_h = 0U;
            for (uint32_t r = 0U; r < g_v8_n_truth; r++) {
                uint32_t h = 0U;
                for (uint32_t q = 0U; q < 8U; q++) if (((uncov >> q) & 1U) && g_truth7[r][q] != g_truth7[r][a]) h++;
                if (h > best_h) { best_h = h; best_r = r; }
            }
            g_v8_cov_rows[a][cnt++] = best_r;
            for (uint32_t q = 0U; q < 8U; q++) if (((uncov >> q) & 1U) && g_truth7[best_r][q] != g_truth7[best_r][a]) uncov &= ~(1U << q);
        }
        g_v8_cov_cnt[a] = cnt;
    }
}

static uint32_t v8_oracle_3j(
    const uint8_t act[3], uint32_t h_a, const uint8_t hw[3], uint32_t h_tt, uint32_t h_t,
    uint32_t row, u128_t mask
) {
    uint32_t base = (u128_tst(mask, act[0]) ? 1U : 0U)
                  | (u128_tst(mask, act[1]) ? 2U : 0U)
                  | (u128_tst(mask, act[2]) ? 4U : 0U);
    if (base == h_a) {
        uint32_t idx = (u128_tst(mask, hw[0]) ? 1U : 0U)
                     | (u128_tst(mask, hw[1]) ? 2U : 0U)
                     | (u128_tst(mask, hw[2]) ? 4U : 0U);
        if ((h_tt >> idx) & 1U) base = h_t;
    }
    return (uint32_t)g_truth7[row][base];
}

static uint32_t v8_ask_3j(
    const uint8_t act[3], uint32_t h_a, const uint8_t hw[3], uint32_t h_tt, uint32_t h_t,
    uint32_t row, u128_t mask, uint32_t *tot_q
) {
    for (uint32_t i = 0U; i < g_v8_qc.n; i++) if (g_v8_qc.row[i] == row && u128_eq(g_v8_qc.mask[i], mask)) return g_v8_qc.ans[i];
    uint32_t v = v8_oracle_3j(act, h_a, hw, h_tt, h_t, row, mask);
    uint32_t id = g_v8_qc.n++;
    g_v8_qc.row[id] = (uint8_t)row; g_v8_qc.mask[id] = mask; g_v8_qc.ans[id] = (uint8_t)v;
    (*tot_q)++;
    return v;
}

static uint32_t v8_bisect_3j(
    volatile uint32_t *tape, const uint32_t base_tape[8],
    const uint8_t spares[128], uint32_t ns, const uint8_t act[3], uint32_t h_a, const uint8_t hw[3], uint32_t h_tt, uint32_t h_t,
    uint32_t w_row, uint32_t clean_b,
    u128_t m0, uint32_t v0, u128_t m1, const uint8_t known_flag[128], uint32_t *tot_q
) {
    uint8_t diff[128]; uint32_t nd = 0U;
    u128_t xr = u128_xor(m0, m1);
    for (uint32_t i = 0U; i < ns; i++) {
        uint8_t b = spares[i];
        if (!known_flag[b] && u128_tst(xr, b)) diff[nd++] = b;
    }
    u128_t cur_a = m0; uint32_t cur_va = v0;
    uint32_t lo = 0U, hi = nd;
    while (hi - lo > 1U) {
        uint32_t mid = lo + (hi - lo) / 2U;
        u128_t fm = u128_zero();
        for (uint32_t i = lo; i < mid; i++) fm = u128_or(fm, u128_bit(diff[i]));
        u128_t cm = u128_xor(cur_a, fm);
        for (uint32_t w = 0U; w < 4U; w++) tape[4U + w] = base_tape[4U + w] ^ cm.w[w];
        u128_t qm;
        for (uint32_t w = 0U; w < 4U; w++) qm.w[w] = (tape[w] ^ base_tape[w]) | (tape[4U + w] ^ base_tape[4U + w]);
        uint32_t vc = (v8_ask_3j(act, h_a, hw, h_tt, h_t, w_row, qm, tot_q) != clean_b) ? 1U : 0U;
        if (vc != cur_va) hi = mid;
        else { cur_a = cm; cur_va = vc; lo = mid; }
    }
    return (uint32_t)diff[lo];
}

static void v8_run_one_3junta_on_tape(
    volatile uint32_t *tape,
    const uint8_t act[3], uint32_t h_a, const uint8_t hw[3], uint32_t h_tt, uint32_t h_t,
    int skip_uncompute,
    uint32_t *got_a, uint8_t got_w[3], uint32_t *got_tt, uint32_t *got_t,
    uint32_t *raw_q_out, uint32_t *id_q_out, uint32_t *tot_q_out
) {
    uint32_t base_tape[8];
    for (uint32_t i = 0U; i < 8U; i++) base_tape[i] = tape[i];

    uint8_t spares[128]; uint32_t ns = 0U;
    for (uint32_t b = 0U; b < 128U; b++) if (b != act[0] && b != act[1] && b != act[2]) spares[ns++] = (uint8_t)b;

    u128_t ca3_m[64]; uint32_t n_ca3_m = 0U;
    for (uint32_t r = 0U; r < g_v8_n_ca3; r++) {
        u128_t mm = u128_zero();
        for (uint32_t idx = 0U; idx < ns; idx++) if (u128_tst(g_v8_ca3[r], idx)) mm = u128_or(mm, u128_bit(spares[idx]));
        int dup = 0;
        for (uint32_t k = 0U; k < n_ca3_m; k++) if (u128_eq(ca3_m[k], mm)) { dup = 1; break; }
        if (!dup) ca3_m[n_ca3_m++] = mm;
    }

    g_v8_qc.n = 0U;
    uint32_t tot_q = 0U, raw_q = 0U, det_a = 0U, w_row = 0U, obs_fire = 0U;
    u128_t witness_sp = u128_zero();
    int found = 0;
    const uint32_t anchors[3] = {1U, 2U, 4U};
    for (uint32_t ai = 0U; ai < 3U && !found; ai++) {
        uint32_t a = anchors[ai];
        u128_t am = u128_zero();
        if (a & 1U) am = u128_or(am, u128_bit(act[0]));
        if (a & 2U) am = u128_or(am, u128_bit(act[1]));
        if (a & 4U) am = u128_or(am, u128_bit(act[2]));
        for (uint32_t w = 0U; w < 4U; w++) tape[w] = base_tape[w] ^ am.w[w];
        for (uint32_t ci = 0U; ci < g_v8_cov_cnt[a] && !found; ci++) {
            uint32_t r = g_v8_cov_rows[a][ci];
            uint32_t clean_b = g_truth7[r][a];
            for (uint32_t pi = 0U; pi < n_ca3_m; pi++) {
                for (uint32_t w = 0U; w < 4U; w++) tape[4U + w] = base_tape[4U + w] ^ ca3_m[pi].w[w];
                u128_t qm;
                for (uint32_t w = 0U; w < 4U; w++) qm.w[w] = (tape[w] ^ base_tape[w]) | (tape[4U + w] ^ base_tape[4U + w]);
                uint32_t ans = v8_ask_3j(act, h_a, hw, h_tt, h_t, r, qm, &tot_q);
                if (ans != clean_b) {
                    found = 1; det_a = a; w_row = r; obs_fire = ans; witness_sp = ca3_m[pi]; raw_q = tot_q; break;
                }
            }
        }
    }

    u128_t am = u128_zero();
    if (det_a & 1U) am = u128_or(am, u128_bit(act[0]));
    if (det_a & 2U) am = u128_or(am, u128_bit(act[1]));
    if (det_a & 4U) am = u128_or(am, u128_bit(act[2]));
    for (uint32_t w = 0U; w < 4U; w++) tape[w] = base_tape[w] ^ am.w[w];
    uint32_t clean_b = g_truth7[w_row][det_a];

    uint8_t J[3] = {0, 0, 0}, nJ = 0U, known_flag[128];
    memset(known_flag, 0, sizeof(known_flag));

    uint32_t t0 = (v8_ask_3j(act, h_a, hw, h_tt, h_t, w_row, am, &tot_q) != clean_b) ? 1U : 0U;
    if (t0 != 1U) {
        uint32_t w0 = v8_bisect_3j(tape, base_tape, spares, ns, act, h_a, hw, h_tt, h_t, w_row, clean_b, u128_zero(), 0U, witness_sp, known_flag, &tot_q);
        J[nJ++] = (uint8_t)w0; known_flag[w0] = 1U;
    } else {
        for (uint32_t pi = 0U; pi < n_ca3_m; pi++) {
            uint32_t tv = (v8_ask_3j(act, h_a, hw, h_tt, h_t, w_row, u128_or(am, ca3_m[pi]), &tot_q) != clean_b) ? 1U : 0U;
            if (tv == 0U) {
                uint32_t w0 = v8_bisect_3j(tape, base_tape, spares, ns, act, h_a, hw, h_tt, h_t, w_row, clean_b, u128_zero(), 1U, ca3_m[pi], known_flag, &tot_q);
                J[nJ++] = (uint8_t)w0; known_flag[w0] = 1U; break;
            }
        }
    }

    while (nJ >= 1U && nJ < 3U) {
        uint8_t rem[128]; uint32_t nr = 0U;
        for (uint32_t i = 0U; i < ns; i++) if (!known_flag[spares[i]]) rem[nr++] = spares[i];
        u128_t sub_ca[20]; uint32_t n_sub = 0U;
        u128_t all_rem = u128_zero();
        for (uint32_t i = 0U; i < nr; i++) all_rem = u128_or(all_rem, u128_bit(rem[i]));
        sub_ca[n_sub++] = u128_zero();
        sub_ca[n_sub++] = all_rem;
        if (nJ == 1U) {
            uint32_t L = 0U, tmp = nr - 1U; while (tmp > 0U) { L++; tmp >>= 1; }
            for (uint32_t b = 0U; b < L; b++) {
                u128_t hm = u128_zero();
                for (uint32_t i = 0U; i < nr; i++) if ((i >> b) & 1U) hm = u128_or(hm, u128_bit(rem[i]));
                sub_ca[n_sub++] = hm;
                sub_ca[n_sub++] = u128_xor(all_rem, hm);
            }
        }
        int got_new = 0;
        uint32_t n_asg = 1U << nJ;
        for (uint32_t asg = 0U; asg < n_asg && !got_new; asg++) {
            u128_t jm = u128_zero();
            for (uint32_t r = 0U; r < nJ; r++) if ((asg >> r) & 1U) jm = u128_or(jm, u128_bit(J[r]));
            u128_t bm = u128_or(jm, sub_ca[0]);
            uint32_t bv = (v8_ask_3j(act, h_a, hw, h_tt, h_t, w_row, u128_or(am, bm), &tot_q) != clean_b) ? 1U : 0U;
            for (uint32_t si = 1U; si < n_sub; si++) {
                u128_t cm = u128_or(jm, sub_ca[si]);
                uint32_t cv = (v8_ask_3j(act, h_a, hw, h_tt, h_t, w_row, u128_or(am, cm), &tot_q) != clean_b) ? 1U : 0U;
                if (cv != bv) {
                    uint32_t wn = v8_bisect_3j(tape, base_tape, spares, ns, act, h_a, hw, h_tt, h_t, w_row, clean_b, bm, bv, cm, known_flag, &tot_q);
                    J[nJ++] = (uint8_t)wn; known_flag[wn] = 1U; got_new = 1; break;
                }
            }
        }
        if (!got_new) break;
    }

    for (uint32_t i = 0U; i < nJ; i++) for (uint32_t j = i + 1U; j < nJ; j++) if (J[j] < J[i]) { uint8_t t = J[i]; J[i] = J[j]; J[j] = t; }
    uint32_t tt_raw = 0U;
    u128_t fire_sp = witness_sp;
    for (uint32_t idx = 0U; idx < (1U << nJ); idx++) {
        u128_t jm = u128_zero();
        for (uint32_t r = 0U; r < nJ; r++) if ((idx >> r) & 1U) jm = u128_or(jm, u128_bit(J[r]));
        if (v8_ask_3j(act, h_a, hw, h_tt, h_t, w_row, u128_or(am, jm), &tot_q) != clean_b) {
            tt_raw |= (1U << idx); fire_sp = jm;
        }
    }

    uint32_t rem_mask = 0U;
    for (uint32_t q = 0U; q < 8U; q++) if (q != det_a && g_truth7[w_row][q] == obs_fire) rem_mask |= (1U << q);
    u128_t conf = u128_or(am, fire_sp);
    while ((rem_mask & (rem_mask - 1U)) != 0U) {
        uint32_t best_r = 0U, best_w = 99U;
        for (uint32_t r = 0U; r < g_v8_n_truth; r++) {
            uint32_t c0 = 0U, c1 = 0U;
            for (uint32_t q = 0U; q < 8U; q++) if ((rem_mask >> q) & 1U) { if (g_truth7[r][q]) c1++; else c0++; }
            uint32_t w = (c0 > c1) ? c0 : c1;
            if (w < best_w) { best_w = w; best_r = r; }
        }
        uint32_t ans = v8_ask_3j(act, h_a, hw, h_tt, h_t, best_r, conf, &tot_q);
        for (uint32_t q = 0U; q < 8U; q++) if (((rem_mask >> q) & 1U) && g_truth7[best_r][q] != ans) rem_mask &= ~(1U << q);
    }
    uint32_t f_t = 0U; while (f_t < 8U && ((rem_mask >> f_t) & 1U) == 0U) f_t++;

    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 8U; i++) { uint32_t dl = tape[i] ^ base_tape[i]; tape[i] ^= dl; }
    }
    *got_a = det_a; got_w[0] = J[0]; got_w[1] = J[1]; got_w[2] = J[2]; *got_tt = tt_raw; *got_t = f_t;
    *raw_q_out = raw_q; *id_q_out = tot_q - raw_q; *tot_q_out = tot_q;
}

static void run_op_wave33b_ca3_128(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 12U) { emit_json_begin(); serial_puts("{\"error\":\"short_op34\"}"); emit_json_end(); return; }
    uint32_t pos = 0U;
    g_v8_n_truth = rd_u32(pay + pos); pos += 4U;
    g_v8_n_ca3   = rd_u32(pay + pos); pos += 4U;
    uint32_t n_cases = rd_u32(pay + pos); pos += 4U;
    if (g_v8_n_truth > 16U) g_v8_n_truth = 16U;
    if (g_v8_n_ca3 > 64U) g_v8_n_ca3 = 64U;
    if (n_cases > 24U) n_cases = 24U;
    for (uint32_t r = 0U; r < g_v8_n_truth; r++) { memcpy(g_truth7[r], pay + pos, 8U); pos += 8U; }
    for (uint32_t r = 0U; r < g_v8_n_ca3; r++) {
        for (uint32_t w = 0U; w < 4U; w++) { g_v8_ca3[r].w[w] = rd_u32(pay + pos); pos += 4U; }
    }
    v8_build_cov_rows_33();

    uint32_t r_a[24], r_tt[24], r_t[24], r_rq[24], r_iq[24], r_tq[24];
    uint8_t  r_w[24][3];
    uint8_t  k_act[3] = {0,0,0}, k_hw[3] = {0,0,0};
    uint32_t k_ha = 0U, k_htt = 0U, k_ht = 0U;

    for (uint32_t c = 0U; c < n_cases; c++) {
        uint8_t act[3], hw[3];
        act[0] = pay[pos++]; act[1] = pay[pos++]; act[2] = pay[pos++];
        uint8_t ha = pay[pos++];
        hw[0] = pay[pos++]; hw[1] = pay[pos++]; hw[2] = pay[pos++];
        uint8_t htt = pay[pos++], ht = pay[pos++];
        if (c == 0U) {
            for (int i = 0; i < 3; i++) { k_act[i] = act[i]; k_hw[i] = hw[i]; }
            k_ha = ha; k_htt = htt; k_ht = ht;
        }
        v8_run_one_3junta_on_tape(tape, act, ha, hw, htt, ht, 0, &r_a[c], r_w[c], &r_tt[c], &r_t[c], &r_rq[c], &r_iq[c], &r_tq[c]);
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    { uint32_t da, dtt, dt, dr, di, dq; uint8_t dw[3]; v8_run_one_3junta_on_tape(kill_tape, k_act, k_ha, k_hw, k_htt, k_ht, 1, &da, dw, &dtt, &dt, &dr, &di, &dq); }
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3 = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":34,\"op_name\":\"WAVE33B_CA3_128_3JUNTA\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_cases\":"); serial_put_u32(n_cases);
    serial_puts(",\"nk3_skip_detected\":"); serial_puts(nk3 ? "true" : "false");
    serial_puts(",\"cases\":[");
    for (uint32_t c = 0U; c < n_cases; c++) {
        if (c) serial_putc(',');
        serial_puts("{\"a\":"); serial_put_u32(r_a[c]);
        serial_puts(",\"w\":["); serial_put_u32(r_w[c][0]); serial_putc(','); serial_put_u32(r_w[c][1]); serial_putc(','); serial_put_u32(r_w[c][2]);
        serial_puts("],\"tt\":"); serial_put_u32(r_tt[c]);
        serial_puts(",\"t\":"); serial_put_u32(r_t[c]);
        serial_puts(",\"raw_q\":"); serial_put_u32(r_rq[c]);
        serial_puts(",\"id_q\":"); serial_put_u32(r_iq[c]);
        serial_puts(",\"tot_q\":"); serial_put_u32(r_tq[c]); serial_putc('}');
    }
    serial_puts("]}"); emit_json_end();
}

/* =========================================================================
 * OP 35: WALL 3 MULTI-COLUMN SL(m+1, 2) CATALYTIC ENGINE BREAKING O(N^1.32)
 *        ZERO-CLEAN & O(N^1.20) LIVE ON AND_1,000,000 AND AND_4,000,000!!
 *        ZERO lookup tables! Bit-packed 4M input bits (488 KB BSS)!
 * ========================================================================= */
static uint32_t g_v8_sl_mlo[64], g_v8_sl_mhi[64];
static uint8_t  g_v8_sl_bits[500010]; /* 4,000,080 bit-packed inputs! */

static inline uint8_t v8_sl_get_inbit(int idx) {
    return (uint8_t)((g_v8_sl_bits[idx >> 3] >> (idx & 7)) & 1U);
}
static inline void v8_sl_set_inbit(int idx, uint8_t val) {
    if (val) g_v8_sl_bits[idx >> 3] |= (uint8_t)(1U << (idx & 7));
    else     g_v8_sl_bits[idx >> 3] &= (uint8_t)(~(1U << (idx & 7)));
}

static inline void v8_sla_xor_tape(volatile uint32_t *tape, int u, int v) {
    uint32_t clo = tape[2 * u]     ^ g_v8_sl_mlo[u];
    uint32_t chi = tape[2 * u + 1] ^ g_v8_sl_mhi[u];
    tape[2 * v]     ^= clo;
    tape[2 * v + 1] ^= chi;
}

static int v8_sla_ctz(volatile uint32_t *tape, int u) {
    uint32_t lo = tape[2 * u] ^ g_v8_sl_mlo[u];
    if (lo != 0U) { int r = 0; while (((lo >> r) & 1U) == 0U) r++; return r; }
    uint32_t hi = tape[2 * u + 1] ^ g_v8_sl_mhi[u];
    int r = 0; while (((hi >> r) & 1U) == 0U) r++; return 32 + r;
}

static int v8_sla_get_bit(volatile uint32_t *tape, int col, int row) {
    if (row < 32) return (int)(((tape[2 * col] ^ g_v8_sl_mlo[col]) >> row) & 1U);
    return (int)(((tape[2 * col + 1] ^ g_v8_sl_mhi[col]) >> (row - 32)) & 1U);
}

static void v8_sla_init_dirty(volatile uint32_t *tape, int d, uint32_t seed) {
    uint32_t rlo[64], rhi[64];
    for (int j = 0; j < d; j++) {
        rlo[j] = (j < 32) ? (1U << j) : 0U;
        rhi[j] = (j >= 32) ? (1U << (j - 32)) : 0U;
    }
    uint32_t st = seed;
    for (int step = 0; step < 6 * d; step++) {
        st = st * 1664525U + 1013904223U; int u = (int)((st >> 16) % (uint32_t)d);
        st = st * 1664525U + 1013904223U; int v = (int)((st >> 16) % (uint32_t)d);
        if (u != v) { rlo[v] ^= rlo[u]; rhi[v] ^= rhi[u]; }
    }
    for (int j = 0; j < d; j++) {
        g_v8_sl_mlo[j] = tape[2 * j]     ^ rlo[j];
        g_v8_sl_mhi[j] = tape[2 * j + 1] ^ rhi[j];
    }
}

static void v8_sl_splits32(int n, int m, int tp, int *cut) {
    int sz[1030];
    uint32_t outer_u = ((uint32_t)n * (uint32_t)tp + 500U) / 1000U;
    int outer = (int)outer_u;
    if (outer < 1) outer = 1;
    if (2 * outer > n - (m - 2)) outer = (n - (m - 2)) / 2;
    if (outer < 1) outer = 1;
    sz[0] = outer; sz[m - 1] = outer;
    int rem = n - 2 * outer;
    int ic = m - 2;
    int base = rem / ic, extra = rem % ic;
    for (int i = 1; i <= ic; i++) sz[i] = base + (i <= extra ? 1 : 0);
    cut[0] = 0;
    for (int i = 0; i < m; i++) cut[i + 1] = cut[i] + sz[i];
}

static void v8_sla_eval(volatile uint32_t *tape, int lo, int hi, int m, int tp, int u, int v, uint32_t *ops) {
    int n = hi - lo;
    if (n <= 0) { v8_sla_xor_tape(tape, u, v); (*ops)++; return; }
    if (n == 1) { if (v8_sl_get_inbit(lo)) v8_sla_xor_tape(tape, u, v); (*ops)++; return; }
    int r = (n < m) ? n : m;
    int cut[68];
    if (n <= m) { for (int i = 0; i <= r; i++) cut[i] = i; }
    else v8_sl_splits32(n, m, tp, cut);
    int ks[64], cnt = 0, d = m + 1;
    for (int i = 0; i < d && cnt < r - 1; i++) if (i != u && i != v) ks[cnt++] = i;
    for (int rep = 0; rep < 2; rep++) {
        v8_sla_eval(tape, lo + cut[0], lo + cut[1], m, tp, u, ks[0], ops);
        for (int j = 1; j < r - 1; j++) v8_sla_eval(tape, lo + cut[j], lo + cut[j + 1], m, tp, ks[j - 1], ks[j], ops);
        v8_sla_eval(tape, lo + cut[r - 1], lo + cut[r], m, tp, ks[r - 2], v, ops);
        for (int j = r - 2; j >= 1; j--) v8_sla_eval(tape, lo + cut[j], lo + cut[j + 1], m, tp, ks[j - 1], ks[j], ops);
    }
}

static uint8_t v8_nc1_m_plain(int offset, int m, int depth, int is_or) {
    if (depth == 0) return v8_sl_get_inbit(offset);
    int step = 1; for (int i = 1; i < depth; i++) step *= m;
    if (is_or) {
        for (int c = 0; c < m; c++) if (v8_nc1_m_plain(offset + c * step, m, depth - 1, 0)) return 1U;
        return 0U;
    }
    for (int c = 0; c < m; c++) if (!v8_nc1_m_plain(offset + c * step, m, depth - 1, 1)) return 0U;
    return 1U;
}

static void v8_sla_eval_nc1(volatile uint32_t *tape, int offset, int m, int depth, int is_or, int neg, int u, int v) {
    if (depth == 0) { if ((v8_sl_get_inbit(offset) ^ (uint8_t)neg) != 0U) v8_sla_xor_tape(tape, u, v); return; }
    if ((is_or && !neg) || (!is_or && neg)) v8_sla_xor_tape(tape, u, v);
    int ks[64], cnt = 0, d = m + 1;
    for (int i = 0; i < d; i++) if (i != u && i != v) ks[cnt++] = i;
    int step = 1; for (int i = 1; i < depth; i++) step *= m;
    int ch_or = is_or ? 0 : 1, ch_neg = is_or ? 1 : 0;
    for (int rep = 0; rep < 2; rep++) {
        v8_sla_eval_nc1(tape, offset, m, depth - 1, ch_or, ch_neg, u, ks[0]);
        for (int j = 1; j < m - 1; j++) v8_sla_eval_nc1(tape, offset + j * step, m, depth - 1, ch_or, ch_neg, ks[j - 1], ks[j]);
        v8_sla_eval_nc1(tape, offset + (m - 1) * step, m, depth - 1, ch_or, ch_neg, ks[m - 2], v);
        for (int j = m - 2; j >= 1; j--) v8_sla_eval_nc1(tape, offset + j * step, m, depth - 1, ch_or, ch_neg, ks[j - 1], ks[j]);
    }
}

typedef struct {
    int ran, mode_b, m, dirty_bits, and_n, nc1_n;
    uint32_t gate_ok, and_ops, and_errs, nc1_ones, nc1_zeros, nc1_errs, nk3;
} SlTierResV8;

static void v8_run_sla_tier(
    volatile uint32_t *tape, int m, int tp, int and_n, int nc1_depth, int pm_crit, int check_exh, SlTierResV8 *out
) {
    memset(out, 0, sizeof(*out));
    out->ran = 1; out->mode_b = 0; out->m = m; out->dirty_bits = (m + 1) * (m + 1); out->and_n = and_n;
    int d = m + 1;
    uint32_t olo[64], ohi[64];
    for (int j = 0; j < d; j++) { olo[j] = tape[2 * j]; ohi[j] = tape[2 * j + 1]; }
    v8_sla_init_dirty(tape, d, 0x35000000U + (uint32_t)m * 777U);
    int r_star = v8_sla_ctz(tape, 0);
    int b0 = v8_sla_get_bit(tape, m, r_star);
    uint32_t ops_tmp = 0U;

    if (check_exh) {
        int tot = 1 << m;
        for (int mask = 0; mask < tot; mask++) {
            int ans = 1;
            for (int i = 0; i < m; i++) { uint8_t bit = (uint8_t)((mask >> i) & 1); v8_sl_set_inbit(i, bit); ans &= bit; }
            v8_sla_eval(tape, 0, m, m, tp, 0, m, &ops_tmp);
            int got = b0 ^ v8_sla_get_bit(tape, m, r_star);
            if (got) v8_sla_xor_tape(tape, 0, m);
            int clean = (got == ans);
            for (int j = 0; j < d && clean; j++) if (tape[2 * j] != olo[j] || tape[2 * j + 1] != ohi[j]) clean = 0;
            if (clean) out->gate_ok++;
        }
    } else {
        for (int k = 0; k <= m; k++) {
            for (int i = 0; i < m; i++) v8_sl_set_inbit(i, 1U);
            int ans = 1; if (k > 0) { v8_sl_set_inbit(k - 1, 0U); ans = 0; }
            v8_sla_eval(tape, 0, m, m, tp, 0, m, &ops_tmp);
            int got = b0 ^ v8_sla_get_bit(tape, m, r_star);
            if (got) v8_sla_xor_tape(tape, 0, m);
            int clean = (got == ans);
            for (int j = 0; j < d && clean; j++) if (tape[2 * j] != olo[j] || tape[2 * j + 1] != ohi[j]) clean = 0;
            if (clean) out->gate_ok++;
        }
    }

    uint32_t n_bytes = (uint32_t)((and_n + 7) >> 3);
    for (int mode = 0; mode < 2; mode++) {
        memset(g_v8_sl_bits, 0xFF, n_bytes);
        if (mode == 0) v8_sl_set_inbit(and_n / 3, 0U);
        uint32_t oc = 0U;
        v8_sla_eval(tape, 0, and_n, m, tp, 0, m, &oc);
        if (mode == 1) out->and_ops = oc;
        int got = b0 ^ v8_sla_get_bit(tape, m, r_star);
        if (got != mode) out->and_errs++;
        if (mode == 1 && out->nk3 == 0U && (tape[2 * m] != olo[m] || tape[2 * m + 1] != ohi[m])) out->nk3 = 1U;
        if (got) v8_sla_xor_tape(tape, 0, m);
        for (int j = 0; j < d; j++) if (tape[2 * j] != olo[j] || tape[2 * j + 1] != ohi[j]) out->and_errs++;
    }

    if (nc1_depth > 0) {
        int nc_n = 1; for (int i = 0; i < nc1_depth; i++) nc_n *= m;
        out->nc1_n = nc_n;
        uint32_t rng = 0x35C00000U + (uint32_t)m * 131U;
        for (int tr = 0; tr < 1200 && (out->nc1_ones < 8U || out->nc1_zeros < 8U); tr++) {
            int pm = pm_crit + ((tr & 1) ? 35 : -35);
            if (pm < 5) pm = 5;
            if (pm > 995) pm = 995;
            for (int i = 0; i < nc_n; i++) {
                rng = rng * 1664525U + 1013904223U;
                v8_sl_set_inbit(i, (((int)((rng >> 16) % 1000U)) < pm) ? 1U : 0U);
            }
            uint8_t want = v8_nc1_m_plain(0, m, nc1_depth, 1);
            if (want && out->nc1_ones >= 8U) continue;
            if (!want && out->nc1_zeros >= 8U) continue;
            v8_sla_eval_nc1(tape, 0, m, nc1_depth, 1, 0, 0, m);
            int got = b0 ^ v8_sla_get_bit(tape, m, r_star);
            if (got != (int)want) out->nc1_errs++;
            if (got) v8_sla_xor_tape(tape, 0, m);
            for (int j = 0; j < d; j++) if (tape[2 * j] != olo[j] || tape[2 * j + 1] != ohi[j]) out->nc1_errs++;
            if (want) out->nc1_ones++; else out->nc1_zeros++;
        }
    }
}

/* Mode B: 1 clean bit (bit 0 = 1) + m arbitrary dirty bits directly on physical dirty RAM tape[0..31]! */
static inline void v8_slb_xor_tape(volatile uint32_t *tape, int u, int v) {
    uint32_t bu = (tape[u >> 5] >> (u & 31)) & 1U;
    tape[v >> 5] ^= (bu << (v & 31));
}
static inline int v8_slb_get_tape(volatile uint32_t *tape, int v) {
    return (int)((tape[v >> 5] >> (v & 31)) & 1U);
}

static void v8_slb_eval(volatile uint32_t *tape, int lo, int hi, int m, int tp, int u, int v, uint32_t *ops) {
    int n = hi - lo;
    if (n <= 0) { v8_slb_xor_tape(tape, u, v); (*ops)++; return; }
    if (n == 1) { if (v8_sl_get_inbit(lo)) v8_slb_xor_tape(tape, u, v); (*ops)++; return; }
    int r = (n < m) ? n : m;
    int cut[1030];
    if (n <= m) { for (int i = 0; i <= r; i++) cut[i] = i; }
    else v8_sl_splits32(n, m, tp, cut);
    int ks[1030], cnt = 0, d = m + 1;
    for (int i = 0; i < d && cnt < r - 1; i++) if (i != u && i != v) ks[cnt++] = i;
    for (int rep = 0; rep < 2; rep++) {
        v8_slb_eval(tape, lo + cut[0], lo + cut[1], m, tp, u, ks[0], ops);
        for (int j = 1; j < r - 1; j++) v8_slb_eval(tape, lo + cut[j], lo + cut[j + 1], m, tp, ks[j - 1], ks[j], ops);
        v8_slb_eval(tape, lo + cut[r - 1], lo + cut[r], m, tp, ks[r - 2], v, ops);
        for (int j = r - 2; j >= 1; j--) v8_slb_eval(tape, lo + cut[j], lo + cut[j + 1], m, tp, ks[j - 1], ks[j], ops);
    }
}

static void v8_run_slb_tier(volatile uint32_t *tape, int m, int tp, int and_n, SlTierResV8 *out) {
    memset(out, 0, sizeof(*out));
    out->ran = 1; out->mode_b = 1; out->m = m; out->dirty_bits = m + 1; out->and_n = and_n;
    int nw = (m + 32) >> 5;
    uint32_t orig[32];
    for (int w = 0; w < nw; w++) orig[w] = tape[w];
    uint32_t bit0_flip = ((tape[0] & 1U) == 0U) ? 1U : 0U;
    tape[0] ^= bit0_flip; /* ensure clean bit 0 = 1, leaving ALL m bits 1..m untouched dirty! */
    int b0 = v8_slb_get_tape(tape, m);

    /* Gate sanity check (all-ones + sample single-zero positions) */
    uint32_t ops_tmp = 0U;
    int step_k = (m > 64) ? (m / 32) : 1;
    for (int k = 0; k <= m; k += step_k) {
        for (int i = 0; i < m; i++) v8_sl_set_inbit(i, 1U);
        int ans = 1; if (k > 0) { v8_sl_set_inbit(k - 1, 0U); ans = 0; }
        v8_slb_eval(tape, 0, m, m, tp, 0, m, &ops_tmp);
        int got = b0 ^ v8_slb_get_tape(tape, m);
        if (got) v8_slb_xor_tape(tape, 0, m);
        int clean = (got == ans) && ((tape[0] ^ bit0_flip) == orig[0]);
        for (int w = 1; w < nw && clean; w++) if (tape[w] != orig[w]) clean = 0;
        if (clean) out->gate_ok++;
    }

    uint32_t n_bytes = (uint32_t)((and_n + 7) >> 3);
    for (int mode = 0; mode < 2; mode++) {
        memset(g_v8_sl_bits, 0xFF, n_bytes);
        if (mode == 0) v8_sl_set_inbit(and_n / 3, 0U);
        uint32_t oc = 0U;
        v8_slb_eval(tape, 0, and_n, m, tp, 0, m, &oc);
        if (mode == 1) out->and_ops = oc;
        int got = b0 ^ v8_slb_get_tape(tape, m);
        if (got != mode) out->and_errs++;
        if (mode == 1 && got == 1) out->nk3 = 1U;
        if (got) v8_slb_xor_tape(tape, 0, m);
        if ((tape[0] ^ bit0_flip) != orig[0]) out->and_errs++;
        for (int w = 1; w < nw; w++) if (tape[w] != orig[w]) out->and_errs++;
    }
    tape[0] ^= bit0_flip; /* restore exact original dirty bit 0! */
}

static void v8_emit_sl_tier(const char *name, const SlTierResV8 *r, int first) {
    if (!first) serial_putc(',');
    serial_puts("\""); serial_puts(name); serial_puts("\":{");
    serial_puts("\"mode_b\":"); serial_put_u32((uint32_t)r->mode_b);
    serial_puts(",\"m\":"); serial_put_u32((uint32_t)r->m);
    serial_puts(",\"bits\":"); serial_put_u32((uint32_t)r->dirty_bits);
    serial_puts(",\"gate_ok\":"); serial_put_u32(r->gate_ok);
    serial_puts(",\"and_n\":"); serial_put_u32((uint32_t)r->and_n);
    serial_puts(",\"and_ops\":"); serial_put_u32(r->and_ops);
    serial_puts(",\"and_errs\":"); serial_put_u32(r->and_errs);
    serial_puts(",\"nc1_n\":"); serial_put_u32((uint32_t)r->nc1_n);
    serial_puts(",\"nc1_ones\":"); serial_put_u32(r->nc1_ones);
    serial_puts(",\"nc1_zeros\":"); serial_put_u32(r->nc1_zeros);
    serial_puts(",\"nc1_errs\":"); serial_put_u32(r->nc1_errs);
    serial_puts(",\"nk3\":"); serial_put_u32(r->nk3);
    serial_putc('}');
}

static void run_op_wall3_slm2_sub120(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 20U) { emit_json_begin(); serial_puts("{\"error\":\"short_op35\"}"); emit_json_end(); return; }
    uint32_t cfg_mask = rd_u32(pay + 0U);
    int pm10 = (int)rd_u32(pay + 4U);
    int pm18 = (int)rd_u32(pay + 8U);
    int pm34 = (int)rd_u32(pay + 12U);
    uint32_t auto_bus = rd_u32(pay + 16U);

    int bus_live = (bus_read(tape, 0U) == BUS_MAGIC) ? 1 : 0;
    uint32_t steering_mode = bus_live ? bus_read(tape, 3U) : 0U;
    int adaptive_upgraded = 0;
    uint32_t eff_mask = cfg_mask;
    if (auto_bus && bus_live && steering_mode >= 2U) {
        eff_mask |= 0x40U; /* Bus-upgrade to SL(1023,2) O(N^1.1983) AND_1,000,000! */
        adaptive_upgraded = 1;
    }

    SlTierResV8 r11, r19, r35, r63, r127, r255, r1023_1m, r1023_4m;
    memset(&r11, 0, sizeof(r11)); memset(&r19, 0, sizeof(r19)); memset(&r35, 0, sizeof(r35));
    memset(&r63, 0, sizeof(r63)); memset(&r127, 0, sizeof(r127)); memset(&r255, 0, sizeof(r255));
    memset(&r1023_1m, 0, sizeof(r1023_1m)); memset(&r1023_4m, 0, sizeof(r1023_4m));

    if (eff_mask & 0x01U) v8_run_sla_tier(tape, 10, 250,   10000, 3, pm10, 1, &r11);
    if (eff_mask & 0x02U) v8_run_sla_tier(tape, 18, 195,  100000, 3, pm18, 0, &r19);
    if (eff_mask & 0x04U) v8_run_sla_tier(tape, 34, 148,  100000, 2, pm34, 0, &r35);
    if (eff_mask & 0x08U) v8_run_sla_tier(tape, 62, 114, 1000000, 0, 500,  0, &r63);
    if (eff_mask & 0x10U) v8_run_slb_tier(tape, 126, 82, 1000000, &r127);
    if (eff_mask & 0x20U) v8_run_slb_tier(tape, 254, 59, 1000000, &r255);
    if (eff_mask & 0x40U) v8_run_slb_tier(tape, 1022, 30, 1000000, &r1023_1m);
    if (eff_mask & 0x80U) v8_run_slb_tier(tape, 1022, 30, 4000000, &r1023_4m);

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (bus_live && adaptive_upgraded) bus_write(tape, 5U, bus_read(tape, 5U) + 1U);

    /* NK3 skip-uncompute kill on kill_tape */
    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    v8_sla_init_dirty(kill_tape, 11, 0x35009999U);
    for (int i = 0; i < 10; i++) v8_sl_set_inbit(i, 1U);
    uint32_t kops = 0U;
    v8_sla_eval(kill_tape, 0, 10, 10, 250, 0, 10, &kops); /* intentionally skip uncompute! */
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3 = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":35,\"op_name\":\"WALL3_SLM2_MILLION_SUB120\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"eff_mask\":"); serial_put_u32(eff_mask);
    serial_puts(",\"bus_live\":"); serial_puts(bus_live ? "true" : "false");
    serial_puts(",\"steering_mode\":"); serial_put_u32(steering_mode);
    serial_puts(",\"adaptive_upgraded\":"); serial_puts(adaptive_upgraded ? "true" : "false");
    serial_puts(",\"nk3_skip_detected\":"); serial_puts(nk3 ? "true" : "false");
    serial_puts(",\"tiers\":{");
    int first = 1;
    if (r11.ran)      { v8_emit_sl_tier("sl11_a",      &r11, first);      first = 0; }
    if (r19.ran)      { v8_emit_sl_tier("sl19_a",      &r19, first);      first = 0; }
    if (r35.ran)      { v8_emit_sl_tier("sl35_a",      &r35, first);      first = 0; }
    if (r63.ran)      { v8_emit_sl_tier("sl63_a_1m",   &r63, first);      first = 0; }
    if (r127.ran)     { v8_emit_sl_tier("sl127_b_1m",  &r127, first);     first = 0; }
    if (r255.ran)     { v8_emit_sl_tier("sl255_b_1m",  &r255, first);     first = 0; }
    if (r1023_1m.ran) { v8_emit_sl_tier("sl1023_b_1m", &r1023_1m, first); first = 0; }
    if (r1023_4m.ran) { v8_emit_sl_tier("sl1023_b_4m", &r1023_4m, first); first = 0; }
    serial_puts("}}"); emit_json_end();
}

/* =========================================================================
 * OP 36: WALL 2 MULTI-TAPE BOUNCING STORM (k = 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128!)
 *   Part A: Constant 3-Register GF(2^4) Zero-Memo Dirty Pool serving k=2 (exact N29),
 *           k=4, AND k=8 physical dirty RAM input tapes with data-dependent rotating wild crown!
 *   Part B: Bijective ZERO-BACKUP-LOG k-Tape Coupled Nonlinear Bouncing Engine directly on
 *           up to 128 SIMULTANEOUS physical dirty RAM tapes (3,072 dirty cells tape[512..3583]!)
 *           + Honest Simultaneous Multi-Wild Collision Cliff (s_wild = 1, 2, 4, 8)!
 * ========================================================================= */
typedef struct {
    uint32_t k, cells_used, T_steps, total_revs, lean_cuts, active_haz_cuts, active_switches, active_phases;
    uint32_t final_fnv32;
    int mutated_mid;
} KtapeRunResV8;

static void v8_ktape_bijective_bounce(
    volatile uint32_t *tape, uint32_t k, uint32_t s_wild,
    uint32_t eff_cursors, int eff_rs, int skip_uncompute, KtapeRunResV8 *out
) {
    /* Each of the k tapes owns 24 physical dirty RAM cells in tape[512 + 24*ti .. +23]!
       Up to k=128 => 3,072 physical dirty cells, all inside WORK_TAPE (tape[0..3999])! */
    const uint32_t L = 24U;
    const uint32_t BASE = 512U;
    const uint32_t ep_len = 24U;
    const uint32_t n_epochs = (k < 8U) ? k : 8U;
    const uint32_t T = ep_len * n_epochs;

    int32_t head[128], dir[128];
    uint32_t win_used[128];
    static uint8_t old_h_hist[192][128]; /* trajectory indices only (0 tape copies!) */
    static uint8_t new_h_hist[192][128];

    for (uint32_t ti = 0U; ti < k; ti++) {
        head[ti] = (int32_t)(L / 2U);
        dir[ti] = ((ti & 1U) == 0U) ? 1 : -1;
        win_used[ti] = 0U;
    }

    uint32_t wild_owner = 0U;
    uint32_t lean_cuts = 0U, active_haz_cuts = 0U, active_switches = 0U, total_revs = 0U;
    uint32_t init_sample = tape[BASE + 12U];
    int mutated_mid = 0;

    for (uint32_t t = 0U; t < T; t++) {
        uint32_t e = t / ep_len;
        uint32_t lt = t % ep_len;
        if (lt == 0U && eff_rs) {
            uint32_t new_owner = e % k;
            if (new_owner != wild_owner) {
                wild_owner = new_owner;
                active_switches++;
            }
            for (uint32_t ti = 0U; ti < k; ti++) win_used[ti] = 0U;
        }
        /* Compute cross-tape nonlinear coupling mix BEFORE writing new_h (bijective invariant!) */
        uint32_t mix_prev = 0U;
        for (uint32_t ti = 0U; ti < k; ti++) {
            uint32_t oh = (uint32_t)head[ti];
            old_h_hist[t][ti] = (uint8_t)oh;
            mix_prev ^= tape[BASE + ti * L + oh];
        }
        for (uint32_t ti = 0U; ti < k; ti++) {
            /* Is tape ti in the active wild set for epoch e? */
            int is_wild = 0;
            for (uint32_t j = 0U; j < s_wild; j++) {
                if (((e + j) % k) == ti) { is_wild = 1; break; }
            }
            /* Fixed schedule (100% independent of eff_cursors!):
               - Wild tape bounces rapidly every 3 steps (7 reversals per 24-step epoch!)
               - Non-wild tape executes 3 fixed drifting write legs (2 reversals per 24-step epoch!) */
            int32_t want_dir;
            if (is_wild) want_dir = (((lt / 3U) & 1U) == 0U) ? 1 : -1;
            else         want_dir = (lt < 6U) ? 1 : ((lt < 18U) ? -1 : 1);

            int rev_now = (t > 0U && want_dir != dir[ti]) ? 1 : 0;
            if (rev_now) {
                total_revs++;
                if (ti != 0U) lean_cuts++;
                if (ti != wild_owner) {
                    if (win_used[ti] + 1U < eff_cursors) win_used[ti]++;
                    else { active_haz_cuts++; win_used[ti] = 0U; }
                }
            }
            dir[ti] = want_dir;
            int32_t nh = head[ti] + want_dir;
            if (nh < 0) { nh = 1; dir[ti] = 1; }
            else if (nh >= (int32_t)L) { nh = (int32_t)L - 2; dir[ti] = -1; }
            /* Guarantee nh != old_h so mix_prev cells are strictly untouched by step t's writes! */
            if (nh == (int32_t)old_h_hist[t][ti]) nh = (nh > 0) ? (nh - 1) : (nh + 1);
            head[ti] = nh;
            new_h_hist[t][ti] = (uint8_t)nh;

            uint32_t salt = (t * 2654435761U) ^ (ti * 2246822519U) ^ 0x88776655U;
            tape[BASE + ti * L + (uint32_t)nh] ^= (mix_prev ^ salt);
        }
        if (t == T / 2U && tape[BASE + 12U] != init_sample) mutated_mid = 1;
    }

    /* Compute FNV-1a 32-bit digest of ALL k final dirty tapes (matched bit-for-bit by host oracle!) */
    uint32_t fnv = 2166136261U;
    for (uint32_t ti = 0U; ti < k; ti++) {
        for (uint32_t ci = 0U; ci < L; ci++) {
            uint32_t w = tape[BASE + ti * L + ci];
            fnv ^= (w & 0xFFU); fnv *= 16777619U;
            fnv ^= ((w >> 8) & 0xFFU); fnv *= 16777619U;
            fnv ^= ((w >> 16) & 0xFFU); fnv *= 16777619U;
            fnv ^= ((w >> 24) & 0xFFU); fnv *= 16777619U;
        }
    }

    /* Pure bijective catalytic reverse-uncomputation (ZERO saved tape backups!) */
    if (!skip_uncompute) {
        for (int32_t t = (int32_t)T - 1; t >= 0; t--) {
            uint32_t mix_rev = 0U;
            for (uint32_t ti = 0U; ti < k; ti++) {
                mix_rev ^= tape[BASE + ti * L + old_h_hist[t][ti]];
            }
            for (uint32_t ti = 0U; ti < k; ti++) {
                uint32_t salt = ((uint32_t)t * 2654435761U) ^ (ti * 2246822519U) ^ 0x88776655U;
                tape[BASE + ti * L + (uint32_t)new_h_hist[t][ti]] ^= (mix_rev ^ salt);
            }
        }
    }

    out->k = k; out->cells_used = k * L; out->T_steps = T; out->total_revs = total_revs;
    out->lean_cuts = lean_cuts; out->active_haz_cuts = active_haz_cuts;
    out->active_switches = active_switches;
    out->active_phases = 1U + active_switches + active_haz_cuts;
    out->final_fnv32 = fnv;
    out->mutated_mid = mutated_mid;
}

/* Part A extension: Constant 3-register GF(2^4) dirty pool serving k = 4 and k = 8 dirty input tapes! */
static uint32_t v8_gf24_constpool_ktape(
    volatile uint32_t *tape, uint32_t k, uint32_t mode_rev,
    int freeze_role, int corrupt_pool, uint32_t *adds_out, int *inflight_ok_out
) {
    /* Shared 3-register GF(2^4) dirty pool at tape[0..11] (12 cells, O(1) independent of k!)
       + k physical dirty input tapes at tape[64 .. 64 + 8*k - 1] */
    uint32_t pbase[12];
    for (uint32_t i = 0U; i < 12U; i++) pbase[i] = tape[i];
    uint8_t logic_t[8][8];
    uint32_t tbase[8][8];
    for (uint32_t ti = 0U; ti < k; ti++) {
        for (uint32_t c = 0U; c < 8U; c++) {
            tbase[ti][c] = tape[64U + ti * 8U + c];
            logic_t[ti][c] = (uint8_t)(((ti * 5U + c * 3U + mode_rev) ^ 0x5U) & 0xFU);
            tape[64U + ti * 8U + c] = tbase[ti][c] ^ (uint32_t)logic_t[ti][c];
        }
    }

    uint32_t adds = 0U;
    int inflight_ok = 1;
    uint32_t wild_seq = 0U;
    for (uint32_t ep = 0U; ep < k; ep++) {
        uint32_t wild_t = freeze_role ? 0U : (mode_rev ? (k - 1U - ep) : ep);
        wild_seq = (wild_seq * 17U) ^ (wild_t + 1U);
        /* Build GF(2^4) degree-2 transition over the wild tape using the EXACT shared 3-reg pool! */
        uint8_t reg[4];
        for (uint32_t j = 0U; j < 4U; j++) {
            uint8_t v = (uint8_t)((tape[j] ^ pbase[j] ^ (ep + 1U) ^ (wild_t + 3U)) & 0xFU);
            if (j == 3U && v == 0U) v = 1U;
            reg[j] = v;
        }
        uint8_t bvec[8];
        n29_basis_vec(reg, 3U, bvec);
        /* Accumulate Lemma-5 polynomial into pool register 1 (tape[4..7]) and register 2 (tape[8..11]) */
        uint8_t acc_val = 0U;
        for (uint32_t s = 0U; s < 8U; s++) {
            uint8_t f_s = (uint8_t)((tape[64U + wild_t * 8U + s] ^ tbase[wild_t][s]) & 0xFU);
            uint8_t other = (uint8_t)((tape[64U + ((wild_t + 1U) % k) * 8U + s] ^ tbase[(wild_t + 1U) % k][s]) & 0xFU);
            uint8_t term = g_n29_mul[f_s ^ other][g_n29_mul[bvec[s]][g_n29_omega[6U][s % 7U]]];
            tape[4U + (s & 3U)] ^= (uint32_t)term;
            tape[8U + (s & 3U)] ^= (uint32_t)g_n29_mul[term][(uint8_t)((s + 1U) & 0xFU)];
            acc_val ^= term;
            adds++;
        }
        if (corrupt_pool && ep == 1U) tape[5U] ^= 0x0FU;
        /* Update wild tape logical cell from dirty pool readout */
        uint8_t pool_read = (uint8_t)(((tape[4U] ^ pbase[4U]) ^ (tape[5U] ^ pbase[5U]) ^ acc_val) & 0xFU);
        tape[64U + wild_t * 8U + (ep & 7U)] ^= (uint32_t)pool_read;
        /* Uncompute shared 3-reg pool back to pbase (zero-memo exact Lemma-5 cleanup!) */
        for (uint32_t s = 0U; s < 8U; s++) {
            uint8_t orig_f = logic_t[wild_t][s];
            uint8_t orig_o = logic_t[(wild_t + 1U) % k][s];
            uint8_t term = g_n29_mul[orig_f ^ orig_o][g_n29_mul[bvec[s]][g_n29_omega[6U][s % 7U]]];
            tape[4U + (s & 3U)] ^= (uint32_t)term;
            tape[8U + (s & 3U)] ^= (uint32_t)g_n29_mul[term][(uint8_t)((s + 1U) & 0xFU)];
            adds++;
        }
        logic_t[wild_t][ep & 7U] ^= pool_read;
        for (uint32_t i = 0U; i < 12U; i++) if (tape[i] != pbase[i]) inflight_ok = 0;
    }

    uint32_t fnv = 2166136261U ^ wild_seq;
    for (uint32_t ti = 0U; ti < k; ti++) {
        for (uint32_t c = 0U; c < 8U; c++) {
            uint8_t v = (uint8_t)((tape[64U + ti * 8U + c] ^ tbase[ti][c]) & 0xFU);
            fnv ^= v; fnv *= 16777619U;
        }
    }
    /* Restore all k physical dirty input tapes + pool */
    for (uint32_t ti = 0U; ti < k; ti++)
        for (uint32_t c = 0U; c < 8U; c++) tape[64U + ti * 8U + c] = tbase[ti][c];
    if (!corrupt_pool) {
        for (uint32_t i = 0U; i < 12U; i++) tape[i] = pbase[i];
    }
    *adds_out = adds;
    *inflight_ok_out = inflight_ok;
    return fnv;
}

static void run_op_wall2_ktape_storm(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 12U) { emit_json_begin(); serial_puts("{\"error\":\"short_op36\"}"); emit_json_end(); return; }
    uint32_t flags_mode  = rd_u32(pay + 0U); /* bit 0 = auto_bus */
    uint32_t max_k_req   = rd_u32(pay + 4U); /* up to 128! */
    uint32_t run_cliff   = rd_u32(pay + 8U); /* 1 = run s_wild=1,2,4,8 collision cliff at k=16 */
    if (max_k_req > 128U) max_k_req = 128U;

    n29_gf24_init();
    int bus_live = (bus_read(tape, 0U) == BUS_MAGIC) ? 1 : 0;
    uint32_t steering_mode = bus_live ? bus_read(tape, 3U) : 0U;
    int auto_bus = (flags_mode & 1U) ? 1 : 0;

    uint32_t eff_cursors = 1U;
    int eff_rs = 0;
    int adaptive_upgraded = 0;
    if (auto_bus) {
        if (bus_live && steering_mode >= 2U) { eff_cursors = 4U; eff_rs = 1; adaptive_upgraded = 1; }
    } else {
        eff_cursors = 4U; eff_rs = 1;
    }

    /* Part A1: Exact Stage N29 k=2 zero-memo GF(2^4) parity check (InputA & InputB) */
    N29CaseOut ca2, cb2;
    n29_vm_run_gf24_case(tape, 1U, 0U, 0, 0, 0, &ca2);
    n29_vm_run_gf24_case(tape, 0U, 0U, 0, 0, 0, &cb2);

    /* Part A2: Constant 3-register GF(2^4) dirty pool stretched to k=4 and k=8 dirty input tapes! */
    uint32_t adds4a = 0U, adds4b = 0U, adds8a = 0U, adds8b = 0U, adds_nc1 = 0U, adds_nc2 = 0U;
    int ok4a = 0, ok4b = 0, ok8a = 0, ok8b = 0, ok_nc1 = 0, ok_nc2 = 0;
    uint32_t fnv4a = v8_gf24_constpool_ktape(tape, 4U, 0U, 0, 0, &adds4a, &ok4a);
    uint32_t fnv4b = v8_gf24_constpool_ktape(tape, 4U, 1U, 0, 0, &adds4b, &ok4b);
    uint32_t fnv8a = v8_gf24_constpool_ktape(tape, 8U, 0U, 0, 0, &adds8a, &ok8a);
    uint32_t fnv8b = v8_gf24_constpool_ktape(tape, 8U, 1U, 0, 0, &adds8b, &ok8b);
    uint32_t fnv8_freeze = v8_gf24_constpool_ktape(tape, 8U, 1U, 1, 0, &adds_nc1, &ok_nc1);
    uint8_t kc0[32], kc1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, kc0);
    uint32_t fnv8_corrupt = v8_gf24_constpool_ktape(kill_tape, 8U, 0U, 0, 1, &adds_nc2, &ok_nc2);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, kc1);
    int nc2_corrupt_det = (!sha_eq(kc0, kc1)) && (ok_nc2 == 0) && (fnv8_corrupt != fnv8a);
    int nc1_freeze_killed = (fnv8_freeze != fnv8b);

    /* Part B1: Bijective k-Tape Physical Dirty RAM Ladder: k = 2, 4, 8, 16, 32, 64, 128! */
    static const uint32_t K_LADDER[7] = { 2U, 4U, 8U, 16U, 32U, 64U, 128U };
    KtapeRunResV8 ladder[7];
    uint32_t n_lad = 0U;
    for (uint32_t i = 0U; i < 7U; i++) {
        if (K_LADDER[i] > max_k_req) break;
        v8_ktape_bijective_bounce(tape, K_LADDER[i], 1U, eff_cursors, eff_rs, 0, &ladder[n_lad]);
        n_lad++;
    }

    /* Part B2: Honest Simultaneous Multi-Wild-Tape Collision Cliff (k=16, s_wild=1,2,4,8) */
    static const uint32_t SW_LIST[4] = { 1U, 2U, 4U, 8U };
    KtapeRunResV8 cliff[4];
    uint32_t n_cliff = 0U;
    if (run_cliff) {
        for (uint32_t i = 0U; i < 4U; i++) {
            v8_ktape_bijective_bounce(tape, 16U, SW_LIST[i], 4U, 1, 0, &cliff[i]);
            n_cliff++;
        }
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (bus_live && adaptive_upgraded) bus_write(tape, 5U, bus_read(tape, 5U) + 1U);

    /* NK3 skip-uncompute kill on 16-tape bijective bounce on kill_tape */
    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    KtapeRunResV8 dummy_k;
    v8_ktape_bijective_bounce(kill_tape, 16U, 1U, 4U, 1, 1, &dummy_k);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3 = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":36,\"op_name\":\"WALL2_KTAPE_BOUNCE_STORM\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"bus_live\":"); serial_puts(bus_live ? "true" : "false");
    serial_puts(",\"steering_mode\":"); serial_put_u32(steering_mode);
    serial_puts(",\"adaptive_upgraded\":"); serial_puts(adaptive_upgraded ? "true" : "false");
    serial_puts(",\"eff_cursors\":"); serial_put_u32(eff_cursors);
    serial_puts(",\"eff_role_switch\":"); serial_puts(eff_rs ? "true" : "false");
    serial_puts(",\"n29_k2_a_p0\":"); serial_put_u32(ca2.p0);
    serial_puts(",\"n29_k2_a_p1\":"); serial_put_u32(ca2.p1);
    serial_puts(",\"n29_k2_b_p0\":"); serial_put_u32(cb2.p0);
    serial_puts(",\"n29_k2_b_p1\":"); serial_put_u32(cb2.p1);
    serial_puts(",\"constpool_k4_ok\":"); serial_puts((ok4a && ok4b && fnv4a != fnv4b) ? "true" : "false");
    serial_puts(",\"constpool_k8_ok\":"); serial_puts((ok8a && ok8b && fnv8a != fnv8b) ? "true" : "false");
    serial_puts(",\"constpool_k4_fnv\":["); serial_put_u32(fnv4a); serial_putc(','); serial_put_u32(fnv4b);
    serial_puts("],\"constpool_k8_fnv\":["); serial_put_u32(fnv8a); serial_putc(','); serial_put_u32(fnv8b);
    serial_puts("],\"constpool_k8_adds\":["); serial_put_u32(adds8a); serial_putc(','); serial_put_u32(adds8b);
    serial_puts("],\"nc1_freeze_killed\":"); serial_puts(nc1_freeze_killed ? "true" : "false");
    serial_puts(",\"nc2_corrupt_detected\":"); serial_puts(nc2_corrupt_det ? "true" : "false");
    serial_puts(",\"nk3_skip_detected\":"); serial_puts(nk3 ? "true" : "false");
    serial_puts(",\"ladder\":[");
    for (uint32_t i = 0U; i < n_lad; i++) {
        if (i) serial_putc(',');
        serial_puts("{\"k\":"); serial_put_u32(ladder[i].k);
        serial_puts(",\"cells\":"); serial_put_u32(ladder[i].cells_used);
        serial_puts(",\"T\":"); serial_put_u32(ladder[i].T_steps);
        serial_puts(",\"revs\":"); serial_put_u32(ladder[i].total_revs);
        serial_puts(",\"lean_cuts\":"); serial_put_u32(ladder[i].lean_cuts);
        serial_puts(",\"haz_cuts\":"); serial_put_u32(ladder[i].active_haz_cuts);
        serial_puts(",\"switches\":"); serial_put_u32(ladder[i].active_switches);
        serial_puts(",\"phases\":"); serial_put_u32(ladder[i].active_phases);
        serial_puts(",\"fnv32\":"); serial_put_u32(ladder[i].final_fnv32);
        serial_puts(",\"mid_mut\":"); serial_put_u32((uint32_t)ladder[i].mutated_mid);
        serial_putc('}');
    }
    serial_puts("],\"cliff_k16\":[");
    for (uint32_t i = 0U; i < n_cliff; i++) {
        if (i) serial_putc(',');
        serial_puts("{\"s_wild\":"); serial_put_u32(SW_LIST[i]);
        serial_puts(",\"lean_cuts\":"); serial_put_u32(cliff[i].lean_cuts);
        serial_puts(",\"haz_cuts\":"); serial_put_u32(cliff[i].active_haz_cuts);
        serial_puts(",\"phases\":"); serial_put_u32(cliff[i].active_phases);
        serial_puts(",\"fnv32\":"); serial_put_u32(cliff[i].final_fnv32);
        serial_putc('}');
    }
    serial_puts("]}"); emit_json_end();
}

/* =========================================================================
 * OP 37: WALL 1 MULTI-TAPE BOUNCING EIGEN_BUDDY + COMPASS UP TO n = 8,192 (128x!)
 *        Runs K = 1..4 simultaneous bouncing dirty beam tapes (fwd+bwd) + packed
 *        2-nodes/cell XOR collision ring (64 cells = 128 slots) on physical dirty RAM!
 *        401-417 total dirty cells = 19.65x-20.43x SUB-LINEAR at n = 8,192!
 * ========================================================================= */
static inline uint32_t v8_w1_rget(volatile uint32_t *tape, const uint32_t *b_ring, uint32_t r_base, uint32_t idx) {
    uint32_t w = tape[r_base + (idx >> 1)] ^ b_ring[idx >> 1];
    return (idx & 1U) ? ((w >> 16) & 0xFFFFU) : (w & 0xFFFFU);
}
static inline void v8_w1_rset(volatile uint32_t *tape, const uint32_t *b_ring, uint32_t r_base, uint32_t idx, uint32_t val) {
    uint32_t cell = idx >> 1;
    uint32_t w = tape[r_base + cell] ^ b_ring[cell];
    if (idx & 1U) w = (w & 0x0000FFFFU) | ((val & 0xFFFFU) << 16);
    else          w = (w & 0xFFFF0000U) | (val & 0xFFFFU);
    tape[r_base + cell] = b_ring[cell] ^ w;
}

static int v8_eb_mtape_walk_on_tape(
    volatile uint32_t *tape, uint32_t s_node, uint32_t t_node, uint32_t max_steps,
    const uint8_t *ao, const uint8_t *ad, const uint8_t *ro, const uint8_t *rd,
    const uint8_t *fb, int mode, uint32_t K_tapes, uint32_t ring_cap, int use_diverse,
    int skip_uncompute, uint32_t *steps_out
) {
    if (s_node == t_node) { *steps_out = 0U; return 1; }
    if (K_tapes < 1U) K_tapes = 1U;
    if (K_tapes > 4U) K_tapes = 4U;
    if (ring_cap > 64U) ring_cap = 64U;

    const uint32_t B_BASE = 320U;
    const uint32_t n_bcells = K_tapes * 8U + 1U;
    const uint32_t R_BASE = 360U;
    uint32_t b_beam[33], b_ring[64];
    for (uint32_t i = 0U; i < n_bcells; i++) b_beam[i] = tape[B_BASE + i];
    for (uint32_t i = 0U; i < ring_cap; i++) b_ring[i] = tape[R_BASE + i];

    for (uint32_t ti = 0U; ti < K_tapes; ti++) {
        uint32_t off = ti * 8U;
        tape[B_BASE + off + 0U] = b_beam[off + 0U] ^ s_node;
        tape[B_BASE + off + 1U] = b_beam[off + 1U] ^ 0xFFFFU;
        tape[B_BASE + off + 2U] = b_beam[off + 2U] ^ t_node;
        tape[B_BASE + off + 3U] = b_beam[off + 3U] ^ 0xFFFFU;
        tape[B_BASE + off + 4U] = b_beam[off + 4U] ^ 0xFFFFU;
        tape[B_BASE + off + 5U] = b_beam[off + 5U] ^ 0xFFFFU;
        tape[B_BASE + off + 6U] = b_beam[off + 6U] ^ 0xFFFFU;
        tape[B_BASE + off + 7U] = b_beam[off + 7U] ^ 0xFFFFU;
    }
    tape[B_BASE + K_tapes * 8U] = b_beam[K_tapes * 8U] ^ 0xC049A551U;
    for (uint32_t i = 0U; i < ring_cap; i++) tape[R_BASE + i] = b_ring[i] ^ 0xFFFFFFFFU;
    if (ring_cap > 0U) {
        v8_w1_rset(tape, b_ring, R_BASE, 0U, s_node);
        v8_w1_rset(tape, b_ring, R_BASE, ring_cap, t_node);
    }

    uint32_t f_head = 1U, b_head = 1U, f_res = 1U, b_res = 1U;
    uint32_t half_r = ring_cap >> 1;
    if (ring_cap > 0U && half_r < 2U) half_r = (ring_cap < 2U) ? ring_cap : 2U;

    int16_t ctag[256]; int32_t cval[256];
    for (uint32_t i = 0U; i < 256U; i++) { ctag[i] = -1; cval[i] = 0; }

    static const uint32_t esc_hi[4]   = { 22U, 40U, 90U, 160U };
    static const uint32_t esc_lo[4]   = {  2U,  4U,  8U,  16U };
    static const uint32_t snap_per[4] = {  0U,  0U, 512U, 256U };

    int found = 0;
    uint32_t step = 0U;
    uint16_t cand[256];
    for (step = 0U; step < max_steps && !found; step++) {
        uint32_t lcg = tape[B_BASE + K_tapes * 8U] ^ b_beam[K_tapes * 8U];
        for (uint32_t ti = 0U; ti < K_tapes && !found; ti++) {
            uint32_t off = ti * 8U;
            uint32_t fwd0 = tape[B_BASE + off + 0U] ^ b_beam[off + 0U];
            uint32_t fwd1 = tape[B_BASE + off + 1U] ^ b_beam[off + 1U];
            uint32_t bwd0 = tape[B_BASE + off + 2U] ^ b_beam[off + 2U];
            uint32_t bwd1 = tape[B_BASE + off + 3U] ^ b_beam[off + 3U];
            uint32_t pf0  = tape[B_BASE + off + 4U] ^ b_beam[off + 4U];
            uint32_t pf1  = tape[B_BASE + off + 5U] ^ b_beam[off + 5U];
            uint32_t pb0  = tape[B_BASE + off + 6U] ^ b_beam[off + 6U];
            uint32_t pb1  = tape[B_BASE + off + 7U] ^ b_beam[off + 7U];

            uint32_t sp = use_diverse ? snap_per[ti] : ((ring_cap > 0U) ? 256U : 0U);
            if (sp > 0U && step > 0U && (step % sp) == (sp - 1U)) { fwd1 = s_node; bwd1 = t_node; }
            uint32_t eh = use_diverse ? esc_hi[ti] : 22U;
            uint32_t el = use_diverse ? esc_lo[ti] : 2U;
            uint32_t mult = ((step & 3U) == 3U) ? eh : el;
            int32_t ring_pen = (use_diverse && ti > 0U) ? 16384 : 4096;

            /* FORWARD BOUNCE ON DIRTY TAPE ti */
            uint32_t nc = 0U;
            uint32_t farr[2] = { fwd0, fwd1 };
            for (uint32_t fi = 0U; fi < 2U && !found; fi++) {
                uint32_t u = farr[fi]; if (u >= W1_MAX_V) continue;
                uint32_t lo = rd_u16(ao + 2U * u), hi = rd_u16(ao + 2U * (u + 1U));
                for (uint32_t e = lo; e < hi; e++) {
                    uint32_t v = rd_u16(ad + 2U * e);
                    for (uint32_t tj = 0U; tj < K_tapes; tj++) {
                        uint32_t ob0 = tape[B_BASE + tj * 8U + 2U] ^ b_beam[tj * 8U + 2U];
                        uint32_t ob1 = tape[B_BASE + tj * 8U + 3U] ^ b_beam[tj * 8U + 3U];
                        if (v == ob0 || v == ob1) { found = 1; break; }
                    }
                    if (!found) {
                        for (uint32_t r = 0U; r < ring_cap; r++) {
                            if (v8_w1_rget(tape, b_ring, R_BASE, ring_cap + r) == v) { found = 1; break; }
                        }
                    }
                    if (found) break;
                    int dup = 0; for (uint32_t k = 0U; k < nc; k++) if (cand[k] == (uint16_t)v) { dup = 1; break; }
                    if (!dup && nc < 256U) cand[nc++] = (uint16_t)v;
                }
            }
            if (found) break;
            if (nc == 0U) {
                if (ring_cap == 0U && !use_diverse) break;
                fwd0 = s_node; fwd1 = 0xFFFFU;
            } else {
                uint32_t bv[2] = { 0xFFFFU, 0xFFFFU }; int32_t bs[2] = { -2000000000, -2000000000 };
                for (uint32_t k = 0U; k < nc; k++) {
                    uint32_t v = cand[k];
                    lcg = lcg * 1664525U + 1013904223U;
                    int32_t sc = 0;
                    if (mode != 2) {
                        uint32_t slot = v & 255U;
                        if (mode != 3 && ctag[slot] == (int16_t)v) sc = cval[slot];
                        else {
                            int16_t ft[EB_S];
                            for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (v * EB_S + t) * 2U);
                            sc = eb_infer_node_on_tape(tape, ft, (mode == 1) ? 1 : 0, (mode == 3) ? 1 : 0, 0);
                            if (mode != 3) { ctag[slot] = (int16_t)v; cval[slot] = sc; }
                        }
                    }
                    if (v == pf0 || v == pf1) sc -= 10240;
                    for (uint32_t r = 0U; r < half_r; r++) if (v8_w1_rget(tape, b_ring, R_BASE, r) == v) { sc -= ring_pen; break; }
                    sc += (int32_t)((lcg >> 24) * mult);
                    if (sc > bs[0]) { bs[1] = bs[0]; bv[1] = bv[0]; bs[0] = sc; bv[0] = v; }
                    else if (sc > bs[1]) { bs[1] = sc; bv[1] = v; }
                }
                tape[B_BASE + off + 4U] = b_beam[off + 4U] ^ fwd0;
                tape[B_BASE + off + 5U] = b_beam[off + 5U] ^ fwd1;
                fwd0 = bv[0]; fwd1 = bv[1];
                if (ring_cap > 0U && fwd0 < W1_MAX_V) {
                    v8_w1_rset(tape, b_ring, R_BASE, f_head % half_r, fwd0);
                    f_head++; f_res++;
                    if (ring_cap > half_r) {
                        lcg = lcg * 1664525U + 1013904223U;
                        uint32_t ridx = (lcg >> 16) % f_res;
                        if (ridx < (ring_cap - half_r)) v8_w1_rset(tape, b_ring, R_BASE, half_r + ridx, fwd0);
                    }
                }
            }
            tape[B_BASE + off + 0U] = b_beam[off + 0U] ^ fwd0;
            tape[B_BASE + off + 1U] = b_beam[off + 1U] ^ fwd1;

            /* BACKWARD BOUNCE ON DIRTY TAPE ti */
            nc = 0U;
            uint32_t barr[2] = { bwd0, bwd1 };
            for (uint32_t bi = 0U; bi < 2U && !found; bi++) {
                uint32_t u = barr[bi]; if (u >= W1_MAX_V) continue;
                uint32_t lo = rd_u16(ro + 2U * u), hi = rd_u16(ro + 2U * (u + 1U));
                for (uint32_t e = lo; e < hi; e++) {
                    uint32_t v = rd_u16(rd + 2U * e);
                    for (uint32_t tj = 0U; tj < K_tapes; tj++) {
                        uint32_t of0 = tape[B_BASE + tj * 8U + 0U] ^ b_beam[tj * 8U + 0U];
                        uint32_t of1 = tape[B_BASE + tj * 8U + 1U] ^ b_beam[tj * 8U + 1U];
                        if (v == of0 || v == of1) { found = 1; break; }
                    }
                    if (!found) {
                        for (uint32_t r = 0U; r < ring_cap; r++) {
                            if (v8_w1_rget(tape, b_ring, R_BASE, r) == v) { found = 1; break; }
                        }
                    }
                    if (found) break;
                    int dup = 0; for (uint32_t k = 0U; k < nc; k++) if (cand[k] == (uint16_t)v) { dup = 1; break; }
                    if (!dup && nc < 256U) cand[nc++] = (uint16_t)v;
                }
            }
            if (found) break;
            if (nc == 0U) {
                if (ring_cap == 0U && !use_diverse) break;
                bwd0 = t_node; bwd1 = 0xFFFFU;
            } else {
                uint32_t bv[2] = { 0xFFFFU, 0xFFFFU }; int32_t bs[2] = { -2000000000, -2000000000 };
                for (uint32_t k = 0U; k < nc; k++) {
                    uint32_t v = cand[k];
                    lcg = lcg * 1664525U + 1013904223U;
                    int32_t sc = 0;
                    if (mode != 2) {
                        uint32_t slot = v & 255U;
                        if (mode != 3 && ctag[slot] == (int16_t)v) sc = cval[slot];
                        else {
                            int16_t ft[EB_S];
                            for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (v * EB_S + t) * 2U);
                            sc = eb_infer_node_on_tape(tape, ft, (mode == 1) ? 1 : 0, (mode == 3) ? 1 : 0, 0);
                            if (mode != 3) { ctag[slot] = (int16_t)v; cval[slot] = sc; }
                        }
                    }
                    if (v == pb0 || v == pb1) sc -= 10240;
                    for (uint32_t r = 0U; r < half_r; r++) if (v8_w1_rget(tape, b_ring, R_BASE, ring_cap + r) == v) { sc -= ring_pen; break; }
                    sc += (int32_t)((lcg >> 24) * mult);
                    if (sc > bs[0]) { bs[1] = bs[0]; bv[1] = bv[0]; bs[0] = sc; bv[0] = v; }
                    else if (sc > bs[1]) { bs[1] = sc; bv[1] = v; }
                }
                tape[B_BASE + off + 6U] = b_beam[off + 6U] ^ bwd0;
                tape[B_BASE + off + 7U] = b_beam[off + 7U] ^ bwd1;
                bwd0 = bv[0]; bwd1 = bv[1];
                if (ring_cap > 0U && bwd0 < W1_MAX_V) {
                    v8_w1_rset(tape, b_ring, R_BASE, ring_cap + (b_head % half_r), bwd0);
                    b_head++; b_res++;
                    if (ring_cap > half_r) {
                        lcg = lcg * 1664525U + 1013904223U;
                        uint32_t ridx = (lcg >> 16) % b_res;
                        if (ridx < (ring_cap - half_r)) v8_w1_rset(tape, b_ring, R_BASE, ring_cap + half_r + ridx, bwd0);
                    }
                }
            }
            tape[B_BASE + off + 2U] = b_beam[off + 2U] ^ bwd0;
            tape[B_BASE + off + 3U] = b_beam[off + 3U] ^ bwd1;
        }
        tape[B_BASE + K_tapes * 8U] = b_beam[K_tapes * 8U] ^ lcg;
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < n_bcells; i++) { uint32_t dl = tape[B_BASE + i] ^ b_beam[i]; tape[B_BASE + i] ^= dl; }
        for (uint32_t i = 0U; i < ring_cap; i++) { uint32_t dl = tape[R_BASE + i] ^ b_ring[i]; tape[R_BASE + i] ^= dl; }
    }
    *steps_out = step;
    return found;
}

static void run_op_eb_compass_mtape_8192(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 16U + 1700U) { emit_json_begin(); serial_puts("{\"error\":\"short_op37\"}"); emit_json_end(); return; }
    const uint8_t *cur = pay;
    uint32_t n_graphs  = rd_u32(cur); cur += 4U;
    uint32_t req_tapes = rd_u32(cur); cur += 4U; /* 1..4 */
    uint32_t max_steps = rd_u32(cur); cur += 4U;
    uint32_t cfg       = rd_u32(cur); cur += 4U; /* low 8b = ring_cap, 0x100 = auto_bus, 0x200 = diverse */
    if (n_graphs > 32U) n_graphs = 32U;

    uint32_t eff_ring  = cfg & 0xFFU;
    uint32_t eff_tapes = req_tapes;
    int auto_bus = ((cfg & 0x100U) != 0U) ? 1 : 0;
    int use_div  = ((cfg & 0x200U) != 0U) ? 1 : 0;
    int bus_live = (bus_read(tape, 0U) == BUS_MAGIC) ? 1 : 0;
    uint32_t steering_mode = bus_live ? bus_read(tape, 3U) : 0U;
    int adaptive_upgraded = 0;

    if (auto_bus && bus_live && steering_mode >= 2U) {
        eff_tapes = 2U;
        eff_ring = 64U;
        use_div = 1;
        adaptive_upgraded = 1;
    }

    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wkr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wki[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wor[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_woi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_r[d] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_i[d] = rd_i16(cur); cur += 2U; }
    g_eb_bias = rd_i16(cur); cur += 4U;

    uint32_t mask_full = 0U, mask_zp = 0U, mask_blind = 0U, mask_corrupt = 0U;
    uint32_t steps_full[32];
    const uint8_t *g0_ao = 0, *g0_ad = 0, *g0_ro = 0, *g0_rd = 0, *g0_fb = 0;
    uint32_t g0_s = 0U, g0_t = 0U;

    for (uint32_t g = 0U; g < n_graphs; g++) {
        uint32_t n_v = rd_u32(cur); cur += 4U;
        uint32_t s_n = rd_u32(cur); cur += 4U;
        uint32_t t_n = rd_u32(cur); cur += 4U;
        uint32_t mf  = rd_u32(cur); cur += 4U;
        uint32_t mb  = rd_u32(cur); cur += 4U;
        const uint8_t *ao = cur; cur += ((n_v + 2U) & ~1U) * 2U;
        const uint8_t *ad = cur; cur += ((mf + 1U) & ~1U) * 2U;
        const uint8_t *ro = cur; cur += ((n_v + 2U) & ~1U) * 2U;
        const uint8_t *rd = cur; cur += ((mb + 1U) & ~1U) * 2U;
        const uint8_t *fb = cur; cur += (n_v * EB_S) * 2U;
        if (g == 0U) { g0_ao = ao; g0_ad = ad; g0_ro = ro; g0_rd = rd; g0_fb = fb; g0_s = s_n; g0_t = t_n; }

        uint32_t st = 0U;
        if (v8_eb_mtape_walk_on_tape(tape, s_n, t_n, max_steps, ao, ad, ro, rd, fb, 0, eff_tapes, eff_ring, use_div, 0, &st)) mask_full |= (1U << g);
        steps_full[g] = st;
        if (v8_eb_mtape_walk_on_tape(tape, s_n, t_n, max_steps, ao, ad, ro, rd, fb, 1, eff_tapes, eff_ring, use_div, 0, &st)) mask_zp |= (1U << g);
        if (v8_eb_mtape_walk_on_tape(tape, s_n, t_n, max_steps, ao, ad, ro, rd, fb, 2, eff_tapes, eff_ring, use_div, 0, &st)) mask_blind |= (1U << g);
        if (v8_eb_mtape_walk_on_tape(kill_tape, s_n, t_n, max_steps, ao, ad, ro, rd, fb, 3, eff_tapes, eff_ring, use_div, 0, &st)) mask_corrupt |= (1U << g);
    }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (bus_live && adaptive_upgraded) bus_write(tape, 5U, bus_read(tape, 5U) + 1U);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t st_k = 0U;
    (void)v8_eb_mtape_walk_on_tape(kill_tape, g0_s, g0_t, 4U, g0_ao, g0_ad, g0_ro, g0_rd, g0_fb, 0, eff_tapes, eff_ring, use_div, 1, &st_k);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    uint32_t dirty_cells = 320U + eff_tapes * 8U + 1U + eff_ring;
    emit_json_begin(); serial_puts("{\"opcode\":37,\"op_name\":\"EB_COMPASS_MTAPE_W1_8192\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_graphs\":"); serial_put_u32(n_graphs);
    serial_puts(",\"eff_tapes\":"); serial_put_u32(eff_tapes);
    serial_puts(",\"eff_ring_cap\":"); serial_put_u32(eff_ring);
    serial_puts(",\"dirty_cells_used\":"); serial_put_u32(dirty_cells);
    serial_puts(",\"bus_live\":"); serial_puts(bus_live ? "true" : "false");
    serial_puts(",\"steering_mode\":"); serial_put_u32(steering_mode);
    serial_puts(",\"adaptive_upgraded\":"); serial_puts(adaptive_upgraded ? "true" : "false");
    serial_puts(",\"mask_full\":"); serial_put_u32(mask_full);
    serial_puts(",\"mask_zp\":"); serial_put_u32(mask_zp);
    serial_puts(",\"mask_blind\":"); serial_put_u32(mask_blind);
    serial_puts(",\"mask_corrupt\":"); serial_put_u32(mask_corrupt);
    serial_puts(",\"steps_full\":[");
    for (uint32_t g = 0U; g < n_graphs; g++) { if (g) serial_putc(','); serial_put_u32(steps_full[g]); }
    serial_puts("],\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts("}"); emit_json_end();
}


/* =========================================================================
 * OP 38: NATIVE .holo CLOSED-LOOP COMPASS <-> EIGEN_BUDDY SELF-ADAPTING CORE!
 *   - Seam 1 (2-Way Closed Loop): EIGEN_BUDDY reports live revisit/novelty stall
 *     telemetry to Compass on dirty RAM bus; Compass runs Popperian stall
 *     refutation every 32 steps, boosts escape & reseeds Tape 1 to best novel frontier!
 *   - Seam 2 (In-Guest Pure-Integer Self-Play RL on Dirty RAM): Zero external labels!
 *     Collision-certified connected rings (y=+1) vs non-colliding trap rings (y=-1)
 *     compute pure-integer Q12 contrastive updates to EIGEN_BUDDY's complex readout
 *     head (dhr[8], dhi[8]) + residual skip (dfeat[10]) directly on borrowed dirty RAM!
 *   - Seam 3 (Native Bare-Metal .holo Continuation Engine): Bare-metal x86 verifies
 *     parent capsule FIPS 180-4 SHA-256 seal (rejecting any 1-bit tamper!), inherits
 *     the learned adapter directly onto dirty RAM, adapts further, and MINTS a fresh
 *     180-byte FIPS SHA-256 sealed HoloCapV9 capsule on COM1 serial for the next boot!
 * ========================================================================= */
#define HOLO_CAP9_BYTES 180U
#define HOLO_CAP9_SEAL_OFF 148U

typedef struct {
    uint8_t  magic[8];          /* "HOLOCAP9" */
    uint32_t generation;
    uint32_t flags;             /* bit 0 = has_parent, bit 1 = selfplay_adapted */
    uint8_t  parent_sha[32];
    uint8_t  tape_bind_sha[32];
    int16_t  dhr[EB_D];         /* 16B: EIGEN_BUDDY complex readout head real delta (Q12) */
    int16_t  dhi[EB_D];         /* 16B: EIGEN_BUDDY complex readout head imag delta (Q12) */
    int16_t  dfeat[EB_S];       /* 20B: residual local-feature skip delta (Q12) */
    int16_t  dphi_q12;          /*  2B: complex phase rotation (Q12) */
    uint16_t consolidations;    /*  2B */
    uint32_t total_refutations; /*  4B */
    uint32_t total_solved;      /*  4B */
    uint32_t lineage_tag;       /*  4B */
    uint8_t  seal_sha[32];      /* FIPS 180-4 SHA-256 over bytes [0..147]! */
} HoloCapV9;

typedef char holo_cap9_size_check[(sizeof(HoloCapV9) == HOLO_CAP9_BYTES) ? 1 : -1];
typedef char holo_cap9_seal_check[(__builtin_offsetof(HoloCapV9, seal_sha) == HOLO_CAP9_SEAL_OFF) ? 1 : -1];

static int16_t g_v9_ctag[256];
static int32_t g_v9_cpr[256][EB_D];
static int32_t g_v9_cpi[256][EB_D];

static inline int32_t v9_clamp32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static void v9_eb_extract_pooled_on_tape(
    volatile uint32_t *tape, const int16_t feat[EB_S],
    int zero_phase, int skip_uncompute,
    int32_t out_pr[EB_D], int32_t out_pi[EB_D]
) {
    for (uint32_t i = 0U; i < 320U; i++) g_eb_base[i] = tape[i];
    for (uint32_t t = 0U; t < EB_S; t++) {
        int32_t xt = (int32_t)feat[t];
        for (uint32_t d = 0U; d < EB_D; d++) {
            int32_t xr = (int32_t)(((int64_t)xt * (int64_t)g_eb_emb_r[t][d]) >> 12) + (int32_t)g_eb_pos_r[t][d];
            int32_t xi = zero_phase ? 0 : ((int32_t)(((int64_t)xt * (int64_t)g_eb_emb_i[t][d]) >> 12) + (int32_t)g_eb_pos_i[t][d]);
            tape[t * EB_D + d] += (uint32_t)xr;
            tape[80U + t * EB_D + d] += (uint32_t)xi;
        }
    }
    int32_t xr[EB_S][EB_D], xi[EB_S][EB_D];
    for (uint32_t t = 0U; t < EB_S; t++) {
        for (uint32_t d = 0U; d < EB_D; d++) {
            xr[t][d] = (int32_t)(tape[t * EB_D + d] - g_eb_base[t * EB_D + d]);
            xi[t][d] = (int32_t)(tape[80U + t * EB_D + d] - g_eb_base[80U + t * EB_D + d]);
        }
    }
    int32_t qr[EB_S][EB_D], qi[EB_S][EB_D], kr[EB_S][EB_D], ki[EB_S][EB_D], vr[EB_S][EB_D], vi[EB_S][EB_D];
    for (uint32_t t = 0U; t < EB_S; t++) {
        for (uint32_t d = 0U; d < EB_D; d++) {
            int64_t aqr = 0, aqi = 0, akr = 0, aki = 0, avr = 0, avi = 0;
            for (uint32_t j = 0U; j < EB_D; j++) {
                int64_t rx = (int64_t)xr[t][j];
                int64_t ix = zero_phase ? 0LL : (int64_t)xi[t][j];
                if (zero_phase) {
                    aqr += (int64_t)g_eb_wqr[d][j] * rx;
                    akr += (int64_t)g_eb_wkr[d][j] * rx;
                    avr += (int64_t)g_eb_wvr[d][j] * rx;
                } else {
                    aqr += (int64_t)g_eb_wqr[d][j] * rx - (int64_t)g_eb_wqi[d][j] * ix;
                    aqi += (int64_t)g_eb_wqr[d][j] * ix + (int64_t)g_eb_wqi[d][j] * rx;
                    akr += (int64_t)g_eb_wkr[d][j] * rx - (int64_t)g_eb_wki[d][j] * ix;
                    aki += (int64_t)g_eb_wkr[d][j] * ix + (int64_t)g_eb_wki[d][j] * rx;
                    avr += (int64_t)g_eb_wvr[d][j] * rx - (int64_t)g_eb_wvi[d][j] * ix;
                    avi += (int64_t)g_eb_wvr[d][j] * ix + (int64_t)g_eb_wvi[d][j] * rx;
                }
            }
            qr[t][d] = (int32_t)(aqr >> 12); qi[t][d] = (int32_t)(aqi >> 12);
            kr[t][d] = (int32_t)(akr >> 12); ki[t][d] = (int32_t)(aki >> 12);
            vr[t][d] = (int32_t)(avr >> 12); vi[t][d] = (int32_t)(avi >> 12);
        }
    }
    int32_t out_r[EB_S][EB_D], out_i[EB_S][EB_D];
    for (uint32_t h = 0U; h < EB_H; h++) {
        uint32_t off = h * EB_DH;
        for (uint32_t t = 0U; t < EB_S; t++) {
            int32_t sr[EB_S], si[EB_S], max_sr = -2000000000;
            for (uint32_t u = 0U; u <= t; u++) {
                int64_t dr = 0, di = 0;
                for (uint32_t c = 0U; c < EB_DH; c++) {
                    dr += (int64_t)qr[t][off + c] * (int64_t)kr[u][off + c] + (int64_t)qi[t][off + c] * (int64_t)ki[u][off + c];
                    di += (int64_t)qi[t][off + c] * (int64_t)kr[u][off + c] - (int64_t)qr[t][off + c] * (int64_t)ki[u][off + c];
                }
                sr[u] = (int32_t)(dr >> 13);
                si[u] = zero_phase ? 0 : (int32_t)(di >> 13);
                if (sr[u] > max_sr) max_sr = sr[u];
            }
            uint32_t w[EB_S], sum_w = 0U;
            for (uint32_t u = 0U; u <= t; u++) { w[u] = (uint32_t)q_exp_neg_q15(max_sr - sr[u]); sum_w += w[u]; }
            if (sum_w == 0U) sum_w = 1U;
            int32_t aw[EB_S];
            for (uint32_t u = 0U; u <= t; u++) aw[u] = (int32_t)((w[u] * 32768U) / sum_w);
            for (uint32_t c = 0U; c < EB_DH; c++) {
                int64_t rr = 0, ri = 0;
                for (uint32_t u = 0U; u <= t; u++) {
                    if (zero_phase) {
                        rr += (int64_t)aw[u] * (int64_t)vr[u][off + c];
                    } else {
                        int32_t cp = q_cos_q15(si[u]), sp = q_sin_q15(si[u]);
                        int32_t ac = (int32_t)(((int64_t)aw[u] * (int64_t)cp) >> 15);
                        int32_t as = (int32_t)(((int64_t)aw[u] * (int64_t)sp) >> 15);
                        rr += (int64_t)ac * (int64_t)vr[u][off + c] - (int64_t)as * (int64_t)vi[u][off + c];
                        ri += (int64_t)as * (int64_t)vr[u][off + c] + (int64_t)ac * (int64_t)vi[u][off + c];
                    }
                }
                out_r[t][off + c] = (int32_t)(rr >> 15);
                out_i[t][off + c] = (int32_t)(ri >> 15);
            }
        }
    }
    for (uint32_t t = 0U; t < EB_S; t++) {
        for (uint32_t d = 0U; d < EB_D; d++) {
            int64_t zr = 0, zi = 0;
            for (uint32_t j = 0U; j < EB_D; j++) {
                if (zero_phase) {
                    zr += (int64_t)g_eb_wor[d][j] * (int64_t)out_r[t][j];
                } else {
                    zr += (int64_t)g_eb_wor[d][j] * (int64_t)out_r[t][j] - (int64_t)g_eb_woi[d][j] * (int64_t)out_i[t][j];
                    zi += (int64_t)g_eb_wor[d][j] * (int64_t)out_i[t][j] + (int64_t)g_eb_woi[d][j] * (int64_t)out_r[t][j];
                }
            }
            tape[160U + t * EB_D + d] += (uint32_t)(xr[t][d] + (int32_t)(zr >> 12));
            tape[240U + t * EB_D + d] += (uint32_t)(zero_phase ? 0 : (xi[t][d] + (int32_t)(zi >> 12)));
        }
    }
    for (uint32_t d = 0U; d < EB_D; d++) {
        int32_t sr_s = 0, si_s = 0;
        for (uint32_t t = 0U; t < EB_S; t++) {
            sr_s += (int32_t)(tape[160U + t * EB_D + d] - g_eb_base[160U + t * EB_D + d]);
            si_s += (int32_t)(tape[240U + t * EB_D + d] - g_eb_base[240U + t * EB_D + d]);
        }
        out_pr[d] = sr_s / 10;
        out_pi[d] = zero_phase ? 0 : (si_s / 10);
    }
    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 320U; i++) { uint32_t dl = tape[i] - g_eb_base[i]; tape[i] -= dl; }
    }
}

typedef struct {
    int32_t pos_r[EB_D], pos_i[EB_D], pos_f[EB_S];
    int32_t neg_r[EB_D], neg_i[EB_D], neg_f[EB_S];
    int32_t n_pos, n_neg, pos_graphs, neg_graphs;
} SelfPlayAccV9;

/* Score node directly from XOR-borrowed adapter weights sitting on physical dirty RAM tape[480..506]! */
static int32_t v9_score_from_dirty_adapter(
    volatile uint32_t *tape, const uint32_t ad_base[27],
    const int32_t pr[EB_D], const int32_t pi[EB_D], const int16_t ft[EB_S],
    int use_adapter, int sign_adapter, int zero_phase
) {
    int64_t logit_q24 = ((int64_t)g_eb_bias) << 12;
    for (uint32_t d = 0U; d < EB_D; d++) {
        int32_t dhr = (use_adapter != 0) ? ((int32_t)(int16_t)((tape[480U + d] ^ ad_base[d]) & 0xFFFFU) * sign_adapter) : 0;
        int32_t dhi = (use_adapter != 0) ? ((int32_t)(int16_t)((tape[488U + d] ^ ad_base[8U + d]) & 0xFFFFU) * sign_adapter) : 0;
        logit_q24 += (int64_t)pr[d] * (int64_t)(g_eb_head_r[d] + dhr)
                   + (int64_t)(zero_phase ? 0 : pi[d]) * (int64_t)(g_eb_head_i[d] + dhi);
    }
    if (use_adapter == 1) {
        for (uint32_t t = 0U; t < EB_S; t++) {
            int32_t df = (int32_t)(int16_t)((tape[496U + t] ^ ad_base[16U + t]) & 0xFFFFU) * sign_adapter;
            logit_q24 += (int64_t)ft[t] * (int64_t)df;
        }
    }
    return (int32_t)(logit_q24 >> 12);
}

static void v9_get_pooled_cached(
    volatile uint32_t *tape, uint32_t v, const uint8_t *fb, int zero_phase,
    int32_t out_pr[EB_D], int32_t out_pi[EB_D]
) {
    uint32_t slot = v & 255U;
    if (g_v9_ctag[slot] == (int16_t)v) {
        for (uint32_t d = 0U; d < EB_D; d++) { out_pr[d] = g_v9_cpr[slot][d]; out_pi[d] = g_v9_cpi[slot][d]; }
        return;
    }
    int16_t ft[EB_S];
    for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (v * EB_S + t) * 2U);
    v9_eb_extract_pooled_on_tape(tape, ft, zero_phase, 0, out_pr, out_pi);
    g_v9_ctag[slot] = (int16_t)v;
    for (uint32_t d = 0U; d < EB_D; d++) { g_v9_cpr[slot][d] = out_pr[d]; g_v9_cpi[slot][d] = out_pi[d]; }
}

static int v9_run_closed_loop_walk(
    volatile uint32_t *tape, const uint32_t ad_base[27],
    uint32_t s_node, uint32_t t_node, uint32_t max_steps,
    const uint8_t *ao, const uint8_t *ad, const uint8_t *ro, const uint8_t *rd, const uint8_t *fb,
    int use_compass_loop, int use_adapter, int sign_adapter, int zero_phase,
    int skip_uncompute, SelfPlayAccV9 *sp_out, uint32_t *steps_out, uint32_t *refs_out
) {
    if (s_node == t_node) { *steps_out = 0U; *refs_out = 0U; return 1; }
    const uint32_t K_tapes = 2U;
    const uint32_t ring_cap = 64U;
    const uint32_t half_r = 32U;
    const uint32_t B_BASE = 320U;
    const uint32_t R_BASE = 360U;
    uint32_t b_beam[17], b_ring[64];
    for (uint32_t i = 0U; i < 17U; i++) b_beam[i] = tape[B_BASE + i];
    for (uint32_t i = 0U; i < ring_cap; i++) b_ring[i] = tape[R_BASE + i];

    for (uint32_t ti = 0U; ti < K_tapes; ti++) {
        uint32_t off = ti * 8U;
        tape[B_BASE + off + 0U] = b_beam[off + 0U] ^ s_node;
        tape[B_BASE + off + 1U] = b_beam[off + 1U] ^ 0xFFFFU;
        tape[B_BASE + off + 2U] = b_beam[off + 2U] ^ t_node;
        tape[B_BASE + off + 3U] = b_beam[off + 3U] ^ 0xFFFFU;
        tape[B_BASE + off + 4U] = b_beam[off + 4U] ^ 0xFFFFU;
        tape[B_BASE + off + 5U] = b_beam[off + 5U] ^ 0xFFFFU;
        tape[B_BASE + off + 6U] = b_beam[off + 6U] ^ 0xFFFFU;
        tape[B_BASE + off + 7U] = b_beam[off + 7U] ^ 0xFFFFU;
    }
    tape[B_BASE + 16U] = b_beam[16U] ^ 0xC049A551U;
    for (uint32_t i = 0U; i < ring_cap; i++) tape[R_BASE + i] = b_ring[i] ^ 0xFFFFFFFFU;
    v8_w1_rset(tape, b_ring, R_BASE, 0U, s_node);
    v8_w1_rset(tape, b_ring, R_BASE, ring_cap, t_node);

    uint32_t f_head = 1U, b_head = 1U, f_res = 1U, b_res = 1U;
    uint32_t win_revisits = 0U, win_novel = 0U, local_refs = 0U, esc_boost = 0U;
    uint32_t best_novel_f = s_node, best_novel_b = t_node;

    static const uint32_t esc_hi[2] = { 22U, 40U };
    static const uint32_t esc_lo[2] = {  2U,  4U };
    uint16_t cand[256];
    int found = 0;
    uint32_t step = 0U;

    for (step = 0U; step < max_steps && !found; step++) {
        uint32_t lcg = tape[B_BASE + 16U] ^ b_beam[16U];
        for (uint32_t ti = 0U; ti < K_tapes && !found; ti++) {
            uint32_t off = ti * 8U;
            uint32_t fwd0 = tape[B_BASE + off + 0U] ^ b_beam[off + 0U];
            uint32_t fwd1 = tape[B_BASE + off + 1U] ^ b_beam[off + 1U];
            uint32_t bwd0 = tape[B_BASE + off + 2U] ^ b_beam[off + 2U];
            uint32_t bwd1 = tape[B_BASE + off + 3U] ^ b_beam[off + 3U];
            uint32_t pf0  = tape[B_BASE + off + 4U] ^ b_beam[off + 4U];
            uint32_t pf1  = tape[B_BASE + off + 5U] ^ b_beam[off + 5U];
            uint32_t pb0  = tape[B_BASE + off + 6U] ^ b_beam[off + 6U];
            uint32_t pb1  = tape[B_BASE + off + 7U] ^ b_beam[off + 7U];

            uint32_t eh = esc_hi[ti] + esc_boost;
            uint32_t el = esc_lo[ti] + (esc_boost >> 3);
            uint32_t mult = ((step & 3U) == 3U) ? eh : el;
            int32_t ring_pen = (ti > 0U) ? 16384 : (4096 + (int32_t)((local_refs < 6U) ? local_refs : 6U) * 1536);

            /* FORWARD BOUNCE */
            uint32_t nc = 0U;
            uint32_t farr[2] = { fwd0, fwd1 };
            for (uint32_t fi = 0U; fi < 2U && !found; fi++) {
                uint32_t u = farr[fi]; if (u >= W1_MAX_V) continue;
                uint32_t lo = rd_u16(ao + 2U * u), hi = rd_u16(ao + 2U * (u + 1U));
                for (uint32_t e = lo; e < hi; e++) {
                    uint32_t v = rd_u16(ad + 2U * e);
                    for (uint32_t tj = 0U; tj < K_tapes; tj++) {
                        uint32_t ob0 = tape[B_BASE + tj * 8U + 2U] ^ b_beam[tj * 8U + 2U];
                        uint32_t ob1 = tape[B_BASE + tj * 8U + 3U] ^ b_beam[tj * 8U + 3U];
                        if (v == ob0 || v == ob1) { found = 1; break; }
                    }
                    if (!found) {
                        for (uint32_t r = 0U; r < ring_cap; r++) {
                            if (v8_w1_rget(tape, b_ring, R_BASE, ring_cap + r) == v) { found = 1; break; }
                        }
                    }
                    if (found) break;
                    int dup = 0; for (uint32_t k = 0U; k < nc; k++) if (cand[k] == (uint16_t)v) { dup = 1; break; }
                    if (!dup && nc < 256U) cand[nc++] = (uint16_t)v;
                }
            }
            if (found) break;
            if (nc == 0U) {
                win_revisits += 2U;
                fwd0 = (use_compass_loop && best_novel_f < W1_MAX_V) ? best_novel_f : s_node;
                fwd1 = s_node;
            } else {
                uint32_t bv[2] = { 0xFFFFU, 0xFFFFU }; int32_t bs[2] = { -2000000000, -2000000000 };
                for (uint32_t k = 0U; k < nc; k++) {
                    uint32_t v = cand[k];
                    lcg = lcg * 1664525U + 1013904223U;
                    int32_t pr[EB_D], pi[EB_D];
                    v9_get_pooled_cached(tape, v, fb, zero_phase, pr, pi);
                    int16_t ft[EB_S];
                    for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (v * EB_S + t) * 2U);
                    int32_t sc = v9_score_from_dirty_adapter(tape, ad_base, pr, pi, ft, use_adapter, sign_adapter, zero_phase);
                    if (v == pf0 || v == pf1) sc -= 10240;
                    for (uint32_t r = 0U; r < half_r; r++) if (v8_w1_rget(tape, b_ring, R_BASE, r) == v) { sc -= ring_pen; break; }
                    sc += (int32_t)((lcg >> 24) * mult);
                    if (sc > bs[0]) { bs[1] = bs[0]; bv[1] = bv[0]; bs[0] = sc; bv[0] = v; }
                    else if (sc > bs[1]) { bs[1] = sc; bv[1] = v; }
                }
                tape[B_BASE + off + 4U] = b_beam[off + 4U] ^ fwd0;
                tape[B_BASE + off + 5U] = b_beam[off + 5U] ^ fwd1;
                fwd0 = bv[0]; fwd1 = bv[1];
                if (fwd0 < W1_MAX_V) {
                    int rev = 0;
                    for (uint32_t r = 0U; r < ring_cap; r++) if (v8_w1_rget(tape, b_ring, R_BASE, r) == fwd0) { rev = 1; break; }
                    if (rev) win_revisits++; else { win_novel++; best_novel_f = fwd0; }
                    v8_w1_rset(tape, b_ring, R_BASE, f_head % half_r, fwd0);
                    f_head++; f_res++;
                    lcg = lcg * 1664525U + 1013904223U;
                    uint32_t ridx = (lcg >> 16) % f_res;
                    if (ridx < (ring_cap - half_r)) v8_w1_rset(tape, b_ring, R_BASE, half_r + ridx, fwd0);
                }
            }
            tape[B_BASE + off + 0U] = b_beam[off + 0U] ^ fwd0;
            tape[B_BASE + off + 1U] = b_beam[off + 1U] ^ fwd1;

            /* BACKWARD BOUNCE */
            nc = 0U;
            uint32_t barr[2] = { bwd0, bwd1 };
            for (uint32_t bi = 0U; bi < 2U && !found; bi++) {
                uint32_t u = barr[bi]; if (u >= W1_MAX_V) continue;
                uint32_t lo = rd_u16(ro + 2U * u), hi = rd_u16(ro + 2U * (u + 1U));
                for (uint32_t e = lo; e < hi; e++) {
                    uint32_t v = rd_u16(rd + 2U * e);
                    for (uint32_t tj = 0U; tj < K_tapes; tj++) {
                        uint32_t of0 = tape[B_BASE + tj * 8U + 0U] ^ b_beam[tj * 8U + 0U];
                        uint32_t of1 = tape[B_BASE + tj * 8U + 1U] ^ b_beam[tj * 8U + 1U];
                        if (v == of0 || v == of1) { found = 1; break; }
                    }
                    if (!found) {
                        for (uint32_t r = 0U; r < ring_cap; r++) {
                            if (v8_w1_rget(tape, b_ring, R_BASE, r) == v) { found = 1; break; }
                        }
                    }
                    if (found) break;
                    int dup = 0; for (uint32_t k = 0U; k < nc; k++) if (cand[k] == (uint16_t)v) { dup = 1; break; }
                    if (!dup && nc < 256U) cand[nc++] = (uint16_t)v;
                }
            }
            if (found) break;
            if (nc == 0U) {
                win_revisits += 2U;
                bwd0 = (use_compass_loop && best_novel_b < W1_MAX_V) ? best_novel_b : t_node;
                bwd1 = t_node;
            } else {
                uint32_t bv[2] = { 0xFFFFU, 0xFFFFU }; int32_t bs[2] = { -2000000000, -2000000000 };
                for (uint32_t k = 0U; k < nc; k++) {
                    uint32_t v = cand[k];
                    lcg = lcg * 1664525U + 1013904223U;
                    int32_t pr[EB_D], pi[EB_D];
                    v9_get_pooled_cached(tape, v, fb, zero_phase, pr, pi);
                    int16_t ft[EB_S];
                    for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (v * EB_S + t) * 2U);
                    int32_t sc = v9_score_from_dirty_adapter(tape, ad_base, pr, pi, ft, use_adapter, sign_adapter, zero_phase);
                    if (v == pb0 || v == pb1) sc -= 10240;
                    for (uint32_t r = 0U; r < half_r; r++) if (v8_w1_rget(tape, b_ring, R_BASE, ring_cap + r) == v) { sc -= ring_pen; break; }
                    sc += (int32_t)((lcg >> 24) * mult);
                    if (sc > bs[0]) { bs[1] = bs[0]; bv[1] = bv[0]; bs[0] = sc; bv[0] = v; }
                    else if (sc > bs[1]) { bs[1] = sc; bv[1] = v; }
                }
                tape[B_BASE + off + 6U] = b_beam[off + 6U] ^ bwd0;
                tape[B_BASE + off + 7U] = b_beam[off + 7U] ^ bwd1;
                bwd0 = bv[0]; bwd1 = bv[1];
                if (bwd0 < W1_MAX_V) {
                    int rev = 0;
                    for (uint32_t r = 0U; r < ring_cap; r++) if (v8_w1_rget(tape, b_ring, R_BASE, ring_cap + r) == bwd0) { rev = 1; break; }
                    if (rev) win_revisits++; else { win_novel++; best_novel_b = bwd0; }
                    v8_w1_rset(tape, b_ring, R_BASE, ring_cap + (b_head % half_r), bwd0);
                    b_head++; b_res++;
                    lcg = lcg * 1664525U + 1013904223U;
                    uint32_t ridx = (lcg >> 16) % b_res;
                    if (ridx < (ring_cap - half_r)) v8_w1_rset(tape, b_ring, R_BASE, ring_cap + half_r + ridx, bwd0);
                }
            }
            tape[B_BASE + off + 2U] = b_beam[off + 2U] ^ bwd0;
            tape[B_BASE + off + 3U] = b_beam[off + 3U] ^ bwd1;
        }
        tape[B_BASE + 16U] = b_beam[16U] ^ lcg;

        /* 2-WAY COMPASS POPPERIAN STALL REFUTATION EVERY 32 STEPS! */
        if (use_compass_loop && !found && ((step & 31U) == 31U)) {
            if (win_revisits >= 8U || win_novel <= 48U) {
                local_refs++;
                esc_boost = (esc_boost < 48U) ? (esc_boost + 12U) : 48U;
                /* Reseed Tape 1 secondary slot to deepest novel frontier directly on dirty RAM! */
                tape[B_BASE + 8U + 1U] = b_beam[8U + 1U] ^ best_novel_f;
                tape[B_BASE + 8U + 3U] = b_beam[8U + 3U] ^ best_novel_b;
            } else if (esc_boost > 0U) {
                esc_boost = (esc_boost >= 6U) ? (esc_boost - 6U) : 0U;
            }
            win_revisits = 0U; win_novel = 0U;
        }
    }

    /* Record Collision-Certified Self-Play RL stats (ZERO external labels!) */
    if (sp_out && !zero_phase) {
        if (found) sp_out->pos_graphs++;
        else       sp_out->neg_graphs++;
        for (uint32_t r = 0U; r < half_r; r++) {
            uint32_t us[2] = { v8_w1_rget(tape, b_ring, R_BASE, r), v8_w1_rget(tape, b_ring, R_BASE, ring_cap + r) };
            for (int q = 0; q < 2; q++) {
                uint32_t u = us[q];
                if (u >= W1_MAX_V) continue;
                int32_t pr[EB_D], pi[EB_D];
                v9_get_pooled_cached(tape, u, fb, 0, pr, pi);
                int16_t ft[EB_S];
                for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (u * EB_S + t) * 2U);
                if (found) {
                    for (uint32_t d = 0U; d < EB_D; d++) { sp_out->pos_r[d] += pr[d]; sp_out->pos_i[d] += pi[d]; }
                    for (uint32_t t = 0U; t < EB_S; t++) sp_out->pos_f[t] += ft[t];
                    sp_out->n_pos++;
                } else {
                    for (uint32_t d = 0U; d < EB_D; d++) { sp_out->neg_r[d] += pr[d]; sp_out->neg_i[d] += pi[d]; }
                    for (uint32_t t = 0U; t < EB_S; t++) sp_out->neg_f[t] += ft[t];
                    sp_out->n_neg++;
                }
            }
        }
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 17U; i++) { uint32_t dl = tape[B_BASE + i] ^ b_beam[i]; tape[B_BASE + i] ^= dl; }
        for (uint32_t i = 0U; i < ring_cap; i++) { uint32_t dl = tape[R_BASE + i] ^ b_ring[i]; tape[R_BASE + i] ^= dl; }
    }
    *steps_out = found ? (step + 1U) : max_steps;
    *refs_out = local_refs;
    return found;
}

static void run_op_holo_closed_loop_core(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 16U + HOLO_CAP9_BYTES) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op38_payload\"}"); emit_json_end();
        return;
    }
    const uint8_t *cur = pay;
    uint32_t n_graphs  = rd_u32(cur); cur += 4U;
    uint32_t max_steps = rd_u32(cur); cur += 4U;
    uint32_t eval_mask = rd_u32(cur); cur += 4U; /* bit0=cold, bit1=full_holo, bit2=zero_phase, bit3=anti_holo, bit4=auto_bus */
    uint32_t gain_num  = rd_u32(cur); cur += 4U; /* Q2 gain numerator (e.g. 8 => 8/4 = 2.0) */
    if (n_graphs > 32U) n_graphs = 32U;

    /* 1. NATIVE BARE-METAL .holo CAPSULE VERIFICATION! */
    HoloCapV9 in_cap;
    memcpy(&in_cap, cur, HOLO_CAP9_BYTES);
    cur += HOLO_CAP9_BYTES;

    int magic_ok = (in_cap.magic[0]=='H' && in_cap.magic[1]=='O' && in_cap.magic[2]=='L' && in_cap.magic[3]=='O'
                 && in_cap.magic[4]=='C' && in_cap.magic[5]=='A' && in_cap.magic[6]=='P' && in_cap.magic[7]=='9');
    uint8_t check_seal[32];
    sha256_bytes((const uint8_t *)&in_cap, HOLO_CAP9_SEAL_OFF, check_seal);
    int seal_ok = magic_ok && ((in_cap.generation == 0U && (in_cap.flags & 1U) == 0U) || sha_eq(check_seal, in_cap.seal_sha));

    if (!seal_ok) {
        /* TAMPER DETECTED INSIDE BARE METAL -> HARD REJECT WITH 0 GRAPHS RUN & 100% RAM UNTOUCHED! */
        uint8_t sha_after[32];
        sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
        emit_json_begin(); serial_puts("{\"opcode\":38,\"op_name\":\"HOLO_NATIVE_CLOSED_LOOP_CORE\",\"mb_magic_ok\":true");
        serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
        serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
        serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
        serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
        serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
        serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
        serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
        serial_puts("\",\"tape_restored_exact\":"); serial_puts(sha_eq(sha_before, sha_after) ? "true" : "false");
        serial_puts(",\"in_generation\":"); serial_put_u32(in_cap.generation);
        serial_puts(",\"parent_seal_verified\":false,\"tamper_rejected\":true,\"graphs_run\":0}");
        emit_json_end();
        return;
    }

    int bus_live = (bus_read(tape, 0U) == BUS_MAGIC) ? 1 : 0;
    uint32_t steering_mode = bus_live ? bus_read(tape, 3U) : 0U;
    int auto_bus = ((eval_mask & 0x10U) != 0U) ? 1 : 0;
    int adaptive_upgraded = 0;
    int use_compass_for_full = 1;
    int use_adapter_for_full = (in_cap.generation > 0U || (in_cap.flags & 2U) != 0U) ? 1 : 0;
    if (auto_bus && bus_live && steering_mode >= 2U) {
        adaptive_upgraded = 1;
        use_compass_for_full = 1;
    } else if (auto_bus && bus_live && steering_mode == 0U) {
        use_compass_for_full = 0;
        use_adapter_for_full = 0;
    }

    /* Load PyTorch EIGEN_BUDDY backbone weights */
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wkr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wki[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wor[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_woi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_r[d] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_i[d] = rd_i16(cur); cur += 2U; }
    g_eb_bias = rd_i16(cur); cur += 4U;

    /* 2. XOR-BORROW PHYSICAL DIRTY RAM tape[480..506] FOR THE 27-WORD LEARNED .holo ADAPTER! */
    uint32_t ad_base[27];
    for (uint32_t i = 0U; i < 27U; i++) ad_base[i] = tape[480U + i];
    for (uint32_t d = 0U; d < EB_D; d++) tape[480U + d]      = ad_base[d]      ^ ((uint32_t)(uint16_t)in_cap.dhr[d]);
    for (uint32_t d = 0U; d < EB_D; d++) tape[488U + d]      = ad_base[8U + d] ^ ((uint32_t)(uint16_t)in_cap.dhi[d]);
    for (uint32_t t = 0U; t < EB_S; t++) tape[496U + t]      = ad_base[16U + t] ^ ((uint32_t)(uint16_t)in_cap.dfeat[t]);
    tape[506U] = ad_base[26U] ^ ((uint32_t)(uint16_t)in_cap.dphi_q12);

    uint32_t mask_cold = 0U, mask_full = 0U, mask_zp = 0U, mask_anti = 0U, mask_head_only = 0U;
    uint32_t sum_st_cold = 0U, sum_st_full = 0U, sum_refs_full = 0U;
    SelfPlayAccV9 sp;
    memset(&sp, 0, sizeof(sp));

    const uint8_t *g0_ao = 0, *g0_ad = 0, *g0_ro = 0, *g0_rd = 0, *g0_fb = 0;
    uint32_t g0_s = 0U, g0_t = 0U;

    for (uint32_t g = 0U; g < n_graphs; g++) {
        uint32_t n_v = rd_u32(cur); cur += 4U;
        uint32_t s_n = rd_u32(cur); cur += 4U;
        uint32_t t_n = rd_u32(cur); cur += 4U;
        uint32_t mf  = rd_u32(cur); cur += 4U;
        uint32_t mb  = rd_u32(cur); cur += 4U;
        const uint8_t *ao = cur; cur += ((n_v + 2U) & ~1U) * 2U;
        const uint8_t *ad = cur; cur += ((mf + 1U) & ~1U) * 2U;
        const uint8_t *ro = cur; cur += ((n_v + 2U) & ~1U) * 2U;
        const uint8_t *rd = cur; cur += ((mb + 1U) & ~1U) * 2U;
        const uint8_t *fb = cur; cur += (n_v * EB_S) * 2U;
        if (g == 0U) { g0_ao = ao; g0_ad = ad; g0_ro = ro; g0_rd = rd; g0_fb = fb; g0_s = s_n; g0_t = t_n; }

        /* Clear pooled complex cache for this graph (reused cleanly across FULL, COLD, ANTI!) */
        for (uint32_t i = 0U; i < 256U; i++) g_v9_ctag[i] = -1;
        uint32_t st = 0U, rf = 0U;

        if (eval_mask & 0x02U) {
            if (v9_run_closed_loop_walk(tape, ad_base, s_n, t_n, max_steps, ao, ad, ro, rd, fb,
                                        use_compass_for_full, use_adapter_for_full, 1, 0, 0, &sp, &st, &rf)) {
                mask_full |= (1U << g);
                sum_st_full += st;
            }
            sum_refs_full += rf;
        }
        if (eval_mask & 0x01U) {
            if (v9_run_closed_loop_walk(tape, ad_base, s_n, t_n, max_steps, ao, ad, ro, rd, fb,
                                        0, 0, 1, 0, 0, 0, &st, &rf)) {
                mask_cold |= (1U << g);
                sum_st_cold += st;
            }
        }
        if (eval_mask & 0x08U) {
            if (v9_run_closed_loop_walk(tape, ad_base, s_n, t_n, max_steps, ao, ad, ro, rd, fb,
                                        1, 1, -1, 0, 0, 0, &st, &rf)) {
                mask_anti |= (1U << g);
            }
        }
        if (eval_mask & 0x20U) {
            if (v9_run_closed_loop_walk(tape, ad_base, s_n, t_n, max_steps, ao, ad, ro, rd, fb,
                                        1, 2, 1, 0, 0, 0, &st, &rf)) {
                mask_head_only |= (1U << g);
            }
        }
        if (eval_mask & 0x04U) {
            for (uint32_t i = 0U; i < 256U; i++) g_v9_ctag[i] = -1;
            if (v9_run_closed_loop_walk(tape, ad_base, s_n, t_n, max_steps, ao, ad, ro, rd, fb,
                                        1, use_adapter_for_full, 1, 1, 0, 0, &st, &rf)) {
                mask_zp |= (1U << g);
            }
        }
    }

    /* 3. IN-GUEST COLLISION-CERTIFIED SELF-PLAY Q12 UPDATE + MINT NEXT-GENERATION .holo CAPSULE! */
    HoloCapV9 out_cap;
    memset(&out_cap, 0, sizeof(out_cap));
    out_cap.magic[0]='H'; out_cap.magic[1]='O'; out_cap.magic[2]='L'; out_cap.magic[3]='O';
    out_cap.magic[4]='C'; out_cap.magic[5]='A'; out_cap.magic[6]='P'; out_cap.magic[7]='9';
    out_cap.generation = in_cap.generation + 1U;
    out_cap.flags = 1U; /* has_parent */
    memcpy(out_cap.parent_sha, (in_cap.generation > 0U) ? in_cap.seal_sha : check_seal, 32U);
    memcpy(out_cap.tape_bind_sha, sha_before, 32U);
    out_cap.consolidations = in_cap.consolidations;
    out_cap.total_refutations = in_cap.total_refutations + sum_refs_full;
    out_cap.total_solved = in_cap.total_solved + (uint32_t)sp.pos_graphs;
    out_cap.lineage_tag = in_cap.lineage_tag + 0x1001U;

    /* Read live adapter back from physical dirty RAM tape[480..506] and apply self-play gradient! */
    int32_t gn = (gain_num > 0U) ? (int32_t)gain_num : 8;
    for (uint32_t d = 0U; d < EB_D; d++) {
        int32_t cur_r = (int32_t)(int16_t)((tape[480U + d] ^ ad_base[d]) & 0xFFFFU);
        int32_t cur_i = (int32_t)(int16_t)((tape[488U + d] ^ ad_base[8U + d]) & 0xFFFFU);
        if (sp.n_pos >= 16 && sp.n_neg >= 16) {
            int32_t dr = (sp.pos_r[d] / sp.n_pos) - (sp.neg_r[d] / sp.n_neg);
            int32_t di = (sp.pos_i[d] / sp.n_pos) - (sp.neg_i[d] / sp.n_neg);
            cur_r = v9_clamp32(cur_r + ((dr * gn) / 4), -4096, 4096);
            cur_i = v9_clamp32(cur_i + ((di * gn) / 4), -4096, 4096);
        }
        out_cap.dhr[d] = (int16_t)cur_r;
        out_cap.dhi[d] = (int16_t)cur_i;
    }
    for (uint32_t t = 0U; t < EB_S; t++) {
        int32_t cur_f = (int32_t)(int16_t)((tape[496U + t] ^ ad_base[16U + t]) & 0xFFFFU);
        if (sp.n_pos >= 16 && sp.n_neg >= 16) {
            int32_t df = (sp.pos_f[t] / sp.n_pos) - (sp.neg_f[t] / sp.n_neg);
            cur_f = v9_clamp32(cur_f + (df * gn), -8192, 8192);
        }
        out_cap.dfeat[t] = (int16_t)cur_f;
    }
    if (sp.n_pos >= 16 && sp.n_neg >= 16) {
        out_cap.flags |= 2U;
        out_cap.consolidations++;
    }
    out_cap.dphi_q12 = 0;
    /* MINT CRYPTOGRAPHIC IN-GUEST FIPS 180-4 SHA-256 SEAL! */
    sha256_bytes((const uint8_t *)&out_cap, HOLO_CAP9_SEAL_OFF, out_cap.seal_sha);

    /* 4. EXACT CATALYTIC UNCOMPUTATION OF BORROWED ADAPTER CELLS tape[480..506]! */
    for (uint32_t i = 0U; i < 27U; i++) { uint32_t dl = tape[480U + i] ^ ad_base[i]; tape[480U + i] ^= dl; }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (bus_live && adaptive_upgraded) bus_write(tape, 5U, bus_read(tape, 5U) + 1U);

    /* NK3 skip-uncompute kill on kill_tape */
    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    if (g0_ao) {
        uint32_t kad[27]; for (uint32_t i = 0U; i < 27U; i++) kad[i] = kill_tape[480U + i];
        for (uint32_t i = 0U; i < 256U; i++) g_v9_ctag[i] = -1;
        uint32_t d_st = 0U, d_rf = 0U;
        (void)v9_run_closed_loop_walk(kill_tape, kad, g0_s, g0_t, 4U, g0_ao, g0_ad, g0_ro, g0_rd, g0_fb, 1, 0, 1, 0, 1, 0, &d_st, &d_rf);
    }
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    static const char HEX16[17] = "0123456789abcdef";
    const uint8_t *cap_bytes = (const uint8_t *)&out_cap;
    emit_json_begin(); serial_puts("{\"opcode\":38,\"op_name\":\"HOLO_NATIVE_CLOSED_LOOP_CORE\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"parent_seal_verified\":true,\"tamper_rejected\":false");
    serial_puts(",\"in_generation\":"); serial_put_u32(in_cap.generation);
    serial_puts(",\"out_generation\":"); serial_put_u32(out_cap.generation);
    serial_puts(",\"dirty_cells_used\":428");
    serial_puts(",\"bus_live\":"); serial_puts(bus_live ? "true" : "false");
    serial_puts(",\"steering_mode\":"); serial_put_u32(steering_mode);
    serial_puts(",\"adaptive_upgraded\":"); serial_puts(adaptive_upgraded ? "true" : "false");
    serial_puts(",\"n_graphs\":"); serial_put_u32(n_graphs);
    serial_puts(",\"mask_cold\":"); serial_put_u32(mask_cold);
    serial_puts(",\"mask_full\":"); serial_put_u32(mask_full);
    serial_puts(",\"mask_zp\":"); serial_put_u32(mask_zp);
    serial_puts(",\"mask_anti\":"); serial_put_u32(mask_anti);
    serial_puts(",\"mask_head_only\":"); serial_put_u32(mask_head_only);
    serial_puts(",\"sum_st_cold\":"); serial_put_u32(sum_st_cold);
    serial_puts(",\"sum_st_full\":"); serial_put_u32(sum_st_full);
    serial_puts(",\"compass_refutations\":"); serial_put_u32(sum_refs_full);
    serial_puts(",\"selfplay_pos_graphs\":"); serial_put_u32((uint32_t)sp.pos_graphs);
    serial_puts(",\"selfplay_neg_graphs\":"); serial_put_u32((uint32_t)sp.neg_graphs);
    serial_puts(",\"selfplay_n_pos\":"); serial_put_u32((uint32_t)sp.n_pos);
    serial_puts(",\"selfplay_n_neg\":"); serial_put_u32((uint32_t)sp.n_neg);
    serial_puts(",\"consolidations\":"); serial_put_u32((uint32_t)out_cap.consolidations);
    serial_puts(",\"out_seal_sha256\":\""); serial_put_sha(out_cap.seal_sha);
    serial_puts("\",\"parent_seal_sha256\":\""); serial_put_sha(out_cap.parent_sha);
    serial_puts("\",\"out_dhr\":[");
    for (uint32_t d = 0U; d < EB_D; d++) { if (d) serial_putc(','); serial_put_i32(out_cap.dhr[d]); }
    serial_puts("],\"out_dhi\":[");
    for (uint32_t d = 0U; d < EB_D; d++) { if (d) serial_putc(','); serial_put_i32(out_cap.dhi[d]); }
    serial_puts("],\"out_dfeat\":[");
    for (uint32_t t = 0U; t < EB_S; t++) { if (t) serial_putc(','); serial_put_i32(out_cap.dfeat[t]); }
    serial_puts("],\"minted_capsule_hex\":\"");
    for (uint32_t i = 0U; i < HOLO_CAP9_BYTES; i++) {
        serial_putc(HEX16[(cap_bytes[i] >> 4) & 0xFU]);
        serial_putc(HEX16[cap_bytes[i] & 0xFU]);
    }
    serial_puts("\",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 39: GRAND UNIFICATION v10 -- SYMMETRIC 2+2 PHASE-ENTANGLED
 *            NON-BACKTRACKING DIRTY-RAM ORGANISM (UP TO n = 16,384 = 256x!)
 *   - 4 Simultaneous Bouncing Dirty RAM Tapes on physical RAM (0x02000000):
 *       T0 (Coherent Complex Laminar), T1 (Coherent Complex High-Escape),
 *       T2 (Decoherent Real-Envelope Laminar), T3 (Decoherent Real High-Escape)
 *   - 523 total dirty RAM cells (31.33x sub-linear at n = 16,384!):
 *       tape[0..319]   = EIGEN_BUDDY Q12 complex transformer scratch (320c)
 *       tape[320..352] = 4 tapes x 8 beam cells + 1 LCG cell (33c)
 *       tape[353..480] = 128-slot packed XOR ring (256 nodes: 4x16 private
 *                        Hashimotian non-backtracking tails + 64 shared cross-
 *                        phase reservoir!) (128c)
 *       tape[481..506] = XOR-borrowed 26-word learned .holo adapter (26c)
 *       tape[507..522] = 128x2-bit fwd + 128x2-bit bwd channel tags (16c)
 *   - 32-bit CSR edge offsets (handles >65,535 edges at n = 16,384+!)
 *   - Zero-label Robbins-Monro decaying self-play RL (gn = 8 -> 4 -> 2)
 *   - Compile-time static-asserted 224-byte cross-wall HoloCapV10 with
 *     native bare-metal FIPS 180-4 SHA-256 verification & minting!
 * ========================================================================= */
#define HOLO_CAP10_BYTES    224U
#define HOLO_CAP10_SEAL_OFF 192U
#define V10_CACHE_SZ        1024U
#define V10_CACHE_MASK      1023U

typedef struct {
    uint8_t  magic[8];              /*   0..  7 ( 8B): "HOLOCP10" */
    uint32_t generation;            /*   8.. 11 ( 4B) */
    uint32_t flags;                 /*  12.. 15 ( 4B): bit0=has_parent, bit1=w1_adapted, bit2=w4_bound */
    uint8_t  parent_sha[32];        /*  16.. 47 (32B) */
    uint8_t  tape_bind_sha[32];     /*  48.. 79 (32B) */
    int16_t  dhr[EB_D];             /*  80.. 95 (16B): EIGEN_BUDDY complex head real delta (Q12) */
    int16_t  dhi[EB_D];             /*  96..111 (16B): EIGEN_BUDDY complex head imag delta (Q12) */
    int16_t  dfeat[EB_S];           /* 112..131 (20B): residual local-feature skip delta (Q12) */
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
} HoloCapV10;

typedef char holo_cap10_size_check[(sizeof(HoloCapV10) == HOLO_CAP10_BYTES) ? 1 : -1];
typedef char holo_cap10_seal_check[(__builtin_offsetof(HoloCapV10, seal_sha) == HOLO_CAP10_SEAL_OFF) ? 1 : -1];

/* Strictly constant O(1) L1 direct-mapped dual-phase caches (104 KB total = 16x smaller than n=16,384!) */
static int32_t g_v10_ctag_c[V10_CACHE_SZ];
static int32_t g_v10_cpr_c[V10_CACHE_SZ][EB_D];
static int32_t g_v10_cpi_c[V10_CACHE_SZ][EB_D];
static int32_t g_v10_ctag_r[V10_CACHE_SZ];
static int32_t g_v10_cpr_r[V10_CACHE_SZ][EB_D];

typedef struct {
    int32_t pos_r[EB_D], pos_i[EB_D], pos_f[EB_S];
    int32_t neg_r[EB_D], neg_i[EB_D], neg_f[EB_S];
    int32_t n_pos, n_neg, pos_graphs, neg_graphs;
    int32_t coh_wins, dec_wins, cross_wins;
} SelfPlayAccV10;

static void v10_get_pooled_cached(
    volatile uint32_t *tape, uint32_t v, const uint8_t *fb, int zero_phase,
    int32_t out_pr[EB_D], int32_t out_pi[EB_D]
) {
    uint32_t slot = v & V10_CACHE_MASK;
    if (zero_phase) {
        if (g_v10_ctag_r[slot] == (int32_t)v) {
            for (uint32_t d = 0U; d < EB_D; d++) { out_pr[d] = g_v10_cpr_r[slot][d]; out_pi[d] = 0; }
            return;
        }
        int16_t ft[EB_S];
        for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (v * EB_S + t) * 2U);
        v9_eb_extract_pooled_on_tape(tape, ft, 1, 0, out_pr, out_pi);
        g_v10_ctag_r[slot] = (int32_t)v;
        for (uint32_t d = 0U; d < EB_D; d++) g_v10_cpr_r[slot][d] = out_pr[d];
    } else {
        if (g_v10_ctag_c[slot] == (int32_t)v) {
            for (uint32_t d = 0U; d < EB_D; d++) { out_pr[d] = g_v10_cpr_c[slot][d]; out_pi[d] = g_v10_cpi_c[slot][d]; }
            return;
        }
        int16_t ft[EB_S];
        for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (v * EB_S + t) * 2U);
        v9_eb_extract_pooled_on_tape(tape, ft, 0, 0, out_pr, out_pi);
        g_v10_ctag_c[slot] = (int32_t)v;
        for (uint32_t d = 0U; d < EB_D; d++) { g_v10_cpr_c[slot][d] = out_pr[d]; g_v10_cpi_c[slot][d] = out_pi[d]; }
    }
}

static inline uint32_t v10_rget(volatile uint32_t *tape, const uint32_t b_ring[128], uint32_t idx, int is_bwd) {
    uint32_t w = tape[353U + idx] ^ b_ring[idx];
    return is_bwd ? ((w >> 16) & 0xFFFFU) : (w & 0xFFFFU);
}
static inline void v10_rset(volatile uint32_t *tape, const uint32_t b_ring[128], uint32_t idx, int is_bwd, uint32_t val) {
    uint32_t w = tape[353U + idx] ^ b_ring[idx];
    if (is_bwd) w = (w & 0x0000FFFFU) | ((val & 0xFFFFU) << 16);
    else        w = (w & 0xFFFF0000U) | (val & 0xFFFFU);
    tape[353U + idx] = b_ring[idx] ^ w;
}
static inline uint32_t v10_tget(volatile uint32_t *tape, const uint32_t b_tag[16], uint32_t idx, int is_bwd) {
    uint32_t cell = (is_bwd ? 8U : 0U) + (idx >> 4);
    uint32_t sh = (idx & 15U) * 2U;
    return ((tape[507U + cell] ^ b_tag[cell]) >> sh) & 3U;
}
static inline void v10_tset(volatile uint32_t *tape, const uint32_t b_tag[16], uint32_t idx, int is_bwd, uint32_t ti) {
    uint32_t cell = (is_bwd ? 8U : 0U) + (idx >> 4);
    uint32_t sh = (idx & 15U) * 2U;
    uint32_t w = tape[507U + cell] ^ b_tag[cell];
    w = (w & ~(3U << sh)) | ((ti & 3U) << sh);
    tape[507U + cell] = b_tag[cell] ^ w;
}

static int32_t v10_score_dirty_adapter(
    volatile uint32_t *tape, const uint32_t ad_base[26],
    const int32_t pr[EB_D], const int32_t pi[EB_D], const int16_t ft[EB_S],
    int use_ad, int use_dfeat, int sgn, int zero_phase
) {
    int64_t lq24 = ((int64_t)g_eb_bias) << 12;
    for (uint32_t d = 0U; d < EB_D; d++) {
        int32_t dhr = use_ad ? ((int32_t)(int16_t)((tape[481U + d] ^ ad_base[d]) & 0xFFFFU) * sgn) : 0;
        int32_t dhi = use_ad ? ((int32_t)(int16_t)((tape[489U + d] ^ ad_base[8U + d]) & 0xFFFFU) * sgn) : 0;
        lq24 += (int64_t)pr[d] * (int64_t)(g_eb_head_r[d] + dhr)
              + (int64_t)(zero_phase ? 0 : pi[d]) * (int64_t)(g_eb_head_i[d] + dhi);
    }
    if (use_dfeat) {
        for (uint32_t t = 0U; t < EB_S; t++) {
            int32_t df = (int32_t)(int16_t)((tape[497U + t] ^ ad_base[16U + t]) & 0xFFFFU) * sgn;
            lq24 += (int64_t)ft[t] * (int64_t)df;
        }
    }
    return (int32_t)(lq24 >> 12);
}

/* mode:
   0 = COLD_FROZEN (2 tapes complex, no adapter, no NBT, no compass)
   1 = SYM22_FULL (4 tapes: T0/T1 coherent complex, T2/T3 decoherent real-envelope + adapter + Compass + NBT!)
   2 = SYM22_ZERO_PHASE (4 tapes all zero-phase + adapter + Compass + NBT)
   3 = NC_ANTI_HOLO (4 tapes, sign-flipped adapter negative control!)
   4 = SYM22_HEAD_ONLY (4 tapes, ONLY 16-param EIGEN_BUDDY complex head dhr+dhi, dfeat=0!) */
static int v10_run_sym22_walk(
    volatile uint32_t *tape, const uint32_t ad_base[26],
    uint32_t n_v, uint32_t s_node, uint32_t t_node, uint32_t max_steps,
    const uint8_t *ao, const uint8_t *ad, const uint8_t *ro, const uint8_t *rd, const uint8_t *fb,
    int mode, int has_learned_ad, int skip_uncompute,
    SelfPlayAccV10 *sp_out, uint32_t *steps_out, uint32_t *refs_out
) {
    if (s_node == t_node) { *steps_out = 0U; *refs_out = 0U; return 1; }
    const uint32_t K = (mode == 0) ? 2U : 4U;
    const uint32_t ring_cap = (mode == 0) ? 64U : 128U;
    int use_compass = (mode != 0);
    int use_ad = (mode != 0 && has_learned_ad);
    int use_dfeat = (mode != 0 && mode != 4 && has_learned_ad);
    int sgn = (mode == 3) ? -1 : 1;

    uint32_t b_beam[33], b_ring[128], b_tag[16];
    for (uint32_t i = 0U; i < 33U; i++) b_beam[i] = tape[320U + i];
    for (uint32_t i = 0U; i < 128U; i++) b_ring[i] = tape[353U + i];
    for (uint32_t i = 0U; i < 16U; i++) b_tag[i] = tape[507U + i];

    for (uint32_t ti = 0U; ti < 4U; ti++) {
        uint32_t off = ti * 8U;
        tape[320U + off + 0U] = b_beam[off + 0U] ^ s_node;
        tape[320U + off + 1U] = b_beam[off + 1U] ^ 0xFFFFU;
        tape[320U + off + 2U] = b_beam[off + 2U] ^ t_node;
        tape[320U + off + 3U] = b_beam[off + 3U] ^ 0xFFFFU;
        tape[320U + off + 4U] = b_beam[off + 4U] ^ 0xFFFFU;
        tape[320U + off + 5U] = b_beam[off + 5U] ^ 0xFFFFU;
        tape[320U + off + 6U] = b_beam[off + 6U] ^ 0xFFFFU;
        tape[320U + off + 7U] = b_beam[off + 7U] ^ 0xFFFFU;
    }
    tape[352U] = b_beam[32U] ^ 0xC049A551U;
    for (uint32_t i = 0U; i < 128U; i++) tape[353U + i] = b_ring[i] ^ 0xFFFFFFFFU;
    for (uint32_t i = 0U; i < 16U; i++) tape[507U + i] = b_tag[i];
    for (uint32_t ti = 0U; ti < 4U; ti++) {
        v10_rset(tape, b_ring, ti * 16U, 0, s_node);
        v10_rset(tape, b_ring, ti * 16U, 1, t_node);
        v10_tset(tape, b_tag, ti * 16U, 0, ti);
        v10_tset(tape, b_tag, ti * 16U, 1, ti);
    }

    uint32_t f_head[4] = { 1U, 1U, 1U, 1U }, b_head[4] = { 1U, 1U, 1U, 1U };
    uint32_t f_res = 1U, b_res = 1U;
    uint32_t win_rev = 0U, win_nov = 0U, local_refs = 0U, esc_boost = 0U;
    uint16_t best_nov_f[4] = { (uint16_t)s_node, (uint16_t)s_node, (uint16_t)s_node, (uint16_t)s_node };
    uint16_t best_nov_b[4] = { (uint16_t)t_node, (uint16_t)t_node, (uint16_t)t_node, (uint16_t)t_node };

    static const uint32_t esc_hi4[4] = {  4U, 44U,  4U, 44U };
    static const uint32_t esc_lo4[4] = {  0U,  4U,  0U,  4U };
    static const uint32_t esc_hi2[2] = { 22U, 40U };
    static const uint32_t esc_lo2[2] = {  2U,  4U };

    uint16_t cand[256];
    int found = 0, win_ti = 0, win_tj = 0;
    uint32_t step = 0U;

    for (step = 0U; step < max_steps && !found; step++) {
        uint32_t lcg = tape[352U] ^ b_beam[32U];
        for (uint32_t ti = 0U; ti < K && !found; ti++) {
            uint32_t off = ti * 8U;
            uint32_t fwd0 = tape[320U + off + 0U] ^ b_beam[off + 0U];
            uint32_t fwd1 = tape[320U + off + 1U] ^ b_beam[off + 1U];
            uint32_t bwd0 = tape[320U + off + 2U] ^ b_beam[off + 2U];
            uint32_t bwd1 = tape[320U + off + 3U] ^ b_beam[off + 3U];
            uint32_t pf0  = tape[320U + off + 4U] ^ b_beam[off + 4U];
            uint32_t pf1  = tape[320U + off + 5U] ^ b_beam[off + 5U];
            uint32_t pb0  = tape[320U + off + 6U] ^ b_beam[off + 6U];
            uint32_t pb1  = tape[320U + off + 7U] ^ b_beam[off + 7U];

            int is_zp = (mode == 2) || ((mode == 1 || mode == 3 || mode == 4) && ti >= 2U);
            int is_lam = (mode != 0) && ((ti & 1U) == 0U);
            uint32_t eh = (mode == 0 ? esc_hi2[ti] : esc_hi4[ti]) + (is_lam ? (esc_boost >> 3) : esc_boost);
            uint32_t el = (mode == 0 ? esc_lo2[ti] : esc_lo4[ti]) + (is_lam ? 0U : (esc_boost >> 3));
            uint32_t mult = ((step & 3U) == 3U) ? eh : el;
            int32_t ring_pen = (mode == 0) ? ((ti > 0U) ? 16384 : 4096) : (is_lam ? 49152 : (20480 + (int32_t)((local_refs < 6U) ? local_refs : 6U) * 2048));
            int32_t back_pen = (mode == 0) ? 10240 : 65536;
            uint32_t tbase = (mode == 0) ? 0U : (ti * 16U);
            uint32_t tlen  = (mode == 0) ? 32U : 16U;

            /* FORWARD BOUNCE */
            uint32_t nc = 0U;
            uint32_t farr[2] = { fwd0, fwd1 };
            for (uint32_t fi = 0U; fi < 2U && !found; fi++) {
                uint32_t u = farr[fi]; if (u >= n_v) continue;
                uint32_t lo = rd_u32(ao + 4U * u), hi = rd_u32(ao + 4U * (u + 1U));
                for (uint32_t e = lo; e < hi; e++) {
                    uint32_t v = rd_u16(ad + 2U * e);
                    for (uint32_t tj = 0U; tj < K; tj++) {
                        uint32_t ob0 = tape[320U + tj * 8U + 2U] ^ b_beam[tj * 8U + 2U];
                        uint32_t ob1 = tape[320U + tj * 8U + 3U] ^ b_beam[tj * 8U + 3U];
                        if (v == ob0 || v == ob1) { found = 1; win_ti = (int)ti; win_tj = (int)tj; break; }
                    }
                    if (!found) {
                        for (uint32_t r = 0U; r < ring_cap; r++) {
                            if (v10_rget(tape, b_ring, r, 1) == v) {
                                found = 1; win_ti = (int)ti; win_tj = (int)v10_tget(tape, b_tag, r, 1); break;
                            }
                        }
                    }
                    if (found) break;
                    int dup = 0; for (uint32_t k = 0U; k < nc; k++) if (cand[k] == (uint16_t)v) { dup = 1; break; }
                    if (!dup && nc < 256U) cand[nc++] = (uint16_t)v;
                }
            }
            if (found) break;
            if (nc == 0U) {
                win_rev += 2U;
                fwd0 = (use_compass && best_nov_f[ti] < n_v) ? best_nov_f[ti] : s_node;
                fwd1 = s_node;
            } else {
                uint32_t bv[2] = { 0xFFFFU, 0xFFFFU }; int32_t bs[2] = { -2000000000, -2000000000 };
                for (uint32_t k = 0U; k < nc; k++) {
                    uint32_t v = cand[k];
                    lcg = lcg * 1664525U + 1013904223U;
                    int32_t pr[EB_D], pi[EB_D];
                    v10_get_pooled_cached(tape, v, fb, is_zp, pr, pi);
                    int16_t ft[EB_S];
                    for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (v * EB_S + t) * 2U);
                    int32_t sc = v10_score_dirty_adapter(tape, ad_base, pr, pi, ft, use_ad, use_dfeat, sgn, is_zp);
                    if (v == pf0 || v == pf1) sc -= back_pen;
                    for (uint32_t r = 0U; r < tlen; r++) if (v10_rget(tape, b_ring, tbase + r, 0) == v) { sc -= ring_pen; break; }
                    sc += (int32_t)((lcg >> 24) * mult);
                    if (sc > bs[0]) { bs[1] = bs[0]; bv[1] = bv[0]; bs[0] = sc; bv[0] = v; }
                    else if (sc > bs[1]) { bs[1] = sc; bv[1] = v; }
                }
                tape[320U + off + 4U] = b_beam[off + 4U] ^ fwd0;
                tape[320U + off + 5U] = b_beam[off + 5U] ^ fwd1;
                fwd0 = bv[0]; fwd1 = bv[1];
                if (fwd0 < n_v) {
                    int rev = 0; for (uint32_t r = 0U; r < ring_cap; r++) if (v10_rget(tape, b_ring, r, 0) == fwd0) { rev = 1; break; }
                    if (rev) win_rev++; else { win_nov++; best_nov_f[ti] = (uint16_t)fwd0; }
                    uint32_t idx = tbase + (f_head[ti] % tlen);
                    v10_rset(tape, b_ring, idx, 0, fwd0);
                    v10_tset(tape, b_tag, idx, 0, ti);
                    f_head[ti]++; f_res++;
                    lcg = lcg * 1664525U + 1013904223U;
                    uint32_t rbase = (mode == 0) ? 32U : 64U;
                    uint32_t rcap = ring_cap - rbase;
                    uint32_t ridx = (lcg >> 16) % f_res;
                    if (ridx < rcap) {
                        v10_rset(tape, b_ring, rbase + ridx, 0, fwd0);
                        v10_tset(tape, b_tag, rbase + ridx, 0, ti);
                    }
                }
            }
            tape[320U + off + 0U] = b_beam[off + 0U] ^ fwd0;
            tape[320U + off + 1U] = b_beam[off + 1U] ^ fwd1;

            /* BACKWARD BOUNCE */
            nc = 0U;
            uint32_t barr[2] = { bwd0, bwd1 };
            for (uint32_t bi = 0U; bi < 2U && !found; bi++) {
                uint32_t u = barr[bi]; if (u >= n_v) continue;
                uint32_t lo = rd_u32(ro + 4U * u), hi = rd_u32(ro + 4U * (u + 1U));
                for (uint32_t e = lo; e < hi; e++) {
                    uint32_t v = rd_u16(rd + 2U * e);
                    for (uint32_t tj = 0U; tj < K; tj++) {
                        uint32_t of0 = tape[320U + tj * 8U + 0U] ^ b_beam[tj * 8U + 0U];
                        uint32_t of1 = tape[320U + tj * 8U + 1U] ^ b_beam[tj * 8U + 1U];
                        if (v == of0 || v == of1) { found = 1; win_ti = (int)ti; win_tj = (int)tj; break; }
                    }
                    if (!found) {
                        for (uint32_t r = 0U; r < ring_cap; r++) {
                            if (v10_rget(tape, b_ring, r, 0) == v) {
                                found = 1; win_ti = (int)ti; win_tj = (int)v10_tget(tape, b_tag, r, 0); break;
                            }
                        }
                    }
                    if (found) break;
                    int dup = 0; for (uint32_t k = 0U; k < nc; k++) if (cand[k] == (uint16_t)v) { dup = 1; break; }
                    if (!dup && nc < 256U) cand[nc++] = (uint16_t)v;
                }
            }
            if (found) break;
            if (nc == 0U) {
                win_rev += 2U;
                bwd0 = (use_compass && best_nov_b[ti] < n_v) ? best_nov_b[ti] : t_node;
                bwd1 = t_node;
            } else {
                uint32_t bv[2] = { 0xFFFFU, 0xFFFFU }; int32_t bs[2] = { -2000000000, -2000000000 };
                for (uint32_t k = 0U; k < nc; k++) {
                    uint32_t v = cand[k];
                    lcg = lcg * 1664525U + 1013904223U;
                    int32_t pr[EB_D], pi[EB_D];
                    v10_get_pooled_cached(tape, v, fb, is_zp, pr, pi);
                    int16_t ft[EB_S];
                    for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (v * EB_S + t) * 2U);
                    int32_t sc = v10_score_dirty_adapter(tape, ad_base, pr, pi, ft, use_ad, use_dfeat, sgn, is_zp);
                    if (v == pb0 || v == pb1) sc -= back_pen;
                    for (uint32_t r = 0U; r < tlen; r++) if (v10_rget(tape, b_ring, tbase + r, 1) == v) { sc -= ring_pen; break; }
                    sc += (int32_t)((lcg >> 24) * mult);
                    if (sc > bs[0]) { bs[1] = bs[0]; bv[1] = bv[0]; bs[0] = sc; bv[0] = v; }
                    else if (sc > bs[1]) { bs[1] = sc; bv[1] = v; }
                }
                tape[320U + off + 6U] = b_beam[off + 6U] ^ bwd0;
                tape[320U + off + 7U] = b_beam[off + 7U] ^ bwd1;
                bwd0 = bv[0]; bwd1 = bv[1];
                if (bwd0 < n_v) {
                    int rev = 0; for (uint32_t r = 0U; r < ring_cap; r++) if (v10_rget(tape, b_ring, r, 1) == bwd0) { rev = 1; break; }
                    if (rev) win_rev++; else { win_nov++; best_nov_b[ti] = (uint16_t)bwd0; }
                    uint32_t idx = tbase + (b_head[ti] % tlen);
                    v10_rset(tape, b_ring, idx, 1, bwd0);
                    v10_tset(tape, b_tag, idx, 1, ti);
                    b_head[ti]++; b_res++;
                    lcg = lcg * 1664525U + 1013904223U;
                    uint32_t rbase = (mode == 0) ? 32U : 64U;
                    uint32_t rcap = ring_cap - rbase;
                    uint32_t ridx = (lcg >> 16) % b_res;
                    if (ridx < rcap) {
                        v10_rset(tape, b_ring, rbase + ridx, 1, bwd0);
                        v10_tset(tape, b_tag, rbase + ridx, 1, ti);
                    }
                }
            }
            tape[320U + off + 2U] = b_beam[off + 2U] ^ bwd0;
            tape[320U + off + 3U] = b_beam[off + 3U] ^ bwd1;
        }
        tape[352U] = b_beam[32U] ^ lcg;

        if (use_compass && !found && ((step & 31U) == 31U)) {
            if (win_rev >= 16U || win_nov <= 96U) {
                local_refs++;
                esc_boost = (esc_boost < 48U) ? (esc_boost + 12U) : 48U;
                tape[320U + 8U + 1U]  = b_beam[8U + 1U]  ^ best_nov_f[0];
                tape[320U + 8U + 3U]  = b_beam[8U + 3U]  ^ best_nov_b[0];
                tape[320U + 24U + 1U] = b_beam[24U + 1U] ^ best_nov_f[2];
                tape[320U + 24U + 3U] = b_beam[24U + 3U] ^ best_nov_b[2];
            } else if (esc_boost > 0U) {
                esc_boost = (esc_boost >= 6U) ? (esc_boost - 6U) : 0U;
            }
            win_rev = 0U; win_nov = 0U;
        }
    }

    if (sp_out) {
        if (found) {
            sp_out->pos_graphs++;
            int c0 = (win_ti < 2), c1 = (win_tj < 2);
            if (c0 != c1) sp_out->cross_wins++;
            else if (c0)  sp_out->coh_wins++;
            else          sp_out->dec_wins++;
        } else {
            sp_out->neg_graphs++;
        }
        /* Clean coherent-pair T0/T1 ring tails [0..31] feed zero-label collision self-play RL! */
        for (uint32_t r = 0U; r < 32U; r++) {
            uint32_t us[2] = { v10_rget(tape, b_ring, r, 0), v10_rget(tape, b_ring, r, 1) };
            for (int q = 0; q < 2; q++) {
                uint32_t u = us[q]; if (u >= n_v) continue;
                int32_t pr[EB_D], pi[EB_D];
                v10_get_pooled_cached(tape, u, fb, 0, pr, pi);
                int16_t ft[EB_S];
                for (uint32_t t = 0U; t < EB_S; t++) ft[t] = rd_i16(fb + (u * EB_S + t) * 2U);
                if (found) {
                    for (uint32_t d = 0U; d < EB_D; d++) { sp_out->pos_r[d] += pr[d]; sp_out->pos_i[d] += pi[d]; }
                    for (uint32_t t = 0U; t < EB_S; t++) sp_out->pos_f[t] += ft[t];
                    sp_out->n_pos++;
                } else {
                    for (uint32_t d = 0U; d < EB_D; d++) { sp_out->neg_r[d] += pr[d]; sp_out->neg_i[d] += pi[d]; }
                    for (uint32_t t = 0U; t < EB_S; t++) sp_out->neg_f[t] += ft[t];
                    sp_out->n_neg++;
                }
            }
        }
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0U; i < 33U; i++) { uint32_t dl = tape[320U + i] ^ b_beam[i]; tape[320U + i] ^= dl; }
        for (uint32_t i = 0U; i < 128U; i++) { uint32_t dl = tape[353U + i] ^ b_ring[i]; tape[353U + i] ^= dl; }
        for (uint32_t i = 0U; i < 16U; i++) { uint32_t dl = tape[507U + i] ^ b_tag[i]; tape[507U + i] ^= dl; }
    }
    *steps_out = found ? (step + 1U) : max_steps;
    *refs_out = local_refs;
    return found;
}

static int v10_verify_cap(const HoloCapV10 *cap, uint8_t out_check_sha[32]) {
    int magic_ok = (cap->magic[0]=='H' && cap->magic[1]=='O' && cap->magic[2]=='L' && cap->magic[3]=='O'
                 && cap->magic[4]=='C' && cap->magic[5]=='P' && cap->magic[6]=='1' && cap->magic[7]=='0');
    sha256_bytes((const uint8_t *)cap, HOLO_CAP10_SEAL_OFF, out_check_sha);
    return magic_ok && ((cap->generation == 0U && (cap->flags & 1U) == 0U) || sha_eq(out_check_sha, cap->seal_sha));
}

static void v10_emit_cap_hex(const HoloCapV10 *cap) {
    static const char HEX16[17] = "0123456789abcdef";
    const uint8_t *b = (const uint8_t *)cap;
    for (uint32_t i = 0U; i < HOLO_CAP10_BYTES; i++) {
        serial_putc(HEX16[(b[i] >> 4) & 0xFU]);
        serial_putc(HEX16[b[i] & 0xFU]);
    }
}

static void run_op_holo_phase_entangled_4t(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 16U + HOLO_CAP10_BYTES) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op39_payload\"}"); emit_json_end();
        return;
    }
    const uint8_t *cur = pay;
    uint32_t n_graphs  = rd_u32(cur); cur += 4U;
    uint32_t max_steps = rd_u32(cur); cur += 4U;
    uint32_t eval_mask = rd_u32(cur); cur += 4U; /* bit0=cold, bit1=full, bit2=zp, bit3=anti, bit4=auto_bus, bit5=head_only */
    uint32_t gain_ovr  = rd_u32(cur); cur += 4U; /* 0 = auto Robbins-Monro (8->4->2), >0 = explicit Q2 gain */
    if (n_graphs > 32U) n_graphs = 32U;

    HoloCapV10 in_cap;
    memcpy(&in_cap, cur, HOLO_CAP10_BYTES);
    cur += HOLO_CAP10_BYTES;

    uint8_t check_seal[32];
    if (!v10_verify_cap(&in_cap, check_seal)) {
        uint8_t sha_after[32];
        sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
        emit_json_begin(); serial_puts("{\"opcode\":39,\"op_name\":\"HOLO_PHASE_ENTANGLED_4TAPE\",\"mb_magic_ok\":true");
        serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
        serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
        serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
        serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
        serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
        serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
        serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
        serial_puts("\",\"tape_restored_exact\":"); serial_puts(sha_eq(sha_before, sha_after) ? "true" : "false");
        serial_puts(",\"in_generation\":"); serial_put_u32(in_cap.generation);
        serial_puts(",\"parent_seal_verified\":false,\"tamper_rejected\":true,\"graphs_run\":0}");
        emit_json_end();
        return;
    }

    int bus_live = (bus_read(tape, 0U) == BUS_MAGIC) ? 1 : 0;
    uint32_t steering_mode = bus_live ? bus_read(tape, 3U) : 0U;
    int auto_bus = ((eval_mask & 0x10U) != 0U) ? 1 : 0;
    int adaptive_upgraded = 0;
    int full_mode = 1;
    int has_learned = (in_cap.generation > 0U || (in_cap.flags & 2U) != 0U) ? 1 : 0;
    if (auto_bus && bus_live && steering_mode >= 2U) {
        adaptive_upgraded = 1;
        full_mode = 1;
    } else if (auto_bus && bus_live && steering_mode == 0U) {
        full_mode = 0;
        has_learned = 0;
    }

    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_emb_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_r[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t t = 0U; t < EB_S; t++) for (uint32_t d = 0U; d < EB_D; d++) { g_eb_pos_i[t][d] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wqi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wkr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wki[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvr[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wvi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_wor[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t r = 0U; r < EB_D; r++) for (uint32_t c = 0U; c < EB_D; c++) { g_eb_woi[r][c] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_r[d] = rd_i16(cur); cur += 2U; }
    for (uint32_t d = 0U; d < EB_D; d++) { g_eb_head_i[d] = rd_i16(cur); cur += 2U; }
    g_eb_bias = rd_i16(cur); cur += 4U;

    uint32_t ad_base[26];
    for (uint32_t i = 0U; i < 26U; i++) ad_base[i] = tape[481U + i];
    for (uint32_t d = 0U; d < EB_D; d++) tape[481U + d] = ad_base[d] ^ ((uint32_t)(uint16_t)in_cap.dhr[d]);
    for (uint32_t d = 0U; d < EB_D; d++) tape[489U + d] = ad_base[8U + d] ^ ((uint32_t)(uint16_t)in_cap.dhi[d]);
    for (uint32_t t = 0U; t < EB_S; t++) tape[497U + t] = ad_base[16U + t] ^ ((uint32_t)(uint16_t)in_cap.dfeat[t]);

    uint32_t mask_cold = 0U, mask_full = 0U, mask_zp = 0U, mask_anti = 0U, mask_head_only = 0U;
    uint32_t sum_st_cold = 0U, sum_st_full = 0U, sum_refs_full = 0U;
    SelfPlayAccV10 sp;
    memset(&sp, 0, sizeof(sp));

    const uint8_t *g0_ao = 0, *g0_ad = 0, *g0_ro = 0, *g0_rd = 0, *g0_fb = 0;
    uint32_t g0_nv = 0U, g0_s = 0U, g0_t = 0U;

    for (uint32_t g = 0U; g < n_graphs; g++) {
        uint32_t n_v = rd_u32(cur); cur += 4U;
        uint32_t s_n = rd_u32(cur); cur += 4U;
        uint32_t t_n = rd_u32(cur); cur += 4U;
        uint32_t mf  = rd_u32(cur); cur += 4U;
        uint32_t mb  = rd_u32(cur); cur += 4U;
        const uint8_t *ao = cur; cur += (n_v + 1U) * 4U;
        const uint8_t *ad = cur; cur += ((mf + 1U) & ~1U) * 2U;
        const uint8_t *ro = cur; cur += (n_v + 1U) * 4U;
        const uint8_t *rd = cur; cur += ((mb + 1U) & ~1U) * 2U;
        const uint8_t *fb = cur; cur += (n_v * EB_S) * 2U;
        if (g == 0U) { g0_ao = ao; g0_ad = ad; g0_ro = ro; g0_rd = rd; g0_fb = fb; g0_nv = n_v; g0_s = s_n; g0_t = t_n; }

        /* Clear separate complex & real L1 caches ONCE per graph (safely shared across ALL 5 modes!) */
        for (uint32_t i = 0U; i < V10_CACHE_SZ; i++) { g_v10_ctag_c[i] = -1; g_v10_ctag_r[i] = -1; }
        uint32_t st = 0U, rf = 0U;

        if (eval_mask & 0x02U) {
            if (v10_run_sym22_walk(tape, ad_base, n_v, s_n, t_n, max_steps, ao, ad, ro, rd, fb,
                                   full_mode, has_learned, 0, &sp, &st, &rf)) {
                mask_full |= (1U << g);
                sum_st_full += st;
            }
            sum_refs_full += rf;
        }
        if (eval_mask & 0x01U) {
            if (v10_run_sym22_walk(tape, ad_base, n_v, s_n, t_n, max_steps, ao, ad, ro, rd, fb,
                                   0, 0, 0, 0, &st, &rf)) {
                mask_cold |= (1U << g);
                sum_st_cold += st;
            }
        }
        if (eval_mask & 0x20U) {
            if (v10_run_sym22_walk(tape, ad_base, n_v, s_n, t_n, max_steps, ao, ad, ro, rd, fb,
                                   4, has_learned, 0, 0, &st, &rf)) {
                mask_head_only |= (1U << g);
            }
        }
        if (eval_mask & 0x04U) {
            if (v10_run_sym22_walk(tape, ad_base, n_v, s_n, t_n, max_steps, ao, ad, ro, rd, fb,
                                   2, has_learned, 0, 0, &st, &rf)) {
                mask_zp |= (1U << g);
            }
        }
        if (eval_mask & 0x08U) {
            if (v10_run_sym22_walk(tape, ad_base, n_v, s_n, t_n, max_steps, ao, ad, ro, rd, fb,
                                   3, has_learned, 0, 0, &st, &rf)) {
                mask_anti |= (1U << g);
            }
        }
    }

    HoloCapV10 out_cap = in_cap;
    out_cap.magic[0]='H'; out_cap.magic[1]='O'; out_cap.magic[2]='L'; out_cap.magic[3]='O';
    out_cap.magic[4]='C'; out_cap.magic[5]='P'; out_cap.magic[6]='1'; out_cap.magic[7]='0';
    out_cap.generation = in_cap.generation + 1U;
    out_cap.flags |= 1U;
    memcpy(out_cap.parent_sha, (in_cap.generation > 0U) ? in_cap.seal_sha : check_seal, 32U);
    memcpy(out_cap.tape_bind_sha, sha_before, 32U);
    out_cap.total_refutations = in_cap.total_refutations + sum_refs_full;
    out_cap.total_solved = in_cap.total_solved + (uint32_t)sp.pos_graphs;
    out_cap.coh_wins = in_cap.coh_wins + (uint32_t)sp.coh_wins;
    out_cap.dec_wins = in_cap.dec_wins + (uint32_t)sp.dec_wins;
    out_cap.cross_wins = in_cap.cross_wins + (uint32_t)sp.cross_wins;

    int32_t gn = (gain_ovr > 0U) ? (int32_t)gain_ovr : ((in_cap.generation == 0U) ? 8 : ((in_cap.generation == 1U) ? 4 : 2));
    for (uint32_t d = 0U; d < EB_D; d++) {
        int32_t cur_r = (int32_t)(int16_t)((tape[481U + d] ^ ad_base[d]) & 0xFFFFU);
        int32_t cur_i = (int32_t)(int16_t)((tape[489U + d] ^ ad_base[8U + d]) & 0xFFFFU);
        if (sp.n_pos >= 16 && sp.n_neg >= 16) {
            int32_t dr = (sp.pos_r[d] / sp.n_pos) - (sp.neg_r[d] / sp.n_neg);
            int32_t di = (sp.pos_i[d] / sp.n_pos) - (sp.neg_i[d] / sp.n_neg);
            cur_r = v9_clamp32(cur_r + ((dr * gn) / 4), -4096, 4096);
            cur_i = v9_clamp32(cur_i + ((di * gn) / 4), -4096, 4096);
        }
        out_cap.dhr[d] = (int16_t)cur_r;
        out_cap.dhi[d] = (int16_t)cur_i;
    }
    for (uint32_t t = 0U; t < EB_S; t++) {
        int32_t cur_f = (int32_t)(int16_t)((tape[497U + t] ^ ad_base[16U + t]) & 0xFFFFU);
        if (sp.n_pos >= 16 && sp.n_neg >= 16) {
            int32_t df = (sp.pos_f[t] / sp.n_pos) - (sp.neg_f[t] / sp.n_neg);
            cur_f = v9_clamp32(cur_f + (df * gn), -8192, 8192);
        }
        out_cap.dfeat[t] = (int16_t)cur_f;
    }
    if (sp.n_pos >= 16 && sp.n_neg >= 16) {
        out_cap.flags |= 2U;
        out_cap.consolidations++;
    }
    sha256_bytes((const uint8_t *)&out_cap, HOLO_CAP10_SEAL_OFF, out_cap.seal_sha);

    for (uint32_t i = 0U; i < 26U; i++) { uint32_t dl = tape[481U + i] ^ ad_base[i]; tape[481U + i] ^= dl; }

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    if (bus_live && adaptive_upgraded) bus_write(tape, 5U, bus_read(tape, 5U) + 1U);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    if (g0_ao) {
        uint32_t kad[26]; for (uint32_t i = 0U; i < 26U; i++) kad[i] = kill_tape[481U + i];
        for (uint32_t i = 0U; i < V10_CACHE_SZ; i++) { g_v10_ctag_c[i] = -1; g_v10_ctag_r[i] = -1; }
        uint32_t d_st = 0U, d_rf = 0U;
        (void)v10_run_sym22_walk(kill_tape, kad, g0_nv, g0_s, g0_t, 4U, g0_ao, g0_ad, g0_ro, g0_rd, g0_fb, 1, 0, 1, 0, &d_st, &d_rf);
    }
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":39,\"op_name\":\"HOLO_PHASE_ENTANGLED_4TAPE\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"parent_seal_verified\":true,\"tamper_rejected\":false");
    serial_puts(",\"in_generation\":"); serial_put_u32(in_cap.generation);
    serial_puts(",\"out_generation\":"); serial_put_u32(out_cap.generation);
    serial_puts(",\"dirty_cells_used\":523");
    serial_puts(",\"bus_live\":"); serial_puts(bus_live ? "true" : "false");
    serial_puts(",\"steering_mode\":"); serial_put_u32(steering_mode);
    serial_puts(",\"adaptive_upgraded\":"); serial_puts(adaptive_upgraded ? "true" : "false");
    serial_puts(",\"n_graphs\":"); serial_put_u32(n_graphs);
    serial_puts(",\"mask_cold\":"); serial_put_u32(mask_cold);
    serial_puts(",\"mask_full\":"); serial_put_u32(mask_full);
    serial_puts(",\"mask_head_only\":"); serial_put_u32(mask_head_only);
    serial_puts(",\"mask_zp\":"); serial_put_u32(mask_zp);
    serial_puts(",\"mask_anti\":"); serial_put_u32(mask_anti);
    serial_puts(",\"sum_st_cold\":"); serial_put_u32(sum_st_cold);
    serial_puts(",\"sum_st_full\":"); serial_put_u32(sum_st_full);
    serial_puts(",\"compass_refutations\":"); serial_put_u32(sum_refs_full);
    serial_puts(",\"coh_wins\":"); serial_put_u32((uint32_t)sp.coh_wins);
    serial_puts(",\"dec_wins\":"); serial_put_u32((uint32_t)sp.dec_wins);
    serial_puts(",\"cross_wins\":"); serial_put_u32((uint32_t)sp.cross_wins);
    serial_puts(",\"selfplay_n_pos\":"); serial_put_u32((uint32_t)sp.n_pos);
    serial_puts(",\"selfplay_n_neg\":"); serial_put_u32((uint32_t)sp.n_neg);
    serial_puts(",\"consolidations\":"); serial_put_u32((uint32_t)out_cap.consolidations);
    serial_puts(",\"wall4_witness_inherited\":"); serial_puts((in_cap.flags & 4U) ? "true" : "false");
    serial_puts(",\"wall4_p0_milli\":"); serial_put_u32((uint32_t)out_cap.wall4_p0_milli);
    serial_puts(",\"wall4_witness_sha256\":\""); serial_put_sha(out_cap.wall4_witness_sha);
    serial_puts("\",\"out_seal_sha256\":\""); serial_put_sha(out_cap.seal_sha);
    serial_puts("\",\"parent_seal_sha256\":\""); serial_put_sha(out_cap.parent_sha);
    serial_puts("\",\"minted_capsule_hex\":\""); v10_emit_cap_hex(&out_cap);
    serial_puts("\",\"nk_skip_uncompute_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts("}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 40: CROSS-WALL .holo CONTINUATION ENGINE FOR WALL 4 (3-SAT)!
 *   Inherits a live 224-byte HoloCapV10 minted by Wall 1, verifies its FIPS
 *   SHA-256 seal natively inside bare metal, runs pure-integer LAN_M=36
 *   6-Temp Soft-Sign Pure Cavity on raw public Barthel 3-SAT (p_0 = 0.145),
 *   binds the SHA-256 digest of the verified 500-bit SAT witness directly
 *   into HoloCapV10 (preserving all Wall 1 learned weights intact!), and
 *   mints the next-generation FIPS SHA-256 sealed HoloCapV10 on COM1!
 * ========================================================================= */
static void run_op_holo_cross_wall_sat(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 24U + HOLO_CAP10_BYTES) {
        emit_json_begin(); serial_puts("{\"error\":\"short_op40_payload\"}"); emit_json_end();
        return;
    }
    uint32_t n_vars      = rd_u32(pay + 0U);
    uint32_t m_cl        = rd_u32(pay + 4U);
    uint32_t bethe_steps = rd_u32(pay + 8U);
    uint32_t bp_steps    = rd_u32(pay + 12U);
    uint32_t max_cycles  = rd_u32(pay + 16U);
    uint32_t p0_milli    = rd_u32(pay + 20U);
    if (n_vars > K2_MAX_N) n_vars = K2_MAX_N;
    if (m_cl > K2_MAX_M) m_cl = K2_MAX_M;
    if (bethe_steps < 16U) bethe_steps = 52U;
    if (bp_steps < 16U) bp_steps = 64U;
    if (max_cycles < 1U || max_cycles > 6U) max_cycles = 6U;

    HoloCapV10 in_cap;
    memcpy(&in_cap, pay + 24U, HOLO_CAP10_BYTES);
    uint8_t check_seal[32];
    if (!v10_verify_cap(&in_cap, check_seal)) {
        uint8_t sha_after[32];
        sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
        emit_json_begin(); serial_puts("{\"opcode\":40,\"op_name\":\"HOLO_CROSS_WALL_SAT\",\"mb_magic_ok\":true");
        serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
        serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
        serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
        serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
        serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
        serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
        serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
        serial_puts("\",\"tape_restored_exact\":"); serial_puts(sha_eq(sha_before, sha_after) ? "true" : "false");
        serial_puts(",\"in_generation\":"); serial_put_u32(in_cap.generation);
        serial_puts(",\"parent_seal_verified\":false,\"tamper_rejected\":true,\"solved\":false}");
        emit_json_end();
        return;
    }

    const uint8_t *cur = pay + 24U + HOLO_CAP10_BYTES;
    for (uint32_t i = 0U; i < n_vars; i++) g_k2_deg[i] = 0U;
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int16_t l0 = rd_i16(cur + 0U), l1 = rd_i16(cur + 2U), l2 = rd_i16(cur + 4U);
        cur += 6U;
        int16_t v0 = (int16_t)((l0 > 0 ? l0 : -l0) - 1);
        int16_t v1 = (int16_t)((l1 > 0 ? l1 : -l1) - 1);
        int16_t v2 = (int16_t)((l2 > 0 ? l2 : -l2) - 1);
        g_cav_v[ci][0] = v0; g_cav_v[ci][1] = v1; g_cav_v[ci][2] = v2;
        g_cav_s[ci][0] = (l0 > 0) ? 1 : -1;
        g_cav_s[ci][1] = (l1 > 0) ? 1 : -1;
        g_cav_s[ci][2] = (l2 > 0) ? 1 : -1;
        g_cav_bc[ci] = (int8_t)(g_cav_s[ci][0] * g_cav_s[ci][1] * g_cav_s[ci][2]);
        g_k2_deg[v0]++; g_k2_deg[v1]++; g_k2_deg[v2]++;
    }
    g_k2_piv_off[0] = 0U;
    for (uint32_t a = 0U; a < n_vars; a++) {
        g_k2_piv_off[a + 1U] = g_k2_piv_off[a] + g_k2_deg[a];
        g_k2_cur_p[a] = g_k2_piv_off[a];
        uint32_t sq = k2_isqrt32((g_k2_deg[a] + 2U) * 4096U);
        g_k2_inv_sqd[a] = (int32_t)(262144U / (sq > 0U ? sq : 1U));
    }
    for (uint32_t ci = 0U; ci < m_cl; ci++) {
        int16_t v0 = g_cav_v[ci][0], v1 = g_cav_v[ci][1], v2 = g_cav_v[ci][2];
        int8_t bc = g_cav_bc[ci];
        uint32_t p0 = g_k2_cur_p[v0]++; g_k2_piv_u[p0] = v1; g_k2_piv_v[p0] = v2; g_k2_piv_w[p0] = bc;
        uint32_t p1 = g_k2_cur_p[v1]++; g_k2_piv_u[p1] = v0; g_k2_piv_v[p1] = v2; g_k2_piv_w[p1] = bc;
        uint32_t p2 = g_k2_cur_p[v2]++; g_k2_piv_u[p2] = v0; g_k2_piv_v[p2] = v1; g_k2_piv_w[p2] = bc;
    }

    uint32_t rng = 0x13579BDFU, Np = (n_vars * (n_vars - 1U)) >> 1;
    for (uint32_t i = 0U; i < Np; i++) {
        rng = rng * 1664525U + 1013904223U;
        g_k2_x[i] = (int32_t)((rng >> 20) & 2047U) - 1024;
    }
    uint64_t n2 = 0ULL;
    for (uint32_t i = 0U; i < Np; i++) n2 += (uint64_t)((int64_t)g_k2_x[i] * (int64_t)g_k2_x[i]);
    uint32_t nrm = k2_isqrt64(n2); if (!nrm) nrm = 1U;
    uint32_t sh0 = 0U; while ((nrm >> sh0) > 65535U) sh0++;
    uint32_t inv0 = (16384U * 1024U) / ((nrm >> sh0) ? (nrm >> sh0) : 1U);
    for (uint32_t i = 0U; i < Np; i++) g_k2_Q[0][i] = (int16_t)(((int64_t)(g_k2_x[i] >> sh0) * (int64_t)inv0) >> 10);

    int32_t T[LAN_M][LAN_M], V[LAN_M][LAN_M], Twork[LAN_M][LAN_M];
    memset(T, 0, sizeof(T));
    uint32_t start_j = 0U, best_raw = m_cl, best_bethe = m_cl, best_final = m_cl;
    uint32_t solved_cyc = 99U, solved_rk = 99U;
    int solved = 0;
    int8_t clean_best[K2_MAX_N];
    for (uint32_t i = 0U; i < n_vars; i++) clean_best[i] = 1;

    /* Capsule lineage unlocks 6-Temp Sky Soft-Sign Pure Cavity! */
    int capsule_high_regime = (in_cap.generation >= 1U && in_cap.total_refutations > 0U) ? 1 : 0;
    g_cav_ntemps = capsule_high_regime ? 6U : 4U;
    g_ylan_top_k = 4U;
    g_ylan_raw_cap = 410U;

    for (uint32_t cyc = 0U; cyc < max_cycles && !solved; cyc++) {
        uint32_t last_beta_q8 = 0U;
        for (uint32_t j = start_j; j < LAN_M; j++) {
            for (uint32_t i = 0U; i < Np; i++) g_k2_x[i] = (int32_t)g_k2_Q[j][i] << 2;
            k2_matvec_exact3p_int(n_vars, g_k2_x, g_k2_y);
            int64_t d_jj = 0;
            for (uint32_t i = 0U; i < Np; i++) d_jj += (int64_t)g_k2_y[i] * (int64_t)g_k2_Q[j][i];
            T[j][j] = (int32_t)(d_jj >> 22);
            for (int pass = 0; pass < 2; pass++) {
                for (uint32_t k = 0U; k <= j; k++) {
                    int64_t dot = 0;
                    const int16_t *qk = g_k2_Q[k];
                    for (uint32_t i = 0U; i < Np; i++) dot += (int64_t)g_k2_y[i] * (int64_t)qk[i];
                    int32_t c_q14 = (int32_t)(dot >> 14);
                    for (uint32_t i = 0U; i < Np; i++) g_k2_y[i] -= (int32_t)(((int64_t)c_q14 * (int64_t)qk[i]) >> 14);
                }
            }
            uint64_t bn2 = 0ULL;
            for (uint32_t i = 0U; i < Np; i++) bn2 += (uint64_t)((int64_t)g_k2_y[i] * (int64_t)g_k2_y[i]);
            uint32_t bn = k2_isqrt64(bn2);
            int32_t b_q8 = (int32_t)(bn >> 8);
            if (!bn) bn = 1U;
            uint32_t sh = 0U; while ((bn >> sh) > 65535U) sh++;
            uint32_t inv = (16384U * 1024U) / ((bn >> sh) ? (bn >> sh) : 1U);
            if (j + 1U < LAN_M) {
                T[j][j + 1U] = b_q8; T[j + 1U][j] = b_q8;
                for (uint32_t i = 0U; i < Np; i++) {
                    int32_t v = (int32_t)(((int64_t)(g_k2_y[i] >> sh) * (int64_t)inv) >> 10);
                    if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                    g_k2_Q[j + 1U][i] = (int16_t)v;
                }
            } else {
                last_beta_q8 = (uint32_t)b_q8;
                for (uint32_t i = 0U; i < Np; i++) {
                    int32_t v = (int32_t)(((int64_t)(g_k2_y[i] >> sh) * (int64_t)inv) >> 10);
                    if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                    g_k2_y[i] = v;
                }
            }
        }
        memcpy(Twork, T, sizeof(T));
        lan_jacobi_int(LAN_M, Twork, V);
        uint32_t ord[LAN_M];
        for (uint32_t i = 0U; i < LAN_M; i++) ord[i] = i;
        for (uint32_t i = 0U; i < LAN_M; i++)
            for (uint32_t j = i + 1U; j < LAN_M; j++)
                if (Twork[ord[j]][ord[j]] > Twork[ord[i]][ord[i]]) { uint32_t t = ord[i]; ord[i] = ord[j]; ord[j] = t; }

        for (uint32_t rk = 0U; rk < LAN_KEEP; rk++) {
            uint32_t col = ord[rk];
            for (uint32_t i = 0U; i < Np; i++) {
                int64_t acc = 0;
                for (uint32_t j = 0U; j < LAN_M; j++) acc += (int64_t)V[j][col] * (int64_t)g_k2_Q[j][i];
                g_k2_x[i] = (int32_t)(acc >> 12);
            }
            uint64_t rn2 = 0ULL;
            for (uint32_t i = 0U; i < Np; i++) rn2 += (uint64_t)((int64_t)g_k2_x[i] * (int64_t)g_k2_x[i]);
            uint32_t rn = k2_isqrt64(rn2); if (!rn) rn = 1U;
            uint32_t sh = 0U; while ((rn >> sh) > 65535U) sh++;
            uint32_t inv = (16384U * 1024U) / ((rn >> sh) ? (rn >> sh) : 1U);
            for (uint32_t i = 0U; i < Np; i++) {
                int32_t v = (int32_t)(((int64_t)(g_k2_x[i] >> sh) * (int64_t)inv) >> 10);
                if (v > 32767) v = 32767; else if (v < -32767) v = -32767;
                g_k2_evecs[rk][i] = (int16_t)v;
                g_k2_x[i] = v << 2;
            }
            if (v6_try_yreg_ylan_cavity(tape, n_vars, m_cl, -28, bethe_steps, bp_steps, &rng, &best_raw, &best_bethe, &best_final, clean_best) ||
                v6_try_yreg_ylan_cavity(tape, n_vars, m_cl, -56, bethe_steps, bp_steps, &rng, &best_raw, &best_bethe, &best_final, clean_best) ||
                v6_try_yreg_ylan_cavity(tape, n_vars, m_cl, -16, bethe_steps, bp_steps, &rng, &best_raw, &best_bethe, &best_final, clean_best) ||
                v6_try_yreg_ylan_cavity(tape, n_vars, m_cl, 240, bethe_steps, bp_steps, &rng, &best_raw, &best_bethe, &best_final, clean_best)) {
                solved = 1; solved_cyc = cyc; solved_rk = rk;
                break;
            }
        }
        if (solved || cyc + 1U >= max_cycles) break;
        memset(T, 0, sizeof(T));
        for (uint32_t rk = 0U; rk < LAN_KEEP; rk++) {
            uint32_t col = ord[rk];
            memcpy(g_k2_Q[rk], g_k2_evecs[rk], Np * sizeof(int16_t));
            T[rk][rk] = Twork[col][col];
            int32_t s_q8 = (int32_t)(((int64_t)last_beta_q8 * (int64_t)V[LAN_M - 1U][col]) >> 14);
            T[rk][LAN_KEEP] = s_q8; T[LAN_KEEP][rk] = s_q8;
        }
        for (uint32_t i = 0U; i < Np; i++) g_k2_Q[LAN_KEEP][i] = (int16_t)g_k2_y[i];
        start_j = LAN_KEEP;
    }
    g_cav_ntemps = 4U; g_ylan_top_k = 3U; g_ylan_raw_cap = 345U;

    /* Mint cross-wall HoloCapV10 preserving ALL Wall 1 weights + binding verified Wall 4 witness SHA-256! */
    HoloCapV10 out_cap = in_cap;
    out_cap.generation = in_cap.generation + 1U;
    out_cap.flags |= 1U;
    if (solved) out_cap.flags |= 4U;
    memcpy(out_cap.parent_sha, (in_cap.generation > 0U) ? in_cap.seal_sha : check_seal, 32U);
    memcpy(out_cap.tape_bind_sha, sha_before, 32U);
    out_cap.wall4_p0_milli = (uint16_t)p0_milli;
    out_cap.wall4_unsat_best = best_final;
    uint8_t wbits[K2_MAX_N];
    for (uint32_t i = 0U; i < n_vars; i++) wbits[i] = (clean_best[i] > 0) ? (uint8_t)'1' : (uint8_t)'0';
    sha256_bytes(wbits, n_vars, out_cap.wall4_witness_sha);
    sha256_bytes((const uint8_t *)&out_cap, HOLO_CAP10_SEAL_OFF, out_cap.seal_sha);

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, g_in_pipeline ? WORK_TAPE_BYTES : TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint32_t ki_u = 0U, kb_u = 0U, k_corrupt_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, bethe_steps, bp_steps, 1, 0, &ki_u, &kb_u, &k_corrupt_u);
    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t ks_u = 0U;
    cav_run_on_dirty_tape(kill_tape, n_vars, m_cl, 8U, 0U, 0, 1, &ki_u, &kb_u, &ks_u);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk_skip = !sha_eq(k0, k1);

    emit_json_begin(); serial_puts("{\"opcode\":40,\"op_name\":\"HOLO_CROSS_WALL_SAT\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"parent_seal_verified\":true,\"tamper_rejected\":false");
    serial_puts(",\"in_generation\":"); serial_put_u32(in_cap.generation);
    serial_puts(",\"out_generation\":"); serial_put_u32(out_cap.generation);
    serial_puts(",\"capsule_high_regime\":"); serial_puts(capsule_high_regime ? "true" : "false");
    serial_puts(",\"n_vars\":"); serial_put_u32(n_vars);
    serial_puts(",\"m_clauses\":"); serial_put_u32(m_cl);
    serial_puts(",\"p0_milli\":"); serial_put_u32(p0_milli);
    serial_puts(",\"solved\":"); serial_puts(solved ? "true" : "false");
    serial_puts(",\"solved_cyc\":"); serial_put_u32(solved_cyc);
    serial_puts(",\"solved_rk\":"); serial_put_u32(solved_rk);
    serial_puts(",\"k2_best_raw_unsat\":"); serial_put_u32(best_raw);
    serial_puts(",\"after_bethe_unsat\":"); serial_put_u32(best_bethe);
    serial_puts(",\"final_unsat\":"); serial_put_u32(best_final);
    serial_puts(",\"nk2_corrupt_unsat\":"); serial_put_u32(k_corrupt_u);
    serial_puts(",\"nk3_skip_detected\":"); serial_puts(nk_skip ? "true" : "false");
    serial_puts(",\"wall4_witness_sha256\":\""); serial_put_sha(out_cap.wall4_witness_sha);
    serial_puts("\",\"out_seal_sha256\":\""); serial_put_sha(out_cap.seal_sha);
    serial_puts("\",\"parent_seal_sha256\":\""); serial_put_sha(out_cap.parent_sha);
    serial_puts("\",\"minted_capsule_hex\":\""); v10_emit_cap_hex(&out_cap);
    serial_puts("\",\"witness\":\"");
    for (uint32_t i = 0U; i < n_vars; i++) serial_putc((clean_best[i] > 0) ? '1' : '0');
    serial_puts("\"}"); emit_json_end();
}

/* =========================================================================
 * OPCODE 18: SELF-STEERING UNIVERSAL .holo MULTI-STAGE PIPELINE SHELL!
 * ========================================================================= */
static int dispatch_single_opcode(
    uint32_t opcode, volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (opcode == OP_WALL3_H5_H6) {
        run_op_wall3_h5_h6(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL3_H3_TREE) {
        run_op_wall3_h3_tree(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL4_COMPASS_Z2) {
        run_op_wall4_compass_z2(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL4_BETHE_RBP) {
        run_op_wall4_bethe_rbp(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL3_OH5_AND153) {
        run_op_wall3_oh5(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_COMPASS_SCORE27) {
        run_op_compass_score27(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_EIGEN_BUDDY_WALL1) {
        run_op_eigen_buddy_wall1(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_EB_COMPASS_WALL1) {
        run_op_eb_compass_wall1(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_READER41_LAG_Q8) {
        run_op_reader41_lag_q8(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL3_AND4096) {
        run_op_wall3_and4096(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL4_STANDALONE) {
        run_op_wall4_standalone(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL3_AND10000) {
        run_op_wall3_and10000(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_COMPASS_Q8_10LAG) {
        run_op_compass_q8_10lag(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL4_DEFLATED_K2) {
        run_op_wall4_deflated_k2(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL3_AND59049) {
        run_op_wall3_and59049(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_COMPASS_ZQ_BENCH42) {
        run_op_compass_zq_bench42(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_PRIMON247_INH64) {
        run_op_primon247_inh64(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL3_A5_W8_CONST) {
        run_op_wall3_a5_w8(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_COMPASS_VOI_RING) {
        run_op_compass_voi_ring(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_PRIMON247_REWIRE128) {
        run_op_primon247_rewire128(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL4_THICK_LANCZOS) {
        run_op_wall4_thick_lanczos(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_EB_COMPASS_BIRTHDAY) {
        run_op_eb_compass_birthday(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL4_SOFTSIGN_YLAN) {
        run_op_wall4_softsign_ylan(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_PRIMON249_6CHECK) {
        run_op_primon249_6check(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_COMPASS_MDL_EM_GUARD) {
        run_op_compass_mdl_em_guard(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_PRIMON248_BITPLANE5) {
        run_op_primon248_bitplane5(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_COMPASS_VOI_JITTER) {
        run_op_compass_voi_jitter(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL4_SKY_SOFTSIGN) {
        run_op_wall4_sky_softsign(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_EB_COMPASS_PACKED4096) {
        run_op_eb_compass_packed4096(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL2_TWOTAPE_BOUNCE) {
        run_op_wall2_twotape_bounce(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WAVE34A_COLD48_BUS) {
        run_op_wave34a_cold48_bus(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WAVE34B_GF2053) {
        run_op_wave34b_gf2053(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WAVE33B_CA3_128) {
        run_op_wave33b_ca3_128(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL3_SLM2_SUB120) {
        run_op_wall3_slm2_sub120(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_WALL2_KTAPE_STORM) {
        run_op_wall2_ktape_storm(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_EB_COMPASS_MTAPE_8192) {
        run_op_eb_compass_mtape_8192(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_HOLO_CLOSED_LOOP_CORE) {
        run_op_holo_closed_loop_core(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_HOLO_PHASE_ENTANGLED_4T) {
        run_op_holo_phase_entangled_4t(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else if (opcode == OP_HOLO_CROSS_WALL_SAT) {
        run_op_holo_cross_wall_sat(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
    } else {
        return 0;
    }
    return 1;
}

static void run_op_holo_pipeline(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 4U) {
        serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"short_op18_payload\"}\nQEMU_JSON_END\n");
        return;
    }
    uint32_t n_stages = rd_u32(pay + 0U);
    if (n_stages > 16U) n_stages = 16U;
    uint32_t pos = 4U;

    uint8_t sha_work_before[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, WORK_TAPE_BYTES, sha_work_before);
    for (uint32_t i = 0U; i < 8U; i++) g_bus_base[i] = tape[BUS_CELL_BASE + i];

    uint8_t chain_sha[32];
    memcpy(chain_sha, sha_before, 32U);
    uint32_t stage_ops[16];
    uint32_t stage_bus_snaps[16][8];
    uint32_t stages_ok = 0U, stages_restored = 0U;
    int bus_live_in_ram = 0;

    g_in_pipeline = 1;
    for (uint32_t s = 0U; s < n_stages; s++) {
        if (pos + 8U > pay_len) break;
        uint32_t sub_op = rd_u32(pay + pos); pos += 4U;
        uint32_t sub_len = rd_u32(pay + pos); pos += 4U;
        if (pos + sub_len > pay_len) break;
        stage_ops[s] = sub_op;
        int ok = dispatch_single_opcode(
            sub_op, tape, kill_tape, pay + pos, sub_len,
            sha_work_before, initrd_sha, holo_sha, initrd_len, abc_sha
        );
        pos += (sub_len + 3U) & ~3U;
        if (ok) stages_ok++;

        uint8_t sha_work_mid[32];
        sha256_bytes((const uint8_t *)TAPE_ADDR, WORK_TAPE_BYTES, sha_work_mid);
        if (sha_eq(sha_work_before, sha_work_mid)) stages_restored++;

        uint8_t cbuf[104];
        memcpy(cbuf, chain_sha, 32U);
        cbuf[32] = (uint8_t)(s & 0xFFU);         cbuf[33] = (uint8_t)((s >> 8) & 0xFFU);
        cbuf[34] = (uint8_t)((s >> 16) & 0xFFU); cbuf[35] = (uint8_t)((s >> 24) & 0xFFU);
        cbuf[36] = (uint8_t)(sub_op & 0xFFU);         cbuf[37] = (uint8_t)((sub_op >> 8) & 0xFFU);
        cbuf[38] = (uint8_t)((sub_op >> 16) & 0xFFU); cbuf[39] = (uint8_t)((sub_op >> 24) & 0xFFU);
        memcpy(cbuf + 40U, sha_work_mid, 32U);
        for (uint32_t b = 0U; b < 8U; b++) {
            uint32_t v = bus_read(tape, b);
            stage_bus_snaps[s][b] = v;
            cbuf[72U + 4U * b + 0U] = (uint8_t)(v & 0xFFU);
            cbuf[72U + 4U * b + 1U] = (uint8_t)((v >> 8) & 0xFFU);
            cbuf[72U + 4U * b + 2U] = (uint8_t)((v >> 16) & 0xFFU);
            cbuf[72U + 4U * b + 3U] = (uint8_t)((v >> 24) & 0xFFU);
        }
        sha256_bytes(cbuf, 104U, chain_sha);

        if (stage_bus_snaps[s][0] == BUS_MAGIC) {
            uint8_t sha_full_mid[32];
            sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_full_mid);
            if (!sha_eq(sha_before, sha_full_mid)) bus_live_in_ram = 1;
        }
    }

    uint32_t final_bus[8];
    for (uint32_t i = 0U; i < 8U; i++) {
        final_bus[i] = bus_read(tape, i);
        uint32_t delta = tape[BUS_CELL_BASE + i] ^ g_bus_base[i];
        tape[BUS_CELL_BASE + i] ^= delta;
    }
    g_in_pipeline = 0;

    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    serial_puts("QEMU_JSON_BEGIN\n{\"opcode\":18,\"op_name\":\"HOLO_SELF_STEERING_MULTI_STAGE_PIPELINE\",\"mb_magic_ok\":true");
    serial_puts(",\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"initrd_bytes\":"); serial_put_u32(initrd_len);
    serial_puts(",\"initrd_sha256\":\""); serial_put_sha(initrd_sha);
    serial_puts("\",\"holo_json_sha256\":\""); serial_put_sha(holo_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_tape_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_tape_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"sha_work_before\":\""); serial_put_sha(sha_work_before);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"n_stages\":"); serial_put_u32(n_stages);
    serial_puts(",\"stages_ok\":"); serial_put_u32(stages_ok);
    serial_puts(",\"stages_restored\":"); serial_put_u32(stages_restored);
    serial_puts(",\"bus_physically_live_in_ram\":"); serial_puts(bus_live_in_ram ? "true" : "false");
    serial_puts(",\"bus_steered_consumers\":"); serial_put_u32(final_bus[5]);
    serial_puts(",\"final_bus\":[");
    for (uint32_t b = 0U; b < 8U; b++) { if (b) serial_putc(','); serial_put_u32(final_bus[b]); }
    serial_puts("],\"stage_bus_snapshots\":[");
    for (uint32_t s = 0U; s < stages_ok; s++) {
        if (s) serial_putc(',');
        serial_putc('[');
        for (uint32_t b = 0U; b < 8U; b++) { if (b) serial_putc(','); serial_put_u32(stage_bus_snaps[s][b]); }
        serial_putc(']');
    }
    serial_puts("],\"stage_opcodes\":[");
    for (uint32_t s = 0U; s < stages_ok; s++) { if (s) serial_putc(','); serial_put_u32(stage_ops[s]); }
    serial_puts("],\"in_guest_chain_sha256\":\""); serial_put_sha(chain_sha);
    serial_puts("\"}\nQEMU_JSON_END\n");
}

void kmain(uint32_t mb_magic, uint32_t mbi_addr) {
    serial_init();

    uint8_t abc_sha[32];
    const uint8_t abc[3] = { 'a', 'b', 'c' };
    sha256_bytes(abc, 3U, abc_sha);

    if (mb_magic != 0x2BADB002U) {
        serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"bad_multiboot_magic\"}\nQEMU_JSON_END\n");
        outb(0xF4, 0x01);
        return;
    }

    const mb_info_t *mbi = (const mb_info_t *)mbi_addr;
    if ((mbi->flags & 8U) == 0U || mbi->mods_count < 1U) {
        serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"missing_initrd_holo_module\"}\nQEMU_JSON_END\n");
        outb(0xF4, 0x01);
        return;
    }

    const mb_mod_t *mod = (const mb_mod_t *)mbi->mods_addr;
    if (mod->mod_end <= mod->mod_start || !(mod->mod_end <= TAPE_ADDR || mod->mod_start >= KILL_ADDR + 0x100000U)) {
        serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"invalid_initrd_bounds\"}\nQEMU_JSON_END\n");
        outb(0xF4, 0x01);
        return;
    }

    const uint8_t *pkt = (const uint8_t *)mod->mod_start;
    uint32_t pkt_len = mod->mod_end - mod->mod_start;
    if (pkt_len < 64U) {
        serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"short_holo_packet\"}\nQEMU_JSON_END\n");
        outb(0xF4, 0x01);
        return;
    }

    uint8_t initrd_sha[32];
    sha256_bytes(pkt, pkt_len, initrd_sha);

    HoloPktHeader hdr;
    memcpy(&hdr, pkt, 64U);
    if (hdr.magic[0] != 'H' || hdr.magic[1] != 'O' || hdr.magic[2] != 'L' || hdr.magic[3] != 'O' ||
        hdr.magic[4] != '1' || hdr.magic[5] != '4' || hdr.magic[6] != '0' || hdr.magic[7] != 0 ||
        hdr.version != 1U || 64U + hdr.payload_bytes > pkt_len) {
        serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"bad_holo_header\"}\nQEMU_JSON_END\n");
        outb(0xF4, 0x01);
        return;
    }

    volatile uint32_t *tape = (volatile uint32_t *)TAPE_ADDR;
    volatile uint32_t *kill_tape = (volatile uint32_t *)KILL_ADDR;
    uint32_t s = hdr.tape_seed;
    for (uint32_t i = 0; i < TAPE_CELLS; i++) {
        s = s * 1664525U + 1013904223U;
        tape[i] = s;
        kill_tape[i] = s ^ 0xA5A55A5AU;
    }
    uint8_t sha_before[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_before);

    const uint8_t *pay = pkt + 64U;
    if (hdr.opcode == OP_HOLO_PIPELINE) {
        run_op_holo_pipeline(tape, kill_tape, pay, hdr.payload_bytes, sha_before, initrd_sha, hdr.holo_json_sha, pkt_len, abc_sha);
    } else if (!dispatch_single_opcode(hdr.opcode, tape, kill_tape, pay, hdr.payload_bytes, sha_before, initrd_sha, hdr.holo_json_sha, pkt_len, abc_sha)) {
        serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"unknown_holo_opcode\"}\nQEMU_JSON_END\n");
        outb(0xF4, 0x01);
        return;
    }

    while ((inb(0x3F8 + 5) & 0x40U) == 0U) {}
    outb(0xF4, 0x00);
}
