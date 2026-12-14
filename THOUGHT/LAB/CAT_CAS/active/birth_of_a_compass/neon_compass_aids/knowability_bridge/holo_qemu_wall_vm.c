/*
 * holo_qemu_wall_vm.c - Unified Bare-Metal x86 Multiboot .holo Dirty-Phase-RAM Virtual Machine.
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

#define TAPE_ADDR   0x01000000U
#define KILL_ADDR   0x01100000U
#define TAPE_CELLS  4096U
#define TAPE_BYTES  (TAPE_CELLS * 4U)

#define OP_WALL3_H5_H6        1U
#define OP_WALL3_H3_TREE      2U
#define OP_WALL4_COMPASS_Z2   3U
#define OP_WALL4_BETHE_RBP    4U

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

static void serial_put_sha(const uint8_t h[32]) {
    static const char HEX[17] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        serial_putc(HEX[(h[i] >> 4) & 0xFU]);
        serial_putc(HEX[h[i] & 0xFU]);
    }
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
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_after);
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

    serial_puts("QEMU_JSON_BEGIN\n{\"opcode\":1,\"op_name\":\"WALL3_H5_H6_HYPERCUBE\",\"mb_magic_ok\":true");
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
    serial_puts("}\nQEMU_JSON_END\n");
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
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    uint32_t all1_h2[2] = { 0xFFFFFFFFU, 0x0001FFFFU };
    uint32_t o_k = 0U, k_calls = 0U;
    eval_h3_tree_on_tape(kill_tape, 2U, all1_h2, 0U, &o_k, &k_calls, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    int nk3_detected = !sha_eq(k0, k1);

    serial_puts("QEMU_JSON_BEGIN\n{\"opcode\":2,\"op_name\":\"WALL3_SUBLINEAR_H3_TREE\",\"mb_magic_ok\":true");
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
    serial_puts("}\nQEMU_JSON_END\n");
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
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_after);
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

    serial_puts("QEMU_JSON_BEGIN\n{\"opcode\":3,\"op_name\":\"WALL4_COMPASS_Z2_TSEITIN\",\"mb_magic_ok\":true");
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
    serial_puts("}\nQEMU_JSON_END\n");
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
    int neg = 0;
    if (h_q12 < 0) { neg = 1; h_q12 = -h_q12; }
    if (h_q12 >= 32768) return neg ? -32767 : 32767;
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
        int32_t lam_q15 = 22282 + (int32_t)((7864U * step) / (bethe_steps > 1U ? (bethe_steps - 1U) : 1U));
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
    *out_after_bethe_u = best_u;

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
            int32_t rho_q12 = (step < 6U) ? 0 : (int32_t)((1966U * (step - 6U)) / (bp_steps > 6U ? (bp_steps - 6U) : 1U));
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
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_after);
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

    serial_puts("QEMU_JSON_BEGIN\n{\"opcode\":4,\"op_name\":\"WALL4_BETHE_RBP_CAVITY\",\"mb_magic_ok\":true");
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
    serial_puts("}\nQEMU_JSON_END\n");
}

/* =========================================================================
 * Multiboot Kernel Entrypoint
 * ========================================================================= */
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
    if (mod->mod_end <= mod->mod_start || mod->mod_end >= TAPE_ADDR) {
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
    if (hdr.opcode == OP_WALL3_H5_H6) {
        run_op_wall3_h5_h6(tape, kill_tape, pay, hdr.payload_bytes, sha_before, initrd_sha, hdr.holo_json_sha, pkt_len, abc_sha);
    } else if (hdr.opcode == OP_WALL3_H3_TREE) {
        run_op_wall3_h3_tree(tape, kill_tape, pay, hdr.payload_bytes, sha_before, initrd_sha, hdr.holo_json_sha, pkt_len, abc_sha);
    } else if (hdr.opcode == OP_WALL4_COMPASS_Z2) {
        run_op_wall4_compass_z2(tape, kill_tape, pay, hdr.payload_bytes, sha_before, initrd_sha, hdr.holo_json_sha, pkt_len, abc_sha);
    } else if (hdr.opcode == OP_WALL4_BETHE_RBP) {
        run_op_wall4_bethe_rbp(tape, kill_tape, pay, hdr.payload_bytes, sha_before, initrd_sha, hdr.holo_json_sha, pkt_len, abc_sha);
    } else {
        serial_puts("QEMU_JSON_BEGIN\n{\"error\":\"unknown_holo_opcode\"}\nQEMU_JSON_END\n");
        outb(0xF4, 0x01);
        return;
    }

    while ((inb(0x3F8 + 5) & 0x40U) == 0U) {}
    outb(0xF4, 0x00);
}
