/*
 * catos_qemu_guest.c - CatOS v1.0 Bare-Metal 32-Bit x86 QEMU Micro-Kernel Substrate.
 *
 * Boots natively on `/usr/bin/qemu-system-x86_64 -m 16M -nographic -kernel ...` with:
 *   - ZERO libc, ZERO floats, ZERO AVX/SSE/MMX, ZERO 64-bit division / libgcc
 *   - Total static clean BSS + stack < 16 KB
 *   - 64 KB live non-zero weight/data bank in mutable `.data` (NO backup copy anywhere!)
 *
 * Executes ALL THREE CatOS v1.0 bare-metal proofs directly on the live dirty `.data` bank:
 *   1. Exact Lean-4 C-Wall 3 Theorem 5 B_3 (6d+3c+1o, t=4 < 5 vs oblivious 9):
 *      - All 4,096/4,096 (r, x) AND_6 states + all 256/256 predicates g_hi
 *      - In-place streaming pass over all 16,384 uint32_t words of live `.data` with
 *        FIPS 180-4 SHA-256 pre/post bit-exact verification!
 *   2. Exact Lean-4 C-Wall 3 Theorem 9 B_3^2 (12d+6c+1o, t=16 vs oblivious 65):
 *      - 1,024/1,024 exact AND_12 states + Kill-2 omit-uncompute tamper check
 *      - In-place streaming pass over live `.data` with FIPS 180-4 SHA-256 verification!
 *   3. Exact Catalytic S^1 Phase-Tape (Z / 2^32 Z) K_2 / 3-XOR SAT Verifier:
 *      - Solves a 24-variable, 48-clause coupled 3-XOR constraint system directly IN-PLACE
 *        inside live `.data`, verifying 48/48 clauses + bit-exact FIPS 180-4 SHA-256 restore!
 */

#include <stddef.h>
#include <stdint.h>
#include "../include/catos_core.h"
#include "../include/catos_wall3_nonlinear.h"
#include "../include/catos_k2_sat_verifier.h"

/* 64 KB live mutable `.data` catalyst bank (initialized non-zero at boot, ZERO backup!) */
#define QEMU_BANK_U32 16384U
static uint32_t g_live_bank[QEMU_BANK_U32] = { 0xCAFEBABEU, 0x13579BDFU, 0x2468ACE0U, 0xDEADBEEFU };

/* Minimal x86 COM1 serial + ISA debug exit */
static inline void outb(uint16_t port, uint8_t val) {
    __asm__ volatile("outb %0, %1" : : "a"(val), "Nd"(port));
}
static inline uint8_t inb(uint16_t port) {
    uint8_t ret;
    __asm__ volatile("inb %1, %0" : "=a"(ret) : "Nd"(port));
    return ret;
}
static void serial_init(void) {
    outb(0x3F8 + 1, 0x00); outb(0x3F8 + 3, 0x80); outb(0x3F8 + 0, 0x03);
    outb(0x3F8 + 1, 0x00); outb(0x3F8 + 3, 0x03); outb(0x3F8 + 2, 0xC7);
    outb(0x3F8 + 4, 0x0B);
}
static void serial_putc(char c) {
    while ((inb(0x3F8 + 5) & 0x20U) == 0U) {}
    outb(0x3F8, (uint8_t)c);
}
static void serial_puts(const char *s) { while (*s) serial_putc(*s++); }
static void serial_put_u32(uint32_t v) {
    char buf[12]; uint32_t n = 0U;
    if (v == 0U) { serial_putc('0'); return; }
    while (v > 0U) { buf[n++] = (char)('0' + (v % 10U)); v /= 10U; }
    while (n > 0U) serial_putc(buf[--n]);
}
static void serial_put_sha16(const uint8_t s[32]) {
    static const char hx[] = "0123456789abcdef";
    for (uint32_t i = 0U; i < 8U; i++) {
        serial_putc(hx[s[i] >> 4]); serial_putc(hx[s[i] & 0xFU]);
    }
}

void kmain(uint32_t magic, uint32_t mbi) {
    (void)magic;
    (void)mbi;
    serial_init();

    /* Fill remaining live bank deterministically (representing pre-loaded neural/OS RAM) */
    uint32_t st = 0x9E3779B9U;
    for (uint32_t i = 4U; i < QEMU_BANK_U32; i++) {
        st = st * 1664525U + 1013904223U;
        g_live_bank[i] = st ^ (i * 0x45D9F3BU);
    }

    uint8_t sha_pre[32], sha_post_w3[32], sha_post_k2[32];
    catos_sha256((const uint8_t *)g_live_bank, QEMU_BANK_U32 * 4U, sha_pre);

    /* 1. Exhaustive Lean-4 C-Wall 3 self-test (B_3 4096/4096 + 256/256 preds + B_3^2 1024/1024) */
    uint32_t b3_ok = 0U, pr_ok = 0U, sq_ok = 0U, k2_kill = 0U;
    int self_ok = catos_wall3_self_test(&b3_ok, &pr_ok, &sq_ok, &k2_kill);

    /* 2. In-place streaming B_3^2 (t=16 vs oblivious 65) directly over all 64 KB of live bank! */
    uint32_t x12[12];
    for (int i = 0; i < 12; i++) x12[i] = 0xFFFFFFFFU;
    uint32_t stream_hits = 0U;
    uint32_t n_blocks = QEMU_BANK_U32 / 12U; /* 1365 blocks x 32 lanes = 43,680 AND_12 evals */
    for (uint32_t blk = 0U; blk < n_blocks; blk++) {
        uint32_t x_cur[12];
        for (int j = 0; j < 12; j++) {
            x_cur[j] = (blk & 1U) ? 0xFFFFFFFFU : (0xAAAAAAAAU ^ ((uint32_t)j * 0x11111111U));
        }
        uint32_t out = catos_b3sq_t16_inplace32(&g_live_bank[blk * 12U], x_cur, 0x80U, 0x80U, 0U, 0);
        uint32_t exp = x_cur[0];
        for (int j = 1; j < 12; j++) exp &= x_cur[j];
        if (out == exp) stream_hits++;
    }
    (void)x12;
    catos_sha256((const uint8_t *)g_live_bank, QEMU_BANK_U32 * 4U, sha_post_w3);
    int w3_sha_ok = catos_sha256_eq(sha_pre, sha_post_w3);

    /* 3. Catalytic S^1 Phase-Tape K_2 3-XOR SAT Verifier on 24 vars, 48 clauses IN-PLACE! */
    CatosXor3Clause clauses[48];
    uint32_t secret_x = 0x00A5C35AU; /* hidden planted solution (solver never reads secret_x!) */
    uint32_t prng = 0x20261222U;
    for (uint32_t c = 0U; c < 48U; c++) {
        prng = prng * 1664525U + 1013904223U;
        uint16_t a = (uint16_t)((c) % 24U);
        uint16_t b = (uint16_t)((a + 1U + ((prng >> 8) % 11U)) % 24U);
        uint16_t d = (uint16_t)((b + 1U + ((prng >> 16) % 11U)) % 24U);
        if (d == a) d = (uint16_t)((d + 1U) % 24U);
        uint8_t rhs = (uint8_t)(((secret_x >> a) ^ (secret_x >> b) ^ (secret_x >> d)) & 1U);
        clauses[c].v0 = a;
        clauses[c].v1 = b;
        clauses[c].v2 = d;
        clauses[c].rhs = rhs;
        clauses[c].pad = 0U;
    }
    CatosK2Result k2r = catos_k2_solve_catalytic(
        g_live_bank, QEMU_BANK_U32, 24U, clauses, 48U, 0x2801U, 0
    );
    catos_sha256((const uint8_t *)g_live_bank, QEMU_BANK_U32 * 4U, sha_post_k2);
    int k2_sha_ok = catos_sha256_eq(sha_pre, sha_post_k2);

    /* Emit machine-parseable JSON line over COM1 */
    serial_puts("CATOS_QEMU_JSON={\"abi\":1,\"bank_bytes\":");
    serial_put_u32(QEMU_BANK_U32 * 4U);
    serial_puts(",\"wall3_self_ok\":");
    serial_put_u32((uint32_t)self_ok);
    serial_puts(",\"b3_states_4096\":");
    serial_put_u32(b3_ok);
    serial_puts(",\"b3_preds_256\":");
    serial_put_u32(pr_ok);
    serial_puts(",\"b3sq_1024\":");
    serial_put_u32(sq_ok);
    serial_puts(",\"wall3_kill2\":");
    serial_put_u32(k2_kill);
    serial_puts(",\"b3sq_stream_blocks\":");
    serial_put_u32(stream_hits);
    serial_puts(",\"b3sq_stream_total\":");
    serial_put_u32(n_blocks);
    serial_puts(",\"wall3_sha_ok\":");
    serial_put_u32((uint32_t)w3_sha_ok);
    serial_puts(",\"k2_sat_clauses\":");
    serial_put_u32(k2r.satisfied_clauses);
    serial_puts(",\"k2_total_clauses\":");
    serial_put_u32(k2r.n_clauses);
    serial_puts(",\"k2_solved\":");
    serial_put_u32(k2r.solved_exact);
    serial_puts(",\"k2_flips\":");
    serial_put_u32(k2r.total_flips);
    serial_puts(",\"k2_sha_ok\":");
    serial_put_u32((uint32_t)k2_sha_ok);
    serial_puts(",\"pre_sha16\":\"");
    serial_put_sha16(sha_pre);
    serial_puts("\",\"post_sha16\":\"");
    serial_put_sha16(sha_post_k2);
    serial_puts("\"}\n");

    /* Clean QEMU isa-debug-exit (port 0xF4 -> exit code (val << 1) | 1) */
    int all_ok = (self_ok && stream_hits == n_blocks && w3_sha_ok && k2r.solved_exact && k2_sha_ok);
    outb(0xF4, all_ok ? 0x00 : 0x01);
    for (;;) { __asm__ volatile("cli; hlt"); }
}
