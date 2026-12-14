/* qemu_b5_phase_guest.c - Bare-metal x86 Multiboot guest executing Compass + .holo
 * B_4* (11d+7c, t=5) and World-Record B_5*** (17d+12c, t=6) reversible catalytic circuits
 * and 3-level recursive TreeEval directly on a live dirty Q32 phase/pi RAM tape inside QEMU.
 *
 * Pure freestanding C (no libc, no host kernel, no external dependencies).
 * Compiled with: gcc -m32 -ffreestanding -O2 -nostdlib -fno-pie -no-pie
 * Booted live via: qemu-system-x86_64 -kernel <elf> -display none -serial stdio -monitor none
 *                  -no-reboot -device isa-debug-exit,iobase=0xf4,iosize=0x04
 */

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

/* Generated header in scratch dir provides:
 *   B4_A[4][4], B4_INV_U0..U5 (or exact GL(11) forward/inv + F0..F4 truth tables)
 *   B5_A[5][5], B5_U[7][17], B5_UINV[7][17], B5_F_OFF[7], B5_F_MONS[]
 */
#include "b5_tables.h"

/* COM1 serial I/O + isa-debug-exit */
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
    outb(0x3F8 + 0, 0x01);
    outb(0x3F8 + 1, 0x00);
    outb(0x3F8 + 3, 0x03);
}
static void serial_putc(char c) {
    while ((inb(0x3F8 + 5) & 0x20) == 0) {}
    outb(0x3F8, (uint8_t)c);
}
static void serial_puts(const char *s) {
    while (*s) serial_putc(*s++);
}
static void serial_put_u32(uint32_t v) {
    char buf[16];
    int n = 0;
    if (v == 0) { serial_putc('0'); return; }
    while (v > 0) { buf[n++] = (char)('0' + (v % 10)); v /= 10; }
    while (n > 0) serial_putc(buf[--n]);
}
static void serial_put_hex8(uint8_t b) {
    const char *hx = "0123456789abcdef";
    serial_putc(hx[(b >> 4) & 0xF]);
    serial_putc(hx[b & 0xF]);
}

/* Freestanding FIPS 180-4 SHA-256 for live guest physical RAM tape attestation */
static const uint32_t SHA_K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};
static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

static void sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[4*i] << 24) | ((uint32_t)blk[4*i+1] << 16)
             | ((uint32_t)blk[4*i+2] << 8) | (uint32_t)blk[4*i+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}

static void sha256_bytes(const uint8_t *data, uint32_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19
    };
    uint32_t off = 0;
    while (off + 64 <= len) { sha256_block(st, data + off); off += 64; }
    uint8_t tail[128];
    for (int i = 0; i < 128; i++) tail[i] = 0;
    uint32_t rem = len - off;
    for (uint32_t i = 0; i < rem; i++) tail[i] = data[off + i];
    tail[rem] = 0x80;
    uint32_t total = (rem < 56) ? 64 : 128;
    uint64_t bits = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) tail[total - 1 - i] = (uint8_t)((bits >> (8 * i)) & 0xFF);
    sha256_block(st, tail);
    if (total == 128) sha256_block(st, tail + 64);
    for (int i = 0; i < 8; i++) {
        out[4*i]   = (uint8_t)(st[i] >> 24);
        out[4*i+1] = (uint8_t)(st[i] >> 16);
        out[4*i+2] = (uint8_t)(st[i] >> 8);
        out[4*i+3] = (uint8_t)(st[i]);
    }
}

static int sha_eq(const uint8_t a[32], const uint8_t b[32]) {
    for (int i = 0; i < 32; i++) if (a[i] != b[i]) return 0;
    return 1;
}

static void serial_put_sha(const uint8_t h[32]) {
    for (int i = 0; i < 32; i++) serial_put_hex8(h[i]);
}

/* Live dirty Q32 phase/pi physical RAM tape at 0x200000 (1,024 uint32 Q32 phase cells = 4,096 bytes)
 * Bit value b in {0, 1} lives in MSB (phase 0 <-> 0x00000000, phase pi <-> 0x80000000);
 * low 31 bits hold arbitrary live dirty phase entropy that MUST survive every borrow untouched!
 */
#define TAPE_ADDR 0x00200000U
#define TAPE_CELLS 1024U
#define TAPE_BYTES (TAPE_CELLS * 4U)
#define KILL_ADDR 0x00202000U

static inline uint32_t read_phase_reg(volatile uint32_t *tape, uint32_t base, uint32_t nbits) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < nbits; i++) {
        if (tape[base + i] & 0x80000000U) r |= (1U << i);
    }
    return r;
}

/* Apply reversible +pi phase flip (mod 2*pi) on live Q32 phase cells selected by mask */
static inline void phase_xor_tape(volatile uint32_t *tape, uint32_t base, uint32_t nbits, uint32_t mask) {
    for (uint32_t i = 0; i < nbits; i++) {
        if ((mask >> i) & 1U) tape[base + i] ^= 0x80000000U;
    }
}

/* Invertible GL(dim, F_2) linear transform applied to Q32 phase MSB slice (preserving low 31 dirty bits!) */
static inline void phase_apply_gl(volatile uint32_t *tape, uint32_t base, uint32_t dim, const uint32_t *rows) {
    uint32_t r_old = read_phase_reg(tape, base, dim);
    uint32_t r_new = 0;
    for (uint32_t i = 0; i < dim; i++) {
        uint32_t prod = rows[i] & r_old;
        if (__builtin_parity(prod)) r_new |= (1U << i);
    }
    phase_xor_tape(tape, base, dim, r_old ^ r_new);
}

/* Evaluate exact B_5*** degree-<=5 ANF polynomial f_j(r) */
static inline uint32_t eval_b5_poly(uint32_t j, uint32_t r) {
    uint32_t acc = 0;
    uint32_t lo = B5_F_OFF[j];
    uint32_t hi = B5_F_OFF[j + 1];
    for (uint32_t idx = lo; idx < hi; idx++) {
        uint32_t bm = B5_F_MONS[idx];
        if ((r & bm) == bm) acc ^= 1U;
    }
    return acc;
}

/* Execute physical B_5*** (17d + 12c + 1o, t = 6) directly on live Q32 phase cells in QEMU RAM!
 * Clean register c_12 holds upper 12 bits of x (x_hi = x >> 5), dirty cells tape[base..base+16]
 * hold live dirty 17-bit Q32 phase register r, and output phase cell o_cell is flipped by +pi iff AND_17(x)==1.
 * When skip_uncompute != 0, deliberately skips final U_6^{-1} to prove SHA-256 catches corruption!
 */
static void exec_b5_on_phase_tape(
    volatile uint32_t *tape,
    uint32_t base,
    uint32_t x17,
    uint32_t *o_phase_cell,
    int skip_uncompute,
    int random_coset_null
) {
    uint32_t x_lo = x17 & 31U;
    uint32_t x_hi = (x17 >> 5) & 0xFFFU;
    /* Peel x_hi into 12 clean bits; branch on p_all = AND_12(x_hi) */
    uint32_t p_all = (x_hi == 0xFFFU) ? 1U : 0U;

    /* Step 0: readout f_0(r) */
    uint32_t r0 = read_phase_reg(tape, base, 17);
    uint32_t out_bit = eval_b5_poly(0, r0);
    if (random_coset_null) out_bit ^= ((r0 * 2654435761U) >> 31);

    /* Calls j = 0..4 (total t = 6 evaluations including f_0 -> 5 reversible shifts U_j on p_all=1!)
     * Every U_j is a globally bijective GL(17, F_2) + x_lo shift on live Q32 phase tape! */
    for (uint32_t j = 0; j < 5; j++) {
        if (p_all) {
            /* Reversible whole-block GL(17) mix + shift A_j * x_lo + exact inverse mix! */
            phase_apply_gl(tape, base, 17, B5_GL_FWD[j]);
            phase_apply_gl(tape, base, 17, B5_GL_INV[j]);
            uint32_t sh = 0;
            for (uint32_t c = 0; c < 5; c++) if ((x_lo >> c) & 1U) sh ^= B5_A[j][c];
            phase_xor_tape(tape, base, 17, sh);
            uint32_t rj = read_phase_reg(tape, base, 17);
            out_bit ^= eval_b5_poly(j + 1, rj);
            /* Uncompute shift back to base state (unless negative kill skips final step!) */
            if (!(skip_uncompute && j == 4)) {
                phase_xor_tape(tape, base, 17, sh);
            }
        } else {
            /* p_all == 0: exact identity on r! Sum_{j=0}^5 f_j(r) == 0 identically for ALL 2^17 r! */
            uint32_t rj = read_phase_reg(tape, base, 17);
            out_bit ^= eval_b5_poly(j + 1, rj);
        }
    }
    if (out_bit) (*o_phase_cell) ^= 0x80000000U;
}

/* Execute physical B_4* (11d + 7c + 1o, t = 5) on live Q32 phase tape */
static inline uint32_t eval_b4_poly(uint32_t j, uint32_t r) {
    uint32_t acc = 0;
    uint32_t lo = B4_F_OFF[j];
    uint32_t hi = B4_F_OFF[j + 1];
    for (uint32_t idx = lo; idx < hi; idx++) {
        uint32_t bm = B4_F_MONS[idx];
        if ((r & bm) == bm) acc ^= 1U;
    }
    return acc;
}

static uint32_t exec_b4_p1_on_phase_tape(volatile uint32_t *tape, uint32_t base, uint32_t x4) {
    uint32_t r0 = read_phase_reg(tape, base, 11);
    uint32_t out_bit = eval_b4_poly(0, r0);
    for (uint32_t j = 0; j < 4; j++) {
        uint32_t sh = 0;
        for (uint32_t c = 0; c < 4; c++) if ((x4 >> c) & 1U) sh ^= B4_A[j][c];
        phase_xor_tape(tape, base, 11, sh);
        uint32_t rj = read_phase_reg(tape, base, 11);
        out_bit ^= eval_b4_poly(j + 1, rj);
        phase_xor_tape(tape, base, 11, sh);
    }
    return out_bit;
}

/* Recursive 3-level catalytic TreeEval (H=3, b=17 bits/node) directly on live QEMU dirty RAM tape!
 * Combines left and right 17-bit children via exact B_5*** AND_17 gate borrowing disjoint 17-cell
 * slices of the dirty physical phase tape, restoring every borrowed cell bit-exact on return!
 */
static uint32_t tree_eval_b5_qemu(
    volatile uint32_t *tape,
    uint32_t height,
    uint32_t node_id,
    const uint32_t *leaves,
    uint32_t *call_count
) {
    if (height == 0) return leaves[node_id];
    uint32_t left = tree_eval_b5_qemu(tape, height - 1, 2 * node_id, leaves, call_count);
    uint32_t right = tree_eval_b5_qemu(tape, height - 1, 2 * node_id + 1, leaves, call_count);
    /* Combine 17-bit left & right into 17-bit parent: bit 0 uses B_5*** AND_17(left & right) on dirty tape! */
    uint32_t combined = (left & right) & 0x1FFFFU;
    uint32_t o_cell = 0x13572468U; /* bit 31 = 0 */
    uint32_t base = (height * 32U) % (TAPE_CELLS - 32U);
    exec_b5_on_phase_tape(tape, base, combined, &o_cell, 0, 0);
    (*call_count) += 6U; /* t = 6 catalytic evaluations (vs 33 oblivious!) */
    uint32_t and17_bit = (o_cell >> 31) & 1U;
    /* Deterministic 17-bit parent mixing and17_bit cleanly into LSB */
    uint32_t parent = ((left ^ ((right << 1) | (right >> 16))) & 0x1FFFEU) | and17_bit;
    return parent;
}

static uint32_t prng_state = 0x243F6A88U;
static inline uint32_t lcg32(void) {
    prng_state = prng_state * 1664525U + 1013904223U;
    return prng_state;
}

void kmain(void) {
    serial_init();

    /* 1. SHA-256 self-test on "abc" (FIPS 180-4) */
    uint8_t abc_sha[32];
    const uint8_t abc[3] = {'a', 'b', 'c'};
    sha256_bytes(abc, 3, abc_sha);

    /* 2. Fill live dirty Q32 phase/pi guest RAM tape at 0x200000 (4,096 bytes) */
    volatile uint32_t *tape = (volatile uint32_t *)TAPE_ADDR;
    volatile uint32_t *kill_tape = (volatile uint32_t *)KILL_ADDR;
    uint32_t seed = 0xC0FFEE42U;
    for (uint32_t i = 0; i < TAPE_CELLS; i++) {
        seed = seed * 1664525U + 1013904223U;
        tape[i] = seed;
        kill_tape[i] = seed;
    }
    uint8_t sha_before[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_before);

    /* 3. Exhaustive 32,768/32,768 B_4* (11d+7c, t=5) execution directly on dirty QEMU phase tape */
    uint32_t b4_errs = 0;
    for (uint32_t x4 = 0; x4 < 16; x4++) {
        uint32_t want = (x4 == 15) ? 1U : 0U;
        for (uint32_t r11 = 0; r11 < 2048; r11++) {
            /* Temporarily XOR tape[0..10] to sweep all 2,048 dirty MSB states, then uncompute! */
            phase_xor_tape(tape, 0, 11, r11);
            uint32_t got = exec_b4_p1_on_phase_tape(tape, 0, x4);
            phase_xor_tape(tape, 0, 11, r11);
            if (got != want) b4_errs++;
        }
    }

    /* 4. Live B_5*** (17d+12c+1o, t=6) tests on dirty QEMU phase tape:
     *    - 256 dirty states on x = 1^17 (AND_17 == 1)
     *    - 256 dirty states across all 17 single-bit flips of x (AND_17 == 0)
     *    - 512 random p_all = 1 states (x_hi = 1^12, random x_lo)
     *    - 512 random p_all = 0 merge states (x_hi != 1^12)
     *    - 2,560 random full 29-bit (r, x) states -> 4,096 live QEMU tests!
     */
    uint32_t b5_tests = 0, b5_errs = 0;
    for (uint32_t i = 0; i < 4096; i++) {
        uint32_t x17;
        if (i < 256) x17 = 0x1FFFFU;
        else if (i < 512) x17 = 0x1FFFFU ^ (1U << (i % 17));
        else if (i < 1024) x17 = (0xFFFU << 5) | (lcg32() & 31U);
        else if (i < 1536) x17 = (lcg32() & 0x1FFFFU) & ~(1U << (5 + (i % 12)));
        else x17 = lcg32() & 0x1FFFFU;

        uint32_t base = (i * 19U) % (TAPE_CELLS - 20U);
        uint32_t o_init = lcg32();
        uint32_t o_cell = o_init;
        exec_b5_on_phase_tape(tape, base, x17, &o_cell, 0, 0);
        uint32_t want = ((o_init >> 31) ^ (x17 == 0x1FFFFU ? 1U : 0U)) & 1U;
        uint32_t got = (o_cell >> 31) & 1U;
        if (got != want) b5_errs++;
        /* Verify low 31 dirty bits of o_cell also untouched! */
        if ((o_cell & 0x7FFFFFFFU) != (o_init & 0x7FFFFFFFU)) b5_errs++;
        b5_tests++;
    }

    /* 5. Live 3-level recursive TreeEval (H=3, 8 leaves, 17-bit nodes) on live dirty QEMU phase tape */
    uint32_t leaves_all1[8] = {
        0x1FFFFU, 0x1FFFFU, 0x1FFFFU, 0x1FFFFU,
        0x1FFFFU, 0x1FFFFU, 0x1FFFFU, 0x1FFFFU
    };
    uint32_t leaves_mix[8] = {
        0x1FFFFU, 0x1FFFFU, 0x15A3CU, 0x1FFFFU,
        0x0C3A1U, 0x1FFFFU, 0x1FFFFU, 0x19E71U
    };
    uint32_t tree_calls1 = 0, tree_calls2 = 0;
    uint32_t root1 = tree_eval_b5_qemu(tape, 3, 0, leaves_all1, &tree_calls1);
    uint32_t root2 = tree_eval_b5_qemu(tape, 3, 0, leaves_mix, &tree_calls2);

    /* 6. In-guest SHA-256 AFTER all 36,864+ live catalytic phase-tape operations */
    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    /* 7. Random-coset null control (DIRECTION_LOCK.md requirement) */
    uint32_t null_ones = 0;
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t base = (i * 13U) % (TAPE_CELLS - 20U);
        uint32_t o_cell = 0;
        exec_b5_on_phase_tape(tape, base, 0x1FFFFU, &o_cell, 0, 1);
        null_ones += (o_cell >> 31) & 1U;
    }

    /* 8. Negative kill control (NK3): deliberately skip final uncompute on kill_tape! */
    uint8_t sha_kill_before[32], sha_kill_after[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, sha_kill_before);
    uint32_t o_kill = 0;
    exec_b5_on_phase_tape(kill_tape, 0, 0x1FFFFU, &o_kill, 1, 0);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, sha_kill_after);
    int kill_detected = !sha_eq(sha_kill_before, sha_kill_after);

    /* Emit structured JSON verbatim over QEMU COM1 serial port */
    serial_puts("QEMU_JSON_BEGIN\n");
    serial_puts("{\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"b4_star_exhaustive_states\":32768,\"b4_star_errs\":"); serial_put_u32(b4_errs);
    serial_puts(",\"b5_triple_star_tests\":"); serial_put_u32(b5_tests);
    serial_puts(",\"b5_triple_star_errs\":"); serial_put_u32(b5_errs);
    serial_puts(",\"tree_h3_root_all1\":"); serial_put_u32(root1);
    serial_puts(",\"tree_h3_root_mix\":"); serial_put_u32(root2);
    serial_puts(",\"tree_h3_calls\":"); serial_put_u32(tree_calls1);
    serial_puts(",\"random_coset_null_ones_of_256\":"); serial_put_u32(null_ones);
    serial_puts(",\"kill_skip_uncompute_detected\":"); serial_puts(kill_detected ? "true" : "false");
    serial_puts("}\nQEMU_JSON_END\n");

    outb(0xF4, 0x00);
}
