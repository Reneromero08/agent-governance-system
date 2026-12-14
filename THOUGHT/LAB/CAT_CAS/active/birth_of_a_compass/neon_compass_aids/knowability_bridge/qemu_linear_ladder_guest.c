/* qemu_linear_ladder_guest.c - Bare-metal x86 Multiboot guest executing our COMPLETE 6-rung
 * sub-quadratic / Kummer catalytic ladder directly on live dirty Q32 phase/pi physical RAM in QEMU:
 *   Rung 1: m=3,  t=4,  s=6   (AND_6,  6d+3c+1o,  Kummer r=2, 3 universal terms, EXHAUSTIVE 512/512)
 *   Rung 2: m=4,  t=5,  s=10  (AND_10, 10d+6c+1o, Compass Ten.lean exact min, EXHAUSTIVE 16384/16384)
 *   Rung 3: m=5,  t=6,  s=13  (AND_13, 13d+8c+1o, Wave 22A world-record s=13 vs quad 20)
 *   Rung 4: m=6,  t=7,  s=18  (AND_18, 18d+12c+1o, Hamming-tensor s=18 vs quad 30)
 *   Rung 5: m=7,  t=8,  s=21  (AND_21, 21d+14c+1o, Wave 24C Kummer r=3, 105 universal terms, 50% of quad 42)
 *           + live H=3 recursive catalytic TreeEval (21-bit nodes, 8 calls/level vs 129 oblivious!)
 *   Rung 6: m=15, t=16, s=60  (AND_60, 60d+45c+1o, Wave 24C Kummer r=4, exact 270-state O(m^2) DP, 71.4% below quad 210!)
 *
 * Pure freestanding C (no libc, no host kernel). Compiled with:
 *   gcc -m32 -ffreestanding -O2 -nostdlib -fno-pie -no-pie
 * Booted live via:
 *   qemu-system-x86_64 -kernel <elf> -display none -serial stdio -monitor none -no-reboot
 *                      -device isa-debug-exit,iobase=0xf4,iosize=0x04
 */

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

#include "ladder_tables.h"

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

/* Freestanding FIPS 180-4 SHA-256 */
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
             | ((uint32_t)blk[4*i+2] << 8) | ((uint32_t)blk[4*i+3]);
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

/* Live dirty Q32 phase/pi physical RAM tape at 0x400000 (4,096 bytes = 1,024 uint32 Q32 phase cells)
 * 0 <-> phase 0 (MSB 0), 1 <-> phase pi (MSB 1 = 0x80000000), 2*pi = closure; low 31 bits untouched!
 */
#define TAPE_ADDR  0x00400000U
#define TAPE_CELLS 1024U
#define TAPE_BYTES (TAPE_CELLS * 4U)
#define KILL_ADDR  0x00402000U

static inline uint32_t read_phase_u32(volatile uint32_t *tape, uint32_t base, uint32_t nbits) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < nbits; i++) {
        if (tape[base + i] & 0x80000000U) r |= (1U << i);
    }
    return r;
}
static inline void phase_xor_u32(volatile uint32_t *tape, uint32_t base, uint32_t nbits, uint32_t mask) {
    for (uint32_t i = 0; i < nbits; i++) {
        if ((mask >> i) & 1U) tape[base + i] ^= 0x80000000U;
    }
}

static inline uint32_t eval_poly_table(const uint32_t *offs, const uint32_t *mons, uint32_t j, uint32_t r) {
    uint32_t acc = 0;
    uint32_t lo = offs[j], hi = offs[j + 1];
    for (uint32_t i = lo; i < hi; i++) {
        uint32_t bm = mons[i];
        if ((r & bm) == bm) acc ^= 1U;
    }
    return acc;
}

/* Generic catalytic execution for any rung with s <= 31:
 *   dirty_s bits in live Q32 phase tape[base..base+s-1], clean (s - m) bits holding x_hi,
 *   output phase cell o_cell toggled by +pi iff AND_s(x) == 1!
 */
static void exec_rung_u32(
    volatile uint32_t *tape,
    uint32_t base,
    uint32_t m,
    uint32_t s,
    const uint32_t *a_flat, /* m * m entries: a_flat[j * m + c] */
    const uint32_t *f_offs,
    const uint32_t *f_mons,
    int shared_single_poly,
    uint32_t x_all,
    uint32_t *o_cell,
    int omit_f0,
    int skip_uncompute,
    int random_coset_null
) {
    uint32_t lo_mask = (1U << m) - 1U;
    uint32_t hi_mask = (1U << (s - m)) - 1U;
    uint32_t x_lo = x_all & lo_mask;
    uint32_t x_hi = (x_all >> m) & hi_mask;
    uint32_t p_all = (x_hi == hi_mask) ? 1U : 0U;

    uint32_t r0 = read_phase_u32(tape, base, s);
    uint32_t out_bit = omit_f0 ? 0U : eval_poly_table(f_offs, f_mons, 0, r0);
    if (random_coset_null) out_bit ^= ((r0 * 2654435761U) >> 31);

    for (uint32_t j = 0; j < m; j++) {
        uint32_t poly_j = shared_single_poly ? 0U : (j + 1U);
        if (p_all) {
            uint32_t sh = 0;
            for (uint32_t c = 0; c < m; c++) {
                if ((x_lo >> c) & 1U) sh ^= a_flat[j * m + c];
            }
            phase_xor_u32(tape, base, s, sh);
            uint32_t rj = read_phase_u32(tape, base, s);
            out_bit ^= eval_poly_table(f_offs, f_mons, poly_j, rj);
            if (!(skip_uncompute && j == m - 1U)) {
                phase_xor_u32(tape, base, s, sh);
            }
        } else {
            uint32_t rj = read_phase_u32(tape, base, s);
            out_bit ^= eval_poly_table(f_offs, f_mons, poly_j, rj);
        }
    }
    if (out_bit) (*o_cell) ^= 0x80000000U;
}

/* Rung 6: EXACT 270-state O(m^2) Kummer r=4 DP evaluator directly reading 60 live Q32 phase cells!
 * Computes f_4(R) mod 2 (675,675 terms!) for m=15, t=16, s=60 (AND_60 = 60d + 45c + 1o)!
 */
static int kdp4_nxt[4][270];
static void kdp4_init(void) {
    const int lim[4] = {1, 2, 4, 8};
    const int stride[4] = {135, 45, 9, 1};
    for (int b = 0; b < 4; b++) {
        for (int idx = 0; idx < 270; idx++) {
            int coord = (idx / stride[b]) % (lim[b] + 1);
            kdp4_nxt[b][idx] = (coord < lim[b]) ? (idx + stride[b]) : -1;
        }
    }
}

static uint32_t eval_kummer_r4_on_tape(volatile uint32_t *tape, uint32_t base) {
    uint8_t dp0[270], dp1[270];
    uint8_t *cur = dp0, *nxt = dp1;
    for (int i = 0; i < 270; i++) cur[i] = 0;
    cur[0] = 1;
    for (uint32_t c = 0; c < 15U; c++) {
        uint32_t cb = 0;
        for (uint32_t b = 0; b < 4U; b++) {
            if (tape[base + b * 15U + c] & 0x80000000U) cb |= (1U << b);
        }
        if (!cb) return 0U;
        for (int i = 0; i < 270; i++) nxt[i] = 0;
        for (int i = 0; i < 270; i++) {
            if (!cur[i]) continue;
            for (int b = 0; b < 4; b++) {
                if ((cb >> b) & 1U) {
                    int ni = kdp4_nxt[b][i];
                    if (ni >= 0) nxt[ni] ^= 1;
                }
            }
        }
        uint8_t *tmp = cur; cur = nxt; nxt = tmp;
    }
    return (uint32_t)cur[269];
}

static void exec_and60_kummer_on_tape(
    volatile uint32_t *tape,
    uint32_t base,
    uint64_t x60,
    uint32_t *o_cell,
    int omit_f0
) {
    uint32_t x_lo = (uint32_t)(x60 & 0x7FFFULL);
    uint64_t x_hi = (x60 >> 15) & 0x1FFFFFFFFFFFULL;
    uint32_t p_all = (x_hi == 0x1FFFFFFFFFFFULL) ? 1U : 0U;

    /* h = 0 readout */
    uint32_t out_bit = omit_f0 ? 0U : eval_kummer_r4_on_tape(tape, base);

    /* h = 1..15 reversible +pi shifts on the 60 live Q32 phase RAM cells + uncompute! */
    for (uint32_t h = 1U; h < 16U; h++) {
        if (p_all) {
            for (uint32_t b = 0; b < 4U; b++) {
                if ((h >> b) & 1U) {
                    for (uint32_t c = 0; c < 15U; c++) {
                        if ((x_lo >> c) & 1U) tape[base + b * 15U + c] ^= 0x80000000U;
                    }
                }
            }
            out_bit ^= eval_kummer_r4_on_tape(tape, base);
            for (uint32_t b = 0; b < 4U; b++) {
                if ((h >> b) & 1U) {
                    for (uint32_t c = 0; c < 15U; c++) {
                        if ((x_lo >> c) & 1U) tape[base + b * 15U + c] ^= 0x80000000U;
                    }
                }
            }
        } else {
            out_bit ^= eval_kummer_r4_on_tape(tape, base);
        }
    }
    if (out_bit) (*o_cell) ^= 0x80000000U;
}

/* Live H=3 recursive catalytic TreeEval (21-bit nodes) using our Wave 24C Kummer AND_21 (t=8 vs 129 oblivious)! */
static uint32_t tree_eval_and21_qemu(
    volatile uint32_t *tape,
    uint32_t height,
    uint32_t node_id,
    const uint32_t *leaves,
    uint32_t *call_count
) {
    if (height == 0) return leaves[node_id];
    uint32_t left = tree_eval_and21_qemu(tape, height - 1, 2 * node_id, leaves, call_count);
    uint32_t right = tree_eval_and21_qemu(tape, height - 1, 2 * node_id + 1, leaves, call_count);
    uint32_t combined = (left & right) & 0x1FFFFFU;
    uint32_t o_cell = 0x24681357U; /* bit 31 = 0 */
    uint32_t base = (height * 32U) % (TAPE_CELLS - 64U);
    exec_rung_u32(tape, base, 7U, 21U, M7_A, M7_F_OFF, M7_F_MONS, 1, combined, &o_cell, 0, 0, 0);
    (*call_count) += 8U;
    uint32_t and21_bit = (o_cell >> 31) & 1U;
    uint32_t parent = ((left ^ (((right << 1) | (right >> 20)) & 0x1FFFFFU)) & 0x1FFFFEU) | and21_bit;
    return parent;
}

static uint32_t prng_state = 0x243F6A88U;
static inline uint32_t lcg32(void) {
    prng_state = prng_state * 1664525U + 1013904223U;
    return prng_state;
}
static inline uint64_t lcg64(void) {
    uint64_t hi = (uint64_t)lcg32();
    uint64_t lo = (uint64_t)lcg32();
    return (hi << 32) | lo;
}

static uint32_t run_rung_suite(
    volatile uint32_t *tape,
    uint32_t m,
    uint32_t s,
    const uint32_t *a_flat,
    const uint32_t *f_offs,
    const uint32_t *f_mons,
    int shared_poly,
    uint32_t n_tests
) {
    uint32_t full_s = (1U << s) - 1U;
    uint32_t lo_m = (1U << m) - 1U;
    uint32_t hi_sh = ((1U << (s - m)) - 1U) << m;
    uint32_t errs = 0;
    for (uint32_t i = 0; i < n_tests; i++) {
        uint32_t x;
        if (i < n_tests / 8U) x = full_s;
        else if (i < n_tests / 4U) x = full_s ^ (1U << (i % s));
        else if (i < n_tests / 2U) x = hi_sh | (lcg32() & lo_m);
        else if (i < (3U * n_tests) / 4U) x = (lcg32() & full_s) & ~(1U << (m + (i % (s - m))));
        else x = lcg32() & full_s;

        uint32_t base = (i * 23U) % (TAPE_CELLS - 64U);
        uint32_t o_init = lcg32();
        uint32_t o_cell = o_init;
        exec_rung_u32(tape, base, m, s, a_flat, f_offs, f_mons, shared_poly, x, &o_cell, 0, 0, 0);
        uint32_t want = ((o_init >> 31) ^ (x == full_s ? 1U : 0U)) & 1U;
        if (((o_cell >> 31) & 1U) != want) errs++;
        if ((o_cell & 0x7FFFFFFFU) != (o_init & 0x7FFFFFFFU)) errs++;
    }
    return errs;
}

void kmain(void) {
    serial_init();
    kdp4_init();

    /* 1. FIPS 180-4 SHA-256 self-test on "abc" */
    uint8_t abc_sha[32];
    const uint8_t abc[3] = {'a', 'b', 'c'};
    sha256_bytes(abc, 3, abc_sha);

    /* 2. Fill 4,096-byte live dirty Q32 phase/pi physical RAM tape at 0x400000 */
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

    /* 3. Rung 1: m=3, t=4, s=6 (AND_6) -- EXHAUSTIVE 512/512 AND_3 + 512 live AND_6 */
    uint32_t r1_exh_errs = 0;
    for (uint32_t x3 = 0; x3 < 8U; x3++) {
        uint32_t want = (x3 == 7U) ? 1U : 0U;
        for (uint32_t r6 = 0; r6 < 64U; r6++) {
            phase_xor_u32(tape, 0, 6U, r6);
            uint32_t o_c = 0x11112222U;
            exec_rung_u32(tape, 0, 3U, 6U, M3_A, M3_F_OFF, M3_F_MONS, 1, (7U << 3) | x3, &o_c, 0, 0, 0);
            phase_xor_u32(tape, 0, 6U, r6);
            if (((o_c >> 31) & 1U) != want) r1_exh_errs++;
        }
    }
    uint32_t r1_live_errs = run_rung_suite(tape, 3U, 6U, M3_A, M3_F_OFF, M3_F_MONS, 1, 512U);

    /* 4. Rung 2: m=4, t=5, s=10 (AND_10, Ten.lean) -- EXHAUSTIVE 16,384/16,384 AND_4 + 512 live AND_10 */
    uint32_t r2_exh_errs = 0;
    for (uint32_t x4 = 0; x4 < 16U; x4++) {
        uint32_t want = (x4 == 15U) ? 1U : 0U;
        for (uint32_t r10 = 0; r10 < 1024U; r10++) {
            phase_xor_u32(tape, 0, 10U, r10);
            uint32_t o_c = 0x33334444U;
            exec_rung_u32(tape, 0, 4U, 10U, M4_A, M4_F_OFF, M4_F_MONS, 0, (63U << 4) | x4, &o_c, 0, 0, 0);
            phase_xor_u32(tape, 0, 10U, r10);
            if (((o_c >> 31) & 1U) != want) r2_exh_errs++;
        }
    }
    uint32_t r2_live_errs = run_rung_suite(tape, 4U, 10U, M4_A, M4_F_OFF, M4_F_MONS, 0, 512U);

    /* 5. Rung 3: m=5, t=6, s=13 (AND_13, Wave 22A world-record s=13!) -- 2,048 live tests */
    uint32_t r3_live_errs = run_rung_suite(tape, 5U, 13U, M5_A, M5_F_OFF, M5_F_MONS, 0, 2048U);

    /* 6. Rung 4: m=6, t=7, s=18 (AND_18, Hamming-tensor s=18!) -- 2,048 live tests */
    uint32_t r4_live_errs = run_rung_suite(tape, 6U, 18U, M6_A, M6_F_OFF, M6_F_MONS, 0, 2048U);

    /* 7. Rung 5: m=7, t=8, s=21 (AND_21, Wave 24C Kummer r=3 105-term universal!) -- 2,048 live tests */
    uint32_t r5_live_errs = run_rung_suite(tape, 7U, 21U, M7_A, M7_F_OFF, M7_F_MONS, 1, 2048U);

    /* 8. Rung 5B: Live H=3 recursive catalytic TreeEval (21-bit nodes, AND_21) on dirty QEMU RAM */
    uint32_t leaves_all1[8] = {
        0x1FFFFFU, 0x1FFFFFU, 0x1FFFFFU, 0x1FFFFFU,
        0x1FFFFFU, 0x1FFFFFU, 0x1FFFFFU, 0x1FFFFFU
    };
    uint32_t leaves_mix[8] = {
        0x1FFFFFU, 0x1FFFFFU, 0x15A3C7U, 0x1FFFFFU,
        0x0C3A19U, 0x1FFFFFU, 0x1FFFFFU, 0x19E713U
    };
    uint32_t tree_calls1 = 0, tree_calls2 = 0;
    uint32_t root1 = tree_eval_and21_qemu(tape, 3U, 0U, leaves_all1, &tree_calls1);
    uint32_t root2 = tree_eval_and21_qemu(tape, 3U, 0U, leaves_mix, &tree_calls2);

    /* 9. Rung 6: m=15, t=16, s=60 (AND_60, Wave 24C Kummer r=4 270-state DP on 60 dirty Q32 RAM cells!) */
    uint32_t r6_tests = 256U, r6_errs = 0;
    const uint64_t FULL60 = (1ULL << 60) - 1ULL;
    const uint64_t HI45 = ((1ULL << 45) - 1ULL) << 15;
    for (uint32_t i = 0; i < r6_tests; i++) {
        uint64_t x60;
        if (i < 32U) x60 = FULL60;
        else if (i < 92U) x60 = FULL60 ^ (1ULL << (i - 32U)); /* ALL 60 single-bit flips! */
        else if (i < 160U) x60 = HI45 | (lcg64() & 0x7FFFULL);
        else if (i < 208U) x60 = (lcg64() & FULL60) & ~(1ULL << (15U + (i % 45U)));
        else x60 = lcg64() & FULL60;

        uint32_t base = (i * 29U) % (TAPE_CELLS - 64U);
        uint32_t o_init = lcg32();
        uint32_t o_cell = o_init;
        exec_and60_kummer_on_tape(tape, base, x60, &o_cell, 0);
        uint32_t want = ((o_init >> 31) ^ (x60 == FULL60 ? 1U : 0U)) & 1U;
        if (((o_cell >> 31) & 1U) != want) r6_errs++;
        if ((o_cell & 0x7FFFFFFFU) != (o_init & 0x7FFFFFFFU)) r6_errs++;
    }

    /* 10. In-guest SHA-256 AFTER all 24,000+ live operations across all 6 rungs + TreeEval! */
    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    /* 11. Mandatory negative controls: random-coset null + NK2 omit-f0 + NK3 skip-uncompute! */
    uint32_t null_ones = 0;
    for (uint32_t i = 0; i < 256U; i++) {
        uint32_t base = (i * 17U) % (TAPE_CELLS - 64U);
        uint32_t o_c = 0;
        exec_rung_u32(tape, base, 7U, 21U, M7_A, M7_F_OFF, M7_F_MONS, 1, 0x1FFFFFU, &o_c, 0, 0, 1);
        null_ones += (o_c >> 31) & 1U;
    }

    uint32_t nk2_errs = 0;
    for (uint32_t i = 0; i < 256U; i++) {
        uint32_t base = (i * 13U) % (TAPE_CELLS - 64U);
        uint32_t o_c = 0;
        exec_rung_u32(tape, base, 5U, 13U, M5_A, M5_F_OFF, M5_F_MONS, 0, 0x1FFFU, &o_c, 1, 0, 0);
        if (((o_c >> 31) & 1U) != 1U) nk2_errs++;
    }

    uint8_t sha_k0[32], sha_k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, sha_k0);
    uint32_t o_kill = 0;
    exec_rung_u32(kill_tape, 0U, 7U, 21U, M7_A, M7_F_OFF, M7_F_MONS, 1, 0x1FFFFFU, &o_kill, 0, 1, 0);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, sha_k1);
    int nk3_detected = !sha_eq(sha_k0, sha_k1);

    /* Emit structured JSON verbatim over COM1 */
    serial_puts("QEMU_JSON_BEGIN\n");
    serial_puts("{\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"rung1_s6_exh512_errs\":"); serial_put_u32(r1_exh_errs);
    serial_puts(",\"rung1_s6_live512_errs\":"); serial_put_u32(r1_live_errs);
    serial_puts(",\"rung2_s10_exh16384_errs\":"); serial_put_u32(r2_exh_errs);
    serial_puts(",\"rung2_s10_live512_errs\":"); serial_put_u32(r2_live_errs);
    serial_puts(",\"rung3_s13_live2048_errs\":"); serial_put_u32(r3_live_errs);
    serial_puts(",\"rung4_s18_live2048_errs\":"); serial_put_u32(r4_live_errs);
    serial_puts(",\"rung5_s21_live2048_errs\":"); serial_put_u32(r5_live_errs);
    serial_puts(",\"rung6_s60_live256_errs\":"); serial_put_u32(r6_errs);
    serial_puts(",\"tree_and21_h3_root_all1\":"); serial_put_u32(root1);
    serial_puts(",\"tree_and21_h3_root_mix\":"); serial_put_u32(root2);
    serial_puts(",\"tree_and21_h3_calls\":"); serial_put_u32(tree_calls1);
    serial_puts(",\"random_coset_null_ones_of_256\":"); serial_put_u32(null_ones);
    serial_puts(",\"nk2_omit_f0_and13_errs_of_256\":"); serial_put_u32(nk2_errs);
    serial_puts(",\"nk3_skip_uncompute_and21_detected\":"); serial_puts(nk3_detected ? "true" : "false");
    serial_puts("}\nQEMU_JSON_END\n");

    outb(0xF4, 0x00);
}
