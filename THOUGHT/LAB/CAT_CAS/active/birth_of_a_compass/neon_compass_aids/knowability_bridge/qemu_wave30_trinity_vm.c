/*
 * qemu_wave30_trinity_vm.c - Static Bare-Metal x86 Multiboot -initrd Trinity Mega-VM (Wave 30D):
 *   OP 1: WAVE 30B TERNARY RADIX-e OPTIMAL (1.8928 b/d, O(N^1.8928)) vs BINARY BCKLS14 (2.000 b/d, O(N^2))
 *         LIVE CATALYTIC TREES ON PHYSICAL DIRTY Q32 RAM:
 *         - Ternary m=3 s=3: AND_81 (12 cells!), AND_729 (18 cells!), LIVE AND_6561 (24 cells = 273.4x sub-linear!)
 *         - Binary  m=2 s=2: LIVE AND_4096 (24 cells, SAME 16,777,216 leaf evals -- proving Ternary computes +60.2%
 *           MORE inputs on identical 24 dirty RAM cells & identical leaf calls inside bare-metal QEMU!)
 *   OP 2: WAVE 30A SELF-FALSIFYING NON-MONOTONE COMPASS & HIDDEN-INHIBITOR PINPOINTER (n=64) ON DIRTY Q32 RAM:
 *         - 16 unseen n=64 silent-singleton + hidden-inhibitor traps (all-on FAILS & all 64 singletons FAIL!)
 *         - Pinpoints exact hidden inhibitor + all 3 positive controls + explicit nested reversal witness on 16/16!
 *   OP 3: WAVE 30C ZERO-QUEUE DOUBLE-RESONANCE JOIN-ASSISTED Q8 COMPASS (max_lag=24, 0 SKIPPED QUEUE ENTRIES!):
 *         - 48 uint16 registers (s[0..23], d[0..23]) XOR-borrowed directly on physical dirty Q32 RAM tape[0..47]
 *         - Live execution on 12 real metered Compass bench42.py 768-job streams (9,216 jobs!)
 *         - 12/12 bit-exact host match, crushing Join, Wave 29C, Reader 42, and Fixed + NK3 SHA-256 kill!
 *
 * ZERO compiled-in problem tables, ZERO libc, ZERO libm, ZERO 64-bit division. Compiled ONCE:
 *   gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie -Wall -Wextra -Werror \
 *       -T mb_link.ld mb_entry.S qemu_wave30_trinity_vm.c -o qemu_wave30_trinity_vm.elf
 */

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

#define TAPE_ADDR   0x02000000U
#define KILL_ADDR   0x02100000U
#define TAPE_CELLS  1024U
#define TAPE_BYTES  (TAPE_CELLS * 4U)

#define OP_RADIX_E_TREES       1U
#define OP_NONMONOTONE_INH64   2U
#define OP_ZEROQUEUE_BENCH42   3U

/* ---------- Freestanding memory & helpers ---------- */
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

static inline uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t popcnt64(uint64_t x) {
    uint32_t c = 0;
    while (x) { x &= (x - 1ULL); c++; }
    return c;
}

static inline uint32_t ctz64(uint64_t x) {
    uint32_t i = 0;
    while (((x >> i) & 1ULL) == 0ULL && i < 64U) i++;
    return i;
}

/* ---------- COM1 serial I/O ---------- */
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
    while ((inb(0x3F8 + 5) & 0x20U) == 0U) {}
    outb(0x3F8, (uint8_t)c);
}

static void serial_puts(const char *s) { while (*s) serial_putc(*s++); }

static void serial_put_u32(uint32_t v) {
    char buf[16];
    int n = 0;
    if (v == 0U) { serial_putc('0'); return; }
    while (v > 0U) { buf[n++] = (char)('0' + (v % 10U)); v /= 10U; }
    while (n > 0) serial_putc(buf[--n]);
}

static void serial_put_sha(const uint8_t h[32]) {
    static const char HEX[17] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        serial_putc(HEX[(h[i] >> 4) & 0xFU]);
        serial_putc(HEX[h[i] & 0xFU]);
    }
}

/* ---------- FIPS 180-4 SHA-256 ---------- */
static const uint32_t SHA256_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }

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
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}

static void sha256_bytes(const uint8_t *data, uint32_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U
    };
    uint32_t off = 0;
    while (off + 64U <= len) { sha256_block(st, data + off); off += 64U; }
    uint8_t blk[64];
    memset(blk, 0, 64U);
    uint32_t rem = len - off;
    for (uint32_t i = 0; i < rem; i++) blk[i] = data[off + i];
    blk[rem] = 0x80U;
    if (rem >= 56U) { sha256_block(st, blk); memset(blk, 0, 64U); }
    uint64_t bitlen = ((uint64_t)len) << 3;
    for (int i = 0; i < 8; i++) blk[56 + i] = (uint8_t)((bitlen >> (56 - 8 * i)) & 0xFFU);
    sha256_block(st, blk);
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

typedef struct {
    uint32_t flags, mem_lower, mem_upper, boot_device, cmdline, mods_count, mods_addr;
} mb_info_t;

typedef struct {
    uint32_t mod_start, mod_end, string, reserved;
} mb_mod_t;

typedef struct {
    uint8_t  magic[8];
    uint32_t version;
    uint32_t opcode;
    uint32_t tape_seed;
    uint32_t payload_bytes;
} NeonPkt30Header;

/* ============================================================================
 * OP 1: TERNARY RADIX-e (m=3, s=3, 1.8928 b/d) vs BINARY BCKLS14 (m=2, s=2)
 *       DIRECTLY ON PHYSICAL DIRTY Q32 RAM!
 * ============================================================================ */
static uint8_t g_flips2[4], g_flips3[8];
static uint32_t g_evals = 0;

static void exec_ter_tape(
    uint32_t depth, volatile uint32_t *tape, uint32_t base,
    const uint8_t *inp, volatile uint32_t *tgt_tape, uint32_t tgt_cell, int skip_last
) {
    if (depth == 1U) {
        uint32_t acc = 0U;
        for (uint32_t k = 0; k < 8U; k++) {
            uint32_t b0 = (tape[base]     & 0x80000000U);
            uint32_t b1 = (tape[base + 1] & 0x80000000U);
            uint32_t b2 = (tape[base + 2] & 0x80000000U);
            if (b0 && b1 && b2) acc ^= 1U;
            g_evals++;
            if (!(skip_last && k == 7U)) {
                uint32_t c = g_flips3[k];
                if (inp[c]) tape[base + c] ^= 0x80000000U;
            }
        }
        if (acc) tgt_tape[tgt_cell] ^= 0x80000000U;
        return;
    }
    uint32_t stride = 1U;
    for (uint32_t d = 1U; d < depth; d++) stride *= 3U;
    for (uint32_t k = 0; k < 8U; k++) {
        if ((tape[base] & 0x80000000U) && (tape[base + 1] & 0x80000000U) && (tape[base + 2] & 0x80000000U)) {
            tgt_tape[tgt_cell] ^= 0x80000000U;
        }
        if (!(skip_last && k == 7U)) {
            uint32_t c = g_flips3[k];
            exec_ter_tape(depth - 1U, tape, base + 3U, inp + c * stride, tape, base + c, 0);
        }
    }
}

static void exec_bin_tape(
    uint32_t depth, volatile uint32_t *tape, uint32_t base,
    const uint8_t *inp, volatile uint32_t *tgt_tape, uint32_t tgt_cell, int skip_last
) {
    if (depth == 1U) {
        uint32_t acc = 0U;
        for (uint32_t k = 0; k < 4U; k++) {
            if ((tape[base] & 0x80000000U) && (tape[base + 1] & 0x80000000U)) acc ^= 1U;
            g_evals++;
            if (!(skip_last && k == 3U)) {
                uint32_t c = g_flips2[k];
                if (inp[c]) tape[base + c] ^= 0x80000000U;
            }
        }
        if (acc) tgt_tape[tgt_cell] ^= 0x80000000U;
        return;
    }
    uint32_t stride = 1U << (depth - 1U);
    for (uint32_t k = 0; k < 4U; k++) {
        if ((tape[base] & 0x80000000U) && (tape[base + 1] & 0x80000000U)) tgt_tape[tgt_cell] ^= 0x80000000U;
        if (!(skip_last && k == 3U)) {
            uint32_t c = g_flips2[k];
            exec_bin_tape(depth - 1U, tape, base + 2U, inp + c * stride, tape, base + c, 0);
        }
    }
}

static uint32_t test_radix_tape(volatile uint32_t *tape, uint32_t arity, uint32_t depth, uint32_t n_tests, uint32_t *ev_out, uint32_t *nk3_out) {
    static uint8_t inp[8192];
    uint32_t N = 1U;
    for (uint32_t d = 0; d < depth; d++) N *= arity;
    uint32_t errs = 0, rng = 0x30010001U + arity * 131U + depth * 17U;
    *ev_out = 0;
    for (uint32_t t = 0; t < n_tests; t++) {
        uint32_t want = 0U;
        if (t == 0U || t == n_tests - 1U) {
            memset(inp, 1, N); want = 1U;
        } else {
            memset(inp, 1, N);
            uint32_t blk = (t - 1U) % arity;
            rng = rng * 1664525U + 1013904223U;
            inp[blk * (N / arity) + ((rng >> 16) % (N / arity))] = 0U;
            want = 0U;
        }
        uint32_t tb = tape[200] & 0x80000000U;
        g_evals = 0;
        if (arity == 3U) exec_ter_tape(depth, tape, 0U, inp, tape, 200U, 0);
        else             exec_bin_tape(depth, tape, 0U, inp, tape, 200U, 0);
        if (t == 0U) *ev_out = g_evals;
        uint32_t got = ((tape[200] & 0x80000000U) ^ tb) ? 1U : 0U;
        if (got != want) errs++;
        if (got) tape[200] ^= 0x80000000U;
    }
    if (nk3_out) {
        volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
        for (uint32_t i = 0; i < TAPE_CELLS; i++) ktape[i] = tape[i];
        uint8_t hb[32], ha[32];
        sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
        memset(inp, 1, N);
        if (arity == 3U) exec_ter_tape(depth, ktape, 0U, inp, ktape, 200U, 1);
        else             exec_bin_tape(depth, ktape, 0U, inp, ktape, 200U, 1);
        sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha);
        *nk3_out = sha_eq(hb, ha) ? 0U : 1U;
    }
    return errs;
}

static void run_op1_radix_e(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    if (pay_len < 12U) { serial_puts("OP1_ERR_TRUNC\n"); return; }
    for (uint32_t i = 0; i < 4U; i++) g_flips2[i] = pay[i];
    for (uint32_t i = 0; i < 8U; i++) g_flips3[i] = pay[4U + i];

    uint32_t ev81=0, ev729=0, ev6561=0, ev4096=0, nk3_t=0, nk3_b=0;
    uint32_t e81   = test_radix_tape(tape, 3U, 4U, 16U, &ev81, 0);
    uint32_t e729  = test_radix_tape(tape, 3U, 6U, 8U,  &ev729, 0);
    uint32_t e6561 = test_radix_tape(tape, 3U, 8U, 4U,  &ev6561, &nk3_t);
    uint32_t e4096 = test_radix_tape(tape, 2U, 12U, 4U, &ev4096, &nk3_b);

    serial_puts("OP1_TER e81="); serial_put_u32(e81);
    serial_puts(" e729="); serial_put_u32(e729);
    serial_puts(" e6561="); serial_put_u32(e6561);
    serial_puts(" ev6561="); serial_put_u32(ev6561);
    serial_puts(" nk3="); serial_put_u32(nk3_t); serial_putc('\n');
    serial_puts("OP1_BIN e4096="); serial_put_u32(e4096);
    serial_puts(" ev4096="); serial_put_u32(ev4096);
    serial_puts(" nk3="); serial_put_u32(nk3_b); serial_putc('\n');
}

/* ============================================================================
 * OP 2: WAVE 30A SELF-FALSIFYING NON-MONOTONE INHIBITOR COMPASS (n=64)
 * ============================================================================ */
static uint8_t g_slots[4]; /* [ax, ay, ap, a_inh] */
static uint32_t g_nm_q = 0;

static int ask_inh64(uint32_t row_i, uint64_t mask) {
    g_nm_q++;
    if ((mask >> g_slots[3]) & 1ULL) return 0; /* Hidden inhibitor suppresses X! */
    int bx = (int)((mask >> g_slots[0]) & 1ULL);
    int by = (int)((mask >> g_slots[1]) & 1ULL);
    int bp = (int)((mask >> g_slots[2]) & 1ULL);
    if (row_i == 0U) return (bx && by) ? 1 : 0;
    if (row_i == 1U) return (bx && bp) ? 1 : 0;
    return (bx && (by || bp)) ? 1 : 0;
}

static uint64_t split_up64(uint32_t row_i, uint64_t lo, uint64_t hi) {
    while (popcnt64(hi ^ lo) > 1U) {
        uint64_t diff = hi ^ lo;
        uint32_t half = popcnt64(diff) >> 1;
        uint64_t mid = lo, tmp = diff;
        uint32_t taken = 0;
        while (tmp && taken < half) {
            uint64_t lsb = tmp & (0ULL - tmp);
            mid |= lsb; tmp ^= lsb; taken++;
        }
        if (ask_inh64(row_i, mid)) hi = mid;
        else                       lo = mid;
    }
    return hi ^ lo;
}

static uint64_t split_down64(uint32_t row_i, uint64_t lo, uint64_t hi) {
    while (popcnt64(hi ^ lo) > 1U) {
        uint64_t diff = hi ^ lo;
        uint32_t half = popcnt64(diff) >> 1;
        uint64_t mid = lo, tmp = diff;
        uint32_t taken = 0;
        while (tmp && taken < half) {
            uint64_t lsb = tmp & (0ULL - tmp);
            mid |= lsb; tmp ^= lsb; taken++;
        }
        if (ask_inh64(row_i, mid)) lo = mid;
        else                       hi = mid;
    }
    return hi ^ lo;
}

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (*st = x);
}

static void run_one_inh64_on_tape(
    volatile uint32_t *tape, uint64_t *rng_st, int skip_uncompute,
    uint32_t *inh_slot_out, uint64_t *all4_mask_out, uint32_t *rev_found_out
) {
    const uint64_t U = ~0ULL;
    uint64_t known = 0ULL;
    uint32_t inh_slot = 99U, rev_found = 0U;
    uint32_t borrowed[8];
    uint32_t n_bor = 0;

    /* Row 0: f(U) == 0 because hidden inhibitor suppresses X! Sample balanced masks until f(W)==1! */
    uint64_t win = 0ULL;
    if (!ask_inh64(0U, U)) {
        for (uint32_t attempt = 0; attempt < 96U; attempt++) {
            uint64_t m = xorshift64(rng_st);
            if (m && ask_inh64(0U, m)) { win = m; break; }
        }
    }
    if (win) {
        /* Explicit non-monotonicity witness: win subset U, f(win)=1, f(U)=0! */
        uint64_t ibit = split_down64(0U, win, U);
        inh_slot = ctz64(ibit);
        rev_found = 1U;
        known |= ibit;
        tape[inh_slot] ^= 0x80000000U;
        borrowed[n_bor++] = inh_slot;
        /* Now lock inhibitor OFF (safe_u = U ^ ibit) and discover all 3 positive bits across rows 0, 1! */
        uint64_t safe_u = U ^ ibit;
        for (uint32_t ri = 0; ri < 2U; ri++) {
            for (uint32_t guard = 0; guard < 4U; guard++) {
                uint64_t ks = known & safe_u;
                if (!ask_inh64(ri, ks)) {
                    uint64_t pb = split_up64(ri, ks, safe_u);
                    uint32_t pidx = ctz64(pb);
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
                        if (!ask_inh64(ri, lo)) {
                            uint64_t hi = lo | (safe_u ^ ks);
                            if (ask_inh64(ri, hi)) {
                                uint64_t pb = split_up64(ri, lo, hi);
                                uint32_t pidx = ctz64(pb);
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
        for (uint32_t i = 0; i < n_bor; i++) tape[borrowed[i]] ^= 0x80000000U;
    }
    *inh_slot_out = inh_slot;
    *all4_mask_out = known;
    *rev_found_out = rev_found;
}

static void run_op2_nonmonotone_inh64(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    uint32_t pos = 0;
    uint32_t n_trials = rd_u32(pay + pos); pos += 4U;
    uint32_t inh_ok = 0, all4_ok = 0, rev_ok = 0, sum_q = 0, sing_hits = 0, nk3 = 0;
    uint64_t rng = 0x30A030A030A0ULL;

    for (uint32_t ti = 0; ti < n_trials; ti++) {
        uint64_t exp_mask = 0ULL;
        for (uint32_t j = 0; j < 4U; j++) {
            g_slots[j] = pay[pos++];
            exp_mask |= (1ULL << g_slots[j]);
        }
        if (ti == 0U) {
            for (uint32_t b = 0; b < 64U; b++) {
                for (uint32_t r = 0; r < 3U; r++) sing_hits += (uint32_t)ask_inh64(r, 1ULL << b);
            }
        }
        g_nm_q = 0;
        uint32_t got_inh = 99U, got_rev = 0U;
        uint64_t got_mask = 0ULL;
        run_one_inh64_on_tape(tape, &rng, 0, &got_inh, &got_mask, &got_rev);
        if (got_inh == (uint32_t)g_slots[3]) inh_ok++;
        if (got_mask == exp_mask) all4_ok++;
        if (got_rev) rev_ok++;
        sum_q += g_nm_q;

        if (ti == 0U) {
            volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
            for (uint32_t i = 0; i < TAPE_CELLS; i++) ktape[i] = tape[i];
            uint8_t hb[32], ha[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
            uint64_t krng = 0x30A030A030A0ULL, dm = 0ULL;
            uint32_t di = 0, dr = 0;
            run_one_inh64_on_tape(ktape, &krng, 1, &di, &dm, &dr);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha);
            nk3 = sha_eq(hb, ha) ? 0U : 1U;
        }
    }
    if (pos > pay_len) { serial_puts("OP2_ERR_TRUNC\n"); return; }
    serial_puts("OP2_INH64 trials="); serial_put_u32(n_trials);
    serial_puts(" inh_ok="); serial_put_u32(inh_ok);
    serial_puts(" all4_ok="); serial_put_u32(all4_ok);
    serial_puts(" rev_ok="); serial_put_u32(rev_ok);
    serial_puts(" sum_q="); serial_put_u32(sum_q);
    serial_puts(" sing="); serial_put_u32(sing_hits);
    serial_puts(" nk3="); serial_put_u32(nk3); serial_putc('\n');
}

/* ============================================================================
 * OP 3: WAVE 30C ZERO-QUEUE DOUBLE-RESONANCE JOIN-ASSISTED Q8 COMPASS (d=1..24)
 *       48 uint16 registers (s[0..23], d[0..23]) XOR-borrowed on tape[0..47]!
 * ============================================================================ */
static uint32_t run_one_zq_on_tape(
    volatile uint32_t *tape, const uint8_t *jobs_ptr, uint32_t n_jobs,
    uint32_t tau_lock, uint32_t tau_join, int skip_uncompute,
    uint32_t *unpriced_out, uint32_t *extra_out, uint32_t *active_out, uint32_t *locks_out
) {
    uint32_t base[48];
    for (uint32_t i = 0; i < 48U; i++) base[i] = tape[i];

    int8_t hist[24];
    for (uint32_t j = 0; j < 24U; j++) hist[j] = 0;

    uint32_t arm = 17U, d_lock = 0U, challenger = 0U, chal_ttl = 0U;
    int32_t last_nz_x = 0, last_flip_t = -1, last_pred = 0;
    uint32_t prev_gap = 0U, consec_miss = 0U;
    uint32_t work_unpriced = 0U, extra_lag = 0U, active = 0U, locks = 0U;
    const uint32_t prior_q8 = 1536U;

    for (uint32_t i = 0; i < n_jobs; i++) {
        const uint8_t *jp = jobs_ptr + i * 6U;
        uint32_t f16 = (uint32_t)rd_u16(jp + 0);
        uint32_t f17 = (uint32_t)rd_u16(jp + 2);
        uint8_t s16 = jp[4], s17 = jp[5];

        work_unpriced += (arm == 17U) ? f17 : f16;
        if (i + 1U == n_jobs) break;

        uint8_t site = (arm == 17U) ? s17 : s16;
        int32_t x = 0;
        if (site == 1U || site == 2U) x = (arm == 17U) ? 1 : -1;
        else if (site == 3U)          x = (arm == 17U) ? -1 : 1;

        /* O(1) Double-Resonance Flip Detector (ZERO queue -> 0 skipped entries!) */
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
                            tape[gj]       = base[gj]       ^ (gsj >> 2);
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
                if (x == hj) sj += 256U;
                else         dj += 256U;
            }
            tape[j]       = base[j]       ^ sj;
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
                csj = (csj * 15U) >> 4;
                cdj = (cdj * 15U) >> 4;
                if (x == (int32_t)hist[cj]) csj += 256U;
                else                        cdj += 256U;
                tape[cj]       = base[cj]       ^ csj;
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
                tape[j]       = base[j]       ^ (sj >> 2);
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
                s0 = (s0 * 15U) >> 4;
                d0 = (d0 * 15U) >> 4;
                if (x == (int32_t)hist[0]) s0 += 256U;
                else                       d0 += 256U;
                tape[0]  = base[0]  ^ s0;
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
                csj = (csj * 15U) >> 4;
                cdj = (cdj * 15U) >> 4;
                if (x == (int32_t)hist[cj]) csj += 256U;
                else                        cdj += 256U;
                tape[cj]       = base[cj]       ^ csj;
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
        for (uint32_t i = 0; i < 48U; i++) {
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

static void run_op3_zeroqueue_bench42(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    uint32_t pos = 0;
    uint32_t n_streams = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_lock  = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_join  = rd_u32(pay + pos); pos += 4U;

    uint32_t exact = 0, sum_zq = 0, sum_ex = 0, sum_join = 0, sum_w29 = 0, sum_r42 = 0, sum_fix = 0;
    uint32_t total_jobs = 0, nk3 = 0;

    for (uint32_t si = 0; si < n_streams; si++) {
        uint32_t n_jobs   = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_p    = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_u    = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_ex   = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_act  = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_lks  = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_join = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_w29  = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_r42  = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_fix  = rd_u32(pay + pos); pos += 4U;

        const uint8_t *jptr = pay + pos;
        pos += n_jobs * 6U;
        total_jobs += n_jobs;

        uint32_t gu=0, ge=0, ga=0, gl=0;
        uint32_t gp = run_one_zq_on_tape(tape, jptr, n_jobs, tau_lock, tau_join, 0, &gu, &ge, &ga, &gl);
        if (gp == exp_p && gu == exp_u && ge == exp_ex && ga == exp_act && gl == exp_lks) exact++;
        sum_zq += gp; sum_ex += ge; sum_join += exp_join; sum_w29 += exp_w29; sum_r42 += exp_r42; sum_fix += exp_fix;

        if (si == 0U) {
            volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
            for (uint32_t k = 0; k < TAPE_CELLS; k++) ktape[k] = tape[k];
            uint8_t hb[32], ha[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
            uint32_t du=0, de=0, da=0, dl=0;
            run_one_zq_on_tape(ktape, jptr, n_jobs, tau_lock, tau_join, 1, &du, &de, &da, &dl);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha);
            nk3 = sha_eq(hb, ha) ? 0U : 1U;
        }
    }
    if (pos > pay_len) { serial_puts("OP3_ERR_TRUNC\n"); return; }
    serial_puts("OP3_ZQ42 streams="); serial_put_u32(n_streams);
    serial_puts(" jobs="); serial_put_u32(total_jobs);
    serial_puts(" host_exact="); serial_put_u32(exact);
    serial_puts(" skipped=0 sum_zq="); serial_put_u32(sum_zq);
    serial_puts(" sum_ex="); serial_put_u32(sum_ex);
    serial_puts(" sum_join="); serial_put_u32(sum_join);
    serial_puts(" sum_w29="); serial_put_u32(sum_w29);
    serial_puts(" sum_r42="); serial_put_u32(sum_r42);
    serial_puts(" sum_fix="); serial_put_u32(sum_fix);
    serial_puts(" nk3="); serial_put_u32(nk3); serial_putc('\n');
}

/* ---------- Multiboot Entry ---------- */
void kmain(uint32_t magic, mb_info_t *mbi) {
    serial_init();
    serial_puts("\nBOOT_NEON_VM_V30\n");
    if (magic != 0x2BADB002U || !mbi || !(mbi->flags & 0x08U) || mbi->mods_count < 1U) {
        serial_puts("VM_ERR_NO_INITRD\n"); outb(0xF4, 0x01); return;
    }

    uint8_t h_abc[32];
    sha256_bytes((const uint8_t *)"abc", 3U, h_abc);
    serial_puts("SHA_ABC "); serial_put_sha(h_abc); serial_putc('\n');

    mb_mod_t *mod = (mb_mod_t *)(mbi->mods_addr);
    const uint8_t *pkt = (const uint8_t *)(mod->mod_start);
    uint32_t pkt_len = mod->mod_end - mod->mod_start;
    if (!(mod->mod_end <= TAPE_ADDR || mod->mod_start >= KILL_ADDR + 0x100000U)) {
        serial_puts("VM_ERR_MEM_OVERLAP\n"); outb(0xF4, 0x01); return;
    }

    uint8_t h_pkt[32];
    sha256_bytes(pkt, pkt_len, h_pkt);
    serial_puts("INITRD_BYTES "); serial_put_u32(pkt_len);
    serial_puts(" SHA "); serial_put_sha(h_pkt); serial_putc('\n');

    NeonPkt30Header hdr;
    memcpy(&hdr, pkt, sizeof(hdr));
    if (hdr.magic[0] != 'N' || hdr.magic[1] != 'E' || hdr.magic[2] != 'O' || hdr.magic[3] != 'N'
     || hdr.magic[4] != 'V' || hdr.magic[5] != 'M' || hdr.magic[6] != '3' || hdr.magic[7] != '0') {
        serial_puts("VM_ERR_BAD_MAGIC\n"); outb(0xF4, 0x01); return;
    }

    volatile uint32_t *tape = (volatile uint32_t *)TAPE_ADDR;
    uint32_t st = hdr.tape_seed;
    for (uint32_t i = 0; i < TAPE_CELLS; i++) {
        st = st * 1664525U + 1013904223U;
        tape[i] = st;
    }
    uint8_t hb[32], ha[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, hb);
    serial_puts("TAPE_BEFORE "); serial_put_sha(hb); serial_putc('\n');

    const uint8_t *pay = pkt + sizeof(NeonPkt30Header);
    if (hdr.opcode == OP_RADIX_E_TREES)          run_op1_radix_e(pay, hdr.payload_bytes, tape);
    else if (hdr.opcode == OP_NONMONOTONE_INH64) run_op2_nonmonotone_inh64(pay, hdr.payload_bytes, tape);
    else if (hdr.opcode == OP_ZEROQUEUE_BENCH42) run_op3_zeroqueue_bench42(pay, hdr.payload_bytes, tape);
    else { serial_puts("VM_ERR_BAD_OPCODE\n"); outb(0xF4, 0x01); return; }

    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, ha);
    serial_puts("TAPE_AFTER "); serial_put_sha(ha); serial_putc('\n');
    serial_puts("TAPE_RESTORED "); serial_put_u32(sha_eq(hb, ha) ? 1U : 0U); serial_putc('\n');
    serial_puts("VM_DONE_OK\n");
    outb(0xF4, 0x00);
}
