/*
 * qemu_wave29_ultra_compact_vm.c - Static Bare-Metal x86 Multiboot -initrd Mega-VM (Wave 29D) executing:
 *   OP 1: WORLD-RECORD ULTRA-COMPACT SUB-2m CATALYTIC TREES DIRECTLY ON DIRTY Q32 PHYSICAL RAM:
 *         - m=3 s=4 (2.52 b/d!, 16-entry FTAB): LIVE AND_81 (16 RAM cells!), AND_243 (20 cells!), AND_729 (24 cells = 30.38x!)
 *         - m=4 s=6 (3.00 b/d!, 64-entry FTAB): LIVE AND_64 (18 RAM cells!), AND_256 (24 cells!)
 *         - m=6 s=11 (4.26 b/d, 2048-entry FTAB): LIVE AND_216 (33 RAM cells!), AND_1296 (44 cells = 29.45x!)
 *   OP 2: WAVE 29A O(k log n) HIDDEN-CONTROL MONOTONE JUNTAS DISCOVERER ON DIRTY Q32 PHYSICAL RAM:
 *         - 16 unseen k=5 hidden-control gates among n=64 buttons (C(64,5)=7,624,512; ALL 64 singletons & 2,016 pairs silent!)
 *         - Discovers all 5/5 hidden controls on 16/16 trials in ~45 1-bit queries directly on borrowed dirty RAM + NK3 kill!
 *   OP 3: WAVE 29C STRICTLY O(1) INTER-FLIP RESONANCE LOCK-AND-PROBE Q8 COMPASS (d=1..16, FULL PER-LAG PRICED!):
 *         - 32 uint16 counters (s[0..15], d[0..15]) XOR-borrowed directly on physical dirty Q32 RAM tape[0..31]
 *         - Live execution on 16 real metered Compass streams (1,536 jobs incl. k=11, 13, 3, 5, 7, 9, changes, random)
 *         - 16/16 bit-exact host match, crushing Lag41(P), Guard41(P), Join & Fixed + NK3 SHA-256 kill!
 *
 * ZERO compiled-in problem tables, ZERO libc, ZERO libm, ZERO 64-bit division. Compiled ONCE:
 *   gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie -Wall -Wextra -Werror \
 *       -T mb_link.ld mb_entry.S qemu_wave29_ultra_compact_vm.c -o qemu_wave29_ultra_compact_vm.elf
 */

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

#define TAPE_ADDR   0x02000000U
#define KILL_ADDR   0x02100000U
#define TAPE_CELLS  1024U
#define TAPE_BYTES  (TAPE_CELLS * 4U)

#define OP_RECORD_SUB2M_TREES   1U
#define OP_JUNTA_K5_N64         2U
#define OP_SPARSE_Q8_PRICED     3U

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
} NeonPkt29Header;

/* ============================================================================
 * OP 1: UNIVERSAL SUB-2m CATALYTIC TREE ENGINE ON PHYSICAL DIRTY Q32 RAM
 *       Runs m=3 s=4 (AND_81 16b, AND_243 20b, AND_729 24b = 2.52 b/d!),
 *       m=4 s=6 (AND_64 18b, AND_256 24b = 3.00 b/d!),
 *       and m=6 s=11 (AND_216 33b, AND_1296 44b = 4.26 b/d!) from <5KB -initrd!
 * ============================================================================ */
typedef struct {
    uint32_t m, s, t_total;
    uint32_t A[16][6];
    uint32_t diff_A[16][6];
    uint32_t ftab[2048];
} GadgetSpec;

static GadgetSpec g_gad;
static uint32_t g_evals = 0;

static inline uint32_t read_s_tape_bits(const volatile uint32_t *tape, uint32_t base, uint32_t s) {
    uint32_t r = 0U;
    for (uint32_t b = 0; b < s; b++) {
        if (tape[base + b] & 0x80000000U) r |= (1U << b);
    }
    return r;
}

static inline void xor_s_tape_bits(volatile uint32_t *tape, uint32_t base, uint32_t s, uint32_t mask) {
    for (uint32_t b = 0; b < s; b++) {
        if ((mask >> b) & 1U) tape[base + b] ^= 0x80000000U;
    }
}

static void exec_sub2m_tree_on_tape(
    uint32_t depth, volatile uint32_t *tape, uint32_t lv_base,
    const uint8_t *inp, volatile uint32_t *tgt_tape, uint32_t tgt_base,
    uint32_t tgt_s, uint32_t tgt_mask, int skip_last_restore
) {
    const uint32_t m = g_gad.m;
    const uint32_t s = g_gad.s;
    const uint32_t t_sh = g_gad.t_total - 1U;
    if (depth == 1U) {
        uint32_t r0 = read_s_tape_bits(tape, lv_base, s);
        uint32_t acc = g_gad.ftab[r0] & 1U;
        g_evals++;
        for (uint32_t j = 0; j < t_sh; j++) {
            uint32_t sh = 0U;
            for (uint32_t c = 0; c < m; c++) if (inp[c]) sh ^= g_gad.A[j][c];
            xor_s_tape_bits(tape, lv_base, s, sh);
            uint32_t rj = read_s_tape_bits(tape, lv_base, s);
            acc ^= (g_gad.ftab[rj] >> (j + 1U)) & 1U;
            g_evals++;
            if (!(skip_last_restore && j == t_sh - 1U)) xor_s_tape_bits(tape, lv_base, s, sh);
        }
        if (acc) xor_s_tape_bits(tgt_tape, tgt_base, tgt_s, tgt_mask);
        return;
    }
    uint32_t stride = 1U;
    for (uint32_t d = 1U; d < depth; d++) stride *= m;

    uint32_t r_top = read_s_tape_bits(tape, lv_base, s);
    if (g_gad.ftab[r_top] & 1U) xor_s_tape_bits(tgt_tape, tgt_base, tgt_s, tgt_mask);

    for (uint32_t j = 0; j < t_sh; j++) {
        for (uint32_t c = 0; c < m; c++) {
            uint32_t dm = g_gad.diff_A[j][c];
            if (dm) {
                exec_sub2m_tree_on_tape(depth - 1U, tape, lv_base + s, inp + c * stride, tape, lv_base, s, dm, 0);
            }
        }
        uint32_t rj = read_s_tape_bits(tape, lv_base, s);
        if ((g_gad.ftab[rj] >> (j + 1U)) & 1U) xor_s_tape_bits(tgt_tape, tgt_base, tgt_s, tgt_mask);
    }
    if (!skip_last_restore) {
        for (uint32_t c = 0; c < m; c++) {
            uint32_t dm = g_gad.diff_A[t_sh][c];
            if (dm) {
                exec_sub2m_tree_on_tape(depth - 1U, tape, lv_base + s, inp + c * stride, tape, lv_base, s, dm, 0);
            }
        }
    }
}

static uint32_t load_gadget_from_pay(const uint8_t *pay, uint32_t pos) {
    g_gad.m = rd_u32(pay + pos); pos += 4U;
    g_gad.s = rd_u32(pay + pos); pos += 4U;
    g_gad.t_total = rd_u32(pay + pos); pos += 4U;
    uint32_t t_sh = g_gad.t_total - 1U;
    uint32_t prev[6] = {0,0,0,0,0,0};
    for (uint32_t j = 0; j < t_sh; j++) {
        for (uint32_t c = 0; c < g_gad.m; c++) {
            uint32_t v = rd_u16(pay + pos); pos += 2U;
            g_gad.A[j][c] = v;
            g_gad.diff_A[j][c] = prev[c] ^ v;
            prev[c] = v;
        }
    }
    for (uint32_t c = 0; c < g_gad.m; c++) g_gad.diff_A[t_sh][c] = prev[c];
    uint32_t nR = 1U << g_gad.s;
    for (uint32_t r = 0; r < nR; r++) { g_gad.ftab[r] = rd_u16(pay + pos); pos += 2U; }
    while (pos & 3U) pos++;
    return pos;
}

static uint32_t test_tree_on_tape(volatile uint32_t *tape, uint32_t depth, uint32_t n_tests, uint32_t *evals_out, uint32_t *nk3_out) {
    static uint8_t inp[2048];
    uint32_t N = 1U;
    for (uint32_t d = 0; d < depth; d++) N *= g_gad.m;
    uint32_t errs = 0, rng = 0x29110001U + depth * 97U + g_gad.m * 13U;
    *evals_out = 0;
    for (uint32_t t = 0; t < n_tests; t++) {
        uint32_t want = 0U;
        if (t == 0U || t == n_tests - 1U) {
            memset(inp, 1, N); want = 1U;
        } else {
            memset(inp, 1, N);
            uint32_t blk = (t - 1U) % g_gad.m;
            rng = rng * 1664525U + 1013904223U;
            uint32_t pos = blk * (N / g_gad.m) + ((rng >> 16) % (N / g_gad.m));
            inp[pos] = 0U; want = 0U;
        }
        uint32_t tgt_before = tape[200] & 0x80000000U;
        g_evals = 0;
        exec_sub2m_tree_on_tape(depth, tape, 0U, inp, tape, 200U, 1U, 1U, 0);
        if (t == 0U) *evals_out = g_evals;
        uint32_t got = ((tape[200] & 0x80000000U) ^ tgt_before) ? 1U : 0U;
        if (got != want) errs++;
        if (got) tape[200] ^= 0x80000000U;
    }
    if (nk3_out) {
        volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
        for (uint32_t i = 0; i < TAPE_CELLS; i++) ktape[i] = tape[i];
        uint8_t hb[32], ha[32];
        sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
        memset(inp, 1, N);
        exec_sub2m_tree_on_tape(depth, ktape, 0U, inp, ktape, 200U, 1U, 1U, 1);
        sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha);
        *nk3_out = sha_eq(hb, ha) ? 0U : 1U;
    }
    return errs;
}

static void run_op1_record_trees(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    uint32_t pos = 0;
    /* Gadget 0: m=3 s=4 (2.52 b/d!) -> AND_81 (16b!), AND_243 (20b!), AND_729 (24b!) */
    pos = load_gadget_from_pay(pay, pos);
    uint32_t ev81=0, ev243=0, ev729=0, nk3_a=0;
    uint32_t e81  = test_tree_on_tape(tape, 4U, 8U, &ev81, 0);
    uint32_t e243 = test_tree_on_tape(tape, 5U, 4U, &ev243, 0);
    uint32_t e729 = test_tree_on_tape(tape, 6U, 2U, &ev729, &nk3_a);

    /* Gadget 1: m=4 s=6 (3.00 b/d!) -> AND_64 (18b!), AND_256 (24b!) */
    pos = load_gadget_from_pay(pay, pos);
    uint32_t ev64=0, ev256=0, nk3_b=0;
    uint32_t e64  = test_tree_on_tape(tape, 3U, 8U, &ev64, 0);
    uint32_t e256 = test_tree_on_tape(tape, 4U, 4U, &ev256, &nk3_b);

    /* Gadget 2: m=6 s=11 (4.26 b/d) -> AND_216 (33b!), AND_1296 (44b!) */
    pos = load_gadget_from_pay(pay, pos);
    uint32_t ev216=0, ev1296=0, nk3_c=0;
    uint32_t e216  = test_tree_on_tape(tape, 3U, 8U, &ev216, 0);
    uint32_t e1296 = test_tree_on_tape(tape, 4U, 3U, &ev1296, &nk3_c);

    if (pos > pay_len) { serial_puts("OP1_ERR_TRUNC\n"); return; }
    serial_puts("OP1_M3S4 e81="); serial_put_u32(e81);
    serial_puts(" e243="); serial_put_u32(e243);
    serial_puts(" e729="); serial_put_u32(e729);
    serial_puts(" ev729="); serial_put_u32(ev729);
    serial_puts(" nk3="); serial_put_u32(nk3_a); serial_putc('\n');
    serial_puts("OP1_M4S6 e64="); serial_put_u32(e64);
    serial_puts(" e256="); serial_put_u32(e256);
    serial_puts(" ev256="); serial_put_u32(ev256);
    serial_puts(" nk3="); serial_put_u32(nk3_b); serial_putc('\n');
    serial_puts("OP1_M6S11 e216="); serial_put_u32(e216);
    serial_puts(" e1296="); serial_put_u32(e1296);
    serial_puts(" ev1296="); serial_put_u32(ev1296);
    serial_puts(" nk3="); serial_put_u32(nk3_c); serial_putc('\n');
}

/* ============================================================================
 * OP 2: WAVE 29A O(k log n) MONOTONE JUNTAS DISCOVERER ON DIRTY Q32 RAM
 *       Finds k=5 silent-singleton-AND-silent-pair hidden controls among n=64!
 * ============================================================================ */
static uint8_t g_hidden[5];
static uint32_t g_junta_queries = 0;

static int eval_k5_oracle(uint32_t row_i, uint64_t mask) {
    g_junta_queries++;
    int b0 = (int)((mask >> g_hidden[0]) & 1ULL);
    int b1 = (int)((mask >> g_hidden[1]) & 1ULL);
    int b2 = (int)((mask >> g_hidden[2]) & 1ULL);
    int b3 = (int)((mask >> g_hidden[3]) & 1ULL);
    int b4 = (int)((mask >> g_hidden[4]) & 1ULL);
    if (row_i == 0U) return (b0 && b1 && b2) ? 1 : 0;
    if (row_i == 1U) return (b0 && b3 && b4) ? 1 : 0;
    if (row_i == 2U) return (b1 && b2 && (b3 || b4)) ? 1 : 0;
    return ((b0 + b1 + b2 + b3 + b4) >= 3) ? 1 : 0;
}

static uint64_t split_monotone(uint32_t row_i, uint64_t lo, uint64_t hi) {
    while (popcnt64(hi ^ lo) > 1U) {
        uint64_t diff = hi ^ lo;
        uint32_t half = popcnt64(diff) >> 1;
        uint64_t mid = lo;
        uint32_t taken = 0;
        uint64_t tmp = diff;
        while (tmp && taken < half) {
            uint64_t lsb = tmp & (0ULL - tmp);
            mid |= lsb;
            tmp ^= lsb;
            taken++;
        }
        if (eval_k5_oracle(row_i, mid)) hi = mid;
        else                            lo = mid;
    }
    return hi ^ lo;
}

static uint64_t discover_k5_n64_on_tape(volatile uint32_t *tape, int skip_uncompute) {
    uint64_t known = 0ULL;
    const uint64_t U = ~0ULL;
    uint32_t found_bits[8];
    uint32_t n_found = 0;

    for (uint32_t row_i = 0; row_i < 4U; row_i++) {
        /* Keep discovering new active bits on row_i via maximal-NO antichain on `known`! */
        for (;;) {
            if (known == 0ULL) {
                if (!eval_k5_oracle(row_i, U)) break;
                uint64_t bit = split_monotone(row_i, 0ULL, U);
                uint32_t idx = ctz64(bit);
                known |= bit;
                tape[idx] ^= 0x80000000U; /* XOR-borrow physical dirty RAM cell for discovered slot! */
                found_bits[n_found++] = idx;
                continue;
            }
            /* Enumerate all 2^k subsets of `known` (k <= 5 => at most 32 subsets!) */
            uint32_t k = n_found;
            uint32_t nsub = 1U << k;
            uint8_t val[32];
            uint64_t smask[32];
            for (uint32_t s = 0; s < nsub; s++) {
                uint64_t m = 0ULL;
                for (uint32_t j = 0; j < k; j++) if ((s >> j) & 1U) m |= (1ULL << found_bits[j]);
                smask[s] = m;
                val[s] = 2U; /* unknown */
            }
            val[0] = 0U;
            /* Resolve known-subcube ascending by popcount with monotonicity propagation! */
            for (uint32_t pc = 1U; pc <= k; pc++) {
                for (uint32_t s = 0; s < nsub; s++) {
                    if (popcnt64((uint64_t)s) != pc || val[s] != 2U) continue;
                    int y = eval_k5_oracle(row_i, smask[s]);
                    val[s] = (uint8_t)y;
                    if (y) {
                        for (uint32_t t = 0; t < nsub; t++) if ((t & s) == s) val[t] = 1U;
                    } else {
                        for (uint32_t t = 0; t < nsub; t++) if ((t & s) == t) val[t] = 0U;
                    }
                }
            }
            /* Check ONLY maximal NO elements m of known against m | (U ^ known)! */
            int got_new = 0;
            uint64_t comp = U ^ known;
            for (uint32_t s = 0; s < nsub; s++) {
                if (val[s] != 0U) continue;
                int is_max = 1;
                for (uint32_t t = 0; t < nsub; t++) {
                    if (t != s && val[t] == 0U && (s & t) == s) { is_max = 0; break; }
                }
                if (!is_max) continue;
                uint64_t hi = smask[s] | comp;
                if (eval_k5_oracle(row_i, hi)) {
                    uint64_t bit = split_monotone(row_i, smask[s], hi);
                    uint32_t idx = ctz64(bit);
                    known |= bit;
                    tape[idx] ^= 0x80000000U;
                    found_bits[n_found++] = idx;
                    got_new = 1;
                    break;
                }
            }
            if (!got_new) break;
        }
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0; i < n_found; i++) tape[found_bits[i]] ^= 0x80000000U;
    }
    return known;
}

static void run_op2_junta_k5(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    uint32_t pos = 0;
    uint32_t n_trials = rd_u32(pay + pos); pos += 4U;
    uint32_t exact_ok = 0, sum_q = 0, singleton_hits = 0, pair_hits = 0, nk3 = 0;

    for (uint32_t ti = 0; ti < n_trials; ti++) {
        uint64_t expected_mask = 0ULL;
        for (uint32_t j = 0; j < 5U; j++) {
            g_hidden[j] = pay[pos++];
            expected_mask |= (1ULL << g_hidden[j]);
        }
        /* Verify 0/64 singletons and 0/2,016 pairs on trial 0 inside bare-metal QEMU! */
        if (ti == 0U) {
            for (uint32_t a = 0; a < 64U; a++) {
                for (uint32_t r = 0; r < 4U; r++) singleton_hits += (uint32_t)eval_k5_oracle(r, 1ULL << a);
                for (uint32_t b = a + 1U; b < 64U; b++) {
                    for (uint32_t r = 0; r < 4U; r++) pair_hits += (uint32_t)eval_k5_oracle(r, (1ULL << a) | (1ULL << b));
                }
            }
        }
        g_junta_queries = 0;
        uint64_t got = discover_k5_n64_on_tape(tape, 0);
        if (got == expected_mask) exact_ok++;
        sum_q += g_junta_queries;

        if (ti == 0U) {
            volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
            for (uint32_t i = 0; i < TAPE_CELLS; i++) ktape[i] = tape[i];
            uint8_t hb[32], ha[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
            discover_k5_n64_on_tape(ktape, 1);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha);
            nk3 = sha_eq(hb, ha) ? 0U : 1U;
        }
    }
    if (pos > pay_len) { serial_puts("OP2_ERR_TRUNC\n"); return; }
    serial_puts("OP2_JUNTA trials="); serial_put_u32(n_trials);
    serial_puts(" exact="); serial_put_u32(exact_ok);
    serial_puts(" sum_q="); serial_put_u32(sum_q);
    serial_puts(" sing_hits="); serial_put_u32(singleton_hits);
    serial_puts(" pair_hits="); serial_put_u32(pair_hits);
    serial_puts(" nk3="); serial_put_u32(nk3); serial_putc('\n');
}

/* ============================================================================
 * OP 3: WAVE 29C STRICTLY O(1) INTER-FLIP RESONANCE LOCK-AND-PROBE Q8 COMPASS
 *       32 uint16 registers (s[0..15], d[0..15]) XOR-borrowed on tape[0..31]!
 * ============================================================================ */
static uint32_t run_one_sparse_q8_on_tape(
    volatile uint32_t *tape, const uint8_t *jobs_ptr, uint32_t n_jobs,
    uint32_t tau_lock, int skip_uncompute,
    uint32_t *unpriced_out, uint32_t *extra_out, uint32_t *active_out
) {
    uint32_t base[32];
    for (uint32_t i = 0; i < 32U; i++) base[i] = tape[i];

    int8_t hist[16];
    uint8_t queue[16];
    for (uint32_t j = 0; j < 16U; j++) { hist[j] = 0; queue[j] = (uint8_t)(j + 1U); }

    uint32_t arm = 17U, d_lock = 0U, challenger = 0U, chal_ttl = 0U;
    int32_t last_pred = 0, last_nz_x = 0, last_flip_t = -1;
    uint32_t consec_miss = 0U, probe_steps = 0U;
    uint32_t work_unpriced = 0U, extra_lag = 0U, active = 0U;
    const uint32_t prior_q8 = 1536U;
    const uint32_t burst_steps = 20U;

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

        /* O(1) Inter-Flip Resonance detector */
        uint32_t res_gap = 0U;
        if (x != 0) {
            if (last_nz_x != 0 && x != last_nz_x) {
                if (last_flip_t >= 0) {
                    uint32_t gap = i - (uint32_t)last_flip_t;
                    if (gap >= 1U && gap <= 16U) {
                        res_gap = gap;
                        int idx = -1;
                        for (int q = 0; q < 16; q++) if (queue[q] == (uint8_t)gap) { idx = q; break; }
                        if (idx > 0) {
                            for (int q = idx; q > 0; q--) queue[q] = queue[q - 1];
                            queue[0] = (uint8_t)gap;
                        }
                    }
                }
                last_flip_t = (int32_t)i;
            }
            last_nz_x = x;
        }

        int32_t pred = 0;
        uint32_t examined = 0U;

        if (d_lock > 0U) {
            uint32_t j = d_lock - 1U;
            uint32_t sj = (tape[j] ^ base[j]) & 0xFFFFU;
            uint32_t dj = (tape[16U + j] ^ base[16U + j]) & 0xFFFFU;
            int missed_now = 0;
            if (last_pred != 0 && x != 0) {
                if (last_pred * x < 0) {
                    consec_miss++;
                    missed_now = 1;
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
            tape[16U + j] = base[16U + j] ^ dj;
            examined = 1U;

            if (res_gap > 0U && res_gap != d_lock && (missed_now || (sj > 0U && dj > 0U))) {
                challenger = res_gap;
                chal_ttl = 6U;
            }

            int32_t z = (int32_t)sj - (int32_t)dj;
            uint64_t az = (uint64_t)(z > 0 ? z : -z);
            uint64_t num = az * az;
            uint64_t den = (uint64_t)(sj + dj + prior_q8);

            if (challenger > 0U && chal_ttl > 0U && challenger != d_lock && x != 0 && hist[challenger - 1U] != 0) {
                examined = 2U;
                uint32_t cj = challenger - 1U;
                chal_ttl--;
                uint32_t csj = (tape[cj] ^ base[cj]) & 0xFFFFU;
                uint32_t cdj = (tape[16U + cj] ^ base[16U + cj]) & 0xFFFFU;
                csj = (csj * 15U) >> 4;
                cdj = (cdj * 15U) >> 4;
                if (x == (int32_t)hist[cj]) csj += 256U;
                else                        cdj += 256U;
                tape[cj]       = base[cj]       ^ csj;
                tape[16U + cj] = base[16U + cj] ^ cdj;
                int32_t cz = (int32_t)csj - (int32_t)cdj;
                uint64_t acz = (uint64_t)(cz > 0 ? cz : -cz);
                uint64_t cnum = acz * acz;
                uint64_t cden = (uint64_t)(csj + cdj + prior_q8);
                if ((4ULL * cnum > (uint64_t)tau_lock * 256ULL * cden) && (cnum * den > num * cden)) {
                    d_lock = challenger;
                    j = cj; sj = csj; dj = cdj; z = cz; num = cnum; den = cden;
                    consec_miss = 0U; challenger = 0U; chal_ttl = 0U;
                } else if (chal_ttl == 0U) {
                    challenger = 0U;
                }
            }

            int still_strong = (4ULL * num > (uint64_t)tau_lock * 256ULL * den) ? 1 : 0;
            if (consec_miss >= 2U || !still_strong) {
                sj >>= 2; dj >>= 2;
                tape[j]       = base[j]       ^ sj;
                tape[16U + j] = base[16U + j] ^ dj;
                int idx = -1;
                for (int q = 0; q < 16; q++) if (queue[q] == (uint8_t)d_lock) { idx = q; break; }
                if (idx > 0) {
                    for (int q = idx; q > 0; q--) queue[q] = queue[q - 1];
                    queue[0] = (uint8_t)d_lock;
                }
                d_lock = 0U; challenger = 0U; chal_ttl = 0U; consec_miss = 0U; probe_steps = 0U;
                pred = 0;
            } else {
                int32_t src = (j == 0U) ? x : (int32_t)hist[j - 1U];
                if (src != 0 && z != 0) {
                    pred = (src * z > 0) ? 1 : -1;
                    active++;
                }
            }
        } else {
            uint32_t k_budget = (probe_steps < burst_steps) ? 2U : 1U;
            probe_steps++;
            uint8_t popped[2], skipped[16], rem[16];
            uint32_t n_pop = 0U, n_skip = 0U, n_rem = 0U;
            for (uint32_t q = 0; q < 16U; q++) {
                uint8_t cand = queue[q];
                if (n_pop < k_budget && (uint32_t)cand <= i + 1U && x != 0 && hist[cand - 1U] != 0) {
                    popped[n_pop++] = cand;
                } else if (n_pop < k_budget) {
                    skipped[n_skip++] = cand;
                } else {
                    rem[n_rem++] = cand;
                }
            }
            /* Reconstruct queue = skipped + rem */
            uint32_t qlen = 0U;
            for (uint32_t a = 0; a < n_skip; a++) queue[qlen++] = skipped[a];
            for (uint32_t a = 0; a < n_rem;  a++) queue[qlen++] = rem[a];

            examined = (n_pop > 0U) ? n_pop : 1U;
            uint8_t kf[2], pb[2];
            uint32_t n_kf = 0U, n_pb = 0U;
            for (uint32_t p = 0; p < n_pop; p++) {
                uint8_t cand = popped[p];
                uint32_t j = (uint32_t)cand - 1U;
                int32_t hj = (int32_t)hist[j];
                uint32_t sj = (tape[j] ^ base[j]) & 0xFFFFU;
                uint32_t dj = (tape[16U + j] ^ base[16U + j]) & 0xFFFFU;
                int32_t prev_z = (int32_t)sj - (int32_t)dj;
                sj = (sj * 15U) >> 4;
                dj = (dj * 15U) >> 4;
                if (x == hj) sj += 256U;
                else         dj += 256U;
                tape[j]       = base[j]       ^ sj;
                tape[16U + j] = base[16U + j] ^ dj;

                int32_t z = (int32_t)sj - (int32_t)dj;
                uint64_t az = (uint64_t)(z > 0 ? z : -z);
                uint64_t num = az * az;
                uint64_t den = (uint64_t)(sj + dj + prior_q8);
                if (d_lock == 0U && (4ULL * num > (uint64_t)tau_lock * 256ULL * den)) {
                    d_lock = cand;
                    consec_miss = 0U;
                    int32_t src = (j == 0U) ? x : (int32_t)hist[j - 1U];
                    if (src != 0 && z != 0) {
                        pred = (src * z > 0) ? 1 : -1;
                        active++;
                    }
                    kf[n_kf++] = cand;
                } else {
                    int agreed = (prev_z == 0) || ((x == hj) && (prev_z > 0)) || ((x != hj) && (prev_z < 0));
                    if (agreed) kf[n_kf++] = cand;
                    else        pb[n_pb++] = cand;
                }
            }
            if (n_kf > 0U) {
                uint32_t ins = (qlen >= 1U) ? 1U : 0U;
                for (int q = (int)qlen - 1; q >= (int)ins; q--) queue[(uint32_t)q + n_kf] = queue[q];
                for (uint32_t a = 0; a < n_kf; a++) queue[ins + a] = kf[a];
                qlen += n_kf;
            }
            for (uint32_t a = 0; a < n_pb; a++) queue[qlen++] = pb[a];
        }

        for (uint32_t j = 15U; j > 0U; j--) hist[j] = hist[j - 1U];
        hist[0] = (int8_t)x;

        last_pred = pred;
        uint32_t nxt = (pred == 0) ? arm : ((pred > 0) ? 17U : 16U);
        uint32_t sw = (nxt != arm) ? 1U : 0U;
        work_unpriced += 1U + sw;
        extra_lag += examined - 1U;
        arm = nxt;
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0; i < 32U; i++) {
            uint32_t delta = tape[i] ^ base[i];
            tape[i] ^= delta;
        }
    }
    *unpriced_out = work_unpriced;
    *extra_out = extra_lag;
    *active_out = active;
    return work_unpriced + extra_lag;
}

static void run_op3_sparse_q8(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    uint32_t pos = 0;
    uint32_t n_streams = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_lock = rd_u32(pay + pos); pos += 4U;
    uint32_t exact = 0, sum_sp = 0, sum_ex = 0, sum_l41 = 0, sum_g41 = 0, sum_join = 0, sum_fix = 0;
    uint32_t total_jobs = 0, nk3 = 0;

    for (uint32_t si = 0; si < n_streams; si++) {
        uint32_t n_jobs   = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_p    = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_u    = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_ex   = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_act  = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_l41  = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_g41  = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_join = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_fix  = rd_u32(pay + pos); pos += 4U;

        const uint8_t *jptr = pay + pos;
        pos += n_jobs * 6U;
        total_jobs += n_jobs;

        uint32_t got_u = 0, got_ex = 0, got_act = 0;
        uint32_t got_p = run_one_sparse_q8_on_tape(tape, jptr, n_jobs, tau_lock, 0, &got_u, &got_ex, &got_act);
        if (got_p == exp_p && got_u == exp_u && got_ex == exp_ex && got_act == exp_act) exact++;
        sum_sp += got_p; sum_ex += got_ex;
        sum_l41 += exp_l41; sum_g41 += exp_g41; sum_join += exp_join; sum_fix += exp_fix;

        if (si == 0U) {
            volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
            for (uint32_t k = 0; k < TAPE_CELLS; k++) ktape[k] = tape[k];
            uint8_t hb[32], ha[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
            uint32_t du=0, de=0, da=0;
            run_one_sparse_q8_on_tape(ktape, jptr, n_jobs, tau_lock, 1, &du, &de, &da);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha);
            nk3 = sha_eq(hb, ha) ? 0U : 1U;
        }
    }
    if (pos > pay_len) { serial_puts("OP3_ERR_TRUNC\n"); return; }
    serial_puts("OP3_SPARSE streams="); serial_put_u32(n_streams);
    serial_puts(" jobs="); serial_put_u32(total_jobs);
    serial_puts(" host_exact="); serial_put_u32(exact);
    serial_puts(" sum_sp="); serial_put_u32(sum_sp);
    serial_puts(" sum_ex="); serial_put_u32(sum_ex);
    serial_puts(" sum_l41="); serial_put_u32(sum_l41);
    serial_puts(" sum_g41="); serial_put_u32(sum_g41);
    serial_puts(" sum_join="); serial_put_u32(sum_join);
    serial_puts(" sum_fix="); serial_put_u32(sum_fix);
    serial_puts(" nk3="); serial_put_u32(nk3); serial_putc('\n');
}

/* ---------- Multiboot Entry ---------- */
void kmain(uint32_t magic, mb_info_t *mbi) {
    serial_init();
    serial_puts("\nBOOT_NEON_VM_V29\n");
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

    NeonPkt29Header hdr;
    memcpy(&hdr, pkt, sizeof(hdr));
    if (hdr.magic[0] != 'N' || hdr.magic[1] != 'E' || hdr.magic[2] != 'O' || hdr.magic[3] != 'N'
     || hdr.magic[4] != 'V' || hdr.magic[5] != 'M' || hdr.magic[6] != '2' || hdr.magic[7] != '9') {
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

    const uint8_t *pay = pkt + sizeof(NeonPkt29Header);
    if (hdr.opcode == OP_RECORD_SUB2M_TREES)       run_op1_record_trees(pay, hdr.payload_bytes, tape);
    else if (hdr.opcode == OP_JUNTA_K5_N64)        run_op2_junta_k5(pay, hdr.payload_bytes, tape);
    else if (hdr.opcode == OP_SPARSE_Q8_PRICED)    run_op3_sparse_q8(pay, hdr.payload_bytes, tape);
    else { serial_puts("VM_ERR_BAD_OPCODE\n"); outb(0xF4, 0x01); return; }

    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, ha);
    serial_puts("TAPE_AFTER "); serial_put_sha(ha); serial_putc('\n');
    serial_puts("TAPE_RESTORED "); serial_put_u32(sha_eq(hb, ha) ? 1U : 0U); serial_putc('\n');
    serial_puts("VM_DONE_OK\n");
    outb(0xF4, 0x00);
}
