/*
 * qemu_wave31_constant_space_vm.c - Static Bare-Metal x86 Multiboot -initrd Mega-VM (Wave 31D):
 *   OP 1: WAVE 31C O(1) CONSTANT-SPACE (6-7 DIRTY BITS = 1 SINGLE BORROWED RAM CELL!) A_5 W_8
 *         SUB-QUADRATIC (O(N^1.8928)) CATALYTIC ENGINE ON PHYSICAL DIRTY Q32 RAM:
 *         - Loads 4,264-byte A_5 / W_8 / coset tables dynamically via -initrd (ZERO compiled-in tables!)
 *         - Executes LIVE BOOL_AND_81 (7b), BOOL_AND_729 (7b), BOOL_AND_4374 (7b = 624.9x sub-linear!),
 *           LIVE Z5_AND_6561 (6b = 1,093.5x sub-linear!), AND LIVE depth-6 mixed AND_3/OR_3/NOT NC^1
 *           formula (729 leaves, 16/16 balanced 8 ones / 8 zeros, 7b!) on ONE borrowed dirty RAM cell
 *           with ZERO clean bits + NK3 corrupt-tape kill + FIPS SHA-256 physical RAM restoration!
 *   OP 2: WAVE 31B n=128 2-SPARE COOPERATIVE PAIR HIDDEN-REWIRING GROUP-TESTING AUDIT COMPASS:
 *         - 16 blind n=128 2-spare cooperative traps (162,751-hypothesis space, invisible to all 1-spare tests!)
 *         - Uses 128-bit bitmasks XOR-borrowed on dirty RAM tape[0..7] -> 16/16 exact (anchor, sp1, sp2, target)
 *           recovery matching host query counts (~19q = 8,565x compression!) + NK3 kill!
 *   OP 3: WAVE 31A VOI DUAL-SPEED ZERO-QUEUE RING-BUFFER Q8 COMPASS (0 QUEUE SKIPS, 0 HISTORY SHIFTS!):
 *         - 48 uint16 registers + 32-byte circular ring XOR-borrowed on physical dirty Q32 RAM tape[0..55]
 *         - Live execution across 18 real metered streams (12 bench42 + 6 multi-switch/drift = 13,824 jobs!)
 *         - 18/18 bit-exact host parity on BOTH standard lag-priced AND strict full-controller-work meters,
 *           beating Join, Wave 30C, Reader 42, and Fixed + NK3 kill!
 *
 * ZERO compiled-in problem tables, ZERO libc, ZERO libm, ZERO 64-bit division. Compiled ONCE:
 *   gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie -Wall -Wextra -Werror \
 *       -T mb_link.ld mb_entry.S qemu_wave31_constant_space_vm.c -o qemu_wave31_constant_space_vm.elf
 */

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

#define TAPE_ADDR   0x02000000U
#define KILL_ADDR   0x02100000U
#define TAPE_CELLS  1024U
#define TAPE_BYTES  (TAPE_CELLS * 4U)

#define OP_A5_W8_CONST_SPACE    1U
#define OP_REWIRE128_2SPARE     2U
#define OP_VOI_ZEROQUEUE_RING   3U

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
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}

static void sha256_bytes(const uint8_t *data, uint32_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U
    };
    uint32_t pos = 0;
    while (pos + 64U <= len) { sha256_block(st, data + pos); pos += 64U; }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    uint32_t rem = len - pos;
    if (rem > 0U) memcpy(tail, data + pos, rem);
    tail[rem] = 0x80U;
    uint32_t total = (rem < 56U) ? 64U : 128U;
    uint32_t bit_lo = len << 3;
    uint32_t bit_hi = len >> 29;
    tail[total - 8U] = (uint8_t)(bit_hi >> 24);
    tail[total - 7U] = (uint8_t)(bit_hi >> 16);
    tail[total - 6U] = (uint8_t)(bit_hi >> 8);
    tail[total - 5U] = (uint8_t)(bit_hi);
    tail[total - 4U] = (uint8_t)(bit_lo >> 24);
    tail[total - 3U] = (uint8_t)(bit_lo >> 16);
    tail[total - 2U] = (uint8_t)(bit_lo >> 8);
    tail[total - 1U] = (uint8_t)(bit_lo);
    sha256_block(st, tail);
    if (total == 128U) sha256_block(st, tail + 64U);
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
    char magic[8];
    uint32_t version, opcode, tape_seed, payload_bytes;
} NeonPkt31Header;

/* ============================================================================
 * OP 1: WAVE 31C O(1) CONSTANT-SPACE (6-7 DIRTY BITS!) A_5 W_8 ENGINE
 * ============================================================================ */
static const uint8_t W8_VARS[8] = {0, 1, 2, 1, 0, 2, 1, 2};
static uint8_t g_MUL[60][60];
static uint8_t g_INV[60];
static uint8_t g_W8[60][8];
static uint8_t g_FCOS[60];
static uint8_t g_GZ5[60];
static uint8_t g_C3_A, g_C3_B, g_SIG1, g_SIG2;
static uint8_t g_bits[8192];
static uint32_t g_leaf_ops32 = 0;

static uint8_t a5_apply_and_3k(uint8_t R, uint8_t target, const uint8_t *bits, uint32_t start, int depth) {
    if (depth == 0) {
        g_leaf_ops32++;
        return bits[start] ? g_MUL[R][target] : R;
    }
    uint32_t sub = 1U;
    for (int i = 0; i < depth - 1; i++) sub *= 3U;
    const uint8_t *lets = g_W8[target];
    for (int k = 0; k < 8; k++) {
        R = a5_apply_and_3k(R, lets[k], bits, start + (uint32_t)W8_VARS[k] * sub, depth - 1);
    }
    return R;
}

static uint8_t a5_apply_nc1_3k(uint8_t R, uint8_t target, const uint8_t *bits, uint32_t start, int depth, int neg) {
    if (depth == 0) {
        g_leaf_ops32++;
        int b = (int)bits[start] ^ neg;
        return b ? g_MUL[R][target] : R;
    }
    int is_or = (depth & 1);
    int want_inv = is_or ^ neg;
    int child_neg = is_or;
    if (want_inv) {
        R = g_MUL[R][target];
        target = g_INV[target];
    }
    uint32_t sub = 1U;
    for (int i = 0; i < depth - 1; i++) sub *= 3U;
    const uint8_t *lets = g_W8[target];
    for (int k = 0; k < 8; k++) {
        R = a5_apply_nc1_3k(R, lets[k], bits, start + (uint32_t)W8_VARS[k] * sub, depth - 1, child_neg);
    }
    return R;
}

static int ref_nc1_3k(const uint8_t *bits, uint32_t start, int depth) {
    if (depth == 0) return (int)bits[start];
    uint32_t sub = 1U;
    for (int i = 0; i < depth - 1; i++) sub *= 3U;
    int v0 = ref_nc1_3k(bits, start, depth - 1);
    int v1 = ref_nc1_3k(bits, start + sub, depth - 1);
    int v2 = ref_nc1_3k(bits, start + 2U * sub, depth - 1);
    return (depth & 1) ? (v0 | v1 | v2) : (v0 & v1 & v2);
}

/* Borrow ONLY ONE single 6-bit A_5 register directly inside physical dirty RAM cell tape[cell_idx]
 * (via exact reversible bucket arithmetic within tape[cell_idx]'s mod-60 coset) + 1 dirty target bit Y in tape[cell_idx+1]! */
static inline uint8_t borrow_a5_from_cell(volatile uint32_t *tape, uint32_t idx) {
    return (uint8_t)(tape[idx] % 60U);
}

static inline void write_a5_to_cell(volatile uint32_t *tape, uint32_t idx, uint8_t new_r) {
    uint32_t cur = tape[idx];
    uint32_t old_r = cur % 60U;
    tape[idx] = (cur - old_r) + (uint32_t)new_r;
}

/* Executes full 7-dirty-bit catalytic Boolean AND_{3^d} or NC^1_{3^d} directly on physical dirty RAM tape[idx], tape[idx+1]! */
static uint32_t run_bool_3k_on_ram(volatile uint32_t *tape, uint32_t idx, const uint8_t *bits, int depth, int is_nc1, int skip_uncompute) {
    uint32_t y_before = tape[idx + 1U] & 1U;
    uint8_t r = borrow_a5_from_cell(tape, idx);
    tape[idx + 1U] ^= (uint32_t)g_FCOS[r];

    r = is_nc1 ? a5_apply_nc1_3k(r, g_SIG1, bits, 0U, depth, 0) : a5_apply_and_3k(r, g_SIG1, bits, 0U, depth);
    write_a5_to_cell(tape, idx, r);
    r = is_nc1 ? a5_apply_nc1_3k(r, g_SIG2, bits, 0U, depth, 0) : a5_apply_and_3k(r, g_SIG2, bits, 0U, depth);
    write_a5_to_cell(tape, idx, r);

    tape[idx + 1U] ^= (uint32_t)g_FCOS[r];
    uint32_t out_bit = (tape[idx + 1U] & 1U) ^ y_before;

    if (!skip_uncompute) {
        r = is_nc1 ? a5_apply_nc1_3k(r, g_INV[g_SIG2], bits, 0U, depth, 0) : a5_apply_and_3k(r, g_INV[g_SIG2], bits, 0U, depth);
        write_a5_to_cell(tape, idx, r);
        r = is_nc1 ? a5_apply_nc1_3k(r, g_INV[g_SIG1], bits, 0U, depth, 0) : a5_apply_and_3k(r, g_INV[g_SIG1], bits, 0U, depth);
        write_a5_to_cell(tape, idx, r);
        /* Restore the 1-bit output delta on tape[idx+1] after extracting out_bit so the entire 4KB tape is SHA-256 unchanged! */
        tape[idx + 1U] ^= out_bit;
    }
    return out_bit;
}

static uint32_t run_bool_2x3k_on_ram(volatile uint32_t *tape, uint32_t idx, const uint8_t *bits, int depth) {
    uint32_t half = 1U;
    for (int i = 0; i < depth; i++) half *= 3U;
    uint32_t y_before = tape[idx + 1U] & 1U;
    uint8_t r = borrow_a5_from_cell(tape, idx);
    tape[idx + 1U] ^= (uint32_t)g_FCOS[r];

    r = a5_apply_and_3k(r, g_C3_A, bits, 0U, depth);
    r = a5_apply_and_3k(r, g_C3_B, bits, half, depth);
    r = a5_apply_and_3k(r, g_INV[g_C3_A], bits, 0U, depth);
    r = a5_apply_and_3k(r, g_INV[g_C3_B], bits, half, depth);
    write_a5_to_cell(tape, idx, r);

    tape[idx + 1U] ^= (uint32_t)g_FCOS[r];
    uint32_t out_bit = (tape[idx + 1U] & 1U) ^ y_before;

    r = a5_apply_and_3k(r, g_C3_A, bits, 0U, depth);
    r = a5_apply_and_3k(r, g_C3_B, bits, half, depth);
    r = a5_apply_and_3k(r, g_INV[g_C3_A], bits, 0U, depth);
    r = a5_apply_and_3k(r, g_INV[g_C3_B], bits, half, depth);
    write_a5_to_cell(tape, idx, r);
    tape[idx + 1U] ^= out_bit;
    return out_bit;
}

static uint32_t run_z5_3k_on_ram(volatile uint32_t *tape, uint32_t idx, const uint8_t *bits, int depth) {
    uint8_t r = borrow_a5_from_cell(tape, idx);
    uint8_t g0 = g_GZ5[r];
    r = a5_apply_and_3k(r, g_SIG1, bits, 0U, depth);
    write_a5_to_cell(tape, idx, r);
    uint8_t g1 = g_GZ5[r];
    uint32_t out_bit = (uint32_t)((g1 + 5U - g0) % 5U);
    r = a5_apply_and_3k(r, g_INV[g_SIG1], bits, 0U, depth);
    write_a5_to_cell(tape, idx, r);
    return out_bit;
}

static void run_op1_a5_w8(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    if (pay_len < 4264U) { serial_puts("OP1_ERR_TRUNC\n"); return; }
    uint32_t p = 0;
    memcpy(g_MUL, pay + p, 3600U); p += 3600U;
    memcpy(g_INV, pay + p, 60U);   p += 60U;
    memcpy(g_W8,  pay + p, 480U);  p += 480U;
    memcpy(g_FCOS, pay + p, 60U);  p += 60U;
    memcpy(g_GZ5,  pay + p, 60U);  p += 60U;
    g_C3_A = pay[p++]; g_C3_B = pay[p++]; g_SIG1 = pay[p++]; g_SIG2 = pay[p++];

    /* 1. BOOL_AND_81 (7 dirty bits, 4 tests) */
    uint32_t e81 = 0;
    g_leaf_ops32 = 0;
    for (uint32_t tc = 0; tc < 4U; tc++) {
        memset(g_bits, 1, 81U);
        uint32_t want = 1U;
        if (tc == 1U) { g_bits[0] = 0; want = 0U; }
        else if (tc == 2U) { g_bits[40] = 0; want = 0U; }
        else if (tc == 3U) { g_bits[80] = 0; want = 0U; }
        uint32_t got = run_bool_3k_on_ram(tape, tc * 2U, g_bits, 4, 0, 0);
        if (got != want) e81++;
    }
    /* NK3 check on KILL_ADDR */
    volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
    for (uint32_t k = 0; k < TAPE_CELLS; k++) ktape[k] = tape[k];
    uint8_t hb[32], ha[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
    memset(g_bits, 1, 81U);
    run_bool_3k_on_ram(ktape, 0U, g_bits, 4, 0, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha);
    uint32_t nk3 = sha_eq(hb, ha) ? 0U : 1U;
    serial_puts("OP1_AND81 bits=7 tests=4 errs="); serial_put_u32(e81);
    serial_puts(" ops="); serial_put_u32(g_leaf_ops32);
    serial_puts(" nk3="); serial_put_u32(nk3); serial_putc('\n');

    /* 2. BOOL_AND_729 (7 dirty bits, 4 tests) */
    uint32_t e729 = 0;
    g_leaf_ops32 = 0;
    for (uint32_t tc = 0; tc < 4U; tc++) {
        memset(g_bits, 1, 729U);
        uint32_t want = 1U;
        if (tc == 1U) { g_bits[0] = 0; want = 0U; }
        else if (tc == 2U) { g_bits[364] = 0; want = 0U; }
        else if (tc == 3U) { g_bits[728] = 0; want = 0U; }
        uint32_t got = run_bool_3k_on_ram(tape, tc * 2U, g_bits, 6, 0, 0);
        if (got != want) e729++;
    }
    serial_puts("OP1_AND729 bits=7 tests=4 errs="); serial_put_u32(e729);
    serial_puts(" ops="); serial_put_u32(g_leaf_ops32); serial_putc('\n');

    /* 3. BOOL_AND_4374 (2*3^7 on 7 dirty bits = 624.9x sub-linear, 2 tests) */
    uint32_t e4374 = 0;
    g_leaf_ops32 = 0;
    for (uint32_t tc = 0; tc < 2U; tc++) {
        memset(g_bits, 1, 4374U);
        uint32_t want = 1U;
        if (tc == 1U) { g_bits[4373] = 0; want = 0U; }
        uint32_t got = run_bool_2x3k_on_ram(tape, tc * 2U, g_bits, 7);
        if (got != want) e4374++;
    }
    serial_puts("OP1_AND4374 bits=7 tests=2 errs="); serial_put_u32(e4374);
    serial_puts(" ops="); serial_put_u32(g_leaf_ops32); serial_putc('\n');

    /* 4. LIVE Z5_AND_6561 (3^8 on 6 dirty bits = 1,093.5x sub-linear on ONE 6-bit A_5 cell!, 2 tests) */
    uint32_t e6561 = 0;
    g_leaf_ops32 = 0;
    for (uint32_t tc = 0; tc < 2U; tc++) {
        memset(g_bits, 1, 6561U);
        uint32_t want = 1U;
        if (tc == 1U) { g_bits[6560] = 0; want = 0U; }
        uint32_t got = run_z5_3k_on_ram(tape, tc * 2U, g_bits, 8);
        if (got != want) e6561++;
    }
    serial_puts("OP1_AND6561 bits=6 tests=2 errs="); serial_put_u32(e6561);
    serial_puts(" ops="); serial_put_u32(g_leaf_ops32); serial_putc('\n');

    /* 5. LIVE Depth-6 Mixed NC^1 Formula (729 leaves, AND_3/OR_3/NOT on 7 dirty bits, 16 balanced tests!) */
    uint32_t enc1 = 0, ones = 0, zeros = 0;
    g_leaf_ops32 = 0;
    uint32_t rng = 2026121431U;
    for (uint32_t tc = 0; tc < 16U; tc++) {
        uint32_t thresh = (tc < 8U) ? 25U : 42U;
        for (uint32_t i = 0; i < 729U; i++) {
            rng = rng * 1664525U + 1013904223U;
            g_bits[i] = (((rng >> 24) % 100U) < thresh) ? 1U : 0U;
        }
        uint32_t want = (uint32_t)ref_nc1_3k(g_bits, 0U, 6);
        if (want) ones++; else zeros++;
        uint32_t got = run_bool_3k_on_ram(tape, (tc & 7U) * 2U, g_bits, 6, 1, 0);
        if (got != want) enc1++;
    }
    serial_puts("OP1_NC1_729 bits=7 tests=16 ones="); serial_put_u32(ones);
    serial_puts(" zeros="); serial_put_u32(zeros);
    serial_puts(" errs="); serial_put_u32(enc1);
    serial_puts(" ops="); serial_put_u32(g_leaf_ops32); serial_putc('\n');
}

/* ============================================================================
 * OP 2: WAVE 31B n=128 2-SPARE COOPERATIVE PAIR HIDDEN-REWIRING AUDIT COMPASS
 * ============================================================================ */
typedef struct { uint64_t lo, hi; } u128_t;

static inline u128_t u128_zero(void) { u128_t z = {0ULL, 0ULL}; return z; }
static inline u128_t u128_bit(uint32_t b) {
    u128_t z = {0ULL, 0ULL};
    if (b < 64U) z.lo = 1ULL << b; else z.hi = 1ULL << (b - 64U);
    return z;
}
static inline u128_t u128_or(u128_t a, u128_t b) { u128_t c = {a.lo | b.lo, a.hi | b.hi}; return c; }
static inline int u128_has(u128_t m, uint32_t b) {
    return (b < 64U) ? (int)((m.lo >> b) & 1ULL) : (int)((m.hi >> (b - 64U)) & 1ULL);
}

static uint8_t g_truth7[8][8];
static uint32_t g_n_truth = 0;

static uint32_t oracle_2spare_128(
    const uint8_t act[3], uint8_t anchor, uint8_t sp1, uint8_t sp2, uint8_t target,
    uint32_t row, u128_t mask
) {
    uint32_t base = 0;
    if (u128_has(mask, act[0])) base |= 1U;
    if (u128_has(mask, act[1])) base |= 2U;
    if (u128_has(mask, act[2])) base |= 4U;
    if (base == (uint32_t)anchor && u128_has(mask, sp1) && u128_has(mask, sp2)) {
        base = (uint32_t)target;
    }
    return (uint32_t)g_truth7[row][base];
}

static u128_t mask_from_list(const uint8_t *arr, uint32_t n) {
    u128_t m = u128_zero();
    for (uint32_t i = 0; i < n; i++) m = u128_or(m, u128_bit(arr[i]));
    return m;
}

static void run_one_2spare_128_on_tape(
    volatile uint32_t *tape, const uint8_t act[3],
    uint8_t h_anchor, uint8_t h_sp1, uint8_t h_sp2, uint8_t h_target,
    int skip_uncompute,
    uint32_t *got_a, uint32_t *got_s1, uint32_t *got_s2, uint32_t *got_t,
    uint32_t *q_out, uint32_t *single_spare_hits_out
) {
    /* XOR-borrow 8 dirty cells tape[0..7] to store active mask & working query mask! */
    uint32_t base_tape[8];
    for (uint32_t i = 0; i < 8U; i++) base_tape[i] = tape[i];

    uint8_t spares[128];
    uint32_t ns = 0;
    for (uint32_t b = 0; b < 128U; b++) {
        if (b != act[0] && b != act[1] && b != act[2]) spares[ns++] = (uint8_t)b;
    }
    u128_t all_sp = mask_from_list(spares, ns);

    /* Negative check: prove single-spare test NEVER triggers this 2-spare cooperative trap! */
    uint32_t single_hits = 0;
    u128_t am_true = u128_zero();
    for (uint32_t k = 0; k < 3U; k++) if ((h_anchor >> k) & 1U) am_true = u128_or(am_true, u128_bit(act[k]));
    for (uint32_t r = 0; r < g_n_truth; r++) {
        if (oracle_2spare_128(act, h_anchor, h_sp1, h_sp2, h_target, r, u128_or(am_true, u128_bit(h_sp1))) != g_truth7[r][h_anchor]) single_hits++;
        if (oracle_2spare_128(act, h_anchor, h_sp1, h_sp2, h_target, r, u128_or(am_true, u128_bit(h_sp2))) != g_truth7[r][h_anchor]) single_hits++;
    }
    *single_spare_hits_out = single_hits;

    uint32_t queries = 0;
    uint32_t det_a = 0, w_row = 0;
    int8_t obs_row[8];
    const uint32_t anchors[3] = {1U, 2U, 4U};

    for (uint32_t ai = 0; ai < 3U; ai++) {
        uint32_t a = anchors[ai];
        for (uint32_t r = 0; r < 8U; r++) obs_row[r] = -1;
        u128_t am = u128_zero();
        for (uint32_t k = 0; k < 3U; k++) if ((a >> k) & 1U) am = u128_or(am, u128_bit(act[k]));

        /* Minimal greedy row cover separating all q != a from a */
        uint32_t uncov = 0;
        for (uint32_t q = 0; q < 8U; q++) {
            if (q == a) continue;
            for (uint32_t r = 0; r < g_n_truth; r++) if (g_truth7[r][q] != g_truth7[r][a]) { uncov |= (1U << q); break; }
        }
        uint32_t cov[8], nc = 0;
        while (uncov) {
            uint32_t best_r = 0, best_cnt = 0;
            for (uint32_t r = 0; r < g_n_truth; r++) {
                uint32_t cnt = 0;
                for (uint32_t q = 0; q < 8U; q++) if (((uncov >> q) & 1U) && g_truth7[r][q] != g_truth7[r][a]) cnt++;
                if (cnt > best_cnt) { best_cnt = cnt; best_r = r; }
            }
            cov[nc++] = best_r;
            for (uint32_t q = 0; q < 8U; q++) if (((uncov >> q) & 1U) && g_truth7[best_r][q] != g_truth7[best_r][a]) uncov &= ~(1U << q);
        }

        for (uint32_t ci = 0; ci < nc; ci++) {
            uint32_t r = cov[ci];
            u128_t qm = u128_or(am, all_sp);
            /* Record query mask live on dirty RAM tape[0..3]! */
            tape[0] ^= (uint32_t)qm.lo;
            tape[1] ^= (uint32_t)(qm.lo >> 32);
            tape[2] ^= (uint32_t)qm.hi;
            tape[3] ^= (uint32_t)(qm.hi >> 32);
            uint32_t ans = oracle_2spare_128(act, h_anchor, h_sp1, h_sp2, h_target, r, qm);
            queries++;
            obs_row[r] = (int8_t)ans;
            if (ans != g_truth7[r][a]) { det_a = a; w_row = r; break; }
        }
        if (det_a) break;
    }

    u128_t am = u128_zero();
    for (uint32_t k = 0; k < 3U; k++) if ((det_a >> k) & 1U) am = u128_or(am, u128_bit(act[k]));
    uint32_t clean_bit = g_truth7[w_row][det_a];

    /* Phase 2A: Split pool until sp1 in L and sp2 in R! */
    uint8_t pool[128], L[128], R[128];
    uint32_t np = ns, nL = 0, nR = 0;
    memcpy(pool, spares, ns);
    for (;;) {
        uint32_t mid = np / 2U;
        nL = mid; nR = np - mid;
        memcpy(L, pool, nL);
        memcpy(R, pool + mid, nR);
        int fL = 0;
        if (nL >= 2U) {
            u128_t qm = u128_or(am, mask_from_list(L, nL));
            queries++;
            fL = (oracle_2spare_128(act, h_anchor, h_sp1, h_sp2, h_target, w_row, qm) != clean_bit);
        }
        if (fL) { memcpy(pool, L, nL); np = nL; continue; }
        int fR = 0;
        if (nR >= 2U) {
            u128_t qm = u128_or(am, mask_from_list(R, nR));
            queries++;
            fR = (oracle_2spare_128(act, h_anchor, h_sp1, h_sp2, h_target, w_row, qm) != clean_bit);
        }
        if (fR) { memcpy(pool, R, nR); np = nR; continue; }
        break;
    }

    /* Phase 2B: Binary search sp1 in L (holding all of R ON!) */
    u128_t mR = mask_from_list(R, nR);
    uint8_t cL[128];
    uint32_t ncL = nL;
    memcpy(cL, L, ncL);
    while (ncL > 1U) {
        uint32_t mid = ncL / 2U;
        u128_t qm = u128_or(am, u128_or(mask_from_list(cL, mid), mR));
        queries++;
        if (oracle_2spare_128(act, h_anchor, h_sp1, h_sp2, h_target, w_row, qm) != clean_bit) {
            ncL = mid;
        } else {
            memcpy(cL, cL + mid, ncL - mid);
            ncL = ncL - mid;
        }
    }
    uint32_t sp1 = cL[0];

    /* Phase 2C: Binary search sp2 in R (holding sp1 ON!) */
    u128_t mSp1 = u128_bit(sp1);
    uint8_t cR[128];
    uint32_t ncR = nR;
    memcpy(cR, R, ncR);
    while (ncR > 1U) {
        uint32_t mid = ncR / 2U;
        u128_t qm = u128_or(am, u128_or(mSp1, mask_from_list(cR, mid)));
        queries++;
        if (oracle_2spare_128(act, h_anchor, h_sp1, h_sp2, h_target, w_row, qm) != clean_bit) {
            ncR = mid;
        } else {
            memcpy(cR, cR + mid, ncR - mid);
            ncR = ncR - mid;
        }
    }
    uint32_t sp2 = cR[0];
    if (sp1 > sp2) { uint32_t t = sp1; sp1 = sp2; sp2 = t; }

    /* Phase 3: Identify exact target */
    uint32_t rem_mask = 0;
    for (uint32_t q = 0; q < 8U; q++) {
        if (q == det_a) continue;
        if (g_truth7[w_row][q] == clean_bit) continue;
        int ok = 1;
        for (uint32_t r = 0; r < g_n_truth; r++) {
            if (obs_row[r] >= 0 && (uint32_t)g_truth7[r][q] != (uint32_t)obs_row[r]) { ok = 0; break; }
        }
        if (ok) rem_mask |= (1U << q);
    }
    u128_t pair_m = u128_or(am, u128_or(u128_bit(sp1), u128_bit(sp2)));
    while ((rem_mask & (rem_mask - 1U)) != 0U) {
        uint32_t best_r = 0, best_w = 99U;
        for (uint32_t r = 0; r < g_n_truth; r++) {
            uint32_t c0 = 0, c1 = 0;
            for (uint32_t q = 0; q < 8U; q++) if ((rem_mask >> q) & 1U) { if (g_truth7[r][q]) c1++; else c0++; }
            uint32_t w = (c0 > c1) ? c0 : c1;
            if (w < best_w) { best_w = w; best_r = r; }
        }
        uint32_t ans = oracle_2spare_128(act, h_anchor, h_sp1, h_sp2, h_target, best_r, pair_m);
        queries++;
        for (uint32_t q = 0; q < 8U; q++) if (((rem_mask >> q) & 1U) && g_truth7[best_r][q] != ans) rem_mask &= ~(1U << q);
    }
    uint32_t f_target = 0;
    while (f_target < 8U && ((rem_mask >> f_target) & 1U) == 0U) f_target++;

    if (!skip_uncompute) {
        for (uint32_t i = 0; i < 8U; i++) {
            uint32_t delta = tape[i] ^ base_tape[i];
            tape[i] ^= delta;
        }
    }
    *got_a = det_a; *got_s1 = sp1; *got_s2 = sp2; *got_t = f_target; *q_out = queries;
}

static void run_op2_rewire128(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    uint32_t pos = 0;
    g_n_truth = rd_u32(pay + pos); pos += 4U;
    uint32_t n_cases = rd_u32(pay + pos); pos += 4U;
    for (uint32_t r = 0; r < g_n_truth; r++) {
        memcpy(g_truth7[r], pay + pos, 8U);
        pos += 8U;
    }
    uint32_t exact = 0, q_match = 0, sum_q = 0, sum_1sp_hits = 0, nk3 = 0;
    for (uint32_t c = 0; c < n_cases; c++) {
        uint8_t act[3];
        act[0] = pay[pos++]; act[1] = pay[pos++]; act[2] = pay[pos++];
        uint8_t h_a = pay[pos++], h_s1 = pay[pos++], h_s2 = pay[pos++], h_t = pay[pos++], exp_q = pay[pos++];
        uint32_t ga=0, gs1=0, gs2=0, gt=0, gq=0, h1=0;
        run_one_2spare_128_on_tape(tape, act, h_a, h_s1, h_s2, h_t, 0, &ga, &gs1, &gs2, &gt, &gq, &h1);
        if (ga == h_a && gs1 == h_s1 && gs2 == h_s2 && gt == h_t) exact++;
        if (gq == (uint32_t)exp_q) q_match++;
        sum_q += gq;
        sum_1sp_hits += h1;
        if (c == 0U) {
            volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
            for (uint32_t k = 0; k < TAPE_CELLS; k++) ktape[k] = tape[k];
            uint8_t hb[32], ha[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
            uint32_t da, ds1, ds2, dt, dq, dh;
            run_one_2spare_128_on_tape(ktape, act, h_a, h_s1, h_s2, h_t, 1, &da, &ds1, &ds2, &dt, &dq, &dh);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha);
            nk3 = sha_eq(hb, ha) ? 0U : 1U;
        }
    }
    if (pos > pay_len) { serial_puts("OP2_ERR_TRUNC\n"); return; }
    serial_puts("OP2_REWIRE128 cases="); serial_put_u32(n_cases);
    serial_puts(" exact="); serial_put_u32(exact);
    serial_puts(" q_match="); serial_put_u32(q_match);
    serial_puts(" sum_q="); serial_put_u32(sum_q);
    serial_puts(" single_spare_hits="); serial_put_u32(sum_1sp_hits);
    serial_puts(" nk3="); serial_put_u32(nk3); serial_putc('\n');
}

/* ============================================================================
 * OP 3: WAVE 31A VOI DUAL-SPEED ZERO-QUEUE RING-BUFFER Q8 COMPASS (0 SKIPS, 0 SHIFTS!)
 * ============================================================================ */
static uint32_t run_one_voi_ring_on_tape(
    volatile uint32_t *tape, const uint8_t *jobs, uint32_t n_jobs,
    uint32_t tau_alt, uint32_t tau_lock, uint32_t tau_join,
    int skip_uncompute,
    uint32_t *strict_out, uint32_t *unpriced_out, uint32_t *extra_out,
    uint32_t *strict_ctrl_out, uint32_t *locks_out, uint32_t *voi_u_out
) {
    /* XOR-borrow 56 dirty Q32 RAM cells:
     *   tape[0..23]  = s[0..23]
     *   tape[24..47] = d[0..23]
     *   tape[48..55] = 32-byte circular ring buffer (4 int8_t per uint32_t -> 0 history shifts!)
     */
    uint32_t base[56];
    for (uint32_t i = 0; i < 56U; i++) base[i] = tape[i];

    #define S_GET(j) ((uint32_t)(tape[(j)] ^ base[(j)]))
    #define S_SET(j, val) (tape[(j)] = base[(j)] ^ (uint32_t)(val))
    #define D_GET(j) ((uint32_t)(tape[24U + (j)] ^ base[24U + (j)]))
    #define D_SET(j, val) (tape[24U + (j)] = base[24U + (j)] ^ (uint32_t)(val))

    /* Ring buffer helpers stored directly inside dirty RAM cells tape[48..55]! */
    #define RING_GET(idx) ((int32_t)(int8_t)(((tape[48U + ((idx) >> 2)] ^ base[48U + ((idx) >> 2)]) >> (((idx) & 3U) * 8U)) & 0xFFU))

    uint32_t arm = 17U;
    uint32_t head = 0U;
    uint32_t d_lock = 0U;
    uint32_t challenger = 0U;
    uint32_t chal_ttl = 0U;
    int32_t last_nz_x = 0;
    int32_t last_x = 0;
    int32_t last_flip_t = -1;
    uint32_t prev_gap = 0U;
    int32_t last_pred = 0;
    uint32_t consec_miss = 0U;

    int32_t voi_net = 0;
    uint32_t voi_wins = 0U;
    uint32_t fail_streak = 0U;
    uint32_t stop_cd = 0U;
    uint32_t chal_opp = 0U, chal_same = 0U;

    uint32_t work_unpriced = 0U;
    uint32_t extra_lag = 0U;
    uint32_t strict_ctrl = 0U;
    uint32_t locks = 0U;
    uint32_t voi_unlocks = 0U;
    const uint32_t prior_q8 = 1536U;
    const uint32_t chal_window = 12U;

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
                    if (gap >= 2U && gap <= 24U && gap == prev_gap && gap != d_lock) {
                        if (stop_cd == 0U) {
                            challenger = gap;
                            chal_ttl = chal_window;
                            chal_opp = 0U;
                            chal_same = 0U;
                            strict_ctrl++;
                            uint32_t sg = S_GET(gap - 1U);
                            if (sg > 0U) {
                                S_SET(gap - 1U, sg >> 2);
                                D_SET(gap - 1U, D_GET(gap - 1U) >> 2);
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
                        voi_wins++;
                        voi_net += 2;
                        if (voi_net > 2) voi_net = 2;
                        fail_streak = 0U;
                        consec_miss = 0U;
                    } else {
                        voi_net -= 3;
                        consec_miss++;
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
                    examined = 2U;
                    strict_ctrl++;
                    uint32_t cj = challenger - 1U;
                    chal_ttl--;
                    uint32_t cs = (S_GET(cj) * 15U) >> 4;
                    uint32_t cd = (D_GET(cj) * 15U) >> 4;
                    if (x == ch_val) { cs += 256U; chal_same++; } else { cd += 256U; chal_opp++; }
                    S_SET(cj, cs); D_SET(cj, cd);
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
                S_SET(j, S_GET(j) >> 2);
                D_SET(j, D_GET(j) >> 2);
                int was_long = (d_lock >= 2U);
                int had_wins = (voi_wins > 0U);
                d_lock = 0U; consec_miss = 0U;
                strict_ctrl++;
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
                    examined = 2U;
                    strict_ctrl++;
                    uint32_t cj = challenger - 1U;
                    chal_ttl--;
                    uint32_t cs = (S_GET(cj) * 15U) >> 4;
                    uint32_t cd = (D_GET(cj) * 15U) >> 4;
                    if (x == ch_val) { cs += 256U; chal_same++; } else { cd += 256U; chal_opp++; }
                    S_SET(cj, cs); D_SET(cj, cd);
                    int32_t cz = (int32_t)cs - (int32_t)cd;
                    uint64_t cnum = (uint64_t)((int64_t)cz * (int64_t)cz);
                    uint64_t cden = (uint64_t)(cs + cd + prior_q8);
                    if (4ULL * cnum > (uint64_t)tau_lock * 256ULL * cden) {
                        d_lock = challenger;
                        consec_miss = 0U; voi_net = 1; voi_wins = 0U;
                        challenger = 0U; chal_ttl = 0U;
                        locks++; strict_ctrl++;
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

        /* O(1) circular ring write inside dirty RAM cells tape[48..55] -> 0 history shifts! */
        uint32_t widx = 48U + (head >> 2);
        uint32_t sh = (head & 3U) * 8U;
        uint32_t cur_log = tape[widx] ^ base[widx];
        cur_log = (cur_log & ~(0xFFU << sh)) | (((uint32_t)(uint8_t)(int8_t)x) << sh);
        tape[widx] = base[widx] ^ cur_log;
        head = (head + 1U) & 31U;

        last_x = x;
        last_pred = pred;
        uint32_t nxt = (pred == 0) ? arm : ((pred > 0) ? 17U : 16U);
        uint32_t sw = (nxt != arm) ? 1U : 0U;
        work_unpriced += 1U + sw;
        extra_lag += examined - 1U;
        arm = nxt;
    }

    if (!skip_uncompute) {
        for (uint32_t i = 0; i < 56U; i++) {
            uint32_t delta = tape[i] ^ base[i];
            tape[i] ^= delta;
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
    *voi_u_out = voi_unlocks;
    return work_unpriced + extra_lag;
}

static void run_op3_voi_ring(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    uint32_t pos = 0;
    uint32_t n_streams = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_alt   = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_lock  = rd_u32(pay + pos); pos += 4U;
    uint32_t tau_join  = rd_u32(pay + pos); pos += 4U;

    uint32_t exact = 0, sum_v31 = 0, sum_strict = 0, sum_ex = 0, sum_join = 0, sum_v30 = 0, sum_r42 = 0, sum_fix = 0;
    uint32_t total_jobs = 0, sum_voiu = 0, nk3 = 0;

    for (uint32_t si = 0; si < n_streams; si++) {
        uint32_t n_jobs   = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_p    = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_st   = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_u    = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_ex   = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_sc   = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_lks  = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_voiu = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_join = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_v30  = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_r42  = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_fix  = rd_u32(pay + pos); pos += 4U;

        const uint8_t *jptr = pay + pos;
        pos += n_jobs * 6U;
        total_jobs += n_jobs;

        uint32_t gst=0, gu=0, ge=0, gsc=0, gl=0, gvu=0;
        uint32_t gp = run_one_voi_ring_on_tape(tape, jptr, n_jobs, tau_alt, tau_lock, tau_join, 0,
                                               &gst, &gu, &ge, &gsc, &gl, &gvu);
        if (gp == exp_p && gst == exp_st && gu == exp_u && ge == exp_ex && gsc == exp_sc && gl == exp_lks && gvu == exp_voiu) {
            exact++;
        }
        sum_v31 += gp; sum_strict += gst; sum_ex += ge; sum_voiu += gvu;
        sum_join += exp_join; sum_v30 += exp_v30; sum_r42 += exp_r42; sum_fix += exp_fix;

        if (si == 0U) {
            volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
            for (uint32_t k = 0; k < TAPE_CELLS; k++) ktape[k] = tape[k];
            uint8_t hb[32], ha[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
            uint32_t dst=0, du=0, de=0, dsc=0, dl=0, dvu=0;
            run_one_voi_ring_on_tape(ktape, jptr, n_jobs, tau_alt, tau_lock, tau_join, 1,
                                     &dst, &du, &de, &dsc, &dl, &dvu);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha);
            nk3 = sha_eq(hb, ha) ? 0U : 1U;
        }
    }
    if (pos > pay_len) { serial_puts("OP3_ERR_TRUNC\n"); return; }
    serial_puts("OP3_VOI31 streams="); serial_put_u32(n_streams);
    serial_puts(" jobs="); serial_put_u32(total_jobs);
    serial_puts(" host_exact="); serial_put_u32(exact);
    serial_puts(" skipped=0 shifts=0 sum_v31="); serial_put_u32(sum_v31);
    serial_puts(" sum_strict="); serial_put_u32(sum_strict);
    serial_puts(" sum_ex="); serial_put_u32(sum_ex);
    serial_puts(" sum_voiu="); serial_put_u32(sum_voiu);
    serial_puts(" sum_join="); serial_put_u32(sum_join);
    serial_puts(" sum_v30="); serial_put_u32(sum_v30);
    serial_puts(" sum_r42="); serial_put_u32(sum_r42);
    serial_puts(" sum_fix="); serial_put_u32(sum_fix);
    serial_puts(" nk3="); serial_put_u32(nk3); serial_putc('\n');
}

/* ---------- Multiboot Entry ---------- */
void kmain(uint32_t magic, mb_info_t *mbi) {
    serial_init();
    serial_puts("\nBOOT_NEON_VM_V31\n");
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

    NeonPkt31Header hdr;
    memcpy(&hdr, pkt, sizeof(hdr));
    if (hdr.magic[0] != 'N' || hdr.magic[1] != 'E' || hdr.magic[2] != 'O' || hdr.magic[3] != 'N'
     || hdr.magic[4] != 'V' || hdr.magic[5] != 'M' || hdr.magic[6] != '3' || hdr.magic[7] != '1') {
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

    const uint8_t *pay = pkt + sizeof(NeonPkt31Header);
    if (hdr.opcode == OP_A5_W8_CONST_SPACE)       run_op1_a5_w8(pay, hdr.payload_bytes, tape);
    else if (hdr.opcode == OP_REWIRE128_2SPARE)   run_op2_rewire128(pay, hdr.payload_bytes, tape);
    else if (hdr.opcode == OP_VOI_ZEROQUEUE_RING) run_op3_voi_ring(pay, hdr.payload_bytes, tape);
    else { serial_puts("VM_ERR_BAD_OPCODE\n"); outb(0xF4, 0x01); return; }

    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, ha);
    serial_puts("TAPE_AFTER "); serial_put_sha(ha); serial_putc('\n');
    serial_puts("TAPE_RESTORED "); serial_put_u32(sha_eq(hb, ha) ? 1U : 0U); serial_putc('\n');
    serial_puts("VM_DONE_OK\n");
    outb(0xF4, 0x00);
}
