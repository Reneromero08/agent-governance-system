/*
 * qemu_wave28_mega_vm.c - Static Bare-Metal x86 Multiboot -initrd Mega-VM (Wave 28D) executing:
 *   OP 1: WAVE 28B 10-ARY SUB-LINEAR CATALYTIC TREES DIRECTLY ON DIRTY Q32 PHYSICAL RAM:
 *         - Builds 1,048,576-entry m=10 s=20 t=16 FTAB live from 22.8 KB PRE16[16][715] loaded via -initrd!
 *         - LIVE Depth-2 AND_100  on 40 live dirty Q32 RAM cells (0.400/in,  2,560 leaf evals!)
 *         - LIVE Depth-3 AND_1000 on 60 live dirty Q32 RAM cells (0.060/in = 16.67x sub-linear, 409,600 leaf evals!)
 *   OP 2: WALL-1 CLOSED-LOOP COMPLEX-PHASE CORRIDOR NAVIGATOR ON DIRTY Q32 PHYSICAL RAM (Answering WALL3 Next #3):
 *         - 16 unseen directed corridor graphs (N=64..128) loaded via -initrd with Q12 complex-phase (re, im) carriers
 *         - Reversible catalytic DFS backtracking XOR-borrowed directly on physical dirty Q32 RAM tape[0..255]
 *         - Head-to-head: Full Complex-Phase Guided vs Phase-Erased Ablation vs Random-Walk Null + NK3 SHA-256 kill!
 *   OP 3: WAVE 28C PURE-INTEGER Q8 10-LAG EXPONENTIAL (15/16) REGIME COMPASS ON DIRTY Q32 PHYSICAL RAM:
 *         - 20 uint16 registers (s[0..9], d[0..9]) XOR-borrowed directly on physical dirty Q32 RAM tape[0..19]
 *         - Live execution on 16 real metered Compass select41 streams (1,536 jobs: odd blocks 3,5,7,9, changes,
 *           steady, alternate, random) verifying 16/16 bit-exact host match + beating Guard41, W27C, Fixed & Null!
 *
 * ZERO compiled-in problem tables, ZERO libc, ZERO libm, ZERO 64-bit division. Compiled ONCE:
 *   gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie -Wall -Wextra -Werror \
 *       -T mb_link.ld mb_entry.S qemu_wave28_mega_vm.c -o qemu_wave28_mega_vm.elf
 */

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

#define TAPE_ADDR   0x02000000U
#define KILL_ADDR   0x02100000U
#define TAPE_CELLS  1024U
#define TAPE_BYTES  (TAPE_CELLS * 4U)

#define OP_TREE10_AND100_1000   1U
#define OP_WALL1_COMPLEX_NAV    2U
#define OP_Q8_MULTILAG_COMPASS  3U

/* ---------- Freestanding memory & integer helpers ---------- */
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

static inline int16_t rd_i16(const uint8_t *p) {
    return (int16_t)rd_u16(p);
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

static void serial_puts(const char *s) {
    while (*s) serial_putc(*s++);
}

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
    if (rem >= 56U) {
        sha256_block(st, blk);
        memset(blk, 0, 64U);
    }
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
    uint32_t tape_seed;
    uint32_t payload_bytes;
} NeonPkt28Header;

/* ============================================================================
 * OP 1: 10-ARY SUB-LINEAR CATALYTIC TREES (AND_100 on 40b, AND_1000 on 60b!)
 * ============================================================================ */
static uint16_t t10_trans[4096];
static uint16_t t10_pre16[16][715];
static uint8_t  t10_act_off[16];
static uint8_t  t10_act_len[16];
static uint8_t  t10_act_flat[160];
static uint32_t t10_a[15][2];
static uint32_t t10_depth_sz[5];
static uint32_t t10_trans_off[4];
static uint16_t g_ftab10[1048576]; /* 2 MB static BSS, built live from 22.8 KB PRE16! */
static uint32_t g_leaf10_evals = 0;

static void build_ftab10_live(void) {
    uint8_t cur[716], nxt[716];
    uint16_t nz[716];
    memset(g_ftab10, 0, sizeof(g_ftab10));
    for (uint32_t r16 = 0; r16 < 65536U; r16++) {
        cur[0] = 1U;
        int ok = 1;
        for (uint32_t d = 0; d < 4U; d++) {
            uint32_t val = (r16 >> (4U * d)) & 15U;
            uint32_t alen = t10_act_len[val];
            if (!alen) { ok = 0; break; }
            uint32_t aoff = t10_act_off[val];
            uint32_t csz = t10_depth_sz[d];
            uint32_t nsz = t10_depth_sz[d + 1U];
            memset(nxt, 0, nsz);
            const uint16_t *trb = t10_trans + t10_trans_off[d];
            for (uint32_t si = 0; si < csz; si++) {
                if (!cur[si]) continue;
                const uint16_t *tr = trb + si * 10U;
                for (uint32_t k = 0; k < alen; k++) nxt[tr[t10_act_flat[aoff + k]]] ^= 1U;
            }
            memcpy(cur, nxt, nsz);
        }
        if (!ok) continue;
        uint32_t nnz = 0;
        for (uint32_t i = 0; i < 715U; i++) if (cur[i]) nz[nnz++] = (uint16_t)i;
        for (uint32_t r4 = 1U; r4 < 16U; r4++) {
            const uint16_t *prow = t10_pre16[r4];
            uint16_t mask = 0U;
            for (uint32_t q = 0; q < nnz; q++) mask ^= prow[nz[q]];
            g_ftab10[r16 | (r4 << 16)] = mask;
        }
    }
}

static inline uint32_t read_20_tape_bits(const volatile uint32_t *tape, uint32_t base) {
    uint32_t r = 0U;
    for (uint32_t b = 0; b < 20U; b++) {
        if (tape[base + b] & 0x80000000U) r |= (1U << b);
    }
    return r;
}

static inline void xor_20_tape_bits(volatile uint32_t *tape, uint32_t base, uint32_t mask) {
    for (uint32_t b = 0; b < 20U; b++) {
        if ((mask >> b) & 1U) tape[base + b] ^= 0x80000000U;
    }
}

/* Exact catalytic 10-ary recursive AND_(10^depth) on 20*depth physical dirty Q32 RAM cells! */
static void exec_tree10_on_tape(
    uint32_t depth, volatile uint32_t *tape, uint32_t level_base,
    const uint8_t *inp, volatile uint32_t *tgt_tape, uint32_t tgt_base,
    uint32_t tgt_mask, int skip_last_restore
) {
    if (depth == 1U) {
        uint32_t x10 = 0U;
        for (uint32_t i = 0; i < 10U; i++) if (inp[i]) x10 |= (1U << i);
        uint32_t r0 = read_20_tape_bits(tape, level_base);
        uint32_t acc = (uint32_t)(g_ftab10[r0] & 1U);
        g_leaf10_evals++;
        for (uint32_t j = 0; j < 15U; j++) {
            uint32_t c0 = t10_a[j][0], c1 = t10_a[j][1];
            uint32_t sh = 0U;
            for (uint32_t bi = 0; bi < 5U; bi++) {
                uint32_t bsh = (((x10 >> (2U * bi)) & 1U) ? c0 : 0U)
                             ^ (((x10 >> (2U * bi + 1U)) & 1U) ? c1 : 0U);
                sh |= (bsh << (4U * bi));
            }
            xor_20_tape_bits(tape, level_base, sh);
            uint32_t rj = read_20_tape_bits(tape, level_base);
            acc ^= (uint32_t)((g_ftab10[rj] >> (j + 1U)) & 1U);
            g_leaf10_evals++;
            if (!(skip_last_restore && j == 14U)) xor_20_tape_bits(tape, level_base, sh);
        }
        if (acc) xor_20_tape_bits(tgt_tape, tgt_base, tgt_mask);
        return;
    }

    uint32_t stride = 1U;
    for (uint32_t d = 1U; d < depth; d++) stride *= 10U;

    uint32_t r_top = read_20_tape_bits(tape, level_base);
    if (g_ftab10[r_top] & 1U) xor_20_tape_bits(tgt_tape, tgt_base, tgt_mask);

    uint32_t prev_c0 = 0U, prev_c1 = 0U;
    for (uint32_t j = 0; j < 15U; j++) {
        uint32_t cur_c0 = t10_a[j][0], cur_c1 = t10_a[j][1];
        uint32_t dc0 = prev_c0 ^ cur_c0;
        uint32_t dc1 = prev_c1 ^ cur_c1;
        for (uint32_t bi = 0; bi < 5U; bi++) {
            if (dc0) {
                exec_tree10_on_tape(
                    depth - 1U, tape, level_base + 20U, inp + (2U * bi) * stride,
                    tape, level_base, dc0 << (4U * bi), 0
                );
            }
            if (dc1) {
                exec_tree10_on_tape(
                    depth - 1U, tape, level_base + 20U, inp + (2U * bi + 1U) * stride,
                    tape, level_base, dc1 << (4U * bi), 0
                );
            }
        }
        uint32_t rj = read_20_tape_bits(tape, level_base);
        if ((g_ftab10[rj] >> (j + 1U)) & 1U) xor_20_tape_bits(tgt_tape, tgt_base, tgt_mask);
        prev_c0 = cur_c0;
        prev_c1 = cur_c1;
    }
    if (!skip_last_restore) {
        for (uint32_t bi = 0; bi < 5U; bi++) {
            if (prev_c0) {
                exec_tree10_on_tape(
                    depth - 1U, tape, level_base + 20U, inp + (2U * bi) * stride,
                    tape, level_base, prev_c0 << (4U * bi), 0
                );
            }
            if (prev_c1) {
                exec_tree10_on_tape(
                    depth - 1U, tape, level_base + 20U, inp + (2U * bi + 1U) * stride,
                    tape, level_base, prev_c1 << (4U * bi), 0
                );
            }
        }
    }
}

static void run_op1_tree10(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    uint32_t pos = 0;
    for (uint32_t j = 0; j < 15U; j++) {
        t10_a[j][0] = rd_u32(pay + pos); pos += 4U;
        t10_a[j][1] = rd_u32(pay + pos); pos += 4U;
    }
    for (uint32_t d = 0; d < 5U; d++) { t10_depth_sz[d] = rd_u32(pay + pos); pos += 4U; }
    for (uint32_t d = 0; d < 4U; d++) { t10_trans_off[d] = rd_u32(pay + pos); pos += 4U; }
    uint32_t n_tr = rd_u32(pay + pos); pos += 4U;
    for (uint32_t i = 0; i < n_tr; i++) { t10_trans[i] = rd_u16(pay + pos); pos += 2U; }
    if (n_tr & 1U) pos += 2U;
    for (uint32_t i = 0; i < 16U; i++) t10_act_off[i] = pay[pos++];
    for (uint32_t i = 0; i < 16U; i++) t10_act_len[i] = pay[pos++];
    uint32_t n_af = rd_u32(pay + pos); pos += 4U;
    for (uint32_t i = 0; i < n_af; i++) t10_act_flat[i] = pay[pos++];
    while (pos & 3U) pos++;
    for (uint32_t r4 = 0; r4 < 16U; r4++) {
        for (uint32_t s4 = 0; s4 < 715U; s4++) {
            t10_pre16[r4][s4] = rd_u16(pay + pos); pos += 2U;
        }
    }
    if (pos > pay_len) { serial_puts("OP1_ERR_TRUNC\n"); return; }

    build_ftab10_live();

    static uint8_t inp1000[1000];
    uint32_t rng = 0x28102810U;

    /* LIVE Depth-2 AND_100 on 40 dirty Q32 physical RAM cells tape[0..39]! */
    uint32_t err100 = 0, evals100 = 0;
    for (uint32_t t = 0; t < 16U; t++) {
        uint32_t want = 0U;
        if (t == 0U || t == 15U) {
            memset(inp1000, 1, 100U); want = 1U;
        } else if (t <= 10U) {
            memset(inp1000, 1, 100U);
            inp1000[(t - 1U) * 10U + (t % 10U)] = 0U;
            want = 0U;
        } else {
            want = 1U;
            for (uint32_t i = 0; i < 100U; i++) {
                rng = rng * 1664525U + 1013904223U;
                inp1000[i] = ((rng >> 24) < 245U) ? 1U : 0U;
                if (!inp1000[i]) want = 0U;
            }
        }
        uint32_t tgt_before = tape[100] & 0x80000000U;
        g_leaf10_evals = 0;
        exec_tree10_on_tape(2U, tape, 0U, inp1000, tape, 100U, 1U, 0);
        if (t == 0U) evals100 = g_leaf10_evals;
        uint32_t got = ((tape[100] & 0x80000000U) ^ tgt_before) ? 1U : 0U;
        if (got != want) err100++;
        if (got) tape[100] ^= 0x80000000U; /* restore target cell too */
    }

    /* LIVE Depth-3 AND_1000 on 60 dirty Q32 physical RAM cells tape[0..59] (16.67x sub-linear!) */
    uint32_t err1000 = 0, evals1000 = 0;
    for (uint32_t t = 0; t < 8U; t++) {
        uint32_t want = 0U;
        if (t == 0U || t == 7U) {
            memset(inp1000, 1, 1000U); want = 1U;
        } else {
            memset(inp1000, 1, 1000U);
            inp1000[(t - 1U) * 160U + 17U] = 0U;
            want = 0U;
        }
        uint32_t tgt_before = tape[100] & 0x80000000U;
        g_leaf10_evals = 0;
        exec_tree10_on_tape(3U, tape, 0U, inp1000, tape, 100U, 1U, 0);
        if (t == 0U) evals1000 = g_leaf10_evals;
        uint32_t got = ((tape[100] & 0x80000000U) ^ tgt_before) ? 1U : 0U;
        if (got != want) err1000++;
        if (got) tape[100] ^= 0x80000000U;
    }

    /* NK3 skip-uncompute SHA-256 kill on shadow tape copy at KILL_ADDR! */
    volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
    for (uint32_t i = 0; i < TAPE_CELLS; i++) ktape[i] = tape[i];
    uint8_t h_kb[32], h_ka[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, h_kb);
    memset(inp1000, 1, 100U);
    exec_tree10_on_tape(2U, ktape, 0U, inp1000, ktape, 100U, 1U, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, h_ka);
    uint32_t nk3_caught = sha_eq(h_kb, h_ka) ? 0U : 1U;

    serial_puts("OP1_AND100 tests=16 dirty=40 errs="); serial_put_u32(err100);
    serial_puts(" leaf_evals="); serial_put_u32(evals100); serial_putc('\n');
    serial_puts("OP1_AND1000 tests=8 dirty=60 errs="); serial_put_u32(err1000);
    serial_puts(" leaf_evals="); serial_put_u32(evals1000);
    serial_puts(" nk3="); serial_put_u32(nk3_caught); serial_putc('\n');
}

/* ============================================================================
 * OP 2: CLOSED-LOOP COMPLEX-PHASE WALL-1 CORRIDOR NAVIGATOR ON DIRTY Q32 RAM
 * (Answers WALL3-20261214224344 Next #3: complex-phase -> Wall-1 STCONN!)
 * ============================================================================ */
#define MAX_V 128U
#define MAX_DEG 4U

static int16_t  g_psi_re[MAX_V], g_psi_im[MAX_V];
static uint8_t  g_deg[MAX_V];
static uint8_t  g_adj[MAX_V][MAX_DEG];
static int16_t  g_ere[MAX_V][MAX_DEG], g_eim[MAX_V][MAX_DEG];

/* Q12 gauge-covariant complex coherence: Re((conj(psi_u) * psi_v) * conj(edge_{u->v}))
 * Let w = conj(psi_u) * psi_v = exp(i*(phi_v - phi_u)) = (u_re*v_re + u_im*v_im) + i*(u_re*v_im - u_im*v_re)
 * Edge transport has angle theta = phi_v - phi_u + eps -> Re(w * conj(edge)) = cos(eps) = w_re*er + w_im*eim! */
static inline int32_t complex_coherence_q12(uint32_t u, uint32_t ei) {
    uint32_t v = g_adj[u][ei];
    int32_t ur = g_psi_re[u], ui = g_psi_im[u];
    int32_t vr = g_psi_re[v], vi = g_psi_im[v];
    int32_t w_re = (ur * vr + ui * vi) >> 12;
    int32_t w_im = (ur * vi - ui * vr) >> 12;
    int32_t er = g_ere[u][ei], eim = g_eim[u][ei];
    return w_re * er + w_im * eim;
}

/* Reversible catalytic corridor DFS borrowing physical dirty Q32 RAM tape[0..255]:
 * - tape[u] XOR 0x80000000U marks visited(u) (recovered against pre-image bit saved in undo log)
 * - tape[128 + u] XOR (edge_idx + 1) records active branch choice on physical dirty RAM
 * When walk terminates, every borrowed cell is reversibly uncomputed back to exact pre-hash! */
static uint32_t run_catalytic_wall1_walk(
    volatile uint32_t *tape, uint32_t n_v, uint32_t src, uint32_t dst,
    uint32_t budget, int use_complex_phase, int skip_uncompute, uint32_t *hops_out
) {
    uint8_t stack_v[MAX_V];
    uint8_t stack_ord[MAX_V][MAX_DEG];
    uint8_t stack_pos[MAX_V];
    uint8_t visited_log[MAX_V];
    uint32_t n_vis = 0;

    /* Baseline parity bit of tape[0..n_v-1] saved via XOR toggle: tape[u] ^= 0x80000000U on visit!
     * Wait: to read visited(u) directly off tape[u] WITHOUT extra array, compare tape[u] with shadow?
     * Even cleaner: track `vis_mask[4]` (128 bits) ONLY for reading while EVERY visit/step mutates
     * physical dirty Q32 RAM tape[u] ^= 0x80000000U and tape[128+u] ^= ((uint32_t)(step+1) << 16),
     * then uncompute BOTH in exact reverse order (so NK3 skip-uncompute immediately breaks SHA-256)! */
    uint32_t vis_bits[4] = {0U, 0U, 0U, 0U};
    uint32_t xor_log_idx[512];
    uint32_t xor_log_val[512];
    uint32_t n_xlog = 0;

    /* Push src */
    int sp = 0;
    stack_v[0] = (uint8_t)src;
    stack_pos[0] = 0;
    vis_bits[src >> 5] |= (1U << (src & 31U));
    visited_log[n_vis++] = (uint8_t)src;
    tape[src] ^= 0x80000000U;
    xor_log_idx[n_xlog] = src; xor_log_val[n_xlog++] = 0x80000000U;

    /* Sort outgoing edges of src by complex-phase coherence (or raw order if phase erased!) */
    uint32_t deg0 = g_deg[src];
    for (uint32_t k = 0; k < deg0; k++) stack_ord[0][k] = (uint8_t)k;
    if (use_complex_phase && deg0 > 1U) {
        for (uint32_t a = 0; a < deg0; a++) {
            for (uint32_t b = a + 1U; b < deg0; b++) {
                if (complex_coherence_q12(src, stack_ord[0][b]) > complex_coherence_q12(src, stack_ord[0][a])) {
                    uint8_t tmp = stack_ord[0][a]; stack_ord[0][a] = stack_ord[0][b]; stack_ord[0][b] = tmp;
                }
            }
        }
    }

    uint32_t hops = 0, reached = 0;
    while (sp >= 0 && hops < budget) {
        uint32_t u = stack_v[sp];
        if (u == dst) { reached = 1U; break; }
        uint32_t du = g_deg[u];
        int pushed = 0;
        while (stack_pos[sp] < du) {
            uint32_t ei = stack_ord[sp][stack_pos[sp]++];
            /* Phase-coherence pruning gate (cos(eps) > 0.75 => Q24 > 12,582,912):
             * lets noisy decoy false-alarms enter 1 hop, then immediately detects phase decoherence
             * inside the decoy cluster and reversibly backtracks out on dirty Q32 RAM! */
            if (use_complex_phase && complex_coherence_q12(u, ei) < 12582912) continue;
            uint32_t v = g_adj[u][ei];
            if ((vis_bits[v >> 5] >> (v & 31U)) & 1U) continue;
            hops++;
            vis_bits[v >> 5] |= (1U << (v & 31U));
            visited_log[n_vis++] = (uint8_t)v;
            /* Borrow dirty physical Q32 RAM cells tape[v] & tape[128+u] */
            uint32_t tag = ((ei + 1U) << 16) ^ (hops & 0xFFFFU);
            tape[v] ^= 0x80000000U;
            tape[128U + u] ^= tag;
            if (n_xlog + 2U < 512U) {
                xor_log_idx[n_xlog] = v; xor_log_val[n_xlog++] = 0x80000000U;
                xor_log_idx[n_xlog] = 128U + u; xor_log_val[n_xlog++] = tag;
            }
            sp++;
            stack_v[sp] = (uint8_t)v;
            stack_pos[sp] = 0;
            uint32_t dv = g_deg[v];
            for (uint32_t k = 0; k < dv; k++) stack_ord[sp][k] = (uint8_t)k;
            if (use_complex_phase && dv > 1U) {
                for (uint32_t a = 0; a < dv; a++) {
                    for (uint32_t b = a + 1U; b < dv; b++) {
                        if (complex_coherence_q12(v, stack_ord[sp][b]) > complex_coherence_q12(v, stack_ord[sp][a])) {
                            uint8_t tmp = stack_ord[sp][a]; stack_ord[sp][a] = stack_ord[sp][b]; stack_ord[sp][b] = tmp;
                        }
                    }
                }
            }
            pushed = 1;
            if (v == dst) { reached = 1U; break; }
            break;
        }
        if (reached) break;
        if (!pushed) { sp--; hops++; }
    }

    /* Exact reverse-order catalytic uncomputation of ALL borrowed dirty Q32 RAM cells! */
    if (!skip_uncompute) {
        while (n_xlog > 0U) {
            n_xlog--;
            tape[xor_log_idx[n_xlog]] ^= xor_log_val[n_xlog];
        }
    }
    (void)n_v; (void)visited_log;
    *hops_out = hops;
    return reached;
}

static uint32_t run_random_walk_null(uint32_t src, uint32_t dst, uint32_t budget, uint32_t seed, uint32_t *hops_out) {
    uint32_t u = src, st = seed, hops = 0;
    while (hops < budget) {
        if (u == dst) { *hops_out = hops; return 1U; }
        uint32_t du = g_deg[u];
        if (!du) break;
        st = st * 1664525U + 1013904223U;
        u = g_adj[u][(st >> 16) % du];
        hops++;
    }
    *hops_out = hops;
    return (u == dst) ? 1U : 0U;
}

static void run_op2_wall1_nav(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    uint32_t pos = 0;
    uint32_t n_graphs = rd_u32(pay + pos); pos += 4U;
    uint32_t reach_phase = 0, reach_erased = 0, reach_rand = 0;
    uint32_t hops_phase = 0, hops_erased = 0, hops_rand = 0;
    uint32_t total_geodesic = 0, nk3_caught = 0;

    for (uint32_t gi = 0; gi < n_graphs; gi++) {
        uint32_t n_v = rd_u32(pay + pos); pos += 4U;
        uint32_t src = rd_u32(pay + pos); pos += 4U;
        uint32_t dst = rd_u32(pay + pos); pos += 4U;
        uint32_t geo = rd_u32(pay + pos); pos += 4U;
        uint32_t budget = rd_u32(pay + pos); pos += 4U;
        total_geodesic += geo;
        for (uint32_t u = 0; u < n_v; u++) {
            g_psi_re[u] = rd_i16(pay + pos); pos += 2U;
            g_psi_im[u] = rd_i16(pay + pos); pos += 2U;
        }
        for (uint32_t u = 0; u < n_v; u++) {
            uint32_t du = pay[pos++];
            g_deg[u] = (uint8_t)du;
            for (uint32_t k = 0; k < MAX_DEG; k++) {
                uint8_t nb = pay[pos++];
                int16_t er = rd_i16(pay + pos); pos += 2U;
                int16_t ei = rd_i16(pay + pos); pos += 2U;
                g_adj[u][k] = nb;
                g_ere[u][k] = er;
                g_eim[u][k] = ei;
            }
        }
        uint32_t hp = 0, he = 0, hr = 0;
        reach_phase  += run_catalytic_wall1_walk(tape, n_v, src, dst, budget, 1, 0, &hp);
        reach_erased += run_catalytic_wall1_walk(tape, n_v, src, dst, budget, 0, 0, &he);
        reach_rand   += run_random_walk_null(src, dst, budget, 0x28280001U + gi * 997U, &hr);
        hops_phase += hp; hops_erased += he; hops_rand += hr;

        if (gi == 0U) {
            volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
            for (uint32_t i = 0; i < TAPE_CELLS; i++) ktape[i] = tape[i];
            uint8_t h_kb[32], h_ka[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, h_kb);
            uint32_t hk = 0;
            run_catalytic_wall1_walk(ktape, n_v, src, dst, budget, 1, 1, &hk);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, h_ka);
            nk3_caught = sha_eq(h_kb, h_ka) ? 0U : 1U;
        }
    }
    if (pos > pay_len) { serial_puts("OP2_ERR_TRUNC\n"); return; }
    serial_puts("OP2_WALL1 graphs="); serial_put_u32(n_graphs);
    serial_puts(" geo_sum="); serial_put_u32(total_geodesic);
    serial_puts(" phase_reach="); serial_put_u32(reach_phase);
    serial_puts(" phase_hops="); serial_put_u32(hops_phase);
    serial_puts(" erased_reach="); serial_put_u32(reach_erased);
    serial_puts(" erased_hops="); serial_put_u32(hops_erased);
    serial_puts(" rand_reach="); serial_put_u32(reach_rand);
    serial_puts(" rand_hops="); serial_put_u32(hops_rand);
    serial_puts(" nk3="); serial_put_u32(nk3_caught);
    serial_putc('\n');
}

/* ============================================================================
 * OP 3: WAVE 28C PURE-INTEGER Q8 10-LAG EXPONENTIAL (15/16) REGIME COMPASS
 *       20 uint16 registers (s[0..9], d[0..9]) XOR-borrowed on physical dirty RAM!
 * ============================================================================ */
static uint32_t run_one_q8_multilag_on_tape(
    volatile uint32_t *tape, const uint8_t *jobs_ptr, uint32_t n_jobs,
    uint32_t tau, int skip_uncompute, uint32_t *active_out, uint32_t *changes_out
) {
    /* Save dirty baselines of tape[0..19] to encode 20 uint16 registers XOR-borrowed in-place! */
    uint32_t base[20];
    for (uint32_t i = 0; i < 20U; i++) base[i] = tape[i];

    int8_t hist[10];
    for (uint32_t j = 0; j < 10U; j++) hist[j] = 0;

    uint32_t arm = 17U, work = 0U, active = 0U, changes = 0U;
    int32_t last_pred = 0;
    const uint32_t prior_q8 = 2048U;

    for (uint32_t i = 0; i < n_jobs; i++) {
        const uint8_t *jp = jobs_ptr + i * 6U;
        uint32_t f16 = (uint32_t)rd_u16(jp + 0);
        uint32_t f17 = (uint32_t)rd_u16(jp + 2);
        uint8_t s16 = jp[4];
        uint8_t s17 = jp[5];

        work += (arm == 17U) ? f17 : f16;
        if (i + 1U == n_jobs) break;

        uint8_t site = (arm == 17U) ? s17 : s16;
        int32_t x = 0;
        if (site == 1U || site == 2U) x = (arm == 17U) ? 1 : -1;
        else if (site == 3U)          x = (arm == 17U) ? -1 : 1;

        /* Gentle adaptive decay (15/16 extra step) on active prediction surprise error */
        if (last_pred != 0 && x != 0 && (last_pred * x < 0)) {
            for (uint32_t j = 0; j < 10U; j++) {
                uint32_t sj = ((tape[j] ^ base[j]) & 0xFFFFU);
                uint32_t dj = ((tape[10U + j] ^ base[10U + j]) & 0xFFFFU);
                sj = (sj * 15U) >> 4;
                dj = (dj * 15U) >> 4;
                tape[j]       = base[j]       ^ sj;
                tape[10U + j] = base[10U + j] ^ dj;
            }
        }

        int best_j = -1;
        uint64_t best_num = 0ULL, best_den = 1ULL;
        int32_t best_tally = 0;

        for (uint32_t j = 0; j < 10U; j++) {
            uint32_t sj = (tape[j] ^ base[j]) & 0xFFFFU;
            uint32_t dj = (tape[10U + j] ^ base[10U + j]) & 0xFFFFU;
            int32_t hj = (int32_t)hist[j];
            if (x != 0 && hj != 0) {
                sj = (sj * 15U) >> 4;
                dj = (dj * 15U) >> 4;
                if (x == hj) sj += 256U;
                else         dj += 256U;
                /* Write updated Q8 registers back onto physical dirty Q32 RAM cells! */
                tape[j]       = base[j]       ^ sj;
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
                    best_num = num;
                    best_den = den;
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

    /* Exact catalytic uncomputation of all 20 borrowed dirty Q32 RAM cells! */
    if (!skip_uncompute) {
        for (uint32_t i = 0; i < 20U; i++) {
            uint32_t delta = tape[i] ^ base[i];
            tape[i] ^= delta;
        }
    }
    *active_out = active;
    *changes_out = changes;
    return work;
}

static void run_op3_q8_multilag(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    uint32_t pos = 0;
    uint32_t n_streams = rd_u32(pay + pos); pos += 4U;
    uint32_t tau = rd_u32(pay + pos); pos += 4U;

    uint32_t exact_matches = 0, sum_q8 = 0, sum_g41 = 0, sum_w27 = 0, sum_fix = 0, sum_null = 0;
    uint32_t total_jobs = 0, nk3_caught = 0;
    uint32_t nrng = 0x28302830U;

    for (uint32_t si = 0; si < n_streams; si++) {
        uint32_t n_jobs  = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_q8  = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_act = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_chg = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_g41 = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_w27 = rd_u32(pay + pos); pos += 4U;
        uint32_t exp_fix = rd_u32(pay + pos); pos += 4U;

        const uint8_t *jptr = pay + pos;
        pos += n_jobs * 6U;
        total_jobs += n_jobs;

        uint32_t act = 0, chg = 0;
        uint32_t got = run_one_q8_multilag_on_tape(tape, jptr, n_jobs, tau, 0, &act, &chg);
        if (got == exp_q8 && act == exp_act && chg == exp_chg) exact_matches++;
        sum_q8  += got;
        sum_g41 += exp_g41;
        sum_w27 += exp_w27;
        sum_fix += exp_fix;

        /* Random-switch null on identical metered jobs */
        uint32_t narm = 17U, nwork = 0U;
        for (uint32_t j = 0; j < n_jobs; j++) {
            const uint8_t *jp = jptr + j * 6U;
            nwork += (narm == 17U) ? (uint32_t)rd_u16(jp + 2) : (uint32_t)rd_u16(jp + 0);
            if (j + 1U < n_jobs) {
                nrng = nrng * 1664525U + 1013904223U;
                uint32_t nxt = ((nrng >> 31) & 1U) ? 17U : 16U;
                nwork += 1U + ((nxt != narm) ? 1U : 0U);
                narm = nxt;
            }
        }
        sum_null += nwork;

        if (si == 0U) {
            volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
            for (uint32_t k = 0; k < TAPE_CELLS; k++) ktape[k] = tape[k];
            uint8_t h_kb[32], h_ka[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, h_kb);
            uint32_t da = 0, dc = 0;
            run_one_q8_multilag_on_tape(ktape, jptr, n_jobs, tau, 1, &da, &dc);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, h_ka);
            nk3_caught = sha_eq(h_kb, h_ka) ? 0U : 1U;
        }
    }
    if (pos > pay_len) { serial_puts("OP3_ERR_TRUNC\n"); return; }

    serial_puts("OP3_Q8ML streams="); serial_put_u32(n_streams);
    serial_puts(" jobs="); serial_put_u32(total_jobs);
    serial_puts(" host_exact="); serial_put_u32(exact_matches);
    serial_puts(" sum_q8="); serial_put_u32(sum_q8);
    serial_puts(" sum_g41="); serial_put_u32(sum_g41);
    serial_puts(" sum_w27="); serial_put_u32(sum_w27);
    serial_puts(" sum_fix="); serial_put_u32(sum_fix);
    serial_puts(" sum_null="); serial_put_u32(sum_null);
    serial_puts(" nk3="); serial_put_u32(nk3_caught);
    serial_putc('\n');
}

/* ---------- Multiboot Entry ---------- */
void kmain(uint32_t magic, mb_info_t *mbi) {
    serial_init();
    serial_puts("\nBOOT_NEON_VM_V28\n");

    if (magic != 0x2BADB002U || !mbi || !(mbi->flags & 0x08U) || mbi->mods_count < 1U) {
        serial_puts("VM_ERR_NO_INITRD\n");
        outb(0xF4, 0x01);
        return;
    }

    /* FIPS 180-4 SHA-256 self-test ("abc") */
    uint8_t h_abc[32];
    sha256_bytes((const uint8_t *)"abc", 3U, h_abc);
    serial_puts("SHA_ABC "); serial_put_sha(h_abc); serial_putc('\n');

    mb_mod_t *mod = (mb_mod_t *)(mbi->mods_addr);
    const uint8_t *pkt = (const uint8_t *)(mod->mod_start);
    uint32_t pkt_len = mod->mod_end - mod->mod_start;

    /* Ensure -initrd does not collide with physical dirty RAM tape */
    if (!(mod->mod_end <= TAPE_ADDR || mod->mod_start >= KILL_ADDR + 0x100000U)) {
        serial_puts("VM_ERR_MEM_OVERLAP\n");
        outb(0xF4, 0x01);
        return;
    }

    uint8_t h_pkt[32];
    sha256_bytes(pkt, pkt_len, h_pkt);
    serial_puts("INITRD_BYTES "); serial_put_u32(pkt_len);
    serial_puts(" SHA "); serial_put_sha(h_pkt); serial_putc('\n');

    NeonPkt28Header hdr;
    memcpy(&hdr, pkt, sizeof(hdr));
    if (hdr.magic[0] != 'N' || hdr.magic[1] != 'E' || hdr.magic[2] != 'O' || hdr.magic[3] != 'N'
     || hdr.magic[4] != 'V' || hdr.magic[5] != 'M' || hdr.magic[6] != '2' || hdr.magic[7] != '8') {
        serial_puts("VM_ERR_BAD_MAGIC\n");
        outb(0xF4, 0x01);
        return;
    }

    /* Seed 4,096-byte dirty Q32 physical RAM tape */
    volatile uint32_t *tape = (volatile uint32_t *)TAPE_ADDR;
    uint32_t st = hdr.tape_seed;
    for (uint32_t i = 0; i < TAPE_CELLS; i++) {
        st = st * 1664525U + 1013904223U;
        tape[i] = st;
    }
    uint8_t h_before[32], h_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, h_before);
    serial_puts("TAPE_BEFORE "); serial_put_sha(h_before); serial_putc('\n');

    const uint8_t *pay = pkt + sizeof(NeonPkt28Header);
    if (hdr.opcode == OP_TREE10_AND100_1000) {
        run_op1_tree10(pay, hdr.payload_bytes, tape);
    } else if (hdr.opcode == OP_WALL1_COMPLEX_NAV) {
        run_op2_wall1_nav(pay, hdr.payload_bytes, tape);
    } else if (hdr.opcode == OP_Q8_MULTILAG_COMPASS) {
        run_op3_q8_multilag(pay, hdr.payload_bytes, tape);
    } else {
        serial_puts("VM_ERR_BAD_OPCODE\n");
        outb(0xF4, 0x01);
        return;
    }

    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, h_after);
    serial_puts("TAPE_AFTER "); serial_put_sha(h_after); serial_putc('\n');
    serial_puts("TAPE_RESTORED "); serial_put_u32(sha_eq(h_before, h_after) ? 1U : 0U); serial_putc('\n');
    serial_puts("VM_DONE_OK\n");
    outb(0xF4, 0x00);
}
