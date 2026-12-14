/*
 * qemu_wave27_tree_and_regime_vm.c - Static Bare-Metal x86 Multiboot -initrd Virtual Machine executing:
 *   OP 1: WAVE 27A SUB-LINEAR RECURSIVE s=2m CATALYTIC TREES DIRECTLY ON DIRTY Q32 PHYSICAL RAM:
 *         - Depth-2 AND_64  on 32 live dirty Q32 RAM cells (0.500/in,  1,352 leaf evals!)
 *         - Depth-3 AND_512 on 48 live dirty Q32 RAM cells (0.09375/in = 10.67x sub-linear, 140,608 leaf evals!)
 *         Strictly beating H_3-tree AND_49 (42b / 3,136) and AND_343 (63b / 175,616) on inputs, density & leaf calls!
 *   OP 2: WAVE 27C PURE-INTEGER Q8 DISCOUNTED REGIME COMPASS (4 integer counters s1,d1,s2,d2 XOR-borrowed
 *         on dirty Q32 RAM cells tape[0..3], bit-shift decay 7/8, zero floats!) executing live on 20 real
 *         metered Compass Reader 39 order39 & mid-stream regime-drift streams (640 jobs!) loaded via -initrd!
 *
 * ZERO compiled-in problem tables, ZERO libc, ZERO libm. Compiled ONCE:
 *   gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie -Wall -Wextra -Werror \
 *       -T mb_link.ld mb_entry.S qemu_wave27_tree_and_regime_vm.c -o qemu_wave27_tree_and_regime_vm.elf
 */

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int int32_t;

#define TAPE_ADDR   0x01000000U
#define KILL_ADDR   0x01100000U
#define TAPE_CELLS  1024U
#define TAPE_BYTES  (TAPE_CELLS * 4U)

#define OP_SUBLINEAR_TREE_AND64_512 1U
#define OP_Q8_REGIME_COMPASS        2U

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
} NeonPkt27Header;

/* ============================================================================
 * OP 1: SUB-LINEAR RECURSIVE s=2m CATALYTIC TREE (AND_64 on 32b, AND_512 on 48b)
 * ============================================================================ */
static uint16_t s2m_trans[4096];
static uint32_t s2m_poly[13][24];
static uint8_t  s2m_act_off[16];
static uint8_t  s2m_act_len[16];
static uint8_t  s2m_act_flat[160];
static uint32_t s2m_a[12][2];
static uint32_t s2m_depth_sz[5];
static uint32_t s2m_trans_off[4];
static uint16_t g_ftab[65536];
static uint32_t g_leaf_evals = 0;

static void build_s2m_ftab(void) {
    uint8_t cur[716], nxt[716];
    for (uint32_t R = 0; R < 65536U; R++) {
        cur[0] = 1U;
        int ok = 1;
        for (uint32_t d = 0; d < 4U; d++) {
            uint32_t val = (R >> (4U * d)) & 15U;
            uint32_t alen = s2m_act_len[val];
            if (!alen) { ok = 0; break; }
            uint32_t aoff = s2m_act_off[val];
            uint32_t csz = s2m_depth_sz[d];
            uint32_t nsz = s2m_depth_sz[d + 1U];
            memset(nxt, 0, nsz);
            const uint16_t *trb = s2m_trans + s2m_trans_off[d];
            for (uint32_t si = 0; si < csz; si++) {
                if (!cur[si]) continue;
                const uint16_t *tr = trb + si * 10U;
                for (uint32_t k = 0; k < alen; k++) nxt[tr[s2m_act_flat[aoff + k]]] ^= 1U;
            }
            memcpy(cur, nxt, nsz);
        }
        if (!ok) { g_ftab[R] = 0U; continue; }
        uint16_t mask = 0U;
        for (uint32_t j = 0; j < 13U; j++) {
            uint32_t par = 0U;
            for (uint32_t i = 0; i < 715U; i++) {
                if (cur[i] && ((s2m_poly[j][i >> 5] >> (i & 31U)) & 1U)) par ^= 1U;
            }
            mask |= (uint16_t)(par << j);
        }
        g_ftab[R] = mask;
    }
}

/* Read 16-bit phase-sign state directly from physical dirty Q32 RAM tape[base .. base+15] */
static inline uint16_t read_16_tape_bits(const volatile uint32_t *tape, uint32_t base) {
    uint16_t r = 0U;
    for (uint32_t b = 0; b < 16U; b++) {
        if (tape[base + b] & 0x80000000U) r |= (uint16_t)(1U << b);
    }
    return r;
}

/* Disturb (XOR by phase pi = 0x80000000U) physical dirty Q32 RAM cells according to 16-bit mask */
static inline void xor_16_tape_bits(volatile uint32_t *tape, uint32_t base, uint16_t mask) {
    for (uint32_t b = 0; b < 16U; b++) {
        if ((mask >> b) & 1U) tape[base + b] ^= 0x80000000U;
    }
}

/* Recursive catalytic AND_(8^depth) directly on 16*depth physical dirty Q32 RAM cells! */
static void exec_tree_on_physical_tape(
    uint32_t depth, volatile uint32_t *tape, uint32_t base_cell,
    const uint8_t *inputs, volatile uint32_t *target_cells, uint16_t target_mask,
    uint32_t *out_scalar, int skip_last_restore
) {
    if (depth == 1U) {
        uint32_t x8 = 0U;
        for (uint32_t i = 0; i < 8U; i++) if (inputs[i]) x8 |= (1U << i);
        uint16_t r0 = read_16_tape_bits(tape, base_cell);
        uint32_t acc = (uint32_t)(g_ftab[r0] & 1U);
        g_leaf_evals++;
        for (uint32_t j = 0; j < 12U; j++) {
            uint16_t c0 = (uint16_t)s2m_a[j][0];
            uint16_t c1 = (uint16_t)s2m_a[j][1];
            uint16_t sh = 0U;
            for (uint32_t bi = 0; bi < 4U; bi++) {
                uint16_t bsh = (((x8 >> (2U * bi)) & 1U) ? c0 : 0U) ^ (((x8 >> (2U * bi + 1U)) & 1U) ? c1 : 0U);
                sh |= (uint16_t)(bsh << (4U * bi));
            }
            xor_16_tape_bits(tape, base_cell, sh);
            acc ^= (uint32_t)((g_ftab[read_16_tape_bits(tape, base_cell)] >> (j + 1U)) & 1U);
            g_leaf_evals++;
            if (!(skip_last_restore && j == 11U)) xor_16_tape_bits(tape, base_cell, sh);
        }
        if (acc) {
            if (target_cells) xor_16_tape_bits(target_cells, 0U, target_mask);
            if (out_scalar) *out_scalar ^= 1U;
        }
        return;
    }

    uint32_t child_stride = 1U;
    for (uint32_t d = 1U; d < depth; d++) child_stride *= 8U;

    uint32_t f0 = (uint32_t)(g_ftab[read_16_tape_bits(tape, base_cell)] & 1U);
    if (f0) {
        if (target_cells) xor_16_tape_bits(target_cells, 0U, target_mask);
        if (out_scalar) *out_scalar ^= 1U;
    }

    uint16_t prev_c0 = 0U, prev_c1 = 0U;
    for (uint32_t j = 0; j < 12U; j++) {
        uint16_t cur_c0 = (uint16_t)s2m_a[j][0];
        uint16_t cur_c1 = (uint16_t)s2m_a[j][1];
        uint16_t dc0 = prev_c0 ^ cur_c0;
        uint16_t dc1 = prev_c1 ^ cur_c1;
        for (uint32_t bi = 0; bi < 4U; bi++) {
            if (dc0) {
                exec_tree_on_physical_tape(
                    depth - 1U, tape, base_cell + 16U,
                    inputs + (2U * bi) * child_stride,
                    tape + base_cell, (uint16_t)(dc0 << (4U * bi)), (uint32_t *)0, 0
                );
            }
            if (dc1) {
                exec_tree_on_physical_tape(
                    depth - 1U, tape, base_cell + 16U,
                    inputs + (2U * bi + 1U) * child_stride,
                    tape + base_cell, (uint16_t)(dc1 << (4U * bi)), (uint32_t *)0, 0
                );
            }
        }
        if ((g_ftab[read_16_tape_bits(tape, base_cell)] >> (j + 1U)) & 1U) {
            if (target_cells) xor_16_tape_bits(target_cells, 0U, target_mask);
            if (out_scalar) *out_scalar ^= 1U;
        }
        prev_c0 = cur_c0;
        prev_c1 = cur_c1;
    }

    if (!skip_last_restore) {
        for (uint32_t bi = 0; bi < 4U; bi++) {
            if (prev_c0) {
                exec_tree_on_physical_tape(
                    depth - 1U, tape, base_cell + 16U,
                    inputs + (2U * bi) * child_stride,
                    tape + base_cell, (uint16_t)(prev_c0 << (4U * bi)), (uint32_t *)0, 0
                );
            }
            if (prev_c1) {
                exec_tree_on_physical_tape(
                    depth - 1U, tape, base_cell + 16U,
                    inputs + (2U * bi + 1U) * child_stride,
                    tape + base_cell, (uint16_t)(prev_c1 << (4U * bi)), (uint32_t *)0, 0
                );
            }
        }
    }
}

static void run_op1_sublinear_trees(volatile uint32_t *tape, const uint8_t *payload, uint32_t payload_len) {
    (void)payload_len;
    uint32_t pos = 0;
    for (uint32_t j = 0; j < 12U; j++) {
        s2m_a[j][0] = rd_u32(payload + pos); pos += 4U;
        s2m_a[j][1] = rd_u32(payload + pos); pos += 4U;
    }
    for (uint32_t d = 0; d < 5U; d++) { s2m_depth_sz[d] = rd_u32(payload + pos); pos += 4U; }
    for (uint32_t d = 0; d < 4U; d++) { s2m_trans_off[d] = rd_u32(payload + pos); pos += 4U; }
    uint32_t n_trans = rd_u32(payload + pos); pos += 4U;
    for (uint32_t i = 0; i < n_trans; i++) { s2m_trans[i] = rd_u16(payload + pos); pos += 2U; }
    if (n_trans & 1U) pos += 2U;
    for (uint32_t v = 0; v < 16U; v++) s2m_act_off[v] = payload[pos++];
    for (uint32_t v = 0; v < 16U; v++) s2m_act_len[v] = payload[pos++];
    uint32_t n_act = rd_u32(payload + pos); pos += 4U;
    for (uint32_t i = 0; i < n_act; i++) s2m_act_flat[i] = payload[pos++];
    while (pos & 3U) pos++;
    for (uint32_t j = 0; j < 13U; j++) {
        for (uint32_t w = 0; w < 23U; w++) {
            s2m_poly[j][w] = rd_u32(payload + pos); pos += 4U;
        }
    }

    build_s2m_ftab();
    uint8_t inp[512];
    uint32_t lcg = 0x27D51264U;

    /* Depth 2: AND_64 on 32 live dirty Q32 RAM cells (32 tests) */
    uint32_t d2_errs = 0, d2_leaf = 0;
    for (uint32_t t = 0; t < 32U; t++) {
        memset(inp, 1, 64U);
        uint32_t want = 1U;
        if (t < 8U) {
            want = 1U;
        } else if (t < 24U) {
            inp[(t - 8U) * 4U + (t & 3U)] = 0U; want = 0U;
        } else {
            lcg = lcg * 1664525U + 1013904223U;
            inp[lcg & 63U] = 0U; want = 0U;
        }
        uint32_t base = (t * 32U) & (TAPE_CELLS - 32U);
        uint32_t out = 0U;
        g_leaf_evals = 0U;
        exec_tree_on_physical_tape(2U, tape, base, inp, (volatile uint32_t *)0, 0U, &out, 0);
        if (t == 0U) d2_leaf = g_leaf_evals;
        if (out != want) d2_errs++;
    }

    /* Depth 3: AND_512 on 48 live dirty Q32 RAM cells (16 tests, hitting all 8 subtrees!) */
    uint32_t d3_errs = 0, d3_leaf = 0;
    for (uint32_t t = 0; t < 16U; t++) {
        memset(inp, 1, 512U);
        uint32_t want = 1U;
        if (t < 4U) {
            want = 1U;
        } else if (t < 12U) {
            uint32_t sub = t - 4U;
            inp[sub * 64U + sub * 7U + 3U] = 0U; want = 0U;
        } else {
            lcg = lcg * 1664525U + 1013904223U;
            inp[lcg & 511U] = 0U; want = 0U;
        }
        uint32_t base = (t * 48U) % (TAPE_CELLS - 48U);
        uint32_t out = 0U;
        g_leaf_evals = 0U;
        exec_tree_on_physical_tape(3U, tape, base, inp, (volatile uint32_t *)0, 0U, &out, 0);
        if (t == 0U) d3_leaf = g_leaf_evals;
        if (out != want) d3_errs++;
    }

    /* NK3 skip-restore SHA-256 kill on shadow tape for AND_512 */
    volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
    memcpy((void *)KILL_ADDR, (const void *)TAPE_ADDR, TAPE_BYTES);
    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    memset(inp, 1, 512U);
    uint32_t outk = 0U;
    exec_tree_on_physical_tape(3U, ktape, 0U, inp, (volatile uint32_t *)0, 0U, &outk, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    uint32_t nk3_caught = sha_eq(k0, k1) ? 0U : 1U;

    serial_puts("OP1_AND64 tests=32 dirty_cells=32 errs="); serial_put_u32(d2_errs);
    serial_puts(" leaf_evals="); serial_put_u32(d2_leaf); serial_puts("\n");
    serial_puts("OP1_AND512 tests=16 dirty_cells=48 errs="); serial_put_u32(d3_errs);
    serial_puts(" leaf_evals="); serial_put_u32(d3_leaf);
    serial_puts(" nk3_caught="); serial_put_u32(nk3_caught); serial_puts("\n");
}

/* ============================================================================
 * OP 2: BARE-METAL PURE-INTEGER Q8 DISCOUNTED REGIME COMPASS ON DIRTY Q32 RAM
 * ============================================================================ */
static uint32_t exec_q8_regime_stream_on_tape(
    volatile uint32_t *tape, const uint8_t *stream_ptr, uint32_t n_jobs, int skip_restore
) {
    /* Borrow 4 physical dirty Q32 RAM cells tape[0..3] as XOR-masked (s1, d1, s2, d2) registers! */
    uint32_t mask0 = tape[0], mask1 = tape[1], mask2 = tape[2], mask3 = tape[3];
    tape[0] = mask0 ^ 384U; /* s1 = 384 */
    tape[1] = mask1 ^ 0U;   /* d1 = 0 */
    tape[2] = mask2 ^ 0U;   /* s2 = 0 */
    tape[3] = mask3 ^ 0U;   /* d2 = 0 */

    uint32_t action = 0U; /* 0 -> action 16, 1 -> action 17 */
    int32_t obs_hist[64];
    uint32_t spend = 0U, controls = 0U;

    for (uint32_t i = 0; i < n_jobs; i++) {
        const uint8_t *jp = stream_ptr + i * 8U;
        uint32_t f16 = (uint32_t)rd_u16(jp + 0U);
        uint32_t f17 = (uint32_t)rd_u16(jp + 2U);
        uint32_t st16 = (uint32_t)jp[4];
        uint32_t st17 = (uint32_t)jp[5];

        spend += (action == 0U) ? f16 : f17;
        if (i + 1U == n_jobs) break;
        controls++;
        uint32_t site = (action == 0U) ? st16 : st17;
        int32_t obs = -1;
        if (site == 3U) obs = (int32_t)(1U - action);
        else if (site == 1U || site == 2U) obs = (int32_t)action;
        obs_hist[i] = obs;

        uint32_t s1 = tape[0] ^ mask0;
        uint32_t d1 = tape[1] ^ mask1;
        uint32_t s2 = tape[2] ^ mask2;
        uint32_t d2 = tape[3] ^ mask3;

        if (obs >= 0 && i >= 1U && obs_hist[i - 1U] >= 0) {
            s1 = (s1 * 7U) >> 3;
            d1 = (d1 * 7U) >> 3;
            if (obs == obs_hist[i - 1U]) s1 += 256U;
            else d1 += 256U;
        }
        if (obs >= 0 && i >= 2U && obs_hist[i - 2U] >= 0) {
            s2 = (s2 * 7U) >> 3;
            d2 = (d2 * 7U) >> 3;
            if (obs == obs_hist[i - 2U]) s2 += 256U;
            else d2 += 256U;
        }

        /* Write updated registers back through XOR-masked dirty Q32 cells */
        tape[0] = mask0 ^ s1;
        tape[1] = mask1 ^ d1;
        tape[2] = mask2 ^ s2;
        tape[3] = mask3 ^ d2;

        uint32_t ad1 = (s1 >= d1) ? (s1 - d1) : (d1 - s1);
        uint32_t den1 = s1 + d1 + 768U;
        int ok1 = (obs >= 0) && (ad1 * 25U > 4U * den1);

        uint32_t ad2 = (s2 >= d2) ? (s2 - d2) : (d2 - s2);
        uint32_t den2 = s2 + d2 + 768U;
        int ok2 = (i >= 1U && obs_hist[i - 1U] >= 0) && (ad2 * 25U > 4U * den2);

        uint32_t choice = action;
        if (ok1 && (!ok2 || (uint64_t)ad1 * (uint64_t)den2 >= (uint64_t)ad2 * (uint64_t)den1)) {
            choice = (s1 > d1) ? (uint32_t)obs : (1U - (uint32_t)obs);
        } else if (ok2) {
            uint32_t prev2 = (uint32_t)obs_hist[i - 1U];
            choice = (s2 > d2) ? prev2 : (1U - prev2);
        }

        if (choice != action) {
            controls++;
            action = choice;
        }
    }

    /* Uncompute borrowed dirty Q32 RAM cells back to exact initial phase! */
    if (!skip_restore) {
        uint32_t f0 = tape[0] ^ mask0;
        uint32_t f1 = tape[1] ^ mask1;
        uint32_t f2 = tape[2] ^ mask2;
        uint32_t f3 = tape[3] ^ mask3;
        tape[0] ^= f0;
        tape[1] ^= f1;
        tape[2] ^= f2;
        tape[3] ^= f3;
    }
    return spend + controls;
}

static void run_op2_q8_regime_compass(volatile uint32_t *tape, const uint8_t *payload, uint32_t payload_len) {
    (void)payload_len;
    uint32_t pos = 0;
    uint32_t n_streams = rd_u32(payload + pos); pos += 4U;
    uint32_t exact_matches = 0;
    uint32_t sum_q8 = 0, sum_r39 = 0, sum_fix = 0, sum_null = 0;
    uint32_t lcg = 0x27C01234U;

    const uint8_t *first_jobs = (const uint8_t *)0;
    uint32_t first_nj = 0;

    for (uint32_t si = 0; si < n_streams; si++) {
        uint32_t n_jobs = rd_u32(payload + pos); pos += 4U;
        uint32_t exp_q8 = rd_u32(payload + pos); pos += 4U;
        uint32_t exp_r39 = rd_u32(payload + pos); pos += 4U;
        uint32_t exp_fix = rd_u32(payload + pos); pos += 4U;
        const uint8_t *jobs_ptr = payload + pos;
        pos += n_jobs * 8U;

        if (si == 0U) { first_jobs = jobs_ptr; first_nj = n_jobs; }

        uint32_t got_q8 = exec_q8_regime_stream_on_tape(tape, jobs_ptr, n_jobs, 0);
        if (got_q8 == exp_q8) exact_matches++;
        sum_q8 += got_q8;
        sum_r39 += exp_r39;
        sum_fix += exp_fix;

        /* Random-switch null control on the exact same stream */
        uint32_t null_act = 0U, null_tot = 0U;
        for (uint32_t i = 0; i < n_jobs; i++) {
            const uint8_t *jp = jobs_ptr + i * 8U;
            null_tot += (null_act == 0U) ? (uint32_t)rd_u16(jp) : (uint32_t)rd_u16(jp + 2U);
            if (i + 1U < n_jobs) {
                null_tot++;
                lcg = lcg * 1664525U + 1013904223U;
                uint32_t nxt = (lcg >> 31) & 1U;
                if (nxt != null_act) { null_tot++; null_act = nxt; }
            }
        }
        sum_null += null_tot;
    }

    /* NK3 skip-restore SHA-256 kill on shadow tape */
    volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
    memcpy((void *)KILL_ADDR, (const void *)TAPE_ADDR, TAPE_BYTES);
    uint8_t k0[32], k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k0);
    (void)exec_q8_regime_stream_on_tape(ktape, first_jobs, first_nj, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, k1);
    uint32_t nk3_caught = sha_eq(k0, k1) ? 0U : 1U;

    serial_puts("OP2_Q8_REGIME streams="); serial_put_u32(n_streams);
    serial_puts(" exact_match="); serial_put_u32(exact_matches);
    serial_putc('/'); serial_put_u32(n_streams);
    serial_puts(" sum_fix="); serial_put_u32(sum_fix);
    serial_puts(" sum_r39="); serial_put_u32(sum_r39);
    serial_puts(" sum_null="); serial_put_u32(sum_null);
    serial_puts(" sum_q8="); serial_put_u32(sum_q8);
    serial_puts(" nk3_caught="); serial_put_u32(nk3_caught);
    serial_puts("\n");
}

void kmain(uint32_t mb_magic, uint32_t mbi_addr) {
    serial_init();
    serial_puts("BOOT_NEON_VM_V27\n");

    uint8_t abc_sha[32];
    sha256_bytes((const uint8_t *)"abc", 3U, abc_sha);
    serial_puts("SHA_ABC "); serial_put_sha(abc_sha); serial_puts("\n");

    if (mb_magic != 0x2BADB002U) {
        serial_puts("ERR_BAD_MB_MAGIC\n");
        outb(0xf4, 0x02);
        return;
    }
    const mb_info_t *mbi = (const mb_info_t *)mbi_addr;
    if ((mbi->flags & 8U) == 0U || mbi->mods_count == 0U) {
        serial_puts("ERR_NO_INITRD\n");
        outb(0xf4, 0x03);
        return;
    }
    const mb_mod_t *mod = (const mb_mod_t *)mbi->mods_addr;
    const uint8_t *pkt = (const uint8_t *)mod->mod_start;
    uint32_t pkt_len = mod->mod_end - mod->mod_start;

    uint8_t pkt_sha[32];
    sha256_bytes(pkt, pkt_len, pkt_sha);
    serial_puts("INITRD_BYTES "); serial_put_u32(pkt_len);
    serial_puts(" SHA "); serial_put_sha(pkt_sha); serial_puts("\n");

    NeonPkt27Header hdr;
    memcpy(&hdr, pkt, sizeof(NeonPkt27Header));
    const uint8_t *payload = pkt + sizeof(NeonPkt27Header);

    volatile uint32_t *tape = (volatile uint32_t *)TAPE_ADDR;
    uint32_t st = hdr.tape_seed;
    for (uint32_t i = 0; i < TAPE_CELLS; i++) {
        st = st * 1664525U + 1013904223U;
        tape[i] = st;
    }
    uint8_t sha_before[32], sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_before);
    serial_puts("TAPE_BEFORE "); serial_put_sha(sha_before); serial_puts("\n");

    if (hdr.opcode == OP_SUBLINEAR_TREE_AND64_512) {
        run_op1_sublinear_trees(tape, payload, hdr.payload_bytes);
    } else if (hdr.opcode == OP_Q8_REGIME_COMPASS) {
        run_op2_q8_regime_compass(tape, payload, hdr.payload_bytes);
    } else {
        serial_puts("ERR_BAD_OPCODE\n");
        outb(0xf4, 0x04);
        return;
    }

    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_after);
    serial_puts("TAPE_AFTER  "); serial_put_sha(sha_after); serial_puts("\n");
    serial_puts("TAPE_RESTORED "); serial_put_u32(sha_eq(sha_before, sha_after) ? 1U : 0U); serial_puts("\n");
    serial_puts("VM_DONE_OK\n");

    outb(0xf4, 0x00);
}
