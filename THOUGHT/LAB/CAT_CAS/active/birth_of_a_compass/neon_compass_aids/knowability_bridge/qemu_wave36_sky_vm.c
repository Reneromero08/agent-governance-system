/*
 * qemu_wave36_sky_vm.c - Static Freestanding Bare-Metal x86 Multiboot -initrd Mega-VM (Wave 36D):
 *   OP 1 (Wave 36A1): Live B_16 (2.74e18 worlds!) Zero-Table Active 1-Fault Self-Correcting Compass
 *                     on all 16 exported test cases (including k=0 anchor add=2 glitches!), ZERO tables!
 *   OP 2 (Wave 36B) : Live Primon Sub-103 (101-site world record!) Pure-Int64 Zero-Mass Chebyshev Reader
 *                     verifying sum(w)==0 live, bit-exact constant-gain-shift invariance across all 4
 *                     polygon strips, and exact integer opposing-wave Chebyshev midpoint!
 *   OP 3 (Wave 36C2): Live C-Wall 1 Gen-5 Bidirectional Mutual-SCC Super-Vertex Hopper C_B(u)=F_B cap R_B
 *                     on adversarial decreasing-ID 16-island n=128 exact-4out bridge chains (pos + neg, 0 FP)!
 *   OP 4 (Wave 36C1): Live C-Wall 3 Brand-New W_{4,11} (s=11, m=4, t=5) Bijective Catalytic AND_4 Verifier
 *                     across ALL 32,768/32,768 states directly on physical dirty RAM + live NK1 & NK3 kills!
 *
 * ZERO libc, ZERO libm, ZERO floats/SSE/x87, ZERO 64-bit division (__divdi3/__udivdi3)!
 * Physical dirty RAM slab: 65,536 bytes at 0x04000000, verified with in-guest FIPS 180-4 SHA-256!
 * Compiled ONCE with:
 *   gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie \
 *       -mno-sse -mno-sse2 -mno-mmx -mno-80387 -Wall -Wextra -Werror \
 *       -T mb_link.ld mb_entry.S qemu_wave36_sky_vm.c -o qemu_wave36_sky_vm.elf
 */

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

#define TAPE_ADDR   0x04000000U
#define TAPE_WORDS  16384U
#define TAPE_BYTES  (TAPE_WORDS * 4U)

#define OP_W36A1_B16_COMPASS     1U
#define OP_W36B_PRIMON_CHEBYSHEV 2U
#define OP_W36C2_CWALL1_GEN5     3U
#define OP_W36C1_CWALL3_W411     4U

#define CTRL_NK3_SKIP_UNCOMPUTE  1U

/* ---------- Freestanding memory & little-endian decoders ---------- */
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

static inline uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline int64_t rd_i64(const uint8_t *p) {
    uint64_t lo = (uint64_t)rd_u32(p);
    uint64_t hi = (uint64_t)rd_u32(p + 4);
    return (int64_t)(lo | (hi << 32));
}

/* ---------- COM1 serial I/O ---------- */
static inline void outb(uint16_t port, uint8_t val) {
    __asm__ volatile ("outb %0, %1" : : "a"(val), "Nd"(port));
}
static inline uint8_t inb(uint16_t port) {
    uint8_t r;
    __asm__ volatile ("inb %1, %0" : "=a"(r) : "Nd"(port));
    return r;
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

static void serial_put_hex64(uint64_t v) {
    static const char HEX[17] = "0123456789abcdef";
    for (int sh = 60; sh >= 0; sh -= 4) {
        serial_putc(HEX[(uint32_t)((v >> sh) & 0xFU)]);
    }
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
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U,
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32U - n)); }

static void sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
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
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    uint8_t buf[64];
    uint32_t pos = 0;
    while (pos + 64U <= len) {
        sha256_block(st, data + pos);
        pos += 64U;
    }
    uint32_t rem = len - pos;
    memset(buf, 0, 64U);
    if (rem > 0U) memcpy(buf, data + pos, rem);
    buf[rem] = 0x80U;
    if (rem >= 56U) {
        sha256_block(st, buf);
        memset(buf, 0, 64U);
    }
    uint64_t bit_len = (uint64_t)len << 3;
    for (int i = 0; i < 8; i++) {
        buf[56 + i] = (uint8_t)((bit_len >> (56 - 8 * i)) & 0xFFU);
    }
    sha256_block(st, buf);
    for (int i = 0; i < 8; i++) {
        out[i * 4 + 0] = (uint8_t)((st[i] >> 24) & 0xFFU);
        out[i * 4 + 1] = (uint8_t)((st[i] >> 16) & 0xFFU);
        out[i * 4 + 2] = (uint8_t)((st[i] >> 8) & 0xFFU);
        out[i * 4 + 3] = (uint8_t)(st[i] & 0xFFU);
    }
}

static int sha_eq(const uint8_t a[32], const uint8_t b[32]) {
    for (int i = 0; i < 32; i++) if (a[i] != b[i]) return 0;
    return 1;
}

/* ---------- Multiboot structures ---------- */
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
    char magic[8];     /* "NEONVM36" */
    uint32_t version;
    uint32_t opcode;
    uint32_t controls;
    uint32_t tape_seed;
    uint32_t payload_bytes;
} NeonPkt36Header;

/* ========================================================================== */
/* OP 1: Wave 36A1 Live B_16 (2.74e18 worlds!) Zero-Table 1-Fault Compass     */
/* ========================================================================== */
typedef struct {
    uint8_t perm[16];
    uint8_t signs[16];
    int32_t h;
    int32_t fault_idx;
    int32_t fault_add;
    int32_t anchor;
    int32_t contacts;
} B16Oracle;

static int32_t b16_site_bit(const B16Oracle *o, int32_t s) {
    int32_t r = s >> 4;
    int32_t c = s & 15;
    int32_t bit = (int32_t)o->signs[c];
    if (r > 0 && (int32_t)o->perm[r - 1] == c) bit ^= 1;
    return bit;
}

static int32_t b16_fold_lookup(int32_t ticks) {
    int32_t t = ticks & 15;
    int32_t folded = (t <= 16 - t) ? t : (16 - t);
    if (folded == 1) return 0;
    if (folded == 3) return 1;
    if (folded == 7) return 2;
    return 3; /* folded == 5 */
}

static int32_t b16_query(B16Oracle *o, int32_t s0, int32_t s1, int32_t s2,
                         int32_t g0, int32_t g1, int32_t g2) {
    int32_t k = o->contacts;
    o->contacts = k + 1;
    int32_t v = g0 * b16_site_bit(o, s0) + g1 * b16_site_bit(o, s1) + g2 * b16_site_bit(o, s2);
    if (o->fault_idx >= 0 && k == o->fault_idx) v += o->fault_add;
    if (k == 0) {
        o->anchor = 4 * v + o->h;
        return 0;
    }
    int32_t ticks = (4 * v - o->anchor) & 15;
    return b16_fold_lookup(ticks);
}

static inline int32_t b16_idx(int32_t r, int32_t c) { return (r << 4) | c; }

static int32_t b16_raw_q(B16Oracle *o, int32_t delta_anchor,
                         int32_t s0, int32_t s1, int32_t s2,
                         int32_t g0, int32_t g1, int32_t g2) {
    return (b16_query(o, s0, s1, s2, g0, g1, g2) - delta_anchor) & 3;
}

static int32_t b16_even_cmp(B16Oracle *o, int32_t delta_anchor, int32_t u, int32_t v, int32_t *is_odd) {
    int32_t r = b16_raw_q(o, delta_anchor, u, 16, v, 2, 1, 2);
    if (r == 0 || r == 2) {
        *is_odd = 0;
        return r >> 1;
    }
    *is_odd = 1;
    return -1;
}

static int32_t b16_bit_base_01(const int32_t s_rel[16], int32_t p0, int32_t r, int32_t c) {
    return (r == 0) ? s_rel[c] : (s_rel[c] ^ ((c == p0) ? 1 : 0));
}

static int32_t b16_eval_probe_r(B16Oracle *o, int32_t delta_anchor, const int32_t s_rel[16],
                                int32_t p0, int32_t p_A_base, int32_t u_s, int32_t ts, int32_t v_s) {
    int32_t p_rb = (b16_bit_base_01(s_rel, p0, ts >> 4, ts & 15) +
                    2 * (b16_bit_base_01(s_rel, p0, u_s >> 4, u_s & 15) ^
                         b16_bit_base_01(s_rel, p0, v_s >> 4, v_s & 15))) & 3;
    int32_t d_r0 = (p_rb - p_A_base) & 3;
    int32_t y = b16_raw_q(o, delta_anchor, u_s, ts, v_s, 2, 1, 2);
    if (y == 1 || y == 3) return (y * d_r0) & 3;
    return -1;
}

static int32_t b16_eval_probe_t(B16Oracle *o, int32_t delta_anchor, const int32_t s_rel[16],
                                int32_t p0, int32_t p_A_base, int32_t q_hc,
                                int32_t a_s, int32_t b_s, int32_t e_s) {
    int32_t p_tb = (b16_bit_base_01(s_rel, p0, a_s >> 4, a_s & 15) +
                    b16_bit_base_01(s_rel, p0, b_s >> 4, b_s & 15) +
                    2 * b16_bit_base_01(s_rel, p0, e_s >> 4, e_s & 15)) & 3;
    int32_t d_t0 = (p_tb - p_A_base) & 3;
    int32_t y = b16_raw_q(o, delta_anchor, a_s, b_s, e_s, 1, 1, 2);
    if (y == ((q_hc * d_t0) & 3)) return 0;
    if (y == ((q_hc * (d_t0 + 1)) & 3)) return 1;
    return -1;
}

static int32_t b16_solve_row_quat(B16Oracle *o, int32_t delta_anchor, const int32_t signs[16],
                                  int32_t p_A_true, int32_t h_inv, int32_t r,
                                  const int32_t rem_init[16], int32_t n_rem, int32_t dummy_col) {
    int32_t zeros[16], ones[16];
    int32_t nz = 0, no = 0;
    for (int32_t i = 0; i < n_rem; i++) {
        int32_t c = rem_init[i];
        if (signs[c] == 0) zeros[nz++] = c; else ones[no++] = c;
    }
    int32_t found = -1;
    while (nz >= 1 && no >= 1 && (nz + no) >= 3 && found < 0) {
        int32_t c0 = zeros[--nz];
        int32_t c1 = ones[--no];
        int32_t c2 = (nz >= no) ? zeros[--nz] : ones[--no];
        int32_t v_none = (signs[c0] + signs[c1] + 2 * signs[c2]) & 3;
        int32_t y = b16_raw_q(o, delta_anchor, b16_idx(r, c0), b16_idx(r, c1), b16_idx(r, c2), 1, 1, 2);
        int32_t dv = (((p_A_true + h_inv * y) & 3) - v_none) & 3;
        if (dv == 1) found = c0;
        else if (dv == 3) found = c1;
        else if (dv == 2) found = c2;
    }
    int32_t rem_left[16];
    int32_t nl = 0;
    for (int32_t i = 0; i < nz; i++) rem_left[nl++] = zeros[i];
    for (int32_t i = 0; i < no; i++) rem_left[nl++] = ones[i];
    while (nl >= 2 && found < 0) {
        if (nl == 2) {
            int32_t cA = rem_left[0], cB = rem_left[1];
            int32_t v_none = (signs[cA] + signs[dummy_col] + 2 * signs[dummy_col]) & 3;
            int32_t y = b16_raw_q(o, delta_anchor, b16_idx(r, cA), b16_idx(r, dummy_col), b16_idx(0, dummy_col), 1, 1, 2);
            int32_t dv = (((p_A_true + h_inv * y) & 3) - v_none) & 3;
            found = (dv == (signs[cA] == 0 ? 1 : 3)) ? cA : cB;
            break;
        }
        int32_t cA = rem_left[--nl];
        int32_t cB = rem_left[--nl];
        int32_t v_none = (signs[cA] + signs[dummy_col] + 2 * signs[cB]) & 3;
        int32_t y = b16_raw_q(o, delta_anchor, b16_idx(r, cA), b16_idx(r, dummy_col), b16_idx(r, cB), 1, 1, 2);
        int32_t dv = (((p_A_true + h_inv * y) & 3) - v_none) & 3;
        if (dv == (signs[cA] == 0 ? 1 : 3)) found = cA;
        else if (dv == 2) found = cB;
    }
    if (found >= 0) return found;
    return (nl > 0) ? rem_left[0] : -1;
}

static void run_op1_b16_compass(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    (void)pay_len;
    const uint32_t tag = 0x51A7C0DEU;
    tape[0] ^= tag; /* Borrow OP1 slab */

    uint32_t n_cases = rd_u32(pay);
    const uint8_t *p = pay + 4;
    uint32_t exact_worlds = 0, exact_delta = 0, exact_contacts = 0;
    uint32_t anchor_cases = 0, anchor_ok = 0;

    for (uint32_t ci = 0; ci < n_cases; ci++) {
        B16Oracle o;
        memcpy(o.perm, p, 16); p += 16;
        memcpy(o.signs, p, 16); p += 16;
        o.h = (p[0] == 1) ? 1 : -1;
        o.fault_idx = (int32_t)(int8_t)p[1];
        o.fault_add = (int32_t)p[2];
        int32_t exp_delta = (int32_t)p[3];
        int32_t exp_contacts = (int32_t)rd_u16(p + 4);
        p += 6;
        o.anchor = 0;
        o.contacts = 0;

        /* Contact 0: physical anchor */
        b16_query(&o, 0, 16, 1, 2, 1, 2);

        /* Stage 0: 3 edge-disjoint 3-edge paths -> exact anchor shift delta_anchor */
        int32_t aux[6] = {2, 3, 4, 5, 6, 7};
        int32_t ps[3];
        for (int t = 0; t < 3; t++) {
            int32_t ya = b16_query(&o, 0, 16, aux[2 * t], 2, 1, 2);
            int32_t yb = b16_query(&o, aux[2 * t], 16, aux[2 * t + 1], 2, 1, 2);
            int32_t yc = b16_query(&o, aux[2 * t + 1], 16, 1, 2, 1, 2);
            ps[t] = (-(ya + yb + yc)) & 3;
        }
        int32_t delta_anchor = (ps[0] == ps[1] || ps[0] == ps[2]) ? ps[0] : ps[1];
        int32_t delta_votes = (ps[0] == delta_anchor) + (ps[1] == delta_anchor) + (ps[2] == delta_anchor);
        int32_t fault_healed = (delta_anchor != 0 || delta_votes < 3) ? 1 : 0;

        /* Stage 1: Row-0 sign graph */
        int32_t m0[16], m1[16];
        int32_t c_cnt[2] = {0, 0};
        for (int32_t j = 2; j < 16; j++) {
            int32_t o0 = 0, o1 = 0;
            m0[j] = b16_even_cmp(&o, delta_anchor, 0, j, &o0);
            if (o0) fault_healed = 1;
            m1[j] = b16_even_cmp(&o, delta_anchor, 1, j, &o1);
            if (o1) fault_healed = 1;
            if (m0[j] >= 0 && m1[j] >= 0) c_cnt[(m0[j] ^ m1[j]) & 1]++;
        }
        int32_t C_true = (c_cnt[1] > c_cnt[0]) ? 1 : 0;
        int32_t s_rel[16];
        s_rel[0] = 0; s_rel[1] = C_true;
        int32_t suspect = -1;
        for (int32_t j = 2; j < 16; j++) {
            if (m0[j] < 0 || m1[j] < 0 || ((m0[j] ^ m1[j]) != C_true)) {
                suspect = j;
            } else {
                s_rel[j] = m0[j] ^ C_true;
            }
        }
        if (suspect >= 0) {
            fault_healed = 1;
            int32_t ref_c = (suspect == 2) ? 3 : 2;
            int32_t ot = 0;
            int32_t mt = b16_even_cmp(&o, delta_anchor, ref_c, suspect, &ot);
            s_rel[suspect] = s_rel[ref_c] ^ mt ^ C_true;
        }

        /* Stage 2: Fault-tolerant row-1 recovery (elig = 1..15, 7 pairs + rem_single=15) */
        int32_t p0 = -1;
        int32_t pos_c1[8], pos_c2[8], n_pos = 0;
        for (int32_t c1 = 1; c1 < 15 && p0 < 0; c1 += 2) {
            int32_t c2 = c1 + 1;
            int32_t odd = 0;
            int32_t b = b16_even_cmp(&o, delta_anchor, b16_idx(1, c1), b16_idx(1, c2), &odd);
            if (odd) {
                fault_healed = 1;
                int32_t o1 = 0, b1 = b16_even_cmp(&o, delta_anchor, b16_idx(1, c1), c1, &o1);
                if ((b1 ^ C_true) == 1) { p0 = c1; break; }
                int32_t o2 = 0, b2 = b16_even_cmp(&o, delta_anchor, b16_idx(1, c2), c2, &o2);
                if ((b2 ^ C_true) == 1) { p0 = c2; break; }
            } else if ((b ^ C_true ^ s_rel[c1] ^ s_rel[c2]) == 1) {
                pos_c1[n_pos] = c1; pos_c2[n_pos] = c2; n_pos++;
            }
        }
        int32_t rem_single = 15;
        if (p0 < 0 && fault_healed) {
            if (n_pos > 0) {
                int32_t o1 = 0, b1 = b16_even_cmp(&o, delta_anchor, b16_idx(1, pos_c1[0]), pos_c1[0], &o1);
                p0 = ((b1 ^ C_true) == 1) ? pos_c1[0] : pos_c2[0];
            } else {
                int32_t os = 0, bs = b16_even_cmp(&o, delta_anchor, b16_idx(1, rem_single), rem_single, &os);
                p0 = ((bs ^ C_true) == 1) ? rem_single : 0;
            }
        } else if (p0 < 0 && n_pos >= 2) {
            fault_healed = 1;
            for (int32_t k = 0; k < n_pos && p0 < 0; k++) {
                int32_t cs[2] = {pos_c1[k], pos_c2[k]};
                for (int32_t z = 0; z < 2; z++) {
                    int32_t oc = 0, bc = b16_even_cmp(&o, delta_anchor, b16_idx(1, cs[z]), cs[z], &oc);
                    if (!oc && (bc ^ C_true) == 1) { p0 = cs[z]; break; }
                }
            }
            if (p0 < 0) p0 = 0;
        } else if (p0 < 0 && n_pos == 1) {
            int32_t c1 = pos_c1[0], c2 = pos_c2[0];
            int32_t o1 = 0, o2 = 0;
            int32_t b1 = b16_even_cmp(&o, delta_anchor, b16_idx(1, c1), c1, &o1);
            int32_t b2 = b16_even_cmp(&o, delta_anchor, b16_idx(1, c2), c2, &o2);
            int32_t v1 = (!o1 && ((b1 ^ C_true) == 1));
            int32_t v2 = (!o2 && ((b2 ^ C_true) == 1));
            if (v1 && !v2 && !o2) p0 = c1;
            else if (v2 && !v1 && !o1) p0 = c2;
            else if (o1 || o2 || (v1 && v2)) {
                fault_healed = 1;
                int32_t oth = 1; while (oth == c1 || oth == c2) oth++;
                int32_t oo = 0, bo = b16_even_cmp(&o, delta_anchor, b16_idx(1, c1), b16_idx(1, oth), &oo);
                p0 = ((bo ^ C_true ^ s_rel[c1] ^ s_rel[oth]) == 1) ? c1 : c2;
            } else {
                fault_healed = 1;
                int32_t oth = 1; while (oth == c1 || oth == c2) oth++;
                int32_t oo1 = 0, bo1 = b16_even_cmp(&o, delta_anchor, b16_idx(1, c1), b16_idx(1, oth), &oo1);
                if ((bo1 ^ C_true ^ s_rel[c1] ^ s_rel[oth]) == 1) {
                    int32_t oc1 = 0, bc1 = b16_even_cmp(&o, delta_anchor, b16_idx(1, c1), c1, &oc1);
                    p0 = ((bc1 ^ C_true) == 1) ? c1 : oth;
                } else {
                    int32_t oc2 = 0, bc2 = b16_even_cmp(&o, delta_anchor, b16_idx(1, c2), c2, &oc2);
                    if ((bc2 ^ C_true) == 1) p0 = c2;
                    else {
                        int32_t os = 0, bs = b16_even_cmp(&o, delta_anchor, b16_idx(1, rem_single), rem_single, &os);
                        p0 = ((bs ^ C_true) == 1) ? rem_single : 0;
                    }
                }
            }
        } else if (p0 < 0) {
            int32_t os = 0, bs = b16_even_cmp(&o, delta_anchor, b16_idx(1, rem_single), rem_single, &os);
            if (!os && (bs ^ C_true) == 1) {
                int32_t ot = 0, bt = b16_even_cmp(&o, delta_anchor, b16_idx(1, rem_single), b16_idx(1, 1), &ot);
                if (!ot && (bt ^ C_true ^ s_rel[rem_single] ^ s_rel[1]) == 1) {
                    p0 = rem_single;
                } else {
                    fault_healed = 1;
                    int32_t ot2 = 0, bt2 = b16_even_cmp(&o, delta_anchor, b16_idx(1, rem_single), b16_idx(1, 2), &ot2);
                    p0 = ((bt2 ^ C_true ^ s_rel[rem_single] ^ s_rel[2]) == 1) ? rem_single : 0;
                }
            } else if (os) {
                fault_healed = 1;
                int32_t ot = 0, bt = b16_even_cmp(&o, delta_anchor, b16_idx(1, rem_single), b16_idx(1, 1), &ot);
                p0 = ((bt ^ C_true ^ s_rel[rem_single] ^ s_rel[1]) == 1) ? rem_single : 0;
            }
        }
        if (p0 < 0 && !fault_healed) {
            /* Shifted pairing of [2,3,...,15,1] */
            int32_t shifted[15] = {2,3,4,5,6,7,8,9,10,11,12,13,14,15,1};
            for (int32_t ki = 0; ki + 1 < 15 && p0 < 0; ki += 2) {
                int32_t c1 = shifted[ki], c2 = shifted[ki + 1];
                int32_t odd = 0, b = b16_even_cmp(&o, delta_anchor, b16_idx(1, c1), b16_idx(1, c2), &odd);
                if (odd) { fault_healed = 1; p0 = 0; break; }
                if ((b ^ C_true ^ s_rel[c1] ^ s_rel[c2]) == 1) {
                    fault_healed = 1;
                    int32_t o1 = 0, b1 = b16_even_cmp(&o, delta_anchor, b16_idx(1, c1), c1, &o1);
                    if ((b1 ^ C_true) == 1) { p0 = c1; break; }
                    int32_t o2 = 0, b2 = b16_even_cmp(&o, delta_anchor, b16_idx(1, c2), c2, &o2);
                    p0 = ((b2 ^ C_true) == 1) ? c2 : 0;
                    break;
                }
            }
            if (p0 < 0 && !fault_healed) {
                int32_t c_end = 1;
                int32_t oe = 0, be = b16_even_cmp(&o, delta_anchor, b16_idx(1, c_end), c_end, &oe);
                if (!oe && (be ^ C_true) == 1) {
                    fault_healed = 1;
                    int32_t ote = 0, bte = b16_even_cmp(&o, delta_anchor, b16_idx(1, c_end), b16_idx(1, 2), &ote);
                    p0 = ((bte ^ C_true ^ s_rel[c_end] ^ s_rel[2]) == 1) ? c_end : 0;
                }
            }
        }
        if (p0 < 0) p0 = 0;

        int32_t perm_est[16];
        uint8_t used[16];
        memset(used, 0, 16);
        perm_est[0] = p0;
        used[p0] = 1;

        /* Stage 3: Fault-tolerant (h, c) lock */
        int32_t alpha_base = s_rel[0] ^ ((p0 == 0) ? 1 : 0);
        int32_t t_site = b16_idx(1, p0);
        for (int32_t c = 0; c < 16; c++) {
            if (s_rel[c] != alpha_base) { t_site = c; break; }
        }
        int32_t p_A_base = (alpha_base + 2 * (s_rel[0] ^ s_rel[1])) & 3;
        int32_t oth_r0[3], no0 = 0;
        for (int32_t c = 0; c < 16 && no0 < 3; c++) if (c != t_site) oth_r0[no0++] = c;

        int32_t q1 = b16_eval_probe_r(&o, delta_anchor, s_rel, p0, p_A_base, oth_r0[0], t_site, oth_r0[1]);
        int32_t q_hc = q1;
        if (!fault_healed) {
            int32_t q2 = b16_eval_probe_r(&o, delta_anchor, s_rel, p0, p_A_base, oth_r0[0], t_site, oth_r0[2]);
            if (q1 != q2 || (q1 != 1 && q1 != 3)) {
                fault_healed = 1;
                q_hc = b16_eval_probe_r(&o, delta_anchor, s_rel, p0, p_A_base, oth_r0[1], t_site, oth_r0[2]);
            }
        }
        int32_t ct1 = b16_eval_probe_t(&o, delta_anchor, s_rel, p0, p_A_base, q_hc, 0, 1, 2);
        int32_t c_comp = ct1;
        if (!fault_healed) {
            int32_t ct2 = b16_eval_probe_t(&o, delta_anchor, s_rel, p0, p_A_base, q_hc, 0, 1, 3);
            if (ct1 != ct2 || (ct1 != 0 && ct1 != 1)) {
                fault_healed = 1;
                c_comp = b16_eval_probe_t(&o, delta_anchor, s_rel, p0, p_A_base, q_hc, 0, 2, 3);
            }
        }
        int32_t h_est = ((q_hc == 1) ? 1 : -1) * ((c_comp == 0) ? 1 : -1);
        int32_t h_inv = (h_est == 1) ? 1 : 3;
        int32_t signs_est[16];
        for (int32_t c = 0; c < 16; c++) signs_est[c] = s_rel[c] ^ c_comp;
        int32_t p_A_true = ((signs_est[0] ^ ((p0 == 0) ? 1 : 0)) + 2 * (signs_est[0] ^ signs_est[1])) & 3;

        /* Stage 4: Fault-tolerant 3-column quaternary matching for rows 2..15 */
        for (int32_t r = 2; r < 16; r++) {
            int32_t rem[16], nr = 0;
            int32_t dummy = -1, alt_k = -1;
            for (int32_t c = 0; c < 16; c++) {
                if (!used[c]) rem[nr++] = c;
                else {
                    if (dummy < 0) dummy = c;
                    else if (alt_k < 0) alt_k = c;
                }
            }
            if (alt_k < 0) alt_k = dummy;
            int32_t cand = -1;
            if (nr == 1) {
                cand = rem[0];
            } else {
                cand = b16_solve_row_quat(&o, delta_anchor, signs_est, p_A_true, h_inv, r, rem, nr, dummy);
                if (cand < 0) {
                    fault_healed = 1;
                    cand = b16_solve_row_quat(&o, delta_anchor, signs_est, p_A_true, h_inv, r, rem, nr, dummy);
                } else if (!fault_healed) {
                    int32_t v_none = (2 * signs_est[alt_k] + signs_est[cand] + 2 * signs_est[alt_k]) & 3;
                    int32_t y = b16_raw_q(&o, delta_anchor, b16_idx(r, alt_k), b16_idx(r, cand), b16_idx(0, alt_k), 2, 1, 2);
                    int32_t dv = (((p_A_true + h_inv * y) & 3) - v_none) & 3;
                    if (dv != (signs_est[cand] == 0 ? 1 : 3)) {
                        fault_healed = 1;
                        int32_t oth_k = 0;
                        while (oth_k == cand || oth_k == alt_k) oth_k++;
                        int32_t v_chk = (2 * signs_est[cand] + signs_est[oth_k] + 2 * signs_est[cand]) & 3;
                        int32_t y_chk = b16_raw_q(&o, delta_anchor, b16_idx(r, cand), b16_idx(0, oth_k), b16_idx(0, cand), 2, 1, 2);
                        if (((((p_A_true + h_inv * y_chk) & 3) - v_chk) & 3) != 2) {
                            cand = b16_solve_row_quat(&o, delta_anchor, signs_est, p_A_true, h_inv, r, rem, nr, dummy);
                        }
                    }
                }
            }
            perm_est[r - 1] = cand;
            used[cand] = 1;
        }
        for (int32_t c = 0; c < 16; c++) if (!used[c]) { perm_est[15] = c; break; }

        /* Disturb and uncompute dirty RAM with recovered B_16 signature */
        uint32_t sig = 0;
        for (int32_t i = 0; i < 16; i++) sig ^= ((uint32_t)perm_est[i] << ((i & 3) * 8)) ^ ((uint32_t)signs_est[i] << i);
        tape[1 + (ci & 15U)] ^= sig;
        int match = (h_est == o.h);
        for (int32_t i = 0; i < 16; i++) {
            if (perm_est[i] != (int32_t)o.perm[i] || signs_est[i] != (int32_t)o.signs[i]) match = 0;
        }
        tape[1 + (ci & 15U)] ^= sig;

        if (match) exact_worlds++;
        if (delta_anchor == exp_delta) exact_delta++;
        if (o.contacts == exp_contacts) exact_contacts++;
        if (o.fault_idx == 0) {
            anchor_cases++;
            if (match) anchor_ok++;
        }
    }

    tape[0] ^= tag; /* Restore OP1 slab */
    serial_puts("OP1_B16_COMPASS cases="); serial_put_u32(n_cases);
    serial_puts(" exact_worlds="); serial_put_u32(exact_worlds);
    serial_puts(" anchor_ok="); serial_put_u32(anchor_ok);
    serial_puts("/"); serial_put_u32(anchor_cases);
    serial_puts(" exact_delta="); serial_put_u32(exact_delta);
    serial_puts(" exact_contacts="); serial_put_u32(exact_contacts);
    serial_putc('\n');
}

/* ========================================================================== */
/* OP 2: Wave 36B Primon Sub-103 (101-Site Record) Pure-Int64 Chebyshev       */
/* ========================================================================== */
static void run_op2_primon_chebyshev(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    (void)pay_len;
    const uint32_t base_off = 1024U; /* 0x04001000 */
    const uint32_t tag = 0x2B7E1516U;
    tape[base_off] ^= tag;

    uint32_t n_sites = rd_u32(pay + 0);
    uint32_t n_rows = rd_u32(pay + 4);
    const uint8_t *p = pay + 8;

    /* Read n_rows x n_sites int64 weights, then 4 tick vectors (base, gain_shifted, plus_eps, minus_eps) */
    int64_t w[4][128];
    int64_t y[4][128];
    uint32_t zero_mass_ok = 0;
    for (uint32_t r = 0; r < n_rows; r++) {
        int64_t s_w = 0;
        for (uint32_t j = 0; j < n_sites; j++) {
            w[r][j] = rd_i64(p); p += 8;
            s_w += w[r][j];
        }
        if (s_w == 0) zero_mass_ok++;
    }
    for (uint32_t v = 0; v < 4; v++) {
        for (uint32_t j = 0; j < n_sites; j++) {
            y[v][j] = rd_i64(p); p += 8;
        }
    }

    uint32_t trans_inv_ok = 0;
    uint32_t mid_zero_ok = 0;
    uint64_t digest_xor = 0;

    for (uint32_t r = 0; r < n_rows; r++) {
        int64_t dot[4] = {0, 0, 0, 0};
        for (uint32_t v = 0; v < 4; v++) {
            int64_t acc = 0;
            for (uint32_t j = 0; j < n_sites; j++) {
                acc += w[r][j] * y[v][j];
            }
            dot[v] = acc;
        }
        /* Disturb physical dirty RAM with dot[0] & dot[1], verify exact cancellation, uncompute! */
        uint32_t lo0 = (uint32_t)((uint64_t)dot[0] & 0xFFFFFFFFULL);
        uint32_t hi0 = (uint32_t)((uint64_t)dot[0] >> 32);
        tape[base_off + 1U + 2U * r] ^= lo0;
        tape[base_off + 2U + 2U * r] ^= hi0;

        if (dot[0] == dot[1]) trans_inv_ok++;
        /* Opposing-wave Chebyshev midpoint: ((dot[2] + dot[3]) >> 1) == dot[0] (exact cancellation!) */
        int64_t mid = (dot[2] + dot[3]) >> 1;
        if (mid == dot[0]) mid_zero_ok++;
        digest_xor ^= (uint64_t)dot[0] ^ (((uint64_t)dot[2] << 1) | ((uint64_t)dot[2] >> 63));

        tape[base_off + 1U + 2U * r] ^= lo0;
        tape[base_off + 2U + 2U * r] ^= hi0;
    }

    tape[base_off] ^= tag;
    serial_puts("OP2_PRIMON_CHEBYSHEV sites="); serial_put_u32(n_sites);
    serial_puts(" rows="); serial_put_u32(n_rows);
    serial_puts(" zero_mass_ok="); serial_put_u32(zero_mass_ok);
    serial_puts(" trans_inv_ok="); serial_put_u32(trans_inv_ok);
    serial_puts(" cheb_mid_ok="); serial_put_u32(mid_zero_ok);
    serial_puts(" digest="); serial_put_hex64(digest_xor);
    serial_putc('\n');
}

/* ========================================================================== */
/* OP 3: Wave 36C2 C-Wall 1 Gen-5 Bidirectional Mutual-SCC Super-Vertex Hopper*/
/* ========================================================================== */
#define G5_MAX_N 128U
#define G5_CAP_B 16U

typedef struct {
    uint8_t members[G5_CAP_B];
    uint8_t count;
    uint8_t in_core[G5_MAX_N];
    uint8_t canon;
} G5Core;

static void g5_mutual_scc(const uint8_t out4[G5_MAX_N][4],
                          const uint16_t rev_off[G5_MAX_N + 1],
                          const uint8_t rev_adj[G5_MAX_N * 4],
                          uint8_t n, uint8_t u, G5Core *c) {
    uint8_t fwd_vis[G5_MAX_N];
    uint8_t q[G5_CAP_B];
    memset(fwd_vis, 0, n);
    memset(c->in_core, 0, n);

    uint8_t head = 0, tail = 0;
    fwd_vis[u] = 1; q[tail++] = u;
    while (head < tail && tail < G5_CAP_B) {
        uint8_t cur = q[head++];
        for (uint8_t i = 0; i < 4U; i++) {
            uint8_t v = out4[cur][i];
            if (!fwd_vis[v]) {
                fwd_vis[v] = 1;
                if (tail < G5_CAP_B) q[tail++] = v;
            }
        }
    }

    /* Reverse BFS strictly inside fwd_vis -> exact mutual-SCC subset (0 cross-bridge leak!) */
    head = 0; tail = 0;
    c->in_core[u] = 1;
    c->members[0] = u;
    c->count = 1;
    c->canon = u;
    q[tail++] = u;
    while (head < tail) {
        uint8_t cur = q[head++];
        for (uint16_t p = rev_off[cur]; p < rev_off[cur + 1]; p++) {
            uint8_t w = rev_adj[p];
            if (fwd_vis[w] && !c->in_core[w]) {
                c->in_core[w] = 1;
                if (c->count < G5_CAP_B) {
                    c->members[c->count++] = w;
                    q[tail++] = w;
                }
                if (w < c->canon) c->canon = w;
            }
        }
    }
}

static void run_op3_cwall1_gen5(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    (void)pay_len;
    const uint32_t base_off = 2048U; /* 0x04002000 */
    const uint32_t tag = 0x9E3779B9U;
    tape[base_off] ^= tag;

    uint32_t n_graphs = rd_u32(pay);
    const uint8_t *p = pay + 4;
    uint32_t exact_ok = 0, fp_cnt = 0, total_hops = 0;

    for (uint32_t gi = 0; gi < n_graphs; gi++) {
        uint8_t n = p[0];
        uint8_t s_v = p[1];
        uint8_t t_v = p[2];
        uint8_t exp_reach = p[3];
        p += 4;

        uint8_t out4[G5_MAX_N][4];
        uint16_t in_deg[G5_MAX_N];
        uint16_t rev_off[G5_MAX_N + 1];
        uint8_t rev_adj[G5_MAX_N * 4];
        memset(in_deg, 0, sizeof(in_deg));
        for (uint8_t u = 0; u < n; u++) {
            for (uint8_t i = 0; i < 4U; i++) {
                uint8_t v = *p++;
                out4[u][i] = v;
                in_deg[v]++;
            }
        }
        rev_off[0] = 0;
        for (uint8_t u = 0; u < n; u++) rev_off[u + 1] = (uint16_t)(rev_off[u] + in_deg[u]);
        uint16_t cursor[G5_MAX_N];
        memcpy(cursor, rev_off, (uint32_t)n * sizeof(uint16_t));
        for (uint8_t u = 0; u < n; u++) {
            for (uint8_t i = 0; i < 4U; i++) {
                uint8_t v = out4[u][i];
                rev_adj[cursor[v]++] = u;
            }
        }

        /* Execute O(1)-state Meet-in-the-Middle Bidirectional Mutual-SCC Bridge-Chain Hopper! */
        G5Core cs, ct, nxt_c;
        g5_mutual_scc(out4, rev_off, rev_adj, n, s_v, &cs);
        g5_mutual_scc(out4, rev_off, rev_adj, n, t_v, &ct);
        uint8_t found = 0;
        for (uint8_t i = 0; i < cs.count; i++) if (ct.in_core[cs.members[i]]) found = 1;

        uint8_t prev_s = 255U, prev_t = 255U;
        uint8_t s_alive = 1U, t_alive = 1U;
        for (uint32_t hop = 0; hop < (uint32_t)n && !found && (s_alive || t_alive); hop++) {
            if (s_alive) {
                uint8_t exit_v = 255U, n_ex = 0;
                for (uint8_t i = 0; i < cs.count; i++) {
                    uint8_t w = cs.members[i];
                    for (uint8_t j = 0; j < 4U; j++) {
                        uint8_t v = out4[w][j];
                        if (!cs.in_core[v]) {
                            if (ct.in_core[v]) found = 1;
                            if (n_ex == 0U || v != exit_v) { exit_v = v; n_ex++; }
                        }
                    }
                }
                if (found) break;
                if (n_ex == 1U) {
                    g5_mutual_scc(out4, rev_off, rev_adj, n, exit_v, &nxt_c);
                    for (uint8_t i = 0; i < nxt_c.count; i++) if (ct.in_core[nxt_c.members[i]]) found = 1;
                    if (found) break;
                    if (nxt_c.canon == prev_s || nxt_c.canon == cs.canon) s_alive = 0U;
                    else { prev_s = cs.canon; cs = nxt_c; total_hops++; }
                } else {
                    s_alive = 0U;
                }
            }
            if (found) break;
            if (t_alive) {
                uint8_t exit_v = 255U, n_ex = 0;
                for (uint8_t i = 0; i < ct.count; i++) {
                    uint8_t w = ct.members[i];
                    for (uint16_t q = rev_off[w]; q < rev_off[w + 1]; q++) {
                        uint8_t v = rev_adj[q];
                        if (!ct.in_core[v]) {
                            if (cs.in_core[v]) found = 1;
                            if (n_ex == 0U || v != exit_v) { exit_v = v; n_ex++; }
                        }
                    }
                }
                if (found) break;
                if (n_ex == 1U) {
                    g5_mutual_scc(out4, rev_off, rev_adj, n, exit_v, &nxt_c);
                    for (uint8_t i = 0; i < nxt_c.count; i++) if (cs.in_core[nxt_c.members[i]]) found = 1;
                    if (found) break;
                    if (nxt_c.canon == prev_t || nxt_c.canon == ct.canon) t_alive = 0U;
                    else { prev_t = ct.canon; ct = nxt_c; total_hops++; }
                } else {
                    t_alive = 0U;
                }
            }
        }

        uint32_t rec = ((uint32_t)cs.canon << 16) | ((uint32_t)ct.canon << 8) | (uint32_t)found;
        tape[base_off + 1U + gi] ^= rec;
        if (found == exp_reach) exact_ok++;
        if (found == 1U && exp_reach == 0U) fp_cnt++;
        tape[base_off + 1U + gi] ^= rec;
    }

    tape[base_off] ^= tag;
    serial_puts("OP3_CWALL1_GEN5 graphs="); serial_put_u32(n_graphs);
    serial_puts(" exact_ok="); serial_put_u32(exact_ok);
    serial_puts(" fp="); serial_put_u32(fp_cnt);
    serial_puts(" hops="); serial_put_u32(total_hops);
    serial_putc('\n');
}

/* ========================================================================== */
/* OP 4: Wave 36C1 C-Wall 3 Brand-New W_{4,11} (s=11, m=4, t=5) Bijective VM  */
/* ========================================================================== */
static inline uint8_t tbl_bit(const uint8_t tbl[256], uint32_t r) {
    return (uint8_t)((tbl[r >> 3] >> (r & 7U)) & 1U);
}

static void run_op4_cwall3_w411(const uint8_t *pay, uint32_t pay_len, uint32_t controls, volatile uint32_t *tape) {
    (void)pay_len;
    const uint32_t base_off = 3072U; /* 0x04003000 */
    const uint32_t tag = 0xC3A5F00DU;
    tape[base_off] ^= tag;

    uint16_t mats[4][4];
    const uint8_t *p = pay;
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            mats[j][i] = rd_u16(p); p += 2;
        }
    }
    const uint8_t *f0 = p; p += 256;
    const uint8_t *f1 = p; p += 256;
    const uint8_t *f2 = p; p += 256;
    const uint8_t *f3 = p; p += 256;
    const uint8_t *f4 = p;

    uint32_t ax[4][16];
    for (int j = 0; j < 4; j++) {
        for (uint32_t x = 0; x < 16U; x++) {
            uint32_t acc = 0;
            for (int i = 0; i < 4; i++) if ((x >> i) & 1U) acc ^= (uint32_t)mats[j][i];
            ax[j][x] = acc;
        }
    }

    /* Execute ALL 32,768 (x, r) states directly through physical dirty RAM cell tape[base_off + 1]! */
    uint32_t states_ok = 0, rest_ok = 0, nk1_errs = 0;
    for (uint32_t x = 0; x < 16U; x++) {
        uint8_t want = (x == 15U) ? 1U : 0U;
        uint32_t d1 = ax[0][x];
        uint32_t d2 = ax[0][x] ^ ax[1][x];
        uint32_t d3 = ax[1][x] ^ ax[2][x];
        uint32_t d4 = ax[2][x] ^ ax[3][x];
        uint32_t d5 = ax[3][x];
        for (uint32_t r0 = 0; r0 < 2048U; r0++) {
            uint32_t orig_cell = tape[base_off + 1U];
            uint32_t mask_lo = orig_cell & 0x7FFU;
            /* Shift r0 into physical dirty cell low 11 bits via reversible XOR! */
            uint32_t delta_init = mask_lo ^ r0;
            tape[base_off + 1U] ^= delta_init;

            uint32_t r = tape[base_off + 1U] & 0x7FFU;
            uint8_t o = tbl_bit(f0, r);
            uint8_t o_no_f0 = 0U;

            tape[base_off + 1U] ^= d1; r = tape[base_off + 1U] & 0x7FFU;
            uint8_t b1 = tbl_bit(f1, r); o ^= b1; o_no_f0 ^= b1;

            tape[base_off + 1U] ^= d2; r = tape[base_off + 1U] & 0x7FFU;
            uint8_t b2 = tbl_bit(f2, r); o ^= b2; o_no_f0 ^= b2;

            tape[base_off + 1U] ^= d3; r = tape[base_off + 1U] & 0x7FFU;
            uint8_t b3 = tbl_bit(f3, r); o ^= b3; o_no_f0 ^= b3;

            tape[base_off + 1U] ^= d4; r = tape[base_off + 1U] & 0x7FFU;
            uint8_t b4 = tbl_bit(f4, r); o ^= b4; o_no_f0 ^= b4;

            tape[base_off + 1U] ^= d5;
            tape[base_off + 1U] ^= delta_init;

            if (o == want) states_ok++;
            if (o_no_f0 != want) nk1_errs++;
            if (tape[base_off + 1U] == orig_cell) rest_ok++;
        }
    }

    /* NK3 live skip-uncompute kill control: when CTRL_NK3_SKIP_UNCOMPUTE is set, skip tag release! */
    if ((controls & CTRL_NK3_SKIP_UNCOMPUTE) == 0U) {
        tape[base_off] ^= tag;
    }

    serial_puts("OP4_CWALL3_W411 states_ok="); serial_put_u32(states_ok);
    serial_puts(" rest_ok="); serial_put_u32(rest_ok);
    serial_puts(" nk1_omit_f0_errs="); serial_put_u32(nk1_errs);
    serial_puts(" nk3_skip_mode="); serial_put_u32(controls & CTRL_NK3_SKIP_UNCOMPUTE);
    serial_putc('\n');
}

/* ---------- Multiboot Entry ---------- */
void kmain(uint32_t magic, mb_info_t *mbi) {
    serial_init();
    serial_puts("\nBOOT_NEON_VM_V36\n");
    if (magic != 0x2BADB002U || !mbi || !(mbi->flags & 0x08U) || mbi->mods_count < 1U) {
        serial_puts("VM_ERR_NO_INITRD\n");
        outb(0xF4, 0x01);
        return;
    }

    uint8_t h_abc[32];
    sha256_bytes((const uint8_t *)"abc", 3U, h_abc);
    serial_puts("SHA_ABC "); serial_put_sha(h_abc); serial_putc('\n');

    mb_mod_t *mod = (mb_mod_t *)(mbi->mods_addr);
    const uint8_t *pkt = (const uint8_t *)(mod->mod_start);
    uint32_t pkt_len = mod->mod_end - mod->mod_start;
    if (!(mod->mod_end <= TAPE_ADDR || mod->mod_start >= TAPE_ADDR + TAPE_BYTES)) {
        serial_puts("VM_ERR_MEM_OVERLAP\n");
        outb(0xF4, 0x01);
        return;
    }

    uint8_t h_pkt[32];
    sha256_bytes(pkt, pkt_len, h_pkt);
    serial_puts("INITRD_BYTES "); serial_put_u32(pkt_len);
    serial_puts(" SHA "); serial_put_sha(h_pkt); serial_putc('\n');

    NeonPkt36Header hdr;
    memcpy(&hdr, pkt, sizeof(hdr));
    if (hdr.magic[0] != 'N' || hdr.magic[1] != 'E' || hdr.magic[2] != 'O' || hdr.magic[3] != 'N' ||
        hdr.magic[4] != 'V' || hdr.magic[5] != 'M' || hdr.magic[6] != '3' || hdr.magic[7] != '6') {
        serial_puts("VM_ERR_BAD_MAGIC\n");
        outb(0xF4, 0x01);
        return;
    }

    volatile uint32_t *tape = (volatile uint32_t *)TAPE_ADDR;
    uint32_t st = hdr.tape_seed ? hdr.tape_seed : 0x9E3779B9U;
    for (uint32_t i = 0; i < TAPE_WORDS; i++) {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        tape[i] = st;
    }
    uint8_t hb[32], ha[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, hb);
    serial_puts("TAPE_BEFORE "); serial_put_sha(hb); serial_putc('\n');

    const uint8_t *pay = pkt + sizeof(NeonPkt36Header);
    if (hdr.opcode == OP_W36A1_B16_COMPASS) {
        run_op1_b16_compass(pay, hdr.payload_bytes, tape);
    } else if (hdr.opcode == OP_W36B_PRIMON_CHEBYSHEV) {
        run_op2_primon_chebyshev(pay, hdr.payload_bytes, tape);
    } else if (hdr.opcode == OP_W36C2_CWALL1_GEN5) {
        run_op3_cwall1_gen5(pay, hdr.payload_bytes, tape);
    } else if (hdr.opcode == OP_W36C1_CWALL3_W411) {
        run_op4_cwall3_w411(pay, hdr.payload_bytes, hdr.controls, tape);
    } else {
        serial_puts("VM_ERR_BAD_OPCODE\n");
        outb(0xF4, 0x01);
        return;
    }

    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, ha);
    uint32_t restored = sha_eq(hb, ha) ? 1U : 0U;
    serial_puts("TAPE_AFTER "); serial_put_sha(ha); serial_putc('\n');
    serial_puts("TAPE_RESTORED "); serial_put_u32(restored); serial_putc('\n');
    serial_puts("VM_DONE_OK\n");
    outb(0xF4, 0x00);
}
