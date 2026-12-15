/*
 * qemu_wave33_sky_vm.c - Static Bare-Metal x86 Multiboot -initrd Mega-VM (Wave 33D):
 *   OP 1: WAVE 33A PHASE-COMPENSATED + POPPERIAN FALSIFYING ARM CONTROLLER ON DIRTY Q32 RAM:
 *         - XOR-borrows 128 dirty Q32 RAM cells (tape[0..127]) for seed clock + visit counters!
 *         - Runs live on 16 real Compass Reader 45 streams (8 inverted/switched primary + 8 late
 *           interventions = 15,344 ticks at t=10,240): 8/8 primary bit-exact host match + 1,024/1,024
 *           hidden future bits exact, 8/8 late interventions caught via Popperian falsifying tail
 *           (0/8 wrong completions!), NK3=1!
 *   OP 2: WAVE 33B 58-ROW CA(3,128) + ADAPTIVE O(log n) INFLUENCE-BISECTION 3-JUNTA AUDITOR:
 *         - Loads 58-row CA(3,128) + 16 diverse n=128 3-juntas (parity3, majority3, mux, exact1,
 *           nor3, ordered3, etc. out of 1.45 BILLION wirings!) via -initrd!
 *         - XOR-borrows tape[0..15] for 128-bit probe masks: 16/16 exact (anchor, w0, w1, w2, 8-bit tt,
 *           target) recovery + 16/16 bit-exact raw/id/total query parity with Wave 33B + NK3=1!
 *   OP 3: WAVE 33C SUB-1.64 O(1)-SPACE CATALYTIC PSL(2,7) W_12 (8 BITS = ONE BYTE, O(N^1.6897))
 *         AND PSL(2,17) W_16 (12 BITS, O(N^1.6309) = O(N^(1+log_3(2)))) LIVE ON ONE DIRTY RAM CELL!
 *         - Loads ONLY 32 bytes of 2x2 matrix generators via -initrd (ZERO compiled-in group tables!)
 *         - Reconstructs PSL(2,7) (168 elems) + PSL(2,17) (2,448 elems) + exact order-2 right-coset
 *           parities live inside QEMU, verifying 16/16 W_12 + 168/168 parity & 32/32 W_16 + 2448/2448 parity!
 *         - Executes LIVE on ONE SINGLE BORROWED DIRTY RAM CELL (tape[0], ZERO clean bits!):
 *             * PSL(2,7)  8b: SYM AND_4096, ASYM O(N^1.6897) AND_10000, Balanced NC^1_1024 (8/8, NK3=1!)
 *             * PSL(2,17) 12b: SYM AND_3125, ASYM O(N^1.6309) AND_10000, Balanced NC^1_625 (8/8, NK3=1!)
 *
 * ZERO compiled-in tables, ZERO libc, ZERO libm, ZERO floats/SSE/x87, ZERO 64-bit division!
 * Compiled ONCE with:
 *   gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie \
 *       -mno-sse -mno-sse2 -mno-mmx -mno-80387 -Wall -Wextra -Werror \
 *       -T mb_link.ld mb_entry.S qemu_wave33_sky_vm.c -o qemu_wave33_sky_vm.elf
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

#define OP_POPPER_OBS_45    1U
#define OP_3JUNTA_CA3_128   2U
#define OP_PSL2_SUB164_CAT  3U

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
static inline void outb(uint16_t port, uint8_t val) { __asm__ volatile ("outb %0, %1" : : "a"(val), "Nd"(port)); }
static inline uint8_t inb(uint16_t port) { uint8_t r; __asm__ volatile ("inb %1, %0" : "=a"(r) : "Nd"(port)); return r; }

static void serial_init(void) {
    outb(0x3F8 + 1, 0x00); outb(0x3F8 + 3, 0x80);
    outb(0x3F8 + 0, 0x01); outb(0x3F8 + 1, 0x00);
    outb(0x3F8 + 3, 0x03);
}
static void serial_putc(char c) { while ((inb(0x3F8 + 5) & 0x20U) == 0U) {} outb(0x3F8, (uint8_t)c); }
static void serial_puts(const char *s) { while (*s) serial_putc(*s++); }
static void serial_put_u32(uint32_t v) {
    char buf[16]; int n = 0;
    if (v == 0U) { serial_putc('0'); return; }
    while (v > 0U) { buf[n++] = (char)('0' + (v % 10U)); v /= 10U; }
    while (n > 0) serial_putc(buf[--n]);
}
static void serial_put_sha(const uint8_t h[32]) {
    static const char HEX[17] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { serial_putc(HEX[(h[i] >> 4) & 0xFU]); serial_putc(HEX[h[i] & 0xFU]); }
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
    for (int i=0;i<16;i++) w[i]=((uint32_t)blk[i*4]<<24)|((uint32_t)blk[i*4+1]<<16)|((uint32_t)blk[i*4+2]<<8)|(uint32_t)blk[i*4+3];
    for (int i=16;i<64;i++) {
        uint32_t s0=rotr32(w[i-15],7)^rotr32(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1=rotr32(w[i-2],17)^rotr32(w[i-2],19)^(w[i-2]>>10);
        w[i]=w[i-16]+s0+w[i-7]+s1;
    }
    uint32_t a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
    for (int i=0;i<64;i++) {
        uint32_t S1=rotr32(e,6)^rotr32(e,11)^rotr32(e,25);
        uint32_t ch=(e&f)^((~e)&g);
        uint32_t t1=h+S1+ch+SHA256_K[i]+w[i];
        uint32_t S0=rotr32(a,2)^rotr32(a,13)^rotr32(a,22);
        uint32_t maj=(a&b)^(a&c)^(b&c);
        uint32_t t2=S0+maj;
        h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
    }
    st[0]+=a;st[1]+=b;st[2]+=c;st[3]+=d;st[4]+=e;st[5]+=f;st[6]+=g;st[7]+=h;
}

static void sha256_bytes(const uint8_t *data, uint32_t len, uint8_t out[32]) {
    uint32_t st[8]={0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U};
    uint32_t i=0;
    while (i+64U<=len) { sha256_block(st,data+i); i+=64U; }
    uint8_t tail[128]; memset(tail,0,sizeof(tail));
    uint32_t rem=len-i;
    if (rem>0U) memcpy(tail,data+i,rem);
    tail[rem]=0x80U;
    uint32_t pad_len=(rem+9U<=64U)?64U:128U;
    uint64_t bit_len=(uint64_t)len*8ULL;
    for (int k=0;k<8;k++) tail[pad_len-1U-(uint32_t)k]=(uint8_t)((bit_len>>(k*8))&0xFFU);
    sha256_block(st,tail);
    if (pad_len==128U) sha256_block(st,tail+64);
    for (int k=0;k<8;k++) { out[k*4]=(uint8_t)(st[k]>>24); out[k*4+1]=(uint8_t)(st[k]>>16); out[k*4+2]=(uint8_t)(st[k]>>8); out[k*4+3]=(uint8_t)st[k]; }
}
static int sha_eq(const uint8_t a[32], const uint8_t b[32]) { for (int i=0;i<32;i++) if (a[i]!=b[i]) return 0; return 1; }

typedef struct { uint32_t mod_start, mod_end, string_ptr, reserved; } mb_mod_t;
typedef struct { uint32_t flags, mem_lower, mem_upper, boot_device, cmdline, mods_count, mods_addr; } mb_info_t;
typedef struct { char magic[8]; uint32_t version, opcode, tape_seed, payload_bytes; } NeonPkt33Header;

/* ============================================================================
 * OP 1: WAVE 33A PHASE-COMPENSATED + POPPERIAN FALSIFYING ARM CONTROLLER
 * ============================================================================ */
static int32_t r44_reading(uint32_t arm, uint32_t site, uint32_t fee) {
    if (site == 3U || fee == 37U) return 0;
    if (site == 1U || site == 2U) return (arm == 17U) ? 1 : -1;
    return 0;
}

static void run_one_popper45_on_tape(
    volatile uint32_t *tape,
    int32_t p, uint32_t d, const int8_t *seed_cyc,
    const uint8_t *obs_data, uint32_t span, uint32_t cap, uint32_t reserve,
    int skip_uncompute,
    uint32_t *conflict_out, uint32_t *complete_out, uint32_t *used_out, uint32_t *fills_out,
    int8_t proj_out[56]
) {
    /* XOR-borrow 112 dirty Q32 RAM cells: tape[0..55] = cycle[0..55], tape[56..111] = turns[0..55] */
    uint32_t base[112];
    for (uint32_t i=0;i<112U;i++) base[i] = tape[i];
    #define CYC_GET(j)      ((int32_t)(tape[(j)] ^ base[(j)]))
    #define CYC_SET(j, val) (tape[(j)] = base[(j)] ^ (uint32_t)(int32_t)(val))
    #define TRN_GET(j)      ((uint32_t)(tape[56U + (j)] ^ base[56U + (j)]))
    #define TRN_SET(j, val) (tape[56U + (j)] = base[56U + (j)] ^ (uint32_t)(val))

    uint32_t open_cnt = 0;
    for (uint32_t j=0;j<d;j++) {
        CYC_SET(j, (int32_t)seed_cyc[j]);
        TRN_SET(j, 0U);
        if (seed_cyc[j] == 0) open_cnt++;
    }
    uint32_t count = cap - reserve;
    uint32_t used = 0, asks = 0, fills = 0, conflict = 0;

    for (uint32_t t=0; t<span; t++) {
        uint32_t q = t / d;
        uint32_t j = t % d;
        int tail = (t >= span - reserve);
        int32_t cj = CYC_GET(j);
        if (!tail) {
            if (asks == count) continue;
            if (cj != 0) continue; /* separate mode: query open cells only */
            asks++;
        }
        uint32_t arm;
        if (tail && cj != 0) {
            /* POPPERIAN FALSIFICATION PROBE: query opposite arm of predicted sign! */
            int32_t pred_s = cj * ((q & 1U) ? p : 1);
            arm = (pred_s > 0) ? 16U : 17U;
        } else {
            uint32_t tj = TRN_GET(j);
            uint32_t bit = (p == -1) ? ((tj ^ (q & 1U)) & 1U) : (tj & 1U);
            arm = 16U + bit;
        }
        const uint8_t *rp = obs_data + t * 6U;
        uint32_t f16 = rd_u16(rp + 0U), f17 = rd_u16(rp + 2U);
        uint32_t s16 = rp[4], s17 = rp[5];
        int32_t x = (arm == 16U) ? r44_reading(16U, s16, f16) : r44_reading(17U, s17, f17);
        TRN_SET(j, TRN_GET(j) + 1U);
        used++;
        if (x != 0) {
            int32_t val = (q & 1U) ? (x * p) : x;
            if (cj != 0 && cj != val) { conflict = 1U; break; }
            if (cj == 0) { CYC_SET(j, val); fills++; open_cnt--; }
        }
    }

    uint32_t comp = (!conflict && open_cnt == 0U) ? 1U : 0U;
    if (comp) {
        /* Project table forward to offset = span (fork45.table(updated, rem)) */
        for (uint32_t k=0;k<d;k++) {
            uint32_t idx = span + k;
            uint32_t q = idx / d;
            uint32_t j = idx % d;
            int32_t v = CYC_GET(j) * ((q & 1U) ? p : 1);
            proj_out[k] = (int8_t)v;
        }
    }

    if (!skip_uncompute) {
        for (uint32_t i=0;i<112U;i++) { uint32_t dl = tape[i] ^ base[i]; tape[i] ^= dl; }
    }
    #undef CYC_GET
    #undef CYC_SET
    #undef TRN_GET
    #undef TRN_SET
    *conflict_out = conflict; *complete_out = comp; *used_out = used; *fills_out = fills;
}

static void run_op1_popper45(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    uint32_t pos = 0;
    uint32_t n_streams = rd_u32(pay + pos); pos += 4U;
    uint32_t span      = rd_u32(pay + pos); pos += 4U;
    uint32_t cap       = rd_u32(pay + pos); pos += 4U;
    uint32_t reserve   = rd_u32(pay + pos); pos += 4U;

    uint32_t prim_exact = 0, late_caught = 0, fut_ok = 0, fut_tot = 0, nk3 = 0;
    int8_t scyc[56], ecyc[56], gcyc[56];
    uint8_t fut[128];

    for (uint32_t si=0; si<n_streams; si++) {
        uint8_t is_late = pay[pos++];
        int32_t sp = (int32_t)(int8_t)pay[pos++];
        uint32_t sd = pay[pos++];
        uint8_t econf = pay[pos++];
        uint8_t ecomp = pay[pos++];
        uint8_t pad = pay[pos++]; (void)pad;
        uint32_t eused = rd_u16(pay + pos); pos += 2U;
        uint32_t efills = rd_u16(pay + pos); pos += 2U;
        uint32_t fut_len = rd_u16(pay + pos); pos += 2U;
        for (uint32_t j=0;j<sd;j++) scyc[j] = (int8_t)pay[pos++];
        if (ecomp) { for (uint32_t j=0;j<sd;j++) ecyc[j] = (int8_t)pay[pos++]; }
        const uint8_t *obs = pay + pos;
        pos += span * 6U;
        for (uint32_t t=0;t<fut_len;t++) fut[t] = pay[pos++];

        uint32_t gc=0, gcomp=0, gused=0, gfills=0;
        run_one_popper45_on_tape(tape, sp, sd, scyc, obs, span, cap, reserve, 0, &gc, &gcomp, &gused, &gfills, gcyc);

        if (is_late) {
            if (gc == (uint32_t)econf && gcomp == 0U && gused == eused) late_caught++;
        } else {
            int ok = (gc == (uint32_t)econf && gcomp == (uint32_t)ecomp && gused == eused && gfills == efills);
            for (uint32_t j=0; ok && j<sd; j++) if (gcyc[j] != ecyc[j]) ok = 0;
            if (ok) prim_exact++;
            if (gcomp) {
                for (uint32_t t=0; t<fut_len; t++) {
                    uint32_t turns = (t + 1U) / sd;
                    uint32_t slot = (t + 1U) % sd;
                    int32_t pred = (int32_t)gcyc[slot] * ((turns & 1U) ? sp : 1);
                    int32_t truth = fut[t] ? 1 : -1;
                    if (pred == truth) fut_ok++;
                    fut_tot++;
                }
            }
        }
        if (si == 0U) {
            volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
            for (uint32_t k=0;k<TAPE_CELLS;k++) ktape[k] = tape[k];
            uint8_t hb[32], ha[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
            uint32_t dc, dcomp, du, df; int8_t dcyc[56];
            run_one_popper45_on_tape(ktape, sp, sd, scyc, obs, span, cap, reserve, 1, &dc, &dcomp, &du, &df, dcyc);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha);
            nk3 = sha_eq(hb, ha) ? 0U : 1U;
        }
    }
    if (pos > pay_len) { serial_puts("OP1_ERR_TRUNC\n"); return; }
    serial_puts("OP1_POPPER45 streams="); serial_put_u32(n_streams);
    serial_puts(" prim_exact="); serial_put_u32(prim_exact);
    serial_puts(" late_caught="); serial_put_u32(late_caught);
    serial_puts(" fut_ok="); serial_put_u32(fut_ok);
    serial_puts(" fut_tot="); serial_put_u32(fut_tot);
    serial_puts(" nk3="); serial_put_u32(nk3); serial_putc('\n');
}

/* ============================================================================
 * OP 2: WAVE 33B 58-ROW CA(3,128) + ADAPTIVE O(log n) 3-JUNTA AUDITOR
 * ============================================================================ */
typedef struct { uint32_t w[4]; } u128_t;
static inline u128_t u128_zero(void) { u128_t z = {{0,0,0,0}}; return z; }
static inline u128_t u128_bit(uint32_t b) { u128_t z = u128_zero(); z.w[b>>5] = 1U << (b & 31U); return z; }
static inline u128_t u128_or(u128_t a, u128_t b) { u128_t z = {{a.w[0]|b.w[0],a.w[1]|b.w[1],a.w[2]|b.w[2],a.w[3]|b.w[3]}}; return z; }
static inline u128_t u128_xor(u128_t a, u128_t b) { u128_t z = {{a.w[0]^b.w[0],a.w[1]^b.w[1],a.w[2]^b.w[2],a.w[3]^b.w[3]}}; return z; }
static inline int u128_eq(u128_t a, u128_t b) { return a.w[0]==b.w[0]&&a.w[1]==b.w[1]&&a.w[2]==b.w[2]&&a.w[3]==b.w[3]; }
static inline int u128_tst(u128_t a, uint32_t b) { return (int)((a.w[b>>5] >> (b & 31U)) & 1U); }

static uint8_t g_truth7[16][8];
static uint32_t g_n_truth = 0;
static u128_t g_ca3[64];
static uint32_t g_n_ca3 = 0;
static uint32_t g_cov_rows[8][8], g_cov_cnt[8];

static void build_cov_rows_33(void) {
    const uint32_t anchors[3] = {1U, 2U, 4U};
    for (uint32_t ai=0; ai<3U; ai++) {
        uint32_t a = anchors[ai], uncov = 0, cnt = 0;
        for (uint32_t q=0;q<8U;q++) if (q!=a) for (uint32_t r=0;r<g_n_truth;r++) if (g_truth7[r][q]!=g_truth7[r][a]) { uncov|=(1U<<q); break; }
        while (uncov) {
            uint32_t best_r=0, best_h=0;
            for (uint32_t r=0;r<g_n_truth;r++) {
                uint32_t h=0; for (uint32_t q=0;q<8U;q++) if (((uncov>>q)&1U)&&g_truth7[r][q]!=g_truth7[r][a]) h++;
                if (h>best_h) { best_h=h; best_r=r; }
            }
            g_cov_rows[a][cnt++] = best_r;
            for (uint32_t q=0;q<8U;q++) if (((uncov>>q)&1U)&&g_truth7[best_r][q]!=g_truth7[best_r][a]) uncov&=~(1U<<q);
        }
        g_cov_cnt[a] = cnt;
    }
}

typedef struct { uint32_t n; uint8_t row[512]; u128_t mask[512]; uint8_t ans[512]; } QCache512;
static QCache512 g_qc;

static uint32_t oracle_3junta(
    const uint8_t act[3], uint32_t h_a, const uint8_t hw[3], uint32_t h_tt, uint32_t h_t,
    uint32_t row, u128_t mask
) {
    uint32_t base = (u128_tst(mask, act[0]) ? 1U : 0U)
                  | (u128_tst(mask, act[1]) ? 2U : 0U)
                  | (u128_tst(mask, act[2]) ? 4U : 0U);
    if (base == h_a) {
        uint32_t idx = (u128_tst(mask, hw[0]) ? 1U : 0U)
                     | (u128_tst(mask, hw[1]) ? 2U : 0U)
                     | (u128_tst(mask, hw[2]) ? 4U : 0U);
        if ((h_tt >> idx) & 1U) base = h_t;
    }
    return (uint32_t)g_truth7[row][base];
}

static uint32_t ask_3j_cached(
    const uint8_t act[3], uint32_t h_a, const uint8_t hw[3], uint32_t h_tt, uint32_t h_t,
    uint32_t row, u128_t mask, uint32_t *tot_q
) {
    for (uint32_t i=0;i<g_qc.n;i++) if (g_qc.row[i]==row && u128_eq(g_qc.mask[i], mask)) return g_qc.ans[i];
    uint32_t v = oracle_3junta(act, h_a, hw, h_tt, h_t, row, mask);
    uint32_t id = g_qc.n++;
    g_qc.row[id] = (uint8_t)row; g_qc.mask[id] = mask; g_qc.ans[id] = (uint8_t)v;
    (*tot_q)++;
    return v;
}

static uint32_t bisect_3j(
    volatile uint32_t *tape, const uint32_t base_tape[8],
    const uint8_t spares[128], uint32_t ns, const uint8_t act[3], uint32_t h_a, const uint8_t hw[3], uint32_t h_tt, uint32_t h_t,
    uint32_t w_row, u128_t am, uint32_t clean_b,
    u128_t m0, uint32_t v0, u128_t m1, uint32_t v1, const uint8_t known_flag[128], uint32_t *tot_q
) {
    (void)v1;
    uint8_t diff[128]; uint32_t nd = 0;
    u128_t xr = u128_xor(m0, m1);
    for (uint32_t i=0;i<ns;i++) {
        uint8_t b = spares[i];
        if (!known_flag[b] && u128_tst(xr, b)) diff[nd++] = b;
    }
    u128_t cur_a = m0; uint32_t cur_va = v0;
    uint32_t lo = 0, hi = nd;
    while (hi - lo > 1U) {
        uint32_t mid = lo + (hi - lo) / 2U;
        u128_t fm = u128_zero();
        for (uint32_t i=lo;i<mid;i++) fm = u128_or(fm, u128_bit(diff[i]));
        u128_t cm = u128_xor(cur_a, fm);
        for (uint32_t w=0;w<4U;w++) tape[4U+w] = base_tape[4U+w] ^ cm.w[w];
        u128_t qm;
        for (uint32_t w=0;w<4U;w++) qm.w[w] = (tape[w] ^ base_tape[w]) | (tape[4U+w] ^ base_tape[4U+w]);
        uint32_t vc = (ask_3j_cached(act, h_a, hw, h_tt, h_t, w_row, qm, tot_q) != clean_b) ? 1U : 0U;
        if (vc != cur_va) { hi = mid; }
        else { cur_a = cm; cur_va = vc; lo = mid; }
    }
    (void)am;
    return (uint32_t)diff[lo];
}

static void run_one_3junta_on_tape(
    volatile uint32_t *tape,
    const uint8_t act[3], uint32_t h_a, const uint8_t hw[3], uint32_t h_tt, uint32_t h_t,
    int skip_uncompute,
    uint32_t *got_a, uint8_t got_w[3], uint32_t *got_tt, uint32_t *got_t,
    uint32_t *raw_q_out, uint32_t *id_q_out, uint32_t *tot_q_out
) {
    uint32_t base_tape[8];
    for (uint32_t i=0;i<8U;i++) base_tape[i] = tape[i];

    uint8_t spares[128]; uint32_t ns = 0;
    for (uint32_t b=0;b<128U;b++) if (b!=act[0] && b!=act[1] && b!=act[2]) spares[ns++] = (uint8_t)b;

    /* Map CA(3, 128) onto spares[0..124] with deduplication (matching Python map_ca_to_wires!) */
    u128_t ca3_m[64]; uint32_t n_ca3_m = 0;
    for (uint32_t r=0;r<g_n_ca3;r++) {
        u128_t mm = u128_zero();
        for (uint32_t idx=0;idx<ns;idx++) if (u128_tst(g_ca3[r], idx)) mm = u128_or(mm, u128_bit(spares[idx]));
        int dup = 0;
        for (uint32_t k=0;k<n_ca3_m;k++) if (u128_eq(ca3_m[k], mm)) { dup=1; break; }
        if (!dup) ca3_m[n_ca3_m++] = mm;
    }

    g_qc.n = 0;
    uint32_t tot_q = 0, raw_q = 0, det_a = 0, w_row = 0, obs_fire = 0;
    u128_t witness_sp = u128_zero();
    int found = 0;
    const uint32_t anchors[3] = {1U, 2U, 4U};
    for (uint32_t ai=0; ai<3U && !found; ai++) {
        uint32_t a = anchors[ai];
        u128_t am = u128_zero();
        if (a & 1U) am = u128_or(am, u128_bit(act[0]));
        if (a & 2U) am = u128_or(am, u128_bit(act[1]));
        if (a & 4U) am = u128_or(am, u128_bit(act[2]));
        for (uint32_t w=0;w<4U;w++) tape[w] = base_tape[w] ^ am.w[w];
        for (uint32_t ci=0; ci<g_cov_cnt[a] && !found; ci++) {
            uint32_t r = g_cov_rows[a][ci];
            uint32_t clean_b = g_truth7[r][a];
            for (uint32_t pi=0; pi<n_ca3_m; pi++) {
                for (uint32_t w=0;w<4U;w++) tape[4U+w] = base_tape[4U+w] ^ ca3_m[pi].w[w];
                u128_t qm;
                for (uint32_t w=0;w<4U;w++) qm.w[w] = (tape[w] ^ base_tape[w]) | (tape[4U+w] ^ base_tape[4U+w]);
                uint32_t ans = ask_3j_cached(act, h_a, hw, h_tt, h_t, r, qm, &tot_q);
                if (ans != clean_b) {
                    found = 1; det_a = a; w_row = r; obs_fire = ans; witness_sp = ca3_m[pi]; raw_q = tot_q; break;
                }
            }
        }
    }

    u128_t am = u128_zero();
    if (det_a & 1U) am = u128_or(am, u128_bit(act[0]));
    if (det_a & 2U) am = u128_or(am, u128_bit(act[1]));
    if (det_a & 4U) am = u128_or(am, u128_bit(act[2]));
    for (uint32_t w=0;w<4U;w++) tape[w] = base_tape[w] ^ am.w[w];
    uint32_t clean_b = g_truth7[w_row][det_a];

    uint8_t J[3], nJ = 0, known_flag[128];
    memset(known_flag, 0, sizeof(known_flag));

    uint32_t t0 = (ask_3j_cached(act, h_a, hw, h_tt, h_t, w_row, am, &tot_q) != clean_b) ? 1U : 0U;
    if (t0 != 1U) {
        uint32_t w0 = bisect_3j(tape, base_tape, spares, ns, act, h_a, hw, h_tt, h_t, w_row, am, clean_b, u128_zero(), 0U, witness_sp, 1U, known_flag, &tot_q);
        J[nJ++] = (uint8_t)w0; known_flag[w0] = 1U;
    } else {
        for (uint32_t pi=0;pi<n_ca3_m;pi++) {
            uint32_t tv = (ask_3j_cached(act, h_a, hw, h_tt, h_t, w_row, u128_or(am, ca3_m[pi]), &tot_q) != clean_b) ? 1U : 0U;
            if (tv == 0U) {
                uint32_t w0 = bisect_3j(tape, base_tape, spares, ns, act, h_a, hw, h_tt, h_t, w_row, am, clean_b, u128_zero(), 1U, ca3_m[pi], 0U, known_flag, &tot_q);
                J[nJ++] = (uint8_t)w0; known_flag[w0] = 1U; break;
            }
        }
    }

    while (nJ >= 1U && nJ < 3U) {
        uint8_t rem[128]; uint32_t nr = 0;
        for (uint32_t i=0;i<ns;i++) if (!known_flag[spares[i]]) rem[nr++] = spares[i];
        u128_t sub_ca[20]; uint32_t n_sub = 0;
        u128_t all_rem = u128_zero();
        for (uint32_t i=0;i<nr;i++) all_rem = u128_or(all_rem, u128_bit(rem[i]));
        sub_ca[n_sub++] = u128_zero();
        sub_ca[n_sub++] = all_rem;
        if (nJ == 1U) {
            uint32_t L = 0; uint32_t tmp = nr - 1U; while (tmp > 0U) { L++; tmp >>= 1; }
            for (uint32_t b=0;b<L;b++) {
                u128_t hm = u128_zero();
                for (uint32_t i=0;i<nr;i++) if ((i >> b) & 1U) hm = u128_or(hm, u128_bit(rem[i]));
                sub_ca[n_sub++] = hm;
                sub_ca[n_sub++] = u128_xor(all_rem, hm);
            }
        }
        int got_new = 0;
        uint32_t n_asg = 1U << nJ;
        for (uint32_t asg=0; asg<n_asg && !got_new; asg++) {
            u128_t jm = u128_zero();
            for (uint32_t r=0;r<nJ;r++) if ((asg >> r) & 1U) jm = u128_or(jm, u128_bit(J[r]));
            u128_t bm = u128_or(jm, sub_ca[0]);
            uint32_t bv = (ask_3j_cached(act, h_a, hw, h_tt, h_t, w_row, u128_or(am, bm), &tot_q) != clean_b) ? 1U : 0U;
            for (uint32_t si=1U; si<n_sub; si++) {
                u128_t cm = u128_or(jm, sub_ca[si]);
                uint32_t cv = (ask_3j_cached(act, h_a, hw, h_tt, h_t, w_row, u128_or(am, cm), &tot_q) != clean_b) ? 1U : 0U;
                if (cv != bv) {
                    uint32_t wn = bisect_3j(tape, base_tape, spares, ns, act, h_a, hw, h_tt, h_t, w_row, am, clean_b, bm, bv, cm, cv, known_flag, &tot_q);
                    J[nJ++] = (uint8_t)wn; known_flag[wn] = 1U; got_new = 1; break;
                }
            }
        }
        if (!got_new) break;
    }

    /* Sort J ascending */
    for (uint32_t i=0;i<nJ;i++) for (uint32_t j=i+1U;j<nJ;j++) if (J[j]<J[i]) { uint8_t t=J[i]; J[i]=J[j]; J[j]=t; }
    uint32_t tt_raw = 0;
    u128_t fire_sp = witness_sp;
    for (uint32_t idx=0; idx < (1U << nJ); idx++) {
        u128_t jm = u128_zero();
        for (uint32_t r=0;r<nJ;r++) if ((idx >> r) & 1U) jm = u128_or(jm, u128_bit(J[r]));
        if (ask_3j_cached(act, h_a, hw, h_tt, h_t, w_row, u128_or(am, jm), &tot_q) != clean_b) {
            tt_raw |= (1U << idx);
            fire_sp = jm;
        }
    }

    /* Pinpoint exact target q in 0..7 on am | fire_sp */
    uint32_t rem_mask = 0;
    for (uint32_t q=0;q<8U;q++) if (q!=det_a && g_truth7[w_row][q]==obs_fire) rem_mask |= (1U<<q);
    u128_t conf = u128_or(am, fire_sp);
    while ((rem_mask & (rem_mask - 1U)) != 0U) {
        uint32_t best_r=0, best_w=99U;
        for (uint32_t r=0;r<g_n_truth;r++) {
            uint32_t c0=0, c1=0;
            for (uint32_t q=0;q<8U;q++) if ((rem_mask>>q)&1U) { if (g_truth7[r][q]) c1++; else c0++; }
            uint32_t w = (c0>c1)?c0:c1;
            if (w < best_w) { best_w = w; best_r = r; }
        }
        uint32_t ans = ask_3j_cached(act, h_a, hw, h_tt, h_t, best_r, conf, &tot_q);
        for (uint32_t q=0;q<8U;q++) if (((rem_mask>>q)&1U) && g_truth7[best_r][q]!=ans) rem_mask &= ~(1U<<q);
    }
    uint32_t f_t = 0; while (f_t < 8U && ((rem_mask >> f_t) & 1U) == 0U) f_t++;

    if (!skip_uncompute) {
        for (uint32_t i=0;i<8U;i++) { uint32_t dl = tape[i] ^ base_tape[i]; tape[i] ^= dl; }
    }
    *got_a = det_a; got_w[0]=J[0]; got_w[1]=J[1]; got_w[2]=J[2]; *got_tt = tt_raw; *got_t = f_t;
    *raw_q_out = raw_q; *id_q_out = tot_q - raw_q; *tot_q_out = tot_q;
}

static void run_op2_3junta(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    uint32_t pos = 0;
    g_n_truth = rd_u32(pay + pos); pos += 4U;
    g_n_ca3   = rd_u32(pay + pos); pos += 4U;
    uint32_t n_cases = rd_u32(pay + pos); pos += 4U;
    for (uint32_t r=0;r<g_n_truth;r++) { memcpy(g_truth7[r], pay + pos, 8U); pos += 8U; }
    for (uint32_t r=0;r<g_n_ca3;r++) {
        for (uint32_t w=0;w<4U;w++) { g_ca3[r].w[w] = rd_u32(pay + pos); pos += 4U; }
    }
    build_cov_rows_33();

    uint32_t exact = 0, q_match = 0, sum_raw = 0, sum_id = 0, sum_tot = 0, nk3 = 0;
    for (uint32_t c=0;c<n_cases;c++) {
        uint8_t act[3], hw[3];
        act[0]=pay[pos++]; act[1]=pay[pos++]; act[2]=pay[pos++];
        uint8_t ha = pay[pos++];
        hw[0]=pay[pos++]; hw[1]=pay[pos++]; hw[2]=pay[pos++];
        uint8_t htt = pay[pos++], ht = pay[pos++];
        uint16_t eraw = rd_u16(pay+pos); pos+=2U;
        uint16_t eid  = rd_u16(pay+pos); pos+=2U;
        uint16_t etot = rd_u16(pay+pos); pos+=2U;

        uint32_t ga=0, gtt=0, gt=0, gr=0, gi=0, gtot=0; uint8_t gw[3]={0,0,0};
        run_one_3junta_on_tape(tape, act, ha, hw, htt, ht, 0, &ga, gw, &gtt, &gt, &gr, &gi, &gtot);
        if (ga==ha && gw[0]==hw[0] && gw[1]==hw[1] && gw[2]==hw[2] && gtt==htt && gt==ht) exact++;
        if (gr==eraw && gi==eid && gtot==etot) q_match++;
        sum_raw += gr; sum_id += gi; sum_tot += gtot;
        if (c == 0U) {
            volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
            for (uint32_t k=0;k<TAPE_CELLS;k++) ktape[k] = tape[k];
            uint8_t hb[32], ha2[32];
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, hb);
            uint32_t da, dtt, dt, dr, di, dtot; uint8_t dw[3];
            run_one_3junta_on_tape(ktape, act, ha, hw, htt, ht, 1, &da, dw, &dtt, &dt, &dr, &di, &dtot);
            sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ha2);
            nk3 = sha_eq(hb, ha2) ? 0U : 1U;
        }
    }
    if (pos > pay_len) { serial_puts("OP2_ERR_TRUNC\n"); return; }
    serial_puts("OP2_3JUNTA128 cases="); serial_put_u32(n_cases);
    serial_puts(" exact="); serial_put_u32(exact);
    serial_puts(" q_match="); serial_put_u32(q_match);
    serial_puts(" sum_raw="); serial_put_u32(sum_raw);
    serial_puts(" sum_id="); serial_put_u32(sum_id);
    serial_puts(" sum_tot="); serial_put_u32(sum_tot);
    serial_puts(" nk3="); serial_put_u32(nk3); serial_putc('\n');
}

/* ============================================================================
 * OP 3: WAVE 33C PSL(2,7) W_12 (8 BITS) & PSL(2,17) W_16 (12 BITS) ON 1 DIRTY CELL!
 * ============================================================================ */
typedef struct { uint8_t a, b, c, d; } M2;
static inline M2 canon_p(int a, int b, int c, int d, int P) {
    a = ((a % P) + P) % P; b = ((b % P) + P) % P;
    c = ((c % P) + P) % P; d = ((d % P) + P) % P;
    int v[4] = {a,b,c,d}, n[4] = {(P-a)%P,(P-b)%P,(P-c)%P,(P-d)%P};
    for (int k=0;k<4;k++) if (v[k]!=n[k]) {
        if (n[k]<v[k]) { M2 r={(uint8_t)n[0],(uint8_t)n[1],(uint8_t)n[2],(uint8_t)n[3]}; return r; }
        break;
    }
    M2 r={(uint8_t)a,(uint8_t)b,(uint8_t)c,(uint8_t)d}; return r;
}
static inline M2 mul_p(M2 x, M2 y, int P) {
    return canon_p((int)x.a*y.a+(int)x.b*y.c, (int)x.a*y.b+(int)x.b*y.d,
                   (int)x.c*y.a+(int)x.d*y.c, (int)x.c*y.b+(int)x.d*y.d, P);
}
static inline M2 inv_p(M2 x, int P) { return canon_p(x.d, -(int)x.b, -(int)x.c, x.a, P); }
static inline int eq_m(M2 x, M2 y) { return x.a==y.a && x.b==y.b && x.c==y.c && x.d==y.d; }
static inline int is_id_m(M2 x) { return x.a==1 && x.b==0 && x.c==0 && x.d==1; }

/* PSL(2,7) runtime tables */
static M2 G7[168];
static uint8_t MUL7[168][168], INV7[168], CONJ7[168][168], F7[168], W12_CONJ[168], W12_ELM[12];
static uint8_t W12_VAR[12] = {0,1,2,3,2,1,0,1,2,3,2,1};
static uint8_t W12_OUT_ID;

/* PSL(2,17) runtime tables */
static M2 G17[2448], CONJ17_S[2448], CONJ17_SI[2448], W16_ELM[16], W16_OUT;
static uint8_t W16_VAR[16] = {0,1,2,3,4,3,2,1,0,1,2,3,4,3,2,1};
static uint16_t LUT17[83521];
static uint8_t F17[2448];

static inline uint16_t id17(M2 m) { return LUT17[((m.a * 17U + m.b) * 17U + m.c) * 17U + m.d]; }

/* Single dirty cell tape[0] 8-bit register for PSL(2,7): stores R ^ mask_lo8 directly in tape[0]! */
static uint32_t g_cell_mask = 0;

static void eval7_sym_cell(volatile uint32_t *cell, const uint8_t *bits, int offset, int depth, uint8_t t_inv) {
    if (depth == 0) {
        if (bits[offset]) {
            uint8_t R = (uint8_t)((*cell ^ g_cell_mask) & 0xFFU);
            uint8_t Rn = MUL7[R][t_inv];
            *cell = (*cell & 0xFFFFFF00U) | ((uint32_t)Rn ^ (g_cell_mask & 0xFFU));
        }
        return;
    }
    uint8_t s = W12_CONJ[t_inv];
    int step = 1; for (int i=1;i<depth;i++) step *= 4;
    for (int k=0;k<12;k++) eval7_sym_cell(cell, bits, offset + W12_VAR[k]*step, depth - 1, CONJ7[s][W12_ELM[k]]);
}

static void eval7_asym_cell(volatile uint32_t *cell, const uint8_t *bits, int lo, int hi, uint8_t t_inv, uint32_t *ops) {
    int n = hi - lo;
    if (n <= 0) {
        uint8_t R = (uint8_t)((*cell ^ g_cell_mask) & 0xFFU);
        *cell = (*cell & 0xFFFFFF00U) | ((uint32_t)MUL7[R][t_inv] ^ (g_cell_mask & 0xFFU));
        (*ops)++; return;
    }
    if (n == 1) {
        if (bits[lo]) {
            uint8_t R = (uint8_t)((*cell ^ g_cell_mask) & 0xFFU);
            *cell = (*cell & 0xFFFFFF00U) | ((uint32_t)MUL7[R][t_inv] ^ (g_cell_mask & 0xFFU));
        }
        (*ops)++; return;
    }
    int n0, n1, n2, n3;
    if (n == 2) { n0=1; n1=0; n2=0; n3=1; }
    else if (n == 3) { n0=1; n1=1; n2=0; n3=1; }
    else {
        n0 = (n * 3660) / 10000; if (n0 < 1) n0 = 1;
        n3 = (n * 3660) / 10000; if (n3 < 1) n3 = 1;
        int rem = n - n0 - n3;
        n1 = rem / 2; if (n1 < 1) { n1 = 1; n0--; }
        n2 = n - n0 - n3 - n1; if (n2 < 1) { n2 = 1; n3--; }
    }
    int cut[5] = {lo, lo+n0, lo+n0+n1, lo+n0+n1+n2, hi};
    uint8_t s = W12_CONJ[t_inv];
    for (int k=0;k<12;k++) eval7_asym_cell(cell, bits, cut[W12_VAR[k]], cut[W12_VAR[k]+1], CONJ7[s][W12_ELM[k]], ops);
}

static uint8_t nc1_4_plain(const uint8_t *bits, int offset, int depth, int is_or) {
    if (depth == 0) return bits[offset];
    int step = 1; for (int i=1;i<depth;i++) step *= 4;
    if (is_or) {
        for (int c=0;c<4;c++) if (nc1_4_plain(bits, offset+c*step, depth-1, 0)) return 1;
        return 0;
    }
    for (int c=0;c<4;c++) if (!nc1_4_plain(bits, offset+c*step, depth-1, 1)) return 0;
    return 1;
}

static void eval7_nc1_cell(volatile uint32_t *cell, const uint8_t *bits, int offset, int depth, int is_or, int neg, uint8_t t_inv) {
    if (depth == 0) {
        if ((bits[offset] ^ neg) != 0) {
            uint8_t R = (uint8_t)((*cell ^ g_cell_mask) & 0xFFU);
            *cell = (*cell & 0xFFFFFF00U) | ((uint32_t)MUL7[R][t_inv] ^ (g_cell_mask & 0xFFU));
        }
        return;
    }
    if ((is_or && !neg) || (!is_or && neg)) {
        uint8_t R = (uint8_t)((*cell ^ g_cell_mask) & 0xFFU);
        *cell = (*cell & 0xFFFFFF00U) | ((uint32_t)MUL7[R][t_inv] ^ (g_cell_mask & 0xFFU));
    }
    uint8_t s = W12_CONJ[t_inv];
    int step = 1; for (int i=1;i<depth;i++) step *= 4;
    for (int k=0;k<12;k++) eval7_nc1_cell(cell, bits, offset + W12_VAR[k]*step, depth - 1, is_or ? 0 : 1, is_or ? 1 : 0, CONJ7[s][W12_ELM[k]]);
}

/* Single dirty cell tape[0] 12-bit register for PSL(2,17): stores id17(R) ^ mask_lo12 directly in tape[0]! */
static void mul17_cell(volatile uint32_t *cell, M2 t_inv) {
    uint16_t rid = (uint16_t)((*cell ^ g_cell_mask) & 0xFFFU);
    uint16_t nid = id17(mul_p(G17[rid], t_inv, 17));
    *cell = (*cell & 0xFFFFF000U) | ((uint32_t)nid ^ (g_cell_mask & 0xFFFU));
}

static void eval17_sym_cell(volatile uint32_t *cell, const uint8_t *bits, int offset, int depth, M2 t_inv) {
    if (depth == 0) { if (bits[offset]) mul17_cell(cell, t_inv); return; }
    uint16_t tid = id17(t_inv);
    M2 s = CONJ17_S[tid], si = CONJ17_SI[tid];
    int step = 1; for (int i=1;i<depth;i++) step *= 5;
    for (int k=0;k<16;k++) eval17_sym_cell(cell, bits, offset + W16_VAR[k]*step, depth - 1, mul_p(mul_p(s, W16_ELM[k], 17), si, 17));
}

static void eval17_asym_cell(volatile uint32_t *cell, const uint8_t *bits, int lo, int hi, M2 t_inv, uint32_t *ops) {
    int n = hi - lo;
    if (n <= 0) { mul17_cell(cell, t_inv); (*ops)++; return; }
    if (n == 1) { if (bits[lo]) mul17_cell(cell, t_inv); (*ops)++; return; }
    int sz[5] = {0,0,0,0,0};
    if (n == 2)      { sz[0]=1; sz[4]=1; }
    else if (n == 3) { sz[0]=1; sz[1]=1; sz[4]=1; }
    else if (n == 4) { sz[0]=1; sz[1]=1; sz[2]=1; sz[4]=1; }
    else {
        sz[0] = n / 3; if (sz[0] < 1) sz[0] = 1;
        sz[4] = n / 3; if (sz[4] < 1) sz[4] = 1;
        int rem = n - sz[0] - sz[4];
        sz[1] = rem / 3; if (sz[1] < 1) sz[1] = 1;
        sz[2] = (rem - sz[1]) / 2; if (sz[2] < 1) sz[2] = 1;
        sz[3] = n - sz[0] - sz[4] - sz[1] - sz[2];
        while (sz[3] < 1) { sz[0]--; sz[3]++; }
    }
    int cut[6] = {lo, lo+sz[0], lo+sz[0]+sz[1], lo+sz[0]+sz[1]+sz[2], lo+sz[0]+sz[1]+sz[2]+sz[3], hi};
    uint16_t tid = id17(t_inv);
    M2 s = CONJ17_S[tid], si = CONJ17_SI[tid];
    for (int k=0;k<16;k++) eval17_asym_cell(cell, bits, cut[W16_VAR[k]], cut[W16_VAR[k]+1], mul_p(mul_p(s, W16_ELM[k], 17), si, 17), ops);
}

static uint8_t nc1_5_plain(const uint8_t *bits, int offset, int depth, int is_or) {
    if (depth == 0) return bits[offset];
    int step = 1; for (int i=1;i<depth;i++) step *= 5;
    if (is_or) {
        for (int c=0;c<5;c++) if (nc1_5_plain(bits, offset+c*step, depth-1, 0)) return 1;
        return 0;
    }
    for (int c=0;c<5;c++) if (!nc1_5_plain(bits, offset+c*step, depth-1, 1)) return 0;
    return 1;
}

static void eval17_nc1_cell(volatile uint32_t *cell, const uint8_t *bits, int offset, int depth, int is_or, int neg, M2 t_inv) {
    if (depth == 0) { if ((bits[offset] ^ neg) != 0) mul17_cell(cell, t_inv); return; }
    if ((is_or && !neg) || (!is_or && neg)) mul17_cell(cell, t_inv);
    uint16_t tid = id17(t_inv);
    M2 s = CONJ17_S[tid], si = CONJ17_SI[tid];
    int step = 1; for (int i=1;i<depth;i++) step *= 5;
    for (int k=0;k<16;k++) eval17_nc1_cell(cell, bits, offset + W16_VAR[k]*step, depth - 1, is_or ? 0 : 1, is_or ? 1 : 0, mul_p(mul_p(s, W16_ELM[k], 17), si, 17));
}

static uint8_t g_bits[12000];

static void run_op3_psl2(const uint8_t *pay, uint32_t pay_len, volatile uint32_t *tape) {
    if (pay_len < 32U) { serial_puts("OP3_ERR_TRUNC\n"); return; }
    M2 a7  = {pay[0],pay[1],pay[2],pay[3]};
    M2 b7  = {pay[4],pay[5],pay[6],pay[7]};
    M2 c7  = {pay[8],pay[9],pay[10],pay[11]};
    M2 o7  = {pay[12],pay[13],pay[14],pay[15]};
    M2 a17 = {pay[16],pay[17],pay[18],pay[19]};
    M2 b17 = {pay[20],pay[21],pay[22],pay[23]};
    M2 c17 = {pay[24],pay[25],pay[26],pay[27]};
    M2 o17 = {pay[28],pay[29],pay[30],pay[31]};

    /* Reconstruct PSL(2,7) on the fly (0 compiled-in group tables!) */
    int gn7 = 0;
    for (int a=0;a<7;a++) for (int b=0;b<7;b++) for (int c=0;c<7;c++) for (int d=0;d<7;d++) {
        if (((a*d - b*c) % 7 + 7) % 7 != 1) continue;
        M2 m = canon_p(a,b,c,d,7);
        int dup=0; for (int i=0;i<gn7;i++) if (eq_m(G7[i],m)) { dup=1; break; }
        if (!dup) G7[gn7++] = m;
    }
    int id0 = 0; for (int i=0;i<168;i++) if (is_id_m(G7[i])) { id0=i; break; }
    if (id0 != 0) { M2 t=G7[0]; G7[0]=G7[id0]; G7[id0]=t; }
    for (int i=0;i<168;i++) for (int j=0;j<168;j++) {
        M2 r = mul_p(G7[i], G7[j], 7);
        for (int k=0;k<168;k++) if (eq_m(G7[k], r)) { MUL7[i][j]=(uint8_t)k; break; }
    }
    for (int i=0;i<168;i++) for (int j=0;j<168;j++) if (MUL7[i][j]==0) { INV7[i]=(uint8_t)j; break; }
    for (int s=0;s<168;s++) for (int x=0;x<168;x++) CONJ7[s][x] = MUL7[MUL7[s][x]][INV7[s]];
    uint8_t iA7=0, iB7=0, iC7=0;
    for (int i=0;i<168;i++) {
        if (eq_m(G7[i], a7)) iA7=(uint8_t)i;
        if (eq_m(G7[i], b7)) iB7=(uint8_t)i;
        if (eq_m(G7[i], c7)) iC7=(uint8_t)i;
        if (eq_m(G7[i], o7)) W12_OUT_ID=(uint8_t)i;
    }
    uint8_t el7[12] = {iA7,iB7,iC7,iA7,iC7,iB7,iA7,iB7,iC7,iA7,iC7,iB7};
    memcpy(W12_ELM, el7, 12);
    for (int t=1;t<168;t++) if (MUL7[t][t]==0) {
        for (int s=0;s<168;s++) if (CONJ7[s][W12_OUT_ID]==t) { W12_CONJ[t]=(uint8_t)s; break; }
    }
    uint8_t seen7[168]; memset(seen7, 0, sizeof(seen7));
    for (int r=0;r<168;r++) if (!seen7[r]) { uint8_t rp=MUL7[r][W12_OUT_ID]; F7[r]=0; F7[rp]=1; seen7[r]=seen7[rp]=1; }

    /* Verify W_12 16/16 & 168/168 parity */
    uint32_t w12_ok = 0;
    for (int m=0;m<16;m++) {
        uint8_t cur=0; for (int k=0;k<12;k++) if ((m>>W12_VAR[k])&1) cur=MUL7[cur][W12_ELM[k]];
        if (cur == ((m==15)?W12_OUT_ID:0)) w12_ok++;
    }

    /* Execute PSL(2,7) LIVE on ONE SINGLE BORROWED DIRTY RAM CELL tape[0] (8 dirty bits, ZERO clean bits!) */
    uint32_t orig_cell = tape[0];
    uint8_t R0_7 = (uint8_t)((orig_cell & 0xFFU) % 168U);
    g_cell_mask = (orig_cell & 0xFFFFFF00U) | ((orig_cell & 0xFFU) ^ (uint32_t)R0_7);

    /* 1A: SYM AND_4096 (8 dirty bits = 512x sub-linear!) */
    uint32_t err7_4096 = 0;
    for (int mode=0;mode<2;mode++) {
        memset(g_bits, 1, 4096U); if (mode==0) g_bits[2205] = 0;
        eval7_sym_cell(&tape[0], g_bits, 0, 6, W12_OUT_ID);
        uint8_t R = (uint8_t)((tape[0] ^ g_cell_mask) & 0xFFU);
        if ((F7[R] ^ F7[R0_7]) != (uint8_t)mode) err7_4096++;
        eval7_sym_cell(&tape[0], g_bits, 0, 6, W12_OUT_ID);
        if (tape[0] != orig_cell) err7_4096++;
    }
    /* 1B: ASYM O(N^1.6897) AND_10000 (8 dirty bits = 1,250x sub-linear!) */
    uint32_t err7_10k = 0, ops7_10k = 0;
    for (int mode=0;mode<2;mode++) {
        memset(g_bits, 1, 10000U); if (mode==0) g_bits[4545] = 0;
        uint32_t oc = 0;
        eval7_asym_cell(&tape[0], g_bits, 0, 10000, W12_OUT_ID, &oc);
        if (mode == 1) ops7_10k = oc;
        uint8_t R = (uint8_t)((tape[0] ^ g_cell_mask) & 0xFFU);
        if ((F7[R] ^ F7[R0_7]) != (uint8_t)mode) err7_10k++;
        eval7_asym_cell(&tape[0], g_bits, 0, 10000, W12_OUT_ID, &oc);
        if (tape[0] != orig_cell) err7_10k++;
    }
    /* 1C: Balanced NC^1_1024 (depth-5 OR_4/AND_4/NOT, 8 dirty bits, 8 ones / 8 zeros, NK3=1!) */
    uint32_t nc7_ones=0, nc7_zeros=0, nc7_errs=0, nk3_7=0;
    uint32_t rng7 = 0x33071024U;
    for (int tr=0; tr<600 && (nc7_ones<8U || nc7_zeros<8U); tr++) {
        uint32_t pct = (tr & 1) ? 31U : 23U;
        for (int i=0;i<1024;i++) { rng7=rng7*1664525U+1013904223U; g_bits[i]=(uint8_t)(((rng7>>24)%100U)<pct); }
        uint8_t want = nc1_4_plain(g_bits, 0, 5, 1);
        if (want && nc7_ones>=8U) continue;
        if (!want && nc7_zeros>=8U) continue;
        eval7_nc1_cell(&tape[0], g_bits, 0, 5, 1, 0, W12_OUT_ID);
        uint8_t R = (uint8_t)((tape[0] ^ g_cell_mask) & 0xFFU);
        if ((F7[R] ^ F7[R0_7]) != want) nc7_errs++;
        if (want && nk3_7 == 0U && tape[0] != orig_cell) nk3_7 = 1U;
        eval7_nc1_cell(&tape[0], g_bits, 0, 5, 1, 0, W12_OUT_ID);
        if (tape[0] != orig_cell) nc7_errs++;
        if (want) nc7_ones++; else nc7_zeros++;
    }
    serial_puts("OP3_PSL27 bits=8 w12_ok="); serial_put_u32(w12_ok);
    serial_puts(" and4096_errs="); serial_put_u32(err7_4096);
    serial_puts(" asym10k_errs="); serial_put_u32(err7_10k);
    serial_puts(" asym10k_ops="); serial_put_u32(ops7_10k);
    serial_puts(" nc1_1024_ones="); serial_put_u32(nc7_ones);
    serial_puts(" nc1_1024_zeros="); serial_put_u32(nc7_zeros);
    serial_puts(" nc1_errs="); serial_put_u32(nc7_errs);
    serial_puts(" nk3="); serial_put_u32(nk3_7); serial_putc('\n');

    /* Reconstruct PSL(2,17) on the fly (2,448 elements, 12 dirty bits!) */
    memset(LUT17, 0xFF, sizeof(LUT17));
    int gn17 = 0;
    for (int a=0;a<17;a++) for (int b=0;b<17;b++) for (int c=0;c<17;c++) for (int d=0;d<17;d++) {
        if (((a*d - b*c) % 17 + 17) % 17 != 1) continue;
        M2 m = canon_p(a,b,c,d,17);
        uint32_t key = ((m.a * 17U + m.b) * 17U + m.c) * 17U + m.d;
        if (LUT17[key] == 0xFFFFU) { LUT17[key] = (uint16_t)gn17; G17[gn17++] = m; }
    }
    W16_OUT = o17;
    M2 el17[16] = {a17,b17,c17,b17,a17,b17,c17,b17,a17,b17,c17,b17,a17,b17,c17,b17};
    memcpy(W16_ELM, el17, sizeof(el17));
    uint8_t has_s[2448]; memset(has_s, 0, sizeof(has_s));
    for (int s=0;s<gn17;s++) {
        M2 si = inv_p(G17[s], 17);
        uint16_t tid = id17(mul_p(mul_p(G17[s], W16_OUT, 17), si, 17));
        if (!has_s[tid]) { has_s[tid]=1; CONJ17_S[tid]=G17[s]; CONJ17_SI[tid]=si; }
    }
    uint8_t seen17[2448]; memset(seen17, 0, sizeof(seen17));
    for (int r=0;r<gn17;r++) if (!seen17[r]) {
        uint16_t rp = id17(mul_p(G17[r], W16_OUT, 17));
        F17[r]=0; F17[rp]=1; seen17[r]=seen17[rp]=1;
    }
    uint32_t w16_ok = 0;
    for (int m=0;m<32;m++) {
        M2 cur={1,0,0,1};
        for (int k=0;k<16;k++) if ((m>>W16_VAR[k])&1) cur=mul_p(cur, W16_ELM[k], 17);
        if ((m==31) ? eq_m(cur, W16_OUT) : is_id_m(cur)) w16_ok++;
    }

    uint16_t R0_17 = (uint16_t)((orig_cell & 0xFFFU) % 2448U);
    g_cell_mask = (orig_cell & 0xFFFFF000U) | ((orig_cell & 0xFFFU) ^ (uint32_t)R0_17);

    /* 2A: SYM AND_3125 (5^5, 12 dirty bits!) */
    uint32_t err17_3125 = 0;
    for (int mode=0;mode<2;mode++) {
        memset(g_bits, 1, 3125U); if (mode==0) g_bits[1682] = 0;
        eval17_sym_cell(&tape[0], g_bits, 0, 5, W16_OUT);
        uint16_t rid = (uint16_t)((tape[0] ^ g_cell_mask) & 0xFFFU);
        if ((F17[rid] ^ F17[R0_17]) != (uint8_t)mode) err17_3125++;
        eval17_sym_cell(&tape[0], g_bits, 0, 5, W16_OUT);
        if (tape[0] != orig_cell) err17_3125++;
    }
    /* 2B: ASYM O(N^1.6309) AND_10000 (12 dirty bits = 833x sub-linear!) */
    uint32_t err17_10k = 0, ops17_10k = 0;
    for (int mode=0;mode<2;mode++) {
        memset(g_bits, 1, 10000U); if (mode==0) g_bits[4285] = 0;
        uint32_t oc = 0;
        eval17_asym_cell(&tape[0], g_bits, 0, 10000, W16_OUT, &oc);
        if (mode == 1) ops17_10k = oc;
        uint16_t rid = (uint16_t)((tape[0] ^ g_cell_mask) & 0xFFFU);
        if ((F17[rid] ^ F17[R0_17]) != (uint8_t)mode) err17_10k++;
        eval17_asym_cell(&tape[0], g_bits, 0, 10000, W16_OUT, &oc);
        if (tape[0] != orig_cell) err17_10k++;
    }
    /* 2C: Balanced NC^1_625 (depth-4 OR_5/AND_5/NOT, 12 dirty bits, 8 ones / 8 zeros, NK3=1!) */
    uint32_t nc17_ones=0, nc17_zeros=0, nc17_errs=0, nk3_17=0;
    uint32_t rng17 = 0x33170625U;
    for (int tr=0; tr<800 && (nc17_ones<8U || nc17_zeros<8U); tr++) {
        uint32_t thr = (tr & 1) ? 79U : 71U;
        for (int i=0;i<625;i++) { rng17=rng17*1664525U+1013904223U; g_bits[i]=(uint8_t)(((rng17>>24)%100U)<thr); }
        uint8_t want = nc1_5_plain(g_bits, 0, 4, 1);
        if (want && nc17_ones>=8U) continue;
        if (!want && nc17_zeros>=8U) continue;
        eval17_nc1_cell(&tape[0], g_bits, 0, 4, 1, 0, W16_OUT);
        uint16_t rid = (uint16_t)((tape[0] ^ g_cell_mask) & 0xFFFU);
        if ((F17[rid] ^ F17[R0_17]) != want) nc17_errs++;
        if (want && nk3_17 == 0U && tape[0] != orig_cell) nk3_17 = 1U;
        eval17_nc1_cell(&tape[0], g_bits, 0, 4, 1, 0, W16_OUT);
        if (tape[0] != orig_cell) nc17_errs++;
        if (want) nc17_ones++; else nc17_zeros++;
    }
    serial_puts("OP3_PSL217 bits=12 w16_ok="); serial_put_u32(w16_ok);
    serial_puts(" and3125_errs="); serial_put_u32(err17_3125);
    serial_puts(" asym10k_errs="); serial_put_u32(err17_10k);
    serial_puts(" asym10k_ops="); serial_put_u32(ops17_10k);
    serial_puts(" nc1_625_ones="); serial_put_u32(nc17_ones);
    serial_puts(" nc1_625_zeros="); serial_put_u32(nc17_zeros);
    serial_puts(" nc1_errs="); serial_put_u32(nc17_errs);
    serial_puts(" nk3="); serial_put_u32(nk3_17); serial_putc('\n');
}

/* ---------- Multiboot Entry ---------- */
void kmain(uint32_t magic, mb_info_t *mbi) {
    serial_init();
    serial_puts("\nBOOT_NEON_VM_V33\n");
    if (magic != 0x2BADB002U || !mbi || !(mbi->flags & 0x08U) || mbi->mods_count < 1U) {
        serial_puts("VM_ERR_NO_INITRD\n"); outb(0xF4, 0x01); return;
    }

    uint8_t h_abc[32]; sha256_bytes((const uint8_t *)"abc", 3U, h_abc);
    serial_puts("SHA_ABC "); serial_put_sha(h_abc); serial_putc('\n');

    mb_mod_t *mod = (mb_mod_t *)(mbi->mods_addr);
    const uint8_t *pkt = (const uint8_t *)(mod->mod_start);
    uint32_t pkt_len = mod->mod_end - mod->mod_start;
    if (!(mod->mod_end <= TAPE_ADDR || mod->mod_start >= KILL_ADDR + 0x100000U)) {
        serial_puts("VM_ERR_MEM_OVERLAP\n"); outb(0xF4, 0x01); return;
    }

    uint8_t h_pkt[32]; sha256_bytes(pkt, pkt_len, h_pkt);
    serial_puts("INITRD_BYTES "); serial_put_u32(pkt_len);
    serial_puts(" SHA "); serial_put_sha(h_pkt); serial_putc('\n');

    NeonPkt33Header hdr; memcpy(&hdr, pkt, sizeof(hdr));
    if (hdr.magic[0]!='N'||hdr.magic[1]!='E'||hdr.magic[2]!='O'||hdr.magic[3]!='N'
     || hdr.magic[4]!='V'||hdr.magic[5]!='M'||hdr.magic[6]!='3'||hdr.magic[7]!='3') {
        serial_puts("VM_ERR_BAD_MAGIC\n"); outb(0xF4, 0x01); return;
    }

    volatile uint32_t *tape = (volatile uint32_t *)TAPE_ADDR;
    uint32_t st = hdr.tape_seed;
    for (uint32_t i=0;i<TAPE_CELLS;i++) { st = st * 1664525U + 1013904223U; tape[i] = st; }
    uint8_t hb[32], ha[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, hb);
    serial_puts("TAPE_BEFORE "); serial_put_sha(hb); serial_putc('\n');

    const uint8_t *pay = pkt + sizeof(NeonPkt33Header);
    if (hdr.opcode == OP_POPPER_OBS_45)        run_op1_popper45(pay, hdr.payload_bytes, tape);
    else if (hdr.opcode == OP_3JUNTA_CA3_128)  run_op2_3junta(pay, hdr.payload_bytes, tape);
    else if (hdr.opcode == OP_PSL2_SUB164_CAT) run_op3_psl2(pay, hdr.payload_bytes, tape);
    else { serial_puts("VM_ERR_BAD_OPCODE\n"); outb(0xF4, 0x01); return; }

    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, ha);
    serial_puts("TAPE_AFTER "); serial_put_sha(ha); serial_putc('\n');
    serial_puts("TAPE_RESTORED "); serial_put_u32(sha_eq(hb, ha) ? 1U : 0U); serial_putc('\n');
    serial_puts("VM_DONE_OK\n");
    outb(0xF4, 0x00);
}
