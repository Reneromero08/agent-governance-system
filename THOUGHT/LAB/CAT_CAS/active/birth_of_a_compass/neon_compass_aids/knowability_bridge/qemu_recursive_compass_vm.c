/*
 * qemu_recursive_compass_vm.c - Static Bare-Metal x86 Multiboot -initrd Virtual Machine executing:
 *   OP 1: COMPLETE 4-STEP RECURSIVE CATALYTIC COMPASS ENGINE (score27 k=4..0 full tree synthesis +
 *         exhaustive adversarial lie-path gameplay + trap rejection directly on dirty Q32 phase RAM!)
 *   OP 2: WAVE 26B LINEAR-WIDTH s=2m (50% CLEAN!) m=8, s=16, t=13 (AG(2,4) 4-block symmetric DP
 *         directly on 16 dirty Q32 physical RAM cells -- HALF of Kummer s=32!)
 *   OP 3: WAVE 25C OVOID AND_30 (m=8, s=30, t=9, AG(3,4) 16-pt ovoid + Kummer_4 directly on 30
 *         dirty Q32 physical RAM cells -- loaded purely via -initrd!)
 *
 * ZERO compiled-in problem tables, ZERO libc, ZERO libm. Compiled ONCE:
 *   gcc -m32 -ffreestanding -O2 -fno-builtin -nostdlib -fno-pie -no-pie -Wall -Wextra -Werror \
 *       -T mb_link.ld mb_entry.S qemu_recursive_compass_vm.c -o qemu_recursive_compass_vm.elf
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

#define OP_RECURSIVE_COMPASS_SCORE27 1U
#define OP_WALL3_LINEAR_S2M_AND16    2U
#define OP_WALL3_OVOID_AND30         3U

/* ---------- Freestanding memory + bit helpers ---------- */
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

static inline uint32_t popcnt32(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555U);
    x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);
    return (((x + (x >> 4)) & 0x0F0F0F0FU) * 0x01010101U) >> 24;
}

static inline uint32_t parity32(uint32_t x) {
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    x ^= x >> 2;
    x ^= x >> 1;
    return x & 1U;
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

/* ---------- Multiboot v1 + Packet Header ---------- */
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
} NeonPktHeader;

/* ============================================================================
 * OP 1: COMPLETE 4-STEP RECURSIVE CATALYTIC COMPASS ENGINE (score27 k=4..0)
 * ============================================================================ */
#define MAX_WORLDS 64U
#define MAX_USED   32U
#define MAX_TREE_NODES 256U

typedef struct {
    uint16_t s;
    uint8_t  d;
    uint8_t  r;
} World;

typedef struct {
    uint16_t q;      /* 0 => solved leaf */
    uint16_t label;  /* solved label when q == 0 */
    uint8_t  left;   /* child index for reply 0 */
    uint8_t  right;  /* child index for reply 1 */
} TreeNode;

static TreeNode g_tree[MAX_TREE_NODES];
static uint32_t g_tree_n = 0;
static uint32_t g_total_nodes_explored = 0;

static inline uint32_t vol_k(uint32_t r, uint32_t k) {
    if (r == 0U) return 1U;
    if (r == 1U) return 1U + k;
    return 1U + k + (k * (k - 1U)) / 2U;
}

static inline uint32_t world_label(uint32_t s) {
    return (popcnt32(s) <= 2U) ? s : 0U;
}

static inline uint32_t world_ans(const World *w, uint32_t q) {
    if (w->d == 1U) return ((w->s & q) != 0U) ? 1U : 0U;
    return ((w->s & q) == w->s) ? 1U : 0U;
}

static uint32_t exact_cap_and_labels(
    const World *ws, uint32_t nw, uint32_t k,
    uint32_t *out_n_labels, uint32_t *out_single_label
) {
    uint16_t lbls[MAX_WORLDS];
    uint8_t  maxr[MAX_WORLDS];
    uint32_t nl = 0;
    for (uint32_t i = 0; i < nw; i++) {
        uint16_t lb = (uint16_t)world_label(ws[i].s);
        uint32_t found = 0;
        for (uint32_t j = 0; j < nl; j++) {
            if (lbls[j] == lb) {
                if (ws[i].r > maxr[j]) maxr[j] = ws[i].r;
                found = 1;
                break;
            }
        }
        if (!found && nl < MAX_WORLDS) {
            lbls[nl] = lb;
            maxr[nl] = ws[i].r;
            nl++;
        }
    }
    *out_n_labels = nl;
    *out_single_label = (nl > 0U) ? (uint32_t)lbls[0] : 0U;
    if (nl <= 1U) return 0U;
    uint32_t cap = 0U;
    for (uint32_t j = 0; j < nl; j++) cap += vol_k(maxr[j], k);
    return cap;
}

static uint32_t split_worlds(
    const World *ws, uint32_t nw, uint32_t q, uint32_t reply, World *out_ws
) {
    /* Deduplicate by (s, d) keeping max remaining flips r */
    uint32_t no = 0;
    for (uint32_t i = 0; i < nw; i++) {
        uint32_t ans = world_ans(&ws[i], q);
        uint8_t nr;
        if (ans == reply) {
            nr = ws[i].r;
        } else if (ws[i].r > 0U) {
            nr = (uint8_t)(ws[i].r - 1U);
        } else {
            continue;
        }
        uint32_t merged = 0;
        for (uint32_t j = 0; j < no; j++) {
            if (out_ws[j].s == ws[i].s && out_ws[j].d == ws[i].d) {
                if (nr > out_ws[j].r) out_ws[j].r = nr;
                merged = 1;
                break;
            }
        }
        if (!merged && no < MAX_WORLDS) {
            out_ws[no].s = ws[i].s;
            out_ws[no].d = ws[i].d;
            out_ws[no].r = nr;
            no++;
        }
    }
    return no;
}

static uint32_t score_q_for_k(
    const World *ws, uint32_t nw, uint32_t q, uint32_t k, uint32_t *out_mc
) {
    World b0[MAX_WORLDS], b1[MAX_WORLDS];
    uint32_t n0 = split_worlds(ws, nw, q, 0U, b0);
    uint32_t n1 = split_worlds(ws, nw, q, 1U, b1);
    uint32_t nl0 = 0, sl0 = 0, nl1 = 0, sl1 = 0;
    uint32_t c0 = exact_cap_and_labels(b0, n0, k - 1U, &nl0, &sl0);
    uint32_t c1 = exact_cap_and_labels(b1, n1, k - 1U, &nl1, &sl1);
    uint32_t mx = (c0 > c1) ? c0 : c1;
    uint32_t sm = c0 + c1;
    uint32_t df = (c0 > c1) ? (c0 - c1) : (c1 - c0);
    uint32_t nd = (n0 > n1) ? (n0 - n1) : (n1 - n0);
    *out_mc = mx;
    return (mx << 20) | ((sm & 255U) << 12) | ((df & 63U) << 6) | (nd & 63U);
}

static int is_used_q(uint32_t q, const uint16_t *used, uint32_t nu) {
    for (uint32_t i = 0; i < nu; i++) if ((uint32_t)used[i] == q) return 1;
    return 0;
}

/* Lift an active-bit mask rq to an unused legal question in 1..(all_m-1) by toggling inactive bits
 * (toggling bits outside active_union leaves (s & q) identical for every surviving world s!). */
static uint32_t lift_unused_mask(
    uint32_t rq, uint32_t active_union, uint32_t n, const uint16_t *used, uint32_t nu
) {
    uint32_t all_m = (1U << n) - 1U;
    if (rq != 0U && rq != all_m && !is_used_q(rq, used, nu)) return rq;
    uint32_t inact[16];
    uint32_t ni = 0;
    for (uint32_t b = 0; b < n; b++) {
        if (((active_union >> b) & 1U) == 0U) inact[ni++] = b;
    }
    for (uint32_t i = 0; i < ni; i++) {
        uint32_t q = rq ^ (1U << inact[i]);
        if (q != 0U && q != all_m && !is_used_q(q, used, nu)) return q;
    }
    for (uint32_t i = 0; i < ni; i++) {
        for (uint32_t j = i + 1U; j < ni; j++) {
            uint32_t q = rq ^ (1U << inact[i]) ^ (1U << inact[j]);
            if (q != 0U && q != all_m && !is_used_q(q, used, nu)) return q;
        }
    }
    return 0U;
}

static uint64_t world_pattern_64(const World *ws, uint32_t nw, uint32_t q) {
    uint64_t pat = 0ULL;
    for (uint32_t i = 0; i < nw && i < 64U; i++) {
        if (world_ans(&ws[i], q)) pat |= (1ULL << i);
    }
    return pat;
}

/* Generate up to max_cands top distinct-partition candidate questions using Invariant-Guided
 * Coordinate Descent directly on borrowed dirty Q32 RAM cells tape[tape_base]! */
static uint32_t generate_candidates_on_tape(
    volatile uint32_t *tape, uint32_t tape_base,
    uint32_t n, const World *ws, uint32_t nw,
    const uint16_t *used, uint32_t nu, uint32_t k,
    uint16_t *out_qs, uint32_t max_cands
) {
    uint32_t all_m = (1U << n) - 1U;
    uint32_t active_union = 0U;
    for (uint32_t i = 0; i < nw; i++) active_union |= (uint32_t)ws[i].s;

    uint32_t freq[16];
    uint32_t bits[16];
    uint32_t nb = 0;
    uint32_t hub_mask = 0U;
    for (uint32_t b = 0; b < n; b++) {
        uint32_t f = 0;
        for (uint32_t i = 0; i < nw; i++) if ((ws[i].s >> b) & 1U) f++;
        freq[b] = f;
        if (f == nw) hub_mask |= (1U << b);
        if (f > 0U && f < nw) bits[nb++] = b;
    }
    if (nb < 2U) {
        nb = 0;
        for (uint32_t b = 0; b < n; b++) if (freq[b] > 0U) bits[nb++] = b;
    }
    for (uint32_t i = 0; i < nb; i++) {
        for (uint32_t j = i + 1U; j < nb; j++) {
            if (freq[bits[j]] > freq[bits[i]] || (freq[bits[j]] == freq[bits[i]] && bits[j] < bits[i])) {
                uint32_t tmp = bits[i]; bits[i] = bits[j]; bits[j] = tmp;
            }
        }
    }

    uint16_t cand_q[64];
    uint32_t cand_sc[64];
    uint64_t cand_pat[64];
    uint32_t nc = 0;
    uint32_t cap_lim = 1U << (k - 1U);

    #define TRY_ADD_RAW(raw_mask) do { \
        uint32_t _lq = lift_unused_mask((raw_mask), active_union, n, used, nu); \
        if (_lq != 0U) { \
            uint64_t _pat = world_pattern_64(ws, nw, _lq); \
            int _dup = 0; \
            for (uint32_t _c = 0; _c < nc; _c++) if (cand_pat[_c] == _pat) { _dup = 1; break; } \
            if (!_dup && nc < 64U) { \
                uint32_t _mc = 99U; \
                uint32_t _sc = score_q_for_k(ws, nw, _lq, k, &_mc); \
                if (_mc <= cap_lim) { \
                    cand_q[nc] = (uint16_t)_lq; \
                    cand_sc[nc] = _sc; \
                    cand_pat[nc] = _pat; \
                    nc++; \
                } \
            } \
        } \
    } while (0)

    /* Seed 1: active singletons, complements, and active pairs */
    for (uint32_t i = 0; i < nb; i++) {
        uint32_t m1 = 1U << bits[i];
        TRY_ADD_RAW(m1);
        TRY_ADD_RAW(active_union ^ m1);
    }
    for (uint32_t i = 0; i < nb && i < 8U; i++) {
        for (uint32_t j = i + 1U; j < nb && j < 8U; j++) {
            uint32_t m2 = (1U << bits[i]) | (1U << bits[j]);
            TRY_ADD_RAW(m2);
            TRY_ADD_RAW(active_union ^ m2);
        }
    }
    /* Seed 2: direct world masks, half-frequency cuts & complements */
    {
        uint32_t half_m = 0U, alt_m = 0U;
        for (uint32_t i = 0; i < nb; i++) {
            if (i < (nb / 2U)) half_m |= (1U << bits[i]);
            if (i & 1U) alt_m |= (1U << bits[i]);
        }
        TRY_ADD_RAW(half_m);
        TRY_ADD_RAW(active_union ^ half_m);
        TRY_ADD_RAW(alt_m);
        TRY_ADD_RAW(active_union ^ alt_m);
    }
    for (uint32_t i = 0; i < nw; i++) {
        uint32_t sm = (uint32_t)ws[i].s;
        TRY_ADD_RAW(sm);
        TRY_ADD_RAW(active_union ^ sm);
        TRY_ADD_RAW(all_m ^ sm);
    }

    /* Seed 3: Multi-start coordinate descent borrowing dirty Q32 RAM cell tape[tape_base]!
     * Run with BOTH hub_mask=0 (OR-star split) AND hub_mask set (AND-star split)! */
    uint32_t n_base_starts = (nb >= 4U) ? 5U : (nb + 1U);
    uint32_t n_hub_modes = (hub_mask != 0U) ? 2U : 1U;
    for (uint32_t hm = 0; hm < n_hub_modes; hm++) {
        uint32_t hbits = (hm == 1U) ? hub_mask : 0U;
        for (uint32_t st = 0; st < n_base_starts; st++) {
            uint32_t init_q = hbits | ((st == 0U) ? 0U : (1U << bits[st - 1U]));
            uint32_t saved_t = tape[tape_base];
            tape[tape_base] = saved_t ^ init_q;
            uint32_t best_sc = 0xFFFFFFFFU;
            if (init_q != 0U && init_q != all_m) {
                uint32_t mc0 = 99U;
                best_sc = score_q_for_k(ws, nw, init_q, k, &mc0);
                TRY_ADD_RAW(init_q);
            }
            for (uint32_t pass = 0; pass < 2U; pass++) {
                int imp = 0;
                for (uint32_t bi = 0; bi < nb; bi++) {
                    uint32_t idx_b = (st & 1U) ? (nb - 1U - bi) : bi;
                    uint32_t flip = 1U << bits[idx_b];
                    tape[tape_base] ^= flip;
                    uint32_t rq = tape[tape_base] ^ saved_t;
                    TRY_ADD_RAW(rq);
                    TRY_ADD_RAW(active_union ^ rq);
                    uint32_t mc = 99U;
                    uint32_t sc = score_q_for_k(ws, nw, rq, k, &mc);
                    if (sc < best_sc) {
                        best_sc = sc;
                        imp = 1;
                        continue;
                    }
                    tape[tape_base] ^= flip;
                }
                if (!imp) break;
            }
            /* Restore dirty cell bit-exact! */
            uint32_t final_q = tape[tape_base] ^ saved_t;
            tape[tape_base] ^= final_q;
        }
    }

    #undef TRY_ADD_RAW

    /* Sort candidates by score ascending */
    for (uint32_t i = 0; i < nc; i++) {
        for (uint32_t j = i + 1U; j < nc; j++) {
            if (cand_sc[j] < cand_sc[i]) {
                uint32_t ts = cand_sc[i]; cand_sc[i] = cand_sc[j]; cand_sc[j] = ts;
                uint16_t tq = cand_q[i]; cand_q[i] = cand_q[j]; cand_q[j] = tq;
                uint64_t tp = cand_pat[i]; cand_pat[i] = cand_pat[j]; cand_pat[j] = tp;
            }
        }
    }
    uint32_t out_n = (nc < max_cands) ? nc : max_cands;
    for (uint32_t i = 0; i < out_n; i++) out_qs[i] = cand_q[i];
    return out_n;
}

/* Complete depth-k recursive tree synthesizer directly inside bare-metal QEMU!
 * Returns node index (>= 0) on guaranteed winning tree, or -1 if unsolvable. */
static int32_t synthesize_tree_recursive(
    volatile uint32_t *tape, uint32_t depth_slot,
    uint32_t n, const World *ws, uint32_t nw,
    uint16_t *used, uint32_t nu, uint32_t k
) {
    g_total_nodes_explored++;
    uint32_t nl = 0, sl = 0;
    uint32_t cap = exact_cap_and_labels(ws, nw, k, &nl, &sl);
    if (nl <= 1U) {
        if (g_tree_n >= MAX_TREE_NODES) return -1;
        uint32_t idx = g_tree_n++;
        g_tree[idx].q = 0U;
        g_tree[idx].label = (uint16_t)sl;
        g_tree[idx].left = 0U;
        g_tree[idx].right = 0U;
        return (int32_t)idx;
    }
    if (k == 0U || cap > (1U << k)) return -1;

    uint16_t cands[12];
    uint32_t beam = (k >= 3U) ? 10U : 8U;
    uint32_t nc = generate_candidates_on_tape(tape, depth_slot, n, ws, nw, used, nu, k, cands, beam);

    for (uint32_t ci = 0; ci < nc; ci++) {
        uint16_t q = cands[ci];
        uint32_t saved_tree_n = g_tree_n;
        World b0[MAX_WORLDS], b1[MAX_WORLDS];
        uint32_t n0 = split_worlds(ws, nw, (uint32_t)q, 0U, b0);
        uint32_t n1 = split_worlds(ws, nw, (uint32_t)q, 1U, b1);
        used[nu] = q;
        int32_t L = synthesize_tree_recursive(tape, depth_slot + 1U, n, b0, n0, used, nu + 1U, k - 1U);
        if (L >= 0) {
            int32_t R = synthesize_tree_recursive(tape, depth_slot + 1U, n, b1, n1, used, nu + 1U, k - 1U);
            if (R >= 0 && g_tree_n < MAX_TREE_NODES) {
                uint32_t idx = g_tree_n++;
                g_tree[idx].q = q;
                g_tree[idx].label = 0U;
                g_tree[idx].left = (uint8_t)L;
                g_tree[idx].right = (uint8_t)R;
                return (int32_t)idx;
            }
        }
        g_tree_n = saved_tree_n;
    }
    return -1;
}

/* Exhaustively replay EVERY hidden world + EVERY legal 0..r adversarial lie pattern against the tree! */
static void play_all_adversarial_paths(
    uint32_t node_idx, const World *truth, uint32_t rem_lies,
    uint32_t *games_played, uint32_t *wrong_answers
) {
    const TreeNode *nd = &g_tree[node_idx];
    if (nd->q == 0U) {
        (*games_played)++;
        if ((uint32_t)nd->label != world_label(truth->s)) (*wrong_answers)++;
        return;
    }
    uint32_t true_ans = world_ans(truth, (uint32_t)nd->q);
    /* Honest reply */
    play_all_adversarial_paths(true_ans ? nd->right : nd->left, truth, rem_lies, games_played, wrong_answers);
    /* Adversarial lie reply (if budget remains) */
    if (rem_lies > 0U) {
        play_all_adversarial_paths(true_ans ? nd->left : nd->right, truth, rem_lies - 1U, games_played, wrong_answers);
    }
}

static void run_op1_recursive_compass(
    volatile uint32_t *tape, const uint8_t *payload, uint32_t payload_len
) {
    uint32_t pos = 0;
    uint32_t n_boards = rd_u32(payload + pos); pos += 4U;
    uint32_t solved_exp_sol = 0, total_exp_sol = 0;
    uint32_t rejected_exp_trapped = 0, total_exp_trapped = 0;
    uint32_t false_guarantees = 0;
    uint32_t total_games = 0, total_wrong = 0;
    uint32_t null_pass = 0;
    uint32_t lcg = 0x51A7BEEFU;
    g_total_nodes_explored = 0;

    for (uint32_t bi = 0; bi < n_boards && pos + 20U <= payload_len; bi++) {
        uint32_t seed = rd_u32(payload + pos); pos += 4U;
        uint32_t n    = rd_u32(payload + pos); pos += 4U;
        uint32_t k    = rd_u32(payload + pos); pos += 4U;
        uint32_t exp_sol = rd_u32(payload + pos); pos += 4U;
        uint32_t nw   = rd_u32(payload + pos); pos += 4U;
        uint32_t nu   = rd_u32(payload + pos); pos += 4U;
        World ws[MAX_WORLDS];
        uint16_t used[MAX_USED];
        for (uint32_t i = 0; i < nw; i++) {
            uint32_t packed = rd_u32(payload + pos); pos += 4U;
            if (i < MAX_WORLDS) {
                ws[i].s = (uint16_t)(packed & 0xFFFFU);
                ws[i].d = (uint8_t)((packed >> 16) & 0xFFU);
                ws[i].r = (uint8_t)((packed >> 24) & 0xFFU);
            }
        }
        for (uint32_t i = 0; i < nu; i++) {
            uint16_t uq = rd_u16(payload + pos); pos += 2U;
            if (i < MAX_USED) used[i] = uq;
        }
        if (nu & 1U) pos += 2U; /* 4-byte align */

        g_tree_n = 0;
        int32_t root = synthesize_tree_recursive(tape, 0U, n, ws, nw, used, nu, k);
        uint32_t b_games = 0, b_wrong = 0;
        if (root >= 0) {
            for (uint32_t i = 0; i < nw; i++) {
                play_all_adversarial_paths((uint32_t)root, &ws[i], ws[i].r, &b_games, &b_wrong);
            }
            total_games += b_games;
            total_wrong += b_wrong;
        }

        if (exp_sol) {
            total_exp_sol++;
            if (root >= 0 && b_wrong == 0U) solved_exp_sol++;
        } else {
            total_exp_trapped++;
            if (root < 0) rejected_exp_trapped++;
            else false_guarantees++;
        }

        /* Random-coset null control at root on solvable boards */
        if (exp_sol) {
            lcg = lcg * 1664525U + 1013904223U;
            uint32_t all_m = (1U << n) - 1U;
            uint32_t rq = (lcg % (all_m - 1U)) + 1U;
            uint32_t mc = 99U;
            (void)score_q_for_k(ws, nw, rq, k, &mc);
            if (mc <= (1U << (k - 1U))) null_pass++;
        }

        if (bi < 6U || !exp_sol || (exp_sol && root < 0)) {
            serial_puts("BOARD "); serial_put_u32(seed);
            serial_puts(" n="); serial_put_u32(n);
            serial_puts(" exp="); serial_put_u32(exp_sol);
            serial_puts(" solved="); serial_put_u32(root >= 0 ? 1U : 0U);
            serial_puts(" q0="); serial_put_u32(root >= 0 ? (uint32_t)g_tree[root].q : 0U);
            serial_puts(" nodes="); serial_put_u32(g_tree_n);
            serial_puts(" games="); serial_put_u32(b_games);
            serial_puts(" wrong="); serial_put_u32(b_wrong);
            serial_puts("\n");
        }
    }

    serial_puts("OP1_SUMMARY solved="); serial_put_u32(solved_exp_sol);
    serial_putc('/'); serial_put_u32(total_exp_sol);
    serial_puts(" trapped_rejected="); serial_put_u32(rejected_exp_trapped);
    serial_putc('/'); serial_put_u32(total_exp_trapped);
    serial_puts(" false_guarantees="); serial_put_u32(false_guarantees);
    serial_puts(" adv_games="); serial_put_u32(total_games);
    serial_puts(" adv_wrong="); serial_put_u32(total_wrong);
    serial_puts(" nodes_explored="); serial_put_u32(g_total_nodes_explored);
    serial_puts(" null_cap_pass="); serial_put_u32(null_pass);
    serial_putc('/'); serial_put_u32(total_exp_sol);
    serial_puts("\n");
}

/* ============================================================================
 * OP 2: WAVE 26B LINEAR s=2m (50% CLEAN!) m=8, s=16, t=13 ON 16 DIRTY Q32 CELLS
 * ============================================================================ */
static uint16_t s2m_trans[4096];
static uint32_t s2m_poly[13][24]; /* 715 bits -> 23 uint32 words */
static uint8_t  s2m_act_off[16];
static uint8_t  s2m_act_len[16];
static uint8_t  s2m_act_flat[160];
static uint32_t s2m_a[12][2];
static uint32_t s2m_depth_sz[5];
static uint32_t s2m_trans_off[4];

static uint32_t eval_s2m_from_tape(const volatile uint32_t *tape, uint32_t base, uint32_t j_idx) {
    uint8_t cur[716], nxt[716];
    cur[0] = 1U;
    for (uint32_t d = 0; d < 4U; d++) {
        uint32_t val = 0;
        for (uint32_t bit = 0; bit < 4U; bit++) {
            if (tape[base + d * 4U + bit] & 0x80000000U) val |= (1U << bit);
        }
        uint32_t alen = s2m_act_len[val];
        if (alen == 0U) return 0U;
        uint32_t aoff = s2m_act_off[val];
        uint32_t csz = s2m_depth_sz[d];
        uint32_t nsz = s2m_depth_sz[d + 1U];
        memset(nxt, 0, nsz);
        const uint16_t *tr_base = s2m_trans + s2m_trans_off[d];
        for (uint32_t si = 0; si < csz; si++) {
            if (!cur[si]) continue;
            const uint16_t *tr = tr_base + si * 10U;
            for (uint32_t k = 0; k < alen; k++) {
                nxt[tr[s2m_act_flat[aoff + k]]] ^= 1U;
            }
        }
        memcpy(cur, nxt, nsz);
    }
    uint32_t par = 0U;
    for (uint32_t i = 0; i < 715U; i++) {
        if (cur[i] && ((s2m_poly[j_idx][i >> 5] >> (i & 31U)) & 1U)) par ^= 1U;
    }
    return par;
}

static uint32_t exec_s2m_and16_on_tape(
    volatile uint32_t *tape, uint32_t base, uint32_t x8, int omit_f0, int skip_uncompute
) {
    uint32_t f0 = eval_s2m_from_tape(tape, base, 0U);
    uint32_t acc = omit_f0 ? 0U : f0;
    for (uint32_t j = 0; j < 12U; j++) {
        uint32_t c0 = s2m_a[j][0];
        uint32_t c1 = s2m_a[j][1];
        /* Disturb 16 dirty Q32 RAM cells by phase pi (0x80000000U) */
        for (uint32_t bi = 0; bi < 4U; bi++) {
            uint32_t bsh = (((x8 >> (2U * bi)) & 1U) ? c0 : 0U) ^ (((x8 >> (2U * bi + 1U)) & 1U) ? c1 : 0U);
            for (uint32_t bit = 0; bit < 4U; bit++) {
                if ((bsh >> bit) & 1U) tape[base + bi * 4U + bit] ^= 0x80000000U;
            }
        }
        acc ^= eval_s2m_from_tape(tape, base, j + 1U);
        /* Uncompute (unless NK3 kill!) */
        if (!(skip_uncompute && j == 11U)) {
            for (uint32_t bi = 0; bi < 4U; bi++) {
                uint32_t bsh = (((x8 >> (2U * bi)) & 1U) ? c0 : 0U) ^ (((x8 >> (2U * bi + 1U)) & 1U) ? c1 : 0U);
                for (uint32_t bit = 0; bit < 4U; bit++) {
                    if ((bsh >> bit) & 1U) tape[base + bi * 4U + bit] ^= 0x80000000U;
                }
            }
        }
    }
    return acc;
}

static void run_op2_linear_s2m_and16(
    volatile uint32_t *tape, const uint8_t *payload, uint32_t payload_len
) {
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

    uint32_t errs = 0, nk2_errs = 0, null_errs = 0;
    uint32_t lcg = 0x26B01613U;
    for (uint32_t t = 0; t < 1024U; t++) {
        uint32_t x8;
        if (t < 64U) x8 = 0xFFU;
        else if (t < 64U + 8U * 16U) x8 = 0xFFU ^ (1U << ((t - 64U) & 7U));
        else if (t < 64U + 8U * 16U + 128U) {
            lcg = lcg * 1664525U + 1013904223U;
            uint32_t b0 = lcg & 7U;
            uint32_t b1 = (lcg >> 3) & 7U;
            x8 = 0xFFU ^ (1U << b0) ^ (1U << b1);
        } else {
            lcg = lcg * 1664525U + 1013904223U;
            x8 = lcg & 0xFFU;
        }
        uint32_t base = (t * 16U) & (TAPE_CELLS - 16U);
        uint32_t want = (x8 == 0xFFU) ? 1U : 0U;
        uint32_t got = exec_s2m_and16_on_tape(tape, base, x8, 0, 0);
        if (got != want) errs++;
        uint32_t nk2 = exec_s2m_and16_on_tape(tape, base, x8, 1, 0);
        if (nk2 != want) nk2_errs++;
        if ((parity32(x8 ^ (t & 0xFFU))) != want) null_errs++;
    }

    /* NK3 skip-uncompute SHA-256 kill on shadow buffer at KILL_ADDR */
    volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
    memcpy((void *)KILL_ADDR, (const void *)TAPE_ADDR, TAPE_BYTES);
    uint8_t ksha0[32], ksha1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ksha0);
    (void)exec_s2m_and16_on_tape(ktape, 0U, 0xFFU, 0, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ksha1);
    uint32_t nk3_caught = sha_eq(ksha0, ksha1) ? 0U : 1U;

    serial_puts("OP2_S2M_AND16 tests=1024 errs="); serial_put_u32(errs);
    serial_puts(" nk2="); serial_put_u32(nk2_errs);
    serial_puts(" null="); serial_put_u32(null_errs);
    serial_puts(" nk3_caught="); serial_put_u32(nk3_caught);
    serial_puts("\n");
}

/* ============================================================================
 * OP 3: WAVE 25C OVOID AND_30 (m=8, s=30, t=9) LOADED VIA -initrd
 * ============================================================================ */
static uint32_t ov_a[8][2];
static uint32_t ov_hs[8];
static uint32_t ov_foff[10];
static uint32_t ov_terms[4096];

static uint32_t eval_ov30_from_tape(const volatile uint32_t *tape, uint32_t base, uint32_t j_idx) {
    uint32_t r_cap = 0U;
    for (uint32_t b = 0; b < 6U; b++) {
        if (tape[base + b] & 0x80000000U) r_cap |= (1U << b);
    }
    uint8_t dp[343], ndp[343];
    memset(dp, 0, 343U);
    dp[0] = 1U;
    for (uint32_t col = 0; col < 6U; col++) {
        uint32_t cb = 0U;
        for (uint32_t b = 0; b < 4U; b++) {
            if (tape[base + 6U + col * 4U + b] & 0x80000000U) cb |= (1U << b);
        }
        if (!cb) return 0U;
        memset(ndp, 0, 343U);
        for (uint32_t idx = 0; idx < 343U; idx++) {
            if (!dp[idx]) continue;
            uint32_t c0 = idx / 49U;
            uint32_t rem = idx % 49U;
            uint32_t c1 = rem / 7U;
            uint32_t c2 = rem % 7U;
            if ((cb & 1U) && c0 < 6U) ndp[idx + 49U] ^= 1U;
            if ((cb & 2U) && c1 < 6U) ndp[idx + 7U] ^= 1U;
            if ((cb & 4U) && c2 < 6U) ndp[idx + 1U] ^= 1U;
            if (cb & 8U) ndp[idx] ^= 1U;
        }
        memcpy(dp, ndp, 343U);
    }
    uint32_t acc = 0U;
    uint32_t st = ov_foff[j_idx], en = ov_foff[j_idx + 1U];
    for (uint32_t i = st; i < en; i++) {
        uint32_t pk = ov_terms[i];
        uint32_t dp_idx = pk >> 6;
        uint32_t om = pk & 63U;
        if (dp[dp_idx] && ((r_cap & om) == om)) acc ^= 1U;
    }
    return acc;
}

static uint32_t exec_ov30_on_tape(
    volatile uint32_t *tape, uint32_t base, uint32_t x8, int omit_f0, int skip_uncompute
) {
    uint32_t f0 = eval_ov30_from_tape(tape, base, 0U);
    uint32_t acc = omit_f0 ? 0U : f0;
    for (uint32_t j = 0; j < 8U; j++) {
        uint32_t sh_cap = ((x8 & 1U) ? ov_a[j][0] : 0U) ^ ((x8 & 2U) ? ov_a[j][1] : 0U);
        uint32_t hj = ov_hs[j];
        for (uint32_t b = 0; b < 6U; b++) if ((sh_cap >> b) & 1U) tape[base + b] ^= 0x80000000U;
        for (uint32_t col = 0; col < 6U; col++) {
            if ((x8 >> (2U + col)) & 1U) {
                for (uint32_t b = 0; b < 4U; b++) if ((hj >> b) & 1U) tape[base + 6U + col * 4U + b] ^= 0x80000000U;
            }
        }
        acc ^= eval_ov30_from_tape(tape, base, j + 1U);
        if (!(skip_uncompute && j == 7U)) {
            for (uint32_t b = 0; b < 6U; b++) if ((sh_cap >> b) & 1U) tape[base + b] ^= 0x80000000U;
            for (uint32_t col = 0; col < 6U; col++) {
                if ((x8 >> (2U + col)) & 1U) {
                    for (uint32_t b = 0; b < 4U; b++) if ((hj >> b) & 1U) tape[base + 6U + col * 4U + b] ^= 0x80000000U;
                }
            }
        }
    }
    return acc;
}

static void run_op3_ovoid_and30(
    volatile uint32_t *tape, const uint8_t *payload, uint32_t payload_len
) {
    (void)payload_len;
    uint32_t pos = 0;
    for (uint32_t j = 0; j < 8U; j++) {
        ov_a[j][0] = rd_u32(payload + pos); pos += 4U;
        ov_a[j][1] = rd_u32(payload + pos); pos += 4U;
    }
    for (uint32_t j = 0; j < 8U; j++) { ov_hs[j] = rd_u32(payload + pos); pos += 4U; }
    for (uint32_t j = 0; j < 10U; j++) { ov_foff[j] = rd_u32(payload + pos); pos += 4U; }
    uint32_t n_terms = ov_foff[9];
    for (uint32_t i = 0; i < n_terms && i < 4096U; i++) { ov_terms[i] = rd_u32(payload + pos); pos += 4U; }

    uint32_t errs = 0, nk2_errs = 0;
    uint32_t lcg = 0x25C03009U;
    for (uint32_t t = 0; t < 512U; t++) {
        uint32_t x8;
        if (t < 64U) x8 = 0xFFU;
        else if (t < 64U + 8U * 16U) x8 = 0xFFU ^ (1U << ((t - 64U) & 7U));
        else { lcg = lcg * 1664525U + 1013904223U; x8 = lcg & 0xFFU; }
        uint32_t base = (t * 32U) & (TAPE_CELLS - 32U);
        uint32_t want = (x8 == 0xFFU) ? 1U : 0U;
        if (exec_ov30_on_tape(tape, base, x8, 0, 0) != want) errs++;
        if (exec_ov30_on_tape(tape, base, x8, 1, 0) != want) nk2_errs++;
    }

    volatile uint32_t *ktape = (volatile uint32_t *)KILL_ADDR;
    memcpy((void *)KILL_ADDR, (const void *)TAPE_ADDR, TAPE_BYTES);
    uint8_t ksha0[32], ksha1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ksha0);
    (void)exec_ov30_on_tape(ktape, 0U, 0xFFU, 0, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, ksha1);
    uint32_t nk3_caught = sha_eq(ksha0, ksha1) ? 0U : 1U;

    serial_puts("OP3_OVOID_AND30 tests=512 errs="); serial_put_u32(errs);
    serial_puts(" nk2="); serial_put_u32(nk2_errs);
    serial_puts(" nk3_caught="); serial_put_u32(nk3_caught);
    serial_puts("\n");
}

void kmain(uint32_t mb_magic, uint32_t mbi_addr) {
    serial_init();
    serial_puts("BOOT_NEON_VM_V26\n");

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

    NeonPktHeader hdr;
    memcpy(&hdr, pkt, sizeof(NeonPktHeader));
    const uint8_t *payload = pkt + sizeof(NeonPktHeader);

    /* Initialize 4,096-byte dirty Q32 phase/pi physical RAM tape */
    volatile uint32_t *tape = (volatile uint32_t *)TAPE_ADDR;
    uint32_t st = hdr.tape_seed;
    for (uint32_t i = 0; i < TAPE_CELLS; i++) {
        st = st * 1664525U + 1013904223U;
        tape[i] = st;
    }
    uint8_t sha_before[32], sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_before);
    serial_puts("TAPE_BEFORE "); serial_put_sha(sha_before); serial_puts("\n");

    if (hdr.opcode == OP_RECURSIVE_COMPASS_SCORE27) {
        run_op1_recursive_compass(tape, payload, hdr.payload_bytes);
    } else if (hdr.opcode == OP_WALL3_LINEAR_S2M_AND16) {
        run_op2_linear_s2m_and16(tape, payload, hdr.payload_bytes);
    } else if (hdr.opcode == OP_WALL3_OVOID_AND30) {
        run_op3_ovoid_and30(tape, payload, hdr.payload_bytes);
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
