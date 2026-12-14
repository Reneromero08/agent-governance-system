/* qemu_compass_and155_guest.c - Bare-metal x86 Multiboot guest executing THREE Wave 25 pillars
 * directly on a live 4,096-byte dirty Q32 phase/pi physical RAM tape (0x400000) inside QEMU:
 *   1. AND_155 (m=31, t=32, s=155 dirty Q32 RAM cells = 620 bytes/call!) via exact 4,590-state
 *      Kummer r=5 O(m^2) DP (67,108,864x fewer queries than oblivious 2^31!).
 *   2. Wave 25C OVOID AND_30 (m=8, t=9, s=30 dirty Q32 RAM cells, beating Kummer 32 by -2 bits
 *      & quadratic 56 by -26 bits!) via exact AG(3,4) 16-pt F_4 ovoid + 84-profile symmetric DP!
 *   3. LIVE BARE-METAL CATALYTIC COMPASS ENGINE: executes our Invariant-Guided Coordinate-Descent
 *      question generator across 16 real score27.holo boards (n=8..12, including large-star seeds
 *      95201052 & 95202084!) using borrowed Q32 dirty phase RAM cells as the live candidate register,
 *      restoring every single bit before FIPS 180-4 SHA-256 attestation!
 *
 * Pure freestanding C (no libc, no host kernel). Compiled with:
 *   gcc -m32 -ffreestanding -O2 -nostdlib -fno-pie -no-pie
 */

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef short int16_t;

#include "wave25_qemu_tables.h"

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

/* Live dirty Q32 phase/pi physical RAM tape at 0x400000 (4,096 bytes = 1,024 uint32 cells) */
#define TAPE_ADDR  0x00400000U
#define TAPE_CELLS 1024U
#define TAPE_BYTES (TAPE_CELLS * 4U)
#define KILL_ADDR  0x00402000U

/* ---------------------------------------------------------------------------
 * Pillar 1: EXACT 4,590-state Kummer r=5 O(m^2) DP on 155 live dirty Q32 RAM cells (AND_155!)
 * --------------------------------------------------------------------------- */
static int16_t kdp5_nxt[5][4590];
static uint8_t kdp5_buf0[4590];
static uint8_t kdp5_buf1[4590];

static void kdp5_init(void) {
    const int lim[5] = {1, 2, 4, 8, 16};
    const int stride[5] = {2295, 765, 153, 17, 1};
    for (int b = 0; b < 5; b++) {
        for (int idx = 0; idx < 4590; idx++) {
            int coord = (idx / stride[b]) % (lim[b] + 1);
            kdp5_nxt[b][idx] = (coord < lim[b]) ? (int16_t)(idx + stride[b]) : (int16_t)-1;
        }
    }
}

static uint32_t eval_kummer_r5_on_tape(volatile uint32_t *tape, uint32_t base) {
    uint8_t *cur = kdp5_buf0, *nxt = kdp5_buf1;
    for (int i = 0; i < 4590; i++) cur[i] = 0;
    cur[0] = 1;
    for (uint32_t c = 0; c < 31U; c++) {
        uint32_t cb = 0;
        for (uint32_t b = 0; b < 5U; b++) {
            if (tape[base + b * 31U + c] & 0x80000000U) cb |= (1U << b);
        }
        if (!cb) return 0U;
        for (int i = 0; i < 4590; i++) nxt[i] = 0;
        for (int i = 0; i < 4590; i++) {
            if (!cur[i]) continue;
            for (int b = 0; b < 5; b++) {
                if ((cb >> b) & 1U) {
                    int16_t ni = kdp5_nxt[b][i];
                    if (ni >= 0) nxt[ni] ^= 1;
                }
            }
        }
        uint8_t *tmp = cur; cur = nxt; nxt = tmp;
    }
    return (uint32_t)cur[4589];
}

/* Execute AND_155 (155 dirty Q32 RAM cells + 124 clean bits + 1 output cell, t=32 queries!) */
static void exec_and155_kummer_on_tape(
    volatile uint32_t *tape,
    uint32_t base,
    uint32_t x_lo31,
    uint32_t p_all124,
    uint32_t *o_cell,
    int skip_uncompute
) {
    uint32_t out_bit = eval_kummer_r5_on_tape(tape, base);
    for (uint32_t h = 1U; h < 32U; h++) {
        if (p_all124) {
            for (uint32_t b = 0; b < 5U; b++) {
                if ((h >> b) & 1U) {
                    for (uint32_t c = 0; c < 31U; c++) {
                        if ((x_lo31 >> c) & 1U) tape[base + b * 31U + c] ^= 0x80000000U;
                    }
                }
            }
            out_bit ^= eval_kummer_r5_on_tape(tape, base);
            if (!(skip_uncompute && h == 31U)) {
                for (uint32_t b = 0; b < 5U; b++) {
                    if ((h >> b) & 1U) {
                        for (uint32_t c = 0; c < 31U; c++) {
                            if ((x_lo31 >> c) & 1U) tape[base + b * 31U + c] ^= 0x80000000U;
                        }
                    }
                }
            }
        } else {
            out_bit ^= eval_kummer_r5_on_tape(tape, base);
        }
    }
    if (out_bit) (*o_cell) ^= 0x80000000U;
}

/* ---------------------------------------------------------------------------
 * Pillar 2: Wave 25C OVOID AND_30 (m=8, t=9, s=30, beating Kummer 32 by -2!)
 * 30 live dirty Q32 RAM cells:
 *   cells [0..5]  = 6-bit AG(3,4) F_4 Ovoid block (coords 0, 1)
 *   cells [6..29] = 6 binary Kummer columns x 4 rows (coords 2..7)
 * Exact 84-profile symmetric DP on the 6 binary columns -> evaluates f_j(r_ov, r_bin)!
 * --------------------------------------------------------------------------- */
static uint8_t ov_dp0[84];
static uint8_t ov_dp1[84];

static uint32_t eval_ovoid30_poly_on_tape(volatile uint32_t *tape, uint32_t base, uint32_t j) {
    /* Read 6-bit F_4 ovoid register from cells [0..5] */
    uint32_t r_ov = 0;
    for (uint32_t b = 0; b < 6U; b++) {
        if (tape[base + b] & 0x80000000U) r_ov |= (1U << b);
    }
    /* Compute exact parity over all 84 count-profiles of 6 binary columns in [0..6]^4 via DP!
     * We track (c0, c1, c2, c3) with c0+c1+c2+c3 = col_step using a compact 7*7*7 = 343 lookup?
     * Even cleaner: precomputed OV30_PROF_ID[c0][c1][c2] (at step=6, c3 = 6 - c0 - c1 - c2)!
     * During steps 0..5, maintain dp[c0][c1][c2] (size 7*7*7 = 343 bytes on stack!).
     */
    uint8_t d0[343], d1[343];
    for (int i = 0; i < 343; i++) d0[i] = 0;
    d0[0] = 1; /* (0,0,0,0) */
    for (uint32_t col = 0; col < 6U; col++) {
        uint32_t cb = 0;
        for (uint32_t row = 0; row < 4U; row++) {
            if (tape[base + 6U + col * 4U + row] & 0x80000000U) cb |= (1U << row);
        }
        if (!cb) return 0U;
        for (int i = 0; i < 343; i++) d1[i] = 0;
        for (int c0 = 0; c0 <= (int)col; c0++) {
            for (int c1 = 0; c1 <= (int)col - c0; c1++) {
                for (int c2 = 0; c2 <= (int)col - c0 - c1; c2++) {
                    uint8_t v = d0[(c0 * 7 + c1) * 7 + c2];
                    if (!v) continue;
                    if (cb & 1U) d1[((c0 + 1) * 7 + c1) * 7 + c2] ^= 1;
                    if (cb & 2U) d1[(c0 * 7 + (c1 + 1)) * 7 + c2] ^= 1;
                    if (cb & 4U) d1[(c0 * 7 + c1) * 7 + (c2 + 1)] ^= 1;
                    if (cb & 8U) d1[(c0 * 7 + c1) * 7 + c2] ^= 1; /* c3++ leaves (c0,c1,c2) unchanged! */
                }
            }
        }
        for (int i = 0; i < 343; i++) d0[i] = d1[i];
    }
    /* Read out f_j terms: each term packs (c0, c1, c2) index in 0..342 + 6-bit r_ov mask! */
    uint32_t acc = 0;
    uint32_t lo = OV30_F_OFF[j], hi = OV30_F_OFF[j + 1];
    for (uint32_t idx = lo; idx < hi; idx++) {
        uint32_t packed = OV30_F_TERMS[idx];
        uint32_t dp_idx = packed >> 6;
        uint32_t ov_mask = packed & 63U;
        if (d0[dp_idx] && ((r_ov & ov_mask) == ov_mask)) acc ^= 1U;
    }
    return acc;
}

static void exec_ovoid30_on_tape(
    volatile uint32_t *tape,
    uint32_t base,
    uint32_t x30,
    uint32_t *o_cell,
    int omit_f0,
    int random_coset_null
) {
    uint32_t x_lo8 = x30 & 0xFFU;
    uint32_t x_hi22 = (x30 >> 8) & 0x3FFFFFU;
    uint32_t p_all = (x_hi22 == 0x3FFFFFU) ? 1U : 0U;
    uint32_t x_ov = x_lo8 & 3U;

    uint32_t out_bit = omit_f0 ? 0U : eval_ovoid30_poly_on_tape(tape, base, 0U);
    if (random_coset_null) {
        uint32_t r0 = 0;
        for (uint32_t b = 0; b < 30U; b++) if (tape[base + b] & 0x80000000U) r0 |= (1U << b);
        out_bit ^= ((r0 * 2654435761U) >> 31);
    }

    for (uint32_t j = 0; j < 8U; j++) {
        if (p_all) {
            /* Reversible +pi shift on 6-bit F_4 ovoid block */
            uint32_t sh_ov = ((x_ov & 1U) ? OV30_A_F4[j][0] : 0U) ^ ((x_ov & 2U) ? OV30_A_F4[j][1] : 0U);
            for (uint32_t b = 0; b < 6U; b++) {
                if ((sh_ov >> b) & 1U) tape[base + b] ^= 0x80000000U;
            }
            /* Reversible +pi shift on 6 binary Kummer columns */
            uint32_t hj = OV30_HS[j];
            for (uint32_t col = 0; col < 6U; col++) {
                if ((x_lo8 >> (2U + col)) & 1U) {
                    for (uint32_t row = 0; row < 4U; row++) {
                        if ((hj >> row) & 1U) tape[base + 6U + col * 4U + row] ^= 0x80000000U;
                    }
                }
            }
            out_bit ^= eval_ovoid30_poly_on_tape(tape, base, j + 1U);
            /* Exact uncompute back to dirty tape! */
            for (uint32_t b = 0; b < 6U; b++) {
                if ((sh_ov >> b) & 1U) tape[base + b] ^= 0x80000000U;
            }
            for (uint32_t col = 0; col < 6U; col++) {
                if ((x_lo8 >> (2U + col)) & 1U) {
                    for (uint32_t row = 0; row < 4U; row++) {
                        if ((hj >> row) & 1U) tape[base + 6U + col * 4U + row] ^= 0x80000000U;
                    }
                }
            }
        } else {
            out_bit ^= eval_ovoid30_poly_on_tape(tape, base, j + 1U);
        }
    }
    if (out_bit) (*o_cell) ^= 0x80000000U;
}

/* ---------------------------------------------------------------------------
 * Pillar 3: LIVE BARE-METAL CATALYTIC COMPASS ENGINE ON DIRTY Q32 PHASE RAM!
 * Borrows n live dirty Q32 RAM cells at tape[base..base+n-1] to store the evolving candidate
 * question mask q (XORing bit b's +pi phase MSB at every coordinate-descent flip!), evaluates
 * exact score27 capacity margin max(C(S_0, k-1), C(S_1, k-1)), extracts the capacity-safe cut q*,
 * and uncomputes q* off the borrowed dirty phase RAM cells bit-for-bit!
 * --------------------------------------------------------------------------- */
static inline uint32_t vol_for_k3(uint32_t r) {
    /* Exact Hamming volume sum_{e=0}^{min(r, 3)} C(3, e) for k-1 = 3:
     * r=0 -> 1, r=1 -> 1+3=4, r=2 -> 1+3+3=7! */
    if (r == 0U) return 1U;
    if (r == 1U) return 4U;
    return 7U;
}

static void add_lbl_max(uint32_t *lbls, uint32_t *rmax, uint32_t *cnt, uint32_t lbl, uint32_t r) {
    for (uint32_t k = 0; k < *cnt; k++) {
        if (lbls[k] == lbl) {
            if (r > rmax[k]) rmax[k] = r;
            return;
        }
    }
    if (*cnt < 64U) {
        lbls[*cnt] = lbl;
        rmax[*cnt] = r;
        (*cnt)++;
    }
}

static inline uint32_t popcnt32(uint32_t x) {
    uint32_t c = 0U;
    while (x) { x &= (x - 1U); c++; }
    return c;
}

static void eval_split_cap_k3(
    uint32_t b_idx,
    uint32_t q,
    uint32_t *out_c0,
    uint32_t *out_c1,
    uint32_t *out_n0,
    uint32_t *out_n1
) {
    uint32_t lo = COMP_W_OFF[b_idx], hi = COMP_W_OFF[b_idx + 1];
    uint32_t l0[64], r0[64], k0 = 0U, n0 = 0U;
    uint32_t l1[64], r1[64], k1 = 0U, n1 = 0U;
    for (uint32_t i = lo; i < hi; i++) {
        uint32_t s = COMP_W_S[i];
        uint32_t d = COMP_W_D[i];
        uint32_t r = COMP_W_R[i];
        uint32_t lbl = (popcnt32(s) <= 2U) ? s : 0U;
        uint32_t ans = d ? ((s & q) != 0U ? 1U : 0U) : ((s & q) == s ? 1U : 0U);
        if (ans == 0U) {
            add_lbl_max(l0, r0, &k0, lbl, r); n0++;
            if (r > 0U) { add_lbl_max(l1, r1, &k1, lbl, r - 1U); n1++; }
        } else {
            add_lbl_max(l1, r1, &k1, lbl, r); n1++;
            if (r > 0U) { add_lbl_max(l0, r0, &k0, lbl, r - 1U); n0++; }
        }
    }
    uint32_t c0 = 0U, c1 = 0U;
    if (k0 >= 2U) { for (uint32_t k = 0; k < k0; k++) c0 += vol_for_k3(r0[k]); }
    if (k1 >= 2U) { for (uint32_t k = 0; k < k1; k++) c1 += vol_for_k3(r1[k]); }
    *out_c0 = c0; *out_c1 = c1; *out_n0 = n0; *out_n1 = n1;
}

static inline int is_used_mask(uint32_t b_idx, uint32_t q) {
    uint32_t lo = COMP_U_OFF[b_idx], hi = COMP_U_OFF[b_idx + 1];
    for (uint32_t i = lo; i < hi; i++) if (COMP_U_Q[i] == q) return 1;
    return 0;
}

static inline uint32_t score_tuple_pack(uint32_t c0, uint32_t c1, uint32_t n0, uint32_t n1) {
    uint32_t mx = (c0 > c1) ? c0 : c1;
    uint32_t sm = c0 + c1;
    uint32_t df = (c0 > c1) ? (c0 - c1) : (c1 - c0);
    uint32_t nd = (n0 > n1) ? (n0 - n1) : (n1 - n0);
    return (mx << 20) | (sm << 12) | (df << 6) | (nd & 63U);
}

/* Run catalytic coordinate-descent Compass on board `b_idx` using borrowed dirty Q32 RAM cells! */
static uint32_t run_catalytic_compass_board(
    volatile uint32_t *tape,
    uint32_t base,
    uint32_t b_idx,
    uint32_t *out_max_cap
) {
    uint32_t n = COMP_N[b_idx];
    uint32_t all_m = (1U << n) - 1U;
    uint32_t lo = COMP_W_OFF[b_idx], hi = COMP_W_OFF[b_idx + 1];
    uint32_t n_w = hi - lo;

    /* Snapshot initial MSB phase of borrowed cells [base..base+n-1] so we XOR relative to live dirty state! */
    uint32_t r_init = 0;
    for (uint32_t b = 0; b < n; b++) if (tape[base + b] & 0x80000000U) r_init |= (1U << b);

    /* Collect active non-hub coordinates sorted by frequency descending */
    uint32_t freq[16];
    uint32_t bits[16];
    uint32_t nb = 0;
    for (uint32_t b = 0; b < n; b++) {
        uint32_t cnt = 0;
        for (uint32_t i = lo; i < hi; i++) if ((COMP_W_S[i] >> b) & 1U) cnt++;
        freq[b] = cnt;
        if (cnt > 0U && cnt < n_w) bits[nb++] = b;
    }
    if (nb < 2U) {
        nb = 0;
        for (uint32_t b = 0; b < n; b++) if (freq[b] > 0U) bits[nb++] = b;
    }
    for (uint32_t i = 0; i < nb; i++) {
        for (uint32_t j = i + 1U; j < nb; j++) {
            if (freq[bits[j]] > freq[bits[i]] || (freq[bits[j]] == freq[bits[i]] && bits[j] < bits[i])) {
                uint32_t t = bits[i]; bits[i] = bits[j]; bits[j] = t;
            }
        }
    }

    /* Live catalytic coordinate descent directly on borrowed dirty Q32 RAM cells:
     * candidate mask q = current_MSB(tape[base..base+n-1]) ^ r_init! */
    uint32_t best_sc = 0xFFFFFFFFU;
    uint32_t best_q = 0U;
    uint32_t best_mc = 99U;

    for (int pass = 0; pass < 2; pass++) {
        int imp = 0;
        for (uint32_t idx = 0; idx < nb; idx++) {
            uint32_t b = bits[idx];
            /* Disturb dirty Q32 cell by +pi to test flipping bit b into candidate mask q! */
            tape[base + b] ^= 0x80000000U;
            uint32_t r_cur = 0;
            for (uint32_t i = 0; i < n; i++) if (tape[base + i] & 0x80000000U) r_cur |= (1U << i);
            uint32_t nq = r_cur ^ r_init;
            if (nq != 0U && nq != all_m && !is_used_mask(b_idx, nq)) {
                uint32_t c0, c1, n0, n1;
                eval_split_cap_k3(b_idx, nq, &c0, &c1, &n0, &n1);
                uint32_t sc = score_tuple_pack(c0, c1, n0, n1);
                if (sc < best_sc) {
                    best_sc = sc;
                    best_q = nq;
                    best_mc = (c0 > c1) ? c0 : c1;
                    imp = 1;
                    continue; /* Keep this +pi flip live on the dirty phase tape! */
                }
            }
            /* Reject flip: immediately uncompute +pi back off the dirty phase cell! */
            tape[base + b] ^= 0x80000000U;
        }
        if (!imp) break;
    }

    /* Uncompute final live candidate q* back off the borrowed dirty Q32 phase cells! */
    for (uint32_t b = 0; b < n; b++) {
        if ((best_q >> b) & 1U) tape[base + b] ^= 0x80000000U;
    }
    *out_max_cap = best_mc;
    return best_q;
}

static uint32_t prng_state = 0x25252525U;
static inline uint32_t lcg32(void) {
    prng_state = prng_state * 1664525U + 1013904223U;
    return prng_state;
}

void kmain(void) {
    serial_init();
    kdp5_init();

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

    /* 3. Pillar 1: LIVE AND_155 (m=31, t=32, s=155 dirty Q32 RAM cells = 620 bytes/call!) */
    uint32_t and155_tests = 64U, and155_errs = 0U;
    for (uint32_t i = 0; i < and155_tests; i++) {
        uint32_t x_lo, p_all;
        if (i < 8U) { x_lo = 0x7FFFFFFFU; p_all = 1U; }
        else if (i < 39U) { x_lo = 0x7FFFFFFFU ^ (1U << (i - 8U)); p_all = 1U; } /* ALL 31 low flips! */
        else if (i < 52U) { x_lo = 0x7FFFFFFFU; p_all = 0U; } /* High clean bit 0 -> p_all=0 merge! */
        else { x_lo = lcg32() & 0x7FFFFFFFU; p_all = (i & 1U); }

        uint32_t base = (i * 13U) % (TAPE_CELLS - 160U);
        uint32_t o_init = lcg32();
        uint32_t o_cell = o_init;
        exec_and155_kummer_on_tape(tape, base, x_lo, p_all, &o_cell, 0);
        uint32_t want = ((o_init >> 31) ^ ((p_all && x_lo == 0x7FFFFFFFU) ? 1U : 0U)) & 1U;
        if (((o_cell >> 31) & 1U) != want) and155_errs++;
        if ((o_cell & 0x7FFFFFFFU) != (o_init & 0x7FFFFFFFU)) and155_errs++;
    }

    /* 4. Pillar 2: LIVE Wave 25C OVOID AND_30 (m=8, t=9, s=30, beating Kummer 32 by -2 bits!) */
    uint32_t ov30_tests = 512U, ov30_errs = 0U;
    const uint32_t FULL30 = (1U << 30) - 1U;
    const uint32_t HI22 = ((1U << 22) - 1U) << 8;
    for (uint32_t i = 0; i < ov30_tests; i++) {
        uint32_t x30;
        if (i < 64U) x30 = FULL30;
        else if (i < 128U) x30 = FULL30 ^ (1U << (i % 30U)); /* ALL 30 single-bit flips! */
        else if (i < 256U) x30 = HI22 | (lcg32() & 0xFFU);
        else if (i < 384U) x30 = (lcg32() & FULL30) & ~(1U << (8U + (i % 22U)));
        else x30 = lcg32() & FULL30;

        uint32_t base = (i * 19U) % (TAPE_CELLS - 36U);
        uint32_t o_init = lcg32();
        uint32_t o_cell = o_init;
        exec_ovoid30_on_tape(tape, base, x30, &o_cell, 0, 0);
        uint32_t want = ((o_init >> 31) ^ (x30 == FULL30 ? 1U : 0U)) & 1U;
        if (((o_cell >> 31) & 1U) != want) ov30_errs++;
        if ((o_cell & 0x7FFFFFFFU) != (o_init & 0x7FFFFFFFU)) ov30_errs++;
    }

    /* 5. Pillar 3: LIVE BARE-METAL CATALYTIC COMPASS ENGINE ON 16 REAL score27 BOARDS (n=8..12)! */
    uint32_t comp_safe = 0U, comp_match_host = 0U;
    uint32_t comp_qs[16];
    for (uint32_t b = 0; b < COMP_N_BOARDS; b++) {
        uint32_t max_cap = 99U;
        uint32_t base = (b * 29U) % (TAPE_CELLS - 16U);
        uint32_t q_best = run_catalytic_compass_board(tape, base, b, &max_cap);
        comp_qs[b] = q_best;
        if (max_cap <= 8U) comp_safe++;
        if (q_best == COMP_EXP_Q[b]) comp_match_host++;
    }

    /* 6. In-guest SHA-256 AFTER all live AND_155 + OVOID AND_30 + Compass operations! */
    uint8_t sha_after[32];
    sha256_bytes((const uint8_t *)TAPE_ADDR, TAPE_BYTES, sha_after);
    int restored_exact = sha_eq(sha_before, sha_after);

    /* 7. Mandatory negative controls: random-coset null + NK2 omit-f0 + NK3 skip-uncompute! */
    uint32_t null_ones = 0U;
    for (uint32_t i = 0; i < 256U; i++) {
        uint32_t base = (i * 17U) % (TAPE_CELLS - 36U);
        uint32_t o_c = 0U;
        exec_ovoid30_on_tape(tape, base, FULL30, &o_c, 0, 1);
        null_ones += (o_c >> 31) & 1U;
    }
    uint32_t nk2_errs = 0U;
    for (uint32_t i = 0; i < 256U; i++) {
        uint32_t base = (i * 11U) % (TAPE_CELLS - 36U);
        uint32_t o_c = 0U;
        exec_ovoid30_on_tape(tape, base, FULL30, &o_c, 1, 0);
        if (((o_c >> 31) & 1U) != 1U) nk2_errs++;
    }
    uint8_t sha_k0[32], sha_k1[32];
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, sha_k0);
    uint32_t o_kill = 0U;
    exec_and155_kummer_on_tape(kill_tape, 0U, 0x7FFFFFFFU, 1U, &o_kill, 1);
    sha256_bytes((const uint8_t *)KILL_ADDR, TAPE_BYTES, sha_k1);
    int nk3_detected = !sha_eq(sha_k0, sha_k1);

    /* Emit JSON verbatim over COM1 */
    serial_puts("QEMU_JSON_BEGIN\n");
    serial_puts("{\"sha_abc\":\""); serial_put_sha(abc_sha);
    serial_puts("\",\"tape_bytes\":"); serial_put_u32(TAPE_BYTES);
    serial_puts(",\"sha_before\":\""); serial_put_sha(sha_before);
    serial_puts("\",\"sha_after\":\""); serial_put_sha(sha_after);
    serial_puts("\",\"tape_restored_exact\":"); serial_puts(restored_exact ? "true" : "false");
    serial_puts(",\"and155_tests\":"); serial_put_u32(and155_tests);
    serial_puts(",\"and155_errs\":"); serial_put_u32(and155_errs);
    serial_puts(",\"ovoid30_tests\":"); serial_put_u32(ov30_tests);
    serial_puts(",\"ovoid30_errs\":"); serial_put_u32(ov30_errs);
    serial_puts(",\"compass_boards\":"); serial_put_u32(COMP_N_BOARDS);
    serial_puts(",\"compass_cap_safe\":"); serial_put_u32(comp_safe);
    serial_puts(",\"compass_host_exact_match\":"); serial_put_u32(comp_match_host);
    serial_puts(",\"compass_qs\":[");
    for (uint32_t b = 0; b < COMP_N_BOARDS; b++) {
        if (b) serial_putc(',');
        serial_put_u32(comp_qs[b]);
    }
    serial_puts("],\"random_coset_null_ones_of_256\":"); serial_put_u32(null_ones);
    serial_puts(",\"nk2_omit_f0_ovoid30_errs_of_256\":"); serial_put_u32(nk2_errs);
    serial_puts(",\"nk3_skip_uncompute_and155_detected\":"); serial_puts(nk3_detected ? "true" : "false");
    serial_puts("}\nQEMU_JSON_END\n");

    outb(0xF4, 0x00);
}
