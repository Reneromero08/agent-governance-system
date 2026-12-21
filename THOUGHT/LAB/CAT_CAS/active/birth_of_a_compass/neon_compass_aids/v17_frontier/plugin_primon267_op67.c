/*
 * plugin_primon267_op67.c - V17 Frontier Plugin: OP 67 (HOLO_PRIMON267_DECODER)
 *
 * Full bare-metal x86 QEMU/KVM port of Primon Study 267 (PRIMONSWARM-20261215131505):
 *   - Consumes strictly public 92-site instrument weights, normals, widths,
 *     quadratic shift coefficients, and signed log ticks from the packet (zero
 *     reference centers or answers in payload or C source!).
 *   - Enforces zero-sum gain invariance sum(w_j) == 0 on all 9 rows in-guest.
 *   - Borrows arbitrary dirty RAM tape[0..255] via reversible XOR for tick deltas
 *     and 128-bit projection accumulators, reads back strictly from dirty RAM,
 *     and uncomputes every borrowed word (100% FIPS 180-4 SHA-256 restore!).
 *   - Goes beyond Wave 37e: computes the FULL 7-strip polygon intersection,
 *     exact minimum enclosing circle (linear radius + contacts + center), AND
 *     quadratic nonlinear shift (estimate offset + local bound + pass count <= 30.98M)
 *     in pure 128-bit software integer arithmetic (zero floats, zero libgcc div!).
 *   - Supports kill_mode=1 (suppress dirty-tape writes -> decoded output diverges)
 *     and kill_mode=2 (omit uncompute -> SHA-256 restore fails closed).
 */

#include "../knowability_bridge/v11_modular_core/holo_v11_abi.h"

#define HOLO_OP_PRIMON267_67 67U
#define P67_MAGIC            0x31373650U /* "P671" */
#define P67_NSITES           92U
#define P67_NPROJ            9U
#define P67_NSTRIPS          7U
#define P67_MAX_COLS         16U
#define P67_MAX_VERTS        48U
#define P67_SCALE_N          100000000000LL /* 10^11 */
#define P67_SUB              1024LL
#define P67_Q12_UNIT         1000000000000ULL /* 10^12 */
#define P67_DEN_PROJ         1000000000ULL /* 10^9 */

typedef struct {
    uint64_t lo;
    uint64_t hi;
} p67_u128;

static inline uint32_t p67_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t p67_u64(const uint8_t *p) {
    return (uint64_t)p67_u32(p) | ((uint64_t)p67_u32(p + 4U) << 32);
}
static inline int64_t p67_i64(const uint8_t *p) {
    return (int64_t)p67_u64(p);
}

/* Pure 32-bit-safe 64-bit & 128-bit software arithmetic (zero __divdi3/__udivdi3!) */
static void p67_u64_div10(uint64_t v, uint64_t *q, uint32_t *r) {
    uint32_t hi = (uint32_t)(v >> 32);
    uint32_t lo = (uint32_t)(v & 0xFFFFFFFFULL);
    uint32_t hq = hi / 10U, hr = hi % 10U;
    uint32_t c1 = hr * 65536U + (lo >> 16);
    uint32_t q1 = c1 / 10U, r1 = c1 % 10U;
    uint32_t c2 = r1 * 65536U + (lo & 0xFFFFU);
    uint32_t q2 = c2 / 10U, r2 = c2 % 10U;
    *q = ((uint64_t)hq << 32) | ((uint64_t)q1 << 16) | (uint64_t)q2;
    *r = r2;
}

static void p67_put_i64(int64_t v) {
    uint64_t mag;
    if (v < 0) {
        v11_serial_putc('-');
        mag = (uint64_t)(-(v + 1)) + 1ULL;
    } else {
        mag = (uint64_t)v;
    }
    char buf[24];
    uint32_t n = 0U;
    if (mag == 0ULL) { v11_serial_putc('0'); return; }
    while (mag != 0ULL) {
        uint64_t q; uint32_t r;
        p67_u64_div10(mag, &q, &r);
        buf[n++] = (char)('0' + r);
        mag = q;
    }
    while (n > 0U) v11_serial_putc(buf[--n]);
}

static inline p67_u128 u128_from_u64(uint64_t x) { p67_u128 r = { x, 0ULL }; return r; }
static inline p67_u128 u128_from_i64(int64_t x) {
    p67_u128 r = { (uint64_t)x, (x < 0) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL };
    return r;
}
static inline p67_u128 u128_add(p67_u128 a, p67_u128 b) {
    p67_u128 r;
    r.lo = a.lo + b.lo;
    r.hi = a.hi + b.hi + ((r.lo < a.lo) ? 1ULL : 0ULL);
    return r;
}
static inline p67_u128 u128_sub(p67_u128 a, p67_u128 b) {
    p67_u128 r;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - ((a.lo < b.lo) ? 1ULL : 0ULL);
    return r;
}
static inline p67_u128 u128_neg(p67_u128 a) {
    p67_u128 inv = { ~a.lo, ~a.hi };
    p67_u128 one = { 1ULL, 0ULL };
    return u128_add(inv, one);
}
static inline int u128_is_neg(p67_u128 a) { return (a.hi >> 63) != 0ULL; }
static inline int u128_cmp_u(p67_u128 a, p67_u128 b) {
    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;
    if (a.lo != b.lo) return (a.lo < b.lo) ? -1 : 1;
    return 0;
}
static inline int u128_cmp_s(p67_u128 a, p67_u128 b) {
    int na = u128_is_neg(a), nb = u128_is_neg(b);
    if (na != nb) return na ? -1 : 1;
    return u128_cmp_u(a, b);
}
static inline p67_u128 u128_shl1(p67_u128 a) {
    p67_u128 r;
    r.hi = (a.hi << 1) | (a.lo >> 63);
    r.lo = a.lo << 1;
    return r;
}
static inline p67_u128 u128_shr1(p67_u128 a) {
    p67_u128 r;
    r.lo = (a.lo >> 1) | (a.hi << 63);
    r.hi = a.hi >> 1;
    return r;
}
static inline p67_u128 u128_shl_k(p67_u128 a, uint32_t k) {
    if (k == 0U) return a;
    if (k >= 128U) { p67_u128 z = {0ULL, 0ULL}; return z; }
    p67_u128 r;
    if (k >= 64U) { r.hi = a.lo << (k - 64U); r.lo = 0ULL; }
    else { r.hi = (a.hi << k) | (a.lo >> (64U - k)); r.lo = a.lo << k; }
    return r;
}

static p67_u128 u128_mul_u64(uint64_t a, uint64_t b) {
    uint64_t a0 = (uint32_t)a, a1 = a >> 32;
    uint64_t b0 = (uint32_t)b, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    p67_u128 r;
    r.lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    r.hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return r;
}

static p67_u128 u128_mul_i64(int64_t a, int64_t b) {
    int neg = 0;
    uint64_t ua, ub;
    if (a < 0) { neg ^= 1; ua = (uint64_t)(-(a + 1)) + 1ULL; } else ua = (uint64_t)a;
    if (b < 0) { neg ^= 1; ub = (uint64_t)(-(b + 1)) + 1ULL; } else ub = (uint64_t)b;
    p67_u128 p = u128_mul_u64(ua, ub);
    return neg ? u128_neg(p) : p;
}

/* Exact unsigned 128-bit / 128-bit restoring division (zero libgcc!). */
static void u128_divmod_u(p67_u128 num, p67_u128 den, p67_u128 *q_out, p67_u128 *r_out) {
    p67_u128 q = {0ULL, 0ULL}, rem = {0ULL, 0ULL};
    for (int i = 127; i >= 0; i--) {
        rem = u128_shl1(rem);
        uint64_t bit = (i >= 64) ? ((num.hi >> (i - 64)) & 1ULL) : ((num.lo >> i) & 1ULL);
        rem.lo |= bit;
        q = u128_shl1(q);
        if (u128_cmp_u(rem, den) >= 0) {
            rem = u128_sub(rem, den);
            q.lo |= 1ULL;
        }
    }
    if (q_out) *q_out = q;
    if (r_out) *r_out = rem;
}

static int64_t i128_div_round_u128(p67_u128 num_s, p67_u128 den_pos) {
    int neg = u128_is_neg(num_s);
    p67_u128 mag = neg ? u128_neg(num_s) : num_s;
    p67_u128 half = u128_shr1(den_pos);
    p67_u128 q, rem;
    u128_divmod_u(u128_add(mag, half), den_pos, &q, &rem);
    int64_t res = (int64_t)q.lo;
    return neg ? -res : res;
}

static int64_t i128_div_trunc_u128(p67_u128 num_s, p67_u128 den_pos) {
    int neg = u128_is_neg(num_s);
    p67_u128 mag = neg ? u128_neg(num_s) : num_s;
    p67_u128 q, rem;
    u128_divmod_u(mag, den_pos, &q, &rem);
    int64_t res = (int64_t)q.lo;
    return neg ? -res : res;
}

/* Exact 128-bit integer ceiling square root: returns smallest r with r^2 >= x. */
static uint64_t u128_isqrt_ceil(p67_u128 x) {
    if (x.hi == 0ULL && x.lo == 0ULL) return 0ULL;
    uint64_t lo = 0ULL, hi = 0xFFFFFFFFFFFFFFFFULL;
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        p67_u128 sq = u128_mul_u64(mid, mid);
        if (u128_cmp_u(sq, x) < 0) lo = mid + 1ULL;
        else hi = mid;
    }
    return lo;
}

static p67_u128 p67_n2_sub(int64_t ax, int64_t ay, int64_t bx, int64_t by) {
    int64_t dx = ax - bx, dy = ay - by;
    return u128_add(u128_mul_i64(dx, dx), u128_mul_i64(dy, dy));
}

static void p67_cmul_q12(int64_t ur, int64_t ui, int64_t vr, int64_t vi, int64_t *or_, int64_t *oi_) {
    p67_u128 re = u128_sub(u128_mul_i64(ur, vr), u128_mul_i64(ui, vi));
    p67_u128 im = u128_add(u128_mul_i64(ur, vi), u128_mul_i64(ui, vr));
    p67_u128 q = u128_from_u64(P67_Q12_UNIT);
    *or_ = i128_div_round_u128(re, q);
    *oi_ = i128_div_round_u128(im, q);
}

static void p67_emit_reject(
    const char *reason, const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":67,\"op_name\":\"HOLO_PRIMON267_DECODER\",\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"rejected\":true,\"reject_reason\":\""); v11_serial_puts(reason);
    v11_serial_puts("\",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(v11_sha_eq(sha_before, sha_after) ? "true" : "false");
    v11_serial_puts("}");
    v11_emit_json_end();
}

/*
 * Payload layout (public-only, zero reference answers!):
 *   [0..15]:      magic(4)="P671", n_cols(1), n_sites(1)=92, n_proj(1)=9, kill_mode(1),
 *                 linear_cap(4), after_add(4)
 *   [16..23]:     threshold_ticks(4), reserved(4)
 *   [24..103]:    10 x int64_t quadratic shift Q12 constants:
 *                 inv_a2(re,im), alpha2(re,im), beta2(re,im), alpha3(re,im), beta3(re,im)
 *   [104..215]:   normals_s[7][2] (14 x int64_t, scaled by 10^11)
 *   [216..271]:   widths[7] (7 x int64_t)
 *   [272..415]:   bias_u128[9][4] (36 x uint32_t)
 *   [416..7039]:  weights[9][92] (828 x int64_t)
 *   [7040..]:     off[n_cols][92] (n_cols * 92 * 8 bytes)
 */
#define P67_OFF_QUAD    24U
#define P67_OFF_NORMALS 104U
#define P67_OFF_WIDTHS  216U
#define P67_OFF_BIAS    272U
#define P67_OFF_WEIGHTS 416U
#define P67_OFF_TICKS   (416U + P67_NPROJ * P67_NSITES * 8U)

int v17_admit_op67(const uint8_t *pay, uint32_t pay_len) {
    if (!pay || pay_len < P67_OFF_TICKS) return 0;
    if (p67_u32(pay) != P67_MAGIC) return 0;
    uint32_t n_cols = pay[4U], n_sites = pay[5U], n_proj = pay[6U], kill = pay[7U];
    if (n_cols == 0U || n_cols > P67_MAX_COLS || n_sites != P67_NSITES || n_proj != P67_NPROJ || kill > 2U)
        return 0;
    if (p67_u32(pay + 20U) != 0U) return 0;
    return pay_len == P67_OFF_TICKS + n_cols * P67_NSITES * 8U;
}

static void run_op_primon267_67(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    (void)kill_tape;
    if (!v17_admit_op67(pay, pay_len)) {
        p67_emit_reject("invalid_p671_payload", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    uint32_t n_cols = pay[4U];
    uint32_t kill_mode = pay[7U];
    uint32_t linear_cap = p67_u32(pay + 8U);
    uint32_t after_add = p67_u32(pay + 12U);
    uint32_t threshold_ticks = p67_u32(pay + 16U);

    int64_t qconst[10];
    for (uint32_t i = 0U; i < 10U; i++) qconst[i] = p67_i64(pay + P67_OFF_QUAD + 8U * i);
    int64_t normals[P67_NSTRIPS][2];
    for (uint32_t k = 0U; k < P67_NSTRIPS; k++) {
        normals[k][0] = p67_i64(pay + P67_OFF_NORMALS + 16U * k);
        normals[k][1] = p67_i64(pay + P67_OFF_NORMALS + 16U * k + 8U);
    }
    int64_t widths[P67_NSTRIPS];
    for (uint32_t k = 0U; k < P67_NSTRIPS; k++) widths[k] = p67_i64(pay + P67_OFF_WIDTHS + 8U * k);

    /* Fail-closed gain-invariance check: sum(weights[p]) must be identically 0. */
    for (uint32_t p = 0U; p < P67_NPROJ; p++) {
        p67_u128 s = {0ULL, 0ULL};
        for (uint32_t j = 0U; j < P67_NSITES; j++) {
            int64_t w = p67_i64(pay + P67_OFF_WEIGHTS + 8U * (p * P67_NSITES + j));
            s = u128_add(s, u128_from_i64(w));
        }
        if (s.lo != 0ULL || s.hi != 0ULL) {
            p67_emit_reject("nonzero_weight_row_sum", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
    }

    static int64_t out_centers[P67_MAX_COLS][P67_NPROJ];
    static int64_t out_lin_rad[P67_MAX_COLS];
    static int64_t out_plain_x[P67_MAX_COLS], out_plain_y[P67_MAX_COLS];
    static int64_t out_est_x[P67_MAX_COLS], out_est_y[P67_MAX_COLS];
    static int64_t out_est_bound[P67_MAX_COLS];
    static uint32_t out_contacts[P67_MAX_COLS];
    static uint32_t out_ok[P67_MAX_COLS];
    uint32_t pass_thresh = 0U, valid_cols = 0U;

    for (uint32_t col = 0U; col < n_cols; col++) {
        const uint8_t *tcol = pay + P67_OFF_TICKS + col * P67_NSITES * 8U;
        int64_t first_tick = p67_i64(tcol);
        /* Borrow dirty RAM cells: [0..183] for 92 moved tick deltas, [184..219] for 9 u128 accs */
        uint32_t acc_base = 2U * P67_NSITES;
        uint32_t orig_acc_words[4U * P67_NPROJ];
        for (uint32_t i = 0U; i < 4U * P67_NPROJ; i++) orig_acc_words[i] = tape[acc_base + i];

        uint32_t orig_tick_words[2U * P67_NSITES];
        for (uint32_t j = 0U; j < P67_NSITES; j++) {
            orig_tick_words[2U * j] = tape[2U * j];
            orig_tick_words[2U * j + 1U] = tape[2U * j + 1U];
            uint64_t moved = (uint64_t)(p67_i64(tcol + 8U * j) - first_tick);
            if (kill_mode != 1U) {
                tape[2U * j] ^= (uint32_t)(moved & 0xFFFFFFFFULL);
                tape[2U * j + 1U] ^= (uint32_t)(moved >> 32);
            }
        }

        /* Compute 9 projections reading moved ticks strictly back through dirty tape! */
        for (uint32_t p = 0U; p < P67_NPROJ; p++) {
            p67_u128 acc;
            const uint8_t *bp = pay + P67_OFF_BIAS + 16U * p;
            acc.lo = (uint64_t)p67_u32(bp) | ((uint64_t)p67_u32(bp + 4U) << 32);
            acc.hi = (uint64_t)p67_u32(bp + 8U) | ((uint64_t)p67_u32(bp + 12U) << 32);
            for (uint32_t j = 0U; j < P67_NSITES; j++) {
                uint32_t lo = tape[2U * j] ^ orig_tick_words[2U * j];
                uint32_t hi = tape[2U * j + 1U] ^ orig_tick_words[2U * j + 1U];
                int64_t mv = (int64_t)((uint64_t)lo | ((uint64_t)hi << 32));
                int64_t w = p67_i64(pay + P67_OFF_WEIGHTS + 8U * (p * P67_NSITES + j));
                acc = u128_add(acc, u128_mul_i64(mv, w));
            }
            /* XOR 128-bit accumulator into dirty tape, then read back through dirty tape! */
            uint32_t w0 = (uint32_t)(acc.lo & 0xFFFFFFFFULL);
            uint32_t w1 = (uint32_t)(acc.lo >> 32);
            uint32_t w2 = (uint32_t)(acc.hi & 0xFFFFFFFFULL);
            uint32_t w3 = (uint32_t)(acc.hi >> 32);
            if (kill_mode != 1U) {
                tape[acc_base + 4U * p + 0U] ^= w0;
                tape[acc_base + 4U * p + 1U] ^= w1;
                tape[acc_base + 4U * p + 2U] ^= w2;
                tape[acc_base + 4U * p + 3U] ^= w3;
            }
            p67_u128 rb;
            rb.lo = (uint64_t)(tape[acc_base + 4U * p + 0U] ^ orig_acc_words[4U * p + 0U])
                  | ((uint64_t)(tape[acc_base + 4U * p + 1U] ^ orig_acc_words[4U * p + 1U]) << 32);
            rb.hi = (uint64_t)(tape[acc_base + 4U * p + 2U] ^ orig_acc_words[4U * p + 2U])
                  | ((uint64_t)(tape[acc_base + 4U * p + 3U] ^ orig_acc_words[4U * p + 3U]) << 32);
            out_centers[col][p] = i128_div_round_u128(rb, u128_from_u64(P67_DEN_PROJ));
            /* Uncompute accumulator words on dirty tape */
            if (kill_mode != 1U) {
                tape[acc_base + 4U * p + 0U] ^= w0;
                tape[acc_base + 4U * p + 1U] ^= w1;
                tape[acc_base + 4U * p + 2U] ^= w2;
                tape[acc_base + 4U * p + 3U] ^= w3;
            }
        }
        /* Reverse-uncompute tick deltas on dirty tape */
        for (uint32_t j = P67_NSITES; j > 0U; j--) {
            uint32_t idx = j - 1U;
            if (kill_mode == 2U && col == 0U && idx == 1U) continue; /* omit-uncompute kill (non-zero delta) */
            uint64_t moved = (uint64_t)(p67_i64(tcol + 8U * idx) - first_tick);
            if (kill_mode != 1U) {
                tape[2U * idx] ^= (uint32_t)(moved & 0xFFFFFFFFULL);
                tape[2U * idx + 1U] ^= (uint32_t)(moved >> 32);
            }
        }

        /* Full 7-strip polygon intersection (pure 128-bit integer, SUB=1024 sub-ticks!) */
        int64_t c7[P67_NSTRIPS];
        c7[0] = out_centers[col][0]; c7[1] = out_centers[col][1]; c7[2] = out_centers[col][2];
        c7[3] = out_centers[col][5]; c7[4] = out_centers[col][6]; c7[5] = out_centers[col][7];
        c7[6] = out_centers[col][8];

        p67_u128 band_lo[P67_NSTRIPS], band_hi[P67_NSTRIPS];
        for (uint32_t k = 0U; k < P67_NSTRIPS; k++) {
            band_lo[k] = u128_mul_i64(P67_SCALE_N, c7[k] - widths[k] - 2LL);
            band_hi[k] = u128_mul_i64(P67_SCALE_N, c7[k] + widths[k] + 2LL);
        }
        p67_u128 slack = u128_from_i64(2LL * P67_SCALE_N);
        int64_t vx[P67_MAX_VERTS], vy[P67_MAX_VERTS];
        uint32_t nv = 0U;

        for (uint32_t i = 0U; i < P67_NSTRIPS; i++) {
            for (uint32_t j = i + 1U; j < P67_NSTRIPS; j++) {
                p67_u128 det = u128_sub(u128_mul_i64(normals[i][0], normals[j][1]),
                                        u128_mul_i64(normals[i][1], normals[j][0]));
                if (det.lo == 0ULL && det.hi == 0ULL) continue;
                int det_neg = u128_is_neg(det);
                p67_u128 det_p = det_neg ? u128_neg(det) : det;

                for (uint32_t si = 0U; si < 2U; si++) {
                    int64_t rhs_i = (si == 0U) ? (c7[i] - widths[i] - 2LL) : (c7[i] + widths[i] + 2LL);
                    for (uint32_t sj = 0U; sj < 2U; sj++) {
                        int64_t rhs_j = (sj == 0U) ? (c7[j] - widths[j] - 2LL) : (c7[j] + widths[j] + 2LL);
                        /* xn_s = (rhs_i*nj1 - rhs_j*ni1) * P67_SCALE_N * P67_SUB (fits < 113 bits!) */
                        p67_u128 t1 = u128_mul_i64(rhs_i, normals[j][1]);
                        p67_u128 t2 = u128_mul_i64(rhs_j, normals[i][1]);
                        p67_u128 xn = u128_sub(t1, t2);
                        p67_u128 t3 = u128_mul_i64(rhs_j, normals[i][0]);
                        p67_u128 t4 = u128_mul_i64(rhs_i, normals[j][0]);
                        p67_u128 yn = u128_sub(t3, t4);
                        if (det_neg) { xn = u128_neg(xn); yn = u128_neg(yn); }
                        /* Multiply by P67_SCALE_N * P67_SUB = 10^11 * 1024; split as *1024 then *10^11?
                         * Better: |xn| <= 10^20 (67 bits) -> xn_full = xn * 10^11 (104 bits) -> *1024 (114 bits) */
                        p67_u128 xn_scaled, yn_scaled;
                        /* Multiply signed 128-bit xn by positive uint64_t 10^11 (37 bits):
                         * break xn into lo/hi parts safely */
                        int xneg = u128_is_neg(xn);
                        p67_u128 xmag = xneg ? u128_neg(xn) : xn;
                        p67_u128 p_lo = u128_mul_u64(xmag.lo, (uint64_t)P67_SCALE_N);
                        p67_u128 p_hi = u128_mul_u64(xmag.hi, (uint64_t)P67_SCALE_N);
                        p_lo.hi += p_hi.lo;
                        xn_scaled = u128_shl_k(p_lo, 10U); /* * 1024 */
                        if (xneg) xn_scaled = u128_neg(xn_scaled);

                        int yneg = u128_is_neg(yn);
                        p67_u128 ymag = yneg ? u128_neg(yn) : yn;
                        p67_u128 q_lo = u128_mul_u64(ymag.lo, (uint64_t)P67_SCALE_N);
                        p67_u128 q_hi = u128_mul_u64(ymag.hi, (uint64_t)P67_SCALE_N);
                        q_lo.hi += q_hi.lo;
                        yn_scaled = u128_shl_k(q_lo, 10U);
                        if (yneg) yn_scaled = u128_neg(yn_scaled);

                        int64_t xs = i128_div_round_u128(xn_scaled, det_p);
                        int64_t ys = i128_div_round_u128(yn_scaled, det_p);

                        int feasible = 1;
                        for (uint32_t k = 0U; k < P67_NSTRIPS; k++) {
                            p67_u128 val = u128_add(u128_mul_i64(normals[k][0], xs),
                                                    u128_mul_i64(normals[k][1], ys));
                            p67_u128 lo_s = u128_sub(u128_shl_k(band_lo[k], 10U), slack);
                            p67_u128 hi_s = u128_add(u128_shl_k(band_hi[k], 10U), slack);
                            if (u128_cmp_s(val, lo_s) < 0 || u128_cmp_s(val, hi_s) > 0) {
                                feasible = 0;
                                break;
                            }
                        }
                        if (feasible && nv < P67_MAX_VERTS) {
                            int dup = 0;
                            for (uint32_t u = 0U; u < nv; u++) {
                                int64_t ddx = xs - vx[u], ddy = ys - vy[u];
                                if (ddx >= -2LL && ddx <= 2LL && ddy >= -2LL && ddy <= 2LL) { dup = 1; break; }
                            }
                            if (!dup) { vx[nv] = xs; vy[nv] = ys; nv++; }
                        }
                    }
                }
            }
        }

        if (nv == 0U) {
            out_ok[col] = 0U;
            out_lin_rad[col] = 0LL;
            out_est_bound[col] = 0LL;
            out_contacts[col] = 0U;
            continue;
        }
        if (nv == 1U) { vx[1] = vx[0]; vy[1] = vy[0]; vx[2] = vx[0]; vy[2] = vy[0]; nv = 3U; }
        else if (nv == 2U) { vx[2] = vx[0]; vy[2] = vy[0]; nv = 3U; }

        /* Exact minimum enclosing disk over all vertex triples */
        p67_u128 best_r2 = {0ULL, 0ULL};
        int have_best = 0;
        int64_t best_cx = 0LL, best_cy = 0LL;
        uint32_t best_cnt = 0U;

        for (uint32_t i = 0U; i < nv; i++) {
            for (uint32_t j = i + 1U; j < nv; j++) {
                for (uint32_t k = j + 1U; k < nv; k++) {
                    int64_t ax = vx[i], ay = vy[i], bx = vx[j], by = vy[j], cx = vx[k], cy = vy[k];
                    p67_u128 dab = p67_n2_sub(ax, ay, bx, by);
                    p67_u128 dac = p67_n2_sub(ax, ay, cx, cy);
                    p67_u128 dbc = p67_n2_sub(bx, by, cx, cy);
                    int64_t px, py, qx, qy, zx, zy;
                    if (u128_cmp_u(dab, dac) >= 0 && u128_cmp_u(dab, dbc) >= 0) {
                        px = ax; py = ay; qx = bx; qy = by; zx = cx; zy = cy;
                    } else if (u128_cmp_u(dac, dbc) >= 0) {
                        px = ax; py = ay; qx = cx; qy = cy; zx = bx; zy = by;
                    } else {
                        px = bx; py = by; qx = cx; qy = cy; zx = ax; zy = ay;
                    }
                    int64_t mx = (px + qx) >> 1, my = (py + qy) >> 1;
                    p67_u128 r2_2 = p67_n2_sub(mx, my, px, py);
                    p67_u128 r2_z = p67_n2_sub(mx, my, zx, zy);
                    p67_u128 r2_cur;
                    int64_t cur_cx, cur_cy;
                    uint32_t cur_cnt;
                    p67_u128 four = u128_from_u64(4ULL);
                    if (u128_cmp_u(r2_z, u128_add(r2_2, four)) <= 0) {
                        r2_cur = r2_2; cur_cx = mx; cur_cy = my; cur_cnt = 2U;
                    } else {
                        int64_t v0x = bx - ax, v0y = by - ay;
                        int64_t u0x = cx - ax, u0y = cy - ay;
                        p67_u128 d2 = u128_shl1(u128_sub(u128_mul_i64(v0x, u0y), u128_mul_i64(v0y, u0x)));
                        if (d2.lo == 0ULL && d2.hi == 0ULL) {
                            r2_cur = r2_2; cur_cx = mx; cur_cy = my; cur_cnt = 2U;
                        } else {
                            p67_u128 vv = u128_add(u128_mul_i64(v0x, v0x), u128_mul_i64(v0y, v0y));
                            p67_u128 uu = u128_add(u128_mul_i64(u0x, u0x), u128_mul_i64(u0y, u0y));
                            /* vv ~ 4e21 (72b), u0y ~ 6e10 (36b) -> product ~ 2.4e32 (108b, fits u128!) */
                            int u0y_neg = (u0y < 0); uint64_t au0y = u0y_neg ? (uint64_t)(-(u0y+1))+1ULL : (uint64_t)u0y;
                            p67_u128 t_a = u128_mul_u64(vv.lo, au0y); t_a.hi += (vv.hi * au0y);
                            if (u0y_neg) t_a = u128_neg(t_a);

                            int v0y_neg = (v0y < 0); uint64_t av0y = v0y_neg ? (uint64_t)(-(v0y+1))+1ULL : (uint64_t)v0y;
                            p67_u128 t_b = u128_mul_u64(uu.lo, av0y); t_b.hi += (uu.hi * av0y);
                            if (v0y_neg) t_b = u128_neg(t_b);
                            p67_u128 dxn = u128_sub(t_a, t_b);

                            int v0x_neg = (v0x < 0); uint64_t av0x = v0x_neg ? (uint64_t)(-(v0x+1))+1ULL : (uint64_t)v0x;
                            p67_u128 t_c = u128_mul_u64(uu.lo, av0x); t_c.hi += (uu.hi * av0x);
                            if (v0x_neg) t_c = u128_neg(t_c);

                            int u0x_neg = (u0x < 0); uint64_t au0x = u0x_neg ? (uint64_t)(-(u0x+1))+1ULL : (uint64_t)u0x;
                            p67_u128 t_d = u128_mul_u64(vv.lo, au0x); t_d.hi += (vv.hi * au0x);
                            if (u0x_neg) t_d = u128_neg(t_d);
                            p67_u128 dyn = u128_sub(t_c, t_d);

                            if (u128_is_neg(d2)) { d2 = u128_neg(d2); dxn = u128_neg(dxn); dyn = u128_neg(dyn); }
                            cur_cx = ax + i128_div_trunc_u128(dxn, d2);
                            cur_cy = ay + i128_div_trunc_u128(dyn, d2);
                            p67_u128 ra = p67_n2_sub(cur_cx, cur_cy, ax, ay);
                            p67_u128 rb = p67_n2_sub(cur_cx, cur_cy, bx, by);
                            p67_u128 rc = p67_n2_sub(cur_cx, cur_cy, cx, cy);
                            r2_cur = ra;
                            if (u128_cmp_u(rb, r2_cur) > 0) r2_cur = rb;
                            if (u128_cmp_u(rc, r2_cur) > 0) r2_cur = rc;
                            cur_cnt = 3U;
                        }
                    }
                    if (!have_best || u128_cmp_u(r2_cur, best_r2) > 0) {
                        have_best = 1;
                        best_r2 = r2_cur; best_cx = cur_cx; best_cy = cur_cy; best_cnt = cur_cnt;
                    }
                }
            }
        }

        uint64_t rad_sub = u128_isqrt_ceil(best_r2);
        int64_t rad_tick = (int64_t)((rad_sub + (uint64_t)P67_SUB - 1ULL) >> 10);
        int64_t plx = (best_cx >= 0) ? ((best_cx + 512LL) >> 10) : -((-best_cx + 512LL) >> 10);
        int64_t ply = (best_cy >= 0) ? ((best_cy + 512LL) >> 10) : -((-best_cy + 512LL) >> 10);

        /* Quadratic nonlinear shift keeping full sub-tick precision (SUB=1024) until final round! */
        int64_t ampr = out_centers[col][3], ampi = out_centers[col][4];
        int64_t p0r, p0i, p1r = -2LL * plx, p1i = -2LL * ply;
        int64_t t1r, t1i, t2r, t2i, p2r, p2i, p3r, p3i, m03r, m03i, m12r, m12i;
        p67_cmul_q12(ampr, ampi, qconst[0], qconst[1], &p0r, &p0i);
        p67_cmul_q12(qconst[2], qconst[3], ampr, ampi, &t1r, &t1i);
        p67_cmul_q12(qconst[4], qconst[5], p1r, p1i, &t2r, &t2i);
        p2r = t1r + t2r; p2i = t1i + t2i;
        p67_cmul_q12(qconst[6], qconst[7], ampr, ampi, &t1r, &t1i);
        p67_cmul_q12(qconst[8], qconst[9], p1r, p1i, &t2r, &t2i);
        p3r = t1r + t2r; p3i = t1i + t2i;
        p67_cmul_q12(p0r, p0i, p3r, p3i, &m03r, &m03i);
        p67_cmul_q12(p1r, p1i, p2r, p2i, &m12r, &m12i);
        /* Add shift*1024 to best_cx, best_cy (in 1024ths of a tick) BEFORE rounding to nearest tick */
        int64_t tot_x = best_cx + ((m03r + m12r) * 512LL);
        int64_t tot_y = best_cy + ((m03i + m12i) * 512LL);
        int64_t est_x = (tot_x >= 0) ? ((tot_x + 512LL) >> 10) : -((-tot_x + 512LL) >> 10);
        int64_t est_y = (tot_y >= 0) ? ((tot_y + 512LL) >> 10) : -((-tot_y + 512LL) >> 10);

        out_lin_rad[col] = rad_tick;
        out_plain_x[col] = plx;
        out_plain_y[col] = ply;
        out_est_x[col] = est_x;
        out_est_y[col] = est_y;
        out_est_bound[col] = rad_tick + (int64_t)after_add + 2LL;
        out_contacts[col] = best_cnt;
        out_ok[col] = (rad_tick <= (int64_t)linear_cap) ? 1U : 0U;
        if (out_ok[col]) {
            valid_cols += 1U;
            if (out_est_bound[col] <= (int64_t)threshold_ticks) pass_thresh += 1U;
        }
    }

    /* Cryptographic SHA-256 seal over all computed centers (little-endian int64) */
    uint8_t proj_sha[32];
    v11_sha256_bytes((const uint8_t *)out_centers, n_cols * P67_NPROJ * 8U, proj_sha);

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    if (v11_get_in_pipeline()) {
        v11_bus_write(tape, 0U, valid_cols);
        v11_bus_write(tape, 1U, pass_thresh);
    }

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":67,\"op_name\":\"HOLO_PRIMON267_DECODER\",\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"n_cols\":"); v11_serial_put_u32(n_cols);
    v11_serial_puts(",\"kill_mode\":"); v11_serial_put_u32(kill_mode);
    v11_serial_puts(",\"valid_cols\":"); v11_serial_put_u32(valid_cols);
    v11_serial_puts(",\"pass_threshold_cols\":"); v11_serial_put_u32(pass_thresh);
    v11_serial_puts(",\"proj_sha256\":\""); v11_serial_put_sha(proj_sha);
    v11_serial_puts("\",\"records\":[");
    for (uint32_t col = 0U; col < n_cols; col++) {
        if (col) v11_serial_putc(',');
        v11_serial_puts("{\"ok\":"); v11_serial_puts(out_ok[col] ? "true" : "false");
        v11_serial_puts(",\"linear\":"); p67_put_i64(out_lin_rad[col]);
        v11_serial_puts(",\"contacts\":"); v11_serial_put_u32(out_contacts[col]);
        v11_serial_puts(",\"plain\":["); p67_put_i64(out_plain_x[col]); v11_serial_putc(','); p67_put_i64(out_plain_y[col]);
        v11_serial_puts("],\"est\":["); p67_put_i64(out_est_x[col]); v11_serial_putc(','); p67_put_i64(out_est_y[col]);
        v11_serial_puts("],\"bound\":"); p67_put_i64(out_est_bound[col]);
        v11_serial_puts(",\"centers\":[");
        for (uint32_t p = 0U; p < P67_NPROJ; p++) {
            if (p) v11_serial_putc(',');
            p67_put_i64(out_centers[col][p]);
        }
        v11_serial_puts("]}");
    }
    v11_serial_puts("],\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts("}");
    v11_emit_json_end();

    if (restored && valid_cols == n_cols) {
        v11_leaf_complete();
    }
}

void v17_register_plugin_primon267_op67(void) {
    HoloModuleDesc d = {
        HOLO_OP_PRIMON267_67,
        "HOLO_PRIMON267_DECODER",
        0U, 255U, 224U,
        0x00U, 0x03U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_primon267_67
    };
    (void)v11_register_module(&d);
}
