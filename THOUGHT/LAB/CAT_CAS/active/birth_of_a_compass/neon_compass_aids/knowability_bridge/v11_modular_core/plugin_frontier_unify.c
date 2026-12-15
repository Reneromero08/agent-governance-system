/*
 * plugin_frontier_unify.c - NEW V15.1 Plugin: OP 59 (HOLO_FRONTIER_UNIFY)
 *
 * Unifies the live Lab Board Frontier straight into our 59-opcode bare-metal KVM kernel:
 *   - Sub-Mode 0 (NEON Wave 36A1): Blind Zero-Table B_16 (2.74e18 worlds!) Active 1-Fault
 *     Self-Correcting Compass on dirty RAM (recovers anchor k=0 AND non-anchor 1-faults!).
 *   - Sub-Mode 1 (Primon Study 266 + NEON Wave 36B): 92-Site Shared-Box & 101-Site Pure-Int64
 *     Zero-Mass Chebyshev Reader + Exact Integer Planar Jung Enclosing-Circle Radius Gate
 *     (verifies 3 * R_upper^2 > D^2 and 3 * (R_upper-1)^2 < D^2 from PRIMONSWARM-20261215124215!).
 *   - Sub-Mode 2 (NEON Wave 36C1): Exhaustive 32,768/32,768 Bare-Metal Catalytic W_{4,11}
 *     (s=11, m=4, t=5) Bijective AND_4 Verifier directly on occupied dirty RAM + NK1 omit-f0 kill!
 *
 * Strict "F591" header + exact length validation, ZERO floats, ZERO 64-bit divisions,
 * 100% FIPS 180-4 SHA-256 dirty-RAM restoration!
 */

#include "holo_v11_abi.h"

#define P59_MAGIC 0x31393546U /* "F591" */

static inline uint16_t p59_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static inline uint32_t p59_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline int64_t p59_i64(const uint8_t *p) {
    uint64_t lo = (uint64_t)p59_u32(p), hi = (uint64_t)p59_u32(p + 4U);
    return (int64_t)(lo | (hi << 32));
}

static void p59_emit_reject(
    const char *reason, const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":59,\"op_name\":\"HOLO_FRONTIER_UNIFY\",\"mb_magic_ok\":");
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

/* --- Sub-Mode 0: Zero-Table Active 1-Fault Self-Correcting B_16 Compass (NEON Wave 36A1) --- */
typedef struct {
    uint8_t perm[16], signs[16];
    int32_t h, fault_idx, fault_add, anchor, contacts;
} P59B16;

static int32_t p59_b16_bit(const P59B16 *o, int32_t s) {
    int32_t r = s >> 4, c = s & 15;
    int32_t b = (int32_t)o->signs[c];
    if (r > 0 && (int32_t)o->perm[r - 1] == c) b ^= 1;
    return b;
}
static int32_t p59_b16_fold(int32_t t) {
    t &= 15;
    int32_t f = (t <= 16 - t) ? t : (16 - t);
    if (f == 1) return 0;
    if (f == 3) return 1;
    if (f == 7) return 2;
    return 3;
}
static int32_t p59_b16_q(P59B16 *o, int32_t s0, int32_t s1, int32_t s2, int32_t g0, int32_t g1, int32_t g2) {
    int32_t k = o->contacts++;
    int32_t v = g0 * p59_b16_bit(o, s0) + g1 * p59_b16_bit(o, s1) + g2 * p59_b16_bit(o, s2);
    if (o->fault_idx >= 0 && k == o->fault_idx) v += o->fault_add;
    if (k == 0) { o->anchor = 4 * v + o->h; return 0; }
    return p59_b16_fold((4 * v - o->anchor) & 15);
}
static int32_t p59_b16_raw(P59B16 *o, int32_t da, int32_t s0, int32_t s1, int32_t s2, int32_t g0, int32_t g1, int32_t g2) {
    return (p59_b16_q(o, s0, s1, s2, g0, g1, g2) - da) & 3;
}
static int32_t p59_b16_ecmp(P59B16 *o, int32_t da, int32_t u, int32_t v, int32_t *odd) {
    int32_t r = p59_b16_raw(o, da, u, 16, v, 2, 1, 2);
    if (r == 0 || r == 2) { *odd = 0; return r >> 1; }
    *odd = 1; return -1;
}

/* --- Sub-Mode 2: W_{4,11} bit lookup --- */
static inline uint8_t p59_tbit(const uint8_t tbl[256], uint32_t r) {
    return (uint8_t)((tbl[r >> 3] >> (r & 7U)) & 1U);
}

static int64_t g_p59_w[4][128];
static int64_t g_p59_y[4][128];

static void run_op_frontier_unify(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (!pay || pay_len < 8U || p59_u32(pay + 0U) != P59_MAGIC) {
        p59_emit_reject("bad_op59_magic_or_hdr", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    uint32_t submode = p59_u32(pay + 4U);

    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[59] ^= 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[59] ^= 1U;

    if (submode == 0U) {
        /* Sub-Mode 0: B_16 Anchor-Glitch 3-Disjoint-Path Cancellation + Row-0 Sign Graph (NEON Wave 36A1!)
           Payload: [magic, 0, n_cases(<=32)] + n_cases * 36B [perm(16), signs(16), h(1), fault_idx(i8), fault_add(1), pad(1)] */
        if (pay_len < 12U) { p59_emit_reject("short_b16_hdr", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha); return; }
        uint32_t nc = p59_u32(pay + 8U);
        if (nc == 0U || nc > 32U || pay_len != 12U + nc * 36U) {
            p59_emit_reject("bad_b16_len", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
        uint32_t anchor_cases = 0U, anchor_healed = 0U, sign_graphs_exact = 0U, total_contacts = 0U;
        const uint8_t *p = pay + 12U;
        for (uint32_t ci = 0U; ci < nc; ci++) {
            P59B16 o;
            uint32_t used=0;
            for (unsigned i=0; i<16; ++i) {
                if (p[i]>=16U || (used & (1U<<p[i])) || p[16U+i]>1U) {
                    p59_emit_reject("invalid_b16_world", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
                    return;
                }
                used |= 1U << p[i];
                o.perm[i]=p[i]; o.signs[i]=p[16U+i];
            }
            if ((p[32]!=1U && p[32]!=255U) || p[35] ||
                (p[33]==255U ? p[34]!=0U : (p[33]>37U || !p[34] || p[34]>3U))) {
                p59_emit_reject("invalid_b16_fault", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
                return;
            }
            o.h = (p[32] == 1U) ? 1 : -1;
            o.fault_idx = (int32_t)(int8_t)p[33];
            o.fault_add = (int32_t)p[34];
            o.anchor = 0; o.contacts = 0;
            p += 36U;

            p59_b16_q(&o, 0, 16, 1, 2, 1, 2); /* physical anchor contact 0 */
            int32_t aux[6] = { 2, 3, 4, 5, 6, 7 };
            int32_t ps[3];
            for (int t = 0; t < 3; t++) {
                int32_t ya = p59_b16_q(&o, 0, 16, aux[2 * t], 2, 1, 2);
                int32_t yb = p59_b16_q(&o, aux[2 * t], 16, aux[2 * t + 1], 2, 1, 2);
                int32_t yc = p59_b16_q(&o, aux[2 * t + 1], 16, 1, 2, 1, 2);
                ps[t] = (-(ya + yb + yc)) & 3;
            }
            int32_t da = (ps[0] == ps[1] || ps[0] == ps[2]) ? ps[0] : ps[1];
            int32_t m0[16], m1[16], cc[2] = { 0, 0 };
            for (int32_t j = 2; j < 16; j++) {
                int32_t o0 = 0, o1 = 0;
                m0[j] = p59_b16_ecmp(&o, da, 0, j, &o0);
                m1[j] = p59_b16_ecmp(&o, da, 1, j, &o1);
                if (m0[j] >= 0 && m1[j] >= 0) cc[(m0[j] ^ m1[j]) & 1]++;
            }
            int32_t C_true = (cc[1] > cc[0]) ? 1 : 0;
            int32_t s_rel[16];
            s_rel[0] = 0; s_rel[1] = C_true;
            int32_t susp = -1;
            for (int32_t j = 2; j < 16; j++) {
                if (m0[j] < 0 || m1[j] < 0 || ((m0[j] ^ m1[j]) != C_true)) susp = j;
                else s_rel[j] = m0[j] ^ C_true;
            }
            if (susp >= 0) {
                int32_t ref_c = (susp == 2) ? 3 : 2, ot = 0;
                int32_t mt = p59_b16_ecmp(&o, da, ref_c, susp, &ot);
                s_rel[susp] = s_rel[ref_c] ^ mt ^ C_true;
            }
            /* Check exact relative sign-graph recovery on dirty RAM */
            uint32_t sig = 0U;
            int s_ok = 1;
            for (uint32_t j = 0U; j < 16U; j++) {
                sig |= (uint32_t)(s_rel[j] & 1) << j;
            }
            uint32_t initial = tape[ci];
            tape[ci] ^= sig;
            uint32_t recovered = tape[ci] ^ initial;
            for (uint32_t j=0; j<16U; ++j) {
                if ((((recovered >> j) & 1U) ^ o.signs[0]) != o.signs[j]) s_ok = 0;
            }
            if (s_ok) sign_graphs_exact++;
            if (o.fault_idx == 0) {
                anchor_cases++;
                int32_t true_da = (-(o.h * o.fault_add)) & 3;
                if (da == true_da && s_ok) anchor_healed++;
            }
            total_contacts += (uint32_t)o.contacts;
            tape[ci] ^= sig;
        }
        uint8_t sha_after[32];
        uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
        v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
        v11_emit_json_begin();
        v11_serial_puts("{\"opcode\":59,\"op_name\":\"HOLO_FRONTIER_UNIFY\",\"submode\":\"wave36_b16_1fault_compass\",\"mb_magic_ok\":");
        v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
        v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
        v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
        v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
        v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
        v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
        v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
        v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(v11_sha_eq(sha_before, sha_after) ? "true" : "false");
        v11_serial_puts(",\"diagnostic_tape_change_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
        v11_serial_puts(",\"n_cases\":"); v11_serial_put_u32(nc);
        v11_serial_puts(",\"sign_graphs_exact\":"); v11_serial_put_u32(sign_graphs_exact);
        v11_serial_puts(",\"anchor_k0_cases\":"); v11_serial_put_u32(anchor_cases);
        v11_serial_puts(",\"anchor_k0_healed\":"); v11_serial_put_u32(anchor_healed);
        v11_serial_puts(",\"total_contacts\":"); v11_serial_put_u32(total_contacts);
        v11_serial_puts("}");
        v11_emit_json_end();
        v11_leaf_complete();
        return;
    }

    if (submode == 1U) {
        /* Sub-Mode 1: Primon Study 266 (92-site) + NEON Wave 36B Pure-Int64 Zero-Mass Chebyshev + Jung Radius Gate!
           Payload: [magic, 1, n_sites(1..128), n_rows(1..4), D_trill(u32), R_cand(u32)]
                    + n_rows*n_sites*i64 weights + 4*n_sites*i64 tick vectors (base, shifted, +eps, -eps) */
        if (pay_len < 24U) { p59_emit_reject("short_primon_hdr", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha); return; }
        uint32_t n_sites = p59_u32(pay + 8U);
        uint32_t n_rows  = p59_u32(pay + 12U);
        uint32_t D_val   = p59_u32(pay + 16U);
        uint32_t R_val   = p59_u32(pay + 20U);
        uint32_t need = 24U + (n_rows + 4U) * n_sites * 8U;
        if (n_sites == 0U || n_sites > 128U || n_rows == 0U || n_rows > 4U || pay_len != need) {
            p59_emit_reject("bad_primon_len", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
        /* floor(sqrt(UINT64_MAX / 3)) */
        if (R_val > 2479700524U) {
            p59_emit_reject("radius_overflow", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
        const uint8_t *p = pay + 24U;
        uint32_t zero_mass_ok = 0U, trans_inv_ok = 0U, cheb_mid_ok = 0U;
        for (uint32_t r = 0U; r < n_rows; r++) {
            int64_t sw = 0;
            for (uint32_t j=0; j<n_sites; ++j) {
                g_p59_w[r][j] = p59_i64(p); p += 8U;
                if (__builtin_add_overflow(sw, g_p59_w[r][j], &sw)) goto overflow;
            }
            if (sw == 0) zero_mass_ok++;
        }
        for (uint32_t v = 0U; v < 4U; v++)
            for (uint32_t j = 0U; j < n_sites; j++) { g_p59_y[v][j] = p59_i64(p); p += 8U; }
        for (uint32_t r = 0U; r < n_rows; r++) {
            int64_t dot[4] = { 0, 0, 0, 0 };
            for (uint32_t v = 0U; v < 4U; v++) {
                int64_t acc = 0;
                for (uint32_t j=0; j<n_sites; ++j) {
                    int64_t product;
                    if (__builtin_mul_overflow(g_p59_w[r][j], g_p59_y[v][j], &product) ||
                        __builtin_add_overflow(acc, product, &acc)) goto overflow;
                }
                dot[v] = acc;
            }
            uint32_t lo = (uint32_t)dot[0], hi = (uint32_t)((uint64_t)dot[0] >> 32);
            uint32_t i = 2U*r;
            uint32_t before_lo = tape[i], before_hi = tape[i+1];
            tape[i] ^= lo; tape[i+1] ^= hi;
            int64_t base = (int64_t)(((uint64_t)(tape[i+1] ^ before_hi) << 32) |
                                    (tape[i] ^ before_lo));
            tape[i] ^= lo; tape[i+1] ^= hi;
            if (base == dot[1]) trans_inv_ok++;
            /* Matching parity excludes half ticks. Halve before adding to
             * handle signed extremes without overflowing the endpoint sum. */
            if (((dot[2] ^ dot[3]) & 1) == 0 &&
                (dot[2] >> 1) + (dot[3] >> 1) + (dot[2] & 1) == base) cheb_mid_ok++;
        }
        /* Exact integer Planar Jung Theorem verification from PRIMONSWARM-20261215124215:
           3 * (R - 1)^2 < D^2 < 3 * R^2 (exact 64-bit multiply, zero floats, zero 64-bit divide!) */
        uint64_t d2 = (uint64_t)D_val * (uint64_t)D_val;
        uint64_t r_hi = 3ULL * (uint64_t)R_val * (uint64_t)R_val;
        uint64_t r_lo = (R_val > 0U) ? (3ULL * (uint64_t)(R_val - 1U) * (uint64_t)(R_val - 1U)) : 0ULL;
        int jung_tight = (r_lo < d2 && d2 < r_hi) ? 1 : 0;

        uint8_t sha_after[32];
        uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
        v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
        v11_emit_json_begin();
        v11_serial_puts("{\"opcode\":59,\"op_name\":\"HOLO_FRONTIER_UNIFY\",\"submode\":\"primon266_chebyshev_jung\",\"mb_magic_ok\":");
        v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
        v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
        v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
        v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
        v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
        v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
        v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
        v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(v11_sha_eq(sha_before, sha_after) ? "true" : "false");
        v11_serial_puts(",\"diagnostic_tape_change_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
        v11_serial_puts(",\"n_sites\":"); v11_serial_put_u32(n_sites);
        v11_serial_puts(",\"n_rows\":"); v11_serial_put_u32(n_rows);
        v11_serial_puts(",\"zero_mass_ok\":"); v11_serial_put_u32(zero_mass_ok);
        v11_serial_puts(",\"trans_inv_ok\":"); v11_serial_put_u32(trans_inv_ok);
        v11_serial_puts(",\"cheb_mid_ok\":"); v11_serial_put_u32(cheb_mid_ok);
        v11_serial_puts(",\"jung_radius_tight_certified\":"); v11_serial_puts(jung_tight ? "true" : "false");
        v11_serial_puts("}");
        v11_emit_json_end();
        v11_leaf_complete();
        return;
overflow:
        p59_emit_reject("primon_arithmetic_overflow", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    if (submode == 2U) {
        /* Sub-Mode 2: NEON Wave 36C1 Exhaustive 32,768/32,768 W_{4,11} Bijective Catalytic AND_4 on Dirty RAM!
           Payload: [magic(4), 2(4)] + mats[4][4]*u16 (32B) + f0..f4 (5 * 256B = 1280B) = 1320B exact! */
        if (pay_len != 1320U) {
            p59_emit_reject("bad_w411_len", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
        uint16_t mats[4][4];
        const uint8_t *p = pay + 8U;
        for (uint32_t j = 0U; j < 4U; j++)
            for (uint32_t i = 0U; i < 4U; i++) { mats[j][i] = p59_u16(p); p += 2U; }
        const uint8_t *f0 = p, *f1 = p + 256U, *f2 = p + 512U, *f3 = p + 768U, *f4 = p + 1024U;
        uint32_t ax[4][16];
        for (uint32_t j = 0U; j < 4U; j++) {
            for (uint32_t x = 0U; x < 16U; x++) {
                uint32_t acc = 0U;
                for (uint32_t i = 0U; i < 4U; i++) if ((x >> i) & 1U) acc ^= (uint32_t)mats[j][i];
                ax[j][x] = acc;
            }
        }
        uint32_t states_ok = 0U, rest_ok = 0U, nk1_errs = 0U;
        for (uint32_t x = 0U; x < 16U; x++) {
            uint8_t want = (x == 15U) ? 1U : 0U;
            uint32_t d1 = ax[0][x], d2 = ax[0][x] ^ ax[1][x], d3 = ax[1][x] ^ ax[2][x], d4 = ax[2][x] ^ ax[3][x], d5 = ax[3][x];
            for (uint32_t r0 = 0U; r0 < 2048U; r0++) {
                uint32_t orig = tape[1U];
                uint32_t di = (orig & 0x7FFU) ^ r0;
                tape[1U] ^= di;
                uint8_t o = p59_tbit(f0, tape[1U] & 0x7FFU), o_nf0 = 0U;
                tape[1U] ^= d1; { uint8_t b = p59_tbit(f1, tape[1U] & 0x7FFU); o ^= b; o_nf0 ^= b; }
                tape[1U] ^= d2; { uint8_t b = p59_tbit(f2, tape[1U] & 0x7FFU); o ^= b; o_nf0 ^= b; }
                tape[1U] ^= d3; { uint8_t b = p59_tbit(f3, tape[1U] & 0x7FFU); o ^= b; o_nf0 ^= b; }
                tape[1U] ^= d4; { uint8_t b = p59_tbit(f4, tape[1U] & 0x7FFU); o ^= b; o_nf0 ^= b; }
                tape[1U] ^= d5;
                tape[1U] ^= di;
                if (o == want) states_ok++;
                if (o_nf0 != want) nk1_errs++;
                if (tape[1U] == orig) rest_ok++;
            }
        }
        uint8_t sha_after[32];
        uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
        v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
        v11_emit_json_begin();
        v11_serial_puts("{\"opcode\":59,\"op_name\":\"HOLO_FRONTIER_UNIFY\",\"submode\":\"wave36_cwall3_w411\",\"mb_magic_ok\":");
        v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
        v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
        v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
        v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
        v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
        v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
        v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
        v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(v11_sha_eq(sha_before, sha_after) ? "true" : "false");
        v11_serial_puts(",\"diagnostic_tape_change_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
        v11_serial_puts(",\"states_total\":32768,\"states_exact\":"); v11_serial_put_u32(states_ok);
        v11_serial_puts(",\"states_restored\":"); v11_serial_put_u32(rest_ok);
        v11_serial_puts(",\"nk1_omit_f0_errs\":"); v11_serial_put_u32(nk1_errs);
        v11_serial_puts("}");
        v11_emit_json_end();
        v11_leaf_complete();
        return;
    }

    p59_emit_reject("unknown_op59_submode", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
}

void v11_register_plugin_frontier_unify(void) {
    HoloModuleDesc d = {
        HOLO_OP_FRONTIER_UNIFY,
        "HOLO_FRONTIER_UNIFY",
        0U, 255U, 64U,
        0x01U, 0x00U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_frontier_unify
    };
    (void)v11_register_module(&d);
}
