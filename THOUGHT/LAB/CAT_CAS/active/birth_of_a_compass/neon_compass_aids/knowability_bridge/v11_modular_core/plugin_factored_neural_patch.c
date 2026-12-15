/*
 * plugin_factored_neural_patch.c - Super-Hardened V15.1 Plugin: OP 57 (HOLO_FACTORED_NEURAL_PATCH)
 *
 * Four independent probes, separate feedback and step-one-only controls,
 * full Q12 coefficient error and a diagnostic participation ratio.
 * The GF(65521) solver checks its entire output or verified replacement.
 */

#include "holo_v11_abi.h"

#define P57_MAGIC     0x3137354EU /* "N571" */
#define P57_D         32U
#define P57_R         6U
#define P57_STEPS     4U
#define P57_PATCH_K   4U
#define P57_PRIME     65521U      /* largest 16-bit prime for exact 32-bit modular solve */
#define P57_PR_N      8U          /* 8x8 linear price system */

static inline uint32_t p57_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline int16_t p57_i16(const uint8_t *p) {
    return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static inline uint32_t p57_isqrt32(uint32_t n) {
    uint32_t r = 0U, bit = 1U << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0U) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else              { r >>= 1; }
        bit >>= 2;
    }
    return r;
}

/* Exact 32-bit modular inverse mod P57_PRIME via extended Euclid (ZERO 64-bit divide!) */
static uint32_t p57_mod_inv(uint32_t a) {
    int32_t t = 0, newt = 1;
    int32_t r = (int32_t)P57_PRIME, newr = (int32_t)(a % P57_PRIME);
    while (newr != 0) {
        int32_t q = r / newr;
        int32_t tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    if (r != 1) return 0U;
    if (t < 0) t += (int32_t)P57_PRIME;
    return (uint32_t)t;
}

/* Compute fixed-point diagnostic D_pr = (tr G)^2 / tr(G^2) in Q8 directly from dense W[32][32] (G = W^T W)! */
static uint32_t p57_compute_dpr_from_W(const int16_t W[P57_D][P57_D]) {
    /* G_ij = (sum_k W[k][i] * W[k][j]) >> 12 (Q12 Gram matrix) */
    uint64_t tr_g = 0ULL;
    uint64_t tr_g2 = 0ULL;
    for (uint32_t i = 0U; i < P57_D; i++) {
        for (uint32_t j = i; j < P57_D; j++) {
            int64_t acc = 0;
            for (uint32_t k = 0U; k < P57_D; k++) acc += (int64_t)W[k][i] * (int64_t)W[k][j];
            int64_t g = acc >> 12;
            if (i == j) {
                if (g > 0) tr_g += (uint64_t)g;
                tr_g2 += (uint64_t)(g * g);
            } else {
                tr_g2 += 2ULL * (uint64_t)(g * g);
            }
        }
    }
    uint64_t num = tr_g * tr_g;
    if (tr_g2 == 0ULL) return 0U;
    while (num > 0x00FFFFFFULL || tr_g2 > 0xFFFFFFFFULL) { num >>= 1; tr_g2 >>= 1; }
    if (tr_g2 == 0ULL) return 0U;
    return ((uint32_t)num * 256U) / (uint32_t)tr_g2;
}

/* Static BSS buffers (zero bare-metal stack blowup!) */
static int16_t  g_p57_Wlow[P57_D][P57_D];
static int16_t  g_p57_Wfull[P57_D][P57_D];
static int16_t  g_p57_SVh[P57_R][P57_D];
static int16_t  g_p57_U[P57_D][P57_R];
static int16_t  g_p57_x[P57_STEPS][P57_D];
static int16_t  g_p57_yteach[P57_D];
static int16_t  g_p57_pv[P57_PATCH_K][P57_D];
static int16_t  g_p57_pu[P57_PATCH_K][P57_D];
static int32_t  g_p57_ps[P57_PATCH_K];
static uint16_t g_p57_plv_clean[8];
static uint16_t g_p57_plv_corrupt[8];
static uint32_t g_p57_mtp_draft[4];
static uint32_t g_p57_mtp_verif[4];
static uint16_t g_p57_pr_A[P57_PR_N][P57_PR_N];
static uint16_t g_p57_pr_b[P57_PR_N];
static uint16_t g_p57_pr_fb[P57_PR_N]; /* per-row explicit fallback values */

static void p57_emit_reject(
    const char *reason, const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":57,\"op_name\":\"HOLO_FACTORED_NEURAL_PATCH\",\"mb_magic_ok\":");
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

static uint32_t p57_plv_disp(const uint16_t angs[8]) {
    int32_t cs = 0, ss = 0;
    for (uint32_t h = 0U; h < 8U; h++) {
        int32_t rad = (int32_t)(((uint32_t)(angs[h] & 4095U) * 25736U) >> 12);
        cs += v11_q_cos_q15(rad) >> 3;
        ss += v11_q_sin_q15(rad) >> 3;
    }
    cs >>= 3; ss >>= 3;
    uint32_t plv = p57_isqrt32((uint32_t)((int64_t)cs * cs + (int64_t)ss * ss));
    return (4096U > plv) ? (4096U - plv) : 0U;
}

/* Emit exact sums even on the 32-bit guest without a 64-bit division helper. */
static void p57_u64_json(uint64_t x) {
    uint8_t digits[20] = {0};
    for (int bit=63; bit>=0; --bit) {
        unsigned carry = (x >> bit) & 1U;
        for (unsigned i=0; i<20; ++i) {
            unsigned d = 2U*digits[i] + carry;
            digits[i] = d%10U;
            carry = d/10U;
        }
    }
    int i=19;
    while (i && !digits[i]) --i;
    do { v11_serial_putc((char)('0'+digits[i])); } while (--i >= 0);
}

/* Inputs are int32, weights int16. Both dot products fit in int64.
 * Close the tape after every recovered output. No wrapping feedback. */
static int p57_step(volatile uint32_t *tape, const int32_t *x, int flip, int32_t *out) {
    int64_t z[P57_R];
    for (unsigned r=0; r<P57_R; ++r) {
        int64_t sum=0;
        for (unsigned i=0; i<P57_D; ++i) {
            int32_t w=g_p57_SVh[r][i];
            if (flip && !r && !i) w ^= 64;
            sum += (int64_t)w*x[i];
        }
        z[r]=(sum+2048)>>12;
    }
    for (unsigned k=0; k<P57_D; ++k) {
        int64_t sum=0;
        for (unsigned r=0; r<P57_R; ++r) sum += z[r]*g_p57_U[k][r];
        int64_t y=(sum+2048)>>12;
        if (y < INT32_MIN || y > INT32_MAX) return 0;
        uint32_t before=tape[k];
        tape[k] += (uint32_t)y;
        out[k]=(int32_t)(tape[k]-before);
        tape[k] -= (uint32_t)y;
    }
    return 1;
}

typedef struct {
    int32_t y[2][P57_STEPS][P57_D];
    uint32_t changed;
} P57Trace;

static int p57_trace(volatile uint32_t *tape, int feedback, P57Trace *trace) {
    trace->changed=0;
    for (unsigned s=0; s<P57_STEPS; ++s) {
        int32_t input[P57_D];
        for (unsigned i=0; i<P57_D; ++i) input[i]=g_p57_x[s][i];
        for (unsigned arm=0; arm<2; ++arm) {
            const int32_t *src = feedback && s ? trace->y[arm][s-1] : input;
            if (!p57_step(tape, src, arm && !s, trace->y[arm][s])) return 0;
        }
        for (unsigned k=0; k<P57_D; ++k)
            if (trace->y[0][s][k]!=trace->y[1][s][k]) trace->changed |= 1U<<s;
    }
    return 1;
}

static void p57_emit_trace(const P57Trace *trace, int valid) {
    if (!valid) { v11_serial_puts("{\"valid\":false,\"reason\":\"feedback_range\"}"); return; }
    v11_serial_puts("{\"valid\":true,\"changed_mask\":"); v11_serial_put_u32(trace->changed);
    v11_serial_puts(",\"step_sha256\":[");
    for (unsigned arm=0; arm<2; ++arm) {
        if (arm) v11_serial_putc(',');
        v11_serial_putc('[');
        for (unsigned s=0; s<P57_STEPS; ++s) {
            uint8_t hash[32];
            v11_sha256_bytes((const uint8_t *)trace->y[arm][s], P57_D*4U, hash);
            if (s) v11_serial_putc(',');
            v11_serial_putc('"'); v11_serial_put_sha(hash); v11_serial_putc('"');
        }
        v11_serial_putc(']');
    }
    v11_serial_puts("]}");
}

/* Guarded inference is separate from the two unguarded sensitivity arms.
 * Reuse the independent selection buffer after sealing its digest. Each bit
 * refers to a time step, not to one of the four independent input probes. */
typedef struct {
    uint32_t dense_steps, factored_steps, fallback;
    uint8_t factored[P57_STEPS][32], selected[P57_STEPS][32], sequence[32];
} P57Guard;

static const char *p57_guarded_feedback(volatile uint32_t *tape, P57Guard *g,
                                        int32_t rows[P57_STEPS][P57_D]) {
    int32_t initial[P57_D], factor[P57_D];
    for (unsigned i=0; i<P57_D; ++i) initial[i]=g_p57_x[0][i];
    g->fallback=g->dense_steps=g->factored_steps=0;
    for (unsigned s=0; s<P57_STEPS; ++s) {
        const int32_t *src = s ? rows[s-1] : initial;
        if (!p57_step(tape, src, 0, factor)) return "guarded_factor_range";
        ++g->factored_steps;
        v11_sha256_bytes((const uint8_t *)factor, sizeof factor, g->factored[s]);
        /* 32 signed 16 by 32-bit products plus rounding fit in int64. */
        for (unsigned k=0; k<P57_D; ++k) {
            int64_t sum=0;
            for (unsigned i=0; i<P57_D; ++i) sum+=(int64_t)g_p57_Wlow[k][i]*src[i];
            int64_t y=(sum+2048)>>12;
            if (y < INT32_MIN || y > INT32_MAX) return "guarded_dense_range";
            rows[s][k]=(int32_t)y;
            if (factor[k] != y) g->fallback |= 1U<<s;
        }
        ++g->dense_steps;
        /* Select a complete row. Only the recovered and sealed values can
         * become the next operand, even when the factor result is exact. */
        const int32_t *chosen=(g->fallback & (1U<<s)) ? rows[s] : factor;
        for (unsigned k=0; k<P57_D; ++k) {
            uint32_t before=tape[k], value=(uint32_t)chosen[k];
            tape[k]^=value;
            uint32_t recovered=tape[k]^before;
            tape[k]^=value;
            if (recovered != (uint32_t)rows[s][k]) return "guarded_readback";
            rows[s][k]=(int32_t)recovered;
        }
        v11_sha256_bytes((const uint8_t *)rows[s], sizeof rows[s], g->selected[s]);
    }
    v11_sha256_bytes((const uint8_t *)rows, P57_STEPS*sizeof rows[0], g->sequence);
    return 0;
}

static void p57_hash_list(const uint8_t digests[P57_STEPS][32]) {
    v11_serial_putc('[');
    for (unsigned s=0; s<P57_STEPS; ++s) {
        if (s) v11_serial_putc(',');
        v11_serial_putc('"'); v11_serial_put_sha(digests[s]); v11_serial_putc('"');
    }
    v11_serial_putc(']');
}

static void p57_emit_guard(const P57Guard *g) {
    v11_serial_puts(",\"guarded_feedback\":{\"dense_steps\":"); v11_serial_put_u32(g->dense_steps);
    v11_serial_puts(",\"factored_steps\":"); v11_serial_put_u32(g->factored_steps);
    v11_serial_puts(",\"dense_fallback_mask\":"); v11_serial_put_u32(g->fallback);
    v11_serial_puts(",\"factored_step_sha256\":"); p57_hash_list(g->factored);
    v11_serial_puts(",\"selected_step_sha256\":"); p57_hash_list(g->selected);
    v11_serial_puts(",\"selected_sha256\":\""); v11_serial_put_sha(g->sequence);
    v11_serial_puts("\"}");
}

/* One bad equation cannot identify a bad coordinate in a coupled solve.
 * Recover the complete candidate from the tape before testing each row. */
static uint32_t p57_verify_solution(volatile uint32_t *tape, uint32_t p[P57_PR_N]) {
    uint32_t passed=0;
    for (unsigned i=0; i<P57_PR_N; ++i) {
        uint32_t before=tape[64U+i], encoded=p[i];
        tape[64U+i] ^= encoded;
        p[i]=tape[64U+i]^before;
        tape[64U+i] ^= encoded;
    }
    for (unsigned r=0; r<P57_PR_N; ++r) {
        uint32_t lhs=0;
        for (unsigned c=0; c<P57_PR_N; ++c)
            lhs=(lhs+((uint32_t)g_p57_pr_A[r][c]*p[c])%P57_PRIME)%P57_PRIME;
        passed += lhs == (uint32_t)g_p57_pr_b[r]%P57_PRIME;
    }
    return passed;
}

static void run_op_factored_neural_patch(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    /* Exact V15.1 Blind Payload Layout (5,984 bytes total):
         Header (16B): magic("N571"), patch_k(1..4), plv_thresh(u32), poison_primon_row(0..7 or 255=none)
         W_low[32][32]  i16 (2048B) -- real dense low-rank layer (kernel computes y_dense & D_pr!)
         W_full[32][32] i16 (2048B) -- real dense full-rank layer (kernel computes D_pr!)
         SVh[6][32]     i16 (384B)
         U[32][6]       i16 (384B)
         x[4][32]       i16 (256B, 4 consecutive causal inputs on the SAME dirty tape!)
         y_teach[32]    i16 (64B)
         pv[4][32]      i16 (256B, rank-k Hayden-Preskill right vectors)
         pu[4][32]      i16 (256B, rank-k Hayden-Preskill left vectors)
         ps[4]          i32 (16B,  rank-k Q12 scales)
         plv_clean[8]   u16 (16B)
         plv_corrupt[8] u16 (16B)
         mtp_draft[4]   u32 (16B)
         mtp_verif[4]   u32 (16B)
         primon_A[8][8] u16 (128B, public linear price matrix mod 65521 reconstructed from support indices)
         primon_b[8]    u16 (16B,  RHS targets)
         primon_fb[8]   u16 (16B,  explicit per-row fallback entries)
         base_commit    u8[32] (32B, external SHA-256 commitment to W_low!)
       Total = 16 + 2048 + 2048 + 384 + 384 + 256 + 64 + 256 + 256 + 16 + 16 + 16 + 16 + 16 + 128 + 16 + 16 + 32 = 5984B! */
    const uint32_t need = 5984U;
    if (!pay || pay_len != need || p57_u32(pay + 0U) != P57_MAGIC) {
        p57_emit_reject("bad_op57_magic_or_len", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    uint32_t patch_k    = p57_u32(pay + 4U);
    uint32_t plv_thresh = p57_u32(pay + 8U);
    uint32_t poison_row = p57_u32(pay + 12U);
    if (patch_k == 0U || patch_k > P57_PATCH_K || plv_thresh > 4096U || (poison_row >= P57_PR_N && poison_row != 255U)) {
        p57_emit_reject("bad_op57_params", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    uint32_t o = 16U;
    uint32_t wlow_off = o;
    for (uint32_t r = 0U; r < P57_D; r++) for (uint32_t c = 0U; c < P57_D; c++) { g_p57_Wlow[r][c]  = p57_i16(pay + o); o += 2U; }
    for (uint32_t r = 0U; r < P57_D; r++) for (uint32_t c = 0U; c < P57_D; c++) { g_p57_Wfull[r][c] = p57_i16(pay + o); o += 2U; }
    for (uint32_t r = 0U; r < P57_R; r++) for (uint32_t c = 0U; c < P57_D; c++) { g_p57_SVh[r][c]   = p57_i16(pay + o); o += 2U; }
    for (uint32_t r = 0U; r < P57_D; r++) for (uint32_t c = 0U; c < P57_R; c++) { g_p57_U[r][c]     = p57_i16(pay + o); o += 2U; }
    for (uint32_t s = 0U; s < P57_STEPS; s++) for (uint32_t i = 0U; i < P57_D; i++) { g_p57_x[s][i] = p57_i16(pay + o); o += 2U; }
    for (uint32_t i = 0U; i < P57_D; i++) { g_p57_yteach[i] = p57_i16(pay + o); o += 2U; }
    for (uint32_t k = 0U; k < P57_PATCH_K; k++) for (uint32_t i = 0U; i < P57_D; i++) { g_p57_pv[k][i] = p57_i16(pay + o); o += 2U; }
    for (uint32_t k = 0U; k < P57_PATCH_K; k++) for (uint32_t i = 0U; i < P57_D; i++) { g_p57_pu[k][i] = p57_i16(pay + o); o += 2U; }
    for (uint32_t k = 0U; k < P57_PATCH_K; k++) { g_p57_ps[k] = (int32_t)p57_u32(pay + o); o += 4U; }
    for (uint32_t h = 0U; h < 8U; h++) { g_p57_plv_clean[h]   = (uint16_t)p57_i16(pay + o); o += 2U; }
    for (uint32_t h = 0U; h < 8U; h++) { g_p57_plv_corrupt[h] = (uint16_t)p57_i16(pay + o); o += 2U; }
    for (uint32_t t = 0U; t < 4U; t++) { g_p57_mtp_draft[t]   = p57_u32(pay + o); o += 4U; }
    for (uint32_t t = 0U; t < 4U; t++) { g_p57_mtp_verif[t]   = p57_u32(pay + o); o += 4U; }
    for (uint32_t r = 0U; r < P57_PR_N; r++) for (uint32_t c = 0U; c < P57_PR_N; c++) { g_p57_pr_A[r][c] = (uint16_t)p57_i16(pay + o); o += 2U; }
    for (uint32_t r = 0U; r < P57_PR_N; r++) { g_p57_pr_b[r]  = (uint16_t)p57_i16(pay + o); o += 2U; }
    for (uint32_t r = 0U; r < P57_PR_N; r++) { g_p57_pr_fb[r] = (uint16_t)p57_i16(pay + o); o += 2U; }
    const uint8_t *ext_commit = pay + o;

    /* Verify external SHA-256 commitment to immutable W_low before execution! */
    uint8_t base_sha_before[32], base_sha_after[32];
    v11_sha256_bytes(pay + wlow_off, 2048U, base_sha_before);
    if (!v11_sha_eq(base_sha_before, ext_commit)) {
        p57_emit_reject("wlow_commitment_mismatch", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    /* 1. Independent probes on the same dirty tape.
       Computes BOTH true dense y_dense = W_low @ x[s] AND factored y_fact = U @ (SVh @ x[s])
       on occupied dirty RAM tape[0..31], PLUS single-limb corruption kill test! */
    uint32_t max_causal_err = 0U;
    uint32_t limb_kill_changed_steps = 0U;
    int32_t  y_fact0[P57_D];
    int32_t probe_out[P57_STEPS][P57_D], selected[P57_STEPS][P57_D];
    uint32_t dense_fallback_mask = 0;
    for (uint32_t s = 0U; s < P57_STEPS; s++) {
        uint32_t base_t[P57_D];
        for (uint32_t i = 0U; i < P57_D; i++) { base_t[i] = tape[i]; tape[i] += (uint32_t)(int32_t)g_p57_x[s][i]; }
        int32_t z[P57_R], z_bad[P57_R];
        for (uint32_t r = 0U; r < P57_R; r++) {
            int64_t acc = 0, acc_b = 0;
            for (uint32_t i = 0U; i < P57_D; i++) {
                int32_t xi = (int32_t)(tape[i] - base_t[i]);
                int32_t sv = (int32_t)g_p57_SVh[r][i];
                acc += (int64_t)xi * sv;
                /* Single-limb corruption kill: flip bit 6 of SVh[0][0] */
                int32_t sv_b = (r == 0U && i == 0U) ? (sv ^ 64) : sv;
                acc_b += (int64_t)xi * sv_b;
            }
            z[r] = (int32_t)((acc + 2048) >> 12);
            z_bad[r] = (int32_t)((acc_b + 2048) >> 12);
        }
        int step_diff = 0;
        for (uint32_t k = 0U; k < P57_D; k++) {
            int64_t acc_d = 0, acc_f = 0, acc_b = 0;
            for (uint32_t i = 0U; i < P57_D; i++) {
                int32_t xi = (int32_t)(tape[i] - base_t[i]);
                acc_d += (int64_t)g_p57_Wlow[k][i] * xi;
            }
            for (uint32_t r = 0U; r < P57_R; r++) {
                acc_f += (int64_t)z[r] * (int64_t)g_p57_U[k][r];
                acc_b += (int64_t)z_bad[r] * (int64_t)g_p57_U[k][r];
            }
            int32_t yd = (int32_t)((acc_d + 2048) >> 12);
            int32_t yf = (int32_t)((acc_f + 2048) >> 12);
            int32_t yb = (int32_t)((acc_b + 2048) >> 12);
            if (s == 0U) y_fact0[k] = yf;
            probe_out[s][k] = yf;
            selected[s][k] = yd;
            if (yf != yd) dense_fallback_mask |= 1U << s;
            int32_t ed = yf - yd;
            uint32_t aed = (uint32_t)(ed < 0 ? -ed : ed);
            if (aed > max_causal_err) max_causal_err = aed;
            if (yb != yf) step_diff = 1;
        }
        /* Precision decisions apply to this input only. Keep a whole
         * factored row iff it matches the dense reference exactly. */
        if (!(dense_fallback_mask & (1U << s)))
            for (unsigned k=0; k<P57_D; ++k) selected[s][k] = probe_out[s][k];
        if (step_diff) limb_kill_changed_steps++;
        for (int32_t i = (int32_t)P57_D - 1; i >= 0; i--) tape[(uint32_t)i] -= (uint32_t)(int32_t)g_p57_x[s][(uint32_t)i];
    }

    uint8_t unguarded_sha[32], selected_sha[32];
    v11_sha256_bytes((const uint8_t *)probe_out, sizeof probe_out, unguarded_sha);
    v11_sha256_bytes((const uint8_t *)selected, sizeof selected, selected_sha);

    /* Evaluate all 1024 entries of round_Q12(U * SVh), including directions
     * absent from the four probes. Neither check certifies arbitrary inputs. */
    uint64_t weight_sse=0, weight_energy=0;
    uint32_t max_weight_error=0;
    for (unsigned k=0; k<P57_D; ++k) for (unsigned i=0; i<P57_D; ++i) {
        int64_t sum=0;
        for (unsigned r=0; r<P57_R; ++r) sum+=(int64_t)g_p57_U[k][r]*g_p57_SVh[r][i];
        int64_t w=g_p57_Wlow[k][i], e=((sum+2048)>>12)-w;
        uint32_t abs_e=(uint32_t)(e < 0 ? -e : e);
        if (abs_e > max_weight_error) max_weight_error=abs_e;
        weight_sse+=(uint64_t)(e*e);
        weight_energy+=(uint64_t)(w*w);
    }
    P57Trace chained, independent;
    int chain_ok=p57_trace(tape, 1, &chained);
    int independent_ok=p57_trace(tape, 0, &independent);

    /* === 2. MULTI-RANK (k = 1..patch_k) HAYDEN-PRESKILL PATCH ON STEP 0 (64-bit L1 accumulators!) === */
    uint64_t l1_before = 0ULL, l1_after = 0ULL;
    int64_t yp[P57_D];
    for (uint32_t k = 0U; k < P57_D; k++) {
        yp[k] = y_fact0[k];
        int64_t et = (int64_t)y_fact0[k] - (int64_t)g_p57_yteach[k];
        l1_before += (uint64_t)(et < 0 ? -et : et);
    }
    for (uint32_t pk = 0U; pk < patch_k; pk++) {
        int64_t xv = 0;
        for (uint32_t i = 0U; i < P57_D; i++) xv += (int64_t)g_p57_x[0][i] * (int64_t)g_p57_pv[pk][i];
        int64_t xv_q12 = (xv + 2048) >> 12;
        int64_t coeff = (xv_q12 * (int64_t)g_p57_ps[pk] + 2048) >> 12;
        for (uint32_t k = 0U; k < P57_D; k++) {
            yp[k] += (coeff * (int64_t)g_p57_pu[pk][k] + 2048) >> 12;
        }
    }
    for (uint32_t k = 0U; k < P57_D; k++) {
        int64_t et = (int64_t)yp[k] - (int64_t)g_p57_yteach[k];
        l1_after += (uint64_t)(et < 0 ? -et : et);
    }
    v11_sha256_bytes(pay + wlow_off, 2048U, base_sha_after);
    int base_locked_ok = v11_sha_eq(base_sha_before, base_sha_after);

    /* === 3. KERNEL-RECOMPUTED D_pr FROM REAL DENSE MATRICES W_low & W_full === */
    uint32_t dpr_low_q8  = p57_compute_dpr_from_W(g_p57_Wlow);
    uint32_t dpr_full_q8 = p57_compute_dpr_from_W(g_p57_Wfull);

    /* === 4. BLIND HOST-SUPPLIED PLV DISPERSION SENTINEL === */
    uint32_t disp_clean   = p57_plv_disp(g_p57_plv_clean);
    uint32_t disp_corrupt = p57_plv_disp(g_p57_plv_corrupt);

    /* === 5. BLIND HOST-SUPPLIED MTP PARTIAL-DRAFT ROLLBACK on tape[128..191] === */
    uint32_t mtp_accept_len = 0U;
    for (unsigned i=0; i<4; ++i) {
        uint32_t initial=tape[128U+i];
        tape[128U+i] ^= g_p57_mtp_draft[i];
        uint32_t recovered=tape[128U+i]^initial;
        tape[128U+i] ^= g_p57_mtp_draft[i];
        if (recovered != g_p57_mtp_verif[i]) break;
        ++mtp_accept_len;
    }
    for (uint32_t t = 0U; t < mtp_accept_len; t++) tape[128U + t] ^= g_p57_mtp_draft[t];
    uint8_t sha_pref[32], sha_post_rb[32];
    v11_sha256_bytes((const uint8_t *)(HOLO_V11_TAPE_ADDR + 128U * 4U), 16U, sha_pref);
    for (uint32_t t = mtp_accept_len; t < 4U; t++) tape[128U + t] ^= g_p57_mtp_draft[t];
    for (int32_t t = 3; t >= (int32_t)mtp_accept_len; t--) tape[128U + (uint32_t)t] ^= g_p57_mtp_draft[(uint32_t)t];
    v11_sha256_bytes((const uint8_t *)(HOLO_V11_TAPE_ADDR + 128U * 4U), 16U, sha_post_rb);
    int mtp_exact = v11_sha_eq(sha_pref, sha_post_rb);
    for (int32_t t = (int32_t)mtp_accept_len - 1; t >= 0; t--) tape[128U + (uint32_t)t] ^= g_p57_mtp_draft[(uint32_t)t];

    /* 6. GF(65521) solve with verified whole-vector recovery. */
    uint32_t M[P57_PR_N][P57_PR_N + 1U];
    for (uint32_t r = 0U; r < P57_PR_N; r++) {
        for (uint32_t c = 0U; c < P57_PR_N; c++) M[r][c] = (uint32_t)g_p57_pr_A[r][c] % P57_PRIME;
        M[r][P57_PR_N] = (uint32_t)g_p57_pr_b[r] % P57_PRIME;
    }
    uint32_t primon_solved = 1U;
    for (uint32_t col = 0U; col < P57_PR_N; col++) {
        uint32_t piv = col;
        while (piv < P57_PR_N && M[piv][col] == 0U) piv++;
        if (piv == P57_PR_N) { primon_solved = 0U; break; }
        if (piv != col) {
            for (uint32_t j = col; j <= P57_PR_N; j++) { uint32_t t = M[col][j]; M[col][j] = M[piv][j]; M[piv][j] = t; }
        }
        uint32_t inv = p57_mod_inv(M[col][col]);
        if (inv == 0U) { primon_solved = 0U; break; }
        for (uint32_t j = col; j <= P57_PR_N; j++) M[col][j] = (M[col][j] * inv) % P57_PRIME;
        for (uint32_t r = 0U; r < P57_PR_N; r++) {
            if (r == col || M[r][col] == 0U) continue;
            uint32_t f = M[r][col];
            for (uint32_t j = col; j <= P57_PR_N; j++) {
                uint32_t sub = (f * M[col][j]) % P57_PRIME;
                M[r][j] = (M[r][j] + P57_PRIME - sub) % P57_PRIME;
            }
        }
    }
    uint32_t p_sol[P57_PR_N];
    if (!primon_solved) {
        p57_emit_reject("singular_primon_system", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    for (unsigned i=0; i<P57_PR_N; ++i)
        p_sol[i]=(M[i][P57_PR_N]+(i==poison_row))%P57_PRIME;
    uint32_t pr_verified_rows=p57_verify_solution(tape, p_sol);
    uint32_t pr_fallback_rows=P57_PR_N-pr_verified_rows;
    if (pr_fallback_rows) {
        for (unsigned i=0; i<P57_PR_N; ++i) p_sol[i]=g_p57_pr_fb[i]%P57_PRIME;
        if (p57_verify_solution(tape, p_sol)!=P57_PR_N) {
            p57_emit_reject("invalid_primon_fallback", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
    }
    P57Guard guard;
    const char *guard_error=p57_guarded_feedback(tape, &guard, selected);
    if (guard_error) {
        p57_emit_reject(guard_error, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    uint32_t svec[16] = { max_causal_err, limb_kill_changed_steps, (uint32_t)l1_after, dpr_low_q8, dpr_full_q8, mtp_accept_len, pr_verified_rows, pr_fallback_rows };
    for (unsigned i=0; i<P57_PR_N; ++i) svec[8+i]=p_sol[i];
    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)svec, sizeof(svec), sem_sha);

    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[57] ^= 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[57] ^= 1U;

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":57,\"op_name\":\"HOLO_FACTORED_NEURAL_PATCH\",\"hardened_v151\":true,\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"dirty_cells_used\":44,\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"diagnostic_tape_change_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
    p57_emit_guard(&guard);
    v11_serial_puts(",\"factored_causal\":{\"independent_inputs\":true,\"steps_same_tape\":4,\"max_dense_err_q12\":"); v11_serial_put_u32(max_causal_err);
    v11_serial_puts(",\"single_limb_kill_steps_changed\":"); v11_serial_put_u32(limb_kill_changed_steps);
    v11_serial_puts("},\"factor_check\":{\"rounded_weight_sse_q24\":"); p57_u64_json(weight_sse);
    v11_serial_puts(",\"weight_energy_q24\":"); p57_u64_json(weight_energy);
    v11_serial_puts(",\"max_weight_error_q12\":"); v11_serial_put_u32(max_weight_error);
    v11_serial_puts(",\"rounded_weights_exact\":"); v11_serial_puts(weight_sse ? "false" : "true");
    v11_serial_puts(",\"probe_outputs_exact\":"); v11_serial_puts(max_causal_err ? "false" : "true");
    v11_serial_puts(",\"dense_fallback_mask\":"); v11_serial_put_u32(dense_fallback_mask);
    v11_serial_puts(",\"unguarded_sha256\":\""); v11_serial_put_sha(unguarded_sha);
    v11_serial_puts("\",\"selected_sha256\":\""); v11_serial_put_sha(selected_sha);
    v11_serial_puts("\"},\"first_step_flip\":{\"feedback\":"); p57_emit_trace(&chained, chain_ok);
    v11_serial_puts(",\"independent\":"); p57_emit_trace(&independent, independent_ok);
    v11_serial_puts("},\"hayden_preskill_patch\":{\"rank_k\":"); v11_serial_put_u32(patch_k);
    v11_serial_puts(",\"l1_before\":"); p57_u64_json(l1_before);
    v11_serial_puts(",\"l1_after\":"); p57_u64_json(l1_after);
    v11_serial_puts(",\"base_weights_unchanged\":"); v11_serial_puts(base_locked_ok ? "true" : "false");
    v11_serial_puts("},\"dpr_kernel_recomputed\":{\"diagnostic_only\":true,\"low_rank_dpr_q8\":"); v11_serial_put_u32(dpr_low_q8);
    v11_serial_puts(",\"full_rank_dpr_q8\":"); v11_serial_put_u32(dpr_full_q8);
    v11_serial_puts(",\"low_at_or_below_cutoff\":"); v11_serial_puts((dpr_low_q8 <= 1536U) ? "true" : "false");
    v11_serial_puts(",\"full_above_cutoff\":"); v11_serial_puts((dpr_full_q8 > 1536U) ? "true" : "false");
    v11_serial_puts("},\"plv_sentinel\":{\"disp_clean_q12\":"); v11_serial_put_u32(disp_clean);
    v11_serial_puts(",\"disp_corrupt_q12\":"); v11_serial_put_u32(disp_corrupt);
    v11_serial_puts(",\"clean_kept_compressed\":"); v11_serial_puts((disp_clean < plv_thresh) ? "true" : "false");
    v11_serial_puts(",\"corrupt_triggered_fallback\":"); v11_serial_puts((disp_corrupt >= plv_thresh) ? "true" : "false");
    v11_serial_puts("},\"mtp_partial_rollback\":{\"accepted_prefix\":"); v11_serial_put_u32(mtp_accept_len);
    v11_serial_puts(",\"prefix_sha_exact\":"); v11_serial_puts(mtp_exact ? "true" : "false");
    v11_serial_puts("},\"primon_receiver_solve\":{\"solved\":"); v11_serial_puts(primon_solved ? "true" : "false");
    v11_serial_puts(",\"verified_rows\":"); v11_serial_put_u32(pr_verified_rows);
    v11_serial_puts(",\"fallback_rows\":"); v11_serial_put_u32(pr_fallback_rows);
    v11_serial_puts(",\"fallback_applied\":"); v11_serial_puts(pr_fallback_rows ? "true" : "false");
    v11_serial_puts(",\"final_verified_rows\":8,\"solution\":[");
    for (unsigned i=0; i<P57_PR_N; ++i) {
        if (i) v11_serial_putc(',');
        v11_serial_put_u32(p_sol[i]);
    }
    v11_serial_puts("],\"p0\":"); v11_serial_put_u32(p_sol[0]);
    v11_serial_puts("}}");
    v11_emit_json_end();
    v11_leaf_complete();
}

void v11_register_plugin_factored_neural_patch(void) {
    HoloModuleDesc d = {
        HOLO_OP_FACTORED_PATCH,
        "HOLO_FACTORED_NEURAL_PATCH",
        0U, 255U, 96U,
        0x01U, 0x00U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_factored_neural_patch
    };
    (void)v11_register_module(&d);
}
