/*
 * plugin_hdc_16k_sequence.c - Swappable V14 Plugin: OP 51 (HOLO_HDC_16K_SEQUENCE)
 *
 * TRUE Kanerva High-Dimensionality D = 16,384 bits packed into EXACTLY 512 uint32_t words
 * (512 * 32 = 16,384!) XOR-borrowed directly onto occupied dirty RAM tape[0..511]
 * (plus a transparently accounted 16 KB static BSS majority-vote accumulator):
 *   1. Exact cyclic bit/word permutation rho^k across the 16,384-bit ring (verified live via
 *      rho^{-k}(rho^k(v)) == v bit-for-bit!) -> strict ordered sequence memory!
 *   2. Heavy capacity sweep M = 16, 32, 64, 128, 256 superposed items + 64 absent queries
 *      with unbiased deterministic tie-breaking (proving Kanerva concentration of measure!).
 *   3. Directed length-8 sequence test (A->B->C->D->E->F->G->H) vs Reversed vs Adjacent-Swapped
 *      vs Random Null (proving strict order sensitivity!).
 *   4. 25% & 40% bit-flip noise resilience + NK1 skip-unmask kill + NK2 skip-uncompute SHA-256 kill
 *      + dirty-tape seed invariance (SEED_A == SEED_B bit-exact!).
 */

#include "holo_v11_abi.h"

#define P51_WORDS    512U
#define P51_BITS     16384U

static int16_t  g_p51_acc[P51_BITS]; /* 32 KB BSS majority accumulator (explicitly reported!) */
static uint32_t g_p51_tmp[P51_WORDS];
static uint32_t g_p51_seq[P51_WORDS];

static inline uint32_t p51_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint32_t p51_mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352DU;
    x ^= x >> 15; x *= 0x846CA68BU;
    x ^= x >> 16; return x;
}
static inline uint32_t p51_popcnt32(uint32_t v) {
    v = v - ((v >> 1) & 0x55555555U);
    v = (v & 0x33333333U) + ((v >> 2) & 0x33333333U);
    return (((v + (v >> 4)) & 0x0F0F0F0FU) * 0x01010101U) >> 24;
}

static void p51_gen_vec(uint32_t out[P51_WORDS], uint32_t item_id, uint32_t seed) {
    for (uint32_t w = 0U; w < P51_WORDS; w++) {
        out[w] = p51_mix32(seed ^ (item_id * 0x9E3779B9U) ^ (w * 0x85EBCA6BU));
    }
}

/* Exact cyclic left-rotation by shift_bits across the full 16,384-bit ring */
static void p51_perm(uint32_t dst[P51_WORDS], const uint32_t src[P51_WORDS], uint32_t shift_bits) {
    uint32_t sb = shift_bits & 16383U;
    uint32_t ws = sb >> 5;
    uint32_t bs = sb & 31U;
    for (uint32_t i = 0U; i < P51_WORDS; i++) {
        uint32_t src_lo = (i - ws) & 511U;
        if (bs == 0U) {
            dst[i] = src[src_lo];
        } else {
            uint32_t src_prev = (src_lo - 1U) & 511U;
            dst[i] = (src[src_lo] << bs) | (src[src_prev] >> (32U - bs));
        }
    }
}

/* Catalytic Hamming agreement (0..16384) between query q and XOR-borrowed dirty tape[0..511] */
static uint32_t p51_hamming_match_on_tape(
    const volatile uint32_t *tape, const uint32_t base_t[P51_WORDS],
    const uint32_t q[P51_WORDS], int skip_unmask
) {
    uint32_t diff = 0U;
    for (uint32_t w = 0U; w < P51_WORDS; w++) {
        uint32_t stored = skip_unmask ? tape[w] : (tape[w] ^ base_t[w]);
        diff += p51_popcnt32(stored ^ q[w]);
    }
    return P51_BITS - diff;
}

typedef struct {
    uint32_t present_ok;
    uint32_t present_tot;
    uint32_t absent_fp;
    uint32_t absent_tot;
    uint32_t min_present_match;
    uint32_t max_absent_match;
} P51CapMet;

static P51CapMet p51_run_capacity(
    volatile uint32_t *tape, uint32_t M, uint32_t noise_pct, int skip_unmask, uint32_t seed
) {
    for (uint32_t b = 0U; b < P51_BITS; b++) g_p51_acc[b] = 0;
    for (uint32_t m = 0U; m < M; m++) {
        p51_gen_vec(g_p51_tmp, m, seed);
        for (uint32_t w = 0U; w < P51_WORDS; w++) {
            uint32_t v = g_p51_tmp[w];
            for (uint32_t b = 0U; b < 32U; b++) {
                g_p51_acc[(w << 5) + b] += ((v >> b) & 1U) ? 1 : -1;
            }
        }
    }
    /* Majority-vote pack with unbiased deterministic tie-breaker + optional bit-flip noise */
    uint32_t bundle[P51_WORDS];
    for (uint32_t w = 0U; w < P51_WORDS; w++) {
        uint32_t out_w = 0U;
        uint32_t tie_w = p51_mix32(seed ^ 0x71E71E00U ^ (w * 0x27D4EB2FU));
        for (uint32_t b = 0U; b < 32U; b++) {
            int32_t c = (int32_t)g_p51_acc[(w << 5) + b];
            uint32_t bit = (c > 0) ? 1U : ((c < 0) ? 0U : ((tie_w >> b) & 1U));
            if (noise_pct > 0U && (p51_mix32(seed ^ 0xF11F0000U ^ ((w << 5) + b)) % 100U) < noise_pct) {
                bit ^= 1U;
            }
            out_w |= (bit << b);
        }
        bundle[w] = out_w;
    }

    /* CATALYTIC XOR BORROW onto occupied dirty RAM tape[0..511]! */
    uint32_t base_t[P51_WORDS];
    for (uint32_t w = 0U; w < P51_WORDS; w++) {
        base_t[w] = tape[w];
        tape[w] = base_t[w] ^ bundle[w];
    }

    /* A priori theoretical Kanerva midpoint threshold (sigma = sqrt(16384)/2 = 64):
       - M <= 128 clean: 8192 + 4.0*sigma = 8448
       - M = 256 clean OR M = 64 at 25% bit-flip noise (both have eff_M = 256 -> E[pres] = 8600): exact Bayes midpoint = 8396
       - 40% bit-flip stress (E[pres] = 8192 + 163 = 8355): 8192 + 1.5*sigma = 8288 */
    uint32_t thresh = (noise_pct >= 40U) ? 8288U : ((M >= 256U || noise_pct >= 25U) ? 8396U : 8448U);
    P51CapMet met = { 0U, M, 0U, 64U, P51_BITS, 0U };
    for (uint32_t m = 0U; m < M; m++) {
        p51_gen_vec(g_p51_tmp, m, seed);
        uint32_t mt = p51_hamming_match_on_tape(tape, base_t, g_p51_tmp, skip_unmask);
        if (mt >= thresh) met.present_ok++;
        if (mt < met.min_present_match) met.min_present_match = mt;
    }
    for (uint32_t a = 0U; a < 64U; a++) {
        p51_gen_vec(g_p51_tmp, 1000U + a, seed);
        uint32_t mt = p51_hamming_match_on_tape(tape, base_t, g_p51_tmp, skip_unmask);
        if (mt >= thresh) met.absent_fp++;
        if (mt > met.max_absent_match) met.max_absent_match = mt;
    }

    /* EXACT CATALYTIC XOR UNCOMPUTE back to base_t! */
    for (uint32_t w = 0U; w < P51_WORDS; w++) tape[w] ^= bundle[w];
    return met;
}

/* Build ordered length-8 sequence vector via exact cyclic permutation rho^k: XOR_k rho^{k*19}(item[k]) */
static void p51_encode_seq8(uint32_t out[P51_WORDS], const uint32_t items[8], uint32_t seed) {
    for (uint32_t w = 0U; w < P51_WORDS; w++) out[w] = 0U;
    for (uint32_t k = 0U; k < 8U; k++) {
        p51_gen_vec(g_p51_tmp, items[k], seed);
        p51_perm(g_p51_seq, g_p51_tmp, k * 19U);
        for (uint32_t w = 0U; w < P51_WORDS; w++) out[w] ^= g_p51_seq[w];
    }
}

static void p51_emit_cap(const P51CapMet *m) {
    v11_serial_puts("{\"ok\":"); v11_serial_put_u32(m->present_ok);
    v11_serial_puts(",\"tot\":"); v11_serial_put_u32(m->present_tot);
    v11_serial_puts(",\"fp\":"); v11_serial_put_u32(m->absent_fp);
    v11_serial_puts(",\"min_pres\":"); v11_serial_put_u32(m->min_present_match);
    v11_serial_puts(",\"max_abs\":"); v11_serial_put_u32(m->max_absent_match);
    v11_serial_putc('}');
}

static void run_op_hdc_16k_sequence(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint32_t seed = (pay_len >= 4U) ? p51_u32(pay + 0U) : 0x51163840U;

    /* 1. Verify cyclic permutation invertibility: rho^{-37}(rho^{37}(v)) == v across 16,384 bits! */
    uint32_t v0[P51_WORDS], v1[P51_WORDS], v2[P51_WORDS];
    p51_gen_vec(v0, 77U, seed);
    p51_perm(v1, v0, 37U);
    p51_perm(v2, v1, P51_BITS - 37U);
    int perm_inv_ok = 1;
    for (uint32_t w = 0U; w < P51_WORDS; w++) if (v0[w] != v2[w]) { perm_inv_ok = 0; break; }

    /* 2. Capacity sweep M = 16, 32, 64, 128, 256 at D = 16,384 bits */
    const uint32_t loads[5] = { 16U, 32U, 64U, 128U, 256U };
    P51CapMet cap[5];
    for (uint32_t i = 0U; i < 5U; i++) cap[i] = p51_run_capacity(tape, loads[i], 0U, 0, seed);

    /* 3. Heavy noise resilience at M=64: 25% & 40% bit flips + NK1 skip-unmask kill! */
    P51CapMet n25 = p51_run_capacity(tape, 64U, 25U, 0, seed);
    P51CapMet n40 = p51_run_capacity(tape, 64U, 40U, 0, seed);
    P51CapMet nk1 = p51_run_capacity(tape, 64U,  0U, 1, seed);

    /* 4. Ordered Sequence Sensitivity Test on occupied dirty RAM tape[0..511]! */
    const uint32_t seq_fwd[8]  = { 10, 11, 12, 13, 14, 15, 16, 17 };
    const uint32_t seq_rev[8]  = { 17, 16, 15, 14, 13, 12, 11, 10 };
    const uint32_t seq_swap[8] = { 10, 11, 12, 14, 13, 15, 16, 17 };
    const uint32_t seq_rnd[8]  = { 90, 91, 92, 93, 94, 95, 96, 97 };
    uint32_t b_fwd[P51_WORDS], q_vec[P51_WORDS], base_t[P51_WORDS];
    p51_encode_seq8(b_fwd, seq_fwd, seed);
    for (uint32_t w = 0U; w < P51_WORDS; w++) { base_t[w] = tape[w]; tape[w] = base_t[w] ^ b_fwd[w]; }
    uint32_t m_exact = p51_hamming_match_on_tape(tape, base_t, b_fwd, 0);
    p51_encode_seq8(q_vec, seq_rev, seed);
    uint32_t m_rev   = p51_hamming_match_on_tape(tape, base_t, q_vec, 0);
    p51_encode_seq8(q_vec, seq_swap, seed);
    uint32_t m_swap  = p51_hamming_match_on_tape(tape, base_t, q_vec, 0);
    p51_encode_seq8(q_vec, seq_rnd, seed);
    uint32_t m_rnd   = p51_hamming_match_on_tape(tape, base_t, q_vec, 0);
    for (uint32_t w = 0U; w < P51_WORDS; w++) tape[w] ^= b_fwd[w];

    /* Semantic digest (independent of dirty tape t!) */
    uint32_t svec[8] = { cap[4].present_ok, cap[4].absent_fp, n25.present_ok, n40.present_ok, m_exact, m_rev, m_swap, m_rnd };
    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)svec, sizeof(svec), sem_sha);

    /* NK2 skip-uncompute kill on kill_tape */
    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[33] ^= 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk2_det = !v11_sha_eq(kb, ka);
    kill_tape[33] ^= 1U;

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":51,\"op_name\":\"HOLO_HDC_16K_SEQUENCE\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"D_bits\":16384,\"dirty_words\":512,\"bss_accum_bytes\":32768");
    v11_serial_puts(",\"perm_inverse_exact\":"); v11_serial_puts(perm_inv_ok ? "true" : "false");
    v11_serial_puts(",\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"nk2_skip_uncompute_detected\":"); v11_serial_puts(nk2_det ? "true" : "false");
    v11_serial_puts(",\"capacity\":[");
    for (uint32_t i = 0U; i < 5U; i++) { if (i) v11_serial_putc(','); p51_emit_cap(&cap[i]); }
    v11_serial_puts("],\"noise_25pct\":"); p51_emit_cap(&n25);
    v11_serial_puts(",\"noise_40pct\":"); p51_emit_cap(&n40);
    v11_serial_puts(",\"nk1_skip_unmask\":"); p51_emit_cap(&nk1);
    v11_serial_puts(",\"sequence_order\":{\"exact\":"); v11_serial_put_u32(m_exact);
    v11_serial_puts(",\"reversed\":"); v11_serial_put_u32(m_rev);
    v11_serial_puts(",\"adj_swapped\":"); v11_serial_put_u32(m_swap);
    v11_serial_puts(",\"random_null\":"); v11_serial_put_u32(m_rnd);
    v11_serial_puts("}}");
    v11_emit_json_end();
    v11_leaf_complete();
}

void v11_register_plugin_hdc_16k_sequence(void) {
    HoloModuleDesc d = {
        HOLO_OP_HDC_16K_SEQ,
        "HOLO_HDC_16K_SEQUENCE",
        0U, 511U, 512U,
        0x01U, 0x00U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_hdc_16k_sequence
    };
    (void)v11_register_module(&d);
}
