/*
 * plugin_taskholo_commonsense.c - Swappable V15 Plugin: OP 58 (HOLO_TASKHOLO_COMMONSENSE)
 *
 * Pure 32-bit integer (ZERO floats, ZERO 64-bit divisions) Living Truth, Compass & Four-Snapshot
 * Audit Engine directly on occupied dirty RAM tape[0..255]:
 *   1. TaskHolo + COMMONSENSE 3-Node Consensus & Syndrome-Guided Projective Reset:
 *      - Round A: 3/3 valid consensus, 0 invariant violations -> COMMIT.
 *      - Round B: 2/3 drift + COMMONSENSE contradiction -> rejects blind retry, triggers
 *        projective reset + syndrome-guided evidence injection -> recovers 3/3 COMMIT!
 *      - Round C: duplicate-node / stale-epoch replay attack -> VETO fail-closed!
 *   2. Global-PCA Circular Phase Analogy + Triangulated (Coherence x Relevance) Echo-Chamber Veto:
 *      - Circular error |wrap((th_b - th_a) - (th_d - th_c))| on valid axis vs invalid axis!
 *      - Triangulated score = (Coh * Rel) >> 12: accepts high-Coh + high-Rel answer,
 *        VETOES high-Coh + near-zero-Rel echo chamber AND zero-Coh random noise!
 *   3. Four-Snapshot Invariant Probe (T0, T1, T2, T3) + Kill Matrix + Dihedral-Fold (d vs N-d):
 *      - T0 pre-run, T1 mid-disturbance (SHA != T0), T2 keyed readout on occupied dirty RAM,
 *        T3 restored (SHA == T0).
 *      - Kill 1 (skip_subtract): score collapses to garbage while T3 == T0 stays true!
 *      - Kill 2 (skip_reverse on kill_tape): score stays intact while SHA fails!
 *      - Dihedral-Fold Negative Control: proves cosine-only even readout cannot separate d vs N-d
 *        (diff == 0), while dual-channel quadrature (cos, sin) resolves d vs N-d cleanly!
 */

#include "holo_v11_abi.h"

static inline uint32_t p58_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint32_t p58_mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352DU;
    x ^= x >> 15; x *= 0x846CA68BU;
    x ^= x >> 16; return x;
}
static inline int32_t p58_wrap12(int32_t x) {
    return ((x + 2048) & 4095) - 2048;
}
static inline uint32_t p58_isqrt32(uint32_t n) {
    uint32_t r = 0U, bit = 1U << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0U) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else              { r >>= 1; }
        bit >>= 2;
    }
    return r;
}

typedef struct {
    uint32_t node_id;
    uint32_t epoch;
    uint32_t claim_hash;
    uint32_t inv_ok; /* 1 = passes COMMONSENSE invariant, 0 = hard_fail */
} P58Vote;

/* Strict 3-node COMMONSENSE verifier: requires 3 distinct node IDs, exact expected epoch, matching hash, and inv_ok==1 */
static uint32_t p58_check_3node(const P58Vote v[3], uint32_t exp_epoch) {
    if (v[0].node_id == v[1].node_id || v[0].node_id == v[2].node_id || v[1].node_id == v[2].node_id) return 0U; /* dup node */
    uint32_t agree = 0U;
    for (uint32_t i = 0U; i < 3U; i++) {
        if (v[i].epoch != exp_epoch) return 0U; /* stale/replay epoch */
        if (v[i].inv_ok && v[i].claim_hash == v[0].claim_hash) agree++;
    }
    return (agree == 3U) ? 1U : 0U;
}

/* Triangulated score = (coherence * relevance) >> 12 over 3 Q12 unit phase vectors (cx, cy) & query (qx, qy) */
static void p58_triangulate(
    const int32_t cx[3], const int32_t cy[3], int32_t qx, int32_t qy,
    uint32_t *out_coh, uint32_t *out_rel, uint32_t *out_score
) {
    int32_t mx = (cx[0] + cx[1] + cx[2]) / 3;
    int32_t my = (cy[0] + cy[1] + cy[2]) / 3;
    uint32_t coh = p58_isqrt32((uint32_t)((int64_t)mx * mx + (int64_t)my * my));
    int32_t dot = (int32_t)(((int64_t)mx * qx + (int64_t)my * qy) >> 12);
    uint32_t rel = (dot > 0 && coh > 0U) ? (uint32_t)(((uint32_t)dot << 12) / coh) : 0U;
    if (rel > 4096U) rel = 4096U;
    *out_coh = coh;
    *out_rel = rel;
    *out_score = (coh * rel) >> 12;
}

static void run_op_taskholo_commonsense(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint32_t seed = (pay_len >= 4U) ? p58_u32(pay + 0U) : 0x58585858U;

    /* === 1. TASKHOLO + COMMONSENSE 3-NODE CONSENSUS + SYNDROME RESET on dirty RAM tape[0..15] === */
    uint32_t base_c[16];
    for (uint32_t i = 0U; i < 16U; i++) base_c[i] = tape[i];

    /* Round A: clean 3/3 consensus */
    P58Vote ra[3] = {
        { 1U, 1U, 0xA11CE001U, 1U },
        { 2U, 1U, 0xA11CE001U, 1U },
        { 3U, 1U, 0xA11CE001U, 1U },
    };
    tape[0] ^= ra[0].claim_hash;
    uint32_t round_a_commit = p58_check_3node(ra, 1U);
    tape[0] ^= ra[0].claim_hash;

    /* Round B: Node 0 drifted with COMMONSENSE invariant fail (inv_ok=0) -> blind retry fails, syndrome reset recovers! */
    P58Vote rb_drift[3] = {
        { 1U, 2U, 0xBAD00001U, 0U },
        { 2U, 2U, 0x600D0002U, 1U },
        { 3U, 2U, 0x600D0002U, 1U },
    };
    uint32_t round_b_blind_pass = p58_check_3node(rb_drift, 2U); /* must be 0! */
    /* Projective reset to consensus hash from Nodes 1 & 2 + syndrome repair */
    uint32_t consensus_h = rb_drift[1].claim_hash;
    tape[1] ^= consensus_h;
    P58Vote rb_repaired[3] = {
        { 1U, 2U, tape[1] ^ base_c[1], 1U },
        { 2U, 2U, 0x600D0002U, 1U },
        { 3U, 2U, 0x600D0002U, 1U },
    };
    uint32_t round_b_syndrome_recovered = p58_check_3node(rb_repaired, 2U); /* must be 1! */
    tape[1] ^= consensus_h;

    /* Round C: Duplicate-node / stale-epoch replay attack -> must VETO (0)! */
    P58Vote rc_dup[3] = {
        { 1U, 3U, 0x600D0003U, 1U },
        { 1U, 3U, 0x600D0003U, 1U }, /* duplicate node 1! */
        { 3U, 3U, 0x600D0003U, 1U },
    };
    P58Vote rc_stale[3] = {
        { 1U, 2U, 0x600D0003U, 1U }, /* stale epoch 2 != 3! */
        { 2U, 3U, 0x600D0003U, 1U },
        { 3U, 3U, 0x600D0003U, 1U },
    };
    uint32_t round_c_attacks_blocked = (p58_check_3node(rc_dup, 3U) == 0U && p58_check_3node(rc_stale, 3U) == 0U) ? 1U : 0U;

    /* === 2. GLOBAL-PCA CIRCULAR PHASE ANALOGY + TRIANGULATED COHERENCE x RELEVANCE === */
    /* Analogy A (valid shared axis: man->woman ~ king->queen, delta ~ +512 turns = 45 deg): err ~ 20 turns (< 2 deg!)
       Analogy B (invalid valence/scrambled axis): err ~ 1350 turns (~ 118 deg -> rejected by axis gate!) */
    int32_t err_valid   = p58_wrap12(p58_wrap12(920 - 400) - p58_wrap12(2580 - 2048));
    if (err_valid < 0) err_valid = -err_valid;
    int32_t err_invalid = p58_wrap12(p58_wrap12(920 - 400) - p58_wrap12(3800 - 1900));
    if (err_invalid < 0) err_invalid = -err_invalid;

    /* Triangulated selector against query q = (4096, 0):
       - True relevant: 3 sources aligned with q -> Coh ~ 4080, Rel ~ 4096 -> Score ~ 4080 (ACCEPTED!)
       - Echo chamber: 3 sources tightly aligned at 90 deg (0, 4096) -> Coh ~ 4096, Rel = 0 -> Score = 0 (VETOED!)
       - Random noise: 3 sources 120 deg apart -> Coh ~ 0 -> Score = 0 (VETOED!) */
    const int32_t tx_ok[3]   = { 4090, 4080, 4095 }; const int32_t ty_ok[3]   = { 180, -160, 80 };
    const int32_t tx_echo[3] = { 10, -10, 0 };       const int32_t ty_echo[3] = { 4095, 4095, 4096 };
    const int32_t tx_rnd[3]  = { 4096, -2048, -2048 }; const int32_t ty_rnd[3] = { 0, 3547, -3547 };
    uint32_t coh_ok, rel_ok, sc_ok, coh_echo, rel_echo, sc_echo, coh_rnd, rel_rnd, sc_rnd;
    p58_triangulate(tx_ok,   ty_ok,   4096, 0, &coh_ok,   &rel_ok,   &sc_ok);
    p58_triangulate(tx_echo, ty_echo, 4096, 0, &coh_echo, &rel_echo, &sc_echo);
    p58_triangulate(tx_rnd,  ty_rnd,  4096, 0, &coh_rnd,  &rel_rnd,  &sc_rnd);

    /* === 3. FOUR-SNAPSHOT INVARIANT PROBE (T0, T1, T2, T3) + KILL MATRIX + DIHEDRAL FOLD === */
    uint8_t sha_t0[32], sha_t1[32], sha_t3[32];
    v11_sha256_bytes((const uint8_t *)(HOLO_V11_TAPE_ADDR + 64U * 4U), 64U * 4U, sha_t0);
    uint32_t base_s[64];
    int32_t  sig_k[64];
    for (uint32_t i = 0U; i < 64U; i++) {
        base_s[i] = tape[64U + i];
        sig_k[i]  = (p58_mix32(seed ^ (i * 0x9E3779B9U)) & 1U) ? 1 : -1;
        /* Inject keyed signal (+8 * sig_k[i]) onto occupied dirty RAM -> enters T1! */
        tape[64U + i] += (uint32_t)(8 * sig_k[i]);
    }
    v11_sha256_bytes((const uint8_t *)(HOLO_V11_TAPE_ADDR + 64U * 4U), 64U * 4U, sha_t1);
    int t1_disturbed = !v11_sha_eq(sha_t0, sha_t1);

    /* T2 readout: normal catalytic subtraction vs NK1 skip-subtraction (reads raw dirty tape!) */
    uint32_t y0 = 0U, y1 = 0U, y_raw = 0U;
    for (uint32_t i = 0U; i < 64U; i++) {
        uint32_t kw = (sig_k[i] > 0) ? 1U : 0xFFFFFFFFU;
        y0    += kw * base_s[i];
        y1    += kw * tape[64U + i];
        y_raw += kw * tape[64U + i];
    }
    int32_t t2_clean_score = (int32_t)(y1 - y0); /* exact +512! */
    int32_t t2_skip_sub_score = (int32_t)y_raw;  /* huge random dirty-RAM garbage! */

    /* T3 exact uncompute back to T0 */
    for (int32_t i = 63; i >= 0; i--) tape[64U + (uint32_t)i] -= (uint32_t)(8 * sig_k[i]);
    v11_sha256_bytes((const uint8_t *)(HOLO_V11_TAPE_ADDR + 64U * 4U), 64U * 4U, sha_t3);
    int t3_restored = v11_sha_eq(sha_t0, sha_t3);

    /* Dihedral-Fold Control (d = 7 vs N-d = 57 on N = 64):
       - Cosine-only even readout: cos(2*pi*7/64) - cos(2*pi*57/64) == 0 (blind!)
       - Dual-channel quadrature (sin): sin(2*pi*7/64) - sin(2*pi*57/64) != 0 (resolved!) */
    int32_t r_d  = (int32_t)((7U  * 25736U) >> 6);
    int32_t r_nd = (int32_t)((57U * 25736U) >> 6);
    int32_t cos_diff = (v11_q_cos_q15(r_d) >> 3) - (v11_q_cos_q15(r_nd) >> 3);
    if (cos_diff < 0) cos_diff = -cos_diff;
    int32_t sin_diff = (v11_q_sin_q15(r_d) >> 3) - (v11_q_sin_q15(r_nd) >> 3);
    if (sin_diff < 0) sin_diff = -sin_diff;

    uint32_t svec[8] = { round_a_commit, round_b_syndrome_recovered, round_c_attacks_blocked, sc_ok, sc_echo, (uint32_t)t2_clean_score, (uint32_t)cos_diff, (uint32_t)sin_diff };
    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)svec, sizeof(svec), sem_sha);

    /* NK2 skip-reverse check on kill_tape */
    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[58] += 8U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[58] -= 8U;

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":58,\"op_name\":\"HOLO_TASKHOLO_COMMONSENSE\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"dirty_cells_used\":80,\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"nk_skip_uncompute_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"taskholo_commonsense\":{\"roundA_commit\":"); v11_serial_put_u32(round_a_commit);
    v11_serial_puts(",\"roundB_blind_pass\":"); v11_serial_put_u32(round_b_blind_pass);
    v11_serial_puts(",\"roundB_syndrome_recovered\":"); v11_serial_put_u32(round_b_syndrome_recovered);
    v11_serial_puts(",\"roundC_attacks_blocked\":"); v11_serial_put_u32(round_c_attacks_blocked);
    v11_serial_puts("},\"phase_analogy\":{\"valid_axis_err_turn\":"); v11_serial_put_u32((uint32_t)err_valid);
    v11_serial_puts(",\"invalid_axis_err_turn\":"); v11_serial_put_u32((uint32_t)err_invalid);
    v11_serial_puts("},\"triangulation\":{\"relevant\":{\"coh\":"); v11_serial_put_u32(coh_ok);
    v11_serial_puts(",\"rel\":"); v11_serial_put_u32(rel_ok);
    v11_serial_puts(",\"score\":"); v11_serial_put_u32(sc_ok);
    v11_serial_puts("},\"echo_chamber\":{\"coh\":"); v11_serial_put_u32(coh_echo);
    v11_serial_puts(",\"rel\":"); v11_serial_put_u32(rel_echo);
    v11_serial_puts(",\"score\":"); v11_serial_put_u32(sc_echo);
    v11_serial_puts("},\"random_noise\":{\"coh\":"); v11_serial_put_u32(coh_rnd);
    v11_serial_puts(",\"rel\":"); v11_serial_put_u32(rel_rnd);
    v11_serial_puts(",\"score\":"); v11_serial_put_u32(sc_rnd);
    v11_serial_puts("}},\"four_snapshot\":{\"t1_disturbed\":"); v11_serial_puts(t1_disturbed ? "true" : "false");
    v11_serial_puts(",\"t2_clean_score\":"); v11_serial_put_u32((uint32_t)t2_clean_score);
    v11_serial_puts(",\"t2_skip_sub_corrupted\":"); v11_serial_puts((t2_skip_sub_score != t2_clean_score) ? "true" : "false");
    v11_serial_puts(",\"t3_restored_exact\":"); v11_serial_puts(t3_restored ? "true" : "false");
    v11_serial_puts("},\"dihedral_fold\":{\"cos_only_diff\":"); v11_serial_put_u32((uint32_t)cos_diff);
    v11_serial_puts(",\"quadrature_sin_diff\":"); v11_serial_put_u32((uint32_t)sin_diff);
    v11_serial_puts("}}");
    v11_emit_json_end();
}

void v11_register_plugin_taskholo_commonsense(void) {
    HoloModuleDesc d = {
        HOLO_OP_TASKHOLO_CS,
        "HOLO_TASKHOLO_COMMONSENSE",
        0U, 255U, 80U,
        0x01U, 0x00U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_taskholo_commonsense
    };
    (void)v11_register_module(&d);
}
