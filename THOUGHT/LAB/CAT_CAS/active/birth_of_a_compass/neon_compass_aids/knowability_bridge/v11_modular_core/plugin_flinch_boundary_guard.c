/*
 * plugin_flinch_boundary_guard.c - Super-Hardened V15.1 Plugin: OP 55 (HOLO_FLINCH_BOUNDARY_GUARD)
 *
 * 100% ZERO-HARDCODE Blind Cybernetic Flinch + Live OP 44 Mid-Pipeline Rollback +
 * Compass Descent.lean 2-Cycle Escape Engine (COMPASS-20261215121336):
 *   - Strict "F551" header + exact length validation (ZERO hardcoded slopes/phasors/matrices!).
 *   - Mode 0 (Full Blind Spectral/Phase Guard + Live OP 44 Bus Alert):
 *       1. Blind Phase-Curvature Detector on host-supplied theta_sig[64], theta_ctrl[64], thresh.
 *       2. Blind Exact-Norm (3,4,5) Anti-Crystallization on host-supplied R (divisible by 5!) and
 *          32 phasors (x,y) validated x^2+y^2==R^2 & divisible by 5 -> exact 0 norm drift!
 *       3. Blind Exact-Integer Flinch Trigger on 16 host-supplied 2x2 matrices {a,b,c,d} + deltas:
 *          Uses exact 64-bit comparison (G == 0 || F >= tau * G, ZERO G>>8 truncation bug!),
 *          ALWAYS uncomputes committed deltas on BOTH trigger & non-trigger paths!
 *          When running inside OP 44 (v11_get_in_pipeline()), publishes live FLINCH_ALERT
 *          onto RAM bus slots 0, 6, 7 so OP 44 dynamically branches to a safe repair node!
 *   - Mode 1 (Compass Descent.lean 2-Cycle Trap & Escape Head-to-Head):
 *       Evaluates host-supplied symmetric-score search walks (ordinary vs swapped panels) across:
 *         Policy 0: Strict Greedy Memoryless (traps in 2-cycles -> emits FLINCH_ALERT 0xF11C0002!)
 *         Policy 1: Simple Return-Ban (forbids immediate B -> A return)
 *         Policy 2: Compass Accept-Worse + Retain Incumbent (bounded worse-step escape preserving
 *                   best incumbent on dirty RAM!)
 */

#include "holo_v11_abi.h"

#define P55_MAGIC        0x31353546U /* "F551" */
#define P55_LEN          64U
#define P55_OSC          32U
#define P55_TICKS        16U
#define P55_ALERT_EP     0xF11C0001U
#define P55_ALERT_2CYCLE 0xF11C0002U
#define P55_ALERT_CLEAR  0x00000000U
#define P55_MAX_GAMES    32U
#define P55_MAX_NODES    16U

static inline uint32_t p55_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline int16_t p55_i16(const uint8_t *p) {
    return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static inline uint32_t p55_mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352DU;
    x ^= x >> 15; x *= 0x846CA68BU;
    x ^= x >> 16; return x;
}
static inline int32_t p55_wrap12(int32_t x) {
    return ((x + 2048) & 4095) - 2048;
}
static inline uint32_t p55_isqrt32(uint32_t n) {
    uint32_t r = 0U, bit = 1U << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0U) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else              { r >>= 1; }
        bit >>= 2;
    }
    return r;
}

static void p55_emit_reject(
    const char *reason, const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":55,\"op_name\":\"HOLO_FLINCH_BOUNDARY_GUARD\",\"mb_magic_ok\":");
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

/* Mode 1: Compass Descent.lean 2-Cycle Trap & Escape Head-to-Head on dirty RAM tape[0..31]!
   Payload after 16B header: n_games(4), max_steps(4), worse_budget(4), pad(4)
   Followed by n_games blocks of:
     start_node(1), target_node(1), n_nodes(1, <=16), pad(1),
     score[16] (16 * i16 = 32B, lower is better; target has lowest score 0, local trap has 2-cycle!),
     nbr[16][4] (64B, 4 directed/symmetric neighbor IDs per node)
   Total per game = 100 bytes! */
static void p55_run_compass_escape(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len, uint32_t mode_flags,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len < 32U) {
        p55_emit_reject("short_compass_hdr", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    uint32_t n_games = p55_u32(pay + 16U);
    uint32_t max_st  = p55_u32(pay + 20U);
    uint32_t w_budg  = p55_u32(pay + 24U);
    if (n_games == 0U || n_games > P55_MAX_GAMES || max_st == 0U || max_st > 64U ||
        pay_len != 32U + n_games * 100U) {
        p55_emit_reject("bad_compass_len", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    uint32_t greedy_solved = 0U, greedy_2cycles = 0U;
    uint32_t banret_solved = 0U, banret_steps   = 0U;
    uint32_t accw_solved   = 0U, accw_steps     = 0U, accw_incumbent_saved = 0U;

    uint32_t off = 32U;
    for (uint32_t g = 0U; g < n_games; g++) {
        uint8_t start  = pay[off + 0U];
        uint8_t target = pay[off + 1U];
        uint8_t nn     = pay[off + 2U];
        if (nn < 4U || nn > P55_MAX_NODES || start >= nn || target >= nn) {
            p55_emit_reject("bad_compass_graph", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
        int16_t score[P55_MAX_NODES];
        uint8_t nbr[P55_MAX_NODES][4];
        for (uint32_t i = 0U; i < P55_MAX_NODES; i++) score[i] = p55_i16(pay + off + 4U + 2U * i);
        for (uint32_t i = 0U; i < P55_MAX_NODES; i++)
            for (uint32_t j = 0U; j < 4U; j++) nbr[i][j] = pay[off + 36U + i * 4U + j] % nn;
        off += 100U;

        /* Borrow tape[0..2] catalytically for live search state & incumbent retention */
        uint32_t b0 = tape[0], b1 = tape[1], b2 = tape[2];

        /* Policy 0: Strict Greedy Memoryless (symmetric-score best-neighbor pick -> Descent.lean 2-cycle!) */
        uint8_t cur = start, prev = 255U, prev2 = 255U;
        uint32_t hit_2cyc = 0U;
        for (uint32_t s = 0U; s < max_st && cur != target; s++) {
            uint8_t best_n = nbr[cur][0];
            int16_t best_s = score[best_n];
            for (uint32_t j = 1U; j < 4U; j++) {
                uint8_t cand = nbr[cur][j];
                if (score[cand] < best_s) { best_s = score[cand]; best_n = cand; }
            }
            tape[0] ^= (uint32_t)best_n;
            prev2 = prev; prev = cur; cur = (uint8_t)(tape[0]^b0);
            tape[0] ^= (uint32_t)best_n;
            if (cur == prev2) { hit_2cyc = 1U; break; }
        }
        if (cur == target) greedy_solved++;
        if (hit_2cyc)      greedy_2cycles++;

        /* Policy 1: Ban Immediate Return (reject cand == prev, pick lowest score among remaining) */
        cur = start; prev = 255U;
        uint32_t st1 = 0U;
        for (uint32_t s = 0U; s < max_st && cur != target; s++) {
            uint8_t best_n = 255U;
            int16_t best_s = 32767;
            for (uint32_t j = 0U; j < 4U; j++) {
                uint8_t cand = nbr[cur][j];
                if (cand == prev) continue;
                if (score[cand] < best_s) { best_s = score[cand]; best_n = cand; }
            }
            if (best_n == 255U) break;
            tape[1] ^= (uint32_t)best_n;
            prev = cur; cur = (uint8_t)(tape[1]^b1); st1++;
            tape[1] ^= (uint32_t)best_n;
        }
        if (cur == target) { banret_solved++; banret_steps += st1; }

        /* Policy 2: Compass Accept-Worse + Retain Incumbent on dirty RAM!
           Tracks visit counts + keeps best incumbent (best_node, best_score) on tape[2].
           If best strictly-improving move revisits a seen node (cycle/trap), accepts the least-visited
           uphill bridge move within worse_budget while retaining the incumbent safely! */
        cur = start; prev = 255U;
        uint8_t best_inc = start;
        int16_t best_inc_sc = score[start];
        uint8_t vis[P55_MAX_NODES];
        for (uint32_t i = 0U; i < P55_MAX_NODES; i++) vis[i] = 0U;
        vis[cur] = 1U;
        uint32_t w_used = 0U, st2 = 0U;
        uint32_t inc_tag = ((uint32_t)best_inc << 16) | (uint32_t)(uint16_t)best_inc_sc;
        tape[2] ^= inc_tag;
        for (uint32_t s = 0U; s < max_st; s++) {
            uint32_t saved=tape[2]^b2;
            best_inc=(uint8_t)(saved>>16);
            best_inc_sc=(int16_t)saved;
            if (best_inc == target) break;
            /* Find best unvisited improving move, and also best unvisited uphill escape move */
            uint8_t imp_n = 255U; int16_t imp_s = score[cur];
            uint8_t esc_n = 255U; int16_t esc_s = 32767; uint8_t esc_v = 255U;
            for (uint32_t j = 0U; j < 4U; j++) {
                uint8_t cand = nbr[cur][j];
                if (cand == prev) continue;
                if (vis[cand] == 0U && score[cand] < imp_s) { imp_s = score[cand]; imp_n = cand; }
                if (vis[cand] < esc_v || (vis[cand] == esc_v && score[cand] < esc_s)) {
                    esc_v = vis[cand]; esc_s = score[cand]; esc_n = cand;
                }
            }
            uint8_t nxt = 255U;
            if (imp_n != 255U) {
                nxt = imp_n;
            } else if (esc_n != 255U && w_used < w_budg) {
                nxt = esc_n;
                w_used++;
            } else {
                break;
            }
            prev = cur; cur = nxt; st2++;
            if (vis[cur] < 250U) vis[cur]++;
            if (score[cur] < best_inc_sc) {
                tape[2] ^= inc_tag;
                best_inc = cur; best_inc_sc = score[cur];
                inc_tag = ((uint32_t)best_inc << 16) | (uint32_t)(uint16_t)best_inc_sc;
                tape[2] ^= inc_tag;
            }
        }
        best_inc=(uint8_t)((tape[2]^b2)>>16);
        if (best_inc < nn && score[best_inc] < score[cur]) accw_incumbent_saved++;
        tape[2] ^= inc_tag;
        if (best_inc == target) { accw_solved++; accw_steps += st2; }
    }

    /* Publish live FLINCH_ALERT onto RAM bus when inside OP 44 and greedy trapped in 2-cycles! */
    if (v11_get_in_pipeline()) {
        v11_bus_write(tape, 0U, HOLO_V11_BUS_MAGIC);
        if ((mode_flags & 1U) != 0U && greedy_2cycles > 0U) {
            v11_bus_write(tape, 6U, P55_ALERT_2CYCLE);
            v11_bus_write(tape, 7U, greedy_2cycles);
        } else {
            v11_bus_write(tape, 6U, P55_ALERT_CLEAR);
            v11_bus_write(tape, 7U, accw_solved);
        }
    }

    uint32_t svec[7] = { n_games, greedy_solved, greedy_2cycles, banret_solved, accw_solved, accw_incumbent_saved, mode_flags };
    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)svec, sizeof(svec), sem_sha);

    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[55] += 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[55] -= 1U;

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":55,\"op_name\":\"HOLO_FLINCH_BOUNDARY_GUARD\",\"mode\":\"compass_2cycle_escape\",\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"diagnostic_tape_change_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"compass_escape\":{\"n_games\":"); v11_serial_put_u32(n_games);
    v11_serial_puts(",\"greedy_solved\":"); v11_serial_put_u32(greedy_solved);
    v11_serial_puts(",\"greedy_2cycles\":"); v11_serial_put_u32(greedy_2cycles);
    v11_serial_puts(",\"ban_return_solved\":"); v11_serial_put_u32(banret_solved);
    v11_serial_puts(",\"ban_return_steps\":"); v11_serial_put_u32(banret_steps);
    v11_serial_puts(",\"accept_worse_incumbent_solved\":"); v11_serial_put_u32(accw_solved);
    v11_serial_puts(",\"accept_worse_steps\":"); v11_serial_put_u32(accw_steps);
    v11_serial_puts(",\"incumbent_preserved_count\":"); v11_serial_put_u32(accw_incumbent_saved);
    v11_serial_puts("}}");
    v11_emit_json_end();
    v11_leaf_complete();
}

/* One program per boot. Only a successful mode-0 rollback authorizes
 * a single recovery in that program. Keep the commitment, never the data.
 * The actual alert and prefix length must still arrive on the routing bus. */
static uint8_t p55_rollback_sha[32];
static int p55_recovery_pending;

static void run_op_flinch_boundary_guard(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    /* Strict V15.1 header (16B): magic("F551"), mode(0=full_blind_guard, 1=compass_escape), seed, flags */
    if (!pay || pay_len < 16U || p55_u32(pay + 0U) != P55_MAGIC) {
        p55_emit_reject("bad_op55_magic_or_hdr", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    uint32_t mode  = p55_u32(pay + 4U);
    uint32_t seed  = p55_u32(pay + 8U);
    uint32_t flags = p55_u32(pay + 12U);
    int pending = p55_recovery_pending;
    p55_recovery_pending = 0;
    if (mode == 1U) {
        p55_run_compass_escape(tape, kill_tape, pay, pay_len, flags, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    /* Recovery reads only the committed prefix preceding the alert tick.
     * It has no standalone meaning and never consumes the failed delta. */
    if (mode == 2U) {
        uint32_t n = v11_bus_read(tape, 7U);
        if (!pending || !v11_get_in_pipeline() || pay_len != 80U || seed || flags ||
            v11_bus_read(tape, 0U) != HOLO_V11_BUS_MAGIC ||
            v11_bus_read(tape, 6U) != P55_ALERT_EP || n >= P55_TICKS) {
            p55_emit_reject("missing_recovery_context", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
        uint32_t prefix[P55_TICKS];
        uint8_t digest[32], after[32];
        for (uint32_t i=0; i<n; ++i) {
            uint32_t before=tape[128U+i], delta=p55_u32(pay+16U+4U*i);
            tape[128U+i]+=delta;
            prefix[i]=tape[128U+i]-before;
            tape[128U+i]-=delta;
        }
        v11_sha256_bytes((const uint8_t *)prefix, 4U*n, digest);
        if (!v11_sha_eq(digest, p55_rollback_sha)) {
            p55_emit_reject("recovery_prefix_mismatch", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
        v11_sha256_bytes((const uint8_t *)tape, HOLO_V11_WORK_BYTES, after);
        int exact=v11_sha_eq(sha_before, after);
        v11_emit_json_begin();
        v11_serial_puts("{\"opcode\":55,\"mode\":\"recover_prefix\",\"prefix_length\":"); v11_serial_put_u32(n);
        v11_serial_puts(",\"prefix_sha256\":\""); v11_serial_put_sha(digest);
        v11_serial_puts("\",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
        v11_serial_puts("\",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
        v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(after);
        v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(exact ? "true" : "false");
        v11_serial_puts(",\"prefix\":[");
        for (uint32_t i=0; i<n; ++i) {
            if (i) v11_serial_putc(',');
            v11_serial_put_u32(prefix[i]);
        }
        v11_serial_puts("]}");
        v11_emit_json_end();
        if (exact) v11_leaf_complete();
        return;
    }
    if (mode != 0U) {
        p55_emit_reject("unknown_op55_mode", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    /* Mode 0 exact blind payload layout (ZERO hardcoded trajectories!):
         [0..15]:    header (16B)
         [16..19]:   curv_thresh (u32)
         [20..23]:   radius_R (u32, must be multiple of 5, 5..10000!)
         [24..27]:   rho_thresh_q12 (u32, <= 4096)
         [28..31]:   flinch_tau (u32, exact integer ratio threshold F >= tau * G!)
         [32..159]:  theta_sig[64]  i16 (128B)
         [160..287]: theta_ctrl[64] i16 (128B)
         [288..415]: phasors[32][2] i16 (128B, validated multiple of 5 & x^2+y^2==R^2!)
         [416..543]: mat[16][4]     i16 (128B, 16 blind 2x2 matrices {a,b,c,d})
         [544..607]: deltas[16]     u32 (64B,  16 blind dirty-RAM mutation deltas)
       Total exact length = 608 bytes! */
    if (pay_len != 608U) {
        p55_emit_reject("bad_op55_mode0_len", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    uint32_t curv_th = p55_u32(pay + 16U);
    uint32_t rad_R   = p55_u32(pay + 20U);
    uint32_t rho_th  = p55_u32(pay + 24U);
    uint32_t tau     = p55_u32(pay + 28U);
    if (rad_R < 5U || rad_R > 10000U || (rad_R % 5U) != 0U || rho_th > 4096U || tau == 0U || tau > 65535U) {
        p55_emit_reject("invalid_op55_params", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    int32_t ph_sig[P55_LEN], ph_ctrl[P55_LEN];
    for (uint32_t i = 0U; i < P55_LEN; i++) {
        ph_sig[i]  = (int32_t)p55_i16(pay + 32U  + 2U * i) & 4095;
        ph_ctrl[i] = (int32_t)p55_i16(pay + 160U + 2U * i) & 4095;
    }
    int32_t ox[P55_OSC], oy[P55_OSC];
    int64_t R2 = (int64_t)rad_R * (int64_t)rad_R;
    for (uint32_t j = 0U; j < P55_OSC; j++) {
        ox[j] = (int32_t)p55_i16(pay + 288U + 4U * j);
        oy[j] = (int32_t)p55_i16(pay + 288U + 4U * j + 2U);
        if ((ox[j] % 5) != 0 || (oy[j] % 5) != 0 || ((int64_t)ox[j] * ox[j] + (int64_t)oy[j] * oy[j]) != R2) {
            p55_emit_reject("phasor_norm_or_mod5_violation", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
            return;
        }
    }

    /* 1. Blind Phase-Curvature Detector on tape[0..63] */
    uint32_t base_ph[P55_LEN];
    for (uint32_t i = 0U; i < P55_LEN; i++) { base_ph[i] = tape[i]; tape[i] += (uint32_t)ph_sig[i]; }
    uint32_t n_bnd_sig = 0U, bnd_idx[8] = { 0U };
    for (uint32_t i = 2U; i < P55_LEN; i++) {
        int32_t th0 = (int32_t)(tape[i - 2U] - base_ph[i - 2U]);
        int32_t th1 = (int32_t)(tape[i - 1U] - base_ph[i - 1U]);
        int32_t th2 = (int32_t)(tape[i]      - base_ph[i]);
        int32_t d2  = p55_wrap12(p55_wrap12(th2 - th1) - p55_wrap12(th1 - th0));
        uint32_t ad2 = (uint32_t)(d2 < 0 ? -d2 : d2);
        if (ad2 >= curv_th) { if (n_bnd_sig < 8U) bnd_idx[n_bnd_sig] = i; n_bnd_sig++; }
    }
    for (int32_t i = (int32_t)P55_LEN - 1; i >= 0; i--) tape[(uint32_t)i] -= (uint32_t)ph_sig[(uint32_t)i];

    for (uint32_t i = 0U; i < P55_LEN; i++) tape[i] += (uint32_t)ph_ctrl[i];
    uint32_t n_bnd_ctrl = 0U;
    for (uint32_t i = 2U; i < P55_LEN; i++) {
        int32_t th0 = (int32_t)(tape[i - 2U] - base_ph[i - 2U]);
        int32_t th1 = (int32_t)(tape[i - 1U] - base_ph[i - 1U]);
        int32_t th2 = (int32_t)(tape[i]      - base_ph[i]);
        int32_t d2  = p55_wrap12(p55_wrap12(th2 - th1) - p55_wrap12(th1 - th0));
        if ((uint32_t)(d2 < 0 ? -d2 : d2) >= curv_th) n_bnd_ctrl++;
    }
    for (int32_t i = (int32_t)P55_LEN - 1; i >= 0; i--) tape[(uint32_t)i] -= (uint32_t)ph_ctrl[(uint32_t)i];

    /* 2. Blind Exact-Norm (3,4,5) Pythagorean Guard on tape[64..127] */
    uint32_t base_osc[P55_OSC * 2U];
    for (uint32_t j = 0U; j < P55_OSC; j++) {
        base_osc[2U * j]      = tape[64U + 2U * j];
        base_osc[2U * j + 1U] = tape[64U + 2U * j + 1U];
        tape[64U + 2U * j]      += (uint32_t)ox[j];
        tape[64U + 2U * j + 1U] += (uint32_t)oy[j];
    }
    int64_t sx0 = 0, sy0 = 0;
    for (uint32_t j = 0U; j < P55_OSC; j++) {
        sx0 += (int64_t)(int32_t)(tape[64U + 2U * j]      - base_osc[2U * j]);
        sy0 += (int64_t)(int32_t)(tape[64U + 2U * j + 1U] - base_osc[2U * j + 1U]);
    }
    uint64_t mag0_sq = (uint64_t)(sx0 * sx0 + sy0 * sy0);
    uint64_t full_nr = (uint64_t)P55_OSC * (uint64_t)rad_R;
    /* Exact threshold test: (sx^2 + sy^2) * 4096^2 > (rho_th * N * R)^2 */
    uint64_t rhs_t = ((uint64_t)rho_th * full_nr) >> 12;
    uint32_t anti_cryst_fired = (mag0_sq > rhs_t * rhs_t) ? 1U : 0U;
    uint32_t mag0_sh = p55_isqrt32((uint32_t)(mag0_sq >> 10));
    uint32_t r_before_q12 = (uint32_t)((mag0_sh * 128U) / ((uint32_t)full_nr >> 10 ? ((uint32_t)full_nr >> 10) : 1U));
    uint32_t max_norm_drift = 0U;
    int32_t  delta_x[P55_OSC], delta_y[P55_OSC];
    for (uint32_t j = 0U; j < P55_OSC; j++) { delta_x[j] = 0; delta_y[j] = 0; }
    if (anti_cryst_fired) {
        for (uint32_t j = 0U; j < P55_OSC; j++) {
            uint32_t h = p55_mix32(seed ^ (j * 0x9E3779B9U)) & 3U;
            int32_t x = (int32_t)(tape[64U + 2U * j]      - base_osc[2U * j]);
            int32_t y = (int32_t)(tape[64U + 2U * j + 1U] - base_osc[2U * j + 1U]);
            int32_t nx = x, ny = y;
            if (h == 1U)      { nx = (3 * x - 4 * y) / 5; ny = (4 * x + 3 * y) / 5; }
            else if (h == 2U) { nx = (3 * x + 4 * y) / 5; ny = (-4 * x + 3 * y) / 5; }
            else if (h == 3U) { nx = (-3 * x - 4 * y) / 5; ny = (4 * x - 3 * y) / 5; }
            delta_x[j] = nx - x; delta_y[j] = ny - y;
            tape[64U + 2U * j]      += (uint32_t)delta_x[j];
            tape[64U + 2U * j + 1U] += (uint32_t)delta_y[j];
            int64_t n1 = (int64_t)nx * nx + (int64_t)ny * ny;
            uint32_t dr = (uint32_t)((n1 >= R2) ? (n1 - R2) : (R2 - n1));
            if (dr > max_norm_drift) max_norm_drift = dr;
        }
    }
    int64_t sx1 = 0, sy1 = 0;
    for (uint32_t j = 0U; j < P55_OSC; j++) {
        sx1 += (int64_t)(int32_t)(tape[64U + 2U * j]      - base_osc[2U * j]);
        sy1 += (int64_t)(int32_t)(tape[64U + 2U * j + 1U] - base_osc[2U * j + 1U]);
    }
    uint32_t mag1_sh = p55_isqrt32((uint32_t)((uint64_t)(sx1 * sx1 + sy1 * sy1) >> 10));
    uint32_t r_after_q12 = (uint32_t)((mag1_sh * 128U) / ((uint32_t)full_nr >> 10 ? ((uint32_t)full_nr >> 10) : 1U));
    for (int32_t j = (int32_t)P55_OSC - 1; j >= 0; j--) {
        tape[64U + 2U * (uint32_t)j + 1U] -= (uint32_t)(oy[j] + delta_y[j]);
        tape[64U + 2U * (uint32_t)j]      -= (uint32_t)(ox[j] + delta_x[j]);
    }

    /* 3. Blind Exact-Integer Cybernetic Flinch Rollback Reflex on tape[128..159] (ZERO >>8 truncation!) */
    uint8_t sha_pre_flinch[32], sha_post_flinch[32];
    v11_sha256_bytes((const uint8_t *)(HOLO_V11_TAPE_ADDR + 128U * 4U), 32U * 4U, sha_pre_flinch);
    uint32_t applied_deltas[P55_TICKS];
    uint32_t flinch_triggered = 0U, flinch_tick = 99U, steps_committed = 0U;
    for (uint32_t t = 0U; t < P55_TICKS; t++) {
        int32_t a = (int32_t)p55_i16(pay + 416U + 8U * t + 0U);
        int32_t b = (int32_t)p55_i16(pay + 416U + 8U * t + 2U);
        int32_t c = (int32_t)p55_i16(pay + 416U + 8U * t + 4U);
        int32_t d = (int32_t)p55_i16(pay + 416U + 8U * t + 6U);
        uint32_t step_delta = p55_u32(pay + 544U + 4U * t);
        /* Evaluate the recovered 2x2 matrix, not the host-side copy. */
        uint32_t packed[2] = {(uint16_t)a | ((uint32_t)(uint16_t)b << 16),
                              (uint16_t)c | ((uint32_t)(uint16_t)d << 16)};
        for (unsigned j=0; j<2; ++j) {
            uint32_t idx=144U+2U*(t%8U)+j, orig=tape[idx], value=packed[j];
            tape[idx]^=value;
            packed[j]=tape[idx]^orig;
            tape[idx]^=value;
        }
        a=(int16_t)packed[0]; b=(int16_t)(packed[0]>>16);
        c=(int16_t)packed[1]; d=(int16_t)(packed[1]>>16);
        int64_t D = (int64_t)(a - d) * (a - d) + 4LL * (int64_t)b * (int64_t)c;
        uint64_t G = (D < 0) ? (uint64_t)(-D) : (uint64_t)D;
        uint64_t F = (uint64_t)((int64_t)a * a + (int64_t)b * b + (int64_t)c * c + (int64_t)d * d);
        if (!flinch_triggered) {
            tape[128U + t] += step_delta;
            applied_deltas[t] = step_delta;
            steps_committed = t + 1U;
            /* Exact integer trigger: G == 0 OR F >= tau * G (ZERO truncation for G in [1..255]!) */
            int trig = (G == 0ULL) || (tau <= 65535U && F >= (uint64_t)tau * G);
            if (trig) {
                flinch_triggered = 1U;
                flinch_tick = t;
                for (uint32_t r = steps_committed; r-- > 0U;) {
                    tape[128U + r] -= applied_deltas[r];
                    applied_deltas[r] = 0U;
                }
                steps_committed = 0U;
            }
        }
    }
    /* Always uncompute remaining speculative deltas if no flinch fired! */
    for (uint32_t r = steps_committed; r-- > 0U;) {
        tape[128U + r] -= applied_deltas[r];
    }
    v11_sha256_bytes((const uint8_t *)(HOLO_V11_TAPE_ADDR + 128U * 4U), 32U * 4U, sha_post_flinch);
    int flinch_rollback_exact = v11_sha_eq(sha_pre_flinch, sha_post_flinch);

    /* Publish live FLINCH_ALERT onto RAM bus when inside OP 44 so OP 44 dynamically reroutes! */
    if (v11_get_in_pipeline()) {
        v11_bus_write(tape, 0U, HOLO_V11_BUS_MAGIC);
        v11_bus_write(tape, 6U, flinch_triggered ? P55_ALERT_EP : P55_ALERT_CLEAR);
        v11_bus_write(tape, 7U, flinch_tick);
        if (flinch_triggered && flinch_rollback_exact) {
            v11_sha256_bytes(pay + 544U, 4U * flinch_tick, p55_rollback_sha);
            p55_recovery_pending = 1;
        }
    }

    uint32_t svec[8] = { n_bnd_sig, n_bnd_ctrl, anti_cryst_fired, max_norm_drift, r_after_q12, flinch_triggered, flinch_tick, (uint32_t)flinch_rollback_exact };
    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)svec, sizeof(svec), sem_sha);

    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[55] += 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[55] -= 1U;

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":55,\"op_name\":\"HOLO_FLINCH_BOUNDARY_GUARD\",\"hardened_v151\":true,\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"dirty_cells_used\":160,\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"diagnostic_tape_change_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"boundary_detector\":{\"n_detected\":"); v11_serial_put_u32(n_bnd_sig);
    v11_serial_puts(",\"indices\":[");
    for (uint32_t i = 0U; i < n_bnd_sig && i < 8U; i++) { if (i) v11_serial_putc(','); v11_serial_put_u32(bnd_idx[i]); }
    v11_serial_puts("],\"smooth_ctrl_fp\":"); v11_serial_put_u32(n_bnd_ctrl);
    v11_serial_puts("},\"anti_crystallization\":{\"fired\":"); v11_serial_puts(anti_cryst_fired ? "true" : "false");
    v11_serial_puts(",\"r_before_q12\":"); v11_serial_put_u32(r_before_q12);
    v11_serial_puts(",\"r_after_q12\":"); v11_serial_put_u32(r_after_q12);
    v11_serial_puts(",\"max_norm_drift\":"); v11_serial_put_u32(max_norm_drift);
    v11_serial_puts("},\"cybernetic_flinch\":{\"triggered\":"); v11_serial_puts(flinch_triggered ? "true" : "false");
    v11_serial_puts(",\"flinch_tick\":"); v11_serial_put_u32(flinch_tick);
    v11_serial_puts(",\"rollback_sha_exact\":"); v11_serial_puts(flinch_rollback_exact ? "true" : "false");
    v11_serial_puts(",\"bus_alert_emitted\":"); v11_serial_puts((v11_get_in_pipeline() && flinch_triggered) ? "true" : "false");
    v11_serial_puts("}}");
    v11_emit_json_end();
    if (flinch_rollback_exact && restored) v11_leaf_complete();
}

void v11_register_plugin_flinch_boundary_guard(void) {
    HoloModuleDesc d = {
        HOLO_OP_FLINCH_GUARD,
        "HOLO_FLINCH_BOUNDARY_GUARD",
        0U, 255U, 160U,
        0xC1U, 0xC1U, /* Authorized to publish bus[0] MAGIC + bus[6..7] FLINCH_ALERT into OP 44! */
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_flinch_boundary_guard
    };
    (void)v11_register_module(&d);
}
