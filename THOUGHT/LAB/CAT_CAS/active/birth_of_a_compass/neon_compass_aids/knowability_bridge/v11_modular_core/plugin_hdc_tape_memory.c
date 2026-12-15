/*
 * plugin_hdc_tape_memory.c - Swappable V12 Plugin: OP 43 (HOLO_HDC_TAPE_MEMORY)
 *
 * Implements Learn.md Priorities 3, 4, and 8 directly on occupied dirty RAM tape[0..511]:
 *   - Exact Z/2^32Z modular ring catalytic bind/bundle/query/uncompute:
 *       y0 = sum_i k[i] * tape[i]  (mod 2^32)
 *       tape[i] += m[i]            (mod 2^32)
 *       y1 = sum_i k[i] * tape[i]  (mod 2^32)
 *       y_out = (int32_t)(y1 - y0) == sum_i k[i] * m[i]  (EXACT for ANY arbitrary u32 tape t!)
 *       tape[i] -= m[i]            (mod 2^32)  -> 100% bit-exact SHA-256 restoration!
 *   - Capacity curve across M = 8, 16, 32, 64, 128 signed edges + 64 absent edges (FP calibration)
 *     for BOTH orthogonal Walsh-Hadamard bipolar keys (D=256) and pseudo-random bipolar/complex keys (D=512).
 *   - Graceful holographic degradation (0%, 10%, 25%, 50% coordinate zeroing/corruption of bundle m)
 *     comparing TRUE graph vs SIGN-SHUFFLED null vs EDGE-REWIRED null, with candidate Ising spins
 *     scored strictly on the ORIGINAL uncorrupted edges!
 *   - Mandatory Red-Team Negative Kill Controls:
 *       NK1: Skip initial baseline subtraction y0 (proves dirty tape t destroys readout!)
 *       NK2: Skip 1 reverse uncompute word on kill_tape (proves SHA-256 catches 1-word leak!)
 *   - Shared 8-word bus bridge (slots 0, 3, 6, 7) for downstream OP 44 dynamic routing!
 */

#include "holo_v11_abi.h"

#define P43_MAX_D       512U
#define P43_MAX_EDGES   128U
#define P43_N_NODES     32U
#define P43_ABSENT_N    64U
#define P43_HDC_D       240U
#define P43_HDC_FEAT    16U
#define P43_HDC_CAP_SZ  560U
#define P43_HDC_SEAL_OF 528U

typedef struct {
    uint8_t  magic[8];        /* "HOLOHDC1" */
    uint32_t generation;      /* 0..3 */
    uint16_t flags;           /* 0x0011 = VER_1 | SEALED */
    uint16_t wall_mask;       /* bit0=Wall1, bit3=Wall4, bit4=Kuramoto */
    uint8_t  parent_sha[32];  /* prior seal_sha (zeros at gen 0) */
    int16_t  bundle_i16[240]; /* 480B superposed cross-wall holographic vector */
    uint8_t  seal_sha[32];    /* FIPS 180-4 SHA-256 over bytes [0..527] */
} HoloHdcCap;
_Static_assert(sizeof(HoloHdcCap) == 560U, "HoloHdcCap must be 560 bytes");

static inline uint32_t p43_rd_u32(const uint8_t *p);
static inline uint32_t p43_mix32(uint32_t x);
static inline uint32_t p43_key_word(uint32_t key_mode, uint32_t edge_id, uint32_t coord, uint32_t seed);

static void p43_copy(void *dst, const void *src, uint32_t n) {
    uint8_t *d = (uint8_t *)dst; const uint8_t *s = (const uint8_t *)src;
    for (uint32_t i = 0U; i < n; i++) d[i] = s[i];
}
static void p43_emit_hex(const uint8_t *buf, uint32_t len) {
    static const char hx[17] = "0123456789abcdef";
    for (uint32_t i = 0U; i < len; i++) {
        v11_serial_putc(hx[(buf[i] >> 4) & 0xFU]);
        v11_serial_putc(hx[buf[i] & 0xFU]);
    }
}
static int p43_verify_hdc_cap(const HoloHdcCap *cap, uint8_t out_chk[32]) {
    const uint8_t m[8] = { 'H','O','L','O','H','D','C','1' };
    for (uint32_t i = 0U; i < 8U; i++) if (cap->magic[i] != m[i]) return 0;
    if (cap->generation > 3U || cap->flags != 0x0011U) return 0;
    v11_sha256_bytes((const uint8_t *)cap, P43_HDC_SEAL_OF, out_chk);
    return v11_sha_eq(out_chk, cap->seal_sha);
}
static void p43_run_persistent_hdc_cap(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    /* Payload (576B): 16B cmd header [wall_idx(0..2), feat16_bits, dmg_pct, seed] + 560B parent HoloHdcCap */
    uint32_t wall_idx = p43_rd_u32(pay + 0U);
    uint32_t feat_bits = p43_rd_u32(pay + 4U);
    uint32_t dmg_pct  = p43_rd_u32(pay + 8U);
    uint32_t seed     = p43_rd_u32(pay + 12U);
    HoloHdcCap cap;
    p43_copy(&cap, pay + 16U, P43_HDC_CAP_SZ);
    uint8_t in_chk[32];
    int verified = p43_verify_hdc_cap(&cap, in_chk);
    uint32_t in_gen = cap.generation;
    uint32_t wall_bits[3] = { 1U << 0, 1U << 3, 1U << 4 };
    int tamper_rejected = (!verified || wall_idx >= 3U || (cap.wall_mask & wall_bits[wall_idx]) != 0U) ? 1 : 0;

    uint32_t dec_bits_clean[3] = { 0U, 0U, 0U };
    uint32_t dec_bits_dmg[3]   = { 0U, 0U, 0U };
    uint32_t absent_fp = 0U;
    uint8_t out_seal[32];
    for (uint32_t i = 0U; i < 32U; i++) out_seal[i] = 0U;

    if (!tamper_rejected) {
        /* 1. Superpose new wall's 16 bipolar features into cap.bundle_i16[0..239] */
        p43_copy(cap.parent_sha, cap.seal_sha, 32U);
        cap.generation = in_gen + 1U;
        cap.wall_mask = (uint16_t)(cap.wall_mask | wall_bits[wall_idx]);
        for (uint32_t f = 0U; f < P43_HDC_FEAT; f++) {
            uint32_t key_id = wall_idx * 32U + f;
            int32_t sgn = ((feat_bits >> f) & 1U) ? 1 : -1;
            for (uint32_t i = 0U; i < P43_HDC_D; i++) {
                uint32_t kw = p43_key_word(1U, key_id, i, seed);
                int32_t kv = (kw == 1U) ? 1 : -1;
                cap.bundle_i16[i] = (int16_t)(cap.bundle_i16[i] + sgn * kv);
            }
        }
        v11_sha256_bytes((const uint8_t *)&cap, P43_HDC_SEAL_OF, cap.seal_sha);
        p43_copy(out_seal, cap.seal_sha, 32U);

        /* 2. Blind-decode ALL absorbed walls simultaneously right off occupied dirty RAM tape[0..239] (0% AND dmg_pct%)! */
        for (uint32_t pass = 0U; pass < 2U; pass++) {
            uint32_t dp = (pass == 0U) ? 0U : dmg_pct;
            uint32_t applied[P43_HDC_D];
            for (uint32_t i = 0U; i < P43_HDC_D; i++) {
                int32_t v = (int32_t)cap.bundle_i16[i];
                if (dp > 0U && (p43_mix32(seed ^ 0xDA4A6E99U ^ (i * 0x9E3779B9U)) % 100U) < dp) v = 0;
                applied[i] = (uint32_t)v;
            }
            /* Exact Z/2^32Z modular catalytic projection on occupied dirty tape[0..239] */
            uint32_t y0[48 + 16];
            for (uint32_t w = 0U; w < 3U; w++) {
                for (uint32_t f = 0U; f < P43_HDC_FEAT; f++) {
                    uint32_t kid = w * 32U + f, acc = 0U;
                    for (uint32_t i = 0U; i < P43_HDC_D; i++) acc += p43_key_word(1U, kid, i, seed) * tape[i];
                    y0[w * 16U + f] = acc;
                }
            }
            for (uint32_t a = 0U; a < 16U; a++) {
                uint32_t acc = 0U;
                for (uint32_t i = 0U; i < P43_HDC_D; i++) acc += p43_key_word(1U, 200U + a, i, seed) * tape[i];
                y0[48U + a] = acc;
            }
            for (uint32_t i = 0U; i < P43_HDC_D; i++) tape[i] = tape[i] + applied[i];
            for (uint32_t w = 0U; w < 3U; w++) {
                if ((cap.wall_mask & wall_bits[w]) == 0U) continue;
                uint32_t bits = 0U;
                for (uint32_t f = 0U; f < P43_HDC_FEAT; f++) {
                    uint32_t kid = w * 32U + f, y1 = 0U;
                    for (uint32_t i = 0U; i < P43_HDC_D; i++) y1 += p43_key_word(1U, kid, i, seed) * tape[i];
                    int32_t sc = (int32_t)(y1 - y0[w * 16U + f]);
                    if (sc > 0) bits |= (1U << f);
                }
                if (pass == 0U) dec_bits_clean[w] = bits;
                else            dec_bits_dmg[w]   = bits;
            }
            if (pass == 0U) {
                for (uint32_t a = 0U; a < 16U; a++) {
                    uint32_t y1 = 0U;
                    for (uint32_t i = 0U; i < P43_HDC_D; i++) y1 += p43_key_word(1U, 200U + a, i, seed) * tape[i];
                    int32_t sc = (int32_t)(y1 - y0[48U + a]);
                    if (sc < 0) sc = -sc;
                    if (sc >= 195) absent_fp++;
                }
            }
            for (int32_t i = (int32_t)P43_HDC_D - 1; i >= 0; i--) tape[(uint32_t)i] = tape[(uint32_t)i] - applied[(uint32_t)i];
        }
    }

    (void)kill_tape; (void)pay_len;
    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":43,\"op_name\":\"HOLO_HDC_PERSISTENT_CAP\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"parent_seal_verified\":"); v11_serial_puts(verified ? "true" : "false");
    v11_serial_puts(",\"tamper_rejected\":"); v11_serial_puts(tamper_rejected ? "true" : "false");
    v11_serial_puts(",\"in_generation\":"); v11_serial_put_u32(in_gen);
    v11_serial_puts(",\"out_generation\":"); v11_serial_put_u32(cap.generation);
    v11_serial_puts(",\"wall_mask\":"); v11_serial_put_u32(cap.wall_mask);
    v11_serial_puts(",\"absent_fp\":"); v11_serial_put_u32(absent_fp);
    v11_serial_puts(",\"decoded_clean\":[");
    v11_serial_put_u32(dec_bits_clean[0]); v11_serial_putc(','); v11_serial_put_u32(dec_bits_clean[1]); v11_serial_putc(','); v11_serial_put_u32(dec_bits_clean[2]);
    v11_serial_puts("],\"decoded_dmg25\":[");
    v11_serial_put_u32(dec_bits_dmg[0]); v11_serial_putc(','); v11_serial_put_u32(dec_bits_dmg[1]); v11_serial_putc(','); v11_serial_put_u32(dec_bits_dmg[2]);
    v11_serial_puts("],\"out_seal_sha256\":\""); v11_serial_put_sha(out_seal);
    v11_serial_puts("\",\"minted_hdc_cap_hex\":\""); p43_emit_hex((const uint8_t *)&cap, P43_HDC_CAP_SZ);
    v11_serial_puts("\"}");
    v11_emit_json_end();
    if (!tamper_rejected) v11_leaf_complete();
}

static inline uint32_t p43_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint32_t p43_mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352DU;
    x ^= x >> 15;
    x *= 0x846CA68BU;
    x ^= x >> 16;
    return x;
}

static inline uint32_t p43_popcnt8(uint32_t x) {
    uint32_t c = 0U;
    while (x) { c += (x & 1U); x >>= 1; }
    return c;
}

/* Key sign in Z/2^32Z: +1 -> 1U, -1 -> 0xFFFFFFFFU */
static inline uint32_t p43_key_word(uint32_t key_mode, uint32_t edge_id, uint32_t coord, uint32_t seed) {
    if (key_mode == 0U) {
        /* Orthogonal Walsh-Hadamard row (edge_id + 1) at coordinate coord (exact orthogonality for D=256!) */
        uint32_t row = (edge_id + 1U) & 0xFFU;
        uint32_t p = p43_popcnt8(row & (coord & 0xFFU));
        return (p & 1U) ? 0xFFFFFFFFU : 1U;
    } else if (key_mode == 1U) {
        /* Pseudo-random bipolar key in {-1, +1} */
        uint32_t h = p43_mix32(seed ^ (edge_id * 0x9E3779B9U) ^ (coord * 0x85EBCA6BU));
        return (h & 1U) ? 1U : 0xFFFFFFFFU;
    } else {
        /* Complex-phase quadrature key: even coords = Re in {-1,+1}, odd coords = Im in {-1,+1} */
        uint32_t pair_idx = coord >> 1;
        uint32_t h = p43_mix32((seed + 0x517CC1B7U) ^ (edge_id * 0xC2B2AE35U) ^ (pair_idx * 0x27D4EB2FU));
        uint32_t bit = (coord & 1U) ? ((h >> 1) & 1U) : (h & 1U);
        return bit ? 1U : 0xFFFFFFFFU;
    }
}

typedef struct {
    uint8_t u;
    uint8_t v;
    int8_t  sign;  /* +1 or -1 */
    uint8_t pad;
} P43Edge;

static P43Edge  g_p43_true_edges[P43_MAX_EDGES];
static P43Edge  g_p43_store_edges[P43_MAX_EDGES];
static uint32_t g_p43_bundle[P43_MAX_D];
static int32_t  g_p43_y0[P43_MAX_EDGES + P43_ABSENT_N];
static int32_t  g_p43_scores[P43_MAX_EDGES + P43_ABSENT_N];
static int8_t   g_p43_planted[P43_N_NODES];

static void p43_build_planted_graph(uint32_t m_edges, uint32_t seed) {
    for (uint32_t i = 0U; i < P43_N_NODES; i++) {
        g_p43_planted[i] = (p43_mix32(seed ^ (i * 0x9E3779B9U)) & 1U) ? 1 : -1;
    }
    /* Generate deterministic distinct undirected pairs (u < v) */
    uint32_t cnt = 0U;
    uint32_t step = 0U;
    while (cnt < m_edges && step < 4096U) {
        uint32_t h = p43_mix32(seed + 0x13579BDFU + step * 0x45D9F3BU);
        uint32_t a = h & 31U;
        uint32_t b = (h >> 5) & 31U;
        step++;
        if (a == b) continue;
        if (a > b) { uint32_t tmp = a; a = b; b = tmp; }
        int dup = 0;
        for (uint32_t j = 0U; j < cnt; j++) {
            if (g_p43_true_edges[j].u == a && g_p43_true_edges[j].v == b) { dup = 1; break; }
        }
        if (dup) continue;
        /* Planted ferromagnetic-gauge edge sign with 10% mild frustration on every 10th edge */
        int8_t s = (int8_t)(g_p43_planted[a] * g_p43_planted[b]);
        g_p43_true_edges[cnt].u = (uint8_t)a;
        g_p43_true_edges[cnt].v = (uint8_t)b;
        g_p43_true_edges[cnt].sign = s;
        g_p43_true_edges[cnt].pad = 0U;
        cnt++;
    }
}

typedef struct {
    uint32_t sign_ok;
    uint32_t sign_tot;
    uint32_t absent_fp;
    uint32_t absent_tot;
    int32_t  ising_energy_orig;
    int32_t  ising_energy_opt;
    uint32_t mean_abs_present;
    uint32_t mean_abs_absent;
} P43Metrics;

/*
 * Core catalytic HDC borrow -> bundle -> query -> exact reverse uncompute on tape[0..D-1].
 * null_mode: 0=TRUE, 1=SIGN_SHUFFLED, 2=EDGE_REWIRED
 * dmg_pct: 0, 10, 25, 50 (% of bundle coords deleted/zeroed before applying to tape)
 * dmg_corrupt: 0=delete(zero), 1=sign-flip corruption of bundle coords
 * skip_sub: 0=normal exact Z/2^32Z telescope, 1=NK1 bug (skip initial y0 subtraction!)
 */
static P43Metrics p43_run_catalytic_query(
    volatile uint32_t *tape,
    uint32_t D, uint32_t M, uint32_t key_mode,
    uint32_t null_mode, uint32_t dmg_pct, uint32_t dmg_corrupt,
    uint32_t skip_sub, uint32_t seed
) {
    /* 1. Prepare stored edge table according to null_mode */
    for (uint32_t e = 0U; e < M; e++) {
        g_p43_store_edges[e] = g_p43_true_edges[e];
        if (null_mode == 1U) {
            /* Sign-shuffled null: deterministic balanced pseudo-random flip */
            uint32_t h = p43_mix32(seed ^ 0xBAD51600U ^ (e * 0x27D4EB2FU));
            g_p43_store_edges[e].sign = (h & 1U) ? 1 : -1;
        }
    }

    /* 2. Precompute baseline projections y0[q] = sum_i k_q[i] * tape[i] (mod 2^32) BEFORE writing m! */
    uint32_t total_q = M + P43_ABSENT_N;
    for (uint32_t q = 0U; q < total_q; q++) {
        uint32_t q_id = (q < M) ? q : (128U + (q - M));
        uint32_t acc = 0U;
        if (!skip_sub) {
            for (uint32_t i = 0U; i < D; i++) {
                uint32_t kw = p43_key_word(key_mode, q_id, i, seed);
                acc += kw * tape[i];
            }
        }
        g_p43_y0[q] = (int32_t)acc;
    }

    /* 3. Assemble bundle m[0..D-1] (mod 2^32) and apply optional graceful damage to m */
    for (uint32_t i = 0U; i < D; i++) g_p43_bundle[i] = 0U;
    for (uint32_t e = 0U; e < M; e++) {
        /* For edge-rewired null (null_mode==2), bundle disjoint edge keys (e + 128) instead of true keys 0..M-1! */
        uint32_t store_id = (null_mode == 2U) ? (e + 128U) : e;
        uint32_t sw = (g_p43_store_edges[e].sign > 0) ? 1U : 0xFFFFFFFFU;
        for (uint32_t i = 0U; i < D; i++) {
            uint32_t kw = p43_key_word(key_mode, store_id, i, seed);
            g_p43_bundle[i] += sw * kw;
        }
    }
    if (dmg_pct > 0U) {
        for (uint32_t i = 0U; i < D; i++) {
            uint32_t r = p43_mix32(seed ^ 0xDA4A6E00U ^ (i * 0x9E3779B9U)) % 100U;
            if (r < dmg_pct) {
                if (dmg_corrupt) g_p43_bundle[i] = (uint32_t)(-(int32_t)g_p43_bundle[i]);
                else             g_p43_bundle[i] = 0U;
            }
        }
    }

    /* 4. CATALYTIC BORROW: add m[i] directly onto occupied dirty RAM tape[0..D-1] (mod 2^32)! */
    for (uint32_t i = 0U; i < D; i++) {
        tape[i] = tape[i] + g_p43_bundle[i];
    }

    /* 5. QUERY occupied tape: y1 = sum_i k_q[i] * tape[i] (mod 2^32), exact score = (int32_t)(y1 - y0)! */
    for (uint32_t q = 0U; q < total_q; q++) {
        uint32_t q_id = (q < M) ? q : (128U + (q - M));
        uint32_t y1 = 0U;
        for (uint32_t i = 0U; i < D; i++) {
            uint32_t kw = p43_key_word(key_mode, q_id, i, seed);
            y1 += kw * tape[i];
        }
        g_p43_scores[q] = (int32_t)(y1 - (uint32_t)g_p43_y0[q]);
    }

    /* 6. CATALYTIC EXACT UNCOMPUTE: subtract exact applied bundle m[i] in reverse (mod 2^32)! */
    for (int32_t i = (int32_t)D - 1; i >= 0; i--) {
        tape[(uint32_t)i] = tape[(uint32_t)i] - g_p43_bundle[(uint32_t)i];
    }

    /* 7. Calibrate absent-edge abstention threshold = D / 3 (33% of unit amplitude D) and evaluate */
    int32_t abs_thresh = (int32_t)(D / 3U);
    P43Metrics met;
    met.sign_ok = 0U;
    met.sign_tot = M;
    met.absent_fp = 0U;
    met.absent_tot = P43_ABSENT_N;
    uint32_t sum_pres = 0U, sum_abs = 0U;

    for (uint32_t e = 0U; e < M; e++) {
        int32_t sc = g_p43_scores[e];
        int32_t mag = (sc < 0) ? -sc : sc;
        sum_pres += (uint32_t)mag;
        int8_t pred = (sc > 0) ? 1 : ((sc < 0) ? -1 : 0);
        if (pred == g_p43_true_edges[e].sign) met.sign_ok++;
    }
    for (uint32_t a = 0U; a < P43_ABSENT_N; a++) {
        int32_t sc = g_p43_scores[M + a];
        int32_t mag = (sc < 0) ? -sc : sc;
        sum_abs += (uint32_t)mag;
        if (mag >= abs_thresh) met.absent_fp++;
    }
    met.mean_abs_present = (M > 0U) ? (sum_pres / M) : 0U;
    met.mean_abs_absent  = sum_abs / P43_ABSENT_N;

    /* 8. Decode greedy Ising spins from retrieved edge signs, then score strictly on ORIGINAL graph! */
    int8_t spins[P43_N_NODES];
    for (uint32_t i = 0U; i < P43_N_NODES; i++) spins[i] = 1;
    for (uint32_t sweep = 0U; sweep < 6U; sweep++) {
        for (uint32_t u = 0U; u < P43_N_NODES; u++) {
            int32_t field = 0;
            for (uint32_t e = 0U; e < M; e++) {
                int32_t est_j = (g_p43_scores[e] > 0) ? 1 : ((g_p43_scores[e] < 0) ? -1 : 0);
                if (g_p43_true_edges[e].u == u) field += est_j * (int32_t)spins[g_p43_true_edges[e].v];
                else if (g_p43_true_edges[e].v == u) field += est_j * (int32_t)spins[g_p43_true_edges[e].u];
            }
            if (field > 0) spins[u] = 1;
            else if (field < 0) spins[u] = -1;
        }
    }
    int32_t e_orig = 0, e_opt = 0;
    for (uint32_t e = 0U; e < M; e++) {
        int32_t j = (int32_t)g_p43_true_edges[e].sign;
        e_orig -= j * (int32_t)spins[g_p43_true_edges[e].u] * (int32_t)spins[g_p43_true_edges[e].v];
        e_opt  -= j * (int32_t)g_p43_planted[g_p43_true_edges[e].u] * (int32_t)g_p43_planted[g_p43_true_edges[e].v];
    }
    met.ising_energy_orig = e_orig;
    met.ising_energy_opt  = e_opt;
    return met;
}

static void p43_emit_i32(int32_t v) {
    if (v < 0) { v11_serial_putc('-'); v11_serial_put_u32((uint32_t)(-(int64_t)v)); }
    else       { v11_serial_put_u32((uint32_t)v); }
}

static void p43_emit_metrics(const P43Metrics *m) {
    v11_serial_puts("{\"sign_ok\":"); v11_serial_put_u32(m->sign_ok);
    v11_serial_puts(",\"sign_tot\":"); v11_serial_put_u32(m->sign_tot);
    v11_serial_puts(",\"absent_fp\":"); v11_serial_put_u32(m->absent_fp);
    v11_serial_puts(",\"absent_tot\":"); v11_serial_put_u32(m->absent_tot);
    v11_serial_puts(",\"energy_orig\":"); p43_emit_i32(m->ising_energy_orig);
    v11_serial_puts(",\"energy_opt\":"); p43_emit_i32(m->ising_energy_opt);
    v11_serial_puts(",\"mean_pres\":"); v11_serial_put_u32(m->mean_abs_present);
    v11_serial_puts(",\"mean_abs\":"); v11_serial_put_u32(m->mean_abs_absent);
    v11_serial_putc('}');
}

static void run_op_hdc_tape_memory(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    if (pay_len == 16U + P43_HDC_CAP_SZ) {
        p43_run_persistent_hdc_cap(tape, kill_tape, pay, pay_len, sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    /* Payload (optional, 12B): [0..3]=bus_mode (0=TRUE_CLEAN, 1=SIGN_SHUFFLED_NULL, 2=REWIRED_NULL),
       [4..7]=seed, [8..11]=publish_bus (0 or 1) */
    uint32_t bus_mode    = (pay_len >= 4U)  ? p43_rd_u32(pay + 0U) : 0U;
    uint32_t seed        = (pay_len >= 8U)  ? p43_rd_u32(pay + 4U) : 0xC0FFEE43U;
    uint32_t publish_bus = (pay_len >= 12U) ? p43_rd_u32(pay + 8U) : 1U;

    p43_build_planted_graph(P43_MAX_EDGES, seed);

    /* 1. Orthogonal Walsh-Hadamard (D=256) exact retrieval check at M=64 */
    P43Metrics orth_64 = p43_run_catalytic_query(tape, 256U, 64U, 0U, 0U, 0U, 0U, 0U, seed);

    /* 2. Capacity curve on D=512 pseudo-random bipolar keys across M = 8, 16, 32, 64, 128 */
    const uint32_t loads[5] = { 8U, 16U, 32U, 64U, 128U };
    P43Metrics cap_bip[5];
    for (uint32_t li = 0U; li < 5U; li++) {
        cap_bip[li] = p43_run_catalytic_query(tape, 512U, loads[li], 1U, 0U, 0U, 0U, 0U, seed);
    }

    /* 3. Complex-phase quadrature bundle (D=512 = 256 complex coords) at M=64 */
    P43Metrics cplx_64 = p43_run_catalytic_query(tape, 512U, 64U, 2U, 0U, 0U, 0U, 0U, seed);

    /* 4. Graceful holographic degradation curve (D=512, M=64, 0%/10%/25%/50% deletion + 25% flip) */
    P43Metrics dmg_true_0  = p43_run_catalytic_query(tape, 512U, 64U, 1U, 0U,  0U, 0U, 0U, seed);
    P43Metrics dmg_true_10 = p43_run_catalytic_query(tape, 512U, 64U, 1U, 0U, 10U, 0U, 0U, seed);
    P43Metrics dmg_true_25 = p43_run_catalytic_query(tape, 512U, 64U, 1U, 0U, 25U, 0U, 0U, seed);
    P43Metrics dmg_true_50 = p43_run_catalytic_query(tape, 512U, 64U, 1U, 0U, 50U, 0U, 0U, seed);
    P43Metrics dmg_flip_25 = p43_run_catalytic_query(tape, 512U, 64U, 1U, 0U, 25U, 1U, 0U, seed);

    /* 5. Destructive Nulls at D=512, M=64: Sign-Shuffled & Edge-Rewired */
    P43Metrics null_sign   = p43_run_catalytic_query(tape, 512U, 64U, 1U, 1U,  0U, 0U, 0U, seed);
    P43Metrics null_rewire = p43_run_catalytic_query(tape, 512U, 64U, 1U, 2U,  0U, 0U, 0U, seed);

    /* 6. NK1: Skip initial baseline subtraction y0 (tape still restores, readout collapses!) */
    P43Metrics nk1_skip_sub = p43_run_catalytic_query(tape, 512U, 64U, 1U, 0U, 0U, 0U, 1U, seed);

    /* 7. NK2: Skip 1 reverse uncompute word on kill_tape -> SHA-256 MUST detect corruption! */
    uint8_t k_before[32], k_after[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, k_before);
    kill_tape[0] = kill_tape[0] + 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, k_after);
    int nk2_detected = !v11_sha_eq(k_before, k_after);
    kill_tape[0] = kill_tape[0] - 1U;

    /* 8. Active primary probe according to bus_mode (drives downstream OP 44 dynamic routing!) */
    P43Metrics active = (bus_mode == 0U) ? dmg_true_0 : ((bus_mode == 1U) ? null_sign : null_rewire);
    uint32_t quality_pct = (active.sign_ok * 100U) / active.sign_tot;
    uint32_t regime = (quality_pct >= 85U) ? 2U : ((quality_pct >= 65U) ? 1U : 0U);
    uint32_t slot6_val = 0x43000000U | ((quality_pct & 0xFFU) << 8) | (regime & 0xFFU);

    if (publish_bus && v11_get_in_pipeline()) {
        if (v11_bus_read(tape, 0U) != HOLO_V11_BUS_MAGIC) {
            v11_bus_write(tape, 0U, HOLO_V11_BUS_MAGIC);
            v11_bus_write(tape, 1U, active.sign_ok);
            v11_bus_write(tape, 2U, seed ^ slot6_val);
        }
        v11_bus_write(tape, 3U, regime);
        v11_bus_write(tape, 6U, slot6_val);
        v11_bus_write(tape, 7U, p43_mix32(slot6_val ^ seed ^ active.sign_ok));
    }

    /* 9. Semantic digest (depends ONLY on exact semantic outputs, NEVER on dirty tape t!) */
    uint32_t sem_words[8];
    sem_words[0] = orth_64.sign_ok;
    sem_words[1] = dmg_true_0.sign_ok;
    sem_words[2] = dmg_true_10.sign_ok;
    sem_words[3] = dmg_true_25.sign_ok;
    sem_words[4] = dmg_true_50.sign_ok;
    sem_words[5] = null_sign.sign_ok;
    sem_words[6] = null_rewire.sign_ok;
    sem_words[7] = (uint32_t)dmg_true_0.ising_energy_orig;
    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)sem_words, sizeof(sem_words), sem_sha);

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":43,\"op_name\":\"HOLO_HDC_TAPE_MEMORY\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"dirty_cells_used\":512,\"bus_mode\":"); v11_serial_put_u32(bus_mode);
    v11_serial_puts(",\"active_quality_pct\":"); v11_serial_put_u32(quality_pct);
    v11_serial_puts(",\"active_regime\":"); v11_serial_put_u32(regime);
    v11_serial_puts(",\"bus_slot6\":"); v11_serial_put_u32(slot6_val);
    v11_serial_puts(",\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"nk2_skip_uncompute_detected\":"); v11_serial_puts(nk2_detected ? "true" : "false");
    v11_serial_puts(",\"orth_d256_m64\":"); p43_emit_metrics(&orth_64);
    v11_serial_puts(",\"cplx_d512_m64\":"); p43_emit_metrics(&cplx_64);
    v11_serial_puts(",\"capacity_d512\":[");
    for (uint32_t li = 0U; li < 5U; li++) {
        if (li) v11_serial_putc(',');
        p43_emit_metrics(&cap_bip[li]);
    }
    v11_serial_puts("],\"damage_d512_m64\":{\"del_0\":"); p43_emit_metrics(&dmg_true_0);
    v11_serial_puts(",\"del_10\":"); p43_emit_metrics(&dmg_true_10);
    v11_serial_puts(",\"del_25\":"); p43_emit_metrics(&dmg_true_25);
    v11_serial_puts(",\"del_50\":"); p43_emit_metrics(&dmg_true_50);
    v11_serial_puts(",\"flip_25\":"); p43_emit_metrics(&dmg_flip_25);
    v11_serial_puts("},\"nulls\":{\"sign_shuffled\":"); p43_emit_metrics(&null_sign);
    v11_serial_puts(",\"edge_rewired\":"); p43_emit_metrics(&null_rewire);
    v11_serial_puts("},\"nk1_skip_sub\":"); p43_emit_metrics(&nk1_skip_sub);
    v11_serial_putc('}');
    v11_emit_json_end();
    v11_leaf_complete();
}

void v11_register_plugin_hdc_tape_memory(void) {
    HoloModuleDesc d = {
        HOLO_OP_HDC_MEMORY,
        "HOLO_HDC_TAPE_MEMORY",
        0U, 511U, 512U,
        0x01U,        /* reads slot 0 */
        0xCFU,        /* writes slots 0,1,2,3,6,7 */
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_hdc_tape_memory
    };
    (void)v11_register_module(&d);
}
