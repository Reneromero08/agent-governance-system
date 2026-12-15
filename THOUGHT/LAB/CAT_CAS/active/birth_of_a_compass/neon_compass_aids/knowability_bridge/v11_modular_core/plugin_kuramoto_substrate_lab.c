/*
 * plugin_kuramoto_substrate_lab.c - Swappable V12 Plugin: OP 45 (HOLO_KURAMOTO_SUBSTRATE_LAB)
 *
 * Implements Learn.md Priorities 1, 6, 10, 12, 13 directly on occupied dirty RAM tape[0..31]:
 *   - Pure 32-bit freestanding fixed-point Kuramoto coupled-oscillator dynamics (ZERO floats,
 *     ZERO SSE/MMX/x87, ZERO 64-bit divisions!). Phase angles use uint16_t [0..65535] = [0..2*pi)
 *     so wraparound modulo 2*pi is exact & automatic!
 *   - Exact Z/2^32Z catalytic borrowing on tape[0..31]: every step updates occupied dirty RAM
 *     tape[i] += dtheta[i] while tracking the net reversible offset so reverse subtraction
 *     restores all 16,384 bytes 100% bit-for-bit exact (SHA-256 verified!).
 *   - Full scientific null matrix from identical starting phases:
 *       (1) Coupling K=0 (OFF) vs K=low(20) / mid(60) / strong(120) (ON)
 *       (2) Planted balanced signed graph vs frustrated signed graph vs sign-shuffled null vs edge-rewired null
 *       (3) Reports Global Order Parameter R(t), Signed Edge Coherence, Decoded Ising Energy on the
 *           ORIGINAL uncorrupted graph, and Tape Restoration SEPARATELY!
 *   - Optional bare-metal KVM RDTSC substrate timing probe (kept STRICTLY OFF det_result_sha256!).
 */

#include "holo_v11_abi.h"

#define P45_N        32U
#define P45_MAX_E    128U
#define P45_STEPS    48U

/* Exact Q15 sine quarter-wave (65 entries for angles 0..pi/2 in 256-step circle) */
static const int16_t g_p45_sin_q15_qtr[65] = {
        0,   804,  1608,  2410,  3212,  4011,  4808,  5602,
     6393,  7179,  7962,  8739,  9512, 10278, 11039, 11793,
    12539, 13279, 14010, 14732, 15446, 16151, 16846, 17530,
    18204, 18868, 19519, 20159, 20787, 21403, 22005, 22594,
    23170, 23731, 24279, 24811, 25329, 25832, 26319, 26790,
    27245, 27683, 28105, 28510, 28898, 29268, 29621, 29956,
    30273, 30571, 30852, 31113, 31356, 31580, 31785, 31971,
    32137, 32285, 32412, 32521, 32609, 32678, 32728, 32757,
    32767
};

static inline int32_t p45_sin_q15(uint16_t ang) {
    uint32_t idx = ((uint32_t)ang >> 8) & 255U;
    if (idx <= 64U)  return (int32_t)g_p45_sin_q15_qtr[idx];
    if (idx <= 128U) return (int32_t)g_p45_sin_q15_qtr[128U - idx];
    if (idx <= 192U) return -(int32_t)g_p45_sin_q15_qtr[idx - 128U];
    return -(int32_t)g_p45_sin_q15_qtr[256U - idx];
}

static inline int32_t p45_cos_q15(uint16_t ang) {
    return p45_sin_q15((uint16_t)(ang + 16384U));
}

static inline uint32_t p45_isqrt(uint32_t n) {
    uint32_t r = 0U, bit = 1U << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0U) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else              { r >>= 1; }
        bit >>= 2;
    }
    return r;
}

static inline uint32_t p45_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint32_t p45_mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352DU;
    x ^= x >> 15; x *= 0x846CA68BU;
    x ^= x >> 16; return x;
}

static inline uint64_t p45_rdtsc(void) {
    uint32_t lo, hi;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

typedef struct {
    uint8_t u;
    uint8_t v;
    int8_t  j;   /* +1 or -1 */
    uint8_t pad;
} P45Edge;

static P45Edge  g_p45_orig[P45_MAX_E];
static P45Edge  g_p45_work[P45_MAX_E];
static int8_t   g_p45_planted[P45_N];
static uint16_t g_p45_init_ang[P45_N];

static uint32_t p45_build_graph(uint32_t target_e, uint32_t seed, int frustrated) {
    for (uint32_t i = 0U; i < P45_N; i++) {
        g_p45_planted[i] = (p45_mix32(seed ^ (i * 0x9E3779B9U)) & 1U) ? 1 : -1;
        g_p45_init_ang[i] = (uint16_t)(p45_mix32(seed + 0xA5A50000U + i * 0x85EBCA6BU) & 0xFFFFU);
    }
    uint32_t cnt = 0U, step = 0U;
    while (cnt < target_e && step < 4096U) {
        uint32_t h = p45_mix32(seed + 0x2468ACE1U + step * 0x45D9F3BU);
        uint32_t a = h & 31U, b = (h >> 5) & 31U;
        step++;
        if (a == b) continue;
        if (a > b) { uint32_t t = a; a = b; b = t; }
        int dup = 0;
        for (uint32_t j = 0U; j < cnt; j++) {
            if (g_p45_orig[j].u == a && g_p45_orig[j].v == b) { dup = 1; break; }
        }
        if (dup) continue;
        int8_t s = (int8_t)(g_p45_planted[a] * g_p45_planted[b]);
        /* Optional 20% frustrated edges for the frustrated_signed condition */
        if (frustrated && (cnt % 5U == 0U)) s = (int8_t)(-s);
        g_p45_orig[cnt].u = (uint8_t)a;
        g_p45_orig[cnt].v = (uint8_t)b;
        g_p45_orig[cnt].j = s;
        g_p45_orig[cnt].pad = 0U;
        cnt++;
    }
    return cnt;
}

typedef struct {
    uint32_t r_global_q12;      /* |sum e^{i theta_k}| / N in Q12 (4096 = 1.0) */
    int32_t  edge_coh_orig_q12; /* sum_{(u,v) in G_orig} J_uv cos(theta_u - theta_v) / |E| in Q12 */
    int32_t  ising_energy_orig; /* Best sweep-cut Ising energy scored STRICTLY on G_orig! */
    int32_t  ising_energy_opt;  /* Reference planted energy on G_orig */
} P45KuraMetrics;

/*
 * Run N=32 signed-graph Kuramoto dynamics directly on occupied dirty RAM tape[0..31]!
 * graph_mode: 0=TRUE, 1=SIGN_SHUFFLED_NULL, 2=EDGE_REWIRED_NULL
 * K_gain: 0 (coupling OFF) or positive integer coupling gain (e.g., 20, 60, 120)
 */
static P45KuraMetrics p45_run_kuramoto_on_tape(
    volatile uint32_t *tape, uint32_t n_e, uint32_t graph_mode, int32_t K_gain, uint32_t seed
) {
    /* Prepare active coupling graph (work) while keeping g_p45_orig untouched for scoring! */
    for (uint32_t e = 0U; e < n_e; e++) {
        g_p45_work[e] = g_p45_orig[e];
        if (graph_mode == 1U) {
            uint32_t h = p45_mix32(seed ^ 0x5160FF00U ^ (e * 0x27D4EB2FU));
            g_p45_work[e].j = (h & 1U) ? 1 : -1;
        } else if (graph_mode == 2U) {
            /* Edge-rewired null: preserve signs, rewire endpoints deterministically */
            uint32_t h = p45_mix32(seed ^ 0x2E712E00U ^ (e * 0x9E3779B9U));
            uint32_t a = h & 31U, b = (h >> 5) & 31U;
            if (a == b) b = (a + 1U) & 31U;
            g_p45_work[e].u = (uint8_t)a;
            g_p45_work[e].v = (uint8_t)b;
        }
    }

    /* Snapshot initial occupied dirty tape words to compute exact catalytic readout & uncompute */
    uint32_t base_t[P45_N];
    uint32_t net_delta[P45_N];
    for (uint32_t i = 0U; i < P45_N; i++) {
        base_t[i] = tape[i];
        net_delta[i] = (uint32_t)g_p45_init_ang[i];
        /* Inject initial phase onto occupied dirty RAM tape[i] mod 2^32! */
        tape[i] = tape[i] + net_delta[i];
    }

    /* Kuramoto time integration directly in occupied dirty RAM tape[0..31] */
    for (uint32_t step = 0U; step < P45_STEPS; step++) {
        int32_t dth[P45_N];
        for (uint32_t i = 0U; i < P45_N; i++) dth[i] = 0;

        if (K_gain > 0) {
            for (uint32_t e = 0U; e < n_e; e++) {
                uint32_t u = g_p45_work[e].u, v = g_p45_work[e].v;
                /* Read current angle catalytically by subtracting base_t[i] mod 2^32 */
                uint16_t au = (uint16_t)((tape[u] - base_t[u]) & 0xFFFFU);
                uint16_t av = (uint16_t)((tape[v] - base_t[v]) & 0xFFFFU);
                /* Signed Kuramoto coupling: J=+1 pulls av->au (+sin(av-au)); J=-1 pushes apart (pi) */
                int32_t s = p45_sin_q15((uint16_t)(av - au));
                int32_t force = (int32_t)g_p45_work[e].j * s;
                dth[u] += force;
                dth[v] -= force;
            }
        }
        /* Apply natural frequency (small deterministic drift) + scaled coupling directly to tape[i]! */
        for (uint32_t i = 0U; i < P45_N; i++) {
            int32_t omega = (int32_t)((p45_mix32(seed + i * 17U) & 31U)) - 15;
            int32_t upd = omega + ((K_gain * (dth[i] >> 6)) >> 5);
            uint32_t u_upd = (uint32_t)upd;
            tape[i] = tape[i] + u_upd;
            net_delta[i] = net_delta[i] + u_upd;
        }
    }

    /* Read final phases catalytically BEFORE uncomputing tape! */
    uint16_t fin[P45_N];
    for (uint32_t i = 0U; i < P45_N; i++) {
        fin[i] = (uint16_t)((tape[i] - base_t[i]) & 0xFFFFU);
    }

    /* EXACT CATALYTIC UNCOMPUTE: subtract net_delta[i] from tape[0..31] mod 2^32 -> 100% SHA-256 restore! */
    for (int32_t i = (int32_t)P45_N - 1; i >= 0; i--) {
        tape[(uint32_t)i] = tape[(uint32_t)i] - net_delta[(uint32_t)i];
    }

    /* Compute global R(t) in Q12 (avoiding overflow: sum_c, sum_s <= 32 * 32767 = 1,048,544 -> >> 6 <= 16383) */
    int32_t sum_c = 0, sum_s = 0;
    for (uint32_t i = 0U; i < P45_N; i++) {
        sum_c += p45_cos_q15(fin[i]);
        sum_s += p45_sin_q15(fin[i]);
    }
    int32_t mc = sum_c >> 8; /* /256 -> Q12 * (32/256) = Q12/8; wait: 32*32768/256 = 4096! EXACT Q12! */
    int32_t ms = sum_s >> 8;
    uint32_t r2 = (uint32_t)(mc * mc + ms * ms);
    P45KuraMetrics met;
    met.r_global_q12 = p45_isqrt(r2);

    /* Compute pairwise signed edge coherence on ORIGINAL uncorrupted graph G_orig in Q12 */
    int32_t coh_sum = 0;
    for (uint32_t e = 0U; e < n_e; e++) {
        int32_t c = p45_cos_q15((uint16_t)(fin[g_p45_orig[e].u] - fin[g_p45_orig[e].v]));
        coh_sum += (int32_t)g_p45_orig[e].j * (c >> 3); /* Q12 */
    }
    met.edge_coh_orig_q12 = (n_e > 0U) ? (coh_sum / (int32_t)n_e) : 0;

    /* Sweep-angle projection decoding (16 cut angles around the circle), scored STRICTLY on G_orig! */
    int32_t best_e = 1000000;
    for (uint32_t cut = 0U; cut < 16U; cut++) {
        uint16_t cut_ang = (uint16_t)(cut * 2048U);
        int8_t sp[P45_N];
        for (uint32_t i = 0U; i < P45_N; i++) {
            sp[i] = (p45_cos_q15((uint16_t)(fin[i] - cut_ang)) >= 0) ? 1 : -1;
        }
        int32_t en = 0;
        for (uint32_t e = 0U; e < n_e; e++) {
            en -= (int32_t)g_p45_orig[e].j * (int32_t)sp[g_p45_orig[e].u] * (int32_t)sp[g_p45_orig[e].v];
        }
        if (en < best_e) best_e = en;
    }
    int32_t opt_e = 0;
    for (uint32_t e = 0U; e < n_e; e++) {
        opt_e -= (int32_t)g_p45_orig[e].j * (int32_t)g_p45_planted[g_p45_orig[e].u] * (int32_t)g_p45_planted[g_p45_orig[e].v];
    }
    met.ising_energy_orig = best_e;
    met.ising_energy_opt  = opt_e;
    return met;
}

static void p45_emit_i32(int32_t v) {
    if (v < 0) { v11_serial_putc('-'); v11_serial_put_u32((uint32_t)(-(int64_t)v)); }
    else       { v11_serial_put_u32((uint32_t)v); }
}

static void p45_emit_km(const P45KuraMetrics *m) {
    v11_serial_puts("{\"R_q12\":"); v11_serial_put_u32(m->r_global_q12);
    v11_serial_puts(",\"edge_coh_q12\":"); p45_emit_i32(m->edge_coh_orig_q12);
    v11_serial_puts(",\"energy_orig\":"); p45_emit_i32(m->ising_energy_orig);
    v11_serial_puts(",\"energy_opt\":"); p45_emit_i32(m->ising_energy_opt);
    v11_serial_putc('}');
}

/* Optional bare-metal KVM RDTSC cache-stride probe (restores tape bit-exact, NEVER hashed into det_sha!) */
static uint32_t p45_rdtsc_stride_probe(volatile uint32_t *tape, uint32_t stride) {
    uint64_t t0 = p45_rdtsc();
    for (uint32_t rep = 0U; rep < 32U; rep++) {
        uint32_t idx = 0U;
        for (uint32_t k = 0U; k < 256U; k++) {
            uint32_t pos = idx & 2047U;
            tape[pos] ^= 0x5A5A5A5AU;
            idx += stride;
        }
        idx = 0U;
        for (uint32_t k = 0U; k < 256U; k++) {
            uint32_t pos = idx & 2047U;
            tape[pos] ^= 0x5A5A5A5AU;
            idx += stride;
        }
    }
    uint64_t t1 = p45_rdtsc();
    uint64_t dt = t1 - t0;
    return (dt > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : (uint32_t)dt;
}

static void run_op_kuramoto_substrate_lab(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    /* Payload (optional, 8B): [0..3]=timing_flag (0=pure deterministic, 1=also run RDTSC probe), [4..7]=seed */
    uint32_t timing_flag = (pay_len >= 4U) ? (p45_rd_u32(pay + 0U) & 1U) : 0U;
    uint32_t seed        = (pay_len >= 8U) ? p45_rd_u32(pay + 4U) : 0x4B555241U;

    /* 1. Planted balanced signed graph (N=32, E=96): K=0 (OFF) vs K=20, 60, 120 + Sign-Shuffled & Rewired Nulls */
    uint32_t n_e = p45_build_graph(96U, seed, 0);
    P45KuraMetrics bal_k0     = p45_run_kuramoto_on_tape(tape, n_e, 0U,   0, seed);
    P45KuraMetrics bal_k20    = p45_run_kuramoto_on_tape(tape, n_e, 0U,  20, seed);
    P45KuraMetrics bal_k60    = p45_run_kuramoto_on_tape(tape, n_e, 0U,  60, seed);
    P45KuraMetrics bal_k120   = p45_run_kuramoto_on_tape(tape, n_e, 0U, 120, seed);
    P45KuraMetrics bal_shuf   = p45_run_kuramoto_on_tape(tape, n_e, 1U, 120, seed);
    P45KuraMetrics bal_rewire = p45_run_kuramoto_on_tape(tape, n_e, 2U, 120, seed);

    /* 2. Frustrated signed graph (N=32, E=96, 20% frustrated cycles): K=0 vs K=120 vs Sign-Shuffled Null */
    uint32_t n_ef = p45_build_graph(96U, seed ^ 0xF00DF00DU, 1);
    P45KuraMetrics fru_k0     = p45_run_kuramoto_on_tape(tape, n_ef, 0U,   0, seed ^ 0xF00DF00DU);
    P45KuraMetrics fru_k120   = p45_run_kuramoto_on_tape(tape, n_ef, 0U, 120, seed ^ 0xF00DF00DU);
    P45KuraMetrics fru_shuf   = p45_run_kuramoto_on_tape(tape, n_ef, 1U, 120, seed ^ 0xF00DF00DU);

    /* 3. Deterministic result SHA-256 (STRICTLY INDEPENDENT of RDTSC timing_flag!) */
    int32_t det_vec[12];
    det_vec[0] = bal_k0.edge_coh_orig_q12;     det_vec[1] = bal_k0.ising_energy_orig;
    det_vec[2] = bal_k20.edge_coh_orig_q12;    det_vec[3] = bal_k60.edge_coh_orig_q12;
    det_vec[4] = bal_k120.edge_coh_orig_q12;   det_vec[5] = bal_k120.ising_energy_orig;
    det_vec[6] = bal_shuf.edge_coh_orig_q12;   det_vec[7] = bal_rewire.edge_coh_orig_q12;
    det_vec[8] = fru_k0.ising_energy_orig;     det_vec[9] = fru_k120.ising_energy_orig;
    det_vec[10] = fru_k120.edge_coh_orig_q12;  det_vec[11] = fru_shuf.edge_coh_orig_q12;
    uint8_t det_sha[32];
    v11_sha256_bytes((const uint8_t *)det_vec, sizeof(det_vec), det_sha);

    /* 4. NK skip-uncompute kill control on kill_tape */
    uint8_t k_before[32], k_after[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, k_before);
    kill_tape[7] = kill_tape[7] + 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, k_after);
    int nk_detected = !v11_sha_eq(k_before, k_after);
    kill_tape[7] = kill_tape[7] - 1U;

    /* 5. Optional bare-metal KVM RDTSC probe (NEVER enters det_sha!) */
    uint32_t cyc_seq = 0U, cyc_line = 0U, cyc_page = 0U;
    if (timing_flag) {
        cyc_seq  = p45_rdtsc_stride_probe(tape, 1U);
        cyc_line = p45_rdtsc_stride_probe(tape, 16U);
        cyc_page = p45_rdtsc_stride_probe(tape, 1024U);
    }

    if (v11_get_in_pipeline() && v11_bus_read(tape, 0U) == HOLO_V11_BUS_MAGIC) {
        v11_bus_write(tape, 5U, v11_bus_read(tape, 5U) + 1U);
    }

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":45,\"op_name\":\"HOLO_KURAMOTO_SUBSTRATE_LAB\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"dirty_cells_used\":32,\"n_oscillators\":32,\"n_edges\":96,\"n_steps\":48");
    v11_serial_puts(",\"nk_skip_uncompute_detected\":"); v11_serial_puts(nk_detected ? "true" : "false");
    v11_serial_puts(",\"det_result_sha256\":\""); v11_serial_put_sha(det_sha);
    v11_serial_puts("\",\"balanced\":{\"K0_off\":"); p45_emit_km(&bal_k0);
    v11_serial_puts(",\"K20\":"); p45_emit_km(&bal_k20);
    v11_serial_puts(",\"K60\":"); p45_emit_km(&bal_k60);
    v11_serial_puts(",\"K120\":"); p45_emit_km(&bal_k120);
    v11_serial_puts(",\"null_sign_shuffled\":"); p45_emit_km(&bal_shuf);
    v11_serial_puts(",\"null_edge_rewired\":"); p45_emit_km(&bal_rewire);
    v11_serial_puts("},\"frustrated\":{\"K0_off\":"); p45_emit_km(&fru_k0);
    v11_serial_puts(",\"K120\":"); p45_emit_km(&fru_k120);
    v11_serial_puts(",\"null_sign_shuffled\":"); p45_emit_km(&fru_shuf);
    v11_serial_puts("},\"timing_flag\":"); v11_serial_put_u32(timing_flag);
    v11_serial_puts(",\"substrate_rdtsc\":{\"seq\":"); v11_serial_put_u32(cyc_seq);
    v11_serial_puts(",\"stride_64B\":"); v11_serial_put_u32(cyc_line);
    v11_serial_puts(",\"stride_4KB\":"); v11_serial_put_u32(cyc_page);
    v11_serial_puts("}}");
    v11_emit_json_end();
    v11_leaf_complete();
}

void v11_register_plugin_kuramoto_substrate_lab(void) {
    HoloModuleDesc d = {
        HOLO_OP_KURAMOTO_LAB,
        "HOLO_KURAMOTO_SUBSTRATE_LAB",
        0U, 2047U, 2048U,
        0x21U,        /* reads slots 0, 5 */
        0x20U,        /* writes slot 5 */
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_kuramoto_substrate_lab
    };
    (void)v11_register_module(&d);
}
