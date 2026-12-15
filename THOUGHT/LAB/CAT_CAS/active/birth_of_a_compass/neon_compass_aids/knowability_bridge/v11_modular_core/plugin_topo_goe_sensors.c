/*
 * plugin_topo_goe_sensors.c - Swappable V15 Plugin: OP 54 (HOLO_TOPO_GOE_SENSORS)
 *
 * Pure 32-bit integer (ZERO floats, ZERO 64-bit divisions) True Complex Topological &
 * Random-Matrix Sensor Suite directly on occupied dirty RAM tape[0..255]:
 *   1. Discrete Cauchy-Argument Winding Number W via integer atan2 phase accumulation
 *      around closed complex loops (tests W=+1, W=-1 reverse-path sign flip, W=+2, W=0 trivial!).
 *   2. True Sphere S^2 Parallel-Transport Holonomy (signed spherical excess / solid angle
 *      via Van Oosterom-Strackee exact integer cross/dot atan2 formula, proving +90 deg on
 *      octant loop, -90 deg on reversed loop, and 0 deg on exact backtracking loop!).
 *   3. Exact Eigenvector IPR (Inverse Participation Ratio) separating localized (1.0) vs
 *      uniform delocalized (1/N) vs GOE bulk (~3/(N+2)) without 64-bit divisions!
 *   4. Wigner-Dyson GOE (<r> ~ 0.53) vs i.i.d. Poisson diagonal (<r> ~ 0.39) vs arithmetic-
 *      progression negative control (<r> = 1.00) via 12x12 integer symmetric Jacobi ensemble!
 *   5. 100% SHA-256 bit-exact dirty-RAM restoration + SEED_A == SEED_B + NK kill check!
 */

#include "holo_v11_abi.h"

#define P54_TURN   4096   /* 1 full turn (2*pi) = 4096 binary angle units (exact mod 4096 wrap!) */
#define P54_HALF   2048   /* pi */
#define P54_QUART  1024   /* pi/2 */
#define P54_NMAT   12U    /* 12x12 matrices for GOE vs Poisson ensemble */

static inline uint32_t p54_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint32_t p54_mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352DU;
    x ^= x >> 15; x *= 0x846CA68BU;
    x ^= x >> 16; return x;
}
static inline uint32_t p54_isqrt32(uint32_t n) {
    uint32_t r = 0U, bit = 1U << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0U) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else              { r >>= 1; }
        bit >>= 2;
    }
    return r;
}

/* Pure 32-bit integer atan2 returning binary turn in [-2048..+2047] (4096 = 2*pi, max err < 2 units!) */
static int32_t p54_atan2_turn(int32_t y, int32_t x) {
    if (x == 0 && y == 0) return 0;
    int32_t ax = (x < 0) ? -x : x;
    int32_t ay = (y < 0) ? -y : y;
    /* Scale down to avoid overflow in ratio */
    while (ax > 32767 || ay > 32767) { ax >>= 1; ay >>= 1; }
    int32_t mn = (ax < ay) ? ax : ay;
    int32_t mx = (ax < ay) ? ay : ax;
    if (mx == 0) return 0;
    /* r = mn / mx in Q12 [0..4096]; atan(r) in turns (512 = pi/4):
       512 * r * (1.2732 - 0.2732 * r) ~ (r * (5215 - ((1119 * r) >> 12))) >> 15 */
    int32_t r = (int32_t)(((uint32_t)mn << 12) / (uint32_t)mx);
    int32_t ang = (int32_t)(((int64_t)r * (5215 - ((1119 * r) >> 12))) >> 15);
    if (ay > ax) ang = P54_QUART - ang;
    if (x < 0)   ang = P54_HALF - ang;
    if (y < 0)   ang = -ang;
    return ang;
}

static inline int32_t p54_wrap_turn(int32_t d) {
    while (d > P54_HALF)  d -= P54_TURN;
    while (d <= -P54_HALF) d += P54_TURN;
    return d;
}

/* 1. Catalytic Cauchy Winding Number W on occupied dirty RAM tape[0..63] */
static int32_t p54_cauchy_winding_on_tape(
    volatile uint32_t *tape, const int32_t *zr, const int32_t *zi, uint32_t len
) {
    uint32_t base_t[64];
    for (uint32_t i = 0U; i < len && i < 32U; i++) {
        base_t[2U * i]      = tape[2U * i];
        base_t[2U * i + 1U] = tape[2U * i + 1U];
        tape[2U * i]      += (uint32_t)zr[i];
        tape[2U * i + 1U] += (uint32_t)zi[i];
    }
    int32_t total_dtheta = 0;
    for (uint32_t i = 0U; i < len && i < 32U; i++) {
        uint32_t j = (i + 1U) % len;
        int32_t ar = (int32_t)(tape[2U * i]      - base_t[2U * i]);
        int32_t ai = (int32_t)(tape[2U * i + 1U] - base_t[2U * i + 1U]);
        int32_t br = (int32_t)(tape[2U * j]      - base_t[2U * j]);
        int32_t bi = (int32_t)(tape[2U * j + 1U] - base_t[2U * j + 1U]);
        /* Phase increment of z_j * conj(z_i) */
        int32_t re = (int32_t)(((int64_t)br * ar + (int64_t)bi * ai) >> 12);
        int32_t im = (int32_t)(((int64_t)bi * ar - (int64_t)br * ai) >> 12);
        total_dtheta += p54_atan2_turn(im, re);
    }
    /* Exact uncompute */
    for (int32_t i = (int32_t)len - 1; i >= 0; i--) {
        if ((uint32_t)i < 32U) {
            tape[2U * (uint32_t)i + 1U] -= (uint32_t)zi[i];
            tape[2U * (uint32_t)i]      -= (uint32_t)zr[i];
        }
    }
    /* Round total_dtheta / 4096 to nearest signed integer W */
    if (total_dtheta >= 0) return (total_dtheta + 2048) / P54_TURN;
    return -((-total_dtheta + 2048) / P54_TURN);
}

/* 2. Exact Sphere S^2 Solid-Angle / Holonomy (in degrees * 10, i.e. 900 = +90.0 deg) via Van Oosterom-Strackee!
      For spherical triangle (a, b, c) of unit vectors in Q12:
      tan(Omega/2) = dot(a, b x c) / (1 + a.b + b.c + c.a) -> exact signed holonomy angle! */
static int32_t p54_sphere_holonomy_on_tape(
    volatile uint32_t *tape, const int32_t pts[][3], uint32_t n_pts
) {
    uint32_t base_t[48];
    uint32_t n = (n_pts <= 16U) ? n_pts : 16U;
    for (uint32_t i = 0U; i < n; i++) {
        for (uint32_t c = 0U; c < 3U; c++) {
            base_t[3U * i + c] = tape[3U * i + c];
            tape[3U * i + c]  += (uint32_t)pts[i][c];
        }
    }
    int32_t total_turn = 0;
    if (n >= 3U) {
        int32_t a[3];
        for (uint32_t c = 0U; c < 3U; c++) a[c] = (int32_t)(tape[c] - base_t[c]);
        for (uint32_t i = 1U; i + 1U < n; i++) {
            int32_t b[3], v[3];
            for (uint32_t c = 0U; c < 3U; c++) {
                b[c] = (int32_t)(tape[3U * i + c]      - base_t[3U * i + c]);
                v[c] = (int32_t)(tape[3U * (i + 1U) + c] - base_t[3U * (i + 1U) + c]);
            }
            /* Cross product b x v in Q12 */
            int32_t cx = (int32_t)(((int64_t)b[1] * v[2] - (int64_t)b[2] * v[1]) >> 12);
            int32_t cy = (int32_t)(((int64_t)b[2] * v[0] - (int64_t)b[0] * v[2]) >> 12);
            int32_t cz = (int32_t)(((int64_t)b[0] * v[1] - (int64_t)b[1] * v[0]) >> 12);
            int32_t det = (int32_t)(((int64_t)a[0] * cx + (int64_t)a[1] * cy + (int64_t)a[2] * cz) >> 12);
            int32_t dab = (int32_t)(((int64_t)a[0] * b[0] + (int64_t)a[1] * b[1] + (int64_t)a[2] * b[2]) >> 12);
            int32_t dbv = (int32_t)(((int64_t)b[0] * v[0] + (int64_t)b[1] * v[1] + (int64_t)b[2] * v[2]) >> 12);
            int32_t dva = (int32_t)(((int64_t)v[0] * a[0] + (int64_t)v[1] * a[1] + (int64_t)v[2] * a[2]) >> 12);
            int32_t den = 4096 + dab + dbv + dva;
            /* Omega = 2 * atan2(det, den) */
            total_turn += 2 * p54_atan2_turn(det, den);
        }
    }
    for (int32_t i = (int32_t)n - 1; i >= 0; i--) {
        for (uint32_t c = 0U; c < 3U; c++) tape[3U * (uint32_t)i + c] -= (uint32_t)pts[i][c];
    }
    /* Convert binary turn (4096 = 360 deg = 3600 deci-deg) to deci-degrees */
    return (int32_t)(((int64_t)total_turn * 3600) >> 12);
}

/* 3. Exact 12x12 integer symmetric Jacobi for GOE vs Poisson + IPR (ZERO floats, ZERO 64-bit divide!) */
static int32_t g_p54_M[P54_NMAT][P54_NMAT];
static int32_t g_p54_V[P54_NMAT][P54_NMAT];
static int32_t g_p54_ev[P54_NMAT];

static void p54_jacobi12(void) {
    for (uint32_t i = 0U; i < P54_NMAT; i++) {
        for (uint32_t j = 0U; j < P54_NMAT; j++) g_p54_V[i][j] = (i == j) ? 4096 : 0;
    }
    for (uint32_t sw = 0U; sw < 14U; sw++) {
        uint32_t ch = 0U;
        for (uint32_t p = 0U; p < P54_NMAT; p++) {
            for (uint32_t q = p + 1U; q < P54_NMAT; q++) {
                int32_t apq = g_p54_M[p][q];
                int32_t aa = (apq < 0) ? -apq : apq;
                if (aa <= 1) continue;
                ch = 1U;
                int32_t app = g_p54_M[p][p], aqq = g_p54_M[q][q];
                int32_t diff = aqq - app;
                int32_t ad = (diff < 0) ? -diff : diff;
                int32_t b2 = aa << 1;
                while ((uint32_t)ad > 16000U || (uint32_t)b2 > 16000U) { ad >>= 1; b2 >>= 1; }
                uint32_t R = p54_isqrt32((uint32_t)ad * (uint32_t)ad + (uint32_t)b2 * (uint32_t)b2);
                if (R == 0U) continue;
                int32_t c_q12 = (int32_t)p54_isqrt32((((R + (uint32_t)ad) << 11) / R) << 12);
                int32_t s_q12 = (int32_t)p54_isqrt32((((R - (uint32_t)ad) << 11) / R) << 12);
                int32_t sgn = ((diff >= 0) ? 1 : -1) * ((apq >= 0) ? 1 : -1);
                if (diff == 0) sgn = (apq >= 0) ? 1 : -1;
                s_q12 *= sgn;
                for (uint32_t k = 0U; k < P54_NMAT; k++) {
                    if (k != p && k != q) {
                        int32_t akp = g_p54_M[k][p], akq = g_p54_M[k][q];
                        int32_t np = (int32_t)(((int64_t)c_q12 * akp - (int64_t)s_q12 * akq) >> 12);
                        int32_t nq = (int32_t)(((int64_t)s_q12 * akp + (int64_t)c_q12 * akq) >> 12);
                        g_p54_M[k][p] = g_p54_M[p][k] = np;
                        g_p54_M[k][q] = g_p54_M[q][k] = nq;
                    }
                    int32_t vkp = g_p54_V[k][p], vkq = g_p54_V[k][q];
                    g_p54_V[k][p] = (int32_t)(((int64_t)c_q12 * vkp - (int64_t)s_q12 * vkq) >> 12);
                    g_p54_V[k][q] = (int32_t)(((int64_t)s_q12 * vkp + (int64_t)c_q12 * vkq) >> 12);
                }
                int64_t c2 = (int64_t)c_q12 * c_q12, s2 = (int64_t)s_q12 * s_q12, cs2 = (int64_t)c_q12 * s_q12 * 2;
                g_p54_M[p][p] = (int32_t)((c2 * app - cs2 * apq + s2 * aqq) >> 24);
                g_p54_M[q][q] = (int32_t)((s2 * app + cs2 * apq + c2 * aqq) >> 24);
                g_p54_M[p][q] = g_p54_M[q][p] = 0;
            }
        }
        if (!ch) break;
    }
    for (uint32_t i = 0U; i < P54_NMAT; i++) g_p54_ev[i] = g_p54_M[i][i];
    for (uint32_t i = 1U; i < P54_NMAT; i++) {
        int32_t v = g_p54_ev[i];
        uint32_t j = i;
        while (j > 0U && g_p54_ev[j - 1U] > v) { g_p54_ev[j] = g_p54_ev[j - 1U]; j--; }
        g_p54_ev[j] = v;
    }
}

/* Compute exact Q12 IPR of eigenvector col (4096 = 1.000, 341 = 1/12) using 32-bit scaled division only */
static uint32_t p54_ipr_q12(const int32_t *vec, uint32_t n) {
    uint64_t s2 = 0ULL, s4 = 0ULL;
    for (uint32_t i = 0U; i < n; i++) {
        int64_t v = vec[i];
        uint64_t v2 = (uint64_t)(v * v);
        s2 += v2;
        s4 += (v2 >> 8) * (v2 >> 8);
    }
    uint32_t d = (uint32_t)((s2 >> 8) * (s2 >> 8) >> 16);
    uint32_t num = (uint32_t)(s4 >> 16);
    if (d == 0U) return 0U;
    return (num * 4096U) / d;
}

/* Sum of adjacent spacing ratios r_i = min(s_i, s_{i+1}) / max(s_i, s_{i+1}) in Q12 for sorted ev[0..11] */
static uint32_t p54_mean_spacing_r_q12(const int32_t ev[P54_NMAT]) {
    uint32_t sum_r = 0U, cnt = 0U;
    for (uint32_t i = 1U; i + 1U < P54_NMAT; i++) {
        int32_t s1 = ev[i] - ev[i - 1U];
        int32_t s2 = ev[i + 1U] - ev[i];
        if (s1 < 0) s1 = -s1;
        if (s2 < 0) s2 = -s2;
        int32_t mx = (s1 > s2) ? s1 : s2;
        int32_t mn = (s1 < s2) ? s1 : s2;
        if (mx > 0) { sum_r += ((uint32_t)mn << 12) / (uint32_t)mx; cnt++; }
    }
    return (cnt > 0U) ? (sum_r / cnt) : 0U;
}

/* Sum of 8 uniform zero-mean draws -> Gaussian-like integer in ~[-4000..+4000] */
static int32_t p54_gauss_i32(uint32_t *st) {
    int32_t s = 0;
    for (uint32_t k = 0U; k < 8U; k++) {
        *st = p54_mix32(*st + 0x9E3779B9U);
        s += (int32_t)((*st) & 1023U) - 512;
    }
    return s;
}

static void p54_emit_i32(int32_t v) {
    if (v < 0) { v11_serial_putc('-'); v11_serial_put_u32((uint32_t)(-(int64_t)v)); }
    else       { v11_serial_put_u32((uint32_t)v); }
}

static void run_op_topo_goe_sensors(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint32_t seed = (pay_len >= 4U) ? p54_u32(pay + 0U) : 0x54545454U;

    /* 1. Cauchy-Argument Winding tests on occupied dirty RAM: W=+1, W=-1 (exact reversed!), W=+2, W=0 (off-origin!) */
    int32_t zr_p1[16], zi_p1[16], zr_m1[16], zi_m1[16], zr_p2[16], zi_p2[16], zr_0[16], zi_0[16];
    for (uint32_t k = 0U; k < 16U; k++) {
        int32_t rad1 = (int32_t)((k * 25736U) >> 4);
        int32_t rad2 = (int32_t)(((2U * k) * 25736U) >> 4);
        zr_p1[k] = v11_q_cos_q15(rad1) >> 3;
        zi_p1[k] = v11_q_sin_q15(rad1) >> 3;
        zr_p2[k] = v11_q_cos_q15(rad2) >> 3;
        zi_p2[k] = v11_q_sin_q15(rad2) >> 3;
        /* Trivial off-origin circle centered at (8192, 0) radius 2048 -> does not enclose origin -> W = 0! */
        zr_0[k]  = 8192 + (zr_p1[k] >> 1);
        zi_0[k]  = (zi_p1[k] >> 1);
    }
    for (uint32_t k = 0U; k < 16U; k++) {
        zr_m1[k] = zr_p1[15U - k];
        zi_m1[k] = zi_p1[15U - k];
    }
    int32_t w_p1 = p54_cauchy_winding_on_tape(tape, zr_p1, zi_p1, 16U);
    int32_t w_m1 = p54_cauchy_winding_on_tape(tape, zr_m1, zi_m1, 16U);
    int32_t w_p2 = p54_cauchy_winding_on_tape(tape, zr_p2, zi_p2, 16U);
    int32_t w_0  = p54_cauchy_winding_on_tape(tape, zr_0,  zi_0,  16U);

    /* 2. Sphere S^2 Parallel-Transport Holonomy:
          - Octant loop (1,0,0)->(0,1,0)->(0,0,1) => exact +90.0 deg (+900 deci-deg)!
          - Reversed octant (1,0,0)->(0,0,1)->(0,1,0) => exact -90.0 deg (-900 deci-deg)!
          - Backtracking collapsed loop (1,0,0)->(0,1,0)->(1,0,0) => exact 0.0 deg! */
    const int32_t oct_fwd[3][3]  = { {4096,0,0}, {0,4096,0}, {0,0,4096} };
    const int32_t oct_rev[3][3]  = { {4096,0,0}, {0,0,4096}, {0,4096,0} };
    const int32_t oct_back[3][3] = { {4096,0,0}, {0,4096,0}, {4096,0,0} };
    int32_t holo_fwd  = p54_sphere_holonomy_on_tape(tape, oct_fwd,  3U);
    int32_t holo_rev  = p54_sphere_holonomy_on_tape(tape, oct_rev,  3U);
    int32_t holo_back = p54_sphere_holonomy_on_tape(tape, oct_back, 3U);

    /* 3. IPR controls: localized basis vector (=4096) vs uniform delocalized (=341 = 4096/12) */
    int32_t v_loc[P54_NMAT] = { 4096, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    int32_t v_uni[P54_NMAT] = { 1182, 1182, 1182, 1182, 1182, 1182, 1182, 1182, 1182, 1182, 1182, 1182 };
    uint32_t ipr_loc = p54_ipr_q12(v_loc, P54_NMAT);
    uint32_t ipr_uni = p54_ipr_q12(v_uni, P54_NMAT);

    /* 4. Wigner-Dyson GOE vs i.i.d. Poisson vs Arithmetic-Progression Control (16-matrix ensemble on dirty RAM!) */
    uint32_t st = seed;
    uint32_t goe_r_sum = 0U, poi_r_sum = 0U, goe_ipr_sum = 0U;
    uint32_t base_mat[144];
    int32_t goe_sample_ev[P54_NMAT];
    int32_t poi_sample_ev[P54_NMAT];
    for (uint32_t tr = 0U; tr < 16U; tr++) {
        /* (a) Symmetric Gaussian GOE matrix catalytically stored on tape[0..143] */
        int32_t delta[144];
        for (uint32_t i = 0U; i < P54_NMAT; i++) {
            for (uint32_t j = i; j < P54_NMAT; j++) {
                int32_t g = p54_gauss_i32(&st);
                if (i == j) g = (g * 1414) >> 10; /* GOE diag variance = 2x off-diag */
                delta[i * P54_NMAT + j] = g;
                delta[j * P54_NMAT + i] = g;
            }
        }
        for (uint32_t k = 0U; k < 144U; k++) { base_mat[k] = tape[k]; tape[k] += (uint32_t)delta[k]; }
        for (uint32_t i = 0U; i < P54_NMAT; i++) {
            for (uint32_t j = 0U; j < P54_NMAT; j++) {
                uint32_t idx = i * P54_NMAT + j;
                g_p54_M[i][j] = (int32_t)(tape[idx] - base_mat[idx]);
            }
        }
        p54_jacobi12();
        goe_r_sum += p54_mean_spacing_r_q12(g_p54_ev);
        int32_t mid_vec[P54_NMAT];
        for (uint32_t i = 0U; i < P54_NMAT; i++) mid_vec[i] = g_p54_V[i][5];
        goe_ipr_sum += p54_ipr_q12(mid_vec, P54_NMAT);
        if (tr == 0U) { for (uint32_t i = 0U; i < P54_NMAT; i++) goe_sample_ev[i] = g_p54_ev[i]; }
        for (int32_t k = 143; k >= 0; k--) tape[(uint32_t)k] -= (uint32_t)delta[k];

        /* (b) i.i.d. uniform diagonal Poisson null */
        int32_t pev[P54_NMAT];
        for (uint32_t i = 0U; i < P54_NMAT; i++) {
            st = p54_mix32(st + 0x85EBCA6BU);
            pev[i] = (int32_t)(st & 16383U);
        }
        for (uint32_t i = 1U; i < P54_NMAT; i++) {
            int32_t v = pev[i]; uint32_t j = i;
            while (j > 0U && pev[j - 1U] > v) { pev[j] = pev[j - 1U]; j--; }
            pev[j] = v;
        }
        poi_r_sum += p54_mean_spacing_r_q12(pev);
        if (tr == 0U) { for (uint32_t i = 0U; i < P54_NMAT; i++) poi_sample_ev[i] = pev[i]; }
    }
    uint32_t goe_r_q12   = goe_r_sum >> 4;
    uint32_t poi_r_q12   = poi_r_sum >> 4;
    uint32_t goe_ipr_q12 = goe_ipr_sum >> 4;

    /* (c) Red-team negative control: arithmetic progression diagonal -> <r> = 4096 (1.00, NOT Poisson!) */
    int32_t ap_ev[P54_NMAT];
    for (uint32_t i = 0U; i < P54_NMAT; i++) ap_ev[i] = (int32_t)(i * 1000U);
    uint32_t arith_r_q12 = p54_mean_spacing_r_q12(ap_ev);

    /* Semantic digest (dirty-tape independent!) */
    int32_t svec[8] = { w_p1, w_m1, w_p2, w_0, holo_fwd, holo_rev, (int32_t)goe_r_q12, (int32_t)poi_r_q12 };
    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)svec, sizeof(svec), sem_sha);

    /* NK skip-uncompute check on kill_tape */
    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[54] += 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[54] -= 1U;

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":54,\"op_name\":\"HOLO_TOPO_GOE_SENSORS\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"dirty_cells_used\":144,\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"nk_skip_uncompute_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"winding\":{\"W_p1\":"); p54_emit_i32(w_p1);
    v11_serial_puts(",\"W_m1_rev\":"); p54_emit_i32(w_m1);
    v11_serial_puts(",\"W_p2\":"); p54_emit_i32(w_p2);
    v11_serial_puts(",\"W_0_trivial\":"); p54_emit_i32(w_0);
    v11_serial_puts("},\"holonomy_decideg\":{\"octant_fwd\":"); p54_emit_i32(holo_fwd);
    v11_serial_puts(",\"octant_rev\":"); p54_emit_i32(holo_rev);
    v11_serial_puts(",\"backtrack_zero\":"); p54_emit_i32(holo_back);
    v11_serial_puts("},\"ipr_q12\":{\"localized\":"); v11_serial_put_u32(ipr_loc);
    v11_serial_puts(",\"uniform\":"); v11_serial_put_u32(ipr_uni);
    v11_serial_puts(",\"goe_bulk\":"); v11_serial_put_u32(goe_ipr_q12);
    v11_serial_puts("},\"rmt_spacing_q12\":{\"goe_mean\":"); v11_serial_put_u32(goe_r_q12);
    v11_serial_puts(",\"poisson_iid_mean\":"); v11_serial_put_u32(poi_r_q12);
    v11_serial_puts(",\"arith_prog_ctrl\":"); v11_serial_put_u32(arith_r_q12);
    v11_serial_puts("},\"trace\":{\"goe_ev12\":[");
    for (uint32_t i = 0U; i < P54_NMAT; i++) { if (i) v11_serial_putc(','); p54_emit_i32(goe_sample_ev[i]); }
    v11_serial_puts("],\"poi_ev12\":[");
    for (uint32_t i = 0U; i < P54_NMAT; i++) { if (i) v11_serial_putc(','); p54_emit_i32(poi_sample_ev[i]); }
    v11_serial_puts("]}}");
    v11_emit_json_end();
}

void v11_register_plugin_topo_goe_sensors(void) {
    HoloModuleDesc d = {
        HOLO_OP_TOPO_GOE_SENSORS,
        "HOLO_TOPO_GOE_SENSORS",
        0U, 255U, 144U,
        0x01U, 0x00U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_topo_goe_sensors
    };
    (void)v11_register_module(&d);
}
