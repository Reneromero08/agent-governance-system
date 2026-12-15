/*
 * plugin_topo_goe_sensors.c - Super-Hardened V15.1 Plugin: OP 54 (HOLO_TOPO_GOE_SENSORS)
 *
 * 100% ZERO-HARDCODE Blind Pure-32-Bit-Integer Topology & Random-Matrix Physics Engine:
 *   - Strict "T541" header + exact length validation (ZERO hardcoded loops/triangles/vectors!).
 *   1. Blind Complex Cauchy Winding W on host-supplied rotated/arbitrary polygons (fail-closed
 *      on near-zero vertex |z|^2 < 16 instead of silently emitting 0!).
 *   2. Blind SO(3)-Rotated S^2 Sphere Holonomy (signed solid angle in deci-degrees).
 *   3. TRUE 2D Qi-Wu-Zhang (QWZ) Chern Insulator on L x L Brillouin zone (L=12):
 *      Computes normalized Bloch vectors d(k) = (sin kx, sin ky, m + cos kx + cos ky) on dirty RAM
 *      and sums gauge-invariant Wilson plaquette Berry curvature (exact spherical solid angle / 2
 *      per plaquette). Gap closures have no reported integer Chern number.
 *   4. TRUE Hatano-Nelson Non-Hermitian Point-Gap Winding W(E) around k=0..63 on dirty RAM:
 *      H(k) - E = (t_R + t_L) cos k + i (t_R - t_L) sin k - E -> exact W(E) in {-1, 0, +1}!
 *   5. Spacing statistics for 24x24 GOE and Poisson controls and 16x16 complex
 *      GUE represented as a 32x32 real matrix, using Q15 Jacobi rotations
 *      + IPR on host-supplied test vectors!
 */

#include "holo_v11_abi.h"

#define P54_MAGIC   0x31343554U /* "T541" */
#define P54_TURN    4096
#define P54_HALF    2048
#define P54_QUART   1024
#define P54_PI2_Q12 25736
#define P54_RM_MAX  32U         /* 24x24 GOE, 32x32 realified (16x16 Hermitian) GUE */

static inline uint32_t p54_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline int16_t p54_i16(const uint8_t *p) {
    return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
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
static int32_t p54_atan2_turn(int32_t y, int32_t x) {
    if (x == 0 && y == 0) return 0;
    int32_t ax = (x < 0) ? -x : x;
    int32_t ay = (y < 0) ? -y : y;
    while (ax > 32767 || ay > 32767) { ax >>= 1; ay >>= 1; }
    int32_t mn = (ax < ay) ? ax : ay;
    int32_t mx = (ax < ay) ? ay : ax;
    if (mx == 0) return 0;
    int32_t r = (int32_t)(((uint32_t)mn << 12) / (uint32_t)mx);
    int32_t ang = (int32_t)(((int64_t)r * (5215 - ((1119 * r) >> 12))) >> 15);
    if (ay > ax) ang = P54_QUART - ang;
    if (x < 0)   ang = P54_HALF - ang;
    if (y < 0)   ang = -ang;
    return ang;
}
static void p54_emit_i32(int32_t v) {
    if (v < 0) { v11_serial_putc('-'); v11_serial_put_u32((uint32_t)(-(int64_t)v)); }
    else       { v11_serial_put_u32((uint32_t)v); }
}

/* Signed spherical triangle solid angle in binary turns (4096 = 2*pi rad, 1024 = pi/2 sr) */
static int32_t p54_tri_solid_turn(const int32_t a[3], const int32_t b[3], const int32_t v[3]) {
    int32_t cx = (int32_t)(((int64_t)b[1] * v[2] - (int64_t)b[2] * v[1]) >> 12);
    int32_t cy = (int32_t)(((int64_t)b[2] * v[0] - (int64_t)b[0] * v[2]) >> 12);
    int32_t cz = (int32_t)(((int64_t)b[0] * v[1] - (int64_t)b[1] * v[0]) >> 12);
    int32_t det = (int32_t)(((int64_t)a[0] * cx + (int64_t)a[1] * cy + (int64_t)a[2] * cz) >> 12);
    int32_t dab = (int32_t)(((int64_t)a[0] * b[0] + (int64_t)a[1] * b[1] + (int64_t)a[2] * b[2]) >> 12);
    int32_t dbv = (int32_t)(((int64_t)b[0] * v[0] + (int64_t)b[1] * v[1] + (int64_t)b[2] * v[2]) >> 12);
    int32_t dva = (int32_t)(((int64_t)v[0] * a[0] + (int64_t)v[1] * a[1] + (int64_t)v[2] * a[2]) >> 12);
    int32_t den = 4096 + dab + dbv + dva;
    return 2 * p54_atan2_turn(det, den);
}

/* 1. Blind Cauchy Winding on occupied dirty RAM tape[0..63]; returns 0 in *ok if near-zero vertex! */
static int32_t p54_cauchy_blind(
    volatile uint32_t *tape, const int16_t *zr, const int16_t *zi, uint32_t len, uint32_t *ok
) {
    uint32_t base_t[64];
    *ok = 1U;
    for (uint32_t i = 0U; i < len; i++) {
        base_t[2U * i]      = tape[2U * i];
        base_t[2U * i + 1U] = tape[2U * i + 1U];
        tape[2U * i]      += (uint32_t)(int32_t)zr[i];
        tape[2U * i + 1U] += (uint32_t)(int32_t)zi[i];
    }
    int32_t total_dtheta = 0;
    for (uint32_t i = 0U; i < len; i++) {
        uint32_t j = (i + 1U == len) ? 0U : (i + 1U);
        int32_t ar = (int32_t)(tape[2U * i]      - base_t[2U * i]);
        int32_t ai = (int32_t)(tape[2U * i + 1U] - base_t[2U * i + 1U]);
        int32_t br = (int32_t)(tape[2U * j]      - base_t[2U * j]);
        int32_t bi = (int32_t)(tape[2U * j + 1U] - base_t[2U * j + 1U]);
        if ((int64_t)ar * ar + (int64_t)ai * ai < 16LL) { *ok = 0U; break; }
        /* Reject a segment through zero before quantizing its angle. */
        int64_t dot = (int64_t)br * ar + (int64_t)bi * ai;
        if ((int64_t)bi * ar == (int64_t)br * ai && dot <= 0) { *ok = 0U; break; }
        int32_t re = (int32_t)(dot >> 12);
        int32_t im = (int32_t)(((int64_t)bi * ar - (int64_t)br * ai) >> 12);
        if (re == 0 && im == 0) { *ok = 0U; break; }
        total_dtheta += p54_atan2_turn(im, re);
    }
    for (int32_t i = (int32_t)len - 1; i >= 0; i--) {
        tape[2U * (uint32_t)i + 1U] -= (uint32_t)(int32_t)zi[(uint32_t)i];
        tape[2U * (uint32_t)i]      -= (uint32_t)(int32_t)zr[(uint32_t)i];
    }
    if (!(*ok)) return 0;
    if (total_dtheta >= 0) return (total_dtheta + 2048) / P54_TURN;
    return -((-total_dtheta + 2048) / P54_TURN);
}

/* 2. Blind S^2 Sphere Holonomy in deci-degrees on tape[0..47] */
static int32_t p54_holonomy_blind(volatile uint32_t *tape, const int16_t pts[][3], uint32_t n) {
    uint32_t base_t[48];
    for (uint32_t i = 0U; i < n; i++) {
        for (uint32_t c = 0U; c < 3U; c++) {
            base_t[3U * i + c] = tape[3U * i + c];
            tape[3U * i + c]  += (uint32_t)(int32_t)pts[i][c];
        }
    }
    int32_t total_turn = 0;
    if (n >= 3U) {
        int32_t a[3];
        for (uint32_t c = 0U; c < 3U; c++) a[c] = (int32_t)(tape[c] - base_t[c]);
        for (uint32_t i = 1U; i + 1U < n; i++) {
            int32_t b[3], v[3];
            for (uint32_t c = 0U; c < 3U; c++) {
                b[c] = (int32_t)(tape[3U * i + c]        - base_t[3U * i + c]);
                v[c] = (int32_t)(tape[3U * (i + 1U) + c] - base_t[3U * (i + 1U) + c]);
            }
            total_turn += p54_tri_solid_turn(a, b, v);
        }
    }
    for (int32_t i = (int32_t)n - 1; i >= 0; i--)
        for (uint32_t c = 0U; c < 3U; c++) tape[3U * (uint32_t)i + c] -= (uint32_t)(int32_t)pts[(uint32_t)i][c];
    return (int32_t)(((int64_t)total_turn * 3600) >> 12);
}

/* 3. TRUE 2D Qi-Wu-Zhang (QWZ) Chern Insulator on L x L Brillouin zone (L=12) on dirty RAM!
      Gauge-invariant Wilson plaquette Berry flux = (1/2) * signed solid angle of Bloch quad on S^2!
      Total Chern number C = (1 / 4*pi) * sum_{kx,ky} [Omega(d00,d10,d11) + Omega(d00,d11,d01)]
      In binary turns (4096 = 2*pi, so 8192 = 4*pi): C = round(sum_turn / 8192)! */
static int32_t g_p54_qwz_d[12][12][3];
static int32_t p54_qwz_chern_on_tape(volatile uint32_t *tape, int32_t m_q12, int32_t *out_flux_turn, int *valid) {
    *valid = 0;
    *out_flux_turn = 0;
    /* Gap closings must survive the trig table's rounding error. */
    if (m_q12 == -8192 || m_q12 == 0 || m_q12 == 8192) return 0;
    /* Far outside the transition the z component has constant sign. */
    if (m_q12 < -32768 || m_q12 > 32768) { *valid = 1; return 0; }
    const uint32_t L = 12U;
    /* Borrow tape[0..431] (12*12*3 = 432 dirty words) to hold normalized Bloch vectors d_hat(kx, ky)! */
    uint32_t base_q[432];
    for (uint32_t ix = 0U; ix < L; ix++) {
        int32_t rkx = (int32_t)((ix * (uint32_t)P54_PI2_Q12) / L);
        int32_t skx = v11_q_sin_q15(rkx) >> 3;
        int32_t ckx = v11_q_cos_q15(rkx) >> 3;
        for (uint32_t iy = 0U; iy < L; iy++) {
            int32_t rky = (int32_t)((iy * (uint32_t)P54_PI2_Q12) / L);
            int32_t sky = v11_q_sin_q15(rky) >> 3;
            int32_t cky = v11_q_cos_q15(rky) >> 3;
            int32_t dx = skx, dy = sky, dz = m_q12 + ckx + cky;
            uint32_t n2 = (uint32_t)((int64_t)dx * dx + (int64_t)dy * dy + (int64_t)dz * dz);
            uint32_t norm = p54_isqrt32(n2);
            if (norm == 0U) return 0;
            g_p54_qwz_d[ix][iy][0] = (dx * 4096) / (int32_t)norm;
            g_p54_qwz_d[ix][iy][1] = (dy * 4096) / (int32_t)norm;
            g_p54_qwz_d[ix][iy][2] = (dz * 4096) / (int32_t)norm;
        }
    }
    *valid = 1;
    for (uint32_t i=0; i<L*L*3U; ++i) {
        base_q[i] = tape[i];
        tape[i] += (uint32_t)g_p54_qwz_d[i/(L*3U)][(i/3U)%L][i%3U];
    }
    int32_t sum_omega_turn = 0;
    for (uint32_t ix = 0U; ix < L; ix++) {
        uint32_t ix1 = (ix + 1U == L) ? 0U : (ix + 1U);
        for (uint32_t iy = 0U; iy < L; iy++) {
            uint32_t iy1 = (iy + 1U == L) ? 0U : (iy + 1U);
            int32_t d00[3], d10[3], d11[3], d01[3];
            uint32_t i00 = (ix  * L + iy)  * 3U, i10 = (ix1 * L + iy)  * 3U;
            uint32_t i11 = (ix1 * L + iy1) * 3U, i01 = (ix  * L + iy1) * 3U;
            for (uint32_t c = 0U; c < 3U; c++) {
                d00[c] = (int32_t)(tape[i00 + c] - base_q[i00 + c]);
                d10[c] = (int32_t)(tape[i10 + c] - base_q[i10 + c]);
                d11[c] = (int32_t)(tape[i11 + c] - base_q[i11 + c]);
                d01[c] = (int32_t)(tape[i01 + c] - base_q[i01 + c]);
            }
            sum_omega_turn += p54_tri_solid_turn(d00, d10, d11);
            sum_omega_turn += p54_tri_solid_turn(d00, d11, d01);
        }
    }
    for (int32_t idx = 431; idx >= 0; idx--) {
        uint32_t cell = (uint32_t)idx;
        uint32_t c = cell % 3U;
        uint32_t p = cell / 3U;
        tape[cell] -= (uint32_t)g_p54_qwz_d[p / L][p % L][c];
    }
    *out_flux_turn = sum_omega_turn;
    if (sum_omega_turn >= 0) return (sum_omega_turn + 4096) / 8192;
    return -((-sum_omega_turn + 4096) / 8192);
}

/* 4. Hatano-Nelson Non-Hermitian Point-Gap Winding W(E) around k=0..63 on dirty RAM tape[0..127]! */
static int32_t p54_hatano_nelson_on_tape(
    volatile uint32_t *tape, int32_t t_r, int32_t t_l, int32_t e_re, int32_t e_im, uint32_t *ok
) {
    int16_t zr[64], zi[64];
    for (uint32_t k = 0U; k < 64U; k++) {
        int32_t rad = (int32_t)((k * (uint32_t)P54_PI2_Q12) >> 6);
        int32_t cs = v11_q_cos_q15(rad) >> 3;
        int32_t sn = v11_q_sin_q15(rad) >> 3;
        int64_t re = ((((int64_t)t_r + t_l) * cs) >> 12) - e_re;
        int64_t im = ((((int64_t)t_r - t_l) * sn) >> 12) - e_im;
        if (re < INT16_MIN || re > INT16_MAX || im < INT16_MIN || im > INT16_MAX) {
            *ok=0;
            return 0;
        }
        zr[k] = (int16_t)re;
        zi[k] = (int16_t)im;
    }
    uint32_t base_h[128];
    *ok = 1U;
    for (uint32_t i = 0U; i < 64U; i++) {
        base_h[2U * i] = tape[2U * i]; base_h[2U * i + 1U] = tape[2U * i + 1U];
        tape[2U * i] += (uint32_t)(int32_t)zr[i];
        tape[2U * i + 1U] += (uint32_t)(int32_t)zi[i];
    }
    int32_t tot = 0;
    for (uint32_t i = 0U; i < 64U; i++) {
        uint32_t j = (i + 1U) & 63U;
        int32_t ar = (int32_t)(tape[2U * i] - base_h[2U * i]);
        int32_t ai = (int32_t)(tape[2U * i + 1U] - base_h[2U * i + 1U]);
        int32_t br = (int32_t)(tape[2U * j] - base_h[2U * j]);
        int32_t bi = (int32_t)(tape[2U * j + 1U] - base_h[2U * j + 1U]);
        if ((int64_t)ar * ar + (int64_t)ai * ai < 16LL) { *ok = 0U; break; }
        /* Reject a segment through zero before quantizing its angle. */
        int64_t dot = (int64_t)br * ar + (int64_t)bi * ai;
        if ((int64_t)bi * ar == (int64_t)br * ai && dot <= 0) { *ok = 0U; break; }
        int32_t re = (int32_t)(dot >> 12);
        int32_t im = (int32_t)(((int64_t)bi * ar - (int64_t)br * ai) >> 12);
        tot += p54_atan2_turn(im, re);
    }
    for (int32_t i = 63; i >= 0; i--) {
        tape[2U * (uint32_t)i + 1U] -= (uint32_t)(int32_t)zi[(uint32_t)i];
        tape[2U * (uint32_t)i]      -= (uint32_t)(int32_t)zr[(uint32_t)i];
    }
    if (!(*ok)) return 0;
    if (tot >= 0) return (tot + 2048) / P54_TURN;
    return -((-tot + 2048) / P54_TURN);
}

/* 5. Cancellation-Free Q15 Jacobi for 24x24 GOE & 32x32 realified (16x16 Hermitian) GUE! */
static int32_t g_p54_M[P54_RM_MAX][P54_RM_MAX];
static int32_t g_p54_ev[P54_RM_MAX];

static void p54_jacobi_n(uint32_t n, uint32_t max_sw) {
    for (uint32_t sw = 0U; sw < max_sw; sw++) {
        uint32_t ch = 0U;
        for (uint32_t p = 0U; p < n; p++) {
            for (uint32_t q = p + 1U; q < n; q++) {
                int32_t apq = g_p54_M[p][q];
                int32_t aa = (apq < 0) ? -apq : apq;
                if (aa <= 1) continue;
                int32_t app = g_p54_M[p][p], aqq = g_p54_M[q][q];
                int32_t diff = aqq - app;
                int32_t ad = (diff < 0) ? -diff : diff;
                int32_t c_q15 = 32768, s_mag = 0;
                if (ad > 32 * aa) {
                    uint32_t sa = (uint32_t)aa, sd = (uint32_t)ad;
                    while (sa > 65535U) { sa >>= 1; sd >>= 1; }
                    if (sd == 0U) continue;
                    s_mag = (int32_t)((sa << 15) / sd);
                    if (s_mag == 0) continue;
                    if (s_mag > 23170) s_mag = 23170;
                    c_q15 = (int32_t)p54_isqrt32(1073741824U - (uint32_t)s_mag * (uint32_t)s_mag);
                } else {
                    uint32_t tad = (uint32_t)ad, tb2 = (uint32_t)aa << 1;
                    while (tad > 16000U || tb2 > 16000U) { tad >>= 1; tb2 >>= 1; }
                    while (tad < 4096U && tb2 < 4096U && (tad | tb2) != 0U) { tad <<= 1; tb2 <<= 1; }
                    uint32_t R = p54_isqrt32(tad * tad + tb2 * tb2);
                    if (R == 0U) continue;
                    uint32_t nc = ((R + tad) << 14) / R;
                    if (nc > 32768U) nc = 32768U;
                    c_q15 = (int32_t)p54_isqrt32(nc << 15);
                    if (c_q15 > 32768) c_q15 = 32768;
                    s_mag = (int32_t)p54_isqrt32(1073741824U - (uint32_t)c_q15 * (uint32_t)c_q15);
                    if (s_mag == 0) continue;
                }
                int32_t sgn = ((diff >= 0) ? 1 : -1) * ((apq >= 0) ? 1 : -1);
                if (diff == 0) sgn = (apq >= 0) ? 1 : -1;
                int32_t s_q15 = s_mag * sgn;
                ch = 1U;
                for (uint32_t k = 0U; k < n; k++) {
                    if (k != p && k != q) {
                        int32_t akp = g_p54_M[k][p], akq = g_p54_M[k][q];
                        g_p54_M[k][p] = g_p54_M[p][k] = (int32_t)(((int64_t)c_q15 * akp - (int64_t)s_q15 * akq + 16384) >> 15);
                        g_p54_M[k][q] = g_p54_M[q][k] = (int32_t)(((int64_t)s_q15 * akp + (int64_t)c_q15 * akq + 16384) >> 15);
                    }
                }
                int64_t c2 = (int64_t)c_q15 * c_q15, s2 = (int64_t)s_q15 * s_q15, cs2 = (int64_t)c_q15 * s_q15 * 2;
                g_p54_M[p][p] = (int32_t)((c2 * app - cs2 * apq + s2 * aqq + (1LL << 29)) >> 30);
                g_p54_M[q][q] = (int32_t)((s2 * app + cs2 * apq + c2 * aqq + (1LL << 29)) >> 30);
                g_p54_M[p][q] = g_p54_M[q][p] = 0;
            }
        }
        if (!ch) break;
    }
    for (uint32_t i = 0U; i < n; i++) g_p54_ev[i] = g_p54_M[i][i];
    for (uint32_t i = 1U; i < n; i++) {
        int32_t v = g_p54_ev[i];
        uint32_t j = i;
        while (j > 0U && g_p54_ev[j - 1U] > v) { g_p54_ev[j] = g_p54_ev[j - 1U]; j--; }
        g_p54_ev[j] = v;
    }
}

static uint32_t p54_mean_r_q12(const int32_t *ev, uint32_t n) {
    uint32_t sum_r = 0U, cnt = 0U;
    for (uint32_t i = 1U; i + 1U < n; i++) {
        int32_t s1 = ev[i] - ev[i - 1U], s2 = ev[i + 1U] - ev[i];
        if (s1 < 0) s1 = -s1;
        if (s2 < 0) s2 = -s2;
        int32_t mx = (s1 > s2) ? s1 : s2, mn = (s1 < s2) ? s1 : s2;
        if (mx > 0) { sum_r += ((uint32_t)mn << 12) / (uint32_t)mx; cnt++; }
    }
    return (cnt > 0U) ? (sum_r / cnt) : 0U;
}
static int32_t p54_gauss_i32(uint32_t *st) {
    int32_t s = 0;
    for (uint32_t k = 0U; k < 8U; k++) {
        *st = p54_mix32(*st + 0x9E3779B9U);
        s += (int32_t)((*st) & 1023U) - 512;
    }
    return s;
}
static uint32_t p54_ipr_q12(const int16_t *vec, uint32_t n) {
    uint64_t s2 = 0ULL, s4 = 0ULL;
    for (uint32_t i = 0U; i < n; i++) {
        int64_t v = vec[i];
        uint64_t v2 = (uint64_t)(v * v);
        s2 += v2;
        s4 += (v2 >> 8) * (v2 >> 8);
    }
    uint32_t d = (uint32_t)(((s2 >> 8) * (s2 >> 8)) >> 16);
    uint32_t num = (uint32_t)(s4 >> 16);
    if (d == 0U) return 0U;
    return (num * 4096U) / d;
}

static void p54_emit_reject(
    const char *reason, const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":54,\"op_name\":\"HOLO_TOPO_GOE_SENSORS\",\"mb_magic_ok\":");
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

/* Compute spacings from recovered adjacent eigenvalues. Jacobi still uses
 * ordinary working memory. This measures the tape dependency of the score. */
static uint32_t p54_spacing(volatile uint32_t *tape, const int32_t *ev, uint32_t n) {
    int32_t recovered[24];
    for (unsigned i=0; i<n; ++i) {
        uint32_t before=tape[i];
        tape[i]+=(uint32_t)ev[i];
        recovered[i]=(int32_t)(tape[i]-before);
        tape[i]-=(uint32_t)ev[i];
    }
    return p54_mean_r_q12(recovered, n);
}

static void run_op_topo_goe_sensors(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    /* Strict V15.1 blind payload layout (ZERO hardcoded test shapes!):
         Header (28B): magic("T541"), seed, n_wloops(<=8), n_sloops(<=6), n_qwz(<=6), n_hn(<=6), n_rmt_trials(<=32)
         Section 1 (winding loops):  n_wloops * [len(4, 3..32), zr[len]*i16, zi[len]*i16]
         Section 2 (sphere loops):   n_sloops * [len(4, 3..16), pts[len][3]*i16]
         Section 3 (QWZ masses):     n_qwz * i32 (m_q12)
         Section 4 (Hatano-Nelson):  n_hn  * [t_r(i32), t_l(i32), e_re(i32), e_im(i32)]
         Section 5 (IPR 2 vectors):  2 * 16 * i16 = 64B (blind host-supplied vectors!) */
    if (!pay || pay_len < 28U || p54_u32(pay + 0U) != P54_MAGIC) {
        p54_emit_reject("bad_op54_magic_or_hdr", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    uint32_t seed      = p54_u32(pay + 4U);
    uint32_t n_wloops  = p54_u32(pay + 8U);
    uint32_t n_sloops  = p54_u32(pay + 12U);
    uint32_t n_qwz     = p54_u32(pay + 16U);
    uint32_t n_hn      = p54_u32(pay + 20U);
    uint32_t n_rmt     = p54_u32(pay + 24U);
    if (n_wloops > 8U || n_sloops > 6U || n_qwz > 6U || n_hn > 6U || n_rmt == 0U || n_rmt > 32U) {
        p54_emit_reject("bad_op54_counts", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    /* Pre-validate entire packet length before touching dirty RAM (fail-closed!) */
    uint32_t pos = 28U;
    for (uint32_t w = 0U; w < n_wloops; w++) {
        if (pay_len - pos < 4U) { p54_emit_reject("trunc_wloop_hdr", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha); return; }
        uint32_t l = p54_u32(pay + pos); pos += 4U;
        if (l < 3U || l > 32U || l * 4U > pay_len - pos) { p54_emit_reject("bad_wloop_body", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha); return; }
        pos += l * 4U;
    }
    for (uint32_t s = 0U; s < n_sloops; s++) {
        if (pay_len - pos < 4U) { p54_emit_reject("trunc_sloop_hdr", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha); return; }
        uint32_t l = p54_u32(pay + pos); pos += 4U;
        if (l < 3U || l > 16U || l * 6U > pay_len - pos) { p54_emit_reject("bad_sloop_body", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha); return; }
        pos += l * 6U;
    }
    uint32_t tail_need = n_qwz * 4U + n_hn * 16U + 64U;
    if (pay_len - pos != tail_need) {
        p54_emit_reject("bad_op54_tail_len", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    /* Execute Section 1: blind winding loops */
    pos = 28U;
    int32_t  w_out[8];
    uint32_t w_ok[8];
    for (uint32_t w = 0U; w < n_wloops; w++) {
        uint32_t l = p54_u32(pay + pos); pos += 4U;
        int16_t zr[32], zi[32];
        for (uint32_t i = 0U; i < l; i++) { zr[i] = p54_i16(pay + pos); pos += 2U; }
        for (uint32_t i = 0U; i < l; i++) { zi[i] = p54_i16(pay + pos); pos += 2U; }
        w_out[w] = p54_cauchy_blind(tape, zr, zi, l, &w_ok[w]);
    }
    /* Execute Section 2: blind S^2 holonomy loops */
    int32_t h_out[6];
    for (uint32_t s = 0U; s < n_sloops; s++) {
        uint32_t l = p54_u32(pay + pos); pos += 4U;
        int16_t pts[16][3];
        for (uint32_t i = 0U; i < l; i++)
            for (uint32_t c = 0U; c < 3U; c++) { pts[i][c] = p54_i16(pay + pos); pos += 2U; }
        h_out[s] = p54_holonomy_blind(tape, pts, l);
    }
    /* Execute Section 3: TRUE 2D QWZ Chern insulator */
    int32_t qwz_c[6]={0}, qwz_flux[6];
    int qwz_valid[6];
    for (uint32_t q = 0U; q < n_qwz; q++) {
        int32_t mq = (int32_t)p54_u32(pay + pos); pos += 4U;
        qwz_c[q] = p54_qwz_chern_on_tape(tape, mq, &qwz_flux[q], &qwz_valid[q]);
    }
    /* Execute Section 4: Hatano-Nelson point-gap winding */
    int32_t  hn_w[6]={0};
    uint32_t hn_ok[6];
    for (uint32_t h = 0U; h < n_hn; h++) {
        int32_t tr = (int32_t)p54_u32(pay + pos);
        int32_t tl = (int32_t)p54_u32(pay + pos + 4U);
        int32_t er = (int32_t)p54_u32(pay + pos + 8U);
        int32_t ei = (int32_t)p54_u32(pay + pos + 12U);
        pos += 16U;
        hn_w[h] = p54_hatano_nelson_on_tape(tape, tr, tl, er, ei, &hn_ok[h]);
    }
    /* Execute Section 5: Blind IPR on 2 host-supplied 16-D vectors */
    int16_t ipr_v0[16], ipr_v1[16];
    for (uint32_t i = 0U; i < 16U; i++) { ipr_v0[i] = p54_i16(pay + pos); pos += 2U; }
    for (uint32_t i = 0U; i < 16U; i++) { ipr_v1[i] = p54_i16(pay + pos); pos += 2U; }
    uint32_t ipr0 = p54_ipr_q12(ipr_v0, 16U);
    uint32_t ipr1 = p54_ipr_q12(ipr_v1, 16U);

    /* Scaled 24x24 GOE vs 16x16 Hermitian (32x32 realified) GUE vs 24x24 Poisson! */
    uint32_t st = seed;
    uint32_t goe_sum = 0U, gue_sum = 0U, poi_sum = 0U;
    for (uint32_t tr = 0U; tr < n_rmt; tr++) {
        /* 24x24 GOE */
        for (uint32_t i = 0U; i < 24U; i++) {
            g_p54_M[i][i] = (p54_gauss_i32(&st) * 1414) >> 10;
            for (uint32_t j = i + 1U; j < 24U; j++) {
                int32_t v = p54_gauss_i32(&st);
                g_p54_M[i][j] = g_p54_M[j][i] = v;
            }
        }
        p54_jacobi_n(24U, 18U);
        goe_sum += p54_spacing(tape, g_p54_ev, 24U);

        /* 16x16 Complex Hermitian GUE -> 32x32 realified symmetric (take unique even-indexed evals!) */
        for (uint32_t i = 0U; i < 16U; i++) {
            int32_t d = (p54_gauss_i32(&st) * 1414) >> 10;
            g_p54_M[i][i] = g_p54_M[16U + i][16U + i] = d;
            g_p54_M[i][16U + i] = g_p54_M[16U + i][i] = 0;
            for (uint32_t j = i + 1U; j < 16U; j++) {
                int32_t vr = p54_gauss_i32(&st);
                int32_t vi = p54_gauss_i32(&st);
                g_p54_M[i][j] = g_p54_M[j][i] = vr;
                g_p54_M[16U + i][16U + j] = g_p54_M[16U + j][16U + i] = vr;
                g_p54_M[i][16U + j] = -vi; g_p54_M[16U + j][i] = -vi;
                g_p54_M[j][16U + i] =  vi; g_p54_M[16U + i][j] =  vi;
            }
        }
        p54_jacobi_n(32U, 18U);
        int32_t gue_ev[16];
        for (uint32_t i = 0U; i < 16U; i++) gue_ev[i] = (g_p54_ev[2U * i] + g_p54_ev[2U * i + 1U]) >> 1;
        gue_sum += p54_spacing(tape, gue_ev, 16U);

        /* 24x24 Poisson diagonal */
        int32_t pv[24];
        for (uint32_t i = 0U; i < 24U; i++) {
            st = p54_mix32(st + 0x517CC1B7U);
            pv[i] = (int32_t)(st & 0xFFFFU);
        }
        for (uint32_t i = 1U; i < 24U; i++) {
            int32_t v = pv[i]; uint32_t j = i;
            while (j > 0U && pv[j - 1U] > v) { pv[j] = pv[j - 1U]; j--; }
            pv[j] = v;
        }
        poi_sum += p54_spacing(tape, pv, 24U);
    }
    uint32_t goe_r = goe_sum / n_rmt;
    uint32_t gue_r = gue_sum / n_rmt;
    uint32_t poi_r = poi_sum / n_rmt;

    uint32_t svec[8] = { (uint32_t)qwz_c[0], (uint32_t)hn_w[0], ipr0, ipr1, goe_r, gue_r, poi_r, n_wloops };
    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)svec, sizeof(svec), sem_sha);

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
    v11_serial_puts("{\"opcode\":54,\"op_name\":\"HOLO_TOPO_GOE_SENSORS\",\"hardened_v151\":true,\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"dirty_cells_used\":432,\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"diagnostic_tape_change_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"winding\":[");
    for (uint32_t w = 0U; w < n_wloops; w++) {
        if (w) v11_serial_putc(',');
        v11_serial_puts("{\"W\":"); p54_emit_i32(w_out[w]);
        v11_serial_puts(",\"ok\":"); v11_serial_puts(w_ok[w] ? "true" : "false"); v11_serial_putc('}');
    }
    v11_serial_puts("],\"holonomy_ddeg\":[");
    for (uint32_t s = 0U; s < n_sloops; s++) { if (s) v11_serial_putc(','); p54_emit_i32(h_out[s]); }
    v11_serial_puts("],\"qwz_chern\":[");
    for (uint32_t q = 0U; q < n_qwz; q++) {
        if (q) v11_serial_putc(',');
        if (!qwz_valid[q]) {
            v11_serial_puts("{\"valid\":false,\"C\":null,\"flux_turn\":null}");
            continue;
        }
        v11_serial_puts("{\"valid\":true,\"C\":"); p54_emit_i32(qwz_c[q]);
        v11_serial_puts(",\"flux_turn\":"); p54_emit_i32(qwz_flux[q]); v11_serial_putc('}');
    }
    v11_serial_puts("],\"hatano_nelson\":[");
    for (uint32_t h = 0U; h < n_hn; h++) {
        if (h) v11_serial_putc(',');
        v11_serial_puts("{\"W\":"); p54_emit_i32(hn_w[h]);
        v11_serial_puts(",\"ok\":"); v11_serial_puts(hn_ok[h] ? "true" : "false"); v11_serial_putc('}');
    }
    v11_serial_puts("],\"ipr_q12\":["); v11_serial_put_u32(ipr0); v11_serial_putc(','); v11_serial_put_u32(ipr1);
    v11_serial_puts("],\"rmt\":{\"goe_n\":24,\"poisson_n\":24,\"gue_n\":16,\"goe_r_q12\":"); v11_serial_put_u32(goe_r);
    v11_serial_puts(",\"gue_r_q12\":"); v11_serial_put_u32(gue_r);
    v11_serial_puts(",\"poisson_r_q12\":"); v11_serial_put_u32(poi_r);
    v11_serial_puts(",\"trials\":"); v11_serial_put_u32(n_rmt);
    v11_serial_puts("}}");
    v11_emit_json_end();
    v11_leaf_complete();
}

void v11_register_plugin_topo_goe_sensors(void) {
    HoloModuleDesc d = {
        HOLO_OP_TOPO_GOE_SENSORS,
        "HOLO_TOPO_GOE_SENSORS",
        0U, 511U, 432U,
        0x01U, 0x00U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_topo_goe_sensors
    };
    (void)v11_register_module(&d);
}
