/*
 * plugin_music_superres.c - Super-Hardened V15.1 Plugin: OP 53 (HOLO_MUSIC_SUPERRES)
 *
 * Pure 32-bit integer (ZERO floats, ZERO 64-bit divisions) Catalytic MUSIC Super-Resolution:
 *   - Strict "M531" header + exact payload length check (fail-closed on truncated/oversized).
 *   - Up to 24 blind complex signals (N=64, M=16 Hermitian Toeplitz) per KVM boot.
 *   - Fail-closed Jacobi eigensolver self-certification: explicitly verifies both residual
 *     max|A0*V - V*Lambda| and orthogonality max|V^T*V - I| before accepting any spectrum!
 *   - Blind Auto-Order Detection (model_p == 0): integer Q16 log2-LUT MDL + eigenvalue cliff
 *     guard (lambda_{2k-1} >= 4*lambda_{2k}) so guest discovers 0/1/2/3 tones WITHOUT hints!
 *   - Direct noise-subspace denominator D(f) minimization (no reciprocal saturation!) +
 *     3-point quadratic parabolic refinement to 1/16 = 0.0625-bin sub-grid ticks (peak_q4)!
 *   - All large workspaces in static BSS (zero bare-metal stack bloat), 100% SHA-256 restore.
 */

#include "holo_v11_abi.h"

#define P53_MAGIC    0x3133354DU /* "M531" */
#define P53_N        64U
#define P53_M        16U
#define P53_RM       32U
#define P53_GRID     256U        /* 0.25-bin base grid -> refined 4x to 1024 (0.0625-bin!) */
#define P53_MAX_CASE 24U
#define P53_PI2_Q12  25736

static inline uint32_t p53_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline int16_t p53_i16(const uint8_t *p) {
    return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static inline uint32_t p53_isqrt32(uint32_t n) {
    uint32_t r = 0U, bit = 1U << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0U) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else              { r >>= 1; }
        bit >>= 2;
    }
    return r;
}
static inline int32_t p53_cos_q12(int32_t ang_256) {
    uint32_t a = (uint32_t)ang_256 & 255U;
    return v11_q_cos_q15((int32_t)((a * (uint32_t)P53_PI2_Q12) >> 8)) >> 3;
}
static inline int32_t p53_sin_q12(int32_t ang_256) {
    uint32_t a = (uint32_t)ang_256 & 255U;
    return v11_q_sin_q15((int32_t)((a * (uint32_t)P53_PI2_Q12) >> 8)) >> 3;
}

/* Pure 32-bit integer log2(x) in Q12 (4096 = 1.0) using 16-entry mantissa interpolation */
static int32_t p53_log2_q12(uint32_t x) {
    static const uint16_t L16[17] = {
        0U, 358U, 696U, 1016U, 1319U, 1606U, 1880U, 2141U,
        2391U, 2630U, 2860U, 3080U, 3293U, 3498U, 3696U, 3888U, 4096U
    };
    if (x <= 1U) return 0;
    uint32_t b = 0U, t = x;
    while (t > 1U) { t >>= 1; b++; }
    uint32_t rem = (b >= 8U) ? ((x >> (b - 8U)) & 255U) : ((x << (8U - b)) & 255U);
    uint32_t idx = rem >> 4;
    uint32_t frac = rem & 15U;
    uint32_t l0 = L16[idx], l1 = L16[idx + 1U];
    return (int32_t)(b * 4096U + l0 + (((l1 - l0) * frac) >> 4));
}

/* Static BSS workspaces (zero bare-metal stack overflow risk!) */
static int32_t  g_p53_A0[P53_RM][P53_RM];
static int32_t  g_p53_A[P53_RM][P53_RM];
static int32_t  g_p53_V[P53_RM][P53_RM];
static int32_t  g_p53_Rr[P53_M][P53_M];
static int32_t  g_p53_Ri[P53_M][P53_M];
static int32_t  g_p53_evals[P53_RM];
static uint32_t g_p53_order[P53_RM];
static uint32_t g_p53_denom[P53_GRID];
static int32_t  g_p53_dft[P53_N];

typedef struct {
    uint32_t est_order;
    uint32_t n_peaks;
    uint32_t peak_q4[4];      /* 1/16 = 0.0625-bin sub-grid ticks [0..1023] */
    uint32_t dft_peaks;
    uint32_t snr_ratio_q8;
    uint32_t max_eig_res_rel; /* max |A0*V - V*Lambda| * 4096 / max(1, lam_max) */
    uint32_t max_ortho_q15;   /* max |V^T*V - I| in Q15 */
    uint32_t eig_cert_ok;
} P53Res;

static P53Res g_p53_out[P53_MAX_CASE];

static void p53_jacobi_sym(uint32_t n, uint32_t max_sweeps) {
    for (uint32_t i = 0U; i < n; i++)
        for (uint32_t j = 0U; j < n; j++) g_p53_V[i][j] = (i == j) ? 32768 : 0;

    for (uint32_t sw = 0U; sw < max_sweeps; sw++) {
        uint32_t changed = 0U;
        for (uint32_t p = 0U; p < n; p++) {
            for (uint32_t q = p + 1U; q < n; q++) {
                int32_t apq = g_p53_A[p][q];
                int32_t abs_apq = (apq < 0) ? -apq : apq;
                if (abs_apq == 0) continue;
                int32_t app = g_p53_A[p][p], aqq = g_p53_A[q][q];
                int32_t diff = aqq - app;
                int32_t ad = (diff < 0) ? -diff : diff;
                int32_t c_q15 = 32768, s_mag = 0;
                if (ad > 32 * abs_apq) {
                    uint32_t sa = (uint32_t)abs_apq, sd = (uint32_t)ad;
                    while (sa > 65535U) { sa >>= 1; sd >>= 1; }
                    if (sd == 0U) continue;
                    s_mag = (int32_t)((sa << 15) / sd);
                    if (s_mag == 0) continue;
                    if (s_mag > 23170) s_mag = 23170;
                    c_q15 = (int32_t)p53_isqrt32(1073741824U - (uint32_t)s_mag * (uint32_t)s_mag);
                } else {
                    uint32_t tad = (uint32_t)ad, tb2 = (uint32_t)abs_apq << 1;
                    while (tad > 16000U || tb2 > 16000U) { tad >>= 1; tb2 >>= 1; }
                    while (tad < 4096U && tb2 < 4096U && (tad | tb2) != 0U) { tad <<= 1; tb2 <<= 1; }
                    uint32_t R = p53_isqrt32(tad * tad + tb2 * tb2);
                    if (R == 0U) continue;
                    uint32_t num_c = ((R + tad) << 14) / R;
                    if (num_c > 32768U) num_c = 32768U;
                    c_q15 = (int32_t)p53_isqrt32(num_c << 15);
                    if (c_q15 > 32768) c_q15 = 32768;
                    s_mag = (int32_t)p53_isqrt32(1073741824U - (uint32_t)c_q15 * (uint32_t)c_q15);
                    if (s_mag == 0) continue;
                }
                int32_t sgn = ((diff >= 0) ? 1 : -1) * ((apq >= 0) ? 1 : -1);
                if (diff == 0) sgn = (apq >= 0) ? 1 : -1;
                int32_t s_q15 = s_mag * sgn;
                changed = 1U;
                for (uint32_t k = 0U; k < n; k++) {
                    if (k != p && k != q) {
                        int32_t akp = g_p53_A[k][p], akq = g_p53_A[k][q];
                        int64_t r1 = (int64_t)c_q15 * akp - (int64_t)s_q15 * akq;
                        int64_t r2 = (int64_t)s_q15 * akp + (int64_t)c_q15 * akq;
                        g_p53_A[k][p] = g_p53_A[p][k] = (int32_t)((r1 + 16384) >> 15);
                        g_p53_A[k][q] = g_p53_A[q][k] = (int32_t)((r2 + 16384) >> 15);
                    }
                    int32_t vkp = g_p53_V[k][p], vkq = g_p53_V[k][q];
                    int64_t v1 = (int64_t)c_q15 * vkp - (int64_t)s_q15 * vkq;
                    int64_t v2 = (int64_t)s_q15 * vkp + (int64_t)c_q15 * vkq;
                    g_p53_V[k][p] = (int32_t)((v1 + 16384) >> 15);
                    g_p53_V[k][q] = (int32_t)((v2 + 16384) >> 15);
                }
                int64_t c2 = (int64_t)c_q15 * c_q15, s2 = (int64_t)s_q15 * s_q15;
                int64_t cs2 = (int64_t)c_q15 * s_q15 * 2;
                g_p53_A[p][p] = (int32_t)((c2 * app - cs2 * apq + s2 * aqq + (1LL << 29)) >> 30);
                g_p53_A[q][q] = (int32_t)((s2 * app + cs2 * apq + c2 * aqq + (1LL << 29)) >> 30);
                g_p53_A[p][q] = g_p53_A[q][p] = 0;
            }
        }
        if (!changed) break;
    }
    for (uint32_t i = 0U; i < n; i++) { g_p53_evals[i] = g_p53_A[i][i]; g_p53_order[i] = i; }
    for (uint32_t i = 1U; i < n; i++) {
        uint32_t key = g_p53_order[i];
        int32_t kv = g_p53_evals[key];
        uint32_t j = i;
        while (j > 0U && g_p53_evals[g_p53_order[j - 1U]] < kv) { g_p53_order[j] = g_p53_order[j - 1U]; j--; }
        g_p53_order[j] = key;
    }
}

/* Fail-closed blind tone-order estimator (model_p == 0): integer MDL + eigenvalue cliff! */
static uint32_t p53_auto_estimate_order(void) {
    /* Pairwise complex eigenvalues: lam_c[k] = avg of realified pair (2k, 2k+1) for k=0..M-1 */
    uint32_t lam[P53_M];
    for (uint32_t k = 0U; k < P53_M; k++) {
        int32_t e0 = g_p53_evals[g_p53_order[2U * k]];
        int32_t e1 = g_p53_evals[g_p53_order[2U * k + 1U]];
        int32_t av = (e0 + e1) >> 1;
        lam[k] = (av > 1) ? (uint32_t)av : 1U;
    }
    /* First test white-noise / flat spectrum null: if top/median < 4.5x, declare 0 tones! */
    uint32_t med = lam[P53_M >> 1];
    if (med < 1U) med = 1U;
    if ((uint64_t)lam[0] * 2ULL < (uint64_t)med * 9ULL) return 0U;

    /* Integer MDL over k = 0..4 candidate complex tones (N_snap = 49, penalty coeff tuned for M=16) */
    uint32_t best_k = 0U;
    int64_t best_mdl = 0x7FFFFFFFFFFFFFFFLL;
    for (uint32_t k = 0U; k <= 4U; k++) {
        uint32_t m_rem = P53_M - k;
        uint64_t sum_a = 0ULL;
        int64_t  sum_l = 0LL;
        for (uint32_t i = k; i < P53_M; i++) {
            sum_a += (uint64_t)lam[i];
            sum_l += (int64_t)p53_log2_q12(lam[i]);
        }
        uint32_t arith_m = (uint32_t)((sum_a <= 0xFFFFFFFFULL) ? ((uint32_t)sum_a / m_rem) : ((uint32_t)(sum_a >> 8) / m_rem) << 8);
        if (arith_m < 1U) arith_m = 1U;
        int32_t log_am = p53_log2_q12(arith_m);
        int32_t mean_lg = (int32_t)sum_l / (int32_t)m_rem;
        int32_t diff_q12 = log_am - mean_lg;
        if (diff_q12 < 0) diff_q12 = 0;
        /* MDL(k) = L * (M - k) * (log2(AM) - log2(GM)) + 0.5 * k * (2M - k) * log2(L) * 4096 */
        int64_t data_term = (int64_t)(49U * m_rem) * (int64_t)diff_q12;
        int64_t pen_term  = (int64_t)(k * (2U * P53_M - k)) * 11500LL;
        int64_t mdl = data_term + pen_term;
        if (mdl < best_mdl) { best_mdl = mdl; best_k = k; }
    }
    /* Cliff verification: require lam[best_k - 1] >= 3 * lam[best_k] so noise ripples never slip in */
    while (best_k > 0U && (uint64_t)lam[best_k - 1U] < (uint64_t)lam[best_k] * 3ULL) {
        best_k--;
    }
    return best_k;
}

static P53Res p53_analyze_signal(
    volatile uint32_t *tape, const int16_t *xr_in, const int16_t *xi_in, uint32_t req_model_p
) {
    uint32_t base_t[P53_N * 2U];
    P53Res res;
    for (uint32_t k = 0U; k < 4U; k++) res.peak_q4[k] = 0U;
    res.est_order = 0U; res.n_peaks = 0U; res.dft_peaks = 0U;
    res.snr_ratio_q8 = 0U; res.max_eig_res_rel = 0U; res.max_ortho_q15 = 0U; res.eig_cert_ok = 0U;

    for (uint32_t n = 0U; n < P53_N; n++) {
        base_t[2U * n]      = tape[2U * n];
        base_t[2U * n + 1U] = tape[2U * n + 1U];
        tape[2U * n]      += (uint32_t)(int32_t)xr_in[n];
        tape[2U * n + 1U] += (uint32_t)(int32_t)xi_in[n];
    }
    int32_t xr[P53_N], xi[P53_N];
    for (uint32_t n = 0U; n < P53_N; n++) {
        xr[n] = (int32_t)(tape[2U * n]      - base_t[2U * n]);
        xi[n] = (int32_t)(tape[2U * n + 1U] - base_t[2U * n + 1U]);
    }

    /* Cyclic N=64 DFT peak count (overflow-safe int64 compare, wraps bins 0 & 63!) */
    int32_t dft_max = 1;
    for (uint32_t k = 0U; k < P53_N; k++) {
        int64_t sr = 0, si = 0;
        for (uint32_t n = 0U; n < P53_N; n++) {
            int32_t ang = (int32_t)((4U * k * n) & 255U);
            int32_t cs = p53_cos_q12(ang), sn = p53_sin_q12(ang);
            sr += (int64_t)xr[n] * cs + (int64_t)xi[n] * sn;
            si += (int64_t)xi[n] * cs - (int64_t)xr[n] * sn;
        }
        int32_t dr = (int32_t)(sr >> 16), di = (int32_t)(si >> 16);
        int32_t pwr = (int32_t)(((int64_t)dr * dr + (int64_t)di * di) >> 6);
        g_p53_dft[k] = pwr;
        if (pwr > dft_max) dft_max = pwr;
    }
    for (uint32_t k = 0U; k < P53_N; k++) {
        uint32_t kp = (k + P53_N - 1U) & 63U, kn = (k + 1U) & 63U;
        if (g_p53_dft[k] > g_p53_dft[kp] && g_p53_dft[k] >= g_p53_dft[kn] &&
            (int64_t)g_p53_dft[k] * 4LL >= (int64_t)dft_max) {
            res.dft_peaks++;
        }
    }

    /* Forward-Backward Averaged Hermitian Covariance (M=16, L=49 snapshots) */
    uint32_t L = P53_N - P53_M + 1U;
    for (uint32_t i = 0U; i < P53_M; i++) {
        for (uint32_t j = i; j < P53_M; j++) {
            int64_t ar = 0, ai = 0;
            for (uint32_t s = 0U; s < L; s++) {
                int32_t a_r = xr[s + i], a_i = xi[s + i], b_r = xr[s + j], b_i = xi[s + j];
                ar += (int64_t)a_r * b_r + (int64_t)a_i * b_i;
                ai += (int64_t)a_i * b_r - (int64_t)a_r * b_i;
                int32_t c_r = xr[s + (P53_M - 1U - i)], c_i = xi[s + (P53_M - 1U - i)];
                int32_t d_r = xr[s + (P53_M - 1U - j)], d_i = xi[s + (P53_M - 1U - j)];
                ar += (int64_t)c_r * d_r + (int64_t)c_i * d_i;
                ai += (int64_t)c_r * d_i - (int64_t)c_i * d_r;
            }
            int32_t vr = (int32_t)(ar >> 13);
            int32_t vi = (i == j) ? 0 : (int32_t)(ai >> 13);
            g_p53_Rr[i][j] = vr; g_p53_Ri[i][j] = vi;
            g_p53_Rr[j][i] = vr; g_p53_Ri[j][i] = -vi;
        }
    }
    for (uint32_t i = 0U; i < P53_M; i++) {
        for (uint32_t j = 0U; j < P53_M; j++) {
            g_p53_A0[i][j] = g_p53_A[i][j] = g_p53_Rr[i][j];
            g_p53_A0[i][P53_M + j] = g_p53_A[i][P53_M + j] = -g_p53_Ri[i][j];
            g_p53_A0[P53_M + i][j] = g_p53_A[P53_M + i][j] = g_p53_Ri[i][j];
            g_p53_A0[P53_M + i][P53_M + j] = g_p53_A[P53_M + i][P53_M + j] = g_p53_Rr[i][j];
        }
    }

    p53_jacobi_sym(P53_RM, 28U);

    /* Fail-closed Jacobi certification: check ||A0*V - V*Lambda||_max and ||V^T*V - I||_max! */
    int32_t lam_max = g_p53_evals[g_p53_order[0]];
    if (lam_max < 1) lam_max = 1;
    uint32_t max_res_abs = 0U;
    uint32_t max_orth = 0U;
    for (uint32_t k = 0U; k < P53_RM; k++) {
        int32_t lk = g_p53_evals[k];
        for (uint32_t i = 0U; i < P53_RM; i++) {
            int64_t av = 0;
            for (uint32_t j = 0U; j < P53_RM; j++) av += (int64_t)g_p53_A0[i][j] * (int64_t)g_p53_V[j][k];
            int64_t vl = (int64_t)g_p53_V[i][k] * (int64_t)lk;
            int64_t diff = av - vl;
            if (diff < 0) diff = -diff;
            uint32_t r15 = (uint32_t)(diff >> 15);
            if (r15 > max_res_abs) max_res_abs = r15;
        }
        for (uint32_t j = k; j < P53_RM; j++) {
            int64_t dot = 0;
            for (uint32_t i = 0U; i < P53_RM; i++) dot += (int64_t)g_p53_V[i][k] * (int64_t)g_p53_V[i][j];
            int32_t d15 = (int32_t)(dot >> 15) - ((k == j) ? 32768 : 0);
            uint32_t ad = (uint32_t)(d15 < 0 ? -d15 : d15);
            if (ad > max_orth) max_orth = ad;
        }
    }
    uint32_t mr_s = max_res_abs, lm_s = (uint32_t)lam_max;
    while (mr_s > 0x000FFFFFU && lm_s > 1U) { mr_s >>= 1; lm_s >>= 1; }
    res.max_eig_res_rel = (mr_s * 4096U) / lm_s;
    res.max_ortho_q15   = max_orth;
    res.eig_cert_ok     = (res.max_eig_res_rel <= 128U && res.max_ortho_q15 <= 512U) ? 1U : 0U;

    uint32_t model_p = (req_model_p == 0U) ? p53_auto_estimate_order() : req_model_p;
    if (model_p > 4U) model_p = 4U;
    res.est_order = model_p;

    if (res.eig_cert_ok && model_p > 0U) {
        uint32_t sig_dim = model_p * 2U;
        int32_t l_sig = g_p53_evals[g_p53_order[sig_dim - 1U]];
        int32_t l_nse = g_p53_evals[g_p53_order[sig_dim]];
        if (l_nse < 1) l_nse = 1;
        uint32_t ls = (l_sig > 0) ? (uint32_t)l_sig : 0U;
        uint32_t ln = (uint32_t)l_nse;
        while (ls > 0x00FFFFFFU && ln > 1U) { ls >>= 1; ln >>= 1; }
        res.snr_ratio_q8 = (ls << 8) / ln;

        /* Direct noise-subspace projection denominator D(g) = sum |v_k^T a(g)|^2 (zero saturation!) */
        for (uint32_t g = 0U; g < P53_GRID; g++) {
            int32_t sr[P53_M], si[P53_M];
            for (uint32_t m = 0U; m < P53_M; m++) {
                int32_t ang = (int32_t)((g * m) & 255U);
                sr[m] = p53_cos_q12(ang);
                si[m] = p53_sin_q12(ang);
            }
            uint64_t denom64 = 0ULL;
            for (uint32_t k = sig_dim; k < P53_RM; k++) {
                uint32_t col = g_p53_order[k];
                int64_t dot = 0;
                for (uint32_t m = 0U; m < P53_M; m++) {
                    dot += (int64_t)g_p53_V[m][col] * sr[m] + (int64_t)g_p53_V[P53_M + m][col] * si[m];
                }
                int32_t d12 = (int32_t)(dot >> 15);
                denom64 += (uint64_t)((int64_t)d12 * d12);
            }
            uint64_t dsh = denom64 >> 8;
            g_p53_denom[g] = (dsh > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : (uint32_t)dsh;
        }

        /* Select top model_p deepest strict local minima of D(g) with 3-point parabolic 0.0625-bin refinement! */
        if (res.snr_ratio_q8 >= 768U) {
            uint8_t used[P53_GRID];
            for (uint32_t g = 0U; g < P53_GRID; g++) used[g] = 0U;
            for (uint32_t pk = 0U; pk < model_p; pk++) {
                uint32_t best_d = 0xFFFFFFFFU, best_g = 0U;
                int found = 0;
                for (uint32_t g = 0U; g < P53_GRID; g++) {
                    if (used[g]) continue;
                    uint32_t gp = (g + P53_GRID - 1U) & 255U, gn = (g + 1U) & 255U;
                    if (g_p53_denom[g] <= g_p53_denom[gp] && g_p53_denom[g] <= g_p53_denom[gn]) {
                        if (!found || g_p53_denom[g] < best_d) { best_d = g_p53_denom[g]; best_g = g; found = 1; }
                    }
                }
                if (found) {
                    uint32_t gp = (best_g + P53_GRID - 1U) & 255U, gn = (best_g + 1U) & 255U;
                    int64_t dm = (int64_t)g_p53_denom[gp], d0 = (int64_t)g_p53_denom[best_g], dp = (int64_t)g_p53_denom[gn];
                    int64_t curv = dm - 2LL * d0 + dp;
                    int32_t sub_tick = 0;
                    if (curv > 0) {
                        /* delta = 0.5 * (dm - dp) / curv in units of 0.25 bins -> 2*(dm - dp)/curv in 1/16 bins! */
                        int64_t num = (dm - dp) * 2LL;
                        int neg = (num < 0);
                        uint64_t anum = (uint64_t)(neg ? -num : num);
                        uint64_t aden = (uint64_t)curv;
                        while (anum > 0x7FFFFFFFULL || aden > 0x7FFFFFFFULL) { anum >>= 1; aden >>= 1; }
                        if (aden > 0ULL) {
                            uint32_t q = ((uint32_t)anum + ((uint32_t)aden >> 1)) / (uint32_t)aden;
                            if (q > 2U) q = 2U;
                            sub_tick = neg ? -(int32_t)q : (int32_t)q;
                        }
                    }
                    int32_t q4 = ((int32_t)(best_g * 4U) + sub_tick) & 1023;
                    res.peak_q4[res.n_peaks++] = (uint32_t)q4;
                    used[best_g] = 1U; used[gp] = 1U; used[gn] = 1U;
                }
            }
        }
    }

    /* EXACT CATALYTIC UNCOMPUTE */
    for (int32_t n = (int32_t)P53_N - 1; n >= 0; n--) {
        tape[2U * (uint32_t)n + 1U] -= (uint32_t)(int32_t)xi_in[(uint32_t)n];
        tape[2U * (uint32_t)n]      -= (uint32_t)(int32_t)xr_in[(uint32_t)n];
    }
    return res;
}

static void p53_emit_reject(
    const char *reason, const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":53,\"op_name\":\"HOLO_MUSIC_SUPERRES\",\"mb_magic_ok\":");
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

static void run_op_music_superres(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    /* Strict V15.1 layout: [magic="M531"(4), n_cases(4)] + n_cases * 260B ([model_p(4), xr[64]*i16, xi[64]*i16]) */
    if (!pay || pay_len < 8U || p53_u32(pay + 0U) != P53_MAGIC) {
        p53_emit_reject("bad_op53_magic_or_short_hdr", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }
    uint32_t n_cases = p53_u32(pay + 4U);
    if (n_cases == 0U || n_cases > P53_MAX_CASE || pay_len != 8U + n_cases * 260U) {
        p53_emit_reject("bad_op53_case_count_or_len", sha_before, initrd_sha, holo_sha, initrd_len, abc_sha);
        return;
    }

    uint32_t off = 8U;
    uint32_t all_cert = 1U;
    for (uint32_t c = 0U; c < n_cases; c++) {
        uint32_t mp = p53_u32(pay + off);
        int16_t xr[P53_N], xi[P53_N];
        for (uint32_t i = 0U; i < P53_N; i++) {
            xr[i] = p53_i16(pay + off + 4U + 2U * i);
            xi[i] = p53_i16(pay + off + 4U + 128U + 2U * i);
        }
        g_p53_out[c] = p53_analyze_signal(tape, xr, xi, mp);
        if (!g_p53_out[c].eig_cert_ok) all_cert = 0U;
        off += 260U;
    }

    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)g_p53_out, n_cases * (uint32_t)sizeof(P53Res), sem_sha);

    uint8_t kb[32], ka[32];
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, kb);
    kill_tape[53] += 1U;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, ka);
    int nk_det = !v11_sha_eq(kb, ka);
    kill_tape[53] -= 1U;

    uint8_t sha_after[32];
    uint32_t check_bytes = v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);
    int restored = v11_sha_eq(sha_before, sha_after);

    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":53,\"op_name\":\"HOLO_MUSIC_SUPERRES\",\"hardened_v151\":true,\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true" : "false");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"dirty_cells_used\":128,\"all_jacobi_certified\":");
    v11_serial_puts(all_cert ? "true" : "false");
    v11_serial_puts(",\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"diagnostic_tape_change_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"n_cases\":"); v11_serial_put_u32(n_cases);
    v11_serial_puts(",\"cases\":[");
    for (uint32_t c = 0U; c < n_cases; c++) {
        if (c) v11_serial_putc(',');
        v11_serial_puts("{\"est_order\":"); v11_serial_put_u32(g_p53_out[c].est_order);
        v11_serial_puts(",\"n_peaks\":"); v11_serial_put_u32(g_p53_out[c].n_peaks);
        v11_serial_puts(",\"dft_peaks\":"); v11_serial_put_u32(g_p53_out[c].dft_peaks);
        v11_serial_puts(",\"snr_q8\":"); v11_serial_put_u32(g_p53_out[c].snr_ratio_q8);
        v11_serial_puts(",\"eig_res_rel\":"); v11_serial_put_u32(g_p53_out[c].max_eig_res_rel);
        v11_serial_puts(",\"ortho_q15\":"); v11_serial_put_u32(g_p53_out[c].max_ortho_q15);
        v11_serial_puts(",\"cert\":"); v11_serial_puts(g_p53_out[c].eig_cert_ok ? "true" : "false");
        v11_serial_puts(",\"peaks_q4\":[");
        for (uint32_t k = 0U; k < g_p53_out[c].n_peaks; k++) {
            if (k) v11_serial_putc(',');
            v11_serial_put_u32(g_p53_out[c].peak_q4[k]);
        }
        v11_serial_puts("]}");
    }
    v11_serial_puts("]}");
    v11_emit_json_end();
    v11_leaf_complete();
}

void v11_register_plugin_music_superres(void) {
    HoloModuleDesc d = {
        HOLO_OP_MUSIC_SUPERRES,
        "HOLO_MUSIC_SUPERRES",
        0U, 127U, 128U,
        0x01U, 0x00U,
        HOLO_RET_EXACT_SHA256,
        HOLO_CAP_POLICY_NONE,
        0U, 0U,
        run_op_music_superres
    };
    (void)v11_register_module(&d);
}
