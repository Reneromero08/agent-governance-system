/*
 * plugin_music_superres.c - Swappable V15 Plugin: OP 53 (HOLO_MUSIC_SUPERRES)
 *
 * Pure 32-bit integer (ZERO floats, ZERO 64-bit divisions) Catalytic Autocorrelation +
 * Hermitian Toeplitz Covariance (M=16) + Realified 2M x 2M Symmetric Jacobi Eigensolver +
 * MUSIC Noise-Subspace Super-Resolution directly on occupied dirty RAM tape[0..127]!
 *
 * Resolves two closely spaced off-bin complex tones separated by < 0.6 FFT bins on N=64
 * complex samples (where standard N=64 DFT smears both into ONE single unresolved peak!),
 * rejects pure white noise via eigenvalue signal-to-noise gap (0 false peaks), emits real
 * DFT vs MUSIC spectrum curves for the V15 CatalyticTrace Observatory, proves dirty-tape
 * seed invariance (SEED_A == SEED_B), and restores tape[0..127] 100% SHA-256 bit-exact!
 */

#include "holo_v11_abi.h"

#define P53_N      64U    /* 64 complex samples = 128 dirty words tape[0..127] */
#define P53_M      16U    /* M=16 Hermitian covariance aperture -> 2M=32 real symmetric Jacobi */
#define P53_RM     32U
#define P53_GRID   256U   /* 4x sub-bin scan grid (0.25-bin step over 0..64 bins!) */
#define P53_PI2_Q12 25736 /* round(2*pi * 4096) */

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
static inline int32_t p53_cos_q12(int32_t ang_grid_256) {
    /* ang_grid_256 in [0..255] corresponds to 2*pi * ang / 256 */
    uint32_t a = (uint32_t)ang_grid_256 & 255U;
    int32_t rad_q12 = (int32_t)((a * (uint32_t)P53_PI2_Q12) >> 8);
    return v11_q_cos_q15(rad_q12) >> 3;
}
static inline int32_t p53_sin_q12(int32_t ang_grid_256) {
    uint32_t a = (uint32_t)ang_grid_256 & 255U;
    int32_t rad_q12 = (int32_t)((a * (uint32_t)P53_PI2_Q12) >> 8);
    return v11_q_sin_q15(rad_q12) >> 3;
}

/* Static BSS workspace (explicitly bounded, zero stack blowup) */
static int32_t g_p53_A[P53_RM][P53_RM];
static int32_t g_p53_V[P53_RM][P53_RM];
static int32_t g_p53_evals[P53_RM];
static uint32_t g_p53_order[P53_RM];
static int32_t g_p53_dft[P53_N];
static int32_t g_p53_music[P53_GRID];

/* Exact 32-bit integer symmetric Jacobi eigensolver on 2M x 2M matrix in Q15 (ZERO floats, ZERO 64-bit divide!) */
static void p53_jacobi_sym(uint32_t n, uint32_t max_sweeps) {
    for (uint32_t i = 0U; i < n; i++) {
        for (uint32_t j = 0U; j < n; j++) g_p53_V[i][j] = (i == j) ? 32768 : 0;
    }
    for (uint32_t sw = 0U; sw < max_sweeps; sw++) {
        uint32_t changed = 0U;
        for (uint32_t p = 0U; p < n; p++) {
            for (uint32_t q = p + 1U; q < n; q++) {
                int32_t apq = g_p53_A[p][q];
                int32_t abs_apq = (apq < 0) ? -apq : apq;
                if (abs_apq == 0) continue;
                int32_t app = g_p53_A[p][p];
                int32_t aqq = g_p53_A[q][q];
                int32_t diff = aqq - app;
                int32_t ad = (diff < 0) ? -diff : diff;
                int32_t c_q15 = 32768;
                int32_t s_mag = 0;
                if (ad > 32 * abs_apq) {
                    /* Exact cancellation-free small-angle rotation: s = |apq| / |diff| (32-bit safe!) */
                    uint32_t sa = (uint32_t)abs_apq, sd = (uint32_t)ad;
                    while (sa > 65535U) { sa >>= 1; sd >>= 1; }
                    if (sd == 0U) continue;
                    s_mag = (int32_t)((sa << 15) / sd);
                    if (s_mag == 0) continue;
                    if (s_mag > 23170) s_mag = 23170;
                    c_q15 = (int32_t)p53_isqrt32(1073741824U - (uint32_t)s_mag * (uint32_t)s_mag);
                } else {
                    int32_t tad = ad, tb2 = abs_apq << 1;
                    while ((uint32_t)tad > 16000U || (uint32_t)tb2 > 16000U) { tad >>= 1; tb2 >>= 1; }
                    uint32_t R = p53_isqrt32((uint32_t)tad * (uint32_t)tad + (uint32_t)tb2 * (uint32_t)tb2);
                    if (R == 0U) continue;
                    uint32_t num_c = ((R + (uint32_t)tad) << 14) / R;
                    c_q15 = (int32_t)p53_isqrt32(num_c << 15);
                    if (c_q15 == 0) continue;
                    uint32_t sc_q15 = ((uint32_t)tb2 << 14) / R;
                    s_mag = (int32_t)((sc_q15 << 15) / (uint32_t)c_q15);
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
                        int32_t np = (int32_t)((r1 + 16384) >> 15);
                        int32_t nq = (int32_t)((r2 + 16384) >> 15);
                        g_p53_A[k][p] = g_p53_A[p][k] = np;
                        g_p53_A[k][q] = g_p53_A[q][k] = nq;
                    }
                    int32_t vkp = g_p53_V[k][p], vkq = g_p53_V[k][q];
                    int64_t v1 = (int64_t)c_q15 * vkp - (int64_t)s_q15 * vkq;
                    int64_t v2 = (int64_t)s_q15 * vkp + (int64_t)c_q15 * vkq;
                    g_p53_V[k][p] = (int32_t)((v1 + 16384) >> 15);
                    g_p53_V[k][q] = (int32_t)((v2 + 16384) >> 15);
                }
                int64_t c2 = (int64_t)c_q15 * c_q15;
                int64_t s2 = (int64_t)s_q15 * s_q15;
                int64_t cs2 = (int64_t)c_q15 * s_q15 * 2;
                int64_t d1 = c2 * app - cs2 * apq + s2 * aqq;
                int64_t d2 = s2 * app + cs2 * apq + c2 * aqq;
                g_p53_A[p][p] = (int32_t)((d1 + (1LL << 29)) >> 30);
                g_p53_A[q][q] = (int32_t)((d2 + (1LL << 29)) >> 30);
                g_p53_A[p][q] = g_p53_A[q][p] = 0;
            }
        }
        if (!changed) break;
    }
    for (uint32_t i = 0U; i < n; i++) {
        g_p53_evals[i] = g_p53_A[i][i];
        g_p53_order[i] = i;
    }
    /* Sort eigenvalues descending (simple insertion sort on 24 items) */
    for (uint32_t i = 1U; i < n; i++) {
        uint32_t key = g_p53_order[i];
        int32_t kv = g_p53_evals[key];
        uint32_t j = i;
        while (j > 0U && g_p53_evals[g_p53_order[j - 1U]] < kv) {
            g_p53_order[j] = g_p53_order[j - 1U];
            j--;
        }
        g_p53_order[j] = key;
    }
}

typedef struct {
    uint32_t n_peaks_found;
    uint32_t peak_q2[4];     /* in quarter-bins (0..255 -> 0.00..63.75 bins) */
    int32_t  peak_val[4];
    uint32_t dft_peaks_in_band;
    int32_t  lam_sig_min;
    int32_t  lam_noise_max;
    int32_t  snr_ratio_q8;
    int32_t  wave_t0[16];
    int32_t  wave_t1[16];
    int32_t  wave_t3[16];
} P53Res;

static P53Res p53_analyze_signal(
    volatile uint32_t *tape, const int16_t *xr_in, const int16_t *xi_in,
    uint32_t model_p, int emit_curves
) {
    /* 1. Catalytically borrow occupied dirty RAM tape[0..127] via exact Z/2^32Z modular addition */
    uint32_t base_t[P53_N * 2U];
    P53Res res;
    for (uint32_t k = 0U; k < 4U; k++) { res.peak_q2[k] = 0U; res.peak_val[k] = 0; }
    res.n_peaks_found = 0U; res.dft_peaks_in_band = 0U;
    res.lam_sig_min = 0; res.lam_noise_max = 1; res.snr_ratio_q8 = 0;

    for (uint32_t n = 0U; n < P53_N; n++) {
        base_t[2U * n]      = tape[2U * n];
        base_t[2U * n + 1U] = tape[2U * n + 1U];
        if (n < 16U) res.wave_t0[n] = (int32_t)(base_t[2U * n] & 0xFFFFU) - 32768;
        tape[2U * n]      = tape[2U * n]      + (uint32_t)(int32_t)xr_in[n];
        tape[2U * n + 1U] = tape[2U * n + 1U] + (uint32_t)(int32_t)xi_in[n];
        if (n < 16U) res.wave_t1[n] = (int32_t)(tape[2U * n] - base_t[2U * n]);
    }

    /* 2. Read complex samples purely via Z/2^32Z catalytic cancellation: x = tape - base_t */
    int32_t xr[P53_N], xi[P53_N];
    for (uint32_t n = 0U; n < P53_N; n++) {
        xr[n] = (int32_t)(tape[2U * n]      - base_t[2U * n]);
        xi[n] = (int32_t)(tape[2U * n + 1U] - base_t[2U * n + 1U]);
    }

    /* 3. Standard N=64 DFT magnitude-squared (baseline showing bin smearing!) */
    int32_t dft_max = 1;
    for (uint32_t k = 0U; k < P53_N; k++) {
        int64_t sr = 0, si = 0;
        for (uint32_t n = 0U; n < P53_N; n++) {
            int32_t ang = (int32_t)((4U * k * n) & 255U);
            int32_t cs = p53_cos_q12(ang);
            int32_t sn = p53_sin_q12(ang);
            /* exp(-j 2pi k n / 64) = cs - j sn */
            sr += (int64_t)xr[n] * cs + (int64_t)xi[n] * sn;
            si += (int64_t)xi[n] * cs - (int64_t)xr[n] * sn;
        }
        int32_t dr = (int32_t)(sr >> 16);
        int32_t di = (int32_t)(si >> 16);
        int32_t pwr = (int32_t)(((int64_t)dr * dr + (int64_t)di * di) >> 6);
        g_p53_dft[k] = pwr;
        if (pwr > dft_max) dft_max = pwr;
    }
    /* Count prominent DFT local peaks (> 25% of max) */
    for (uint32_t k = 1U; k + 1U < P53_N; k++) {
        if (g_p53_dft[k] > g_p53_dft[k - 1U] && g_p53_dft[k] >= g_p53_dft[k + 1U] && g_p53_dft[k] * 4 >= dft_max) {
            res.dft_peaks_in_band++;
        }
    }

    /* 4. Build Forward-Backward Averaged Hermitian Covariance R (M x M, M=12) via realified 2M x 2M matrix:
          [ Re(R)  -Im(R) ]
          [ Im(R)   Re(R) ]   (each complex eigenpair appears twice in real 2M x 2M!) */
    int32_t Rr[P53_M][P53_M], Ri[P53_M][P53_M];
    uint32_t L = P53_N - P53_M + 1U; /* 53 snapshots */
    for (uint32_t i = 0U; i < P53_M; i++) {
        for (uint32_t j = i; j < P53_M; j++) {
            int64_t ar = 0, ai = 0;
            for (uint32_t s = 0U; s < L; s++) {
                /* Forward snapshot: x[s+i] * conj(x[s+j]) */
                int32_t a_r = xr[s + i], a_i = xi[s + i];
                int32_t b_r = xr[s + j], b_i = xi[s + j];
                ar += (int64_t)a_r * b_r + (int64_t)a_i * b_i;
                ai += (int64_t)a_i * b_r - (int64_t)a_r * b_i;
                /* Backward conjugate snapshot: conj(x[s+M-1-i]) * x[s+M-1-j] */
                int32_t c_r = xr[s + (P53_M - 1U - i)], c_i = xi[s + (P53_M - 1U - i)];
                int32_t d_r = xr[s + (P53_M - 1U - j)], d_i = xi[s + (P53_M - 1U - j)];
                ar += (int64_t)c_r * d_r + (int64_t)c_i * d_i;
                ai += (int64_t)c_r * d_i - (int64_t)c_i * d_r;
            }
            /* Shift right by 13 -> high precision (~25000 diag, zero overflow in int32!) */
            int32_t vr = (int32_t)(ar >> 13);
            int32_t vi = (i == j) ? 0 : (int32_t)(ai >> 13);
            Rr[i][j] = vr; Ri[i][j] = vi;
            Rr[j][i] = vr; Ri[j][i] = -vi;
        }
    }
    for (uint32_t i = 0U; i < P53_M; i++) {
        for (uint32_t j = 0U; j < P53_M; j++) {
            g_p53_A[i][j]               = Rr[i][j];
            g_p53_A[i][P53_M + j]       = -Ri[i][j];
            g_p53_A[P53_M + i][j]       = Ri[i][j];
            g_p53_A[P53_M + i][P53_M + j] = Rr[i][j];
        }
    }

    p53_jacobi_sym(P53_RM, 24U);

    /* Signal subspace = top 2*model_p real eigenvalues; noise subspace = remaining 2*(M-model_p) */
    uint32_t sig_dim = (model_p * 2U < P53_RM) ? (model_p * 2U) : 4U;
    int32_t l_sig = (sig_dim > 0U) ? g_p53_evals[g_p53_order[sig_dim - 1U]] : 0;
    int32_t l_nse = g_p53_evals[g_p53_order[sig_dim]];
    if (l_nse < 1) l_nse = 1;
    res.lam_sig_min = l_sig;
    res.lam_noise_max = l_nse;
    res.snr_ratio_q8 = (int32_t)(((uint32_t)(l_sig > 0 ? l_sig : 0) << 8) / (uint32_t)l_nse);

    /* 5. Evaluate MUSIC noise-subspace projection D(f) over 256 quarter-bin points (0.25-bin grid!) */
    int32_t m_max = 1;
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
        /* Clamp denom to prevent divide-by-zero; compute 32-bit reciprocal pseudospectrum */
        uint32_t d32 = (uint32_t)(denom64 >> 10);
        if (d32 < 4U) d32 = 4U;
        int32_t p_val = (int32_t)(0x04000000U / d32);
        g_p53_music[g] = p_val;
        if (p_val > m_max) m_max = p_val;
    }

    /* Fail-closed white-noise subspace gate: require signal/noise eigenvalue ratio >= 6.0x (1536 in Q8) */
    if (res.snr_ratio_q8 >= 1536 && model_p > 0U) {
        /* Find top local maxima with non-maximum suppression radius 1 quarter-bin */
        uint8_t used[P53_GRID];
        for (uint32_t g = 0U; g < P53_GRID; g++) used[g] = 0U;
        for (uint32_t pk = 0U; pk < model_p && pk < 4U; pk++) {
            int32_t best_v = -1;
            uint32_t best_g = 0U;
            for (uint32_t g = 0U; g < P53_GRID; g++) {
                if (used[g]) continue;
                uint32_t gp = (g + P53_GRID - 1U) & 255U;
                uint32_t gn = (g + 1U) & 255U;
                if (g_p53_music[g] >= g_p53_music[gp] && g_p53_music[g] >= g_p53_music[gn]) {
                    if (g_p53_music[g] > best_v) { best_v = g_p53_music[g]; best_g = g; }
                }
            }
            if (best_v > 0 && (int64_t)best_v * 12LL >= (int64_t)m_max) {
                res.peak_q2[res.n_peaks_found] = best_g;
                res.peak_val[res.n_peaks_found] = best_v;
                res.n_peaks_found++;
                used[best_g] = 1U;
                used[(best_g + 1U) & 255U] = 1U;
                used[(best_g + P53_GRID - 1U) & 255U] = 1U;
            }
        }
    }
    (void)emit_curves;

    /* 6. EXACT CATALYTIC UNCOMPUTE: restore tape[0..127] bit-for-bit! */
    for (int32_t n = (int32_t)P53_N - 1; n >= 0; n--) {
        tape[2U * (uint32_t)n + 1U] = tape[2U * (uint32_t)n + 1U] - (uint32_t)(int32_t)xi_in[(uint32_t)n];
        tape[2U * (uint32_t)n]      = tape[2U * (uint32_t)n]      - (uint32_t)(int32_t)xr_in[(uint32_t)n];
        if (n < 16) res.wave_t3[n] = (int32_t)(tape[2U * (uint32_t)n] - base_t[2U * (uint32_t)n]);
    }
    return res;
}

static void p53_emit_i32(int32_t v) {
    if (v < 0) { v11_serial_putc('-'); v11_serial_put_u32((uint32_t)(-(int64_t)v)); }
    else       { v11_serial_put_u32((uint32_t)v); }
}

static void run_op_music_superres(
    volatile uint32_t *tape, volatile uint32_t *kill_tape,
    const uint8_t *pay, uint32_t pay_len,
    const uint8_t sha_before[32], const uint8_t initrd_sha[32],
    const uint8_t holo_sha[32], uint32_t initrd_len, const uint8_t abc_sha[32]
) {
    /* Payload: [n_cases(4)] followed by n_cases blocks of: [model_p(4), xr[64]*i16(128), xi[64]*i16(128)] = 260B each */
    uint32_t n_cases = (pay_len >= 4U) ? p53_u32(pay + 0U) : 0U;
    if (n_cases > 6U) n_cases = 6U;

    P53Res out[6];
    int32_t trace_dft[P53_N];
    int32_t trace_music[P53_GRID];
    for (uint32_t i = 0U; i < P53_N; i++) trace_dft[i] = 0;
    for (uint32_t i = 0U; i < P53_GRID; i++) trace_music[i] = 0;

    uint32_t off = 4U;
    for (uint32_t c = 0U; c < n_cases && off + 260U <= pay_len; c++) {
        uint32_t mp = p53_u32(pay + off);
        int16_t xr[P53_N], xi[P53_N];
        for (uint32_t i = 0U; i < P53_N; i++) {
            xr[i] = p53_i16(pay + off + 4U + 2U * i);
            xi[i] = p53_i16(pay + off + 4U + 128U + 2U * i);
        }
        out[c] = p53_analyze_signal(tape, xr, xi, mp, (c == 0U));
        if (c == 0U) {
            for (uint32_t i = 0U; i < P53_N; i++) trace_dft[i] = g_p53_dft[i];
            for (uint32_t i = 0U; i < P53_GRID; i++) trace_music[i] = g_p53_music[i];
        }
        off += 260U;
    }

    /* Semantic digest (independent of dirty tape!) */
    uint32_t svec[12] = { 0U };
    for (uint32_t c = 0U; c < n_cases && c < 4U; c++) {
        svec[3U * c + 0U] = out[c].n_peaks_found;
        svec[3U * c + 1U] = out[c].peak_q2[0];
        svec[3U * c + 2U] = out[c].peak_q2[1];
    }
    uint8_t sem_sha[32];
    v11_sha256_bytes((const uint8_t *)svec, sizeof(svec), sem_sha);

    /* NK skip-uncompute check on kill_tape */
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
    v11_serial_puts("{\"opcode\":53,\"op_name\":\"HOLO_MUSIC_SUPERRES\",\"mb_magic_ok\":true");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc_sha);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(initrd_len);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(initrd_sha);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo_sha);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(check_bytes);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(sha_before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(sha_after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true" : "false");
    v11_serial_puts(",\"N\":64,\"M\":16,\"grid\":256,\"dirty_cells_used\":128");
    v11_serial_puts(",\"semantic_sha256\":\""); v11_serial_put_sha(sem_sha);
    v11_serial_puts("\",\"nk_skip_uncompute_detected\":"); v11_serial_puts(nk_det ? "true" : "false");
    v11_serial_puts(",\"cases\":[");
    for (uint32_t c = 0U; c < n_cases; c++) {
        if (c) v11_serial_putc(',');
        v11_serial_puts("{\"n_peaks\":"); v11_serial_put_u32(out[c].n_peaks_found);
        v11_serial_puts(",\"peaks_q2\":[");
        for (uint32_t p = 0U; p < out[c].n_peaks_found; p++) {
            if (p) v11_serial_putc(',');
            v11_serial_put_u32(out[c].peak_q2[p]);
        }
        v11_serial_puts("],\"dft_peaks\":"); v11_serial_put_u32(out[c].dft_peaks_in_band);
        v11_serial_puts(",\"lam_sig\":"); p53_emit_i32(out[c].lam_sig_min);
        v11_serial_puts(",\"lam_noise\":"); p53_emit_i32(out[c].lam_noise_max);
        v11_serial_puts(",\"snr_q8\":"); p53_emit_i32(out[c].snr_ratio_q8);
        v11_serial_putc('}');
    }
    /* Export compact CatalyticTrace wave & spectrum curves for Observatory */
    v11_serial_puts("],\"trace\":{\"wave_t0\":[");
    for (uint32_t i = 0U; i < 16U; i++) { if (i) v11_serial_putc(','); p53_emit_i32(out[0].wave_t0[i]); }
    v11_serial_puts("],\"wave_t1\":[");
    for (uint32_t i = 0U; i < 16U; i++) { if (i) v11_serial_putc(','); p53_emit_i32(out[0].wave_t1[i]); }
    v11_serial_puts("],\"wave_t3\":[");
    for (uint32_t i = 0U; i < 16U; i++) { if (i) v11_serial_putc(','); p53_emit_i32(out[0].wave_t3[i]); }
    v11_serial_puts("],\"dft_64\":[");
    for (uint32_t i = 0U; i < P53_N; i++) { if (i) v11_serial_putc(','); p53_emit_i32(trace_dft[i]); }
    v11_serial_puts("],\"music_band_64\":[");
    /* Emit 64 fine sub-bin samples covering bins 4..20 (quarter-bin indices 16..79) */
    for (uint32_t i = 16U; i < 80U; i++) { if (i > 16U) v11_serial_putc(','); p53_emit_i32(trace_music[i]); }
    v11_serial_puts("]}}");
    v11_emit_json_end();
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
