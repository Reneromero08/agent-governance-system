/*
 * plugin_eigen_hunter_gpu.c - CatOS v4.7 Plugin #12:
 *   Fused RTX 3060 PTX 7.0 + Zero-AVX C11 OpenMP:
 *     1. 4-Shear Universal SL(2d) Q16 Reversible Catalytic Rollout + O(1)-RAM Reverse Backprop + Fused Adam Trainer
 *     2. C-Wall 3 Nonlinear S_16 / S_32 Catalytic Gate Hunter (Exact Exhaustive F_2 Gaussian Solver in GPU Registers!)
 *
 * Pure 7-bit ASCII, zero nvcc, zero PyTorch CUDA dependency, zero AVX/AVX2/BMI1/BMI2.
 * Compile with:
 *   gcc -O3 -shared -fPIC -fopenmp -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 -mno-fma \
 *       -ffp-contract=off -Wall -Wextra -Werror plugin_eigen_hunter_gpu.c -o plugin_eigen_hunter_gpu.so -ldl -lm
 */
#define _POSIX_C_SOURCE 200809L
#include "../include/catos_eigen_hunter_gpu.h"

#include <dlfcn.h>
#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double _now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void _sleep_us(uint32_t us) {
    if (us == 0u) return;
    struct timespec req;
    req.tv_sec = (time_t)(us / 1000000u);
    req.tv_nsec = (long)(us % 1000000u) * 1000L;
    nanosleep(&req, NULL);
}

static inline uint64_t _splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline double _q16_round(double z) {
    return rint(z * 65536.0) * (1.0 / 65536.0);
}

/* =========================================================================
 * 1. Exact CPU OpenMP Reference: 4-Shear SL(2d) Q16 Rollout & O(1)-RAM Grad
 * ========================================================================= */

static inline void _cpu_apply_shear(
    const double *src,
    double *dst,
    const double *mat,
    uint32_t dh,
    int sub_flag
) {
    for (uint32_t j = 0; j < dh; ++j) {
        double acc = 0.0;
        for (uint32_t i = 0; i < dh; ++i) {
            acc = acc + (src[i] * mat[i * dh + j]);
        }
        double q = _q16_round(acc);
        dst[j] = sub_flag ? (dst[j] - q) : (dst[j] + q);
    }
}

static inline void _cpu_rev_grad_shear(
    const double *src,
    double *dst,
    double *gsrc,
    const double *gdst,
    const double *mat,
    double *gmat,
    uint32_t dh
) {
    _cpu_apply_shear(src, dst, mat, dh, 1);
    for (uint32_t i = 0; i < dh; ++i) {
        double si = src[i];
        double acc = 0.0;
        for (uint32_t j = 0; j < dh; ++j) {
            double gj = gdst[j];
            gmat[i * dh + j] += si * gj;
            acc = acc + (mat[i * dh + j] * gj);
        }
        gsrc[i] = gsrc[i] + acc;
    }
}

int eh_cpu_sl4_rollout_batch(
    const double *m1,
    const double *m2,
    const double *m3,
    const double *m4,
    const double *e_q,
    const double *w0,
    const uint32_t *words,
    uint32_t n_batch,
    uint32_t seq_len,
    uint32_t n_tokens,
    uint32_t d_half,
    int run_uncompute,
    double *delta_out,
    double *w1_end_out,
    double *w_rec1_out,
    double *w_rec2_out,
    int n_threads
) {
    if (!m1 || !m2 || !m3 || !m4 || !e_q || !w0 || !words || !delta_out) return -1;
    if (d_half == 0u || d_half > EH_MAX_DHALF || n_tokens == 0u || n_tokens > EH_MAX_TOKENS) return -2;
    if (n_threads < 1) n_threads = 1;

    const uint32_t d_tot = 2u * d_half;
    const uint32_t mat_sz = d_half * d_half;

    uint32_t idx;
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (idx = 0; idx < n_batch; ++idx) {
        double a[EH_MAX_DHALF], b[EH_MAX_DHALF];
        double w1e[2u * EH_MAX_DHALF];
        const double *w0_i = w0 + (size_t)idx * d_tot;
        const uint32_t *w_seq = words + (size_t)idx * seq_len;

        /* Pass 1: w1 = w0 + e_q -> L forward steps */
        for (uint32_t j = 0; j < d_half; ++j) {
            a[j] = w0_i[j] + e_q[j];
            b[j] = w0_i[d_half + j] + e_q[d_half + j];
        }
        for (uint32_t t = 0; t < seq_len; ++t) {
            uint32_t g = w_seq[t];
            if (g >= n_tokens) continue;
            size_t off = (size_t)g * mat_sz;
            _cpu_apply_shear(a, b, m1 + off, d_half, 0);
            _cpu_apply_shear(b, a, m2 + off, d_half, 0);
            _cpu_apply_shear(a, b, m3 + off, d_half, 0);
            _cpu_apply_shear(b, a, m4 + off, d_half, 0);
        }
        for (uint32_t j = 0; j < d_half; ++j) {
            w1e[j] = a[j];
            w1e[d_half + j] = b[j];
        }
        if (w1_end_out) {
            memcpy(w1_end_out + (size_t)idx * d_tot, w1e, (size_t)d_tot * sizeof(double));
        }

        /* Exact algebraic reverse of Pass 1 */
        if (run_uncompute) {
            for (uint32_t tt = seq_len; tt > 0u; --tt) {
                uint32_t g = w_seq[tt - 1u];
                if (g >= n_tokens) continue;
                size_t off = (size_t)g * mat_sz;
                _cpu_apply_shear(b, a, m4 + off, d_half, 1);
                _cpu_apply_shear(a, b, m3 + off, d_half, 1);
                _cpu_apply_shear(b, a, m2 + off, d_half, 1);
                _cpu_apply_shear(a, b, m1 + off, d_half, 1);
            }
            for (uint32_t j = 0; j < d_half; ++j) {
                a[j] = a[j] - e_q[j];
                b[j] = b[j] - e_q[d_half + j];
            }
        }
        if (w_rec1_out) {
            for (uint32_t j = 0; j < d_half; ++j) {
                w_rec1_out[(size_t)idx * d_tot + j] = a[j];
                w_rec1_out[(size_t)idx * d_tot + d_half + j] = b[j];
            }
        }

        /* Pass 2: start from w_rec1 (restored W_0) -> L forward steps */
        for (uint32_t t = 0; t < seq_len; ++t) {
            uint32_t g = w_seq[t];
            if (g >= n_tokens) continue;
            size_t off = (size_t)g * mat_sz;
            _cpu_apply_shear(a, b, m1 + off, d_half, 0);
            _cpu_apply_shear(b, a, m2 + off, d_half, 0);
            _cpu_apply_shear(a, b, m3 + off, d_half, 0);
            _cpu_apply_shear(b, a, m4 + off, d_half, 0);
        }
        for (uint32_t j = 0; j < d_half; ++j) {
            delta_out[(size_t)idx * d_tot + j] = w1e[j] - a[j];
            delta_out[(size_t)idx * d_tot + d_half + j] = w1e[d_half + j] - b[j];
        }

        /* Exact algebraic reverse of Pass 2 */
        if (run_uncompute) {
            for (uint32_t tt = seq_len; tt > 0u; --tt) {
                uint32_t g = w_seq[tt - 1u];
                if (g >= n_tokens) continue;
                size_t off = (size_t)g * mat_sz;
                _cpu_apply_shear(b, a, m4 + off, d_half, 1);
                _cpu_apply_shear(a, b, m3 + off, d_half, 1);
                _cpu_apply_shear(b, a, m2 + off, d_half, 1);
                _cpu_apply_shear(a, b, m1 + off, d_half, 1);
            }
        }
        if (w_rec2_out) {
            for (uint32_t j = 0; j < d_half; ++j) {
                w_rec2_out[(size_t)idx * d_tot + j] = a[j];
                w_rec2_out[(size_t)idx * d_tot + d_half + j] = b[j];
            }
        }
    }
    return 0;
}

int eh_cpu_sl4_o1_grad_batch(
    const double *m1,
    const double *m2,
    const double *m3,
    const double *m4,
    const double *e_q,
    const double *w0,
    const uint32_t *words,
    const double *d_delta,
    uint32_t n_batch,
    uint32_t seq_len,
    uint32_t n_tokens,
    uint32_t d_half,
    double *gm1_out,
    double *gm2_out,
    double *gm3_out,
    double *gm4_out,
    double *ge_out,
    double *max_restore_err_out,
    int n_threads
) {
    if (!m1 || !m2 || !m3 || !m4 || !e_q || !w0 || !words || !d_delta) return -1;
    if (!gm1_out || !gm2_out || !gm3_out || !gm4_out || !ge_out) return -1;
    if (d_half == 0u || d_half > EH_MAX_DHALF || n_tokens == 0u || n_tokens > EH_MAX_TOKENS) return -2;
    if (n_threads < 1) n_threads = 1;

    const uint32_t d_tot = 2u * d_half;
    const uint32_t mat_sz = d_half * d_half;
    const size_t total_m = (size_t)n_tokens * mat_sz;

    memset(gm1_out, 0, total_m * sizeof(double));
    memset(gm2_out, 0, total_m * sizeof(double));
    memset(gm3_out, 0, total_m * sizeof(double));
    memset(gm4_out, 0, total_m * sizeof(double));
    memset(ge_out, 0, (size_t)d_tot * sizeof(double));

    double global_max_err = 0.0;

    #pragma omp parallel num_threads(n_threads)
    {
        double lgm1[EH_MAX_TOKENS * EH_MAX_DHALF * EH_MAX_DHALF];
        double lgm2[EH_MAX_TOKENS * EH_MAX_DHALF * EH_MAX_DHALF];
        double lgm3[EH_MAX_TOKENS * EH_MAX_DHALF * EH_MAX_DHALF];
        double lgm4[EH_MAX_TOKENS * EH_MAX_DHALF * EH_MAX_DHALF];
        double lge[2u * EH_MAX_DHALF];
        memset(lgm1, 0, total_m * sizeof(double));
        memset(lgm2, 0, total_m * sizeof(double));
        memset(lgm3, 0, total_m * sizeof(double));
        memset(lgm4, 0, total_m * sizeof(double));
        memset(lge, 0, (size_t)d_tot * sizeof(double));
        double local_max_err = 0.0;

        #pragma omp for schedule(static)
        for (uint32_t idx = 0; idx < n_batch; ++idx) {
            double a[EH_MAX_DHALF], b[EH_MAX_DHALF];
            double ga[EH_MAX_DHALF], gb[EH_MAX_DHALF];
            const double *w0_i = w0 + (size_t)idx * d_tot;
            const double *dd_i = d_delta + (size_t)idx * d_tot;
            const uint32_t *w_seq = words + (size_t)idx * seq_len;

            /* Pass 1 forward (O(1) RAM: keep only final state) */
            for (uint32_t j = 0; j < d_half; ++j) {
                a[j] = w0_i[j] + e_q[j];
                b[j] = w0_i[d_half + j] + e_q[d_half + j];
            }
            for (uint32_t t = 0; t < seq_len; ++t) {
                uint32_t g = w_seq[t];
                if (g >= n_tokens) continue;
                size_t off = (size_t)g * mat_sz;
                _cpu_apply_shear(a, b, m1 + off, d_half, 0);
                _cpu_apply_shear(b, a, m2 + off, d_half, 0);
                _cpu_apply_shear(a, b, m3 + off, d_half, 0);
                _cpu_apply_shear(b, a, m4 + off, d_half, 0);
            }

            /* Pass 1 exact algebraic reverse + STE backprop (+d_delta) */
            for (uint32_t j = 0; j < d_half; ++j) {
                ga[j] = dd_i[j];
                gb[j] = dd_i[d_half + j];
            }
            for (uint32_t tt = seq_len; tt > 0u; --tt) {
                uint32_t g = w_seq[tt - 1u];
                if (g >= n_tokens) continue;
                size_t off = (size_t)g * mat_sz;
                _cpu_rev_grad_shear(b, a, gb, ga, m4 + off, lgm4 + off, d_half);
                _cpu_rev_grad_shear(a, b, ga, gb, m3 + off, lgm3 + off, d_half);
                _cpu_rev_grad_shear(b, a, gb, ga, m2 + off, lgm2 + off, d_half);
                _cpu_rev_grad_shear(a, b, ga, gb, m1 + off, lgm1 + off, d_half);
            }
            for (uint32_t j = 0; j < d_half; ++j) {
                lge[j] += ga[j];
                lge[d_half + j] += gb[j];
                a[j] -= e_q[j];
                b[j] -= e_q[d_half + j];
                double e1 = fabs(a[j] - w0_i[j]);
                double e2 = fabs(b[j] - w0_i[d_half + j]);
                if (e1 > local_max_err) local_max_err = e1;
                if (e2 > local_max_err) local_max_err = e2;
            }

            /* Pass 2 forward on restored W_0 */
            for (uint32_t t = 0; t < seq_len; ++t) {
                uint32_t g = w_seq[t];
                if (g >= n_tokens) continue;
                size_t off = (size_t)g * mat_sz;
                _cpu_apply_shear(a, b, m1 + off, d_half, 0);
                _cpu_apply_shear(b, a, m2 + off, d_half, 0);
                _cpu_apply_shear(a, b, m3 + off, d_half, 0);
                _cpu_apply_shear(b, a, m4 + off, d_half, 0);
            }

            /* Pass 2 exact algebraic reverse + STE backprop (-d_delta) */
            for (uint32_t j = 0; j < d_half; ++j) {
                ga[j] = -dd_i[j];
                gb[j] = -dd_i[d_half + j];
            }
            for (uint32_t tt = seq_len; tt > 0u; --tt) {
                uint32_t g = w_seq[tt - 1u];
                if (g >= n_tokens) continue;
                size_t off = (size_t)g * mat_sz;
                _cpu_rev_grad_shear(b, a, gb, ga, m4 + off, lgm4 + off, d_half);
                _cpu_rev_grad_shear(a, b, ga, gb, m3 + off, lgm3 + off, d_half);
                _cpu_rev_grad_shear(b, a, gb, ga, m2 + off, lgm2 + off, d_half);
                _cpu_rev_grad_shear(a, b, ga, gb, m1 + off, lgm1 + off, d_half);
            }
            for (uint32_t j = 0; j < d_half; ++j) {
                double e1 = fabs(a[j] - w0_i[j]);
                double e2 = fabs(b[j] - w0_i[d_half + j]);
                if (e1 > local_max_err) local_max_err = e1;
                if (e2 > local_max_err) local_max_err = e2;
            }
        }

        #pragma omp critical
        {
            for (size_t k = 0; k < total_m; ++k) {
                gm1_out[k] += lgm1[k];
                gm2_out[k] += lgm2[k];
                gm3_out[k] += lgm3[k];
                gm4_out[k] += lgm4[k];
            }
            for (uint32_t j = 0; j < d_tot; ++j) ge_out[j] += lge[j];
            if (local_max_err > global_max_err) global_max_err = local_max_err;
        }
    }

    if (max_restore_err_out) *max_restore_err_out = global_max_err;
    return 0;
}

/* =========================================================================
 * 2. GF(2) 4x4 Lookup Tables & Exact CPU Reference for C-Wall 3 Gate Hunter
 * ========================================================================= */

static uint16_t G_GL4_INV[65536];
static uint16_t G_GL3_LIST[168];
static uint16_t G_GL4_LIST[20160];
static int G_GL_TABLES_READY = 0;

static inline uint32_t _parity4(uint32_t x) {
    return (0x6996u >> (x & 15u)) & 1u;
}

static inline uint32_t _gf2_mat_vec4(uint32_t mat16, uint32_t v) {
    uint32_t r0 = _parity4((mat16) & v);
    uint32_t r1 = _parity4((mat16 >> 4) & v);
    uint32_t r2 = _parity4((mat16 >> 8) & v);
    uint32_t r3 = _parity4((mat16 >> 12) & v);
    return r0 | (r1 << 1) | (r2 << 2) | (r3 << 3);
}

static inline uint32_t _gf2_mat_mul4(uint32_t a, uint32_t b) {
    uint32_t b0 = b & 15u;
    uint32_t b1 = (b >> 4) & 15u;
    uint32_t b2 = (b >> 8) & 15u;
    uint32_t b3 = (b >> 12) & 15u;
    uint32_t out = 0u;
    for (uint32_t i = 0; i < 4u; ++i) {
        uint32_t ar = (a >> (4u * i)) & 15u;
        uint32_t row = ((ar & 1u) ? b0 : 0u) ^ ((ar & 2u) ? b1 : 0u)
                     ^ ((ar & 4u) ? b2 : 0u) ^ ((ar & 8u) ? b3 : 0u);
        out |= (row << (4u * i));
    }
    return out;
}

static inline uint32_t _gf2_outer4(uint32_t u, uint32_t p) {
    uint32_t out = 0u;
    if (u & 1u) out |= p;
    if (u & 2u) out |= (p << 4);
    if (u & 4u) out |= (p << 8);
    if (u & 8u) out |= (p << 12);
    return out;
}

static uint16_t _compute_gf2_inv4(uint32_t mat16) {
    uint32_t a[4], inv[4];
    for (int i = 0; i < 4; ++i) {
        a[i] = (mat16 >> (4 * i)) & 15u;
        inv[i] = 1u << i;
    }
    for (int col = 0; col < 4; ++col) {
        int piv = -1;
        for (int r = col; r < 4; ++r) {
            if ((a[r] >> col) & 1u) { piv = r; break; }
        }
        if (piv < 0) return 0u;
        if (piv != col) {
            uint32_t t = a[col]; a[col] = a[piv]; a[piv] = t;
            t = inv[col]; inv[col] = inv[piv]; inv[piv] = t;
        }
        for (int r = 0; r < 4; ++r) {
            if (r != col && ((a[r] >> col) & 1u)) {
                a[r] ^= a[col];
                inv[r] ^= inv[col];
            }
        }
    }
    return (uint16_t)(inv[0] | (inv[1] << 4) | (inv[2] << 8) | (inv[3] << 12));
}

static void _init_gl_tables(void) {
    if (G_GL_TABLES_READY) return;
    uint32_t n3 = 0u, n4 = 0u;
    for (uint32_t m = 0; m < 65536u; ++m) {
        uint16_t inv = _compute_gf2_inv4(m);
        G_GL4_INV[m] = inv;
        if (inv != 0u) {
            G_GL4_LIST[n4++] = (uint16_t)m;
            if (((m & 0xF000u) == 0x8000u) && ((m & 0x0888u) == 0u)) {
                G_GL3_LIST[n3++] = (uint16_t)m;
            }
        }
    }
    G_GL_TABLES_READY = 1;
}

/* Exact CPU evaluation of one candidate tid (identical RNG + logic to GPU PTX kernel!) */
static int _cpu_eval_wall3_candidate(
    uint32_t s_bits,
    uint32_t t_calls,
    uint32_t hunt_mode,
    uint64_t base_seed,
    uint32_t tid,
    eh_wall3_hit_t *hit_out
) {
    const uint32_t n_r = 1u << s_bits;
    const uint32_t r_mask = n_r - 1u;
    const uint32_t n_st = 1u << (s_bits + 1u);
    const uint32_t mask_s_rows = (s_bits == 3u) ? 0x0FFFu : 0xFFFFu;
    const uint32_t row3_fix = (s_bits == 3u) ? 0x8000u : 0x0000u;
    const uint32_t id_low = (s_bits == 3u) ? 0x0421u : 0x8421u;
    const uint16_t *gl_list = (s_bits == 3u) ? G_GL3_LIST : G_GL4_LIST;
    const uint32_t n_gl = (s_bits == 3u) ? 168u : 20160u;

    uint64_t rng = _splitmix64(base_seed ^ ((uint64_t)(tid + 1u) * 0x9E3779B97F4A7C15ULL));
    uint8_t gates[EH_HUNT_MAX_T][EH_HUNT_MAX_STATES];
    uint32_t nl_flags = 0u;

    if (hunt_mode == 1u) {
        /* Closed-form exact restoring peeled-branch nonlinear S_{2^{s+1}} manifold */
        rng = _splitmix64(rng);
        uint32_t p = 1u + (uint32_t)(rng % (uint64_t)r_mask);
        rng = _splitmix64(rng);
        uint32_t m_end = (uint32_t)gl_list[rng % n_gl];
        uint32_t m_end_inv = (uint32_t)G_GL4_INV[m_end];

        uint32_t A[2][EH_HUNT_MAX_T];
        uint32_t B[2][EH_HUNT_MAX_T];
        uint32_t mid_free = (t_calls >= 4u) ? (t_calls - 3u) : 1u;

        for (uint32_t c = 0; c < 2u; ++c) {
            uint32_t P = 0x8421u;
            uint32_t S_low = id_low;
            uint32_t acc_b = 0u;
            for (uint32_t j = 1u; j <= mid_free; ++j) {
                rng = _splitmix64(rng);
                uint32_t aj = (uint32_t)gl_list[rng % n_gl];
                rng = _splitmix64(rng);
                uint32_t bj = (uint32_t)(rng & (uint64_t)r_mask);
                A[c][j] = aj;
                B[c][j] = bj;
                P = _gf2_mat_mul4(aj, P);
                uint32_t ajS = _gf2_mat_mul4(aj, S_low | row3_fix) & mask_s_rows;
                S_low = (ajS ^ id_low) & mask_s_rows;
                acc_b = (j == 1u) ? bj : (_gf2_mat_vec4(aj, acc_b) ^ bj);
            }
            /* Note: S_low right after Call (mid_free) has I ^ A_m ^ A_m A_{m-1} ^ ... ^ P */
            /* Recompute exact S_low for call sequence: after Call 0: x, U1: A1 x, Call 1: (A1^I)x, ... */
            /* That matches the loop above because j=1: S_low starts at id_low, ajS = A1, S_low = A1 ^ I! */
            uint32_t pm_full = _gf2_mat_mul4(P, m_end_inv);
            uint32_t pm_low = pm_full & mask_s_rows;
            rng = _splitmix64(rng);
            uint32_t u0 = (uint32_t)(rng & (uint64_t)r_mask);
            rng = _splitmix64(rng);
            uint32_t b_tm2 = (uint32_t)(rng & (uint64_t)r_mask);

            uint32_t a_tm2 = 0u, a_tm2_inv = 0u, u_use = 0u;
            for (uint32_t tr = 0; tr < n_r; ++tr) {
                uint32_t uc = (u0 + tr) & r_mask;
                uint32_t v = _gf2_mat_vec4(pm_full, uc) & r_mask;
                uint32_t out_vp = _gf2_outer4(v, p) & mask_s_rows;
                uint32_t cand_inv = ((S_low ^ pm_low ^ out_vp) & mask_s_rows) | row3_fix;
                uint32_t inv_m = (uint32_t)G_GL4_INV[cand_inv];
                if (inv_m != 0u) {
                    a_tm2 = inv_m;
                    a_tm2_inv = cand_inv;
                    u_use = uc;
                    break;
                }
            }
            if (a_tm2 == 0u) return -1; /* Rare singular skip */

            A[c][t_calls - 2u] = a_tm2;
            B[c][t_calls - 2u] = b_tm2;
            acc_b = _gf2_mat_vec4(a_tm2, acc_b) ^ b_tm2;

            uint32_t p_inv = (uint32_t)G_GL4_INV[P];
            uint32_t a_tm1 = _gf2_mat_mul4(m_end, _gf2_mat_mul4(p_inv, a_tm2_inv));
            uint32_t b_tm1 = _gf2_mat_vec4(a_tm1, acc_b) ^ (c ? u_use : 0u);
            A[c][t_calls - 1u] = a_tm1;
            B[c][t_calls - 1u] = b_tm1;
        }
        if (A[0][1] != A[1][1] || A[0][t_calls - 2u] != A[1][t_calls - 2u]) nl_flags |= 1u;

        /* Build explicit bijective gate tables U_0 .. U_{t-1} */
        for (uint32_t st = 0; st < n_st; ++st) {
            uint32_t r = st & r_mask;
            uint32_t c = (st >> s_bits) & 1u;
            uint32_t pr = _parity4(r & p);
            gates[0][st] = (uint8_t)(r | ((c ^ pr) << s_bits));

            uint32_t c1 = c ^ pr;
            uint32_t r1 = (_gf2_mat_vec4(A[c1][1], r) ^ B[c1][1]) & r_mask;
            gates[1][st] = (uint8_t)(r1 | (c1 << s_bits));

            for (uint32_t j = 2u; j <= t_calls - 2u; ++j) {
                uint32_t rj = (_gf2_mat_vec4(A[c][j], r) ^ B[c][j]) & r_mask;
                gates[j][st] = (uint8_t)(rj | (c << s_bits));
            }
            uint32_t rf = (_gf2_mat_vec4(A[c][t_calls - 1u], r) ^ B[c][t_calls - 1u]) & r_mask;
            uint32_t cf = c ^ _parity4(rf & p);
            gates[t_calls - 1u][st] = (uint8_t)(rf | (cf << s_bits));
        }
    } else {
        /* Mode 0: General c-branched GL(s, F_2) + arbitrary f_j(r) + quadratic Toffoli shear */
        nl_flags |= 2u;
        for (uint32_t j = 0; j < t_calls; ++j) {
            rng = _splitmix64(rng);
            uint32_t a0 = (uint32_t)gl_list[rng % n_gl];
            rng = _splitmix64(rng);
            uint32_t a1 = (uint32_t)gl_list[rng % n_gl];
            rng = _splitmix64(rng);
            uint32_t b0 = (uint32_t)(rng & (uint64_t)r_mask);
            uint32_t b1 = (uint32_t)((rng >> 8) & (uint64_t)r_mask);
            uint32_t fmask = (uint32_t)((rng >> 16) & ((1ULL << n_r) - 1ULL));
            uint32_t tof_en = (uint32_t)((rng >> 32) & 1u);
            uint32_t td = (uint32_t)((rng >> 33) % s_bits);
            uint32_t ta = (td + 1u) % s_bits;
            uint32_t tb = (td + 2u) % s_bits;

            for (uint32_t st = 0; st < n_st; ++st) {
                uint32_t r = st & r_mask;
                uint32_t c = (st >> s_bits) & 1u;
                uint32_t c1 = c ^ ((fmask >> r) & 1u);
                uint32_t rt = r;
                if (tof_en) {
                    uint32_t bit = ((rt >> ta) & 1u) & ((rt >> tb) & 1u);
                    rt ^= (bit << td);
                }
                uint32_t r1 = (_gf2_mat_vec4(c1 ? a1 : a0, rt) ^ (c1 ? b1 : b0)) & r_mask;
                gates[j][st] = (uint8_t)(r1 | (c1 << s_bits));
            }
        }
    }

    /* Exhaustive 2^{2s} restoration check + EXACT F_2 Gaussian elimination for AND_s */
    uint32_t restore_err = 0u;
    uint32_t and_contra = 0u;
    uint8_t v_end[16];

    if (s_bits == 3u && t_calls == 4u) {
        uint64_t piv[56];
        uint8_t piv_rhs[56];
        memset(piv, 0, sizeof(piv));
        memset(piv_rhs, 0, sizeof(piv_rhs));

        for (uint32_t r = 0; r < 8u; ++r) {
            for (uint32_t x = 0; x < 8u; ++x) {
                uint32_t st = gates[0][r];
                uint64_t row = 1ULL << r;
                for (uint32_t j = 0; j < 3u; ++j) {
                    st ^= x;
                    row |= 1ULL << (8u + 16u * j + st);
                    st = gates[j + 1u][st];
                }
                st ^= x;
                if (x == 0u) {
                    v_end[r] = (uint8_t)st;
                } else if (st != v_end[r]) {
                    restore_err++;
                    if (hunt_mode == 0u) goto done_eval;
                }
                uint8_t rhs = (x == 7u) ? 1u : 0u;
                while (row != 0ULL) {
                    uint32_t col = 63u - (uint32_t)__builtin_clzll(row);
                    if (piv[col] != 0ULL) {
                        row ^= piv[col];
                        rhs ^= piv_rhs[col];
                    } else {
                        piv[col] = row;
                        piv_rhs[col] = rhs;
                        row = 0ULL;
                        rhs = 0u;
                        break;
                    }
                }
                if (rhs != 0u) and_contra++;
            }
        }
    } else {
        /* 192-bit exact F_2 Gaussian elimination (covers up to s=4, t=6 -> 176 cols!) */
        uint64_t piv[192][3];
        uint8_t piv_rhs[192];
        memset(piv, 0, sizeof(piv));
        memset(piv_rhs, 0, sizeof(piv_rhs));
        const uint32_t x_all = r_mask;

        for (uint32_t r = 0; r < n_r; ++r) {
            for (uint32_t x = 0; x < n_r; ++x) {
                uint32_t st = gates[0][r];
                uint64_t row[3] = { 0ULL, 0ULL, 0ULL };
                row[0] |= 1ULL << r;
                for (uint32_t j = 0; j < t_calls - 1u; ++j) {
                    st ^= x;
                    uint32_t bitpos = n_r + j * n_st + st;
                    row[bitpos >> 6] |= 1ULL << (bitpos & 63u);
                    st = gates[j + 1u][st];
                }
                st ^= x;
                if (x == 0u) {
                    v_end[r] = (uint8_t)st;
                } else if (st != v_end[r]) {
                    restore_err++;
                    if (hunt_mode == 0u) goto done_eval;
                }
                uint8_t rhs = (x == x_all) ? 1u : 0u;
                while (row[0] | row[1] | row[2]) {
                    uint32_t col;
                    if (row[2]) col = 128u + (63u - (uint32_t)__builtin_clzll(row[2]));
                    else if (row[1]) col = 64u + (63u - (uint32_t)__builtin_clzll(row[1]));
                    else col = 63u - (uint32_t)__builtin_clzll(row[0]);

                    if (piv[col][0] | piv[col][1] | piv[col][2]) {
                        row[0] ^= piv[col][0];
                        row[1] ^= piv[col][1];
                        row[2] ^= piv[col][2];
                        rhs ^= piv_rhs[col];
                    } else {
                        piv[col][0] = row[0];
                        piv[col][1] = row[1];
                        piv[col][2] = row[2];
                        piv_rhs[col] = rhs;
                        rhs = 0u;
                        break;
                    }
                }
                if (rhs != 0u) and_contra++;
            }
        }
    }

done_eval:
    if (hit_out) {
        hit_out->seed = base_seed;
        hit_out->tid = tid;
        hit_out->s_bits = s_bits;
        hit_out->t_calls = t_calls;
        hit_out->restore_errors = restore_err;
        hit_out->and_contra = and_contra;
        hit_out->nonlinear_flags = nl_flags;
        hit_out->gate_count = t_calls;
        for (uint32_t j = 0; j < t_calls; ++j) {
            memcpy(hit_out->gates[j], gates[j], n_st);
        }
    }
    return 0;
}

int eh_cpu_wall3_hunt(
    uint32_t s_bits,
    uint32_t t_calls,
    uint32_t hunt_mode,
    uint64_t base_seed,
    uint32_t n_candidates,
    uint32_t max_hits,
    int n_threads,
    eh_wall3_hit_t *hits_out,
    eh_wall3_summary_t *summary_out
) {
    if ((s_bits != 3u && s_bits != 4u) || t_calls < 4u || t_calls > 6u) return -2;
    if (n_threads < 1) n_threads = 1;
    _init_gl_tables();

    double t0 = _now_ms();
    uint64_t exact_rest = 0ULL;
    uint64_t zero_contra = 0ULL;
    uint32_t min_contra = 0xFFFFFFFFu;
    uint32_t stored = 0u;

    #pragma omp parallel num_threads(n_threads)
    {
        uint64_t l_rest = 0ULL, l_zero = 0ULL;
        uint32_t l_min = 0xFFFFFFFFu;

        #pragma omp for schedule(static)
        for (uint32_t tid = 0; tid < n_candidates; ++tid) {
            eh_wall3_hit_t h;
            if (_cpu_eval_wall3_candidate(s_bits, t_calls, hunt_mode, base_seed, tid, &h) != 0) {
                continue;
            }
            if (h.restore_errors == 0u) {
                l_rest++;
                if (h.and_contra < l_min) l_min = h.and_contra;
                if (h.and_contra == 0u) l_zero++;
                if (hits_out && max_hits > 0u && (h.and_contra == 0u || h.and_contra <= 8u)) {
                    #pragma omp critical
                    {
                        if (stored < max_hits) {
                            hits_out[stored++] = h;
                        }
                    }
                }
            }
        }

        #pragma omp critical
        {
            exact_rest += l_rest;
            zero_contra += l_zero;
            if (l_min < min_contra) min_contra = l_min;
        }
    }

    if (summary_out) {
        summary_out->total_candidates = (uint64_t)n_candidates;
        summary_out->exact_restoring = exact_rest;
        summary_out->zero_contra_hits = zero_contra;
        summary_out->min_contra_restoring = min_contra;
        summary_out->num_hits_stored = stored;
        summary_out->kernel_ms = _now_ms() - t0;
        summary_out->used_gpu = 0;
    }
    return 0;
}

/* =========================================================================
 * 3. Native CUDA Driver API (libcuda.so.1) + Inline PTX 7.0 Kernels (Zero nvcc!)
 * ========================================================================= */

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuCtxSynchronize)(void);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int, unsigned int,
    void *, void **, void **
);

static const char *EH_PTX_SRC =
".version 7.0\n"
".target sm_60\n"
".address_size 64\n"
"\n"
"/* --- Helper 1: exact Q16 shear dst +=/-= Q16(src @ M), zero FMA --- */\n"
".func _sl4_apply_shear(\n"
"    .reg .u64 p_src,\n"
"    .reg .u64 p_dst,\n"
"    .reg .u64 p_mat,\n"
"    .reg .u32 dh,\n"
"    .reg .u32 sub_flag\n"
") {\n"
"    .reg .u32 %r_i, %r_j, %r_idx;\n"
"    .reg .u64 %rd_off, %rd_ptr;\n"
"    .reg .f64 %fd_acc, %fd_s, %fd_m, %fd_p, %fd_q, %fd_d;\n"
"    .reg .pred %p0, %p1, %psub;\n"
"    setp.ne.u32 %psub, sub_flag, 0;\n"
"    mov.u32 %r_j, 0;\n"
"SH_J:\n"
"    setp.ge.u32 %p0, %r_j, dh;\n"
"    @%p0 bra SH_DONE;\n"
"    mov.f64 %fd_acc, 0d0000000000000000;\n"
"    mov.u32 %r_i, 0;\n"
"SH_I:\n"
"    setp.ge.u32 %p1, %r_i, dh;\n"
"    @%p1 bra SH_UPD;\n"
"    cvt.u64.u32 %rd_off, %r_i;\n"
"    shl.b64 %rd_off, %rd_off, 3;\n"
"    add.u64 %rd_ptr, p_src, %rd_off;\n"
"    ld.f64 %fd_s, [%rd_ptr];\n"
"    mad.lo.u32 %r_idx, %r_i, dh, %r_j;\n"
"    cvt.u64.u32 %rd_off, %r_idx;\n"
"    shl.b64 %rd_off, %rd_off, 3;\n"
"    add.u64 %rd_ptr, p_mat, %rd_off;\n"
"    ld.global.f64 %fd_m, [%rd_ptr];\n"
"    mul.rn.f64 %fd_p, %fd_s, %fd_m;\n"
"    add.rn.f64 %fd_acc, %fd_acc, %fd_p;\n"
"    add.u32 %r_i, %r_i, 1;\n"
"    bra SH_I;\n"
"SH_UPD:\n"
"    mul.rn.f64 %fd_q, %fd_acc, 0d40f0000000000000;\n"
"    cvt.rni.f64.f64 %fd_q, %fd_q;\n"
"    mul.rn.f64 %fd_q, %fd_q, 0d3ef0000000000000;\n"
"    cvt.u64.u32 %rd_off, %r_j;\n"
"    shl.b64 %rd_off, %rd_off, 3;\n"
"    add.u64 %rd_ptr, p_dst, %rd_off;\n"
"    ld.f64 %fd_d, [%rd_ptr];\n"
"    @%psub bra SH_DO_SUB;\n"
"    add.rn.f64 %fd_d, %fd_d, %fd_q;\n"
"    bra SH_STORE;\n"
"SH_DO_SUB:\n"
"    sub.rn.f64 %fd_d, %fd_d, %fd_q;\n"
"SH_STORE:\n"
"    st.f64 [%rd_ptr], %fd_d;\n"
"    add.u32 %r_j, %r_j, 1;\n"
"    bra SH_J;\n"
"SH_DONE:\n"
"    ret;\n"
"}\n"
"\n"
"/* --- Helper 2: exact reverse shear + STE gradient accumulation via sm_60 red.global.add.f64 --- */\n"
".func _sl4_rev_grad_shear(\n"
"    .reg .u64 p_src,\n"
"    .reg .u64 p_dst,\n"
"    .reg .u64 p_gsrc,\n"
"    .reg .u64 p_gdst,\n"
"    .reg .u64 p_mat,\n"
"    .reg .u64 p_gmat,\n"
"    .reg .u32 dh\n"
") {\n"
"    .reg .u32 %r_i, %r_j, %r_idx;\n"
"    .reg .u64 %rd_off, %rd_ptr;\n"
"    .reg .f64 %fd_s, %fd_gj, %fd_m, %fd_p, %fd_acc, %fd_gs;\n"
"    .reg .pred %p0, %p1;\n"
"    call _sl4_apply_shear, (p_src, p_dst, p_mat, dh, 1);\n"
"    mov.u32 %r_i, 0;\n"
"RG_I:\n"
"    setp.ge.u32 %p0, %r_i, dh;\n"
"    @%p0 bra RG_DONE;\n"
"    cvt.u64.u32 %rd_off, %r_i;\n"
"    shl.b64 %rd_off, %rd_off, 3;\n"
"    add.u64 %rd_ptr, p_src, %rd_off;\n"
"    ld.f64 %fd_s, [%rd_ptr];\n"
"    mov.f64 %fd_acc, 0d0000000000000000;\n"
"    mov.u32 %r_j, 0;\n"
"RG_J:\n"
"    setp.ge.u32 %p1, %r_j, dh;\n"
"    @%p1 bra RG_UPD;\n"
"    cvt.u64.u32 %rd_off, %r_j;\n"
"    shl.b64 %rd_off, %rd_off, 3;\n"
"    add.u64 %rd_ptr, p_gdst, %rd_off;\n"
"    ld.f64 %fd_gj, [%rd_ptr];\n"
"    mad.lo.u32 %r_idx, %r_i, dh, %r_j;\n"
"    cvt.u64.u32 %rd_off, %r_idx;\n"
"    shl.b64 %rd_off, %rd_off, 3;\n"
"    add.u64 %rd_ptr, p_gmat, %rd_off;\n"
"    mul.rn.f64 %fd_p, %fd_s, %fd_gj;\n"
"    red.global.add.f64 [%rd_ptr], %fd_p;\n"
"    add.u64 %rd_ptr, p_mat, %rd_off;\n"
"    ld.global.f64 %fd_m, [%rd_ptr];\n"
"    mul.rn.f64 %fd_p, %fd_m, %fd_gj;\n"
"    add.rn.f64 %fd_acc, %fd_acc, %fd_p;\n"
"    add.u32 %r_j, %r_j, 1;\n"
"    bra RG_J;\n"
"RG_UPD:\n"
"    cvt.u64.u32 %rd_off, %r_i;\n"
"    shl.b64 %rd_off, %rd_off, 3;\n"
"    add.u64 %rd_ptr, p_gsrc, %rd_off;\n"
"    ld.f64 %fd_gs, [%rd_ptr];\n"
"    add.rn.f64 %fd_gs, %fd_gs, %fd_acc;\n"
"    st.f64 [%rd_ptr], %fd_gs;\n"
"    add.u32 %r_i, %r_i, 1;\n"
"    bra RG_I;\n"
"RG_DONE:\n"
"    ret;\n"
"}\n"
"\n"
"/* --- Kernel 12A-1: 2-Pass Catalytic 4-Shear SL(2d) Rollout + Exact Algebraic Reverse --- */\n"
".visible .entry eh_ptx_sl4_rollout(\n"
"    .param .u64 p_m1,\n"
"    .param .u64 p_m2,\n"
"    .param .u64 p_m3,\n"
"    .param .u64 p_m4,\n"
"    .param .u64 p_eq,\n"
"    .param .u64 p_w0,\n"
"    .param .u64 p_words,\n"
"    .param .u64 p_delta,\n"
"    .param .u64 p_w1e,\n"
"    .param .u64 p_rec1,\n"
"    .param .u64 p_rec2,\n"
"    .param .u32 p_nbatch,\n"
"    .param .u32 p_seqlen,\n"
"    .param .u32 p_ntok,\n"
"    .param .u32 p_dh,\n"
"    .param .u32 p_uncomp\n"
") {\n"
"    .local .align 8 .b8 la[128];\n"
"    .local .align 8 .b8 lb[128];\n"
"    .local .align 8 .b8 lw1[256];\n"
"    .reg .u32 %r<20>;\n"
"    .reg .u64 %rd<28>;\n"
"    .reg .f64 %fd<8>;\n"
"    .reg .pred %p<10>;\n"
"\n"
"    mov.u32 %r0, %ctaid.x;\n"
"    mov.u32 %r1, %ntid.x;\n"
"    mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2;\n"
"    ld.param.u32 %r4, [p_nbatch];\n"
"    setp.ge.u32 %p0, %r3, %r4;\n"
"    @%p0 bra RL_DONE;\n"
"\n"
"    ld.param.u64 %rd0, [p_m1];\n"
"    ld.param.u64 %rd1, [p_m2];\n"
"    ld.param.u64 %rd2, [p_m3];\n"
"    ld.param.u64 %rd3, [p_m4];\n"
"    ld.param.u64 %rd4, [p_eq];\n"
"    ld.param.u64 %rd5, [p_w0];\n"
"    ld.param.u64 %rd6, [p_words];\n"
"    ld.param.u64 %rd7, [p_delta];\n"
"    ld.param.u64 %rd8, [p_w1e];\n"
"    ld.param.u64 %rd9, [p_rec1];\n"
"    ld.param.u64 %rd10, [p_rec2];\n"
"    ld.param.u32 %r5, [p_seqlen];\n"
"    ld.param.u32 %r6, [p_ntok];\n"
"    ld.param.u32 %r7, [p_dh];\n"
"    ld.param.u32 %r8, [p_uncomp];\n"
"\n"
"    shl.b32 %r9, %r7, 1;\n"             /* d_tot = 2*dh */
"    mul.lo.u32 %r10, %r7, %r7;\n"       /* mat_sz = dh*dh */
"    cvta.local.u64 %rd11, la;\n"
"    cvta.local.u64 %rd12, lb;\n"
"    cvta.local.u64 %rd13, lw1;\n"
"\n"
"    /* Base pointer for this sample's w0 and words */\n"
"    mul.wide.u32 %rd14, %r3, %r9;\n"
"    shl.b64 %rd14, %rd14, 3;\n"         /* byte offset idx * d_tot * 8 */
"    mul.wide.u32 %rd15, %r3, %r5;\n"
"    shl.b64 %rd15, %rd15, 2;\n"         /* byte offset idx * seq_len * 4 */
"    add.u64 %rd16, %rd6, %rd15;\n"      /* w_seq ptr */
"\n"
"    /* Load w1 = w0 + e_q into la, lb */\n"
"    mov.u32 %r11, 0;\n"
"RL_LD1:\n"
"    setp.ge.u32 %p1, %r11, %r7;\n"
"    @%p1 bra RL_P1_FWD;\n"
"    cvt.u64.u32 %rd17, %r11;\n"
"    shl.b64 %rd17, %rd17, 3;\n"
"    add.u64 %rd18, %rd5, %rd14;\n"
"    add.u64 %rd19, %rd18, %rd17;\n"
"    ld.global.f64 %fd0, [%rd19];\n"
"    add.u64 %rd20, %rd4, %rd17;\n"
"    ld.global.f64 %fd1, [%rd20];\n"
"    add.rn.f64 %fd0, %fd0, %fd1;\n"
"    add.u64 %rd21, %rd11, %rd17;\n"
"    st.f64 [%rd21], %fd0;\n"
"    add.u32 %r12, %r11, %r7;\n"
"    cvt.u64.u32 %rd22, %r12;\n"
"    shl.b64 %rd22, %rd22, 3;\n"
"    add.u64 %rd19, %rd18, %rd22;\n"
"    ld.global.f64 %fd2, [%rd19];\n"
"    add.u64 %rd20, %rd4, %rd22;\n"
"    ld.global.f64 %fd3, [%rd20];\n"
"    add.rn.f64 %fd2, %fd2, %fd3;\n"
"    add.u64 %rd21, %rd12, %rd17;\n"
"    st.f64 [%rd21], %fd2;\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra RL_LD1;\n"
"\n"
"RL_P1_FWD:\n"
"    mov.u32 %r11, 0;\n"
"RL_P1_FL:\n"
"    setp.ge.u32 %p1, %r11, %r5;\n"
"    @%p1 bra RL_P1_SAVE;\n"
"    cvt.u64.u32 %rd17, %r11;\n"
"    shl.b64 %rd17, %rd17, 2;\n"
"    add.u64 %rd18, %rd16, %rd17;\n"
"    ld.global.u32 %r12, [%rd18];\n"
"    setp.ge.u32 %p2, %r12, %r6;\n"
"    @%p2 bra RL_P1_FN;\n"
"    mul.wide.u32 %rd19, %r12, %r10;\n"
"    shl.b64 %rd19, %rd19, 3;\n"
"    add.u64 %rd20, %rd0, %rd19;\n"
"    call _sl4_apply_shear, (%rd11, %rd12, %rd20, %r7, 0);\n"
"    add.u64 %rd20, %rd1, %rd19;\n"
"    call _sl4_apply_shear, (%rd12, %rd11, %rd20, %r7, 0);\n"
"    add.u64 %rd20, %rd2, %rd19;\n"
"    call _sl4_apply_shear, (%rd11, %rd12, %rd20, %r7, 0);\n"
"    add.u64 %rd20, %rd3, %rd19;\n"
"    call _sl4_apply_shear, (%rd12, %rd11, %rd20, %r7, 0);\n"
"RL_P1_FN:\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra RL_P1_FL;\n"
"\n"
"RL_P1_SAVE:\n"
"    mov.u32 %r11, 0;\n"
"RL_P1_SL:\n"
"    setp.ge.u32 %p1, %r11, %r7;\n"
"    @%p1 bra RL_P1_REV;\n"
"    cvt.u64.u32 %rd17, %r11;\n"
"    shl.b64 %rd17, %rd17, 3;\n"
"    add.u64 %rd18, %rd11, %rd17;\n"
"    ld.f64 %fd0, [%rd18];\n"
"    add.u64 %rd19, %rd13, %rd17;\n"
"    st.f64 [%rd19], %fd0;\n"
"    add.u64 %rd18, %rd12, %rd17;\n"
"    ld.f64 %fd1, [%rd18];\n"
"    add.u32 %r12, %r11, %r7;\n"
"    cvt.u64.u32 %rd20, %r12;\n"
"    shl.b64 %rd20, %rd20, 3;\n"
"    add.u64 %rd19, %rd13, %rd20;\n"
"    st.f64 [%rd19], %fd1;\n"
"    setp.eq.u64 %p2, %rd8, 0;\n"
"    @%p2 bra RL_P1_SN;\n"
"    add.u64 %rd21, %rd8, %rd14;\n"
"    add.u64 %rd22, %rd21, %rd17;\n"
"    st.global.f64 [%rd22], %fd0;\n"
"    add.u64 %rd22, %rd21, %rd20;\n"
"    st.global.f64 [%rd22], %fd1;\n"
"RL_P1_SN:\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra RL_P1_SL;\n"
"\n"
"RL_P1_REV:\n"
"    setp.eq.u32 %p1, %r8, 0;\n"
"    @%p1 bra RL_REC1_ST;\n"
"    mov.u32 %r11, %r5;\n"
"RL_P1_RL:\n"
"    setp.eq.u32 %p2, %r11, 0;\n"
"    @%p2 bra RL_SUB_EQ;\n"
"    sub.u32 %r11, %r11, 1;\n"
"    cvt.u64.u32 %rd17, %r11;\n"
"    shl.b64 %rd17, %rd17, 2;\n"
"    add.u64 %rd18, %rd16, %rd17;\n"
"    ld.global.u32 %r12, [%rd18];\n"
"    setp.ge.u32 %p3, %r12, %r6;\n"
"    @%p3 bra RL_P1_RL;\n"
"    mul.wide.u32 %rd19, %r12, %r10;\n"
"    shl.b64 %rd19, %rd19, 3;\n"
"    add.u64 %rd20, %rd3, %rd19;\n"
"    call _sl4_apply_shear, (%rd12, %rd11, %rd20, %r7, 1);\n"
"    add.u64 %rd20, %rd2, %rd19;\n"
"    call _sl4_apply_shear, (%rd11, %rd12, %rd20, %r7, 1);\n"
"    add.u64 %rd20, %rd1, %rd19;\n"
"    call _sl4_apply_shear, (%rd12, %rd11, %rd20, %r7, 1);\n"
"    add.u64 %rd20, %rd0, %rd19;\n"
"    call _sl4_apply_shear, (%rd11, %rd12, %rd20, %r7, 1);\n"
"    bra RL_P1_RL;\n"
"\n"
"RL_SUB_EQ:\n"
"    mov.u32 %r11, 0;\n"
"RL_SE_L:\n"
"    setp.ge.u32 %p1, %r11, %r7;\n"
"    @%p1 bra RL_REC1_ST;\n"
"    cvt.u64.u32 %rd17, %r11;\n"
"    shl.b64 %rd17, %rd17, 3;\n"
"    add.u64 %rd18, %rd11, %rd17;\n"
"    ld.f64 %fd0, [%rd18];\n"
"    add.u64 %rd19, %rd4, %rd17;\n"
"    ld.global.f64 %fd1, [%rd19];\n"
"    sub.rn.f64 %fd0, %fd0, %fd1;\n"
"    st.f64 [%rd18], %fd0;\n"
"    add.u64 %rd18, %rd12, %rd17;\n"
"    ld.f64 %fd2, [%rd18];\n"
"    add.u32 %r12, %r11, %r7;\n"
"    cvt.u64.u32 %rd20, %r12;\n"
"    shl.b64 %rd20, %rd20, 3;\n"
"    add.u64 %rd19, %rd4, %rd20;\n"
"    ld.global.f64 %fd3, [%rd19];\n"
"    sub.rn.f64 %fd2, %fd2, %fd3;\n"
"    st.f64 [%rd18], %fd2;\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra RL_SE_L;\n"
"\n"
"RL_REC1_ST:\n"
"    setp.eq.u64 %p1, %rd9, 0;\n"
"    @%p1 bra RL_P2_FWD;\n"
"    mov.u32 %r11, 0;\n"
"RL_R1_L:\n"
"    setp.ge.u32 %p2, %r11, %r7;\n"
"    @%p2 bra RL_P2_FWD;\n"
"    cvt.u64.u32 %rd17, %r11;\n"
"    shl.b64 %rd17, %rd17, 3;\n"
"    add.u64 %rd18, %rd11, %rd17;\n"
"    ld.f64 %fd0, [%rd18];\n"
"    add.u64 %rd19, %rd9, %rd14;\n"
"    add.u64 %rd20, %rd19, %rd17;\n"
"    st.global.f64 [%rd20], %fd0;\n"
"    add.u64 %rd18, %rd12, %rd17;\n"
"    ld.f64 %fd1, [%rd18];\n"
"    add.u32 %r12, %r11, %r7;\n"
"    cvt.u64.u32 %rd21, %r12;\n"
"    shl.b64 %rd21, %rd21, 3;\n"
"    add.u64 %rd20, %rd19, %rd21;\n"
"    st.global.f64 [%rd20], %fd1;\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra RL_R1_L;\n"
"\n"
"RL_P2_FWD:\n"
"    mov.u32 %r11, 0;\n"
"RL_P2_FL:\n"
"    setp.ge.u32 %p1, %r11, %r5;\n"
"    @%p1 bra RL_DELTA;\n"
"    cvt.u64.u32 %rd17, %r11;\n"
"    shl.b64 %rd17, %rd17, 2;\n"
"    add.u64 %rd18, %rd16, %rd17;\n"
"    ld.global.u32 %r12, [%rd18];\n"
"    setp.ge.u32 %p2, %r12, %r6;\n"
"    @%p2 bra RL_P2_FN;\n"
"    mul.wide.u32 %rd19, %r12, %r10;\n"
"    shl.b64 %rd19, %rd19, 3;\n"
"    add.u64 %rd20, %rd0, %rd19;\n"
"    call _sl4_apply_shear, (%rd11, %rd12, %rd20, %r7, 0);\n"
"    add.u64 %rd20, %rd1, %rd19;\n"
"    call _sl4_apply_shear, (%rd12, %rd11, %rd20, %r7, 0);\n"
"    add.u64 %rd20, %rd2, %rd19;\n"
"    call _sl4_apply_shear, (%rd11, %rd12, %rd20, %r7, 0);\n"
"    add.u64 %rd20, %rd3, %rd19;\n"
"    call _sl4_apply_shear, (%rd12, %rd11, %rd20, %r7, 0);\n"
"RL_P2_FN:\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra RL_P2_FL;\n"
"\n"
"RL_DELTA:\n"
"    mov.u32 %r11, 0;\n"
"RL_DL_L:\n"
"    setp.ge.u32 %p1, %r11, %r7;\n"
"    @%p1 bra RL_P2_REV;\n"
"    cvt.u64.u32 %rd17, %r11;\n"
"    shl.b64 %rd17, %rd17, 3;\n"
"    add.u64 %rd18, %rd13, %rd17;\n"
"    ld.f64 %fd0, [%rd18];\n"
"    add.u64 %rd19, %rd11, %rd17;\n"
"    ld.f64 %fd1, [%rd19];\n"
"    sub.rn.f64 %fd0, %fd0, %fd1;\n"
"    add.u64 %rd20, %rd7, %rd14;\n"
"    add.u64 %rd21, %rd20, %rd17;\n"
"    st.global.f64 [%rd21], %fd0;\n"
"    add.u32 %r12, %r11, %r7;\n"
"    cvt.u64.u32 %rd22, %r12;\n"
"    shl.b64 %rd22, %rd22, 3;\n"
"    add.u64 %rd18, %rd13, %rd22;\n"
"    ld.f64 %fd2, [%rd18];\n"
"    add.u64 %rd19, %rd12, %rd17;\n"
"    ld.f64 %fd3, [%rd19];\n"
"    sub.rn.f64 %fd2, %fd2, %fd3;\n"
"    add.u64 %rd21, %rd20, %rd22;\n"
"    st.global.f64 [%rd21], %fd2;\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra RL_DL_L;\n"
"\n"
"RL_P2_REV:\n"
"    setp.eq.u32 %p1, %r8, 0;\n"
"    @%p1 bra RL_REC2_ST;\n"
"    mov.u32 %r11, %r5;\n"
"RL_P2_RL:\n"
"    setp.eq.u32 %p2, %r11, 0;\n"
"    @%p2 bra RL_REC2_ST;\n"
"    sub.u32 %r11, %r11, 1;\n"
"    cvt.u64.u32 %rd17, %r11;\n"
"    shl.b64 %rd17, %rd17, 2;\n"
"    add.u64 %rd18, %rd16, %rd17;\n"
"    ld.global.u32 %r12, [%rd18];\n"
"    setp.ge.u32 %p3, %r12, %r6;\n"
"    @%p3 bra RL_P2_RL;\n"
"    mul.wide.u32 %rd19, %r12, %r10;\n"
"    shl.b64 %rd19, %rd19, 3;\n"
"    add.u64 %rd20, %rd3, %rd19;\n"
"    call _sl4_apply_shear, (%rd12, %rd11, %rd20, %r7, 1);\n"
"    add.u64 %rd20, %rd2, %rd19;\n"
"    call _sl4_apply_shear, (%rd11, %rd12, %rd20, %r7, 1);\n"
"    add.u64 %rd20, %rd1, %rd19;\n"
"    call _sl4_apply_shear, (%rd12, %rd11, %rd20, %r7, 1);\n"
"    add.u64 %rd20, %rd0, %rd19;\n"
"    call _sl4_apply_shear, (%rd11, %rd12, %rd20, %r7, 1);\n"
"    bra RL_P2_RL;\n"
"\n"
"RL_REC2_ST:\n"
"    setp.eq.u64 %p1, %rd10, 0;\n"
"    @%p1 bra RL_DONE;\n"
"    mov.u32 %r11, 0;\n"
"RL_R2_L:\n"
"    setp.ge.u32 %p2, %r11, %r7;\n"
"    @%p2 bra RL_DONE;\n"
"    cvt.u64.u32 %rd17, %r11;\n"
"    shl.b64 %rd17, %rd17, 3;\n"
"    add.u64 %rd18, %rd11, %rd17;\n"
"    ld.f64 %fd0, [%rd18];\n"
"    add.u64 %rd19, %rd10, %rd14;\n"
"    add.u64 %rd20, %rd19, %rd17;\n"
"    st.global.f64 [%rd20], %fd0;\n"
"    add.u64 %rd18, %rd12, %rd17;\n"
"    ld.f64 %fd1, [%rd18];\n"
"    add.u32 %r12, %r11, %r7;\n"
"    cvt.u64.u32 %rd21, %r12;\n"
"    shl.b64 %rd21, %rd21, 3;\n"
"    add.u64 %rd20, %rd19, %rd21;\n"
"    st.global.f64 [%rd20], %fd1;\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra RL_R2_L;\n"
"RL_DONE:\n"
"    ret;\n"
"}\n"
"\n"
"/* --- Kernel 12A-2: Fused O(1)-RAM Algebraic-Reverse Backprop --- */\n"
".visible .entry eh_ptx_sl4_o1_grad(\n"
"    .param .u64 p_m1,\n"
"    .param .u64 p_m2,\n"
"    .param .u64 p_m3,\n"
"    .param .u64 p_m4,\n"
"    .param .u64 p_eq,\n"
"    .param .u64 p_w0,\n"
"    .param .u64 p_words,\n"
"    .param .u64 p_ddelta,\n"
"    .param .u64 p_gm1,\n"
"    .param .u64 p_gm2,\n"
"    .param .u64 p_gm3,\n"
"    .param .u64 p_gm4,\n"
"    .param .u64 p_ge,\n"
"    .param .u64 p_errs,\n"
"    .param .u32 p_nbatch,\n"
"    .param .u32 p_seqlen,\n"
"    .param .u32 p_ntok,\n"
"    .param .u32 p_dh\n"
") {\n"
"    .local .align 8 .b8 la[128];\n"
"    .local .align 8 .b8 lb[128];\n"
"    .local .align 8 .b8 lga[128];\n"
"    .local .align 8 .b8 lgb[128];\n"
"    .reg .u32 %r<20>;\n"
"    .reg .u64 %rd<32>;\n"
"    .reg .f64 %fd<10>;\n"
"    .reg .pred %p<10>;\n"
"\n"
"    mov.u32 %r0, %ctaid.x;\n"
"    mov.u32 %r1, %ntid.x;\n"
"    mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2;\n"
"    ld.param.u32 %r4, [p_nbatch];\n"
"    setp.ge.u32 %p0, %r3, %r4;\n"
"    @%p0 bra GR_DONE;\n"
"\n"
"    ld.param.u64 %rd0, [p_m1];\n"
"    ld.param.u64 %rd1, [p_m2];\n"
"    ld.param.u64 %rd2, [p_m3];\n"
"    ld.param.u64 %rd3, [p_m4];\n"
"    ld.param.u64 %rd4, [p_eq];\n"
"    ld.param.u64 %rd5, [p_w0];\n"
"    ld.param.u64 %rd6, [p_words];\n"
"    ld.param.u64 %rd7, [p_ddelta];\n"
"    ld.param.u64 %rd8, [p_gm1];\n"
"    ld.param.u64 %rd9, [p_gm2];\n"
"    ld.param.u64 %rd10, [p_gm3];\n"
"    ld.param.u64 %rd11, [p_gm4];\n"
"    ld.param.u64 %rd12, [p_ge];\n"
"    ld.param.u64 %rd13, [p_errs];\n"
"    ld.param.u32 %r5, [p_seqlen];\n"
"    ld.param.u32 %r6, [p_ntok];\n"
"    ld.param.u32 %r7, [p_dh];\n"
"\n"
"    shl.b32 %r9, %r7, 1;\n"
"    mul.lo.u32 %r10, %r7, %r7;\n"
"    cvta.local.u64 %rd14, la;\n"
"    cvta.local.u64 %rd15, lb;\n"
"    cvta.local.u64 %rd16, lga;\n"
"    cvta.local.u64 %rd17, lgb;\n"
"\n"
"    mul.wide.u32 %rd18, %r3, %r9;\n"
"    shl.b64 %rd18, %rd18, 3;\n"
"    mul.wide.u32 %rd19, %r3, %r5;\n"
"    shl.b64 %rd19, %rd19, 2;\n"
"    add.u64 %rd20, %rd6, %rd19;\n"      /* w_seq */
"    mov.f64 %fd9, 0d0000000000000000;\n" /* max_err */
"\n"
"    /* Pass 1 forward: w1 = w0 + e_q */\n"
"    mov.u32 %r11, 0;\n"
"GR_LD1:\n"
"    setp.ge.u32 %p1, %r11, %r7;\n"
"    @%p1 bra GR_P1F;\n"
"    cvt.u64.u32 %rd21, %r11;\n"
"    shl.b64 %rd21, %rd21, 3;\n"
"    add.u64 %rd22, %rd5, %rd18;\n"
"    add.u64 %rd23, %rd22, %rd21;\n"
"    ld.global.f64 %fd0, [%rd23];\n"
"    add.u64 %rd24, %rd4, %rd21;\n"
"    ld.global.f64 %fd1, [%rd24];\n"
"    add.rn.f64 %fd0, %fd0, %fd1;\n"
"    add.u64 %rd25, %rd14, %rd21;\n"
"    st.f64 [%rd25], %fd0;\n"
"    add.u32 %r12, %r11, %r7;\n"
"    cvt.u64.u32 %rd26, %r12;\n"
"    shl.b64 %rd26, %rd26, 3;\n"
"    add.u64 %rd23, %rd22, %rd26;\n"
"    ld.global.f64 %fd2, [%rd23];\n"
"    add.u64 %rd24, %rd4, %rd26;\n"
"    ld.global.f64 %fd3, [%rd24];\n"
"    add.rn.f64 %fd2, %fd2, %fd3;\n"
"    add.u64 %rd25, %rd15, %rd21;\n"
"    st.f64 [%rd25], %fd2;\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra GR_LD1;\n"
"\n"
"GR_P1F:\n"
"    mov.u32 %r11, 0;\n"
"GR_P1FL:\n"
"    setp.ge.u32 %p1, %r11, %r5;\n"
"    @%p1 bra GR_P1GLD;\n"
"    cvt.u64.u32 %rd21, %r11;\n"
"    shl.b64 %rd21, %rd21, 2;\n"
"    add.u64 %rd22, %rd20, %rd21;\n"
"    ld.global.u32 %r12, [%rd22];\n"
"    setp.ge.u32 %p2, %r12, %r6;\n"
"    @%p2 bra GR_P1FN;\n"
"    mul.wide.u32 %rd23, %r12, %r10;\n"
"    shl.b64 %rd23, %rd23, 3;\n"
"    add.u64 %rd24, %rd0, %rd23;\n"
"    call _sl4_apply_shear, (%rd14, %rd15, %rd24, %r7, 0);\n"
"    add.u64 %rd24, %rd1, %rd23;\n"
"    call _sl4_apply_shear, (%rd15, %rd14, %rd24, %r7, 0);\n"
"    add.u64 %rd24, %rd2, %rd23;\n"
"    call _sl4_apply_shear, (%rd14, %rd15, %rd24, %r7, 0);\n"
"    add.u64 %rd24, %rd3, %rd23;\n"
"    call _sl4_apply_shear, (%rd15, %rd14, %rd24, %r7, 0);\n"
"GR_P1FN:\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra GR_P1FL;\n"
"\n"
"GR_P1GLD:\n"
"    mov.u32 %r11, 0;\n"
"GR_P1GL:\n"
"    setp.ge.u32 %p1, %r11, %r7;\n"
"    @%p1 bra GR_P1REV;\n"
"    cvt.u64.u32 %rd21, %r11;\n"
"    shl.b64 %rd21, %rd21, 3;\n"
"    add.u64 %rd22, %rd7, %rd18;\n"
"    add.u64 %rd23, %rd22, %rd21;\n"
"    ld.global.f64 %fd0, [%rd23];\n"
"    add.u64 %rd24, %rd16, %rd21;\n"
"    st.f64 [%rd24], %fd0;\n"
"    add.u32 %r12, %r11, %r7;\n"
"    cvt.u64.u32 %rd25, %r12;\n"
"    shl.b64 %rd25, %rd25, 3;\n"
"    add.u64 %rd23, %rd22, %rd25;\n"
"    ld.global.f64 %fd1, [%rd23];\n"
"    add.u64 %rd24, %rd17, %rd21;\n"
"    st.f64 [%rd24], %fd1;\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra GR_P1GL;\n"
"\n"
"GR_P1REV:\n"
"    mov.u32 %r11, %r5;\n"
"GR_P1RL:\n"
"    setp.eq.u32 %p1, %r11, 0;\n"
"    @%p1 bra GR_GE_ACC;\n"
"    sub.u32 %r11, %r11, 1;\n"
"    cvt.u64.u32 %rd21, %r11;\n"
"    shl.b64 %rd21, %rd21, 2;\n"
"    add.u64 %rd22, %rd20, %rd21;\n"
"    ld.global.u32 %r12, [%rd22];\n"
"    setp.ge.u32 %p2, %r12, %r6;\n"
"    @%p2 bra GR_P1RL;\n"
"    mul.wide.u32 %rd23, %r12, %r10;\n"
"    shl.b64 %rd23, %rd23, 3;\n"
"    add.u64 %rd24, %rd3, %rd23;\n"
"    add.u64 %rd25, %rd11, %rd23;\n"
"    call _sl4_rev_grad_shear, (%rd15, %rd14, %rd17, %rd16, %rd24, %rd25, %r7);\n"
"    add.u64 %rd24, %rd2, %rd23;\n"
"    add.u64 %rd25, %rd10, %rd23;\n"
"    call _sl4_rev_grad_shear, (%rd14, %rd15, %rd16, %rd17, %rd24, %rd25, %r7);\n"
"    add.u64 %rd24, %rd1, %rd23;\n"
"    add.u64 %rd25, %rd9, %rd23;\n"
"    call _sl4_rev_grad_shear, (%rd15, %rd14, %rd17, %rd16, %rd24, %rd25, %r7);\n"
"    add.u64 %rd24, %rd0, %rd23;\n"
"    add.u64 %rd25, %rd8, %rd23;\n"
"    call _sl4_rev_grad_shear, (%rd14, %rd15, %rd16, %rd17, %rd24, %rd25, %r7);\n"
"    bra GR_P1RL;\n"
"\n"
"GR_GE_ACC:\n"
"    mov.u32 %r11, 0;\n"
"GR_GEL:\n"
"    setp.ge.u32 %p1, %r11, %r7;\n"
"    @%p1 bra GR_P2F;\n"
"    cvt.u64.u32 %rd21, %r11;\n"
"    shl.b64 %rd21, %rd21, 3;\n"
"    add.u64 %rd22, %rd16, %rd21;\n"
"    ld.f64 %fd0, [%rd22];\n"
"    add.u64 %rd23, %rd12, %rd21;\n"
"    red.global.add.f64 [%rd23], %fd0;\n"
"    add.u64 %rd22, %rd17, %rd21;\n"
"    ld.f64 %fd1, [%rd22];\n"
"    add.u32 %r12, %r11, %r7;\n"
"    cvt.u64.u32 %rd24, %r12;\n"
"    shl.b64 %rd24, %rd24, 3;\n"
"    add.u64 %rd23, %rd12, %rd24;\n"
"    red.global.add.f64 [%rd23], %fd1;\n"
"    /* Subtract e_q and check restore error vs w0 */\n"
"    add.u64 %rd25, %rd14, %rd21;\n"
"    ld.f64 %fd2, [%rd25];\n"
"    add.u64 %rd26, %rd4, %rd21;\n"
"    ld.global.f64 %fd3, [%rd26];\n"
"    sub.rn.f64 %fd2, %fd2, %fd3;\n"
"    st.f64 [%rd25], %fd2;\n"
"    add.u64 %rd27, %rd5, %rd18;\n"
"    add.u64 %rd28, %rd27, %rd21;\n"
"    ld.global.f64 %fd4, [%rd28];\n"
"    sub.rn.f64 %fd4, %fd2, %fd4;\n"
"    abs.f64 %fd4, %fd4;\n"
"    max.f64 %fd9, %fd9, %fd4;\n"
"    add.u64 %rd25, %rd15, %rd21;\n"
"    ld.f64 %fd5, [%rd25];\n"
"    add.u64 %rd26, %rd4, %rd24;\n"
"    ld.global.f64 %fd6, [%rd26];\n"
"    sub.rn.f64 %fd5, %fd5, %fd6;\n"
"    st.f64 [%rd25], %fd5;\n"
"    add.u64 %rd28, %rd27, %rd24;\n"
"    ld.global.f64 %fd7, [%rd28];\n"
"    sub.rn.f64 %fd7, %fd5, %fd7;\n"
"    abs.f64 %fd7, %fd7;\n"
"    max.f64 %fd9, %fd9, %fd7;\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra GR_GEL;\n"
"\n"
"GR_P2F:\n"
"    mov.u32 %r11, 0;\n"
"GR_P2FL:\n"
"    setp.ge.u32 %p1, %r11, %r5;\n"
"    @%p1 bra GR_P2GLD;\n"
"    cvt.u64.u32 %rd21, %r11;\n"
"    shl.b64 %rd21, %rd21, 2;\n"
"    add.u64 %rd22, %rd20, %rd21;\n"
"    ld.global.u32 %r12, [%rd22];\n"
"    setp.ge.u32 %p2, %r12, %r6;\n"
"    @%p2 bra GR_P2FN;\n"
"    mul.wide.u32 %rd23, %r12, %r10;\n"
"    shl.b64 %rd23, %rd23, 3;\n"
"    add.u64 %rd24, %rd0, %rd23;\n"
"    call _sl4_apply_shear, (%rd14, %rd15, %rd24, %r7, 0);\n"
"    add.u64 %rd24, %rd1, %rd23;\n"
"    call _sl4_apply_shear, (%rd15, %rd14, %rd24, %r7, 0);\n"
"    add.u64 %rd24, %rd2, %rd23;\n"
"    call _sl4_apply_shear, (%rd14, %rd15, %rd24, %r7, 0);\n"
"    add.u64 %rd24, %rd3, %rd23;\n"
"    call _sl4_apply_shear, (%rd15, %rd14, %rd24, %r7, 0);\n"
"GR_P2FN:\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra GR_P2FL;\n"
"\n"
"GR_P2GLD:\n"
"    mov.u32 %r11, 0;\n"
"GR_P2GL:\n"
"    setp.ge.u32 %p1, %r11, %r7;\n"
"    @%p1 bra GR_P2REV;\n"
"    cvt.u64.u32 %rd21, %r11;\n"
"    shl.b64 %rd21, %rd21, 3;\n"
"    add.u64 %rd22, %rd7, %rd18;\n"
"    add.u64 %rd23, %rd22, %rd21;\n"
"    ld.global.f64 %fd0, [%rd23];\n"
"    neg.f64 %fd0, %fd0;\n"
"    add.u64 %rd24, %rd16, %rd21;\n"
"    st.f64 [%rd24], %fd0;\n"
"    add.u32 %r12, %r11, %r7;\n"
"    cvt.u64.u32 %rd25, %r12;\n"
"    shl.b64 %rd25, %rd25, 3;\n"
"    add.u64 %rd23, %rd22, %rd25;\n"
"    ld.global.f64 %fd1, [%rd23];\n"
"    neg.f64 %fd1, %fd1;\n"
"    add.u64 %rd24, %rd17, %rd21;\n"
"    st.f64 [%rd24], %fd1;\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra GR_P2GL;\n"
"\n"
"GR_P2REV:\n"
"    mov.u32 %r11, %r5;\n"
"GR_P2RL:\n"
"    setp.eq.u32 %p1, %r11, 0;\n"
"    @%p1 bra GR_ERR_ST;\n"
"    sub.u32 %r11, %r11, 1;\n"
"    cvt.u64.u32 %rd21, %r11;\n"
"    shl.b64 %rd21, %rd21, 2;\n"
"    add.u64 %rd22, %rd20, %rd21;\n"
"    ld.global.u32 %r12, [%rd22];\n"
"    setp.ge.u32 %p2, %r12, %r6;\n"
"    @%p2 bra GR_P2RL;\n"
"    mul.wide.u32 %rd23, %r12, %r10;\n"
"    shl.b64 %rd23, %rd23, 3;\n"
"    add.u64 %rd24, %rd3, %rd23;\n"
"    add.u64 %rd25, %rd11, %rd23;\n"
"    call _sl4_rev_grad_shear, (%rd15, %rd14, %rd17, %rd16, %rd24, %rd25, %r7);\n"
"    add.u64 %rd24, %rd2, %rd23;\n"
"    add.u64 %rd25, %rd10, %rd23;\n"
"    call _sl4_rev_grad_shear, (%rd14, %rd15, %rd16, %rd17, %rd24, %rd25, %r7);\n"
"    add.u64 %rd24, %rd1, %rd23;\n"
"    add.u64 %rd25, %rd9, %rd23;\n"
"    call _sl4_rev_grad_shear, (%rd15, %rd14, %rd17, %rd16, %rd24, %rd25, %r7);\n"
"    add.u64 %rd24, %rd0, %rd23;\n"
"    add.u64 %rd25, %rd8, %rd23;\n"
"    call _sl4_rev_grad_shear, (%rd14, %rd15, %rd16, %rd17, %rd24, %rd25, %r7);\n"
"    bra GR_P2RL;\n"
"\n"
"GR_ERR_ST:\n"
"    mov.u32 %r11, 0;\n"
"GR_ESL:\n"
"    setp.ge.u32 %p1, %r11, %r7;\n"
"    @%p1 bra GR_WR_ERR;\n"
"    cvt.u64.u32 %rd21, %r11;\n"
"    shl.b64 %rd21, %rd21, 3;\n"
"    add.u64 %rd22, %rd14, %rd21;\n"
"    ld.f64 %fd0, [%rd22];\n"
"    add.u64 %rd23, %rd5, %rd18;\n"
"    add.u64 %rd24, %rd23, %rd21;\n"
"    ld.global.f64 %fd1, [%rd24];\n"
"    sub.rn.f64 %fd0, %fd0, %fd1;\n"
"    abs.f64 %fd0, %fd0;\n"
"    max.f64 %fd9, %fd9, %fd0;\n"
"    add.u64 %rd22, %rd15, %rd21;\n"
"    ld.f64 %fd2, [%rd22];\n"
"    add.u32 %r12, %r11, %r7;\n"
"    cvt.u64.u32 %rd25, %r12;\n"
"    shl.b64 %rd25, %rd25, 3;\n"
"    add.u64 %rd24, %rd23, %rd25;\n"
"    ld.global.f64 %fd3, [%rd24];\n"
"    sub.rn.f64 %fd2, %fd2, %fd3;\n"
"    abs.f64 %fd2, %fd2;\n"
"    max.f64 %fd9, %fd9, %fd2;\n"
"    add.u32 %r11, %r11, 1;\n"
"    bra GR_ESL;\n"
"GR_WR_ERR:\n"
"    cvt.u64.u32 %rd21, %r3;\n"
"    shl.b64 %rd21, %rd21, 3;\n"
"    add.u64 %rd22, %rd13, %rd21;\n"
"    st.global.f64 [%rd22], %fd9;\n"
"GR_DONE:\n"
"    ret;\n"
"}\n"
"\n"
"/* --- Helper 3: SplitMix64 --- */\n"
".func (.reg .u64 out_x) _w3_sm64(.reg .u64 in_x) {\n"
"    .reg .u64 %rd0, %rd1;\n"
"    add.u64 %rd0, in_x, 0x9E3779B97F4A7C15;\n"
"    shr.u64 %rd1, %rd0, 30;\n"
"    xor.b64 %rd0, %rd0, %rd1;\n"
"    mul.lo.u64 %rd0, %rd0, 0xBF58476D1CE4E5B9;\n"
"    shr.u64 %rd1, %rd0, 27;\n"
"    xor.b64 %rd0, %rd0, %rd1;\n"
"    mul.lo.u64 %rd0, %rd0, 0x94D049BB133111EB;\n"
"    shr.u64 %rd1, %rd0, 31;\n"
"    xor.b64 out_x, %rd0, %rd1;\n"
"    ret;\n"
"}\n"
"\n"
"/* --- Helper 4: 4-bit parity via 0x6996 LUT --- */\n"
".func (.reg .u32 res) _w3_par4(.reg .u32 x) {\n"
"    .reg .u32 %r0, %r1;\n"
"    and.b32 %r0, x, 15;\n"
"    shr.u32 %r1, 0x6996, %r0;\n"
"    and.b32 res, %r1, 1;\n"
"    ret;\n"
"}\n"
"\n"
"/* --- Helper 5: GF(2) 4x4 mat * vec --- */\n"
".func (.reg .u32 res) _w3_mv4(.reg .u32 mat, .reg .u32 v) {\n"
"    .reg .u32 %r<10>;\n"
"    and.b32 %r0, mat, v;\n"
"    call (%r1), _w3_par4, (%r0);\n"
"    shr.u32 %r2, mat, 4;\n"
"    and.b32 %r2, %r2, v;\n"
"    call (%r3), _w3_par4, (%r2);\n"
"    shl.b32 %r3, %r3, 1;\n"
"    or.b32 %r1, %r1, %r3;\n"
"    shr.u32 %r4, mat, 8;\n"
"    and.b32 %r4, %r4, v;\n"
"    call (%r5), _w3_par4, (%r4);\n"
"    shl.b32 %r5, %r5, 2;\n"
"    or.b32 %r1, %r1, %r5;\n"
"    shr.u32 %r6, mat, 12;\n"
"    and.b32 %r6, %r6, v;\n"
"    call (%r7), _w3_par4, (%r6);\n"
"    shl.b32 %r7, %r7, 3;\n"
"    or.b32 res, %r1, %r7;\n"
"    ret;\n"
"}\n"
"\n"
"/* --- Helper 6: GF(2) 4x4 mat * mat --- */\n"
".func (.reg .u32 res) _w3_mm4(.reg .u32 a, .reg .u32 b) {\n"
"    .reg .u32 %r<14>;\n"
"    .reg .pred %p<5>;\n"
"    and.b32 %r0, b, 15;\n"
"    shr.u32 %r1, b, 4; and.b32 %r1, %r1, 15;\n"
"    shr.u32 %r2, b, 8; and.b32 %r2, %r2, 15;\n"
"    shr.u32 %r3, b, 12; and.b32 %r3, %r3, 15;\n"
"    mov.u32 %r4, 0;\n" /* out */
"    mov.u32 %r5, 0;\n" /* i */
"MM4_L:\n"
"    setp.ge.u32 %p0, %r5, 4;\n"
"    @%p0 bra MM4_D;\n"
"    shl.b32 %r6, %r5, 2;\n"
"    shr.u32 %r7, a, %r6;\n"
"    and.b32 %r7, %r7, 15;\n"
"    mov.u32 %r8, 0;\n"
"    and.b32 %r9, %r7, 1; setp.ne.u32 %p1, %r9, 0; selp.u32 %r10, %r0, 0, %p1; xor.b32 %r8, %r8, %r10;\n"
"    and.b32 %r9, %r7, 2; setp.ne.u32 %p1, %r9, 0; selp.u32 %r10, %r1, 0, %p1; xor.b32 %r8, %r8, %r10;\n"
"    and.b32 %r9, %r7, 4; setp.ne.u32 %p1, %r9, 0; selp.u32 %r10, %r2, 0, %p1; xor.b32 %r8, %r8, %r10;\n"
"    and.b32 %r9, %r7, 8; setp.ne.u32 %p1, %r9, 0; selp.u32 %r10, %r3, 0, %p1; xor.b32 %r8, %r8, %r10;\n"
"    shl.b32 %r8, %r8, %r6;\n"
"    or.b32 %r4, %r4, %r8;\n"
"    add.u32 %r5, %r5, 1;\n"
"    bra MM4_L;\n"
"MM4_D:\n"
"    mov.u32 res, %r4;\n"
"    ret;\n"
"}\n"
"\n"
"/* --- Helper 7: GF(2) outer product u * p^T --- */\n"
".func (.reg .u32 res) _w3_out4(.reg .u32 u, .reg .u32 p) {\n"
"    .reg .u32 %r<8>;\n"
"    .reg .pred %p0;\n"
"    mov.u32 %r0, 0;\n"
"    and.b32 %r1, u, 1; setp.ne.u32 %p0, %r1, 0; selp.u32 %r2, p, 0, %p0; or.b32 %r0, %r0, %r2;\n"
"    and.b32 %r1, u, 2; setp.ne.u32 %p0, %r1, 0; selp.u32 %r2, p, 0, %p0; shl.b32 %r2, %r2, 4; or.b32 %r0, %r0, %r2;\n"
"    and.b32 %r1, u, 4; setp.ne.u32 %p0, %r1, 0; selp.u32 %r2, p, 0, %p0; shl.b32 %r2, %r2, 8; or.b32 %r0, %r0, %r2;\n"
"    and.b32 %r1, u, 8; setp.ne.u32 %p0, %r1, 0; selp.u32 %r2, p, 0, %p0; shl.b32 %r2, %r2, 12; or.b32 %r0, %r0, %r2;\n"
"    mov.u32 res, %r0;\n"
"    ret;\n"
"}\n"
"\n"
"/* --- Kernel 12B: RTX 3060 C-Wall 3 Nonlinear Catalytic Gate Hunter (Exact F_2 Gauss!) --- */\n"
".visible .entry eh_ptx_wall3_hunt(\n"
"    .param .u64 p_gl_list,\n"
"    .param .u64 p_gl_inv,\n"
"    .param .u32 p_n_gl,\n"
"    .param .u32 p_s_bits,\n"
"    .param .u32 p_t_calls,\n"
"    .param .u32 p_mode,\n"
"    .param .u64 p_base_seed,\n"
"    .param .u32 p_n_cand,\n"
"    .param .u32 p_max_hits,\n"
"    .param .u64 p_hit_tids,\n"
"    .param .u64 p_hit_contra,\n"
"    .param .u64 p_counters\n"
") {\n"
"    .local .align 4 .b8 lA[64];\n"         /* A[2][8] uint32 */
"    .local .align 4 .b8 lB[64];\n"         /* B[2][8] uint32 */
"    .local .align 4 .b8 lgates[256];\n"    /* gates[8][32] uint8 */
"    .local .align 4 .b8 lvend[16];\n"      /* v_end[16] uint8 */
"    .local .align 8 .b8 lpiv0[1536];\n"    /* piv[192] word0 */
"    .local .align 8 .b8 lpiv1[1536];\n"    /* piv[192] word1 */
"    .local .align 8 .b8 lpiv2[1536];\n"    /* piv[192] word2 */
"    .local .align 4 .b8 lprhs[192];\n"     /* piv_rhs[192] uint8 */
"    .reg .u32 %r<56>;\n"
"    .reg .u64 %rd<36>;\n"
"    .reg .pred %p<16>;\n"
"\n"
"    mov.u32 %r0, %ctaid.x;\n"
"    mov.u32 %r1, %ntid.x;\n"
"    mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2;\n"     /* tid */
"    ld.param.u32 %r4, [p_n_cand];\n"
"    setp.ge.u32 %p0, %r3, %r4;\n"
"    @%p0 bra W3_DONE;\n"
"\n"
"    ld.param.u64 %rd0, [p_gl_list];\n"
"    ld.param.u64 %rd1, [p_gl_inv];\n"
"    ld.param.u32 %r5, [p_n_gl];\n"
"    ld.param.u32 %r6, [p_s_bits];\n"
"    ld.param.u32 %r7, [p_t_calls];\n"
"    ld.param.u32 %r8, [p_mode];\n"
"    ld.param.u64 %rd2, [p_base_seed];\n"
"    ld.param.u32 %r9, [p_max_hits];\n"
"    ld.param.u64 %rd3, [p_hit_tids];\n"
"    ld.param.u64 %rd4, [p_hit_contra];\n"
"    ld.param.u64 %rd5, [p_counters];\n"
"\n"
"    mov.u32 %r10, 1;\n"
"    shl.b32 %r10, %r10, %r6;\n"           /* n_r = 1 << s_bits */
"    sub.u32 %r11, %r10, 1;\n"             /* r_mask = n_r - 1 */
"    shl.b32 %r12, %r10, 1;\n"             /* n_st = 2 * n_r */
"    setp.eq.u32 %p1, %r6, 3;\n"
"    selp.u32 %r13, 0x0FFF, 0xFFFF, %p1;\n" /* mask_s_rows */
"    selp.u32 %r14, 0x8000, 0x0000, %p1;\n" /* row3_fix */
"    selp.u32 %r15, 0x0421, 0x8421, %p1;\n" /* id_low */
"\n"
"    /* Seed SplitMix64 identically to CPU */\n"
"    add.u32 %r16, %r3, 1;\n"
"    cvt.u64.u32 %rd6, %r16;\n"
"    mul.lo.u64 %rd6, %rd6, 0x9E3779B97F4A7C15;\n"
"    xor.b64 %rd6, %rd2, %rd6;\n"
"    call (%rd6), _w3_sm64, (%rd6);\n"     /* %rd6 = rng */
"\n"
"    cvta.local.u64 %rd7, lA;\n"
"    cvta.local.u64 %rd8, lB;\n"
"    cvta.local.u64 %rd9, lgates;\n"
"    cvta.local.u64 %rd10, lvend;\n"
"\n"
"    setp.eq.u32 %p2, %r8, 1;\n"
"    @!%p2 bra W3_MODE0;\n"
"\n"
"    /* === MODE 1: Closed-form exact restoring peeled nonlinear S_{2^{s+1}} === */\n"
"    call (%rd6), _w3_sm64, (%rd6);\n"
"    cvt.u64.u32 %rd11, %r11;\n"
"    rem.u64 %rd12, %rd6, %rd11;\n"
"    cvt.u32.u64 %r17, %rd12;\n"
"    add.u32 %r17, %r17, 1;\n"             /* p in 1..r_mask */
"\n"
"    call (%rd6), _w3_sm64, (%rd6);\n"
"    cvt.u64.u32 %rd11, %r5;\n"
"    rem.u64 %rd12, %rd6, %rd11;\n"
"    shl.b64 %rd12, %rd12, 1;\n"
"    add.u64 %rd13, %rd0, %rd12;\n"
"    ld.global.u16 %r18, [%rd13];\n"       /* m_end */
"    cvt.u64.u32 %rd14, %r18;\n"
"    shl.b64 %rd14, %rd14, 1;\n"
"    add.u64 %rd14, %rd1, %rd14;\n"
"    ld.global.u16 %r19, [%rd14];\n"       /* m_end_inv */
"\n"
"    sub.u32 %r20, %r7, 3;\n"              /* mid_free = t_calls - 3 */
"    mov.u32 %r21, 0;\n"                   /* c = 0..1 */
"W3_C_LOOP:\n"
"    setp.ge.u32 %p3, %r21, 2;\n"
"    @%p3 bra W3_M1_GATES;\n"
"    mov.u32 %r22, 0x8421;\n"              /* P */
"    mov.u32 %r23, %r15;\n"                /* S_low = id_low */
"    mov.u32 %r24, 0;\n"                   /* acc_b */
"    mov.u32 %r25, 1;\n"                   /* j = 1..mid_free */
"W3_J_LOOP:\n"
"    setp.gt.u32 %p4, %r25, %r20;\n"
"    @%p4 bra W3_SOLVE_TM2;\n"
"    call (%rd6), _w3_sm64, (%rd6);\n"
"    cvt.u64.u32 %rd11, %r5;\n"
"    rem.u64 %rd12, %rd6, %rd11;\n"
"    shl.b64 %rd12, %rd12, 1;\n"
"    add.u64 %rd13, %rd0, %rd12;\n"
"    ld.global.u16 %r26, [%rd13];\n"       /* aj */
"    call (%rd6), _w3_sm64, (%rd6);\n"
"    cvt.u32.u64 %r27, %rd6;\n"
"    and.b32 %r27, %r27, %r11;\n"          /* bj */
"    shl.b32 %r28, %r21, 3;\n"
"    add.u32 %r28, %r28, %r25;\n"
"    cvt.u64.u32 %rd14, %r28;\n"
"    shl.b64 %rd14, %rd14, 2;\n"
"    add.u64 %rd15, %rd7, %rd14; st.u32 [%rd15], %r26;\n"
"    add.u64 %rd15, %rd8, %rd14; st.u32 [%rd15], %r27;\n"
"    call (%r22), _w3_mm4, (%r26, %r22);\n"
"    or.b32 %r29, %r23, %r14;\n"
"    call (%r30), _w3_mm4, (%r26, %r29);\n"
"    and.b32 %r30, %r30, %r13;\n"
"    xor.b32 %r23, %r30, %r15;\n"
"    and.b32 %r23, %r23, %r13;\n"
"    setp.eq.u32 %p5, %r25, 1;\n"
"    @%p5 mov.u32 %r24, %r27;\n"
"    @%p5 bra W3_J_NEXT;\n"
"    call (%r31), _w3_mv4, (%r26, %r24);\n"
"    xor.b32 %r24, %r31, %r27;\n"
"W3_J_NEXT:\n"
"    add.u32 %r25, %r25, 1;\n"
"    bra W3_J_LOOP;\n"
"\n"
"W3_SOLVE_TM2:\n"
"    call (%r32), _w3_mm4, (%r22, %r19);\n" /* pm_full */
"    and.b32 %r33, %r32, %r13;\n"          /* pm_low */
"    call (%rd6), _w3_sm64, (%rd6);\n"
"    cvt.u32.u64 %r34, %rd6;\n"
"    and.b32 %r34, %r34, %r11;\n"          /* u0 */
"    call (%rd6), _w3_sm64, (%rd6);\n"
"    cvt.u32.u64 %r35, %rd6;\n"
"    and.b32 %r35, %r35, %r11;\n"          /* b_tm2 */
"    mov.u32 %r36, 0;\n"                   /* a_tm2 */
"    mov.u32 %r37, 0;\n"                   /* a_tm2_inv */
"    mov.u32 %r38, 0;\n"                   /* u_use */
"    mov.u32 %r39, 0;\n"                   /* tr = 0..n_r-1 */
"W3_TR_LOOP:\n"
"    setp.ge.u32 %p4, %r39, %r10;\n"
"    @%p4 bra W3_TR_CHK;\n"
"    add.u32 %r40, %r34, %r39;\n"
"    and.b32 %r40, %r40, %r11;\n"          /* uc */
"    call (%r41), _w3_mv4, (%r32, %r40);\n"
"    and.b32 %r41, %r41, %r11;\n"          /* v */
"    call (%r42), _w3_out4, (%r41, %r17);\n"
"    and.b32 %r42, %r42, %r13;\n"          /* out_vp */
"    xor.b32 %r43, %r23, %r33;\n"
"    xor.b32 %r43, %r43, %r42;\n"
"    and.b32 %r43, %r43, %r13;\n"
"    or.b32 %r43, %r43, %r14;\n"           /* cand_inv */
"    cvt.u64.u32 %rd14, %r43;\n"
"    shl.b64 %rd14, %rd14, 1;\n"
"    add.u64 %rd14, %rd1, %rd14;\n"
"    ld.global.u16 %r44, [%rd14];\n"       /* inv_m */
"    setp.ne.u32 %p5, %r44, 0;\n"
"    @%p5 bra W3_TR_FOUND;\n"
"    add.u32 %r39, %r39, 1;\n"
"    bra W3_TR_LOOP;\n"
"W3_TR_FOUND:\n"
"    mov.u32 %r36, %r44;\n"
"    mov.u32 %r37, %r43;\n"
"    mov.u32 %r38, %r40;\n"
"W3_TR_CHK:\n"
"    setp.eq.u32 %p4, %r36, 0;\n"
"    @%p4 bra W3_DONE;\n"                  /* rare singular skip */
"\n"
"    /* Store A[c][t-2], B[c][t-2], A[c][t-1], B[c][t-1] */\n"
"    sub.u32 %r45, %r7, 2;\n"
"    shl.b32 %r28, %r21, 3;\n"
"    add.u32 %r28, %r28, %r45;\n"
"    cvt.u64.u32 %rd14, %r28;\n"
"    shl.b64 %rd14, %rd14, 2;\n"
"    add.u64 %rd15, %rd7, %rd14; st.u32 [%rd15], %r36;\n"
"    add.u64 %rd15, %rd8, %rd14; st.u32 [%rd15], %r35;\n"
"    call (%r31), _w3_mv4, (%r36, %r24);\n"
"    xor.b32 %r24, %r31, %r35;\n"          /* acc_b */
"    cvt.u64.u32 %rd14, %r22;\n"
"    shl.b64 %rd14, %rd14, 1;\n"
"    add.u64 %rd14, %rd1, %rd14;\n"
"    ld.global.u16 %r46, [%rd14];\n"       /* p_inv */
"    call (%r47), _w3_mm4, (%r46, %r37);\n"
"    call (%r48), _w3_mm4, (%r18, %r47);\n" /* a_tm1 */
"    call (%r49), _w3_mv4, (%r48, %r24);\n"
"    setp.ne.u32 %p5, %r21, 0;\n"
"    selp.u32 %r50, %r38, 0, %p5;\n"
"    xor.b32 %r49, %r49, %r50;\n"          /* b_tm1 */
"    sub.u32 %r45, %r7, 1;\n"
"    shl.b32 %r28, %r21, 3;\n"
"    add.u32 %r28, %r28, %r45;\n"
"    cvt.u64.u32 %rd14, %r28;\n"
"    shl.b64 %rd14, %rd14, 2;\n"
"    add.u64 %rd15, %rd7, %rd14; st.u32 [%rd15], %r48;\n"
"    add.u64 %rd15, %rd8, %rd14; st.u32 [%rd15], %r49;\n"
"    add.u32 %r21, %r21, 1;\n"
"    bra W3_C_LOOP;\n"
"\n"
"W3_M1_GATES:\n"
"    mov.u32 %r21, 0;\n"                   /* st = 0..n_st-1 */
"W3_M1_GL:\n"
"    setp.ge.u32 %p3, %r21, %r12;\n"
"    @%p3 bra W3_EVAL;\n"
"    and.b32 %r22, %r21, %r11;\n"          /* r */
"    shr.u32 %r23, %r21, %r6;\n"
"    and.b32 %r23, %r23, 1;\n"             /* c */
"    and.b32 %r24, %r22, %r17;\n"
"    call (%r25), _w3_par4, (%r24);\n"     /* pr */
"    xor.b32 %r26, %r23, %r25;\n"          /* c1 = c ^ pr */
"    shl.b32 %r27, %r26, %r6;\n"
"    or.b32 %r27, %r22, %r27;\n"           /* U0[st] */
"    cvt.u64.u32 %rd14, %r21;\n"
"    add.u64 %rd15, %rd9, %rd14; st.u8 [%rd15], %r27;\n"
"    /* U1[st] */\n"
"    shl.b32 %r28, %r26, 3; add.u32 %r28, %r28, 1;\n"
"    cvt.u64.u32 %rd16, %r28; shl.b64 %rd16, %rd16, 2;\n"
"    add.u64 %rd17, %rd7, %rd16; ld.u32 %r29, [%rd17];\n"
"    add.u64 %rd17, %rd8, %rd16; ld.u32 %r30, [%rd17];\n"
"    call (%r31), _w3_mv4, (%r29, %r22);\n"
"    xor.b32 %r31, %r31, %r30; and.b32 %r31, %r31, %r11;\n"
"    shl.b32 %r32, %r26, %r6; or.b32 %r31, %r31, %r32;\n"
"    add.u32 %r33, %r21, 32;\n"
"    cvt.u64.u32 %rd14, %r33; add.u64 %rd15, %rd9, %rd14; st.u8 [%rd15], %r31;\n"
"    /* U2 .. U_{t-2} */\n"
"    mov.u32 %r34, 2;\n"
"    sub.u32 %r35, %r7, 2;\n"
"W3_M1_MID:\n"
"    setp.gt.u32 %p4, %r34, %r35;\n"
"    @%p4 bra W3_M1_LAST;\n"
"    shl.b32 %r28, %r23, 3; add.u32 %r28, %r28, %r34;\n"
"    cvt.u64.u32 %rd16, %r28; shl.b64 %rd16, %rd16, 2;\n"
"    add.u64 %rd17, %rd7, %rd16; ld.u32 %r29, [%rd17];\n"
"    add.u64 %rd17, %rd8, %rd16; ld.u32 %r30, [%rd17];\n"
"    call (%r31), _w3_mv4, (%r29, %r22);\n"
"    xor.b32 %r31, %r31, %r30; and.b32 %r31, %r31, %r11;\n"
"    shl.b32 %r32, %r23, %r6; or.b32 %r31, %r31, %r32;\n"
"    shl.b32 %r33, %r34, 5; add.u32 %r33, %r33, %r21;\n"
"    cvt.u64.u32 %rd14, %r33; add.u64 %rd15, %rd9, %rd14; st.u8 [%rd15], %r31;\n"
"    add.u32 %r34, %r34, 1;\n"
"    bra W3_M1_MID;\n"
"W3_M1_LAST:\n"
"    sub.u32 %r36, %r7, 1;\n"
"    shl.b32 %r28, %r23, 3; add.u32 %r28, %r28, %r36;\n"
"    cvt.u64.u32 %rd16, %r28; shl.b64 %rd16, %rd16, 2;\n"
"    add.u64 %rd17, %rd7, %rd16; ld.u32 %r29, [%rd17];\n"
"    add.u64 %rd17, %rd8, %rd16; ld.u32 %r30, [%rd17];\n"
"    call (%r31), _w3_mv4, (%r29, %r22);\n"
"    xor.b32 %r31, %r31, %r30; and.b32 %r31, %r31, %r11;\n" /* rf */
"    and.b32 %r37, %r31, %r17;\n"
"    call (%r38), _w3_par4, (%r37);\n"
"    xor.b32 %r38, %r23, %r38;\n"          /* cf */
"    shl.b32 %r38, %r38, %r6; or.b32 %r31, %r31, %r38;\n"
"    shl.b32 %r33, %r36, 5; add.u32 %r33, %r33, %r21;\n"
"    cvt.u64.u32 %rd14, %r33; add.u64 %rd15, %rd9, %rd14; st.u8 [%rd15], %r31;\n"
"    add.u32 %r21, %r21, 1;\n"
"    bra W3_M1_GL;\n"
"\n"
"    /* === MODE 0: General c-branched nonlinear GL(s,F_2) + f_j(r) + Toffoli === */\n"
"W3_MODE0:\n"
"    mov.u32 %r21, 0;\n"                   /* j = 0..t-1 */
"W3_M0_J:\n"
"    setp.ge.u32 %p3, %r21, %r7;\n"
"    @%p3 bra W3_EVAL;\n"
"    call (%rd6), _w3_sm64, (%rd6);\n"
"    cvt.u64.u32 %rd11, %r5; rem.u64 %rd12, %rd6, %rd11; shl.b64 %rd12, %rd12, 1;\n"
"    add.u64 %rd13, %rd0, %rd12; ld.global.u16 %r22, [%rd13];\n" /* a0 */
"    call (%rd6), _w3_sm64, (%rd6);\n"
"    cvt.u64.u32 %rd11, %r5; rem.u64 %rd12, %rd6, %rd11; shl.b64 %rd12, %rd12, 1;\n"
"    add.u64 %rd13, %rd0, %rd12; ld.global.u16 %r23, [%rd13];\n" /* a1 */
"    call (%rd6), _w3_sm64, (%rd6);\n"
"    cvt.u32.u64 %r24, %rd6; and.b32 %r24, %r24, %r11;\n"       /* b0 */
"    shr.u64 %rd14, %rd6, 8; cvt.u32.u64 %r25, %rd14; and.b32 %r25, %r25, %r11;\n" /* b1 */
"    shr.u64 %rd14, %rd6, 16; cvt.u32.u64 %r26, %rd14;\n"        /* fmask */
"    shr.u64 %rd14, %rd6, 32; cvt.u32.u64 %r27, %rd14; and.b32 %r27, %r27, 1;\n" /* tof_en */
"    shr.u64 %rd14, %rd6, 33; cvt.u64.u32 %rd15, %r6; rem.u64 %rd16, %rd14, %rd15;\n"
"    cvt.u32.u64 %r28, %rd16;\n"                                 /* td */
"    add.u32 %r29, %r28, 1; rem.u32 %r29, %r29, %r6;\n"          /* ta */
"    add.u32 %r30, %r28, 2; rem.u32 %r30, %r30, %r6;\n"          /* tb */
"    mov.u32 %r31, 0;\n"                                         /* st */
"W3_M0_ST:\n"
"    setp.ge.u32 %p4, %r31, %r12;\n"
"    @%p4 bra W3_M0_JN;\n"
"    and.b32 %r32, %r31, %r11;\n"                                /* r */
"    shr.u32 %r33, %r31, %r6; and.b32 %r33, %r33, 1;\n"          /* c */
"    shr.u32 %r34, %r26, %r32; and.b32 %r34, %r34, 1;\n"
"    xor.b32 %r34, %r33, %r34;\n"                                /* c1 */
"    mov.u32 %r35, %r32;\n"                                      /* rt */
"    setp.eq.u32 %p5, %r27, 0;\n"
"    @%p5 bra W3_M0_NT;\n"
"    shr.u32 %r36, %r35, %r29; shr.u32 %r37, %r35, %r30;\n"
"    and.b32 %r36, %r36, %r37; and.b32 %r36, %r36, 1;\n"
"    shl.b32 %r36, %r36, %r28; xor.b32 %r35, %r35, %r36;\n"
"W3_M0_NT:\n"
"    setp.ne.u32 %p5, %r34, 0;\n"
"    selp.u32 %r38, %r23, %r22, %p5;\n"
"    selp.u32 %r39, %r25, %r24, %p5;\n"
"    call (%r40), _w3_mv4, (%r38, %r35);\n"
"    xor.b32 %r40, %r40, %r39; and.b32 %r40, %r40, %r11;\n"
"    shl.b32 %r41, %r34, %r6; or.b32 %r40, %r40, %r41;\n"
"    shl.b32 %r42, %r21, 5; add.u32 %r42, %r42, %r31;\n"
"    cvt.u64.u32 %rd17, %r42; add.u64 %rd18, %rd9, %rd17; st.u8 [%rd18], %r40;\n"
"    add.u32 %r31, %r31, 1;\n"
"    bra W3_M0_ST;\n"
"W3_M0_JN:\n"
"    add.u32 %r21, %r21, 1;\n"
"    bra W3_M0_J;\n"
"\n"
"    /* === Exhaustive 2^{2s} Restoration + Exact 192-bit F_2 Gaussian Elimination === */\n"
"W3_EVAL:\n"
"    cvta.local.u64 %rd19, lpiv0;\n"
"    cvta.local.u64 %rd20, lpiv1;\n"
"    cvta.local.u64 %rd21, lpiv2;\n"
"    cvta.local.u64 %rd22, lprhs;\n"
"    sub.u32 %r21, %r7, 1;\n"
"    mad.lo.u32 %r22, %r21, %r12, %r10;\n" /* n_cols = n_r + (t-1)*n_st */
"    mov.u32 %r23, 0;\n"
"W3_ZERO_P:\n"
"    setp.ge.u32 %p3, %r23, %r22;\n"
"    @%p3 bra W3_LOOP_RX;\n"
"    cvt.u64.u32 %rd23, %r23;\n"
"    shl.b64 %rd24, %rd23, 3;\n"
"    add.u64 %rd25, %rd19, %rd24; st.u64 [%rd25], 0;\n"
"    add.u64 %rd25, %rd20, %rd24; st.u64 [%rd25], 0;\n"
"    add.u64 %rd25, %rd21, %rd24; st.u64 [%rd25], 0;\n"
"    add.u64 %rd25, %rd22, %rd23; st.u8 [%rd25], 0;\n"
"    add.u32 %r23, %r23, 1;\n"
"    bra W3_ZERO_P;\n"
"\n"
"W3_LOOP_RX:\n"
"    mov.u32 %r24, 0;\n"                   /* restore_err */
"    mov.u32 %r25, 0;\n"                   /* and_contra */
"    mov.u32 %r26, 0;\n"                   /* r = 0..n_r-1 */
"W3_R_LOOP:\n"
"    setp.ge.u32 %p3, %r26, %r10;\n"
"    @%p3 bra W3_FINISH;\n"
"    mov.u32 %r27, 0;\n"                   /* x = 0..n_r-1 */
"W3_X_LOOP:\n"
"    setp.ge.u32 %p4, %r27, %r10;\n"
"    @%p4 bra W3_R_NEXT;\n"
"    cvt.u64.u32 %rd23, %r26;\n"
"    add.u64 %rd24, %rd9, %rd23;\n"
"    ld.u8 %r28, [%rd24];\n"               /* st = gates[0][r] */
"    mov.u64 %rd26, 1; shl.b64 %rd26, %rd26, %r26;\n" /* row0 = 1ULL << r */
"    mov.u64 %rd27, 0;\n"                  /* row1 */
"    mov.u64 %rd28, 0;\n"                  /* row2 */
"    mov.u32 %r29, 0;\n"                   /* j = 0..t-2 */
"W3_CALL_L:\n"
"    setp.ge.u32 %p5, %r29, %r21;\n"
"    @%p5 bra W3_FINAL_CALL;\n"
"    xor.b32 %r28, %r28, %r27;\n"          /* st ^= x */
"    mad.lo.u32 %r30, %r29, %r12, %r10;\n"
"    add.u32 %r30, %r30, %r28;\n"          /* bitpos */
"    and.b32 %r31, %r30, 63;\n"
"    mov.u64 %rd29, 1; shl.b64 %rd29, %rd29, %r31;\n"
"    shr.u32 %r32, %r30, 6;\n"
"    setp.eq.u32 %p6, %r32, 0;\n"
"    @%p6 or.b64 %rd26, %rd26, %rd29;\n"
"    setp.eq.u32 %p6, %r32, 1;\n"
"    @%p6 or.b64 %rd27, %rd27, %rd29;\n"
"    setp.eq.u32 %p6, %r32, 2;\n"
"    @%p6 or.b64 %rd28, %rd28, %rd29;\n"
"    add.u32 %r33, %r29, 1;\n"
"    shl.b32 %r33, %r33, 5; add.u32 %r33, %r33, %r28;\n"
"    cvt.u64.u32 %rd23, %r33; add.u64 %rd24, %rd9, %rd23;\n"
"    ld.u8 %r28, [%rd24];\n"               /* st = gates[j+1][st] */
"    add.u32 %r29, %r29, 1;\n"
"    bra W3_CALL_L;\n"
"\n"
"W3_FINAL_CALL:\n"
"    xor.b32 %r28, %r28, %r27;\n"          /* st ^= x */
"    setp.eq.u32 %p5, %r27, 0;\n"
"    @!%p5 bra W3_CHK_V;\n"
"    cvt.u64.u32 %rd23, %r26; add.u64 %rd24, %rd10, %rd23; st.u8 [%rd24], %r28;\n"
"    bra W3_GAUSS;\n"
"W3_CHK_V:\n"
"    cvt.u64.u32 %rd23, %r26; add.u64 %rd24, %rd10, %rd23; ld.u8 %r34, [%rd24];\n"
"    setp.eq.u32 %p6, %r28, %r34;\n"
"    @%p6 bra W3_GAUSS;\n"
"    add.u32 %r24, %r24, 1;\n"
"    setp.eq.u32 %p7, %r8, 0;\n"
"    @%p7 bra W3_FINISH;\n"                /* early-exit in mode 0 */
"\n"
"W3_GAUSS:\n"
"    setp.eq.u32 %p5, %r27, %r11;\n"
"    selp.u32 %r35, 1, 0, %p5;\n"          /* rhs */
"W3_G_LOOP:\n"
"    or.b64 %rd29, %rd26, %rd27;\n"
"    or.b64 %rd29, %rd29, %rd28;\n"
"    setp.eq.u64 %p6, %rd29, 0;\n"
"    @%p6 bra W3_G_END;\n"
"    setp.ne.u64 %p7, %rd28, 0;\n"
"    @%p7 bra W3_COL2;\n"
"    setp.ne.u64 %p7, %rd27, 0;\n"
"    @%p7 bra W3_COL1;\n"
"    clz.b64 %r36, %rd26;\n"
"    sub.u32 %r36, 63, %r36;\n"
"    bra W3_GOT_COL;\n"
"W3_COL1:\n"
"    clz.b64 %r36, %rd27;\n"
"    sub.u32 %r36, 127, %r36;\n"
"    bra W3_GOT_COL;\n"
"W3_COL2:\n"
"    clz.b64 %r36, %rd28;\n"
"    sub.u32 %r36, 191, %r36;\n"
"W3_GOT_COL:\n"
"    cvt.u64.u32 %rd30, %r36;\n"
"    shl.b64 %rd31, %rd30, 3;\n"
"    add.u64 %rd32, %rd19, %rd31; ld.u64 %rd33, [%rd32];\n"
"    add.u64 %rd32, %rd20, %rd31; ld.u64 %rd34, [%rd32];\n"
"    add.u64 %rd32, %rd21, %rd31; ld.u64 %rd35, [%rd32];\n"
"    or.b64 %rd29, %rd33, %rd34; or.b64 %rd29, %rd29, %rd35;\n"
"    setp.eq.u64 %p8, %rd29, 0;\n"
"    @%p8 bra W3_INS_PIV;\n"
"    xor.b64 %rd26, %rd26, %rd33;\n"
"    xor.b64 %rd27, %rd27, %rd34;\n"
"    xor.b64 %rd28, %rd28, %rd35;\n"
"    add.u64 %rd32, %rd22, %rd30; ld.u8 %r37, [%rd32];\n"
"    xor.b32 %r35, %r35, %r37;\n"
"    bra W3_G_LOOP;\n"
"W3_INS_PIV:\n"
"    add.u64 %rd32, %rd19, %rd31; st.u64 [%rd32], %rd26;\n"
"    add.u64 %rd32, %rd20, %rd31; st.u64 [%rd32], %rd27;\n"
"    add.u64 %rd32, %rd21, %rd31; st.u64 [%rd32], %rd28;\n"
"    add.u64 %rd32, %rd22, %rd30; st.u8 [%rd32], %r35;\n"
"    mov.u32 %r35, 0;\n"
"W3_G_END:\n"
"    setp.ne.u32 %p6, %r35, 0;\n"
"    @%p6 add.u32 %r25, %r25, 1;\n"
"    add.u32 %r27, %r27, 1;\n"
"    bra W3_X_LOOP;\n"
"W3_R_NEXT:\n"
"    add.u32 %r26, %r26, 1;\n"
"    bra W3_R_LOOP;\n"
"\n"
"W3_FINISH:\n"
"    setp.ne.u32 %p3, %r24, 0;\n"
"    @%p3 bra W3_DONE;\n"
"    /* Exact restoring survivor! Update global atomic counters */\n"
"    red.global.add.u64 [%rd5], 1;\n"
"    add.u64 %rd23, %rd5, 16;\n"
"    cvt.u64.u32 %rd24, %r25;\n"
"    red.global.min.u64 [%rd23], %rd24;\n"
"    setp.eq.u32 %p4, %r25, 0;\n"
"    @!%p4 bra W3_CHK_STORE;\n"
"    add.u64 %rd25, %rd5, 8;\n"
"    red.global.add.u64 [%rd25], 1;\n"
"W3_CHK_STORE:\n"
"    setp.gt.u32 %p5, %r25, 8;\n"
"    @%p5 bra W3_DONE;\n"
"    setp.eq.u32 %p6, %r9, 0;\n"
"    @%p6 bra W3_DONE;\n"
"    add.u64 %rd25, %rd5, 24;\n"
"    atom.global.add.u64 %rd26, [%rd25], 1;\n"
"    cvt.u64.u32 %rd27, %r9;\n"
"    setp.ge.u64 %p7, %rd26, %rd27;\n"
"    @%p7 bra W3_DONE;\n"
"    shl.b64 %rd28, %rd26, 2;\n"
"    add.u64 %rd29, %rd3, %rd28; st.global.u32 [%rd29], %r3;\n"
"    add.u64 %rd29, %rd4, %rd28; st.global.u32 [%rd29], %r25;\n"
"W3_DONE:\n"
"    ret;\n"
"}\n";

typedef struct {
    int ready;
    void *dl;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn_rollout;
    CUfunction fn_o1_grad;
    CUfunction fn_wall3;
    CUdeviceptr d_gl3_list;
    CUdeviceptr d_gl4_list;
    CUdeviceptr d_gl4_inv;
    fn_cuCtxSetCurrent cuCtxSetCurrent;
    fn_cuCtxSynchronize cuCtxSynchronize;
    fn_cuMemAlloc cuMemAlloc;
    fn_cuMemFree cuMemFree;
    fn_cuMemcpyHtoD cuMemcpyHtoD;
    fn_cuMemcpyDtoH cuMemcpyDtoH;
    fn_cuMemsetD8 cuMemsetD8;
    fn_cuLaunchKernel cuLaunchKernel;
} eh_cuda_state_t;

static eh_cuda_state_t G_EH_CU = {0};

static int _eh_init_cuda(void) {
    if (G_EH_CU.ready > 0) {
        G_EH_CU.cuCtxSetCurrent(G_EH_CU.ctx);
        return 0;
    }
    if (G_EH_CU.ready < 0) return -1;

    _init_gl_tables();
    void *dl = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!dl) { G_EH_CU.ready = -1; return -1; }

    fn_cuInit p_init = (fn_cuInit)dlsym(dl, "cuInit");
    fn_cuDeviceGet p_dget = (fn_cuDeviceGet)dlsym(dl, "cuDeviceGet");
    fn_cuCtxCreate p_ccre = (fn_cuCtxCreate)dlsym(dl, "cuCtxCreate_v2");
    fn_cuModuleLoadData p_mld = (fn_cuModuleLoadData)dlsym(dl, "cuModuleLoadData");
    fn_cuModuleGetFunction p_mgf = (fn_cuModuleGetFunction)dlsym(dl, "cuModuleGetFunction");

    G_EH_CU.cuCtxSetCurrent = (fn_cuCtxSetCurrent)dlsym(dl, "cuCtxSetCurrent");
    G_EH_CU.cuCtxSynchronize = (fn_cuCtxSynchronize)dlsym(dl, "cuCtxSynchronize");
    G_EH_CU.cuMemAlloc = (fn_cuMemAlloc)dlsym(dl, "cuMemAlloc_v2");
    G_EH_CU.cuMemFree = (fn_cuMemFree)dlsym(dl, "cuMemFree_v2");
    G_EH_CU.cuMemcpyHtoD = (fn_cuMemcpyHtoD)dlsym(dl, "cuMemcpyHtoD_v2");
    G_EH_CU.cuMemcpyDtoH = (fn_cuMemcpyDtoH)dlsym(dl, "cuMemcpyDtoH_v2");
    G_EH_CU.cuMemsetD8 = (fn_cuMemsetD8)dlsym(dl, "cuMemsetD8_v2");
    G_EH_CU.cuLaunchKernel = (fn_cuLaunchKernel)dlsym(dl, "cuLaunchKernel");

    if (!p_init || !p_dget || !p_ccre || !p_mld || !p_mgf || !G_EH_CU.cuLaunchKernel || !G_EH_CU.cuMemsetD8) {
        G_EH_CU.ready = -1; return -1;
    }
    CUdevice dev = 0;
    if (p_init(0) != 0 || p_dget(&dev, 0) != 0 || p_ccre(&G_EH_CU.ctx, 0, dev) != 0) {
        G_EH_CU.ready = -1; return -1;
    }
    if (p_mld(&G_EH_CU.mod, EH_PTX_SRC) != 0) {
        G_EH_CU.ready = -1; return -1;
    }
    if (p_mgf(&G_EH_CU.fn_rollout, G_EH_CU.mod, "eh_ptx_sl4_rollout") != 0 ||
        p_mgf(&G_EH_CU.fn_o1_grad, G_EH_CU.mod, "eh_ptx_sl4_o1_grad") != 0 ||
        p_mgf(&G_EH_CU.fn_wall3, G_EH_CU.mod, "eh_ptx_wall3_hunt") != 0) {
        G_EH_CU.ready = -1; return -1;
    }
    if (G_EH_CU.cuMemAlloc(&G_EH_CU.d_gl3_list, sizeof(G_GL3_LIST)) != 0 ||
        G_EH_CU.cuMemAlloc(&G_EH_CU.d_gl4_list, sizeof(G_GL4_LIST)) != 0 ||
        G_EH_CU.cuMemAlloc(&G_EH_CU.d_gl4_inv, sizeof(G_GL4_INV)) != 0) {
        G_EH_CU.ready = -1; return -1;
    }
    G_EH_CU.cuMemcpyHtoD(G_EH_CU.d_gl3_list, G_GL3_LIST, sizeof(G_GL3_LIST));
    G_EH_CU.cuMemcpyHtoD(G_EH_CU.d_gl4_list, G_GL4_LIST, sizeof(G_GL4_LIST));
    G_EH_CU.cuMemcpyHtoD(G_EH_CU.d_gl4_inv, G_GL4_INV, sizeof(G_GL4_INV));

    G_EH_CU.dl = dl;
    G_EH_CU.ready = 1;
    return 0;
}

int eh_gpu_available(void) {
    return (_eh_init_cuda() == 0) ? 1 : 0;
}

/* =========================================================================
 * 4. GPU Entrypoints for Rollout, O(1)-RAM Backprop, and C-Wall 3 Hunter
 * ========================================================================= */

int eh_gpu_sl4_rollout_batch(
    const double *m1,
    const double *m2,
    const double *m3,
    const double *m4,
    const double *e_q,
    const double *w0,
    const uint32_t *words,
    uint32_t n_batch,
    uint32_t seq_len,
    uint32_t n_tokens,
    uint32_t d_half,
    int run_uncompute,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    double *delta_out,
    double *w1_end_out,
    double *w_rec1_out,
    double *w_rec2_out,
    double *out_kernel_ms
) {
    if (!m1 || !m2 || !m3 || !m4 || !e_q || !w0 || !words || !delta_out) return -1;
    if (d_half == 0u || d_half > EH_MAX_DHALF || n_tokens == 0u || n_tokens > EH_MAX_TOKENS) return -2;

    size_t d_tot = (size_t)2u * d_half;
    size_t m_bytes = (size_t)n_tokens * d_half * d_half * sizeof(double);
    size_t vec_bytes = (size_t)n_batch * d_tot * sizeof(double);
    size_t w_bytes = (size_t)n_batch * seq_len * sizeof(uint32_t);
    size_t need = 4u * m_bytes + d_tot * sizeof(double) + 5u * vec_bytes + w_bytes + 65536u;
    if ((size_t)granted_vram_mib * 1024ULL * 1024ULL < need) return -3;
    if (_eh_init_cuda() != 0) return -4;

    CUdeviceptr d_m1=0, d_m2=0, d_m3=0, d_m4=0, d_eq=0, d_w0=0, d_words=0;
    CUdeviceptr d_delta=0, d_w1e=0, d_r1=0, d_r2=0;
    int rc = 0;

    if (G_EH_CU.cuMemAlloc(&d_m1, m_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_m2, m_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_m3, m_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_m4, m_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_eq, d_tot * sizeof(double)) != 0 ||
        G_EH_CU.cuMemAlloc(&d_w0, vec_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_words, w_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_delta, vec_bytes) != 0) {
        rc = -5; goto cleanup;
    }
    if (w1_end_out && G_EH_CU.cuMemAlloc(&d_w1e, vec_bytes) != 0) { rc = -5; goto cleanup; }
    if (w_rec1_out && G_EH_CU.cuMemAlloc(&d_r1, vec_bytes) != 0) { rc = -5; goto cleanup; }
    if (w_rec2_out && G_EH_CU.cuMemAlloc(&d_r2, vec_bytes) != 0) { rc = -5; goto cleanup; }

    G_EH_CU.cuMemcpyHtoD(d_m1, m1, m_bytes);
    G_EH_CU.cuMemcpyHtoD(d_m2, m2, m_bytes);
    G_EH_CU.cuMemcpyHtoD(d_m3, m3, m_bytes);
    G_EH_CU.cuMemcpyHtoD(d_m4, m4, m_bytes);
    G_EH_CU.cuMemcpyHtoD(d_eq, e_q, d_tot * sizeof(double));
    G_EH_CU.cuMemcpyHtoD(d_w0, w0, vec_bytes);
    G_EH_CU.cuMemcpyHtoD(d_words, words, w_bytes);

    uint32_t p_nb = n_batch, p_sl = seq_len, p_nt = n_tokens, p_dh = d_half;
    uint32_t p_uc = run_uncompute ? 1u : 0u;
    void *args[16] = {
        &d_m1, &d_m2, &d_m3, &d_m4, &d_eq, &d_w0, &d_words,
        &d_delta, &d_w1e, &d_r1, &d_r2,
        &p_nb, &p_sl, &p_nt, &p_dh, &p_uc
    };
    unsigned int block = 128u;
    unsigned int grid = (n_batch + block - 1u) / block;

    double tk0 = _now_ms();
    if (G_EH_CU.cuLaunchKernel(G_EH_CU.fn_rollout, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, args, NULL) != 0 ||
        G_EH_CU.cuCtxSynchronize() != 0) {
        rc = -6; goto cleanup;
    }
    if (out_kernel_ms) *out_kernel_ms = _now_ms() - tk0;
    if (yield_us > 0u) _sleep_us(yield_us);

    G_EH_CU.cuMemcpyDtoH(delta_out, d_delta, vec_bytes);
    if (w1_end_out) G_EH_CU.cuMemcpyDtoH(w1_end_out, d_w1e, vec_bytes);
    if (w_rec1_out) G_EH_CU.cuMemcpyDtoH(w_rec1_out, d_r1, vec_bytes);
    if (w_rec2_out) G_EH_CU.cuMemcpyDtoH(w_rec2_out, d_r2, vec_bytes);

cleanup:
    if (d_r2) G_EH_CU.cuMemFree(d_r2);
    if (d_r1) G_EH_CU.cuMemFree(d_r1);
    if (d_w1e) G_EH_CU.cuMemFree(d_w1e);
    if (d_delta) G_EH_CU.cuMemFree(d_delta);
    if (d_words) G_EH_CU.cuMemFree(d_words);
    if (d_w0) G_EH_CU.cuMemFree(d_w0);
    if (d_eq) G_EH_CU.cuMemFree(d_eq);
    if (d_m4) G_EH_CU.cuMemFree(d_m4);
    if (d_m3) G_EH_CU.cuMemFree(d_m3);
    if (d_m2) G_EH_CU.cuMemFree(d_m2);
    if (d_m1) G_EH_CU.cuMemFree(d_m1);
    return rc;
}

int eh_gpu_sl4_o1_grad_batch(
    const double *m1,
    const double *m2,
    const double *m3,
    const double *m4,
    const double *e_q,
    const double *w0,
    const uint32_t *words,
    const double *d_delta,
    uint32_t n_batch,
    uint32_t seq_len,
    uint32_t n_tokens,
    uint32_t d_half,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    double *gm1_out,
    double *gm2_out,
    double *gm3_out,
    double *gm4_out,
    double *ge_out,
    double *max_restore_err_out,
    double *out_kernel_ms
) {
    if (!m1 || !m2 || !m3 || !m4 || !e_q || !w0 || !words || !d_delta) return -1;
    if (!gm1_out || !gm2_out || !gm3_out || !gm4_out || !ge_out) return -1;
    if (d_half == 0u || d_half > EH_MAX_DHALF || n_tokens == 0u || n_tokens > EH_MAX_TOKENS) return -2;

    size_t d_tot = (size_t)2u * d_half;
    size_t m_bytes = (size_t)n_tokens * d_half * d_half * sizeof(double);
    size_t vec_bytes = (size_t)n_batch * d_tot * sizeof(double);
    size_t w_bytes = (size_t)n_batch * seq_len * sizeof(uint32_t);
    size_t err_bytes = (size_t)n_batch * sizeof(double);
    size_t need = 8u * m_bytes + 2u * d_tot * sizeof(double) + 2u * vec_bytes + w_bytes + err_bytes + 65536u;
    if ((size_t)granted_vram_mib * 1024ULL * 1024ULL < need) return -3;
    if (_eh_init_cuda() != 0) return -4;

    CUdeviceptr d_m1=0, d_m2=0, d_m3=0, d_m4=0, d_eq=0, d_w0=0, d_words=0, d_dd=0;
    CUdeviceptr d_gm1=0, d_gm2=0, d_gm3=0, d_gm4=0, d_ge=0, d_errs=0;
    double *h_errs = NULL;
    int rc = 0;

    if (G_EH_CU.cuMemAlloc(&d_m1, m_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_m2, m_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_m3, m_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_m4, m_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_eq, d_tot * sizeof(double)) != 0 ||
        G_EH_CU.cuMemAlloc(&d_w0, vec_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_words, w_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_dd, vec_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_gm1, m_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_gm2, m_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_gm3, m_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_gm4, m_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_ge, d_tot * sizeof(double)) != 0 ||
        G_EH_CU.cuMemAlloc(&d_errs, err_bytes) != 0) {
        rc = -5; goto cleanup;
    }

    G_EH_CU.cuMemcpyHtoD(d_m1, m1, m_bytes);
    G_EH_CU.cuMemcpyHtoD(d_m2, m2, m_bytes);
    G_EH_CU.cuMemcpyHtoD(d_m3, m3, m_bytes);
    G_EH_CU.cuMemcpyHtoD(d_m4, m4, m_bytes);
    G_EH_CU.cuMemcpyHtoD(d_eq, e_q, d_tot * sizeof(double));
    G_EH_CU.cuMemcpyHtoD(d_w0, w0, vec_bytes);
    G_EH_CU.cuMemcpyHtoD(d_words, words, w_bytes);
    G_EH_CU.cuMemcpyHtoD(d_dd, d_delta, vec_bytes);
    G_EH_CU.cuMemsetD8(d_gm1, 0, m_bytes);
    G_EH_CU.cuMemsetD8(d_gm2, 0, m_bytes);
    G_EH_CU.cuMemsetD8(d_gm3, 0, m_bytes);
    G_EH_CU.cuMemsetD8(d_gm4, 0, m_bytes);
    G_EH_CU.cuMemsetD8(d_ge, 0, d_tot * sizeof(double));

    uint32_t p_nb = n_batch, p_sl = seq_len, p_nt = n_tokens, p_dh = d_half;
    void *args[18] = {
        &d_m1, &d_m2, &d_m3, &d_m4, &d_eq, &d_w0, &d_words, &d_dd,
        &d_gm1, &d_gm2, &d_gm3, &d_gm4, &d_ge, &d_errs,
        &p_nb, &p_sl, &p_nt, &p_dh
    };
    unsigned int block = 128u;
    unsigned int grid = (n_batch + block - 1u) / block;

    double tk0 = _now_ms();
    if (G_EH_CU.cuLaunchKernel(G_EH_CU.fn_o1_grad, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, args, NULL) != 0 ||
        G_EH_CU.cuCtxSynchronize() != 0) {
        rc = -6; goto cleanup;
    }
    if (out_kernel_ms) *out_kernel_ms = _now_ms() - tk0;
    if (yield_us > 0u) _sleep_us(yield_us);

    G_EH_CU.cuMemcpyDtoH(gm1_out, d_gm1, m_bytes);
    G_EH_CU.cuMemcpyDtoH(gm2_out, d_gm2, m_bytes);
    G_EH_CU.cuMemcpyDtoH(gm3_out, d_gm3, m_bytes);
    G_EH_CU.cuMemcpyDtoH(gm4_out, d_gm4, m_bytes);
    G_EH_CU.cuMemcpyDtoH(ge_out, d_ge, d_tot * sizeof(double));

    if (max_restore_err_out) {
        h_errs = (double *)malloc(err_bytes);
        if (h_errs) {
            G_EH_CU.cuMemcpyDtoH(h_errs, d_errs, err_bytes);
            double mx = 0.0;
            for (uint32_t i = 0; i < n_batch; ++i) {
                if (h_errs[i] > mx) mx = h_errs[i];
            }
            *max_restore_err_out = mx;
        }
    }

cleanup:
    if (h_errs) free(h_errs);
    if (d_errs) G_EH_CU.cuMemFree(d_errs);
    if (d_ge) G_EH_CU.cuMemFree(d_ge);
    if (d_gm4) G_EH_CU.cuMemFree(d_gm4);
    if (d_gm3) G_EH_CU.cuMemFree(d_gm3);
    if (d_gm2) G_EH_CU.cuMemFree(d_gm2);
    if (d_gm1) G_EH_CU.cuMemFree(d_gm1);
    if (d_dd) G_EH_CU.cuMemFree(d_dd);
    if (d_words) G_EH_CU.cuMemFree(d_words);
    if (d_w0) G_EH_CU.cuMemFree(d_w0);
    if (d_eq) G_EH_CU.cuMemFree(d_eq);
    if (d_m4) G_EH_CU.cuMemFree(d_m4);
    if (d_m3) G_EH_CU.cuMemFree(d_m3);
    if (d_m2) G_EH_CU.cuMemFree(d_m2);
    if (d_m1) G_EH_CU.cuMemFree(d_m1);
    return rc;
}

int eh_gpu_wall3_hunt(
    uint32_t s_bits,
    uint32_t t_calls,
    uint32_t hunt_mode,
    uint64_t base_seed,
    uint32_t n_candidates,
    uint32_t max_hits,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    eh_wall3_hit_t *hits_out,
    eh_wall3_summary_t *summary_out
) {
    if ((s_bits != 3u && s_bits != 4u) || t_calls < 4u || t_calls > 6u) return -2;
    if (max_hits > EH_HUNT_MAX_HITS) max_hits = EH_HUNT_MAX_HITS;
    size_t need = 262144u + (size_t)max_hits * 8u;
    if ((size_t)granted_vram_mib * 1024ULL * 1024ULL < need) return -3;
    if (_eh_init_cuda() != 0) return -4;

    CUdeviceptr d_tids = 0, d_contra = 0, d_cnt = 0;
    uint32_t *h_tids = NULL, *h_contra = NULL;
    int rc = 0;

    size_t hit_bytes = (size_t)(max_hits > 0u ? max_hits : 1u) * sizeof(uint32_t);
    if (G_EH_CU.cuMemAlloc(&d_tids, hit_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_contra, hit_bytes) != 0 ||
        G_EH_CU.cuMemAlloc(&d_cnt, 4u * sizeof(uint64_t)) != 0) {
        rc = -5; goto cleanup;
    }

    uint64_t init_cnt[4] = { 0ULL, 0ULL, 0xFFFFFFFFULL, 0ULL };
    G_EH_CU.cuMemcpyHtoD(d_cnt, init_cnt, sizeof(init_cnt));

    CUdeviceptr d_gl = (s_bits == 3u) ? G_EH_CU.d_gl3_list : G_EH_CU.d_gl4_list;
    uint32_t p_ngl = (s_bits == 3u) ? 168u : 20160u;
    uint32_t p_s = s_bits, p_t = t_calls, p_m = hunt_mode, p_n = n_candidates, p_mh = max_hits;
    uint64_t p_seed = base_seed;
    void *args[12] = {
        &d_gl, &G_EH_CU.d_gl4_inv, &p_ngl, &p_s, &p_t, &p_m,
        &p_seed, &p_n, &p_mh, &d_tids, &d_contra, &d_cnt
    };

    unsigned int block = 128u;
    unsigned int grid = (n_candidates + block - 1u) / block;

    double tk0 = _now_ms();
    if (G_EH_CU.cuLaunchKernel(G_EH_CU.fn_wall3, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, args, NULL) != 0 ||
        G_EH_CU.cuCtxSynchronize() != 0) {
        rc = -6; goto cleanup;
    }
    double kms = _now_ms() - tk0;
    if (yield_us > 0u) _sleep_us(yield_us);

    uint64_t out_cnt[4] = {0};
    G_EH_CU.cuMemcpyDtoH(out_cnt, d_cnt, sizeof(out_cnt));
    uint32_t stored = (uint32_t)(out_cnt[3] < (uint64_t)max_hits ? out_cnt[3] : (uint64_t)max_hits);

    if (hits_out && stored > 0u) {
        h_tids = (uint32_t *)malloc(hit_bytes);
        h_contra = (uint32_t *)malloc(hit_bytes);
        if (h_tids && h_contra) {
            G_EH_CU.cuMemcpyDtoH(h_tids, d_tids, (size_t)stored * sizeof(uint32_t));
            G_EH_CU.cuMemcpyDtoH(h_contra, d_contra, (size_t)stored * sizeof(uint32_t));
            /* Reconstruct full verified gate tables on host from exact (seed, tid) */
            for (uint32_t i = 0; i < stored; ++i) {
                _cpu_eval_wall3_candidate(s_bits, t_calls, hunt_mode, base_seed, h_tids[i], &hits_out[i]);
            }
        }
    }

    if (summary_out) {
        summary_out->total_candidates = (uint64_t)n_candidates;
        summary_out->exact_restoring = out_cnt[0];
        summary_out->zero_contra_hits = out_cnt[1];
        summary_out->min_contra_restoring = (uint32_t)out_cnt[2];
        summary_out->num_hits_stored = stored;
        summary_out->kernel_ms = kms;
        summary_out->used_gpu = 1;
    }

cleanup:
    if (h_contra) free(h_contra);
    if (h_tids) free(h_tids);
    if (d_cnt) G_EH_CU.cuMemFree(d_cnt);
    if (d_contra) G_EH_CU.cuMemFree(d_contra);
    if (d_tids) G_EH_CU.cuMemFree(d_tids);
    return rc;
}

/* =========================================================================
 * 5. Fused End-to-End Multi-Epoch 4-Shear SL(2d) Trainer (Resident GPU + Adam!)
 * ========================================================================= */

typedef struct {
    double *m;
    double *v;
    size_t n;
} _adam_buf_t;

static void _adam_step(double *p, const double *g, _adam_buf_t *ab, double lr, double bc1, double bc2) {
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    for (size_t i = 0; i < ab->n; ++i) {
        ab->m[i] = b1 * ab->m[i] + (1.0 - b1) * g[i];
        ab->v[i] = b2 * ab->v[i] + (1.0 - b2) * g[i] * g[i];
        double mh = ab->m[i] / bc1;
        double vh = ab->v[i] / bc2;
        p[i] -= lr * mh / (sqrt(vh) + eps);
    }
}

static void _build_gen_mat(
    const double *m1, const double *m2, const double *m3, const double *m4,
    uint32_t dh, double *R_out
) {
    /* R = B1 @ B2 @ B3 @ B4 on row vectors v -> v @ R */
    /* Wait: forward applies b1=b+a@M1, a1=a+b1@M2, b2=b1+a1@M3, a2=a1+b2@M4 */
    /* Apply exact continuous forward to the 2*dh basis rows e_0 .. e_{2*dh-1}! */
    uint32_t d_tot = 2u * dh;
    for (uint32_t row = 0; row < d_tot; ++row) {
        double a[EH_MAX_DHALF] = {0}, b[EH_MAX_DHALF] = {0};
        if (row < dh) a[row] = 1.0;
        else b[row - dh] = 1.0;
        for (uint32_t j = 0; j < dh; ++j) {
            double s = 0.0; for (uint32_t i = 0; i < dh; ++i) s += a[i] * m1[i * dh + j]; b[j] += s;
        }
        for (uint32_t j = 0; j < dh; ++j) {
            double s = 0.0; for (uint32_t i = 0; i < dh; ++i) s += b[i] * m2[i * dh + j]; a[j] += s;
        }
        for (uint32_t j = 0; j < dh; ++j) {
            double s = 0.0; for (uint32_t i = 0; i < dh; ++i) s += a[i] * m3[i * dh + j]; b[j] += s;
        }
        for (uint32_t j = 0; j < dh; ++j) {
            double s = 0.0; for (uint32_t i = 0; i < dh; ++i) s += b[i] * m4[i * dh + j]; a[j] += s;
        }
        for (uint32_t j = 0; j < dh; ++j) {
            R_out[row * d_tot + j] = a[j];
            R_out[row * d_tot + dh + j] = b[j];
        }
    }
}

static void _accum_ortho_and_eq_grads(
    const double *m1, const double *m2, const double *m3, const double *m4,
    uint32_t n_tokens, uint32_t dh, double ortho_w,
    const uint32_t *eq_a, const uint32_t *eq_la,
    const uint32_t *eq_b, const uint32_t *eq_lb,
    uint32_t n_eq, uint32_t eq_max_len, double eq_w,
    double *gm1, double *gm2, double *gm3, double *gm4
) {
    const uint32_t d_tot = 2u * dh;
    const uint32_t d2 = d_tot * d_tot;
    const uint32_t mat_sz = dh * dh;
    double R[EH_MAX_TOKENS][32 * 32];
    double gR[EH_MAX_TOKENS][32 * 32];
    memset(gR, 0, (size_t)n_tokens * sizeof(gR[0]));

    for (uint32_t g = 0; g < n_tokens; ++g) {
        size_t off = (size_t)g * mat_sz;
        _build_gen_mat(m1 + off, m2 + off, m3 + off, m4 + off, dh, R[g]);
    }

    /* 1. Orthogonality loss: ortho_w * mean((R^T R - I)^2) */
    if (ortho_w > 0.0) {
        double scale = 4.0 * ortho_w / (double)(n_tokens * d2);
        for (uint32_t g = 0; g < n_tokens; ++g) {
            double diff[32 * 32];
            for (uint32_t i = 0; i < d_tot; ++i) {
                for (uint32_t j = 0; j < d_tot; ++j) {
                    double dot = 0.0;
                    for (uint32_t k = 0; k < d_tot; ++k) dot += R[g][k * d_tot + i] * R[g][k * d_tot + j];
                    diff[i * d_tot + j] = dot - ((i == j) ? 1.0 : 0.0);
                }
            }
            /* d/dR [sum (R^T R - I)^2] = 4 * R @ (R^T R - I) */
            for (uint32_t i = 0; i < d_tot; ++i) {
                for (uint32_t j = 0; j < d_tot; ++j) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < d_tot; ++k) acc += R[g][i * d_tot + k] * diff[k * d_tot + j];
                    gR[g][i * d_tot + j] += scale * acc;
                }
            }
        }
    }

    /* 2. Optional training-only equivalence-pair loss: eq_w * mean((Prod(wa) - Prod(wb))^2) */
    if (eq_w > 0.0 && n_eq > 0u && eq_a && eq_b && eq_la && eq_lb) {
        double scale = 2.0 * eq_w / (double)(n_eq * d2);
        for (uint32_t p = 0; p < n_eq; ++p) {
            double pa[16][32 * 32], pb[16][32 * 32];
            uint32_t la = eq_la[p], lb = eq_lb[p];
            if (la > 15u) la = 15u;
            if (lb > 15u) lb = 15u;
            /* pa[0] = I, pa[t+1] = pa[t] @ R[tok] */
            memset(pa[0], 0, (size_t)d2 * sizeof(double));
            memset(pb[0], 0, (size_t)d2 * sizeof(double));
            for (uint32_t i = 0; i < d_tot; ++i) {
                pa[0][i * d_tot + i] = 1.0;
                pb[0][i * d_tot + i] = 1.0;
            }
            for (uint32_t t = 0; t < la; ++t) {
                uint32_t tok = eq_a[(size_t)p * eq_max_len + t];
                for (uint32_t i = 0; i < d_tot; ++i) {
                    for (uint32_t j = 0; j < d_tot; ++j) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < d_tot; ++k) s += pa[t][i * d_tot + k] * R[tok][k * d_tot + j];
                        pa[t + 1][i * d_tot + j] = s;
                    }
                }
            }
            for (uint32_t t = 0; t < lb; ++t) {
                uint32_t tok = eq_b[(size_t)p * eq_max_len + t];
                for (uint32_t i = 0; i < d_tot; ++i) {
                    for (uint32_t j = 0; j < d_tot; ++j) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < d_tot; ++k) s += pb[t][i * d_tot + k] * R[tok][k * d_tot + j];
                        pb[t + 1][i * d_tot + j] = s;
                    }
                }
            }
            double ga_cur[32 * 32], gb_cur[32 * 32];
            for (uint32_t k = 0; k < d2; ++k) {
                double d = scale * (pa[la][k] - pb[lb][k]);
                ga_cur[k] = d;
                gb_cur[k] = -d;
            }
            /* Backprop through chain A */
            for (uint32_t tt = la; tt > 0u; --tt) {
                uint32_t t = tt - 1u;
                uint32_t tok = eq_a[(size_t)p * eq_max_len + t];
                double nxt[32 * 32];
                for (uint32_t i = 0; i < d_tot; ++i) {
                    for (uint32_t j = 0; j < d_tot; ++j) {
                        double s1 = 0.0, s2 = 0.0;
                        for (uint32_t k = 0; k < d_tot; ++k) {
                            s1 += pa[t][k * d_tot + i] * ga_cur[k * d_tot + j];
                            s2 += ga_cur[i * d_tot + k] * R[tok][j * d_tot + k];
                        }
                        gR[tok][i * d_tot + j] += s1;
                        nxt[i * d_tot + j] = s2;
                    }
                }
                memcpy(ga_cur, nxt, (size_t)d2 * sizeof(double));
            }
            /* Backprop through chain B */
            for (uint32_t tt = lb; tt > 0u; --tt) {
                uint32_t t = tt - 1u;
                uint32_t tok = eq_b[(size_t)p * eq_max_len + t];
                double nxt[32 * 32];
                for (uint32_t i = 0; i < d_tot; ++i) {
                    for (uint32_t j = 0; j < d_tot; ++j) {
                        double s1 = 0.0, s2 = 0.0;
                        for (uint32_t k = 0; k < d_tot; ++k) {
                            s1 += pb[t][k * d_tot + i] * gb_cur[k * d_tot + j];
                            s2 += gb_cur[i * d_tot + k] * R[tok][j * d_tot + k];
                        }
                        gR[tok][i * d_tot + j] += s1;
                        nxt[i * d_tot + j] = s2;
                    }
                }
                memcpy(gb_cur, nxt, (size_t)d2 * sizeof(double));
            }
        }
    }

    /* Push gR[g] back through the 4 continuous shears into gm1..gm4! */
    for (uint32_t g = 0; g < n_tokens; ++g) {
        size_t off = (size_t)g * mat_sz;
        const double *M1 = m1 + off, *M2 = m2 + off, *M3 = m3 + off, *M4 = m4 + off;
        for (uint32_t row = 0; row < d_tot; ++row) {
            double a0[EH_MAX_DHALF] = {0}, b0[EH_MAX_DHALF] = {0};
            double a1[EH_MAX_DHALF], b1[EH_MAX_DHALF], b2[EH_MAX_DHALF];
            if (row < dh) a0[row] = 1.0; else b0[row - dh] = 1.0;
            for (uint32_t j = 0; j < dh; ++j) { double s=0; for (uint32_t i=0;i<dh;++i) s+=a0[i]*M1[i*dh+j]; b1[j]=b0[j]+s; }
            for (uint32_t j = 0; j < dh; ++j) { double s=0; for (uint32_t i=0;i<dh;++i) s+=b1[i]*M2[i*dh+j]; a1[j]=a0[j]+s; }
            for (uint32_t j = 0; j < dh; ++j) { double s=0; for (uint32_t i=0;i<dh;++i) s+=a1[i]*M3[i*dh+j]; b2[j]=b1[j]+s; }
            double ga[EH_MAX_DHALF], gb[EH_MAX_DHALF];
            for (uint32_t j = 0; j < dh; ++j) {
                ga[j] = gR[g][row * d_tot + j];
                gb[j] = gR[g][row * d_tot + dh + j];
            }
            for (uint32_t i = 0; i < dh; ++i) {
                double acc = 0.0;
                for (uint32_t j = 0; j < dh; ++j) { gm4[off + i*dh + j] += b2[i]*ga[j]; acc += M4[i*dh+j]*ga[j]; }
                gb[i] += acc;
            }
            for (uint32_t i = 0; i < dh; ++i) {
                double acc = 0.0;
                for (uint32_t j = 0; j < dh; ++j) { gm3[off + i*dh + j] += a1[i]*gb[j]; acc += M3[i*dh+j]*gb[j]; }
                ga[i] += acc;
            }
            for (uint32_t i = 0; i < dh; ++i) {
                double acc = 0.0;
                for (uint32_t j = 0; j < dh; ++j) { gm2[off + i*dh + j] += b1[i]*ga[j]; acc += M2[i*dh+j]*ga[j]; }
                gb[i] += acc;
            }
            for (uint32_t i = 0; i < dh; ++i) {
                for (uint32_t j = 0; j < dh; ++j) { gm1[off + i*dh + j] += a0[i]*gb[j]; }
            }
        }
    }
}

int eh_sl4_train_s5_fused(
    double *s1,
    double *s2,
    double *s3,
    double *s4,
    double *e_init,
    double *w_head,
    double *b_head,
    const uint32_t *train_words,
    const uint32_t *train_lens,
    const uint8_t  *train_targets,
    uint32_t n_train,
    uint32_t max_len,
    uint32_t n_tokens,
    uint32_t d_half,
    uint32_t n_slots,
    uint32_t n_classes,
    const uint32_t *eq_word_a,
    const uint32_t *eq_len_a,
    const uint32_t *eq_word_b,
    const uint32_t *eq_len_b,
    uint32_t n_eq_pairs,
    uint32_t eq_max_len,
    uint32_t epochs,
    double lr,
    double ortho_weight,
    double eq_weight,
    double tape_std,
    uint64_t seed,
    int use_gpu,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    int n_threads,
    double *out_final_loss,
    double *out_max_restore_err,
    double *out_elapsed_ms
) {
    if (!s1 || !s2 || !s3 || !s4 || !e_init || !w_head || !b_head) return -1;
    if (!train_words || !train_lens || !train_targets || n_train == 0u) return -1;
    if (d_half == 0u || d_half > EH_MAX_DHALF || n_tokens == 0u || n_tokens > EH_MAX_TOKENS) return -2;
    if (n_threads < 1) n_threads = 1;

    double t0 = _now_ms();
    const uint32_t d_tot = 2u * d_half;
    const uint32_t n_out = n_slots * n_classes;
    const size_t total_m = (size_t)n_tokens * d_half * d_half;
    const size_t m_bytes = total_m * sizeof(double);
    const size_t vec_bytes = (size_t)n_train * d_tot * sizeof(double);
    const size_t w_bytes = (size_t)n_train * max_len * sizeof(uint32_t);
    const size_t err_bytes = (size_t)n_train * sizeof(double);

    int gpu_active = 0;
    if (use_gpu) {
        size_t need = 8u * m_bytes + 4u * vec_bytes + w_bytes + err_bytes + 131072u;
        if ((size_t)granted_vram_mib * 1024ULL * 1024ULL >= need && _eh_init_cuda() == 0) {
            gpu_active = 1;
        }
    }

    /* Padded words use n_tokens as no-op sentinel for variable train_lens[i] */
    uint32_t *padded_words = (uint32_t *)malloc(w_bytes);
    double *m1 = (double *)malloc(m_bytes);
    double *m2 = (double *)malloc(m_bytes);
    double *m3 = (double *)malloc(m_bytes);
    double *m4 = (double *)malloc(m_bytes);
    double *gm1 = (double *)malloc(m_bytes);
    double *gm2 = (double *)malloc(m_bytes);
    double *gm3 = (double *)malloc(m_bytes);
    double *gm4 = (double *)malloc(m_bytes);
    double *gs1 = (double *)malloc(m_bytes);
    double *gs2 = (double *)malloc(m_bytes);
    double *gs3 = (double *)malloc(m_bytes);
    double *gs4 = (double *)malloc(m_bytes);
    double *ge = (double *)malloc((size_t)d_tot * sizeof(double));
    double *eq = (double *)malloc((size_t)d_tot * sizeof(double));
    double *w0 = (double *)malloc(vec_bytes);
    double *delta = (double *)malloc(vec_bytes);
    double *d_delta = (double *)malloc(vec_bytes);
    double *gw = (double *)malloc((size_t)n_out * d_tot * sizeof(double));
    double *gb = (double *)malloc((size_t)n_out * sizeof(double));
    double *h_errs = (double *)malloc(err_bytes);

    /* Adam state buffers */
    double *adam_raw = (double *)calloc(2u * (4u * total_m + d_tot + (size_t)n_out * d_tot + n_out), sizeof(double));

    if (!padded_words || !m1 || !m2 || !m3 || !m4 || !gm1 || !gm2 || !gm3 || !gm4 ||
        !gs1 || !gs2 || !gs3 || !gs4 || !ge || !eq || !w0 || !delta || !d_delta ||
        !gw || !gb || !h_errs || !adam_raw) {
        free(padded_words); free(m1); free(m2); free(m3); free(m4);
        free(gm1); free(gm2); free(gm3); free(gm4);
        free(gs1); free(gs2); free(gs3); free(gs4);
        free(ge); free(eq); free(w0); free(delta); free(d_delta);
        free(gw); free(gb); free(h_errs); free(adam_raw);
        return -7;
    }

    for (uint32_t i = 0; i < n_train; ++i) {
        uint32_t L = train_lens[i];
        for (uint32_t t = 0; t < max_len; ++t) {
            padded_words[(size_t)i * max_len + t] = (t < L) ? train_words[(size_t)i * max_len + t] : n_tokens;
        }
    }

    double *ap = adam_raw;
    _adam_buf_t a_s1 = { ap, ap + total_m, total_m }; ap += 2u * total_m;
    _adam_buf_t a_s2 = { ap, ap + total_m, total_m }; ap += 2u * total_m;
    _adam_buf_t a_s3 = { ap, ap + total_m, total_m }; ap += 2u * total_m;
    _adam_buf_t a_s4 = { ap, ap + total_m, total_m }; ap += 2u * total_m;
    _adam_buf_t a_e  = { ap, ap + d_tot, d_tot }; ap += 2u * d_tot;
    _adam_buf_t a_w  = { ap, ap + (size_t)n_out * d_tot, (size_t)n_out * d_tot }; ap += 2u * (size_t)n_out * d_tot;
    _adam_buf_t a_b  = { ap, ap + n_out, n_out };

    /* Allocate persistent resident device buffers once across all epochs! */
    CUdeviceptr dm1=0, dm2=0, dm3=0, dm4=0, deq=0, dw0=0, dwords=0, ddelta=0, ddd=0;
    CUdeviceptr dgm1=0, dgm2=0, dgm3=0, dgm4=0, dge=0, derrs=0;
    if (gpu_active) {
        if (G_EH_CU.cuMemAlloc(&dm1, m_bytes) != 0 ||
            G_EH_CU.cuMemAlloc(&dm2, m_bytes) != 0 ||
            G_EH_CU.cuMemAlloc(&dm3, m_bytes) != 0 ||
            G_EH_CU.cuMemAlloc(&dm4, m_bytes) != 0 ||
            G_EH_CU.cuMemAlloc(&deq, (size_t)d_tot * sizeof(double)) != 0 ||
            G_EH_CU.cuMemAlloc(&dw0, vec_bytes) != 0 ||
            G_EH_CU.cuMemAlloc(&dwords, w_bytes) != 0 ||
            G_EH_CU.cuMemAlloc(&ddelta, vec_bytes) != 0 ||
            G_EH_CU.cuMemAlloc(&ddd, vec_bytes) != 0 ||
            G_EH_CU.cuMemAlloc(&dgm1, m_bytes) != 0 ||
            G_EH_CU.cuMemAlloc(&dgm2, m_bytes) != 0 ||
            G_EH_CU.cuMemAlloc(&dgm3, m_bytes) != 0 ||
            G_EH_CU.cuMemAlloc(&dgm4, m_bytes) != 0 ||
            G_EH_CU.cuMemAlloc(&dge, (size_t)d_tot * sizeof(double)) != 0 ||
            G_EH_CU.cuMemAlloc(&derrs, err_bytes) != 0) {
            gpu_active = 0;
        } else {
            G_EH_CU.cuMemcpyHtoD(dwords, padded_words, w_bytes);
        }
    }

    uint64_t rng = _splitmix64(seed);
    double final_loss = 0.0;
    double max_rest_err = 0.0;
    unsigned int block = 128u;
    unsigned int grid = (n_train + block - 1u) / block;
    uint32_t p_nb = n_train, p_sl = max_len, p_nt = n_tokens, p_dh = d_half, p_uc = 1u;
    CUdeviceptr d_null = 0;

    for (uint32_t ep = 1u; ep <= epochs; ++ep) {
        /* 1. Compute bounded M_k = 3*tanh(S_k) and Q16(e_init) */
        for (size_t k = 0; k < total_m; ++k) {
            m1[k] = 3.0 * tanh(s1[k]);
            m2[k] = 3.0 * tanh(s2[k]);
            m3[k] = 3.0 * tanh(s3[k]);
            m4[k] = 3.0 * tanh(s4[k]);
        }
        for (uint32_t j = 0; j < d_tot; ++j) eq[j] = _q16_round(e_init[j]);

        /* Sample fresh Q16 dirty tapes every epoch (high-entropy uniform/Box-Muller) */
        for (size_t i = 0; i < (size_t)n_train * d_tot; ++i) {
            rng = _splitmix64(rng);
            double u1 = ((double)(rng & 0xFFFFFFFFULL) + 0.5) * (1.0 / 4294967296.0);
            double u2 = ((double)(rng >> 32) + 0.5) * (1.0 / 4294967296.0);
            double z = sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2) * tape_std;
            w0[i] = _q16_round(z);
        }

        /* 2. Forward 2-pass rollout -> delta */
        if (gpu_active) {
            G_EH_CU.cuMemcpyHtoD(dm1, m1, m_bytes);
            G_EH_CU.cuMemcpyHtoD(dm2, m2, m_bytes);
            G_EH_CU.cuMemcpyHtoD(dm3, m3, m_bytes);
            G_EH_CU.cuMemcpyHtoD(dm4, m4, m_bytes);
            G_EH_CU.cuMemcpyHtoD(deq, eq, (size_t)d_tot * sizeof(double));
            G_EH_CU.cuMemcpyHtoD(dw0, w0, vec_bytes);
            void *r_args[16] = {
                &dm1, &dm2, &dm3, &dm4, &deq, &dw0, &dwords,
                &ddelta, &d_null, &d_null, &d_null,
                &p_nb, &p_sl, &p_nt, &p_dh, &p_uc
            };
            G_EH_CU.cuLaunchKernel(G_EH_CU.fn_rollout, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, r_args, NULL);
            G_EH_CU.cuCtxSynchronize();
            G_EH_CU.cuMemcpyDtoH(delta, ddelta, vec_bytes);
        } else {
            eh_cpu_sl4_rollout_batch(
                m1, m2, m3, m4, eq, w0, padded_words,
                n_train, max_len, n_tokens, d_half, 1,
                delta, NULL, NULL, NULL, n_threads
            );
        }

        /* 3. Linear head + multi-slot softmax cross-entropy + d_delta */
        memset(gw, 0, (size_t)n_out * d_tot * sizeof(double));
        memset(gb, 0, (size_t)n_out * sizeof(double));
        memset(d_delta, 0, vec_bytes);
        double ce_loss = 0.0;
        const double inv_ns = 1.0 / (double)(n_train * n_slots);

        for (uint32_t i = 0; i < n_train; ++i) {
            const double *di = delta + (size_t)i * d_tot;
            double *ddi = d_delta + (size_t)i * d_tot;
            for (uint32_t sl = 0; sl < n_slots; ++sl) {
                double logits[16];
                double mx = -1e300;
                uint32_t base_o = sl * n_classes;
                for (uint32_t c = 0; c < n_classes; ++c) {
                    const double *wr = w_head + (size_t)(base_o + c) * d_tot;
                    double s = b_head[base_o + c];
                    for (uint32_t k = 0; k < d_tot; ++k) s += wr[k] * di[k];
                    logits[c] = s;
                    if (s > mx) mx = s;
                }
                double sum_e = 0.0;
                double probs[16];
                for (uint32_t c = 0; c < n_classes; ++c) {
                    probs[c] = exp(logits[c] - mx);
                    sum_e += probs[c];
                }
                uint32_t tgt = train_targets[(size_t)i * n_slots + sl];
                for (uint32_t c = 0; c < n_classes; ++c) {
                    double pr = probs[c] / sum_e;
                    if (c == tgt) ce_loss -= log(pr > 1e-15 ? pr : 1e-15);
                    double dl = (pr - ((c == tgt) ? 1.0 : 0.0)) * inv_ns;
                    gb[base_o + c] += dl;
                    double *gwr = gw + (size_t)(base_o + c) * d_tot;
                    const double *wr = w_head + (size_t)(base_o + c) * d_tot;
                    for (uint32_t k = 0; k < d_tot; ++k) {
                        gwr[k] += dl * di[k];
                        ddi[k] += dl * wr[k];
                    }
                }
            }
        }
        final_loss = ce_loss * inv_ns;

        /* 4. O(1)-RAM exact algebraic reverse backprop through 4-shear SL(2d) */
        double ep_err = 0.0;
        if (gpu_active) {
            G_EH_CU.cuMemcpyHtoD(ddd, d_delta, vec_bytes);
            G_EH_CU.cuMemsetD8(dgm1, 0, m_bytes);
            G_EH_CU.cuMemsetD8(dgm2, 0, m_bytes);
            G_EH_CU.cuMemsetD8(dgm3, 0, m_bytes);
            G_EH_CU.cuMemsetD8(dgm4, 0, m_bytes);
            G_EH_CU.cuMemsetD8(dge, 0, (size_t)d_tot * sizeof(double));
            void *g_args[18] = {
                &dm1, &dm2, &dm3, &dm4, &deq, &dw0, &dwords, &ddd,
                &dgm1, &dgm2, &dgm3, &dgm4, &dge, &derrs,
                &p_nb, &p_sl, &p_nt, &p_dh
            };
            G_EH_CU.cuLaunchKernel(G_EH_CU.fn_o1_grad, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, g_args, NULL);
            G_EH_CU.cuCtxSynchronize();
            G_EH_CU.cuMemcpyDtoH(gm1, dgm1, m_bytes);
            G_EH_CU.cuMemcpyDtoH(gm2, dgm2, m_bytes);
            G_EH_CU.cuMemcpyDtoH(gm3, dgm3, m_bytes);
            G_EH_CU.cuMemcpyDtoH(gm4, dgm4, m_bytes);
            G_EH_CU.cuMemcpyDtoH(ge, dge, (size_t)d_tot * sizeof(double));
            if (ep == epochs || (ep & 63u) == 0u) {
                G_EH_CU.cuMemcpyDtoH(h_errs, derrs, err_bytes);
                for (uint32_t i = 0; i < n_train; ++i) if (h_errs[i] > ep_err) ep_err = h_errs[i];
            }
            if (yield_us > 0u && (ep & 31u) == 0u) _sleep_us(yield_us);
        } else {
            eh_cpu_sl4_o1_grad_batch(
                m1, m2, m3, m4, eq, w0, padded_words, d_delta,
                n_train, max_len, n_tokens, d_half,
                gm1, gm2, gm3, gm4, ge, &ep_err, n_threads
            );
        }
        if (ep_err > max_rest_err) max_rest_err = ep_err;

        /* 5. Exact orthogonality & optional equivalence-pair regularization */
        double cur_eq_w = (n_eq_pairs > 0u && eq_weight > 0.0) ? eq_weight : 0.0;
        if (ortho_weight > 0.0 || cur_eq_w > 0.0) {
            _accum_ortho_and_eq_grads(
                m1, m2, m3, m4, n_tokens, d_half, ortho_weight,
                eq_word_a, eq_len_a, eq_word_b, eq_len_b,
                n_eq_pairs, eq_max_len, cur_eq_w,
                gm1, gm2, gm3, gm4
            );
        }

        /* 6. Chain rule through M_k = 3*tanh(S_k) -> dM/dS = 3*(1 - tanh^2(S)) = 3 - M^2/3 */
        double gnorm2 = 0.0;
        for (size_t k = 0; k < total_m; ++k) {
            gs1[k] = gm1[k] * (3.0 - (m1[k] * m1[k]) / 3.0);
            gs2[k] = gm2[k] * (3.0 - (m2[k] * m2[k]) / 3.0);
            gs3[k] = gm3[k] * (3.0 - (m3[k] * m3[k]) / 3.0);
            gs4[k] = gm4[k] * (3.0 - (m4[k] * m4[k]) / 3.0);
            gnorm2 += gs1[k]*gs1[k] + gs2[k]*gs2[k] + gs3[k]*gs3[k] + gs4[k]*gs4[k];
        }
        for (uint32_t j = 0; j < d_tot; ++j) gnorm2 += ge[j] * ge[j];
        for (size_t k = 0; k < (size_t)n_out * d_tot; ++k) gnorm2 += gw[k] * gw[k];
        for (uint32_t j = 0; j < n_out; ++j) gnorm2 += gb[j] * gb[j];
        double gnorm = sqrt(gnorm2);
        if (gnorm > 2.0) {
            double sc = 2.0 / gnorm;
            for (size_t k = 0; k < total_m; ++k) { gs1[k]*=sc; gs2[k]*=sc; gs3[k]*=sc; gs4[k]*=sc; }
            for (uint32_t j = 0; j < d_tot; ++j) ge[j] *= sc;
            for (size_t k = 0; k < (size_t)n_out * d_tot; ++k) gw[k] *= sc;
            for (uint32_t j = 0; j < n_out; ++j) gb[j] *= sc;
        }

        /* 7. Cosine-annealed Adam update for ultra-tight homomorphism & orthogonality polish */
        double bc1 = 1.0 - pow(0.9, (double)ep);
        double bc2 = 1.0 - pow(0.999, (double)ep);
        double prog = (double)ep / (double)(epochs > 0u ? epochs : 1u);
        double cur_lr = lr * (0.02 + 0.98 * 0.5 * (1.0 + cos(3.141592653589793 * prog)));
        _adam_step(s1, gs1, &a_s1, cur_lr, bc1, bc2);
        _adam_step(s2, gs2, &a_s2, cur_lr, bc1, bc2);
        _adam_step(s3, gs3, &a_s3, cur_lr, bc1, bc2);
        _adam_step(s4, gs4, &a_s4, cur_lr, bc1, bc2);
        _adam_step(e_init, ge, &a_e, cur_lr, bc1, bc2);
        _adam_step(w_head, gw, &a_w, cur_lr, bc1, bc2);
        _adam_step(b_head, gb, &a_b, cur_lr, bc1, bc2);
    }

    if (dm1) G_EH_CU.cuMemFree(dm1);
    if (dm2) G_EH_CU.cuMemFree(dm2);
    if (dm3) G_EH_CU.cuMemFree(dm3);
    if (dm4) G_EH_CU.cuMemFree(dm4);
    if (deq) G_EH_CU.cuMemFree(deq);
    if (dw0) G_EH_CU.cuMemFree(dw0);
    if (dwords) G_EH_CU.cuMemFree(dwords);
    if (ddelta) G_EH_CU.cuMemFree(ddelta);
    if (ddd) G_EH_CU.cuMemFree(ddd);
    if (dgm1) G_EH_CU.cuMemFree(dgm1);
    if (dgm2) G_EH_CU.cuMemFree(dgm2);
    if (dgm3) G_EH_CU.cuMemFree(dgm3);
    if (dgm4) G_EH_CU.cuMemFree(dgm4);
    if (dge) G_EH_CU.cuMemFree(dge);
    if (derrs) G_EH_CU.cuMemFree(derrs);

    free(padded_words); free(m1); free(m2); free(m3); free(m4);
    free(gm1); free(gm2); free(gm3); free(gm4);
    free(gs1); free(gs2); free(gs3); free(gs4);
    free(ge); free(eq); free(w0); free(delta); free(d_delta);
    free(gw); free(gb); free(h_errs); free(adam_raw);

    if (out_final_loss) *out_final_loss = final_loss;
    if (out_max_restore_err) *out_max_restore_err = max_rest_err;
    if (out_elapsed_ms) *out_elapsed_ms = _now_ms() - t0;
    return gpu_active ? 1 : 0;
}
