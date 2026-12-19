/*
 * pillar1_nongaussian_gkp_lattice.c
 *
 * Exact C99 Multi-Dimensional QFT Statevector Simulator over Z_q^d
 * for Non-Gaussian GKP / Modular Comb-State & Cubic/Quartic Phase
 * Lattice Decoding (C-Wall 0).
 *
 * Compares:
 *   (a) Discrete Gaussian envelope
 *   (b) Non-Gaussian GKP / Modular Comb states (spacing m in {2, 3}, peak width sigma_peak)
 *   (c) Non-Gaussian Cubic and Quartic phase states (exp(2*pi*i*alpha*v^p/q))
 *
 * Measures exact dual-lattice peak sharpness, short-vector decoding
 * probability P_short, Maassen-Uffink entropy sum H_primal + H_dual,
 * and modular aliasing error P_alias.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    double re;
    double im;
} cpx_t;

static int center_mod(int x, int q) {
    int r = x % q;
    if (r < 0) r += q;
    if (r > q / 2) r -= q;
    return r;
}

static size_t ipow(int base, int exp) {
    size_t res = 1;
    for (int i = 0; i < exp; ++i) {
        res *= (size_t)base;
    }
    return res;
}

/* Exact separable multi-dimensional QFT over Z_q^d */
static void multid_qft(const cpx_t *in, cpx_t *out, int d, int q) {
    size_t N = ipow(q, d);
    cpx_t *buf_a = (cpx_t *)malloc(N * sizeof(cpx_t));
    cpx_t *buf_b = (cpx_t *)malloc(N * sizeof(cpx_t));
    if (!buf_a || !buf_b) {
        fprintf(stderr, "Allocation failure in multid_qft\n");
        exit(1);
    }
    memcpy(buf_a, in, N * sizeof(cpx_t));

    /* Precompute 1D DFT twiddle table: W[k][x] = exp(-2*pi*i*k*x/q) / sqrt(q) */
    double inv_sqrt_q = 1.0 / sqrt((double)q);
    cpx_t *W = (cpx_t *)malloc((size_t)q * (size_t)q * sizeof(cpx_t));
    if (!W) {
        fprintf(stderr, "Allocation failure for twiddle table\n");
        exit(1);
    }
    for (int k = 0; k < q; ++k) {
        for (int x = 0; x < q; ++x) {
            double ang = -2.0 * M_PI * (double)(k * x) / (double)q;
            W[k * q + x].re = cos(ang) * inv_sqrt_q;
            W[k * q + x].im = sin(ang) * inv_sqrt_q;
        }
    }

    size_t stride = 1;
    for (int axis = 0; axis < d; ++axis) {
        size_t block = stride * (size_t)q;
        for (size_t base = 0; base < N; base += block) {
            for (size_t inner = 0; inner < stride; ++inner) {
                for (int k = 0; k < q; ++k) {
                    double sr = 0.0;
                    double si = 0.0;
                    const cpx_t *wk = &W[k * q];
                    for (int x = 0; x < q; ++x) {
                        cpx_t v = buf_a[base + (size_t)x * stride + inner];
                        sr += v.re * wk[x].re - v.im * wk[x].im;
                        si += v.re * wk[x].im + v.im * wk[x].re;
                    }
                    buf_b[base + (size_t)k * stride + inner].re = sr;
                    buf_b[base + (size_t)k * stride + inner].im = si;
                }
            }
        }
        cpx_t *tmp = buf_a;
        buf_a = buf_b;
        buf_b = tmp;
        stride = block;
    }

    memcpy(out, buf_a, N * sizeof(cpx_t));
    free(W);
    free(buf_a);
    free(buf_b);
}

static void normalize_state(cpx_t *psi, size_t N) {
    double norm2 = 0.0;
    for (size_t i = 0; i < N; ++i) {
        norm2 += psi[i].re * psi[i].re + psi[i].im * psi[i].im;
    }
    double inv_n = 1.0 / sqrt(norm2);
    for (size_t i = 0; i < N; ++i) {
        psi[i].re *= inv_n;
        psi[i].im *= inv_n;
    }
}

static void build_gaussian_state(cpx_t *psi, int d, int q, double sigma) {
    size_t N = ipow(q, d);
    double inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    for (size_t idx = 0; idx < N; ++idx) {
        size_t t = idx;
        double r2 = 0.0;
        for (int j = 0; j < d; ++j) {
            int c = center_mod((int)(t % (size_t)q), q);
            t /= (size_t)q;
            r2 += (double)(c * c);
        }
        psi[idx].re = exp(-r2 * inv_2s2);
        psi[idx].im = 0.0;
    }
    normalize_state(psi, N);
}

static void build_gkp_comb_state(cpx_t *psi, int d, int q, int m, double sigma_peak) {
    size_t N = ipow(q, d);
    double amp1d[32];
    double inv_2s2 = 1.0 / (2.0 * sigma_peak * sigma_peak);
    int half = q / 2;

    for (int x = 0; x < q; ++x) {
        double val = 0.0;
        for (int k = -half; k <= half; ++k) {
            int g = k * m;
            if (g < -half || g > half) continue;
            int gmod = ((g % q) + q) % q;
            int dist = center_mod(x - gmod, q);
            val += exp(-(double)(dist * dist) * inv_2s2);
        }
        amp1d[x] = val;
    }

    for (size_t idx = 0; idx < N; ++idx) {
        size_t t = idx;
        double prod = 1.0;
        for (int j = 0; j < d; ++j) {
            int x = (int)(t % (size_t)q);
            t /= (size_t)q;
            prod *= amp1d[x];
        }
        psi[idx].re = prod;
        psi[idx].im = 0.0;
    }
    normalize_state(psi, N);
}

static void build_poly_phase_state(cpx_t *psi, int d, int q, double sigma, int deg, double alpha) {
    size_t N = ipow(q, d);
    double inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    for (size_t idx = 0; idx < N; ++idx) {
        size_t t = idx;
        double r2 = 0.0;
        double poly = 0.0;
        for (int j = 0; j < d; ++j) {
            int c = center_mod((int)(t % (size_t)q), q);
            t /= (size_t)q;
            r2 += (double)(c * c);
            double dc = (double)c;
            if (deg == 3) {
                poly += dc * dc * dc;
            } else {
                poly += dc * dc * dc * dc;
            }
        }
        double env = exp(-r2 * inv_2s2);
        double ang = 2.0 * M_PI * alpha * poly / (double)q;
        psi[idx].re = env * cos(ang);
        psi[idx].im = env * sin(ang);
    }
    normalize_state(psi, N);
}

typedef struct {
    double h_primal;
    double h_dual;
    double h_sum;
    double mu_bound;
    double mu_excess;
    double p_origin;
    double p_short;
    double dual_peak_max;
    double dual_peak_sharpness;
    double p_dual_comb;
    double p_alias;
    double alias_ratio;
    double norm_err;
} metrics_t;

static double shannon_entropy_bits(const cpx_t *psi, size_t N) {
    double H = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double p = psi[i].re * psi[i].re + psi[i].im * psi[i].im;
        if (p > 1e-30) {
            H -= p * log2(p);
        }
    }
    return H;
}

static int is_dual_comb_site_1d(int y, int q, int m) {
    /* Dual comb centers are near round(a * q / m) mod q for a = 0..m-1 */
    for (int a = 0; a < m; ++a) {
        int center = (int)llround((double)(a * q) / (double)m) % q;
        int dist = abs(center_mod(y - center, q));
        if (dist <= 0) {
            return 1;
        }
        /* For non-divisible prime q, peak splits across floor and ceil of a*q/m */
        if (a > 0) {
            int fl = (a * q) / m;
            int cl = (a * q + m - 1) / m;
            if (y == (fl % q) || y == (cl % q)) {
                return 1;
            }
        }
    }
    return 0;
}

static metrics_t analyze_state(const cpx_t *psi, const cpx_t *hat, int d, int q, int m_for_alias) {
    metrics_t res;
    memset(&res, 0, sizeof(res));
    size_t N = ipow(q, d);

    double norm2 = 0.0;
    double max_p = 0.0;
    double p_short = 0.0;
    double p_dual_comb = 0.0;
    double p_origin_comb = 0.0;
    int short_rad = (q >= 13) ? 2 : 1;

    for (size_t idx = 0; idx < N; ++idx) {
        double p = hat[idx].re * hat[idx].re + hat[idx].im * hat[idx].im;
        norm2 += p;
        if (p > max_p) max_p = p;

        size_t t = idx;
        int in_short = 1;
        int in_comb = 1;
        int is_origin = 1;
        for (int j = 0; j < d; ++j) {
            int y = (int)(t % (size_t)q);
            t /= (size_t)q;
            int cy = abs(center_mod(y, q));
            if (cy > short_rad) in_short = 0;
            if (y != 0) is_origin = 0;
            if (m_for_alias >= 2) {
                if (!is_dual_comb_site_1d(y, q, m_for_alias)) {
                    in_comb = 0;
                }
            } else {
                in_comb = 0;
            }
        }
        if (in_short) p_short += p;
        if (in_comb) {
            p_dual_comb += p;
            if (is_origin) p_origin_comb += p;
        }
    }

    res.h_primal = shannon_entropy_bits(psi, N);
    res.h_dual = shannon_entropy_bits(hat, N);
    res.h_sum = res.h_primal + res.h_dual;
    res.mu_bound = (double)d * log2((double)q);
    res.mu_excess = res.h_sum - res.mu_bound;
    res.p_origin = hat[0].re * hat[0].re + hat[0].im * hat[0].im;
    res.p_short = p_short;
    res.dual_peak_max = max_p;
    res.dual_peak_sharpness = max_p * (double)N; /* Ratio vs uniform 1/q^d */
    res.p_dual_comb = p_dual_comb;
    if (m_for_alias >= 2) {
        res.p_alias = p_dual_comb - p_origin_comb;
        res.alias_ratio = (p_origin_comb > 1e-18) ? (p_dual_comb / p_origin_comb) : 0.0;
    } else {
        res.p_alias = 0.0;
        res.alias_ratio = 1.0;
    }
    res.norm_err = fabs(norm2 - 1.0);
    return res;
}

static void print_row_json(const char *family, int d, int q, int m, double param, const metrics_t *mt, int is_last) {
    printf("    {\"family\": \"%s\", \"d\": %d, \"q\": %d, \"m\": %d, \"param\": %.4f, "
           "\"h_primal\": %.12f, \"h_dual\": %.12f, \"h_sum\": %.12f, "
           "\"mu_bound\": %.12f, \"mu_excess\": %.12f, "
           "\"p_origin\": %.12f, \"p_short\": %.12f, "
           "\"dual_peak_max\": %.12f, \"dual_peak_sharpness\": %.12f, "
           "\"p_dual_comb\": %.12f, \"p_alias\": %.12f, \"alias_ratio\": %.12f, "
           "\"norm_err\": %.3e}%s\n",
           family, d, q, m, param,
           mt->h_primal, mt->h_dual, mt->h_sum,
           mt->mu_bound, mt->mu_excess,
           mt->p_origin, mt->p_short,
           mt->dual_peak_max, mt->dual_peak_sharpness,
           mt->p_dual_comb, mt->p_alias, mt->alias_ratio,
           mt->norm_err, is_last ? "" : ",");
}

static void run_crosscheck_dump(int d, int q, int m, double sigma_peak) {
    size_t N = ipow(q, d);
    cpx_t *psi = (cpx_t *)malloc(N * sizeof(cpx_t));
    cpx_t *hat = (cpx_t *)malloc(N * sizeof(cpx_t));
    if (!psi || !hat) exit(1);
    build_gkp_comb_state(psi, d, q, m, sigma_peak);
    multid_qft(psi, hat, d, q);
    printf("{\"d\": %d, \"q\": %d, \"m\": %d, \"sigma_peak\": %.6f, \"n_states\": %zu, \"hat\": [\n",
           d, q, m, sigma_peak, N);
    for (size_t i = 0; i < N; ++i) {
        printf("  [%.16e, %.16e]%s\n", hat[i].re, hat[i].im, (i + 1 == N) ? "" : ",");
    }
    printf("]}\n");
    free(psi);
    free(hat);
}

int main(int argc, char **argv) {
    if (argc == 5 && strcmp(argv[1], "--crosscheck") == 0) {
        int d = atoi(argv[2]);
        int q = atoi(argv[3]);
        int m = atoi(argv[4]);
        run_crosscheck_dump(d, q, m, 0.30);
        return 0;
    }

    int dims[3] = {2, 3, 4};
    int primes[3] = {7, 11, 13};
    int spacings[2] = {2, 3};
    double gkp_sigmas[2] = {0.25, 0.45};

    /* Count total rows for valid JSON comma formatting */
    /* Per (d, q): 1 Gaussian (sigma=1.5) + 4 GKP (2 spacings x 2 sigmas) + 1 Cubic + 1 Quartic = 7 rows */
    int total_rows = 3 * 3 * 7;
    int row_idx = 0;

    printf("{\n");
    printf("  \"engine\": \"pillar1_nongaussian_gkp_lattice\",\n");
    printf("  \"rows\": [\n");

    double min_mu_excess = 1e9;
    double max_norm_err = 0.0;

    for (int di = 0; di < 3; ++di) {
        int d = dims[di];
        for (int qi = 0; qi < 3; ++qi) {
            int q = primes[qi];
            size_t N = ipow(q, d);
            cpx_t *psi = (cpx_t *)malloc(N * sizeof(cpx_t));
            cpx_t *hat = (cpx_t *)malloc(N * sizeof(cpx_t));
            if (!psi || !hat) {
                fprintf(stderr, "Allocation failed for d=%d q=%d\n", d, q);
                return 1;
            }

            /* (a) Discrete Gaussian envelope */
            build_gaussian_state(psi, d, q, 1.5);
            multid_qft(psi, hat, d, q);
            metrics_t mg = analyze_state(psi, hat, d, q, 0);
            if (mg.mu_excess < min_mu_excess) min_mu_excess = mg.mu_excess;
            if (mg.norm_err > max_norm_err) max_norm_err = mg.norm_err;
            print_row_json("gaussian", d, q, 0, 1.5, &mg, (++row_idx == total_rows));

            /* (b) Non-Gaussian GKP / Modular Comb states */
            for (int mi = 0; mi < 2; ++mi) {
                int m = spacings[mi];
                for (int si = 0; si < 2; ++si) {
                    double sp = gkp_sigmas[si];
                    build_gkp_comb_state(psi, d, q, m, sp);
                    multid_qft(psi, hat, d, q);
                    metrics_t mc = analyze_state(psi, hat, d, q, m);
                    if (mc.mu_excess < min_mu_excess) min_mu_excess = mc.mu_excess;
                    if (mc.norm_err > max_norm_err) max_norm_err = mc.norm_err;
                    print_row_json("gkp_comb", d, q, m, sp, &mc, (++row_idx == total_rows));
                }
            }

            /* (c1) Non-Gaussian Cubic phase state */
            build_poly_phase_state(psi, d, q, 1.5, 3, 1.0);
            multid_qft(psi, hat, d, q);
            metrics_t m3 = analyze_state(psi, hat, d, q, 0);
            if (m3.mu_excess < min_mu_excess) min_mu_excess = m3.mu_excess;
            if (m3.norm_err > max_norm_err) max_norm_err = m3.norm_err;
            print_row_json("cubic_phase", d, q, 0, 1.0, &m3, (++row_idx == total_rows));

            /* (c2) Non-Gaussian Quartic phase state */
            build_poly_phase_state(psi, d, q, 1.5, 4, 1.0);
            multid_qft(psi, hat, d, q);
            metrics_t m4 = analyze_state(psi, hat, d, q, 0);
            if (m4.mu_excess < min_mu_excess) min_mu_excess = m4.mu_excess;
            if (m4.norm_err > max_norm_err) max_norm_err = m4.norm_err;
            print_row_json("quartic_phase", d, q, 0, 1.0, &m4, (++row_idx == total_rows));

            free(psi);
            free(hat);
        }
    }

    printf("  ],\n");
    printf("  \"min_mu_excess\": %.12f,\n", min_mu_excess);
    printf("  \"max_norm_err\": %.3e\n", max_norm_err);
    printf("}\n");
    return 0;
}
