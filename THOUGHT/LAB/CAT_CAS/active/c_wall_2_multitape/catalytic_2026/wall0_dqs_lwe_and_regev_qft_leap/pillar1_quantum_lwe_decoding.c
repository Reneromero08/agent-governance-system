/*
 * Pillar 1: Exact C99 Windowed / Non-Gaussian Multi-D QFT Quantum Lattice Decoding Engine
 * Evaluates multi-dimensional QFT over Z_q^d (d = 2..5, q in {7, 11, 13})
 * comparing four primal amplitude envelopes across noise/width ratios sigma/q in [0.05, 0.50]:
 *   0: discrete_gaussian
 *   1: box_step
 *   2: raised_cosine_hann
 *   3: chen_periodic_phase
 * Measures Parseval unitarity, dual-lattice visibility P_dual, fundamental dual-mode visibility,
 * short-dual shell probability, dual SNR, Heisenberg-Weyl product, and Maassen-Uffink
 * entropic uncertainty H(primal) + H(dual) >= d * log2(q).
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI_VAL 3.141592653589793238462643383279502884

typedef enum {
    ENV_GAUSSIAN = 0,
    ENV_BOX_STEP = 1,
    ENV_HANN = 2,
    ENV_CHEN_PHASE = 3,
    ENV_COUNT = 4
} EnvelopeType;

static const char *ENV_NAMES[ENV_COUNT] = {
    "discrete_gaussian",
    "box_step",
    "raised_cosine_hann",
    "chen_periodic_phase"
};

static int centered_mod(int x, int q) {
    int r = x % q;
    if (r < 0) r += q;
    if (r > q / 2) r -= q;
    return r;
}

static size_t ipow_sz(int base, int exp) {
    size_t r = 1;
    for (int i = 0; i < exp; ++i) r *= (size_t)base;
    return r;
}

static void build_envelope_state(
    int d, int q, double ratio, EnvelopeType env,
    const int *shift, double *re, double *im
) {
    size_t N = ipow_sz(q, d);
    double sigma = ratio * (double)q;
    double norm2 = 0.0;

    int coords[8];
    for (size_t idx = 0; idx < N; ++idx) {
        size_t tmp = idx;
        for (int j = 0; j < d; ++j) {
            coords[j] = (int)(tmp % (size_t)q);
            tmp /= (size_t)q;
        }

        double r2 = 0.0;
        double amp_re = 1.0;
        double amp_im = 0.0;
        int inside_box = 1;
        int w_box = (int)floor(sigma);
        double w_hann = 1.5 * sigma;
        if (w_hann < 1.0) w_hann = 1.0;

        for (int j = 0; j < d; ++j) {
            int r = centered_mod(coords[j] - shift[j], q);
            double rd = (double)r;
            r2 += rd * rd;

            if (env == ENV_BOX_STEP) {
                if (abs(r) > w_box) inside_box = 0;
            } else if (env == ENV_HANN) {
                if (fabs(rd) >= w_hann) {
                    amp_re = 0.0;
                } else {
                    amp_re *= 0.5 * (1.0 + cos(PI_VAL * rd / w_hann));
                }
            } else if (env == ENV_CHEN_PHASE) {
                amp_re *= (1.0 + 0.5 * cos(2.0 * PI_VAL * rd / (double)q));
            }
        }

        if (env == ENV_GAUSSIAN) {
            amp_re = exp(-PI_VAL * r2 / (sigma * sigma));
            amp_im = 0.0;
        } else if (env == ENV_BOX_STEP) {
            amp_re = inside_box ? 1.0 : 0.0;
            amp_im = 0.0;
        } else if (env == ENV_HANN) {
            amp_im = 0.0;
        } else if (env == ENV_CHEN_PHASE) {
            double g = exp(-PI_VAL * r2 / (sigma * sigma));
            double mag = g * amp_re;
            double phase = (PI_VAL / (double)q) * r2;
            amp_re = mag * cos(phase);
            amp_im = mag * sin(phase);
        }

        re[idx] = amp_re;
        im[idx] = amp_im;
        norm2 += amp_re * amp_re + amp_im * amp_im;
    }

    double inv_norm = (norm2 > 0.0) ? (1.0 / sqrt(norm2)) : 0.0;
    for (size_t idx = 0; idx < N; ++idx) {
        re[idx] *= inv_norm;
        im[idx] *= inv_norm;
    }
}

/* Exact separable radix-q d-dimensional unitary QFT */
static void multi_d_qft(int d, int q, double *re, double *im) {
    size_t N = ipow_sz(q, d);
    double inv_sqrt_q = 1.0 / sqrt((double)q);

    double *wr = (double *)malloc((size_t)(q * q) * sizeof(double));
    double *wi = (double *)malloc((size_t)(q * q) * sizeof(double));
    double *tmp_r = (double *)malloc((size_t)q * sizeof(double));
    double *tmp_i = (double *)malloc((size_t)q * sizeof(double));
    if (!wr || !wi || !tmp_r || !tmp_i) {
        fprintf(stderr, "Allocation failed in multi_d_qft\n");
        exit(1);
    }

    for (int u = 0; u < q; ++u) {
        for (int x = 0; x < q; ++x) {
            double ang = -2.0 * PI_VAL * (double)(u * x) / (double)q;
            wr[u * q + x] = cos(ang) * inv_sqrt_q;
            wi[u * q + x] = sin(ang) * inv_sqrt_q;
        }
    }

    size_t stride = 1;
    for (int dim = 0; dim < d; ++dim) {
        size_t block = stride * (size_t)q;
        for (size_t base = 0; base < N; base += block) {
            for (size_t off = 0; off < stride; ++off) {
                for (int u = 0; u < q; ++u) {
                    double sr = 0.0;
                    double si = 0.0;
                    const double *wru = &wr[u * q];
                    const double *wiu = &wi[u * q];
                    for (int x = 0; x < q; ++x) {
                        size_t pos = base + (size_t)x * stride + off;
                        double ar = re[pos];
                        double ai = im[pos];
                        sr += ar * wru[x] - ai * wiu[x];
                        si += ar * wiu[x] + ai * wru[x];
                    }
                    tmp_r[u] = sr;
                    tmp_i[u] = si;
                }
                for (int u = 0; u < q; ++u) {
                    size_t pos = base + (size_t)u * stride + off;
                    re[pos] = tmp_r[u];
                    im[pos] = tmp_i[u];
                }
            }
        }
        stride = block;
    }

    free(wr);
    free(wi);
    free(tmp_r);
    free(tmp_i);
}

typedef struct {
    double parseval_err;
    double p_zero;
    double p_dual;
    double v_fund;
    double v_gauss_theory;
    double p_short_dual;
    double dual_snr;
    double sigma_primal;
    double sigma_dual;
    double hw_product;
    double h_primal;
    double h_dual;
    double entropy_sum;
    double entropy_bound;
} QftMetrics;

static QftMetrics evaluate_case(int d, int q, double ratio, EnvelopeType env) {
    size_t N = ipow_sz(q, d);
    double *re = (double *)malloc(N * sizeof(double));
    double *im = (double *)malloc(N * sizeof(double));
    if (!re || !im) {
        fprintf(stderr, "Allocation failed for N=%zu\n", N);
        exit(1);
    }

    int shift[8];
    for (int j = 0; j < d; ++j) shift[j] = (j + 1) % q;

    build_envelope_state(d, q, ratio, env, shift, re, im);

    double var_primal = 0.0;
    double h_primal = 0.0;
    for (size_t idx = 0; idx < N; ++idx) {
        double p = re[idx] * re[idx] + im[idx] * im[idx];
        if (p > 1e-30) {
            h_primal -= p * log2(p);
        }
        size_t tmp = idx;
        double r2 = 0.0;
        for (int j = 0; j < d; ++j) {
            int c = (int)(tmp % (size_t)q);
            tmp /= (size_t)q;
            int r = centered_mod(c - shift[j], q);
            r2 += (double)(r * r);
        }
        var_primal += p * r2;
    }

    multi_d_qft(d, q, re, im);

    double sum_p = 0.0;
    double var_dual = 0.0;
    double h_dual = 0.0;
    double p_short = 0.0;
    double max_nonzero = 0.0;
    size_t fund_idx = 0;
    size_t mult = 1;
    for (int j = 0; j < d; ++j) {
        fund_idx += mult; /* u = (1, 1, ..., 1) */
        mult *= (size_t)q;
    }

    for (size_t idx = 0; idx < N; ++idx) {
        double p = re[idx] * re[idx] + im[idx] * im[idx];
        sum_p += p;
        if (p > 1e-30) {
            h_dual -= p * log2(p);
        }
        size_t tmp = idx;
        int u2 = 0;
        for (int j = 0; j < d; ++j) {
            int c = (int)(tmp % (size_t)q);
            tmp /= (size_t)q;
            int u = centered_mod(c, q);
            u2 += u * u;
        }
        var_dual += p * (double)u2;
        if (idx != 0) {
            if (p > max_nonzero) max_nonzero = p;
            if (u2 <= d) p_short += p;
        }
    }

    double p_zero = re[0] * re[0] + im[0] * im[0];
    double p_fund = re[fund_idx] * re[fund_idx] + im[fund_idx] * im[fund_idx];
    double p_dual = sum_p - p_zero;
    double mean_nonzero = (N > 1) ? (p_dual / (double)(N - 1)) : 0.0;

    QftMetrics m;
    m.parseval_err = fabs(sum_p - 1.0);
    m.p_zero = p_zero;
    m.p_dual = p_dual;
    m.v_fund = (p_zero > 1e-30) ? (p_fund / p_zero) : 0.0;
    m.v_gauss_theory = exp(-2.0 * PI_VAL * (double)d * ratio * ratio);
    m.p_short_dual = p_short;
    m.dual_snr = (mean_nonzero > 1e-30) ? (max_nonzero / mean_nonzero) : 0.0;
    m.sigma_primal = sqrt(var_primal / (double)d);
    m.sigma_dual = sqrt(var_dual / (double)d);
    m.hw_product = (m.sigma_primal * m.sigma_dual) / (double)q;
    m.h_primal = h_primal;
    m.h_dual = h_dual;
    m.entropy_sum = h_primal + h_dual;
    m.entropy_bound = (double)d * log2((double)q);

    free(re);
    free(im);
    return m;
}

static void dump_small_reference(int d, int q, double ratio, EnvelopeType env) {
    size_t N = ipow_sz(q, d);
    double *re = (double *)malloc(N * sizeof(double));
    double *im = (double *)malloc(N * sizeof(double));
    if (!re || !im) exit(1);

    int shift[8];
    for (int j = 0; j < d; ++j) shift[j] = (j + 1) % q;

    build_envelope_state(d, q, ratio, env, shift, re, im);
    printf("{\"d\": %d, \"q\": %d, \"ratio\": %.6f, \"envelope\": \"%s\", \"shift\": [",
           d, q, ratio, ENV_NAMES[env]);
    for (int j = 0; j < d; ++j) {
        printf("%d%s", shift[j], (j + 1 < d) ? ", " : "");
    }
    printf("], \"primal\": [");
    for (size_t i = 0; i < N; ++i) {
        printf("[%.15e, %.15e]%s", re[i], im[i], (i + 1 < N) ? ", " : "");
    }
    multi_d_qft(d, q, re, im);
    printf("], \"dual\": [");
    for (size_t i = 0; i < N; ++i) {
        printf("[%.15e, %.15e]%s", re[i], im[i], (i + 1 < N) ? ", " : "");
    }
    printf("]}\n");

    free(re);
    free(im);
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--dump-small") == 0) {
        /* Emit two small exact statevectors for Python cmath naive DFT cross-check */
        printf("[\n");
        dump_small_reference(2, 7, 0.20, ENV_GAUSSIAN);
        printf(",\n");
        dump_small_reference(2, 7, 0.25, ENV_CHEN_PHASE);
        printf(",\n");
        dump_small_reference(3, 7, 0.20, ENV_HANN);
        printf("]\n");
        return 0;
    }

    const int qs[3] = {7, 11, 13};
    const double ratios[8] = {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50};

    double max_parseval_err = 0.0;
    double min_entropy_margin = 1e9;
    int total_cases = 0;
    int any_envelope_beats_entropy_bound = 0;

    printf("{\n");
    printf("  \"pillar\": \"pillar1_quantum_lwe_decoding\",\n");
    printf("  \"records\": [\n");

    int first = 1;
    for (int qi = 0; qi < 3; ++qi) {
        int q = qs[qi];
        for (int d = 2; d <= 5; ++d) {
            /* Full sweep on d=2..4; for d=5 run key ratios to stay fast and compact */
            for (int ri = 0; ri < 8; ++ri) {
                if (d == 5 && (ri == 1 || ri == 3 || ri == 5)) continue;
                double ratio = ratios[ri];
                for (int e = 0; e < ENV_COUNT; ++e) {
                    QftMetrics m = evaluate_case(d, q, ratio, (EnvelopeType)e);
                    if (m.parseval_err > max_parseval_err) max_parseval_err = m.parseval_err;
                    double margin = m.entropy_sum - m.entropy_bound;
                    if (margin < min_entropy_margin) min_entropy_margin = margin;
                    if (margin < -1e-9) any_envelope_beats_entropy_bound = 1;
                    total_cases++;

                    if (!first) printf(",\n");
                    first = 0;
                    printf(
                        "    {\"d\": %d, \"q\": %d, \"ratio\": %.2f, \"envelope\": \"%s\", "
                        "\"parseval_err\": %.3e, \"p_dual\": %.10f, \"v_fund\": %.10e, "
                        "\"v_gauss_theory\": %.10e, \"p_short_dual\": %.10f, \"dual_snr\": %.6f, "
                        "\"sigma_primal\": %.6f, \"sigma_dual\": %.6f, \"hw_product\": %.6f, "
                        "\"entropy_sum\": %.8f, \"entropy_bound\": %.8f, \"entropy_margin\": %.8f}",
                        d, q, ratio, ENV_NAMES[e],
                        m.parseval_err, m.p_dual, m.v_fund,
                        m.v_gauss_theory, m.p_short_dual, m.dual_snr,
                        m.sigma_primal, m.sigma_dual, m.hw_product,
                        m.entropy_sum, m.entropy_bound, margin
                    );
                }
            }
        }
    }

    printf("\n  ],\n");
    printf("  \"summary\": {\n");
    printf("    \"total_cases\": %d,\n", total_cases);
    printf("    \"max_parseval_err\": %.3e,\n", max_parseval_err);
    printf("    \"min_entropy_margin\": %.10f,\n", min_entropy_margin);
    printf("    \"entropic_uncertainty_law_violated\": %s\n",
           any_envelope_beats_entropy_bound ? "true" : "false");
    printf("  }\n");
    printf("}\n");
    return 0;
}
