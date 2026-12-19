/*
 * Pillar 2: Exact C99 Non-Separable Entangled Multi-D QFT &
 * Symplectic Uncertainty Conservation Engine.
 *
 * Prepares genuinely entangled multi-D superpositions over Z_q^d (d in {2,3,4},
 * q in {5,7,11}) with non-diagonal covariance Sigma (correlation rho in [0, 0.90])
 * and coupled quadratic phase M, computes exact multi-D QFT, directional dual-lattice
 * visibility along squeezed vs anti-squeezed eigen-axes, bipartite entanglement,
 * symplectic determinant uncertainty, and Maassen-Uffink entropic uncertainty.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int mod_pos(int a, int q) {
    int r = a % q;
    return (r < 0) ? (r + q) : r;
}

static int centered_mod(int a, int q) {
    int r = mod_pos(a, q);
    if (r > q / 2) {
        r -= q;
    }
    return r;
}

static void decode_vec(size_t idx, int *v, int d, int q) {
    int i;
    for (i = d - 1; i >= 0; --i) {
        v[i] = (int)(idx % (size_t)q);
        idx /= (size_t)q;
    }
}

/* Exact separable-axis multi-D QFT over Z_q^d. */
static void qft_nd(const double *in_re, const double *in_im,
                   double *out_re, double *out_im, int d, int q) {
    size_t total = 1;
    int i;
    for (i = 0; i < d; ++i) {
        total *= (size_t)q;
    }

    double *cur_re = (double *)malloc(total * sizeof(double));
    double *cur_im = (double *)malloc(total * sizeof(double));
    double *nxt_re = (double *)malloc(total * sizeof(double));
    double *nxt_im = (double *)malloc(total * sizeof(double));
    double *cos_tbl = (double *)malloc((size_t)(q * q) * sizeof(double));
    double *sin_tbl = (double *)malloc((size_t)(q * q) * sizeof(double));
    if (!cur_re || !cur_im || !nxt_re || !nxt_im || !cos_tbl || !sin_tbl) {
        fprintf(stderr, "Allocation failed in qft_nd\n");
        exit(1);
    }

    memcpy(cur_re, in_re, total * sizeof(double));
    memcpy(cur_im, in_im, total * sizeof(double));

    double inv_sqrt_q = 1.0 / sqrt((double)q);
    int a, b;
    for (a = 0; a < q; ++a) {
        for (b = 0; b < q; ++b) {
            double ang = 2.0 * M_PI * (double)((a * b) % q) / (double)q;
            cos_tbl[a * q + b] = cos(ang) * inv_sqrt_q;
            sin_tbl[a * q + b] = sin(ang) * inv_sqrt_q;
        }
    }

    size_t stride = 1;
    for (i = d - 1; i >= 0; --i) {
        size_t block = stride * (size_t)q;
        size_t outer;
        for (outer = 0; outer < total; outer += block) {
            size_t inner;
            for (inner = 0; inner < stride; ++inner) {
                int u;
                for (u = 0; u < q; ++u) {
                    double sr = 0.0;
                    double si = 0.0;
                    int v;
                    for (v = 0; v < q; ++v) {
                        size_t pos = outer + (size_t)v * stride + inner;
                        double xr = cur_re[pos];
                        double xi = cur_im[pos];
                        double cr = cos_tbl[u * q + v];
                        double ci = sin_tbl[u * q + v];
                        sr += xr * cr - xi * ci;
                        si += xr * ci + xi * cr;
                    }
                    nxt_re[outer + (size_t)u * stride + inner] = sr;
                    nxt_im[outer + (size_t)u * stride + inner] = si;
                }
            }
        }
        double *tr = cur_re; cur_re = nxt_re; nxt_re = tr;
        double *ti = cur_im; cur_im = nxt_im; nxt_im = ti;
        stride = block;
    }

    memcpy(out_re, cur_re, total * sizeof(double));
    memcpy(out_im, cur_im, total * sizeof(double));

    free(cur_re);
    free(cur_im);
    free(nxt_re);
    free(nxt_im);
    free(cos_tbl);
    free(sin_tbl);
}

/* Build non-separable entangled state over Z_q^d:
 * psi(v) proportional to exp(-pi * dv^T Sigma^{-1} dv) * exp(2*pi*i * (v^T M v) / q),
 * where dv = centered_mod(v - s, q), Sigma_{ii} = sigma0^2, Sigma_{ij} = rho * sigma0^2. */
static void prepare_entangled_state(int d, int q, const int *s, double sigma0,
                                    double rho, int use_quad_phase,
                                    double *re, double *im) {
    size_t total = 1;
    int i, j;
    for (i = 0; i < d; ++i) {
        total *= (size_t)q;
    }

    /* Exact analytical inverse of determinant-preserving symplectic covariance Sigma(rho):
     * Sigma(rho) = c(rho) * sigma0^2 * ((1-rho)I + rho*11^T), det(Sigma(rho)) = sigma0^(2d). */
    double det_corr = pow(1.0 - rho, (double)(d - 1)) * (1.0 + (double)(d - 1) * rho);
    double c_symp = pow(det_corr, -1.0 / (double)d);
    double denom = (c_symp * sigma0 * sigma0) * (1.0 - rho) * (1.0 + (double)(d - 1) * rho);
    double inv_diag = (1.0 + (double)(d - 2) * rho) / denom;
    double inv_off = -rho / denom;

    int v[4] = {0, 0, 0, 0};
    double norm2 = 0.0;
    size_t idx;
    for (idx = 0; idx < total; ++idx) {
        decode_vec(idx, v, d, q);
        double dv[4];
        for (i = 0; i < d; ++i) {
            dv[i] = (double)centered_mod(v[i] - s[i], q);
        }
        double qform = 0.0;
        for (i = 0; i < d; ++i) {
            qform += inv_diag * dv[i] * dv[i];
            for (j = i + 1; j < d; ++j) {
                qform += 2.0 * inv_off * dv[i] * dv[j];
            }
        }
        double amp = exp(-M_PI * qform);
        int quad_int = 0;
        if (use_quad_phase) {
            /* Coupled symmetric quadratic phase M_{ij} = 1 for |i - j| == 1. */
            for (i = 0; i < d - 1; ++i) {
                quad_int += 2 * v[i] * v[i + 1];
            }
        }
        double ang = 2.0 * M_PI * (double)mod_pos(quad_int, q) / (double)q;
        re[idx] = amp * cos(ang);
        im[idx] = amp * sin(ang);
        norm2 += amp * amp;
    }

    double inv_norm = 1.0 / sqrt(norm2);
    for (idx = 0; idx < total; ++idx) {
        re[idx] *= inv_norm;
        im[idx] *= inv_norm;
    }
}

/* Determinant of a small d x d real matrix (d <= 4) via Gaussian elimination. */
static double mat_det(const double mat[4][4], int d) {
    double a[4][4];
    int i, j, k;
    for (i = 0; i < d; ++i) {
        for (j = 0; j < d; ++j) {
            a[i][j] = mat[i][j];
        }
    }
    double det = 1.0;
    for (i = 0; i < d; ++i) {
        int piv = i;
        for (j = i + 1; j < d; ++j) {
            if (fabs(a[j][i]) > fabs(a[piv][i])) {
                piv = j;
            }
        }
        if (fabs(a[piv][i]) < 1e-18) {
            return 0.0;
        }
        if (piv != i) {
            for (k = i; k < d; ++k) {
                double tmp = a[i][k];
                a[i][k] = a[piv][k];
                a[piv][k] = tmp;
            }
            det = -det;
        }
        det *= a[i][i];
        for (j = i + 1; j < d; ++j) {
            double f = a[j][i] / a[i][i];
            for (k = i + 1; k < d; ++k) {
                a[j][k] -= f * a[i][k];
            }
        }
    }
    return det;
}

/* Bipartite linear entanglement entropy S_L = 1 - Tr(rho_A^2) for partition {0} | {1..d-1}. */
static double bipartite_linear_entropy(const double *re, const double *im, int d, int q) {
    size_t rest = 1;
    int i;
    for (i = 1; i < d; ++i) {
        rest *= (size_t)q;
    }
    double purity = 0.0;
    int a, b;
    for (a = 0; a < q; ++a) {
        for (b = 0; b < q; ++b) {
            double sr = 0.0;
            double si = 0.0;
            size_t r;
            for (r = 0; r < rest; ++r) {
                size_t ia = (size_t)a * rest + r;
                size_t ib = (size_t)b * rest + r;
                /* rho_A[a,b] = sum_r psi[a,r] * conj(psi[b,r]) */
                sr += re[ia] * re[ib] + im[ia] * im[ib];
                si += im[ia] * re[ib] - re[ia] * im[ib];
            }
            purity += sr * sr + si * si;
        }
    }
    double lin_ent = 1.0 - purity;
    return (lin_ent < 0.0 && lin_ent > -1e-14) ? 0.0 : lin_ent;
}

typedef struct {
    double h_primal;
    double h_dual;
    double h_sum;
    double mu_bound;
    double mu_margin;
    double det_primal_v;
    double det_dual_k;
    double det_dual_xi;
    double det_product_angular;
    double sqrt_det_product_cycle;
    double symp_bound_4pi_d;
    double symp_bound_quarter_d;
    double vis_dual_squeezed_axis;
    double vis_dual_antisqueezed_axis;
    double dual_var_squeezed_axis;
    double dual_var_antisqueezed_axis;
    double bipartite_linear_entropy;
} SymplecticMetrics;

static void analyze_state(int d, int q, const int *s, double sigma0,
                          double rho, int use_quad_phase, SymplecticMetrics *out) {
    size_t total = 1;
    int i, j;
    for (i = 0; i < d; ++i) {
        total *= (size_t)q;
    }

    double *re = (double *)malloc(total * sizeof(double));
    double *im = (double *)malloc(total * sizeof(double));
    double *qre = (double *)malloc(total * sizeof(double));
    double *qim = (double *)malloc(total * sizeof(double));
    if (!re || !im || !qre || !qim) {
        fprintf(stderr, "Allocation failed in analyze_state\n");
        exit(1);
    }

    prepare_entangled_state(d, q, s, sigma0, rho, use_quad_phase, re, im);
    qft_nd(re, im, qre, qim, d, q);

    out->bipartite_linear_entropy = bipartite_linear_entropy(re, im, d, q);

    double hp = 0.0, hd = 0.0;
    double mean_v[4] = {0.0, 0.0, 0.0, 0.0};
    double mean_u[4] = {0.0, 0.0, 0.0, 0.0};
    int v[4] = {0, 0, 0, 0};
    size_t idx;

    /* Circular directional visibility accumulators along w+ = (1,1,...,1) and w- = (1,-1,0,...). */
    double vp_re = 0.0, vp_im = 0.0;
    double vm_re = 0.0, vm_im = 0.0;

    for (idx = 0; idx < total; ++idx) {
        double pp = re[idx] * re[idx] + im[idx] * im[idx];
        double pd = qre[idx] * qre[idx] + qim[idx] * qim[idx];
        if (pp > 1e-300) {
            hp -= pp * log2(pp);
        }
        if (pd > 1e-300) {
            hd -= pd * log2(pd);
        }
        decode_vec(idx, v, d, q);
        for (i = 0; i < d; ++i) {
            mean_v[i] += pp * (double)centered_mod(v[i] - s[i], q);
            mean_u[i] += pd * (double)centered_mod(v[i], q);
        }
        int dot_p = 0;
        for (i = 0; i < d; ++i) {
            dot_p += v[i];
        }
        int dot_m = v[0] - v[1];
        double ang_p = 2.0 * M_PI * (double)mod_pos(dot_p, q) / (double)q;
        double ang_m = 2.0 * M_PI * (double)mod_pos(dot_m, q) / (double)q;
        vp_re += pd * cos(ang_p);
        vp_im += pd * sin(ang_p);
        vm_re += pd * cos(ang_m);
        vm_im += pd * sin(ang_m);
    }

    out->vis_dual_squeezed_axis = sqrt(vp_re * vp_re + vp_im * vp_im);
    out->vis_dual_antisqueezed_axis = sqrt(vm_re * vm_re + vm_im * vm_im);

    double cov_p[4][4];
    double cov_dk[4][4];
    double cov_dxi[4][4];
    memset(cov_p, 0, sizeof(cov_p));
    memset(cov_dk, 0, sizeof(cov_dk));
    memset(cov_dxi, 0, sizeof(cov_dxi));

    double var_e_plus = 0.0;
    double var_e_minus = 0.0;
    double inv_sqrt_d = 1.0 / sqrt((double)d);
    double inv_sqrt_2 = 1.0 / sqrt(2.0);

    for (idx = 0; idx < total; ++idx) {
        double pp = re[idx] * re[idx] + im[idx] * im[idx];
        double pd = qre[idx] * qre[idx] + qim[idx] * qim[idx];
        decode_vec(idx, v, d, q);
        double dv[4] = {0.0, 0.0, 0.0, 0.0};
        double du[4] = {0.0, 0.0, 0.0, 0.0};
        double proj_p = 0.0;
        for (i = 0; i < d; ++i) {
            dv[i] = (double)centered_mod(v[i] - s[i], q) - mean_v[i];
            du[i] = (double)centered_mod(v[i], q) - mean_u[i];
            proj_p += du[i];
        }
        proj_p *= inv_sqrt_d;
        double proj_m = (du[0] - du[1]) * inv_sqrt_2;
        var_e_plus += pd * proj_p * proj_p;
        var_e_minus += pd * proj_m * proj_m;

        double scale_k = 2.0 * M_PI / (double)q;
        double scale_xi = 1.0 / (double)q;
        for (i = 0; i < d; ++i) {
            for (j = 0; j < d; ++j) {
                cov_p[i][j] += pp * dv[i] * dv[j];
                cov_dk[i][j] += pd * (du[i] * scale_k) * (du[j] * scale_k);
                cov_dxi[i][j] += pd * (du[i] * scale_xi) * (du[j] * scale_xi);
            }
        }
    }

    out->h_primal = hp;
    out->h_dual = hd;
    out->h_sum = hp + hd;
    out->mu_bound = (double)d * log2((double)q);
    out->mu_margin = out->h_sum - out->mu_bound;
    out->det_primal_v = mat_det(cov_p, d);
    out->det_dual_k = mat_det(cov_dk, d);
    out->det_dual_xi = mat_det(cov_dxi, d);
    out->det_product_angular = out->det_primal_v * out->det_dual_k;
    out->sqrt_det_product_cycle = sqrt(out->det_primal_v * out->det_dual_xi);
    out->symp_bound_4pi_d = pow(1.0 / (4.0 * M_PI), (double)d);
    out->symp_bound_quarter_d = pow(0.25, (double)d);
    out->dual_var_squeezed_axis = var_e_plus;
    out->dual_var_antisqueezed_axis = var_e_minus;

    free(re);
    free(im);
    free(qre);
    free(qim);
}

int main(int argc, char **argv) {
    /* Optional dump mode for Python cmath verification: --dump-qft <d> <q> <rho> <quad_flag> */
    if (argc == 6 && strcmp(argv[1], "--dump-qft") == 0) {
        int d = atoi(argv[2]);
        int q = atoi(argv[3]);
        double rho = atof(argv[4]);
        int qflag = atoi(argv[5]);
        int s[4] = {1, 2, 1, 2};
        size_t total = 1;
        int i;
        for (i = 0; i < d; ++i) {
            total *= (size_t)q;
        }
        double *re = (double *)malloc(total * sizeof(double));
        double *im = (double *)malloc(total * sizeof(double));
        double *qre = (double *)malloc(total * sizeof(double));
        double *qim = (double *)malloc(total * sizeof(double));
        prepare_entangled_state(d, q, s, 1.8, rho, qflag, re, im);
        qft_nd(re, im, qre, qim, d, q);
        size_t idx;
        for (idx = 0; idx < total; ++idx) {
            printf("%.17g %.17g\n", qre[idx], qim[idx]);
        }
        free(re);
        free(im);
        free(qre);
        free(qim);
        return 0;
    }

    int dims[3] = {2, 3, 4};
    int mods[3] = {5, 7, 11};
    double rhos[5] = {0.0, 0.30, 0.60, 0.80, 0.90};
    int s[4] = {1, 2, 1, 2};

    printf("{\n");
    printf("  \"pillar\": \"pillar2_nonseparable_lattice_qft\",\n");
    printf("  \"sweeps\": [\n");

    int first = 1;
    int di, qi, ri, mf;
    for (di = 0; di < 3; ++di) {
        int d = dims[di];
        for (qi = 0; qi < 3; ++qi) {
            int q = mods[qi];
            double sigma0 = sqrt((double)q) * 1.15;
            for (mf = 0; mf <= 1; ++mf) {
                for (ri = 0; ri < 5; ++ri) {
                    double rho = rhos[ri];
                    /* For M != 0, sweep representative rho in {0.0, 0.60, 0.90} to keep JSON compact. */
                    if (mf == 1 && (ri == 1 || ri == 3)) {
                        continue;
                    }
                    SymplecticMetrics m;
                    analyze_state(d, q, s, sigma0, rho, mf, &m);
                    if (!first) {
                        printf(",\n");
                    }
                    first = 0;
                    printf("    {\n");
                    printf("      \"d\": %d,\n", d);
                    printf("      \"q\": %d,\n", q);
                    printf("      \"sigma0\": %.4f,\n", sigma0);
                    printf("      \"rho\": %.2f,\n", rho);
                    printf("      \"coupled_quad_phase\": %s,\n", mf ? "true" : "false");
                    printf("      \"bipartite_linear_entropy\": %.12f,\n", m.bipartite_linear_entropy);
                    printf("      \"vis_dual_squeezed_axis\": %.12f,\n", m.vis_dual_squeezed_axis);
                    printf("      \"vis_dual_antisqueezed_axis\": %.12f,\n", m.vis_dual_antisqueezed_axis);
                    printf("      \"dual_var_squeezed_axis\": %.12f,\n", m.dual_var_squeezed_axis);
                    printf("      \"dual_var_antisqueezed_axis\": %.12f,\n", m.dual_var_antisqueezed_axis);
                    printf("      \"h_primal\": %.12f,\n", m.h_primal);
                    printf("      \"h_dual\": %.12f,\n", m.h_dual);
                    printf("      \"h_sum\": %.12f,\n", m.h_sum);
                    printf("      \"maassen_uffink_bound\": %.12f,\n", m.mu_bound);
                    printf("      \"maassen_uffink_margin\": %.12f,\n", m.mu_margin);
                    printf("      \"det_primal_v\": %.12e,\n", m.det_primal_v);
                    printf("      \"det_dual_k\": %.12e,\n", m.det_dual_k);
                    printf("      \"det_product_angular\": %.12e,\n", m.det_product_angular);
                    printf("      \"sqrt_det_product_cycle\": %.12e,\n", m.sqrt_det_product_cycle);
                    printf("      \"symp_bound_4pi_d\": %.12e,\n", m.symp_bound_4pi_d);
                    printf("      \"symp_bound_quarter_d\": %.12e\n", m.symp_bound_quarter_d);
                    printf("    }");
                }
            }
        }
    }
    printf("\n  ]\n");
    printf("}\n");
    return 0;
}
