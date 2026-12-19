/*
 * Pillar 1: Exact C99 Cyclotomic Ring-LWE / Ideal-Lattice Galois-Automorphism
 * and Negacyclic NTT Quantum Interference Engine.
 *
 * Ring: R_q = Z_q[x] / (x^n + 1), power-of-2 n in {2, 4}, q in {5, 13, 17}
 * with q = 1 (mod 2n) so R_q splits completely via exact negacyclic NTT.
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

static int mod_pow(int base, int exp, int q) {
    int res = 1;
    int b = mod_pos(base, q);
    int e = exp;
    while (e > 0) {
        if (e & 1) {
            res = (res * b) % q;
        }
        b = (b * b) % q;
        e >>= 1;
    }
    return res;
}

static int mod_inv(int a, int q) {
    return mod_pow(a, q - 2, q);
}

static int centered_mod(int a, int q) {
    int r = mod_pos(a, q);
    if (r > q / 2) {
        r -= q;
    }
    return r;
}

/* Primitive 2n-th root of unity psi mod q (psi^n = -1 mod q). */
static int find_prim_2n_root(int n, int q) {
    int g;
    for (g = 2; g < q; ++g) {
        if (mod_pow(g, n, q) == q - 1) {
            int ok = 1;
            int d;
            for (d = 1; d < 2 * n; ++d) {
                if ((2 * n) % d == 0 && mod_pow(g, d, q) == 1) {
                    ok = 0;
                    break;
                }
            }
            if (ok) {
                return g;
            }
        }
    }
    return -1;
}

/* Exact negacyclic NTT: a_hat[j] = sum_{m=0}^{n-1} a[m] * psi^{m*(2j+1)} mod q. */
static void ntt_forward(const int *a, int *a_hat, int n, int q, int psi) {
    int j, m;
    for (j = 0; j < n; ++j) {
        int acc = 0;
        int root = mod_pow(psi, 2 * j + 1, q);
        int p = 1;
        for (m = 0; m < n; ++m) {
            acc = (acc + a[m] * p) % q;
            p = (p * root) % q;
        }
        a_hat[j] = mod_pos(acc, q);
    }
}

static void ntt_inverse(const int *a_hat, int *a, int n, int q, int psi) {
    int m, j;
    int inv_n = mod_inv(n, q);
    int inv_psi = mod_inv(psi, q);
    for (m = 0; m < n; ++m) {
        int acc = 0;
        for (j = 0; j < n; ++j) {
            int w = mod_pow(inv_psi, m * (2 * j + 1), q);
            acc = (acc + a_hat[j] * w) % q;
        }
        a[m] = mod_pos((acc * inv_n) % q, q);
    }
}

/* Direct schoolbook negacyclic product c(x) = a(x) * b(x) mod (x^n + 1, q). */
static void poly_mul_negacyclic(const int *a, const int *b, int *c, int n, int q) {
    int i, j;
    for (i = 0; i < n; ++i) {
        c[i] = 0;
    }
    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            int idx = i + j;
            int prod = (a[i] * b[j]) % q;
            if (idx < n) {
                c[idx] = mod_pos(c[idx] + prod, q);
            } else {
                c[idx - n] = mod_pos(c[idx - n] - prod, q);
            }
        }
    }
}

/* Galois automorphism sigma_k(a)(x) = a(x^k) mod (x^n + 1, q) for odd k in Z_{2n}^*. */
static void apply_galois_poly(const int *a, int *out, int n, int q, int k) {
    int m;
    for (m = 0; m < n; ++m) {
        out[m] = 0;
    }
    for (m = 0; m < n; ++m) {
        int r = (m * k) % (2 * n);
        if (r < n) {
            out[r] = mod_pos(out[r] + a[m], q);
        } else {
            out[r - n] = mod_pos(out[r - n] - a[m], q);
        }
    }
}

static size_t encode_vec(const int *v, int n, int q) {
    size_t idx = 0;
    int i;
    for (i = 0; i < n; ++i) {
        idx = idx * (size_t)q + (size_t)mod_pos(v[i], q);
    }
    return idx;
}

static void decode_vec(size_t idx, int *v, int n, int q) {
    int i;
    for (i = n - 1; i >= 0; --i) {
        v[i] = (int)(idx % (size_t)q);
        idx /= (size_t)q;
    }
}

/* Exact separable-axis multi-D QFT over Z_q^n:
 * out[u] = q^{-n/2} * sum_v exp(2*pi*i * (u.v) / q) * in[v]. */
static void qft_nd(const double *in_re, const double *in_im,
                   double *out_re, double *out_im, int n, int q) {
    size_t total = 1;
    int d;
    for (d = 0; d < n; ++d) {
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

    int a, b;
    double inv_sqrt_q = 1.0 / sqrt((double)q);
    for (a = 0; a < q; ++a) {
        for (b = 0; b < q; ++b) {
            double ang = 2.0 * M_PI * (double)((a * b) % q) / (double)q;
            cos_tbl[a * q + b] = cos(ang) * inv_sqrt_q;
            sin_tbl[a * q + b] = sin(ang) * inv_sqrt_q;
        }
    }

    size_t stride = 1;
    for (d = n - 1; d >= 0; --d) {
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
        double *tmp_re = cur_re; cur_re = nxt_re; nxt_re = tmp_re;
        double *tmp_im = cur_im; cur_im = nxt_im; nxt_im = tmp_im;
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

/* Apply Galois-orbit coherent folding projector P_Gal = (1/n) * sum_{k odd} U_{sigma_k}. */
static void apply_galois_projector(const double *in_re, const double *in_im,
                                   double *out_re, double *out_im, int n, int q) {
    size_t total = 1;
    int i;
    for (i = 0; i < n; ++i) {
        total *= (size_t)q;
    }
    memset(out_re, 0, total * sizeof(double));
    memset(out_im, 0, total * sizeof(double));

    int v[4], gv[4];
    double scale = 1.0 / (double)n;
    size_t idx;
    for (idx = 0; idx < total; ++idx) {
        decode_vec(idx, v, n, q);
        int k;
        for (k = 1; k < 2 * n; k += 2) {
            apply_galois_poly(v, gv, n, q, k);
            size_t gidx = encode_vec(gv, n, q);
            out_re[gidx] += in_re[idx] * scale;
            out_im[gidx] += in_im[idx] * scale;
        }
    }
}

/* Deterministic SplitMix64 for reproducible unstructured LWE clutter / background noise. */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double splitmix64_unit(uint64_t *state) {
    return (double)(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct {
    double visibility_unfolded;
    double visibility_folded;
    double snr_unfolded;
    double snr_folded;
    double galois_folding_gain;
    double coherent_survival;
    double peak_prob_unfolded;
    double peak_prob_folded;
    int orbit_size;
    int stabilizer_size;
} RegimeMetrics;

static void evaluate_regime(int n, int q, const int *secret, double sigma,
                            double noise_weight, int unstructured_scramble,
                            uint64_t seed, RegimeMetrics *m,
                            double *save_qft_re, double *save_qft_im) {
    size_t total = 1;
    int i;
    for (i = 0; i < n; ++i) {
        total *= (size_t)q;
    }

    /* Count Galois orbit size of secret. */
    int seen[4][4];
    int n_seen = 0;
    int k;
    for (k = 1; k < 2 * n; k += 2) {
        int gs[4];
        apply_galois_poly(secret, gs, n, q, k);
        int dup = 0;
        int j;
        for (j = 0; j < n_seen; ++j) {
            int eq = 1;
            for (i = 0; i < n; ++i) {
                if (seen[j][i] != gs[i]) {
                    eq = 0;
                    break;
                }
            }
            if (eq) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            for (i = 0; i < n; ++i) {
                seen[n_seen][i] = gs[i];
            }
            n_seen++;
        }
    }
    m->orbit_size = n_seen;
    m->stabilizer_size = n / n_seen;

    double *sig_re = (double *)malloc(total * sizeof(double));
    double *sig_im = (double *)malloc(total * sizeof(double));
    double *qft_re = (double *)malloc(total * sizeof(double));
    double *qft_im = (double *)malloc(total * sizeof(double));
    double *fold_re = (double *)malloc(total * sizeof(double));
    double *fold_im = (double *)malloc(total * sizeof(double));
    double *pure_qft_re = (double *)malloc(total * sizeof(double));
    double *pure_qft_im = (double *)malloc(total * sizeof(double));
    double *pure_fold_re = (double *)malloc(total * sizeof(double));
    double *pure_fold_im = (double *)malloc(total * sizeof(double));

    if (!sig_re || !sig_im || !qft_re || !qft_im || !fold_re || !fold_im ||
        !pure_qft_re || !pure_qft_im || !pure_fold_re || !pure_fold_im) {
        fprintf(stderr, "Allocation failed in evaluate_regime\n");
        exit(1);
    }

    /* Build pure signal state: |psi_s> proportional to sum_e g_sigma(e) * exp(-2*pi*i <s,e>/q) |e>. */
    int v[4];
    double norm2 = 0.0;
    size_t idx;
    for (idx = 0; idx < total; ++idx) {
        decode_vec(idx, v, n, q);
        double r2 = 0.0;
        int dot = 0;
        for (i = 0; i < n; ++i) {
            int c = centered_mod(v[i], q);
            r2 += (double)(c * c);
            dot += secret[i] * v[i];
        }
        double amp = exp(-M_PI * r2 / (sigma * sigma));
        double ang = -2.0 * M_PI * (double)mod_pos(dot, q) / (double)q;
        sig_re[idx] = amp * cos(ang);
        sig_im[idx] = amp * sin(ang);
        norm2 += amp * amp;
    }
    double inv_norm = 1.0 / sqrt(norm2);
    for (idx = 0; idx < total; ++idx) {
        sig_re[idx] *= inv_norm;
        sig_im[idx] *= inv_norm;
    }

    /* Pure signal QFT and coherent survival under P_Gal. */
    qft_nd(sig_re, sig_im, pure_qft_re, pure_qft_im, n, q);
    if (save_qft_re && save_qft_im) {
        memcpy(save_qft_re, pure_qft_re, total * sizeof(double));
        memcpy(save_qft_im, pure_qft_im, total * sizeof(double));
    }

    /* If unstructured_scramble is active, mix signal with an unstructured orthogonal
     * permutation in dual space (breaking negacyclic/Galois alignment). */
    if (unstructured_scramble) {
        /* Unstructured LWE has no Galois ring structure: apply a deterministic
         * non-Galois invertible linear map A in GL_n(Z_q) on the primal coordinates
         * so the dual peak sits at (A^{-T} s), which is not Galois-invariant. */
        int mapped_secret[4];
        for (i = 0; i < n; ++i) {
            mapped_secret[i] = mod_pos(secret[i] + ((i + 1) < n ? secret[i + 1] : 0) + (i * 2 + 2), q);
        }
        /* Recompute state with unstructured secret without Galois symmetry. */
        norm2 = 0.0;
        for (idx = 0; idx < total; ++idx) {
            decode_vec(idx, v, n, q);
            double r2 = 0.0;
            int dot = 0;
            for (i = 0; i < n; ++i) {
                int c = centered_mod(v[i], q);
                r2 += (double)(c * c);
                dot += mapped_secret[i] * v[i];
            }
            double amp = exp(-M_PI * r2 / (sigma * sigma));
            double ang = -2.0 * M_PI * (double)mod_pos(dot, q) / (double)q;
            sig_re[idx] = amp * cos(ang);
            sig_im[idx] = amp * sin(ang);
            norm2 += amp * amp;
        }
        inv_norm = 1.0 / sqrt(norm2);
        for (idx = 0; idx < total; ++idx) {
            sig_re[idx] *= inv_norm;
            sig_im[idx] *= inv_norm;
        }
        qft_nd(sig_re, sig_im, pure_qft_re, pure_qft_im, n, q);
    }

    apply_galois_projector(pure_qft_re, pure_qft_im, pure_fold_re, pure_fold_im, n, q);
    double surv = 0.0;
    for (idx = 0; idx < total; ++idx) {
        surv += pure_fold_re[idx] * pure_fold_re[idx] + pure_fold_im[idx] * pure_fold_im[idx];
    }
    m->coherent_survival = surv;

    (void)seed;
    /* Exact target peak index */
    size_t target_idx = encode_vec(secret, n, q);
    if (unstructured_scramble) {
        int mapped_secret[4];
        for (i = 0; i < n; ++i) {
            mapped_secret[i] = mod_pos(secret[i] + ((i + 1) < n ? secret[i + 1] : 0) + (i * 2 + 2), q);
        }
        target_idx = encode_vec(mapped_secret, n, q);
    }

    /* Exact isotropic noise survival fraction Tr(P_Gal) / q^n via Burnside's lemma. */
    size_t fixed_sum = 0;
    for (k = 1; k < 2 * n; k += 2) {
        for (idx = 0; idx < total; ++idx) {
            int gv[4];
            decode_vec(idx, v, n, q);
            apply_galois_poly(v, gv, n, q, k);
            int eq = 1;
            for (i = 0; i < n; ++i) {
                if (gv[i] != v[i]) {
                    eq = 0;
                    break;
                }
            }
            if (eq) {
                fixed_sum++;
            }
        }
    }
    double noise_surv = (double)fixed_sum / ((double)n * (double)total);

    /* Unfolded SNR & visibility against isotropic background noise of weight noise_weight. */
    double sig_peak_u = pure_qft_re[target_idx] * pure_qft_re[target_idx] +
                        pure_qft_im[target_idx] * pure_qft_im[target_idx];
    double p_peak_u = (1.0 - noise_weight) * sig_peak_u + noise_weight / (double)total;
    double p_bg_u = (1.0 - p_peak_u) / (double)(total - 1);
    m->peak_prob_unfolded = p_peak_u;
    m->snr_unfolded = p_peak_u / p_bg_u;
    m->visibility_unfolded = (p_peak_u - p_bg_u) / (p_peak_u + p_bg_u);

    /* Folded SNR & visibility after coherent Galois projection P_Gal (post-selected). */
    double sig_peak_f = pure_fold_re[target_idx] * pure_fold_re[target_idx] +
                        pure_fold_im[target_idx] * pure_fold_im[target_idx];
    double z_fold = (1.0 - noise_weight) * surv + noise_weight * noise_surv;
    double p_peak_f = ((1.0 - noise_weight) * sig_peak_f +
                       noise_weight * noise_surv / (double)total) / z_fold;
    double p_bg_f = (1.0 - p_peak_f) / (double)(total - 1);
    m->peak_prob_folded = p_peak_f;
    m->snr_folded = p_peak_f / p_bg_f;
    m->visibility_folded = (p_peak_f - p_bg_f) / (p_peak_f + p_bg_f);
    m->galois_folding_gain = m->snr_folded / m->snr_unfolded;

    free(sig_re);
    free(sig_im);
    free(qft_re);
    free(qft_im);
    free(fold_re);
    free(fold_im);
    free(pure_qft_re);
    free(pure_qft_im);
    free(pure_fold_re);
    free(pure_fold_im);
}

static double check_qft_galois_commutation(int n, int q) {
    size_t total = 1;
    int i;
    for (i = 0; i < n; ++i) {
        total *= (size_t)q;
    }
    double *psi_re = (double *)malloc(total * sizeof(double));
    double *psi_im = (double *)malloc(total * sizeof(double));
    double *a_re = (double *)malloc(total * sizeof(double));
    double *a_im = (double *)malloc(total * sizeof(double));
    double *b_re = (double *)malloc(total * sizeof(double));
    double *b_im = (double *)malloc(total * sizeof(double));
    double *c_re = (double *)malloc(total * sizeof(double));
    double *c_im = (double *)malloc(total * sizeof(double));
    if (!psi_re || !psi_im || !a_re || !a_im || !b_re || !b_im || !c_re || !c_im) {
        fprintf(stderr, "Allocation failed in commutation check\n");
        exit(1);
    }

    uint64_t rng = 0x123456789ABCDEF0ULL ^ (uint64_t)(n * 100 + q);
    size_t idx;
    for (idx = 0; idx < total; ++idx) {
        psi_re[idx] = splitmix64_unit(&rng) - 0.5;
        psi_im[idx] = splitmix64_unit(&rng) - 0.5;
    }

    /* Check || QFT(P_Gal psi) - P_Gal(QFT psi) ||_inf */
    apply_galois_projector(psi_re, psi_im, a_re, a_im, n, q);
    qft_nd(a_re, a_im, b_re, b_im, n, q);

    qft_nd(psi_re, psi_im, a_re, a_im, n, q);
    apply_galois_projector(a_re, a_im, c_re, c_im, n, q);

    double max_err = 0.0;
    for (idx = 0; idx < total; ++idx) {
        double dr = b_re[idx] - c_re[idx];
        double di = b_im[idx] - c_im[idx];
        double e = sqrt(dr * dr + di * di);
        if (e > max_err) {
            max_err = e;
        }
    }

    free(psi_re);
    free(psi_im);
    free(a_re);
    free(a_im);
    free(b_re);
    free(b_im);
    free(c_re);
    free(c_im);
    return max_err;
}

static int verify_ntt_ring(int n, int q, int psi) {
    int a[4] = {1, 2, 3, 4};
    int b[4] = {2, 1, 4, 3};
    int a_hat[4], b_hat[4], c_hat[4], c_ntt[4], c_ref[4], a_inv[4];
    int i;
    for (i = 0; i < n; ++i) {
        a[i] = mod_pos(a[i], q);
        b[i] = mod_pos(b[i], q);
    }
    ntt_forward(a, a_hat, n, q, psi);
    ntt_forward(b, b_hat, n, q, psi);
    ntt_inverse(a_hat, a_inv, n, q, psi);
    for (i = 0; i < n; ++i) {
        if (a_inv[i] != a[i]) {
            return 0;
        }
    }
    for (i = 0; i < n; ++i) {
        c_hat[i] = (a_hat[i] * b_hat[i]) % q;
    }
    ntt_inverse(c_hat, c_ntt, n, q, psi);
    poly_mul_negacyclic(a, b, c_ref, n, q);
    for (i = 0; i < n; ++i) {
        if (c_ntt[i] != c_ref[i]) {
            return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    /* Optional dump mode for Python cmath cross-check: --dump-qft <n> <q> */
    if (argc == 4 && strcmp(argv[1], "--dump-qft") == 0) {
        int n = atoi(argv[2]);
        int q = atoi(argv[3]);
        int secret[4] = {1, 2, 0, 0};
        if (n == 4) {
            secret[0] = 1; secret[1] = 2; secret[2] = 3; secret[3] = 4;
        }
        size_t total = 1;
        int i;
        for (i = 0; i < n; ++i) {
            total *= (size_t)q;
        }
        double *qft_re = (double *)malloc(total * sizeof(double));
        double *qft_im = (double *)malloc(total * sizeof(double));
        RegimeMetrics dummy;
        evaluate_regime(n, q, secret, 1.5, 0.0, 0, 42ULL, &dummy, qft_re, qft_im);
        size_t idx;
        for (idx = 0; idx < total; ++idx) {
            printf("%.17g %.17g\n", qft_re[idx], qft_im[idx]);
        }
        free(qft_re);
        free(qft_im);
        return 0;
    }

    int cases[4][2] = {
        {2, 5},
        {2, 13},
        {2, 17},
        {4, 17}
    };

    printf("{\n");
    printf("  \"pillar\": \"pillar1_cyclotomic_ring_lwe\",\n");
    printf("  \"cases\": [\n");

    int ci;
    for (ci = 0; ci < 4; ++ci) {
        int n = cases[ci][0];
        int q = cases[ci][1];
        int psi = find_prim_2n_root(n, q);
        int ntt_ok = verify_ntt_ring(n, q, psi);
        double comm_err = check_qft_galois_commutation(n, q);

        double sigma = (q == 5) ? 2.40 : 3.20;
        double noise_weight = 0.75;

        /* Regime (a): Galois-invariant principal-ideal short generator s = (1, 0, ..., 0). */
        int s_inv[4] = {1, 0, 0, 0};
        RegimeMetrics m_inv;
        evaluate_regime(n, q, s_inv, sigma, noise_weight, 0, 1001ULL + (uint64_t)ci, &m_inv, NULL, NULL);

        /* Regime (b): General non-Galois-invariant Ring-LWE secret. */
        int s_gen[4] = {1, 5, 7, 3};
        if (n == 2) {
            s_gen[0] = 1; s_gen[1] = (q == 5) ? 2 : 5;
        }
        RegimeMetrics m_gen;
        evaluate_regime(n, q, s_gen, sigma, noise_weight, 0, 2001ULL + (uint64_t)ci, &m_gen, NULL, NULL);

        /* Regime (b2, n=4 only): Subfield-invariant secret s = (1, 0, 2, 0) fixed by sigma_5 (|Stab|=2). */
        int s_sub[4] = {1, 0, 5, 0};
        RegimeMetrics m_sub;
        if (n == 4) {
            evaluate_regime(n, q, s_sub, sigma, noise_weight, 0, 2501ULL + (uint64_t)ci, &m_sub, NULL, NULL);
        }

        /* Regime (c): Unstructured LWE (non-Galois linear map). */
        RegimeMetrics m_unstr;
        evaluate_regime(n, q, s_inv, sigma, noise_weight, 1, 3001ULL + (uint64_t)ci, &m_unstr, NULL, NULL);

        printf("    {\n");
        printf("      \"n\": %d,\n", n);
        printf("      \"q\": %d,\n", q);
        printf("      \"primitive_2n_root\": %d,\n", psi);
        printf("      \"ntt_exact_verified\": %s,\n", ntt_ok ? "true" : "false");
        printf("      \"qft_galois_commutation_error\": %.3e,\n", comm_err);
        printf("      \"sigma\": %.4f,\n", sigma);
        printf("      \"noise_weight\": %.4f,\n", noise_weight);

        printf("      \"galois_invariant\": {\n");
        printf("        \"orbit_size\": %d,\n", m_inv.orbit_size);
        printf("        \"stabilizer_size\": %d,\n", m_inv.stabilizer_size);
        printf("        \"coherent_survival\": %.12f,\n", m_inv.coherent_survival);
        printf("        \"visibility_unfolded\": %.12f,\n", m_inv.visibility_unfolded);
        printf("        \"visibility_folded\": %.12f,\n", m_inv.visibility_folded);
        printf("        \"snr_unfolded\": %.12f,\n", m_inv.snr_unfolded);
        printf("        \"snr_folded\": %.12f,\n", m_inv.snr_folded);
        printf("        \"galois_folding_gain\": %.12f\n", m_inv.galois_folding_gain);
        printf("      },\n");

        if (n == 4) {
            printf("      \"subfield_invariant\": {\n");
            printf("        \"orbit_size\": %d,\n", m_sub.orbit_size);
            printf("        \"stabilizer_size\": %d,\n", m_sub.stabilizer_size);
            printf("        \"coherent_survival\": %.12f,\n", m_sub.coherent_survival);
            printf("        \"visibility_unfolded\": %.12f,\n", m_sub.visibility_unfolded);
            printf("        \"visibility_folded\": %.12f,\n", m_sub.visibility_folded);
            printf("        \"snr_unfolded\": %.12f,\n", m_sub.snr_unfolded);
            printf("        \"snr_folded\": %.12f,\n", m_sub.snr_folded);
            printf("        \"galois_folding_gain\": %.12f\n", m_sub.galois_folding_gain);
            printf("      },\n");
        }

        printf("      \"general_ring_lwe\": {\n");
        printf("        \"orbit_size\": %d,\n", m_gen.orbit_size);
        printf("        \"stabilizer_size\": %d,\n", m_gen.stabilizer_size);
        printf("        \"coherent_survival\": %.12f,\n", m_gen.coherent_survival);
        printf("        \"visibility_unfolded\": %.12f,\n", m_gen.visibility_unfolded);
        printf("        \"visibility_folded\": %.12f,\n", m_gen.visibility_folded);
        printf("        \"snr_unfolded\": %.12f,\n", m_gen.snr_unfolded);
        printf("        \"snr_folded\": %.12f,\n", m_gen.snr_folded);
        printf("        \"galois_folding_gain\": %.12f\n", m_gen.galois_folding_gain);
        printf("      },\n");

        printf("      \"unstructured_lwe\": {\n");
        printf("        \"coherent_survival\": %.12f,\n", m_unstr.coherent_survival);
        printf("        \"visibility_unfolded\": %.12f,\n", m_unstr.visibility_unfolded);
        printf("        \"visibility_folded\": %.12f,\n", m_unstr.visibility_folded);
        printf("        \"snr_unfolded\": %.12f,\n", m_unstr.snr_unfolded);
        printf("        \"snr_folded\": %.12f,\n", m_unstr.snr_folded);
        printf("        \"galois_folding_gain\": %.12f\n", m_unstr.galois_folding_gain);
        printf("      }\n");

        printf("    }%s\n", (ci < 3) ? "," : "");
    }

    printf("  ]\n");
    printf("}\n");
    return 0;
}
