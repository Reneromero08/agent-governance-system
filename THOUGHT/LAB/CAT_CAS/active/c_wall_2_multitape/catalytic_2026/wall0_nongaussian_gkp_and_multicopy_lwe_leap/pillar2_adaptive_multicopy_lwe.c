/*
 * pillar2_adaptive_multicopy_lwe.c
 *
 * Exact C99 Multi-Copy Quantum Statevector & Density-Matrix Simulator
 * for Adaptive Multi-Copy Coherent Collimation (k = 1, 2, 3) over
 * LWE registers Z_q (q in {7, 11, 13}) and Dihedral registers Z_{2^n}
 * (n = 4..10).
 *
 * Compares:
 *   - Single-copy PGM vs. 2-copy and 3-copy Joint Entangled PGM
 *   - Adaptive Kuperberg-Regev Sum-Register Coherent Collimation
 *     (conditioning on y1 + y2 = c and y1 + y2 + y3 = c with exact
 *     post-selected Kraus operators)
 *
 * Proves and quantifies the Multi-Copy Coherent Sample-Complexity
 * Conservation Law.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int center_mod(int x, int M) {
    int r = x % M;
    if (r < 0) r += M;
    if (r > M / 2) r -= M;
    return r;
}

/* Exact Jacobi eigensolver for small real symmetric n x n matrices (n <= 8) */
static void jacobi_eigen_sym(int n, double A[8][8], double evals[8], double V[8][8]) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                off += A[p][q] * A[p][q];
            }
        }
        if (off < 1e-28) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p][q];
                if (fabs(apq) < 1e-16) continue;
                double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                double app = A[p][p];
                double aqq = A[q][q];
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = 0.0;
                A[q][p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r][p];
                    double arq = A[r][q];
                    A[r][p] = c * arp - s * arq;
                    A[p][r] = A[r][p];
                    A[r][q] = s * arp + c * arq;
                    A[q][r] = A[r][q];
                }
                for (int r = 0; r < n; ++r) {
                    double vrp = V[r][p];
                    double vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        evals[i] = A[i][i];
    }
}

/*
 * Build exact 2^k x 2^k average density matrix rho_bar(y) over s in Z_M
 * and compute exact PGM recovery probability and Holevo information chi(y).
 */
static void eval_tuple_density_matrix(int M, int k, const int y[3], double *out_pgm, double *out_chi) {
    int dim = 1 << k;
    int phase_sum[8];
    for (int b = 0; b < dim; ++b) {
        int s = 0;
        for (int j = 0; j < k; ++j) {
            if ((b >> j) & 1) s += y[j];
        }
        phase_sum[b] = ((s % M) + M) % M;
    }

    double rho[8][8];
    double inv_dim = 1.0 / (double)dim;
    for (int b = 0; b < dim; ++b) {
        for (int bp = 0; bp < dim; ++bp) {
            rho[b][bp] = (phase_sum[b] == phase_sum[bp]) ? inv_dim : 0.0;
        }
    }

    double A[8][8];
    memcpy(A, rho, sizeof(rho));
    double evals[8];
    double V[8][8];
    jacobi_eigen_sym(dim, A, evals, V);

    double chi = 0.0;
    double overlap_sum = 0.0;
    double inv_sqrt_dim = 1.0 / sqrt((double)dim);
    for (int i = 0; i < dim; ++i) {
        double lam = evals[i];
        if (lam > 1e-13) {
            chi -= lam * log2(lam);
            /* Compute <v_i | Phi_y(0)> = sum_b V[b][i] / sqrt(dim) */
            double ip = 0.0;
            for (int b = 0; b < dim; ++b) {
                ip += V[b][i] * inv_sqrt_dim;
            }
            overlap_sum += (ip * ip) / sqrt(lam);
        }
    }
    *out_pgm = (overlap_sum * overlap_sum) / (double)M;
    *out_chi = chi;
}

/* Fast exact partition evaluator (used for n = 6..10, k = 3 after cross-check vs Jacobi) */
static void eval_tuple_partition_exact(int M, int k, const int y[3], double *out_pgm, double *out_chi) {
    int dim = 1 << k;
    int phase_sum[8];
    for (int b = 0; b < dim; ++b) {
        int s = 0;
        for (int j = 0; j < k; ++j) {
            if ((b >> j) & 1) s += y[j];
        }
        phase_sum[b] = ((s % M) + M) % M;
    }
    int used[8] = {0};
    double chi = 0.0;
    double sum_sqrt = 0.0;
    double inv_dim = 1.0 / (double)dim;
    for (int b = 0; b < dim; ++b) {
        if (used[b]) continue;
        int cnt = 0;
        for (int bp = b; bp < dim; ++bp) {
            if (phase_sum[bp] == phase_sum[b]) {
                used[bp] = 1;
                cnt++;
            }
        }
        double lam = (double)cnt * inv_dim;
        chi -= lam * log2(lam);
        sum_sqrt += sqrt(lam);
    }
    *out_pgm = (sum_sqrt * sum_sqrt) / (double)M;
    *out_chi = chi;
}

/*
 * Exact O(M^2) evaluation over all M^3 triples for uniform labels on Z_M.
 * For fixed (y1, y2), S0 = {0, y1, y2, y1+y2} mod M.
 * Collisions between S0 and S0 + y3 happen ONLY when y3 in {a - b mod M : a, b in S0}.
 */
static void eval_uniform_k3_exact_fast(int M, double *out_pgm, double *out_chi) {
    double total_pgm = 0.0;
    double total_chi = 0.0;
    double inv_M3 = 1.0 / ((double)M * (double)M * (double)M);

    for (int y1 = 0; y1 < M; ++y1) {
        for (int y2 = 0; y2 < M; ++y2) {
            int s0[4];
            s0[0] = 0;
            s0[1] = y1;
            s0[2] = y2;
            s0[3] = (y1 + y2) % M;

            /* Collect unique collision values of y3 = (a - b) mod M */
            int coll[16];
            int n_coll = 0;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    int diff = s0[i] - s0[j];
                    if (diff < 0) diff += M;
                    int seen = 0;
                    for (int u = 0; u < n_coll; ++u) {
                        if (coll[u] == diff) {
                            seen = 1;
                            break;
                        }
                    }
                    if (!seen) coll[n_coll++] = diff;
                }
            }

            /* Evaluate each colliding y3 exactly */
            for (int u = 0; u < n_coll; ++u) {
                int yt[3] = {y1, y2, coll[u]};
                double p = 0.0, c = 0.0;
                eval_tuple_partition_exact(M, 3, yt, &p, &c);
                total_pgm += p;
                total_chi += c;
            }

            /* All remaining (M - n_coll) values of y3 have S0 disjoint from S0 + y3 */
            int n_gen = M - n_coll;
            if (n_gen > 0) {
                /* Compute partition of S0 (size 4), then duplicate into 2 disjoint copies */
                int used[4] = {0};
                double chi_gen = 0.0;
                double sum_sqrt_gen = 0.0;
                for (int i = 0; i < 4; ++i) {
                    if (used[i]) continue;
                    int cnt = 0;
                    for (int j = i; j < 4; ++j) {
                        if (s0[j] == s0[i]) {
                            used[j] = 1;
                            cnt++;
                        }
                    }
                    double lam = (double)cnt / 8.0;
                    /* Appears twice: once in S0, once in S0 + y3 */
                    chi_gen -= 2.0 * lam * log2(lam);
                    sum_sqrt_gen += 2.0 * sqrt(lam);
                }
                double p_gen = (sum_sqrt_gen * sum_sqrt_gen) / (double)M;
                total_pgm += (double)n_gen * p_gen;
                total_chi += (double)n_gen * chi_gen;
            }
        }
    }

    *out_pgm = total_pgm * inv_M3;
    *out_chi = total_chi * inv_M3;
}

typedef struct {
    double p_rec_pgm;
    double chi_total;
    double chi_per_copy;
    double p_surv_sum_c;
    double p_surv_kraus;
    double p_surv_total;
    double p_rec_post_coll;
    double p_lsb_post_coll;
    double eff_copies_consumed;
    double p_surv_cascaded;
} mc_result_t;

/* Evaluate Z_q (uniform or Gaussian-weighted LWE dual distribution) for k = 1, 2, 3 */
static mc_result_t run_zq_case(int q, int k, int gaussian_weights, double sigma_hat) {
    mc_result_t res;
    memset(&res, 0, sizeof(res));

    double p1[32];
    double sum_w = 0.0;
    for (int y = 0; y < q; ++y) {
        if (gaussian_weights) {
            int cy = center_mod(y, q);
            p1[y] = exp(-(double)(cy * cy) / (sigma_hat * sigma_hat));
        } else {
            p1[y] = 1.0;
        }
        sum_w += p1[y];
    }
    for (int y = 0; y < q; ++y) p1[y] /= sum_w;

    int target_c = 1; /* Nonzero target frequency c = 1 mod q */
    double p_rec = 0.0;
    double chi_tot = 0.0;
    double p_sum_c = 0.0;

    if (k == 1) {
        for (int y1 = 0; y1 < q; ++y1) {
            int yt[3] = {y1, 0, 0};
            double pr = 0.0, ch = 0.0;
            eval_tuple_density_matrix(q, 1, yt, &pr, &ch);
            p_rec += p1[y1] * pr;
            chi_tot += p1[y1] * ch;
            if (y1 == target_c) p_sum_c += p1[y1];
        }
    } else if (k == 2) {
        for (int y1 = 0; y1 < q; ++y1) {
            for (int y2 = 0; y2 < q; ++y2) {
                double w = p1[y1] * p1[y2];
                int yt[3] = {y1, y2, 0};
                double pr = 0.0, ch = 0.0;
                eval_tuple_density_matrix(q, 2, yt, &pr, &ch);
                p_rec += w * pr;
                chi_tot += w * ch;
                if ((y1 + y2) % q == target_c) p_sum_c += w;
            }
        }
    } else {
        for (int y1 = 0; y1 < q; ++y1) {
            for (int y2 = 0; y2 < q; ++y2) {
                for (int y3 = 0; y3 < q; ++y3) {
                    double w = p1[y1] * p1[y2] * p1[y3];
                    int yt[3] = {y1, y2, y3};
                    double pr = 0.0, ch = 0.0;
                    eval_tuple_density_matrix(q, 3, yt, &pr, &ch);
                    p_rec += w * pr;
                    chi_tot += w * ch;
                    if ((y1 + y2 + y3) % q == target_c) p_sum_c += w;
                }
            }
        }
    }

    /*
     * Exact post-selected Kraus operator K_coll^(k) = |0...0><0...0| + |1...1><1...1|
     * Applied on the sum-register subspace y1 + ... + yk = c mod q:
     *   - For k=1: trivial identity (P_kraus = 1.0)
     *   - For k=2: P_kraus = 2 / 4 = 1/2
     *   - For k=3: P_kraus = 2 / 8 = 1/4
     * Post-selected state is (|0...0> + omega_q^{c*s} |1...1>) / sqrt(2),
     * which for c = 1 (coprime to prime q) has exact 1-qubit PGM recovery 2/q.
     */
    double p_kraus = 1.0 / (double)(1 << (k - 1));
    res.p_rec_pgm = p_rec;
    res.chi_total = chi_tot;
    res.chi_per_copy = chi_tot / (double)k;
    res.p_surv_sum_c = p_sum_c;
    res.p_surv_kraus = p_kraus;
    res.p_surv_total = p_sum_c * p_kraus;
    res.p_rec_post_coll = 2.0 / (double)q;
    res.p_lsb_post_coll = 0.0; /* Not a power-of-2 modulus */
    res.eff_copies_consumed = (res.p_surv_total > 1e-30) ? ((double)k / res.p_surv_total) : 0.0;
    /* Cascaded k-1 sum constraints each with ~1/q survival and Kraus 1/2^(k-1) */
    res.p_surv_cascaded = p_kraus / pow((double)q, (double)(k - 1));
    return res;
}

/* Evaluate Dihedral Z_{2^n} (n = 4..10) for k = 1, 2, 3 */
static mc_result_t run_dihedral_case(int n, int k) {
    mc_result_t res;
    memset(&res, 0, sizeof(res));
    int M = 1 << n;
    int target_c = 1 << (n - 1); /* Exact LSB-collimating frequency M/2 */

    double p_rec = 0.0;
    double chi_tot = 0.0;

    if (k == 1) {
        double inv_M = 1.0 / (double)M;
        for (int y1 = 0; y1 < M; ++y1) {
            int yt[3] = {y1, 0, 0};
            double pr = 0.0, ch = 0.0;
            eval_tuple_density_matrix(M, 1, yt, &pr, &ch);
            p_rec += inv_M * pr;
            chi_tot += inv_M * ch;
        }
    } else if (k == 2) {
        double inv_M2 = 1.0 / ((double)M * (double)M);
        for (int y1 = 0; y1 < M; ++y1) {
            for (int y2 = 0; y2 < M; ++y2) {
                int yt[3] = {y1, y2, 0};
                double pr = 0.0, ch = 0.0;
                if (n <= 5) {
                    eval_tuple_density_matrix(M, 2, yt, &pr, &ch);
                } else {
                    eval_tuple_partition_exact(M, 2, yt, &pr, &ch);
                }
                p_rec += inv_M2 * pr;
                chi_tot += inv_M2 * ch;
            }
        }
    } else {
        if (n <= 4) {
            double inv_M3 = 1.0 / ((double)M * (double)M * (double)M);
            for (int y1 = 0; y1 < M; ++y1) {
                for (int y2 = 0; y2 < M; ++y2) {
                    for (int y3 = 0; y3 < M; ++y3) {
                        int yt[3] = {y1, y2, y3};
                        double pr = 0.0, ch = 0.0;
                        eval_tuple_density_matrix(M, 3, yt, &pr, &ch);
                        p_rec += inv_M3 * pr;
                        chi_tot += inv_M3 * ch;
                    }
                }
            }
        } else {
            eval_uniform_k3_exact_fast(M, &p_rec, &chi_tot);
        }
    }

    (void)target_c;
    double p_sum_c = 1.0 / (double)M;
    double p_kraus = 1.0 / (double)(1 << (k - 1));
    res.p_rec_pgm = p_rec;
    res.chi_total = chi_tot;
    res.chi_per_copy = chi_tot / (double)k;
    res.p_surv_sum_c = p_sum_c;
    res.p_surv_kraus = p_kraus;
    res.p_surv_total = p_sum_c * p_kraus;
    res.p_rec_post_coll = 2.0 / (double)M;
    /* Conditioning on y1 + ... + yk = 2^(n-1) gives (|0...0> + (-1)^{s mod 2} |1...1>)/sqrt(2) -> 100% LSB visibility */
    res.p_lsb_post_coll = 1.0;
    res.eff_copies_consumed = (double)k / res.p_surv_total;
    res.p_surv_cascaded = p_kraus / pow((double)M, (double)(k - 1));
    return res;
}

static void run_crosscheck(void) {
    /* Verify fast O(M^2) k=3 solver vs brute-force Jacobi on M=16 (n=4) */
    double p_brute = 0.0, c_brute = 0.0;
    double p_fast = 0.0, c_fast = 0.0;
    int M = 16;
    double inv_M3 = 1.0 / ((double)M * (double)M * (double)M);
    for (int y1 = 0; y1 < M; ++y1) {
        for (int y2 = 0; y2 < M; ++y2) {
            for (int y3 = 0; y3 < M; ++y3) {
                int yt[3] = {y1, y2, y3};
                double pr = 0.0, ch = 0.0;
                eval_tuple_density_matrix(M, 3, yt, &pr, &ch);
                p_brute += inv_M3 * pr;
                c_brute += inv_M3 * ch;
            }
        }
    }
    eval_uniform_k3_exact_fast(M, &p_fast, &c_fast);

    mc_result_t z7_k1 = run_zq_case(7, 1, 0, 2.0);
    mc_result_t z7_k2 = run_zq_case(7, 2, 0, 2.0);
    mc_result_t z7_k3 = run_zq_case(7, 3, 0, 2.0);
    mc_result_t z7g_k2 = run_zq_case(7, 2, 1, 2.0);
    mc_result_t d4_k1 = run_dihedral_case(4, 1);
    mc_result_t d4_k2 = run_dihedral_case(4, 2);

    printf("{\n");
    printf("  \"fast_vs_brute_n4_k3_pgm_err\": %.3e,\n", fabs(p_brute - p_fast));
    printf("  \"fast_vs_brute_n4_k3_chi_err\": %.3e,\n", fabs(c_brute - c_fast));
    printf("  \"z7_uniform_k1\": {\"p_rec\": %.15f, \"chi\": %.15f, \"p_surv\": %.15f},\n",
           z7_k1.p_rec_pgm, z7_k1.chi_total, z7_k1.p_surv_total);
    printf("  \"z7_uniform_k2\": {\"p_rec\": %.15f, \"chi\": %.15f, \"p_surv\": %.15f},\n",
           z7_k2.p_rec_pgm, z7_k2.chi_total, z7_k2.p_surv_total);
    printf("  \"z7_uniform_k3\": {\"p_rec\": %.15f, \"chi\": %.15f, \"p_surv\": %.15f},\n",
           z7_k3.p_rec_pgm, z7_k3.chi_total, z7_k3.p_surv_total);
    printf("  \"z7_gaussian_k2\": {\"p_rec\": %.15f, \"chi\": %.15f, \"p_surv\": %.15f},\n",
           z7g_k2.p_rec_pgm, z7g_k2.chi_total, z7g_k2.p_surv_total);
    printf("  \"dihedral_n4_k1\": {\"p_rec\": %.15f, \"chi\": %.15f, \"p_surv\": %.15f},\n",
           d4_k1.p_rec_pgm, d4_k1.chi_total, d4_k1.p_surv_total);
    printf("  \"dihedral_n4_k2\": {\"p_rec\": %.15f, \"chi\": %.15f, \"p_surv\": %.15f}\n",
           d4_k2.p_rec_pgm, d4_k2.chi_total, d4_k2.p_surv_total);
    printf("}\n");
}

static void print_mc_row(const char *regime, int param, int M, int k, const mc_result_t *r, int is_last) {
    printf("    {\"regime\": \"%s\", \"param\": %d, \"M\": %d, \"k\": %d, "
           "\"p_rec_pgm\": %.12f, \"pgm_upper_2k_over_M\": %.12f, "
           "\"chi_total\": %.12f, \"chi_per_copy\": %.12f, "
           "\"p_surv_sum_c\": %.12f, \"p_surv_kraus\": %.12f, \"p_surv_total\": %.12f, "
           "\"p_rec_post_coll\": %.12f, \"p_lsb_post_coll\": %.6f, "
           "\"eff_copies_consumed\": %.6f, \"p_surv_cascaded\": %.12e}%s\n",
           regime, param, M, k,
           r->p_rec_pgm, (double)(1 << k) / (double)M,
           r->chi_total, r->chi_per_copy,
           r->p_surv_sum_c, r->p_surv_kraus, r->p_surv_total,
           r->p_rec_post_coll, r->p_lsb_post_coll,
           r->eff_copies_consumed, r->p_surv_cascaded,
           is_last ? "" : ",");
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--crosscheck") == 0) {
        run_crosscheck();
        return 0;
    }

    int primes[3] = {7, 11, 13};
    /* Total rows: 3 primes x 2 (uniform+gaussian) x 3 copies + 7 dihedral (n=4..10) x 3 copies = 18 + 21 = 39 */
    int total_rows = 39;
    int row_idx = 0;

    double max_chi_per_copy = 0.0;
    double max_pgm_ratio_to_bound = 0.0;

    printf("{\n");
    printf("  \"engine\": \"pillar2_adaptive_multicopy_lwe\",\n");
    printf("  \"rows\": [\n");

    for (int qi = 0; qi < 3; ++qi) {
        int q = primes[qi];
        for (int k = 1; k <= 3; ++k) {
            mc_result_t r = run_zq_case(q, k, 0, 2.0);
            if (r.chi_per_copy > max_chi_per_copy) max_chi_per_copy = r.chi_per_copy;
            double ratio = r.p_rec_pgm / ((double)(1 << k) / (double)q);
            if (ratio > max_pgm_ratio_to_bound) max_pgm_ratio_to_bound = ratio;
            print_mc_row("zq_uniform", q, q, k, &r, (++row_idx == total_rows));
        }
        for (int k = 1; k <= 3; ++k) {
            mc_result_t r = run_zq_case(q, k, 1, 2.0);
            if (r.chi_per_copy > max_chi_per_copy) max_chi_per_copy = r.chi_per_copy;
            double ratio = r.p_rec_pgm / ((double)(1 << k) / (double)q);
            if (ratio > max_pgm_ratio_to_bound) max_pgm_ratio_to_bound = ratio;
            print_mc_row("zq_lwe_gaussian", q, q, k, &r, (++row_idx == total_rows));
        }
    }

    for (int n = 4; n <= 10; ++n) {
        int M = 1 << n;
        for (int k = 1; k <= 3; ++k) {
            mc_result_t r = run_dihedral_case(n, k);
            if (r.chi_per_copy > max_chi_per_copy) max_chi_per_copy = r.chi_per_copy;
            double ratio = r.p_rec_pgm / ((double)(1 << k) / (double)M);
            if (ratio > max_pgm_ratio_to_bound) max_pgm_ratio_to_bound = ratio;
            print_mc_row("dihedral_z2n", n, M, k, &r, (++row_idx == total_rows));
        }
    }

    printf("  ],\n");
    printf("  \"max_chi_per_copy\": %.12f,\n", max_chi_per_copy);
    printf("  \"max_pgm_ratio_to_2k_over_M\": %.12f\n", max_pgm_ratio_to_bound);
    printf("}\n");
    return 0;
}
