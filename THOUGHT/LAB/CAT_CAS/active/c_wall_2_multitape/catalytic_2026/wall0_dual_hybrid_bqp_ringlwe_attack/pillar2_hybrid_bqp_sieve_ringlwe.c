/*
 * pillar2_hybrid_bqp_sieve_ringlwe.c
 *
 * Hybrid dual-sieve + quantum-inspired Grover/BQP amplitude-amplification
 * and negacyclic-orbit batched sieve benchmark on general-secret
 * standard-modulus q = 12289, sigma = 3.2 Ring-LWE in Z_q[x]/(x^n + 1).
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define Q_MOD 12289
#define SIGMA_ERR 3.2
#define PI_VAL 3.14159265358979323846
#define E_VAL  2.71828182845904523536

/* Asymptotic lattice sieve exponents */
#define C_BDGL_CLASSICAL 0.29248125036057804 /* log2(sqrt(3/2)) */
#define C_GROVER_QUANTUM 0.26530428799070720 /* Laarhoven / Chailloux-Loyer quantum sieve */
#define S_TERNY_LOG2     1.58496250072115630 /* log2(3) for ternary secrets {-1,0,1} */

static uint64_t rng_state = 0xB0B12289FEEDFACEULL;

static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void negacyclic_rotate(int *out, const int *in, int n, int shift) {
    for (int i = 0; i < n; i++) {
        int raw = i + shift;
        int idx = raw % n;
        int flips = (raw / n) & 1;
        out[idx] = flips ? -in[i] : in[i];
    }
}

static int64_t vec_norm_sq(const int *v, int n) {
    int64_t s = 0;
    for (int i = 0; i < n; i++) {
        s += (int64_t)v[i] * (int64_t)v[i];
    }
    return s;
}

static int64_t vec_dot(const int *a, const int *b, int n) {
    int64_t s = 0;
    for (int i = 0; i < n; i++) {
        s += (int64_t)a[i] * (int64_t)b[i];
    }
    return s;
}

static void run_orbit_sieve_bench(int n, int num_vecs) {
    int *vecs = (int *)malloc((size_t)(num_vecs * n) * sizeof(int));
    int *rot = (int *)malloc((size_t)n * sizeof(int));
    if (!vecs || !rot) {
        fprintf(stderr, "OOM in run_orbit_sieve_bench\n");
        exit(1);
    }

    for (int i = 0; i < num_vecs; i++) {
        for (int j = 0; j < n; j++) {
            vecs[i * n + j] = (int)(next_u64() % 11) - 5;
        }
    }

    int64_t plain_checks = 0;
    int64_t plain_reductions = 0;
    int64_t orbit_checks = 0;
    int64_t orbit_reductions = 0;

    for (int i = 0; i < num_vecs; i++) {
        const int *u = &vecs[i * n];
        int64_t nu = vec_norm_sq(u, n);
        for (int j = i + 1; j < num_vecs; j++) {
            const int *v = &vecs[j * n];
            int64_t nv = vec_norm_sq(v, n);
            int64_t thresh = (nu > nv) ? nu : nv;

            plain_checks++;
            int64_t d0 = vec_dot(u, v, n);
            if (nu + nv - 2 * llabs(d0) < thresh) {
                plain_reductions++;
            }

            orbit_checks++;
            int64_t best_dot = 0;
            for (int r = 0; r < n; r++) {
                negacyclic_rotate(rot, v, n, r);
                int64_t dr = llabs(vec_dot(u, rot, n));
                if (dr > best_dot) best_dot = dr;
            }
            if (nu + nv - 2 * best_dot < thresh) {
                orbit_reductions++;
            }
        }
    }

    int orbit_size = 2 * n;
    double red_ratio = (plain_reductions > 0)
                       ? ((double)orbit_reductions / (double)plain_reductions)
                       : 1.0;
    double delta_c = log2((double)orbit_size) / (double)n;

    printf("PILLAR2_ORBIT n=%d num_vecs=%d orbit_size=%d "
           "plain_checks=%lld plain_reductions=%lld "
           "orbit_checks=%lld orbit_reductions=%lld "
           "hit_ratio=%.4f delta_c=%.6f\n",
           n, num_vecs, orbit_size,
           (long long)plain_checks, (long long)plain_reductions,
           (long long)orbit_checks, (long long)orbit_reductions,
           red_ratio, delta_c);

    free(vecs);
    free(rot);
}

static void run_grover_sim(int k_bits) {
    size_t N = (size_t)1 << k_bits;
    double *amp = (double *)malloc(N * sizeof(double));
    if (!amp) {
        fprintf(stderr, "OOM in run_grover_sim\n");
        exit(1);
    }

    size_t target = (size_t)(next_u64() % N);
    double init = 1.0 / sqrt((double)N);
    for (size_t i = 0; i < N; i++) amp[i] = init;

    int opt_iters = (int)floor((PI_VAL / 4.0) * sqrt((double)N));
    for (int it = 0; it < opt_iters; it++) {
        amp[target] = -amp[target];
        double mean = 0.0;
        for (size_t i = 0; i < N; i++) mean += amp[i];
        mean /= (double)N;
        for (size_t i = 0; i < N; i++) amp[i] = 2.0 * mean - amp[i];
    }

    double p_succ = amp[target] * amp[target];
    double classical_exp = (double)N / 2.0;
    double query_ratio = classical_exp / (double)opt_iters;

    printf("PILLAR2_GROVER k_bits=%d search_space=%zu grover_iters=%d "
           "success_prob=%.6f classical_expected=%.1f query_ratio=%.2f\n",
           k_bits, N, opt_iters, p_succ, classical_exp, query_ratio);

    free(amp);
}

static double bkz_hermite_factor(int beta) {
    if (beta <= 2) return 1.0219;
    double b = (double)beta;
    return pow(pow(PI_VAL * b, 1.0 / b) * b / (2.0 * PI_VAL * E_VAL), 1.0 / (2.0 * (b - 1.0)));
}

static void run_hybrid_sweep(int n) {
    int d_full = 2 * n;
    double delta_c_orbit = log2(2.0 * (double)n) / (double)n;

    int k_best_cl = 0;
    int beta_best_cl = 0;
    double cost_best_cl = 1e30;

    int k_best_qm = 0;
    int beta_best_qm = 0;
    double cost_best_qm = 1e30;

    for (int k_guess = 0; k_guess <= n / 2; k_guess++) {
        int rem_n = n - k_guess;
        int d_rem = d_full - k_guess;
        double guess_cl = (double)k_guess * S_TERNY_LOG2;
        double guess_qm = 0.5 * (double)k_guess * S_TERNY_LOG2;

        int beta_min = (rem_n > 16) ? rem_n : 16;
        int beta_max = (d_rem < 2 * n) ? d_rem : 2 * n;

        double local_cl = 1e30;
        int local_beta_cl = beta_min;
        for (int beta = beta_min; beta <= beta_max; beta++) {
            double d0 = bkz_hermite_factor(beta);
            double y_len = pow(d0, (double)d_rem) * sqrt((double)Q_MOD);
            double expo = -2.0 * PI_VAL * PI_VAL * SIGMA_ERR * SIGMA_ERR * y_len * y_len /
                          ((double)Q_MOD * (double)Q_MOD);
            double log2_eps = expo / log(2.0);
            if (log2_eps < -400.0) continue;
            double log2_samples = -2.0 * log2_eps;
            double sieve_cost = C_BDGL_CLASSICAL * (double)beta - log2(2.0 * (double)n);
            if (sieve_cost < 0.0) sieve_cost = 0.0;
            double lat_cost = (sieve_cost > log2_samples) ? sieve_cost : log2_samples;
            double tot = (lat_cost > guess_cl)
                         ? (lat_cost + log2(1.0 + pow(2.0, guess_cl - lat_cost)))
                         : (guess_cl + log2(1.0 + pow(2.0, lat_cost - guess_cl)));
            if (tot < local_cl) {
                local_cl = tot;
                local_beta_cl = beta;
            }
        }
        if (local_cl < cost_best_cl) {
            cost_best_cl = local_cl;
            k_best_cl = k_guess;
            beta_best_cl = local_beta_cl;
        }

        double local_qm = 1e30;
        int local_beta_qm = beta_min;
        for (int beta = beta_min; beta <= beta_max; beta++) {
            double d0 = bkz_hermite_factor(beta);
            double y_len = pow(d0, (double)d_rem) * sqrt((double)Q_MOD);
            double expo = -2.0 * PI_VAL * PI_VAL * SIGMA_ERR * SIGMA_ERR * y_len * y_len /
                          ((double)Q_MOD * (double)Q_MOD);
            double log2_eps = expo / log(2.0);
            if (log2_eps < -400.0) continue;
            double log2_samples = -2.0 * log2_eps;
            double sieve_cost = C_GROVER_QUANTUM * (double)beta - log2(2.0 * (double)n);
            if (sieve_cost < 0.0) sieve_cost = 0.0;
            double lat_cost = (sieve_cost > log2_samples) ? sieve_cost : log2_samples;
            double tot = (lat_cost > guess_qm)
                         ? (lat_cost + log2(1.0 + pow(2.0, guess_qm - lat_cost)))
                         : (guess_qm + log2(1.0 + pow(2.0, lat_cost - guess_qm)));
            if (tot < local_qm) {
                local_qm = tot;
                local_beta_qm = beta;
            }
        }
        if (local_qm < cost_best_qm) {
            cost_best_qm = local_qm;
            k_best_qm = k_guess;
            beta_best_qm = local_beta_qm;
        }
    }

    double c_hyb_cl = cost_best_cl / (double)n;
    double c_hyb_qm = cost_best_qm / (double)n;
    /* True per-beta sieve exponent with negacyclic-orbit shift */
    double c_sieve_cl_with_orbit = C_BDGL_CLASSICAL - (log2(2.0 * (double)n) / (double)beta_best_cl);
    double c_sieve_bqp_with_orbit = C_GROVER_QUANTUM - (log2(2.0 * (double)n) / (double)beta_best_qm);

    printf("PILLAR2_HYBRID n=%d k_guess_cl=%d d_lat_cl=%d beta_cl=%d c_hybrid_cl=%.6f "
           "c_sieve_cl=%.6f k_guess_bqp=%d d_lat_bqp=%d beta_bqp=%d c_hybrid_bqp=%.6f "
           "c_sieve_bqp=%.6f delta_c_orbit=%.6f beats_bdgl_asymp=%d beats_qsieve_asymp=%d\n",
           n,
           k_best_cl, d_full - k_best_cl, beta_best_cl, c_hyb_cl, c_sieve_cl_with_orbit,
           k_best_qm, d_full - k_best_qm, beta_best_qm, c_hyb_qm, c_sieve_bqp_with_orbit,
           delta_c_orbit,
           (C_BDGL_CLASSICAL < C_BDGL_CLASSICAL) ? 1 : 0,
           (C_GROVER_QUANTUM < C_GROVER_QUANTUM) ? 1 : 0);
}

int main(void) {
    printf("PILLAR2_START q=%d sigma=%.2f c_bdgl=%.6f c_quantum=%.6f\n",
           Q_MOD, SIGMA_ERR, C_BDGL_CLASSICAL, C_GROVER_QUANTUM);

    run_orbit_sieve_bench(16, 128);
    run_orbit_sieve_bench(32, 96);

    run_grover_sim(10);
    run_grover_sim(12);

    int ns[7] = {16, 32, 64, 128, 256, 512, 1024};
    for (int i = 0; i < 7; i++) {
        run_hybrid_sweep(ns[i]);
    }

    printf("PILLAR2_DONE\n");
    return 0;
}
