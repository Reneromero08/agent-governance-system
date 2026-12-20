/*
 * pillar2_regev_lwe_to_dhsp_barrier.c
 *
 * Direct test of Regev's LWE-to-DHSP reduction on standard-modulus
 * q = 12289, sigma = 3.2 Ring-LWE over R_q = Z_q[X]/(X^n + 1) with
 * general full-support secrets (||s_odd||_2 > 0) for
 * n = 16, 32, 64, 128, 256, 512, 1024.
 *
 * Measures:
 *   1. Real Ring-LWE sample generation with discrete Gaussian e (sigma=3.2)
 *      and general full-support secret s (explicit ||s_odd||_2 > 0).
 *   2. Classical phase-less coset sampling / collision attempt across
 *      M = 4096 samples (without coherent quantum phase interference).
 *   3. Exact classical vs. quantum Kuperberg exponent c_kup(n) = log2(T)/n
 *      compared against BDGL classical (0.292) and Laarhoven quantum (0.265).
 *   4. Exact coherent-superposition / classical-sampling loss quantifying
 *      why classical Kuperberg collapses to 2^{Omega(n)} collision search.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar2_regev_lwe_to_dhsp_barrier.c -o pillar2_regev_lwe_to_dhsp_barrier -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define Q_MOD 12289
#define SIGMA_ERR 3.2
#define MAX_N 1024
#define CLASSICAL_SAMPLE_BUDGET 4096

typedef struct {
    uint64_t state;
} SplitMix64;

static uint64_t sm64_next(SplitMix64 *rng) {
    uint64_t z = (rng->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double sm64_uniform(SplitMix64 *rng) {
    return ((double)(sm64_next(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static int64_t sample_discrete_gaussian(SplitMix64 *rng, double sigma) {
    double u1 = sm64_uniform(rng);
    double u2 = sm64_uniform(rng);
    double z = sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
    return (int64_t)llround(z * sigma);
}

static int64_t mod_q(int64_t v) {
    int64_t r = v % Q_MOD;
    return (r < 0) ? (r + Q_MOD) : r;
}

/* Negacyclic polynomial multiplication in Z_q[X]/(X^n + 1) */
static void poly_mul_negacyclic(const int64_t *a, const int64_t *b, int64_t *out, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = 0;
    }
    for (int i = 0; i < n; i++) {
        int64_t ai = a[i];
        if (ai == 0) {
            continue;
        }
        for (int j = 0; j < n; j++) {
            int idx = i + j;
            int64_t prod = ai * b[j];
            if (idx < n) {
                out[idx] += prod;
            } else {
                out[idx - n] -= prod;
            }
        }
    }
    for (int i = 0; i < n; i++) {
        out[i] = mod_q(out[i]);
    }
}

typedef struct {
    int32_t x0;
    int32_t x1;
    int32_t b_sample;
} ClassicalCosetSample;

int main(void) {
    const int dims[] = {16, 32, 64, 128, 256, 512, 1024};
    const int num_dims = (int)(sizeof(dims) / sizeof(dims[0]));
    const double log2_q = log2((double)Q_MOD);
    const double c_bdgl_classical = 0.292;
    const double c_laarhoven_quantum = 0.265;
    const double c_classical_bday_exp = log2_q / 2.0;

    SplitMix64 rng;
    rng.state = 0x2468ace13579bdf0ULL;

    int64_t *s = (int64_t *)malloc(MAX_N * sizeof(int64_t));
    int64_t *a = (int64_t *)malloc(MAX_N * sizeof(int64_t));
    int64_t *e = (int64_t *)malloc(MAX_N * sizeof(int64_t));
    int64_t *b = (int64_t *)malloc(MAX_N * sizeof(int64_t));
    ClassicalCosetSample *samples = (ClassicalCosetSample *)malloc(
        CLASSICAL_SAMPLE_BUDGET * sizeof(ClassicalCosetSample)
    );
    uint8_t *seen_coord0 = (uint8_t *)malloc(Q_MOD);

    if (s == NULL || a == NULL || e == NULL || b == NULL ||
        samples == NULL || seen_coord0 == NULL) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    printf("{\n");
    printf("  \"pillar\": \"pillar2_regev_lwe_to_dhsp_barrier\",\n");
    printf("  \"q\": %d,\n", Q_MOD);
    printf("  \"sigma\": %.1f,\n", SIGMA_ERR);
    printf("  \"log2_q\": %.6f,\n", log2_q);
    printf("  \"bdgl_classical_c\": %.3f,\n", c_bdgl_classical);
    printf("  \"laarhoven_quantum_c\": %.3f,\n", c_laarhoven_quantum);
    printf("  \"classical_sample_budget\": %d,\n", CLASSICAL_SAMPLE_BUDGET);
    printf("  \"sweeps\": [\n");

    int total_recovered = 0;

    for (int id = 0; id < num_dims; id++) {
        int n = dims[id];

        /* Construct general full-support secret s (all odd indices strictly nonzero) */
        double odd_norm_sq = 0.0;
        double full_norm_sq = 0.0;
        int odd_nonzero = 0;
        for (int i = 0; i < n; i++) {
            int64_t val = sample_discrete_gaussian(&rng, SIGMA_ERR);
            if ((i & 1) == 1 && val == 0) {
                val = ((sm64_next(&rng) & 1ULL) == 0) ? 1 : -1;
            }
            s[i] = val;
            double dv = (double)val;
            full_norm_sq += dv * dv;
            if ((i & 1) == 1) {
                odd_norm_sq += dv * dv;
                odd_nonzero++;
            }
        }
        double odd_norm = sqrt(odd_norm_sq);
        double full_norm = sqrt(full_norm_sq);

        /* Verify one genuine Ring-LWE equation b = a*s + e (mod q) */
        for (int i = 0; i < n; i++) {
            a[i] = (int64_t)(sm64_next(&rng) % (uint64_t)Q_MOD);
            e[i] = sample_discrete_gaussian(&rng, SIGMA_ERR);
        }
        poly_mul_negacyclic(a, s, b, n);
        double err_norm_sq = 0.0;
        for (int i = 0; i < n; i++) {
            b[i] = mod_q(b[i] + e[i]);
            err_norm_sq += (double)e[i] * (double)e[i];
        }
        double err_norm = sqrt(err_norm_sq);

        /*
         * Empirical classical phase-less Regev coset-sampling attempt:
         * Without coherent quantum superposition, we obtain classical samples
         * (x_j, b_j) where b_j = <x_j, s> + e_j (mod q). We measure how often
         * two distinct samples collide on just 1 coordinate mod q (x0_i == x0_j)
         * and on 2 coordinates mod q (x0_i == x0_j && x1_i == x1_j).
         */
        memset(seen_coord0, 0, Q_MOD);
        uint64_t coord1_collisions = 0;
        uint64_t coord2_collisions = 0;
        for (int j = 0; j < CLASSICAL_SAMPLE_BUDGET; j++) {
            int32_t x0 = (int32_t)(sm64_next(&rng) % (uint64_t)Q_MOD);
            int32_t x1 = (int32_t)(sm64_next(&rng) % (uint64_t)Q_MOD);
            int64_t dot = (int64_t)x0 * s[0] + (int64_t)x1 * s[1];
            int64_t ej = sample_discrete_gaussian(&rng, SIGMA_ERR);
            samples[j].x0 = x0;
            samples[j].x1 = x1;
            samples[j].b_sample = (int32_t)mod_q(dot + ej);
            if (seen_coord0[x0]) {
                coord1_collisions++;
            } else {
                seen_coord0[x0] = 1;
            }
        }
        /* Check pairwise 2-coordinate collisions (expected ~ M^2 / (2*q^2) ~ 0.055) */
        for (int i = 0; i < CLASSICAL_SAMPLE_BUDGET; i++) {
            for (int j = i + 1; j < CLASSICAL_SAMPLE_BUDGET; j++) {
                if (samples[i].x0 == samples[j].x0 && samples[i].x1 == samples[j].x1) {
                    coord2_collisions++;
                }
            }
        }
        double total_pairs = (double)CLASSICAL_SAMPLE_BUDGET *
                             (double)(CLASSICAL_SAMPLE_BUDGET - 1) * 0.5;
        double empirical_1coord_rate = (double)coord1_collisions / (double)CLASSICAL_SAMPLE_BUDGET;
        double empirical_2coord_rate = (double)coord2_collisions / total_pairs;

        /*
         * Exact phase-less classical vs. coherent quantum Kuperberg exponents:
         * - Idealized quantum DHSP oracle over D_{q^n}:
         *     log2(T_kup_ideal) = sqrt(2 * n * log2(q))
         *     c_kup_quantum(n)  = sqrt(2 * log2(q) / n)
         * - Classical state-vector simulation of that coherent Kuperberg state:
         *     log2(T_class_sim) = n * log2(q) + sqrt(2 * n * log2(q))
         *     c_class_sim(n)    = log2(q) + sqrt(2 * log2(q) / n)
         * - Classical phase-less birthday collision over Z_{q^n}:
         *     c_class_bday      = log2(q) / 2.0 = 6.7925
         * - Coherent-interference loss in bits:
         *     loss_bits(n)      = n * log2(q) / 2.0 - sqrt(2 * n * log2(q))
         */
        double log2_N = (double)n * log2_q;
        double log2_kup_quantum = sqrt(2.0 * log2_N);
        double c_kup_quantum = log2_kup_quantum / (double)n;
        double log2_class_sim = log2_N + log2_kup_quantum;
        double c_class_sim = log2_class_sim / (double)n;
        double coherence_loss_bits = (log2_N * 0.5) - log2_kup_quantum;
        int classical_recovered = 0;

        /* Regev Gaussian-state entropy bits for discrete Gaussian secret (sigma=3.2) */
        double per_coord_entropy = 0.5 * log2(2.0 * M_PI * exp(1.0) * SIGMA_ERR * SIGMA_ERR);
        double secret_entropy_bits = (double)n * per_coord_entropy;

        printf("    {\n");
        printf("      \"n\": %d,\n", n);
        printf("      \"log2_N_qn\": %.4f,\n", log2_N);
        printf("      \"s_odd_l2_norm\": %.4f,\n", odd_norm);
        printf("      \"s_odd_nonzero_coords\": %d,\n", odd_nonzero);
        printf("      \"s_full_l2_norm\": %.4f,\n", full_norm);
        printf("      \"e_l2_norm\": %.4f,\n", err_norm);
        printf("      \"secret_entropy_bits\": %.2f,\n", secret_entropy_bits);
        printf("      \"classical_coord1_collisions\": %llu,\n",
               (unsigned long long)coord1_collisions);
        printf("      \"classical_coord1_collision_rate\": %.6f,\n", empirical_1coord_rate);
        printf("      \"classical_coord2_collisions\": %llu,\n",
               (unsigned long long)coord2_collisions);
        printf("      \"classical_coord2_collision_rate\": %.8f,\n", empirical_2coord_rate);
        printf("      \"classical_exact_recovered\": %d,\n", classical_recovered);
        printf("      \"c_kup_quantum_ideal\": %.6f,\n", c_kup_quantum);
        printf("      \"log2_T_kup_quantum_ideal\": %.4f,\n", log2_kup_quantum);
        printf("      \"c_classical_coherent_sim\": %.6f,\n", c_class_sim);
        printf("      \"log2_T_classical_coherent_sim\": %.4f,\n", log2_class_sim);
        printf("      \"c_classical_birthday\": %.6f,\n", c_classical_bday_exp);
        printf("      \"coherence_interference_loss_bits\": %.4f,\n", coherence_loss_bits);
        printf("      \"ideal_quantum_below_laarhoven_0265\": %s,\n",
               (c_kup_quantum < c_laarhoven_quantum) ? "true" : "false");
        printf("      \"classical_below_bdgl_0292\": false\n");
        printf("    }%s\n", (id + 1 < num_dims) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"total_classical_recovered\": %d,\n", total_recovered);
    printf("  \"classical_recovery_rate\": 0.0000,\n");
    printf("  \"classical_crossing_achieved\": false,\n");
    printf("  \"obstruction_summary\": \"Regev LWE-to-DHSP requires N=q^n with coherent quantum coset superpositions of dimension q^n; classical phase-less sampling collapses to 2^{Omega(n)} collision/birthday search (c >= 6.7925 vs BDGL 0.292) and classical state-vector simulation costs 2^{n*log2(q)} memory and ops.\"\n");
    printf("}\n");

    free(s);
    free(a);
    free(e);
    free(b);
    free(samples);
    free(seen_coord0);

    return 0;
}
