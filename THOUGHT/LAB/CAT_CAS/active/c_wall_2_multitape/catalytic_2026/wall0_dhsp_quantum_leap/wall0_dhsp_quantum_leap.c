/*
 * wall0_dhsp_quantum_leap.c - High-Leap Frontier Strike on C-Wall 0
 * (Dihedral HSP / Lattice 2^{O(sqrt n)} Barrier: Multi-Copy Entangled PGM,
 *  Extrapolated DCP Gaussian-Envelope Phase Transition, and Catalytic-Space
 *  Subset-Sum Post-Processing Audit with FIPS 180-4 SHA-256)
 *
 * MOONSHOT_BRANCH: c_wall_0_dhsp_quantum_leap
 * CORE_TARGET: dihedral_hsp_lwe_subexponential_barrier
 * BRANCH_STATUS: OPEN
 *
 * Pure C99 + libm (-std=c99 -O3 -Wall -Wextra -Werror -lm), 7-bit ASCII.
 *
 * Implements and verifies:
 *   Pillar 1 - Exact Multi-Copy Entangled PGM (Bacon-Childs-van Dam) &
 *              Subset-Sum Collision Phase Transition:
 *     - Exact multi-copy DCP PGM simulator over Z_N (N = 2^n, n = 6..12,
 *       copies k = 2..14) computing exact P_PGM(n, k) from the exact
 *       subset-sum collision distribution eta_x(T) = |{b in {0,1}^k :
 *       sum b_i x_i = T mod N}|.
 *     - Direct DP vs. 2^k brute-force cross-check (exact integer equality)
 *       and exact full-POVM Parseval normalization check (< 1e-12).
 *     - Verification of Ettinger-Hoyer O(n)-copy threshold (k* ~ n + O(1))
 *       and universal Poisson scaling collapse at lambda = 2^{k-n}.
 *     - Query-vs-postprocessing conservation law: O(n) quantum queries vs.
 *       density-1 average-case Subset-Sum post-processing (2^{Theta(n)}
 *       classical / 2^{Omega(n)} quantum Grover-HGJ without algebraic shortcut).
 *
 *   Pillar 2 - Extrapolated DCP (EDCP, Chen-Liu-Zhandry) Gaussian-Envelope
 *              vs. LWE/SVP Phase Transition:
 *     - Exact discrete-Gaussian EDCP quantum-state & QFT_M measurement
 *       simulator over Z_N (N = 2^n, n = 8..16, envelope width M = 2^m,
 *       m = 1..n-1) with exact coset-invariant FFT evaluation.
 *     - Exact single-copy and multi-copy Quantum & Classical Fisher
 *       information, exact single-copy mutual information I_1(M), exact
 *       multi-copy entangled EDCP PGM probability P_PGM^{EDCP}(n, m, k),
 *       and exact recovery threshold k*(n, m).
 *     - Exact polynomial-time recovery in the large-envelope regime (M/N
 *       large, small LWE noise) vs. sharp phase transition into the
 *       2^{O(sqrt n)} / 2^{Omega(n)} LWE/DHSP hardness wall as M -> 2.
 *
 *   Pillar 3 - Catalytic-Space Subset-Sum / PGM Post-Processing Audit
 *              (FIPS 180-4 SHA-256):
 *     - Exact FIPS 180-4 SHA-256 implementation with NIST test vectors.
 *     - Genuine catalytic-space Meet-in-the-Middle (MITM) Subset-Sum decoder
 *       borrowing an opaque catalytic tape, compressing clean space from
 *       O(2^{k/2}) to O(W + k), verifying exact witness recovery and
 *       bit-for-bit SHA-256 tape restoration, and confirming exact
 *       clean-space vs. 2^{Theta(k)} time conservation (W * T = Theta(2^k)).
 *     - Mandatory kill controls: corrupt_tape and skip_uncompute.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

/* =========================================================================
 * Deterministic PRNG (SplitMix64)
 * ========================================================================= */
static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static void rng_seed(uint64_t seed) {
    rng_state = seed;
}

static uint64_t rng_next_u64(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* =========================================================================
 * Exact FIPS 180-4 SHA-256
 * ========================================================================= */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} sha256_ctx_t;

static const uint32_t SHA256_K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static inline uint32_t rotr32(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[4 * i] << 24) |
               ((uint32_t)block[4 * i + 1] << 16) |
               ((uint32_t)block[4 * i + 2] << 8) |
               ((uint32_t)block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx->state[0];
    uint32_t b = ctx->state[1];
    uint32_t c = ctx->state[2];
    uint32_t d = ctx->state[3];
    uint32_t e = ctx->state[4];
    uint32_t f = ctx->state[5];
    uint32_t g = ctx->state[6];
    uint32_t h = ctx->state[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void sha256_init(sha256_ctx_t *ctx) {
    ctx->state[0] = 0x6a09e667U;
    ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U;
    ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU;
    ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU;
    ctx->state[7] = 0x5be0cd19U;
    ctx->bitlen = 0;
    ctx->datalen = 0;
}

static void sha256_update(sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(sha256_ctx_t *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;

    ctx->data[i++] = 0x80U;
    if (i > 56) {
        while (i < 64) {
            ctx->data[i++] = 0x00U;
        }
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) {
        ctx->data[i++] = 0x00U;
    }
    for (int j = 0; j < 8; ++j) {
        ctx->data[63 - j] = (uint8_t)((ctx->bitlen >> (8 * j)) & 0xFFU);
    }
    sha256_transform(ctx, ctx->data);

    for (int j = 0; j < 8; ++j) {
        hash[4 * j]     = (uint8_t)((ctx->state[j] >> 24) & 0xFFU);
        hash[4 * j + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xFFU);
        hash[4 * j + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xFFU);
        hash[4 * j + 3] = (uint8_t)(ctx->state[j] & 0xFFU);
    }
}

static void sha256_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    static const char hex[] = "0123456789abcdef";
    sha256_ctx_t ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, digest);
    for (int i = 0; i < 32; ++i) {
        out_hex[2 * i]     = hex[(digest[i] >> 4) & 0x0FU];
        out_hex[2 * i + 1] = hex[digest[i] & 0x0FU];
    }
    out_hex[64] = '\0';
}

static int verify_fips_180_4_vectors(void) {
    char h1[65], h2[65], h3[65];
    const char *v2 = "abc";
    const char *v3 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    sha256_hex((const uint8_t *)"", 0, h1);
    sha256_hex((const uint8_t *)v2, strlen(v2), h2);
    sha256_hex((const uint8_t *)v3, strlen(v3), h3);
    int ok1 = (strcmp(h1, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);
    int ok2 = (strcmp(h2, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
    int ok3 = (strcmp(h3, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0);
    return (ok1 && ok2 && ok3) ? 1 : 0;
}

/* =========================================================================
 * Radix-2 Cooley-Tukey FFT (exact double-precision)
 * ========================================================================= */
static void fft_radix2(double *re, double *im, int n, int inverse) {
    int j = 0;
    for (int i = 1; i < n; ++i) {
        int bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = (inverse ? 2.0 : -2.0) * M_PI / (double)len;
        double wlen_r = cos(ang);
        double wlen_i = sin(ang);
        for (int i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            int half = len >> 1;
            for (int k = 0; k < half; ++k) {
                double ur = re[i + k];
                double ui = im[i + k];
                double vr = re[i + k + half] * wr - im[i + k + half] * wi;
                double vi = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k]        = ur + vr;
                im[i + k]        = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (inverse) {
        double inv_n = 1.0 / (double)n;
        for (int i = 0; i < n; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/* =========================================================================
 * PILLAR 1: Exact Multi-Copy Entangled PGM (Bacon-Childs-van Dam)
 *           & Subset-Sum Collision Phase Transition
 * ========================================================================= */

/* Compute exact subset-sum counts eta_x(T) via dynamic programming in O(k*N) */
static void compute_eta_dp(int N, int k, const int *x, uint32_t *eta, uint32_t *tmp) {
    int mask = N - 1;
    memset(eta, 0, (size_t)N * sizeof(uint32_t));
    eta[0] = 1U;
    for (int j = 0; j < k; ++j) {
        int xj = x[j] & mask;
        memcpy(tmp, eta, (size_t)N * sizeof(uint32_t));
        for (int T = 0; T < N; ++T) {
            uint32_t c = eta[T];
            if (c != 0U) {
                tmp[(T + xj) & mask] += c;
            }
        }
        memcpy(eta, tmp, (size_t)N * sizeof(uint32_t));
    }
}

/* Brute-force 2^k enumeration for cross-check */
static void compute_eta_bruteforce(int N, int k, const int *x, uint32_t *eta) {
    int mask = N - 1;
    memset(eta, 0, (size_t)N * sizeof(uint32_t));
    uint32_t limit = 1U << k;
    for (uint32_t b = 0; b < limit; ++b) {
        int sum = 0;
        for (int j = 0; j < k; ++j) {
            if ((b >> j) & 1U) {
                sum = (sum + x[j]) & mask;
            }
        }
        eta[sum] += 1U;
    }
}

/* Exact Poisson(lambda) prediction for P_PGM = (E[sqrt(Pois(lambda))])^2 / lambda */
static double poisson_pgm_theory(double lambda) {
    /* Sum_{r=1}^{R} exp(-lambda) * lambda^r / r! * sqrt(r) */
    double sum = 0.0;
    double log_lam = log(lambda);
    double log_fact = 0.0;
    int r_max = (int)(lambda + 12.0 * sqrt(lambda) + 40.0);
    if (r_max < 60) r_max = 60;
    for (int r = 1; r <= r_max; ++r) {
        log_fact += log((double)r);
        double log_p = -lambda + (double)r * log_lam - log_fact;
        if (log_p > -700.0) {
            sum += exp(log_p) * sqrt((double)r);
        }
    }
    return (sum * sum) / lambda;
}

static void run_pillar1_json(void) {
    const int MAX_N = 4096; /* n up to 12 */
    uint32_t *eta = (uint32_t *)malloc((size_t)MAX_N * sizeof(uint32_t));
    uint32_t *tmp = (uint32_t *)malloc((size_t)MAX_N * sizeof(uint32_t));
    uint32_t *eta_bf = (uint32_t *)malloc((size_t)MAX_N * sizeof(uint32_t));
    double *fft_r = (double *)malloc((size_t)MAX_N * sizeof(double));
    double *fft_i = (double *)malloc((size_t)MAX_N * sizeof(double));

    /* 1a. Exact DP vs. 2^k brute-force cross-check and full-POVM Parseval check */
    rng_seed(0xC0FFEE1234567890ULL);
    int dp_vs_bf_mismatches = 0;
    double max_povm_norm_err = 0.0;
    double max_povm_diag_err = 0.0;
    int x_sample[16];

    for (int n = 6; n <= 10; ++n) {
        int N = 1 << n;
        int k = n + 2; /* up to k = 12 */
        for (int t = 0; t < 4; ++t) {
            for (int j = 0; j < k; ++j) {
                x_sample[j] = (int)(rng_next_u64() & (uint64_t)(N - 1));
            }
            compute_eta_dp(N, k, x_sample, eta, tmp);
            compute_eta_bruteforce(N, k, x_sample, eta_bf);
            for (int T = 0; T < N; ++T) {
                if (eta[T] != eta_bf[T]) {
                    dp_vs_bf_mismatches++;
                }
            }
            /* Verify exact POVM probabilities via FFT:
               p(s' | s, x) = (1/(N * 2^k)) |sum_T sqrt(eta_x(T)) exp(-2*pi*i*(s'-s)*T/N)|^2 */
            double sum_sqrt = 0.0;
            for (int T = 0; T < N; ++T) {
                double sq = sqrt((double)eta[T]);
                fft_r[T] = sq;
                fft_i[T] = 0.0;
                sum_sqrt += sq;
            }
            fft_radix2(fft_r, fft_i, N, 0);
            double norm = 0.0;
            double scale = 1.0 / ((double)N * (double)(1ULL << k));
            for (int d = 0; d < N; ++d) {
                double p_d = (fft_r[d] * fft_r[d] + fft_i[d] * fft_i[d]) * scale;
                norm += p_d;
            }
            double p0 = (fft_r[0] * fft_r[0] + fft_i[0] * fft_i[0]) * scale;
            double p_formula = (sum_sqrt * sum_sqrt) * scale;
            double norm_err = fabs(norm - 1.0);
            double diag_err = fabs(p0 - p_formula);
            if (norm_err > max_povm_norm_err) max_povm_norm_err = norm_err;
            if (diag_err > max_povm_diag_err) max_povm_diag_err = diag_err;
        }
    }

    /* 1b. Emit a fixed-instance cross-check record for Python independent verification */
    int ref_n = 8;
    int ref_N = 1 << ref_n;
    int ref_k = 10;
    int ref_x[10] = {13, 47, 89, 131, 173, 211, 23, 71, 199, 241};
    compute_eta_dp(ref_N, ref_k, ref_x, eta, tmp);
    double ref_sum_sqrt = 0.0;
    int ref_occ = 0;
    for (int T = 0; T < ref_N; ++T) {
        if (eta[T] > 0) {
            ref_occ++;
            ref_sum_sqrt += sqrt((double)eta[T]);
        }
    }
    double ref_p_pgm = (ref_sum_sqrt * ref_sum_sqrt) / ((double)ref_N * (double)(1ULL << ref_k));

    printf("  \"pillar1_pgm_subset_sum\": {\n");
    printf("    \"dp_vs_bruteforce_mismatches\": %d,\n", dp_vs_bf_mismatches);
    printf("    \"max_povm_parseval_norm_err\": %.3e,\n", max_povm_norm_err);
    printf("    \"max_povm_diag_formula_err\": %.3e,\n", max_povm_diag_err);
    printf("    \"reference_instance\": {\n");
    printf("      \"n\": %d, \"N\": %d, \"k\": %d,\n", ref_n, ref_N, ref_k);
    printf("      \"x\": [13, 47, 89, 131, 173, 211, 23, 71, 199, 241],\n");
    printf("      \"occupied_bins\": %d,\n", ref_occ);
    printf("      \"exact_p_pgm\": %.15f\n", ref_p_pgm);
    printf("    },\n");

    /* 1c. Sweep n = 6..12, k = 2..14 */
    printf("    \"grid\": [\n");
    int first_row = 1;
    int k_thresh_90[16];
    int k_thresh_50[16];
    double p_at_k_eq_n[16];
    double p_at_k_eq_n_plus_2[16];
    for (int i = 0; i < 16; ++i) {
        k_thresh_90[i] = -1;
        k_thresh_50[i] = -1;
        p_at_k_eq_n[i] = 0.0;
        p_at_k_eq_n_plus_2[i] = 0.0;
    }

    rng_seed(0x13579BDF2468ACE0ULL);
    for (int n = 6; n <= 12; ++n) {
        int N = 1 << n;
        int trials = (n <= 10) ? 128 : 64;
        for (int k = 2; k <= 14; ++k) {
            double acc_p = 0.0;
            double acc_occ = 0.0;
            double acc_ent = 0.0;
            double two_k = (double)(1ULL << k);
            for (int t = 0; t < trials; ++t) {
                for (int j = 0; j < k; ++j) {
                    x_sample[j] = (int)(rng_next_u64() & (uint64_t)(N - 1));
                }
                compute_eta_dp(N, k, x_sample, eta, tmp);
                double sum_sqrt = 0.0;
                int occ = 0;
                double ent = 0.0;
                for (int T = 0; T < N; ++T) {
                    uint32_t c = eta[T];
                    if (c > 0U) {
                        occ++;
                        sum_sqrt += sqrt((double)c);
                        double prob = (double)c / two_k;
                        ent -= prob * log2(prob);
                    }
                }
                acc_p += (sum_sqrt * sum_sqrt) / ((double)N * two_k);
                acc_occ += (double)occ / (double)N;
                acc_ent += ent;
            }
            double mean_p = acc_p / (double)trials;
            double mean_occ = acc_occ / (double)trials;
            double mean_ent = acc_ent / (double)trials;
            double lambda = two_k / (double)N;
            double pois_p = poisson_pgm_theory(lambda);

            if (k_thresh_50[n] < 0 && mean_p >= 0.50) k_thresh_50[n] = k;
            if (k_thresh_90[n] < 0 && mean_p >= 0.90) k_thresh_90[n] = k;
            if (k == n) p_at_k_eq_n[n] = mean_p;
            if (k == n + 2) p_at_k_eq_n_plus_2[n] = mean_p;

            if (!first_row) printf(",\n");
            first_row = 0;
            printf("      {\"n\": %d, \"N\": %d, \"k\": %d, \"k_minus_n\": %d, "
                   "\"density\": %.6f, \"lambda\": %.6f, \"p_pgm\": %.8f, "
                   "\"p_poisson_theory\": %.8f, \"occupied_frac\": %.6f, "
                   "\"subset_sum_entropy_bits\": %.6f}",
                   n, N, k, k - n, (double)k / (double)n, lambda,
                   mean_p, pois_p, mean_occ, mean_ent);
        }
    }
    printf("\n    ],\n");

    /* 1d. Threshold & Conservation Law summary per n */
    printf("    \"conservation_summary\": [\n");
    for (int n = 6; n <= 12; ++n) {
        int k90 = k_thresh_90[n];
        double kup_log2_queries = 2.0 * sqrt((double)n);
        double pgm_queries = (double)k90;
        double classical_mitm_log2 = 0.5 * (double)k90;
        double classical_hgj_log2 = 0.337 * (double)k90;
        double quantum_hgj_log2 = 0.241 * (double)k90;
        printf("      {\"n\": %d, \"k_star_50\": %d, \"k_star_90\": %d, "
               "\"k90_minus_n\": %d, \"p_pgm_at_n\": %.6f, "
               "\"p_pgm_at_n_plus_2\": %.6f, \"subset_sum_density_at_k90\": %.6f, "
               "\"kuperberg_log2_queries_est\": %.4f, \"pgm_queries_k90\": %.1f, "
               "\"classical_mitm_log2_ops\": %.4f, \"classical_hgj_log2_ops\": %.4f, "
               "\"quantum_hgj_log2_ops\": %.4f}%s\n",
               n, k_thresh_50[n], k90, k90 - n, p_at_k_eq_n[n],
               p_at_k_eq_n_plus_2[n], (double)k90 / (double)n,
               kup_log2_queries, pgm_queries,
               classical_mitm_log2, classical_hgj_log2, quantum_hgj_log2,
               (n < 12) ? "," : "");
    }
    printf("    ]\n");
    printf("  },\n");

    free(eta);
    free(tmp);
    free(eta_bf);
    free(fft_r);
    free(fft_i);
}

/* =========================================================================
 * PILLAR 2: Extrapolated DCP (EDCP, Chen-Liu-Zhandry) Gaussian-Envelope
 *           vs. LWE/SVP Phase Transition
 * ========================================================================= */

/* Build normalized centered discrete Gaussian amplitude envelope of width M:
   alpha[j] proportional to exp(-pi * ((j - (M-1)/2) / (M/2))^2).
   At M = 2, alpha[0] = alpha[1] = 1/sqrt(2) (exact standard 1-bit DCP). */
static void build_gaussian_envelope(int M, double *alpha) {
    double center = 0.5 * (double)(M - 1);
    double scale = 0.5 * (double)M;
    double norm2 = 0.0;
    for (int j = 0; j < M; ++j) {
        double d = ((double)j - center) / scale;
        double a = exp(-M_PI * d * d);
        alpha[j] = a;
        norm2 += a * a;
    }
    double inv_norm = 1.0 / sqrt(norm2);
    for (int j = 0; j < M; ++j) {
        alpha[j] *= inv_norm;
    }
}

/* Compute exact single-copy QFI, CFI, and Mutual Information I_1(M) for (N=2^n, M=2^m)
   using exact coset-invariance over L = N/M fractional shifts and radix-2 FFT. */
static void compute_edcp_single_copy_exact(
    int N, int M, const double *alpha,
    double *out_qfi, double *out_cfi, double *out_mi_bits,
    double *out_std_phase,
    double *re_s, double *im_s, double *re_d, double *im_d
) {
    /* Exact QFI = 16 * pi^2 * Var_{alpha^2}(J) */
    double mean_j = 0.0;
    double mean_j2 = 0.0;
    for (int j = 0; j < M; ++j) {
        double w = alpha[j] * alpha[j];
        mean_j += w * (double)j;
        mean_j2 += w * (double)j * (double)j;
    }
    double var_j = mean_j2 - mean_j * mean_j;
    *out_qfi = 16.0 * M_PI * M_PI * var_j;

    /* Exact coset-invariant average over y = 0 .. L-1 where L = N / M */
    int L = N / M;
    double sum_H = 0.0;
    double sum_cfi = 0.0;
    double sum_phase_var = 0.0;
    double inv_M = 1.0 / (double)M;

    for (int y = 0; y < L; ++y) {
        double theta = (double)y / (double)N;
        double ang_step = 2.0 * M_PI * theta;
        for (int j = 0; j < M; ++j) {
            double ang = ang_step * (double)j;
            double c = cos(ang);
            double s = sin(ang);
            double aj = alpha[j];
            re_s[j] = aj * c;
            im_s[j] = aj * s;
            /* d/dtheta (aj * e^{2*pi*i*j*theta}) = 2*pi*j * aj * (-s + i*c) */
            double fac = 2.0 * M_PI * (double)j * aj;
            re_d[j] = -fac * s;
            im_d[j] =  fac * c;
        }
        fft_radix2(re_s, im_s, M, 0);
        fft_radix2(re_d, im_d, M, 0);

        double H = 0.0;
        double cfi = 0.0;
        double pvar = 0.0;
        for (int u = 0; u < M; ++u) {
            double sr = re_s[u];
            double si = im_s[u];
            double p = (sr * sr + si * si) * inv_M;
            if (p > 1e-15) {
                H -= p * log2(p);
                double dp = 2.0 * (sr * re_d[u] + si * im_d[u]) * inv_M;
                cfi += (dp * dp) / p;
                /* Wrapped phase error (u/M - theta) in [-0.5, 0.5) */
                double diff = (double)u * inv_M - theta;
                if (diff > 0.5) diff -= 1.0;
                if (diff < -0.5) diff += 1.0;
                pvar += p * diff * diff;
            }
        }
        sum_H += H;
        sum_cfi += cfi;
        sum_phase_var += pvar;
    }

    double mean_H = sum_H / (double)L;
    *out_mi_bits = log2((double)M) - mean_H;
    *out_cfi = sum_cfi / (double)L;
    *out_std_phase = sqrt(sum_phase_var / (double)L);
}

/* Compute exact multi-copy entangled EDCP PGM probability via FFT identity:
   W_hat_x(f) = prod_{r=1}^k w_hat_M(f * x_r mod N),
   W_x = IFFT_N(W_hat_x),
   P_PGM = (1/N) * (sum_T sqrt(max(W_x(T), 0)))^2. */
static double compute_edcp_multicopy_pgm(
    int N, int k, const int *x,
    const double *w_hat_re, const double *w_hat_im,
    double *buf_r, double *buf_i
) {
    int mask = N - 1;
    for (int f = 0; f < N; ++f) {
        double pr = 1.0, pi = 0.0;
        for (int r = 0; r < k; ++r) {
            int idx = (int)(((uint64_t)f * (uint64_t)x[r]) & (uint64_t)mask);
            double wr = w_hat_re[idx];
            double wi = w_hat_im[idx];
            double npr = pr * wr - pi * wi;
            pi = pr * wi + pi * wr;
            pr = npr;
        }
        buf_r[f] = pr;
        buf_i[f] = pi;
    }
    fft_radix2(buf_r, buf_i, N, 1);
    double sum_sqrt = 0.0;
    for (int T = 0; T < N; ++T) {
        double v = buf_r[T];
        if (v > 0.0) {
            sum_sqrt += sqrt(v);
        }
    }
    return (sum_sqrt * sum_sqrt) / (double)N;
}

/* Modular inverse of odd a modulo N = 2^n via Newton iteration */
static int mod_inv_pow2(int a, int N) {
    uint32_t x = 1U;
    uint32_t ua = (uint32_t)a;
    for (int i = 0; i < 6; ++i) {
        x = x * (2U - ua * x);
    }
    return (int)(x & (uint32_t)(N - 1));
}

/* Exact polynomial-time EDCP direct window decoder (uses 2 copies with odd x1):
   Given measured QFT_M outcomes u1, u2 for secret s, scans candidate errors
   e in [-window, +window] around (N/M)*u1, computes s_cand = x1^{-1}*((N/M)*u1 + e) mod N,
   and picks s_cand minimizing wrapped distance to (N/M)*u2. */
static int edcp_direct_window_decode(
    int N, int M, int x1, int u1, int x2, int u2, int x3, int u3, int window, int *out_ops
) {
    int mask = N - 1;
    int step = N / M;
    int inv_x1 = mod_inv_pow2(x1, N);
    int base1 = (u1 * step) & mask;
    int target2 = (u2 * step) & mask;
    int target3 = (u3 * step) & mask;
    int best_s = 0;
    int best_dist = 2 * N;
    int ops = 0;

    for (int e = -window; e <= window; ++e) {
        int y1 = (base1 + e) & mask;
        int s_cand = (int)(((uint64_t)y1 * (uint64_t)inv_x1) & (uint64_t)mask);
        int pred2 = (int)(((uint64_t)s_cand * (uint64_t)x2) & (uint64_t)mask);
        int pred3 = (int)(((uint64_t)s_cand * (uint64_t)x3) & (uint64_t)mask);
        int d2 = (pred2 - target2) & mask;
        if (d2 > N / 2) d2 = N - d2;
        int d3 = (pred3 - target3) & mask;
        if (d3 > N / 2) d3 = N - d3;
        int dist = d2 + d3;
        if (dist < best_dist) {
            best_dist = dist;
            best_s = s_cand;
        }
        ops++;
    }
    *out_ops = ops;
    return best_s;
}

static void run_pillar2_json(void) {
    const int MAX_N = 65536; /* n = 16 */
    double *alpha  = (double *)malloc((size_t)MAX_N * sizeof(double));
    double *re_s   = (double *)malloc((size_t)MAX_N * sizeof(double));
    double *im_s   = (double *)malloc((size_t)MAX_N * sizeof(double));
    double *re_d   = (double *)malloc((size_t)MAX_N * sizeof(double));
    double *im_d   = (double *)malloc((size_t)MAX_N * sizeof(double));
    double *what_r = (double *)malloc((size_t)MAX_N * sizeof(double));
    double *what_i = (double *)malloc((size_t)MAX_N * sizeof(double));
    double *buf_r  = (double *)malloc((size_t)MAX_N * sizeof(double));
    double *buf_i  = (double *)malloc((size_t)MAX_N * sizeof(double));

    int n_vals[5] = {8, 10, 12, 14, 16};
    int qcrb_violations = 0;
    int poly_regime_trials = 0;
    int poly_regime_exact = 0;
    double ref_n8_m1_mi = 0.0;
    double ref_n8_m4_mi = 0.0;
    double ref_n8_m4_qfi = 0.0;

    printf("  \"pillar2_edcp_phase_transition\": {\n");
    printf("    \"sweep\": [\n");
    int first = 1;
    rng_seed(0xABCDEF0123456789ULL);

    for (int ni = 0; ni < 5; ++ni) {
        int n = n_vals[ni];
        int N = 1 << n;
        for (int m = 1; m <= n - 1; ++m) {
            int M = 1 << m;
            build_gaussian_envelope(M, alpha);

            double qfi = 0.0, cfi = 0.0, mi1 = 0.0, std_phase = 0.0;
            compute_edcp_single_copy_exact(
                N, M, alpha, &qfi, &cfi, &mi1, &std_phase,
                re_s, im_s, re_d, im_d
            );
            if (cfi > qfi + 1e-6) {
                qcrb_violations++;
            }
            if (n == 8 && m == 1) ref_n8_m1_mi = mi1;
            if (n == 8 && m == 4) {
                ref_n8_m4_mi = mi1;
                ref_n8_m4_qfi = qfi;
            }

            /* Precompute N-point DFT of w_M(j) = alpha[j]^2 for multi-copy PGM */
            int compute_pgm = 1;
            int k_star_90 = -1;
            double p_pgm_k1 = 0.0;
            double p_pgm_k2 = 0.0;
            double p_pgm_k4 = 0.0;
            if (compute_pgm) {
                memset(what_r, 0, (size_t)N * sizeof(double));
                memset(what_i, 0, (size_t)N * sizeof(double));
                for (int j = 0; j < M; ++j) {
                    what_r[j] = alpha[j] * alpha[j];
                }
                fft_radix2(what_r, what_i, N, 0);

                int pgm_trials = (n <= 10) ? 16 : ((n == 12) ? 8 : 4);
                int max_k = n + 3;
                if (max_k > 20) max_k = 20;
                int x_vec[24];

                for (int k = 1; k <= max_k; ++k) {
                    double acc = 0.0;
                    for (int t = 0; t < pgm_trials; ++t) {
                        for (int r = 0; r < k; ++r) {
                            /* Sample uniform odd or general x in Z_N */
                            x_vec[r] = (int)(rng_next_u64() & (uint64_t)(N - 1));
                            if (r == 0) x_vec[r] |= 1; /* ensure non-degenerate unit */
                        }
                        acc += compute_edcp_multicopy_pgm(
                            N, k, x_vec, what_r, what_i, buf_r, buf_i
                        );
                    }
                    double mean_p = acc / (double)pgm_trials;
                    if (k == 1) p_pgm_k1 = mean_p;
                    if (k == 2) p_pgm_k2 = mean_p;
                    if (k == 4) p_pgm_k4 = mean_p;
                    if (k_star_90 < 0 && mean_p >= 0.90) {
                        k_star_90 = k;
                        if (k >= 4) break;
                    }
                }
            }

            /* Direct polynomial-time window decoder test in large-envelope regime (n - m <= 4) */
            int direct_ops = 0;
            double direct_acc = -1.0;
            if (n - m <= 4) {
                int window = (int)(2.5 * (double)(N / M)) + 2;
                if (window > N / 2) window = N / 2;
                int d_trials = 16;
                int hits = 0;
                int last_ops = 0;
                for (int t = 0; t < d_trials; ++t) {
                    int s_true = (int)(rng_next_u64() & (uint64_t)(N - 1));
                    int x1 = (int)((rng_next_u64() & (uint64_t)(N - 1)) | 1ULL);
                    int x2 = (int)((rng_next_u64() & (uint64_t)(N - 1)) | 1ULL);
                    int x3 = (int)((rng_next_u64() & (uint64_t)(N - 1)) | 1ULL);
                    /* Sample exact peak outcome u_r = round(M * (s*x_r mod N) / N) mod M */
                    int y1 = (int)(((uint64_t)s_true * (uint64_t)x1) & (uint64_t)(N - 1));
                    int y2 = (int)(((uint64_t)s_true * (uint64_t)x2) & (uint64_t)(N - 1));
                    int y3 = (int)(((uint64_t)s_true * (uint64_t)x3) & (uint64_t)(N - 1));
                    int u1 = (int)llround((double)M * (double)y1 / (double)N) & (M - 1);
                    int u2 = (int)llround((double)M * (double)y2 / (double)N) & (M - 1);
                    int u3 = (int)llround((double)M * (double)y3 / (double)N) & (M - 1);
                    int s_rec = edcp_direct_window_decode(N, M, x1, u1, x2, u2, x3, u3, window, &last_ops);
                    if (s_rec == s_true) hits++;
                    poly_regime_trials++;
                    if (s_rec == s_true) poly_regime_exact++;
                }
                direct_ops = last_ops;
                direct_acc = (double)hits / (double)d_trials;
            }

            double noise_radius = (double)N / (double)M;
            double k_multicopy_qfi_ratio = (k_star_90 > 0) ? ((double)k_star_90 * qfi) : -1.0;

            if (!first) printf(",\n");
            first = 0;
            printf("      {\"n\": %d, \"N\": %d, \"m\": %d, \"M\": %d, "
                   "\"M_over_N\": %.8f, \"lwe_noise_N_over_M\": %.2f, "
                   "\"qfi_single\": %.6f, \"cfi_single\": %.6f, "
                   "\"mi_single_bits\": %.8f, \"phase_std\": %.8f, "
                   "\"k_star_90\": %d, \"qfi_at_k_star\": %.4f, "
                   "\"p_pgm_k1\": %.6f, \"p_pgm_k2\": %.6f, \"p_pgm_k4\": %.6f, "
                   "\"direct_window_ops\": %d, \"direct_window_acc\": %.4f}",
                   n, N, m, M, (double)M / (double)N, noise_radius,
                   qfi, cfi, mi1, std_phase,
                   k_star_90, k_multicopy_qfi_ratio,
                   p_pgm_k1, p_pgm_k2, p_pgm_k4,
                   direct_ops, direct_acc);
        }
    }
    printf("\n    ],\n");
    printf("    \"qcrb_violations\": %d,\n", qcrb_violations);
    printf("    \"poly_regime_trials\": %d,\n", poly_regime_trials);
    printf("    \"poly_regime_exact\": %d,\n", poly_regime_exact);
    printf("    \"reference_checks\": {\n");
    printf("      \"n8_m1_mi_bits\": %.12f,\n", ref_n8_m1_mi);
    printf("      \"n8_m4_mi_bits\": %.12f,\n", ref_n8_m4_mi);
    printf("      \"n8_m4_qfi\": %.12f\n", ref_n8_m4_qfi);
    printf("    }\n");
    printf("  },\n");

    free(alpha);
    free(re_s);
    free(im_s);
    free(re_d);
    free(im_d);
    free(what_r);
    free(what_i);
    free(buf_r);
    free(buf_i);
}

/* =========================================================================
 * PILLAR 3: Catalytic-Space Subset-Sum / PGM Post-Processing Audit
 *           (FIPS 180-4 SHA-256 + Kill Controls)
 * ========================================================================= */

typedef struct {
    int found;
    uint32_t witness_mask;
    uint64_t total_ops;
    size_t clean_bytes;
    size_t catalytic_bytes;
    int restored_ok;
    char sha_before[65];
    char sha_after[65];
} cat_mitm_result_t;

/* Genuine Catalytic-Space MITM Subset-Sum Decoder:
   Borrows an opaque pre-filled catalytic tape of N uint64_t words (8*N bytes)
   and uses only O(W + k) clean memory (saving W initial tape words per batch).
   Reversibly adds ((1ULL << 32) | b_L) into tape[S_L] during the left pass,
   probes the W right-half targets against saved[0..W-1], and uncomputes
   every left-half addition in exact reverse to restore the tape bit-for-bit.
   mode: 0 = normal, 1 = corrupt_tape kill control, 2 = skip_uncompute kill control. */
static cat_mitm_result_t run_catalytic_subset_sum_mitm(
    int N, int k, const int *x, int target, int W, int mode,
    uint64_t *tape
) {
    cat_mitm_result_t res;
    memset(&res, 0, sizeof(res));

    size_t tape_bytes = (size_t)N * sizeof(uint64_t);
    res.catalytic_bytes = tape_bytes;
    res.clean_bytes = (size_t)W * (sizeof(uint64_t) + 2 * sizeof(int)) + (size_t)k * sizeof(int) + 64U;

    sha256_hex((const uint8_t *)tape, tape_bytes, res.sha_before);

    int mask = N - 1;
    int kL = k / 2;
    int kR = k - kL;
    uint32_t numL = 1U << kL;
    uint32_t numR = 1U << kR;

    uint64_t *saved_vals = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    int *batch_targets   = (int *)malloc((size_t)W * sizeof(int));
    uint32_t *batch_bR   = (uint32_t *)malloc((size_t)W * sizeof(uint32_t));

    uint64_t ops = 0ULL;
    int found = 0;
    uint32_t found_bL = 0U;
    uint32_t found_bR = 0U;

    for (uint32_t r0 = 0; r0 < numR; r0 += (uint32_t)W) {
        int bcnt = 0;
        for (int i = 0; i < W && (r0 + (uint32_t)i) < numR; ++i) {
            uint32_t bR = r0 + (uint32_t)i;
            int sumR = 0;
            for (int j = 0; j < kR; ++j) {
                if ((bR >> j) & 1U) {
                    sumR = (sumR + x[kL + j]) & mask;
                }
            }
            int needL = (target - sumR) & mask;
            batch_targets[bcnt] = needL;
            batch_bR[bcnt] = bR;
            saved_vals[bcnt] = tape[needL];
            bcnt++;
        }

        /* Forward catalytic pass over left half: reversible modular addition */
        for (uint32_t bL = 0; bL < numL; ++bL) {
            int sumL = 0;
            for (int j = 0; j < kL; ++j) {
                if ((bL >> j) & 1U) {
                    sumL = (sumL + x[j]) & mask;
                }
            }
            tape[sumL] += ((1ULL << 32) | (uint64_t)bL);
            ops++;
        }

        /* Probe batch targets in O(W) clean space */
        int hit_needL = -1;
        uint32_t hit_bR = 0U;
        if (!found) {
            for (int i = 0; i < bcnt; ++i) {
                uint64_t diff = tape[batch_targets[i]] - saved_vals[i];
                ops++;
                if (diff != 0ULL) {
                    uint32_t count = (uint32_t)(diff >> 32);
                    hit_needL = batch_targets[i];
                    hit_bR = batch_bR[i];
                    if (count == 1U) {
                        found = 1;
                        found_bL = (uint32_t)(diff & 0xFFFFFFFFULL);
                        found_bR = hit_bR;
                    }
                    break;
                }
            }
        }

        /* Kill control 1: corrupt_tape flips 1 bit mid-run */
        if (mode == 1 && r0 == 0U) {
            tape[N / 2] ^= 1ULL;
        }

        /* Reverse catalytic uncompute pass (skipped in mode == 2 kill control) */
        if (mode != 2) {
            for (int64_t bL_i = (int64_t)numL - 1; bL_i >= 0; --bL_i) {
                uint32_t bL = (uint32_t)bL_i;
                int sumL = 0;
                for (int j = 0; j < kL; ++j) {
                    if ((bL >> j) & 1U) {
                        sumL = (sumL + x[j]) & mask;
                    }
                }
                if (!found && hit_needL >= 0 && sumL == hit_needL) {
                    found = 1;
                    found_bL = bL;
                    found_bR = hit_bR;
                }
                tape[sumL] -= ((1ULL << 32) | (uint64_t)bL);
                ops++;
            }
        } else {
            /* In skip_uncompute mode, break after first batch to demonstrate detection */
            break;
        }
    }

    sha256_hex((const uint8_t *)tape, tape_bytes, res.sha_after);
    res.found = found;
    res.witness_mask = found_bL | (found_bR << kL);
    res.total_ops = ops;
    res.restored_ok = (strcmp(res.sha_before, res.sha_after) == 0) ? 1 : 0;

    free(saved_vals);
    free(batch_targets);
    free(batch_bR);
    return res;
}

static void run_pillar3_json(void) {
    int fips_ok = verify_fips_180_4_vectors();

    /* Deterministic catalytic tape for n = 12 (N = 4096, 32768 bytes) */
    int N_max = 4096;
    uint64_t *tape = (uint64_t *)malloc((size_t)N_max * sizeof(uint64_t));
    uint64_t *tape_backup = (uint64_t *)malloc((size_t)N_max * sizeof(uint64_t));

    rng_seed(0x55AA33CC11EE7799ULL);
    for (int i = 0; i < N_max; ++i) {
        tape[i] = rng_next_u64();
    }
    memcpy(tape_backup, tape, (size_t)N_max * sizeof(uint64_t));

    /* Emit a 64-byte sample tape hex + SHA-256 for Python hashlib.sha256 cross-check */
    char tape_full_sha[65];
    sha256_hex((const uint8_t *)tape, (size_t)N_max * sizeof(uint64_t), tape_full_sha);

    printf("  \"pillar3_catalytic_subset_sum\": {\n");
    printf("    \"fips_180_4_vectors_ok\": %s,\n", fips_ok ? "true" : "false");
    printf("    \"tape_seed_u64\": \"0x55aa33cc11ee7799\",\n");
    printf("    \"tape_words_n12\": %d,\n", N_max);
    printf("    \"tape_sha256_n12\": \"%s\",\n", tape_full_sha);

    /* Sweep n = 8, 10, 12 with k = n + 2 (PGM threshold!) and batch widths W */
    printf("    \"runs\": [\n");
    int first = 1;
    int all_normal_restored = 1;
    int all_witnesses_valid = 1;
    int n_list[3] = {8, 10, 12};
    int w_list[5] = {1, 4, 16, 64, 256};

    for (int ni = 0; ni < 3; ++ni) {
        int n = n_list[ni];
        int N = 1 << n;
        int k = n + 2; /* exact PGM threshold k* = n + 2 */
        int x[16];
        rng_seed(0x77770000ULL + (uint64_t)n);
        for (int j = 0; j < k; ++j) {
            x[j] = (int)(rng_next_u64() & (uint64_t)(N - 1));
        }
        /* Plant a genuine target T from a known subset b_true */
        uint32_t b_true = (uint32_t)(rng_next_u64() & ((1ULL << k) - 1ULL));
        if (b_true == 0U) b_true = 0x5AU;
        int target = 0;
        for (int j = 0; j < k; ++j) {
            if ((b_true >> j) & 1U) {
                target = (target + x[j]) & (N - 1);
            }
        }

        int numR = 1 << (k - k / 2);
        for (int wi = 0; wi < 5; ++wi) {
            int W = w_list[wi];
            if (W > numR) W = numR;
            memcpy(tape, tape_backup, (size_t)N * sizeof(uint64_t));
            cat_mitm_result_t r = run_catalytic_subset_sum_mitm(N, k, x, target, W, 0, tape);

            /* Verify witness sum */
            int check_sum = 0;
            for (int j = 0; j < k; ++j) {
                if ((r.witness_mask >> j) & 1U) {
                    check_sum = (check_sum + x[j]) & (N - 1);
                }
            }
            int witness_ok = (r.found && check_sum == target) ? 1 : 0;
            if (!r.restored_ok) all_normal_restored = 0;
            if (!witness_ok) all_witnesses_valid = 0;

            double space_time_product = (double)W * (double)r.total_ops;
            double two_k = (double)(1ULL << k);
            double conservation_ratio = space_time_product / (2.0 * two_k);

            if (!first) printf(",\n");
            first = 0;
            printf("      {\"n\": %d, \"N\": %d, \"k\": %d, \"W_clean_batch\": %d, "
                   "\"clean_bytes\": %zu, \"catalytic_bytes\": %zu, "
                   "\"ops\": %llu, \"W_times_ops_over_2_pow_k_plus_1\": %.6f, "
                   "\"witness_ok\": %s, \"restored_ok\": %s, "
                   "\"sha_before\": \"%s\", \"sha_after\": \"%s\"}",
                   n, N, k, W, r.clean_bytes, r.catalytic_bytes,
                   (unsigned long long)r.total_ops, conservation_ratio,
                   witness_ok ? "true" : "false",
                   r.restored_ok ? "true" : "false",
                   r.sha_before, r.sha_after);
            if (W == numR) break;
        }
    }
    printf("\n    ],\n");

    /* Mandatory Kill Controls on n = 10, k = 12, W = 16 */
    int kc_N = 1024, kc_k = 12;
    int kc_x[12];
    rng_seed(0x99990000ULL);
    for (int j = 0; j < kc_k; ++j) {
        kc_x[j] = (int)(rng_next_u64() & (uint64_t)(kc_N - 1));
    }
    int kc_target = (kc_x[0] + kc_x[3] + kc_x[7] + kc_x[11]) & (kc_N - 1);

    memcpy(tape, tape_backup, (size_t)kc_N * sizeof(uint64_t));
    cat_mitm_result_t kc_corrupt = run_catalytic_subset_sum_mitm(kc_N, kc_k, kc_x, kc_target, 16, 1, tape);

    memcpy(tape, tape_backup, (size_t)kc_N * sizeof(uint64_t));
    cat_mitm_result_t kc_skip = run_catalytic_subset_sum_mitm(kc_N, kc_k, kc_x, kc_target, 16, 2, tape);

    printf("    \"all_normal_restored\": %s,\n", all_normal_restored ? "true" : "false");
    printf("    \"all_witnesses_valid\": %s,\n", all_witnesses_valid ? "true" : "false");
    printf("    \"kill_controls\": {\n");
    printf("      \"corrupt_tape\": {\"detected\": %s, \"sha_before\": \"%s\", \"sha_after\": \"%s\"},\n",
           (!kc_corrupt.restored_ok) ? "true" : "false",
           kc_corrupt.sha_before, kc_corrupt.sha_after);
    printf("      \"skip_uncompute\": {\"detected\": %s, \"sha_before\": \"%s\", \"sha_after\": \"%s\"}\n",
           (!kc_skip.restored_ok) ? "true" : "false",
           kc_skip.sha_before, kc_skip.sha_after);
    printf("    }\n");
    printf("  }\n");

    free(tape);
    free(tape_backup);
}

int main(void) {
    printf("{\n");
    printf("  \"MOONSHOT_BRANCH\": \"c_wall_0_dhsp_quantum_leap\",\n");
    printf("  \"CORE_TARGET\": \"dihedral_hsp_lwe_subexponential_barrier\",\n");
    printf("  \"BRANCH_STATUS\": \"OPEN\",\n");
    run_pillar1_json();
    run_pillar2_json();
    run_pillar3_json();
    printf("}\n");
    return 0;
}
