/*
 * Pillar 3: Catalytic-Space Radix-q Multi-D QFT & Dihedral Phase Evaluator
 * Uses an opaque 4,096-byte SplitMix64 catalytic tape verified bit-exact by C99 FIPS 180-4 SHA-256.
 * Performs reversible Buhrman-style modular catalytic register borrowing (mod 2^64 fixed-point)
 * to evaluate multi-D QFT dual amplitudes over Z_q^d (d = 2..5, q in {7, 11, 13}) and dihedral
 * coset-phase sums using O(d * q) clean workspace instead of O(q^d) full statevector storage.
 *
 * Mandatory Kill Controls:
 *   --kill-corrupt-tape    : flips 1 bit in the catalytic tape after execution -> exits rc=2
 *   --kill-skip-uncompute  : skips catalytic register uncomputation -> exits rc=3
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI_VAL 3.141592653589793238462643383279502884
#define TAPE_BYTES 4096
#define TAPE_WORDS (TAPE_BYTES / 8)
#define FP_SCALE 70368744177664.0 /* 2^46 exact fixed-point scale */

/* ---------------- FIPS 180-4 SHA-256 ---------------- */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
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

static void sha256_init(Sha256Ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(Sha256Ctx *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    ctx->data[i++] = 0x80u;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00u;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00u;
    for (int j = 7; j >= 0; --j) {
        ctx->data[56 + (7 - j)] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xffu);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; ++j) {
        hash[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xffu);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xffu);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xffu);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xffu);
    }
}

static void sha256_hex(const uint8_t *buf, size_t len, char out_hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    Sha256Ctx ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, buf, len);
    sha256_final(&ctx, digest);
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2] = HEX[(digest[i] >> 4) & 0xf];
        out_hex[i * 2 + 1] = HEX[digest[i] & 0xf];
    }
    out_hex[64] = '\0';
}

/* ---------------- SplitMix64 Opaque Catalytic Tape ---------------- */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_catalytic_tape(uint8_t tape[TAPE_BYTES], uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < TAPE_WORDS; ++i) {
        uint64_t w = splitmix64_next(&s);
        for (int b = 0; b < 8; ++b) {
            tape[i * 8 + (size_t)b] = (uint8_t)((w >> (b * 8)) & 0xffu);
        }
    }
}

static uint64_t tape_read_u64(const uint8_t *tape, size_t word_idx) {
    uint64_t w = 0;
    for (int b = 0; b < 8; ++b) {
        w |= ((uint64_t)tape[word_idx * 8 + (size_t)b]) << (b * 8);
    }
    return w;
}

static void tape_write_u64(uint8_t *tape, size_t word_idx, uint64_t w) {
    for (int b = 0; b < 8; ++b) {
        tape[word_idx * 8 + (size_t)b] = (uint8_t)((w >> (b * 8)) & 0xffu);
    }
}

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

/*
 * Catalytic-space radix-q 1D QFT slice evaluator using Buhrman modular register borrowing:
 * Given a 1D unnormalized Gaussian axis f_j(x) = exp(-pi * r^2 / sigma^2),
 * computes both the 1D normalization Z_j = sum_x f_j(x)^2 and the 1D Fourier mode
 * F_j(u_j) = (1/sqrt(q)) * sum_x f_j(x) * exp(-2*pi*i*u_j*x/q)
 * by accumulating directly onto opaque catalytic tape registers mod 2^64,
 * extracting into clean registers, and uncomputing the tape bit-exact.
 */
static void catalytic_1d_slice(
    uint8_t *tape, size_t base_slot, int q, double sigma, int shift_j, int u_j,
    int skip_uncompute, double *out_re, double *out_im, double *out_norm2
) {
    double inv_sqrt_q = 1.0 / sqrt((double)q);

    /* Three catalytic tape registers: re_acc, im_acc, norm_acc */
    uint64_t r_re = 0ULL - tape_read_u64(tape, base_slot + 0);
    uint64_t r_im = 0ULL - tape_read_u64(tape, base_slot + 1);
    uint64_t r_n2 = 0ULL - tape_read_u64(tape, base_slot + 2);

    /* Forward accumulation directly onto opaque catalytic tape words */
    for (int x = 0; x < q; ++x) {
        int r = centered_mod(x - shift_j, q);
        double fx = exp(-PI_VAL * (double)(r * r) / (sigma * sigma));
        double ang = -2.0 * PI_VAL * (double)(u_j * x) / (double)q;
        int64_t dre = (int64_t)llround(fx * cos(ang) * inv_sqrt_q * FP_SCALE);
        int64_t dim = (int64_t)llround(fx * sin(ang) * inv_sqrt_q * FP_SCALE);
        int64_t dn2 = (int64_t)llround(fx * fx * FP_SCALE);

        tape_write_u64(tape, base_slot + 0, tape_read_u64(tape, base_slot + 0) + (uint64_t)dre);
        tape_write_u64(tape, base_slot + 1, tape_read_u64(tape, base_slot + 1) + (uint64_t)dim);
        tape_write_u64(tape, base_slot + 2, tape_read_u64(tape, base_slot + 2) + (uint64_t)dn2);
    }

    /* Extract exact clean sums */
    r_re += tape_read_u64(tape, base_slot + 0);
    r_im += tape_read_u64(tape, base_slot + 1);
    r_n2 += tape_read_u64(tape, base_slot + 2);

    /* Exact bit-level uncomputation of catalytic tape words */
    if (!skip_uncompute) {
        tape_write_u64(tape, base_slot + 0, tape_read_u64(tape, base_slot + 0) - r_re);
        tape_write_u64(tape, base_slot + 1, tape_read_u64(tape, base_slot + 1) - r_im);
        tape_write_u64(tape, base_slot + 2, tape_read_u64(tape, base_slot + 2) - r_n2);
    }

    *out_re = (double)(int64_t)r_re / FP_SCALE;
    *out_im = (double)(int64_t)r_im / FP_SCALE;
    *out_norm2 = (double)(int64_t)r_n2 / FP_SCALE;
}

static void catalytic_multi_d_qft_eval(
    uint8_t *tape, int d, int q, double ratio, const int *shift, const int *u_vec,
    int skip_uncompute, double *out_re, double *out_im
) {
    double sigma = ratio * (double)q;
    double prod_re = 1.0;
    double prod_im = 0.0;
    double prod_n2 = 1.0;

    for (int j = 0; j < d; ++j) {
        double sre = 0.0, sim = 0.0, sn2 = 0.0;
        catalytic_1d_slice(tape, (size_t)(j * 3), q, sigma, shift[j], u_vec[j],
                           skip_uncompute, &sre, &sim, &sn2);
        double nre = prod_re * sre - prod_im * sim;
        double nim = prod_re * sim + prod_im * sre;
        prod_re = nre;
        prod_im = nim;
        prod_n2 *= sn2;
    }

    double inv_norm = 1.0 / sqrt(prod_n2);
    *out_re = prod_re * inv_norm;
    *out_im = prod_im * inv_norm;
}

/* Full statevector reference for 100% exactness cross-check */
static void full_statevector_qft_eval(
    int d, int q, double ratio, const int *shift, const int *u_vec,
    double *out_re, double *out_im
) {
    size_t N = ipow_sz(q, d);
    double sigma = ratio * (double)q;
    double *re = (double *)malloc(N * sizeof(double));
    double *im = (double *)malloc(N * sizeof(double));
    if (!re || !im) exit(1);

    double norm2 = 0.0;
    for (size_t idx = 0; idx < N; ++idx) {
        size_t tmp = idx;
        double r2 = 0.0;
        for (int j = 0; j < d; ++j) {
            int c = (int)(tmp % (size_t)q);
            tmp /= (size_t)q;
            int r = centered_mod(c - shift[j], q);
            r2 += (double)(r * r);
        }
        double fx = exp(-PI_VAL * r2 / (sigma * sigma));
        re[idx] = fx;
        im[idx] = 0.0;
        norm2 += fx * fx;
    }
    double inv_norm = 1.0 / sqrt(norm2);
    double inv_sqrt_N = 1.0 / sqrt((double)N);
    double acc_re = 0.0;
    double acc_im = 0.0;
    for (size_t idx = 0; idx < N; ++idx) {
        size_t tmp = idx;
        int dot = 0;
        for (int j = 0; j < d; ++j) {
            int c = (int)(tmp % (size_t)q);
            tmp /= (size_t)q;
            dot += c * u_vec[j];
        }
        double ang = -2.0 * PI_VAL * (double)(dot % q) / (double)q;
        double a = re[idx] * inv_norm * inv_sqrt_N;
        acc_re += a * cos(ang);
        acc_im += a * sin(ang);
    }

    *out_re = acc_re;
    *out_im = acc_im;
    free(re);
    free(im);
}

/* Catalytic dihedral coset-phase evaluator over k registers in D_{2^n} */
static void catalytic_dihedral_phase_eval(
    uint8_t *tape, size_t base_slot, int n, int k, uint32_t secret_s,
    const uint32_t *y, int skip_uncompute,
    double *out_re, double *out_im, double *out_ref_err
) {
    uint32_t N = 1u << n;
    uint32_t mask = N - 1u;
    uint32_t M = 1u << k;
    double inv_M = 1.0 / (double)M;

    uint64_t r_re = 0ULL - tape_read_u64(tape, base_slot + 0);
    uint64_t r_im = 0ULL - tape_read_u64(tape, base_slot + 1);

    double ref_re = 0.0;
    double ref_im = 0.0;

    for (uint32_t b = 0; b < M; ++b) {
        uint32_t ssum = 0;
        for (int j = 0; j < k; ++j) {
            if ((b >> j) & 1u) ssum = (ssum + y[j]) & mask;
        }
        double ang = 2.0 * PI_VAL * (double)((secret_s * ssum) & mask) / (double)N;
        double c = cos(ang) * inv_M;
        double s = sin(ang) * inv_M;
        ref_re += c;
        ref_im += s;

        int64_t dre = (int64_t)llround(c * FP_SCALE);
        int64_t dim = (int64_t)llround(s * FP_SCALE);
        tape_write_u64(tape, base_slot + 0, tape_read_u64(tape, base_slot + 0) + (uint64_t)dre);
        tape_write_u64(tape, base_slot + 1, tape_read_u64(tape, base_slot + 1) + (uint64_t)dim);
    }

    r_re += tape_read_u64(tape, base_slot + 0);
    r_im += tape_read_u64(tape, base_slot + 1);

    if (!skip_uncompute) {
        tape_write_u64(tape, base_slot + 0, tape_read_u64(tape, base_slot + 0) - r_re);
        tape_write_u64(tape, base_slot + 1, tape_read_u64(tape, base_slot + 1) - r_im);
    }

    *out_re = (double)(int64_t)r_re / FP_SCALE;
    *out_im = (double)(int64_t)r_im / FP_SCALE;
    double dr = *out_re - ref_re;
    double di = *out_im - ref_im;
    *out_ref_err = sqrt(dr * dr + di * di);
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt = 1;
        if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip_uncompute = 1;
    }

    const uint64_t tape_seed = 0x202612170000cafeULL;
    uint8_t tape[TAPE_BYTES];
    init_catalytic_tape(tape, tape_seed);

    char sha_before[65];
    char sha_after[65];
    sha256_hex(tape, TAPE_BYTES, sha_before);

    const int qs[3] = {7, 11, 13};
    const double ratio = 0.20;
    double max_amp_err = 0.0;

    printf("{\n");
    printf("  \"pillar\": \"pillar3_catalytic_qft_dhsp\",\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"tape_seed_hex\": \"0x%016llx\",\n", (unsigned long long)tape_seed);
    printf("  \"sha256_before\": \"%s\",\n", sha_before);
    printf("  \"qft_compression_records\": [\n");

    int first = 1;
    for (int qi = 0; qi < 3; ++qi) {
        int q = qs[qi];
        for (int d = 2; d <= 5; ++d) {
            int shift[8], u_vec[8];
            for (int j = 0; j < d; ++j) {
                shift[j] = (j + 1) % q;
                u_vec[j] = 1; /* fundamental dual mode (1, ..., 1) */
            }
            double cat_re = 0.0, cat_im = 0.0;
            double ref_re = 0.0, ref_im = 0.0;
            catalytic_multi_d_qft_eval(tape, d, q, ratio, shift, u_vec,
                                       kill_skip_uncompute, &cat_re, &cat_im);
            full_statevector_qft_eval(d, q, ratio, shift, u_vec, &ref_re, &ref_im);

            double dr = cat_re - ref_re;
            double di = cat_im - ref_im;
            double amp_err = sqrt(dr * dr + di * di);
            if (amp_err > max_amp_err) max_amp_err = amp_err;

            size_t full_bytes = ipow_sz(q, d) * 16; /* 2 doubles per complex amplitude */
            size_t clean_bytes = (size_t)(d * 3 + 8) * 8; /* O(d) clean registers */
            double compression = (double)full_bytes / (double)clean_bytes;

            if (!first) printf(",\n");
            first = 0;
            printf(
                "    {\"d\": %d, \"q\": %d, \"full_statevector_bytes\": %zu, "
                "\"clean_workspace_bytes\": %zu, \"compression_ratio\": %.2f, "
                "\"cat_amp\": [%.12e, %.12e], \"ref_amp\": [%.12e, %.12e], "
                "\"amp_abs_err\": %.3e}",
                d, q, full_bytes, clean_bytes, compression,
                cat_re, cat_im, ref_re, ref_im, amp_err
            );
        }
    }

    /* Dihedral coset-phase catalytic evaluation (n=12, k=8) */
    const uint32_t dhsp_y[8] = {19u, 71u, 233u, 509u, 1021u, 1777u, 2503u, 3331u};
    double dhsp_re = 0.0, dhsp_im = 0.0, dhsp_err = 0.0;
    catalytic_dihedral_phase_eval(tape, 64, 12, 8, 1337u, dhsp_y,
                                  kill_skip_uncompute, &dhsp_re, &dhsp_im, &dhsp_err);
    if (dhsp_err > max_amp_err) max_amp_err = dhsp_err;

    if (kill_corrupt) {
        tape[2048] ^= 0x01u; /* flip 1 bit in catalytic tape */
    }

    sha256_hex(tape, TAPE_BYTES, sha_after);
    int restored = (strcmp(sha_before, sha_after) == 0);

    printf("\n  ],\n");
    printf("  \"dihedral_phase_eval\": {\n");
    printf("    \"n\": 12, \"k\": 8, \"secret_s\": 1337,\n");
    printf("    \"cat_phase_avg\": [%.12e, %.12e], \"abs_err\": %.3e\n",
           dhsp_re, dhsp_im, dhsp_err);
    printf("  },\n");
    printf("  \"sha256_after\": \"%s\",\n", sha_after);
    printf("  \"tape_restored_bit_exact\": %s,\n", restored ? "true" : "false");
    printf("  \"max_amp_abs_err\": %.3e,\n", max_amp_err);
    printf("  \"kill_corrupt_tape\": %s,\n", kill_corrupt ? "true" : "false");
    printf("  \"kill_skip_uncompute\": %s\n", kill_skip_uncompute ? "true" : "false");
    printf("}\n");

    if (!restored) {
        if (kill_corrupt) return 2;
        if (kill_skip_uncompute) return 3;
        return 4;
    }
    return 0;
}
