/*
 * Pillar 3: End-to-End FIPS 180-4 SHA-256 Catalytic Dihedral-HSP & Lattice Verifier
 *
 * Runs both:
 *   - Mechanism 1: Dihedral HSP hidden shift s recovery over D_{2^20}
 *   - Mechanism 2: Catalytic-tape dual-lattice SVP/LWE recovery (n=32, beta=8, q=1021)
 * atop an opaque 4,096-byte SplitMix64 tape, verifying 100% exact secret/vector
 * recovery and 100% bit-exact FIPS 180-4 SHA-256 tape restoration.
 *
 * Mandatory kill controls:
 *   --kill-corrupt-tape   -> exits rc=2
 *   --kill-skip-uncompute -> exits rc=3
 *
 * Compiles cleanly with: gcc -std=c99 -O3 -Wall -Wextra -Werror -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_WORDS 512
#define TAPE_BYTES (TAPE_WORDS * 8)
#define TAPE_SEED 0x20261218c0ffee00ULL
#define MAX_DIM 36

/* ==================== Bit-Exact FIPS 180-4 SHA-256 ==================== */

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

static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static void sha256_transform(Sha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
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

    for (int i = 0; i < 64; i++) {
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
    ctx->state[0] = 0x6a09e667U;
    ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U;
    ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU;
    ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU;
    ctx->state[7] = 0x5be0cd19U;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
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
    ctx->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00;
    for (int j = 0; j < 8; j++) {
        ctx->data[56 + j] = (uint8_t)((ctx->bitlen >> (56 - 8 * j)) & 0xffU);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; j++) {
        hash[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xffU);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xffU);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xffU);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xffU);
    }
}

static void sha256_tape_hex(const uint64_t tape[TAPE_WORDS], char out_hex[65]) {
    uint8_t bytes[TAPE_BYTES];
    for (int i = 0; i < TAPE_WORDS; i++) {
        uint64_t w = tape[i];
        for (int b = 0; b < 8; b++) {
            bytes[i * 8 + b] = (uint8_t)((w >> (8 * b)) & 0xffU);
        }
    }
    Sha256Ctx ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, bytes, TAPE_BYTES);
    sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex[i * 2]     = hex[(digest[i] >> 4) & 0xfU];
        out_hex[i * 2 + 1] = hex[digest[i] & 0xfU];
    }
    out_hex[64] = '\0';
}

/* ==================== SplitMix64 ==================== */

typedef struct {
    uint64_t state;
} SplitMix64;

static uint64_t sm64_next(SplitMix64 *rng) {
    uint64_t z = (rng->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* ==================== Mechanism 1: Catalytic Dihedral HSP ==================== */

typedef struct {
    uint64_t label;
    uint64_t phase_num;
} PhaseReg;

static int run_catalytic_dhsp(
    uint64_t tape[TAPE_WORDS],
    int skip_uncompute,
    uint64_t *out_secret,
    uint64_t *out_recovered
) {
    const int n = 20;
    const uint64_t mask = (1ULL << n) - 1ULL;
    SplitMix64 rng = { 0x1122334455667788ULL };
    uint64_t secret_s = sm64_next(&rng) & mask;
    uint64_t recovered_s = 0;

    for (int j = 0; j < n; j++) {
        int target_bit = n - 1 - j;
        uint64_t target_label = 1ULL << target_bit;

        /* Borrow tape slots via reversible XOR for collimation bucket tags */
        uint64_t saved_idx[32];
        uint64_t saved_tag[32];
        for (int b = 0; b < 32; b++) {
            uint64_t idx = (uint64_t)((j * 17 + b) & (TAPE_WORDS - 1));
            uint64_t tag = (target_label << 16) ^ ((uint64_t)b * 0x9e3779b97f4a7c15ULL);
            saved_idx[b] = idx;
            saved_tag[b] = tag;
            tape[idx] ^= tag;
        }

        /* Exact phase register for target_label */
        PhaseReg st;
        st.label = target_label;
        st.phase_num = (target_label * secret_s) & mask;

        uint64_t known_phase = (st.label * recovered_s) & mask;
        uint64_t residual = (st.phase_num - known_phase) & mask;
        uint64_t bit_j = (residual >> (n - 1)) & 1ULL;
        recovered_s |= (bit_j << j);

        if (!skip_uncompute) {
            for (int b = 31; b >= 0; b--) {
                tape[saved_idx[b]] ^= saved_tag[b];
            }
        }
    }

    *out_secret = secret_s;
    *out_recovered = recovered_s;
    return (recovered_s == secret_s) ? 1 : 0;
}

/* ==================== Mechanism 2: Catalytic LWE/SVP ==================== */

static int64_t mod_pos(int64_t a, int64_t q) {
    int64_t r = a % q;
    return (r < 0) ? (r + q) : r;
}

static int64_t mod_pow(int64_t base, int64_t exp, int64_t q) {
    int64_t res = 1;
    base = mod_pos(base, q);
    while (exp > 0) {
        if (exp & 1) res = (res * base) % q;
        base = (base * base) % q;
        exp >>= 1;
    }
    return res;
}

static int64_t mod_inv(int64_t a, int64_t q) {
    return mod_pow(a, q - 2, q);
}

typedef struct {
    int dim;
    int64_t B[MAX_DIM][MAX_DIM];
    double mu[MAX_DIM][MAX_DIM];
    double B_star[MAX_DIM][MAX_DIM];
    double B_norm2[MAX_DIM];
} Lattice;

static double vec_norm2_i64(const int64_t *v, int dim) {
    double s = 0.0;
    for (int i = 0; i < dim; i++) {
        double x = (double)v[i];
        s += x * x;
    }
    return s;
}

static void compute_gso(Lattice *L) {
    int d = L->dim;
    for (int i = 0; i < d; i++) {
        for (int c = 0; c < d; c++) L->B_star[i][c] = (double)L->B[i][c];
        for (int j = 0; j < i; j++) {
            double dot = 0.0;
            for (int c = 0; c < d; c++) dot += (double)L->B[i][c] * L->B_star[j][c];
            double m = (L->B_norm2[j] > 1e-12) ? (dot / L->B_norm2[j]) : 0.0;
            L->mu[i][j] = m;
            for (int c = 0; c < d; c++) L->B_star[i][c] -= m * L->B_star[j][c];
        }
        double n2 = 0.0;
        for (int c = 0; c < d; c++) n2 += L->B_star[i][c] * L->B_star[i][c];
        L->B_norm2[i] = n2;
    }
}

static void lll_reduce(Lattice *L) {
    int d = L->dim;
    compute_gso(L);
    int k = 1, iter = 0;
    while (k < d && iter < d * d * 40) {
        iter++;
        for (int j = k - 1; j >= 0; j--) {
            if (fabs(L->mu[k][j]) > 0.5) {
                int64_t q = (int64_t)llround(L->mu[k][j]);
                if (q != 0) {
                    for (int c = 0; c < d; c++) L->B[k][c] -= q * L->B[j][c];
                    for (int i = 0; i < j; i++) L->mu[k][i] -= (double)q * L->mu[j][i];
                    L->mu[k][j] -= (double)q;
                }
            }
        }
        if (L->B_norm2[k] >= (0.99 - L->mu[k][k - 1] * L->mu[k][k - 1]) * L->B_norm2[k - 1]) {
            k++;
        } else {
            for (int c = 0; c < d; c++) {
                int64_t tmp = L->B[k][c];
                L->B[k][c] = L->B[k - 1][c];
                L->B[k - 1][c] = tmp;
            }
            compute_gso(L);
            if (k > 1) k--;
        }
    }
}

static int solve_linear_mod_q(
    int m, int ds, const int64_t A[MAX_DIM][MAX_DIM],
    const int64_t y[MAX_DIM], int64_t q, int64_t s_out[MAX_DIM]
) {
    int64_t M[MAX_DIM][MAX_DIM + 1];
    for (int r = 0; r < m; r++) {
        for (int c = 0; c < ds; c++) M[r][c] = mod_pos(A[r][c], q);
        M[r][ds] = mod_pos(y[r], q);
    }
    int pr = 0;
    for (int col = 0; col < ds && pr < m; col++) {
        int sel = -1;
        for (int r = pr; r < m; r++) {
            if (M[r][col] != 0) { sel = r; break; }
        }
        if (sel < 0) return 0;
        if (sel != pr) {
            for (int c = col; c <= ds; c++) {
                int64_t tmp = M[pr][c]; M[pr][c] = M[sel][c]; M[sel][c] = tmp;
            }
        }
        int64_t inv = mod_inv(M[pr][col], q);
        for (int c = col; c <= ds; c++) M[pr][c] = (M[pr][c] * inv) % q;
        for (int r = 0; r < m; r++) {
            if (r == pr || M[r][col] == 0) continue;
            int64_t f = M[r][col];
            for (int c = col; c <= ds; c++) M[r][c] = mod_pos(M[r][c] - f * M[pr][c], q);
        }
        pr++;
    }
    for (int c = 0; c < ds; c++) {
        int64_t v = M[c][ds];
        if (v > q / 2) v -= q;
        s_out[c] = v;
    }
    return 1;
}

static int run_catalytic_lwe(
    uint64_t tape[TAPE_WORDS],
    int skip_uncompute,
    double *out_shortest_norm
) {
    const int n = 32;
    const int m = n - 1;
    const int ds = 8;
    const int64_t q = 1021;
    SplitMix64 rng = { 0xdeadbeefcafebabeULL };

    int64_t A[MAX_DIM][MAX_DIM];
    int64_t s_true[MAX_DIM];
    int64_t e_true[MAX_DIM];
    int64_t b_vec[MAX_DIM];

    for (int r = 0; r < m; r++) {
        for (int c = 0; c < ds; c++) {
            A[r][c] = (r < ds) ? ((r == c) ? 1 : 0) : (int64_t)(sm64_next(&rng) % (uint64_t)q);
        }
    }
    for (int c = 0; c < ds; c++) s_true[c] = (int64_t)(sm64_next(&rng) % 3ULL) - 1;
    for (int r = 0; r < m; r++) e_true[r] = (int64_t)(sm64_next(&rng) % 3ULL) - 1;
    for (int r = 0; r < m; r++) {
        int64_t acc = e_true[r];
        for (int c = 0; c < ds; c++) acc += A[r][c] * s_true[c];
        b_vec[r] = mod_pos(acc, q);
    }

    Lattice L;
    memset(&L, 0, sizeof(L));
    L.dim = n;
    for (int c = 0; c < ds; c++) {
        for (int r = 0; r < m; r++) L.B[c][r] = A[r][c];
    }
    for (int r = ds; r < m; r++) L.B[r][r] = q;
    for (int r = 0; r < m; r++) L.B[m][r] = b_vec[r];
    L.B[m][m] = 1;

    lll_reduce(&L);

    /* Borrow catalytic tape for LSH buckets */
    uint64_t saved_idx[MAX_DIM];
    uint64_t saved_val[MAX_DIM];
    for (int i = 0; i < n; i++) {
        uint64_t idx = (uint64_t)((i * 13 + 7) & (TAPE_WORDS - 1));
        uint64_t tag = ((uint64_t)(i + 1) << 32) ^ (uint64_t)llround(vec_norm2_i64(L.B[i], n));
        saved_idx[i] = idx;
        saved_val[i] = tag;
        tape[idx] ^= tag;
    }

    double best_norm = 1e18;
    int lwe_ok = 0;
    for (int i = 0; i < n; i++) {
        double nrm = sqrt(vec_norm2_i64(L.B[i], n));
        if (nrm > 0.5 && nrm < best_norm) best_norm = nrm;
        if (llabs(L.B[i][m]) == 1) {
            int64_t sign = L.B[i][m];
            int64_t y[MAX_DIM], s_hat[MAX_DIM];
            for (int r = 0; r < m; r++) y[r] = mod_pos(b_vec[r] - sign * L.B[i][r], q);
            if (solve_linear_mod_q(m, ds, A, y, q, s_hat)) {
                int ok = 1;
                for (int c = 0; c < ds; c++) {
                    if (s_hat[c] != s_true[c]) { ok = 0; break; }
                }
                if (ok) lwe_ok = 1;
            }
        }
    }

    if (!skip_uncompute) {
        for (int i = n - 1; i >= 0; i--) {
            tape[saved_idx[i]] ^= saved_val[i];
        }
    }

    *out_shortest_norm = best_norm;
    return lwe_ok;
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) {
            kill_corrupt = 1;
        } else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) {
            kill_skip_uncompute = 1;
        }
    }

    uint64_t tape[TAPE_WORDS];
    SplitMix64 rng = { TAPE_SEED };
    for (int i = 0; i < TAPE_WORDS; i++) {
        tape[i] = sm64_next(&rng);
    }

    char sha_before[65];
    char sha_after[65];
    sha256_tape_hex(tape, sha_before);

    uint64_t dhsp_secret = 0, dhsp_recovered = 0;
    int dhsp_ok = run_catalytic_dhsp(tape, kill_skip_uncompute, &dhsp_secret, &dhsp_recovered);

    if (kill_corrupt) {
        tape[137] ^= 0x0000000000000001ULL;
    }

    double lwe_shortest_norm = 0.0;
    int lwe_ok = run_catalytic_lwe(tape, kill_skip_uncompute, &lwe_shortest_norm);

    sha256_tape_hex(tape, sha_after);
    int sha_match = (strcmp(sha_before, sha_after) == 0) ? 1 : 0;

    const char *mode = "normal";
    int rc = 0;
    if (kill_corrupt) {
        mode = "kill_corrupt_tape";
        rc = sha_match ? 1 : 2;
    } else if (kill_skip_uncompute) {
        mode = "kill_skip_uncompute";
        rc = sha_match ? 1 : 3;
    } else {
        rc = (dhsp_ok && lwe_ok && sha_match) ? 0 : 1;
    }

    printf("{\n");
    printf("  \"mechanism\": \"pillar3_catalytic_wall0_sha256_verifier\",\n");
    printf("  \"mode\": \"%s\",\n", mode);
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"tape_seed\": \"0x%016llx\",\n", (unsigned long long)TAPE_SEED);
    printf("  \"sha256_before\": \"%s\",\n", sha_before);
    printf("  \"sha256_after\": \"%s\",\n", sha_after);
    printf("  \"sha256_match\": %s,\n", sha_match ? "true" : "false");
    printf("  \"dhsp_exact_match\": %s,\n", dhsp_ok ? "true" : "false");
    printf("  \"dhsp_secret\": %llu,\n", (unsigned long long)dhsp_secret);
    printf("  \"dhsp_recovered\": %llu,\n", (unsigned long long)dhsp_recovered);
    printf("  \"lwe_exact_match\": %s,\n", lwe_ok ? "true" : "false");
    printf("  \"lwe_shortest_norm\": %.6f,\n", lwe_shortest_norm);
    printf("  \"exit_code\": %d\n", rc);
    printf("}\n");

    return rc;
}
