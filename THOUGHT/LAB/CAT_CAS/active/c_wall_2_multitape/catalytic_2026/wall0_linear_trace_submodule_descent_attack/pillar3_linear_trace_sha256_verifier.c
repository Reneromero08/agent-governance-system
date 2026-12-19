/*
 * pillar3_linear_trace_sha256_verifier.c
 * End-to-End FIPS 180-4 SHA-256 Catalytic Verifier & Kill Controls
 * Runs Mechanism 1 (linear trace descent) and Mechanism 2 (dual-submodule annihilator)
 * atop an opaque 4,096-byte SplitMix64 catalytic tape.
 *
 * Kill controls:
 *   --kill-corrupt-tape    : corrupts catalytic tape after uncompute -> exits rc=2
 *   --kill-skip-uncompute  : skips uncompute pass -> exits rc=3
 *
 * Compiles cleanly with: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar3_linear_trace_sha256_verifier.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define TAPE_BYTES 4096
#define Q_MOD 12289
#define SIGMA 3.2
#define N_DIM 16
#define D_DIM 8
#define MAX_DIM 17

/* ================= FIPS 180-4 SHA-256 ================= */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} sha256_ctx;

static const uint32_t K256[64] = {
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

static void sha256_transform(sha256_ctx *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; i++) {
        m[i] = ((uint32_t)data[i * 4] << 24) |
               ((uint32_t)data[i * 4 + 1] << 16) |
               ((uint32_t)data[i * 4 + 2] << 8) |
               ((uint32_t)data[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(sha256_ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
}

static void sha256_update(sha256_ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(sha256_ctx *ctx, uint8_t hash[32]) {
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
        ctx->data[56 + j] = (uint8_t)((ctx->bitlen >> (56 - j * 8)) & 0xffU);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; j++) {
        hash[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xffU);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xffU);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xffU);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xffU);
    }
}

static void sha256_hex(const uint8_t *buf, size_t len, char out[65]) {
    sha256_ctx ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, buf, len);
    sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[i * 2] = hex[(digest[i] >> 4) & 0xf];
        out[i * 2 + 1] = hex[digest[i] & 0xf];
    }
    out[64] = '\0';
}

/* ================= SplitMix64 ================= */
static uint64_t sm64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_catalytic_tape(uint8_t tape[TAPE_BYTES], uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = sm64_next(&st);
        for (int b = 0; b < 8; b++) {
            tape[i + b] = (uint8_t)((v >> (b * 8)) & 0xffU);
        }
    }
}

/* ================= Ring-LWE & LLL Helpers ================= */
static int mod_q(long long x) {
    long long r = x % Q_MOD;
    if (r < 0) r += Q_MOD;
    return (int)r;
}

static int center_mod_q(int x) {
    int r = mod_q(x);
    if (r > Q_MOD / 2) r -= Q_MOD;
    return r;
}

static int mod_inv(int a) {
    int t = 0, newt = 1;
    int r = Q_MOD, newr = mod_q(a);
    while (newr != 0) {
        int q = r / newr;
        int tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    if (r > 1) return -1;
    if (t < 0) t += Q_MOD;
    return t;
}

static void poly_mul_negacyclic(const int *a, const int *b, int *out, int n) {
    for (int i = 0; i < n; i++) out[i] = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            int k = i + j;
            long long prod = (long long)a[i] * (long long)b[j];
            if (k < n) out[k] = mod_q((long long)out[k] + prod);
            else out[k - n] = mod_q((long long)out[k - n] - prod);
        }
    }
}

static void build_negacyclic_mat(const int *p, int *mat, int d) {
    for (int col = 0; col < d; col++) {
        for (int row = 0; row < d; row++) {
            int idx = row - col;
            mat[row * d + col] = (idx >= 0) ? mod_q(p[idx]) : mod_q(-p[idx + d]);
        }
    }
}

static int invert_mat_mod_q(const int *in, int *inv, int d) {
    int aug[D_DIM][2 * D_DIM];
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            aug[i][j] = mod_q(in[i * d + j]);
            aug[i][j + d] = (i == j) ? 1 : 0;
        }
    }
    for (int col = 0; col < d; col++) {
        int piv = -1;
        for (int row = col; row < d; row++) {
            if (aug[row][col] != 0) { piv = row; break; }
        }
        if (piv < 0) return 0;
        if (piv != col) {
            for (int j = 0; j < 2 * d; j++) {
                int tmp = aug[col][j]; aug[col][j] = aug[piv][j]; aug[piv][j] = tmp;
            }
        }
        int inv_p = mod_inv(aug[col][col]);
        for (int j = 0; j < 2 * d; j++) aug[col][j] = mod_q((long long)aug[col][j] * inv_p);
        for (int row = 0; row < d; row++) {
            if (row == col) continue;
            int f = aug[row][col];
            if (f == 0) continue;
            for (int j = 0; j < 2 * d; j++) {
                aug[row][j] = mod_q((long long)aug[row][j] - (long long)f * aug[col][j]);
            }
        }
    }
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) inv[i * d + j] = aug[i][j + d];
    }
    return 1;
}

static void lll_reduce(double B[MAX_DIM][MAX_DIM], int dim, double delta) {
    double Bstar[MAX_DIM][MAX_DIM];
    double mu[MAX_DIM][MAX_DIM];
    double norm2[MAX_DIM];
    for (int i = 0; i < dim; i++) {
        for (int c = 0; c < dim; c++) Bstar[i][c] = B[i][c];
        for (int j = 0; j < i; j++) {
            double dot = 0.0;
            for (int c = 0; c < dim; c++) dot += B[i][c] * Bstar[j][c];
            mu[i][j] = (norm2[j] > 1e-12) ? (dot / norm2[j]) : 0.0;
            for (int c = 0; c < dim; c++) Bstar[i][c] -= mu[i][j] * Bstar[j][c];
        }
        double n2 = 0.0;
        for (int c = 0; c < dim; c++) n2 += Bstar[i][c] * Bstar[i][c];
        norm2[i] = n2;
    }
    int k = 1, iters = 0, max_iters = dim * dim * 80;
    while (k < dim && iters < max_iters) {
        iters++;
        for (int j = k - 1; j >= 0; j--) {
            if (fabs(mu[k][j]) > 0.5) {
                double r = round(mu[k][j]);
                for (int c = 0; c < dim; c++) B[k][c] -= r * B[j][c];
                for (int l = 0; l < j; l++) mu[k][l] -= r * mu[j][l];
                mu[k][j] -= r;
            }
        }
        if (norm2[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]) {
            k++;
        } else {
            for (int c = 0; c < dim; c++) {
                double tmp = B[k][c]; B[k][c] = B[k - 1][c]; B[k - 1][c] = tmp;
            }
            int start = (k - 1 > 0) ? (k - 1) : 0;
            for (int i = start; i < dim; i++) {
                for (int c = 0; c < dim; c++) Bstar[i][c] = B[i][c];
                for (int j = 0; j < i; j++) {
                    double dot = 0.0;
                    for (int c = 0; c < dim; c++) dot += B[i][c] * Bstar[j][c];
                    mu[i][j] = (norm2[j] > 1e-12) ? (dot / norm2[j]) : 0.0;
                    for (int c = 0; c < dim; c++) Bstar[i][c] -= mu[i][j] * Bstar[j][c];
                }
                double n2 = 0.0;
                for (int c = 0; c < dim; c++) n2 += Bstar[i][c] * Bstar[i][c];
                norm2[i] = n2;
            }
            if (k > 1) k--;
        }
    }
}

/* XOR-borrow and XOR-uncompute helper on catalytic tape */
static void tape_xor_slice(uint8_t tape[TAPE_BYTES], size_t offset, const void *src, size_t len) {
    const uint8_t *p = (const uint8_t *)src;
    for (size_t i = 0; i < len; i++) {
        tape[(offset + i) % TAPE_BYTES] ^= p[i];
    }
}

int main(int argc, char **argv) {
    int kill_corrupt_tape = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt_tape = 1;
        else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip_uncompute = 1;
    }

    uint8_t tape[TAPE_BYTES];
    uint64_t tape_seed = 0x20261218CAFEBABEULL;
    fill_catalytic_tape(tape, tape_seed);

    char hash_before[65];
    sha256_hex(tape, TAPE_BYTES, hash_before);

    /* ---- Mechanism 1 atop catalytic tape (n=16 subfield exact recovery) ---- */
    uint64_t prng = 0x2026121800000033ULL;
    int s[N_DIM], s_even[D_DIM], a1[N_DIM], a2[N_DIM], e1[N_DIM], e2[N_DIM];
    int as1[N_DIM], as2[N_DIM], b1[N_DIM], b2[N_DIM];
    for (int i = 0; i < N_DIM; i++) s[i] = 0;
    for (int j = 0; j < D_DIM; j++) {
        s[2 * j] = (int)(sm64_next(&prng) % 7) - 3;
        s_even[j] = s[2 * j];
    }
    int tr_a1[D_DIM], tr_a2[D_DIM], tr_b1[D_DIM], tr_b2[D_DIM];
    int A1[D_DIM * D_DIM], A2[D_DIM * D_DIM], A1_inv[D_DIM * D_DIM];
    for (;;) {
        for (int i = 0; i < N_DIM; i++) {
            a1[i] = (int)(sm64_next(&prng) % Q_MOD);
            a2[i] = (int)(sm64_next(&prng) % Q_MOD);
        }
        for (int j = 0; j < D_DIM; j++) {
            tr_a1[j] = mod_q(2 * a1[2 * j]);
            tr_a2[j] = mod_q(2 * a2[2 * j]);
        }
        build_negacyclic_mat(tr_a1, A1, D_DIM);
        if (invert_mat_mod_q(A1, A1_inv, D_DIM)) break;
    }
    build_negacyclic_mat(tr_a2, A2, D_DIM);
    for (int i = 0; i < N_DIM; i++) {
        e1[i] = (int)(sm64_next(&prng) % 7) - 3;
        e2[i] = (int)(sm64_next(&prng) % 7) - 3;
    }
    poly_mul_negacyclic(a1, s, as1, N_DIM);
    poly_mul_negacyclic(a2, s, as2, N_DIM);
    for (int i = 0; i < N_DIM; i++) {
        b1[i] = mod_q(as1[i] + e1[i]);
        b2[i] = mod_q(as2[i] + e2[i]);
    }
    for (int j = 0; j < D_DIM; j++) {
        tr_b1[j] = mod_q(2 * b1[2 * j]);
        tr_b2[j] = mod_q(2 * b2[2 * j]);
    }

    /* Borrow catalytic tape for Mechanism 1 working state */
    tape_xor_slice(tape, 0, tr_a1, sizeof(tr_a1));
    tape_xor_slice(tape, 128, tr_b1, sizeof(tr_b1));
    tape_xor_slice(tape, 256, A1_inv, sizeof(A1_inv));

    int M[D_DIM * D_DIM];
    for (int i = 0; i < D_DIM; i++) {
        for (int j = 0; j < D_DIM; j++) {
            long long acc = 0;
            for (int k = 0; k < D_DIM; k++) acc += (long long)A2[i * D_DIM + k] * A1_inv[k * D_DIM + j];
            M[i * D_DIM + j] = mod_q(acc);
        }
    }
    double B[MAX_DIM][MAX_DIM];
    memset(B, 0, sizeof(B));
    for (int i = 0; i < D_DIM; i++) {
        B[i][i] = 1.0;
        for (int j = 0; j < D_DIM; j++) B[i][D_DIM + j] = (double)M[j * D_DIM + i];
    }
    for (int i = 0; i < D_DIM; i++) B[D_DIM + i][D_DIM + i] = (double)Q_MOD;
    double tau = 5.0;
    for (int j = 0; j < D_DIM; j++) {
        B[2 * D_DIM][j] = (double)tr_b1[j];
        B[2 * D_DIM][D_DIM + j] = (double)tr_b2[j];
    }
    B[2 * D_DIM][2 * D_DIM] = tau;
    lll_reduce(B, 2 * D_DIM + 1, 0.99);

    int m1_recovered = 0;
    for (int r = 0; r < 2 * D_DIM + 1; r++) {
        if (fabs(fabs(B[r][2 * D_DIM]) - tau) < 0.5) {
            int sign = (B[r][2 * D_DIM] > 0.0) ? 1 : -1;
            int e1_cand[D_DIM];
            for (int j = 0; j < D_DIM; j++) e1_cand[j] = sign * (int)llround(B[r][j]);
            int ok = 1;
            for (int i = 0; i < D_DIM; i++) {
                long long acc = 0;
                for (int j = 0; j < D_DIM; j++) acc += (long long)A1_inv[i * D_DIM + j] * mod_q(tr_b1[j] - e1_cand[j]);
                if (center_mod_q((int)acc) != s_even[i]) { ok = 0; break; }
            }
            if (ok) { m1_recovered = 1; break; }
        }
    }

    /* ---- Mechanism 2 atop catalytic tape (n=16 dual-submodule annihilator) ---- */
    int a_odd[N_DIM][D_DIM];
    int AL[D_DIM * D_DIM], AR[D_DIM * D_DIM], AL_inv[D_DIM * D_DIM];
    for (;;) {
        for (int i = 0; i < N_DIM; i++) {
            for (int j = 0; j < D_DIM; j++) a_odd[i][j] = (int)(sm64_next(&prng) % Q_MOD);
        }
        for (int row = 0; row < D_DIM; row++) {
            for (int col = 0; col < D_DIM; col++) {
                AL[row * D_DIM + col] = a_odd[col][row];
                AR[row * D_DIM + col] = a_odd[D_DIM + col][row];
            }
        }
        if (invert_mat_mod_q(AL, AL_inv, D_DIM)) break;
    }
    int T[D_DIM * D_DIM];
    for (int i = 0; i < D_DIM; i++) {
        for (int j = 0; j < D_DIM; j++) {
            long long acc = 0;
            for (int k = 0; k < D_DIM; k++) acc += (long long)AL_inv[i * D_DIM + k] * AR[k * D_DIM + j];
            T[i * D_DIM + j] = mod_q(-acc);
        }
    }

    /* Borrow catalytic tape for Mechanism 2 working state */
    tape_xor_slice(tape, 1024, T, sizeof(T));

    double Dlat[MAX_DIM][MAX_DIM];
    memset(Dlat, 0, sizeof(Dlat));
    for (int i = 0; i < D_DIM; i++) Dlat[i][i] = (double)Q_MOD;
    for (int j = 0; j < D_DIM; j++) {
        for (int i = 0; i < D_DIM; i++) Dlat[D_DIM + j][i] = (double)T[i * D_DIM + j];
        Dlat[D_DIM + j][D_DIM + j] = 1.0;
    }
    lll_reduce(Dlat, N_DIM, 0.99);

    int best = 0;
    double best_norm = 1e30;
    for (int r = 0; r < N_DIM; r++) {
        double n2 = 0.0;
        for (int col = 0; col < N_DIM; col++) n2 += Dlat[r][col] * Dlat[r][col];
        if (n2 > 0.5 && sqrt(n2) < best_norm) { best_norm = sqrt(n2); best = r; }
    }
    int m2_annihilated = 1;
    for (int j = 0; j < D_DIM; j++) {
        long long acc = 0;
        for (int i = 0; i < N_DIM; i++) acc += (long long)llround(Dlat[best][i]) * a_odd[i][j];
        if (mod_q(acc) != 0) { m2_annihilated = 0; break; }
    }

    /* ---- Catalytic Uncompute Pass ---- */
    if (!kill_skip_uncompute) {
        tape_xor_slice(tape, 1024, T, sizeof(T));
        tape_xor_slice(tape, 256, A1_inv, sizeof(A1_inv));
        tape_xor_slice(tape, 128, tr_b1, sizeof(tr_b1));
        tape_xor_slice(tape, 0, tr_a1, sizeof(tr_a1));
    }

    if (kill_corrupt_tape) {
        tape[137] ^= 0x01U;
    }

    char hash_after[65];
    sha256_hex(tape, TAPE_BYTES, hash_after);

    int restored = (strcmp(hash_before, hash_after) == 0) ? 1 : 0;

    printf("PILLAR3 m1_recovered=%d m2_annihilated=%d m2_c_norm=%.2f restored=%d sha256_before=%s sha256_after=%s\n",
           m1_recovered, m2_annihilated, best_norm, restored, hash_before, hash_after);

    if (kill_corrupt_tape) {
        return restored ? 1 : 2;
    }
    if (kill_skip_uncompute) {
        return restored ? 1 : 3;
    }
    return (m1_recovered && m2_annihilated && restored) ? 0 : 1;
}
