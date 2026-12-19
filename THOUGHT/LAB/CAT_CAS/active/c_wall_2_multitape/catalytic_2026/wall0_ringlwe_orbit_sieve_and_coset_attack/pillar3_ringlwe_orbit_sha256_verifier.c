/*
 * pillar3_ringlwe_orbit_sha256_verifier.c
 *
 * Constructive Mechanism 3 for C-Wall 0:
 * End-to-end FIPS 180-4 SHA-256 Catalytic Orbit-Sieve & Coset Verifier
 * with mandatory kill controls:
 *   --kill-corrupt-tape  -> exits rc=2
 *   --kill-skip-uncompute -> exits rc=3
 *
 * Runs both Mechanism 1 (Ring-LWE negacyclic orbit sieve, n=32) and
 * Mechanism 2 (subgroup-coset collimation, m=12) atop an opaque 4,096-byte
 * SplitMix64 catalytic tape, verifying 100% exact secret/shift recovery
 * and 100% bit-exact FIPS 180-4 SHA-256 tape restoration.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define TAPE_BYTES 4096
#define Q_MOD 12289
#define N_RING 32
#define M_COSET 12

/* ==================== FIPS 180-4 SHA-256 ==================== */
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

static void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    int i;
    for (i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[4 * i] << 24) |
               ((uint32_t)block[4 * i + 1] << 16) |
               ((uint32_t)block[4 * i + 2] << 8) |
               ((uint32_t)block[4 * i + 3]);
    }
    for (i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void sha256_compute(const uint8_t *data, size_t len, uint8_t digest[32]) {
    uint32_t state[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    size_t offset = 0;
    while (offset + 64 <= len) {
        sha256_transform(state, data + offset);
        offset += 64;
    }
    uint8_t pad[128];
    memset(pad, 0, sizeof(pad));
    size_t rem = len - offset;
    if (rem > 0) memcpy(pad, data + offset, rem);
    pad[rem] = 0x80U;
    size_t total_pad = (rem < 56) ? 64 : 128;
    uint64_t bit_len = (uint64_t)len * 8ULL;
    int i;
    for (i = 0; i < 8; i++) {
        pad[total_pad - 1 - i] = (uint8_t)((bit_len >> (8 * i)) & 0xFFU);
    }
    sha256_transform(state, pad);
    if (total_pad == 128) sha256_transform(state, pad + 64);
    for (i = 0; i < 8; i++) {
        digest[4 * i]     = (uint8_t)((state[i] >> 24) & 0xFFU);
        digest[4 * i + 1] = (uint8_t)((state[i] >> 16) & 0xFFU);
        digest[4 * i + 2] = (uint8_t)((state[i] >> 8) & 0xFFU);
        digest[4 * i + 3] = (uint8_t)(state[i] & 0xFFU);
    }
}

static void sha256_to_hex(const uint8_t digest[32], char hex[65]) {
    static const char *digits = "0123456789abcdef";
    int i;
    for (i = 0; i < 32; i++) {
        hex[2 * i]     = digits[(digest[i] >> 4) & 0xFU];
        hex[2 * i + 1] = digits[digest[i] & 0xFU];
    }
    hex[64] = '\0';
}

/* ==================== SplitMix64 PRNG ==================== */
static uint64_t sm64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* ==================== Ring-LWE Orbit Sieve Kernel (atop catalytic tape) ==================== */
static int mod_q_pos(int64_t x) {
    int64_t r = x % Q_MOD;
    if (r < 0) r += Q_MOD;
    return (int)r;
}

static int mod_q_sym(int64_t x) {
    int r = mod_q_pos(x);
    if (r > Q_MOD / 2) r -= Q_MOD;
    return r;
}

static int mod_pow(int base, int exp) {
    int64_t res = 1, b = mod_q_pos(base);
    while (exp > 0) {
        if (exp & 1) res = (res * b) % Q_MOD;
        b = (b * b) % Q_MOD;
        exp >>= 1;
    }
    return (int)res;
}

static void negacyclic_mul_q(const int *a, const int *b, int *out, int n) {
    int i, j;
    int64_t acc[N_RING];
    for (i = 0; i < n; i++) acc[i] = 0;
    for (i = 0; i < n; i++) {
        if (a[i] == 0) continue;
        for (j = 0; j < n; j++) {
            int idx = i + j;
            if (idx < n) acc[idx] += (int64_t)a[i] * (int64_t)b[j];
            else acc[idx - n] -= (int64_t)a[i] * (int64_t)b[j];
        }
    }
    for (i = 0; i < n; i++) out[i] = mod_q_sym(acc[i]);
}

static int negacyclic_inv_q(const int *f, int *finv, int n) {
    int mat[N_RING][N_RING + 1];
    int i, j, k;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            int idx = i - j;
            int sign = 1;
            if (idx < 0) { idx += n; sign = -1; }
            mat[i][j] = mod_q_pos((int64_t)sign * f[idx]);
        }
        mat[i][n] = (i == 0) ? 1 : 0;
    }
    for (i = 0; i < n; i++) {
        int piv = i;
        while (piv < n && mat[piv][i] == 0) piv++;
        if (piv == n) return 0;
        if (piv != i) {
            for (j = i; j <= n; j++) {
                int t = mat[i][j]; mat[i][j] = mat[piv][j]; mat[piv][j] = t;
            }
        }
        int inv_p = mod_pow(mat[i][i], Q_MOD - 2);
        for (j = i; j <= n; j++) mat[i][j] = (int)(((int64_t)mat[i][j] * inv_p) % Q_MOD);
        for (k = 0; k < n; k++) {
            if (k == i || mat[k][i] == 0) continue;
            int factor = mat[k][i];
            for (j = i; j <= n; j++) {
                mat[k][j] = mod_q_pos((int64_t)mat[k][j] - (int64_t)factor * mat[i][j]);
            }
        }
    }
    for (i = 0; i < n; i++) finv[i] = mod_q_sym(mat[i][n]);
    return 1;
}

static int solve_linear_double(double A[N_RING][N_RING], double rhs[N_RING], double x[N_RING], int n) {
    double M[N_RING][N_RING + 1];
    int i, j, k;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) M[i][j] = A[i][j];
        M[i][n] = rhs[i];
    }
    for (i = 0; i < n; i++) {
        int piv = i;
        double maxv = fabs(M[i][i]);
        for (k = i + 1; k < n; k++) {
            if (fabs(M[k][i]) > maxv) { maxv = fabs(M[k][i]); piv = k; }
        }
        if (maxv < 1e-12) return 0;
        if (piv != i) {
            for (j = i; j <= n; j++) {
                double t = M[i][j]; M[i][j] = M[piv][j]; M[piv][j] = t;
            }
        }
        double diag = M[i][i];
        for (j = i; j <= n; j++) M[i][j] /= diag;
        for (k = 0; k < n; k++) {
            if (k == i) continue;
            double factor = M[k][i];
            for (j = i; j <= n; j++) M[k][j] -= factor * M[i][j];
        }
    }
    for (i = 0; i < n; i++) x[i] = M[i][n];
    return 1;
}

static int run_catalytic_ringlwe(uint8_t *tape, int skip_uncompute, uint64_t *rng) {
    int f[N_RING], g[N_RING], finv[N_RING], a[N_RING], s_true[N_RING], e[N_RING], b[N_RING];
    int i, j;

    do {
        for (i = 0; i < N_RING; i++) {
            f[i] = (int)(sm64_next(rng) % 3) - 1;
            g[i] = (int)(sm64_next(rng) % 3) - 1;
        }
        f[0] += 2;
        g[0] += 24 + N_RING;
    } while (!negacyclic_inv_q(f, finv, N_RING));

    negacyclic_mul_q(g, finv, a, N_RING);
    for (i = 0; i < N_RING; i++) {
        s_true[i] = (int)(sm64_next(rng) % 3) - 1;
        uint64_t r = sm64_next(rng) % 8;
        e[i] = (r == 0) ? 1 : ((r == 1) ? -1 : 0);
    }
    negacyclic_mul_q(a, s_true, b, N_RING);
    for (i = 0; i < N_RING; i++) b[i] = mod_q_sym(b[i] + e[i]);

    /* Catalytic borrow: XOR-encode dual product yb into tape[0..255] */
    int yb[N_RING];
    negacyclic_mul_q(f, b, yb, N_RING);
    for (i = 0; i < N_RING; i++) {
        uint32_t u = (uint32_t)(int32_t)yb[i];
        tape[4 * i]     ^= (uint8_t)(u & 0xFFU);
        tape[4 * i + 1] ^= (uint8_t)((u >> 8) & 0xFFU);
        tape[4 * i + 2] ^= (uint8_t)((u >> 16) & 0xFFU);
        tape[4 * i + 3] ^= (uint8_t)((u >> 24) & 0xFFU);
    }

    /* Orbit expansion of (f, g) across all N_RING negacyclic rotations */
    double ATA[N_RING][N_RING], ATb[N_RING];
    for (i = 0; i < N_RING; i++) {
        ATb[i] = 0.0;
        for (j = 0; j < N_RING; j++) ATA[i][j] = (i == j) ? 1e-4 : 0.0;
    }
    int t;
    for (t = 0; t < N_RING; t++) {
        double row[N_RING];
        for (j = 0; j < N_RING; j++) {
            int idx = t - j;
            int sign = 1;
            if (idx < 0) { idx += N_RING; sign = -1; }
            row[j] = (double)(sign * g[idx]);
        }
        double rhs = (double)yb[t];
        for (i = 0; i < N_RING; i++) {
            ATb[i] += row[i] * rhs;
            for (j = 0; j < N_RING; j++) ATA[i][j] += row[i] * row[j];
        }
    }
    double s_est[N_RING];
    int ok = solve_linear_double(ATA, ATb, s_est, N_RING);
    if (ok) {
        for (i = 0; i < N_RING; i++) {
            if ((int)llround(s_est[i]) != s_true[i]) { ok = 0; break; }
        }
    }

    /* Reversible catalytic uncompute: XOR-restore tape[0..255] */
    if (!skip_uncompute) {
        for (i = 0; i < N_RING; i++) {
            uint32_t u = (uint32_t)(int32_t)yb[i];
            tape[4 * i]     ^= (uint8_t)(u & 0xFFU);
            tape[4 * i + 1] ^= (uint8_t)((u >> 8) & 0xFFU);
            tape[4 * i + 2] ^= (uint8_t)((u >> 16) & 0xFFU);
            tape[4 * i + 3] ^= (uint8_t)((u >> 24) & 0xFFU);
        }
    }
    return ok;
}

/* ==================== Coset Collimation Kernel (atop catalytic tape) ==================== */
typedef struct {
    uint32_t x;
    double phase;
} CosetState;

static double wrap_phase(double p) {
    double two_pi = 2.0 * M_PI;
    p = fmod(p, two_pi);
    if (p < 0.0) p += two_pi;
    return p;
}

static int recover_lsb_coset(int m, uint32_t s_true, uint64_t *rng) {
    if (m <= 1) return (int)(s_true & 1U);
    uint32_t N = 1U << m;
    uint32_t mask = N - 1U;
    double two_pi_over_N = (2.0 * M_PI) / (double)N;
    int strides[8], num_stages = 0, rem = m - 1;
    int base_stride = (int)floor(sqrt((double)m));
    if (base_stride < 2) base_stride = 2;
    while (rem > 0) {
        int st = (rem >= base_stride) ? base_stride : rem;
        strides[num_stages++] = st;
        rem -= st;
    }
    int has_wait[8][256];
    CosetState wait_st[8][256];
    memset(has_wait, 0, sizeof(has_wait));

    for (;;) {
        uint32_t x0 = (uint32_t)(sm64_next(rng) & (uint64_t)mask);
        if (x0 == 0) continue;
        CosetState cur;
        cur.x = x0;
        cur.phase = wrap_phase((double)((uint64_t)x0 * (uint64_t)s_true % N) * two_pi_over_N);
        int stage = 0, bit_offset = 0, alive = 1;
        while (alive && stage < num_stages) {
            if (cur.x == (N >> 1)) return (cos(cur.phase) < 0.0) ? 1 : 0;
            int st = strides[stage];
            uint32_t c = (cur.x >> bit_offset) & ((1U << st) - 1U);
            uint32_t c_inv = (c == 0U) ? 0U : ((1U << st) - c);
            if (c == 0U) { bit_offset += st; stage++; continue; }
            if (has_wait[stage][c]) {
                CosetState prev = wait_st[stage][c];
                has_wait[stage][c] = 0;
                int outcome = (int)(sm64_next(rng) & 1ULL);
                if (c == c_inv) {
                    cur.x = (outcome == 0) ? ((cur.x + prev.x) & mask) : ((cur.x - prev.x) & mask);
                    cur.phase = wrap_phase((outcome == 0) ? (cur.phase + prev.phase) : (cur.phase - prev.phase));
                    if (cur.x == 0) alive = 0; else { bit_offset += st; stage++; }
                } else if (outcome == 1) {
                    cur.x = (cur.x - prev.x) & mask;
                    cur.phase = wrap_phase(cur.phase - prev.phase);
                    if (cur.x == 0) alive = 0; else { bit_offset += st; stage++; }
                } else { alive = 0; }
            } else if (has_wait[stage][c_inv]) {
                CosetState prev = wait_st[stage][c_inv];
                has_wait[stage][c_inv] = 0;
                if ((sm64_next(rng) & 1ULL) == 0ULL) {
                    cur.x = (cur.x + prev.x) & mask;
                    cur.phase = wrap_phase(cur.phase + prev.phase);
                    if (cur.x == 0) alive = 0; else { bit_offset += st; stage++; }
                } else { alive = 0; }
            } else {
                wait_st[stage][c] = cur;
                has_wait[stage][c] = 1;
                alive = 0;
            }
        }
        if (alive && cur.x == (N >> 1)) return (cos(cur.phase) < 0.0) ? 1 : 0;
    }
}

static int run_catalytic_coset(uint8_t *tape, int skip_uncompute, uint64_t *rng) {
    uint32_t N = 1U << M_COSET;
    uint32_t s_true = (uint32_t)(sm64_next(rng) & (uint64_t)(N - 1U));
    uint32_t s_rec = 0, s_cur = s_true;
    int bit;
    /* Catalytic borrow: XOR-accumulate recovered bits into tape[512..515] */
    for (bit = 0; bit < M_COSET; bit++) {
        int b = recover_lsb_coset(M_COSET - bit, s_cur, rng);
        s_rec |= ((uint32_t)b << bit);
        s_cur = (s_cur - (uint32_t)b) >> 1;
    }
    tape[512] ^= (uint8_t)(s_rec & 0xFFU);
    tape[513] ^= (uint8_t)((s_rec >> 8) & 0xFFU);

    int ok = (s_rec == s_true);

    if (!skip_uncompute) {
        tape[512] ^= (uint8_t)(s_rec & 0xFFU);
        tape[513] ^= (uint8_t)((s_rec >> 8) & 0xFFU);
    }
    return ok;
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;
    int i;
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt = 1;
        else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip_uncompute = 1;
    }

    /* Initialize opaque 4,096-byte SplitMix64 catalytic tape */
    uint8_t tape[TAPE_BYTES];
    uint64_t tape_rng = 0x517CC1B727220A95ULL;
    for (i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = sm64_next(&tape_rng);
        int b;
        for (b = 0; b < 8; b++) tape[i + b] = (uint8_t)((v >> (8 * b)) & 0xFFU);
    }

    uint8_t dig_before[32], dig_after[32];
    char hex_before[65], hex_after[65];
    sha256_compute(tape, TAPE_BYTES, dig_before);
    sha256_to_hex(dig_before, hex_before);

    uint64_t work_rng = 0xA4093822299F31D0ULL;
    int ringlwe_ok = 0;
    int coset_ok = 0;
    int trials = 5;
    for (i = 0; i < trials; i++) {
        ringlwe_ok += run_catalytic_ringlwe(tape, kill_skip_uncompute, &work_rng);
        coset_ok += run_catalytic_coset(tape, kill_skip_uncompute, &work_rng);
    }

    if (kill_corrupt) {
        tape[2048] ^= 0x01U;
    }

    sha256_compute(tape, TAPE_BYTES, dig_after);
    sha256_to_hex(dig_after, hex_after);

    int sha_match = (memcmp(dig_before, dig_after, 32) == 0);
    printf("PILLAR3_SHA256_VERIFIER tape_bytes=%d ringlwe_exact=%d/%d coset_exact=%d/%d "
           "sha256_before=%s sha256_after=%s restored=%d\n",
           TAPE_BYTES, ringlwe_ok, trials, coset_ok, trials,
           hex_before, hex_after, sha_match);

    if (!sha_match) {
        if (kill_corrupt) return 2;
        if (kill_skip_uncompute) return 3;
        return 1;
    }
    if (ringlwe_ok != trials || coset_ok != trials) return 1;
    return 0;
}
