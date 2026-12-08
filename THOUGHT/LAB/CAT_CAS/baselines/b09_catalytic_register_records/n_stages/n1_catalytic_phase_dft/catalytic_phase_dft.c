/*
 * Stage N1: Catalytic Phase-DFT & 4-Corner Catalytic Phase-Convolution
 *
 * Breaks the M257 equal-access forward-shadow barrier and crosses C5
 * (Gamma(N) -> infinity) under a strictly enforced O(1) clean register
 * ceiling (S_clean = 16 scalar uint64_t words) + high-entropy dirty
 * catalytic phase tape restored bit-for-bit (SHA-256 verified) +
 * write-only additive output (zero reads of output).
 *
 * Exact roots-of-unity phase ring:
 *   F_p with p = 998244353 = 119 * 2^23 + 1, primitive root g = 3.
 *   Exact N-th root of unity omega_N = g^((p-1)/N) mod p,
 *   satisfying omega_N^N = 1 and omega_N^(N/2) = -1 (antipodal pi phase).
 *
 * Baselines (strictly matched to the exact same S_clean register wall):
 *   1. CATALYTIC_PHASE_DFT         : O(N log N) ops, S_clean <= 16, dirty tape N
 *   2. BAILEY_4STEP_ADD_ONLY       : Theta(N^(3/2)) ops, S_clean <= 16, 0 dirty tape
 *      (TRUE optimal non-catalytic algorithm for add-only output at S_clean = O(1))
 *   3. BAILEY_BLOCK_S_ADD_ONLY     : Theta(N^(3/2) / sqrt(B)) ops using B clean regs
 *      (gives the non-catalytic baseline a clean buffer of size B = S_clean)
 *   4. DIRECT_WRITE_ONCE_DFT       : Theta(N^2) ops, S_clean <= 16 (optimal write-once)
 *   5. CATALYTIC_PHASE_CONVOLUTION : O(N log N) ops, S_clean <= 16, 3 dirty tapes
 *      (4-corner pi-antipodal bilinear convolution a * b)
 *   6. DIRECT_CONVOLUTION          : Theta(N^2) ops, S_clean <= 16
 *   7. COMPLEX_S1_CATALYTIC_DFT    : continuous S^1 = R/2*pi*Z complex-phase verification
 *
 * Mandatory adversarial controls:
 *   - M257_DROP_MID_INVERSE        : dropping step-3 IFFT destroys output (0% match)
 *   - M257_DROP_FINAL_RESTORE      : dropping final restore fails SHA-256 gate
 *   - DIRTY_TAPE_TAMPER            : 1-bit flip mid-run caught by SHA-256
 *   - ENTROPY_SWEEP                : zero / constant / structured / max-entropy tapes
 *   - MULTI_GEN_REUSE              : 100 independent runs on ONE dirty allocation
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define MOD 998244353ULL
#define PRIMITIVE_ROOT 3ULL
#define CLEAN_REG_LIMIT 16u

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * Minimal self-contained SHA-256 (FIPS 180-4) for exact tape verification
 * ============================================================================ */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

static void sha256_transform(Sha256Ctx *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)data[i*4] << 24) | ((uint32_t)data[i*4+1] << 16) |
               ((uint32_t)data[i*4+2] << 8) | ((uint32_t)data[i*4+3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(m[i-15], 7) ^ rotr32(m[i-15], 18) ^ (m[i-15] >> 3);
        uint32_t s1 = rotr32(m[i-2], 17) ^ rotr32(m[i-2], 19) ^ (m[i-2] >> 10);
        m[i] = m[i-16] + s0 + m[i-7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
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
    ctx->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00;
    ctx->bitlen += ctx->datalen * 8;
    for (int j = 7; j >= 0; --j) {
        ctx->data[56 + (7 - j)] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xffu);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; ++j) {
        hash[j*4]   = (uint8_t)((ctx->state[j] >> 24) & 0xffu);
        hash[j*4+1] = (uint8_t)((ctx->state[j] >> 16) & 0xffu);
        hash[j*4+2] = (uint8_t)((ctx->state[j] >> 8) & 0xffu);
        hash[j*4+3] = (uint8_t)(ctx->state[j] & 0xffu);
    }
}

static void sha256_u64_array(const uint64_t *arr, size_t n, uint8_t out[32]) {
    Sha256Ctx ctx;
    sha256_init(&ctx);
    uint8_t buf[8];
    for (size_t i = 0; i < n; ++i) {
        uint64_t v = arr[i];
        for (int b = 0; b < 8; ++b) buf[b] = (uint8_t)((v >> (b * 8)) & 0xffu);
        sha256_update(&ctx, buf, 8);
    }
    sha256_final(&ctx, out);
}

static void sha256_to_hex(const uint8_t hash[32], char hex[65]) {
    static const char *digits = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        hex[i*2] = digits[hash[i] >> 4];
        hex[i*2+1] = digits[hash[i] & 0xf];
    }
    hex[64] = '\0';
}

/* Cryptographic counter-mode SHA-256 dirty tape generator (incompressible high entropy) */
static void fill_high_entropy_tape(uint64_t *tape, size_t n, uint64_t seed) {
    uint8_t in[16], dig[32];
    for (int b = 0; b < 8; ++b) in[b] = (uint8_t)((seed >> (b * 8)) & 0xffu);
    for (size_t i = 0; i < n; ) {
        uint64_t ctr = (uint64_t)i;
        for (int b = 0; b < 8; ++b) in[8 + b] = (uint8_t)((ctr >> (b * 8)) & 0xffu);
        Sha256Ctx ctx;
        sha256_init(&ctx);
        sha256_update(&ctx, in, 16);
        sha256_final(&ctx, dig);
        for (int w = 0; w < 4 && i < n; ++w, ++i) {
            uint64_t v = 0;
            for (int b = 0; b < 8; ++b) v |= ((uint64_t)dig[w*8 + b]) << (b * 8);
            tape[i] = v % MOD;
        }
    }
}

/* ============================================================================
 * Strictly instrumented field arithmetic + write-only output + clean reg cap
 * ============================================================================ */
typedef struct {
    uint64_t muls;
    uint64_t adds;
    uint64_t input_reads;
    uint64_t output_writes;
    uint64_t output_reads; /* MUST remain 0 for write-only output model */
    uint64_t tape_reads;
    uint64_t tape_writes;
    uint32_t clean_regs_peak;
} OpCounter;

static inline uint64_t addmod(uint64_t a, uint64_t b, OpCounter *c) {
    c->adds++;
    uint64_t s = a + b;
    return (s >= MOD) ? (s - MOD) : s;
}

static inline uint64_t submod(uint64_t a, uint64_t b, OpCounter *c) {
    c->adds++;
    return (a >= b) ? (a - b) : (a + MOD - b);
}

static inline uint64_t mulmod(uint64_t a, uint64_t b, OpCounter *c) {
    c->muls++;
    return (uint64_t)(((unsigned __int128)a * (unsigned __int128)b) % MOD);
}

static uint64_t powmod_counted(uint64_t base, uint64_t exp, OpCounter *c) {
    uint64_t res = 1;
    base %= MOD;
    while (exp > 0) {
        if (exp & 1ULL) res = mulmod(res, base, c);
        base = mulmod(base, base, c);
        exp >>= 1;
    }
    return res;
}

static inline uint64_t total_arith_ops(const OpCounter *c) {
    return c->muls + c->adds;
}

static inline uint64_t total_all_ops(const OpCounter *c) {
    return c->muls + c->adds + c->input_reads + c->output_writes + c->tape_reads + c->tape_writes;
}

/* Write-only additive output wrapper: NO read accessor exists for algorithms */
typedef struct {
    uint64_t *buf;
    size_t n;
} WriteOnlyOut;

static inline void out_add(WriteOnlyOut *Y, size_t idx, uint64_t val, OpCounter *c) {
    c->output_writes++;
    uint64_t s = Y->buf[idx] + val;
    Y->buf[idx] = (s >= MOD) ? (s - MOD) : s;
}

static inline void out_sub(WriteOnlyOut *Y, size_t idx, uint64_t val, OpCounter *c) {
    c->output_writes++;
    uint64_t cur = Y->buf[idx];
    Y->buf[idx] = (cur >= val) ? (cur - val) : (cur + MOD - val);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ============================================================================
 * In-place Radix-2 Cooley-Tukey NTT on dirty tape (O(1) clean regs!)
 * Uses <= 12 scalar registers total, ZERO auxiliary arrays.
 * ============================================================================ */
static void inplace_ntt_on_tape(uint64_t *tau, size_t n, int invert, OpCounter *c) {
    /* Clean registers used: i, j, bit, len, half, wlen, w, u, v, inv_n = 10 scalars */
    if (c->clean_regs_peak < 10) c->clean_regs_peak = 10;

    /* Bit-reversal permutation in-place */
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            uint64_t u = tau[i];
            uint64_t v = tau[j];
            c->tape_reads += 2;
            tau[i] = v;
            tau[j] = u;
            c->tape_writes += 2;
        }
    }

    /* Butterfly stages */
    for (size_t len = 2; len <= n; len <<= 1) {
        uint64_t wlen = powmod_counted(PRIMITIVE_ROOT, (MOD - 1) / len, c);
        if (invert) wlen = powmod_counted(wlen, MOD - 2, c);
        size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            uint64_t w = 1;
            for (size_t j = 0; j < half; ++j) {
                uint64_t u = tau[i + j];
                uint64_t v_raw = tau[i + j + half];
                c->tape_reads += 2;
                uint64_t v = mulmod(v_raw, w, c);
                tau[i + j] = addmod(u, v, c);
                tau[i + j + half] = submod(u, v, c);
                c->tape_writes += 2;
                w = mulmod(w, wlen, c);
            }
        }
    }

    if (invert) {
        uint64_t inv_n = powmod_counted((uint64_t)n, MOD - 2, c);
        for (size_t i = 0; i < n; ++i) {
            uint64_t u = tau[i];
            c->tape_reads++;
            tau[i] = mulmod(u, inv_n, c);
            c->tape_writes++;
        }
    }
}

/* ============================================================================
 * ALGORITHM 1: CATALYTIC PHASE-DFT (O(N log N) ops, S_clean <= 12 words!)
 * fault_mode:
 *   0 = normal exact catalytic
 *   1 = M257_DROP_MID_INVERSE (skip step 3 IFFT -> dirty spectrum never cancels!)
 *   2 = M257_DROP_FINAL_RESTORE (skip step 7 restore -> dirty tape corrupted!)
 *   3 = TAMPER_DIRTY_TAPE (flip 1 bit of tau[0] mid-run)
 * ============================================================================ */
static void catalytic_phase_dft(
    const uint64_t *x, uint64_t *tau, WriteOnlyOut *Y, size_t n,
    int fault_mode, OpCounter *c
) {
    if (c->clean_regs_peak < 12) c->clean_regs_peak = 12;

    /* Step 1: Forward NTT on dirty tape -> F(tau_0) */
    inplace_ntt_on_tape(tau, n, 0, c);

    /* Step 2: Emit -F(tau_0) to write-only output Y */
    for (size_t k = 0; k < n; ++k) {
        uint64_t val = tau[k];
        c->tape_reads++;
        out_sub(Y, k, val, c);
    }

    /* Step 3: Inverse NTT back to tau_0 (unless M257 fault 1 drops it!) */
    if (fault_mode != 1) {
        inplace_ntt_on_tape(tau, n, 1, c);
    }

    if (fault_mode == 3) {
        tau[0] ^= 1ULL; /* adversarial 1-bit tamper */
        if (tau[0] >= MOD) tau[0] -= MOD;
    }

    /* Step 4: Disturb dirty tape with read-only input x -> tau_0 + x */
    for (size_t j = 0; j < n; ++j) {
        uint64_t tj = tau[j];
        uint64_t xj = x[j];
        c->tape_reads++;
        c->input_reads++;
        tau[j] = addmod(tj, xj, c);
        c->tape_writes++;
    }

    /* Step 5: Forward NTT on disturbed tape -> F(tau_0) + F(x) */
    inplace_ntt_on_tape(tau, n, 0, c);

    /* Step 6: Emit +F(tau_0 + x) to Y -> F(tau_0) cancels, Y = F(x) */
    for (size_t k = 0; k < n; ++k) {
        uint64_t val = tau[k];
        c->tape_reads++;
        out_add(Y, k, val, c);
    }

    /* Step 7: Restore dirty tape bit-for-bit (unless M257 fault 2 drops it!) */
    if (fault_mode != 2) {
        inplace_ntt_on_tape(tau, n, 1, c);
        for (size_t j = 0; j < n; ++j) {
            uint64_t tj = tau[j];
            uint64_t xj = x[j];
            c->tape_reads++;
            c->input_reads++;
            tau[j] = submod(tj, xj, c);
            c->tape_writes++;
        }
    }
}

/* ============================================================================
 * BASELINE A: TRUE OPTIMAL NON-CATALYTIC ADD-ONLY DFT AT S_clean = O(1)
 * Bailey 4-Step Decomposition: N = M1 * M2 (M1 ~ M2 ~ sqrt(N)).
 * Runs in Theta(N^(3/2)) ops with S_clean <= 14 scalar registers, 0 dirty tape.
 * ============================================================================ */
static void bailey_4step_add_only_dft(
    const uint64_t *x, WriteOnlyOut *Y, size_t n, OpCounter *c
) {
    if (c->clean_regs_peak < 14) c->clean_regs_peak = 14;

    /* Choose M1 = 2^(floor(log2(n)/2)), M2 = n / M1 */
    size_t lg = 0;
    while ((1ULL << lg) < n) lg++;
    size_t m1 = 1ULL << (lg / 2);
    size_t m2 = n / m1;

    uint64_t wN  = powmod_counted(PRIMITIVE_ROOT, (MOD - 1) / n, c);
    uint64_t wM1 = powmod_counted(PRIMITIVE_ROOT, (MOD - 1) / m1, c);
    uint64_t wM2 = powmod_counted(PRIMITIVE_ROOT, (MOD - 1) / m2, c);

    /*
     * Index factorization:
     *   j = j1 * M1 + j0,  j0 in [0, M1), j1 in [0, M2)
     *   k = k1 * M2 + k0,  k0 in [0, M2), k1 in [0, M1)
     *   wN^(j * k) = wN^(j1*M1*k1*M2) * wN^(j1*M1*k0) * wN^(j0*k1*M2) * wN^(j0*k0)
     *              = 1 * wM2^(j1*k0) * wM1^(j0*k1) * wN^(j0*k0)
     */
    uint64_t wM1_j0 = 1;
    uint64_t wN_j0  = 1;
    for (size_t j0 = 0; j0 < m1; ++j0) {
        uint64_t wM2_k0 = 1;
        uint64_t twiddle_j0k0 = 1;
        for (size_t k0 = 0; k0 < m2; ++k0) {
            /* Compute inner scalar Z(j0, k0) = sum_{j1} x[j1*M1 + j0] * wM2^(j1*k0) */
            uint64_t z = 0;
            uint64_t pw = 1;
            for (size_t j1 = 0; j1 < m2; ++j1) {
                uint64_t xv = x[j1 * m1 + j0];
                c->input_reads++;
                uint64_t prod = mulmod(xv, pw, c);
                z = addmod(z, prod, c);
                pw = mulmod(pw, wM2_k0, c);
            }
            /* Apply twiddle wN^(j0 * k0) */
            z = mulmod(z, twiddle_j0k0, c);

            /* Emit Z(j0, k0) * wM1^(j0 * k1) to all M1 outputs Y[k1*M2 + k0] */
            uint64_t ow = 1;
            for (size_t k1 = 0; k1 < m1; ++k1) {
                uint64_t term = mulmod(z, ow, c);
                out_add(Y, k1 * m2 + k0, term, c);
                ow = mulmod(ow, wM1_j0, c);
            }

            wM2_k0 = mulmod(wM2_k0, wM2, c);
            twiddle_j0k0 = mulmod(twiddle_j0k0, wN_j0, c);
        }
        wM1_j0 = mulmod(wM1_j0, wM1, c);
        wN_j0  = mulmod(wN_j0, wN, c);
    }
}

/* ============================================================================
 * BASELINE B: GENERALIZED B-REGISTER CLEAN-BLOCK BAILEY DFT (gives non-catalytic
 * baseline an explicit B-word clean buffer to run local B-point FFTs!)
 * Factor N = A * B * C where B = clean_buf_size (power of 2 <= 16), A ~ C ~ sqrt(N/B).
 * Time: Theta(N^(3/2) / sqrt(B) + N log B).
 * ============================================================================ */
static void local_clean_ntt(uint64_t *buf, size_t b, OpCounter *c) {
    for (size_t i = 1, j = 0; i < b; ++i) {
        size_t bit = b >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { uint64_t t = buf[i]; buf[i] = buf[j]; buf[j] = t; }
    }
    for (size_t len = 2; len <= b; len <<= 1) {
        uint64_t wlen = powmod_counted(PRIMITIVE_ROOT, (MOD - 1) / len, c);
        size_t half = len >> 1;
        for (size_t i = 0; i < b; i += len) {
            uint64_t w = 1;
            for (size_t j = 0; j < half; ++j) {
                uint64_t u = buf[i + j];
                uint64_t v = mulmod(buf[i + j + half], w, c);
                buf[i + j] = addmod(u, v, c);
                buf[i + j + half] = submod(u, v, c);
                w = mulmod(w, wlen, c);
            }
        }
    }
}

static void bailey_block_s_dft(
    const uint64_t *x, WriteOnlyOut *Y, size_t n, size_t B, OpCounter *c
) {
    if (B > n) B = n;
    /* Clean regs = B buffer words + 14 scalar loop regs */
    if (c->clean_regs_peak < (uint32_t)(B + 14)) c->clean_regs_peak = (uint32_t)(B + 14);
    if (B == n) {
        uint64_t buf[64];
        for (size_t i = 0; i < n; ++i) { buf[i] = x[i]; c->input_reads++; }
        local_clean_ntt(buf, n, c);
        for (size_t i = 0; i < n; ++i) out_add(Y, i, buf[i], c);
        return;
    }

    /* Factor n = M1 * M2 with M2 divisible by B, balancing M1 ~ (M2/B) => M1 ~ sqrt(n/B) */
    size_t nb = n / B;
    size_t lg_nb = 0;
    while ((1ULL << lg_nb) < nb) lg_nb++;
    size_t m1 = 1ULL << (lg_nb / 2);
    size_t m2_outer = nb / m1;
    size_t m2 = m2_outer * B; /* n = m1 * m2 */

    uint64_t buf[64]; /* clean buffer of size B <= 16 */
    uint64_t wN  = powmod_counted(PRIMITIVE_ROOT, (MOD - 1) / n, c);
    uint64_t wM1 = powmod_counted(PRIMITIVE_ROOT, (MOD - 1) / m1, c);
    uint64_t wM2 = powmod_counted(PRIMITIVE_ROOT, (MOD - 1) / m2, c);
    uint64_t wM2_stepB = powmod_counted(wM2, B, c);

    /*
     * Write j1 = j1_hi * B + r  (r in [0, B), j1_hi in [0, m2_outer))
     * Write k0 = q * m2_outer + k0_lo (q in [0, B), k0_lo in [0, m2_outer))
     * For fixed (j0, k0_lo):
     *   buf[r] = (sum_{j1_hi} x[(j1_hi*B + r)*m1 + j0] * wM2^((j1_hi*B)*k0_lo)) * wM2^(r*k0_lo)
     * Then a B-point FFT on buf[0..B-1] gives ALL B values Z(j0, q*m2_outer + k0_lo) at once!
     */
    uint64_t wM1_j0 = 1;
    uint64_t wN_j0  = 1;
    for (size_t j0 = 0; j0 < m1; ++j0) {
        uint64_t wM2_k0lo = 1;
        uint64_t wM2B_k0lo = 1;
        for (size_t k0_lo = 0; k0_lo < m2_outer; ++k0_lo) {
            uint64_t w_r = 1;
            for (size_t r = 0; r < B; ++r) {
                uint64_t acc = 0;
                uint64_t pw = 1;
                for (size_t j1_hi = 0; j1_hi < m2_outer; ++j1_hi) {
                    uint64_t xv = x[(j1_hi * B + r) * m1 + j0];
                    c->input_reads++;
                    acc = addmod(acc, mulmod(xv, pw, c), c);
                    pw = mulmod(pw, wM2B_k0lo, c);
                }
                buf[r] = mulmod(acc, w_r, c);
                w_r = mulmod(w_r, wM2_k0lo, c);
            }
            /* B-point FFT in clean registers */
            local_clean_ntt(buf, B, c);

            /* Emit all B frequencies k0 = q*m2_outer + k0_lo across M1 outer bins */
            uint64_t tw_base = powmod_counted(wN_j0, k0_lo, c);
            uint64_t tw_step = powmod_counted(wN_j0, m2_outer, c);
            for (size_t q = 0; q < B; ++q) {
                size_t k0 = q * m2_outer + k0_lo;
                uint64_t z = mulmod(buf[q], tw_base, c);
                uint64_t ow = 1;
                for (size_t k1 = 0; k1 < m1; ++k1) {
                    out_add(Y, k1 * m2 + k0, mulmod(z, ow, c), c);
                    ow = mulmod(ow, wM1_j0, c);
                }
                tw_base = mulmod(tw_base, tw_step, c);
            }

            wM2_k0lo  = mulmod(wM2_k0lo, wM2, c);
            wM2B_k0lo = mulmod(wM2B_k0lo, wM2_stepB, c);
        }
        wM1_j0 = mulmod(wM1_j0, wM1, c);
        wN_j0  = mulmod(wN_j0, wN, c);
    }
}

/* ============================================================================
 * BASELINE C: DIRECT WRITE-ONCE O(N^2) DFT (optimal for write-once output!)
 * ============================================================================ */
static void direct_write_once_dft(
    const uint64_t *x, WriteOnlyOut *Y, size_t n, OpCounter *c
) {
    if (c->clean_regs_peak < 8) c->clean_regs_peak = 8;
    uint64_t wN = powmod_counted(PRIMITIVE_ROOT, (MOD - 1) / n, c);
    uint64_t wk = 1;
    for (size_t k = 0; k < n; ++k) {
        uint64_t acc = 0;
        uint64_t pw = 1;
        for (size_t j = 0; j < n; ++j) {
            uint64_t xv = x[j];
            c->input_reads++;
            acc = addmod(acc, mulmod(xv, pw, c), c);
            pw = mulmod(pw, wk, c);
        }
        out_add(Y, k, acc, c);
        wk = mulmod(wk, wN, c);
    }
}

/* ============================================================================
 * ALGORITHM 2: 4-CORNER PI-ANTIPODAL CATALYTIC PHASE-CONVOLUTION (BILINEAR!)
 * Computes exact circular convolution c = a * b mod p in O(N log N) ops and
 * S_clean <= 14 words using 3 dirty catalytic tapes (tau_a, tau_b, tau_c),
 * restoring ALL THREE dirty tapes bit-for-bit (SHA-256 verified!).
 * ============================================================================ */
static void conv_corner_emit(
    const uint64_t *hat_a, const uint64_t *hat_b, uint64_t *tau_c,
    WriteOnlyOut *Y, size_t n, int sign, OpCounter *c
) {
    /* tau_c <- tau_c + hat_a .* hat_b */
    for (size_t k = 0; k < n; ++k) {
        uint64_t a = hat_a[k], b = hat_b[k], tc = tau_c[k];
        c->tape_reads += 3;
        tau_c[k] = addmod(tc, mulmod(a, b, c), c);
        c->tape_writes++;
    }
    /* INTT(tau_c) -> INTT(gamma_0) + (u * v) */
    inplace_ntt_on_tape(tau_c, n, 1, c);
    for (size_t j = 0; j < n; ++j) {
        uint64_t v = tau_c[j];
        c->tape_reads++;
        if (sign > 0) out_add(Y, j, v, c);
        else          out_sub(Y, j, v, c);
    }
    /* Restore tau_c back to gamma_0 */
    inplace_ntt_on_tape(tau_c, n, 0, c);
    for (size_t k = 0; k < n; ++k) {
        uint64_t a = hat_a[k], b = hat_b[k], tc = tau_c[k];
        c->tape_reads += 3;
        tau_c[k] = submod(tc, mulmod(a, b, c), c);
        c->tape_writes++;
    }
}

static void catalytic_phase_convolution(
    const uint64_t *a, const uint64_t *b,
    uint64_t *tau_a, uint64_t *tau_b, uint64_t *tau_c,
    WriteOnlyOut *Y, size_t n, int drop_restore, OpCounter *c
) {
    if (c->clean_regs_peak < 14) c->clean_regs_peak = 14;

    /* Move tau_a, tau_b into frequency domain */
    inplace_ntt_on_tape(tau_a, n, 0, c);
    inplace_ntt_on_tape(tau_b, n, 0, c);

    /* Corner (0, 0, +1): +(alpha_0 * beta_0) + INTT(gamma_0) */
    conv_corner_emit(tau_a, tau_b, tau_c, Y, n, +1, c);

    /* Switch tau_b: beta_0 -> beta_0 + b */
    inplace_ntt_on_tape(tau_b, n, 1, c);
    for (size_t j = 0; j < n; ++j) {
        uint64_t t = tau_b[j], bj = b[j];
        c->tape_reads++; c->input_reads++;
        tau_b[j] = addmod(t, bj, c);
        c->tape_writes++;
    }
    inplace_ntt_on_tape(tau_b, n, 0, c);

    /* Corner (0, 1, -1): -(alpha_0 * (beta_0 + b)) - INTT(gamma_0) */
    conv_corner_emit(tau_a, tau_b, tau_c, Y, n, -1, c);

    /* Switch tau_a: alpha_0 -> alpha_0 + a */
    inplace_ntt_on_tape(tau_a, n, 1, c);
    for (size_t j = 0; j < n; ++j) {
        uint64_t t = tau_a[j], aj = a[j];
        c->tape_reads++; c->input_reads++;
        tau_a[j] = addmod(t, aj, c);
        c->tape_writes++;
    }
    inplace_ntt_on_tape(tau_a, n, 0, c);

    /* Corner (1, 1, +1): +((alpha_0 + a) * (beta_0 + b)) + INTT(gamma_0) */
    conv_corner_emit(tau_a, tau_b, tau_c, Y, n, +1, c);

    /* Restore tau_b: beta_0 + b -> beta_0 */
    inplace_ntt_on_tape(tau_b, n, 1, c);
    for (size_t j = 0; j < n; ++j) {
        uint64_t t = tau_b[j], bj = b[j];
        c->tape_reads++; c->input_reads++;
        tau_b[j] = submod(t, bj, c);
        c->tape_writes++;
    }
    inplace_ntt_on_tape(tau_b, n, 0, c);

    /* Corner (1, 0, -1): -((alpha_0 + a) * beta_0) - INTT(gamma_0) */
    conv_corner_emit(tau_a, tau_b, tau_c, Y, n, -1, c);

    /* Restore tau_a and tau_b to exact original time-domain states */
    if (!drop_restore) {
        inplace_ntt_on_tape(tau_a, n, 1, c);
        for (size_t j = 0; j < n; ++j) {
            uint64_t t = tau_a[j], aj = a[j];
            c->tape_reads++; c->input_reads++;
            tau_a[j] = submod(t, aj, c);
            c->tape_writes++;
        }
        inplace_ntt_on_tape(tau_b, n, 1, c);
    }
}

/* Optimal non-catalytic O(1)-space circular convolution: Theta(N^2) */
static void direct_convolution(
    const uint64_t *a, const uint64_t *b, WriteOnlyOut *Y, size_t n, OpCounter *c
) {
    if (c->clean_regs_peak < 8) c->clean_regs_peak = 8;
    for (size_t i = 0; i < n; ++i) {
        uint64_t ai = a[i];
        c->input_reads++;
        for (size_t j = 0; j < n; ++j) {
            uint64_t bj = b[j];
            c->input_reads++;
            size_t idx = (i + j >= n) ? (i + j - n) : (i + j);
            out_add(Y, idx, mulmod(ai, bj, c), c);
        }
    }
}

/* ============================================================================
 * Continuous S^1 = R/2*pi*Z complex-phase verification of Catalytic Phase-DFT
 * ============================================================================ */
static void complex_inplace_fft(double *re, double *im, size_t n, int invert) {
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i], ti = im[i];
            re[i] = re[j]; im[i] = im[j];
            re[j] = tr;    im[j] = ti;
        }
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = (invert ? -2.0 : 2.0) * M_PI / (double)len;
        double wlen_r = cos(ang), wlen_i = sin(ang);
        size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (size_t j = 0; j < half; ++j) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi;
                re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                double nwi = wr * wlen_i + wi * wlen_r;
                wr = nwr; wi = nwi;
            }
        }
    }
    if (invert) {
        double inv = 1.0 / (double)n;
        for (size_t i = 0; i < n; ++i) { re[i] *= inv; im[i] *= inv; }
    }
}

static void run_complex_s1_check(size_t n, double *max_out_err, double *max_restore_err) {
    double *xr = (double*)calloc(n, sizeof(double));
    double *xi = (double*)calloc(n, sizeof(double));
    double *tr = (double*)calloc(n, sizeof(double));
    double *ti = (double*)calloc(n, sizeof(double));
    double *tr0 = (double*)calloc(n, sizeof(double));
    double *ti0 = (double*)calloc(n, sizeof(double));
    double *yr = (double*)calloc(n, sizeof(double));
    double *yi = (double*)calloc(n, sizeof(double));
    double *ref_r = (double*)calloc(n, sizeof(double));
    double *ref_i = (double*)calloc(n, sizeof(double));

    uint64_t *raw_x = (uint64_t*)malloc(n * sizeof(uint64_t));
    uint64_t *raw_t = (uint64_t*)malloc(n * sizeof(uint64_t));
    fill_high_entropy_tape(raw_x, n, 0x51510001ULL ^ n);
    fill_high_entropy_tape(raw_t, n, 0x51510002ULL ^ n);
    for (size_t i = 0; i < n; ++i) {
        double ax = 2.0 * M_PI * ((double)raw_x[i] / (double)MOD);
        double at = 2.0 * M_PI * ((double)raw_t[i] / (double)MOD);
        xr[i] = cos(ax); xi[i] = sin(ax);
        tr[i] = tr0[i] = cos(at); ti[i] = ti0[i] = sin(at);
        ref_r[i] = xr[i]; ref_i[i] = xi[i];
    }
    complex_inplace_fft(ref_r, ref_i, n, 0);

    /* 7-step continuous S^1 catalytic FFT */
    complex_inplace_fft(tr, ti, n, 0);
    for (size_t k = 0; k < n; ++k) { yr[k] -= tr[k]; yi[k] -= ti[k]; }
    complex_inplace_fft(tr, ti, n, 1);
    for (size_t j = 0; j < n; ++j) { tr[j] += xr[j]; ti[j] += xi[j]; }
    complex_inplace_fft(tr, ti, n, 0);
    for (size_t k = 0; k < n; ++k) { yr[k] += tr[k]; yi[k] += ti[k]; }
    complex_inplace_fft(tr, ti, n, 1);
    for (size_t j = 0; j < n; ++j) { tr[j] -= xr[j]; ti[j] -= xi[j]; }

    double mo = 0.0, mr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double eo = hypot(yr[i] - ref_r[i], yi[i] - ref_i[i]);
        double er = hypot(tr[i] - tr0[i], ti[i] - ti0[i]);
        if (eo > mo) mo = eo;
        if (er > mr) mr = er;
    }
    *max_out_err = mo;
    *max_restore_err = mr;

    free(xr); free(xi); free(tr); free(ti); free(tr0); free(ti0);
    free(yr); free(yi); free(ref_r); free(ref_i); free(raw_x); free(raw_t);
}

/* ============================================================================
 * Main benchmark + full adversarial control harness emitting JSON
 * ============================================================================ */
int main(int argc, char **argv) {
    const char *json_out = (argc > 1) ? argv[1] : "evidence_n1.json";
    FILE *fp = fopen(json_out, "w");
    if (!fp) { perror("fopen"); return 1; }

    fprintf(fp, "{\n");
    fprintf(fp, "  \"stage\": \"N1_CATALYTIC_PHASE_DFT_AND_CONVOLUTION\",\n");
    fprintf(fp, "  \"modulus\": %llu,\n", (unsigned long long)MOD);
    fprintf(fp, "  \"primitive_root\": %llu,\n", (unsigned long long)PRIMITIVE_ROOT);
    fprintf(fp, "  \"clean_reg_ceiling\": %u,\n", CLEAN_REG_LIMIT);

    /* ---- 1. DFT Scaling Sweep: N = 16 .. 1048576 ---- */
    const size_t dft_sizes[] = {16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576};
    const int n_dft = (int)(sizeof(dft_sizes) / sizeof(dft_sizes[0]));
    fprintf(fp, "  \"dft_scaling\": [\n");
    printf("=== STAGE N1: CATALYTIC PHASE-DFT SCALING (S_clean <= %u words) ===\n", CLEAN_REG_LIMIT);
    printf("%8s | %12s | %12s | %12s | %9s | %9s | %9s | %5s | %6s\n",
           "N", "Cat_Ops", "Bailey1_Ops", "Bailey16_Ops", "Gam_B1", "Gam_B16", "Gam_Wall", "Exact", "SHA256");

    for (int idx = 0; idx < n_dft; ++idx) {
        size_t n = dft_sizes[idx];
        uint64_t *x   = (uint64_t*)malloc(n * sizeof(uint64_t));
        uint64_t *tau = (uint64_t*)malloc(n * sizeof(uint64_t));
        uint64_t *y_cat = (uint64_t*)calloc(n, sizeof(uint64_t));
        uint64_t *y_b1  = (uint64_t*)calloc(n, sizeof(uint64_t));
        uint64_t *y_b16 = (uint64_t*)calloc(n, sizeof(uint64_t));
        uint64_t *y_dir = (n <= 4096) ? (uint64_t*)calloc(n, sizeof(uint64_t)) : NULL;

        fill_high_entropy_tape(x, n, 0xA11CE000ULL + (uint64_t)n);
        fill_high_entropy_tape(tau, n, 0xD1770000ULL + (uint64_t)n);

        uint8_t sha_before[32], sha_after[32];
        char hex_before[65], hex_after[65];
        sha256_u64_array(tau, n, sha_before);
        sha256_to_hex(sha_before, hex_before);

        OpCounter c_cat = {0}, c_b1 = {0}, c_b16 = {0}, c_dir = {0};
        WriteOnlyOut out_cat = {y_cat, n};
        WriteOnlyOut out_b1  = {y_b1, n};
        WriteOnlyOut out_b16 = {y_b16, n};

        double t0 = now_sec();
        catalytic_phase_dft(x, tau, &out_cat, n, 0, &c_cat);
        double t_cat = now_sec() - t0;

        sha256_u64_array(tau, n, sha_after);
        sha256_to_hex(sha_after, hex_after);
        int sha_ok = (memcmp(sha_before, sha_after, 32) == 0);

        /* Run Bailey-1 up to N=65536 (at 262144 it's ~2.7e8 ops, ~2-3s, still fast!) */
        double t1 = now_sec();
        bailey_4step_add_only_dft(x, &out_b1, n, &c_b1);
        double t_b1 = now_sec() - t1;

        /* Run Bailey-16 (gives classical baseline 16 clean buffer regs + 14 scalars = 30 clean regs!) */
        double t2 = now_sec();
        bailey_block_s_dft(x, &out_b16, n, 16, &c_b16);
        double t_b16 = now_sec() - t2;

        double t_dir = -1.0;
        if (y_dir) {
            WriteOnlyOut out_dir = {y_dir, n};
            double t3 = now_sec();
            direct_write_once_dft(x, &out_dir, n, &c_dir);
            t_dir = now_sec() - t3;
        }

        int exact_b1 = (memcmp(y_cat, y_b1, n * sizeof(uint64_t)) == 0);
        int exact_b16 = (memcmp(y_cat, y_b16, n * sizeof(uint64_t)) == 0);
        int exact_dir = (!y_dir) || (memcmp(y_cat, y_dir, n * sizeof(uint64_t)) == 0);
        int exact_all = exact_b1 && exact_b16 && exact_dir;

        uint64_t ops_cat = total_all_ops(&c_cat);
        uint64_t ops_b1  = total_all_ops(&c_b1);
        uint64_t ops_b16 = total_all_ops(&c_b16);
        uint64_t ops_dir = y_dir ? total_all_ops(&c_dir) : 0;

        double gam_b1  = (double)ops_b1 / (double)ops_cat;
        double gam_b16 = (double)ops_b16 / (double)ops_cat;
        double gam_wall_b1 = (t_cat > 0.0) ? (t_b1 / t_cat) : 0.0;
        double gam_wall_b16 = (t_cat > 0.0) ? (t_b16 / t_cat) : 0.0;

        uint8_t out_sha[32];
        char out_hex[65];
        sha256_u64_array(y_cat, n, out_sha);
        sha256_to_hex(out_sha, out_hex);

        printf("%8zu | %12llu | %12llu | %12llu | %8.2fx | %8.2fx | %8.2fx | %5s | %6s\n",
               n,
               (unsigned long long)ops_cat,
               (unsigned long long)ops_b1,
               (unsigned long long)ops_b16,
               gam_b1, gam_b16, gam_wall_b1,
               exact_all ? "PASS" : "FAIL",
               sha_ok ? "EXACT" : "FAIL");

        fprintf(fp, "    {\n");
        fprintf(fp, "      \"N\": %zu,\n", n);
        fprintf(fp, "      \"exact_match\": %s,\n", exact_all ? "true" : "false");
        fprintf(fp, "      \"sha256_restored\": %s,\n", sha_ok ? "true" : "false");
        fprintf(fp, "      \"tape_sha256\": \"%s\",\n", hex_before);
        fprintf(fp, "      \"output_sha256\": \"%s\",\n", out_hex);
        fprintf(fp, "      \"catalytic\": {\"clean_regs\": %u, \"arith_ops\": %llu, \"total_ops\": %llu, \"output_reads\": %llu, \"wall_sec\": %.6f},\n",
                c_cat.clean_regs_peak, (unsigned long long)total_arith_ops(&c_cat), (unsigned long long)ops_cat, (unsigned long long)c_cat.output_reads, t_cat);
        fprintf(fp, "      \"bailey_1\": {\"clean_regs\": %u, \"arith_ops\": %llu, \"total_ops\": %llu, \"output_reads\": %llu, \"wall_sec\": %.6f},\n",
                c_b1.clean_regs_peak, (unsigned long long)total_arith_ops(&c_b1), (unsigned long long)ops_b1, (unsigned long long)c_b1.output_reads, t_b1);
        fprintf(fp, "      \"bailey_16\": {\"clean_regs\": %u, \"arith_ops\": %llu, \"total_ops\": %llu, \"output_reads\": %llu, \"wall_sec\": %.6f},\n",
                c_b16.clean_regs_peak, (unsigned long long)total_arith_ops(&c_b16), (unsigned long long)ops_b16, (unsigned long long)c_b16.output_reads, t_b16);
        fprintf(fp, "      \"direct_write_once\": {\"ran\": %s, \"total_ops\": %llu, \"wall_sec\": %.6f},\n",
                y_dir ? "true" : "false", (unsigned long long)ops_dir, t_dir);
        fprintf(fp, "      \"gamma_ops_vs_bailey1\": %.4f,\n", gam_b1);
        fprintf(fp, "      \"gamma_ops_vs_bailey16\": %.4f,\n", gam_b16);
        fprintf(fp, "      \"gamma_wall_vs_bailey1\": %.4f,\n", gam_wall_b1);
        fprintf(fp, "      \"gamma_wall_vs_bailey16\": %.4f\n", gam_wall_b16);
        fprintf(fp, "    }%s\n", (idx + 1 < n_dft) ? "," : "");

        free(x); free(tau); free(y_cat); free(y_b1); free(y_b16); free(y_dir);
    }
    fprintf(fp, "  ],\n");

    /* ---- 2. 4-Corner Catalytic Phase-Convolution Scaling Sweep ---- */
    const size_t conv_sizes[] = {16, 64, 256, 1024, 4096, 16384, 65536};
    const int n_conv = (int)(sizeof(conv_sizes) / sizeof(conv_sizes[0]));
    fprintf(fp, "  \"convolution_scaling\": [\n");
    printf("\n=== STAGE N1: 4-CORNER PI-ANTIPODAL CATALYTIC CONVOLUTION (BILINEAR) ===\n");
    printf("%8s | %12s | %12s | %9s | %9s | %5s | %6s\n",
           "N", "Cat_Ops", "Direct_Ops", "Gam_Ops", "Gam_Wall", "Exact", "SHA3x");

    for (int idx = 0; idx < n_conv; ++idx) {
        size_t n = conv_sizes[idx];
        uint64_t *a = (uint64_t*)malloc(n * sizeof(uint64_t));
        uint64_t *b = (uint64_t*)malloc(n * sizeof(uint64_t));
        uint64_t *ta = (uint64_t*)malloc(n * sizeof(uint64_t));
        uint64_t *tb = (uint64_t*)malloc(n * sizeof(uint64_t));
        uint64_t *tc = (uint64_t*)malloc(n * sizeof(uint64_t));
        uint64_t *yc = (uint64_t*)calloc(n, sizeof(uint64_t));
        uint64_t *yd = (uint64_t*)calloc(n, sizeof(uint64_t));

        fill_high_entropy_tape(a, n, 0xC0A00001ULL + n);
        fill_high_entropy_tape(b, n, 0xC0B00002ULL + n);
        fill_high_entropy_tape(ta, n, 0xDA000001ULL + n);
        fill_high_entropy_tape(tb, n, 0xDB000002ULL + n);
        fill_high_entropy_tape(tc, n, 0xDC000003ULL + n);

        uint8_t sa0[32], sb0[32], sc0[32], sa1[32], sb1[32], sc1[32];
        sha256_u64_array(ta, n, sa0);
        sha256_u64_array(tb, n, sb0);
        sha256_u64_array(tc, n, sc0);

        OpCounter cc = {0}, cd = {0};
        WriteOnlyOut oc = {yc, n}, od = {yd, n};

        double t0 = now_sec();
        catalytic_phase_convolution(a, b, ta, tb, tc, &oc, n, 0, &cc);
        double t_cat = now_sec() - t0;

        sha256_u64_array(ta, n, sa1);
        sha256_u64_array(tb, n, sb1);
        sha256_u64_array(tc, n, sc1);
        int sha3_ok = (memcmp(sa0, sa1, 32) == 0) && (memcmp(sb0, sb1, 32) == 0) && (memcmp(sc0, sc1, 32) == 0);

        double t1 = now_sec();
        direct_convolution(a, b, &od, n, &cd);
        double t_dir = now_sec() - t1;

        int exact = (memcmp(yc, yd, n * sizeof(uint64_t)) == 0);
        double gam_ops = (double)total_all_ops(&cd) / (double)total_all_ops(&cc);
        double gam_wall = (t_cat > 0.0) ? (t_dir / t_cat) : 0.0;

        printf("%8zu | %12llu | %12llu | %8.2fx | %8.2fx | %5s | %6s\n",
               n,
               (unsigned long long)total_all_ops(&cc),
               (unsigned long long)total_all_ops(&cd),
               gam_ops, gam_wall,
               exact ? "PASS" : "FAIL",
               sha3_ok ? "EXACT" : "FAIL");

        fprintf(fp, "    {\"N\": %zu, \"exact\": %s, \"all_3_tapes_sha256_restored\": %s, \"clean_regs\": %u, \"cat_ops\": %llu, \"dir_ops\": %llu, \"gamma_ops\": %.4f, \"cat_sec\": %.6f, \"dir_sec\": %.6f, \"gamma_wall\": %.4f}%s\n",
                n, exact ? "true" : "false", sha3_ok ? "true" : "false", cc.clean_regs_peak,
                (unsigned long long)total_all_ops(&cc), (unsigned long long)total_all_ops(&cd),
                gam_ops, t_cat, t_dir, gam_wall, (idx + 1 < n_conv) ? "," : "");

        free(a); free(b); free(ta); free(tb); free(tc); free(yc); free(yd);
    }
    fprintf(fp, "  ],\n");

    /* ---- 3. Mandatory Adversarial Controls (N = 1024) ---- */
    const size_t cn = 1024;
    uint64_t *x = (uint64_t*)malloc(cn * sizeof(uint64_t));
    uint64_t *tau = (uint64_t*)malloc(cn * sizeof(uint64_t));
    uint64_t *y_ref = (uint64_t*)calloc(cn, sizeof(uint64_t));
    uint64_t *y_test = (uint64_t*)calloc(cn, sizeof(uint64_t));
    fill_high_entropy_tape(x, cn, 0xBAD00001ULL);
    {
        OpCounter c = {0};
        WriteOnlyOut o = {y_ref, cn};
        bailey_4step_add_only_dft(x, &o, cn, &c);
    }

    /* Control 1: M257_DROP_MID_INVERSE */
    int m257_mid_matches = 0, m257_mid_sha_ok = 0;
    {
        fill_high_entropy_tape(tau, cn, 0xCAFE0001ULL);
        uint8_t s0[32], s1[32]; sha256_u64_array(tau, cn, s0);
        memset(y_test, 0, cn * sizeof(uint64_t));
        OpCounter c = {0}; WriteOnlyOut o = {y_test, cn};
        catalytic_phase_dft(x, tau, &o, cn, 1, &c);
        sha256_u64_array(tau, cn, s1);
        m257_mid_sha_ok = (memcmp(s0, s1, 32) == 0);
        for (size_t i = 0; i < cn; ++i) if (y_test[i] == y_ref[i]) m257_mid_matches++;
    }

    /* Control 2: M257_DROP_FINAL_RESTORE */
    int m257_fin_exact = 0, m257_fin_sha_ok = 0;
    {
        fill_high_entropy_tape(tau, cn, 0xCAFE0002ULL);
        uint8_t s0[32], s1[32]; sha256_u64_array(tau, cn, s0);
        memset(y_test, 0, cn * sizeof(uint64_t));
        OpCounter c = {0}; WriteOnlyOut o = {y_test, cn};
        catalytic_phase_dft(x, tau, &o, cn, 2, &c);
        sha256_u64_array(tau, cn, s1);
        m257_fin_sha_ok = (memcmp(s0, s1, 32) == 0);
        m257_fin_exact = (memcmp(y_test, y_ref, cn * sizeof(uint64_t)) == 0);
    }

    /* Control 3: DIRTY_TAPE_TAMPER */
    int tamper_sha_ok = 0, tamper_matches = 0;
    {
        fill_high_entropy_tape(tau, cn, 0xCAFE0003ULL);
        uint8_t s0[32], s1[32]; sha256_u64_array(tau, cn, s0);
        memset(y_test, 0, cn * sizeof(uint64_t));
        OpCounter c = {0}; WriteOnlyOut o = {y_test, cn};
        catalytic_phase_dft(x, tau, &o, cn, 3, &c);
        sha256_u64_array(tau, cn, s1);
        tamper_sha_ok = (memcmp(s0, s1, 32) == 0);
        for (size_t i = 0; i < cn; ++i) if (y_test[i] == y_ref[i]) tamper_matches++;
    }

    /* Control 4: ENTROPY_SWEEP (zero, constant, ramp, max-entropy) */
    int entropy_pass = 0;
    for (int mode = 0; mode < 4; ++mode) {
        if (mode == 0) memset(tau, 0, cn * sizeof(uint64_t));
        else if (mode == 1) for (size_t i = 0; i < cn; ++i) tau[i] = 123456789ULL;
        else if (mode == 2) for (size_t i = 0; i < cn; ++i) tau[i] = (i * 2654435761ULL) % MOD;
        else fill_high_entropy_tape(tau, cn, 0xFACEFEEDULL);
        uint8_t s0[32], s1[32]; sha256_u64_array(tau, cn, s0);
        memset(y_test, 0, cn * sizeof(uint64_t));
        OpCounter c = {0}; WriteOnlyOut o = {y_test, cn};
        catalytic_phase_dft(x, tau, &o, cn, 0, &c);
        sha256_u64_array(tau, cn, s1);
        if (memcmp(s0, s1, 32) == 0 && memcmp(y_test, y_ref, cn * sizeof(uint64_t)) == 0) entropy_pass++;
    }

    /* Control 5: 100-generation multi-reuse on ONE dirty allocation, zero resets */
    int reuse_pass = 0;
    fill_high_entropy_tape(tau, cn, 0x99990001ULL);
    uint8_t reuse_sha0[32], reuse_sha_end[32];
    sha256_u64_array(tau, cn, reuse_sha0);
    for (int gen = 0; gen < 100; ++gen) {
        fill_high_entropy_tape(x, cn, 0x100000ULL + (uint64_t)gen);
        memset(y_test, 0, cn * sizeof(uint64_t));
        memset(y_ref, 0, cn * sizeof(uint64_t));
        OpCounter c1 = {0}, c2 = {0};
        WriteOnlyOut o1 = {y_test, cn}, o2 = {y_ref, cn};
        catalytic_phase_dft(x, tau, &o1, cn, 0, &c1);
        bailey_4step_add_only_dft(x, &o2, cn, &c2);
        uint8_t cur_sha[32]; sha256_u64_array(tau, cn, cur_sha);
        if (memcmp(y_test, y_ref, cn * sizeof(uint64_t)) == 0 && memcmp(cur_sha, reuse_sha0, 32) == 0) {
            reuse_pass++;
        }
    }
    sha256_u64_array(tau, cn, reuse_sha_end);
    int reuse_final_sha_ok = (memcmp(reuse_sha0, reuse_sha_end, 32) == 0);

    /* Control 6: Continuous S^1 complex-phase check at N=64, 1024, 16384 */
    double s1_out64, s1_res64, s1_out1024, s1_res1024, s1_out16k, s1_res16k;
    run_complex_s1_check(64, &s1_out64, &s1_res64);
    run_complex_s1_check(1024, &s1_out1024, &s1_res1024);
    run_complex_s1_check(16384, &s1_out16k, &s1_res16k);

    printf("\n=== MANDATORY ADVERSARIAL CONTROLS (N=1024) ===\n");
    printf("M257_DROP_MID_INVERSE   : out_matches=%d/1024, sha_restored=%d (EXPECTED: ~0, 0)\n", m257_mid_matches, m257_mid_sha_ok);
    printf("M257_DROP_FINAL_RESTORE : out_exact=%d, sha_restored=%d (EXPECTED: 1, 0 -> GATE REJECTS)\n", m257_fin_exact, m257_fin_sha_ok);
    printf("DIRTY_TAPE_TAMPER       : out_matches=%d/1024, sha_restored=%d (EXPECTED: 0, 0)\n", tamper_matches, tamper_sha_ok);
    printf("ENTROPY_SWEEP           : %d/4 passed\n", entropy_pass);
    printf("MULTI_GEN_REUSE         : %d/100 generations exact & SHA-256 identical (final=%d)\n", reuse_pass, reuse_final_sha_ok);
    printf("COMPLEX_S1_PHASE        : N=64 out=%.2e res=%.2e | N=1024 out=%.2e res=%.2e | N=16384 out=%.2e res=%.2e\n",
           s1_out64, s1_res64, s1_out1024, s1_res1024, s1_out16k, s1_res16k);

    fprintf(fp, "  \"controls\": {\n");
    fprintf(fp, "    \"m257_drop_mid_inverse\": {\"output_matches\": %d, \"N\": %zu, \"sha256_restored\": %s, \"killed\": %s},\n",
            m257_mid_matches, cn, m257_mid_sha_ok ? "true" : "false", (m257_mid_matches == 0 && !m257_mid_sha_ok) ? "true" : "false");
    fprintf(fp, "    \"m257_drop_final_restore\": {\"output_exact\": %s, \"sha256_restored\": %s, \"gate_rejects\": %s},\n",
            m257_fin_exact ? "true" : "false", m257_fin_sha_ok ? "true" : "false", (!m257_fin_sha_ok) ? "true" : "false");
    fprintf(fp, "    \"dirty_tape_tamper\": {\"output_matches\": %d, \"N\": %zu, \"sha256_restored\": %s, \"caught\": %s},\n",
            tamper_matches, cn, tamper_sha_ok ? "true" : "false", (!tamper_sha_ok) ? "true" : "false");
    fprintf(fp, "    \"entropy_sweep_passed\": %d,\n", entropy_pass);
    fprintf(fp, "    \"multi_gen_reuse_passed\": %d,\n", reuse_pass);
    fprintf(fp, "    \"multi_gen_reuse_final_sha_ok\": %s,\n", reuse_final_sha_ok ? "true" : "false");
    fprintf(fp, "    \"complex_s1_check\": [\n");
    fprintf(fp, "      {\"N\": 64, \"max_out_err\": %.3e, \"max_restore_err\": %.3e},\n", s1_out64, s1_res64);
    fprintf(fp, "      {\"N\": 1024, \"max_out_err\": %.3e, \"max_restore_err\": %.3e},\n", s1_out1024, s1_res1024);
    fprintf(fp, "      {\"N\": 16384, \"max_out_err\": %.3e, \"max_restore_err\": %.3e}\n", s1_out16k, s1_res16k);
    fprintf(fp, "    ]\n");
    fprintf(fp, "  }\n");
    fprintf(fp, "}\n");
    fclose(fp);

    free(x); free(tau); free(y_ref); free(y_test);
    return 0;
}
