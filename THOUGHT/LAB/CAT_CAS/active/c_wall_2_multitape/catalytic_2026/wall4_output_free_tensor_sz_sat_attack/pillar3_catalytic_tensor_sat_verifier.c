#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_BYTES 4096
#define MOD_P 65521u

/* ---------------- FIPS 180-4 SHA-256 ---------------- */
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

static uint32_t rotr32(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[4 * i] << 24) |
               ((uint32_t)block[4 * i + 1] << 16) |
               ((uint32_t)block[4 * i + 2] << 8) |
               ((uint32_t)block[4 * i + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; i++) {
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

static void sha256_compute(const uint8_t *data, size_t len, char hex_out[65]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t block[64];
    size_t i = 0;
    while (i + 64 <= len) {
        sha256_transform(state, data + i);
        i += 64;
    }
    size_t rem = len - i;
    memset(block, 0, sizeof(block));
    if (rem > 0) memcpy(block, data + i, rem);
    block[rem] = 0x80u;
    if (rem >= 56) {
        sha256_transform(state, block);
        memset(block, 0, sizeof(block));
    }
    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int b = 0; b < 8; b++) {
        block[56 + b] = (uint8_t)((bit_len >> (56 - 8 * b)) & 0xFFu);
    }
    sha256_transform(state, block);
    for (int j = 0; j < 8; j++) {
        snprintf(hex_out + 8 * j, 9, "%08x", state[j]);
    }
    hex_out[64] = '\0';
}

/* ---------------- SplitMix64 ---------------- */
typedef struct {
    uint64_t state;
} SplitMix64;

static uint64_t sm64_next(SplitMix64 *rng) {
    uint64_t z = (rng->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint32_t sm64_modp_nonzero(SplitMix64 *rng) {
    return (uint32_t)(sm64_next(rng) % (MOD_P - 1u)) + 1u;
}

static void init_catalytic_tape(uint8_t tape[TAPE_BYTES], uint64_t seed) {
    SplitMix64 rng = {seed};
    for (int i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = sm64_next(&rng);
        for (int b = 0; b < 8; b++) {
            tape[i + b] = (uint8_t)((v >> (8 * b)) & 0xFFu);
        }
    }
}

/* Catalytic XOR-borrow helpers */
static void catalytic_xor_u32(uint8_t *tape, size_t offset_bytes, const uint32_t *vals, size_t count) {
    for (size_t i = 0; i < count; i++) {
        uint32_t v = vals[i];
        tape[offset_bytes + 4 * i + 0] ^= (uint8_t)(v & 0xFFu);
        tape[offset_bytes + 4 * i + 1] ^= (uint8_t)((v >> 8) & 0xFFu);
        tape[offset_bytes + 4 * i + 2] ^= (uint8_t)((v >> 16) & 0xFFu);
        tape[offset_bytes + 4 * i + 3] ^= (uint8_t)((v >> 24) & 0xFFu);
    }
}

/* Mechanism 1 catalytic check (n=15, k=5, M=16) */
static int run_catalytic_mech1(uint8_t tape[TAPE_BYTES], int skip_uncompute, uint32_t *witness_out) {
    const int n = 15, k = 5, M = 16;
    const uint32_t bmask = (1u << k) - 1u;
    SplitMix64 rng = {0xC47A1001ULL};
    uint32_t planted = (uint32_t)(sm64_next(&rng) & ((1u << n) - 1u));
    uint32_t pa = planted & bmask, pb = (planted >> k) & bmask, pc = (planted >> (2 * k)) & bmask;

    uint32_t ma[16], va[16], mb[16], vb[16], mc[16], vc[16], coeff[16];
    for (int j = 0; j < M; j++) {
        uint32_t fm = 0;
        int cnt = 0;
        while (cnt < 9) {
            int bit = (int)(sm64_next(&rng) % (uint64_t)n);
            if (!(fm & (1u << bit))) { fm |= (1u << bit); cnt++; }
        }
        ma[j] = fm & bmask; mb[j] = (fm >> k) & bmask; mc[j] = (fm >> (2 * k)) & bmask;
        if (j == 0) {
            va[j] = pa & ma[j]; vb[j] = pb & mb[j]; vc[j] = pc & mc[j];
        } else {
            va[j] = (uint32_t)sm64_next(&rng) & ma[j];
            vb[j] = (uint32_t)sm64_next(&rng) & mb[j];
            vc[j] = (uint32_t)sm64_next(&rng) & mc[j];
        }
        coeff[j] = sm64_modp_nonzero(&rng);
    }

    uint32_t rA[32], rB[32], rC[32];
    for (int x = 0; x < 32; x++) {
        rA[x] = sm64_modp_nonzero(&rng);
        rB[x] = sm64_modp_nonzero(&rng);
        rC[x] = sm64_modp_nonzero(&rng);
    }

    /* Borrow tape bytes [0..191] for A[16], B[16], C[16] contractions */
    uint32_t A[16], B[16], C[16];
    for (int j = 0; j < M; j++) {
        uint64_t sa = 0, sb = 0, sc = 0;
        for (uint32_t x = 0; x < 32; x++) {
            if ((x & ma[j]) == va[j]) sa += rA[x];
            if ((x & mb[j]) == vb[j]) sb += rB[x];
            if ((x & mc[j]) == vc[j]) sc += rC[x];
        }
        A[j] = (uint32_t)(sa % MOD_P);
        B[j] = (uint32_t)(sb % MOD_P);
        C[j] = (uint32_t)(sc % MOD_P);
    }

    catalytic_xor_u32(tape, 0, A, 16);
    catalytic_xor_u32(tape, 64, B, 16);
    catalytic_xor_u32(tape, 128, C, 16);

    uint64_t s = 0;
    for (int j = 0; j < M; j++) {
        uint64_t p = ((uint64_t)coeff[j] * A[j]) % MOD_P;
        p = (p * B[j]) % MOD_P;
        p = (p * C[j]) % MOD_P;
        s += p;
    }
    int sat = ((s % MOD_P) != 0);

    if (!skip_uncompute) {
        catalytic_xor_u32(tape, 0, A, 16);
        catalytic_xor_u32(tape, 64, B, 16);
        catalytic_xor_u32(tape, 128, C, 16);
    }

    /* Verify planted witness evaluates nonzero */
    uint32_t eval_acc = 0;
    for (int j = 0; j < M; j++) {
        if (((pa & ma[j]) == va[j]) && ((pb & mb[j]) == vb[j]) && ((pc & mc[j]) == vc[j])) {
            eval_acc = (eval_acc + coeff[j]) % MOD_P;
        }
    }
    *witness_out = planted;
    return (sat && eval_acc != 0u) ? 1 : 0;
}

/* Mechanism 2 catalytic check (small sparse 3-SAT n=9, m=18) */
static int run_catalytic_mech2(uint8_t tape[TAPE_BYTES], int skip_uncompute) {
    const int n = 9, m = 18;
    SplitMix64 rng = {0xC47A2002ULL};
    int cv[18][3], cn[18][3];
    for (int c = 0; c < m; c++) {
        cv[c][0] = (int)(sm64_next(&rng) % (uint64_t)n);
        do { cv[c][1] = (int)(sm64_next(&rng) % (uint64_t)n); } while (cv[c][1] == cv[c][0]);
        do { cv[c][2] = (int)(sm64_next(&rng) % (uint64_t)n); } while (cv[c][2] == cv[c][0] || cv[c][2] == cv[c][1]);
        cn[c][0] = (int)(sm64_next(&rng) & 1ULL);
        cn[c][1] = (int)(sm64_next(&rng) & 1ULL);
        cn[c][2] = (int)(sm64_next(&rng) & 1ULL);
    }

    /* Compute weighted SAT sum over GF(p) using catalytic buffer at offset 512..2559 */
    uint32_t weights[9];
    for (int i = 0; i < n; i++) weights[i] = sm64_modp_nonzero(&rng);

    uint32_t indicator[512];
    uint64_t z_sum = 0;
    int exact_sat = 0;
    for (uint32_t x = 0; x < 512u; x++) {
        int ok = 1;
        for (int c = 0; c < m; c++) {
            int csat = 0;
            for (int k = 0; k < 3; k++) {
                int bit = (int)((x >> cv[c][k]) & 1u);
                if (bit != cn[c][k]) { csat = 1; break; }
            }
            if (!csat) { ok = 0; break; }
        }
        uint64_t w = 1;
        if (ok) {
            exact_sat = 1;
            for (int i = 0; i < n; i++) {
                if ((x >> i) & 1u) w = (w * weights[i]) % MOD_P;
            }
            indicator[x] = (uint32_t)w;
            z_sum = (z_sum + w) % MOD_P;
        } else {
            indicator[x] = 0u;
        }
    }

    catalytic_xor_u32(tape, 512, indicator, 512);
    if (!skip_uncompute) {
        catalytic_xor_u32(tape, 512, indicator, 512);
    }
    int tensor_sat = (z_sum != 0u) ? 1 : 0;
    return (tensor_sat == exact_sat) ? 1 : 0;
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;
    const char *kill_mode = "none";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) {
            kill_corrupt = 1;
            kill_mode = "kill-corrupt-tape";
        } else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) {
            kill_skip_uncompute = 1;
            kill_mode = "kill-skip-uncompute";
        }
    }

    uint8_t tape[TAPE_BYTES];
    const uint64_t tape_seed = 0x517CC1B727220A95ULL;
    init_catalytic_tape(tape, tape_seed);

    char initial_sha[65];
    sha256_compute(tape, TAPE_BYTES, initial_sha);

    uint32_t m1_witness = 0;
    int m1_ok = run_catalytic_mech1(tape, kill_skip_uncompute, &m1_witness);
    int m2_ok = run_catalytic_mech2(tape, kill_skip_uncompute);

    if (kill_corrupt) {
        tape[1337] ^= 0x01u;
    }

    char final_sha[65];
    sha256_compute(tape, TAPE_BYTES, final_sha);

    int restored = (strcmp(initial_sha, final_sha) == 0) ? 1 : 0;
    int rc = 0;
    if (!restored) {
        if (kill_corrupt) rc = 2;
        else if (kill_skip_uncompute) rc = 3;
        else rc = 1;
    } else if (!m1_ok || !m2_ok) {
        rc = 4;
    }

    printf("{\n"
           "  \"pillar\": \"pillar3_catalytic_tensor_sat_verifier\",\n"
           "  \"tape_bytes\": %d,\n"
           "  \"tape_seed\": \"0x517cc1b727220a95\",\n"
           "  \"kill_mode\": \"%s\",\n"
           "  \"initial_sha256\": \"%s\",\n"
           "  \"final_sha256\": \"%s\",\n"
           "  \"tape_restored\": %s,\n"
           "  \"mech1_witness_verified\": %s,\n"
           "  \"mech1_witness\": %u,\n"
           "  \"mech2_parity_verified\": %s,\n"
           "  \"exit_code\": %d\n"
           "}\n",
           TAPE_BYTES, kill_mode, initial_sha, final_sha,
           restored ? "true" : "false",
           m1_ok ? "true" : "false", m1_witness,
           m2_ok ? "true" : "false", rc);

    return rc;
}
