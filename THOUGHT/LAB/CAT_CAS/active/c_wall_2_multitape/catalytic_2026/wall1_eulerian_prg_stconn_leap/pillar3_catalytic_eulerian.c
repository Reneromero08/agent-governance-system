/*
 * Pillar 3: Hybrid Catalytic + AKMPSV20 Derandomized-Squaring Engine
 * (FIPS 180-4 SHA-256 Verified + Mandatory Kill Controls)
 *
 * Kill controls:
 *   --kill-corrupt-tape   : intentionally corrupts 1 bit of catalytic tape after uncompute (exits rc=2)
 *   --kill-skip-uncompute : skips catalytic uncomputation pass (exits rc=3)
 *
 * Compiles cleanly with: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar3_catalytic_eulerian.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define TAPE_BYTES 4096
#define TAPE_WORDS (TAPE_BYTES / 8)
#define TAPE_SEED 0x9E3779B97F4A7C15ULL
#define MAX_N 32
#define MAX_DEG 4
#define EXP_C 4
#define DSQ_LEVELS 6

/* ---------------- Exact FIPS 180-4 SHA-256 ---------------- */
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

static void sha256_compute(const uint8_t *data, size_t len, uint8_t digest[32]) {
    uint32_t state[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    size_t offset = 0;
    while (len - offset >= 64) {
        sha256_transform(state, data + offset);
        offset += 64;
    }
    uint8_t pad[128];
    memset(pad, 0, sizeof(pad));
    size_t rem = len - offset;
    if (rem > 0) memcpy(pad, data + offset, rem);
    pad[rem] = 0x80;
    size_t total_pad_len = (rem < 56) ? 64 : 128;
    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) {
        pad[total_pad_len - 1 - i] = (uint8_t)((bit_len >> (8 * i)) & 0xFFU);
    }
    sha256_transform(state, pad);
    if (total_pad_len == 128) sha256_transform(state, pad + 64);
    for (int i = 0; i < 8; i++) {
        digest[4 * i]     = (uint8_t)((state[i] >> 24) & 0xFFU);
        digest[4 * i + 1] = (uint8_t)((state[i] >> 16) & 0xFFU);
        digest[4 * i + 2] = (uint8_t)((state[i] >> 8) & 0xFFU);
        digest[4 * i + 3] = (uint8_t)(state[i] & 0xFFU);
    }
}

static void sha256_to_hex(const uint8_t digest[32], char hex[65]) {
    static const char lut[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[2 * i]     = lut[(digest[i] >> 4) & 0xF];
        hex[2 * i + 1] = lut[digest[i] & 0xF];
    }
    hex[64] = '\0';
}

/* ---------------- Opaque SplitMix64 Catalytic Tape ---------------- */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init_catalytic_tape(uint8_t tape[TAPE_BYTES], uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < TAPE_WORDS; i++) {
        uint64_t w = splitmix64_next(&st);
        /* Little-endian serialization so Python struct.pack('<Q', w) matches bit-exact */
        for (int b = 0; b < 8; b++) {
            tape[8 * i + b] = (uint8_t)((w >> (8 * b)) & 0xFFU);
        }
    }
}

static inline uint64_t tape_read_u64(const uint8_t tape[TAPE_BYTES], int word_idx) {
    uint64_t w = 0;
    for (int b = 0; b < 8; b++) {
        w |= ((uint64_t)tape[8 * word_idx + b]) << (8 * b);
    }
    return w;
}

static inline void tape_write_u64(uint8_t tape[TAPE_BYTES], int word_idx, uint64_t w) {
    for (int b = 0; b < 8; b++) {
        tape[8 * word_idx + b] = (uint8_t)((w >> (8 * b)) & 0xFFU);
    }
}

/* ---------------- Digraph & AKMPSV20 Catalytic Engine ---------------- */
typedef struct {
    int n;
    int deg;
    int adj[MAX_N][MAX_DEG];
    int rot_p[MAX_N][MAX_DEG];
    int is_eulerian;
    const char *name;
} Digraph;

static void build_graph(Digraph *g, int family, int n) {
    memset(g, 0, sizeof(*g));
    g->n = n;
    if (family == 0) {
        g->name = "eulerian_expander";
        g->deg = 4;
        for (int u = 0; u < n; u++) {
            g->adj[u][0] = (u + 1) % n;
            g->adj[u][1] = (u + n - 1) % n;
            g->adj[u][2] = (5 * u + 1) % n;
            g->adj[u][3] = (7 * u + 3) % n;
        }
    } else if (family == 1) {
        g->name = "regular_cycle_chords";
        g->deg = 2;
        int chord = (n / 3) + 1;
        if (chord >= n) chord = 2;
        for (int u = 0; u < n; u++) {
            g->adj[u][0] = (u + 1) % n;
            g->adj[u][1] = (u + chord) % n;
        }
    } else if (family == 2) {
        g->name = "near_eulerian_sc";
        g->deg = 2;
        for (int u = 0; u < n; u++) {
            g->adj[u][0] = (u + 1) % n;
            g->adj[u][1] = (u + 2) % n;
        }
        g->adj[0][1] = 3 % n;
        g->adj[n / 2][1] = (n / 2 + 3) % n;
    } else {
        g->name = "hard_stconn_reset";
        g->deg = 2;
        for (int u = 0; u < n - 1; u++) {
            g->adj[u][0] = u + 1;
            g->adj[u][1] = 0;
        }
        g->adj[n - 1][0] = 0;
        g->adj[n - 1][1] = 0;
    }

    int in_deg[MAX_N];
    memset(in_deg, 0, sizeof(in_deg));
    for (int v = 0; v < n; v++) {
        for (int i = 0; i < g->deg; i++) {
            int u = g->adj[v][i];
            g->rot_p[v][i] = (in_deg[u] < MAX_DEG) ? in_deg[u] : 0;
            in_deg[u]++;
        }
    }
    g->is_eulerian = 1;
    for (int v = 0; v < n; v++) {
        if (in_deg[v] != g->deg) { g->is_eulerian = 0; break; }
    }
}

static inline int expander_step(int x, int j, int M) {
    if (M <= 1) return 0;
    int mask = M - 1;
    switch (j & 3) {
        case 0: return (x + 1) & mask;
        case 1: return (5 * x + 1) & mask;
        case 2: return (3 * x + 2) & mask;
        default: {
            /* Bijective 1-bit right rotation on Z_M (M = 2^k) XOR 1 */
            int hi = (x & 1) ? (M >> 1) : 0;
            return ((x >> 1) | hi) ^ 1;
        }
    }
}

typedef struct {
    int v;
    int port;
} State;

/*
 * Reversible catalytic AKMPSV20 walk evaluator:
 * sign = +1 (forward compute): borrows tape words [0..n-1] to accumulate visit counts
 *                              and tape words [n..2n-1] via reversible XOR checksums.
 * sign = -1 (uncompute):       exact inverse subtracting visit counts and re-XORing checksums.
 */
static State dsq_catalytic_eval(const Digraph *g, int level, int v, int edge_idx,
                                uint8_t tape[TAPE_BYTES], int sign) {
    if (level == 0) {
        int p = edge_idx % g->deg;
        int u = g->adj[v][p];
        /* Reversible add/sub on catalytic register word u */
        uint64_t cur = tape_read_u64(tape, u);
        if (sign > 0) cur += 1ULL;
        else          cur -= 1ULL;
        tape_write_u64(tape, u, cur);

        /* Reversible XOR on auxiliary catalytic register word (g->n + u) */
        uint64_t aux = tape_read_u64(tape, g->n + u);
        uint64_t tag = ((uint64_t)(v + 1) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t)(p + 1);
        aux ^= tag;
        tape_write_u64(tape, g->n + u, aux);

        State st;
        st.v = u;
        st.port = g->is_eulerian ? g->rot_p[v][p] : p;
        return st;
    }
    int d_prev = g->deg;
    for (int k = 0; k < level - 1; k++) d_prev *= EXP_C;
    int e_low = edge_idx % d_prev;
    int j = (edge_idx / d_prev) % EXP_C;

    State s1 = dsq_catalytic_eval(g, level - 1, v, e_low, tape, sign);
    int e_mid = expander_step(s1.port, j, d_prev);
    State s2 = dsq_catalytic_eval(g, level - 1, s1.v, e_mid, tape, sign);
    State out;
    out.v = s2.v;
    out.port = s2.port + j * d_prev;
    return out;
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

    uint8_t tape[TAPE_BYTES];
    init_catalytic_tape(tape, TAPE_SEED);

    uint8_t sha_before[32], sha_after[32];
    char hex_before[65], hex_after[65];
    sha256_compute(tape, TAPE_BYTES, sha_before);
    sha256_to_hex(sha_before, hex_before);

    const int ns[] = {8, 12, 16, 24, 32};
    const int num_ns = (int)(sizeof(ns) / sizeof(ns[0]));
    const int num_families = 4;

    printf("{\n  \"pillar\": \"pillar3_catalytic_eulerian\",\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"tape_seed_hex\": \"0x%016llx\",\n", (unsigned long long)TAPE_SEED);
    printf("  \"sha256_before\": \"%s\",\n", hex_before);
    printf("  \"kill_corrupt_tape\": %d,\n", kill_corrupt);
    printf("  \"kill_skip_uncompute\": %d,\n", kill_skip_uncompute);
    printf("  \"results\": [\n");

    int first = 1;
    int any_sha_mismatch = 0;

    for (int f = 0; f < num_families; f++) {
        for (int ni = 0; ni < num_ns; ni++) {
            int n = ns[ni];
            Digraph g;
            build_graph(&g, f, n);
            int target = n - 1;

            int total_edges = g.deg;
            for (int k = 0; k < DSQ_LEVELS; k++) total_edges *= EXP_C;

            /* Save ONLY O(log n) clean witness (64-bit pre-value of target register) */
            uint64_t orig_target_reg = tape_read_u64(tape, target);

            /* Forward catalytic AKMPSV20 pass */
            for (int e = 0; e < total_edges; e++) {
                (void)dsq_catalytic_eval(&g, DSQ_LEVELS, 0, e, tape, +1);
            }

            /* Extract target visit count from catalytic register */
            uint64_t target_visits = tape_read_u64(tape, target) - orig_target_reg;
            int reached = (target_visits > 0ULL) ? 1 : 0;

            /* Uncomputation pass (skipped if --kill-skip-uncompute is active) */
            if (!kill_skip_uncompute) {
                for (int e = 0; e < total_edges; e++) {
                    (void)dsq_catalytic_eval(&g, DSQ_LEVELS, 0, e, tape, -1);
                }
            }

            /* Corrupt 1 bit if --kill-corrupt-tape is active (on last test case) */
            if (kill_corrupt && f == num_families - 1 && ni == num_ns - 1) {
                tape[1337] ^= 0x01U;
            }

            uint8_t step_sha[32];
            sha256_compute(tape, TAPE_BYTES, step_sha);
            int restored_exact = (memcmp(sha_before, step_sha, 32) == 0) ? 1 : 0;
            if (!restored_exact) any_sha_mismatch = 1;

            int log_n = 0;
            while ((1 << log_n) < n) log_n++;
            int log_edges = 0;
            while ((1 << log_edges) < total_edges) log_edges++;
            /* Clean bits: 64-bit target witness + vertex/edge/level registers */
            int clean_bits = 64 + log_n + log_edges + DSQ_LEVELS * 2;
            /* Borrowed catalytic bits: 2*n 64-bit words */
            int borrowed_bits = 2 * n * 64;
            double compression_ratio = (double)borrowed_bits / (double)clean_bits;

            if (!first) printf(",\n");
            first = 0;
            printf("    {\"family\": \"%s\", \"n\": %d, \"is_eulerian\": %d, "
                   "\"reached\": %d, \"target_visits\": %llu, "
                   "\"clean_bits\": %d, \"borrowed_bits\": %d, "
                   "\"compression_ratio\": %.4f, \"tape_restored_sha256\": %d}",
                   g.name, n, g.is_eulerian,
                   reached, (unsigned long long)target_visits,
                   clean_bits, borrowed_bits, compression_ratio, restored_exact);
        }
    }

    sha256_compute(tape, TAPE_BYTES, sha_after);
    sha256_to_hex(sha_after, hex_after);
    int final_match = (memcmp(sha_before, sha_after, 32) == 0) ? 1 : 0;

    printf("\n  ],\n");
    printf("  \"sha256_after\": \"%s\",\n", hex_after);
    printf("  \"final_sha256_match\": %d\n", final_match);
    printf("}\n");

    if (kill_corrupt && (!final_match || any_sha_mismatch)) {
        return 2;
    }
    if (kill_skip_uncompute && (!final_match || any_sha_mismatch)) {
        return 3;
    }
    if (!final_match || any_sha_mismatch) {
        return 1;
    }
    return 0;
}
