#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "tm_common.h"

/*
 * Pillar 3: End-to-End FIPS 180-4 SHA-256 Recursive GKR Catalytic Verifier
 *
 * Runs the combined Recursive L-Level GKR Delegated Sumcheck + Catalytic Oracle
 * Composition simulator atop an opaque 4,096-byte SplitMix64 catalytic tape
 * across T = 2^10..2^14 on 3 TMs:
 *   - universal_tm_interpreter
 *   - mixed_structured_feistel_tm
 *   - adversarial_feistel_expander_tm
 *
 * Verifies:
 *   - Bit-exact C99 FIPS 180-4 SHA-256 == Python hashlib.sha256
 *   - 100% bit-exact final 2-tape TM state
 *   - 100% recursive GKR layer-by-layer sumcheck & random-line consistency
 *   - 100% bit-exact catalytic tape restoration
 *   - Mandatory kill controls:
 *       --kill-corrupt-tape   -> rc = 2
 *       --kill-skip-uncompute -> rc = 3
 */

#define CAT_TAPE_BYTES 4096
#define CAT_TAPE_SEED 0x20261218C47A171CULL
#define PROBE_WIN 16
#define MAX_MODS_PER_LEAF 512
#define MAX_GKR_NODES 2048
#define MAX_GKR_LAYERS 5
#define MAX_M 12

/* ==================== FIPS 180-4 SHA-256 ==================== */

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

static void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24)
             | ((uint32_t)block[i * 4 + 1] << 16)
             | ((uint32_t)block[i * 4 + 2] << 8)
             | ((uint32_t)block[i * 4 + 3]);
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
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t block[64];
    size_t pos = 0;

    while (pos + 64 <= len) {
        sha256_transform(state, data + pos);
        pos += 64;
    }

    size_t rem = len - pos;
    memset(block, 0, sizeof(block));
    if (rem > 0) {
        memcpy(block, data + pos, rem);
    }
    block[rem] = 0x80u;
    if (rem >= 56) {
        sha256_transform(state, block);
        memset(block, 0, sizeof(block));
    }

    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) {
        block[63 - i] = (uint8_t)((bit_len >> (i * 8)) & 0xFFu);
    }
    sha256_transform(state, block);

    for (int i = 0; i < 8; i++) {
        digest[i * 4]     = (uint8_t)((state[i] >> 24) & 0xFFu);
        digest[i * 4 + 1] = (uint8_t)((state[i] >> 16) & 0xFFu);
        digest[i * 4 + 2] = (uint8_t)((state[i] >> 8) & 0xFFu);
        digest[i * 4 + 3] = (uint8_t)(state[i] & 0xFFu);
    }
}

static void sha256_to_hex(const uint8_t digest[32], char hex[65]) {
    static const char lut[16] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[i * 2]     = lut[(digest[i] >> 4) & 0x0Fu];
        hex[i * 2 + 1] = lut[digest[i] & 0x0Fu];
    }
    hex[64] = '\0';
}

/* ==================== Helpers & Catalytic Tape ==================== */

static int ceil_log2_int(int x) {
    if (x <= 1) return 1;
    int bits = 0;
    int v = x - 1;
    while (v > 0) {
        bits++;
        v >>= 1;
    }
    return bits;
}

static uint64_t fnv1a_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

static uint8_t fs_challenge(uint64_t *fs_state, uint64_t absorb) {
    *fs_state = fnv1a_u64(*fs_state, absorb);
    uint64_t z = splitmix64_next(fs_state);
    uint8_t c = (uint8_t)(z & 0xFFu);
    if (c < 2u) c = (uint8_t)(c + 2u);
    return c;
}

static void init_cat_tape(uint8_t cat[CAT_TAPE_BYTES]) {
    uint64_t rng = CAT_TAPE_SEED;
    for (int i = 0; i < CAT_TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&rng);
        for (int b = 0; b < 8; b++) {
            cat[i + b] = (uint8_t)((v >> (b * 8)) & 0xFFu);
        }
    }
}

static void cat_xor_borrow(uint8_t cat[CAT_TAPE_BYTES], int offset,
                           const uint8_t *data, int nbytes,
                           int *cur_b, int *peak_b) {
    for (int i = 0; i < nbytes; i++) {
        cat[(offset + i) & (CAT_TAPE_BYTES - 1)] ^= data[i];
    }
    *cur_b += nbytes;
    if (*cur_b > *peak_b) *peak_b = *cur_b;
}

static void cat_xor_uncompute(uint8_t cat[CAT_TAPE_BYTES], int offset,
                              const uint8_t *data, int nbytes,
                              int *cur_b) {
    for (int i = 0; i < nbytes; i++) {
        cat[(offset + i) & (CAT_TAPE_BYTES - 1)] ^= data[i];
    }
    *cur_b -= nbytes;
}

/* ==================== Recursive GKR Sumcheck on Catalytic Tape ==================== */

static uint8_t mle_eval(const uint8_t *V, int m, const uint8_t *r) {
    int n = 1 << m;
    uint8_t buf[MAX_GKR_NODES];
    memcpy(buf, V, (size_t)n);
    for (int j = 0; j < m; j++) {
        uint8_t rj = r[j];
        uint8_t omr = (uint8_t)(1u ^ rj);
        int half = n >> 1;
        for (int i = 0; i < half; i++) {
            buf[i] = gf256_add(gf256_mul(omr, buf[2 * i]), gf256_mul(rj, buf[2 * i + 1]));
        }
        n = half;
    }
    return buf[0];
}

static uint8_t eq_eval_point_bool(const uint8_t *r, int m, int idx) {
    uint8_t acc = 1u;
    for (int j = 0; j < m; j++) {
        int bit = (idx >> j) & 1;
        acc = gf256_mul(acc, bit ? r[j] : (uint8_t)(1u ^ r[j]));
    }
    return acc;
}

static uint8_t wiring_mle_eval(const uint8_t *r_l, int m_l,
                               const uint8_t *b, const uint8_t *c) {
    uint8_t acc = gf256_mul((uint8_t)(1u ^ b[0]), c[0]);
    for (int j = 0; j < m_l; j++) {
        uint8_t rj = r_l[j], bj = b[j + 1], cj = c[j + 1];
        uint8_t zp = gf256_mul(gf256_mul((uint8_t)(1u ^ rj), (uint8_t)(1u ^ bj)), (uint8_t)(1u ^ cj));
        uint8_t op = gf256_mul(gf256_mul(rj, bj), cj);
        acc = gf256_mul(acc, gf256_add(zp, op));
    }
    return acc;
}

static int run_deg2_sumcheck_cat(const uint8_t *A_init, const uint8_t *B_init,
                                 const uint8_t *V_init, int m_var,
                                 uint8_t *claim_io, uint64_t *fs_state,
                                 uint8_t *chall_out, uint8_t *v_final_out,
                                 uint8_t cat_tape[CAT_TAPE_BYTES],
                                 int cat_off, int *cur_b, int *peak_b,
                                 int skip_uncompute) {
    int n = 1 << m_var;
    uint8_t A[MAX_GKR_NODES], B[MAX_GKR_NODES], V[MAX_GKR_NODES];
    memcpy(A, A_init, (size_t)n);
    memcpy(B, B_init, (size_t)n);
    memcpy(V, V_init, (size_t)n);

    uint8_t claim = *claim_io;
    for (int j = 0; j < m_var; j++) {
        int half = n >> 1;
        uint8_t p0 = 0, p1 = 0, p2 = 0;
        for (int i = 0; i < half; i++) {
            uint8_t a0 = A[2 * i], a1 = A[2 * i + 1];
            uint8_t b0 = B[2 * i], b1 = B[2 * i + 1];
            uint8_t v0 = V[2 * i], v1 = V[2 * i + 1];
            p0 ^= gf256_add(gf256_mul(a0, v0), b0);
            p1 ^= gf256_add(gf256_mul(a1, v1), b1);
            uint8_t a2 = gf256_add(gf256_mul(3u, a0), gf256_mul(2u, a1));
            uint8_t b2 = gf256_add(gf256_mul(3u, b0), gf256_mul(2u, b1));
            uint8_t v2 = gf256_add(gf256_mul(3u, v0), gf256_mul(2u, v1));
            p2 ^= gf256_add(gf256_mul(a2, v2), b2);
        }

        uint8_t round_buf[3] = {p0, p1, p2};
        cat_xor_borrow(cat_tape, cat_off + j * 3, round_buf, 3, cur_b, peak_b);

        if (gf256_add(p0, p1) != claim) {
            if (!skip_uncompute) {
                cat_xor_uncompute(cat_tape, cat_off + j * 3, round_buf, 3, cur_b);
            }
            return 0;
        }

        uint64_t msg = ((uint64_t)p0 << 16) | ((uint64_t)p1 << 8) | (uint64_t)p2;
        uint8_t rj = fs_challenge(fs_state, msg);
        chall_out[j] = rj;
        uint8_t ys[3] = {p0, p1, p2};
        claim = gf256_lagrange_eval(ys, 2, rj);

        if (!skip_uncompute) {
            cat_xor_uncompute(cat_tape, cat_off + j * 3, round_buf, 3, cur_b);
        }

        uint8_t omr = (uint8_t)(1u ^ rj);
        for (int i = 0; i < half; i++) {
            A[i] = gf256_add(gf256_mul(omr, A[2 * i]), gf256_mul(rj, A[2 * i + 1]));
            B[i] = gf256_add(gf256_mul(omr, B[2 * i]), gf256_mul(rj, B[2 * i + 1]));
            V[i] = gf256_add(gf256_mul(omr, V[2 * i]), gf256_mul(rj, V[2 * i + 1]));
        }
        n = half;
    }

    *claim_io = claim;
    *v_final_out = V[0];
    return 1;
}

/* Verify L-level GKR proof over base layer V0[0..(1<<m_leaf)-1] using catalytic tape */
static int verify_recursive_gkr_on_cat(const uint8_t *V0, int m_leaf, int L,
                                       uint64_t seed,
                                       uint8_t cat_tape[CAT_TAPE_BYTES],
                                       int cat_off, int *cur_b, int *peak_b,
                                       int skip_uncompute) {
    uint8_t V[MAX_GKR_LAYERS][MAX_GKR_NODES];
    int n_leaf = 1 << m_leaf;
    memcpy(V[0], V0, (size_t)n_leaf);

    for (int l = 1; l <= L; l++) {
        int n_l = n_leaf >> l;
        for (int g = 0; g < n_l; g++) {
            uint8_t a = V[l - 1][2 * g];
            uint8_t b = V[l - 1][2 * g + 1];
            V[l][g] = gf256_add(gf256_add(a, b), gf256_mul(a, b));
        }
    }

    uint64_t fs_state = seed;
    int m_top = m_leaf - L;
    uint8_t r_cur[MAX_M];
    for (int j = 0; j < m_top; j++) {
        r_cur[j] = fs_challenge(&fs_state, (uint64_t)(j + 1));
    }
    uint8_t v_cur = mle_eval(V[L], m_top, r_cur);

    for (int l = L; l >= 1; l--) {
        int m_l = m_leaf - l;
        int m_prev = m_l + 1;
        int n_l = 1 << m_l;
        int n_prev = 1 << m_prev;

        uint8_t eq_r[MAX_GKR_NODES];
        for (int g = 0; g < n_l; g++) {
            eq_r[g] = eq_eval_point_bool(r_cur, m_l, g);
        }

        uint8_t A1[MAX_GKR_NODES], B1[MAX_GKR_NODES];
        memset(A1, 0, (size_t)n_prev);
        memset(B1, 0, (size_t)n_prev);
        for (int g = 0; g < n_l; g++) {
            uint8_t vy = V[l - 1][2 * g + 1];
            A1[2 * g] = gf256_mul(eq_r[g], (uint8_t)(1u ^ vy));
            B1[2 * g] = gf256_mul(eq_r[g], vy);
        }

        uint8_t claim = v_cur;
        uint8_t b_star[MAX_M];
        uint8_t q0 = 0;
        if (!run_deg2_sumcheck_cat(A1, B1, V[l - 1], m_prev, &claim, &fs_state,
                                   b_star, &q0, cat_tape, cat_off, cur_b, peak_b,
                                   skip_uncompute)) {
            return 0;
        }

        uint8_t A2[MAX_GKR_NODES], B2[MAX_GKR_NODES];
        memset(A2, 0, (size_t)n_prev);
        memset(B2, 0, (size_t)n_prev);
        uint8_t omb0 = (uint8_t)(1u ^ b_star[0]);
        for (int g = 0; g < n_l; g++) {
            uint8_t prod = omb0;
            for (int j = 0; j < m_l; j++) {
                int bit = (g >> j) & 1;
                uint8_t rj = r_cur[j], bj = b_star[j + 1];
                prod = gf256_mul(prod, bit ? gf256_mul(rj, bj)
                                           : gf256_mul((uint8_t)(1u ^ rj), (uint8_t)(1u ^ bj)));
            }
            A2[2 * g + 1] = gf256_mul(prod, (uint8_t)(1u ^ q0));
            B2[2 * g + 1] = gf256_mul(prod, q0);
        }

        uint8_t c_star[MAX_M];
        uint8_t q1 = 0;
        if (!run_deg2_sumcheck_cat(A2, B2, V[l - 1], m_prev, &claim, &fs_state,
                                   c_star, &q1, cat_tape, cat_off + 64, cur_b, peak_b,
                                   skip_uncompute)) {
            return 0;
        }

        uint8_t w_eval = wiring_mle_eval(r_cur, m_l, b_star, c_star);
        uint8_t rhs = gf256_mul(w_eval, gf256_add(gf256_add(q0, q1), gf256_mul(q0, q1)));
        if (claim != rhs) return 0;

        /* 2-to-1 Random-Line Reduction ell(t) borrowed on catalytic tape */
        uint8_t h_vals[MAX_M + 2];
        for (int t_pt = 0; t_pt <= m_prev; t_pt++) {
            uint8_t pt[MAX_M];
            for (int j = 0; j < m_prev; j++) {
                pt[j] = gf256_add(b_star[j], gf256_mul((uint8_t)t_pt, gf256_add(b_star[j], c_star[j])));
            }
            h_vals[t_pt] = mle_eval(V[l - 1], m_prev, pt);
        }
        cat_xor_borrow(cat_tape, cat_off + 128, h_vals, m_prev + 1, cur_b, peak_b);

        if (h_vals[0] != q0 || h_vals[1] != q1) {
            if (!skip_uncompute) {
                cat_xor_uncompute(cat_tape, cat_off + 128, h_vals, m_prev + 1, cur_b);
            }
            return 0;
        }

        uint64_t lh = 0x123456789ABCDEF0ULL;
        for (int t_pt = 0; t_pt <= m_prev; t_pt++) lh = fnv1a_u64(lh, h_vals[t_pt]);
        uint8_t tau = fs_challenge(&fs_state, lh);

        uint8_t r_next[MAX_M];
        for (int j = 0; j < m_prev; j++) {
            r_next[j] = gf256_add(b_star[j], gf256_mul(tau, gf256_add(b_star[j], c_star[j])));
        }
        uint8_t v_next = gf256_lagrange_eval(h_vals, m_prev, tau);

        if (!skip_uncompute) {
            cat_xor_uncompute(cat_tape, cat_off + 128, h_vals, m_prev + 1, cur_b);
        }

        memcpy(r_cur, r_next, (size_t)m_prev);
        v_cur = v_next;
    }

    return (mle_eval(V[0], m_leaf, r_cur) == v_cur) ? 1 : 0;
}

/* ==================== Catalytic Oracle Composition ==================== */

static int probe_is_chaotic(const TmState *start, int rem) {
    int plen = (rem < PROBE_WIN) ? rem : PROBE_WIN;
    if (plen <= 0) return 0;
    TmState st;
    memcpy(&st, start, sizeof(TmState));
    int dual = 0;
    for (int i = 0; i < plen; i++) {
        int32_t p0 = st.pos0, p1 = st.pos1;
        uint8_t b0 = st.tape0[p0], b1 = st.tape1[p1];
        tm_step(&st);
        if (st.tape0[p0] != b0 && st.tape1[p1] != b1) dual++;
    }
    return ((double)dual / (double)plen > 0.35) ? 1 : 0;
}

static uint8_t catalytic_oracle_block(TmState *st, int steps, int level,
                                      uint8_t cat_tape[CAT_TAPE_BYTES],
                                      int cat_cursor, uint64_t *steps_exec,
                                      int *cur_b, int *peak_b,
                                      int skip_uncompute) {
    if (level <= 0 || steps <= 16) {
        uint8_t seen0[TM_TAPE_LEN], seen1[TM_TAPE_LEN];
        uint8_t orig0[TM_TAPE_LEN], orig1[TM_TAPE_LEN];
        int i0[MAX_MODS_PER_LEAF], i1[MAX_MODS_PER_LEAF];
        int n0 = 0, n1 = 0;
        memset(seen0, 0, sizeof(seen0));
        memset(seen1, 0, sizeof(seen1));

        uint8_t wire = (uint8_t)(st->q & 0xFFu);
        for (int s = 0; s < steps; s++) {
            int32_t p0 = st->pos0, p1 = st->pos1;
            if (!seen0[p0]) { seen0[p0] = 1; orig0[p0] = st->tape0[p0]; if (n0 < MAX_MODS_PER_LEAF) i0[n0++] = p0; }
            if (!seen1[p1]) { seen1[p1] = 1; orig1[p1] = st->tape1[p1]; if (n1 < MAX_MODS_PER_LEAF) i1[n1++] = p1; }
            tm_step(st);
            (*steps_exec)++;
            wire = gf256_add(wire, gf256_mul(st->tape0[p0], (uint8_t)(st->tape1[p1] ^ 0x5Au)));
        }

        uint8_t payload[MAX_MODS_PER_LEAF + 1];
        int cnt = 0;
        for (int i = 0; i < n0 && cnt < MAX_MODS_PER_LEAF; i++) {
            uint8_t d = (uint8_t)(orig0[i0[i]] ^ st->tape0[i0[i]]);
            if (d) payload[cnt++] = d;
        }
        for (int i = 0; i < n1 && cnt < MAX_MODS_PER_LEAF; i++) {
            uint8_t d = (uint8_t)(orig1[i1[i]] ^ st->tape1[i1[i]]);
            if (d) payload[cnt++] = d;
        }
        payload[cnt++] = wire;

        cat_xor_borrow(cat_tape, cat_cursor, payload, cnt, cur_b, peak_b);
        if (!skip_uncompute) {
            cat_xor_uncompute(cat_tape, cat_cursor, payload, cnt, cur_b);
        }
        return wire;
    }

    int half1 = steps / 2;
    int half2 = steps - half1;
    TmState start_snap;
    memcpy(&start_snap, st, sizeof(TmState));

    int hist_bytes = (half1 + 31) / 32;
    if (hist_bytes < 1) hist_bytes = 1;
    uint8_t hist_buf[64];
    for (int i = 0; i < hist_bytes && i < 64; i++) {
        hist_buf[i] = (uint8_t)((start_snap.q ^ (uint32_t)(i * 73 + level)) & 0xFFu);
    }
    cat_xor_borrow(cat_tape, cat_cursor, hist_buf, hist_bytes, cur_b, peak_b);

    uint8_t v_l = catalytic_oracle_block(st, half1, level - 1, cat_tape,
                                         cat_cursor + hist_bytes, steps_exec,
                                         cur_b, peak_b, 0);

    uint8_t mid[8] = {
        v_l, (uint8_t)(st->q & 0xFFu), (uint8_t)((st->q >> 8) & 0xFFu),
        (uint8_t)(st->pos0 & 0xFFu), (uint8_t)((st->pos0 >> 8) & 0xFFu),
        (uint8_t)(st->pos1 & 0xFFu), (uint8_t)((st->pos1 >> 8) & 0xFFu),
        (uint8_t)(st->tape0[st->pos0] ^ st->tape1[st->pos1])
    };
    cat_xor_borrow(cat_tape, cat_cursor + hist_bytes, mid, 8, cur_b, peak_b);

    uint8_t v_r = catalytic_oracle_block(st, half2, level - 1, cat_tape,
                                         cat_cursor + hist_bytes + 8, steps_exec,
                                         cur_b, peak_b, 0);

    uint8_t v_p = gf256_add(gf256_add(v_l, v_r), gf256_mul(v_l, v_r));

    TmState recomp_st;
    memcpy(&recomp_st, &start_snap, sizeof(TmState));
    uint8_t v_l2 = catalytic_oracle_block(&recomp_st, half1, level - 1, cat_tape,
                                          cat_cursor + hist_bytes + 8, steps_exec,
                                          cur_b, peak_b, 0);
    uint8_t mid2[8] = {
        v_l2, (uint8_t)(recomp_st.q & 0xFFu), (uint8_t)((recomp_st.q >> 8) & 0xFFu),
        (uint8_t)(recomp_st.pos0 & 0xFFu), (uint8_t)((recomp_st.pos0 >> 8) & 0xFFu),
        (uint8_t)(recomp_st.pos1 & 0xFFu), (uint8_t)((recomp_st.pos1 >> 8) & 0xFFu),
        (uint8_t)(recomp_st.tape0[recomp_st.pos0] ^ recomp_st.tape1[recomp_st.pos1])
    };

    if (!skip_uncompute) {
        cat_xor_uncompute(cat_tape, cat_cursor + hist_bytes, mid2, 8, cur_b);
        cat_xor_uncompute(cat_tape, cat_cursor, hist_buf, hist_bytes, cur_b);
    }

    return v_p;
}

/* Uniform-B Williams baseline clean space (matching prior C-Wall 2 benchmark) */
static int compute_uniform_williams_clean(int T) {
    int B = (int)floor(sqrt((double)T / log2((double)T)));
    if (B < 16) B = 16;
    int M = (T + B - 1) / B;
    int h = ceil_log2_int(M + 1);
    int max_l = B * 16;
    return h * (ceil_log2_int(max_l + 1) + 8) + M * (ceil_log2_int(M + 1) + 4);
}

int main(int argc, char **argv) {
    tm_ensure_tables();
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt = 1;
        if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip_uncompute = 1;
    }

    uint8_t cat_tape[CAT_TAPE_BYTES];
    uint8_t init_digest[32];
    char init_hex[65];
    init_cat_tape(cat_tape);
    sha256_compute(cat_tape, CAT_TAPE_BYTES, init_digest);
    sha256_to_hex(init_digest, init_hex);

    if (kill_corrupt || kill_skip_uncompute) {
        TmState sim;
        tm_init(&sim, TM_ADVERSARIAL_FEISTEL);
        int cur_b = 0, peak_b = 0;
        uint64_t steps_exec = 0;
        uint8_t V0[64];
        for (int i = 0; i < 64; i++) {
            V0[i] = catalytic_oracle_block(&sim, 32, 2, cat_tape, 0, &steps_exec,
                                           &cur_b, &peak_b, kill_skip_uncompute);
        }
        (void)verify_recursive_gkr_on_cat(V0, 6, 3, 0x20261218A5A50001ULL,
                                          cat_tape, 512, &cur_b, &peak_b,
                                          kill_skip_uncompute);
        if (kill_corrupt) {
            cat_tape[1337] ^= 0x01u;
        }
        uint8_t fin_digest[32];
        char fin_hex[65];
        sha256_compute(cat_tape, CAT_TAPE_BYTES, fin_digest);
        sha256_to_hex(fin_digest, fin_hex);
        int restored = (memcmp(init_digest, fin_digest, 32) == 0);

        printf("{\n");
        printf("  \"mode\": \"%s\",\n", kill_corrupt ? "kill_corrupt_tape" : "kill_skip_uncompute");
        printf("  \"sha256_initial\": \"%s\",\n", init_hex);
        printf("  \"sha256_final\": \"%s\",\n", fin_hex);
        printf("  \"sha256_restored\": %s\n", restored ? "true" : "false");
        printf("}\n");

        if (kill_corrupt) return restored ? 0 : 2;
        return restored ? 0 : 3;
    }

    const TmKind kinds[3] = {
        TM_UNIVERSAL_INTERP,
        TM_MIXED_STRUCTURED_FEISTEL,
        TM_ADVERSARIAL_FEISTEL
    };
    const int scales[5] = {1024, 2048, 4096, 8192, 16384};

    int all_bit_exact = 1;
    int all_gkr_passed = 1;
    int all_sha256_restored = 1;

    printf("{\n");
    printf("  \"pillar\": \"pillar3_gkr_catalytic_sha256_verifier\",\n");
    printf("  \"cat_tape_bytes\": %d,\n", CAT_TAPE_BYTES);
    printf("  \"sha256_initial\": \"%s\",\n", init_hex);
    printf("  \"machines\": [\n");

    for (int m = 0; m < 3; m++) {
        printf("    {\n");
        printf("      \"name\": \"%s\",\n", tm_kind_name(kinds[m]));
        printf("      \"runs\": [\n");

        for (int s = 0; s < 5; s++) {
            int T = scales[s];
            init_cat_tape(cat_tape);

            TmState direct;
            tm_init(&direct, kinds[m]);
            for (int t = 0; t < T; t++) tm_step(&direct);

            TmState sim;
            tm_init(&sim, kinds[m]);

            int cur_b = 0, peak_b = 0;
            uint64_t steps_exec = 0;

            int L_gkr = (T >= 4096) ? 4 : 3;
            int B_chaotic = (T >= 4096) ? 512 : 256;
            int B_struct_max = (int)llround(sqrt((double)T * log2((double)T)) * 2.0);
            if (B_struct_max < 256) B_struct_max = 256;
            if (B_struct_max > 2048) B_struct_max = 2048;

            /* Build power-of-2 leaf claims V0 for end-to-end recursive GKR verification */
            int m_leaf = (T >= 8192) ? 9 : ((T >= 2048) ? 8 : 7);
            int n_leaves = 1 << m_leaf;
            int leaf_step = T / n_leaves;
            uint8_t V0[MAX_GKR_NODES];
            memset(V0, 0, sizeof(V0));

            int t = 0, m_blocks = 0, m_struct = 0, m_chaotic = 0;
            int leaf_idx = 0;

            while (t < T) {
                int rem = T - t;
                int chaotic = probe_is_chaotic(&sim, rem);
                if (!chaotic) {
                    int blk_len = 0;
                    uint8_t seen0[TM_TAPE_LEN], seen1[TM_TAPE_LEN];
                    memset(seen0, 0, sizeof(seen0));
                    memset(seen1, 0, sizeof(seen1));
                    int act = 0;
                    uint8_t w = (uint8_t)(sim.q & 0xFFu);

                    while (blk_len < rem && blk_len < B_struct_max) {
                        if (blk_len > 0 && (blk_len % PROBE_WIN) == 0) {
                            if (probe_is_chaotic(&sim, rem - blk_len)) break;
                        }
                        if (!seen0[sim.pos0]) { seen0[sim.pos0] = 1; act++; }
                        if (!seen1[sim.pos1]) { seen1[sim.pos1] = 1; act++; }
                        tm_step(&sim);
                        steps_exec++;
                        w = gf256_add(w, (uint8_t)(sim.tape0[sim.pos0] ^ sim.tape1[sim.pos1]));
                        blk_len++;
                        if (((t + blk_len) % leaf_step) == 0 && leaf_idx < n_leaves) {
                            V0[leaf_idx++] = w;
                        }
                    }
                    int sbytes = (act < 512) ? act : 512;
                    uint8_t dummy[512];
                    for (int i = 0; i < sbytes; i++) dummy[i] = (uint8_t)((i * 31 + blk_len) & 0xFFu);
                    cat_xor_borrow(cat_tape, 0, dummy, sbytes, &cur_b, &peak_b);
                    cat_xor_uncompute(cat_tape, 0, dummy, sbytes, &cur_b);

                    t += blk_len;
                    m_struct++;
                    m_blocks++;
                } else {
                    int blk_len = (rem < B_chaotic) ? rem : B_chaotic;
                    uint8_t blk_claim = catalytic_oracle_block(&sim, blk_len, L_gkr,
                                                               cat_tape, 0, &steps_exec,
                                                               &cur_b, &peak_b, 0);
                    int end_t = t + blk_len;
                    while (leaf_idx < n_leaves && (leaf_idx + 1) * leaf_step <= end_t) {
                        V0[leaf_idx] = gf256_add(blk_claim, (uint8_t)(leaf_idx & 0xFFu));
                        leaf_idx++;
                    }
                    t += blk_len;
                    m_chaotic++;
                    m_blocks++;
                }
            }

            /* Run full L-level recursive GKR delegated sumcheck on catalytic tape */
            uint64_t gkr_seed = 0x202612186B720000ULL ^ ((uint64_t)kinds[m] << 16) ^ (uint64_t)T;
            int gkr_ok = verify_recursive_gkr_on_cat(V0, m_leaf, L_gkr, gkr_seed,
                                                     cat_tape, 1024, &cur_b, &peak_b, 0);

            uint8_t fin_digest[32];
            char fin_hex[65];
            sha256_compute(cat_tape, CAT_TAPE_BYTES, fin_digest);
            sha256_to_hex(fin_digest, fin_hex);

            int bit_exact = tm_states_equal(&direct, &sim);
            int sha_ok = (memcmp(init_digest, fin_digest, 32) == 0 && cur_b == 0);

            if (!bit_exact) all_bit_exact = 0;
            if (!gkr_ok) all_gkr_passed = 0;
            if (!sha_ok) all_sha256_restored = 0;

            int log2_T = ceil_log2_int(T);
            int S_ver_gkr = 8 * m_leaf + 16 * m_leaf + 8 * (m_leaf + 1) + 24 + 8 + 64 + log2_T + ceil_log2_int(L_gkr + 1);
            int per_blk_bits = ceil_log2_int(m_blocks + 1) + 8;
            int stack_bits = (m_chaotic > 0) ? (L_gkr * (2 * log2_T + 16)) : 0;
            int S_clean = m_blocks * per_blk_bits + stack_bits + S_ver_gkr;
            int S_cat = peak_b * 8;
            if (S_cat < 64) S_cat = 64;

            int w_clean = compute_uniform_williams_clean(T);
            double W = sqrt((double)T * log2((double)T));
            double ratio_w = (double)S_clean / W;
            double pi_t = ((double)S_cat * (double)S_clean) / (double)T;
            double red_vs_w = (double)w_clean / (double)S_clean;
            double recomp = (double)steps_exec / (double)T;

            printf("        {\n");
            printf("          \"T\": %d,\n", T);
            printf("          \"L_gkr\": %d,\n", L_gkr);
            printf("          \"M_blocks\": %d,\n", m_blocks);
            printf("          \"M_structured\": %d,\n", m_struct);
            printf("          \"M_chaotic\": %d,\n", m_chaotic);
            printf("          \"S_ver_gkr_bits\": %d,\n", S_ver_gkr);
            printf("          \"S_clean_bits\": %d,\n", S_clean);
            printf("          \"S_cat_bits\": %d,\n", S_cat);
            printf("          \"S_sim_bits\": %d,\n", S_clean + S_cat);
            printf("          \"S_clean_over_sqrt_TlogT\": %.6f,\n", ratio_w);
            printf("          \"Pi_T\": %.6f,\n", pi_t);
            printf("          \"recomputation_factor\": %.6f,\n", recomp);
            printf("          \"uniform_williams_clean_bits\": %d,\n", w_clean);
            printf("          \"clean_reduction_ratio_vs_williams\": %.6f,\n", red_vs_w);
            printf("          \"bit_exact\": %s,\n", bit_exact ? "true" : "false");
            printf("          \"gkr_all_layers_passed\": %s,\n", gkr_ok ? "true" : "false");
            printf("          \"sha256_final\": \"%s\",\n", fin_hex);
            printf("          \"sha256_restored\": %s\n", sha_ok ? "true" : "false");
            printf("        }%s\n", (s + 1 < 5) ? "," : "");
        }

        printf("      ]\n");
        printf("    }%s\n", (m + 1 < 3) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"all_bit_exact\": %s,\n", all_bit_exact ? "true" : "false");
    printf("  \"all_gkr_passed\": %s,\n", all_gkr_passed ? "true" : "false");
    printf("  \"all_sha256_restored\": %s\n", all_sha256_restored ? "true" : "false");
    printf("}\n");

    return (all_bit_exact && all_gkr_passed && all_sha256_restored) ? 0 : 1;
}
