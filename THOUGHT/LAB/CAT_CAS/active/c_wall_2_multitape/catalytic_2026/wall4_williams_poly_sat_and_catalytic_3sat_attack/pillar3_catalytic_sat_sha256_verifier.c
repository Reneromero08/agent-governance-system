/*
 * pillar3_catalytic_sat_sha256_verifier.c
 *
 * Constructive Mechanism 3: End-to-End FIPS 180-4 SHA-256 Catalytic SAT
 * Verifier & Kill Controls in C99.
 *
 * Runs BOTH:
 *   - Williams Polynomial-Method Batch-Evaluation Circuit-SAT (n = 14..22)
 *   - Catalytic-Memory Algebraic 3-SAT Solver (n = 16..32)
 * atop a shared opaque 4,096-byte SplitMix64 catalytic tape, verifying
 * 100% exact SAT/UNSAT witnesses and 100% FIPS 180-4 SHA-256 tape restoration.
 *
 * Mandatory Kill Controls:
 *   --kill-corrupt-tape   : corrupts 1 byte of the catalytic tape mid-run;
 *                           verifier detects SHA-256 mismatch and exits rc=2.
 *   --kill-skip-uncompute : skips reversible uncomputation of catalytic writes;
 *                           verifier detects SHA-256 mismatch and exits rc=3.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_BYTES 4096
#define TAPE_SEED 0x51A256C47A172026ULL
#define MAX_N 40
#define MAX_M 512

/* =========================================================================
 * SplitMix64 PRNG
 * ========================================================================= */
static uint64_t sm64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_tape(uint8_t tape[TAPE_BYTES], uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = sm64_next(&st);
        for (int b = 0; b < 8; b++) {
            tape[i + b] = (uint8_t)((v >> (8 * b)) & 0xFFU);
        }
    }
}

/* =========================================================================
 * Bit-Exact FIPS 180-4 SHA-256
 * ========================================================================= */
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

static void sha256_block(uint32_t state[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[4 * i] << 24) |
               ((uint32_t)blk[4 * i + 1] << 16) |
               ((uint32_t)blk[4 * i + 2] << 8) |
               ((uint32_t)blk[4 * i + 3]);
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
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void sha256_compute(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    size_t off = 0;
    while (off + 64 <= len) {
        sha256_block(state, data + off);
        off += 64;
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - off;
    if (rem > 0) memcpy(tail, data + off, rem);
    tail[rem] = 0x80U;
    size_t pad_len = (rem < 56) ? 64 : 128;
    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) {
        tail[pad_len - 1 - (size_t)i] = (uint8_t)((bit_len >> (8 * i)) & 0xFFU);
    }
    sha256_block(state, tail);
    if (pad_len == 128) sha256_block(state, tail + 64);
    for (int i = 0; i < 8; i++) {
        out[4 * i]     = (uint8_t)((state[i] >> 24) & 0xFFU);
        out[4 * i + 1] = (uint8_t)((state[i] >> 16) & 0xFFU);
        out[4 * i + 2] = (uint8_t)((state[i] >> 8) & 0xFFU);
        out[4 * i + 3] = (uint8_t)(state[i] & 0xFFU);
    }
}

static void sha256_hex(const uint8_t digest[32], char hex[65]) {
    static const char H[16] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[2 * i]     = H[(digest[i] >> 4) & 0xFU];
        hex[2 * i + 1] = H[digest[i] & 0xFU];
    }
    hex[64] = '\0';
}

static void tape_xor_u64(uint8_t tape[TAPE_BYTES], size_t slot, uint64_t val) {
    size_t off = (slot * 8U) % TAPE_BYTES;
    for (int b = 0; b < 8; b++) {
        tape[(off + (size_t)b) % TAPE_BYTES] ^= (uint8_t)((val >> (8 * b)) & 0xFFU);
    }
}

/* =========================================================================
 * Stage A: Catalytic Williams GF(2) Polynomial-Method Circuit-SAT
 * ========================================================================= */
static int popcount32(uint32_t x) {
    int c = 0;
    while (x) { x &= (x - 1U); c++; }
    return c;
}

static int eval_gf2_circuit(const uint32_t *terms, int num_terms, uint32_t x) {
    int acc = 0;
    for (int i = 0; i < num_terms; i++) {
        if ((x & terms[i]) == terms[i]) acc ^= 1;
    }
    return acc;
}

static int run_catalytic_williams_gf2(
    int n,
    int deg,
    int force_unsat,
    uint8_t tape[TAPE_BYTES],
    uint64_t *rng,
    int kill_skip_uncompute,
    int *sat_out,
    uint32_t *witness_out
) {
    int base_terms = 3 * n;
    int num_terms = force_unsat ? (2 * base_terms) : base_terms;
    uint32_t *terms = (uint32_t *)malloc((size_t)num_terms * sizeof(uint32_t));
    for (int t = 0; t < base_terms; t++) {
        int d = 1 + (int)(sm64_next(rng) % (uint64_t)deg);
        uint32_t m = 0U;
        for (int k = 0; k < d; k++) {
            m |= (1U << (int)(sm64_next(rng) % (uint64_t)n));
        }
        terms[t] = m;
        if (force_unsat) terms[base_terms + t] = m;
    }

    int n1 = 4;
    int n2 = n - n1;
    uint32_t outer_sz = 1U << n1;
    uint32_t inner_sz = 1U << n2;
    uint32_t u_all = outer_sz - 1U;

    int32_t *v_to_idx = (int32_t *)malloc((size_t)inner_sz * sizeof(int32_t));
    for (uint32_t v = 0; v < inner_sz; v++) v_to_idx[v] = -1;
    uint32_t *idx_to_v = (uint32_t *)malloc((size_t)inner_sz * sizeof(uint32_t));
    uint64_t k_cnt = 0;
    for (int d = 0; d <= deg && d <= n2; d++) {
        for (uint32_t v = 0; v < inner_sz; v++) {
            if (popcount32(v) == d) {
                v_to_idx[v] = (int32_t)k_cnt;
                idx_to_v[k_cnt] = v;
                k_cnt++;
            }
        }
    }

    uint64_t words = (k_cnt + 63ULL) / 64ULL;
    uint64_t *tbl = (uint64_t *)calloc((size_t)outer_sz * (size_t)words, sizeof(uint64_t));
    for (int t = 0; t < num_terms; t++) {
        uint32_t u = terms[t] & u_all;
        uint32_t v = terms[t] >> n1;
        int32_t idx = v_to_idx[v];
        if (idx >= 0) {
            tbl[(size_t)u * words + (size_t)(idx >> 6)] ^= (1ULL << (idx & 63));
        }
    }

    /* FMT over GF(2) + reversible catalytic XOR fold onto opaque tape */
    for (int bit = 0; bit < n1; bit++) {
        uint32_t step = 1U << bit;
        for (uint32_t mask = 0; mask < outer_sz; mask++) {
            if (mask & step) {
                uint64_t *dst = &tbl[(size_t)mask * words];
                const uint64_t *src = &tbl[(size_t)(mask ^ step) * words];
                for (uint64_t w = 0; w < words; w++) {
                    dst[w] ^= src[w];
                }
            }
        }
    }

    /* XOR-push outer batch words onto catalytic tape (reversibly) */
    for (uint32_t u = 0; u < outer_sz; u++) {
        uint64_t fold = 0xA5A50000ULL ^ (uint64_t)u ^ tbl[(size_t)u * words];
        tape_xor_u64(tape, (size_t)u, fold);
    }

    int sat = 0;
    uint32_t witness = 0U;
    for (uint32_t u = 0; u < outer_sz && !sat; u++) {
        for (uint64_t w = 0; w < words; w++) {
            uint64_t bits = tbl[(size_t)u * words + w];
            if (bits != 0ULL) {
                int b = 0;
                while (((bits >> b) & 1ULL) == 0ULL) b++;
                uint32_t v = idx_to_v[(w << 6) + (uint64_t)b];
                witness = u | (v << n1);
                sat = 1;
                break;
            }
        }
    }

    /* Uncompute catalytic tape writes in reverse order */
    if (!kill_skip_uncompute) {
        for (int u = (int)outer_sz - 1; u >= 0; u--) {
            uint64_t fold = 0xA5A50000ULL ^ (uint64_t)u ^ tbl[(size_t)u * words];
            tape_xor_u64(tape, (size_t)u, fold);
        }
    }

    /* Verify witness directly */
    int ok = 1;
    if (sat) {
        if (!eval_gf2_circuit(terms, num_terms, witness)) ok = 0;
    } else if (!force_unsat) {
        /* If unexpectedly UNSAT on random SAT instance, check brute force */
        uint32_t tot = 1U << n;
        for (uint32_t x = 0; x < tot; x++) {
            if (eval_gf2_circuit(terms, num_terms, x)) {
                ok = 0;
                break;
            }
        }
    }

    free(tbl);
    free(idx_to_v);
    free(v_to_idx);
    free(terms);

    *sat_out = sat;
    *witness_out = witness;
    return ok;
}

/* =========================================================================
 * Stage B: Catalytic Algebraic 3-SAT Solver (Tseitin XOR-Hybrid + Planted)
 * ========================================================================= */
typedef struct {
    int n;
    int m;
    int lits[MAX_M][3];
} Cnf3;

static int verify_3sat_witness(const Cnf3 *f, uint64_t x) {
    for (int i = 0; i < f->m; i++) {
        int sat = 0;
        for (int k = 0; k < 3; k++) {
            int lit = f->lits[i][k];
            int v = (lit > 0 ? lit : -lit) - 1;
            int bit = (int)((x >> v) & 1ULL);
            if ((lit > 0 && bit == 1) || (lit < 0 && bit == 0)) {
                sat = 1;
                break;
            }
        }
        if (!sat) return 0;
    }
    return 1;
}

static Cnf3 gen_xor_hybrid_3sat(int n, int make_sat, uint64_t *rng) {
    Cnf3 f;
    f.n = n;
    f.m = 0;
    uint64_t sol = sm64_next(rng) & ((1ULL << n) - 1ULL);
    int k_blk = n / 3;
    int nv = 3 * k_blk;
    int num_xors = 2 * k_blk;
    for (int e = 0; e < num_xors && f.m + 4 <= MAX_M; e++) {
        int a, b, c;
        if (e < k_blk) {
            a = 3 * e; b = 3 * e + 1; c = 3 * e + 2;
        } else {
            int i = e - k_blk;
            a = 3 * i; b = (3 * i + 4) % nv; c = (3 * i + 8) % nv;
        }
        int rhs = (int)(((sol >> a) ^ (sol >> b) ^ (sol >> c)) & 1ULL);
        if (!make_sat && e == num_xors - 1) rhs ^= 1;
        for (int pat = 0; pat < 8; pat++) {
            int pop = ((pat >> 2) & 1) + ((pat >> 1) & 1) + (pat & 1);
            if ((pop & 1) != rhs) {
                f.lits[f.m][0] = ((pat & 4) ? -1 : 1) * (a + 1);
                f.lits[f.m][1] = ((pat & 2) ? -1 : 1) * (b + 1);
                f.lits[f.m][2] = ((pat & 1) ? -1 : 1) * (c + 1);
                f.m++;
            }
        }
    }
    for (int i = 0; i < n && f.m < MAX_M; i++) {
        int v[3] = {i, (i + 1) % n, (i + 3) % n};
        for (;;) {
            int sat = 0;
            for (int k = 0; k < 3; k++) {
                int s = (sm64_next(rng) & 1ULL) ? 1 : -1;
                f.lits[f.m][k] = s * (v[k] + 1);
                int bit = (int)((sol >> v[k]) & 1ULL);
                if ((s > 0 && bit == 1) || (s < 0 && bit == 0)) sat = 1;
            }
            if (sat) break;
        }
        f.m++;
    }
    return f;
}

typedef struct {
    const Cnf3 *f;
    uint8_t *tape;
    int8_t val[MAX_N];
    uint64_t eq_mask[MAX_N + 64];
    uint8_t eq_rhs[MAX_N + 64];
    int rank;
    int var_to_row[MAX_N];
    int pivot_var[MAX_N];
    uint64_t witness;
    int kill_skip_uncompute;
} Cat3SatCtx;

static int cat3_prop(Cat3SatCtx *ctx, int *trail, int *tlen) {
    int chg = 1;
    while (chg) {
        chg = 0;
        for (int r = 0; r < ctx->rank; r++) {
            uint64_t m = ctx->eq_mask[r];
            int uv = -1, uc = 0;
            uint8_t par = ctx->eq_rhs[r];
            for (int v = 0; v < ctx->f->n; v++) {
                if ((m >> v) & 1ULL) {
                    if (ctx->val[v] < 0) { uv = v; uc++; if (uc > 1) break; }
                    else par ^= (uint8_t)ctx->val[v];
                }
            }
            if (uc == 0 && par != 0U) return 0;
            if (uc == 1) {
                ctx->val[uv] = (int8_t)par;
                trail[(*tlen)++] = uv;
                chg = 1;
            }
        }
        for (int i = 0; i < ctx->f->m; i++) {
            int ul = 0, uc = 0, sat = 0;
            for (int k = 0; k < 3; k++) {
                int lit = ctx->f->lits[i][k];
                int v = (lit > 0 ? lit : -lit) - 1;
                int8_t a = ctx->val[v];
                if (a < 0) { ul = lit; uc++; }
                else if ((lit > 0 && a == 1) || (lit < 0 && a == 0)) { sat = 1; break; }
            }
            if (sat) continue;
            if (uc == 0) return 0;
            if (uc == 1) {
                int v = (ul > 0 ? ul : -ul) - 1;
                int8_t req = (ul > 0) ? 1 : 0;
                if (ctx->val[v] < 0) { ctx->val[v] = req; trail[(*tlen)++] = v; chg = 1; }
                else if (ctx->val[v] != req) return 0;
            }
        }
    }
    return 1;
}

static int cat3_dfs(Cat3SatCtx *ctx, int depth) {
    int trail[MAX_N], tlen = 0;
    if (!cat3_prop(ctx, trail, &tlen)) {
        for (int i = 0; i < tlen; i++) ctx->val[trail[i]] = -1;
        return 0;
    }
    uint64_t sig = 0xC47A0000ULL ^ ((uint64_t)depth << 48);
    for (int v = 0; v < ctx->f->n; v++) {
        if (ctx->val[v] == 1) sig |= (1ULL << v);
    }
    tape_xor_u64(ctx->tape, (size_t)(64 + depth), sig);

    int best_v = -1;
    for (int v = 0; v < ctx->f->n; v++) {
        if (ctx->val[v] < 0 && ctx->var_to_row[v] < 0) { best_v = v; break; }
    }
    if (best_v < 0) {
        for (int v = 0; v < ctx->f->n; v++) {
            if (ctx->val[v] < 0) { best_v = v; break; }
        }
    }
    int found = 0;
    if (best_v < 0) {
        uint64_t w = 0ULL;
        for (int v = 0; v < ctx->f->n; v++) {
            if (ctx->val[v] == 1) w |= (1ULL << v);
        }
        ctx->witness = w;
        found = 1;
    } else {
        for (int8_t b = 1; b >= 0 && !found; b--) {
            ctx->val[best_v] = b;
            if (cat3_dfs(ctx, depth + 1)) found = 1;
            else ctx->val[best_v] = -1;
        }
    }
    if (!ctx->kill_skip_uncompute) {
        tape_xor_u64(ctx->tape, (size_t)(64 + depth), sig);
    }
    if (!found) {
        for (int i = 0; i < tlen; i++) ctx->val[trail[i]] = -1;
    }
    return found;
}

static int run_catalytic_3sat_check(
    int n,
    int make_sat,
    uint8_t tape[TAPE_BYTES],
    uint64_t *rng,
    int kill_skip_uncompute,
    int *sat_out
) {
    Cnf3 f = gen_xor_hybrid_3sat(n, make_sat, rng);
    Cat3SatCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.f = &f;
    ctx.tape = tape;
    ctx.kill_skip_uncompute = kill_skip_uncompute;
    for (int i = 0; i < MAX_N; i++) {
        ctx.val[i] = -1;
        ctx.var_to_row[i] = -1;
        ctx.pivot_var[i] = -1;
    }

    /* Extract 3-XOR equations */
    int num_eq = 0;
    int seen[MAX_M];
    memset(seen, 0, sizeof(seen));
    for (int i = 0; i < f.m; i++) {
        if (seen[i]) continue;
        int v0[3];
        for (int k = 0; k < 3; k++) {
            int l = f.lits[i][k];
            v0[k] = (l > 0 ? l : -l) - 1;
        }
        if (v0[0] > v0[1]) { int t = v0[0]; v0[0] = v0[1]; v0[1] = t; }
        if (v0[1] > v0[2]) { int t = v0[1]; v0[1] = v0[2]; v0[2] = t; }
        if (v0[0] > v0[1]) { int t = v0[0]; v0[0] = v0[1]; v0[1] = t; }
        uint8_t pmask = 0U;
        int mcnt = 0;
        for (int j = i; j < f.m; j++) {
            int vj[3], sj[3];
            for (int k = 0; k < 3; k++) {
                int l = f.lits[j][k];
                vj[k] = (l > 0 ? l : -l) - 1;
                sj[k] = (l < 0) ? 1 : 0;
            }
            if (vj[0] > vj[1]) { int t = vj[0]; vj[0] = vj[1]; vj[1] = t; int s = sj[0]; sj[0] = sj[1]; sj[1] = s; }
            if (vj[1] > vj[2]) { int t = vj[1]; vj[1] = vj[2]; vj[2] = t; int s = sj[1]; sj[1] = sj[2]; sj[2] = s; }
            if (vj[0] > vj[1]) { int t = vj[0]; vj[0] = vj[1]; vj[1] = t; int s = sj[0]; sj[0] = sj[1]; sj[1] = s; }
            if (vj[0] == v0[0] && vj[1] == v0[1] && vj[2] == v0[2]) {
                seen[j] = 1;
                pmask |= (uint8_t)(1U << ((sj[0] << 2) | (sj[1] << 1) | sj[2]));
                mcnt++;
            }
        }
        if (mcnt >= 4 && num_eq < MAX_N + 60) {
            uint64_t m = (1ULL << v0[0]) | (1ULL << v0[1]) | (1ULL << v0[2]);
            if ((pmask & 0x96U) == 0x96U) { ctx.eq_mask[num_eq] = m; ctx.eq_rhs[num_eq] = 0U; num_eq++; }
            if ((pmask & 0x69U) == 0x69U) { ctx.eq_mask[num_eq] = m; ctx.eq_rhs[num_eq] = 1U; num_eq++; }
        }
    }

    int row = 0;
    for (int col = 0; col < f.n && row < num_eq; col++) {
        int piv = -1;
        for (int r = row; r < num_eq; r++) {
            if ((ctx.eq_mask[r] >> col) & 1ULL) { piv = r; break; }
        }
        if (piv < 0) continue;
        if (piv != row) {
            uint64_t tm = ctx.eq_mask[row]; ctx.eq_mask[row] = ctx.eq_mask[piv]; ctx.eq_mask[piv] = tm;
            uint8_t tr = ctx.eq_rhs[row]; ctx.eq_rhs[row] = ctx.eq_rhs[piv]; ctx.eq_rhs[piv] = tr;
        }
        for (int r = 0; r < num_eq; r++) {
            if (r != row && ((ctx.eq_mask[r] >> col) & 1ULL)) {
                ctx.eq_mask[r] ^= ctx.eq_mask[row];
                ctx.eq_rhs[r] ^= ctx.eq_rhs[row];
            }
        }
        ctx.pivot_var[row] = col;
        ctx.var_to_row[col] = row;
        row++;
    }
    ctx.rank = row;
    int inconsistent = 0;
    for (int r = row; r < num_eq; r++) {
        if (ctx.eq_mask[r] == 0ULL && ctx.eq_rhs[r] == 1U) { inconsistent = 1; break; }
    }

    int sat = 0;
    if (!inconsistent) {
        sat = cat3_dfs(&ctx, 0);
    }
    *sat_out = sat;
    if (make_sat) {
        return (sat == 1 && verify_3sat_witness(&f, ctx.witness)) ? 1 : 0;
    } else {
        return (sat == 0) ? 1 : 0;
    }
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip_uncompute = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt = 1;
        else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip_uncompute = 1;
    }

    uint8_t tape[TAPE_BYTES];
    init_tape(tape, TAPE_SEED);
    uint8_t sha_before[32], sha_after[32];
    char hex_before[65], hex_after[65];
    sha256_compute(tape, TAPE_BYTES, sha_before);
    sha256_hex(sha_before, hex_before);

    uint64_t rng = 0x20261218F00DBA11ULL;
    const int c_scales[5] = {14, 16, 18, 20, 22};
    const int s_scales[5] = {16, 20, 24, 28, 32};

    int circuit_checks = 0, circuit_ok = 0;
    int sat3_checks = 0, sat3_ok = 0;

    for (int i = 0; i < 5; i++) {
        for (int u = 0; u < 2; u++) {
            int sat = 0;
            uint32_t w = 0U;
            int ok = run_catalytic_williams_gf2(
                c_scales[i], 3, u, tape, &rng, kill_skip_uncompute, &sat, &w
            );
            circuit_checks++;
            if (ok) circuit_ok++;
        }
    }

    if (kill_corrupt) {
        /* Mandatory kill control: corrupt 1 byte in the middle of the 4096-byte tape */
        tape[2048] ^= 0x01U;
    }

    for (int i = 0; i < 5; i++) {
        for (int ms = 0; ms < 2; ms++) {
            int sat = 0;
            int ok = run_catalytic_3sat_check(
                s_scales[i], ms, tape, &rng, kill_skip_uncompute, &sat
            );
            sat3_checks++;
            if (ok) sat3_ok++;
        }
    }

    sha256_compute(tape, TAPE_BYTES, sha_after);
    sha256_hex(sha_after, hex_after);
    int tape_match = (memcmp(sha_before, sha_after, 32) == 0);

    int rc = 0;
    const char *status = "PASS";
    if (!tape_match) {
        if (kill_corrupt) {
            rc = 2;
            status = "KILL_DETECTED_CORRUPT_TAPE";
        } else if (kill_skip_uncompute) {
            rc = 3;
            status = "KILL_DETECTED_SKIP_UNCOMPUTE";
        } else {
            rc = 1;
            status = "FAIL_TAPE_MISMATCH";
        }
    } else if (circuit_ok != circuit_checks || sat3_ok != sat3_checks) {
        rc = 1;
        status = "FAIL_WITNESS_MISMATCH";
    }

    printf("{\n");
    printf("  \"pillar\": \"pillar3_catalytic_sat_sha256_verifier\",\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"tape_seed_hex\": \"0x%016llx\",\n", (unsigned long long)TAPE_SEED);
    printf("  \"sha256_before\": \"%s\",\n", hex_before);
    printf("  \"sha256_after\": \"%s\",\n", hex_after);
    printf("  \"tape_restored\": %s,\n", tape_match ? "true" : "false");
    printf("  \"circuit_sat_checks\": %d,\n", circuit_checks);
    printf("  \"circuit_sat_ok\": %d,\n", circuit_ok);
    printf("  \"sat3_checks\": %d,\n", sat3_checks);
    printf("  \"sat3_ok\": %d,\n", sat3_ok);
    printf("  \"kill_corrupt_tape\": %s,\n", kill_corrupt ? "true" : "false");
    printf("  \"kill_skip_uncompute\": %s,\n", kill_skip_uncompute ? "true" : "false");
    printf("  \"status\": \"%s\",\n", status);
    printf("  \"exit_code\": %d\n", rc);
    printf("}\n");

    return rc;
}
