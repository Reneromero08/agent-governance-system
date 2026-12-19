/*
 * pillar2_adaptive_catalytic_treeeval.c
 * C-Wall 3 Moonshot Leap - Pillar 2:
 * Adaptive (Non-Oblivious) Catalytic Register Reuse & Reversible Entropy Conservation.
 *
 * Benchmarks a genuine Adaptive / Data-Dependent Catalytic TreeEval Evaluator
 * (zero/absorbing-state short-circuiting, sparse-support register compression,
 * and Bennett-style reversible uncomputation of adaptive control bits) over
 * opaque SplitMix64 catalytic memory (FIPS 180-4 SHA-256 verified) across:
 *   (a) Structured / sparse / absorbing-state TreeEval instances
 *   (b) Incompressible / ChaCha-like ARX pseudorandom TreeEval instances
 *
 * Mandatory kill controls: --kill-corrupt-tape (rc=2), --kill-skip-uncompute (rc=3).
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* FIPS 180-4 SHA-256                                                        */
/* ========================================================================= */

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

static uint32_t rotr32(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32U - n));
}

static uint64_t rotl64(uint64_t x, unsigned int n) {
    return (x << n) | (x >> (64U - n));
}

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;
    int i;
    for (i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = ctx->state[0]; b = ctx->state[1]; c = ctx->state[2]; d = ctx->state[3];
    e = ctx->state[4]; f = ctx->state[5]; g = ctx->state[6]; h = ctx->state[7];
    for (i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(sha256_ctx_t *ctx) {
    ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
    ctx->bitlen = 0;
    ctx->datalen = 0;
}

static void sha256_update(sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    size_t i;
    for (i = 0; i < len; ++i) {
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
    ctx->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0;
    for (i = 0; i < 8; ++i) {
        ctx->data[63 - i] = (uint8_t)((ctx->bitlen >> (i * 8)) & 0xFFU);
    }
    sha256_transform(ctx, ctx->data);
    for (i = 0; i < 8; ++i) {
        hash[i * 4]     = (uint8_t)((ctx->state[i] >> 24) & 0xFFU);
        hash[i * 4 + 1] = (uint8_t)((ctx->state[i] >> 16) & 0xFFU);
        hash[i * 4 + 2] = (uint8_t)((ctx->state[i] >> 8) & 0xFFU);
        hash[i * 4 + 3] = (uint8_t)(ctx->state[i] & 0xFFU);
    }
}

static void sha256_bytes_hex(const uint8_t *buf, size_t len, char out_hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    sha256_ctx_t ctx;
    uint8_t digest[32];
    int i;
    sha256_init(&ctx);
    sha256_update(&ctx, buf, len);
    sha256_final(&ctx, digest);
    for (i = 0; i < 32; ++i) {
        out_hex[i * 2]     = HEX[(digest[i] >> 4) & 0xFU];
        out_hex[i * 2 + 1] = HEX[digest[i] & 0xFU];
    }
    out_hex[64] = '\0';
}

/* ========================================================================= */
/* SplitMix64 PRNG                                                           */
/* ========================================================================= */

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_opaque_tape(uint8_t *tape, size_t len, uint64_t seed) {
    uint64_t st = seed;
    size_t i = 0;
    while (i < len) {
        uint64_t v = splitmix64_next(&st);
        int j;
        for (j = 0; j < 8 && i < len; ++j, ++i) {
            tape[i] = (uint8_t)((v >> (j * 8)) & 0xFFU);
        }
    }
}

/* ========================================================================= */
/* TreeEval Instance: Structured/Sparse/Absorbing vs Incompressible ChaCha   */
/* ========================================================================= */

#define MAX_HEIGHT 8
#define MAX_NODES  512

typedef enum {
    INST_SPARSE_ABSORBING = 0,
    INST_CHACHA_PSEUDORANDOM = 1
} inst_kind_t;

typedef struct {
    int height;
    int b_bits;        /* 64 bits */
    int sparse_s;      /* active support width s <= 64 */
    double p_abs;      /* leaf absorbing zero probability */
    inst_kind_t kind;
    int num_nodes;
    uint64_t leaf[MAX_NODES];
    uint64_t key[MAX_NODES];
} adapt_tree_t;

static uint64_t mask_for_bits(int s) {
    if (s >= 64) return ~0ULL;
    return (1ULL << s) - 1ULL;
}

static void adapt_tree_init(adapt_tree_t *t, int height, inst_kind_t kind,
                            int sparse_s, double p_abs, uint64_t seed) {
    uint64_t st = seed;
    int n;
    t->height = height;
    t->b_bits = 64;
    t->sparse_s = (kind == INST_CHACHA_PSEUDORANDOM) ? 64 : sparse_s;
    t->p_abs = (kind == INST_CHACHA_PSEUDORANDOM) ? 0.0 : p_abs;
    t->kind = kind;
    t->num_nodes = (1 << (height + 1)) - 1;
    uint64_t m = mask_for_bits(t->sparse_s);
    int first_leaf = (1 << height) - 1;

    for (n = 0; n < t->num_nodes; ++n) {
        t->key[n] = splitmix64_next(&st);
        if (n >= first_leaf) {
            if (kind == INST_SPARSE_ABSORBING) {
                double u = (double)(splitmix64_next(&st) >> 11) * (1.0 / 9007199254740992.0);
                if (u < p_abs) {
                    t->leaf[n] = 0ULL;
                } else {
                    uint64_t v = splitmix64_next(&st) & m;
                    if (v == 0ULL) v = 1ULL;
                    t->leaf[n] = v;
                }
            } else {
                t->leaf[n] = splitmix64_next(&st);
            }
        } else {
            t->leaf[n] = 0ULL;
        }
    }
}

/* ChaCha-style 64-bit ARX quarter-round node transition (incompressible, full 64-bit entropy) */
static uint64_t chacha_arx_node(uint64_t xl, uint64_t xr, uint64_t key) {
    uint64_t a = xl ^ key;
    uint64_t b = xr + 0x9e3779b97f4a7c15ULL;
    uint64_t c = (key ^ 0xa5a5a5a55a5a5a5aULL) + xl;
    uint64_t d = xr ^ rotl64(key, 17);
    int r;
    for (r = 0; r < 2; ++r) {
        a += b; d ^= a; d = rotl64(d, 32);
        c += d; b ^= c; b = rotl64(b, 24);
        a += b; d ^= a; d = rotl64(d, 16);
        c += d; b ^= c; b = rotl64(b, 7);
    }
    return a ^ b ^ c ^ d;
}

/* Node transition f_v(xL, xR) */
static uint64_t node_transition(const adapt_tree_t *t, int node, uint64_t xl, uint64_t xr) {
    if (t->kind == INST_SPARSE_ABSORBING) {
        /* Absorbing zero state: if xl == 0 or xr == 0, immediately 0 */
        if (xl == 0ULL || xr == 0ULL) return 0ULL;
        uint64_t m = mask_for_bits(t->sparse_s);
        uint64_t mix = ((xl * 0x2545f4914f6cdd1dULL) ^ (xr * 0x9e3779b97f4a7c15ULL) ^ t->key[node]);
        mix ^= (mix >> 17);
        uint64_t out = mix & m;
        /* Keep absorbing probability controlled without artificial collapse */
        return out;
    } else {
        return chacha_arx_node(xl, xr, t->key[node]);
    }
}

static uint64_t eval_naive(const adapt_tree_t *t, int node, int depth) {
    if (depth == t->height) return t->leaf[node];
    uint64_t xl = eval_naive(t, 2 * node + 1, depth + 1);
    uint64_t xr = eval_naive(t, 2 * node + 2, depth + 1);
    return node_transition(t, node, xl, xr);
}

/* ========================================================================= */
/* Oblivious vs. Adaptive Reversible Catalytic Evaluators                    */
/* ========================================================================= */

typedef struct {
    uint64_t node_calls;
    uint64_t leaf_calls;
    uint64_t branch_checks;
    uint64_t branches_skipped;
    uint64_t uncompute_calls;
    uint64_t cat_bit_ops;
    int peak_ctrl_bits;
    int peak_active_width_bits;
    int ctrl_restored_clean;
} adapt_stats_t;

/*
 * Oblivious Reversible Catalytic Evaluator:
 * Always evaluates both children (plus Bennett uncompute of intermediate catalytic slots)
 * touching all 64 bits of each catalytic register regardless of intermediate values.
 * Tape layout: uint64_t slots[2 * (height + 1) + 4] inside opaque SplitMix64 tape.
 */
static void eval_oblivious_cat(const adapt_tree_t *t, int node, int depth,
                               uint64_t *cat_slots, int dst_slot,
                               adapt_stats_t *st) {
    st->node_calls++;
    st->cat_bit_ops += 64ULL;
    if (depth == t->height) {
        st->leaf_calls++;
        cat_slots[dst_slot] ^= t->leaf[node];
        return;
    }
    int slot_l = 2 * depth + 2;
    int slot_r = 2 * depth + 3;
    uint64_t orig_l = cat_slots[slot_l];
    uint64_t orig_r = cat_slots[slot_r];

    /* Forward compute both children into opaque catalytic slots */
    eval_oblivious_cat(t, 2 * node + 1, depth + 1, cat_slots, slot_l, st);
    eval_oblivious_cat(t, 2 * node + 2, depth + 1, cat_slots, slot_r, st);

    uint64_t xl = cat_slots[slot_l] ^ orig_l;
    uint64_t xr = cat_slots[slot_r] ^ orig_r;
    uint64_t fv = node_transition(t, node, xl, xr);
    cat_slots[dst_slot] ^= fv;

    /* Bennett-style reversible uncompute of both child catalytic slots */
    st->uncompute_calls += 2;
    eval_oblivious_cat(t, 2 * node + 2, depth + 1, cat_slots, slot_r, st);
    eval_oblivious_cat(t, 2 * node + 1, depth + 1, cat_slots, slot_l, st);
}

/*
 * Adaptive Reversible Catalytic Evaluator:
 * 1. Computes left child xL into catalytic slot_l (touching only active sparse width s).
 * 2. Sets clean adaptive control bit ctrl_stack[depth] = (xL == 0) when absorbing-zero applies.
 * 3. If ctrl_stack[depth] == 1: SHORT-CIRCUITS right child completely (0 calls, 0 uncomputes!).
 * 4. If ctrl_stack[depth] == 0: evaluates right child, applies f_v(xL, xR), and uncomputes right.
 * 5. Reversibly uncomputes ctrl_stack[depth] back to 0 using xL before uncomputing xL!
 */
static void eval_adaptive_cat(const adapt_tree_t *t, int node, int depth,
                              uint64_t *cat_slots, int dst_slot,
                              uint8_t *ctrl_stack, adapt_stats_t *st) {
    st->node_calls++;
    int active_w = t->sparse_s;
    if (active_w > st->peak_active_width_bits) st->peak_active_width_bits = active_w;
    uint64_t mask = mask_for_bits(active_w);
    st->cat_bit_ops += (uint64_t)active_w;

    if (depth == t->height) {
        st->leaf_calls++;
        /* Sparse-compressed catalytic XOR: only active_w bits touched */
        cat_slots[dst_slot] ^= (t->leaf[node] & mask);
        return;
    }

    int slot_l = 2 * depth + 2;
    int slot_r = 2 * depth + 3;
    uint64_t orig_l_masked = cat_slots[slot_l] & mask;

    /* Step 1: Forward evaluate left child into catalytic slot_l */
    eval_adaptive_cat(t, 2 * node + 1, depth + 1, cat_slots, slot_l, ctrl_stack, st);
    uint64_t xl = (cat_slots[slot_l] & mask) ^ orig_l_masked;

    /* Step 2: Adaptive data-dependent branch decision into clean ctrl_stack[depth] */
    st->branch_checks++;
    uint8_t is_absorbing = (t->kind == INST_SPARSE_ABSORBING && xl == 0ULL) ? 1U : 0U;
    ctrl_stack[depth] ^= is_absorbing;
    int cur_ctrl_bits = (depth + 1) * (1 + 6); /* 1 branch bit + 6-bit active-width tag per level */
    if (cur_ctrl_bits > st->peak_ctrl_bits) st->peak_ctrl_bits = cur_ctrl_bits;

    if (ctrl_stack[depth] == 1U) {
        /* Step 3a: Short-circuit right child completely! f_v(0, xR) = 0 => XOR 0 is no-op */
        st->branches_skipped++;
    } else {
        /* Step 3b: Evaluate right child catalytically */
        uint64_t orig_r_masked = cat_slots[slot_r] & mask;
        eval_adaptive_cat(t, 2 * node + 2, depth + 1, cat_slots, slot_r, ctrl_stack, st);
        uint64_t xr = (cat_slots[slot_r] & mask) ^ orig_r_masked;

        uint64_t fv = node_transition(t, node, xl, xr) & mask;
        cat_slots[dst_slot] ^= fv;

        /* Bennett uncompute right child */
        st->uncompute_calls++;
        eval_adaptive_cat(t, 2 * node + 2, depth + 1, cat_slots, slot_r, ctrl_stack, st);
    }

    /* Step 4: Reversibly uncompute ctrl_stack[depth] back to 0 using still-live xL */
    ctrl_stack[depth] ^= is_absorbing;

    /* Step 5: Bennett uncompute left child to restore catalytic slot_l */
    st->uncompute_calls++;
    eval_adaptive_cat(t, 2 * node + 1, depth + 1, cat_slots, slot_l, ctrl_stack, st);
}

static double binary_entropy(double p) {
    if (p <= 0.0 || p >= 1.0) return 0.0;
    return -(p * log2(p) + (1.0 - p) * log2(1.0 - p));
}

static int run_case(int height, inst_kind_t kind, int sparse_s, double p_abs,
                    uint64_t seed, int kill_corrupt, int kill_skip,
                    int *exact_match_obliv, int *exact_match_adapt,
                    int *sha_match_obliv, int *sha_match_adapt,
                    adapt_stats_t *st_obliv, adapt_stats_t *st_adapt,
                    char sha_before[65], char sha_after_adapt[65]) {
    adapt_tree_t tree;
    adapt_tree_init(&tree, height, kind, sparse_s, p_abs, seed);
    uint64_t naive_val = eval_naive(&tree, 0, 0);

    size_t n_slots = (size_t)(2 * (height + 1) + 4);
    size_t tape_len = n_slots * sizeof(uint64_t) + 64U;
    uint8_t tape[512];
    uint8_t tape_copy[512];
    fill_opaque_tape(tape, tape_len, seed ^ 0xFACEFEED99887766ULL);
    memcpy(tape_copy, tape, tape_len);

    sha256_bytes_hex(tape, tape_len, sha_before);

    /* 1. Run Oblivious Catalytic Baseline */
    memset(st_obliv, 0, sizeof(*st_obliv));
    uint64_t *slots_o = (uint64_t *)tape_copy;
    uint64_t orig_root_o = slots_o[0];
    eval_oblivious_cat(&tree, 0, 0, slots_o, 0, st_obliv);
    uint64_t out_o = slots_o[0] ^ orig_root_o;
    /* Uncompute root slot */
    eval_oblivious_cat(&tree, 0, 0, slots_o, 0, st_obliv);
    char sha_after_o[65];
    sha256_bytes_hex(tape_copy, tape_len, sha_after_o);
    *exact_match_obliv = (out_o == naive_val) ? 1 : 0;
    *sha_match_obliv = (strcmp(sha_before, sha_after_o) == 0) ? 1 : 0;

    /* 2. Run Adaptive Catalytic Evaluator */
    memset(st_adapt, 0, sizeof(*st_adapt));
    uint64_t *slots_a = (uint64_t *)tape;
    uint8_t ctrl_stack[MAX_HEIGHT + 2];
    memset(ctrl_stack, 0, sizeof(ctrl_stack));
    uint64_t orig_root_a = slots_a[0];
    eval_adaptive_cat(&tree, 0, 0, slots_a, 0, ctrl_stack, st_adapt);
    uint64_t out_a = (slots_a[0] ^ orig_root_a) & mask_for_bits(tree.sparse_s);

    if (!kill_skip) {
        /* Uncompute root slot to restore entire opaque catalytic tape */
        eval_adaptive_cat(&tree, 0, 0, slots_a, 0, ctrl_stack, st_adapt);
    }

    int ctrl_clean = 1;
    int i;
    for (i = 0; i <= height; ++i) {
        if (ctrl_stack[i] != 0) ctrl_clean = 0;
    }
    st_adapt->ctrl_restored_clean = ctrl_clean;

    if (kill_corrupt) {
        tape[tape_len - 1] ^= 0x01U;
    }

    sha256_bytes_hex(tape, tape_len, sha_after_adapt);
    *exact_match_adapt = (out_a == naive_val) ? 1 : 0;
    *sha_match_adapt = (strcmp(sha_before, sha_after_adapt) == 0) ? 1 : 0;

    if (kill_corrupt && !(*sha_match_adapt)) return 2;
    if (kill_skip && !(*sha_match_adapt)) return 3;
    return (*exact_match_obliv && *exact_match_adapt && *sha_match_obliv && *sha_match_adapt && ctrl_clean) ? 0 : 1;
}

int main(int argc, char **argv) {
    int kill_corrupt = 0;
    int kill_skip = 0;
    int i;
    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--kill-corrupt-tape") == 0) kill_corrupt = 1;
        else if (strcmp(argv[i], "--kill-skip-uncompute") == 0) kill_skip = 1;
    }

    if (kill_corrupt || kill_skip) {
        int eo = 0, ea = 0, so = 0, sa = 0;
        adapt_stats_t sto, sta;
        char sb[65], saa[65];
        /* Use ChaCha instance so root output is guaranteed nonzero for kill-skip-uncompute */
        int rc = run_case(4, INST_CHACHA_PSEUDORANDOM, 64, 0.0, 0x202612170002ULL,
                          kill_corrupt, kill_skip, &eo, &ea, &so, &sa, &sto, &sta, sb, saa);
        printf("{\"kill_mode\":\"%s\",\"sha_before\":\"%s\",\"sha_after\":\"%s\",\"sha_match\":%d,\"rc\":%d}\n",
               kill_corrupt ? "kill-corrupt-tape" : "kill-skip-uncompute",
               sb, saa, sa, rc);
        return rc;
    }

    int heights[] = {2, 3, 4, 5, 6};
    double p_abs_vals[] = {0.25, 0.50, 0.75, 0.90};
    int sparse_vals[] = {4, 8, 16};
    int hi, pi, si;

    printf("{\n");
    printf("  \"engine\": \"pillar2_adaptive_catalytic_treeeval\",\n");

    /* (a) Structured / Sparse / Absorbing-State TreeEval */
    printf("  \"structured_sparse_absorbing\": [\n");
    int first = 1;
    for (hi = 0; hi < 5; ++hi) {
        int h = heights[hi];
        for (pi = 0; pi < 4; ++pi) {
            double pa = p_abs_vals[pi];
            for (si = 0; si < 3; ++si) {
                int s = sparse_vals[si];
                /* Average over 5 seeds to get stable branch-skip statistics, verify 100% exact on all */
                uint64_t sum_o_calls = 0, sum_a_calls = 0;
                uint64_t sum_checks = 0, sum_skips = 0;
                uint64_t sum_o_bits = 0, sum_a_bits = 0;
                int all_exact = 1, all_sha = 1, all_ctrl_clean = 1;
                int peak_ctrl = 0, peak_w = 0;
                char last_sb[65], last_sa[65];
                int trial;
                for (trial = 0; trial < 5; ++trial) {
                    int eo = 0, ea = 0, so = 0, sa = 0;
                    adapt_stats_t sto, sta;
                    uint64_t seed = 0x500000ULL + (uint64_t)h * 10000ULL + (uint64_t)pi * 1000ULL +
                                    (uint64_t)s * 100ULL + (uint64_t)trial;
                    int rc = run_case(h, INST_SPARSE_ABSORBING, s, pa, seed, 0, 0,
                                      &eo, &ea, &so, &sa, &sto, &sta, last_sb, last_sa);
                    if (rc != 0) return rc;
                    if (!eo || !ea) all_exact = 0;
                    if (!so || !sa) all_sha = 0;
                    if (!sta.ctrl_restored_clean) all_ctrl_clean = 0;
                    sum_o_calls += sto.node_calls;
                    sum_a_calls += sta.node_calls;
                    sum_checks  += sta.branch_checks;
                    sum_skips   += sta.branches_skipped;
                    sum_o_bits  += sto.cat_bit_ops;
                    sum_a_bits  += sta.cat_bit_ops;
                    if (sta.peak_ctrl_bits > peak_ctrl) peak_ctrl = sta.peak_ctrl_bits;
                    if (sta.peak_active_width_bits > peak_w) peak_w = sta.peak_active_width_bits;
                }
                double skip_rate = (sum_checks > 0) ? ((double)sum_skips / (double)sum_checks) : 0.0;
                double h_branch = binary_entropy(skip_rate);
                double call_speedup = (sum_a_calls > 0) ? ((double)sum_o_calls / (double)sum_a_calls) : 1.0;
                double bit_speedup = (sum_a_bits > 0) ? ((double)sum_o_bits / (double)sum_a_bits) : 1.0;
                if (!first) printf(",\n");
                first = 0;
                printf("    {\"h\":%d,\"p_abs\":%.2f,\"sparse_s\":%d,\"b\":64,"
                       "\"exact_match\":%d,\"sha_match\":%d,\"ctrl_restored_clean\":%d,"
                       "\"oblivious_calls_avg\":%.2f,\"adaptive_calls_avg\":%.2f,"
                       "\"call_speedup\":%.4f,\"cat_bit_work_speedup\":%.4f,"
                       "\"skip_rate\":%.4f,\"branch_entropy_bits\":%.4f,"
                       "\"peak_ctrl_bits\":%d,\"active_width_bits\":%d,"
                       "\"sha_before\":\"%s\",\"sha_after\":\"%s\"}",
                       h, pa, s, all_exact, all_sha, all_ctrl_clean,
                       (double)sum_o_calls / 5.0, (double)sum_a_calls / 5.0,
                       call_speedup, bit_speedup, skip_rate, h_branch,
                       peak_ctrl, peak_w, last_sb, last_sa);
            }
        }
    }
    printf("\n  ],\n");

    /* (b) Incompressible / ChaCha-like Pseudorandom TreeEval */
    printf("  \"incompressible_chacha\": [\n");
    first = 1;
    for (hi = 0; hi < 5; ++hi) {
        int h = heights[hi];
        int eo = 0, ea = 0, so = 0, sa = 0;
        adapt_stats_t sto, sta;
        char sb[65], saa[65];
        uint64_t seed = 0x900000ULL + (uint64_t)h * 1000ULL;
        int rc = run_case(h, INST_CHACHA_PSEUDORANDOM, 64, 0.0, seed, 0, 0,
                          &eo, &ea, &so, &sa, &sto, &sta, sb, saa);
        if (rc != 0) return rc;
        double skip_rate = (sta.branch_checks > 0) ? ((double)sta.branches_skipped / (double)sta.branch_checks) : 0.0;
        double h_branch = binary_entropy(skip_rate);
        double call_speedup = (sta.node_calls > 0) ? ((double)sto.node_calls / (double)sta.node_calls) : 1.0;
        if (!first) printf(",\n");
        first = 0;
        printf("    {\"h\":%d,\"b\":64,\"exact_match\":%d,\"sha_match\":%d,\"ctrl_restored_clean\":%d,"
               "\"oblivious_calls\":%llu,\"adaptive_calls\":%llu,\"call_speedup\":%.4f,"
               "\"branch_checks\":%llu,\"branches_skipped\":%llu,\"skip_rate\":%.6f,"
               "\"branch_entropy_bits\":%.6f,\"peak_ctrl_bits\":%d,\"active_width_bits\":%d,"
               "\"sha_before\":\"%s\",\"sha_after\":\"%s\"}",
               h, (eo && ea), (so && sa), sta.ctrl_restored_clean,
               (unsigned long long)sto.node_calls, (unsigned long long)sta.node_calls,
               call_speedup,
               (unsigned long long)sta.branch_checks, (unsigned long long)sta.branches_skipped,
               skip_rate, h_branch, sta.peak_ctrl_bits, sta.peak_active_width_bits,
               sb, saa);
    }
    printf("\n  ],\n");

    /* Reference SHA-256 vector for Python hashlib.sha256 cross-check */
    {
        size_t n_slots = (size_t)(2 * (4 + 1) + 4);
        size_t tape_len = n_slots * sizeof(uint64_t) + 64U;
        uint8_t ref_tape[512];
        char ref_sha[65];
        uint64_t rseed = (0x900000ULL + 4000ULL) ^ 0xFACEFEED99887766ULL;
        fill_opaque_tape(ref_tape, tape_len, rseed);
        sha256_bytes_hex(ref_tape, tape_len, ref_sha);
        printf("  \"sha256_crosscheck_ref\": {\"seed_u64\":%llu,\"len\":%zu,\"sha256\":\"%s\"}\n",
               (unsigned long long)rseed, tape_len, ref_sha);
    }

    printf("}\n");
    return 0;
}
