#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_BYTES 4096

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_catalytic_tape(uint8_t *tape, uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&st);
        for (int b = 0; b < 8; ++b) {
            tape[i + b] = (uint8_t)((v >> (8 * b)) & 0xFFu);
        }
    }
}

static uint16_t gf_mul(uint16_t a, uint16_t b, int k) {
    uint32_t poly = (k == 8) ? 0x11Bu : 0x1002Bu;
    uint32_t high = (k == 8) ? 0x100u : 0x10000u;
    uint32_t mask = (k == 8) ? 0xFFu : 0xFFFFu;
    uint32_t x = (uint32_t)a & mask;
    uint32_t y = (uint32_t)b & mask;
    uint32_t res = 0u;
    for (int i = 0; i < k; ++i) {
        if (y & 1u) {
            res ^= x;
        }
        x <<= 1;
        if (x & high) {
            x ^= poly;
        }
        y >>= 1;
    }
    return (uint16_t)(res & mask);
}

static uint16_t gf_pow(uint16_t a, uint32_t e, int k) {
    uint16_t res = 1u;
    uint16_t base = a;
    while (e > 0u) {
        if (e & 1u) {
            res = gf_mul(res, base, k);
        }
        base = gf_mul(base, base, k);
        e >>= 1;
    }
    return res;
}

static uint16_t gf_inv(uint16_t a, int k) {
    if (a == 0u) {
        return 0u;
    }
    uint32_t exp = (1u << k) - 2u;
    return gf_pow(a, exp, k);
}

static uint16_t gf_frob(uint16_t a, int r, int k) {
    int steps = ((r % k) + k) % k;
    uint16_t x = a;
    for (int i = 0; i < steps; ++i) {
        x = gf_mul(x, x, k);
    }
    return x;
}

static uint16_t gf_frob_inv(uint16_t a, int r, int k) {
    int steps = (k - (((r % k) + k) % k)) % k;
    return gf_frob(a, steps, k);
}

static uint16_t tape_read_elem(const uint8_t *tape, int offset, int k) {
    if (k == 8) {
        return (uint16_t)tape[offset];
    }
    return (uint16_t)tape[offset] | (uint16_t)((uint16_t)tape[offset + 1] << 8);
}

static void tape_write_elem(uint8_t *tape, int offset, uint16_t val, int k) {
    if (k == 8) {
        tape[offset] = (uint8_t)(val & 0xFFu);
    } else {
        tape[offset] = (uint8_t)(val & 0xFFu);
        tape[offset + 1] = (uint8_t)((val >> 8) & 0xFFu);
    }
}

static uint16_t node_leaf_val(uint64_t node_id, int k) {
    uint64_t st = 0x517cc1b727220a95ULL ^ (node_id * 0x9e3779b97f4a7c15ULL);
    uint64_t v = splitmix64_next(&st);
    uint32_t mask = (k == 8) ? 0xFFu : 0xFFFFu;
    return (uint16_t)(v & mask);
}

static uint16_t node_alpha(uint64_t node_id, int k) {
    uint64_t st = 0x243f6a8885a308d3ULL ^ (node_id * 0xbf58476d1ce4e5b9ULL);
    uint64_t v = splitmix64_next(&st);
    uint32_t mask = (k == 8) ? 0xFFu : 0xFFFFu;
    return (uint16_t)(v & mask);
}

static uint16_t node_beta(uint64_t node_id, int child_idx, int k) {
    uint64_t st = 0x13198a2e03707344ULL ^ (node_id * 0x94d049bb133111ebULL) ^ ((uint64_t)(child_idx + 1) * 0x2545f4914f6cdd1dULL);
    uint64_t v = splitmix64_next(&st);
    uint32_t mask = (k == 8) ? 0xFFu : 0xFFFFu;
    uint16_t b = (uint16_t)(v & mask);
    if (b == 0u) {
        b = 1u;
    }
    return b;
}

static int node_frob_exp(uint64_t node_id, int child_idx, int k) {
    uint64_t st = 0xa4093822299f31d0ULL ^ (node_id * 0x369dea0f31a53f85ULL) ^ (uint64_t)child_idx;
    return (int)(splitmix64_next(&st) % (uint64_t)k);
}

typedef struct {
    int d;
    int h;
    int k;
    uint64_t calls;
} EvalCtx;

static uint16_t direct_treeeval(EvalCtx *ctx, int depth, uint64_t node_id) {
    ctx->calls += 1u;
    if (depth == ctx->h) {
        return node_leaf_val(node_id, ctx->k);
    }
    uint16_t acc = node_alpha(node_id, ctx->k);
    for (int j = 0; j < ctx->d; ++j) {
        uint64_t child_id = node_id * (uint64_t)ctx->d + (uint64_t)j + 1u;
        uint16_t cv = direct_treeeval(ctx, depth + 1, child_id);
        uint16_t beta = node_beta(node_id, j, ctx->k);
        int r = node_frob_exp(node_id, j, ctx->k);
        acc ^= gf_mul(beta, gf_frob(cv, r, ctx->k), ctx->k);
    }
    return acc;
}

/*
 * Frobenius-invariant F_{2^k} amortized single-pass catalytic TreeEval:
 * Adds (XORs) v(node_id) into tape[reg_offset] in place without needing
 * reverse-order uncomputation or extra catalytic registers per level.
 */
static void catalytic_frob_eval_xor(EvalCtx *ctx, uint8_t *tape, int reg_offset, int depth, uint64_t node_id) {
    ctx->calls += 1u;
    if (depth == ctx->h) {
        uint16_t cur = tape_read_elem(tape, reg_offset, ctx->k);
        cur ^= node_leaf_val(node_id, ctx->k);
        tape_write_elem(tape, reg_offset, cur, ctx->k);
        return;
    }
    uint16_t cur = tape_read_elem(tape, reg_offset, ctx->k);
    cur ^= node_alpha(node_id, ctx->k);
    tape_write_elem(tape, reg_offset, cur, ctx->k);

    for (int j = 0; j < ctx->d; ++j) {
        uint64_t child_id = node_id * (uint64_t)ctx->d + (uint64_t)j + 1u;
        uint16_t beta = node_beta(node_id, j, ctx->k);
        uint16_t beta_inv = gf_inv(beta, ctx->k);
        int r = node_frob_exp(node_id, j, ctx->k);

        /* Pre-transform R_out <- phi^{-r}(beta^{-1} * R_out) */
        uint16_t r_val = tape_read_elem(tape, reg_offset, ctx->k);
        r_val = gf_frob_inv(gf_mul(beta_inv, r_val, ctx->k), r, ctx->k);
        tape_write_elem(tape, reg_offset, r_val, ctx->k);

        /* Single-pass child evaluation: R_out <- R_out XOR v(child_j) */
        catalytic_frob_eval_xor(ctx, tape, reg_offset, depth + 1, child_id);

        /* Post-transform R_out <- beta * phi^{r}(R_out) */
        r_val = tape_read_elem(tape, reg_offset, ctx->k);
        r_val = gf_mul(beta, gf_frob(r_val, r, ctx->k), ctx->k);
        tape_write_elem(tape, reg_offset, r_val, ctx->k);
    }
}

static int ceil_log2(int x) {
    int p = 0;
    int v = 1;
    while (v < x) {
        v <<= 1;
        p += 1;
    }
    return p;
}

int main(void) {
    int ks[2] = {8, 16};
    int ds[2] = {2, 3};
    int hs[5] = {2, 3, 4, 5, 6};

    uint8_t tape_orig[TAPE_BYTES];
    uint8_t tape_work[TAPE_BYTES];
    init_catalytic_tape(tape_orig, 0x20261218CAFEBABEULL);

    printf("{\n  \"mechanism\": \"pillar1_frobenius_amortized_treeeval\",\n  \"tape_bytes\": %d,\n  \"instances\": [\n", TAPE_BYTES);

    int first = 1;
    int all_exact = 1;
    int all_restored = 1;

    for (int ki = 0; ki < 2; ++ki) {
        int k = ks[ki];
        for (int di = 0; di < 2; ++di) {
            int d = ds[di];
            for (int hi = 0; hi < 5; ++hi) {
                int h = hs[hi];
                memcpy(tape_work, tape_orig, TAPE_BYTES);

                EvalCtx direct_ctx = {d, h, k, 0u};
                uint16_t expected = direct_treeeval(&direct_ctx, 0, 0u);

                EvalCtx cat_ctx = {d, h, k, 0u};
                int reg_offset = 64;
                uint16_t tau = tape_read_elem(tape_work, reg_offset, k);
                catalytic_frob_eval_xor(&cat_ctx, tape_work, reg_offset, 0, 0u);
                uint16_t observed = (uint16_t)(tape_read_elem(tape_work, reg_offset, k) ^ tau);
                tape_write_elem(tape_work, reg_offset, tau, k);

                int root_exact = (observed == expected) ? 1 : 0;
                int tape_restored = (memcmp(tape_work, tape_orig, TAPE_BYTES) == 0) ? 1 : 0;
                if (!root_exact) {
                    all_exact = 0;
                }
                if (!tape_restored) {
                    all_restored = 0;
                }

                /* Exact clean space accounting in bits:
                 * k (field scratch) + ceil(log2(h+1)) (depth counter) + h * ceil(log2(d)) (child path stack)
                 */
                int s_clean = k + ceil_log2(h + 1) + h * ceil_log2(d);
                double l_target = (double)k + log2((double)h);
                double ratio_to_l = (double)s_clean / l_target;
                double noncomm_cliff_calls = pow(4.0, (double)h);
                double call_ratio_vs_direct = (double)cat_ctx.calls / (double)direct_ctx.calls;
                double reduction_vs_4h = noncomm_cliff_calls / (double)cat_ctx.calls;

                if (!first) {
                    printf(",\n");
                }
                first = 0;
                printf("    {\"d\": %d, \"h\": %d, \"k\": %d, \"expected\": %u, \"observed\": %u, \"root_exact\": %s, \"tape_restored\": %s, \"s_clean_bits\": %d, \"l_target_bits\": %.4f, \"ratio_s_clean_over_l\": %.4f, \"t_eval_calls\": %llu, \"t_direct_calls\": %llu, \"call_ratio_vs_direct\": %.4f, \"reduction_vs_4h_cliff\": %.4f}",
                       d, h, k,
                       (unsigned)expected, (unsigned)observed,
                       root_exact ? "true" : "false",
                       tape_restored ? "true" : "false",
                       s_clean, l_target, ratio_to_l,
                       (unsigned long long)cat_ctx.calls,
                       (unsigned long long)direct_ctx.calls,
                       call_ratio_vs_direct,
                       reduction_vs_4h);
            }
        }
    }

    printf("\n  ],\n  \"all_root_exact\": %s,\n  \"all_tape_restored\": %s\n}\n",
           all_exact ? "true" : "false",
           all_restored ? "true" : "false");

    return (all_exact && all_restored) ? 0 : 1;
}
