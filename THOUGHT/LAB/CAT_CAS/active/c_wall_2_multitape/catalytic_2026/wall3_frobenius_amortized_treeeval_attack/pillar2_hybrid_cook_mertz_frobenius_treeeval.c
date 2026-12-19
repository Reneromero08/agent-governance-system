#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAPE_BYTES 4096
#define MAX_M 8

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
    uint32_t mask = (k == 8) ? 0xFFu : 0xFFFFu;
    return (uint16_t)(splitmix64_next(&st) & mask);
}

static uint16_t node_alpha(uint64_t node_id, int k) {
    uint64_t st = 0x243f6a8885a308d3ULL ^ (node_id * 0xbf58476d1ce4e5b9ULL);
    uint32_t mask = (k == 8) ? 0xFFu : 0xFFFFu;
    return (uint16_t)(splitmix64_next(&st) & mask);
}

static uint16_t node_beta(uint64_t node_id, int child_idx, int k) {
    uint64_t st = 0x13198a2e03707344ULL ^ (node_id * 0x94d049bb133111ebULL) ^ ((uint64_t)(child_idx + 1) * 0x2545f4914f6cdd1dULL);
    uint32_t mask = (k == 8) ? 0xFFu : 0xFFFFu;
    uint16_t b = (uint16_t)(splitmix64_next(&st) & mask);
    return (b == 0u) ? 1u : b;
}

static int node_frob_exp(uint64_t node_id, int child_idx, int k) {
    uint64_t st = 0xa4093822299f31d0ULL ^ (node_id * 0x369dea0f31a53f85ULL) ^ (uint64_t)child_idx;
    return (int)(splitmix64_next(&st) % (uint64_t)k);
}

/*
 * Nonlinear degree-(m-1) bivariate polynomial over F_{2^k} for Cook-Mertz nodes:
 * f_u(x, y) = alpha_u + sum_{p=1}^{m-1} c_p * x^p * y^{m-1-p} (total degree <= m-1).
 */
static uint16_t nonlinear_node_fn(uint64_t node_id, uint16_t x, uint16_t y, int m, int k) {
    uint16_t acc = node_alpha(node_id, k);
    int deg = m - 1;
    for (int p = 0; p <= deg; ++p) {
        uint16_t coeff = node_beta(node_id, p + 4, k);
        uint16_t term = gf_mul(gf_pow(x, (uint32_t)p, k), gf_pow(y, (uint32_t)(deg - p), k), k);
        acc ^= gf_mul(coeff, term, k);
    }
    return acc;
}

/* Precompute Lagrange interpolation weights lambda_i at t = 0 for points omega_i = i + 1 */
static void compute_lagrange_at_zero(int m, int k, uint16_t *omegas, uint16_t *lambdas) {
    for (int i = 0; i < m; ++i) {
        omegas[i] = (uint16_t)(i + 1);
    }
    for (int i = 0; i < m; ++i) {
        uint16_t num = 1u;
        uint16_t den = 1u;
        for (int j = 0; j < m; ++j) {
            if (j == i) {
                continue;
            }
            /* In char 2, (0 - omega_j) = omega_j and (omega_i - omega_j) = omega_i ^ omega_j */
            num = gf_mul(num, omegas[j], k);
            den = gf_mul(den, (uint16_t)(omegas[i] ^ omegas[j]), k);
        }
        lambdas[i] = gf_mul(num, gf_inv(den, k), k);
    }
}

typedef struct {
    int h;
    int k;
    int m;
    int nl_levels;
    uint16_t omegas[MAX_M];
    uint16_t lambdas[MAX_M];
    uint64_t calls;
} HybridCtx;

static uint16_t direct_hybrid_eval(HybridCtx *ctx, int depth, uint64_t node_id) {
    ctx->calls += 1u;
    if (depth == ctx->h) {
        return node_leaf_val(node_id, ctx->k);
    }
    uint64_t c0 = node_id * 2u + 1u;
    uint64_t c1 = node_id * 2u + 2u;
    uint16_t v0 = direct_hybrid_eval(ctx, depth + 1, c0);
    uint16_t v1 = direct_hybrid_eval(ctx, depth + 1, c1);

    if (depth < ctx->nl_levels && ctx->m > 1) {
        return nonlinear_node_fn(node_id, v0, v1, ctx->m, ctx->k);
    }
    uint16_t acc = node_alpha(node_id, ctx->k);
    acc ^= gf_mul(node_beta(node_id, 0, ctx->k), gf_frob(v0, node_frob_exp(node_id, 0, ctx->k), ctx->k), ctx->k);
    acc ^= gf_mul(node_beta(node_id, 1, ctx->k), gf_frob(v1, node_frob_exp(node_id, 1, ctx->k), ctx->k), ctx->k);
    return acc;
}

/*
 * Hybrid Cook-Mertz / Frobenius catalytic TreeEval:
 * - For depth < nl_levels (m > 1): degree-m Cook-Mertz Lagrange interpolation over F_{2^k}
 *   using 2 child catalytic registers at depth-indexed tape offsets.
 * - For depth >= nl_levels (or m == 1): Frobenius-batched single-pass uncomputation
 *   reusing reg_offset in place.
 */
static void catalytic_hybrid_eval_xor(HybridCtx *ctx, uint8_t *tape, int reg_offset, int depth, uint64_t node_id) {
    ctx->calls += 1u;
    if (depth == ctx->h) {
        uint16_t cur = tape_read_elem(tape, reg_offset, ctx->k);
        cur ^= node_leaf_val(node_id, ctx->k);
        tape_write_elem(tape, reg_offset, cur, ctx->k);
        return;
    }

    if (depth < ctx->nl_levels && ctx->m > 1) {
        int stride = (ctx->k == 8) ? 1 : 2;
        int r0_off = 128 + depth * 2 * stride;
        int r1_off = r0_off + stride;
        uint64_t c0 = node_id * 2u + 1u;
        uint64_t c1 = node_id * 2u + 2u;

        for (int i = 0; i < ctx->m; ++i) {
            uint16_t w = ctx->omegas[i];
            uint16_t w_inv = gf_inv(w, ctx->k);

            /* Scale catalytic child registers by w: R_j <- w * tau_j */
            tape_write_elem(tape, r0_off, gf_mul(w, tape_read_elem(tape, r0_off, ctx->k), ctx->k), ctx->k);
            tape_write_elem(tape, r1_off, gf_mul(w, tape_read_elem(tape, r1_off, ctx->k), ctx->k), ctx->k);

            /* Evaluate children into R0, R1: R_j <- v(c_j) XOR w * tau_j */
            catalytic_hybrid_eval_xor(ctx, tape, r0_off, depth + 1, c0);
            catalytic_hybrid_eval_xor(ctx, tape, r1_off, depth + 1, c1);

            /* Accumulate lambda_i * f_u(R0, R1) into R_out */
            uint16_t x0 = tape_read_elem(tape, r0_off, ctx->k);
            uint16_t x1 = tape_read_elem(tape, r1_off, ctx->k);
            uint16_t fv = nonlinear_node_fn(node_id, x0, x1, ctx->m, ctx->k);
            uint16_t out_cur = tape_read_elem(tape, reg_offset, ctx->k);
            out_cur ^= gf_mul(ctx->lambdas[i], fv, ctx->k);
            tape_write_elem(tape, reg_offset, out_cur, ctx->k);

            /* Uncompute children from R0, R1: R_j <- w * tau_j */
            catalytic_hybrid_eval_xor(ctx, tape, r0_off, depth + 1, c0);
            catalytic_hybrid_eval_xor(ctx, tape, r1_off, depth + 1, c1);

            /* Restore R_j <- tau_j */
            tape_write_elem(tape, r0_off, gf_mul(w_inv, tape_read_elem(tape, r0_off, ctx->k), ctx->k), ctx->k);
            tape_write_elem(tape, r1_off, gf_mul(w_inv, tape_read_elem(tape, r1_off, ctx->k), ctx->k), ctx->k);
        }
        return;
    }

    /* Frobenius-batched single-pass uncomputation */
    uint16_t cur = tape_read_elem(tape, reg_offset, ctx->k);
    cur ^= node_alpha(node_id, ctx->k);
    tape_write_elem(tape, reg_offset, cur, ctx->k);

    for (int j = 0; j < 2; ++j) {
        uint64_t child_id = node_id * 2u + (uint64_t)j + 1u;
        uint16_t beta = node_beta(node_id, j, ctx->k);
        uint16_t beta_inv = gf_inv(beta, ctx->k);
        int r = node_frob_exp(node_id, j, ctx->k);

        uint16_t r_val = tape_read_elem(tape, reg_offset, ctx->k);
        r_val = gf_frob_inv(gf_mul(beta_inv, r_val, ctx->k), r, ctx->k);
        tape_write_elem(tape, reg_offset, r_val, ctx->k);

        catalytic_hybrid_eval_xor(ctx, tape, reg_offset, depth + 1, child_id);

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
    int bs[2] = {8, 16};
    int ms[4] = {1, 2, 4, 8}; /* m=1: pure Frobenius; m=2,4,8: hybrid Cook-Mertz */

    uint8_t tape_orig[TAPE_BYTES];
    uint8_t tape_work[TAPE_BYTES];
    init_catalytic_tape(tape_orig, 0x20261218DEADBEEFULL);

    printf("{\n  \"mechanism\": \"pillar2_hybrid_cook_mertz_frobenius_treeeval\",\n  \"d\": 2,\n  \"tape_bytes\": %d,\n  \"frontier\": [\n", TAPE_BYTES);

    int first = 1;
    int all_exact = 1;
    int all_restored = 1;

    for (int bi = 0; bi < 2; ++bi) {
        int b = bs[bi];
        for (int h = 2; h <= 8; ++h) {
            for (int mi = 0; mi < 4; ++mi) {
                int m = ms[mi];
                int nl_levels = (m == 1) ? 0 : ((h < 2) ? h : 2);
                memcpy(tape_work, tape_orig, TAPE_BYTES);

                HybridCtx dctx;
                dctx.h = h;
                dctx.k = b;
                dctx.m = m;
                dctx.nl_levels = nl_levels;
                dctx.calls = 0u;
                if (m > 1) {
                    compute_lagrange_at_zero(m, b, dctx.omegas, dctx.lambdas);
                }
                uint16_t expected = direct_hybrid_eval(&dctx, 0, 0u);

                HybridCtx cctx = dctx;
                cctx.calls = 0u;
                int reg_offset = 64;
                uint16_t tau = tape_read_elem(tape_work, reg_offset, b);
                catalytic_hybrid_eval_xor(&cctx, tape_work, reg_offset, 0, 0u);
                uint16_t observed = (uint16_t)(tape_read_elem(tape_work, reg_offset, b) ^ tau);
                tape_write_elem(tape_work, reg_offset, tau, b);

                int root_exact = (observed == expected) ? 1 : 0;
                int tape_restored = (memcmp(tape_work, tape_orig, TAPE_BYTES) == 0) ? 1 : 0;
                if (!root_exact) {
                    all_exact = 0;
                }
                if (!tape_restored) {
                    all_restored = 0;
                }

                /* Clean space accounting in bits */
                int s_clean = (m == 1)
                    ? (b + ceil_log2(h + 1) + h)
                    : (2 * b + ceil_log2(h + 1) + h + nl_levels * ceil_log2(m));
                double eff_branching = pow((double)cctx.calls, 1.0 / (double)h);

                if (!first) {
                    printf(",\n");
                }
                first = 0;
                printf("    {\"b\": %d, \"h\": %d, \"m\": %d, \"mode\": \"%s\", \"nl_levels\": %d, \"expected\": %u, \"observed\": %u, \"root_exact\": %s, \"tape_restored\": %s, \"s_clean_bits\": %d, \"t_eval_calls\": %llu, \"t_direct_calls\": %llu, \"effective_branching_c\": %.4f}",
                       b, h, m,
                       (m == 1) ? "frobenius_pure" : "hybrid_cook_mertz_frobenius",
                       nl_levels,
                       (unsigned)expected, (unsigned)observed,
                       root_exact ? "true" : "false",
                       tape_restored ? "true" : "false",
                       s_clean,
                       (unsigned long long)cctx.calls,
                       (unsigned long long)dctx.calls,
                       eff_branching);
            }
        }
    }

    printf("\n  ],\n  \"all_root_exact\": %s,\n  \"all_tape_restored\": %s\n}\n",
           all_exact ? "true" : "false",
           all_restored ? "true" : "false");

    return (all_exact && all_restored) ? 0 : 1;
}
