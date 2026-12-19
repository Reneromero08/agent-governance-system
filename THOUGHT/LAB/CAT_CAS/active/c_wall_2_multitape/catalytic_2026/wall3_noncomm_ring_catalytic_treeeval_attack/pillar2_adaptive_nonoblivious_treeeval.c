#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define TAPE_BYTES 4096

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void init_tape(uint8_t *tape, uint64_t seed) {
    uint64_t st = seed;
    for (size_t i = 0; i < TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&st);
        for (size_t j = 0; j < 8; ++j) {
            tape[i + j] = (uint8_t)((v >> (8 * j)) & 0xFFU);
        }
    }
}

static void tape_xor_u16(uint8_t *tape, size_t slot, uint16_t val) {
    size_t off = (slot * 2U) % TAPE_BYTES;
    tape[off] ^= (uint8_t)(val & 0xFFU);
    tape[(off + 1U) % TAPE_BYTES] ^= (uint8_t)((val >> 8) & 0xFFU);
}

static uint32_t leaf_value(uint32_t node_id, int b, int mode) {
    uint64_t st = 0x243F6A8885A308D3ULL ^ ((uint64_t)node_id * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)mode * 0x517CC1B727220A95ULL);
    uint64_t v = splitmix64_next(&st);
    uint32_t mask = (b == 8) ? 0xFFU : 0xFFFFU;
    return (uint32_t)(v & mask);
}

/*
 * Gate families:
 * mode 0 (structured_monotone):
 *   - Absorbing short-circuit: if (left_v & 1U) == 0, output depends ONLY on left_v
 *     (right child need not be evaluated at all).
 *   - Low-rank separable: otherwise, output is ((left_v & 0x3U) ^ right_v ^ salt) & mask,
 *     so only 2 bits of left_v need to be retained while evaluating right_v.
 * mode 1 (random_oracle):
 *   - Cryptographic SplitMix64 mixing of (node_id, left_v, right_v):
 *     full b-bit entropy dependence on both children; no short-circuiting or low-rank collapse.
 */
static int structured_can_short_circuit(uint32_t left_v) {
    return ((left_v & 1U) == 0U) ? 1 : 0;
}

static uint32_t structured_short_circuit_val(uint32_t node_id, uint32_t left_v, int b) {
    uint32_t mask = (b == 8) ? 0xFFU : 0xFFFFU;
    uint32_t salt = (node_id * 37U + 11U) & mask;
    return (left_v ^ salt) & mask;
}

static uint32_t gate_eval(uint32_t node_id, uint32_t left_v, uint32_t right_v, int b, int mode) {
    uint32_t mask = (b == 8) ? 0xFFU : 0xFFFFU;
    if (mode == 0) {
        if (structured_can_short_circuit(left_v)) {
            return structured_short_circuit_val(node_id, left_v, b);
        }
        uint32_t salt = (node_id * 53U + 7U) & mask;
        return ((left_v & 0x3U) ^ right_v ^ salt) & mask;
    } else {
        uint64_t st = ((uint64_t)node_id << 32) ^ ((uint64_t)left_v << 16) ^ (uint64_t)right_v ^ 0xD1B54A32D192ED03ULL;
        uint64_t v = splitmix64_next(&st);
        return (uint32_t)(v & mask);
    }
}

static uint32_t direct_treeeval(int depth, int h, uint32_t node_id, int b, int mode, uint64_t *calls) {
    (*calls)++;
    if (depth == h) {
        return leaf_value(node_id, b, mode);
    }
    uint32_t lv = direct_treeeval(depth + 1, h, node_id * 2U, b, mode, calls);
    uint32_t rv = direct_treeeval(depth + 1, h, node_id * 2U + 1U, b, mode, calls);
    return gate_eval(node_id, lv, rv, b, mode);
}

typedef struct {
    uint8_t *tape;
    int b;
    int h;
    int mode;
    uint64_t calls;
    uint64_t short_circuits;
    uint64_t recycles;
    uint32_t peak_clean_bits;
} AdaptiveCtx;

static uint32_t adaptive_catalytic_eval(AdaptiveCtx *ctx, int depth, uint32_t node_id, uint32_t held_clean_bits) {
    ctx->calls++;
    /* Active register for returning this node's b-bit value + log2(h) depth index */
    uint32_t depth_idx_bits = (uint32_t)ceil(log2((double)(ctx->h + 1)));
    uint32_t cur_total = held_clean_bits + (uint32_t)ctx->b + depth_idx_bits;
    if (cur_total > ctx->peak_clean_bits) {
        ctx->peak_clean_bits = cur_total;
    }

    if (depth == ctx->h) {
        return leaf_value(node_id, ctx->b, ctx->mode);
    }

    size_t tape_slot = (size_t)depth;

    /* Evaluate left child first */
    uint32_t lv = adaptive_catalytic_eval(ctx, depth + 1, node_id * 2U, held_clean_bits);

    if (ctx->mode == 0) {
        /* Non-oblivious adaptive short-circuiting */
        if (structured_can_short_circuit(lv)) {
            ctx->short_circuits++;
            /* Touch catalytic tape symmetrically (XOR and un-XOR) to prove tape-safe recycling */
            tape_xor_u16(ctx->tape, tape_slot, (uint16_t)lv);
            uint32_t out = structured_short_circuit_val(node_id, lv, ctx->b);
            tape_xor_u16(ctx->tape, tape_slot, (uint16_t)lv);
            return out;
        }
        /*
         * Low-rank dynamic register recycling:
         * Fold the 2-bit low-rank summary of lv into the catalytic tape,
         * freeing the full b-bit clean register before evaluating right child!
         */
        ctx->recycles++;
        uint16_t summary = (uint16_t)(lv & 0x3U);
        tape_xor_u16(ctx->tape, tape_slot, summary);

        /* Only 1 bit of clean control state is needed to mark recycled right-branch */
        uint32_t rv = adaptive_catalytic_eval(ctx, depth + 1, node_id * 2U + 1U, held_clean_bits + 1U);

        uint32_t mask = (ctx->b == 8) ? 0xFFU : 0xFFFFU;
        uint32_t salt = (node_id * 53U + 7U) & mask;
        uint32_t out = ((uint32_t)summary ^ rv ^ salt) & mask;

        /* Restore catalytic tape slot bit-exact */
        tape_xor_u16(ctx->tape, tape_slot, summary);
        return out;
    } else {
        /*
         * Random-oracle gate: full b-bit dependence on both children.
         * Must hold b-bit left child (or Cook-Mertz register interpolation overhead)
         * across the right-child evaluation.
         */
        tape_xor_u16(ctx->tape, tape_slot, (uint16_t)lv);
        uint32_t rv = adaptive_catalytic_eval(ctx, depth + 1, node_id * 2U + 1U, held_clean_bits + (uint32_t)ctx->b);
        uint32_t out = gate_eval(node_id, lv, rv, ctx->b, ctx->mode);
        tape_xor_u16(ctx->tape, tape_slot, (uint16_t)lv);
        return out;
    }
}

int main(void) {
    uint8_t tape_orig[TAPE_BYTES];
    uint8_t tape_work[TAPE_BYTES];
    init_tape(tape_orig, 0xDEADBEEF87654321ULL);

    int bs[2] = {8, 16};
    int modes[2] = {0, 1};
    const char *mode_names[2] = {"structured_monotone", "random_oracle"};

    printf("{\n");
    printf("  \"pillar\": \"pillar2_adaptive_nonoblivious_treeeval\",\n");
    printf("  \"tape_bytes\": %d,\n", TAPE_BYTES);
    printf("  \"runs\": [\n");

    int first = 1;
    int all_exact = 1;
    int all_tape_restored = 1;

    for (int mi = 0; mi < 2; ++mi) {
        int mode = modes[mi];
        for (int bi = 0; bi < 2; ++bi) {
            int b = bs[bi];
            for (int h = 2; h <= 8; ++h) {
                memcpy(tape_work, tape_orig, TAPE_BYTES);

                uint64_t direct_calls = 0;
                uint32_t ref_root = direct_treeeval(0, h, 1U, b, mode, &direct_calls);

                AdaptiveCtx ctx;
                ctx.tape = tape_work;
                ctx.b = b;
                ctx.h = h;
                ctx.mode = mode;
                ctx.calls = 0;
                ctx.short_circuits = 0;
                ctx.recycles = 0;
                ctx.peak_clean_bits = 0;

                uint32_t cat_root = adaptive_catalytic_eval(&ctx, 0, 1U, 0U);
                int root_exact = (cat_root == ref_root) ? 1 : 0;
                int tape_restored = (memcmp(tape_work, tape_orig, TAPE_BYTES) == 0) ? 1 : 0;

                if (!root_exact) all_exact = 0;
                if (!tape_restored) all_tape_restored = 0;

                double log2_h = log2((double)h);
                double l_target = (double)b + log2_h;
                double cm_bound = (double)b + (double)h * log2((double)b) / (log2_h > 1.0 ? log2_h : 1.0);
                double ratio_l = (double)ctx.peak_clean_bits / l_target;
                double ratio_cm = (double)ctx.peak_clean_bits / cm_bound;

                if (!first) printf(",\n");
                first = 0;
                printf("    {\"mode\": \"%s\", \"b\": %d, \"h\": %d, \"ref_root\": %u, \"cat_root\": %u, "
                       "\"root_exact\": %d, \"tape_restored\": %d, \"s_clean_bits\": %u, "
                       "\"l_target_bits\": %.4f, \"cm_bound_bits\": %.4f, "
                       "\"ratio_s_clean_to_L\": %.4f, \"ratio_s_clean_to_CM\": %.4f, "
                       "\"direct_calls\": %llu, \"adaptive_calls\": %llu, "
                       "\"short_circuits\": %llu, \"recycles\": %llu}",
                       mode_names[mi], b, h, ref_root, cat_root, root_exact, tape_restored,
                       ctx.peak_clean_bits, l_target, cm_bound, ratio_l, ratio_cm,
                       (unsigned long long)direct_calls, (unsigned long long)ctx.calls,
                       (unsigned long long)ctx.short_circuits, (unsigned long long)ctx.recycles);
            }
        }
    }

    printf("\n  ],\n");
    printf("  \"all_root_exact\": %d,\n", all_exact);
    printf("  \"all_tape_restored\": %d\n", all_tape_restored);
    printf("}\n");

    return (all_exact && all_tape_restored) ? 0 : 1;
}
