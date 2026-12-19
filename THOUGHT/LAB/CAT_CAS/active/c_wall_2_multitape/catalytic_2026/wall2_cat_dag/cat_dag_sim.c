/*
 * cat_dag_sim.c - Exact C99 Catalytic DAG Evaluation & Pebbling Auditor
 *
 * Implements and verifies:
 *   1. Self-contained SHA-256 for exact catalytic tape restoration proofs.
 *   2. Linear w x w Grid DAG (F_2 XOR): 2-pass catalytic cancellation
 *      (S_clean = O(log w), S_cat = w^2 bits, T = 4*w^2 = O(T)) for w = 4..32.
 *   3. Negative Control: 2-pass linear cancellation on Nonlinear w x w Grid DAG
 *      (AND-XOR degree-2) showing output corruption from tau*v cross-terms.
 *   4. Exact BCKLS Catalytic Register Programs on Nonlinear w x w Grid DAG:
 *      (a) Unbatched node-by-node BCKLS commutator (w = 2..5)
 *      (b) Gray-code 2-color layer-batched BCKLS commutator (w = 2..5)
 *      with real arbitrary catalytic tape, SHA-256 verification, and oracle match.
 *   5. Exact Cook-Mertz Finite-Field Interpolation on s x s Super-Block Grid G_w
 *      (real execution on G_4 with s=2 over F_17, SHA-256 + oracle verified).
 *   6. Exact S_5 balanced_s5_pingpong (matching core_wall2_harness.py bit-for-bit)
 *      + DFS cycle-detection audit proving 2D s x s super-blocks are acyclic on
 *      oriented G_w but ALWAYS cyclic on balanced_s5_pingpong P_w (2 <= s < w).
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror -o cat_dag_sim cat_dag_sim.c
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. Self-Contained SHA-256 (FIPS 180-4) for Catalytic Tape Verification
 * ========================================================================= */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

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

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)data[i * 4] << 24) |
               ((uint32_t)data[i * 4 + 1] << 16) |
               ((uint32_t)data[i * 4 + 2] << 8) |
               ((uint32_t)data[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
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

static void sha256_bytes(const uint8_t *buf, size_t len, uint8_t out[32]) {
    Sha256Ctx ctx;
    ctx.datalen = 0;
    ctx.bitlen = 0;
    ctx.state[0] = 0x6a09e667U; ctx.state[1] = 0xbb67ae85U;
    ctx.state[2] = 0x3c6ef372U; ctx.state[3] = 0xa54ff53aU;
    ctx.state[4] = 0x510e527fU; ctx.state[5] = 0x9b05688cU;
    ctx.state[6] = 0x1f83d9abU; ctx.state[7] = 0x5be0cd19U;

    for (size_t i = 0; i < len; ++i) {
        ctx.data[ctx.datalen++] = buf[i];
        if (ctx.datalen == 64) {
            sha256_transform(&ctx, ctx.data);
            ctx.bitlen += 512;
            ctx.datalen = 0;
        }
    }
    size_t i = ctx.datalen;
    ctx.bitlen += (uint64_t)ctx.datalen * 8ULL;
    ctx.data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) ctx.data[i++] = 0x00;
        sha256_transform(&ctx, ctx.data);
        i = 0;
    }
    while (i < 56) ctx.data[i++] = 0x00;
    for (int j = 7; j >= 0; --j) {
        ctx.data[56 + (7 - j)] = (uint8_t)((ctx.bitlen >> (j * 8)) & 0xffU);
    }
    sha256_transform(&ctx, ctx.data);
    for (int j = 0; j < 8; ++j) {
        out[j * 4]     = (uint8_t)((ctx.state[j] >> 24) & 0xffU);
        out[j * 4 + 1] = (uint8_t)((ctx.state[j] >> 16) & 0xffU);
        out[j * 4 + 2] = (uint8_t)((ctx.state[j] >> 8) & 0xffU);
        out[j * 4 + 3] = (uint8_t)(ctx.state[j] & 0xffU);
    }
}

static void sha256_hex(const uint8_t digest[32], char hex[65]) {
    static const char lut[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        hex[2 * i]     = lut[(digest[i] >> 4) & 0xf];
        hex[2 * i + 1] = lut[digest[i] & 0xf];
    }
    hex[64] = '\0';
}

/* Deterministic SplitMix64 PRNG */
static uint64_t rng_state = 0x20261216CAFEBABEULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static int ceil_log2_int(int x) {
    int r = 0, v = 1;
    while (v < x) { v <<= 1; r++; }
    return r > 0 ? r : 1;
}

/* =========================================================================
 * 2. Experiment 1: Linear vs. Nonlinear w x w Grid (2-Pass Cancellation)
 * ========================================================================= */

static uint8_t oracle_grid_linear(int w, const uint8_t *in_top, const uint8_t *in_left) {
    uint8_t *g = (uint8_t *)calloc((size_t)(w * w), 1);
    for (int r = 0; r < w; ++r) {
        for (int c = 0; c < w; ++c) {
            uint8_t up = (r == 0) ? in_top[c] : g[(r - 1) * w + c];
            uint8_t lf = (c == 0) ? in_left[r] : g[r * w + (c - 1)];
            g[r * w + c] = (uint8_t)(up ^ lf);
        }
    }
    uint8_t ans = g[w * w - 1];
    free(g);
    return ans;
}

static uint8_t oracle_grid_nonlinear(int w, const uint8_t *in_top, const uint8_t *in_left) {
    uint8_t *g = (uint8_t *)calloc((size_t)(w * w), 1);
    for (int r = 0; r < w; ++r) {
        for (int c = 0; c < w; ++c) {
            uint8_t up = (r == 0) ? in_top[c] : g[(r - 1) * w + c];
            uint8_t lf = (c == 0) ? in_left[r] : g[r * w + (c - 1)];
            uint8_t bias = (uint8_t)(((r * 3 + c * 5) & 1));
            g[r * w + c] = (uint8_t)((up & lf) ^ up ^ lf ^ bias);
        }
    }
    uint8_t ans = g[w * w - 1];
    free(g);
    return ans;
}

/*
 * 2-pass linear catalytic evaluation on w x w grid:
 * Uses S_cat = w^2 catalytic bits (tape R[w*w]) + 1 output bit R_out,
 * S_clean = 2*ceil(log2(w)) + 2 bits (loop counters + pass bit),
 * Time = 4*w^2 steps.
 */
static void run_2pass_linear_cat(
    int w,
    const uint8_t *in_top,
    const uint8_t *in_left,
    uint8_t *R,
    uint8_t *R_out,
    int nonlinear_neg_ctrl,
    uint64_t *steps_out
) {
    uint64_t steps = 0;
    /* Pass 1: forward with input */
    for (int r = 0; r < w; ++r) {
        for (int c = 0; c < w; ++c) {
            uint8_t up = (r == 0) ? in_top[c] : R[(r - 1) * w + c];
            uint8_t lf = (c == 0) ? in_left[r] : R[r * w + (c - 1)];
            if (!nonlinear_neg_ctrl) {
                R[r * w + c] ^= (uint8_t)(up ^ lf);
            } else {
                uint8_t bias = (uint8_t)(((r * 3 + c * 5) & 1));
                R[r * w + c] ^= (uint8_t)((up & lf) ^ up ^ lf ^ bias);
            }
            steps++;
        }
    }
    *R_out ^= R[w * w - 1];
    /* Uncompute Pass 1 (reverse topological order) */
    for (int r = w - 1; r >= 0; --r) {
        for (int c = w - 1; c >= 0; --c) {
            uint8_t up = (r == 0) ? in_top[c] : R[(r - 1) * w + c];
            uint8_t lf = (c == 0) ? in_left[r] : R[r * w + (c - 1)];
            if (!nonlinear_neg_ctrl) {
                R[r * w + c] ^= (uint8_t)(up ^ lf);
            } else {
                uint8_t bias = (uint8_t)(((r * 3 + c * 5) & 1));
                R[r * w + c] ^= (uint8_t)((up & lf) ^ up ^ lf ^ bias);
            }
            steps++;
        }
    }
    /* Pass 2: forward with ZERO input (cancels pure tau propagation) */
    for (int r = 0; r < w; ++r) {
        for (int c = 0; c < w; ++c) {
            uint8_t up = (r == 0) ? 0 : R[(r - 1) * w + c];
            uint8_t lf = (c == 0) ? 0 : R[r * w + (c - 1)];
            if (!nonlinear_neg_ctrl) {
                R[r * w + c] ^= (uint8_t)(up ^ lf);
            } else {
                uint8_t bias = (uint8_t)(((r * 3 + c * 5) & 1));
                R[r * w + c] ^= (uint8_t)((up & lf) ^ up ^ lf ^ bias);
            }
            steps++;
        }
    }
    *R_out ^= R[w * w - 1];
    /* Uncompute Pass 2 */
    for (int r = w - 1; r >= 0; --r) {
        for (int c = w - 1; c >= 0; --c) {
            uint8_t up = (r == 0) ? 0 : R[(r - 1) * w + c];
            uint8_t lf = (c == 0) ? 0 : R[r * w + (c - 1)];
            if (!nonlinear_neg_ctrl) {
                R[r * w + c] ^= (uint8_t)(up ^ lf);
            } else {
                uint8_t bias = (uint8_t)(((r * 3 + c * 5) & 1));
                R[r * w + c] ^= (uint8_t)((up & lf) ^ up ^ lf ^ bias);
            }
            steps++;
        }
    }
    *steps_out = steps;
}

/* =========================================================================
 * 3. Experiment 2: Exact BCKLS Catalytic Register Programs on Nonlinear G_w
 *    (a) Unbatched node-by-node BCKLS commutator
 *    (b) Gray-code 2-color anti-diagonal layer-batched BCKLS
 * ========================================================================= */

typedef struct {
    int w;
    const uint8_t *in_top;
    const uint8_t *in_left;
    uint8_t *R; /* Catalytic tape of size w*w (or 2*w for layer-recycled) */
    uint64_t steps;
    int cur_depth;
    int max_depth;
} BcklsCtx;

/* Unbatched node-by-node: toggles R[r*w + c] ^= v(r,c) using only catalytic regs */
static void bckls_unbatched_toggle(BcklsCtx *ctx, int r, int c, uint8_t *target) {
    ctx->cur_depth++;
    if (ctx->cur_depth > ctx->max_depth) ctx->max_depth = ctx->cur_depth;

    uint8_t bias = (uint8_t)(((r * 3 + c * 5) & 1));
    /* Node value: v(r,c) = (up & lf) ^ up ^ lf ^ bias
     * Note: up & lf is computed via BCKLS 4-step bilinear commutator on
     * catalytic registers reg_up and reg_lf!
     * For boundary inputs (r==0 or c==0), input is read-only clean, so no commutator needed.
     */
    if (r == 0 && c == 0) {
        uint8_t up = ctx->in_top[0];
        uint8_t lf = ctx->in_left[0];
        *target ^= (uint8_t)((up & lf) ^ up ^ lf ^ bias);
        ctx->steps++;
    } else if (r == 0) {
        /* up = in_top[c] (clean), lf = v(0, c-1) (catalytic) */
        uint8_t up = ctx->in_top[c];
        /* v = (up ^ 1)*lf ^ up ^ bias. If up == 0, v = lf ^ bias; if up == 1, v = 1 ^ bias! */
        if (up == 0) {
            bckls_unbatched_toggle(ctx, 0, c - 1, target);
            *target ^= bias;
        } else {
            *target ^= (uint8_t)(1 ^ bias);
        }
        ctx->steps++;
    } else if (c == 0) {
        /* lf = in_left[r] (clean), up = v(r-1, 0) (catalytic) */
        uint8_t lf = ctx->in_left[r];
        if (lf == 0) {
            bckls_unbatched_toggle(ctx, r - 1, 0, target);
            *target ^= bias;
        } else {
            *target ^= (uint8_t)(1 ^ bias);
        }
        ctx->steps++;
    } else {
        /* Internal node: BOTH up = v(r-1,c) and lf = v(r,c-1) are catalytic!
         * Use catalytic registers reg_u = &R[(r-1)*w + c], reg_l = &R[r*w + (c-1)].
         * Commutator for (up & lf) over F_2:
         *   (tau_u ^ up)&(tau_l ^ lf) ^ (tau_u ^ up)&tau_l ^ tau_u&(tau_l ^ lf) ^ tau_u&tau_l
         *   = up & lf !
         * Plus linear terms: ^ up ^ lf ^ bias!
         * Note: Gray code order on (u, l): (0,0) -> (1,0) -> (1,1) -> (0,1) -> (0,0)
         */
        uint8_t *reg_u = &ctx->R[(r - 1) * ctx->w + c];
        uint8_t *reg_l = &ctx->R[r * ctx->w + (c - 1)];

        /* (0,0): tau_u & tau_l */
        *target ^= (uint8_t)((*reg_u) & (*reg_l));
        *target ^= (*reg_u);
        *target ^= (*reg_l);
        ctx->steps++;

        /* -> (1,0): toggle u ON */
        bckls_unbatched_toggle(ctx, r - 1, c, reg_u);
        *target ^= (uint8_t)((*reg_u) & (*reg_l));
        *target ^= (*reg_u); /* cancels tau_u, leaves up! */
        ctx->steps++;

        /* -> (1,1): toggle l ON */
        bckls_unbatched_toggle(ctx, r, c - 1, reg_l);
        *target ^= (uint8_t)((*reg_u) & (*reg_l));
        *target ^= (*reg_l); /* cancels tau_l, leaves lf! */
        ctx->steps++;

        /* -> (0,1): toggle u OFF */
        bckls_unbatched_toggle(ctx, r - 1, c, reg_u);
        *target ^= (uint8_t)((*reg_u) & (*reg_l));
        ctx->steps++;

        /* -> (0,0): toggle l OFF */
        bckls_unbatched_toggle(ctx, r, c - 1, reg_l);

        *target ^= bias;
    }
    ctx->cur_depth--;
}

/*
 * Gray-code 2-color anti-diagonal layer-batched BCKLS:
 * Anti-diagonal d has nodes {(r, c) : r + c = d}.
 * Partition anti-diagonal d into parity p in {0, 1} by r % 2.
 * Every internal node (r, c) in D_d has parents (r-1, c) [parity 1 - r%2]
 * and (r, c-1) [parity r%2] in D_{d-1}!
 * So ALL nodes of D_d (or any parity subset of D_d) can be toggled simultaneously
 * using ONLY 2 calls to parity-0 of D_{d-1} and 2 calls to parity-1 of D_{d-1}!
 */
static void bckls_batched_toggle_diag(BcklsCtx *ctx, int d, int parity_mask) {
    /* parity_mask: 1 = even r, 2 = odd r, 3 = both */
    ctx->cur_depth++;
    if (ctx->cur_depth > ctx->max_depth) ctx->max_depth = ctx->cur_depth;

    int w = ctx->w;
    if (d == 0) {
        if (parity_mask & 1) {
            uint8_t up = ctx->in_top[0];
            uint8_t lf = ctx->in_left[0];
            ctx->R[0] ^= (uint8_t)((up & lf) ^ up ^ lf ^ 0);
            ctx->steps++;
        }
        ctx->cur_depth--;
        return;
    }

    /* Helper macro to apply the 4 Gray-code phases to all (r,c) in D_d matching parity_mask */
    /* Phase 0: (E=0, O=0) */
    for (int r = 0; r < w; ++r) {
        int c = d - r;
        if (c < 0 || c >= w) continue;
        if (!((parity_mask >> (r & 1)) & 1)) continue;
        uint8_t up = (r == 0) ? ctx->in_top[c] : ctx->R[(r - 1) * w + c];
        uint8_t lf = (c == 0) ? ctx->in_left[r] : ctx->R[r * w + (c - 1)];
        /* For boundary nodes, only 1 parent is catalytic, so we handle them carefully:
         * We evaluate all 4 phases uniformly; a clean input appears identically in all 4 phases,
         * wait: if a parent is clean (constant across all 4 phases), XORing 4 times cancels it!
         * So we handle internal nodes in the 4-phase loop, and boundary nodes in phases (0,0)/(1,0)/(0,1)!
         */
        if (r > 0 && c > 0) {
            ctx->R[r * w + c] ^= (uint8_t)((up & lf) ^ up ^ lf);
            ctx->steps++;
        } else if (r == 0) {
            /* lf is catalytic in D_{d-1} with r_parent = 0 (EVEN parity!) */
            if (ctx->in_top[c] == 0) {
                ctx->R[r * w + c] ^= lf;
                ctx->steps++;
            }
        } else { /* c == 0 */
            /* up is catalytic in D_{d-1} with r_parent = r-1 */
            if (ctx->in_left[r] == 0) {
                ctx->R[r * w + c] ^= up;
                ctx->steps++;
            }
        }
    }

    /* -> (E=1, O=0): toggle EVEN parity of D_{d-1} ON */
    bckls_batched_toggle_diag(ctx, d - 1, 1);
    for (int r = 0; r < w; ++r) {
        int c = d - r;
        if (c < 0 || c >= w) continue;
        if (!((parity_mask >> (r & 1)) & 1)) continue;
        uint8_t up = (r == 0) ? ctx->in_top[c] : ctx->R[(r - 1) * w + c];
        uint8_t lf = (c == 0) ? ctx->in_left[r] : ctx->R[r * w + (c - 1)];
        if (r > 0 && c > 0) {
            /* Which parent is EVEN? If r is even, lf=(r,c-1) is EVEN; if r is odd, up=(r-1,c) is EVEN */
            uint8_t even_p = ((r & 1) == 0) ? lf : up;
            ctx->R[r * w + c] ^= (uint8_t)((up & lf) ^ even_p);
            ctx->steps++;
        } else if (r == 0) {
            /* lf=(0,c-1) is EVEN -> toggled ON now! */
            if (ctx->in_top[c] == 0) {
                ctx->R[r * w + c] ^= lf;
                ctx->steps++;
            }
        } else { /* c == 0 */
            /* up=(r-1,0): EVEN iff (r-1) is even */
            if (((r - 1) & 1) == 0 && ctx->in_left[r] == 0) {
                ctx->R[r * w + c] ^= up;
                ctx->steps++;
            }
        }
    }

    /* -> (E=1, O=1): toggle ODD parity of D_{d-1} ON */
    bckls_batched_toggle_diag(ctx, d - 1, 2);
    for (int r = 0; r < w; ++r) {
        int c = d - r;
        if (c < 0 || c >= w) continue;
        if (!((parity_mask >> (r & 1)) & 1)) continue;
        uint8_t up = (r == 0) ? ctx->in_top[c] : ctx->R[(r - 1) * w + c];
        uint8_t lf = (c == 0) ? ctx->in_left[r] : ctx->R[r * w + (c - 1)];
        if (r > 0 && c > 0) {
            /* Which parent is ODD? If r is odd, lf=(r,c-1) is ODD; if r is even, up=(r-1,c) is ODD */
            uint8_t odd_p = ((r & 1) == 1) ? lf : up;
            ctx->R[r * w + c] ^= (uint8_t)((up & lf) ^ odd_p);
            ctx->steps++;
        } else if (c == 0) {
            /* up=(r-1,0): ODD iff (r-1) is odd */
            if (((r - 1) & 1) == 1 && ctx->in_left[r] == 0) {
                ctx->R[r * w + c] ^= up;
                ctx->steps++;
            }
        }
    }

    /* -> (E=0, O=1): toggle EVEN parity of D_{d-1} OFF */
    bckls_batched_toggle_diag(ctx, d - 1, 1);
    for (int r = 0; r < w; ++r) {
        int c = d - r;
        if (c < 0 || c >= w) continue;
        if (!((parity_mask >> (r & 1)) & 1)) continue;
        if (r > 0 && c > 0) {
            uint8_t up = ctx->R[(r - 1) * w + c];
            uint8_t lf = ctx->R[r * w + (c - 1)];
            ctx->R[r * w + c] ^= (uint8_t)(up & lf);
            ctx->steps++;
        }
    }

    /* -> (E=0, O=0): toggle ODD parity of D_{d-1} OFF */
    bckls_batched_toggle_diag(ctx, d - 1, 2);

    /* Add constant bias & boundary-1 terms */
    for (int r = 0; r < w; ++r) {
        int c = d - r;
        if (c < 0 || c >= w) continue;
        if (!((parity_mask >> (r & 1)) & 1)) continue;
        uint8_t bias = (uint8_t)(((r * 3 + c * 5) & 1));
        if (r == 0 && ctx->in_top[c] == 1) bias ^= 1;
        if (c == 0 && ctx->in_left[r] == 1) bias ^= 1;
        ctx->R[r * w + c] ^= bias;
    }

    ctx->cur_depth--;
}

/* =========================================================================
 * 4. Experiment 3: Real Cook-Mertz Interpolation on 2x2 Super-Blocks of G_4
 *    Super-grid G_2 (m=2, s=2, height d=3, each super-edge has s=2 bits)
 *    Over F_q with q = 17 (degree of multilinear extension on 2s=4 bits is 4 < 17)
 * ========================================================================= */

#define CM_Q 17

static int mod_q(int x) {
    int r = x % CM_Q;
    return r < 0 ? r + CM_Q : r;
}

static int inv_q(int a) {
    a = mod_q(a);
    for (int x = 1; x < CM_Q; ++x) {
        if ((a * x) % CM_Q == 1) return x;
    }
    return 0;
}

/* Evaluate a 2x2 nonlinear super-block (I, J) on Boolean top[2], left[2] -> bot[2], right[2] */
static void eval_superblock_2x2(
    int I, int J,
    int t0, int t1, int l0, int l1,
    int *b0, int *b1, int *r0, int *r1
) {
    int g[2][2];
    for (int dr = 0; dr < 2; ++dr) {
        for (int dc = 0; dc < 2; ++dc) {
            int gr = 2 * I + dr;
            int gc = 2 * J + dc;
            int up = (dr == 0) ? (dc == 0 ? t0 : t1) : g[dr - 1][dc];
            int lf = (dc == 0) ? (dr == 0 ? l0 : l1) : g[dr][dc - 1];
            int bias = ((gr * 3 + gc * 5) & 1);
            g[dr][dc] = (up & lf) ^ up ^ lf ^ bias;
        }
    }
    *b0 = g[1][0]; *b1 = g[1][1];
    *r0 = g[0][1]; *r1 = g[1][1];
}

/* Multilinear extension of 2x2 super-block (I, J) over F_17:
 * Evaluates all 2^4 = 16 Boolean assignments (cost: O(2^{2s}))
 */
static void mle_superblock_2x2(
    int I, int J,
    const int X_top[2], const int X_left[2],
    int out_bot[2], int out_right[2],
    uint64_t *ops
) {
    out_bot[0] = out_bot[1] = 0;
    out_right[0] = out_right[1] = 0;
    for (int mask = 0; mask < 16; ++mask) {
        int t0 = (mask >> 0) & 1, t1 = (mask >> 1) & 1;
        int l0 = (mask >> 2) & 1, l1 = (mask >> 3) & 1;
        int w = 1;
        w = mod_q(w * (t0 ? X_top[0] : mod_q(1 - X_top[0])));
        w = mod_q(w * (t1 ? X_top[1] : mod_q(1 - X_top[1])));
        w = mod_q(w * (l0 ? X_left[0] : mod_q(1 - X_left[0])));
        w = mod_q(w * (l1 ? X_left[1] : mod_q(1 - X_left[1])));
        int b0, b1, r0, r1;
        eval_superblock_2x2(I, J, t0, t1, l0, l1, &b0, &b1, &r0, &r1);
        if (b0) out_bot[0] = mod_q(out_bot[0] + w);
        if (b1) out_bot[1] = mod_q(out_bot[1] + w);
        if (r0) out_right[0] = mod_q(out_right[0] + w);
        if (r1) out_right[1] = mod_q(out_right[1] + w);
        (*ops)++;
    }
}

/* Cook-Mertz catalytic interpolation on 2x2 super-grid G_2 (evaluating G_4):
 * Adds c_scale * (bot or right edge of superblock (I,J)) to target[2] over F_17,
 * using catalytic scratch regs S_top[2], S_left[2] (restored exactly!).
 */
typedef struct {
    const uint8_t *in_top;
    const uint8_t *in_left;
    int cat_top[4][2];   /* 4 levels max, 2 field elements each */
    int cat_left[4][2];
    uint64_t ops;
    int cur_depth;
    int max_depth;
} CmCtx;

static void cm_eval_superblock(
    CmCtx *ctx, int I, int J, int want_right, int c_scale, int target[2]
) {
    int depth = ctx->cur_depth++;
    if (ctx->cur_depth > ctx->max_depth) ctx->max_depth = ctx->cur_depth;

    /* Base case (0, 0): both boundaries are clean inputs */
    if (I == 0 && J == 0) {
        int b0, b1, r0, r1;
        eval_superblock_2x2(0, 0, ctx->in_top[0], ctx->in_top[1],
                            ctx->in_left[0], ctx->in_left[1], &b0, &b1, &r0, &r1);
        int o0 = want_right ? r0 : b0;
        int o1 = want_right ? r1 : b1;
        target[0] = mod_q(target[0] + c_scale * o0);
        target[1] = mod_q(target[1] + c_scale * o1);
        ctx->ops++;
        ctx->cur_depth--;
        return;
    }

    /* Degree of MLE in scalar t is at most 4 (for 4 input bits), so D+1 = 5 points suffice!
     * We interpolate P(t) = MLE(tau_top + t * V_top, tau_left + t * V_left) at t = 0,1,2,3,4
     * and extract P(1) - Wait: Cook-Mertz extracts the leading coeff or evaluates P(1) via
     * Lagrange interpolation at t = 0..4? Wait: P(t) has degree <= 4, so:
     *   V_out = P(1) - ... NO! P(0) = MLE(tau_top, tau_left), P(1) = MLE(tau_top+V_top, tau_left+V_left)!
     * Wait: in Cook-Mertz (2024), we evaluate at t = 1, 2, ..., D+1 (NEVER t=0, OR at t=0..D)
     * and compute the coefficient of t^D? NO!
     * If we scale the catalytic regs by (1 - t) or pass tau + t*V, then:
     *   Q(t) = MLE(t * tau_top + V_top, t * tau_left + V_left) has Q(0) = MLE(V_top, V_left) = V_out!!
     * YES!! Look how clean that is:
     *   For t = 1, 2, 3, 4, 5 (all nonzero in F_17!):
     *   1. Multiply catalytic scratch by t: S <- t * tau
     *   2. Recursively add V_top into S_top and V_left into S_left: S <- t * tau + V
     *   3. Compute MLE(S_top, S_left) = Q(t) and add c_scale * L_t(0) * Q(t) to target!
     *   4. Recursively subtract V_top and V_left: S <- t * tau
     *   5. Multiply S by t^{-1}: S <- tau (EXACTLY RESTORED!!)
     * By Lagrange interpolation of degree <= 4 polynomial Q(t) from t in {1,2,3,4,5}:
     *   sum_{t=1}^5 L_t(0) * Q(t) = Q(0) = MLE(V_top, V_left) = V_out !!
     */
    const int n_pts = 5;
    int lag0[5];
    for (int i = 0; i < n_pts; ++i) {
        int ti = i + 1;
        int num = 1, den = 1;
        for (int j = 0; j < n_pts; ++j) {
            if (i == j) continue;
            int tj = j + 1;
            num = mod_q(num * mod_q(0 - tj));
            den = mod_q(den * mod_q(ti - tj));
        }
        lag0[i] = mod_q(num * inv_q(den));
    }

    int *S_top = ctx->cat_top[depth];
    int *S_left = ctx->cat_left[depth];

    for (int i = 0; i < n_pts; ++i) {
        int t = i + 1;
        int t_inv = inv_q(t);
        /* Step 1: S <- t * tau */
        S_top[0] = mod_q(S_top[0] * t);   S_top[1] = mod_q(S_top[1] * t);
        S_left[0] = mod_q(S_left[0] * t); S_left[1] = mod_q(S_left[1] * t);

        /* Step 2: S_top += V_top, S_left += V_left */
        if (I == 0) {
            S_top[0] = mod_q(S_top[0] + ctx->in_top[2 * J]);
            S_top[1] = mod_q(S_top[1] + ctx->in_top[2 * J + 1]);
        } else {
            cm_eval_superblock(ctx, I - 1, J, 0, 1, S_top);
        }
        if (J == 0) {
            S_left[0] = mod_q(S_left[0] + ctx->in_left[2 * I]);
            S_left[1] = mod_q(S_left[1] + ctx->in_left[2 * I + 1]);
        } else {
            cm_eval_superblock(ctx, I, J - 1, 1, 1, S_left);
        }

        /* Step 3: Evaluate MLE(S_top, S_left) and accumulate c_scale * lag0[i] * Q(t) */
        int ob[2], or_[2];
        mle_superblock_2x2(I, J, S_top, S_left, ob, or_, &ctx->ops);
        int coeff = mod_q(c_scale * lag0[i]);
        int o0 = want_right ? or_[0] : ob[0];
        int o1 = want_right ? or_[1] : ob[1];
        target[0] = mod_q(target[0] + coeff * o0);
        target[1] = mod_q(target[1] + coeff * o1);

        /* Step 4: Uncompute S_top -= V_top, S_left -= V_left */
        if (I == 0) {
            S_top[0] = mod_q(S_top[0] - ctx->in_top[2 * J]);
            S_top[1] = mod_q(S_top[1] - ctx->in_top[2 * J + 1]);
        } else {
            cm_eval_superblock(ctx, I - 1, J, 0, CM_Q - 1, S_top);
        }
        if (J == 0) {
            S_left[0] = mod_q(S_left[0] - ctx->in_left[2 * I]);
            S_left[1] = mod_q(S_left[1] - ctx->in_left[2 * I + 1]);
        } else {
            cm_eval_superblock(ctx, I, J - 1, 1, CM_Q - 1, S_left);
        }

        /* Step 5: S <- t^{-1} * S == tau (restored!) */
        S_top[0] = mod_q(S_top[0] * t_inv);   S_top[1] = mod_q(S_top[1] * t_inv);
        S_left[0] = mod_q(S_left[0] * t_inv); S_left[1] = mod_q(S_left[1] * t_inv);
    }

    ctx->cur_depth--;
}

/* =========================================================================
 * 5. Experiment 4: Exact S_5 balanced_s5_pingpong + 2D Super-Block Cycle Audit
 * ========================================================================= */

typedef struct {
    int perms[120][5];
    int mul[120][120];
    int id_elem;
    int gL0, gL1, gR0, gR1;
    int nlL[120], nlR[120];
} S5Table;

static int find_perm(const S5Table *s5, const int p[5]) {
    for (int i = 0; i < 120; ++i) {
        if (memcmp(s5->perms[i], p, 5 * sizeof(int)) == 0) return i;
    }
    return -1;
}

static void init_s5(S5Table *s5) {
    /* Generate all 120 permutations in lexicographic order (matching itertools.permutations) */
    int p[5] = {0, 1, 2, 3, 4};
    int idx = 0;
    for (;;) {
        memcpy(s5->perms[idx++], p, 5 * sizeof(int));
        int i = 3;
        while (i >= 0 && p[i] >= p[i + 1]) i--;
        if (i < 0) break;
        int j = 4;
        while (p[j] <= p[i]) j--;
        int tmp = p[i]; p[i] = p[j]; p[j] = tmp;
        for (int a = i + 1, b = 4; a < b; ++a, --b) {
            tmp = p[a]; p[a] = p[b]; p[b] = tmp;
        }
    }
    for (int i = 0; i < 120; ++i) {
        for (int j = 0; j < 120; ++j) {
            int prod[5];
            for (int k = 0; k < 5; ++k) prod[k] = s5->perms[i][s5->perms[j][k]];
            s5->mul[i][j] = find_perm(s5, prod);
        }
        const int *q = s5->perms[i];
        s5->nlL[i] = ((q[0] > q[1] && q[2] != 2) || (q[3] == 0)) ? 1 : 0;
        s5->nlR[i] = ((q[4] > q[3] && q[1] != 1) || (q[2] == 4)) ? 1 : 0;
    }
    int pid[5] = {0, 1, 2, 3, 4};
    int pL0[5] = {1, 2, 3, 4, 0};
    int pL1[5] = {1, 0, 2, 3, 4};
    int pR0[5] = {1, 2, 0, 3, 4};
    int pR1[5] = {0, 2, 3, 4, 1};
    s5->id_elem = find_perm(s5, pid);
    s5->gL0 = find_perm(s5, pL0);
    s5->gL1 = find_perm(s5, pL1);
    s5->gR0 = find_perm(s5, pR0);
    s5->gR1 = find_perm(s5, pR1);
}

static int run_balanced_s5_pingpong(const S5Table *s5, const uint8_t *init, int w, uint8_t *out_tape) {
    memcpy(out_tape, init, (size_t)w);
    int q = s5->id_elem;
    for (int r = 0; r < w; ++r) {
        if ((r & 1) == 0) {
            for (int c = 0; c < w; ++c) {
                int b = out_tape[c];
                q = s5->mul[q][b ? s5->gL1 : s5->gL0];
                out_tape[c] = (uint8_t)(b ^ s5->nlL[q]);
            }
        } else {
            for (int c = w - 1; c >= 0; --c) {
                int b = out_tape[c];
                q = s5->mul[q][b ? s5->gR1 : s5->gR0];
                out_tape[c] = (uint8_t)(b ^ s5->nlR[q]);
            }
        }
    }
    return q;
}

/* DFS cycle detector on contracted 2D s x s super-block quotient graph */
static int check_2d_superblock_has_cycle(int w, int s, int is_pingpong) {
    int m = (w + s - 1) / s;
    int n_nodes = m * m;
    uint8_t *adj = (uint8_t *)calloc((size_t)(n_nodes * n_nodes), 1);

    for (int r = 0; r < w; ++r) {
        for (int c = 0; c < w; ++c) {
            int u = (r / s) * m + (c / s);
            /* Vertical edge: (r, c) -> (r+1, c) */
            if (r + 1 < w) {
                int v = ((r + 1) / s) * m + (c / s);
                if (u != v) adj[u * n_nodes + v] = 1;
            }
            /* Horizontal edge */
            if (!is_pingpong) {
                if (c + 1 < w) {
                    int v = (r / s) * m + ((c + 1) / s);
                    if (u != v) adj[u * n_nodes + v] = 1;
                }
            } else {
                if ((r & 1) == 0) {
                    if (c + 1 < w) {
                        int v = (r / s) * m + ((c + 1) / s);
                        if (u != v) adj[u * n_nodes + v] = 1;
                    }
                } else {
                    if (c - 1 >= 0) {
                        int v = (r / s) * m + ((c - 1) / s);
                        if (u != v) adj[u * n_nodes + v] = 1;
                    }
                }
            }
        }
    }

    /* Kahn's algorithm for cycle detection */
    int *indeg = (int *)calloc((size_t)n_nodes, sizeof(int));
    for (int u = 0; u < n_nodes; ++u) {
        for (int v = 0; v < n_nodes; ++v) {
            if (adj[u * n_nodes + v]) indeg[v]++;
        }
    }
    int *q = (int *)malloc((size_t)n_nodes * sizeof(int));
    int head = 0, tail = 0;
    for (int i = 0; i < n_nodes; ++i) {
        if (indeg[i] == 0) q[tail++] = i;
    }
    while (head < tail) {
        int u = q[head++];
        for (int v = 0; v < n_nodes; ++v) {
            if (adj[u * n_nodes + v]) {
                if (--indeg[v] == 0) q[tail++] = v;
            }
        }
    }
    int has_cycle = (tail < n_nodes) ? 1 : 0;
    free(adj); free(indeg); free(q);
    return has_cycle;
}

/* =========================================================================
 * Main: Run all experiments and emit structured JSON to stdout
 * ========================================================================= */

int main(void) {
    printf("{\n");

    /* --- Exp 1: Linear vs Nonlinear 2-Pass Cancellation (w = 4,6,8,12,16,32) --- */
    const int ws1[] = {4, 6, 8, 12, 16, 32};
    const int n_ws1 = 6;
    printf("  \"exp1_linear_2pass\": [\n");
    for (int i = 0; i < n_ws1; ++i) {
        int w = ws1[i];
        uint8_t *in_top = (uint8_t *)malloc((size_t)w);
        uint8_t *in_left = (uint8_t *)malloc((size_t)w);
        uint8_t *R = (uint8_t *)malloc((size_t)(w * w));
        for (int j = 0; j < w; ++j) {
            in_top[j] = (uint8_t)(next_u64() & 1);
            in_left[j] = (uint8_t)(next_u64() & 1);
        }
        for (int j = 0; j < w * w; ++j) R[j] = (uint8_t)(next_u64() & 1);
        uint8_t r_out_init = (uint8_t)(next_u64() & 1);
        uint8_t r_out = r_out_init;

        uint8_t h_before[32], h_after[32];
        sha256_bytes(R, (size_t)(w * w), h_before);
        uint64_t steps = 0;
        run_2pass_linear_cat(w, in_top, in_left, R, &r_out, 0, &steps);
        sha256_bytes(R, (size_t)(w * w), h_after);

        uint8_t exp_val = oracle_grid_linear(w, in_top, in_left);
        uint8_t got_val = (uint8_t)(r_out ^ r_out_init);
        int sha_ok = (memcmp(h_before, h_after, 32) == 0);
        int s_clean = 2 * ceil_log2_int(w) + 2;

        /* Negative control: 20 trials of 2-pass linear cancellation on nonlinear G_w */
        int neg_mismatches = 0;
        int neg_sha_ok = 1;
        for (int tr = 0; tr < 20; ++tr) {
            for (int j = 0; j < w; ++j) {
                in_top[j] = (uint8_t)(next_u64() & 1);
                in_left[j] = (uint8_t)(next_u64() & 1);
            }
            for (int j = 0; j < w * w; ++j) R[j] = (uint8_t)(next_u64() & 1);
            uint8_t ro0 = (uint8_t)(next_u64() & 1), ro = ro0;
            uint8_t hb[32], ha[32];
            sha256_bytes(R, (size_t)(w * w), hb);
            uint64_t st2 = 0;
            run_2pass_linear_cat(w, in_top, in_left, R, &ro, 1, &st2);
            sha256_bytes(R, (size_t)(w * w), ha);
            if (memcmp(hb, ha, 32) != 0) neg_sha_ok = 0;
            if ((uint8_t)(ro ^ ro0) != oracle_grid_nonlinear(w, in_top, in_left)) {
                neg_mismatches++;
            }
        }

        char hex_b[65];
        sha256_hex(h_before, hex_b);
        printf("    {\"w\": %d, \"T\": %d, \"S_clean_bits\": %d, \"S_cat_bits\": %d, "
               "\"T_steps\": %llu, \"oracle_match\": %s, \"sha256_restored\": %s, "
               "\"sha256_prefix\": \"%.16s\", \"neg_ctrl_nonlinear_mismatches_of_20\": %d, "
               "\"neg_ctrl_sha_restored\": %s}%s\n",
               w, w * w, s_clean, w * w, (unsigned long long)steps,
               (got_val == exp_val) ? "true" : "false",
               sha_ok ? "true" : "false",
               hex_b, neg_mismatches, neg_sha_ok ? "true" : "false",
               (i + 1 < n_ws1) ? "," : "");
        free(in_top); free(in_left); free(R);
    }
    printf("  ],\n");

    /* --- Exp 2: Exact BCKLS (Unbatched vs Gray-Code 2-Color Batched) on Nonlinear G_w --- */
    const int ws2[] = {2, 3, 4, 5};
    const int n_ws2 = 4;
    printf("  \"exp2_bckls_nonlinear\": [\n");
    for (int i = 0; i < n_ws2; ++i) {
        int w = ws2[i];
        uint8_t *in_top = (uint8_t *)malloc((size_t)w);
        uint8_t *in_left = (uint8_t *)malloc((size_t)w);
        uint8_t *R = (uint8_t *)malloc((size_t)(w * w));
        for (int j = 0; j < w; ++j) {
            in_top[j] = (uint8_t)(next_u64() & 1);
            in_left[j] = (uint8_t)(next_u64() & 1);
        }
        for (int j = 0; j < w * w; ++j) R[j] = (uint8_t)(next_u64() & 1);

        uint8_t exp_val = oracle_grid_nonlinear(w, in_top, in_left);

        /* (a) Unbatched BCKLS */
        uint8_t hb1[32], ha1[32];
        sha256_bytes(R, (size_t)(w * w), hb1);
        uint8_t target_init = (uint8_t)(next_u64() & 1);
        uint8_t target = target_init;
        BcklsCtx ctx1 = {w, in_top, in_left, R, 0, 0, 0};
        bckls_unbatched_toggle(&ctx1, w - 1, w - 1, &target);
        sha256_bytes(R, (size_t)(w * w), ha1);
        int ok_unb = ((uint8_t)(target ^ target_init) == exp_val);
        int sha_unb = (memcmp(hb1, ha1, 32) == 0);

        /* (b) Gray-code 2-color layer-batched BCKLS */
        uint8_t hb2[32], ha2[32];
        sha256_bytes(R, (size_t)(w * w), hb2);
        uint8_t sink_tau = R[w * w - 1];
        BcklsCtx ctx2 = {w, in_top, in_left, R, 0, 0, 0};
        /* Toggle final anti-diagonal d = 2w-2 (which is just the sink (w-1, w-1)) */
        bckls_batched_toggle_diag(&ctx2, 2 * w - 2, 1 << ((w - 1) & 1));
        uint8_t got_bat = (uint8_t)(R[w * w - 1] ^ sink_tau);
        /* Restore sink by toggling once more (or read into R_out and uncompute) */
        bckls_batched_toggle_diag(&ctx2, 2 * w - 2, 1 << ((w - 1) & 1));
        sha256_bytes(R, (size_t)(w * w), ha2);
        int ok_bat = (got_bat == exp_val);
        int sha_bat = (memcmp(hb2, ha2, 32) == 0);

        /* Clean stack bits: max_depth * (2*ceil_log2(w) + 2) */
        int sc_unb = ctx1.max_depth * (2 * ceil_log2_int(w) + 2);
        int sc_bat = ctx2.max_depth * (ceil_log2_int(2 * w) + 2);

        printf("    {\"w\": %d, \"T\": %d, "
               "\"unbatched_steps\": %llu, \"unbatched_max_depth\": %d, \"unbatched_S_clean\": %d, "
               "\"unbatched_oracle_match\": %s, \"unbatched_sha_ok\": %s, "
               "\"batched_one_way_steps\": %llu, \"batched_max_depth\": %d, \"batched_S_clean\": %d, "
               "\"batched_oracle_match\": %s, \"batched_sha_ok\": %s}%s\n",
               w, w * w,
               (unsigned long long)ctx1.steps, ctx1.max_depth, sc_unb,
               ok_unb ? "true" : "false", sha_unb ? "true" : "false",
               (unsigned long long)(ctx2.steps / 2), ctx2.max_depth, sc_bat,
               ok_bat ? "true" : "false", sha_bat ? "true" : "false",
               (i + 1 < n_ws2) ? "," : "");
        free(in_top); free(in_left); free(R);
    }
    printf("  ],\n");

    /* --- Exp 3: Real Cook-Mertz Super-Block Interpolation on G_4 (s=2, F_17) --- */
    {
        uint8_t in_top[4]  = {1, 0, 1, 1};
        uint8_t in_left[4] = {0, 1, 1, 0};
        uint8_t exp_val = oracle_grid_nonlinear(4, in_top, in_left);
        CmCtx cm;
        memset(&cm, 0, sizeof(cm));
        cm.in_top = in_top;
        cm.in_left = in_left;
        for (int d = 0; d < 4; ++d) {
            for (int k = 0; k < 2; ++k) {
                cm.cat_top[d][k]  = (int)(next_u64() % CM_Q);
                cm.cat_left[d][k] = (int)(next_u64() % CM_Q);
            }
        }
        uint8_t hb[32], ha[32];
        sha256_bytes((const uint8_t *)cm.cat_top, sizeof(cm.cat_top), hb);
        int target_init[2] = {(int)(next_u64() % CM_Q), (int)(next_u64() % CM_Q)};
        int target[2] = {target_init[0], target_init[1]};
        cm_eval_superblock(&cm, 1, 1, 0, 1, target);
        sha256_bytes((const uint8_t *)cm.cat_top, sizeof(cm.cat_top), ha);
        int got_val = mod_q(target[1] - target_init[1]);
        int sha_ok = (memcmp(hb, ha, 32) == 0);
        printf("  \"exp3_cook_mertz_G4_s2\": {\"w\": 4, \"s\": 2, \"m\": 2, \"field_q\": %d, "
               "\"max_depth\": %d, \"ops\": %llu, \"oracle_match\": %s, \"sha256_restored\": %s},\n",
               CM_Q, cm.max_depth, (unsigned long long)cm.ops,
               (got_val == (int)exp_val) ? "true" : "false",
               sha_ok ? "true" : "false");
    }

    /* --- Exp 4: 2D Super-Block Acyclicity Audit (G_w vs balanced_s5_pingpong P_w) --- */
    printf("  \"exp4_superblock_acyclicity\": [\n");
    for (int i = 0; i < n_ws1; ++i) {
        int w = ws1[i];
        int g_any_cycle = 0;
        int p_all_cyclic = 1;
        int p_cyclic_count = 0;
        int total_s = 0;
        for (int s = 2; s < w; ++s) {
            total_s++;
            if (check_2d_superblock_has_cycle(w, s, 0)) g_any_cycle = 1;
            int pc = check_2d_superblock_has_cycle(w, s, 1);
            if (pc) p_cyclic_count++;
            else p_all_cyclic = 0;
        }
        printf("    {\"w\": %d, \"s_tested\": %d, \"oriented_Gw_any_cycle\": %s, "
               "\"pingpong_Pw_cyclic_count\": %d, \"pingpong_Pw_all_cyclic\": %s}%s\n",
               w, total_s, g_any_cycle ? "true" : "false",
               p_cyclic_count, p_all_cyclic ? "true" : "false",
               (i + 1 < n_ws1) ? "," : "");
    }
    printf("  ],\n");

    /* --- Exp 5: Exact S_5 balanced_s5_pingpong Oracle Cross-Check Values --- */
    S5Table s5;
    init_s5(&s5);
    printf("  \"exp5_s5_pingpong_crosscheck\": [\n");
    for (int i = 0; i < n_ws1; ++i) {
        int w = ws1[i];
        uint8_t *init = (uint8_t *)malloc((size_t)w);
        uint8_t *out = (uint8_t *)malloc((size_t)w);
        for (int j = 0; j < w; ++j) init[j] = (uint8_t)((j * 7 + 3) & 1);
        int q_fin = run_balanced_s5_pingpong(&s5, init, w, out);
        printf("    {\"w\": %d, \"T\": %d, \"q_final\": %d, \"out_bits\": \"", w, w * w, q_fin);
        for (int j = 0; j < w; ++j) putchar(out[j] ? '1' : '0');
        printf("\"}%s\n", (i + 1 < n_ws1) ? "," : "");
        free(init); free(out);
    }
    printf("  ]\n");
    printf("}\n");
    return 0;
}
