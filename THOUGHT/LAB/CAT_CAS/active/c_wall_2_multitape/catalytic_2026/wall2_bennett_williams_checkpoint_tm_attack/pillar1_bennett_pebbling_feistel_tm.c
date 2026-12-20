/*
 * Pillar 1: Exact Bennett Reversible k-Pebbling Simulator (k = 2, 3, 4)
 * on structured_sorter and incompressible adversarial_feistel_tm
 * across T = 64, 128, 256, 512, 1024.
 *
 * Outputs JSON to stdout with exact final tape match, 100% scratch/catalytic
 * restoration, peak clean space S_clean(T) in bits, S_clean / sqrt(T log2 T),
 * total reversible steps T_rev(T), and OLS/secant scaling exponents beta.
 *
 * Research-Gate: diagnostic research audit only
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TAPE_BYTES 64
#define CAT_TAPE_BYTES 4096
#define MAX_PEBBLES    128
#define MAX_K          4
#define NUM_T          5

static const int T_VALUES[NUM_T] = {64, 128, 256, 512, 1024};
static const int K_VALUES[3] = {2, 3, 4};

typedef enum {
    FAM_STRUCTURED_SORTER = 0,
    FAM_ADVERSARIAL_FEISTEL = 1
} tm_family_t;

typedef struct {
    uint8_t tape[MAX_TAPE_BYTES];
    uint16_t len;
    uint16_t head;
    uint16_t state;
    uint64_t step;
} tm_cfg_t;

static uint64_t splitmix64_next(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint16_t active_tape_len(int T) {
    int n = (int)ceil(sqrt((double)T));
    if (n < 8) n = 8;
    if (n & 1) n++;
    if (n > MAX_TAPE_BYTES) n = MAX_TAPE_BYTES;
    return (uint16_t)n;
}

static int ceil_log2_int(int x) {
    int r = 0;
    int v = 1;
    while (v < x) {
        v <<= 1;
        r++;
    }
    return r;
}

static uint64_t cfg_bits(uint16_t len) {
    return (uint64_t)len * 8ULL + (uint64_t)ceil_log2_int((int)len) + 16ULL;
}

static void init_cat_tape(uint8_t *cat, uint64_t seed) {
    uint64_t s = seed;
    for (int i = 0; i < CAT_TAPE_BYTES; i += 8) {
        uint64_t v = splitmix64_next(&s);
        for (int b = 0; b < 8 && (i + b) < CAT_TAPE_BYTES; b++) {
            cat[i + b] = (uint8_t)((v >> (8 * b)) & 0xFFU);
        }
    }
}

static uint8_t feistel_round_fn(uint8_t x, uint16_t state, uint64_t step, int r) {
    uint64_t k = 0x517cc1b727220a95ULL;
    k ^= (uint64_t)x * 0x9e3779b97f4a7c15ULL;
    k ^= ((uint64_t)state << 17) ^ ((step + (uint64_t)r) * 0xbf58476d1ce4e5b9ULL);
    k = (k ^ (k >> 30)) * 0x94d049bb133111ebULL;
    k ^= (k >> 27);
    return (uint8_t)(k & 0xFFU);
}

static void init_tm_cfg(tm_cfg_t *cfg, tm_family_t fam, int T) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->len = active_tape_len(T);
    cfg->head = 0;
    cfg->step = 0;
    if (fam == FAM_STRUCTURED_SORTER) {
        cfg->state = 0x00A1U;
        for (uint16_t i = 0; i < cfg->len; i++) {
            cfg->tape[i] = (uint8_t)(((cfg->len - i) * 3U) & 0x0FU);
        }
    } else {
        uint64_t s = 0xC0FFEE20261218ULL ^ (uint64_t)T * 0x9e3779b97f4a7c15ULL;
        cfg->state = (uint16_t)(splitmix64_next(&s) & 0xFFFFU);
        for (uint16_t i = 0; i < cfg->len; i++) {
            cfg->tape[i] = (uint8_t)(splitmix64_next(&s) & 0xFFU);
        }
    }
}

static void tm_step(tm_cfg_t *cfg, tm_family_t fam) {
    uint16_t len = cfg->len;
    if (fam == FAM_STRUCTURED_SORTER) {
        uint16_t i = cfg->head;
        uint16_t j = (uint16_t)((i + 1U) % len);
        if (i + 1U < len && cfg->tape[i] > cfg->tape[j]) {
            uint8_t tmp = cfg->tape[i];
            cfg->tape[i] = cfg->tape[j];
            cfg->tape[j] = tmp;
            cfg->state = (uint16_t)((cfg->state + 1U) & 0x0FFFU);
        } else {
            cfg->state = (uint16_t)((cfg->state ^ 0x0001U) & 0x0FFFU);
        }
        cfg->head = (uint16_t)((i + 1U) % len);
    } else {
        uint16_t half = (uint16_t)(len / 2U);
        uint16_t l = cfg->head;
        uint16_t r = (uint16_t)((l + half) % len);
        uint8_t a = cfg->tape[l];
        uint8_t b = cfg->tape[r];
        uint8_t f = 0;
        for (int rnd = 0; rnd < 4; rnd++) {
            f = feistel_round_fn(b, cfg->state, cfg->step, rnd);
            uint8_t na = b;
            uint8_t nb = (uint8_t)(a ^ f);
            a = na;
            b = nb;
        }
        cfg->tape[l] = a;
        cfg->tape[r] = b;
        cfg->state = (uint16_t)(((cfg->state << 5) | (cfg->state >> 11)) ^
                                ((uint16_t)a << 8) ^ (uint16_t)b);
        cfg->head = (uint16_t)((l + 1U + (f & 3U)) % len);
    }
    cfg->step++;
}

static int cfg_equal(const tm_cfg_t *a, const tm_cfg_t *b) {
    if (a->len != b->len || a->head != b->head || a->state != b->state || a->step != b->step) {
        return 0;
    }
    return memcmp(a->tape, b->tape, a->len) == 0;
}

static void cfg_xor_into(tm_cfg_t *dst, const tm_cfg_t *src) {
    for (uint16_t i = 0; i < MAX_TAPE_BYTES; i++) {
        dst->tape[i] ^= src->tape[i];
    }
    dst->len ^= src->len;
    dst->head ^= src->head;
    dst->state ^= src->state;
    dst->step ^= src->step;
}

static int cfg_is_zero(const tm_cfg_t *c) {
    if (c->len != 0 || c->head != 0 || c->state != 0 || c->step != 0) {
        return 0;
    }
    for (uint16_t i = 0; i < MAX_TAPE_BYTES; i++) {
        if (c->tape[i] != 0) return 0;
    }
    return 1;
}

static void cat_xor_cfg(uint8_t *cat, int slot, const tm_cfg_t *c) {
    int base = (slot * 72) % (CAT_TAPE_BYTES - 72);
    for (int i = 0; i < MAX_TAPE_BYTES; i++) {
        cat[base + i] ^= c->tape[i];
    }
    cat[base + 64] ^= (uint8_t)(c->len & 0xFFU);
    cat[base + 65] ^= (uint8_t)((c->len >> 8) & 0xFFU);
    cat[base + 66] ^= (uint8_t)(c->head & 0xFFU);
    cat[base + 67] ^= (uint8_t)((c->head >> 8) & 0xFFU);
    cat[base + 68] ^= (uint8_t)(c->state & 0xFFU);
    cat[base + 69] ^= (uint8_t)((c->state >> 8) & 0xFFU);
    cat[base + 70] ^= (uint8_t)(c->step & 0xFFU);
    cat[base + 71] ^= (uint8_t)((c->step >> 8) & 0xFFU);
}

typedef struct {
    tm_cfg_t pool[MAX_PEBBLES];
    int used;
    int peak_used;
    uint64_t rev_steps;
    uint64_t uncompute_ops;
    uint8_t *cat_tape;
    tm_family_t fam;
    int max_k;
    int overflow;
} bennett_ctx_t;

static int alloc_pebble(bennett_ctx_t *ctx) {
    if (ctx->used >= MAX_PEBBLES) {
        ctx->overflow = 1;
        return -1;
    }
    int idx = ctx->used++;
    if (ctx->used > ctx->peak_used) {
        ctx->peak_used = ctx->used;
    }
    return idx;
}

static void free_pebble(bennett_ctx_t *ctx) {
    if (ctx->used > 0) {
        ctx->used--;
    }
}

/*
 * Exact Bennett k-pebbling compute-copy-uncompute recursion.
 * Precondition: out_cfg is zeroed.
 * Postcondition: out_cfg equals forward simulation of in_cfg for t_len steps,
 *                all temporary pebbles allocated during the call are uncomputed
 *                back to all zeros, and catalytic tape mirrors are restored.
 */
static void bennett_compute_xor(bennett_ctx_t *ctx,
                                const tm_cfg_t *in_cfg,
                                tm_cfg_t *out_cfg,
                                int t_len) {
    if (ctx->overflow) return;
    if (t_len <= 1) {
        tm_cfg_t tmp = *in_cfg;
        for (int s = 0; s < t_len; s++) {
            tm_step(&tmp, ctx->fam);
            ctx->rev_steps++;
        }
        cfg_xor_into(out_cfg, &tmp);
        return;
    }

    int k = ctx->max_k;
    if (t_len < k) k = t_len;
    int seg[MAX_K] = {0};
    int base = t_len / k;
    int rem = t_len % k;
    for (int i = 0; i < k; i++) {
        seg[i] = base + (i < rem ? 1 : 0);
    }

    int n_mid = k - 1;
    int mid_idx[MAX_K];
    for (int i = 0; i < n_mid; i++) {
        mid_idx[i] = alloc_pebble(ctx);
        if (mid_idx[i] < 0) return;
    }

    /* Forward phase: compute intermediate pebbles */
    const tm_cfg_t *cur = in_cfg;
    for (int i = 0; i < n_mid; i++) {
        bennett_compute_xor(ctx, cur, &ctx->pool[mid_idx[i]], seg[i]);
        cat_xor_cfg(ctx->cat_tape, mid_idx[i], &ctx->pool[mid_idx[i]]);
        cur = &ctx->pool[mid_idx[i]];
    }

    /* Final segment into out_cfg */
    bennett_compute_xor(ctx, cur, out_cfg, seg[k - 1]);

    /* Uncompute phase: restore every intermediate pebble to all zeros */
    for (int i = n_mid - 1; i >= 0; i--) {
        const tm_cfg_t *prev = (i == 0) ? in_cfg : &ctx->pool[mid_idx[i - 1]];
        cat_xor_cfg(ctx->cat_tape, mid_idx[i], &ctx->pool[mid_idx[i]]);
        bennett_compute_xor(ctx, prev, &ctx->pool[mid_idx[i]], seg[i]);
        ctx->uncompute_ops++;
    }

    for (int i = n_mid - 1; i >= 0; i--) {
        free_pebble(ctx);
    }
}

static double ols_slope(const double *xs, const double *ys, int n) {
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < n; i++) {
        mx += xs[i];
        my += ys[i];
    }
    mx /= (double)n;
    my /= (double)n;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; i++) {
        double dx = xs[i] - mx;
        num += dx * (ys[i] - my);
        den += dx * dx;
    }
    return (den > 0.0) ? (num / den) : 0.0;
}

typedef struct {
    tm_family_t fam;
    int k;
    int T;
    uint16_t len_bytes;
    uint64_t cfg_bits_val;
    int peak_pebbles;
    uint64_t s_clean_bits;
    double williams_sqrt_tlogt;
    double ratio;
    uint64_t rev_steps;
    uint64_t uncompute_ops;
    int exact_match;
    int scratch_restored;
    int cat_restored;
} run_rec_t;

int main(void) {
    const char *fam_names[2] = {"structured_sorter", "adversarial_feistel_tm"};
    uint8_t *cat_init = (uint8_t *)malloc(CAT_TAPE_BYTES);
    uint8_t *cat_work = (uint8_t *)malloc(CAT_TAPE_BYTES);
    if (!cat_init || !cat_work) {
        free(cat_init);
        free(cat_work);
        return 1;
    }
    init_cat_tape(cat_init, 0x20261218CAFEBABEULL);

    run_rec_t recs[2][3][NUM_T];
    for (int fi = 0; fi < 2; fi++) {
        tm_family_t fam = (fi == 0) ? FAM_STRUCTURED_SORTER : FAM_ADVERSARIAL_FEISTEL;
        for (int ki = 0; ki < 3; ki++) {
            int k = K_VALUES[ki];
            for (int ti = 0; ti < NUM_T; ti++) {
                int T = T_VALUES[ti];
                tm_cfg_t init_cfg, ref_cfg, out_cfg;
                init_tm_cfg(&init_cfg, fam, T);
                ref_cfg = init_cfg;
                for (int s = 0; s < T; s++) {
                    tm_step(&ref_cfg, fam);
                }

                memset(&out_cfg, 0, sizeof(out_cfg));
                memcpy(cat_work, cat_init, CAT_TAPE_BYTES);

                bennett_ctx_t ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.cat_tape = cat_work;
                ctx.fam = fam;
                ctx.max_k = k;

                bennett_compute_xor(&ctx, &init_cfg, &out_cfg, T);

                int scratch_ok = 1;
                for (int p = 0; p < MAX_PEBBLES; p++) {
                    if (!cfg_is_zero(&ctx.pool[p])) {
                        scratch_ok = 0;
                        break;
                    }
                }
                int cat_ok = (memcmp(cat_work, cat_init, CAT_TAPE_BYTES) == 0) ? 1 : 0;
                int match_ok = (!ctx.overflow && cfg_equal(&out_cfg, &ref_cfg)) ? 1 : 0;

                uint64_t cb = cfg_bits(init_cfg.len);
                uint64_t s_clean = (uint64_t)(ctx.peak_used + 1) * cb;
                double w_bar = sqrt((double)T * log2((double)T));

                run_rec_t *r = &recs[fi][ki][ti];
                r->fam = fam;
                r->k = k;
                r->T = T;
                r->len_bytes = init_cfg.len;
                r->cfg_bits_val = cb;
                r->peak_pebbles = ctx.peak_used;
                r->s_clean_bits = s_clean;
                r->williams_sqrt_tlogt = w_bar;
                r->ratio = (double)s_clean / w_bar;
                r->rev_steps = ctx.rev_steps;
                r->uncompute_ops = ctx.uncompute_ops;
                r->exact_match = match_ok;
                r->scratch_restored = scratch_ok;
                r->cat_restored = cat_ok;
            }
        }
    }

    printf("{\n");
    printf("  \"pillar\": \"pillar1_bennett_pebbling_feistel_tm\",\n");
    printf("  \"unit\": \"bits\",\n");
    printf("  \"cat_tape_bytes\": %d,\n", CAT_TAPE_BYTES);
    printf("  \"families\": [\n");
    for (int fi = 0; fi < 2; fi++) {
        printf("    {\n");
        printf("      \"family\": \"%s\",\n", fam_names[fi]);
        printf("      \"by_k\": [\n");
        for (int ki = 0; ki < 3; ki++) {
            double xs[NUM_T], ys[NUM_T], ty[NUM_T];
            for (int ti = 0; ti < NUM_T; ti++) {
                xs[ti] = log2((double)T_VALUES[ti]);
                ys[ti] = log2((double)recs[fi][ki][ti].s_clean_bits);
                ty[ti] = log2((double)recs[fi][ki][ti].rev_steps);
            }
            double beta_ols = ols_slope(xs, ys, NUM_T);
            double beta_secant = (ys[NUM_T - 1] - ys[0]) / (xs[NUM_T - 1] - xs[0]);
            double alpha_time_ols = ols_slope(xs, ty, NUM_T);
            double alpha_theory = log2((double)(2 * K_VALUES[ki] - 1)) / log2((double)K_VALUES[ki]);

            printf("        {\n");
            printf("          \"k\": %d,\n", K_VALUES[ki]);
            printf("          \"beta_ols\": %.4f,\n", beta_ols);
            printf("          \"beta_secant\": %.4f,\n", beta_secant);
            printf("          \"time_exp_ols\": %.4f,\n", alpha_time_ols);
            printf("          \"time_exp_theory\": %.4f,\n", alpha_theory);
            printf("          \"runs\": [\n");
            for (int ti = 0; ti < NUM_T; ti++) {
                const run_rec_t *r = &recs[fi][ki][ti];
                printf("            {\"T\": %d, \"len_bytes\": %u, \"cfg_bits\": %llu, "
                       "\"peak_pebbles\": %d, \"S_clean_bits\": %llu, "
                       "\"sqrt_Tlog2T\": %.4f, \"ratio\": %.4f, \"T_rev\": %llu, "
                       "\"uncompute_ops\": %llu, \"exact_match\": %s, "
                       "\"scratch_restored\": %s, \"cat_restored\": %s}%s\n",
                       r->T, (unsigned)r->len_bytes, (unsigned long long)r->cfg_bits_val,
                       r->peak_pebbles, (unsigned long long)r->s_clean_bits,
                       r->williams_sqrt_tlogt, r->ratio,
                       (unsigned long long)r->rev_steps,
                       (unsigned long long)r->uncompute_ops,
                       r->exact_match ? "true" : "false",
                       r->scratch_restored ? "true" : "false",
                       r->cat_restored ? "true" : "false",
                       (ti + 1 < NUM_T) ? "," : "");
            }
            printf("          ]\n");
            printf("        }%s\n", (ki + 1 < 3) ? "," : "");
        }
        printf("      ]\n");
        printf("    }%s\n", (fi + 1 < 2) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");

    free(cat_init);
    free(cat_work);
    return 0;
}
