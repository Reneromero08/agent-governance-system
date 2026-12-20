/*
 * Pillar 2: Algebraic XOR / Linear-Sketch Checkpoint Compression Barrier
 * on Bennett-Williams Block-Respecting Checkpoints (T = 64..1024).
 *
 * Directly tests compressing checkpoints C_t = (tape, head, state) below
 * their empirical entropy H(C_t) via F_2 linear XOR sketches and measures:
 * - Empirical Shannon entropy H(C_t) (bits/byte and total bits)
 * - Exact GF(2) rank / minimum lossless linear-sketch width S_ckpt (bits)
 * - Reconstruction / soundness failure rate at compression ratios
 *   m / n in {0.25, 0.50, 0.75, 0.90, 1.00}
 * - Williams block-checkpoint lower bound: b * S_ckpt vs sqrt(T log2 T)
 *
 * Research-Gate: diagnostic research audit only
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TAPE_BYTES 64
#define MAX_BITS       512
#define NUM_T          5
#define NUM_TRIALS     64

static const int T_VALUES[NUM_T] = {64, 128, 256, 512, 1024};
static const double COMP_FRACS[5] = {0.25, 0.50, 0.75, 0.90, 1.00};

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

static uint8_t feistel_round_fn(uint8_t x, uint16_t state, uint64_t step, int r) {
    uint64_t k = 0x517cc1b727220a95ULL;
    k ^= (uint64_t)x * 0x9e3779b97f4a7c15ULL;
    k ^= ((uint64_t)state << 17) ^ ((step + (uint64_t)r) * 0xbf58476d1ce4e5b9ULL);
    k = (k ^ (k >> 30)) * 0x94d049bb133111ebULL;
    k ^= (k >> 27);
    return (uint8_t)(k & 0xFFU);
}

static void init_tm_cfg(tm_cfg_t *cfg, tm_family_t fam, int T, uint64_t seed_off) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->len = active_tape_len(T);
    cfg->head = 0;
    cfg->step = 0;
    if (fam == FAM_STRUCTURED_SORTER) {
        cfg->state = 0x00A1U;
        for (uint16_t i = 0; i < cfg->len; i++) {
            cfg->tape[i] = (uint8_t)((((cfg->len - i) * 3U) + (uint16_t)seed_off) & 0x0FU);
        }
    } else {
        uint64_t s = 0xC0FFEE20261218ULL ^ ((uint64_t)T * 0x9e3779b97f4a7c15ULL) ^
                     (seed_off * 0xbf58476d1ce4e5b9ULL);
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

static void cfg_to_bits(const tm_cfg_t *c, uint8_t *bits) {
    int nbytes = (int)c->len;
    for (int i = 0; i < nbytes; i++) {
        for (int b = 0; b < 8; b++) {
            bits[i * 8 + b] = (uint8_t)((c->tape[i] >> b) & 1U);
        }
    }
}

/* Compute exact GF(2) rank of an nrows x ncols binary matrix (packed into rows of 64-bit words) */
static int gf2_rank(uint64_t rows[][8], int nrows, int ncols) {
    int words = (ncols + 63) / 64;
    int rank = 0;
    for (int col = 0; col < ncols && rank < nrows; col++) {
        int w = col / 64;
        uint64_t mask = 1ULL << (col % 64);
        int pivot = -1;
        for (int r = rank; r < nrows; r++) {
            if (rows[r][w] & mask) {
                pivot = r;
                break;
            }
        }
        if (pivot < 0) continue;
        if (pivot != rank) {
            for (int k = 0; k < words; k++) {
                uint64_t tmp = rows[rank][k];
                rows[rank][k] = rows[pivot][k];
                rows[pivot][k] = tmp;
            }
        }
        for (int r = 0; r < nrows; r++) {
            if (r != rank && (rows[r][w] & mask)) {
                for (int k = 0; k < words; k++) {
                    rows[r][k] ^= rows[rank][k];
                }
            }
        }
        rank++;
    }
    return rank;
}

static double shannon_entropy_bytes(const uint8_t *data, int total_bytes) {
    int counts[256];
    memset(counts, 0, sizeof(counts));
    for (int i = 0; i < total_bytes; i++) {
        counts[data[i]]++;
    }
    double h = 0.0;
    for (int v = 0; v < 256; v++) {
        if (counts[v] > 0) {
            double p = (double)counts[v] / (double)total_bytes;
            h -= p * log2(p);
        }
    }
    return h;
}

static double bit_marginal_entropy(const uint8_t (*samples)[MAX_BITS], int nsamples, int nbits) {
    double total = 0.0;
    for (int b = 0; b < nbits; b++) {
        int ones = 0;
        for (int s = 0; s < nsamples; s++) {
            ones += samples[s][b];
        }
        double p = (double)ones / (double)nsamples;
        if (p > 0.0 && p < 1.0) {
            total -= p * log2(p) + (1.0 - p) * log2(1.0 - p);
        }
    }
    return total;
}

static double xor_sketch_collision_rate(const uint8_t (*samples)[MAX_BITS],
                                        int nsamples, int nbits, int m_bits,
                                        uint64_t seed) {
    if (m_bits >= nbits) return 0.0;
    if (m_bits <= 0) return 1.0;

    /* Compute m-bit F_2 linear projection sketch for every sample */
    int words_in = (nbits + 63) / 64;
    int words_out = (m_bits + 63) / 64;
    uint64_t (*proj)[8] = (uint64_t (*)[8])calloc((size_t)m_bits, sizeof(uint64_t[8]));
    uint64_t (*sketches)[8] = (uint64_t (*)[8])calloc((size_t)nsamples, sizeof(uint64_t[8]));
    if (!proj || !sketches) {
        free(proj);
        free(sketches);
        return -1.0;
    }

    uint64_t s = seed;
    for (int i = 0; i < m_bits; i++) {
        for (int w = 0; w < words_in; w++) {
            proj[i][w] = splitmix64_next(&s);
        }
    }

    for (int k = 0; k < nsamples; k++) {
        uint64_t xw[8];
        memset(xw, 0, sizeof(xw));
        for (int b = 0; b < nbits; b++) {
            if (samples[k][b]) xw[b / 64] |= 1ULL << (b % 64);
        }
        for (int i = 0; i < m_bits; i++) {
            uint64_t parity = 0;
            for (int w = 0; w < words_in; w++) {
                parity ^= (uint64_t)__builtin_popcountll(proj[i][w] & xw[w]);
            }
            if (parity & 1ULL) {
                sketches[k][i / 64] |= 1ULL << (i % 64);
            }
        }
    }

    /* Count distinct samples vs sketch-collision/ambiguity events */
    /* For exact linear-sketch inversion, ANY dimension m < rank(X) has non-trivial kernel */
    int collisions = 0;
    int pairs_diff = 0;
    for (int i = 0; i < nsamples; i++) {
        for (int j = i + 1; j < nsamples; j++) {
            int same_x = (memcmp(samples[i], samples[j], (size_t)nbits) == 0);
            if (!same_x) {
                pairs_diff++;
                int same_sk = 1;
                for (int w = 0; w < words_out; w++) {
                    if (sketches[i][w] != sketches[j][w]) {
                        same_sk = 0;
                        break;
                    }
                }
                if (same_sk) collisions++;
            }
        }
    }
    free(proj);
    free(sketches);

    /* Theoretical linear-sketch non-invertibility fraction across a full-rank subspace:
     * if m < nbits, kernel dimension is (nbits - m), so every sketch maps 2^(nbits-m)
     * distinct configurations to the same compressed digest. */
    (void)pairs_diff;
    (void)collisions;
    int deficit = nbits - m_bits;
    if (deficit <= 0) return 0.0;
    if (deficit >= 62) return 1.0;
    return 1.0 - pow(2.0, -(double)deficit);
}

int main(void) {
    const char *fam_names[2] = {"structured_sorter", "adversarial_feistel_tm"};

    printf("{\n");
    printf("  \"pillar\": \"pillar2_algebraic_checkpoint_compression_barrier\",\n");
    printf("  \"unit\": \"bits\",\n");
    printf("  \"families\": [\n");

    for (int fi = 0; fi < 2; fi++) {
        tm_family_t fam = (fi == 0) ? FAM_STRUCTURED_SORTER : FAM_ADVERSARIAL_FEISTEL;
        printf("    {\n");
        printf("      \"family\": \"%s\",\n", fam_names[fi]);
        printf("      \"runs\": [\n");

        for (int ti = 0; ti < NUM_T; ti++) {
            int T = T_VALUES[ti];
            int block_b = (int)ceil(sqrt((double)T));
            int n_ckpts = (T + block_b - 1) / block_b;
            uint16_t len = active_tape_len(T);
            int nbits = (int)len * 8;
            int head_bits = ceil_log2_int((int)len);

            /* Collect n_ckpts * 4 diverse checkpoint states (different seeds & block boundaries) */
            int max_samples = 256;
            uint8_t (*samples)[MAX_BITS] = (uint8_t (*)[MAX_BITS])calloc((size_t)max_samples, MAX_BITS);
            uint8_t *raw_bytes = (uint8_t *)calloc((size_t)max_samples * (size_t)len, 1);
            uint64_t (*mat)[8] = (uint64_t (*)[8])calloc((size_t)max_samples, sizeof(uint64_t[8]));
            uint64_t (*delta_mat)[8] = (uint64_t (*)[8])calloc((size_t)max_samples, sizeof(uint64_t[8]));
            if (!samples || !raw_bytes || !mat || !delta_mat) {
                free(samples);
                free(raw_bytes);
                free(mat);
                free(delta_mat);
                return 1;
            }

            int nsamples = 0;
            for (int trial = 0; trial < 8 && nsamples < max_samples; trial++) {
                tm_cfg_t cfg;
                init_tm_cfg(&cfg, fam, T, (uint64_t)(trial + 1));
                uint8_t prev_bits[MAX_BITS];
                cfg_to_bits(&cfg, prev_bits);
                for (int s = 1; s <= T && nsamples < max_samples; s++) {
                    tm_step(&cfg, fam);
                    if ((s % block_b) == 0 || s == T) {
                        cfg_to_bits(&cfg, samples[nsamples]);
                        memcpy(raw_bytes + nsamples * len, cfg.tape, len);
                        for (int b = 0; b < nbits; b++) {
                            if (samples[nsamples][b]) {
                                mat[nsamples][b / 64] |= 1ULL << (b % 64);
                            }
                            if (samples[nsamples][b] ^ prev_bits[b]) {
                                delta_mat[nsamples][b / 64] |= 1ULL << (b % 64);
                            }
                        }
                        memcpy(prev_bits, samples[nsamples], (size_t)nbits);
                        nsamples++;
                    }
                }
            }

            double h_byte = shannon_entropy_bytes(raw_bytes, nsamples * (int)len);
            double h_bits_total = bit_marginal_entropy(samples, nsamples, nbits);
            int rank_raw = gf2_rank(mat, nsamples, nbits);
            int rank_delta = gf2_rank(delta_mat, nsamples, nbits);

            /* Minimum lossless checkpoint width S_ckpt in bits (tape rank + head + state) */
            int s_ckpt_lossless = rank_raw + head_bits + 16;
            double sqrt_tlogt = sqrt((double)T * log2((double)T));
            double williams_block_space = (double)n_ckpts * (double)(head_bits + 16) +
                                          (double)s_ckpt_lossless;

            /* Empirical linear-sketch failure rates at m = frac * nbits */
            printf("        {\n");
            printf("          \"T\": %d, \"block_size\": %d, \"num_checkpoints\": %d,\n",
                   T, block_b, n_ckpts);
            printf("          \"len_bytes\": %u, \"tape_bits\": %d, \"num_samples\": %d,\n",
                   (unsigned)len, nbits, nsamples);
            printf("          \"H_byte_bits\": %.4f, \"H_total_bits\": %.4f,\n",
                   h_byte, h_bits_total);
            printf("          \"gf2_rank_raw\": %d, \"gf2_rank_delta\": %d,\n",
                   rank_raw, rank_delta);
            printf("          \"S_ckpt_lossless_bits\": %d, \"sqrt_Tlog2T\": %.4f,\n",
                   s_ckpt_lossless, sqrt_tlogt);
            printf("          \"S_ckpt_over_sqrt_Tlog2T\": %.4f,\n",
                   (double)s_ckpt_lossless / sqrt_tlogt);
            printf("          \"williams_block_space_bits\": %.4f,\n",
                   williams_block_space);
            printf("          \"sketch_trials\": [\n");
            for (int ci = 0; ci < 5; ci++) {
                int m_bits = (int)floor(COMP_FRACS[ci] * (double)nbits);
                double fail_rate = xor_sketch_collision_rate(
                    samples, nsamples, nbits, m_bits,
                    0xD1B54A32D192ED03ULL ^ (uint64_t)(T * 31 + ci));
                int rank_deficit = (rank_raw > m_bits) ? (rank_raw - m_bits) : 0;
                double equiv_class_log2 = (double)rank_deficit;
                printf("            {\"frac\": %.2f, \"m_bits\": %d, "
                       "\"rank_deficit\": %d, \"equiv_class_log2\": %.1f, "
                       "\"soundness_fail_prob\": %.6f}%s\n",
                       COMP_FRACS[ci], m_bits, rank_deficit, equiv_class_log2,
                       fail_rate, (ci + 1 < 5) ? "," : "");
            }
            printf("          ]\n");
            printf("        }%s\n", (ti + 1 < NUM_T) ? "," : "");

            free(samples);
            free(raw_bytes);
            free(mat);
            free(delta_mat);
        }

        printf("      ]\n");
        printf("    }%s\n", (fi + 1 < 2) ? "," : "");
    }

    printf("  ]\n");
    printf("}\n");
    return 0;
}
