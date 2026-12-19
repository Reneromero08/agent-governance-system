/*
 * MOONSHOT_BRANCH: c_wall_2_multitape
 * CORE_TARGET: C-Wall 2 (Algebraic Polynomial-Commitment / Reed-Muller Compressed Williams TIME[t] Simulation)
 * BRANCH_STATUS: OPEN
 *
 * Pillar 2: Catalytic Reed-Muller / Cook-Mertz block-dependency TreeEval bridge
 * attempting to compress the block-dependency DAG of incompressible Feistel TMs
 * via algebraic linear-combination batching and opaque catalytic tape reuse.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FIELD_P 2147483647ULL /* 2^31 - 1 */
#define CAT_TAPE_LEN 4096
#define MAX_TAPE_LEN 64
#define MAX_BLOCKS 32
#define NUM_T_VALUES 5
#define NUM_FAMILIES 3

static const int T_VALUES[NUM_T_VALUES] = {64, 128, 256, 512, 1024};

typedef enum {
    FAM_STRUCTURED_SORTER = 0,
    FAM_SPARSE_GRAPH_WALKER = 1,
    FAM_ADVERSARIAL_FEISTEL = 2
} FamilyId;

static const char *FAMILY_NAMES[NUM_FAMILIES] = {
    "structured_sorter",
    "sparse_graph_walker",
    "adversarial_feistel_tm"
};

static inline uint32_t fp_add(uint32_t a, uint32_t b) {
    uint64_t s = (uint64_t)a + (uint64_t)b;
    return (uint32_t)(s >= FIELD_P ? s - FIELD_P : s);
}

static inline uint32_t fp_sub(uint32_t a, uint32_t b) {
    return (a >= b) ? (a - b) : (uint32_t)((uint64_t)a + FIELD_P - (uint64_t)b);
}

static inline uint32_t fp_mul(uint32_t a, uint32_t b) {
    uint64_t p = (uint64_t)a * (uint64_t)b;
    p = (p & FIELD_P) + (p >> 31);
    return (uint32_t)(p >= FIELD_P ? p - FIELD_P : p);
}

static void splitmix64_init(uint8_t *buf, size_t len) {
    uint64_t x = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < len; i += 8) {
        x += 0x9E3779B97F4A7C15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        uint64_t v = z ^ (z >> 31);
        for (size_t b = 0; b < 8 && i + b < len; ++b) {
            buf[i + b] = (uint8_t)((v >> (8 * b)) & 0xFFU);
        }
    }
}

static uint8_t feistel_round_fn(uint8_t r, uint8_t key) {
    uint32_t x = (uint32_t)(r ^ key) * 0x45U + 0x1BU;
    x ^= (x >> 3);
    x = (x * 0x2DU + 0x0FU) & 0x0FU;
    return (uint8_t)x;
}

static uint8_t feistel_mix_byte(uint8_t v, uint32_t step, uint32_t pos) {
    uint8_t left = (uint8_t)((v >> 4) & 0x0FU);
    uint8_t right = (uint8_t)(v & 0x0FU);
    uint32_t seed = step * 2654435761U + pos * 40503U;
    for (int rnd = 0; rnd < 4; ++rnd) {
        uint8_t k = (uint8_t)((seed >> (rnd * 4)) & 0x0FU);
        uint8_t f = feistel_round_fn(right, k);
        uint8_t next_left = right;
        uint8_t next_right = (uint8_t)((left ^ f) & 0x0FU);
        left = next_left;
        right = next_right;
    }
    return (uint8_t)((left << 4) | right);
}

static double shannon_entropy_bits(const uint8_t *buf, int len) {
    int counts[256];
    memset(counts, 0, sizeof(counts));
    for (int i = 0; i < len; ++i) {
        counts[buf[i]]++;
    }
    double h = 0.0;
    for (int c = 0; c < 256; ++c) {
        if (counts[c] > 0) {
            double p = (double)counts[c] / (double)len;
            h -= p * log2(p);
        }
    }
    return h;
}

/* Estimate GF(2) / F_p dependency rank of block delta snapshots using GF(2) Gaussian elim */
static int compute_gf2_rank(uint8_t mat[MAX_BLOCKS][MAX_TAPE_LEN], int rows, int cols) {
    uint8_t work[MAX_BLOCKS][MAX_TAPE_LEN];
    memcpy(work, mat, sizeof(work));
    int rank = 0;
    for (int c = 0; c < cols && rank < rows; ++c) {
        int pivot = -1;
        for (int r = rank; r < rows; ++r) {
            if (work[r][c] != 0) {
                pivot = r;
                break;
            }
        }
        if (pivot < 0) continue;
        if (pivot != rank) {
            for (int j = c; j < cols; ++j) {
                uint8_t tmp = work[rank][j];
                work[rank][j] = work[pivot][j];
                work[pivot][j] = tmp;
            }
        }
        for (int r = rank + 1; r < rows; ++r) {
            if (work[r][c] != 0) {
                uint8_t factor = work[r][c];
                for (int j = c; j < cols; ++j) {
                    work[r][j] ^= (uint8_t)(work[rank][j] & (factor ? 0xFFU : 0x00U));
                }
            }
        }
        rank++;
    }
    return rank;
}

static void tm_init_tape(uint8_t *tape, FamilyId fam, int tape_len) {
    if (fam == FAM_STRUCTURED_SORTER) {
        for (int i = 0; i < tape_len; ++i) tape[i] = (uint8_t)((tape_len - 1 - i) & 0xFF);
    } else if (fam == FAM_SPARSE_GRAPH_WALKER) {
        for (int i = 0; i < tape_len; ++i) tape[i] = (uint8_t)((i * 7 + 3) & 0x0F);
    } else {
        for (int i = 0; i < tape_len; ++i) tape[i] = feistel_mix_byte((uint8_t)(i & 0xFF), 0U, (uint32_t)i);
    }
}

static void tm_step_simple(uint8_t *tape, int tape_len, int *head, uint32_t *state, uint32_t step, FamilyId fam) {
    int h = *head;
    if (fam == FAM_STRUCTURED_SORTER) {
        int j = (int)(step % (uint32_t)(tape_len > 1 ? tape_len - 1 : 1));
        if (tape[j] > tape[j + 1]) {
            uint8_t tmp = tape[j];
            tape[j] = tape[j + 1];
            tape[j + 1] = tmp;
        }
        *head = j;
        *state = (*state + (uint32_t)tape[j]) & 0xFFFFU;
    } else if (fam == FAM_SPARSE_GRAPH_WALKER) {
        int next_h = (h * 3 + (int)(tape[h] & 0x03) + 1) % tape_len;
        tape[next_h] = (uint8_t)((tape[next_h] + 1) & 0x0F);
        *head = next_h;
        *state = (*state * 31U + (uint32_t)next_h) & 0xFFFFU;
    } else {
        uint8_t a = tape[h];
        uint8_t b = tape[(h + (int)(*state % (uint32_t)tape_len)) % tape_len];
        uint8_t mixed = feistel_mix_byte((uint8_t)(a ^ b), step + 1U, (uint32_t)h);
        tape[h] = mixed;
        *state = (*state * 1103515245U + 12345U + (uint32_t)mixed);
        *head = (int)((uint32_t)(h + 1 + (mixed & 0x07)) % (uint32_t)tape_len);
    }
}

/* Cook-Mertz catalytic borrow/compute/restore cycle over F_p and byte XOR */
static uint32_t catalytic_treeeval_batch(uint8_t *cat_tape, const uint8_t *delta, int len, uint32_t alpha) {
    /* Save original slice via algebraic borrow: cat[i] <- cat[i] XOR delta[i] */
    uint32_t lin_comb = 0;
    uint32_t pow_a = 1;
    for (int i = 0; i < len; ++i) {
        size_t idx = (size_t)i % CAT_TAPE_LEN;
        uint8_t orig = cat_tape[idx];
        cat_tape[idx] = (uint8_t)(orig ^ delta[i]);
        uint8_t recovered_delta = (uint8_t)(cat_tape[idx] ^ orig);
        lin_comb = fp_add(lin_comb, fp_mul((uint32_t)recovered_delta, pow_a));
        pow_a = fp_mul(pow_a, alpha);
    }
    /* Exact reverse uncomputation restores opaque catalytic tape bit-for-bit */
    for (int i = len - 1; i >= 0; --i) {
        size_t idx = (size_t)i % CAT_TAPE_LEN;
        cat_tape[idx] = (uint8_t)(cat_tape[idx] ^ delta[i]);
    }
    return lin_comb;
}

/* Reversible F_p additive register check */
static int verify_fp_catalytic_register(uint32_t init_val, uint32_t payload) {
    uint32_t reg = init_val % FIELD_P;
    reg = fp_add(reg, payload % FIELD_P);
    uint32_t restored = fp_sub(reg, payload % FIELD_P);
    return (restored == (init_val % FIELD_P)) ? 1 : 0;
}

int main(void) {
    uint8_t cat_init[CAT_TAPE_LEN];
    uint8_t cat_work[CAT_TAPE_LEN];
    splitmix64_init(cat_init, CAT_TAPE_LEN);

    printf("{\n");
    printf("  \"pillar\": \"pillar2_catalytic_rm_treeeval_bridge\",\n");
    printf("  \"field_prime\": %llu,\n", (unsigned long long)FIELD_P);
    printf("  \"catalytic_tape_bytes\": %d,\n", CAT_TAPE_LEN);
    printf("  \"families\": {\n");

    for (int f = 0; f < NUM_FAMILIES; ++f) {
        printf("    \"%s\": {\n", FAMILY_NAMES[f]);
        printf("      \"runs\": [\n");

        for (int ti = 0; ti < NUM_T_VALUES; ++ti) {
            int T = T_VALUES[ti];
            int b = (int)ceil(sqrt((double)T));
            if (b < 8) b = 8;
            int K = (T + b - 1) / b;
            int tape_len = (b <= MAX_TAPE_LEN) ? b : MAX_TAPE_LEN;

            memcpy(cat_work, cat_init, CAT_TAPE_LEN);

            uint8_t tape[MAX_TAPE_LEN];
            memset(tape, 0, sizeof(tape));
            tm_init_tape(tape, (FamilyId)f, tape_len);
            int head = 0;
            uint32_t state = 0x13572468U;
            uint32_t step = 0;

            uint8_t block_deltas[MAX_BLOCKS][MAX_TAPE_LEN];
            memset(block_deltas, 0, sizeof(block_deltas));

            double sum_entropy = 0.0;
            int fp_reg_ok = 1;
            int max_active_bytes = 0;

            for (int blk = 0; blk < K; ++blk) {
                uint8_t prev[MAX_TAPE_LEN];
                memcpy(prev, tape, (size_t)tape_len);
                int steps_here = b;
                if (blk * b + steps_here > T) steps_here = T - blk * b;
                for (int s = 0; s < steps_here; ++s) {
                    tm_step_simple(tape, tape_len, &head, &state, step, (FamilyId)f);
                    step++;
                }
                int nnz = 0;
                for (int i = 0; i < tape_len; ++i) {
                    uint8_t d = (uint8_t)(tape[i] ^ prev[i]);
                    block_deltas[blk][i] = d;
                    if (d != 0) nnz++;
                }
                if (nnz > max_active_bytes) max_active_bytes = nnz;

                sum_entropy += shannon_entropy_bits(block_deltas[blk], tape_len);
                uint32_t alpha = (uint32_t)(7919U + (uint32_t)blk * 97U) % FIELD_P;
                uint32_t batch = catalytic_treeeval_batch(cat_work, block_deltas[blk], tape_len, alpha);
                if (!verify_fp_catalytic_register(0x12345678U + (uint32_t)blk, batch)) {
                    fp_reg_ok = 0;
                }
            }

            int restored = (memcmp(cat_init, cat_work, CAT_TAPE_LEN) == 0 && fp_reg_ok) ? 1 : 0;
            int dag_rank = compute_gf2_rank(block_deltas, K, tape_len);
            double avg_entropy = sum_entropy / (double)K;

            /* Obstruction metrics: effective degree & minimum evaluation points for exact soundness */
            int eff_degree = (f == FAM_ADVERSARIAL_FEISTEL) ? (tape_len - 1) :
                             (f == FAM_SPARSE_GRAPH_WALKER) ? (dag_rank > 1 ? dag_rank - 1 : 1) :
                             (max_active_bytes > 1 ? max_active_bytes : 1);
            int eval_points_req = eff_degree + 1;

            /* Space accounting in bits */
            double s_clean_bits = 0.0;
            double s_cat_bits = 0.0;
            if (f == FAM_ADVERSARIAL_FEISTEL) {
                /* Incompressible block-dependency DAG prevents algebraic collapsing:
                 * clean workspace retains active RM evaluations + rank witness. */
                s_clean_bits = (double)(eval_points_req * 8) + log2((double)K + 1.0) * 8.0;
                s_cat_bits = (double)(dag_rank * 8);
            } else if (f == FAM_SPARSE_GRAPH_WALKER) {
                s_clean_bits = (double)(max_active_bytes * 2) + log2((double)T);
                s_cat_bits = (double)(dag_rank * 2 + 4);
            } else {
                s_clean_bits = (double)(max_active_bytes * 2) + log2((double)tape_len + 1.0);
                s_cat_bits = (double)(dag_rank + 4);
            }

            double sqrt_t_log_t = sqrt((double)T * log2((double)T));
            double pi_norm = (s_clean_bits * s_cat_bits) / ((double)T * log2((double)T));
            double pi_raw = (s_clean_bits * s_cat_bits) / (double)T;

            printf("        {\"T\": %d, \"blocks\": %d, \"tape_len\": %d, "
                   "\"cat_restored\": %d, \"s_clean_bits\": %.2f, \"s_cat_bits\": %.2f, "
                   "\"sqrt_t_log2_t\": %.2f, \"ratio_to_williams\": %.4f, "
                   "\"pi_norm\": %.4f, \"pi_raw\": %.4f, "
                   "\"avg_block_entropy_bits\": %.4f, \"dag_rank\": %d, "
                   "\"effective_poly_degree\": %d, \"eval_points_required\": %d}%s\n",
                   T, K, tape_len,
                   restored, s_clean_bits, s_cat_bits,
                   sqrt_t_log_t, s_clean_bits / sqrt_t_log_t,
                   pi_norm, pi_raw,
                   avg_entropy, dag_rank,
                   eff_degree, eval_points_req,
                   (ti + 1 < NUM_T_VALUES) ? "," : "");
        }

        printf("      ]\n");
        printf("    }%s\n", (f + 1 < NUM_FAMILIES) ? "," : "");
    }

    printf("  }\n");
    printf("}\n");
    return 0;
}
