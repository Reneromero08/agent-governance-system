/*
 * Pillar 1: Razborov-Smolensky Probabilistic-Polynomial Degree Reduction
 *           + 64-bit Word-Packed Williams FMT Batch Circuit-SAT Solver
 *
 * Attacks C-Wall 4 Obstruction (1): High-degree circuits (d_exact >= n2/2)
 * saturate exact FMT batch evaluation (c_scalar >= 1.0).
 * Replaces high-fan-in OR gates (fan-in F = 8..14) in depth-3 AC0[2] circuits
 * with r-copy randomized GF(2) Razborov-Smolensky polynomials of degree <= r
 * (one-sided error <= 2^{-r}), evaluates all 2^n assignments via 64-bit
 * word-packed Fast Mobius Transform (FMT), and verifies candidate witnesses
 * against the exact circuit.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#define MAX_GATES 4
#define MAX_FANIN 16

typedef struct {
    int n;
    int n1;
    int n2;
    int num_gates;
    int fanin;
    uint32_t lin_mask[MAX_GATES][MAX_FANIN];
    uint8_t  lin_const[MAX_GATES][MAX_FANIN];
    uint32_t planted_witness;
} Circuit;

static inline int parity32(uint32_t x) {
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    x ^= x >> 2;
    x ^= x >> 1;
    return (int)(x & 1U);
}

/* Exact evaluation of depth-3 AC0[2] circuit:
 * C(x) = AND_{g=0..num_gates-1} ( OR_{j=0..fanin-1} (parity(lin_mask[g][j] & x) ^ lin_const[g][j]) )
 * Exact algebraic degree of each OR gate is fanin (8..14), exceeding n2/2.
 */
static int eval_circuit_exact(const Circuit *c, uint32_t x) {
    for (int g = 0; g < c->num_gates; g++) {
        int or_val = 0;
        for (int j = 0; j < c->fanin; j++) {
            int lit = parity32(c->lin_mask[g][j] & x) ^ (int)c->lin_const[g][j];
            if (lit) {
                or_val = 1;
                break;
            }
        }
        if (!or_val) return 0;
    }
    return 1;
}

static void generate_planted_circuit(Circuit *c, int n, int fanin, int num_gates, uint64_t *rng) {
    c->n = n;
    c->n1 = 6; /* 2^6 = 64 assignments packed into one uint64_t word */
    c->n2 = n - c->n1;
    c->num_gates = num_gates;
    c->fanin = fanin;

    uint32_t full_mask = (1U << n) - 1U;
    c->planted_witness = (uint32_t)(splitmix64_next(rng) & full_mask);

    for (int g = 0; g < num_gates; g++) {
        for (int j = 0; j < fanin; j++) {
            uint32_t m = 0;
            while (m == 0) {
                m = (uint32_t)(splitmix64_next(rng) & full_mask);
            }
            c->lin_mask[g][j] = m;
            /* Set constant so that on planted_witness, lit = 0 for j < fanin-1,
               and lit = 1 for j == fanin-1 (sparse witness structure). */
            int p = parity32(m & c->planted_witness);
            if (j == fanin - 1) {
                c->lin_const[g][j] = (uint8_t)(p ^ 1);
            } else {
                c->lin_const[g][j] = (uint8_t)p;
            }
        }
    }
}

/* Word-packed Fast Mobius Transform over n2 inner variables.
 * Evaluates ANF table of size 2^{n2} in parallel across 64 outer assignments.
 */
static void fmt_word_packed(uint64_t *table, int n2, uint64_t *ops_word) {
    uint32_t size = 1U << n2;
    for (int bit = 0; bit < n2; bit++) {
        uint32_t step = 1U << bit;
        for (uint32_t mask = 0; mask < size; mask += (step << 1)) {
            for (uint32_t i = 0; i < step; i++) {
                table[mask + i + step] ^= table[mask + i];
            }
        }
        *ops_word += (uint64_t)(size >> 1);
    }
}

/* Multiply ANF table A (degree <= d_a) by linear form (const_word ^ XOR_{v in inner_mask} y_v)
 * in-place into dst, tracking word operations.
 * Because we only iterate over monomials of degree <= d_a, cost is O(sum_{k=0}^{d_a} C(n2, k) * popcount).
 */
static void multiply_anf_by_linear(
    uint64_t *anf,
    uint64_t *tmp,
    int n2,
    int cur_deg,
    uint32_t inner_mask,
    uint64_t outer_const_word,
    uint64_t *ops_word
) {
    uint32_t size = 1U << n2;
    /* Only copy/touch entries up to degree cur_deg + 1; for clarity and exactness on n2 <= 16,
       we iterate over active monomials of degree <= cur_deg. */
    memset(tmp, 0, size * sizeof(uint64_t));

    /* Extract list of active inner variables in inner_mask */
    int vars[24];
    int nvars = 0;
    for (int v = 0; v < n2; v++) {
        if (inner_mask & (1U << v)) vars[nvars++] = v;
    }

    /* Iterate over all masks of popcount <= cur_deg */
    for (uint32_t m = 0; m < size; m++) {
        if (__builtin_popcount(m) > cur_deg) continue;
        uint64_t val = anf[m];
        if (val == 0) continue;
        /* Constant/outer term */
        tmp[m] ^= (val & outer_const_word);
        *ops_word += 1;
        /* Inner linear terms: y_v * y_m = y_{m | (1<<v)} */
        for (int idx = 0; idx < nvars; idx++) {
            uint32_t nm = m | (1U << vars[idx]);
            tmp[nm] ^= val;
        }
        *ops_word += (uint64_t)nvars;
    }
    memcpy(anf, tmp, size * sizeof(uint64_t));
}

/* Build 64-bit word for outer variables x_0..x_5 (n1 = 6):
 * bit k (0..63) is parity(outer_mask & k) ^ cbit
 */
static uint64_t make_outer_word(uint32_t outer_mask, int cbit) {
    uint64_t w = 0;
    for (uint32_t k = 0; k < 64; k++) {
        int p = parity32(outer_mask & k) ^ cbit;
        if (p) w |= (1ULL << k);
    }
    return w;
}

typedef struct {
    int recovered;
    uint64_t ops_word;
    uint64_t ops_scalar;
    uint64_t candidates_checked;
} TrialResult;

static TrialResult run_rs_fmt_trial(const Circuit *c, int r, uint64_t *rng) {
    TrialResult res;
    res.recovered = 0;
    res.ops_word = 0;
    res.ops_scalar = 0;
    res.candidates_checked = 0;

    int n1 = c->n1;
    int n2 = c->n2;
    uint32_t size = 1U << n2;

    uint64_t *anf = (uint64_t *)calloc(size, sizeof(uint64_t));
    uint64_t *tmp = (uint64_t *)calloc(size, sizeof(uint64_t));
    uint64_t *acc = (uint64_t *)malloc(size * sizeof(uint64_t));
    if (!anf || !tmp || !acc) {
        fprintf(stderr, "Allocation failure\n");
        exit(1);
    }
    memset(acc, 0xFF, size * sizeof(uint64_t)); /* All 1s for top-level AND */

    uint32_t outer_bitmask = (1U << n1) - 1U;

    for (int g = 0; g < c->num_gates; g++) {
        /* Build RS polynomial P_RS(x) = 1 + prod_{t=0..r-1} (1 + XOR_j alpha_{t,j} * lit_{g,j})
         * Degree of P_RS is at most r.
         */
        memset(anf, 0, size * sizeof(uint64_t));
        anf[0] = ~0ULL; /* Start with polynomial 1 */

        for (int t = 0; t < r; t++) {
            uint32_t comb_mask = 0;
            int comb_const = 1; /* +1 for (1 + XOR_j ...) */
            for (int j = 0; j < c->fanin; j++) {
                if (splitmix64_next(rng) & 1ULL) {
                    comb_mask ^= c->lin_mask[g][j];
                    comb_const ^= (int)c->lin_const[g][j];
                }
            }
            uint32_t outer_m = comb_mask & outer_bitmask;
            uint32_t inner_m = comb_mask >> n1;
            uint64_t outer_w = make_outer_word(outer_m, comb_const);
            multiply_anf_by_linear(anf, tmp, n2, t, inner_m, outer_w, &res.ops_word);
        }
        /* Add 1 to constant term: P_RS = 1 + prod */
        anf[0] ^= ~0ULL;
        res.ops_word += 1;

        /* Evaluate P_RS across all 2^n assignments via 64-bit word-packed FMT */
        fmt_word_packed(anf, n2, &res.ops_word);

        /* Intersect with top-level AND accumulator */
        for (uint32_t i = 0; i < size; i++) {
            acc[i] &= anf[i];
        }
        res.ops_word += size;
    }

    /* Verify candidate witnesses against exact circuit */
    int found = 0;
    for (uint32_t y = 0; y < size && !found; y++) {
        uint64_t w = acc[y];
        while (w) {
            int bit = __builtin_ctzll(w);
            w &= (w - 1ULL);
            uint32_t x = (y << n1) | (uint32_t)bit;
            res.candidates_checked += 1;
            /* Exact check cost: num_gates * fanin */
            res.ops_word += (uint64_t)(c->num_gates * c->fanin);
            if (eval_circuit_exact(c, x)) {
                found = 1;
                break;
            }
        }
    }

    res.recovered = found;
    /* Scalar-equivalent ops: 64x word ops for the 64-bit packed FMT/ANF work */
    res.ops_scalar = res.ops_word * 64ULL;

    free(anf);
    free(tmp);
    free(acc);
    return res;
}

int main(void) {
    int ns[4] = {16, 18, 20, 22};
    int fanins[4] = {8, 10, 12, 14}; /* d_exact > n2/2 for all n (n2 = 10, 12, 14, 16) */
    int num_gates = 3;
    int trials_per_cfg = 8;

    uint64_t rng = 0x20261218C4A1ULL;

    printf("{\n");
    printf("  \"pillar\": \"pillar1_razborov_smolensky_poly_sat\",\n");
    printf("  \"num_gates\": %d,\n", num_gates);
    printf("  \"trials_per_config\": %d,\n", trials_per_cfg);
    printf("  \"benchmarks\": [\n");

    int first = 1;
    for (int ni = 0; ni < 4; ni++) {
        int n = ns[ni];
        int d_exact = fanins[ni];
        int n1 = 6;
        int n2 = n - n1;
        double two_n = (double)(1ULL << n);

        Circuit c;
        generate_planted_circuit(&c, n, d_exact, num_gates, &rng);
        /* Verify planted witness satisfies exact circuit */
        int planted_ok = eval_circuit_exact(&c, c.planted_witness);

        for (int r = 1; r <= 4; r++) {
            int rec_count = 0;
            uint64_t sum_ops_word = 0;
            uint64_t sum_ops_scalar = 0;
            uint64_t sum_cands = 0;

            for (int t = 0; t < trials_per_cfg; t++) {
                TrialResult tr = run_rs_fmt_trial(&c, r, &rng);
                rec_count += tr.recovered;
                sum_ops_word += tr.ops_word;
                sum_ops_scalar += tr.ops_scalar;
                sum_cands += tr.candidates_checked;
            }

            double avg_ops_word = (double)sum_ops_word / (double)trials_per_cfg;
            double avg_ops_scalar = (double)sum_ops_scalar / (double)trials_per_cfg;
            double avg_cands = (double)sum_cands / (double)trials_per_cfg;
            double rec_rate = (double)rec_count / (double)trials_per_cfg;
            double c_word = log2(avg_ops_word) / (double)n;
            double c_scalar = log2(avg_ops_scalar) / (double)n;
            double ratio_vs_2n = two_n / avg_ops_word;
            double theo_error_bound = 1.0 - pow(1.0 - pow(2.0, -(double)r), (double)num_gates);

            if (!first) printf(",\n");
            first = 0;
            printf("    {\n");
            printf("      \"n\": %d,\n", n);
            printf("      \"n1\": %d,\n", n1);
            printf("      \"n2\": %d,\n", n2);
            printf("      \"d_exact\": %d,\n", d_exact);
            printf("      \"d_max_exact_fmt\": %d,\n", (n2 / 2) - 1);
            printf("      \"r_copies\": %d,\n", r);
            printf("      \"d_prob\": %d,\n", r);
            printf("      \"planted_verified\": %d,\n", planted_ok);
            printf("      \"witness_recovery_rate\": %.4f,\n", rec_rate);
            printf("      \"theoretical_one_sided_miss_bound\": %.6f,\n", theo_error_bound);
            printf("      \"avg_ops_word\": %.1f,\n", avg_ops_word);
            printf("      \"avg_ops_scalar\": %.1f,\n", avg_ops_scalar);
            printf("      \"avg_candidates_checked\": %.1f,\n", avg_cands);
            printf("      \"two_to_n\": %.0f,\n", two_n);
            printf("      \"ratio_2n_over_ops_word\": %.2f,\n", ratio_vs_2n);
            printf("      \"c_word\": %.5f,\n", c_word);
            printf("      \"c_scalar\": %.5f\n", c_scalar);
            printf("    }");
        }
    }
    printf("\n  ]\n");
    printf("}\n");
    return 0;
}
