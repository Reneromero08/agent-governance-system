/*
 * pillar1_kuperberg_dhsp_collimation.c
 *
 * Exact Kuperberg-style collimation sieve on Dihedral HSP D_N (N = 2^k,
 * k = 8, 10, 12, 14, 16). Tracks modular coset-state phase tuples
 * (x, phase) where phase = (x * s) mod N represents the relative phase
 * of |0> + exp(2*pi*i * x * s / N)|1>. Pairing logic inspects ONLY x
 * (never s or phase). On each collision of an r-bit slice (r ~ sqrt(k)),
 * a fair coin simulates the measurement outcome b in {0, 1} yielding
 * (x_1 - x_2, phase_1 - phase_2) mod N or (x_1 + x_2, phase_1 + phase_2)
 * mod N. Reaching x = N/2 exposes the LSB of the shifted hidden slope s.
 * Iterating over all k bits recovers the full hidden slope s exactly.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror pillar1_kuperberg_dhsp_collimation.c -o pillar1_kuperberg_dhsp_collimation -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t x;
    uint64_t phase; /* Equal to (x * s) mod N; used ONLY at final bit readout */
} CosetState;

typedef struct {
    uint64_t state;
} SplitMix64;

static uint64_t sm64_next(SplitMix64 *rng) {
    uint64_t z = (rng->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t query_coset_oracle(SplitMix64 *rng, uint64_t s, uint64_t n_mod, uint64_t *queries) {
    (*queries)++;
    (void)s;
    return sm64_next(rng) & (n_mod - 1ULL);
}

/*
 * Kuperberg bit-clearing stage sieve to produce one state with x == 2^(m-1)
 * over modulus N_m = 2^m. Uses r = floor(sqrt(m)) bits per stage (clamped to
 * [2, 6] for clean bucket tables in C99). Each stage maintains a hash/direct
 * bucket array indexed by the target r-bit slice of x.
 *
 * Returns 1 if a state with x == half was produced (bit_out receives the
 * recovered LSB of s), 0 otherwise (caller retries with fresh batch).
 */
typedef struct {
    CosetState *items;
    size_t count;
    size_t cap;
} StateList;

static void list_init(StateList *lst, size_t cap) {
    lst->items = (CosetState *)malloc(cap * sizeof(CosetState));
    lst->count = 0;
    lst->cap = cap;
    if (lst->items == NULL) {
        fprintf(stderr, "Allocation failed\n");
        exit(1);
    }
}

static void list_push(StateList *lst, CosetState st) {
    if (lst->count == lst->cap) {
        size_t new_cap = (lst->cap == 0) ? 256 : (lst->cap * 2);
        CosetState *tmp = (CosetState *)realloc(lst->items, new_cap * sizeof(CosetState));
        if (tmp == NULL) {
            fprintf(stderr, "Reallocation failed\n");
            exit(1);
        }
        lst->items = tmp;
        lst->cap = new_cap;
    }
    lst->items[lst->count++] = st;
}

static void list_free(StateList *lst) {
    free(lst->items);
    lst->items = NULL;
    lst->count = 0;
    lst->cap = 0;
}

/*
 * Exact stage-by-stage Kuperberg collimation for finding the LSB of s mod 2^m.
 * At stage j clearing bits [lo, lo + r):
 *   We pair two states sharing the same r-bit slice (slice1 == slice2) and
 *   simulate the measurement outcome b in {0, 1}:
 *     b == 0 -> x' = (x1 - x2) mod N_m (clears the r-bit slice!)
 *     b == 1 -> x' = (x1 + x2) mod N_m (discarded unless slice is 0 or 2^(r-1))
 *   This mirrors Kuperberg's 50% survival rate per matched pair without ever
 *   peeking at the secret s or the phase register.
 */
static uint64_t recover_lsb_kuperberg(
    SplitMix64 *rng,
    uint64_t s_shifted,
    int m,
    uint64_t *queries_out,
    uint64_t *pairs_out,
    uint64_t *survivals_out
) {
    uint64_t n_mod = (1ULL << m);
    uint64_t half = (1ULL << (m - 1));
    uint64_t mask = n_mod - 1ULL;

    int r = (int)floor(sqrt((double)m));
    if (r < 2) {
        r = 2;
    }
    if (r > 6) {
        r = 6;
    }

    int target_bits = m - 1;
    int num_stages = (target_bits + r - 1) / r;
    if (num_stages < 1) {
        num_stages = 1;
    }

    /* Fresh pool size calibrated to yield >= 1 surviving state at x == half */
    size_t init_pool = (size_t)ceil(pow(2.0, (double)r + 1.0) * (double)num_stages);
    if (init_pool < 64) {
        init_pool = 64;
    }

    for (int attempt = 0; attempt < 200; attempt++) {
        StateList cur;
        list_init(&cur, init_pool);
        for (size_t i = 0; i < init_pool; i++) {
            uint64_t x = query_coset_oracle(rng, s_shifted, n_mod, queries_out);
            CosetState st;
            st.x = x;
            st.phase = (x * s_shifted) & mask;
            list_push(&cur, st);
        }

        int lo = 0;
        for (int stg = 0; stg < num_stages; stg++) {
            int width = r;
            if (lo + width > target_bits) {
                width = target_bits - lo;
            }
            if (width <= 0) {
                break;
            }
            size_t num_buckets = (size_t)(1ULL << width);
            uint64_t slice_mask = (1ULL << width) - 1ULL;

            /* One pending slot per bucket for online collimation pairing */
            CosetState *slot = (CosetState *)calloc(num_buckets, sizeof(CosetState));
            unsigned char *occ = (unsigned char *)calloc(num_buckets, 1);
            if (slot == NULL || occ == NULL) {
                fprintf(stderr, "Bucket allocation failed\n");
                exit(1);
            }

            StateList next;
            list_init(&next, cur.count / 2 + 16);

            for (size_t i = 0; i < cur.count; i++) {
                CosetState st = cur.items[i];
                uint64_t slice = (st.x >> lo) & slice_mask;

                /* Zero slice already satisfies stage invariant */
                if (slice == 0) {
                    list_push(&next, st);
                    continue;
                }

                if (!occ[slice]) {
                    slot[slice] = st;
                    occ[slice] = 1;
                } else {
                    CosetState prev = slot[slice];
                    occ[slice] = 0;
                    (*pairs_out)++;

                    /* Fair coin simulates quantum measurement outcome */
                    uint64_t b = sm64_next(rng) & 1ULL;
                    CosetState comb;
                    if (b == 0) {
                        comb.x = (prev.x - st.x) & mask;
                        comb.phase = (prev.phase - st.phase) & mask;
                    } else {
                        comb.x = (prev.x + st.x) & mask;
                        comb.phase = (prev.phase + st.phase) & mask;
                    }

                    uint64_t new_slice = (comb.x >> lo) & slice_mask;
                    if (new_slice == 0) {
                        (*survivals_out)++;
                        list_push(&next, comb);
                    }
                }
            }

            free(slot);
            free(occ);
            list_free(&cur);
            cur = next;
            lo += width;
        }

        /* Search surviving states for x == half (all lower m-1 bits zero, MSB=1) */
        for (size_t i = 0; i < cur.count; i++) {
            if (cur.items[i].x == half) {
                uint64_t bit = (cur.items[i].phase >> (m - 1)) & 1ULL;
                list_free(&cur);
                return bit;
            }
        }
        list_free(&cur);
    }

    fprintf(stderr, "Failed to recover LSB at m=%d within retry bound\n", m);
    exit(1);
}

static uint64_t recover_full_slope(
    SplitMix64 *rng,
    uint64_t s_true,
    int k,
    uint64_t *queries_out,
    uint64_t *pairs_out,
    uint64_t *survivals_out
) {
    uint64_t s_hat = 0;
    uint64_t s_cur = s_true;
    for (int bit_idx = 0; bit_idx < k; bit_idx++) {
        int m = k - bit_idx;
        if (m == 1) {
            /* Single-bit direct Hadamard readout at x = 1 */
            (*queries_out)++;
            uint64_t last_bit = s_cur & 1ULL;
            s_hat |= (last_bit << bit_idx);
            break;
        }
        uint64_t b = recover_lsb_kuperberg(rng, s_cur, m, queries_out, pairs_out, survivals_out);
        s_hat |= (b << bit_idx);
        s_cur = (s_cur - b) >> 1;
    }
    return s_hat;
}

int main(void) {
    const int ks[] = {8, 10, 12, 14, 16};
    const int num_k = (int)(sizeof(ks) / sizeof(ks[0]));
    const int trials = 3;
    const double q_ringlwe = 12289.0;
    const double log2_q = log2(q_ringlwe);
    const int lift_dims[] = {16, 32, 64, 128, 256, 512, 1024};
    const int num_lift = (int)(sizeof(lift_dims) / sizeof(lift_dims[0]));

    SplitMix64 rng;
    rng.state = 0x51a7c3d9e1b2f401ULL;

    printf("{\n");
    printf("  \"pillar\": \"pillar1_kuperberg_dhsp_collimation\",\n");
    printf("  \"asymptotic_kuperberg_gamma\": %.6f,\n", sqrt(2.0));
    printf("  \"dhsp_sweeps\": [\n");

    int total_runs = 0;
    int total_recovered = 0;
    double min_gamma = 1e9;
    double max_gamma = 0.0;

    for (int ik = 0; ik < num_k; ik++) {
        int k = ks[ik];
        uint64_t n_mod = (1ULL << k);
        uint64_t mask = n_mod - 1ULL;
        int r_stage = (int)floor(sqrt((double)k));
        if (r_stage < 2) {
            r_stage = 2;
        }

        uint64_t sum_q = 0;
        uint64_t sum_pairs = 0;
        uint64_t sum_surv = 0;
        int ok = 0;

        for (int t = 0; t < trials; t++) {
            /* Full-bit odd hidden slope s in [1, N-1] */
            uint64_t s_true = ((sm64_next(&rng) & mask) | 1ULL);
            uint64_t q_cnt = 0;
            uint64_t p_cnt = 0;
            uint64_t sv_cnt = 0;
            uint64_t s_hat = recover_full_slope(&rng, s_true, k, &q_cnt, &p_cnt, &sv_cnt);
            if (s_hat == s_true) {
                ok++;
                total_recovered++;
            }
            total_runs++;
            sum_q += q_cnt;
            sum_pairs += p_cnt;
            sum_surv += sv_cnt;
        }

        double avg_q = (double)sum_q / (double)trials;
        double log2_q_emp = log2(avg_q);
        double gamma_emp = log2_q_emp / sqrt((double)k);
        double classical_bday_log2 = (double)k / 2.0;
        double classical_bday = pow(2.0, classical_bday_log2);
        double log2_ratio_vs_bday = classical_bday_log2 - log2_q_emp;

        if (gamma_emp < min_gamma) {
            min_gamma = gamma_emp;
        }
        if (gamma_emp > max_gamma) {
            max_gamma = gamma_emp;
        }

        printf("    {\n");
        printf("      \"k\": %d,\n", k);
        printf("      \"N\": %llu,\n", (unsigned long long)n_mod);
        printf("      \"r_bits_per_stage\": %d,\n", r_stage);
        printf("      \"trials\": %d,\n", trials);
        printf("      \"exact_recovered\": %d,\n", ok);
        printf("      \"recovery_rate\": %.4f,\n", (double)ok / (double)trials);
        printf("      \"avg_queries_Q\": %.2f,\n", avg_q);
        printf("      \"log2_Q\": %.4f,\n", log2_q_emp);
        printf("      \"gamma_emp_log2Q_over_sqrtk\": %.4f,\n", gamma_emp);
        printf("      \"classical_birthday_2_pow_k2\": %.2f,\n", classical_bday);
        printf("      \"classical_birthday_log2\": %.4f,\n", classical_bday_log2);
        printf("      \"log2_ratio_bday_over_Q\": %.4f,\n", log2_ratio_vs_bday);
        printf("      \"avg_pairs\": %.2f,\n", (double)sum_pairs / (double)trials);
        printf("      \"avg_survivals\": %.2f,\n", (double)sum_surv / (double)trials);
        printf("      \"survival_rate\": %.4f\n",
               (sum_pairs > 0) ? ((double)sum_surv / (double)sum_pairs) : 0.0);
        printf("    }%s\n", (ik + 1 < num_k) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"total_runs\": %d,\n", total_runs);
    printf("  \"total_recovered\": %d,\n", total_recovered);
    printf("  \"overall_recovery_rate\": %.4f,\n", (double)total_recovered / (double)total_runs);
    printf("  \"min_gamma_emp\": %.4f,\n", min_gamma);
    printf("  \"max_gamma_emp\": %.4f,\n", max_gamma);

    /* Classical state-vector / coherent-amplitude simulation cost when lifting to N = q^n */
    printf("  \"ringlwe_lift_q12289_cost\": [\n");
    for (int i = 0; i < num_lift; i++) {
        int n = lift_dims[i];
        double log2_N = (double)n * log2_q;
        /* Dihedral group D_N has 2*N elements; complex128 amplitude = 16 bytes -> +5 bits */
        double log2_statevec_bytes = log2_N + 5.0;
        double log2_kup_quantum_q = sqrt(2.0 * log2_N);
        double kup_quantum_exp_per_n = log2_kup_quantum_q / (double)n;
        double log2_classical_sim_ops = log2_kup_quantum_q + log2_N;
        double classical_sim_exp_per_n = log2_classical_sim_ops / (double)n;
        printf("    {\n");
        printf("      \"n\": %d,\n", n);
        printf("      \"q\": 12289,\n");
        printf("      \"log2_N_qn\": %.4f,\n", log2_N);
        printf("      \"log2_classical_statevec_bytes\": %.4f,\n", log2_statevec_bytes);
        printf("      \"log2_kuperberg_quantum_queries\": %.4f,\n", log2_kup_quantum_q);
        printf("      \"kuperberg_quantum_exp_over_n\": %.6f,\n", kup_quantum_exp_per_n);
        printf("      \"log2_classical_coherent_sim_ops\": %.4f,\n", log2_classical_sim_ops);
        printf("      \"classical_coherent_sim_exp_over_n\": %.6f\n", classical_sim_exp_per_n);
        printf("    }%s\n", (i + 1 < num_lift) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");

    return (total_recovered == total_runs) ? 0 : 1;
}
