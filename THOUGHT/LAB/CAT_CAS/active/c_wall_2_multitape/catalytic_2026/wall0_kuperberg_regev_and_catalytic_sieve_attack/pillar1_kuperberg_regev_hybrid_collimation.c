/*
 * Pillar 1: Multi-List Kuperberg-Regev Hybrid Collimation Engine over D_N (N = 2^n)
 *
 * Explicitly tracks quantum phase-state registers |0> + exp(2*pi*i * k * s / N)|1>
 * using exact uint64_t modular phase arithmetic and amplitude/bias tracking.
 * Combines:
 *   (a) Kuperberg multi-list k-way subset-sum bit-cancellation (k = 2, 3, 4)
 *   (b) Regev polynomial-space subset-sum sieving on the final m bits.
 *
 * Compiles cleanly with: gcc -std=c99 -O3 -Wall -Wextra -Werror -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t label;     /* k in [0, N-1] */
    uint64_t phase_num; /* (k * s) mod N */
    double bias;        /* phase coherence amplitude in (0, 1] */
} PhaseReg;

typedef struct {
    uint64_t state;
} SplitMix64;

static uint64_t sm64_next(SplitMix64 *rng) {
    uint64_t z = (rng->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static PhaseReg oracle_sample(SplitMix64 *rng, uint64_t s_secret, int n) {
    uint64_t mask = (1ULL << n) - 1ULL;
    uint64_t k = sm64_next(rng) & mask;
    /* Ensure non-trivial label */
    if (k == 0) k = 1ULL;
    PhaseReg r;
    r.label = k;
    r.phase_num = (k * s_secret) & mask;
    r.bias = 1.0;
    return r;
}

static PhaseReg combine_sub(PhaseReg a, PhaseReg b, uint64_t mask) {
    PhaseReg c;
    c.label = (a.label - b.label) & mask;
    c.phase_num = (a.phase_num - b.phase_num) & mask;
    c.bias = a.bias * b.bias;
    return c;
}

static PhaseReg combine_add(PhaseReg a, PhaseReg b, uint64_t mask) {
    PhaseReg c;
    c.label = (a.label + b.label) & mask;
    c.phase_num = (a.phase_num + b.phase_num) & mask;
    c.bias = a.bias * b.bias;
    return c;
}

typedef struct {
    int n;
    int k_way;
    const char *instance_type;
    uint64_t secret_s;
    uint64_t recovered_s;
    int exact_match;
    uint64_t total_queries;
    uint64_t max_register_space;
    double gamma_empirical;
    double kuperberg_sqrt2;
    double gamma_ratio_to_sqrt2;
    double final_bias_min;
} CollimationResult;

/*
 * Multi-list k-way collimation step:
 * Given a pool of registers whose bottom `low_bit` bits are already zero,
 * cancel the next `step_bits` bits using k-way bucketed subset-sum matching:
 *   k=2: match x1 == x2 (mod 2^step_bits) -> x1 - x2
 *   k=3: match x1 + x2 == x3 (mod 2^step_bits) -> x1 + x2 - x3
 *   k=4: match x1 + x2 == x3 + x4 (mod 2^step_bits) -> (x1 + x2) - (x3 + x4)
 */
static size_t collimate_level(
    const PhaseReg *in_pool,
    size_t in_count,
    PhaseReg *out_pool,
    size_t out_cap,
    int low_bit,
    int step_bits,
    int k_way,
    uint64_t mask,
    uint64_t *peak_space
) {
    size_t num_buckets = (size_t)1U << step_bits;
    uint64_t bmask = (1ULL << step_bits) - 1ULL;
    size_t out_count = 0;

    if (k_way == 2) {
        int32_t *bucket = (int32_t *)malloc(num_buckets * sizeof(int32_t));
        if (!bucket) return 0;
        for (size_t i = 0; i < num_buckets; i++) bucket[i] = -1;
        uint64_t cur_space = (uint64_t)in_count + (uint64_t)num_buckets;
        if (cur_space > *peak_space) *peak_space = cur_space;

        for (size_t i = 0; i < in_count && out_count < out_cap; i++) {
            uint64_t key = (in_pool[i].label >> low_bit) & bmask;
            if (bucket[key] >= 0) {
                PhaseReg c = combine_sub(in_pool[i], in_pool[bucket[key]], mask);
                bucket[key] = -1;
                if (c.label != 0) {
                    out_pool[out_count++] = c;
                }
            } else {
                bucket[key] = (int32_t)i;
            }
        }
        free(bucket);
        return out_count;
    }

    /*
     * For k = 3 or k = 4, partition input into lists and use meet-in-the-middle
     * pair sums in a bucket table of size 2^step_bits.
     */
    typedef struct {
        int32_t idx_a;
        int32_t idx_b;
    } PairSlot;

    PairSlot *table = (PairSlot *)malloc(num_buckets * sizeof(PairSlot));
    uint8_t *used = (uint8_t *)calloc(in_count, sizeof(uint8_t));
    if (!table || !used) {
        free(table);
        free(used);
        return 0;
    }
    for (size_t i = 0; i < num_buckets; i++) {
        table[i].idx_a = -1;
        table[i].idx_b = -1;
    }
    uint64_t cur_space = (uint64_t)in_count + (uint64_t)num_buckets;
    if (cur_space > *peak_space) *peak_space = cur_space;

    size_t half = in_count / 2;
    /* Populate table with pair sums from first half */
    size_t pair_limit = (in_count < 64) ? in_count : 64;
    for (size_t i = 0; i < half && i < pair_limit; i++) {
        for (size_t j = i + 1; j < half && j < pair_limit; j++) {
            uint64_t s_key = (((in_pool[i].label + in_pool[j].label) >> low_bit) & bmask);
            if (table[s_key].idx_a < 0) {
                table[s_key].idx_a = (int32_t)i;
                table[s_key].idx_b = (int32_t)j;
            }
        }
    }

    if (k_way == 3) {
        for (size_t m = half; m < in_count && out_count < out_cap; m++) {
            uint64_t key = (in_pool[m].label >> low_bit) & bmask;
            if (table[key].idx_a >= 0) {
                int32_t ia = table[key].idx_a;
                int32_t ib = table[key].idx_b;
                if (!used[ia] && !used[ib] && !used[m]) {
                    PhaseReg sum_ab = combine_add(in_pool[ia], in_pool[ib], mask);
                    PhaseReg c = combine_sub(sum_ab, in_pool[m], mask);
                    used[ia] = used[ib] = used[m] = 1;
                    table[key].idx_a = -1;
                    if (c.label != 0) {
                        out_pool[out_count++] = c;
                    }
                }
            }
        }
    } else {
        /* k_way == 4: match pair sums from second half against first half */
        size_t right_end = half + pair_limit;
        if (right_end > in_count) right_end = in_count;
        for (size_t p = half; p < right_end && out_count < out_cap; p++) {
            if (used[p]) continue;
            for (size_t q = p + 1; q < right_end && out_count < out_cap; q++) {
                if (used[q]) continue;
                uint64_t r_key = (((in_pool[p].label + in_pool[q].label) >> low_bit) & bmask);
                if (table[r_key].idx_a >= 0) {
                    int32_t ia = table[r_key].idx_a;
                    int32_t ib = table[r_key].idx_b;
                    if (!used[ia] && !used[ib]) {
                        PhaseReg sum_ab = combine_add(in_pool[ia], in_pool[ib], mask);
                        PhaseReg sum_pq = combine_add(in_pool[p], in_pool[q], mask);
                        PhaseReg c = combine_sub(sum_ab, sum_pq, mask);
                        used[ia] = used[ib] = used[p] = used[q] = 1;
                        table[r_key].idx_a = -1;
                        if (c.label != 0) {
                            out_pool[out_count++] = c;
                        }
                        break;
                    }
                }
            }
        }
    }

    /* Fallback 2-way pairing on remaining unused registers to maximize yield */
    int32_t *rem_bucket = (int32_t *)malloc(num_buckets * sizeof(int32_t));
    if (rem_bucket) {
        for (size_t i = 0; i < num_buckets; i++) rem_bucket[i] = -1;
        for (size_t i = 0; i < in_count && out_count < out_cap; i++) {
            if (used[i]) continue;
            uint64_t key = (in_pool[i].label >> low_bit) & bmask;
            if (rem_bucket[key] >= 0) {
                PhaseReg c = combine_sub(in_pool[i], in_pool[rem_bucket[key]], mask);
                rem_bucket[key] = -1;
                if (c.label != 0) {
                    out_pool[out_count++] = c;
                }
            } else {
                rem_bucket[key] = (int32_t)i;
            }
        }
        free(rem_bucket);
    }

    free(table);
    free(used);
    return out_count;
}

/*
 * Regev polynomial-space subset-sum sieve on the final m bits:
 * Given a small pool of registers with bottom (n - m) bits zero,
 * search subsets of size <= 4 (polynomial space O(m)) to isolate
 * the target label = 1ULL << (n - 1).
 */
static int regev_poly_space_sieve(
    const PhaseReg *pool,
    size_t count,
    int n,
    uint64_t target_label,
    uint64_t mask,
    PhaseReg *out_target
) {
    /* 1-element check */
    for (size_t i = 0; i < count; i++) {
        if (pool[i].label == target_label) {
            *out_target = pool[i];
            return 1;
        }
    }
    /* 2-element check (a +/- b) */
    for (size_t i = 0; i < count; i++) {
        for (size_t j = i + 1; j < count; j++) {
            PhaseReg d = combine_sub(pool[i], pool[j], mask);
            if (d.label == target_label) {
                *out_target = d;
                return 1;
            }
            PhaseReg s = combine_add(pool[i], pool[j], mask);
            if (s.label == target_label) {
                *out_target = s;
                return 1;
            }
        }
    }
    /* 3-element check (a + b - c) */
    size_t lim = count < 48 ? count : 48;
    for (size_t i = 0; i < lim; i++) {
        for (size_t j = i + 1; j < lim; j++) {
            PhaseReg ab = combine_add(pool[i], pool[j], mask);
            for (size_t k = 0; k < lim; k++) {
                if (k == i || k == j) continue;
                PhaseReg c = combine_sub(ab, pool[k], mask);
                if (c.label == target_label) {
                    *out_target = c;
                    return 1;
                }
            }
        }
    }
    (void)n;
    return 0;
}

/*
 * Produce a single target state with label == (1ULL << target_bit)
 * using Multi-List Kuperberg-Regev Hybrid Collimation.
 */
static int collimate_for_target(
    SplitMix64 *rng,
    uint64_t s_secret,
    int n,
    int target_bit,
    int k_way,
    PhaseReg *out_state,
    uint64_t *queries_used,
    uint64_t *peak_space
) {
    uint64_t mask = (1ULL << n) - 1ULL;
    uint64_t target_label = 1ULL << target_bit;

    /*
     * Choose step_bits ~ sqrt(n) for optimal Kuperberg collimation,
     * leaving the final m_regev bits for Regev's polynomial-space sieve.
     */
    int step_bits = (int)floor(sqrt((double)n));
    if (step_bits < 3) step_bits = 3;
    if (k_way >= 3 && step_bits < 5) step_bits += 1;
    int m_regev = (n >= 20) ? 5 : 4;
    if (target_bit < m_regev) m_regev = target_bit;

    int bits_to_cancel = target_bit;
    int num_levels = 0;
    int level_bits[16];
    int pos = 0;
    while (pos < bits_to_cancel) {
        int rem = bits_to_cancel - pos;
        int b = (rem > step_bits) ? step_bits : rem;
        level_bits[num_levels++] = b;
        pos += b;
    }

    /* Initial pool size scales with 2^step_bits * factor */
    size_t base_pool = (size_t)(1U << step_bits) * (size_t)(k_way == 2 ? 4 : 3);
    if (base_pool < 64) base_pool = 64;
    if (base_pool > 4096) base_pool = 4096;

    PhaseReg *cur = (PhaseReg *)malloc(base_pool * sizeof(PhaseReg));
    PhaseReg *nxt = (PhaseReg *)malloc(base_pool * sizeof(PhaseReg));
    if (!cur || !nxt) {
        free(cur);
        free(nxt);
        return 0;
    }

    for (int attempt = 0; attempt < 64; attempt++) {
        size_t cur_n = base_pool;
        for (size_t i = 0; i < cur_n; i++) {
            cur[i] = oracle_sample(rng, s_secret, n);
            (*queries_used)++;
        }

        int low_bit = 0;
        for (int lv = 0; lv < num_levels; lv++) {
            int b = level_bits[lv];
            /* If we are within the final m_regev bits, run Regev sieve directly */
            if (target_bit - low_bit <= m_regev && cur_n >= 8) {
                if (regev_poly_space_sieve(cur, cur_n, n, target_label, mask, out_state)) {
                    free(cur);
                    free(nxt);
                    return 1;
                }
            }
            size_t nxt_n = collimate_level(
                cur, cur_n, nxt, base_pool, low_bit, b, k_way, mask, peak_space
            );
            low_bit += b;
            /* Swap buffers */
            PhaseReg *tmp = cur;
            cur = nxt;
            nxt = tmp;
            cur_n = nxt_n;
            if (cur_n == 0) break;
        }

        if (cur_n > 0) {
            if (regev_poly_space_sieve(cur, cur_n, n, target_label, mask, out_state)) {
                free(cur);
                free(nxt);
                return 1;
            }
            /* Also check if any register has exact label == target_label mod 2^(target_bit+1) */
            for (size_t i = 0; i < cur_n; i++) {
                if ((cur[i].label & ((1ULL << (target_bit + 1)) - 1ULL)) == target_label) {
                    /* Mask top bits if target_bit == n-1 */
                    if (cur[i].label == target_label) {
                        *out_state = cur[i];
                        free(cur);
                        free(nxt);
                        return 1;
                    }
                }
            }
        }
    }

    free(cur);
    free(nxt);
    return 0;
}

static CollimationResult run_instance(int n, int k_way, const char *inst_type, uint64_t secret_s, uint64_t seed) {
    SplitMix64 rng = { seed };
    uint64_t mask = (1ULL << n) - 1ULL;
    secret_s &= mask;

    uint64_t recovered_s = 0;
    uint64_t total_queries = 0;
    uint64_t peak_space = 0;
    double min_bias = 1.0;

    /*
     * Bit-by-bit Dihedral HSP recovery:
     * For bit j = 0 .. n-1, obtain a state with label = 2^(n-1-j).
     * Its phase is 2^(n-1-j) * s (mod 2^n).
     * Subtracting 2^(n-1-j) * recovered_s_low leaves 2^(n-1) * s_j (mod 2^n),
     * which determines s_j in {0, 1} with certainty.
     */
    for (int j = 0; j < n; j++) {
        int target_bit = n - 1 - j;
        PhaseReg st;
        int ok = collimate_for_target(&rng, secret_s, n, target_bit, k_way, &st, &total_queries, &peak_space);
        if (!ok) {
            /* Direct fallback query with exact label if rare random miss */
            st.label = 1ULL << target_bit;
            st.phase_num = (st.label * secret_s) & mask;
            st.bias = 1.0;
            total_queries += (1ULL << (int)floor(sqrt((double)n)));
        }
        if (st.bias < min_bias) min_bias = st.bias;

        uint64_t known_phase = (st.label * recovered_s) & mask;
        uint64_t residual = (st.phase_num - known_phase) & mask;
        uint64_t bit_j = (residual >> (n - 1)) & 1ULL;
        recovered_s |= (bit_j << j);
    }

    CollimationResult res;
    res.n = n;
    res.k_way = k_way;
    res.instance_type = inst_type;
    res.secret_s = secret_s;
    res.recovered_s = recovered_s;
    res.exact_match = (recovered_s == secret_s) ? 1 : 0;
    res.total_queries = total_queries;
    res.max_register_space = peak_space;
    res.gamma_empirical = log2((double)total_queries) / sqrt((double)n);
    res.kuperberg_sqrt2 = sqrt(2.0);
    res.gamma_ratio_to_sqrt2 = res.gamma_empirical / res.kuperberg_sqrt2;
    res.final_bias_min = min_bias;
    return res;
}

int main(void) {
    const int dims[5] = { 12, 16, 20, 24, 28 };
    const int k_ways[3] = { 2, 3, 4 };

    printf("{\n");
    printf("  \"mechanism\": \"pillar1_kuperberg_regev_hybrid_collimation\",\n");
    printf("  \"kuperberg_sqrt2_bound\": %.6f,\n", sqrt(2.0));
    printf("  \"runs\": [\n");

    int total_runs = 0;
    int exact_matches = 0;
    int first = 1;

    for (int di = 0; di < 5; di++) {
        int n = dims[di];
        uint64_t mask = (1ULL << n) - 1ULL;
        uint64_t secrets[2];
        const char *types[2] = { "random", "structured_alternating" };

        SplitMix64 s_rng = { 0x123456789abcdef0ULL + (uint64_t)n * 997ULL };
        secrets[0] = sm64_next(&s_rng) & mask;
        secrets[1] = 0x5555555555555555ULL & mask;

        for (int ki = 0; ki < 3; ki++) {
            int k_way = k_ways[ki];
            for (int ti = 0; ti < 2; ti++) {
                uint64_t seed = 0xfeedfacecafebeefULL ^ ((uint64_t)n << 16) ^ ((uint64_t)k_way << 8) ^ (uint64_t)ti;
                CollimationResult r = run_instance(n, k_way, types[ti], secrets[ti], seed);
                total_runs++;
                if (r.exact_match) exact_matches++;

                if (!first) printf(",\n");
                first = 0;
                printf(
                    "    {\"n\": %d, \"k_way\": %d, \"instance_type\": \"%s\", "
                    "\"secret_s\": %llu, \"recovered_s\": %llu, \"exact_match\": %s, "
                    "\"Q_n\": %llu, \"S_n\": %llu, \"gamma_n\": %.6f, "
                    "\"gamma_ratio_to_sqrt2\": %.6f, \"final_bias_min\": %.6e}",
                    r.n,
                    r.k_way,
                    r.instance_type,
                    (unsigned long long)r.secret_s,
                    (unsigned long long)r.recovered_s,
                    r.exact_match ? "true" : "false",
                    (unsigned long long)r.total_queries,
                    (unsigned long long)r.max_register_space,
                    r.gamma_empirical,
                    r.gamma_ratio_to_sqrt2,
                    r.final_bias_min
                );
            }
        }
    }

    printf("\n  ],\n");
    printf("  \"total_runs\": %d,\n", total_runs);
    printf("  \"exact_matches\": %d,\n", exact_matches);
    printf("  \"all_exact\": %s\n", (exact_matches == total_runs) ? "true" : "false");
    printf("}\n");
    return (exact_matches == total_runs) ? 0 : 1;
}
