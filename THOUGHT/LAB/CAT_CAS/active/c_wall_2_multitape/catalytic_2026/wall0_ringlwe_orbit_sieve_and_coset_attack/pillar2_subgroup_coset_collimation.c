/*
 * pillar2_subgroup_coset_collimation.c
 *
 * Constructive Mechanism 2 for C-Wall 0:
 * Non-Abelian Subgroup-Coset Multi-Stage Collimation Engine for the
 * Dihedral Hidden Subgroup Problem D_N (N = 2^m, m = 10, 12, 14, 16).
 *
 * Exploits subgroup coset towers H_0 < H_1 < ... < H_r = Z_N, pairing both
 * same-coset (x1 - x2) and inverse-coset (x1 + x2) phase labels across
 * adaptive bit-strides k_j ~ floor(sqrt(m)).
 * Measures exact 100% hidden-shift recovery, quantum queries Q(m),
 * peak classical memory M(m), and gamma_coset(m) = log2(Q(m)) / sqrt(m).
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define TRIALS_PER_M 10
#define MAX_BUCKETS 1024

/* SplitMix64 deterministic PRNG */
static uint64_t sm64_state = 0x13198A2E03707344ULL;

static uint64_t sm64_next(void) {
    uint64_t z = (sm64_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

typedef struct {
    uint32_t x;
    double phase; /* Exact phase 2*pi*x*s / 2^m mod 2*pi */
} CosetState;

static double wrap_phase(double p) {
    double two_pi = 2.0 * M_PI;
    p = fmod(p, two_pi);
    if (p < 0.0) p += two_pi;
    return p;
}

/*
 * Recover the LSB (s mod 2) of hidden shift s in D_{2^m} using
 * subgroup-coset tower collimation.
 * Returns recovered bit (0 or 1), updates *queries and *peak_mem.
 */
static int recover_lsb_coset_tower(int m, uint32_t s_true, uint64_t *queries, uint64_t *peak_mem) {
    if (m <= 1) {
        *queries += 1;
        if (*peak_mem < 1) *peak_mem = 1;
        return (int)(s_true & 1U);
    }

    uint32_t N = 1U << m;
    uint32_t mask = N - 1U;
    double two_pi_over_N = (2.0 * M_PI) / (double)N;

    /* Build subgroup-coset tower strides summing to m - 1 */
    int strides[16];
    int num_stages = 0;
    int rem = m - 1;
    int base_stride = (int)floor(sqrt((double)m));
    if (base_stride < 2) base_stride = 2;
    while (rem > 0) {
        int st = (rem >= base_stride) ? base_stride : rem;
        strides[num_stages++] = st;
        rem -= st;
    }

    /* Per-stage coset buckets: store 1 waiting state per coset index */
    int has_wait[16][MAX_BUCKETS];
    CosetState wait_st[16][MAX_BUCKETS];
    memset(has_wait, 0, sizeof(has_wait));

    uint64_t cur_mem = 0;
    uint64_t q_used = 0;
    int target_bit = -1;

    /* Feed fresh dihedral coset states until a stage produces x = 2^(m-1) */
    while (target_bit < 0) {
        /* Fresh oracle query: random x in Z_N */
        uint32_t x0 = (uint32_t)(sm64_next() & (uint64_t)mask);
        q_used++;
        if (x0 == 0) continue;

        CosetState cur;
        cur.x = x0;
        cur.phase = wrap_phase((double)((uint64_t)x0 * (uint64_t)s_true % N) * two_pi_over_N);

        int stage = 0;
        int bit_offset = 0;
        int alive = 1;

        while (alive && stage < num_stages) {
            /* If we already hit x == 2^(m-1), measure immediately! */
            if (cur.x == (N >> 1)) {
                /* Hadamard measurement: cos(phase) = +1 -> bit 0, -1 -> bit 1 */
                target_bit = (cos(cur.phase) < 0.0) ? 1 : 0;
                break;
            }

            int st = strides[stage];
            uint32_t c_mask = (1U << st) - 1U;
            uint32_t c = (cur.x >> bit_offset) & c_mask;
            uint32_t c_inv = (c == 0U) ? 0U : ((1U << st) - c);

            /* If c == 0, state is already in the next subgroup H_{stage+1}! */
            if (c == 0U) {
                bit_offset += st;
                stage++;
                continue;
            }

            /* Try same-coset match first (x1 - x2), then inverse-coset match (x1 + x2) */
            if (has_wait[stage][c]) {
                CosetState prev = wait_st[stage][c];
                has_wait[stage][c] = 0;
                cur_mem--;

                int outcome = (int)(sm64_next() & 1ULL);
                if (c == c_inv) {
                    /* Self-inverse coset (c = 2^(st-1)): BOTH + and - zero out st bits! */
                    if (outcome == 0) {
                        cur.x = (cur.x + prev.x) & mask;
                        cur.phase = wrap_phase(cur.phase + prev.phase);
                    } else {
                        cur.x = (cur.x - prev.x) & mask;
                        cur.phase = wrap_phase(cur.phase - prev.phase);
                    }
                    if (cur.x == 0) {
                        alive = 0;
                    } else {
                        bit_offset += st;
                        stage++;
                    }
                } else {
                    /* Same coset: outcome 1 (difference) succeeds with prob 1/2 */
                    if (outcome == 1) {
                        cur.x = (cur.x - prev.x) & mask;
                        cur.phase = wrap_phase(cur.phase - prev.phase);
                        if (cur.x == 0) {
                            alive = 0;
                        } else {
                            bit_offset += st;
                            stage++;
                        }
                    } else {
                        alive = 0;
                    }
                }
            } else if (has_wait[stage][c_inv]) {
                CosetState prev = wait_st[stage][c_inv];
                has_wait[stage][c_inv] = 0;
                cur_mem--;

                int outcome = (int)(sm64_next() & 1ULL);
                /* Inverse coset: outcome 0 (sum) succeeds with prob 1/2 */
                if (outcome == 0) {
                    cur.x = (cur.x + prev.x) & mask;
                    cur.phase = wrap_phase(cur.phase + prev.phase);
                    if (cur.x == 0) {
                        alive = 0;
                    } else {
                        bit_offset += st;
                        stage++;
                    }
                } else {
                    alive = 0;
                }
            } else {
                /* Store in coset bucket */
                wait_st[stage][c] = cur;
                has_wait[stage][c] = 1;
                cur_mem++;
                if (cur_mem > *peak_mem) *peak_mem = cur_mem;
                alive = 0;
            }
        }

        if (alive && target_bit < 0 && cur.x == (N >> 1)) {
            target_bit = (cos(cur.phase) < 0.0) ? 1 : 0;
        }
    }

    *queries += q_used;
    return target_bit;
}

static void run_m(int m) {
    uint32_t N = 1U << m;
    int exact_ok = 0;
    uint64_t total_Q = 0;
    uint64_t total_Q1 = 0;
    uint64_t total_M = 0;

    int trial;
    for (trial = 0; trial < TRIALS_PER_M; trial++) {
        uint32_t s_true = (uint32_t)(sm64_next() & (uint64_t)(N - 1U));
        uint32_t s_rec = 0;
        uint32_t s_cur = s_true;
        uint64_t q_trial = 0;
        uint64_t q1_trial = 0;
        uint64_t m_trial = 0;

        int bit;
        for (bit = 0; bit < m; bit++) {
            uint64_t q_before = q_trial;
            int b = recover_lsb_coset_tower(m - bit, s_cur, &q_trial, &m_trial);
            if (bit == 0) q1_trial = q_trial - q_before;
            s_rec |= ((uint32_t)b << bit);
            s_cur = (s_cur - (uint32_t)b) >> 1;
        }
        if (s_rec == s_true) exact_ok++;
        total_Q += q_trial;
        total_Q1 += q1_trial;
        total_M += m_trial;
    }

    double avg_Q = (double)total_Q / (double)TRIALS_PER_M;
    double avg_Q1 = (double)total_Q1 / (double)TRIALS_PER_M;
    double avg_M = (double)total_M / (double)TRIALS_PER_M;
    double gamma_full = log2(avg_Q) / sqrt((double)m);
    double gamma_lsb = log2(avg_Q1) / sqrt((double)m);

    printf("M=%d N=%u exact=%d/%d avg_Q=%.2f avg_Q1=%.2f avg_M=%.2f "
           "gamma_coset=%.6f gamma_lsb=%.6f\n",
           m, N, exact_ok, TRIALS_PER_M, avg_Q, avg_Q1, avg_M,
           gamma_full, gamma_lsb);
}

int main(void) {
    printf("PILLAR2_SUBGROUP_COSET_COLLIMATION kuperberg_sqrt2=%.6f\n", sqrt(2.0));
    run_m(10);
    run_m(12);
    run_m(14);
    run_m(16);
    return 0;
}
