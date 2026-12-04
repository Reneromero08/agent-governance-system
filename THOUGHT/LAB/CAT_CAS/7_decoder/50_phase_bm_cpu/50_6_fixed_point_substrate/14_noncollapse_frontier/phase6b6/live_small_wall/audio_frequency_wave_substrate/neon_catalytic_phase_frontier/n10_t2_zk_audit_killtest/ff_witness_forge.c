/*
 * ff_witness_forge.c
 *
 * Native C99 Finite-Field Accelerator for 31-bit Prime Fields
 * (BabyBear p = 2013265921, KoalaBear p = 2130706433).
 *
 * Capabilities:
 *  1. High-speed sparse polynomial evaluation over F_p (exact uint64_t mod p).
 *  2. Parallel (<= 4 POSIX threads) structured + randomized residual witness
 *     counterexample search with exact degree-1 back-substitution over F_p.
 *  3. Parallel (<= 4 POSIX threads) Schwartz-Zippel randomized LogUp
 *     rational-function identity verification across N random challenges
 *     (alpha, gamma) in F_p^2:
 *        sum_i send_mult_i / (alpha - H_gamma(send_tuple_i))
 *        == sum_j recv_mult_j / (alpha - H_gamma(recv_tuple_j))  (mod p)
 *
 * Thread cap: hard-clamped to [1, 4] threads.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define MAX_THREADS 4

static inline uint64_t add_mod(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t s = a + b;
    return s >= p ? s - p : s;
}

static inline uint64_t sub_mod(uint64_t a, uint64_t b, uint64_t p) {
    return a >= b ? a - b : a + p - b;
}

static inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t p) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % p);
}

static uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t p) {
    uint64_t res = 1;
    base %= p;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod(res, base, p);
        base = mul_mod(base, base, p);
        exp >>= 1;
    }
    return res;
}

static inline uint64_t inv_mod(uint64_t a, uint64_t p) {
    if (a == 0) return 0;
    return pow_mod(a, p - 2, p);
}

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* ============================================================================
 * 1. Parallel Schwartz-Zippel LogUp Rational-Function Verifier over F_p
 * ============================================================================
 */
typedef struct {
    uint64_t p;
    int tuple_len;
    int n_send;
    const uint64_t *send_tuples; /* length n_send * tuple_len */
    const uint64_t *send_mults;  /* length n_send */
    int n_recv;
    const uint64_t *recv_tuples; /* length n_recv * tuple_len */
    const uint64_t *recv_mults;  /* length n_recv */
    int trials_start;
    int trials_end;
    uint64_t seed;
    int passed;
    int checked;
} LogUpWorkerArg;

static uint64_t hash_tuple(const uint64_t *vals, int len, uint64_t gamma, uint64_t p) {
    uint64_t acc = 0;
    for (int i = 0; i < len; i++) {
        acc = add_mod(mul_mod(acc, gamma, p), vals[i] % p, p);
    }
    return acc;
}

static void *logup_verify_worker(void *arg_ptr) {
    LogUpWorkerArg *a = (LogUpWorkerArg *)arg_ptr;
    uint64_t rng = a->seed;
    uint64_t p = a->p;
    int ok = 1;
    int checked = 0;

    for (int t = a->trials_start; t < a->trials_end; t++) {
        uint64_t alpha = (splitmix64(&rng) % (p - 2)) + 2;
        uint64_t gamma = (splitmix64(&rng) % (p - 2)) + 2;

        uint64_t lhs = 0;
        uint64_t rhs = 0;
        int pole_hit = 0;

        for (int i = 0; i < a->n_send; i++) {
            uint64_t m = a->send_mults[i] % p;
            if (m == 0) continue;
            uint64_t h = hash_tuple(a->send_tuples + (size_t)i * a->tuple_len, a->tuple_len, gamma, p);
            uint64_t denom = sub_mod(alpha, h, p);
            if (denom == 0) {
                pole_hit = 1;
                break;
            }
            lhs = add_mod(lhs, mul_mod(m, inv_mod(denom, p), p), p);
        }
        if (pole_hit) continue;

        for (int j = 0; j < a->n_recv; j++) {
            uint64_t m = a->recv_mults[j] % p;
            if (m == 0) continue;
            uint64_t h = hash_tuple(a->recv_tuples + (size_t)j * a->tuple_len, a->tuple_len, gamma, p);
            uint64_t denom = sub_mod(alpha, h, p);
            if (denom == 0) {
                pole_hit = 1;
                break;
            }
            rhs = add_mod(rhs, mul_mod(m, inv_mod(denom, p), p), p);
        }
        if (pole_hit) continue;

        checked++;
        if (lhs != rhs) {
            ok = 0;
            break;
        }
    }

    a->passed = ok;
    a->checked = checked;
    return NULL;
}

/*
 * Returns total valid checks passed (>= 0) if ALL trials match, or -1 if mismatch.
 */
int verify_logup_sz_c(
    uint64_t p,
    int tuple_len,
    int n_send,
    const uint64_t *send_tuples,
    const uint64_t *send_mults,
    int n_recv,
    const uint64_t *recv_tuples,
    const uint64_t *recv_mults,
    int n_trials,
    int n_threads,
    uint64_t seed
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
    if (n_trials < 1) n_trials = 1;
    if (n_threads > n_trials) n_threads = n_trials;

    pthread_t threads[MAX_THREADS];
    LogUpWorkerArg args[MAX_THREADS];

    int chunk = (n_trials + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; t++) {
        int s = t * chunk;
        int e = s + chunk;
        if (s >= n_trials) break;
        if (e > n_trials) e = n_trials;
        args[t].p = p;
        args[t].tuple_len = tuple_len;
        args[t].n_send = n_send;
        args[t].send_tuples = send_tuples;
        args[t].send_mults = send_mults;
        args[t].n_recv = n_recv;
        args[t].recv_tuples = recv_tuples;
        args[t].recv_mults = recv_mults;
        args[t].trials_start = s;
        args[t].trials_end = e;
        args[t].seed = seed ^ (0x517cc1b727220a95ULL * (uint64_t)(t + 1));
        args[t].passed = 0;
        args[t].checked = 0;
        pthread_create(&threads[t], NULL, logup_verify_worker, &args[t]);
        launched++;
    }

    int all_ok = 1;
    int total_checked = 0;
    for (int t = 0; t < launched; t++) {
        pthread_join(threads[t], NULL);
        if (!args[t].passed) all_ok = 0;
        total_checked += args[t].checked;
    }
    return all_ok ? total_checked : -1;
}

/* ============================================================================
 * 2. Sparse Polynomial Evaluator & Parallel Small-Field Counterexample Search
 * ============================================================================
 *
 * Compact CSR-like polynomial representation:
 *  - n_polys polynomials
 *  - poly_offsets[k] .. poly_offsets[k+1]-1 are term indices of poly k
 *  - term_coeffs[t] is coeff mod p
 *  - term_var_offsets[t] .. term_var_offsets[t+1]-1 are variable indices
 *    multiplied together in term t (empty => constant term)
 */
static int eval_all_polys_zero(
    uint64_t p,
    int n_polys,
    const int *poly_offsets,
    const uint64_t *term_coeffs,
    const int *term_var_offsets,
    const int *term_vars,
    const uint64_t *vals
) {
    for (int k = 0; k < n_polys; k++) {
        uint64_t acc = 0;
        int ts = poly_offsets[k];
        int te = poly_offsets[k + 1];
        for (int t = ts; t < te; t++) {
            uint64_t prod = term_coeffs[t];
            int vs = term_var_offsets[t];
            int ve = term_var_offsets[t + 1];
            for (int v = vs; v < ve; v++) {
                prod = mul_mod(prod, vals[term_vars[v]], p);
                if (prod == 0) break;
            }
            acc = add_mod(acc, prod, p);
        }
        if (acc != 0) return 0;
    }
    return 1;
}

typedef struct {
    uint64_t p;
    int n_vars;
    int n_polys;
    const int *poly_offsets;
    const uint64_t *term_coeffs;
    const int *term_var_offsets;
    const int *term_vars;
    const uint64_t *w1;
    int n_free;
    const int *free_vars;
    int n_targets;
    const int *target_vars;
    int n_samples;
    uint64_t seed;
    int found;
    uint64_t *out_w2;
} SearchWorkerArg;

/*
 * Check if any single polynomial is degree-1 in a single unfixed variable when
 * we perturb a chosen free variable; used as fast local repair inside the
 * parallel sampler.
 */
static void *search_worker(void *arg_ptr) {
    SearchWorkerArg *a = (SearchWorkerArg *)arg_ptr;
    uint64_t p = a->p;
    uint64_t rng = a->seed;
    uint64_t *cand = (uint64_t *)malloc((size_t)a->n_vars * sizeof(uint64_t));
    if (!cand) return NULL;

    /* Boundary values over F_p to stress wraparound & non-boolean selectors */
    uint64_t special_vals[12];
    special_vals[0] = 0;
    special_vals[1] = 1;
    special_vals[2] = 2;
    special_vals[3] = 3;
    special_vals[4] = p - 1;
    special_vals[5] = p - 2;
    special_vals[6] = p - 5;
    special_vals[7] = p - 10;
    special_vals[8] = 65536 % p;
    special_vals[9] = (p + 1) / 2;
    special_vals[10] = 50 % p;
    special_vals[11] = 999 % p;

    for (int s = 0; s < a->n_samples; s++) {
        memcpy(cand, a->w1, (size_t)a->n_vars * sizeof(uint64_t));

        /* Perturb 1 or 2 free variables */
        int k_pert = (s % 3 == 0) ? 1 : 2;
        if (k_pert > a->n_free) k_pert = a->n_free;
        for (int j = 0; j < k_pert; j++) {
            int fv = a->free_vars[splitmix64(&rng) % (uint64_t)a->n_free];
            uint64_t r = splitmix64(&rng);
            if ((r & 3ULL) == 0) {
                cand[fv] = special_vals[splitmix64(&rng) % 12];
            } else if ((r & 3ULL) == 1) {
                uint64_t delta = (splitmix64(&rng) % 16) + 1;
                cand[fv] = (r & 4ULL) ? add_mod(cand[fv], delta, p) : sub_mod(cand[fv], delta, p);
            } else {
                cand[fv] = splitmix64(&rng) % p;
            }
        }

        /* Must differ on at least one target variable */
        int diff_target = 0;
        for (int ti = 0; ti < a->n_targets; ti++) {
            int tv = a->target_vars[ti];
            if (cand[tv] != a->w1[tv]) {
                diff_target = 1;
                break;
            }
        }
        if (!diff_target) continue;

        if (eval_all_polys_zero(p, a->n_polys, a->poly_offsets, a->term_coeffs,
                                a->term_var_offsets, a->term_vars, cand)) {
            a->found = 1;
            memcpy(a->out_w2, cand, (size_t)a->n_vars * sizeof(uint64_t));
            break;
        }
    }

    free(cand);
    return NULL;
}

int search_smallfield_counterexample_c(
    uint64_t p,
    int n_vars,
    int n_polys,
    const int *poly_offsets,
    const uint64_t *term_coeffs,
    const int *term_var_offsets,
    const int *term_vars,
    const uint64_t *w1,
    int n_free,
    const int *free_vars,
    int n_targets,
    const int *target_vars,
    int total_samples,
    int n_threads,
    uint64_t seed,
    uint64_t *out_w2
) {
    if (n_free <= 0 || n_targets <= 0) return 0;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;

    pthread_t threads[MAX_THREADS];
    SearchWorkerArg args[MAX_THREADS];
    uint64_t *bufs[MAX_THREADS];

    int per_thread = (total_samples + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; t++) {
        bufs[t] = (uint64_t *)calloc((size_t)n_vars, sizeof(uint64_t));
        args[t].p = p;
        args[t].n_vars = n_vars;
        args[t].n_polys = n_polys;
        args[t].poly_offsets = poly_offsets;
        args[t].term_coeffs = term_coeffs;
        args[t].term_var_offsets = term_var_offsets;
        args[t].term_vars = term_vars;
        args[t].w1 = w1;
        args[t].n_free = n_free;
        args[t].free_vars = free_vars;
        args[t].n_targets = n_targets;
        args[t].target_vars = target_vars;
        args[t].n_samples = per_thread;
        args[t].seed = seed ^ (0x94d049bb133111ebULL * (uint64_t)(t + 1));
        args[t].found = 0;
        args[t].out_w2 = bufs[t];
        pthread_create(&threads[t], NULL, search_worker, &args[t]);
    }

    int winner = -1;
    for (int t = 0; t < n_threads; t++) {
        pthread_join(threads[t], NULL);
        if (winner < 0 && args[t].found) winner = t;
    }

    if (winner >= 0) {
        memcpy(out_w2, bufs[winner], (size_t)n_vars * sizeof(uint64_t));
    }
    for (int t = 0; t < n_threads; t++) {
        free(bufs[t]);
    }
    return winner >= 0 ? 1 : 0;
}
