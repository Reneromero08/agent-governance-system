/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Group Algebra F_2[M_m(F_2)] Leap)
 * CORE_TARGET: Pillar 3 -- Low-Filtration / Differential-Operator Guided C99 Witness Search for m=5 (t=10,12) and m=6 (t=16,18) Enforcing d(S)>=2 (Zero-Sum Paired-Differential Moves), Low-Affine-Dimension Subspaces, and Surgical S14/S20 Compression
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXM 6
#define MAXT 24
#define MAX_MINORS 924
#define MAX_WORDS 15

/* ---- Fast xorshift64* PRNG ---- */

typedef struct {
    uint64_t s;
} Rng;

static inline uint64_t rng_next(Rng *r) {
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 2685821657736338717ULL;
}

/* ---- Independent F_2 det for verification ---- */

static int det_f2_rows(const uint8_t *rows, int n) {
    uint8_t a[MAXM];
    for (int i = 0; i < n; i++) a[i] = rows[i];
    for (int col = 0; col < n; col++) {
        uint8_t bit = (uint8_t)(1u << col);
        int piv = -1;
        for (int r = col; r < n; r++) {
            if (a[r] & bit) { piv = r; break; }
        }
        if (piv < 0) return 0;
        if (piv != col) { uint8_t tmp = a[col]; a[col] = a[piv]; a[piv] = tmp; }
        uint8_t pv = a[col];
        for (int r = col + 1; r < n; r++) {
            if (a[r] & bit) a[r] ^= pv;
        }
    }
    return 1;
}

/* ---- Precomputed Laplace-DP Minor Engine ---- */

typedef struct {
    int m;
    int num_minors;
    int num_words;
    int minor_k[MAX_MINORS];
    int minor_rmask[MAX_MINORS];
    int minor_cmask[MAX_MINORS];
    int pair_to_id[64][64];
    int target_id; /* id of the full m x m minor */
} MinorEngine;

static void init_minor_engine(MinorEngine *eng, int m) {
    memset(eng, 0, sizeof(*eng));
    eng->m = m;
    int full = 1 << m;
    for (int r = 0; r < 64; r++) {
        for (int c = 0; c < 64; c++) eng->pair_to_id[r][c] = -1;
    }
    int id = 0;
    for (int k = 0; k <= m; k++) {
        for (int rm = 0; rm < full; rm++) {
            if (__builtin_popcount((unsigned)rm) != k) continue;
            for (int cm = 0; cm < full; cm++) {
                if (__builtin_popcount((unsigned)cm) != k) continue;
                eng->minor_k[id] = k;
                eng->minor_rmask[id] = rm;
                eng->minor_cmask[id] = cm;
                eng->pair_to_id[rm][cm] = id;
                if (k == m) eng->target_id = id;
                id++;
            }
        }
    }
    eng->num_minors = id;
    eng->num_words = (id + 63) / 64;
}

/* Compute all C(2m,m) minors of a single matrix A via Laplace DP in ~0.2-1.0 us */
static void compute_mat_minors(const MinorEngine *eng, uint64_t mat, uint64_t *out_bits) {
    int m = eng->m;
    uint8_t rows[MAXM];
    uint8_t rmask_full = (uint8_t)((1u << m) - 1u);
    for (int r = 0; r < m; r++) rows[r] = (uint8_t)((mat >> (r * m)) & rmask_full);

    uint8_t dp[64][64];
    dp[0][0] = 1;

    for (int w = 0; w < eng->num_words; w++) out_bits[w] = 0ULL;
    out_bits[0] |= 1ULL; /* id 0 is k=0 empty minor = 1 */

    for (int id = 1; id < eng->num_minors; id++) {
        int rm = eng->minor_rmask[id];
        int cm = eng->minor_cmask[id];
        int r0 = __builtin_ctz((unsigned)rm);
        int sub_rm = rm ^ (1 << r0);
        uint8_t row_bits = rows[r0] & (uint8_t)cm;
        uint8_t val = 0;
        while (row_bits) {
            int c0 = __builtin_ctz((unsigned)row_bits);
            row_bits &= (uint8_t)(row_bits - 1);
            val ^= dp[sub_rm][cm ^ (1 << c0)];
        }
        dp[rm][cm] = val;
        if (val) out_bits[id >> 6] |= (1ULL << (id & 63));
    }
}

/* ---- Build S14 (m=5) and S20 (m=6) for Surgical Compression ---- */

static void mat_mul_f2(const uint8_t *A, const uint8_t *B, uint8_t *C, int k) {
    for (int r = 0; r < k; r++) {
        uint8_t row = 0;
        for (int c = 0; c < k; c++) {
            uint8_t v = 0;
            for (int t = 0; t < k; t++) v ^= (uint8_t)(((A[r] >> t) & 1u) & ((B[t] >> c) & 1u));
            if (v) row |= (uint8_t)(1u << c);
        }
        C[r] = row;
    }
}

static uint64_t rows_to_u64(const uint8_t *rows, int m) {
    uint64_t x = 0;
    for (int r = 0; r < m; r++) x |= ((uint64_t)rows[r]) << (r * m);
    return x;
}

static void build_s14(uint64_t out[14]) {
    static const uint8_t gen3[3] = {2, 4, 3};
    uint8_t pw[7][3];
    pw[0][0] = 1; pw[0][1] = 2; pw[0][2] = 4;
    for (int i = 1; i < 7; i++) mat_mul_f2(pw[i - 1], gen3, pw[i], 3);
    uint8_t E1[3] = {1, 2, 0}, E2[3] = {0, 0, 4};
    int idx = 0;
    for (int i = 0; i < 7; i++) {
        uint8_t t1[3], tl1[3], t2[3], tl2[3];
        mat_mul_f2(pw[i], E1, t1, 3); mat_mul_f2(t1, pw[i], tl1, 3);
        mat_mul_f2(pw[i], E2, t2, 3); mat_mul_f2(t2, pw[i], tl2, 3);
        uint8_t r1[5], r2[5];
        for (int r = 0; r < 3; r++) {
            r1[r] = (uint8_t)(tl1[r] | ((pw[i][r] & 3u) << 3));
            r2[r] = (uint8_t)(tl2[r] | ((pw[i][r] & 3u) << 3));
        }
        for (int r = 0; r < 2; r++) {
            r1[3 + r] = pw[i][r];
            r2[3 + r] = pw[i][r];
        }
        out[idx++] = rows_to_u64(r1, 5);
        out[idx++] = rows_to_u64(r2, 5);
    }
}

static void build_s6(uint64_t out[6]) {
    static const uint8_t gen2[2] = {2, 3};
    uint8_t pw[3][2];
    pw[0][0] = 1; pw[0][1] = 2;
    for (int i = 1; i < 3; i++) mat_mul_f2(pw[i - 1], gen2, pw[i], 2);
    uint8_t E1[2] = {1, 0}, E2[2] = {0, 2};
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        uint8_t t1[2], tl1[2], t2[2], tl2[2];
        mat_mul_f2(pw[i], E1, t1, 2); mat_mul_f2(t1, pw[i], tl1, 2);
        mat_mul_f2(pw[i], E2, t2, 2); mat_mul_f2(t2, pw[i], tl2, 2);
        uint8_t r1[3], r2[3];
        for (int r = 0; r < 2; r++) {
            r1[r] = (uint8_t)(tl1[r] | ((pw[i][r] & 1u) << 2));
            r2[r] = (uint8_t)(tl2[r] | ((pw[i][r] & 1u) << 2));
        }
        r1[2] = pw[i][0];
        r2[2] = pw[i][0];
        out[idx++] = rows_to_u64(r1, 3);
        out[idx++] = rows_to_u64(r2, 3);
    }
}

static void build_s20(uint64_t out[20]) {
    static const uint8_t gen3[3] = {2, 4, 3};
    uint8_t pw[7][3];
    pw[0][0] = 1; pw[0][1] = 2; pw[0][2] = 4;
    for (int i = 1; i < 7; i++) mat_mul_f2(pw[i - 1], gen3, pw[i], 3);
    int idx = 0;
    for (int i = 0; i < 7; i++) {
        const uint8_t *y = pw[i];
        const uint8_t *y2 = pw[(2 * i) % 7];
        uint8_t r1[6], r2[6];
        for (int r = 0; r < 3; r++) {
            r1[r] = (uint8_t)(y[r] << 3);
            r2[r] = (uint8_t)(y2[r] | (y[r] << 3));
            r1[3 + r] = y[r];
            r2[3 + r] = y[r];
        }
        out[idx++] = rows_to_u64(r1, 6);
        out[idx++] = rows_to_u64(r2, 6);
    }
    uint64_t s6[6];
    build_s6(s6);
    for (int j = 0; j < 6; j++) {
        uint8_t rv[6];
        for (int r = 0; r < 3; r++) {
            rv[r] = (uint8_t)((s6[j] >> (3 * r)) & 7u);
            rv[3 + r] = (uint8_t)(1u << (3 + r));
        }
        out[idx++] = rows_to_u64(rv, 6);
    }
}

/* ---- Independent Full Verification (All Minors + 1,000,000 Random B) ---- */

static int full_verify_candidate(const MinorEngine *eng, const uint64_t *S, int t, Rng *rng) {
    /* Distinctness */
    for (int i = 0; i < t; i++) {
        for (int j = i + 1; j < t; j++) {
            if (S[i] == S[j]) return 0;
        }
    }
    /* Exhaustive minor check */
    uint64_t sum_bits[MAX_WORDS] = {0};
    for (int i = 0; i < t; i++) {
        uint64_t mb[MAX_WORDS];
        compute_mat_minors(eng, S[i], mb);
        for (int w = 0; w < eng->num_words; w++) sum_bits[w] ^= mb[w];
    }
    sum_bits[eng->target_id >> 6] ^= (1ULL << (eng->target_id & 63));
    for (int w = 0; w < eng->num_words; w++) {
        if (sum_bits[w] != 0ULL) return 0;
    }
    /* 1,000,000 random B verification */
    int m = eng->m;
    uint64_t mask = (m * m == 64) ? ~0ULL : ((1ULL << (m * m)) - 1ULL);
    uint8_t rmask = (uint8_t)((1u << m) - 1u);
    for (int trial = 0; trial < 1000000; trial++) {
        uint64_t B = rng_next(rng) & mask;
        int parity = 0;
        for (int i = 0; i < t; i++) {
            uint64_t M = S[i] ^ B;
            uint8_t rows[MAXM];
            for (int r = 0; r < m; r++) rows[r] = (uint8_t)((M >> (r * m)) & rmask);
            parity ^= det_f2_rows(rows, m);
        }
        if (parity != 1) return 0;
    }
    return 1;
}

/* ---- Zero-Sum Paired-Differential Guided Search ---- */

typedef struct {
    int best_viol;
    int best_by_k[MAXM + 1];
    uint64_t evals;
    int hits;
    uint64_t best_S[MAXT];
} SearchStats;

static uint64_t random_rank1(int m, Rng *rng) {
    uint8_t mask = (uint8_t)((1u << m) - 1u);
    uint8_t u = 0, v = 0;
    while (u == 0) u = (uint8_t)(rng_next(rng) & mask);
    while (v == 0) v = (uint8_t)(rng_next(rng) & mask);
    uint64_t M = 0;
    for (int r = 0; r < m; r++) {
        if ((u >> r) & 1u) M |= ((uint64_t)v) << (r * m);
    }
    return M;
}

static int count_viol(const MinorEngine *eng, const uint64_t *cur_err) {
    int v = 0;
    for (int w = 0; w < eng->num_words; w++) v += __builtin_popcountll(cur_err[w]);
    return v;
}

static void record_by_k(const MinorEngine *eng, const uint64_t *cur_err, int out_by_k[MAXM + 1]) {
    for (int k = 0; k <= eng->m; k++) out_by_k[k] = 0;
    for (int id = 0; id < eng->num_minors; id++) {
        if ((cur_err[id >> 6] >> (id & 63)) & 1ULL) {
            out_by_k[eng->minor_k[id]]++;
        }
    }
}

static int has_dup(const uint64_t *S, int t, int skip1, int skip2, uint64_t v1, uint64_t v2) {
    if (v1 == v2) return 1;
    for (int k = 0; k < t; k++) {
        if (k == skip1 || k == skip2) continue;
        if (S[k] == v1 || S[k] == v2) return 1;
    }
    return 0;
}

static void run_sa_restart(
    const MinorEngine *eng, uint64_t *S, int t,
    int steps, double t_start, double t_end,
    const uint64_t *sub_basis, int sub_dim,
    Rng *rng, SearchStats *stats
) {
    int m = eng->m;
    int Nbits = m * m;
    uint64_t mat_minor[MAXT][MAX_WORDS];
    uint64_t cur_err[MAX_WORDS] = {0};

    for (int i = 0; i < t; i++) {
        compute_mat_minors(eng, S[i], mat_minor[i]);
        for (int w = 0; w < eng->num_words; w++) cur_err[w] ^= mat_minor[i][w];
    }
    cur_err[eng->target_id >> 6] ^= (1ULL << (eng->target_id & 63));
    int cur_v = count_viol(eng, cur_err);

    if (cur_v < stats->best_viol) {
        stats->best_viol = cur_v;
        record_by_k(eng, cur_err, stats->best_by_k);
        memcpy(stats->best_S, S, (size_t)t * sizeof(uint64_t));
    }

    double log_ratio = log(t_end / t_start);

    for (int step = 0; step < steps; step++) {
        /* Choose pair (i, j) for zero-sum paired-differential move A_i ^= delta, A_j ^= delta */
        uint64_t r1 = rng_next(rng);
        int i = (int)(r1 % (uint64_t)t);
        int j = (int)((r1 >> 16) % (uint64_t)(t - 1));
        if (j >= i) j++;

        uint64_t delta = 0;
        if (sub_dim > 0 && step < (steps / 2)) {
            /* Subspace-preserving differential move */
            int b1 = (int)((r1 >> 32) % (uint64_t)sub_dim);
            delta = sub_basis[b1];
            if ((r1 >> 48) & 1ULL) {
                int b2 = (int)((r1 >> 40) % (uint64_t)sub_dim);
                delta ^= sub_basis[b2];
            }
            if (delta == 0) delta = sub_basis[0];
        } else {
            int mode = (int)((r1 >> 32) & 7ULL);
            if (mode <= 3) {
                /* Single-bit flip */
                int bit = (int)((r1 >> 40) % (uint64_t)Nbits);
                delta = 1ULL << bit;
            } else if (mode <= 5) {
                /* Rank-1 outer product flip */
                delta = random_rank1(m, rng);
            } else {
                /* 2-bit flip */
                int b1 = (int)((r1 >> 40) % (uint64_t)Nbits);
                int b2 = (int)((r1 >> 48) % (uint64_t)Nbits);
                delta = (1ULL << b1) ^ (1ULL << b2);
                if (delta == 0) delta = 1ULL << b1;
            }
        }

        uint64_t ni = S[i] ^ delta;
        uint64_t nj = S[j] ^ delta;
        if (has_dup(S, t, i, j, ni, nj)) continue;

        uint64_t new_mi[MAX_WORDS], new_mj[MAX_WORDS], prop_err[MAX_WORDS];
        compute_mat_minors(eng, ni, new_mi);
        compute_mat_minors(eng, nj, new_mj);
        stats->evals++;

        int new_v = 0;
        for (int w = 0; w < eng->num_words; w++) {
            prop_err[w] = cur_err[w] ^ mat_minor[i][w] ^ new_mi[w] ^ mat_minor[j][w] ^ new_mj[w];
            new_v += __builtin_popcountll(prop_err[w]);
        }

        int accept = 0;
        if (new_v <= cur_v) {
            accept = 1;
        } else {
            double frac = (double)step / (double)steps;
            double temp = t_start * exp(log_ratio * frac);
            double prob = exp((double)(cur_v - new_v) / temp);
            double u = (double)(rng_next(rng) >> 11) * (1.0 / 9007199254740992.0);
            if (u < prob) accept = 1;
        }

        if (accept) {
            S[i] = ni;
            S[j] = nj;
            memcpy(mat_minor[i], new_mi, (size_t)eng->num_words * sizeof(uint64_t));
            memcpy(mat_minor[j], new_mj, (size_t)eng->num_words * sizeof(uint64_t));
            memcpy(cur_err, prop_err, (size_t)eng->num_words * sizeof(uint64_t));
            cur_v = new_v;

            if (cur_v < stats->best_viol) {
                stats->best_viol = cur_v;
                record_by_k(eng, cur_err, stats->best_by_k);
                memcpy(stats->best_S, S, (size_t)t * sizeof(uint64_t));
                if (cur_v == 0) {
                    if (full_verify_candidate(eng, S, t, rng)) {
                        stats->hits++;
                        return;
                    }
                }
            }
        }
    }
}

static void init_zero_sum_random(int m, int t, uint64_t *S, Rng *rng) {
    uint64_t mask = (1ULL << (m * m)) - 1ULL;
    while (1) {
        uint64_t xr = 0;
        for (int i = 0; i < t - 1; i++) {
            S[i] = rng_next(rng) & mask;
            xr ^= S[i];
        }
        S[t - 1] = xr;
        int ok = 1;
        for (int i = 0; i < t && ok; i++)
            for (int j = i + 1; j < t; j++)
                if (S[i] == S[j]) ok = 0;
        if (ok) return;
    }
}

static void init_low_aff_subspace(int m, int t, int sub_dim, uint64_t *S, uint64_t *basis, Rng *rng) {
    uint64_t mask = (1ULL << (m * m)) - 1ULL;
    for (int b = 0; b < sub_dim; b++) {
        basis[b] = (b < sub_dim / 2) ? random_rank1(m, rng) : (rng_next(rng) & mask);
    }
    while (1) {
        uint64_t xr = 0;
        for (int i = 0; i < t - 1; i++) {
            uint64_t c = rng_next(rng) & ((1ULL << sub_dim) - 1ULL);
            uint64_t v = 0;
            for (int b = 0; b < sub_dim; b++) if ((c >> b) & 1ULL) v ^= basis[b];
            S[i] = v;
            xr ^= v;
        }
        S[t - 1] = xr;
        int ok = 1;
        for (int i = 0; i < t && ok; i++)
            for (int j = i + 1; j < t; j++)
                if (S[i] == S[j]) ok = 0;
        if (ok) return;
    }
}

static void init_surgical_compress(const uint64_t *src, int src_t, int dst_t, int m, uint64_t *S, Rng *rng) {
    /* Drop (src_t - dst_t + 2) matrices from src and replace with 2 matrices having identical XOR sum */
    int drop_cnt = src_t - dst_t + 2;
    uint64_t mask = (1ULL << (m * m)) - 1ULL;
    int perm[MAXT];
    for (int i = 0; i < src_t; i++) perm[i] = i;
    for (int i = src_t - 1; i > 0; i--) {
        int j = (int)(rng_next(rng) % (uint64_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    uint64_t drop_xor = 0;
    for (int i = 0; i < drop_cnt; i++) drop_xor ^= src[perm[i]];
    int idx = 0;
    for (int i = drop_cnt; i < src_t; i++) S[idx++] = src[perm[i]];

    while (1) {
        uint64_t p = rng_next(rng) & mask;
        uint64_t q = p ^ drop_xor;
        if (p == q) continue;
        int ok = 1;
        for (int i = 0; i < idx; i++) if (S[i] == p || S[i] == q) ok = 0;
        if (ok) {
            S[idx++] = p;
            S[idx++] = q;
            return;
        }
    }
}

static void print_stats(const char *label, int m, int t, const SearchStats *st) {
    printf("%-28s m=%d t=%2d: best_viol=%3d/%3d, by_k=[",
           label, m, t, st->best_viol, (m == 5) ? 252 : 924);
    for (int k = 0; k <= m; k++) {
        printf("%d%s", st->best_by_k[k], (k < m) ? "," : "");
    }
    printf("], evals=%llu, verified_hits=%d\n", (unsigned long long)st->evals, st->hits);
    if (st->hits > 0) {
        printf("NEW_WITNESS_HEX %s:", label);
        for (int i = 0; i < t; i++) printf(" 0x%llx", (unsigned long long)st->best_S[i]);
        printf("\n");
    }
}

static void run_target_suite(int m, int t, const uint64_t *champ, int champ_t, int sub_dim,
                             int restarts_each, int steps_each, uint64_t seed) {
    MinorEngine eng;
    init_minor_engine(&eng, m);
    Rng rng = {seed};
    uint64_t S[MAXT], basis[16];

    double t_start = (m == 5) ? 8.0 : 20.0;
    double t_end = 0.25;

    /* Strategy A: Zero-sum paired-differential random starts */
    SearchStats stA;
    memset(&stA, 0, sizeof(stA));
    stA.best_viol = eng.num_minors + 1;
    for (int r = 0; r < restarts_each && stA.hits == 0; r++) {
        init_zero_sum_random(m, t, S, &rng);
        run_sa_restart(&eng, S, t, steps_each, t_start, t_end, NULL, 0, &rng, &stA);
    }
    char lbl[64];
    snprintf(lbl, sizeof(lbl), "m%d_t%d_paired_diff_rand", m, t);
    print_stats(lbl, m, t, &stA);

    /* Strategy B: Low-affine-dimension subspace starts */
    SearchStats stB;
    memset(&stB, 0, sizeof(stB));
    stB.best_viol = eng.num_minors + 1;
    for (int r = 0; r < restarts_each && stB.hits == 0; r++) {
        init_low_aff_subspace(m, t, sub_dim, S, basis, &rng);
        run_sa_restart(&eng, S, t, steps_each, t_start, t_end, basis, sub_dim, &rng, &stB);
    }
    snprintf(lbl, sizeof(lbl), "m%d_t%d_low_aff_dim%d", m, t, sub_dim);
    print_stats(lbl, m, t, &stB);

    /* Strategy C: Surgical L_S(d)-preserving compression of S14/S20 */
    SearchStats stC;
    memset(&stC, 0, sizeof(stC));
    stC.best_viol = eng.num_minors + 1;
    for (int r = 0; r < restarts_each && stC.hits == 0; r++) {
        init_surgical_compress(champ, champ_t, t, m, S, &rng);
        run_sa_restart(&eng, S, t, steps_each, t_start * 0.6, t_end, NULL, 0, &rng, &stC);
    }
    snprintf(lbl, sizeof(lbl), "m%d_t%d_surgical_compress", m, t);
    print_stats(lbl, m, t, &stC);
}

int main(void) {
    uint64_t S14[14], S20[20];
    build_s14(S14);
    build_s20(S20);

    /* Sanity check S14 and S20 with the Laplace minor engine */
    MinorEngine eng5, eng6;
    init_minor_engine(&eng5, 5);
    init_minor_engine(&eng6, 6);
    Rng vrng = {0x20261217cafe1234ULL};
    int ok14 = full_verify_candidate(&eng5, S14, 14, &vrng);
    int ok20 = full_verify_candidate(&eng6, S20, 20, &vrng);
    printf("=== PILLAR 3: DIFFERENTIAL-OPERATOR GUIDED SEARCH (d(S)>=2 HARD INVARIANT) ===\n");
    printf("Control check: S14 (m=5,t=14, 252 minors + 1M B)=%s, S20 (m=6,t=20, 924 minors + 1M B)=%s\n\n",
           ok14 ? "PASS" : "FAIL", ok20 ? "PASS" : "FAIL");

    /* m=5, t=12 and t=10 */
    run_target_suite(5, 12, S14, 14, 8, 24, 120000, 0x512202612170001ULL);
    run_target_suite(5, 10, S14, 14, 7, 20, 100000, 0x510202612170002ULL);

    /* m=6, t=18 and t=16 */
    run_target_suite(6, 18, S20, 20, 10, 12, 60000, 0x618202612170003ULL);
    run_target_suite(6, 16, S20, 20, 9, 10, 50000, 0x616202612170004ULL);

    return 0;
}
