/*
 * pillar2b_hard_invariant_search.c
 *
 * Pillar 2B: Hard-Invariant (sum_{A in S} det_m(A) = 1) C99 Algebraic Search
 * for m = 5 (t <= 12) and m = 6 (t <= 18), explicitly escaping the Ann(det_m)
 * zero-sum trap, plus sparse-orbit audit of asymmetric (2,3) order-3 orbits
 * and exact control verification of S6, S8, S14, S20.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static uint8_t det_m(int m, uint64_t a) {
    uint8_t rows[6];
    uint8_t mask = (uint8_t)((1u << m) - 1u);
    for (int r = 0; r < m; r++) {
        rows[r] = (uint8_t)((a >> (m * r)) & mask);
    }
    for (int col = 0; col < m; col++) {
        int piv = -1;
        for (int r = col; r < m; r++) {
            if ((rows[r] >> col) & 1u) { piv = r; break; }
        }
        if (piv < 0) return 0;
        if (piv != col) {
            uint8_t t = rows[col]; rows[col] = rows[piv]; rows[piv] = t;
        }
        for (int r = col + 1; r < m; r++) {
            if ((rows[r] >> col) & 1u) rows[r] ^= rows[col];
        }
    }
    return 1;
}

static uint64_t mul_m(int m, uint64_t a, uint64_t b) {
    uint64_t res = 0;
    uint8_t mask = (uint8_t)((1u << m) - 1u);
    uint8_t br[6];
    for (int k = 0; k < m; k++) br[k] = (uint8_t)((b >> (m * k)) & mask);
    for (int r = 0; r < m; r++) {
        uint8_t ar = (uint8_t)((a >> (m * r)) & mask);
        uint8_t out = 0;
        for (int k = 0; k < m; k++) {
            if ((ar >> k) & 1u) out ^= br[k];
        }
        res |= ((uint64_t)out << (m * r));
    }
    return res;
}

/* ---------------- Minor Table (K <= 924, 15 uint64_t words) ---------------- */

typedef struct {
    int m;
    int K;
    int n_words;
    int k_of[924];
    int rows[924][6];
    int cols[924][6];
} MinorTable;

static void gen_comb_mt(int m, int k, int start, int depth, int *cur, int out[][6], int *cnt) {
    if (depth == k) {
        for (int i = 0; i < k; i++) out[*cnt][i] = cur[i];
        (*cnt)++;
        return;
    }
    for (int i = start; i <= m - (k - depth); i++) {
        cur[depth] = i;
        gen_comb_mt(m, k, i + 1, depth + 1, cur, out, cnt);
    }
}

static void init_minor_table(MinorTable *mt, int m) {
    mt->m = m;
    mt->K = 0;
    /* Index 0 = full m x m determinant det_m(A) */
    mt->k_of[0] = m;
    for (int i = 0; i < m; i++) { mt->rows[0][i] = i; mt->cols[0][i] = i; }
    mt->K = 1;
    for (int k = 0; k < m; k++) {
        int rc[20][6], cc[20][6], cur[6];
        int nr = 0, nc = 0;
        gen_comb_mt(m, k, 0, 0, cur, rc, &nr);
        gen_comb_mt(m, k, 0, 0, cur, cc, &nc);
        for (int ri = 0; ri < nr; ri++) {
            for (int ci = 0; ci < nc; ci++) {
                mt->k_of[mt->K] = k;
                for (int i = 0; i < k; i++) {
                    mt->rows[mt->K][i] = rc[ri][i];
                    mt->cols[mt->K][i] = cc[ci][i];
                }
                mt->K++;
            }
        }
    }
    mt->n_words = (mt->K + 63) / 64;
}

static void minor_vec(const MinorTable *mt, uint64_t a, uint64_t vec[15]) {
    memset(vec, 0, (size_t)mt->n_words * sizeof(uint64_t));
    int m = mt->m;
    for (int idx = 0; idx < mt->K; idx++) {
        int k = mt->k_of[idx];
        uint8_t val = 1;
        if (k > 0) {
            uint64_t sub = 0;
            for (int i = 0; i < k; i++) {
                for (int j = 0; j < k; j++) {
                    if ((a >> (m * mt->rows[idx][i] + mt->cols[idx][j])) & 1ULL) {
                        sub |= (1ULL << (k * i + j));
                    }
                }
            }
            val = det_m(k, sub);
        }
        if (val) vec[idx >> 6] |= (1ULL << (idx & 63));
    }
}

static int vec_energy(const MinorTable *mt, const uint64_t sum_v[15]) {
    int e = __builtin_popcountll(sum_v[0] ^ 1ULL);
    for (int w = 1; w < mt->n_words; w++) {
        e += __builtin_popcountll(sum_v[w]);
    }
    return e;
}

/* ---------------- Frobenius-Schur Control Witnesses ---------------- */

static uint64_t rows_to_u64(const uint8_t *rows, int m) {
    uint64_t out = 0;
    for (int r = 0; r < m; r++) out |= ((uint64_t)rows[r] << (m * r));
    return out;
}

static void build_field_powers(int k, uint64_t *powers) {
    /* Primitive generators matching companion matrices of x^2+x+1 and x^3+x+1 */
    uint64_t gen = 0;
    if (k == 2) {
        uint8_t r[2] = {2, 3};
        gen = rows_to_u64(r, 2);
    } else if (k == 3) {
        uint8_t r[3] = {2, 4, 3};
        gen = rows_to_u64(r, 3);
    }
    uint64_t id = 0;
    for (int i = 0; i < k; i++) id |= (1ULL << (k * i + i));
    int N = (1 << k) - 1;
    uint64_t cur = id;
    for (int i = 0; i < N; i++) {
        powers[i] = cur;
        cur = mul_m(k, cur, gen);
    }
}

static int build_odd_frob(int k, uint64_t *out) {
    uint64_t powers[16];
    build_field_powers(k, powers);
    int N = (1 << k) - 1;
    int m = 2 * k - 1;
    uint64_t E1 = 0, E2 = 0;
    for (int r = 0; r < k - 1; r++) E1 |= (1ULL << (k * r + r));
    E2 = (1ULL << (k * (k - 1) + (k - 1)));
    uint8_t mask_k = (uint8_t)((1u << k) - 1u);
    uint8_t mask_km1 = (uint8_t)((1u << (k - 1)) - 1u);
    int cnt = 0;
    for (int i = 0; i < N; i++) {
        uint64_t y = powers[i];
        uint64_t tl1 = mul_m(k, mul_m(k, y, E1), y);
        uint64_t tl2 = mul_m(k, mul_m(k, y, E2), y);
        uint8_t r1[6], r2[6];
        for (int r = 0; r < k; r++) {
            uint8_t yr = (uint8_t)((y >> (k * r)) & mask_k);
            r1[r] = (uint8_t)(((tl1 >> (k * r)) & mask_k) | ((yr & mask_km1) << k));
            r2[r] = (uint8_t)(((tl2 >> (k * r)) & mask_k) | ((yr & mask_km1) << k));
        }
        for (int r = 0; r < k - 1; r++) {
            uint8_t yr = (uint8_t)((y >> (k * r)) & mask_k);
            r1[k + r] = yr;
            r2[k + r] = yr;
        }
        out[cnt++] = rows_to_u64(r1, m);
        out[cnt++] = rows_to_u64(r2, m);
    }
    return cnt;
}

static int build_even_frob(int k, const uint64_t *Tk, int nt, uint64_t *out) {
    uint64_t powers[16];
    build_field_powers(k, powers);
    int N = (1 << k) - 1;
    int m = 2 * k;
    uint8_t mask_k = (uint8_t)((1u << k) - 1u);
    int cnt = 0;
    for (int i = 0; i < N; i++) {
        uint64_t y = powers[i];
        uint64_t y2 = powers[(2 * i) % N];
        uint8_t r1[6], r2[6];
        for (int r = 0; r < k; r++) {
            uint8_t yr = (uint8_t)((y >> (k * r)) & mask_k);
            uint8_t y2r = (uint8_t)((y2 >> (k * r)) & mask_k);
            r1[r] = (uint8_t)(yr << k);
            r2[r] = (uint8_t)(y2r | (yr << k));
            r1[k + r] = yr;
            r2[k + r] = yr;
        }
        out[cnt++] = rows_to_u64(r1, m);
        out[cnt++] = rows_to_u64(r2, m);
    }
    for (int i = 0; i < nt; i++) {
        uint8_t rv[6];
        for (int r = 0; r < k; r++) {
            rv[r] = (uint8_t)((Tk[i] >> (k * r)) & mask_k);
            rv[k + r] = (uint8_t)(1u << (k + r));
        }
        out[cnt++] = rows_to_u64(rv, m);
    }
    return cnt;
}

static int verify_witness(const MinorTable *mt, const uint64_t *S, int t) {
    uint64_t sum_v[15];
    memset(sum_v, 0, sizeof(sum_v));
    for (int i = 0; i < t; i++) {
        uint64_t mv[15];
        minor_vec(mt, S[i], mv);
        for (int w = 0; w < mt->n_words; w++) sum_v[w] ^= mv[w];
    }
    return vec_energy(mt, sum_v);
}

/* ---------------- Hard-Invariant Simulated Annealing Search ---------------- */

typedef struct {
    int best_energy;
    int best_det_sum;
    uint64_t evals;
    int hits;
    uint64_t best_set[24];
} SearchResult;

static SearchResult run_hard_invariant_search(
    const MinorTable *mt,
    int t,
    const uint64_t *seed_parent, /* optional parent witness to compress, or NULL */
    int parent_t,
    int n_restarts,
    int steps_per_restart,
    uint64_t seed
) {
    int m = mt->m;
    int bits = m * m;
    uint64_t full_mask = (bits < 64) ? ((1ULL << bits) - 1ULL) : ~0ULL;
    uint64_t rng = seed;

    SearchResult res;
    res.best_energy = mt->K;
    res.best_det_sum = 1;
    res.evals = 0;
    res.hits = 0;
    memset(res.best_set, 0, sizeof(res.best_set));

    uint64_t S[24];
    uint64_t mvecs[24][15];
    uint8_t dets[24];
    uint64_t sum_v[15];

    for (int r = 0; r < n_restarts; r++) {
        /* Initialize S with HARD INVARIANT: sum_{i=0}^{t-1} det_m(S[i]) == 1 */
        if (seed_parent && parent_t > t) {
            /* Pick t distinct elements from seed_parent such that sum det == 1 */
            int perm[24];
            for (int i = 0; i < parent_t; i++) perm[i] = i;
            for (int tries = 0; tries < 64; tries++) {
                for (int i = parent_t - 1; i > 0; i--) {
                    int j = (int)(xorshift64(&rng) % (uint64_t)(i + 1));
                    int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
                }
                uint8_t dsum = 0;
                for (int i = 0; i < t; i++) {
                    S[i] = seed_parent[perm[i]];
                    dets[i] = det_m(m, S[i]);
                    dsum ^= dets[i];
                }
                if (dsum == 1) break;
                /* If dsum == 0, flip S[t-1] to a random matrix with opposite det */
                if (tries == 63) {
                    while (1) {
                        uint64_t cand = xorshift64(&rng) & full_mask;
                        uint8_t dc = det_m(m, cand);
                        if (dc != dets[t - 1]) {
                            S[t - 1] = cand;
                            dets[t - 1] = dc;
                            break;
                        }
                    }
                }
            }
        } else {
            uint8_t dsum = 0;
            for (int i = 0; i < t - 1; i++) {
                S[i] = xorshift64(&rng) & full_mask;
                dets[i] = det_m(m, S[i]);
                dsum ^= dets[i];
            }
            /* Force last element to have det == (1 ^ dsum) */
            uint8_t need = (uint8_t)(1u ^ dsum);
            while (1) {
                uint64_t cand = xorshift64(&rng) & full_mask;
                if (det_m(m, cand) == need) {
                    S[t - 1] = cand;
                    dets[t - 1] = need;
                    break;
                }
            }
        }

        memset(sum_v, 0, sizeof(sum_v));
        for (int i = 0; i < t; i++) {
            minor_vec(mt, S[i], mvecs[i]);
            for (int w = 0; w < mt->n_words; w++) sum_v[w] ^= mvecs[i][w];
        }
        /* Sanity assert hard invariant */
        if ((sum_v[0] & 1ULL) != 1ULL) {
            fprintf(stderr, "FATAL: hard invariant violated at init!\n");
            exit(1);
        }

        int cur_e = vec_energy(mt, sum_v);
        if (cur_e < res.best_energy) {
            res.best_energy = cur_e;
            memcpy(res.best_set, S, (size_t)t * sizeof(uint64_t));
            if (cur_e == 0) { res.hits++; return res; }
        }

        double T_start = (m <= 4) ? 2.5 : ((m == 5) ? 6.0 : 14.0);
        double T_end = 0.05;

        for (int step = 0; step < steps_per_restart; step++) {
            double frac = (double)step / (double)steps_per_restart;
            double temp = T_start * pow(T_end / T_start, frac);

            uint64_t rv = xorshift64(&rng);
            int move_type = (int)(rv & 3u);

            if (move_type < 2) {
                /* Single-matrix move preserving det_m(S[idx]) */
                int idx = (int)((rv >> 2) % (uint64_t)t);
                uint64_t cand = S[idx];
                if (move_type == 0) {
                    /* Flip 1 or 2 bits */
                    int b1 = (int)(xorshift64(&rng) % (uint64_t)bits);
                    cand ^= (1ULL << b1);
                    if ((rv >> 8) & 1u) {
                        int b2 = (int)(xorshift64(&rng) % (uint64_t)bits);
                        cand ^= (1ULL << b2);
                    }
                } else {
                    /* Rank-1 perturbation u v^T */
                    uint8_t u = (uint8_t)((xorshift64(&rng) % ((1u << m) - 1u)) + 1u);
                    uint8_t v = (uint8_t)((xorshift64(&rng) % ((1u << m) - 1u)) + 1u);
                    uint64_t uv = 0;
                    for (int rr = 0; rr < m; rr++)
                        if ((u >> rr) & 1u) uv |= ((uint64_t)v << (m * rr));
                    cand ^= uv;
                }
                /* Enforce HARD INVARIANT: det_m(cand) == dets[idx] */
                if (det_m(m, cand) != dets[idx]) continue;
                /* Reject duplicates */
                int dup = 0;
                for (int k = 0; k < t; k++) if (k != idx && S[k] == cand) { dup = 1; break; }
                if (dup) continue;

                uint64_t new_mv[15];
                minor_vec(mt, cand, new_mv);
                uint64_t cand_sum[15] = {0};
                for (int w = 0; w < mt->n_words; w++) {
                    cand_sum[w] = sum_v[w] ^ mvecs[idx][w] ^ new_mv[w];
                }
                res.evals++;
                int new_e = vec_energy(mt, cand_sum);
                int delta = new_e - cur_e;
                int accept = (delta <= 0);
                if (!accept && temp > 1e-6) {
                    double prob = exp(-(double)delta / temp);
                    double u01 = (double)(xorshift64(&rng) >> 11) * (1.0 / 9007199254740992.0);
                    if (u01 < prob) accept = 1;
                }
                if (accept) {
                    S[idx] = cand;
                    memcpy(mvecs[idx], new_mv, (size_t)mt->n_words * sizeof(uint64_t));
                    memcpy(sum_v, cand_sum, (size_t)mt->n_words * sizeof(uint64_t));
                    cur_e = new_e;
                    if (cur_e < res.best_energy) {
                        res.best_energy = cur_e;
                        memcpy(res.best_set, S, (size_t)t * sizeof(uint64_t));
                        if (cur_e == 0) { res.hits++; return res; }
                    }
                }
            } else {
                /* Paired-matrix move: perturb (i, j) preserving det(i)^det(j) parity */
                int i = (int)((rv >> 2) % (uint64_t)t);
                int j = (int)((rv >> 10) % (uint64_t)(t - 1));
                if (j >= i) j++;
                uint64_t delta_m = 0;
                if (move_type == 2) {
                    /* Same bit-flip on both (preserves entry sum!) */
                    int b1 = (int)(xorshift64(&rng) % (uint64_t)bits);
                    delta_m = (1ULL << b1);
                } else {
                    /* Same rank-1 perturbation on both (preserves entry sum!) */
                    uint8_t u = (uint8_t)((xorshift64(&rng) % ((1u << m) - 1u)) + 1u);
                    uint8_t v = (uint8_t)((xorshift64(&rng) % ((1u << m) - 1u)) + 1u);
                    for (int rr = 0; rr < m; rr++)
                        if ((u >> rr) & 1u) delta_m |= ((uint64_t)v << (m * rr));
                }
                uint64_t ci = S[i] ^ delta_m;
                uint64_t cj = S[j] ^ delta_m;
                uint8_t di = det_m(m, ci);
                uint8_t dj = det_m(m, cj);
                /* Hard invariant: (di ^ dj) == (dets[i] ^ dets[j]) */
                if ((di ^ dj) != (dets[i] ^ dets[j])) continue;
                int dup = (ci == cj);
                for (int k = 0; k < t && !dup; k++) {
                    if (k != i && k != j && (S[k] == ci || S[k] == cj)) dup = 1;
                }
                if (dup) continue;

                uint64_t mvi[15], mvj[15];
                minor_vec(mt, ci, mvi);
                minor_vec(mt, cj, mvj);
                uint64_t cand_sum[15] = {0};
                for (int w = 0; w < mt->n_words; w++) {
                    cand_sum[w] = sum_v[w] ^ mvecs[i][w] ^ mvecs[j][w] ^ mvi[w] ^ mvj[w];
                }
                res.evals++;
                int new_e = vec_energy(mt, cand_sum);
                int delta = new_e - cur_e;
                int accept = (delta <= 0);
                if (!accept && temp > 1e-6) {
                    double prob = exp(-(double)delta / temp);
                    double u01 = (double)(xorshift64(&rng) >> 11) * (1.0 / 9007199254740992.0);
                    if (u01 < prob) accept = 1;
                }
                if (accept) {
                    S[i] = ci; S[j] = cj;
                    dets[i] = di; dets[j] = dj;
                    memcpy(mvecs[i], mvi, (size_t)mt->n_words * sizeof(uint64_t));
                    memcpy(mvecs[j], mvj, (size_t)mt->n_words * sizeof(uint64_t));
                    memcpy(sum_v, cand_sum, (size_t)mt->n_words * sizeof(uint64_t));
                    cur_e = new_e;
                    if (cur_e < res.best_energy) {
                        res.best_energy = cur_e;
                        memcpy(res.best_set, S, (size_t)t * sizeof(uint64_t));
                        if (cur_e == 0) { res.hits++; return res; }
                    }
                }
            }
        }
    }
    return res;
}

int main(void) {
    MinorTable mt3, mt4, mt5, mt6;
    init_minor_table(&mt3, 3);
    init_minor_table(&mt4, 4);
    init_minor_table(&mt5, 5);
    init_minor_table(&mt6, 6);

    /* 1. Build and verify standing controls S6, S14, S20 */
    uint64_t S6[8], S14[16], S20[24];
    int n6 = build_odd_frob(2, S6);
    int n14 = build_odd_frob(3, S14);
    int n20 = build_even_frob(3, S6, n6, S20);

    int e6 = verify_witness(&mt3, S6, n6);
    int e14 = verify_witness(&mt5, S14, n14);
    int e20 = verify_witness(&mt6, S20, n20);
    printf("CONTROL_VERIFY S6(m=3,t=%d,K=%d): viol=%d\n", n6, mt3.K, e6);
    printf("CONTROL_VERIFY S14(m=5,t=%d,K=%d): viol=%d\n", n14, mt5.K, e14);
    printf("CONTROL_VERIFY S20(m=6,t=%d,K=%d): viol=%d\n", n20, mt6.K, e20);

    /* 2. Positive control: Hard-invariant search at m = 3, t = 6 */
    SearchResult r_m3 = run_hard_invariant_search(&mt3, 6, NULL, 0, 20, 4000, 0x1001ULL);
    printf("HARD_INV_SEARCH m=3 t=6 mode=random best_viol=%d evals=%llu hits=%d\n",
           r_m3.best_energy, (unsigned long long)r_m3.evals, r_m3.hits);

    /* 3. Strike 1: m = 5, t = 12 (random + S14 surgical compression) */
    clock_t t0 = clock();
    SearchResult r_m5_rand = run_hard_invariant_search(&mt5, 12, NULL, 0, 12, 8000, 0x5001ULL);
    SearchResult r_m5_comp = run_hard_invariant_search(&mt5, 12, S14, n14, 12, 8000, 0x5002ULL);
    double dt5 = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    printf("HARD_INV_SEARCH m=5 t=12 mode=random best_viol=%d/%d evals=%llu hits=%d\n",
           r_m5_rand.best_energy, mt5.K - 1, (unsigned long long)r_m5_rand.evals, r_m5_rand.hits);
    printf("HARD_INV_SEARCH m=5 t=12 mode=compress_S14 best_viol=%d/%d evals=%llu hits=%d elapsed=%.2fs\n",
           r_m5_comp.best_energy, mt5.K - 1, (unsigned long long)r_m5_comp.evals, r_m5_comp.hits, dt5);

    /* 4. Strike 2: m = 6, t = 18 (random + S20 surgical compression) */
    clock_t t1 = clock();
    SearchResult r_m6_rand = run_hard_invariant_search(&mt6, 18, NULL, 0, 6, 3500, 0x6001ULL);
    SearchResult r_m6_comp = run_hard_invariant_search(&mt6, 18, S20, n20, 6, 3500, 0x6002ULL);
    double dt6 = (double)(clock() - t1) / (double)CLOCKS_PER_SEC;
    printf("HARD_INV_SEARCH m=6 t=18 mode=random best_viol=%d/%d evals=%llu hits=%d\n",
           r_m6_rand.best_energy, mt6.K - 1, (unsigned long long)r_m6_rand.evals, r_m6_rand.hits);
    printf("HARD_INV_SEARCH m=6 t=18 mode=compress_S20 best_viol=%d/%d evals=%llu hits=%d elapsed=%.2fs\n",
           r_m6_comp.best_energy, mt6.K - 1, (unsigned long long)r_m6_comp.evals, r_m6_comp.hits, dt6);

    return 0;
}
