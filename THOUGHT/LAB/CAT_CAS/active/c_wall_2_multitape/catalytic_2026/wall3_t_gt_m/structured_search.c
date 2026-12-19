#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Fast PRNG: xoshiro256** */
static uint64_t rng_s[4];
static inline uint64_t rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}
static uint64_t rng_next(void) {
    const uint64_t result = rotl(rng_s[1] * 5, 7) * 9;
    const uint64_t t = rng_s[1] << 17;
    rng_s[2] ^= rng_s[0];
    rng_s[3] ^= rng_s[1];
    rng_s[1] ^= rng_s[2];
    rng_s[0] ^= rng_s[3];
    rng_s[2] ^= t;
    rng_s[3] = rotl(rng_s[3], 45);
    return result;
}
static void rng_seed(uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        rng_s[i] = z ^ (z >> 31);
    }
}

static inline int popcnt32(uint32_t x) { return __builtin_popcount(x); }
static inline int popcnt64(uint64_t x) { return __builtin_popcountll(x); }

static inline uint64_t tt_to_anf(uint64_t tt, int m) {
    if (m >= 1) tt ^= (tt & 0x5555555555555555ULL) << 1;
    if (m >= 2) tt ^= (tt & 0x3333333333333333ULL) << 2;
    if (m >= 3) tt ^= (tt & 0x0F0F0F0F0F0F0F0FULL) << 4;
    if (m >= 4) tt ^= (tt & 0x00FF00FF00FF00FFULL) << 8;
    if (m >= 5) tt ^= (tt & 0x0000FFFF0000FFFFULL) << 16;
    if (m >= 6) tt ^= (tt & 0x00000000FFFFFFFFULL) << 32;
    return tt;
}

static int enum_subsets_k(int s, int k, uint32_t *out) {
    if (k == 0) { out[0] = 0; return 1; }
    if (k > s) return 0;
    int cnt = 0;
    uint32_t comb = (1U << k) - 1U;
    uint32_t limit = 1U << s;
    while (comb < limit) {
        out[cnt++] = comb;
        uint32_t c = comb & (~comb + 1U);
        uint32_t r = comb + c;
        comb = (((r ^ comb) >> 2) / c) | r;
    }
    return cnt;
}

typedef struct {
    int neq, nwords, rank;
    uint64_t *basis;
    uint8_t *has_pivot;
} ColBasis;

static void cb_init(ColBasis *B, int neq) {
    B->neq = neq;
    B->nwords = (neq + 63) / 64;
    B->basis = (uint64_t *)calloc((size_t)neq * (size_t)B->nwords, sizeof(uint64_t));
    B->has_pivot = (uint8_t *)calloc((size_t)neq, sizeof(uint8_t));
    B->rank = 0;
}
static void cb_reset(ColBasis *B) {
    memset(B->has_pivot, 0, (size_t)B->neq);
    B->rank = 0;
}
static void cb_free(ColBasis *B) {
    free(B->basis);
    free(B->has_pivot);
}
static int cb_insert(ColBasis *B, uint64_t *vec) {
    int nw = B->nwords;
    for (int w = 0; w < nw; w++) {
        uint64_t bits = vec[w];
        while (bits) {
            int b = __builtin_ctzll(bits);
            int idx = (w << 6) + b;
            if (B->has_pivot[idx]) {
                const uint64_t *prow = B->basis + (size_t)idx * (size_t)nw;
                for (int k = w; k < nw; k++) vec[k] ^= prow[k];
                bits = vec[w];
            } else {
                uint64_t *prow = B->basis + (size_t)idx * (size_t)nw;
                memcpy(prow, vec, (size_t)nw * sizeof(uint64_t));
                B->has_pivot[idx] = 1;
                B->rank++;
                return 1;
            }
        }
    }
    return 0;
}

/* Reduce unit vector e_{target_idx} modulo B; return Hamming weight of residual (0 == SAT!). */
static int cb_target_residual(const ColBasis *B, int target_idx, uint64_t *tmp) {
    int nw = B->nwords;
    memset(tmp, 0, (size_t)nw * sizeof(uint64_t));
    tmp[target_idx >> 6] = 1ULL << (target_idx & 63);
    int wt = 0;
    for (int w = target_idx >> 6; w < nw; w++) {
        uint64_t bits = tmp[w];
        while (bits) {
            int b = __builtin_ctzll(bits);
            int idx = (w << 6) + b;
            if (B->has_pivot[idx]) {
                const uint64_t *prow = B->basis + (size_t)idx * (size_t)nw;
                for (int k = w; k < nw; k++) tmp[k] ^= prow[k];
                bits = tmp[w];
            } else {
                wt++;
                bits &= bits - 1;
            }
        }
    }
    return wt;
}

typedef struct {
    int m, s, d_min, d_max, neq, target_idx, nS;
    int *T_offset;
    uint8_t *U_idx[16];
    int U_cnt[16];
    uint32_t *S_list;
} PolyLayout;

static void layout_init(PolyLayout *L, int m, int s, int d_min, int d_max) {
    L->m = m; L->s = s; L->d_min = d_min; L->d_max = d_max;
    int xmax = 1 << m;
    for (int mu = 1; mu <= m; mu++) {
        L->U_idx[mu] = (uint8_t *)malloc((size_t)xmax);
        memset(L->U_idx[mu], 255, (size_t)xmax);
        int cnt = 0;
        for (int u = 1; u < xmax; u++) {
            if (popcnt32((uint32_t)u) <= mu) L->U_idx[mu][u] = (uint8_t)cnt++;
        }
        L->U_cnt[mu] = cnt;
    }
    int dom = 1 << s;
    L->T_offset = (int *)malloc((size_t)dom * sizeof(int));
    for (int i = 0; i < dom; i++) L->T_offset[i] = -1;
    uint32_t *tmp = (uint32_t *)malloc((size_t)dom * sizeof(uint32_t));
    int eq = 0;
    for (int k = 0; k < d_max; k++) {
        int mu = d_max - k;
        if (mu > m) mu = m;
        int cnt = enum_subsets_k(s, k, tmp);
        for (int i = 0; i < cnt; i++) {
            L->T_offset[tmp[i]] = eq;
            eq += L->U_cnt[mu];
        }
    }
    L->neq = eq;
    int mu0 = (d_max > m) ? m : d_max;
    L->target_idx = L->T_offset[0] + (int)L->U_idx[mu0][(1 << m) - 1];
    L->S_list = (uint32_t *)malloc((size_t)dom * sizeof(uint32_t));
    int nS = 0;
    for (int k = d_min; k <= d_max; k++) nS += enum_subsets_k(s, k, L->S_list + nS);
    L->nS = nS;
    free(tmp);
}
static void layout_free(PolyLayout *L) {
    for (int mu = 1; mu <= L->m; mu++) free(L->U_idx[mu]);
    free(L->T_offset);
    free(L->S_list);
}

static void add_matrix_to_basis(const PolyLayout *L, ColBasis *B, const uint32_t *A_cols, uint64_t *vec) {
    int m = L->m, s = L->s, d_max = L->d_max, nw = B->nwords;
    uint64_t row_tt[24];
    int xmax = 1 << m;
    for (int i = 0; i < s; i++) {
        uint64_t tt = 0;
        for (int x = 1; x < xmax; x++) {
            int parity = 0;
            for (int c = 0; c < m; c++) {
                if (((x >> c) & 1) && ((A_cols[c] >> i) & 1U)) parity ^= 1;
            }
            if (parity) tt |= (1ULL << x);
        }
        row_tt[i] = tt;
    }
    uint64_t all_ones = (xmax == 64) ? ~0ULL : ((1ULL << xmax) - 1ULL);
    for (int si = 0; si < L->nS; si++) {
        uint32_t S = L->S_list[si];
        int degS = popcnt32(S), bits[16], nb = 0;
        uint32_t tmpS = S;
        while (tmpS) { bits[nb++] = __builtin_ctz(tmpS); tmpS &= tmpS - 1; }
        memset(vec, 0, (size_t)nw * sizeof(uint64_t));
        int sub_max = 1 << nb;
        uint64_t prod[64];
        prod[0] = all_ones;
        for (int mask = 1; mask < sub_max; mask++) {
            int lsb = __builtin_ctz(mask);
            prod[mask] = prod[mask ^ (1 << lsb)] & row_tt[bits[lsb]];
            uint64_t anf = tt_to_anf(prod[mask], m);
            uint32_t D = 0;
            int mm = mask;
            while (mm) { D |= (1U << bits[__builtin_ctz(mm)]); mm &= mm - 1; }
            uint32_t T = S ^ D;
            int mu = d_max - (degS - popcnt32(D));
            if (mu > m) mu = m;
            int base = L->T_offset[T];
            const uint8_t *uidx = L->U_idx[mu];
            uint64_t a = anf & ~1ULL;
            while (a) {
                int u = __builtin_ctzll(a);
                int idx = base + (int)uidx[u];
                vec[idx >> 6] ^= (1ULL << (idx & 63));
                a &= a - 1;
            }
        }
        cb_insert(B, vec);
    }
}

static int eval_tuple(const PolyLayout *L, ColBasis *B, const uint32_t A[][16], int ncall, uint64_t *vec, uint64_t *tmp) {
    cb_reset(B);
    for (int j = 0; j < ncall; j++) add_matrix_to_basis(L, B, A[j], vec);
    return cb_target_residual(B, L->target_idx, tmp);
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s m s t mode iters seed\n", argv[0]);
        fprintf(stderr, "  mode: 0=zero-sum random, 1=sparse/block random, 2=hill-climb (restarts=iters)\n");
        return 1;
    }
    int m = atoi(argv[1]);
    int s = atoi(argv[2]);
    int t = atoi(argv[3]);
    int mode = atoi(argv[4]);
    int iters = atoi(argv[5]);
    uint64_t seed = (uint64_t)strtoull(argv[6], NULL, 10);
    rng_seed(seed);

    int ncall = t - 1;
    PolyLayout L;
    layout_init(&L, m, s, 1, m);
    ColBasis B;
    cb_init(&B, L.neq);
    uint64_t *vec = (uint64_t *)malloc((size_t)B.nwords * sizeof(uint64_t));
    uint64_t *tmp = (uint64_t *)malloc((size_t)B.nwords * sizeof(uint64_t));

    uint32_t A[64][16];
    uint32_t mask = (1U << s) - 1U;
    int sat = 0, best_res = 999999;

    if (mode == 0) {
        /* Zero-sum random: A[0] = I_m, A[ncall-1] = XOR_{j=0}^{ncall-2} A[j] (or subset of size 3, 5, ncall) */
        for (int it = 0; it < iters; it++) {
            for (int i = 0; i < m; i++) A[0][i] = (1U << i);
            int zlen = (it % 3 == 0 && ncall >= 3) ? 3 : ((it % 3 == 1 && ncall >= 5) ? 5 : ncall);
            for (int j = 1; j < ncall; j++) {
                if (j == zlen - 1) {
                    for (int i = 0; i < m; i++) {
                        uint32_t x = 0;
                        for (int k = 0; k < zlen - 1; k++) x ^= A[k][i];
                        A[j][i] = x;
                    }
                } else {
                    for (int i = 0; i < m; i++) A[j][i] = (uint32_t)(rng_next() & mask);
                }
            }
            int res = eval_tuple(&L, &B, A, ncall, vec, tmp);
            if (res < best_res) best_res = res;
            if (res == 0) {
                sat++;
                printf("FOUND_SAT mode=0 m=%d s=%d t=%d it=%d:", m, s, t, it);
                for (int j = 0; j < ncall; j++) {
                    printf(" [");
                    for (int i = 0; i < m; i++) printf("%u%s", A[j][i], (i+1<m)?",":"");
                    printf("]");
                }
                printf("\n");
                break;
            }
        }
    } else if (mode == 1) {
        /* Sparse / low-weight columns (weight 1 or 2 per column) */
        for (int it = 0; it < iters; it++) {
            for (int i = 0; i < m; i++) A[0][i] = (1U << i);
            for (int j = 1; j < ncall; j++) {
                for (int i = 0; i < m; i++) {
                    int w = 1 + (int)(rng_next() % 2);
                    uint32_t col = 0;
                    for (int b = 0; b < w; b++) col ^= (1U << (rng_next() % (uint64_t)s));
                    A[j][i] = col;
                }
            }
            int res = eval_tuple(&L, &B, A, ncall, vec, tmp);
            if (res < best_res) best_res = res;
            if (res == 0) {
                sat++;
                printf("FOUND_SAT mode=1 m=%d s=%d t=%d it=%d:", m, s, t, it);
                for (int j = 0; j < ncall; j++) {
                    printf(" [");
                    for (int i = 0; i < m; i++) printf("%u%s", A[j][i], (i+1<m)?",":"");
                    printf("]");
                }
                printf("\n");
                break;
            }
        }
    } else if (mode == 2) {
        /* Hill-climbing on target residual */
        for (int rs = 0; rs < iters && !sat; rs++) {
            for (int i = 0; i < m; i++) A[0][i] = (1U << i);
            for (int j = 1; j < ncall; j++)
                for (int i = 0; i < m; i++) A[j][i] = (uint32_t)(rng_next() & mask);
            int cur_res = eval_tuple(&L, &B, A, ncall, vec, tmp);
            if (cur_res < best_res) best_res = cur_res;
            for (int step = 0; step < 300 && cur_res > 0; step++) {
                int j = 1 + (int)(rng_next() % (uint64_t)(ncall - 1));
                int i = (int)(rng_next() % (uint64_t)m);
                uint32_t old = A[j][i];
                if (rng_next() & 1) A[j][i] ^= (1U << (rng_next() % (uint64_t)s));
                else A[j][i] = (uint32_t)(rng_next() & mask);
                int nr = eval_tuple(&L, &B, A, ncall, vec, tmp);
                if (nr <= cur_res) {
                    cur_res = nr;
                    if (cur_res < best_res) best_res = cur_res;
                    if (cur_res == 0) {
                        sat++;
                        printf("FOUND_SAT mode=2 m=%d s=%d t=%d rs=%d step=%d:", m, s, t, rs, step);
                        for (int jj = 0; jj < ncall; jj++) {
                            printf(" [");
                            for (int ii = 0; ii < m; ii++) printf("%u%s", A[jj][ii], (ii+1<m)?",":"");
                            printf("]");
                        }
                        printf("\n");
                        break;
                    }
                } else {
                    A[j][i] = old;
                }
            }
        }
    }

    printf("STRUCT m=%d s=%d t=%d mode=%d iters=%d sat=%d best_res=%d\n",
           m, s, t, mode, iters, sat, best_res);
    free(vec); free(tmp); cb_free(&B); layout_free(&L);
    return 0;
}
