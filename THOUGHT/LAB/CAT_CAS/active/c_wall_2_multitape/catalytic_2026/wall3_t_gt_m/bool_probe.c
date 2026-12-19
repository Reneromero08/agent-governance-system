#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static inline int popcnt(uint32_t x) {
    int c = 0;
    while (x) { x &= x - 1; c++; }
    return c;
}

/* Compute A * x where A is stored as m columns (each an s-bit mask). */
static inline uint32_t mat_vec(const uint32_t *cols, int m, uint32_t x) {
    uint32_t res = 0;
    for (int i = 0; i < m; i++) {
        if ((x >> i) & 1U) res ^= cols[i];
    }
    return res;
}

/* Compute GF(2) rank of s x m matrix (given as m s-bit column masks). */
static int mat_rank(const uint32_t *cols, int m) {
    uint32_t basis[32];
    int r = 0;
    for (int i = 0; i < m; i++) {
        uint32_t v = cols[i];
        for (int b = 0; b < r; b++) {
            uint32_t pv = basis[b];
            /* highest bit */
            if ((v ^ pv) < v) v ^= pv;
        }
        if (v) {
            /* insert keeping descending order */
            int pos = r;
            while (pos > 0 && basis[pos - 1] < v) {
                basis[pos] = basis[pos - 1];
                pos--;
            }
            basis[pos] = v;
            r++;
        }
    }
    return r;
}

/* Online GF(2) linear system solver.
 * Variables: 0 .. nvars-1. RHS bit is at index nvars.
 */
typedef struct {
    int nvars;
    int nwords;
    uint64_t *basis;     /* nvars * nwords */
    uint8_t *has_pivot;  /* nvars */
    uint64_t *row;       /* nwords */
} GF2Solver;

static void solver_init(GF2Solver *S, int nvars) {
    S->nvars = nvars;
    S->nwords = (nvars + 1 + 63) / 64;
    S->basis = (uint64_t *)calloc((size_t)nvars * (size_t)S->nwords, sizeof(uint64_t));
    S->has_pivot = (uint8_t *)calloc((size_t)nvars, sizeof(uint8_t));
    S->row = (uint64_t *)calloc((size_t)S->nwords, sizeof(uint64_t));
}

static void solver_reset(GF2Solver *S) {
    memset(S->has_pivot, 0, (size_t)S->nvars);
}

static void solver_free(GF2Solver *S) {
    free(S->basis);
    free(S->has_pivot);
    free(S->row);
}

/* Insert S->row into basis. Returns 0 if contradiction (UNSAT), 1 if consistent. */
static int solver_insert_row(GF2Solver *S) {
    int nw = S->nwords;
    int nv = S->nvars;
    uint64_t *row = S->row;
    int rhs_word = nv >> 6;
    uint64_t rhs_mask = 1ULL << (nv & 63);

    for (int w = 0; w < nw; w++) {
        uint64_t bits = row[w];
        if (w == rhs_word) bits &= ~rhs_mask;
        while (bits) {
            int b = __builtin_ctzll(bits);
            int col = (w << 6) + b;
            if (col >= nv) break;
            if (S->has_pivot[col]) {
                const uint64_t *prow = S->basis + (size_t)col * (size_t)nw;
                for (int k = w; k < nw; k++) row[k] ^= prow[k];
                bits = row[w];
                if (w == rhs_word) bits &= ~rhs_mask;
            } else {
                uint64_t *prow = S->basis + (size_t)col * (size_t)nw;
                memcpy(prow, row, (size_t)nw * sizeof(uint64_t));
                S->has_pivot[col] = 1;
                return 1;
            }
        }
    }
    /* All variable bits are zero; check RHS */
    if (row[rhs_word] & rhs_mask) return 0;
    return 1;
}

/* Back-substitute to recover a solution vector sol[0..nvars-1]. */
static void solver_extract(const GF2Solver *S, uint8_t *sol) {
    int nv = S->nvars;
    int nw = S->nwords;
    int rhs_word = nv >> 6;
    uint64_t rhs_mask = 1ULL << (nv & 63);
    memset(sol, 0, (size_t)nv);
    for (int col = nv - 1; col >= 0; col--) {
        if (!S->has_pivot[col]) {
            sol[col] = 0;
            continue;
        }
        const uint64_t *prow = S->basis + (size_t)col * (size_t)nw;
        uint8_t val = (prow[rhs_word] & rhs_mask) ? 1 : 0;
        for (int k = col + 1; k < nv; k++) {
            if ((prow[k >> 6] >> (k & 63)) & 1ULL) {
                val ^= sol[k];
            }
        }
        sol[col] = val;
    }
}

/* Solve unrestricted Boolean system for fixed matrices A[0..t-2][0..m-1].
 * Returns 1 if SAT, 0 if UNSAT.
 */
static int solve_unrestricted(GF2Solver *S, int m, int s, int t, const uint32_t A[][16], uint8_t *sol_out) {
    int ncall = t - 1;
    int dom = 1 << s;
    int stride = dom - 1; /* f_j(0) = 0 */
    int nvars = ncall * stride;
    int nw = S->nwords;
    int rhs_word = nvars >> 6;
    uint64_t rhs_mask = 1ULL << (nvars & 63);

    solver_reset(S);
    uint32_t shifts[64];
    int xmax = (1 << m) - 1;

    for (int x = 1; x <= xmax; x++) {
        for (int j = 0; j < ncall; j++) {
            shifts[j] = mat_vec(A[j], m, (uint32_t)x);
        }
        int rhs = (x == xmax) ? 1 : 0;
        for (int r = 0; r < dom; r++) {
            memset(S->row, 0, (size_t)nw * sizeof(uint64_t));
            for (int j = 0; j < ncall; j++) {
                uint32_t v = shifts[j];
                if (v == 0) continue;
                int r1 = r;
                int r2 = r ^ (int)v;
                int base = j * stride;
                if (r1 > 0) {
                    int c = base + (r1 - 1);
                    S->row[c >> 6] ^= (1ULL << (c & 63));
                }
                if (r2 > 0) {
                    int c = base + (r2 - 1);
                    S->row[c >> 6] ^= (1ULL << (c & 63));
                }
            }
            if (rhs) S->row[rhs_word] ^= rhs_mask;
            if (!solver_insert_row(S)) return 0;
        }
    }
    if (sol_out) solver_extract(S, sol_out);
    return 1;
}

/* Solve ANF-restricted system (monomials with d_min <= |S| <= d_max) for small s <= 12. */
static int solve_anf(GF2Solver *S, int m, int s, int t, const uint32_t A[][16],
                     const uint32_t *monoms, int nmon, uint8_t *sol_out) {
    int ncall = t - 1;
    int dom = 1 << s;
    int nvars = ncall * nmon;
    int nw = S->nwords;
    int rhs_word = nvars >> 6;
    uint64_t rhs_mask = 1ULL << (nvars & 63);

    solver_reset(S);
    uint32_t shifts[64];
    int xmax = (1 << m) - 1;

    for (int x = 1; x <= xmax; x++) {
        for (int j = 0; j < ncall; j++) {
            shifts[j] = mat_vec(A[j], m, (uint32_t)x);
        }
        int rhs = (x == xmax) ? 1 : 0;
        for (int r = 0; r < dom; r++) {
            memset(S->row, 0, (size_t)nw * sizeof(uint64_t));
            for (int j = 0; j < ncall; j++) {
                uint32_t v = shifts[j];
                if (v == 0) continue;
                uint32_t r1 = (uint32_t)r;
                uint32_t r2 = r1 ^ v;
                int base = j * nmon;
                for (int k = 0; k < nmon; k++) {
                    uint32_t M = monoms[k];
                    int b1 = ((r1 & M) == M);
                    int b2 = ((r2 & M) == M);
                    if (b1 ^ b2) {
                        int c = base + k;
                        S->row[c >> 6] ^= (1ULL << (c & 63));
                    }
                }
            }
            if (rhs) S->row[rhs_word] ^= rhs_mask;
            if (!solver_insert_row(S)) return 0;
        }
    }
    if (sol_out) solver_extract(S, sol_out);
    return 1;
}

static void gen_random_mat(uint32_t *cols, int s, int m, int full_rank) {
    uint32_t mask = (1U << s) - 1U;
    for (;;) {
        for (int i = 0; i < m; i++) {
            cols[i] = (uint32_t)(rng_next() & mask);
        }
        if (!full_rank || mat_rank(cols, m) == m) return;
    }
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s m s t trials mode [seed]\n", argv[0]);
        fprintf(stderr, "  mode: 0=unrestricted_fullrank, 1=unrestricted_anyrank, 2=homog_Dm_fullrank, 3=inhomog_le_m_fullrank, 4=compare_all\n");
        return 1;
    }
    int m = atoi(argv[1]);
    int s = atoi(argv[2]);
    int t = atoi(argv[3]);
    int trials = atoi(argv[4]);
    int mode = atoi(argv[5]);
    uint64_t seed = (argc >= 7) ? (uint64_t)strtoull(argv[6], NULL, 10) : 123456789ULL;
    rng_seed(seed);

    int ncall = t - 1;
    int dom = 1 << s;

    /* Prepare monomial lists */
    uint32_t mon_hom[4096], mon_lem[4096];
    int n_hom = 0, n_lem = 0;
    for (uint32_t mask = 1; mask < (uint32_t)dom; mask++) {
        int pc = popcnt(mask);
        if (pc == m) mon_hom[n_hom++] = mask;
        if (pc <= m) mon_lem[n_lem++] = mask;
    }

    GF2Solver S_unr, S_hom, S_lem;
    solver_init(&S_unr, ncall * (dom - 1));
    solver_init(&S_hom, ncall * n_hom);
    solver_init(&S_lem, ncall * n_lem);

    uint32_t A[64][16];
    int sat_unr = 0, sat_hom = 0, sat_lem = 0;
    int sep_unr_not_hom = 0, sep_unr_not_lem = 0, sep_lem_not_hom = 0;

    for (int tr = 0; tr < trials; tr++) {
        /* Fix A[0] = [I_m; 0] if full_rank mode */
        int full_rank = (mode != 1);
        for (int j = 0; j < ncall; j++) {
            if (j == 0 && full_rank) {
                for (int i = 0; i < m; i++) A[0][i] = (1U << i);
            } else {
                gen_random_mat(A[j], s, m, full_rank);
            }
        }
        if (mode == 0 || mode == 1) {
            if (solve_unrestricted(&S_unr, m, s, t, A, NULL)) {
                sat_unr++;
                if (sat_unr == 1) {
                    printf("FIRST_SAT_UNR m=%d s=%d t=%d trial=%d:", m, s, t, tr);
                    for (int j = 0; j < ncall; j++) {
                        printf(" [");
                        for (int i = 0; i < m; i++) printf("%u%s", A[j][i], (i+1<m)?",":"");
                        printf("]");
                    }
                    printf("\n");
                }
            }
        } else if (mode == 2) {
            if (solve_anf(&S_hom, m, s, t, A, mon_hom, n_hom, NULL)) sat_hom++;
        } else if (mode == 3) {
            if (solve_anf(&S_lem, m, s, t, A, mon_lem, n_lem, NULL)) sat_lem++;
        } else if (mode == 4) {
            int u = solve_unrestricted(&S_unr, m, s, t, A, NULL);
            int h = solve_anf(&S_hom, m, s, t, A, mon_hom, n_hom, NULL);
            int l = solve_anf(&S_lem, m, s, t, A, mon_lem, n_lem, NULL);
            if (u) sat_unr++;
            if (h) sat_hom++;
            if (l) sat_lem++;
            if (u && !h) {
                sep_unr_not_hom++;
                if (sep_unr_not_hom == 1) {
                    printf("SEP_UNR_NOT_HOM m=%d s=%d t=%d trial=%d (lem=%d):", m, s, t, tr, l);
                    for (int j = 0; j < ncall; j++) {
                        printf(" [");
                        for (int i = 0; i < m; i++) printf("%u%s", A[j][i], (i+1<m)?",":"");
                        printf("]");
                    }
                    printf("\n");
                }
            }
            if (u && !l) {
                sep_unr_not_lem++;
                if (sep_unr_not_lem == 1) {
                    printf("SEP_UNR_NOT_LEM m=%d s=%d t=%d trial=%d:", m, s, t, tr);
                    for (int j = 0; j < ncall; j++) {
                        printf(" [");
                        for (int i = 0; i < m; i++) printf("%u%s", A[j][i], (i+1<m)?",":"");
                        printf("]");
                    }
                    printf("\n");
                }
            }
            if (l && !h) sep_lem_not_hom++;
        }
    }

    printf("RESULT m=%d s=%d t=%d mode=%d trials=%d sat_unr=%d sat_hom=%d sat_lem=%d sep_u!h=%d sep_u!l=%d sep_l!h=%d\n",
           m, s, t, mode, trials, sat_unr, sat_hom, sat_lem, sep_unr_not_hom, sep_unr_not_lem, sep_lem_not_hom);

    solver_free(&S_unr);
    solver_free(&S_hom);
    solver_free(&S_lem);
    return 0;
}
