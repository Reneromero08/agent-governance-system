#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Exact GF(2) witness extractor for linear-shift catalytic circuits.
 * Given m, s, t, and t-1 matrices A[0..t-2] (each m s-bit column ints),
 * solves for truth tables f_1..f_{t-1} (with f_j(0)=0) and f_0(r) = XOR_{j=1}^{t-1} f_j(r).
 * Also checks homogeneous D_m and inhomogeneous degree <= m solvability on the same A!
 */

static inline int popcnt32(uint32_t x) { return __builtin_popcount(x); }

static inline uint32_t mat_vec(const uint32_t *cols, int m, uint32_t x) {
    uint32_t res = 0;
    for (int i = 0; i < m; i++) {
        if ((x >> i) & 1U) res ^= cols[i];
    }
    return res;
}

typedef struct {
    int nvars, nwords;
    uint64_t *basis;
    uint8_t *has_pivot;
    uint64_t *row;
} GF2Solver;

static void solver_init(GF2Solver *S, int nvars) {
    S->nvars = nvars;
    S->nwords = (nvars + 1 + 63) / 64;
    S->basis = (uint64_t *)calloc((size_t)nvars * (size_t)S->nwords, sizeof(uint64_t));
    S->has_pivot = (uint8_t *)calloc((size_t)nvars, sizeof(uint8_t));
    S->row = (uint64_t *)calloc((size_t)S->nwords, sizeof(uint64_t));
}

static void solver_free(GF2Solver *S) {
    free(S->basis);
    free(S->has_pivot);
    free(S->row);
}

static int solver_insert_row(GF2Solver *S) {
    int nw = S->nwords, nv = S->nvars;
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
    if (row[rhs_word] & rhs_mask) return 0;
    return 1;
}

static void solver_extract(const GF2Solver *S, uint8_t *sol) {
    int nv = S->nvars, nw = S->nwords;
    int rhs_word = nv >> 6;
    uint64_t rhs_mask = 1ULL << (nv & 63);
    memset(sol, 0, (size_t)nv);
    for (int col = nv - 1; col >= 0; col--) {
        if (!S->has_pivot[col]) { sol[col] = 0; continue; }
        const uint64_t *prow = S->basis + (size_t)col * (size_t)nw;
        uint8_t val = (prow[rhs_word] & rhs_mask) ? 1 : 0;
        for (int k = col + 1; k < nv; k++) {
            if ((prow[k >> 6] >> (k & 63)) & 1ULL) val ^= sol[k];
        }
        sol[col] = val;
    }
}

static int solve_anf_mode(int m, int s, int t, const uint32_t A[][16], int d_min, int d_max, uint8_t *tt_out) {
    int ncall = t - 1;
    int dom = 1 << s;
    uint32_t *monoms = (uint32_t *)malloc((size_t)dom * sizeof(uint32_t));
    int nmon = 0;
    for (uint32_t mask = 1; mask < (uint32_t)dom; mask++) {
        int pc = popcnt32(mask);
        if (pc >= d_min && pc <= d_max) monoms[nmon++] = mask;
    }
    int nvars = ncall * nmon;
    GF2Solver S;
    solver_init(&S, nvars);
    int nw = S.nwords;
    int rhs_word = nvars >> 6;
    uint64_t rhs_mask = 1ULL << (nvars & 63);
    int xmax = (1 << m) - 1;
    uint32_t shifts[64];

    int ok = 1;
    for (int x = 1; x <= xmax && ok; x++) {
        for (int j = 0; j < ncall; j++) shifts[j] = mat_vec(A[j], m, (uint32_t)x);
        int rhs = (x == xmax) ? 1 : 0;
        for (int r = 0; r < dom; r++) {
            memset(S.row, 0, (size_t)nw * sizeof(uint64_t));
            for (int j = 0; j < ncall; j++) {
                uint32_t v = shifts[j];
                if (v == 0) continue;
                uint32_t r1 = (uint32_t)r, r2 = r1 ^ v;
                int base = j * nmon;
                for (int k = 0; k < nmon; k++) {
                    uint32_t M = monoms[k];
                    if ((((r1 & M) == M) ^ ((r2 & M) == M))) {
                        int c = base + k;
                        S.row[c >> 6] ^= (1ULL << (c & 63));
                    }
                }
            }
            if (rhs) S.row[rhs_word] ^= rhs_mask;
            if (!solver_insert_row(&S)) { ok = 0; break; }
        }
    }
    if (ok && tt_out) {
        uint8_t *sol = (uint8_t *)malloc((size_t)nvars);
        solver_extract(&S, sol);
        /* Evaluate ANF to truth tables f_1..f_{t-1} and f_0 = XOR f_j */
        memset(tt_out, 0, (size_t)t * (size_t)dom);
        for (int j = 0; j < ncall; j++) {
            int base = j * nmon;
            for (int r = 0; r < dom; r++) {
                uint8_t val = 0;
                for (int k = 0; k < nmon; k++) {
                    if (sol[base + k] && (((uint32_t)r & monoms[k]) == monoms[k])) val ^= 1;
                }
                tt_out[(j + 1) * dom + r] = val;
                tt_out[r] ^= val;
            }
        }
        free(sol);
    }
    solver_free(&S);
    free(monoms);
    return ok;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s m s t out_json A0_c0 A0_c1 ... A_{t-2}_c_{m-1}\n", argv[0]);
        return 1;
    }
    int m = atoi(argv[1]);
    int s = atoi(argv[2]);
    int t = atoi(argv[3]);
    const char *out_path = argv[4];
    int ncall = t - 1;
    if (argc < 5 + ncall * m) {
        fprintf(stderr, "Not enough matrix entries: need %d, got %d\n", ncall * m, argc - 5);
        return 1;
    }
    uint32_t A[64][16];
    for (int j = 0; j < ncall; j++) {
        for (int i = 0; i < m; i++) {
            A[j][i] = (uint32_t)strtoul(argv[5 + j * m + i], NULL, 10);
        }
    }

    int dom = 1 << s;
    uint8_t *tt = (uint8_t *)malloc((size_t)t * (size_t)dom);
    int sat_lem = solve_anf_mode(m, s, t, A, 1, m, tt);
    int sat_hom = solve_anf_mode(m, s, t, A, m, m, NULL);
    int sat_unr = sat_lem;
    if (!sat_lem) {
        sat_unr = solve_anf_mode(m, s, t, A, 1, s, tt);
    }

    printf("EXTRACT m=%d s=%d t=%d sat_unr=%d sat_lem=%d sat_hom=%d\n",
           m, s, t, sat_unr, sat_lem, sat_hom);

    if (!sat_unr) {
        free(tt);
        return 2;
    }

    FILE *fp = fopen(out_path, "w");
    if (!fp) { perror("fopen"); free(tt); return 3; }
    fprintf(fp, "{\n");
    fprintf(fp, "  \"m\": %d, \"s\": %d, \"t\": %d,\n", m, s, t);
    fprintf(fp, "  \"sat_unr\": %d, \"sat_lem\": %d, \"sat_hom\": %d,\n", sat_unr, sat_lem, sat_hom);
    fprintf(fp, "  \"A\": [\n");
    for (int j = 0; j < ncall; j++) {
        fprintf(fp, "    [");
        for (int i = 0; i < m; i++) fprintf(fp, "%u%s", A[j][i], (i + 1 < m) ? ", " : "");
        fprintf(fp, "]%s\n", (j + 1 < ncall) ? "," : "");
    }
    fprintf(fp, "  ],\n");
    fprintf(fp, "  \"f_hex\": [\n");
    for (int j = 0; j < t; j++) {
        fprintf(fp, "    \"");
        /* Hex string of truth table (nibble per 4 bits, LSB-first per nibble) */
        for (int r = 0; r < dom; r += 4) {
            int nib = 0;
            for (int b = 0; b < 4 && r + b < dom; b++) {
                if (tt[j * dom + r + b]) nib |= (1 << b);
            }
            fprintf(fp, "%x", nib);
        }
        fprintf(fp, "\"%s\n", (j + 1 < t) ? "," : "");
    }
    fprintf(fp, "  ]\n");
    fprintf(fp, "}\n");
    fclose(fp);
    free(tt);
    return 0;
}
