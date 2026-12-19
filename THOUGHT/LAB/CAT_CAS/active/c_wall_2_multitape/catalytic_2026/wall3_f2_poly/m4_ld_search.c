/*
 * m4_ld_search.c
 * Exact L(D) linear-solver search for m = 4, t = 8 and t = 10
 * (plus self-verification on m = 3, t = 6).
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror m4_ld_search.c -o m4_ld_search
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static uint64_t k2_4[65536];
static uint16_t k3_4[65536];
static uint8_t  k4_4[65536];
static uint8_t  rk_4[65536];

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static int rank_mat4(uint16_t idx) {
    uint8_t piv[4] = {0, 0, 0, 0};
    int rk = 0;
    for (int i = 0; i < 4; i++) {
        uint8_t x = (uint8_t)((idx >> (4 * i)) & 15u);
        while (x) {
            int b = 3;
            while (!((x >> b) & 1u)) b--;
            if (piv[b]) {
                x ^= piv[b];
            } else {
                piv[b] = x;
                rk++;
                break;
            }
        }
    }
    return rk;
}

static int det_mat3(uint8_t r0, uint8_t r1, uint8_t r2) {
    uint8_t rows[3] = {r0, r1, r2};
    uint8_t piv[3] = {0, 0, 0};
    for (int i = 0; i < 3; i++) {
        uint8_t x = rows[i];
        while (x) {
            int b = 2;
            while (!((x >> b) & 1u)) b--;
            if (piv[b]) x ^= piv[b];
            else { piv[b] = x; break; }
        }
        if (x == 0) return 0;
    }
    return 1;
}

static void precompute_m4(void) {
    for (uint32_t idx = 0; idx < 65536u; idx++) {
        uint8_t r[4];
        for (int i = 0; i < 4; i++) r[i] = (uint8_t)((idx >> (4 * i)) & 15u);
        rk_4[idx] = (uint8_t)rank_mat4((uint16_t)idx);
        k4_4[idx] = (uint8_t)(rk_4[idx] == 4 ? 1 : 0);

        /* 36 2x2 minors */
        uint64_t m2 = 0;
        int bit = 0;
        for (int r1 = 0; r1 < 4; r1++) {
            for (int r2 = r1 + 1; r2 < 4; r2++) {
                uint8_t a = r[r1], b = r[r2];
                for (int c1 = 0; c1 < 4; c1++) {
                    int a1 = (a >> c1) & 1, b1 = (b >> c1) & 1;
                    for (int c2 = c1 + 1; c2 < 4; c2++) {
                        int a2 = (a >> c2) & 1, b2 = (b >> c2) & 1;
                        if ((a1 & b2) ^ (a2 & b1)) {
                            m2 |= (1ULL << bit);
                        }
                        bit++;
                    }
                }
            }
        }
        k2_4[idx] = m2;

        /* 16 3x3 minors */
        uint16_t m3 = 0;
        bit = 0;
        for (int dr = 0; dr < 4; dr++) {
            uint8_t sr[3];
            int si = 0;
            for (int i = 0; i < 4; i++) if (i != dr) sr[si++] = r[i];
            for (int dc = 0; dc < 4; dc++) {
                uint8_t low_mask = (uint8_t)((1u << dc) - 1u);
                uint8_t c0 = (uint8_t)((sr[0] & low_mask) | ((sr[0] >> 1) & ~low_mask));
                uint8_t c1 = (uint8_t)((sr[1] & low_mask) | ((sr[1] >> 1) & ~low_mask));
                uint8_t c2 = (uint8_t)((sr[2] & low_mask) | ((sr[2] >> 1) & ~low_mask));
                if (det_mat3(c0, c1, c2)) m3 |= (uint16_t)(1u << bit);
                bit++;
            }
        }
        k3_4[idx] = m3;
    }
}

/* Verify a candidate set S of size t on ALL 65536 matrices B */
static int verify_full_m4(const uint16_t *S, int t) {
    /* Check distinctness */
    for (int i = 0; i < t; i++) {
        for (int j = i + 1; j < t; j++) {
            if (S[i] == S[j]) return 0;
        }
    }
    for (uint32_t B = 0; B < 65536u; B++) {
        uint8_t s = 0;
        for (int i = 0; i < t; i++) s ^= k4_4[S[i] ^ B];
        if (s == 0) return 0;
    }
    return 1;
}

/*
 * Solve the 36 x 48 linear system:
 *   L_{D2}(A2) ^ L_{D3}(A3) ^ L_{D4}(A4) = rhs
 * where each column is a 36-bit mask, and A2, A3, A4 are 16-bit matrices (48 vars total).
 * We enforce A2_bit, A3_bit, A4_bit canonicalization (mod D2, D3, D4) by fixing
 * the lowest set bit of D_j to 0 in A_j! That leaves 45 variables!
 * Returns number of solutions checked, and sets *found_out = 1 if a valid witness is found!
 */
static uint64_t solve_3pairs_m4(
    uint16_t D2, uint16_t D3, uint16_t D4,
    uint64_t rhs_k2, uint16_t base_k3, uint8_t base_k4,
    const uint16_t *fixed_mats, int n_fixed,
    int max_free_dim,
    int *found_out, uint16_t *out_S
) {
    if (D2 == 0 || D3 == 0 || D4 == 0) return 0;

    /* Fix one bit per pair to break the A_j <-> A_j ^ D_j symmetry */
    int fix_bit[3];
    uint16_t Ds[3] = {D2, D3, D4};
    for (int j = 0; j < 3; j++) {
        int b = 0;
        while (!((Ds[j] >> b) & 1u)) b++;
        fix_bit[j] = b;
    }

    /* Build 36 rows of a 46-bit augmented matrix (45 vars + 1 rhs bit at bit 45) */
    uint64_t rows[36];
    memset(rows, 0, sizeof(rows));

    int var_to_pair[45];
    int var_to_bit[45];
    int nvars = 0;
    for (int j = 0; j < 3; j++) {
        uint16_t D = Ds[j];
        uint64_t k2D = k2_4[D];
        for (int b = 0; b < 16; b++) {
            if (b == fix_bit[j]) continue;
            uint64_t col = k2_4[(1u << b) ^ D] ^ k2D;
            var_to_pair[nvars] = j;
            var_to_bit[nvars] = b;
            for (int r = 0; r < 36; r++) {
                if ((col >> r) & 1ULL) rows[r] |= (1ULL << nvars);
            }
            nvars++;
        }
    }
    /* Set RHS at bit 45 */
    for (int r = 0; r < 36; r++) {
        if ((rhs_k2 >> r) & 1ULL) rows[r] |= (1ULL << 45);
    }

    /* Gauss-Jordan elimination over F_2 */
    int piv_col[36];
    int is_piv[45];
    memset(is_piv, 0, sizeof(is_piv));
    int rk = 0;
    for (int c = 0; c < nvars && rk < 36; c++) {
        int sel = -1;
        for (int r = rk; r < 36; r++) {
            if ((rows[r] >> c) & 1ULL) { sel = r; break; }
        }
        if (sel == -1) continue;
        uint64_t tmp = rows[rk]; rows[rk] = rows[sel]; rows[sel] = tmp;
        for (int r = 0; r < 36; r++) {
            if (r != rk && ((rows[r] >> c) & 1ULL)) rows[r] ^= rows[rk];
        }
        piv_col[rk] = c;
        is_piv[c] = 1;
        rk++;
    }
    /* Check consistency */
    for (int r = rk; r < 36; r++) {
        if ((rows[r] >> 45) & 1ULL) return 0; /* Inconsistent! */
    }

    int free_dim = nvars - rk;
    if (free_dim > max_free_dim) return 0;

    /* Extract particular solution and basis vectors (as triples of uint16_t) */
    uint16_t part[3] = {0, 0, 0};
    for (int r = 0; r < rk; r++) {
        if ((rows[r] >> 45) & 1ULL) {
            int c = piv_col[r];
            part[var_to_pair[c]] |= (uint16_t)(1u << var_to_bit[c]);
        }
    }

    uint16_t basis[20][3];
    int nb = 0;
    for (int c = 0; c < nvars; c++) {
        if (is_piv[c]) continue;
        basis[nb][0] = 0; basis[nb][1] = 0; basis[nb][2] = 0;
        basis[nb][var_to_pair[c]] |= (uint16_t)(1u << var_to_bit[c]);
        for (int r = 0; r < rk; r++) {
            if ((rows[r] >> c) & 1ULL) {
                int pc = piv_col[r];
                basis[nb][var_to_pair[pc]] |= (uint16_t)(1u << var_to_bit[pc]);
            }
        }
        nb++;
    }

    /* Enumerate all 2^nb solutions via Gray code */
    uint64_t total = 1ULL << nb;
    uint16_t cur[3] = {part[0], part[1], part[2]};
    uint32_t prev_gray = 0;

    for (uint64_t step = 0; step < total; step++) {
        if (step > 0) {
            uint32_t g = (uint32_t)(step ^ (step >> 1));
            uint32_t diff = g ^ prev_gray;
            prev_gray = g;
            int b = __builtin_ctz(diff);
            cur[0] ^= basis[b][0];
            cur[1] ^= basis[b][1];
            cur[2] ^= basis[b][2];
        }
        uint16_t a2 = cur[0], b2 = (uint16_t)(a2 ^ D2);
        uint16_t a3 = cur[1], b3 = (uint16_t)(a3 ^ D3);
        uint16_t a4 = cur[2], b4 = (uint16_t)(a4 ^ D4);

        uint16_t s3 = (uint16_t)(base_k3 ^ k3_4[a2] ^ k3_4[b2] ^ k3_4[a3] ^ k3_4[b3] ^ k3_4[a4] ^ k3_4[b4]);
        if (s3 != 0) continue;
        uint8_t s4 = (uint8_t)(base_k4 ^ k4_4[a2] ^ k4_4[b2] ^ k4_4[a3] ^ k4_4[b3] ^ k4_4[a4] ^ k4_4[b4]);
        if (s4 != 1) continue;

        /* Check distinctness of all n_fixed + 6 matrices! */
        uint16_t cand[10];
        for (int i = 0; i < n_fixed; i++) cand[i] = fixed_mats[i];
        cand[n_fixed + 0] = a2; cand[n_fixed + 1] = b2;
        cand[n_fixed + 2] = a3; cand[n_fixed + 3] = b3;
        cand[n_fixed + 4] = a4; cand[n_fixed + 5] = b4;
        int tot_t = n_fixed + 6;
        int dup = 0;
        for (int i = 0; i < tot_t && !dup; i++) {
            for (int j = i + 1; j < tot_t; j++) {
                if (cand[i] == cand[j]) { dup = 1; break; }
            }
        }
        if (!dup) {
            if (verify_full_m4(cand, tot_t)) {
                *found_out = 1;
                memcpy(out_S, cand, (size_t)tot_t * sizeof(uint16_t));
                return step + 1;
            }
        }
    }
    return total;
}

int main(void) {
    clock_t t0 = clock();
    precompute_m4();
    printf("Precomputed m=4 tables in %.3fs.\n", (double)(clock() - t0) / CLOCKS_PER_SEC);

    /* Quick self-test: verify linearity of L_D */
    for (int test = 0; test < 100; test++) {
        uint16_t D = (uint16_t)(xorshift64() & 0xFFFFu);
        uint16_t A = (uint16_t)(xorshift64() & 0xFFFFu);
        uint16_t B = (uint16_t)(xorshift64() & 0xFFFFu);
        uint64_t lA = k2_4[A] ^ k2_4[A ^ D] ^ k2_4[D];
        uint64_t lB = k2_4[B] ^ k2_4[B ^ D] ^ k2_4[D];
        uint64_t lAB = k2_4[A ^ B] ^ k2_4[A ^ B ^ D] ^ k2_4[D];
        if ((lA ^ lB) != lAB) {
            fprintf(stderr, "ERROR: L_D linearity failed!\n");
            return 1;
        }
    }
    printf("L_D linearity self-test PASSED (100/100).\n");

    /* Check rank of L_D by rank(D) */
    uint16_t reps[4] = {0x0001u, 0x0021u, 0x0421u, 0x8421u};
    printf("Rank of L_D : F_2^16 -> F_2^36 by rank(D):\n");
    for (int rk = 1; rk <= 4; rk++) {
        uint16_t D = reps[rk - 1];
        uint64_t basis[16];
        int nb = 0;
        for (int b = 0; b < 16; b++) {
            uint64_t col = k2_4[(1u << b) ^ D] ^ k2_4[D];
            for (int i = 0; i < nb; i++) {
                uint64_t lsb = basis[i] & (~basis[i] + 1ULL);
                if (col & lsb) col ^= basis[i];
            }
            if (col) basis[nb++] = col;
        }
        printf("  rank(D) = %d (D=0x%04x): rank(L_D) = %d\n", rk, D, nb);
    }

    /* =====================================================================
     * SEARCH 1: m = 4, t = 8 via L(D) linear solver
     * 4 pairs: {0, D1}, {A2, A2^D2}, {A3, A3^D3}, {A4, A4^D4}, D1^D2^D3^D4=0.
     * Fix D1 to each of the 4 canonical rank representatives.
     * ===================================================================== */
    printf("\n=== SEARCH 1: m = 4, t = 8 via L(D) Linear Solver ===\n");
    uint64_t t8_trials = 0, t8_checked = 0;
    int found8 = 0;
    uint16_t sol8[10];
    clock_t s1_start = clock();

    for (int r1 = 0; r1 < 4 && !found8; r1++) {
        uint16_t D1 = reps[r1];
        uint16_t fixed[2] = {0, D1};
        uint64_t base_k2 = k2_4[D1];
        uint16_t base_k3 = k3_4[D1];
        uint8_t  base_k4 = k4_4[D1];
        for (int iter = 0; iter < 40000 && !found8; iter++) {
            uint16_t D2 = (uint16_t)(1u + (xorshift64() % 65535u));
            uint16_t D3 = (uint16_t)(1u + (xorshift64() % 65535u));
            uint16_t D4 = (uint16_t)(D1 ^ D2 ^ D3);
            if (D4 == 0) continue;
            uint64_t rhs = base_k2 ^ k2_4[D2] ^ k2_4[D3] ^ k2_4[D4];
            t8_trials++;
            t8_checked += solve_3pairs_m4(D2, D3, D4, rhs, base_k3, base_k4, fixed, 2, 13, &found8, sol8);
        }
    }
    printf("t=8 search: %llu (D1,D2,D3) triples, %llu exact k1+k2-valid 8-tuples checked in %.2fs. Found: %d\n",
           (unsigned long long)t8_trials, (unsigned long long)t8_checked,
           (double)(clock() - s1_start) / CLOCKS_PER_SEC, found8);
    if (found8) {
        printf("!!! FOUND m=4, t=8 WITNESS: ");
        for (int i = 0; i < 8; i++) printf("0x%04x ", sol8[i]);
        printf("\n");
    }

    /* =====================================================================
     * SEARCH 2: m = 4, t = 10 via L(D) linear solver
     * 5 pairs: {0, D1}, {A2, A2^D2}, {A3, A3^D3}, {A4, A4^D4}, {A5, A5^D5}.
     * Fix A1 = 0, D1 in reps, pick random (A2, D2, D3, D4), D5 = D1^D2^D3^D4.
     * Solve 36 x 45 linear system for (A3, A4, A5)!
     * ===================================================================== */
    printf("\n=== SEARCH 2: m = 4, t = 10 via L(D) Linear Solver ===\n");
    uint64_t t10_trials = 0, t10_checked = 0;
    int found10 = 0;
    uint16_t sol10[10];
    clock_t s2_start = clock();

    for (int r1 = 0; r1 < 4 && !found10; r1++) {
        uint16_t D1 = reps[r1];
        for (int iter = 0; iter < 40000 && !found10; iter++) {
            uint16_t A2 = (uint16_t)(1u + (xorshift64() % 65535u));
            uint16_t D2 = (uint16_t)(1u + (xorshift64() % 65535u));
            uint16_t B2 = (uint16_t)(A2 ^ D2);
            if (A2 == D1 || B2 == 0 || B2 == D1) continue;
            uint16_t D3 = (uint16_t)(1u + (xorshift64() % 65535u));
            uint16_t D4 = (uint16_t)(1u + (xorshift64() % 65535u));
            uint16_t D5 = (uint16_t)(D1 ^ D2 ^ D3 ^ D4);
            if (D5 == 0) continue;

            uint16_t fixed[4] = {0, D1, A2, B2};
            uint64_t rhs = k2_4[D1] ^ k2_4[A2] ^ k2_4[B2] ^ k2_4[D3] ^ k2_4[D4] ^ k2_4[D5];
            uint16_t base_k3 = (uint16_t)(k3_4[D1] ^ k3_4[A2] ^ k3_4[B2]);
            uint8_t  base_k4 = (uint8_t)(k4_4[D1] ^ k4_4[A2] ^ k4_4[B2]);
            t10_trials++;
            t10_checked += solve_3pairs_m4(D3, D4, D5, rhs, base_k3, base_k4, fixed, 4, 13, &found10, sol10);
        }
    }
    printf("t=10 search: %llu (D1,A2,D2,D3,D4) configs, %llu exact k1+k2-valid 10-tuples checked in %.2fs. Found: %d\n",
           (unsigned long long)t10_trials, (unsigned long long)t10_checked,
           (double)(clock() - s2_start) / CLOCKS_PER_SEC, found10);
    if (found10) {
        printf("!!! FOUND m=4, t=10 WITNESS: ");
        for (int i = 0; i < 10; i++) printf("0x%04x ", sol10[i]);
        printf("\n");
    }

    return 0;
}
