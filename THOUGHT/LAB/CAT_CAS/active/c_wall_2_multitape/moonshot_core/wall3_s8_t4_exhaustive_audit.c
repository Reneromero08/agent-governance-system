/*
 * wall3_s8_t4_exhaustive_audit.c
 *
 * 100% Exhaustive Audit of ALL (8!)^5 = 1.073e23 Arbitrary Nonlinear S_8
 * Catalytic Circuits at (3d + 0c + 1o, t = 4) -- Theorem 8.
 *
 * Exact lossless gauge reduction:
 *   1. Relabel initial state r' = U0(r) => WLOG U0 = id.
 *   2. Shift U1(z) -> U1(z) ^ U1(0), absorb into U2 => WLOG U1(0) = 0.
 *   3. Shift U2(z) -> U2(z) ^ U2(0), absorb into U3 => WLOG U2(0) = 0.
 *   4. Shift U3(z) -> U3(z) ^ U3(0), absorb into U4 => WLOG U3(0) = 0.
 *   5. Restoration at r = 0 requires U3(U2(U1(x) ^ x) ^ x) ^ x = 0 for all x in F_2^3,
 *      so a(x) := U2(U1(x) ^ x) ^ x MUST be a bijection on F_2^3 and U3 = a^{-1} is
 *      UNIQUELY forced!
 *
 * Therefore ALL (8!)^5 = 107,374,182,400,000,000,000,000 arbitrary S_8 t = 4 circuits
 * collapse 100% losslessly to EXACTLY 7! * 7! = 25,401,600 canonical pairs (U1, U2).
 *
 * For EVERY restoring circuit (linear GL(3) AND nonlinear S_8 \ AGL(3)):
 *   - Computes exact GF(2) readout span rank (<= 32) across g(r), h1(s1), h2(s2), h3(s3).
 *   - Computes exact dimension (<= 8) of computable x-only Boolean functions f: F_2^3 -> F_2.
 *   - Tests AND_3(x), ANY degree-3 f(x), AND_2(x) [positive control], and ANY degree >= 2 f(x)!
 *
 * Build & run (compiles strictly into gitignored _tmp):
 *   gcc -O3 -march=native -Wall -Wextra -Werror \
 *     THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/wall3_s8_t4_exhaustive_audit.c \
 *     -o LAW/CONTRACTS/_runs/_tmp/sat_bench/wall3_s8_t4_exhaustive_audit \
 *     && ./LAW/CONTRACTS/_runs/_tmp/sat_bench/wall3_s8_t4_exhaustive_audit
 */

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static uint8_t perms[5040][8];
static int nperms = 0;

static void gen_perms(void) {
    uint8_t p[7] = {1, 2, 3, 4, 5, 6, 7};
    while (1) {
        perms[nperms][0] = 0;
        for (int i = 0; i < 7; i++) perms[nperms][i + 1] = p[i];
        nperms++;
        int i = 5;
        while (i >= 0 && p[i] >= p[i + 1]) i--;
        if (i < 0) break;
        int j = 6;
        while (p[j] <= p[i]) j--;
        uint8_t t = p[i]; p[i] = p[j]; p[j] = t;
        for (int a = i + 1, b = 6; a < b; a++, b--) {
            t = p[a]; p[a] = p[b]; p[b] = t;
        }
    }
}

static int is_linear_perm(const uint8_t u[8]) {
    for (int a = 1; a < 8; a++)
        for (int b = a + 1; b < 8; b++)
            if (u[a ^ b] != (u[a] ^ u[b])) return 0;
    return 1;
}

static int check_span(
    const uint8_t u1[8],
    const uint8_t u2[8],
    int *out_rank,
    int *out_and3,
    int *out_and2,
    int *out_any_deg3,
    int *out_any_deg2
) {
    uint64_t cols[32];
    memset(cols, 0, sizeof(cols));

    for (int r = 0; r < 8; r++) {
        for (int x = 0; x < 8; x++) {
            uint64_t bit = 1ULL << (r * 8 + x);
            int s1 = r ^ x;
            int s2 = u1[s1] ^ x;
            int s3 = u2[s2] ^ x;
            cols[r] |= bit;
            cols[8 + s1] |= bit;
            cols[16 + s2] |= bit;
            cols[24 + s3] |= bit;
        }
    }

    uint64_t basis[32];
    int bmsb[32];
    int rank = 0;
    for (int c = 0; c < 32; c++) {
        uint64_t v = cols[c];
        for (int i = 0; i < rank; i++) {
            if ((v >> bmsb[i]) & 1ULL) v ^= basis[i];
        }
        if (v) {
            int vm = 63 - __builtin_clzll(v);
            int pos = rank;
            while (pos > 0 && bmsb[pos - 1] < vm) {
                basis[pos] = basis[pos - 1];
                bmsb[pos] = bmsb[pos - 1];
                pos--;
            }
            basis[pos] = v;
            bmsb[pos] = vm;
            rank++;
        }
    }
    *out_rank = rank;

    /* Reduce each of the 8 delta_u(x) targets modulo ALL pivots in descending order */
    uint64_t rem[8];
    for (int u = 0; u < 8; u++) {
        uint64_t w = 0;
        for (int r = 0; r < 8; r++) w |= 1ULL << (r * 8 + u);
        for (int i = 0; i < rank; i++) {
            if ((w >> bmsb[i]) & 1ULL) w ^= basis[i];
        }
        rem[u] = w;
    }

    *out_and3 = (rem[7] == 0);
    *out_and2 = ((rem[3] ^ rem[7]) == 0);

    /* Exact basis of the subspace of computable x-only functions f: F_2^3 -> F_2 */
    uint64_t rbasis[8];
    int rmsb[8];
    uint8_t rmask[8];
    int rrank = 0;
    int x_dim = 0;
    int any_deg3 = 0;
    int any_deg2 = 0;

    for (int u = 0; u < 8; u++) {
        uint64_t w = rem[u];
        uint8_t m = (uint8_t)(1U << u);
        for (int i = 0; i < rrank; i++) {
            if ((w >> rmsb[i]) & 1ULL) {
                w ^= rbasis[i];
                m ^= rmask[i];
            }
        }
        if (w) {
            int wm = 63 - __builtin_clzll(w);
            int pos = rrank;
            while (pos > 0 && rmsb[pos - 1] < wm) {
                rbasis[pos] = rbasis[pos - 1];
                rmsb[pos] = rmsb[pos - 1];
                rmask[pos] = rmask[pos - 1];
                pos--;
            }
            rbasis[pos] = w;
            rmsb[pos] = wm;
            rmask[pos] = m;
            rrank++;
        } else {
            x_dim++;
            if (__builtin_popcount((unsigned)m) & 1) any_deg3 = 1;
            uint8_t tt[8];
            for (int x = 0; x < 8; x++) tt[x] = (uint8_t)((m >> x) & 1U);
            for (int b = 0; b < 3; b++)
                for (int x = 0; x < 8; x++)
                    if (x & (1 << b)) tt[x] ^= tt[x ^ (1 << b)];
            for (int x = 0; x < 8; x++)
                if (tt[x] && __builtin_popcount((unsigned)x) >= 2) any_deg2 = 1;
        }
    }

    *out_any_deg3 = any_deg3;
    *out_any_deg2 = any_deg2;
    return x_dim;
}

int main(void) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    gen_perms();

    uint8_t is_lin[5040];
    for (int i = 0; i < nperms; i++) is_lin[i] = (uint8_t)is_linear_perm(perms[i]);

    uint64_t total_pairs = 0;
    uint64_t bijective_a = 0;
    uint64_t restoring_total = 0;
    uint64_t restoring_linear = 0;
    uint64_t restoring_nonlin = 0;
    uint64_t hits_and3 = 0;
    uint64_t hits_any_deg3 = 0;
    uint64_t hits_and2_lin = 0;
    uint64_t hits_and2_nonlin = 0;
    uint64_t hits_any_deg2_lin = 0;
    uint64_t hits_any_deg2_nonlin = 0;
    int max_rank_restoring = 0;
    int max_x_dim_lin = 0;
    int max_x_dim_nonlin = 0;

    for (int i1 = 0; i1 < nperms; i1++) {
        const uint8_t *u1 = perms[i1];
        uint8_t v1[8];
        for (int x = 0; x < 8; x++) v1[x] = (uint8_t)(u1[x] ^ (uint8_t)x);

        for (int i2 = 0; i2 < nperms; i2++) {
            total_pairs++;
            const uint8_t *u2 = perms[i2];

            uint8_t u3[8];
            uint8_t seen = 0;
            for (int x = 0; x < 8; x++) {
                uint8_t ax = (uint8_t)(u2[v1[x]] ^ (uint8_t)x);
                seen |= (uint8_t)(1U << ax);
                u3[ax] = (uint8_t)x;
            }
            if (seen != 0xFF) continue;
            bijective_a++;

            int ok = 1;
            for (int r = 1; r < 8 && ok; r++) {
                uint8_t target = u3[u2[u1[r]]];
                for (int x = 1; x < 8; x++) {
                    uint8_t s1 = (uint8_t)(r ^ x);
                    uint8_t s2 = (uint8_t)(u1[s1] ^ x);
                    uint8_t s3 = (uint8_t)(u2[s2] ^ x);
                    if ((uint8_t)(u3[s3] ^ x) != target) { ok = 0; break; }
                }
            }
            if (!ok) continue;

            restoring_total++;
            int lin = is_lin[i1] && is_lin[i2] && is_linear_perm(u3);
            if (lin) restoring_linear++;
            else restoring_nonlin++;

            int rank = 0, and3 = 0, and2 = 0, any_deg3 = 0, any_deg2 = 0;
            int x_dim = check_span(u1, u2, &rank, &and3, &and2, &any_deg3, &any_deg2);
            if (rank > max_rank_restoring) max_rank_restoring = rank;
            if (lin) {
                if (x_dim > max_x_dim_lin) max_x_dim_lin = x_dim;
                if (and2) hits_and2_lin++;
                if (any_deg2) hits_any_deg2_lin++;
            } else {
                if (x_dim > max_x_dim_nonlin) max_x_dim_nonlin = x_dim;
                if (and2) hits_and2_nonlin++;
                if (any_deg2) hits_any_deg2_nonlin++;
            }
            if (and3) hits_and3++;
            if (any_deg3) hits_any_deg3++;
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);

    printf("{\n");
    printf("  \"total_canonical_pairs\": %llu,\n", (unsigned long long)total_pairs);
    printf("  \"bijective_a\": %llu,\n", (unsigned long long)bijective_a);
    printf("  \"restoring_total\": %llu,\n", (unsigned long long)restoring_total);
    printf("  \"restoring_linear\": %llu,\n", (unsigned long long)restoring_linear);
    printf("  \"restoring_nonlinear\": %llu,\n", (unsigned long long)restoring_nonlin);
    printf("  \"max_rank_restoring\": %d,\n", max_rank_restoring);
    printf("  \"max_x_dim_linear\": %d,\n", max_x_dim_lin);
    printf("  \"max_x_dim_nonlinear\": %d,\n", max_x_dim_nonlin);
    printf("  \"hits_and2_linear\": %llu,\n", (unsigned long long)hits_and2_lin);
    printf("  \"hits_and2_nonlinear\": %llu,\n", (unsigned long long)hits_and2_nonlin);
    printf("  \"hits_any_deg2_linear\": %llu,\n", (unsigned long long)hits_any_deg2_lin);
    printf("  \"hits_any_deg2_nonlinear\": %llu,\n", (unsigned long long)hits_any_deg2_nonlin);
    printf("  \"hits_and3_all_s8\": %llu,\n", (unsigned long long)hits_and3);
    printf("  \"hits_any_deg3_all_s8\": %llu,\n", (unsigned long long)hits_any_deg3);
    printf("  \"elapsed_sec\": %.4f\n", dt);
    printf("}\n");
    return 0;
}
