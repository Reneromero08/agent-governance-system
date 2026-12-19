/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Breaking the br3=0 / Constant-Border Trap)
 * CORE_TARGET: Independent C99 exact 924-minor + 10M random/structured B verifier for m=6, t=22 witness S22
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 * Compiles strictly with: gcc -std=c99 -O3 -Wall -Wextra -Werror verify_s22_witness.c -o verify_s22_witness -lm
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

/* Canonical 0/924 witness from C2a_F8_mixd (O1: w=0,d=0,p=0,q=0; O2: w=I3,d=0,p=0,q=0;
   O3: w=I3,d=0,p=1,q=1; F: w=0,d=0,p=1,q=1) */
static const uint64_t S22_HEX[22] = {
    0x043138c28ULL, 0x1010b0438ULL, 0x084150230ULL, 0x142188810ULL,
    0x1851e0608ULL, 0x1c60d8a20ULL, 0x0c7068e18ULL, 0x1010b44b9ULL,
    0x0841553b2ULL, 0x14218f8d6ULL, 0x1851e170bULL, 0x1c60dab64ULL,
    0x0c706efddULL, 0x04313bc6fULL, 0x14d434c81ULL, 0x18e435db2ULL,
    0x1cf4370f6ULL, 0x0cb401133ULL, 0x049402d44ULL, 0x10c4361c5ULL,
    0x08a403c77ULL, 0x008400000ULL
};

static inline uint8_t det_f2(const uint8_t rows[6], int n) {
    uint8_t m[6];
    for (int i = 0; i < n; i++) m[i] = rows[i];
    for (int col = 0; col < n; col++) {
        uint8_t bit = (uint8_t)(1U << col);
        int piv = -1;
        for (int r = col; r < n; r++) {
            if (m[r] & bit) { piv = r; break; }
        }
        if (piv < 0) return 0;
        if (piv != col) { uint8_t t = m[col]; m[col] = m[piv]; m[piv] = t; }
        uint8_t pv = m[col];
        for (int r = col + 1; r < n; r++) {
            if (m[r] & bit) m[r] ^= pv;
        }
    }
    return 1;
}

static uint64_t rng_s = 0x20261217cafe1234ULL;
static inline uint64_t xrand64(void) {
    uint64_t x = rng_s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_s = x;
    return x * 2685821657736338717ULL;
}

int main(void) {
    clock_t t0 = clock();
    uint8_t mats[22][6];
    for (int i = 0; i < 22; i++) {
        for (int r = 0; r < 6; r++) mats[i][r] = (uint8_t)((S22_HEX[i] >> (6 * r)) & 0x3fU);
        for (int j = 0; j < i; j++) {
            if (S22_HEX[i] == S22_HEX[j]) {
                fprintf(stderr, "FAIL: duplicate matrix at %d and %d\n", j, i);
                return 1;
            }
        }
    }

    /* 1. Exhaustive check of all 924 minor equations (k = 0..6) */
    int viol = 0, checked = 0;
    for (int rmask = 0; rmask < 64; rmask++) {
        int kr = 0, rlist[6];
        for (int r = 0; r < 6; r++) if ((rmask >> r) & 1) rlist[kr++] = r;
        for (int cmask = 0; cmask < 64; cmask++) {
            int kc = 0, clist[6];
            for (int c = 0; c < 6; c++) if ((cmask >> c) & 1) clist[kc++] = c;
            if (kr != kc) continue;
            checked++;
            uint8_t sum = 0;
            if (kr == 0) {
                sum = 22 & 1;
            } else {
                for (int i = 0; i < 22; i++) {
                    uint8_t sub[6];
                    for (int a = 0; a < kr; a++) {
                        uint8_t row = mats[i][rlist[a]];
                        uint8_t val = 0;
                        for (int b = 0; b < kr; b++) {
                            if ((row >> clist[b]) & 1) val |= (uint8_t)(1U << b);
                        }
                        sub[a] = val;
                    }
                    sum ^= det_f2(sub, kr);
                }
            }
            uint8_t target = (kr == 6) ? 1 : 0;
            if (sum != target) viol++;
        }
    }

    /* 2. Structured B checks: 0, I, all-ones, all 22 shifts, all 22*(21)/2 pairwise sums */
    uint64_t struct_tot = 0, struct_bad = 0;
    uint64_t specials[3] = {0ULL, 0x820820821ULL, 0xfffffffffULL};
    for (int s = 0; s < 3; s++) {
        uint8_t B[6];
        for (int r = 0; r < 6; r++) B[r] = (uint8_t)((specials[s] >> (6 * r)) & 0x3fU);
        uint8_t acc = 0;
        for (int i = 0; i < 22; i++) {
            uint8_t tmp[6];
            for (int r = 0; r < 6; r++) tmp[r] = mats[i][r] ^ B[r];
            acc ^= det_f2(tmp, 6);
        }
        struct_tot++;
        if (acc != 1) struct_bad++;
    }
    for (int a = 0; a < 22; a++) {
        for (int b = a; b < 22; b++) {
            uint64_t Bpack = (a == b) ? S22_HEX[a] : (S22_HEX[a] ^ S22_HEX[b]);
            uint8_t B[6];
            for (int r = 0; r < 6; r++) B[r] = (uint8_t)((Bpack >> (6 * r)) & 0x3fU);
            uint8_t acc = 0;
            for (int i = 0; i < 22; i++) {
                uint8_t tmp[6];
                for (int r = 0; r < 6; r++) tmp[r] = mats[i][r] ^ B[r];
                acc ^= det_f2(tmp, 6);
            }
            struct_tot++;
            if (acc != 1) struct_bad++;
        }
    }

    /* 3. 10,000,000 random B in M_6(F_2) */
    const uint64_t N_RAND = 10000000ULL;
    uint64_t rand_bad = 0;
    for (uint64_t t = 0; t < N_RAND; t++) {
        uint64_t Bpack = xrand64() & 0xfffffffffULL;
        uint8_t B[6];
        for (int r = 0; r < 6; r++) B[r] = (uint8_t)((Bpack >> (6 * r)) & 0x3fU);
        uint8_t acc = 0;
        for (int i = 0; i < 22; i++) {
            uint8_t tmp[6];
            for (int r = 0; r < 6; r++) tmp[r] = mats[i][r] ^ B[r];
            acc ^= det_f2(tmp, 6);
        }
        if (acc != 1) rand_bad++;
    }

    double dt = (double)(clock() - t0) / CLOCKS_PER_SEC;
    printf("=== Independent C99 Verifier for m=6, t=22 Witness S22 ===\n");
    printf("Distinct matrices: 22/22\n");
    printf("All %d minor equations: %d violations\n", checked, viol);
    printf("Structured B checks (%llu): %llu failures\n",
           (unsigned long long)struct_tot, (unsigned long long)struct_bad);
    printf("Random B checks (%llu): %llu failures\n",
           (unsigned long long)N_RAND, (unsigned long long)rand_bad);
    printf("Asymptotic base: 22^(1/6) = %.8f < 8^(1/4) = %.8f (BREAKS BARRIER!)\n", pow(22.0, 1.0/6.0), pow(8.0, 1.0/4.0));
    printf("Elapsed: %.2fs\n", dt);
    return (viol == 0 && struct_bad == 0 && rand_bad == 0) ? 0 : 1;
}
