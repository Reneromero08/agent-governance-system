#include <stdio.h>
#include <stdint.h>
#include <time.h>

/*
 * Independent standalone C99 verifier for m = 5, t = 14 Determinant-Sum witness S_14.
 * Verifies:
 *   1. Distinctness (14 unique matrices)
 *   2. All C(10, 5) = 252 minor equations via direct Gaussian elimination
 *   3. Exhaustive evaluation of sum_{A in S_14} det(A ^ B) == 1 across ALL 2^25 = 33,554,432 B in M_5(F_2)
 */

static const uint32_t S14[14] = {
    0x0110133, 0x022700a, 0x041b360, 0x033797e, 0x063c7ee, 0x072ca5d, 0x050b694,
    0x0111df0, 0x02274ad, 0x041a321, 0x033611a, 0x063d308, 0x072c278, 0x050ba16
};

static uint8_t det_ge(uint8_t rows[5], int m) {
    uint8_t a[5];
    for (int i = 0; i < m; i++) a[i] = rows[i];
    for (int c = 0; c < m; c++) {
        int piv = -1;
        for (int i = c; i < m; i++) {
            if ((a[i] >> c) & 1) { piv = i; break; }
        }
        if (piv < 0) return 0;
        if (piv != c) { uint8_t t = a[c]; a[c] = a[piv]; a[piv] = t; }
        for (int i = c + 1; i < m; i++) {
            if ((a[i] >> c) & 1) a[i] ^= a[c];
        }
    }
    return 1;
}

static inline uint8_t det5_ge(uint32_t A) {
    uint8_t rows[5] = {
        (uint8_t)(A & 31),
        (uint8_t)((A >> 5) & 31),
        (uint8_t)((A >> 10) & 31),
        (uint8_t)((A >> 15) & 31),
        (uint8_t)((A >> 20) & 31)
    };
    return det_ge(rows, 5);
}

int main(void) {
    /* 1. Distinctness */
    int dups = 0;
    for (int i = 0; i < 14; i++)
        for (int j = i + 1; j < 14; j++)
            if (S14[i] == S14[j]) dups++;
    printf("Distinct matrices: %d/14 (dups=%d)\n", 14 - dups, dups);

    /* 2. All 252 minors via direct Gaussian elimination */
    int total_minors = 0, minor_viol = 0;
    for (int k = 0; k <= 5; k++) {
        int kv = 0, kc = 0;
        for (int rmask = 0; rmask < 32; rmask++) {
            if (__builtin_popcount((unsigned)rmask) != k) continue;
            int ridx[5], rn = 0;
            for (int r = 0; r < 5; r++) if ((rmask >> r) & 1) ridx[rn++] = r;
            for (int cmask = 0; cmask < 32; cmask++) {
                if (__builtin_popcount((unsigned)cmask) != k) continue;
                int cidx[5], cn = 0;
                for (int c = 0; c < 5; c++) if ((cmask >> c) & 1) cidx[cn++] = c;
                uint8_t s = 0;
                for (int m = 0; m < 14; m++) {
                    if (k == 0) {
                        s ^= 1;
                    } else {
                        uint8_t sub[5] = {0, 0, 0, 0, 0};
                        for (int i = 0; i < k; i++) {
                            uint8_t row = (uint8_t)((S14[m] >> (5 * ridx[i])) & 31);
                            uint8_t packed = 0;
                            for (int j = 0; j < k; j++) {
                                if ((row >> cidx[j]) & 1) packed |= (uint8_t)(1u << j);
                            }
                            sub[i] = packed;
                        }
                        s ^= det_ge(sub, k);
                    }
                }
                uint8_t expected = (k == 5) ? 1 : 0;
                if (s != expected) kv++;
                kc++;
            }
        }
        printf("  k=%d: %3d minors checked, violations=%d\n", k, kc, kv);
        total_minors += kc;
        minor_viol += kv;
    }
    printf("Total minors checked: %d, total violations: %d\n", total_minors, minor_viol);

    /* 3. Exhaustive verification on ALL 2^25 = 33,554,432 matrices B */
    clock_t t0 = clock();
    uint32_t bad_B = 0;
    uint32_t total_B = 1u << 25;
    for (uint32_t B = 0; B < total_B; B++) {
        uint8_t s = 0;
        for (int i = 0; i < 14; i++) {
            s ^= det5_ge(S14[i] ^ B);
        }
        if (s != 1) bad_B++;
    }
    double dt = (double)(clock() - t0) / CLOCKS_PER_SEC;
    printf("Exhaustive check across all %u matrices B in M_5(F_2): bad=%u (%.2fs)\n",
           total_B, bad_B, dt);
    return (dups == 0 && minor_viol == 0 && bad_B == 0) ? 0 : 1;
}
