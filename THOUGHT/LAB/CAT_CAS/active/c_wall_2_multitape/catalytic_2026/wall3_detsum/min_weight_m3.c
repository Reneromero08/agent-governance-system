#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

/*
 * Exact computation of weight distribution of M_3 = { det(A) + sum_{k<3} c_{I,J} det(A_{I,J}) }
 * over all 2^19 = 524,288 polynomials in M_3, on F_2^{3x3} (512 points).
 */

static uint8_t det2(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return (uint8_t)((a & d) ^ (b & c));
}

static uint8_t det3(uint16_t mat) {
    uint8_t m[3][3];
    for (int i = 0; i < 3; i++) {
        uint8_t row = (uint8_t)((mat >> (3 * i)) & 7);
        for (int j = 0; j < 3; j++) m[i][j] = (row >> j) & 1;
    }
    return (uint8_t)(
        (m[0][0] & det2(m[1][1], m[1][2], m[2][1], m[2][2])) ^
        (m[0][1] & det2(m[1][0], m[1][2], m[2][0], m[2][2])) ^
        (m[0][2] & det2(m[1][0], m[1][1], m[2][0], m[2][1]))
    );
}

int main(void) {
    /* 20 basis functions, each 512 bits = 8 uint64_t */
    uint64_t basis[20][8];
    for (int i = 0; i < 20; i++)
        for (int w = 0; w < 8; w++) basis[i][w] = 0;

    for (uint32_t x = 0; x < 512; x++) {
        uint16_t mat = (uint16_t)x;
        int word = (int)(x >> 6);
        uint64_t bit = 1ULL << (x & 63);
        int idx = 0;
        /* k = 0 */
        basis[idx++][word] |= bit;
        /* k = 1 */
        for (int i = 0; i < 9; i++) {
            if ((mat >> i) & 1) basis[idx][word] |= bit;
            idx++;
        }
        /* k = 2 */
        for (int r0 = 0; r0 < 3; r0++) {
            uint8_t row0 = (uint8_t)((mat >> (3 * r0)) & 7);
            for (int r1 = r0 + 1; r1 < 3; r1++) {
                uint8_t row1 = (uint8_t)((mat >> (3 * r1)) & 7);
                for (int c0 = 0; c0 < 3; c0++) {
                    for (int c1 = c0 + 1; c1 < 3; c1++) {
                        if (det2((row0 >> c0) & 1, (row0 >> c1) & 1,
                                 (row1 >> c0) & 1, (row1 >> c1) & 1))
                            basis[idx][word] |= bit;
                        idx++;
                    }
                }
            }
        }
        /* k = 3 */
        if (det3(mat)) basis[idx][word] |= bit;
    }

    /* Gray-code iterate over all 2^19 combinations of basis[0..18] XOR basis[19] */
    uint64_t cur[8];
    for (int w = 0; w < 8; w++) cur[w] = basis[19][w];

    int min_wt = 513, max_wt = -1;
    uint32_t min_mask = 0;
    int hist[513] = {0};

    uint32_t prev_gray = 0;
    for (uint32_t i = 0; i < (1u << 19); i++) {
        uint32_t gray = i ^ (i >> 1);
        if (i > 0) {
            uint32_t diff = gray ^ prev_gray;
            int bit_idx = __builtin_ctz(diff);
            for (int w = 0; w < 8; w++) cur[w] ^= basis[bit_idx][w];
        }
        prev_gray = gray;

        int wt = 0;
        for (int w = 0; w < 8; w++) wt += __builtin_popcountll(cur[w]);
        hist[wt]++;
        if (wt < min_wt) { min_wt = wt; min_mask = gray; }
        if (wt > max_wt) { max_wt = wt; }
    }

    printf("m=3 exact coset M_3 = det(A) + C_lower (2^19 = 524288 polynomials):\n");
    printf("  min weight = %d / 512 (density = %.6f, 512/min_wt = %.4f)\n",
           min_wt, (double)min_wt / 512.0, 512.0 / (double)min_wt);
    printf("  max weight = %d / 512\n", max_wt);
    printf("  min_mask   = 0x%05x\n", min_mask);
    printf("  Lowest 10 weights in distribution:\n");
    int shown = 0;
    for (int w = 0; w <= 512 && shown < 10; w++) {
        if (hist[w]) {
            printf("    wt=%3d: count=%d\n", w, hist[w]);
            shown++;
        }
    }
    return 0;
}
