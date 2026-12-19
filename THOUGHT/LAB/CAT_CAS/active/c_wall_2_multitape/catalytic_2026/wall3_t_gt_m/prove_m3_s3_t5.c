#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Exhaustive check of m=3, s=3, t=5 (4 matrices A0, A1, A2, A3 in F_2^{3x3}).
 * Necessary condition for m=3, s=3:
 * Since s=3, the only degree-3 monomial is r1*r2*r3.
 * Its degree-2-in-r derivative is r1*r2*(Ax)_3 ^ r1*r3*(Ax)_2 ^ r2*r3*(Ax)_1.
 * For these to cancel across the subset S = {j : c_j(r1*r2*r3) = 1}, we MUST have:
 *   XOR_{j in S} A_j = 0
 * AND the coefficient of x1*x2*x3 is XOR_{j in S} det(A_j) = 1.
 * Hence S must contain at least one invertible matrix (WLOG A0 = I_3 by GL(3,2) symmetry!),
 * and |S| >= 3 (since |S|=1 => A0=0 contradiction; |S|=2 => A0=A1 => sum det = 0).
 * For t=5 (4 matrices A0, A1, A2, A3), either:
 *   Case A: |S| = 4 => A0 = I_3, A1, A2 in F_2^{3x3}, A3 = I_3 ^ A1 ^ A2,
 *           with odd number of full-rank matrices among {A0, A1, A2, A3}.
 *   Case B: |S| = 3 => A0 = I_3, A1 in F_2^{3x3}, A2 = I_3 ^ A1 (odd full-rank count),
 *           and A3 in F_2^{3x3} arbitrary.
 * Both cases have at most 512 * 512 = 262,144 tuples!
 * We check EVERY SINGLE ONE exhaustively!
 */

static uint64_t col_vecs[512][7];
static uint8_t is_full_rank[512];

static int mat_rank3(int c0, int c1, int c2) {
    int b[3], r = 0;
    int cols[3] = {c0, c1, c2};
    for (int i = 0; i < 3; i++) {
        int v = cols[i];
        for (int j = 0; j < r; j++) {
            if ((v ^ b[j]) < v) v ^= b[j];
        }
        if (v) {
            int p = r;
            while (p > 0 && b[p-1] < v) { b[p] = b[p-1]; p--; }
            b[p] = v;
            r++;
        }
    }
    return r;
}

static void precompute(void) {
    for (int id = 0; id < 512; id++) {
        int c0 = id & 7;
        int c1 = (id >> 3) & 7;
        int c2 = (id >> 6) & 7;
        is_full_rank[id] = (mat_rank3(c0, c1, c2) == 3) ? 1 : 0;
        int shifts[7];
        for (int x = 1; x <= 7; x++) {
            int v = 0;
            if (x & 1) v ^= c0;
            if (x & 2) v ^= c1;
            if (x & 4) v ^= c2;
            shifts[x - 1] = v;
        }
        for (int u = 1; u <= 7; u++) {
            uint64_t vec = 0;
            for (int xi = 0; xi < 7; xi++) {
                int v = shifts[xi];
                if (v == 0) continue;
                vec ^= (1ULL << (xi * 8 + u));
                vec ^= (1ULL << (xi * 8 + (u ^ v)));
            }
            col_vecs[id][u - 1] = vec;
        }
    }
}

static inline int check_tuple(const int *ids, int k) {
    uint64_t basis[56];
    memset(basis, 0, sizeof(basis));
    for (int j = 0; j < k; j++) {
        const uint64_t *cv = col_vecs[ids[j]];
        for (int u = 0; u < 7; u++) {
            uint64_t v = cv[u];
            while (v) {
                int b = 63 - __builtin_clzll(v);
                if (basis[b]) v ^= basis[b];
                else { basis[b] = v; break; }
            }
        }
    }
    uint64_t target = 0xFFULL << (6 * 8);
    while (target) {
        int b = 63 - __builtin_clzll(target);
        if (basis[b]) target ^= basis[b];
        else return 0;
    }
    return 1;
}

int main(void) {
    precompute();
    int I3 = 1 | (2 << 3) | (4 << 6);

    long long checked_A = 0, sat_A = 0;
    for (int a1 = 0; a1 < 512; a1++) {
        for (int a2 = a1; a2 < 512; a2++) {
            int a3 = I3 ^ a1 ^ a2;
            int fr = 1 + is_full_rank[a1] + is_full_rank[a2] + is_full_rank[a3];
            if ((fr & 1) == 0) continue;
            checked_A++;
            int ids[4] = {I3, a1, a2, a3};
            if (check_tuple(ids, 4)) {
                sat_A++;
                printf("SAT Case A: %d %d %d %d\n", I3, a1, a2, a3);
            }
        }
    }

    long long checked_B = 0, sat_B = 0;
    for (int a1 = 0; a1 < 512; a1++) {
        int a2 = I3 ^ a1;
        int fr = 1 + is_full_rank[a1] + is_full_rank[a2];
        if ((fr & 1) == 0) continue;
        for (int a3 = 0; a3 < 512; a3++) {
            checked_B++;
            int ids[4] = {I3, a1, a2, a3};
            if (check_tuple(ids, 4)) {
                sat_B++;
                printf("SAT Case B: %d %d %d %d\n", I3, a1, a2, a3);
            }
        }
    }

    printf("EXHAUSTIVE m=3 s=3 t=5: CaseA checked=%lld sat=%lld | CaseB checked=%lld sat=%lld\n",
           checked_A, sat_A, checked_B, sat_B);
    return 0;
}
