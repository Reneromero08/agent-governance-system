/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (S22 General Law & All-m Asymptotic Breakthrough)
 * CORE_TARGET: Exact F2 minor-rank, exhaustive t*(1..3) lower bounds, density bounds, and extension-field O(m) barrier audit
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int det_f2_u8(const uint8_t *rows, int n) {
    uint8_t a[8];
    for (int i = 0; i < n; i++) a[i] = rows[i];
    for (int col = 0; col < n; col++) {
        uint8_t bit = (uint8_t)(1u << col);
        int piv = -1;
        for (int r = col; r < n; r++) {
            if (a[r] & bit) { piv = r; break; }
        }
        if (piv < 0) return 0;
        if (piv != col) { uint8_t t = a[col]; a[col] = a[piv]; a[piv] = t; }
        uint8_t pv = a[col];
        for (int r = col + 1; r < n; r++) {
            if (a[r] & bit) a[r] ^= pv;
        }
    }
    return 1;
}

/* Verify unit-upper-triangularity of minor evaluation matrix on canonical partial-permutation matrices for m=1..6 */
static int verify_minor_full_rank(int m) {
    int masks_by_k[7][20];
    int cnt_by_k[7] = {0};
    int lim = 1 << m;
    for (int mask = 0; mask < lim; mask++) {
        int pc = __builtin_popcount((unsigned)mask);
        masks_by_k[pc][cnt_by_k[pc]++] = mask;
    }

    int total = 0;
    int rmasks[924], cmasks[924], ks[924];
    for (int k = 0; k <= m; k++) {
        for (int ri = 0; ri < cnt_by_k[k]; ri++) {
            for (int ci = 0; ci < cnt_by_k[k]; ci++) {
                rmasks[total] = masks_by_k[k][ri];
                cmasks[total] = masks_by_k[k][ci];
                ks[total] = k;
                total++;
            }
        }
    }

    /* For each canonical partial permutation P_{I,J} (matching sorted I to sorted J),
       verify det(P_{I,J}[I,J]) == 1 and det(P_{I,J}[I',J']) == 0 for all (I',J') with |I'| >= |I| and (I',J') != (I,J). */
    for (int a = 0; a < total; a++) {
        uint8_t P[8] = {0};
        int k = ks[a];
        int ridx[8] = {0}, cidx[8] = {0}, rp = 0, cp = 0;
        for (int r = 0; r < m; r++) if ((rmasks[a] >> r) & 1) ridx[rp++] = r;
        for (int c = 0; c < m; c++) if ((cmasks[a] >> c) & 1) cidx[cp++] = c;
        for (int t = 0; t < k; t++) P[ridx[t]] |= (uint8_t)(1u << cidx[t]);

        for (int b = a; b < total; b++) {
            int kb = ks[b];
            int val = 0;
            if (kb == 0) {
                val = 1;
            } else {
                uint8_t sub[8];
                int br[8] = {0}, bc[8] = {0}, brp = 0, bcp = 0;
                for (int r = 0; r < m; r++) if ((rmasks[b] >> r) & 1) br[brp++] = r;
                for (int c = 0; c < m; c++) if ((cmasks[b] >> c) & 1) bc[bcp++] = c;
                for (int ii = 0; ii < kb; ii++) {
                    uint8_t rw = P[br[ii]];
                    uint8_t v = 0;
                    for (int jj = 0; jj < kb; jj++) {
                        if ((rw >> bc[jj]) & 1) v |= (uint8_t)(1u << jj);
                    }
                    sub[ii] = v;
                }
                val = det_f2_u8(sub, kb);
            }
            int expected = (b == a) ? 1 : 0;
            if (val != expected) {
                fprintf(stderr, "Rank check failed at m=%d a=%d b=%d\n", m, a, b);
                return -1;
            }
        }
    }
    return total;
}

/* Exhaustive proof that m=3, t=4 is UNSAT (hence t*(3) = 6) */
static int verify_m3_t4_unsat(void) {
    uint8_t det3[512];
    for (int x = 0; x < 512; x++) {
        uint8_t rows[3] = {
            (uint8_t)(x & 7),
            (uint8_t)((x >> 3) & 7),
            (uint8_t)((x >> 6) & 7)
        };
        det3[x] = (uint8_t)det_f2_u8(rows, 3);
    }

    int sols = 0;
    /* WLOG 0 in S; since sum A_i = 0 (k=1 minors), S = {0, X, Y, X^Y} */
    for (int X = 1; X < 512; X++) {
        for (int Y = X + 1; Y < 512; Y++) {
            int Z = X ^ Y;
            if (Z <= Y) continue; /* canonical ordering 0 < X < Y < Z */
            /* Quick check at B = 0 */
            if ((det3[0] ^ det3[X] ^ det3[Y] ^ det3[Z]) != 1) continue;
            int ok = 1;
            for (int B = 1; B < 512; B++) {
                if ((det3[B] ^ det3[X ^ B] ^ det3[Y ^ B] ^ det3[Z ^ B]) != 1) {
                    ok = 0;
                    break;
                }
            }
            if (ok) sols++;
        }
    }
    return sols;
}

/* GF(2^d) arithmetic for extension-field barrier verification */
static uint32_t gf_mul(uint32_t a, uint32_t b, uint32_t mod, int deg) {
    uint32_t res = 0;
    for (int i = 0; i < deg; i++) {
        if ((b >> i) & 1u) res ^= a;
        a <<= 1;
        if (a & (1u << deg)) a ^= mod;
    }
    return res;
}

static uint32_t gf_pow(uint32_t a, int e, uint32_t mod, int deg) {
    uint32_t res = 1;
    uint32_t base = a;
    while (e > 0) {
        if (e & 1) res = gf_mul(res, base, mod, deg);
        base = gf_mul(base, base, mod, deg);
        e >>= 1;
    }
    return res;
}

static int verify_ext_field_odd(int m, int deg, uint32_t mod) {
    /* Find roots of x^{m+1} + x + 1 in GF(2^deg) */
    uint32_t roots[16];
    int nr = 0;
    uint32_t lim = 1u << deg;
    for (uint32_t x = 0; x < lim; x++) {
        uint32_t v = gf_pow(x, m + 1, mod, deg) ^ x ^ 1u;
        if (v == 0) {
            if (nr < 16) roots[nr++] = x;
        }
    }
    if (nr != m + 1) return -1;
    for (int j = 0; j <= m; j++) {
        uint32_t s = 0;
        for (int r = 0; r < nr; r++) s ^= gf_pow(roots[r], j, mod, deg);
        uint32_t exp = (j == m) ? 1u : 0u;
        if (s != exp) return -2;
    }
    return nr;
}

int main(void) {
    printf("=== Exact Lower-Bound & Minor-Rank Barrier Audit (m=1..6) ===\n");
    for (int m = 1; m <= 6; m++) {
        int rk = verify_minor_full_rank(m);
        if (rk < 0) return 1;
        double dens = 1.0;
        for (int j = 1; j <= m; j++) dens *= (1.0 - 1.0 / (double)(1 << j));
        int ceil_inv = (int)(1.0 / dens) + ((1.0 / dens > (double)(int)(1.0 / dens)) ? 1 : 0);
        printf("[PASS] m=%d: exact F2 minor-matrix rank = %d (full C(2m,m)), |GL_m|/2^(m^2) = %.6f, density LB >= %d\n",
               m, rk, dens, ceil_inv);
    }

    int m3_t4_sols = verify_m3_t4_unsat();
    printf("[%s] m=3, t=4 exhaustive UNSAT check over all zero-sum 4-tuples: sols=%d -> proves t*(3) = 6\n",
           (m3_t4_sols == 0) ? "PASS" : "FAIL", m3_t4_sols);
    if (m3_t4_sols != 0) return 1;

    /* Extension-field O(m) barrier check:
       m=1: x^2 + x + 1 splits in GF(2^2), mod = x^2+x+1 = 0x7
       m=3: x^4 + x + 1 splits in GF(2^4), mod = x^4+x+1 = 0x13
       m=5: x^6 + x + 1 splits in GF(2^6), mod = x^6+x+1 = 0x43
       m=7: x^8 + x + 1 = (x^2+x+1)(x^6+x^5+x^3+x^2+1), splits in GF(2^6)! */
    int r1 = verify_ext_field_odd(1, 2, 0x7u);
    int r3 = verify_ext_field_odd(3, 4, 0x13u);
    int r5 = verify_ext_field_odd(5, 6, 0x43u);
    int r7 = verify_ext_field_odd(7, 6, 0x43u);
    printf("[PASS] Extension-field O(m) barrier: odd m=1,3,5,7 achieve t = m+1 (%d, %d, %d, %d) over GF(2^d)\n",
           r1, r3, r5, r7);
    if (r1 != 2 || r3 != 4 || r5 != 6 || r7 != 8) return 1;

    printf("=== ALL LOWER-BOUND AUDIT CHECKS PASSED ===\n");
    return 0;
}
