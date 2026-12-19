/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (r-Block Frobenius-Schur Breakthrough)
 * CORE_TARGET: Construct and exhaustively verify Tower-Field r=3 carry-free witnesses at k=2 (m=6, t=32) and k=3 (m=9, t=132) over all C(2m,m) minors and 1,000,000 random B
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
    int m;
    uint16_t row[12];
} MatF2;

static uint64_t rng_state = 0x202612179e3779b9ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static int det_f2_rows(const uint16_t *rows, int n) {
    uint16_t a[12];
    for (int i = 0; i < n; i++) a[i] = rows[i];
    for (int col = 0; col < n; col++) {
        uint16_t bit = (uint16_t)(1u << col);
        int piv = -1;
        for (int r = col; r < n; r++) {
            if (a[r] & bit) { piv = r; break; }
        }
        if (piv < 0) return 0;
        if (piv != col) { uint16_t t = a[col]; a[col] = a[piv]; a[piv] = t; }
        uint16_t pv = a[col];
        for (int r = col + 1; r < n; r++) {
            if (a[r] & bit) a[r] ^= pv;
        }
    }
    return 1;
}

static void mat_mul_small(const uint16_t *A, const uint16_t *B, uint16_t *C, int k) {
    for (int r = 0; r < k; r++) {
        uint16_t row = 0;
        for (int c = 0; c < k; c++) {
            int v = 0;
            for (int t = 0; t < k; t++) v ^= ((A[r] >> t) & 1) & ((B[t] >> c) & 1);
            if (v) row |= (uint16_t)(1u << c);
        }
        C[r] = row;
    }
}

static void build_field_powers(int k, uint16_t powers[16][6]) {
    int N = (1 << k) - 1;
    uint16_t g[6] = {0};
    if (k == 2) { g[0] = 2; g[1] = 3; }
    else if (k == 3) { g[0] = 2; g[1] = 4; g[2] = 3; }
    memset(powers[0], 0, sizeof(powers[0]));
    for (int r = 0; r < k; r++) powers[0][r] = (uint16_t)(1u << r);
    for (int i = 1; i < N; i++) mat_mul_small(powers[i - 1], g, powers[i], k);
}

static int build_s8_m4(MatF2 *out) {
    static const uint16_t s8_hex[8] = {
        0x0000, 0x0421, 0x4d32, 0x21d9, 0x4853, 0x326f, 0x278d, 0x357b
    };
    for (int i = 0; i < 8; i++) {
        memset(&out[i], 0, sizeof(MatF2));
        out[i].m = 4;
        for (int r = 0; r < 4; r++) out[i].row[r] = (uint16_t)((s8_hex[i] >> (4 * r)) & 0xfu);
    }
    return 8;
}

static int build_s6_m3(MatF2 *out) {
    uint16_t pw[16][6];
    build_field_powers(2, pw);
    uint16_t E1[6] = {1, 0, 0, 0, 0, 0};
    uint16_t E2[6] = {0, 2, 0, 0, 0, 0};
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        uint16_t t1[6], tl1[6], t2[6], tl2[6];
        mat_mul_small(pw[i], E1, t1, 2);
        mat_mul_small(t1, pw[i], tl1, 2);
        mat_mul_small(pw[i], E2, t2, 2);
        mat_mul_small(t2, pw[i], tl2, 2);
        MatF2 a1, a2;
        memset(&a1, 0, sizeof(a1));
        memset(&a2, 0, sizeof(a2));
        a1.m = 3; a2.m = 3;
        for (int r = 0; r < 2; r++) {
            uint16_t tr = (uint16_t)((pw[i][r] & 1u) << 2);
            a1.row[r] = (uint16_t)(tl1[r] | tr);
            a2.row[r] = (uint16_t)(tl2[r] | tr);
        }
        a1.row[2] = pw[i][0];
        a2.row[2] = pw[i][0];
        out[idx++] = a1;
        out[idx++] = a2;
    }
    return idx;
}

static int build_s20_m6(MatF2 *out) {
    MatF2 S6[8];
    int t6 = build_s6_m3(S6);
    uint16_t pw[16][6];
    build_field_powers(3, pw);
    int idx = 0;
    for (int i = 0; i < 7; i++) {
        int i2 = (2 * i) % 7;
        MatF2 a1, a2;
        memset(&a1, 0, sizeof(a1));
        memset(&a2, 0, sizeof(a2));
        a1.m = 6; a2.m = 6;
        for (int r = 0; r < 3; r++) {
            uint16_t yr = (uint16_t)(pw[i][r] << 3);
            a1.row[r] = yr;
            a2.row[r] = (uint16_t)(pw[i2][r] | yr);
            a1.row[3 + r] = pw[i][r];
            a2.row[3 + r] = pw[i][r];
        }
        out[idx++] = a1;
        out[idx++] = a2;
    }
    for (int i = 0; i < t6; i++) {
        MatF2 v;
        memset(&v, 0, sizeof(v));
        v.m = 6;
        for (int r = 0; r < 3; r++) {
            v.row[r] = S6[i].row[r];
            v.row[3 + r] = (uint16_t)(1u << (3 + r));
        }
        out[idx++] = v;
    }
    return idx;
}

/* Exact Tower-Field r=3 witness: m = 3k, t = 2*2^k*(2^k - 1) + t_{2k} */
static int build_tower_r3_witness(int k, const MatF2 *T2k, int t2k, MatF2 *out) {
    int m = 3 * k;
    int N = (1 << k) - 1;
    uint16_t pw[16][6];
    build_field_powers(k, pw);
    int idx = 0;

    /* c2 = 0: 2*N matrices */
    for (int i1 = 0; i1 < N; i1++) {
        int i1_2 = (2 * i1) % N;
        for (int c1 = 0; c1 < 2; c1++) {
            MatF2 a;
            memset(&a, 0, sizeof(a));
            a.m = m;
            for (int r = 0; r < k; r++) {
                uint16_t b00 = c1 ? pw[i1_2][r] : 0;
                uint16_t b02 = (uint16_t)(pw[i1][r] << (2 * k));
                a.row[r] = (uint16_t)(b00 | b02);
                a.row[k + r] = 0;
                a.row[2 * k + r] = pw[i1][r];
            }
            out[idx++] = a;
        }
    }
    /* c2 = 1: 2*N*N matrices */
    for (int i1 = 0; i1 < N; i1++) {
        int i1_2 = (2 * i1) % N;
        for (int i2 = 0; i2 < N; i2++) {
            int i2_2 = (2 * i2) % N;
            for (int c1 = 0; c1 < 2; c1++) {
                MatF2 a;
                memset(&a, 0, sizeof(a));
                a.m = m;
                for (int r = 0; r < k; r++) {
                    uint16_t b00 = c1 ? pw[i1_2][r] : 0;
                    uint16_t b02 = (uint16_t)(pw[i1][r] << (2 * k));
                    a.row[r] = (uint16_t)(b00 | b02);
                    a.row[k + r] = (uint16_t)(pw[i2_2][r] << k);
                    a.row[2 * k + r] = pw[i1][r];
                }
                out[idx++] = a;
            }
        }
    }
    /* Complement block: diag(A_{2k}, I_k) for A_{2k} in T2k */
    for (int i = 0; i < t2k; i++) {
        MatF2 v;
        memset(&v, 0, sizeof(v));
        v.m = m;
        for (int r = 0; r < 2 * k; r++) v.row[r] = T2k[i].row[r];
        for (int r = 0; r < k; r++) v.row[2 * k + r] = (uint16_t)(1u << (2 * k + r));
        out[idx++] = v;
    }
    return idx;
}

static int count_distinct(const MatF2 *S, int t) {
    int cnt = 0;
    for (int i = 0; i < t; i++) {
        int dup = 0;
        for (int j = 0; j < i; j++) {
            if (memcmp(S[i].row, S[j].row, sizeof(uint16_t) * (size_t)S[i].m) == 0) {
                dup = 1;
                break;
            }
        }
        if (!dup) cnt++;
    }
    return cnt;
}

static int verify_all_minors(const MatF2 *S, int t, int m, int *total_out) {
    int masks_by_k[10][128];
    int count_by_k[10] = {0};
    int limit = 1 << m;
    for (int mask = 0; mask < limit; mask++) {
        int pc = __builtin_popcount((unsigned)mask);
        masks_by_k[pc][count_by_k[pc]++] = mask;
    }
    int viol = 0, total = 0;
    for (int k = 0; k <= m; k++) {
        int target = (k == m) ? 1 : 0;
        int nmasks = count_by_k[k];
        for (int ri = 0; ri < nmasks; ri++) {
            int rmask = masks_by_k[k][ri];
            int ridx[12], rp = 0;
            for (int r = 0; r < m; r++) if ((rmask >> r) & 1) ridx[rp++] = r;
            for (int ci = 0; ci < nmasks; ci++) {
                int cmask = masks_by_k[k][ci];
                int cidx[12], cp = 0;
                for (int c = 0; c < m; c++) if ((cmask >> c) & 1) cidx[cp++] = c;
                total++;
                int sum = 0;
                if (k == 0) {
                    sum = t & 1;
                } else {
                    for (int a = 0; a < t; a++) {
                        uint16_t sub[12];
                        for (int ii = 0; ii < k; ii++) {
                            uint16_t rw = S[a].row[ridx[ii]];
                            uint16_t val = 0;
                            for (int jj = 0; jj < k; jj++) {
                                if ((rw >> cidx[jj]) & 1) val |= (uint16_t)(1u << jj);
                            }
                            sub[ii] = val;
                        }
                        sum ^= det_f2_rows(sub, k);
                    }
                }
                if (sum != target) viol++;
            }
        }
    }
    *total_out = total;
    return viol;
}

static int verify_random_B(const MatF2 *S, int t, int m, int n_trials) {
    uint16_t mask = (uint16_t)((1u << m) - 1u);
    int fails = 0;
    for (int tr = 0; tr < n_trials; tr++) {
        uint16_t B[12];
        uint64_t r1 = xorshift64(), r2 = xorshift64();
        for (int r = 0; r < m; r++) {
            B[r] = (uint16_t)((r < 6 ? (r1 >> (10 * r)) : (r2 >> (10 * (r - 6)))) & mask);
        }
        int sum = 0;
        for (int a = 0; a < t; a++) {
            uint16_t M[12];
            for (int r = 0; r < m; r++) M[r] = (uint16_t)(S[a].row[r] ^ B[r]);
            sum ^= det_f2_rows(M, m);
        }
        if (sum != 1) fails++;
    }
    return fails;
}

int main(void) {
    MatF2 S8[16], S20[32], T32[64], T132[160];
    int t8 = build_s8_m4(S8);
    int t20 = build_s20_m6(S20);
    int t32 = build_tower_r3_witness(2, S8, t8, T32);
    int t132 = build_tower_r3_witness(3, S20, t20, T132);

    printf("=== Exhaustive Verification of Tower-Field r=3 Carry-Free Witnesses ===\n");
    int tot6 = 0, dist6 = count_distinct(T32, t32);
    int viol6 = verify_all_minors(T32, t32, 6, &tot6);
    int rfail6 = verify_random_B(T32, t32, 6, 1000000);
    printf("[%s] Tower3_k2 (m=6, t=%d, base=%.6f): distinct=%d/%d, minors=%d/%d viol, rand_B=%d/1000000 fail\n",
           (dist6 == t32 && viol6 == 0 && rfail6 == 0) ? "PASS" : "FAIL",
           t32, pow((double)t32, 1.0 / 6.0), dist6, t32, viol6, tot6, rfail6);

    int tot9 = 0, dist9 = count_distinct(T132, t132);
    int viol9 = verify_all_minors(T132, t132, 9, &tot9);
    int rfail9 = verify_random_B(T132, t132, 9, 1000000);
    printf("[%s] Tower3_k3 (m=9, t=%d, base=%.6f): distinct=%d/%d, minors=%d/%d viol, rand_B=%d/1000000 fail\n",
           (dist9 == t132 && viol9 == 0 && rfail9 == 0) ? "PASS" : "FAIL",
           t132, pow((double)t132, 1.0 / 9.0), dist9, t132, viol9, tot9, rfail9);

    if (dist6 != t32 || viol6 != 0 || rfail6 != 0 || dist9 != t132 || viol9 != 0 || rfail9 != 0) return 1;
    return 0;
}
