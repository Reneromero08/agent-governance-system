/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (S22 General Law & All-m Asymptotic Breakthrough)
 * CORE_TARGET: Construct and exhaustively verify Frobenius-Schur lifting witnesses S20 (m=6), S30 (m=7), S38 (m=8), S62 (m=9), S76 (m=10)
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

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;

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
            if (a[r] & bit) {
                piv = r;
                break;
            }
        }
        if (piv < 0) return 0;
        if (piv != col) {
            uint16_t tmp = a[col];
            a[col] = a[piv];
            a[piv] = tmp;
        }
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
            for (int t = 0; t < k; t++) {
                v ^= ((A[r] >> t) & 1) & ((B[t] >> c) & 1);
            }
            if (v) row |= (uint16_t)(1u << c);
        }
        C[r] = row;
    }
}

/* Primitive companion matrices for F_{2^k}, k = 1..6 */
static void get_prim_gen(int k, uint16_t *g) {
    memset(g, 0, sizeof(uint16_t) * 12);
    if (k == 1) {
        g[0] = 1;
    } else if (k == 2) {
        /* x^2 + x + 1 */
        g[0] = 2; g[1] = 3;
    } else if (k == 3) {
        /* x^3 + x + 1 */
        g[0] = 2; g[1] = 4; g[2] = 3;
    } else if (k == 4) {
        /* x^4 + x + 1 */
        g[0] = 2; g[1] = 4; g[2] = 8; g[3] = 3;
    } else if (k == 5) {
        /* x^5 + x^2 + 1 */
        g[0] = 2; g[1] = 4; g[2] = 8; g[3] = 16; g[4] = 5;
    } else if (k == 6) {
        /* x^6 + x + 1 */
        g[0] = 2; g[1] = 4; g[2] = 8; g[3] = 16; g[4] = 32; g[5] = 3;
    }
}

static void build_field_powers(int k, uint16_t powers[64][12]) {
    int N = (1 << k) - 1;
    uint16_t g[12];
    get_prim_gen(k, g);
    memset(powers[0], 0, sizeof(uint16_t) * 12);
    for (int r = 0; r < k; r++) powers[0][r] = (uint16_t)(1u << r);
    for (int i = 1; i < N; i++) {
        mat_mul_small(powers[i - 1], g, powers[i], k);
    }
    uint16_t chk[12];
    mat_mul_small(powers[N - 1], g, chk, k);
    for (int r = 0; r < k; r++) {
        if (chk[r] != powers[0][r]) {
            fprintf(stderr, "ERROR: primitive generator order check failed for k=%d\n", k);
            exit(1);
        }
    }
}

/* Theorem 2: Odd m = 2k - 1, t = 2*(2^k - 1) exact construction */
static int build_odd_witness(int k, MatF2 *out) {
    int m = 2 * k - 1;
    int N = (1 << k) - 1;
    uint16_t powers[64][12];
    build_field_powers(k, powers);

    uint16_t E1[12], E2[12];
    memset(E1, 0, sizeof(E1));
    memset(E2, 0, sizeof(E2));
    for (int r = 0; r < k - 1; r++) E1[r] = (uint16_t)(1u << r);
    E2[k - 1] = (uint16_t)(1u << (k - 1));

    uint16_t mask_km1 = (uint16_t)((1u << (k - 1)) - 1u);
    int idx = 0;
    for (int i = 0; i < N; i++) {
        uint16_t tmp1[12], tl1[12], tmp2[12], tl2[12];
        mat_mul_small(powers[i], E1, tmp1, k);
        mat_mul_small(tmp1, powers[i], tl1, k);
        mat_mul_small(powers[i], E2, tmp2, k);
        mat_mul_small(tmp2, powers[i], tl2, k);

        MatF2 a1, a2;
        memset(&a1, 0, sizeof(a1));
        memset(&a2, 0, sizeof(a2));
        a1.m = m;
        a2.m = m;
        for (int r = 0; r < k; r++) {
            uint16_t tr = (uint16_t)((powers[i][r] & mask_km1) << k);
            a1.row[r] = (uint16_t)(tl1[r] | tr);
            a2.row[r] = (uint16_t)(tl2[r] | tr);
        }
        for (int r = 0; r < k - 1; r++) {
            a1.row[k + r] = powers[i][r];
            a2.row[k + r] = powers[i][r];
        }
        out[idx++] = a1;
        out[idx++] = a2;
    }
    return idx;
}

/* Theorem 1: Even m = 2k, t = 2*(2^k - 1) + t_k exact lifting from Tk */
static int build_even_witness(int k, const MatF2 *Tk, int t_k, MatF2 *out) {
    int m = 2 * k;
    int N = (1 << k) - 1;
    uint16_t powers[64][12];
    build_field_powers(k, powers);

    int idx = 0;
    for (int i = 0; i < N; i++) {
        int i2 = (2 * i) % N;
        MatF2 a1, a2;
        memset(&a1, 0, sizeof(a1));
        memset(&a2, 0, sizeof(a2));
        a1.m = m;
        a2.m = m;
        for (int r = 0; r < k; r++) {
            uint16_t yr = (uint16_t)(powers[i][r] << k);
            a1.row[r] = yr;
            a2.row[r] = (uint16_t)(powers[i2][r] | yr);
            a1.row[k + r] = powers[i][r];
            a2.row[k + r] = powers[i][r];
        }
        out[idx++] = a1;
        out[idx++] = a2;
    }
    for (int i = 0; i < t_k; i++) {
        MatF2 v;
        memset(&v, 0, sizeof(v));
        v.m = m;
        for (int r = 0; r < k; r++) {
            v.row[r] = Tk[i].row[r];
            v.row[k + r] = (uint16_t)(1u << (k + r));
        }
        out[idx++] = v;
    }
    return idx;
}

/* Canonical S8 (m=4, t=8) witness */
static int build_s8_m4(MatF2 *out) {
    static const uint16_t s8_hex[8] = {
        0x0000, 0x0421, 0x4d32, 0x21d9, 0x4853, 0x326f, 0x278d, 0x357b
    };
    for (int i = 0; i < 8; i++) {
        memset(&out[i], 0, sizeof(MatF2));
        out[i].m = 4;
        for (int r = 0; r < 4; r++) {
            out[i].row[r] = (uint16_t)((s8_hex[i] >> (4 * r)) & 0xfu);
        }
    }
    return 8;
}

/* Check distinctness */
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

/* Exhaustive verification over ALL C(2m, m) minors */
static int verify_all_minors(const MatF2 *S, int t, int m, int *total_out) {
    int masks_by_k[11][256];
    int count_by_k[11];
    memset(count_by_k, 0, sizeof(count_by_k));
    int limit = 1 << m;
    for (int mask = 0; mask < limit; mask++) {
        int pc = __builtin_popcount((unsigned)mask);
        masks_by_k[pc][count_by_k[pc]++] = mask;
    }

    int viol = 0;
    int total = 0;
    for (int k = 0; k <= m; k++) {
        int target = (k == m) ? 1 : 0;
        int nmasks = count_by_k[k];
        for (int ri = 0; ri < nmasks; ri++) {
            int rmask = masks_by_k[k][ri];
            int ridx[12];
            int rp = 0;
            for (int r = 0; r < m; r++) {
                if ((rmask >> r) & 1) ridx[rp++] = r;
            }
            for (int ci = 0; ci < nmasks; ci++) {
                int cmask = masks_by_k[k][ci];
                int cidx[12];
                int cp = 0;
                for (int c = 0; c < m; c++) {
                    if ((cmask >> c) & 1) cidx[cp++] = c;
                }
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
        uint64_t r1 = xorshift64();
        uint64_t r2 = xorshift64();
        for (int r = 0; r < m; r++) {
            if (r < 6) {
                B[r] = (uint16_t)((r1 >> (10 * r)) & mask);
            } else {
                B[r] = (uint16_t)((r2 >> (10 * (r - 6))) & mask);
            }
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

static void print_witness_rows(const char *name, const MatF2 *S, int t, int m) {
    printf("WITNESS %s m=%d t=%d:\n", name, m, t);
    for (int i = 0; i < t; i++) {
        printf("  [");
        for (int r = 0; r < m; r++) {
            printf("0x%03x%s", (unsigned)S[i].row[r], (r + 1 < m) ? ", " : "");
        }
        printf("],\n");
    }
}

int main(void) {
    MatF2 S6[16], S8[16], S14[32], S20[32], S30[64], S38[64], S62[128], S76[128];

    int t6  = build_odd_witness(2, S6);
    int t8  = build_s8_m4(S8);
    int t14 = build_odd_witness(3, S14);
    int t20 = build_even_witness(3, S6, t6, S20);
    int t30 = build_odd_witness(4, S30);
    int t38 = build_even_witness(4, S8, t8, S38);
    int t62 = build_odd_witness(5, S62);
    int t76 = build_even_witness(5, S14, t14, S76);

    struct {
        const char *name;
        MatF2 *S;
        int t;
        int m;
        int n_rand;
        int dump;
    } cases[] = {
        {"S6",  S6,  t6,  3, 100000,  0},
        {"S8",  S8,  t8,  4, 100000,  0},
        {"S14", S14, t14, 5, 500000,  0},
        {"S20", S20, t20, 6, 2000000, 1},
        {"S30", S30, t30, 7, 2000000, 1},
        {"S38", S38, t38, 8, 2000000, 1},
        {"S62", S62, t62, 9, 1000000, 0},
        {"S76", S76, t76, 10, 1000000, 0},
    };

    printf("=== Frobenius-Schur All-m Witness Construction & Exhaustive Verification ===\n");
    for (int ci = 0; ci < 8; ci++) {
        int tot = 0;
        int dist = count_distinct(cases[ci].S, cases[ci].t);
        int viol = verify_all_minors(cases[ci].S, cases[ci].t, cases[ci].m, &tot);
        int rfail = verify_random_B(cases[ci].S, cases[ci].t, cases[ci].m, cases[ci].n_rand);
        double base = pow((double)cases[ci].t, 1.0 / (double)cases[ci].m);
        printf("[%s] %s (m=%2d, t=%2d, base=%.6f): distinct=%d/%d, minors=%d/%d viol, rand_B=%d/%d fail\n",
               (dist == cases[ci].t && viol == 0 && rfail == 0) ? "PASS" : "FAIL",
               cases[ci].name, cases[ci].m, cases[ci].t, base,
               dist, cases[ci].t, viol, tot, rfail, cases[ci].n_rand);
        fflush(stdout);
        if (dist != cases[ci].t || viol != 0 || rfail != 0) return 1;
    }

    for (int ci = 0; ci < 8; ci++) {
        if (cases[ci].dump) {
            print_witness_rows(cases[ci].name, cases[ci].S, cases[ci].t, cases[ci].m);
        }
    }
    return 0;
}
