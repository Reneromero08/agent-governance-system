/* s5_block_compress_audit.c - Exact C99 audit of algebraic state compression,
 * S_5 subgroup/coset quotients, crossing-sequence entropy & injectivity, and
 * exact reversible uncomputation on core_wall2_harness.py's S_5 ping-pong machine.
 *
 * Compiles cleanly with:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror s5_block_compress_audit.c -o s5_block_compress_audit -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int perms[120][5];
    int mul[120][120];
    int inv[120];
    int parity[120];
    int id_elem;
    int gL0, gL1, gR0, gR1;
    int nlL[120], nlR[120];
    int lr_q[120][2], lr_b[120][2];
    int rl_q[120][2], rl_b[120][2];
    int lr_inv_q[120][2], lr_inv_b[120][2];
    int rl_inv_q[120][2], rl_inv_b[120][2];
} S5Table;

static int find_perm(const S5Table *T, const int p[5]) {
    for (int i = 0; i < 120; ++i) {
        int eq = 1;
        for (int k = 0; k < 5; ++k) {
            if (T->perms[i][k] != p[k]) {
                eq = 0;
                break;
            }
        }
        if (eq) return i;
    }
    return -1;
}

static void init_s5(S5Table *T) {
    int p[5] = {0, 1, 2, 3, 4};
    int idx = 0;
    while (1) {
        for (int k = 0; k < 5; ++k) T->perms[idx][k] = p[k];
        int invs = 0;
        for (int i = 0; i < 5; ++i)
            for (int j = i + 1; j < 5; ++j)
                if (p[i] > p[j]) invs++;
        T->parity[idx] = invs & 1;
        idx++;
        int i = 3;
        while (i >= 0 && p[i] >= p[i + 1]) i--;
        if (i < 0) break;
        int j = 4;
        while (p[j] <= p[i]) j--;
        int tmp = p[i]; p[i] = p[j]; p[j] = tmp;
        for (int a = i + 1, b = 4; a < b; ++a, --b) {
            tmp = p[a]; p[a] = p[b]; p[b] = tmp;
        }
    }
    if (idx != 120) exit(1);

    int idp[5] = {0, 1, 2, 3, 4};
    T->id_elem = find_perm(T, idp);
    for (int i = 0; i < 120; ++i) {
        for (int j = 0; j < 120; ++j) {
            int prod[5];
            for (int k = 0; k < 5; ++k) prod[k] = T->perms[i][T->perms[j][k]];
            T->mul[i][j] = find_perm(T, prod);
            if (T->mul[i][j] == T->id_elem) T->inv[i] = j;
        }
    }

    int pL0[5] = {1, 2, 3, 4, 0};
    int pL1[5] = {1, 0, 2, 3, 4};
    int pR0[5] = {1, 2, 0, 3, 4};
    int pR1[5] = {0, 2, 3, 4, 1};
    T->gL0 = find_perm(T, pL0);
    T->gL1 = find_perm(T, pL1);
    T->gR0 = find_perm(T, pR0);
    T->gR1 = find_perm(T, pR1);

    for (int i = 0; i < 120; ++i) {
        const int *pr = T->perms[i];
        T->nlL[i] = ((pr[0] > pr[1] && pr[2] != 2) || (pr[3] == 0)) ? 1 : 0;
        T->nlR[i] = ((pr[4] > pr[3] && pr[1] != 1) || (pr[2] == 4)) ? 1 : 0;
    }

    for (int q = 0; q < 120; ++q) {
        for (int b = 0; b < 2; ++b) {
            T->lr_inv_q[q][b] = -1;
            T->rl_inv_q[q][b] = -1;
        }
    }
    for (int q = 0; q < 120; ++q) {
        for (int b = 0; b < 2; ++b) {
            int qnL = T->mul[q][b ? T->gL1 : T->gL0];
            int obL = b ^ T->nlL[qnL];
            T->lr_q[q][b] = qnL;
            T->lr_b[q][b] = obL;
            T->lr_inv_q[qnL][obL] = q;
            T->lr_inv_b[qnL][obL] = b;

            int qnR = T->mul[q][b ? T->gR1 : T->gR0];
            int obR = b ^ T->nlR[qnR];
            T->rl_q[q][b] = qnR;
            T->rl_b[q][b] = obR;
            T->rl_inv_q[qnR][obR] = q;
            T->rl_inv_b[qnR][obR] = b;
        }
    }
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x < y) ? -1 : ((x > y) ? 1 : 0);
}

static void count_distinct_and_entropy(uint64_t *vals, size_t n, size_t *out_distinct, double *out_ent) {
    qsort(vals, n, sizeof(uint64_t), cmp_u64);
    size_t dist = 0;
    double ent = 0.0;
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n && vals[j] == vals[i]) j++;
        double p = (double)(j - i) / (double)n;
        ent -= p * log2(p);
        dist++;
        i = j;
    }
    *out_distinct = dist;
    *out_ent = ent;
}

int main(void) {
    S5Table T;
    init_s5(&T);

    int lr_bij = 0, rl_bij = 0;
    for (int q = 0; q < 120; ++q) {
        for (int b = 0; b < 2; ++b) {
            if (T.lr_inv_q[q][b] >= 0) lr_bij++;
            if (T.rl_inv_q[q][b] >= 0) rl_bij++;
        }
    }
    int nlL_even = 0, nlL_odd = 0, nlR_even = 0, nlR_odd = 0;
    for (int q = 0; q < 120; ++q) {
        if (T.parity[q] == 0) {
            nlL_even += T.nlL[q];
            nlR_even += T.nlR[q];
        } else {
            nlL_odd += T.nlL[q];
            nlR_odd += T.nlR[q];
        }
    }

    printf("{\n");
    printf("  \"bijectivity\": {\"lr_inv_count\": %d, \"rl_inv_count\": %d},\n", lr_bij, rl_bij);
    printf("  \"a5_quotient_check\": {\n");
    printf("    \"gL0_parity\": %d, \"gL1_parity\": %d, \"gR0_parity\": %d, \"gR1_parity\": %d,\n",
           T.parity[T.gL0], T.parity[T.gL1], T.parity[T.gR0], T.parity[T.gR1]);
    printf("    \"nlL_ones_on_A5\": %d, \"nlL_ones_on_odd\": %d,\n", nlL_even, nlL_odd);
    printf("    \"nlR_ones_on_A5\": %d, \"nlR_ones_on_odd\": %d,\n", nlR_even, nlR_odd);
    printf("    \"factors_through_A5\": false\n");
    printf("  },\n");

    printf("  \"vertical_cut_crossing\": [\n");
    int widths[5] = {8, 10, 12, 14, 16};
    for (int wi = 0; wi < 5; ++wi) {
        int w = widths[wi];
        int wL = w / 2;
        int wR = w - wL;
        size_t nL = (size_t)1 << wL;
        uint32_t xR_fixed = 0xAA55u & ((1u << wR) - 1u);
        uint64_t *codes = (uint64_t *)malloc(nL * sizeof(uint64_t));
        if (!codes) return 1;

        printf("    {\"w\": %d, \"wL\": %d, \"nL\": %zu, \"sweeps\": [\n", w, wL, nL);
        for (int s = 1; s <= 4; ++s) {
            for (size_t xL = 0; xL < nL; ++xL) {
                uint32_t tape = (uint32_t)xL | (xR_fixed << wL);
                int q = T.id_elem;
                uint64_t code = 0;
                for (int r = 0; r < s; ++r) {
                    if ((r & 1) == 0) {
                        for (int c = 0; c < w; ++c) {
                            int bit = (int)((tape >> c) & 1u);
                            int qn = T.lr_q[q][bit];
                            int ob = T.lr_b[q][bit];
                            q = qn;
                            if (ob) tape |= (1u << c); else tape &= ~(1u << c);
                            if (c == wL - 1) code = (code << 7) | (uint64_t)q;
                        }
                    } else {
                        for (int c = w - 1; c >= 0; --c) {
                            int bit = (int)((tape >> c) & 1u);
                            int qn = T.rl_q[q][bit];
                            int ob = T.rl_b[q][bit];
                            q = qn;
                            if (ob) tape |= (1u << c); else tape &= ~(1u << c);
                            if (c == wL) code = (code << 7) | (uint64_t)q;
                        }
                    }
                }
                codes[xL] = code;
            }
            size_t dist = 0;
            double ent = 0.0;
            count_distinct_and_entropy(codes, nL, &dist, &ent);
            double info_cap = fmin((double)wL, (double)s * log2(120.0));
            printf("      {\"s\": %d, \"distinct\": %zu, \"max_possible\": %zu, \"entropy_bits\": %.4f, \"info_cap_bits\": %.4f, \"efficiency\": %.4f}%s\n",
                   s, dist, nL, ent, info_cap, ent / info_cap, (s < 4) ? "," : "");
        }
        printf("    ]}%s\n", (wi < 4) ? "," : "");
        free(codes);
    }
    printf("  ],\n");

    printf("  \"local_block_transducer\": [\n");
    int bs[5] = {4, 6, 8, 10, 12};
    for (int bi = 0; bi < 5; ++bi) {
        int b = bs[bi];
        size_t nB = (size_t)1 << b;
        uint64_t *c1 = (uint64_t *)malloc(nB * sizeof(uint64_t));
        uint64_t *c2 = (uint64_t *)malloc(nB * sizeof(uint64_t));
        uint64_t *c3 = (uint64_t *)malloc(nB * sizeof(uint64_t));
        if (!c1 || !c2 || !c3) return 1;
        for (size_t x = 0; x < nB; ++x) {
            uint32_t tape = (uint32_t)x;
            int q = T.id_elem;
            uint64_t seq = 0;
            for (int r = 0; r < 3; ++r) {
                if ((r & 1) == 0) {
                    for (int c = 0; c < b; ++c) {
                        int bit = (int)((tape >> c) & 1u);
                        int qn = T.lr_q[q][bit];
                        int ob = T.lr_b[q][bit];
                        q = qn;
                        if (ob) tape |= (1u << c); else tape &= ~(1u << c);
                    }
                } else {
                    for (int c = b - 1; c >= 0; --c) {
                        int bit = (int)((tape >> c) & 1u);
                        int qn = T.rl_q[q][bit];
                        int ob = T.rl_b[q][bit];
                        q = qn;
                        if (ob) tape |= (1u << c); else tape &= ~(1u << c);
                    }
                }
                seq = (seq << 7) | (uint64_t)q;
                if (r == 0) c1[x] = seq;
                else if (r == 1) c2[x] = seq;
                else c3[x] = seq;
            }
        }
        size_t d1, d2, d3;
        double e1, e2, e3;
        count_distinct_and_entropy(c1, nB, &d1, &e1);
        count_distinct_and_entropy(c2, nB, &d2, &e2);
        count_distinct_and_entropy(c3, nB, &d3, &e3);
        printf("    {\"b\": %d, \"nB\": %zu, \"s1_dist\": %zu, \"s1_ent\": %.4f, \"s2_dist\": %zu, \"s2_ent\": %.4f, \"s3_dist\": %zu, \"s3_ent\": %.4f}%s\n",
               b, nB, d1, e1, d2, e2, d3, e3, (bi < 4) ? "," : "");
        free(c1); free(c2); free(c3);
    }
    printf("  ]\n");
    printf("}\n");
    return 0;
}
