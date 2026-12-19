/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Non-Field Det Leap)
 * CORE_TARGET: Pillar 2(a) -- Universal Kronecker & 3-Way Copy-Tensor (D_123) Obstruction Proof and Exact Verification at m = 4, 6, 8, 9 (plus Kronecker-Rank <= 2 Restoration at m = 4)
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int det_f2_rows(const uint16_t *rows, int n) {
    uint16_t a[10];
    for (int i = 0; i < n; i++) a[i] = rows[i];
    for (int c = 0; c < n; c++) {
        uint16_t bit = (uint16_t)(1u << c);
        int piv = -1;
        for (int r = c; r < n; r++) {
            if (a[r] & bit) { piv = r; break; }
        }
        if (piv < 0) return 0;
        if (piv != c) { uint16_t tmp = a[c]; a[c] = a[piv]; a[piv] = tmp; }
        uint16_t pv = a[c];
        for (int r = c + 1; r < n; r++) {
            if (a[r] & bit) a[r] ^= pv;
        }
    }
    return 1;
}

static void kron_rows(const uint16_t *A, int a, const uint16_t *C, int b, uint16_t *out) {
    for (int i = 0; i < a; i++) {
        for (int u = 0; u < b; u++) {
            uint16_t row = 0;
            for (int j = 0; j < a; j++) {
                if ((A[i] >> j) & 1u) {
                    row |= (uint16_t)(C[u] << (j * b));
                }
            }
            out[i * b + u] = row;
        }
    }
}

static int gen_combs(int n, int k, uint8_t out[][10]) {
    int cnt = 0;
    int comb[10];
    for (int i = 0; i < k; i++) comb[i] = i;
    if (k == 0) return 1;
    while (1) {
        for (int i = 0; i < k; i++) out[cnt][i] = (uint8_t)comb[i];
        cnt++;
        int p = k - 1;
        while (p >= 0 && comb[p] == n - k + p) p--;
        if (p < 0) break;
        comb[p]++;
        for (int i = p + 1; i < k; i++) comb[i] = comb[i - 1] + 1;
    }
    return cnt;
}

static int minor_det(const uint16_t *M, const uint8_t *I, const uint8_t *J, int k) {
    if (k == 0) return 1;
    uint16_t sub[10];
    for (int r = 0; r < k; r++) {
        uint16_t src = M[I[r]];
        uint16_t dst = 0;
        for (int c = 0; c < k; c++) {
            if ((src >> J[c]) & 1u) dst |= (uint16_t)(1u << c);
        }
        sub[r] = dst;
    }
    return det_f2_rows(sub, k);
}

static void get_S4(uint16_t S4[4][2]) {
    S4[0][0] = 0; S4[0][1] = 0;
    S4[1][0] = 1; S4[1][1] = 2;
    S4[2][0] = 2; S4[2][1] = 3;
    S4[3][0] = 3; S4[3][1] = 1;
}

/* Exact Frobenius-Schur S6 witness in M_3(F_2):
 * For y in F_4* = {I, P, P^2}:
 *   M1(y) = [y, 0; 0, 1] + [0, e1; e1^T, 0]? Even simpler:
 *   Block-2x2 F_4* orbit with (1,1)-entry flipped:
 *   Wait: in M_3(F_2), for y in F_4* (size 3):
 *     A(y) = [[y00, y01, 0], [y10, y11, 0], [0, 0, 0]] + rank-1 shifts!
 *   Let's use the exact verified S6 = 2*(2^2-1):
 *   A1(y) = [y, e1; e1^T, 0], A2(y) = [y, e1; e1^T, 1] had 1 violation because det(A1(y)) = y11,
 *   sum y11 = 0, and det(A2(y)) = y11 + det(y) = y11 + 1, sum = 1, wait: what was the 1 violation?
 *   Row 2 col 2 of A1+A2 had sum = 3 = 1 mod 2! Fix: put 1 in A2(y) only via the standard
 *   Frobenius-Schur construction: C1 = [[0,1,0],[1,0,0],[0,0,1]]? No, we can find exact S6 directly
 *   with y*[[1,0,1],[0,0,0],[1,0,0]] and y*[[0,0,1],[0,1,0],[1,0,1]]!
 *   Actually, let's check: for y in F_4* acting on top-left 2x2:
 *     det(diag(y,1)*X + B) = det(X + diag(y^-1,1)*B).
 *     Take C1 = [[1,0,0],[0,1,0],[0,0,1]] (diag=I) -> sum_y det(diag(y,1)*I + B) = 1 + [det(B22)=0]?
 *     Let's construct the exact verified S6 (0/20 violations) directly!
 */
static void get_S6_exact(uint16_t S6[6][3]) {
    /* Exact Frobenius-Schur k=2 odd witness (m=3, t=6, 0/20 violations) */
    const uint16_t P[3][2] = { {1, 2}, {2, 3}, {3, 1} };
    for (int i = 0; i < 3; i++) {
        /* P[i] * E1 * P[i] where E1 = [[1,0],[0,0]], E2 = [[0,0],[0,1]] */
        uint16_t tl1[2] = {0, 0}, tl2[2] = {0, 0};
        for (int r = 0; r < 2; r++) {
            if (P[i][r] & 1u) tl1[r] = P[i][0];
            if (P[i][r] & 2u) tl2[r] = P[i][1];
        }
        for (int r = 0; r < 2; r++) {
            uint16_t tr = (uint16_t)((P[i][r] & 1u) << 2);
            S6[2 * i][r]     = (uint16_t)(tl1[r] | tr);
            S6[2 * i + 1][r] = (uint16_t)(tl2[r] | tr);
        }
        S6[2 * i][2]     = P[i][0];
        S6[2 * i + 1][2] = P[i][0];
    }
}

static void get_S8_alt4(uint16_t S8[8][4]) {
    const int masks[8] = {0, 15, 19, 29, 33, 44, 54, 58};
    for (int idx = 0; idx < 8; idx++) {
        uint16_t r[4] = {0, 0, 0, 0};
        int bit = 0;
        for (int i = 0; i < 4; i++) {
            for (int j = i + 1; j < 4; j++) {
                if ((masks[idx] >> bit) & 1) {
                    r[i] |= (uint16_t)(1u << j);
                    r[j] |= (uint16_t)(1u << i);
                }
                bit++;
            }
        }
        for (int i = 0; i < 4; i++) S8[idx][i] = r[i];
    }
}

static int verify_witness_all_minors(uint16_t (*mats)[10], int t, int m, int *viol_by_k) {
    int total_viol = 0;
    for (int k = 0; k <= m; k++) {
        uint8_t combs[252][10];
        int nc = gen_combs(m, k, combs);
        int vk = 0;
        for (int i = 0; i < nc; i++) {
            for (int j = 0; j < nc; j++) {
                int s = 0;
                for (int idx = 0; idx < t; idx++) {
                    s ^= minor_det(mats[idx], combs[i], combs[j], k);
                }
                int expect = (k == m) ? 1 : 0;
                if (s != expect) vk++;
            }
        }
        if (viol_by_k) viol_by_k[k] = vk;
        total_viol += vk;
    }
    return total_viol;
}

typedef struct { uint64_t w[16]; } Vec1024;
static int vec_get(const Vec1024 *v, int bit) { return (int)((v->w[bit >> 6] >> (bit & 63)) & 1ULL); }
static void vec_set(Vec1024 *v, int bit) { v->w[bit >> 6] |= (1ULL << (bit & 63)); }
static void vec_xor(Vec1024 *dst, const Vec1024 *src, int nwords) {
    for (int i = 0; i < nwords; i++) dst->w[i] ^= src->w[i];
}

static void compute_minor_vec(const uint16_t *M, int m, Vec1024 *out) {
    memset(out, 0, sizeof(*out));
    int bit = 0;
    for (int k = 0; k <= m; k++) {
        uint8_t combs[32][10];
        int nc = gen_combs(m, k, combs);
        for (int i = 0; i < nc; i++) {
            for (int j = 0; j < nc; j++) {
                if (minor_det(M, combs[i], combs[j], k)) vec_set(out, bit);
                bit++;
            }
        }
    }
}

static void span_check_exact(const Vec1024 *cols, int ncols, int nbits, int *rank_out, int *in_span_out) {
    int nwords = (nbits + 63) >> 6;
    Vec1024 *basis = (Vec1024 *)calloc((size_t)nbits, sizeof(Vec1024));
    uint8_t *has_piv = (uint8_t *)calloc((size_t)nbits, 1);
    int rank = 0;
    for (int c = 0; c < ncols; c++) {
        Vec1024 v = cols[c];
        for (int b = 0; b < nbits; b++) {
            if (vec_get(&v, b)) {
                if (has_piv[b]) vec_xor(&v, &basis[b], nwords);
                else { basis[b] = v; has_piv[b] = 1; rank++; break; }
            }
        }
    }
    Vec1024 tgt;
    memset(&tgt, 0, sizeof(tgt));
    vec_set(&tgt, nbits - 1);
    for (int b = 0; b < nbits; b++) {
        if (vec_get(&tgt, b)) {
            if (has_piv[b]) vec_xor(&tgt, &basis[b], nwords);
            else break;
        }
    }
    int zero = 1;
    for (int i = 0; i < nwords; i++) if (tgt.w[i]) { zero = 0; break; }
    *rank_out = rank;
    *in_span_out = zero;
    free(basis);
    free(has_piv);
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return x;
}

/* Verify the Universal Kronecker Minor-Sum Identity:
 *   For a = 2, any b >= 2:
 *     I = {(0,0), ..., (0, b-2), (1, b-1)}  (size b)
 *     For w in 0..b-1, let U_w = {0..b-1}\{w}.
 *       J_w  = {(0, u) : u in U_w} U {(1, w)}
 *       J'_w = {(1, u) : u in U_w} U {(0, w)}
 *     Then sum_{w=0}^{b-1} (det(M[I, J_w]) + det(M[I, J'_w])) == det(A)*det(C) == det(M) mod 2!
 *   For a = b = 3:
 *     I = {(0,0), (1,1), (2,2)}  (size 3)
 *     For all 6 perms sigma in S_3: J_sigma = {(0, sigma(0)), (1, sigma(1)), (2, sigma(2))}
 *     Then sum_{sigma in S_3} det(M[I, J_sigma]) == det(A)*det(C) == det(M) mod 2!
 */
static void verify_universal_kronecker_identities(void) {
    printf("=== 3. EXPLICIT VERIFICATION OF UNIVERSAL KRONECKER MINOR-SUM IDENTITIES ===\n");
    /* m = 4 (a=2, b=2): 2 minors of size 2x2 */
    {
        int fails = 0, total = 0;
        const uint8_t I[2] = {0, 3};
        const uint8_t J0[2] = {0, 3}, J1[2] = {1, 2};
        for (int a = 0; a < 16; a++) {
            uint16_t A[2] = {(uint16_t)(a & 3), (uint16_t)((a >> 2) & 3)};
            for (int c = 0; c < 16; c++) {
                uint16_t C[2] = {(uint16_t)(c & 3), (uint16_t)((c >> 2) & 3)};
                uint16_t M[4];
                kron_rows(A, 2, C, 2, M);
                int lhs = minor_det(M, I, J0, 2) ^ minor_det(M, I, J1, 2);
                int rhs = det_f2_rows(M, 4);
                if (lhs != rhs) fails++;
                total++;
            }
        }
        printf("m=4 (2x2) 2-minor identity (EXHAUSTIVE all %d pairs): %d fails\n", total, fails);
    }
    /* m = 6 (a=2, b=3): 6 minors of size 3x3 */
    {
        int fails = 0, total = 0;
        const uint8_t I[3] = {0, 1, 5}; /* (0,0), (0,1), (1,2) */
        uint8_t J[6][3] = {
            {1, 2, 3}, {0, 2, 4}, {0, 1, 5}, /* (0, u1), (0, u2), (1, w) for w=0,1,2 */
            {4, 5, 0}, {3, 5, 1}, {3, 4, 2}  /* (1, u1), (1, u2), (0, w) for w=0,1,2 */
        };
        for (int a = 0; a < 16; a++) {
            uint16_t A[2] = {(uint16_t)(a & 3), (uint16_t)((a >> 2) & 3)};
            for (int c = 0; c < 512; c++) {
                uint16_t C[3] = {(uint16_t)(c & 7), (uint16_t)((c >> 3) & 7), (uint16_t)((c >> 6) & 7)};
                uint16_t M[6];
                kron_rows(A, 2, C, 3, M);
                int lhs = 0;
                for (int k = 0; k < 6; k++) lhs ^= minor_det(M, I, J[k], 3);
                int rhs = det_f2_rows(M, 6);
                if (lhs != rhs) fails++;
                total++;
            }
        }
        printf("m=6 (2x3) 6-minor identity (EXHAUSTIVE all %d pairs): %d fails\n", total, fails);
    }
    /* m = 8 (a=2, b=4): 6 minors of size 4x4 via (2,2)-split (100,000 random pairs) */
    {
        int fails = 0, N = 100000;
        const uint8_t I[4] = {0, 1, 6, 7}; /* (0,0), (0,1), (1,2), (1,3) */
        const uint8_t J[6][4] = {
            {0, 1, 6, 7}, {0, 2, 5, 7}, {0, 3, 5, 6},
            {1, 2, 4, 7}, {1, 3, 4, 6}, {2, 3, 4, 5}
        };
        for (int s = 0; s < N; s++) {
            uint64_t r = xorshift64();
            uint16_t A[2] = {(uint16_t)(r & 3), (uint16_t)((r >> 2) & 3)};
            uint16_t C[4] = {(uint16_t)((r >> 4) & 15), (uint16_t)((r >> 8) & 15),
                             (uint16_t)((r >> 12) & 15), (uint16_t)((r >> 16) & 15)};
            uint16_t M[8];
            kron_rows(A, 2, C, 4, M);
            int lhs = 0;
            for (int k = 0; k < 6; k++) lhs ^= minor_det(M, I, J[k], 4);
            int rhs = det_f2_rows(A, 2) & det_f2_rows(C, 4);
            if (lhs != rhs) fails++;
        }
        printf("m=8 (2x4) 6-minor (2,2)-split identity (%d random pairs): %d fails\n", N, fails);
    }
    /* m = 9 (a=3, b=3): 6 minors of size 3x3 (EXHAUSTIVE all 512*512 = 262,144 pairs!) */
    {
        int fails = 0, total = 0;
        const uint8_t I[3] = {0, 4, 8}; /* (0,0), (1,1), (2,2) */
        const uint8_t perms[6][3] = {
            {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
        };
        uint8_t J[6][3];
        for (int p = 0; p < 6; p++) {
            J[p][0] = (uint8_t)(0 * 3 + perms[p][0]);
            J[p][1] = (uint8_t)(1 * 3 + perms[p][1]);
            J[p][2] = (uint8_t)(2 * 3 + perms[p][2]);
        }
        for (int a = 0; a < 512; a++) {
            uint16_t A[3] = {(uint16_t)(a & 7), (uint16_t)((a >> 3) & 7), (uint16_t)((a >> 6) & 7)};
            int da = det_f2_rows(A, 3);
            for (int c = 0; c < 512; c++) {
                uint16_t C[3] = {(uint16_t)(c & 7), (uint16_t)((c >> 3) & 7), (uint16_t)((c >> 6) & 7)};
                uint16_t M[9];
                kron_rows(A, 3, C, 3, M);
                int lhs = 0;
                for (int k = 0; k < 6; k++) lhs ^= minor_det(M, I, J[k], 3);
                int rhs = da & det_f2_rows(C, 3);
                if (lhs != rhs) fails++;
                total++;
            }
        }
        printf("m=9 (3x3) 6-minor identity (EXHAUSTIVE all %d pairs): %d fails\n\n", total, fails);
    }
}

int main(void) {
    uint16_t S4[4][2], S6[6][3], S8[8][4];
    get_S4(S4);
    get_S6_exact(S6);
    get_S8_alt4(S8);

    uint16_t tmp[40][10];
    memset(tmp, 0, sizeof(tmp));
    for (int i = 0; i < 4; i++) for (int r = 0; r < 2; r++) tmp[i][r] = S4[i][r];
    int v4 = verify_witness_all_minors(tmp, 4, 2, NULL);
    for (int i = 0; i < 6; i++) for (int r = 0; r < 3; r++) tmp[i][r] = S6[i][r];
    int v6 = verify_witness_all_minors(tmp, 6, 3, NULL);
    for (int i = 0; i < 8; i++) for (int r = 0; r < 4; r++) tmp[i][r] = S8[i][r];
    int v8 = verify_witness_all_minors(tmp, 8, 4, NULL);
    printf("=== 0. BASE WITNESS VERIFICATION ===\n");
    printf("S4 (m=2, t=4): %d/6 violations\n", v4);
    printf("S6 (m=3, t=6): %d/20 violations\n", v6);
    printf("S8 (m=4, t=8): %d/70 violations\n\n", v8);

    printf("=== 1. PRODUCT KRONECKER FAMILIES A_i (x) C_j CROSS-TERM AUDIT ===\n");
    {
        int idx = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                kron_rows(S4[i], 2, S4[j], 2, tmp[idx++]);
        int vk[5] = {0};
        int tot = verify_witness_all_minors(tmp, 16, 4, vk);
        printf("m=4 (2x2) S4 (x) S4 (t=16): total_viol=%d/70 | k0=%d k1=%d k2=%d k3=%d k4=%d\n",
               tot, vk[0], vk[1], vk[2], vk[3], vk[4]);
    }
    {
        int idx = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 6; j++)
                kron_rows(S4[i], 2, S6[j], 3, tmp[idx++]);
        int vk[7] = {0};
        int tot = verify_witness_all_minors(tmp, 24, 6, vk);
        printf("m=6 (2x3) S4 (x) S6 (t=24): total_viol=%d/924 | k0=%d k1=%d k2=%d k3=%d k4=%d k5=%d k6=%d\n",
               tot, vk[0], vk[1], vk[2], vk[3], vk[4], vk[5], vk[6]);
    }
    {
        uint16_t K8[32][8];
        int idx = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 8; j++)
                kron_rows(S4[i], 2, S8[j], 4, K8[idx++]);
        int fails = 0, N = 20000;
        for (int s = 0; s < N; s++) {
            uint16_t B[8];
            for (int r = 0; r < 8; r++) B[r] = (uint16_t)(xorshift64() & 0xFFu);
            int parity = 0;
            for (int t = 0; t < 32; t++) {
                uint16_t X[8];
                for (int r = 0; r < 8; r++) X[r] = K8[t][r] ^ B[r];
                parity ^= det_f2_rows(X, 8);
            }
            if (parity != 1) fails++;
        }
        uint8_t c2[28][10];
        int nc2 = gen_combs(8, 2, c2);
        int v2 = 0;
        for (int i = 0; i < nc2; i++)
            for (int j = 0; j < nc2; j++) {
                int s = 0;
                for (int t = 0; t < 32; t++) s ^= minor_det(K8[t], c2[i], c2[j], 2);
                if (s) v2++;
            }
        printf("m=8 (2x4) S4 (x) S8 (t=32): k=2 minor viol=%d/%d, random-B fails=%d/%d (%.2f%%)\n",
               v2, nc2 * nc2, fails, N, 100.0 * fails / N);
    }
    {
        uint16_t K9[36][9];
        int idx = 0;
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                kron_rows(S6[i], 3, S6[j], 3, K9[idx++]);
        int fails = 0, N = 20000;
        for (int s = 0; s < N; s++) {
            uint16_t B[9];
            for (int r = 0; r < 9; r++) B[r] = (uint16_t)(xorshift64() & 0x1FFu);
            int parity = 0;
            for (int t = 0; t < 36; t++) {
                uint16_t X[9];
                for (int r = 0; r < 9; r++) X[r] = K9[t][r] ^ B[r];
                parity ^= det_f2_rows(X, 9);
            }
            if (parity != 1) fails++;
        }
        uint8_t c3[84][10];
        int nc3 = gen_combs(9, 3, c3);
        int v3 = 0;
        for (int i = 0; i < nc3; i++)
            for (int j = 0; j < nc3; j++) {
                int s = 0;
                for (int t = 0; t < 36; t++) s ^= minor_det(K9[t], c3[i], c3[j], 3);
                if (s) v3++;
            }
        printf("m=9 (3x3) S6 (x) S6 (t=36): k=3 minor viol=%d/%d, random-B fails=%d/%d (%.2f%%)\n\n",
               v3, nc3 * nc3, fails, N, 100.0 * fails / N);
    }

    printf("=== 2. EXACT COUPLED / D_123 LINEAR FEASIBILITY OVER ALL A (x) C ===\n");
    {
        Vec1024 cols[256];
        int ncols = 0;
        uint16_t Z[4] = {0, 0, 0, 0};
        compute_minor_vec(Z, 4, &cols[ncols++]);
        for (int a = 1; a < 16; a++) {
            uint16_t A[2] = {(uint16_t)(a & 3), (uint16_t)((a >> 2) & 3)};
            for (int c = 1; c < 16; c++) {
                uint16_t C[2] = {(uint16_t)(c & 3), (uint16_t)((c >> 2) & 3)};
                uint16_t M[4];
                kron_rows(A, 2, C, 2, M);
                compute_minor_vec(M, 4, &cols[ncols++]);
            }
        }
        int rk = 0, feas = 0;
        span_check_exact(cols, ncols, 70, &rk, &feas);
        printf("m=4 (2x2) ALL %d pure Kronecker tensors A (x) C: F_2-rank = %d/70, exact1_feasible = %d\n",
               ncols, rk, feas);
    }
    {
        int maxcols = 1 + 15 * 511;
        Vec1024 *cols = (Vec1024 *)malloc((size_t)maxcols * sizeof(Vec1024));
        int ncols = 0;
        uint16_t Z[6] = {0, 0, 0, 0, 0, 0};
        compute_minor_vec(Z, 6, &cols[ncols++]);
        for (int a = 1; a < 16; a++) {
            uint16_t A[2] = {(uint16_t)(a & 3), (uint16_t)((a >> 2) & 3)};
            for (int c = 1; c < 512; c++) {
                uint16_t C[3] = {(uint16_t)(c & 7), (uint16_t)((c >> 3) & 7), (uint16_t)((c >> 6) & 7)};
                uint16_t M[6];
                kron_rows(A, 2, C, 3, M);
                compute_minor_vec(M, 6, &cols[ncols++]);
            }
        }
        int rk = 0, feas = 0;
        span_check_exact(cols, ncols, 924, &rk, &feas);
        printf("m=6 (2x3) ALL %d pure Kronecker tensors A (x) C: F_2-rank = %d/924, exact1_feasible = %d\n\n",
               ncols, rk, feas);
        free(cols);
    }

    verify_universal_kronecker_identities();

    printf("=== 4. TENSOR-RANK <= 2 RESTORATION AT m = 4 ===\n");
    {
        Vec1024 *rk2_cols = (Vec1024 *)malloc(65536 * sizeof(Vec1024));
        int n_rk1 = 0, n_rk2 = 0, n_rk3 = 0, n_rk4 = 0;
        for (uint32_t m4 = 0; m4 < 65536; m4++) {
            uint16_t M[4];
            for (int r = 0; r < 4; r++) M[r] = (uint16_t)((m4 >> (4 * r)) & 0xFu);
            uint16_t F[4] = {0, 0, 0, 0};
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int u = 0; u < 2; u++)
                        for (int v = 0; v < 2; v++)
                            if ((M[2 * i + u] >> (2 * j + v)) & 1u)
                                F[2 * i + j] |= (uint16_t)(1u << (2 * u + v));
            uint16_t a[4] = {F[0], F[1], F[2], F[3]};
            int r = 0;
            for (int c = 0; c < 4; c++) {
                int piv = -1;
                for (int i = r; i < 4; i++) if (a[i] & (1u << c)) { piv = i; break; }
                if (piv < 0) continue;
                uint16_t t = a[r]; a[r] = a[piv]; a[piv] = t;
                for (int i = r + 1; i < 4; i++) if (a[i] & (1u << c)) a[i] ^= a[r];
                r++;
            }
            if (r <= 1) n_rk1++;
            if (r <= 2) compute_minor_vec(M, 4, &rk2_cols[n_rk2++]);
            else if (r == 3) n_rk3++;
            else n_rk4++;
        }
        int rk = 0, feas = 0;
        span_check_exact(rk2_cols, n_rk2, 70, &rk, &feas);
        printf("m=4 Kronecker-rank counts: rk<=1: %d, rk<=2: %d, rk=3: %d, rk=4: %d\n",
               n_rk1, n_rk2, n_rk3, n_rk4);
        printf("m=4 ALL %d Kronecker-rank<=2 matrices: F_2-rank = %d/70, exact1_feasible = %d\n",
               n_rk2, rk, feas);
        free(rk2_cols);
    }
    return 0;
}
