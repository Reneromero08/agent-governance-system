/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (r-Block Frobenius-Schur Breakthrough)
 * CORE_TARGET: Exhaustive feasibility audit of r=3 single-orbit M_3(F_2) lifting across all exponent tuples at k=2,3,4 (m=6,9,12)
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t w[8];
} Vec512;

static void v512_zero(Vec512 *v) {
    memset(v->w, 0, sizeof(v->w));
}

static int v512_is_zero(const Vec512 *v) {
    for (int i = 0; i < 8; i++) if (v->w[i]) return 0;
    return 1;
}

static void v512_and(const Vec512 *a, const Vec512 *b, Vec512 *out) {
    for (int i = 0; i < 8; i++) out->w[i] = a->w[i] & b->w[i];
}

static void v512_xor_inplace(Vec512 *a, const Vec512 *b) {
    for (int i = 0; i < 8; i++) a->w[i] ^= b->w[i];
}

static int v512_msb(const Vec512 *v) {
    for (int i = 7; i >= 0; i--) {
        if (v->w[i]) {
            return i * 64 + (63 - __builtin_clzll(v->w[i]));
        }
    }
    return -1;
}

static void v512_setbit(Vec512 *v, int bit) {
    v->w[bit >> 6] |= (1ULL << (bit & 63));
}

typedef struct {
    Vec512 row[512];
    uint8_t has[512];
    int rank;
} Basis512;

static void basis_init(Basis512 *B) {
    memset(B->has, 0, sizeof(B->has));
    B->rank = 0;
}

static int basis_add(Basis512 *B, Vec512 x) {
    while (1) {
        int msb = v512_msb(&x);
        if (msb < 0) return 0;
        if (B->has[msb]) {
            v512_xor_inplace(&x, &B->row[msb]);
        } else {
            B->row[msb] = x;
            B->has[msb] = 1;
            B->rank++;
            return 1;
        }
    }
}

static int basis_in_span(const Basis512 *B, Vec512 x) {
    while (1) {
        int msb = v512_msb(&x);
        if (msb < 0) return 1;
        if (B->has[msb]) {
            v512_xor_inplace(&x, &B->row[msb]);
        } else {
            return 0;
        }
    }
}

static int det3_sub(int C_bits, int rmask, int cmask) {
    int ridx[3], cidx[3], nr = 0, nc = 0;
    for (int i = 0; i < 3; i++) {
        if ((rmask >> i) & 1) ridx[nr++] = i;
        if ((cmask >> i) & 1) cidx[nc++] = i;
    }
    if (nr != nc) return 0;
    if (nr == 0) return 1;
    if (nr == 1) return (C_bits >> (3 * ridx[0] + cidx[0])) & 1;
    if (nr == 2) {
        int a = (C_bits >> (3 * ridx[0] + cidx[0])) & 1;
        int b = (C_bits >> (3 * ridx[0] + cidx[1])) & 1;
        int c = (C_bits >> (3 * ridx[1] + cidx[0])) & 1;
        int d = (C_bits >> (3 * ridx[1] + cidx[1])) & 1;
        return (a & d) ^ (b & c);
    }
    int m[3] = { C_bits & 7, (C_bits >> 3) & 7, (C_bits >> 6) & 7 };
    for (int col = 0; col < 3; col++) {
        int bit = 1 << col;
        int piv = -1;
        for (int r = col; r < 3; r++) {
            if (m[r] & bit) { piv = r; break; }
        }
        if (piv < 0) return 0;
        if (piv != col) { int t = m[col]; m[col] = m[piv]; m[piv] = t; }
        int pv = m[col];
        for (int r = col + 1; r < 3; r++) {
            if (m[r] & bit) m[r] ^= pv;
        }
    }
    return 1;
}

static int minor_I[20], minor_J[20];
static Vec512 m_mask[20];
static Vec512 v_det, v_useful_b33;

static void init_minors(void) {
    int idx = 0;
    for (int sz = 0; sz <= 3; sz++) {
        for (int rm = 0; rm < 8; rm++) {
            if (__builtin_popcount((unsigned)rm) != sz) continue;
            for (int cm = 0; cm < 8; cm++) {
                if (__builtin_popcount((unsigned)cm) != sz) continue;
                minor_I[idx] = rm;
                minor_J[idx] = cm;
                int bI = 7 ^ rm;
                int bJ = 7 ^ cm;
                v512_zero(&m_mask[idx]);
                for (int C = 0; C < 512; C++) {
                    if (det3_sub(C, bI, bJ)) v512_setbit(&m_mask[idx], C);
                }
                idx++;
            }
        }
    }
    /* idx 0 is I=0, J=0 (det C); find I=4, J=4 (pure B33) */
    int idx_b33 = -1;
    for (int i = 0; i < 20; i++) {
        if (minor_I[i] == 4 && minor_J[i] == 4) idx_b33 = i;
    }
    v_det = m_mask[0];
    Vec512 both;
    v512_and(&m_mask[0], &m_mask[idx_b33], &both);
    v_useful_b33 = m_mask[0];
    v512_xor_inplace(&v_useful_b33, &both);
}

/* Check feasibility for k=4 (N=15), a=(a0,a1,a2), b=(b0,b1,b2).
   If allow_b33 == 1, skip tuples where all m_s in {I=J=0, I=J=4}, and test v_useful_b33.
   If allow_b33 == 0, skip only m_s == 0 for all s, and test v_det. */
static int test_k4(int a0, int a1, int a2, int b0, int b1, int b2, int allow_b33, int *rank_out) {
    int N = 15;
    int a[3] = {a0, a1, a2};
    int b[3] = {b0, b1, b2};
    int w[20];
    int by_w[15][20];
    int by_w_cnt[15] = {0};
    int idx_b33 = -1;
    for (int i = 0; i < 20; i++) {
        if (minor_I[i] == 4 && minor_J[i] == 4) idx_b33 = i;
        int val = 0;
        for (int u = 0; u < 3; u++) {
            if ((minor_I[i] >> u) & 1) val += a[u];
            if ((minor_J[i] >> u) & 1) val += b[u];
        }
        val %= N;
        w[i] = val;
        by_w[val][by_w_cnt[val]++] = i;
    }

    Basis512 B;
    basis_init(&B);

    for (int m0 = 0; m0 < 20; m0++) {
        int p0 = (m0 == 0 || (allow_b33 && m0 == idx_b33));
        for (int m1 = 0; m1 < 20; m1++) {
            Vec512 v01;
            v512_and(&m_mask[m0], &m_mask[m1], &v01);
            if (v512_is_zero(&v01)) continue;
            int p01 = p0 && (m1 == 0 || (allow_b33 && m1 == idx_b33));
            int w01 = (w[m0] + 2 * w[m1]) % N;
            for (int m2 = 0; m2 < 20; m2++) {
                Vec512 v012;
                v512_and(&v01, &m_mask[m2], &v012);
                if (v512_is_zero(&v012)) continue;
                int p012 = p01 && (m2 == 0 || (allow_b33 && m2 == idx_b33));
                int rem = (N - ((w01 + 4 * w[m2]) % N)) % N;
                int need = (rem * 2) % N; /* 8 * 2 = 16 == 1 mod 15 */
                for (int ii = 0; ii < by_w_cnt[need]; ii++) {
                    int m3 = by_w[need][ii];
                    if (p012 && (m3 == 0 || (allow_b33 && m3 == idx_b33))) continue;
                    Vec512 v0123;
                    v512_and(&v012, &m_mask[m3], &v0123);
                    if (!v512_is_zero(&v0123)) {
                        basis_add(&B, v0123);
                    }
                }
            }
        }
    }

    *rank_out = B.rank;
    return !basis_in_span(&B, allow_b33 ? v_useful_b33 : v_det);
}

static int test_k3_all_nonzero(int a0, int a1, int a2, int b0, int b1, int b2, int *rank_out) {
    int N = 7;
    int a[3] = {a0, a1, a2};
    int b[3] = {b0, b1, b2};
    int w[20];
    int by_w[7][20];
    int by_w_cnt[7] = {0};
    for (int i = 0; i < 20; i++) {
        int val = 0;
        for (int u = 0; u < 3; u++) {
            if ((minor_I[i] >> u) & 1) val += a[u];
            if ((minor_J[i] >> u) & 1) val += b[u];
        }
        val %= N;
        w[i] = val;
        by_w[val][by_w_cnt[val]++] = i;
    }

    Basis512 B;
    basis_init(&B);
    for (int m0 = 0; m0 < 20; m0++) {
        for (int m1 = 0; m1 < 20; m1++) {
            Vec512 v01;
            v512_and(&m_mask[m0], &m_mask[m1], &v01);
            if (v512_is_zero(&v01)) continue;
            int rem = (N - ((w[m0] + 2 * w[m1]) % N)) % N;
            int need = (rem * 2) % N;
            for (int ii = 0; ii < by_w_cnt[need]; ii++) {
                int m2 = by_w[need][ii];
                if (m0 == 0 && m1 == 0 && m2 == 0) continue;
                Vec512 v012;
                v512_and(&v01, &m_mask[m2], &v012);
                if (!v512_is_zero(&v012)) basis_add(&B, v012);
            }
        }
    }
    *rank_out = B.rank;
    return !basis_in_span(&B, v_det);
}

int main(void) {
    init_minors();

    /* 1. Sweep k=3 with all nonzero a0<=a1<=a2, b0<=b1<=b2 in {1..6} targeting exact 1 */
    printf("=== Sweep 1: k=3 (N=7) all-nonzero (a0<=a1<=a2, b0<=b1<=b2) targeting EXACT 1 ===\n");
    int hits_k3_nz = 0;
    int min_rk_k3_nz = 512;
    for (int a0 = 1; a0 <= 6; a0++) {
        for (int a1 = a0; a1 <= 6; a1++) {
            for (int a2 = a1; a2 <= 6; a2++) {
                for (int b0 = 1; b0 <= 6; b0++) {
                    for (int b1 = b0; b1 <= 6; b1++) {
                        for (int b2 = b1; b2 <= 6; b2++) {
                            int rk = 0;
                            if (test_k3_all_nonzero(a0, a1, a2, b0, b1, b2, &rk)) {
                                hits_k3_nz++;
                                if (rk < min_rk_k3_nz) min_rk_k3_nz = rk;
                                if (hits_k3_nz <= 10) {
                                    printf("  HIT k=3 nz: a=(%d,%d,%d) b=(%d,%d,%d) rank=%d/512\n",
                                           a0, a1, a2, b0, b1, b2, rk);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    printf("Total k=3 all-nonzero exact-1 hits: %d (min rank=%d)\n\n", hits_k3_nz, min_rk_k3_nz);

    /* 2. Sweep k=4 (N=15) with a=(1, a1, 0), b=(b0, b1, 0) (WLOG a0=1 or a0 in {1,3,5} by scaling mod 15) */
    printf("=== Sweep 2: k=4 (N=15) a=(a0, a1, 0) b=(b0, b1, 0) (a0 in {1,3,5}, a1>=a0, b0<=b1) ===\n");
    int a0_vals[3] = {1, 3, 5};
    int hits_k4 = 0;
    int total_k4 = 0;
    int min_rk_k4 = 512, max_rk_k4 = 0;
    for (int i0 = 0; i0 < 3; i0++) {
        int a0 = a0_vals[i0];
        for (int a1 = a0; a1 <= 14; a1++) {
            for (int b0 = 1; b0 <= 14; b0++) {
                for (int b1 = b0; b1 <= 14; b1++) {
                    int rk = 0;
                    total_k4++;
                    if (test_k4(a0, a1, 0, b0, b1, 0, 1, &rk)) {
                        hits_k4++;
                        if (hits_k4 <= 15) {
                            printf("  HIT k=4: a=(%d,%d,0) b=(%d,%d,0) rank=%d/512\n",
                                   a0, a1, b0, b1, rk);
                        }
                    }
                    if (rk < min_rk_k4) min_rk_k4 = rk;
                    if (rk > max_rk_k4) max_rk_k4 = rk;
                }
            }
        }
    }
    printf("Total k=4 (a0 in {1,3,5}, a2=b2=0) checked=%d, FEASIBLE hits=%d, rank range=[%d, %d]\n",
           total_k4, hits_k4, min_rk_k4, max_rk_k4);
    return 0;
}
